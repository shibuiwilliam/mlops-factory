"""H02: hooks deny what they must, never loop, and record bounded traces."""

from __future__ import annotations

import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest

from mlops_factory.harness import hooks

PROJECT = Path(__file__).resolve().parents[2]
MARKER = '[project]\nname = "p"\n[tool.mlops-factory]\nroot = true\n'


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    r = tmp_path / "proj"
    (r / ".factory" / "runtime").mkdir(parents=True)
    (r / "pyproject.toml").write_text(MARKER)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(r))
    monkeypatch.delenv(hooks.REENTRY_ENV, raising=False)
    return r


def _pre(root: Path, tool: str, **tin: object) -> dict[str, object] | None:
    os.environ.pop(hooks.REENTRY_ENV, None)
    return hooks.handle(
        "PreToolUse",
        {
            "tool_name": tool,
            "tool_input": tin,
            "cwd": str(root),
            "scratchpad_dir": str(root.parent / "scratch"),
        },
    )[1]


def _denied(out: dict[str, object] | None) -> bool:
    return bool(out) and out["hookSpecificOutput"]["permissionDecision"] == "deny"  # type: ignore[index]


@pytest.mark.parametrize(
    ("tool", "path"),
    [
        ("Read", ".env"),
        ("Read", ".factory/data/raw/sms-spam/SMSSpamCollection"),
        ("Grep", ".factory/operator"),
        ("Read", ".factory/data/splits/anomaly/acceptance.parquet"),
        ("Write", ".factory/evidence/B01/forged.json"),
        ("Edit", "../outside.py"),
        ("Write", "/etc/hosts"),
        ("Write", "config/.env.local"),
    ],
)
def test_always_denied(root: Path, tool: str, path: str) -> None:
    kw = {"file_path": path} if tool in ("Read", "Write", "Edit") else {"path": path}
    assert _denied(_pre(root, tool, **kw))


@pytest.mark.parametrize(
    ("tool", "path"),
    [
        ("Read", "src/mlops_factory/paths.py"),
        ("Read", ".factory/data/manifests/ai4i2020.manifest.json"),
        ("Read", ".factory/reports/eda/anomaly/profile.json"),
        ("Edit", "src/mlops_factory/new.py"),
    ],
)
def test_interactive_allows_normal_work(root: Path, tool: str, path: str) -> None:
    assert _pre(root, tool, file_path=path) is None


def test_scratchpad_write_allowed_but_other_outside_denied(root: Path) -> None:
    assert _pre(root, "Write", file_path=str(root.parent / "scratch" / "a.py")) is None
    assert _denied(_pre(root, "Write", file_path=str(root.parent / "elsewhere" / "a.py")))


def test_symlink_escape_is_denied(root: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "link").symlink_to(outside)
    assert _denied(_pre(root, "Write", file_path="link/evil.py"))


def test_bash_is_screened_but_not_a_boundary(root: Path) -> None:
    assert _denied(_pre(root, "Bash", command="claude --dangerously-skip-permissions -p hi"))
    assert _denied(
        _pre(root, "Bash", command="cd x && FOO=1 /usr/local/bin/claude -p x --dangerously-skip-permissions")
    )
    assert _pre(root, "Bash", command="uv run --frozen pytest -q") is None


def test_regression_heredoc_mentioning_protected_paths_is_not_blocked(root: Path) -> None:
    """H02-R1: an ADR written through a heredoc mentioned `.factory/operator` and
    `--dangerously-skip-permissions`; substring screening blocked legitimate work."""
    doc = (
        "cat > docs/dev/adr/x.md <<'EOF'\n- deny `.factory/operator/**`\n"
        "- never `--dangerously-skip-permissions`\nEOF"
    )
    assert _pre(root, "Bash", command=doc) is None
    _loop(root)
    assert _denied(
        _pre(root, "Bash", command="cat .factory/operator/tokens/admin")
    )  # still screened in loops


def _loop(root: Path, **extra: object) -> None:
    data = {
        "task_id": "U01",
        "mode": "loop",
        "case": "anomaly_demo",
        "allowed_paths": ["src/**", "tests/**"],
        "require_evidence_on_stop": True,
        **extra,
    }
    (root / ".factory/runtime/active_task.json").write_text(json.dumps(data))
    # loop decisions read the real policy and autonomy contract
    for rel in ("contracts/policy/operations.yaml", "contracts/cases/anomaly_demo/autonomy.yaml"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text((PROJECT / rel).read_text())


def test_loop_mode_enforces_task_paths_and_protected_paths(root: Path) -> None:
    _loop(root)
    assert _pre(root, "Edit", file_path="src/mlops_factory/x.py") is None
    assert _denied(_pre(root, "Edit", file_path="docs/notes.md"))  # outside task allowed_paths
    _loop(root, allowed_paths=["src/**", "contracts/**"])
    out = _pre(root, "Edit", file_path="contracts/cases/anomaly_demo/evaluation.yaml")
    assert _denied(out) and "protected" in json.dumps(out)
    assert _denied(_pre(root, "Bash", command="claude -p 'do it'"))  # no recursive Claude
    assert _denied(_pre(root, "Write", file_path=str(Path.home() / ".claude/projects/x/memory/m.md")))


def test_stop_blocks_without_evidence_then_never_twice(root: Path) -> None:
    _loop(root)
    os.environ.pop(hooks.REENTRY_ENV, None)
    _code, out = hooks.handle("Stop", {"stop_hook_active": False, "cwd": str(root)})
    assert out is not None and out["decision"] == "block" and "U01" in out["reason"]
    os.environ.pop(hooks.REENTRY_ENV, None)
    _code, again = hooks.handle("Stop", {"stop_hook_active": True, "cwd": str(root)})
    assert again is None


def _verified(root: Path, *, legacy: bool = False) -> None:
    """Passing evidence for the active task U01 from the sources as they are now (`legacy`: as
    written before I07, without the verified digest)."""
    from mlops_factory.harness.evidence import CommandResult, EvidenceRecord, ScenarioResult, write_evidence
    from mlops_factory.harness.tasks import strict_digest
    from mlops_factory.snapshot import take_snapshot

    snap = take_snapshot(root)
    now = datetime.now(UTC)
    record = EvidenceRecord(
        schema_version="factory.evidence/v1",
        task="U01",
        kind="verify",
        task_spec_digest=None,
        source_digest=snap.digest,
        verified_digest=None if legacy else strict_digest(snap),
        git_head=None,
        git_dirty=None,
        started_at=now,
        ended_at=now,
        commands=[CommandResult(name="pytest", argv=["pytest"], exit_code=0, duration_seconds=0)],
        scenarios=[ScenarioResult(id="U01-S1", status="pass", tests_matched=1, tests_passed=1)],
        status="pass",
    )
    write_evidence(record, root / ".factory/evidence/U01")


def _stop(root: Path) -> dict[str, object] | None:
    os.environ.pop(hooks.REENTRY_ENV, None)
    return hooks.handle("Stop", {"stop_hook_active": False, "cwd": str(root)})[1]


def _write_rel(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


RECORDS = [
    "docs/dev/handoff/2026-12-02.md",
    "docs/dev/report/r.md",
    "docs/dev/plan/status.md",
    "tasks/evidence/U01.json",
]


def test_stop_allows_current_evidence(root: Path) -> None:
    _loop(root)
    _write_rel(root, "src/a.py", "A = 1\n")
    _verified(root)
    assert _stop(root) is None


@pytest.mark.parametrize("rel", RECORDS)
def test_stop_allows_a_record_written_after_verification(root: Path, rel: str) -> None:
    """I07-S1: a hand-off, report, status page or evidence summary does not make the sources stale."""
    _loop(root)
    _write_rel(root, "src/a.py", "A = 1\n")
    _verified(root)
    _write_rel(root, rel, "written after verification\n")
    assert _stop(root) is None


@pytest.mark.parametrize(
    "rel",
    ["src/a.py", "src/new.py", "tests/test_a.py", "docs/dev/adr/x.md", "pyproject.toml", "tasks/U01.yaml"],
)
def test_stop_blocks_a_code_document_config_or_task_definition_change(root: Path, rel: str) -> None:
    """I07-S2: everything but the records is still a change after verification."""
    _loop(root)
    _write_rel(root, "src/a.py", "A = 1\n")
    _write_rel(root, "tasks/U01.yaml", "id: U01\n")
    _verified(root)
    _write_rel(root, rel, "changed after verification\n")
    out = _stop(root)
    assert out is not None and out["decision"] == "block"
    assert "sources changed after verify" in str(out["reason"])


def test_stop_blocks_a_code_change_next_to_a_record_change(root: Path) -> None:
    _loop(root)
    _write_rel(root, "src/a.py", "A = 1\n")
    _verified(root)
    _write_rel(root, "docs/dev/handoff/x.md", "h\n")
    _write_rel(root, "src/a.py", "A = 2\n")
    out = _stop(root)
    assert out is not None and out["decision"] == "block"


def test_stop_compares_legacy_evidence_strictly(root: Path) -> None:
    """Evidence without the verified digest (written before I07) keeps the old comparison."""
    _loop(root)
    _write_rel(root, "src/a.py", "A = 1\n")
    _verified(root, legacy=True)
    assert _stop(root) is None
    _write_rel(root, "docs/dev/handoff/x.md", "h\n")
    out = _stop(root)
    assert out is not None and out["decision"] == "block"


def test_stop_does_not_block_interactive_sessions(root: Path) -> None:
    assert hooks.handle("Stop", {"stop_hook_active": False})[1] is None


def test_reentry_guard_short_circuits(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(hooks.REENTRY_ENV, "1")
    assert hooks.handle("PreToolUse", {"tool_name": "Read", "tool_input": {"file_path": ".env"}}) == (0, None)


def test_post_tool_use_records_digest_not_content(root: Path) -> None:
    secret_text = "Free entry! call 07700900123 now"
    hooks.handle("PostToolUse", {"tool_name": "Read", "tool_use_id": "t1", "tool_response": secret_text})
    os.environ.pop(hooks.REENTRY_ENV, None)
    hooks.handle(
        "PostToolUseFailure",
        {"tool_name": "Bash", "error": "Exit code 2\nsecret detail", "is_interrupt": False},
    )
    log = (root / ".factory/logs/hooks.jsonl").read_text()
    assert secret_text not in log and "07700900123" not in log and "secret detail" not in log
    recs = [json.loads(line) for line in log.splitlines()]
    assert recs[0]["response_bytes"] > 0 and recs[1]["error_head"] == "Exit code 2"


def test_session_start_context_is_bounded(root: Path) -> None:
    _loop(root, budget={"minutes_left": 12, "usd_left": 1.5})
    out = hooks.handle("SessionStart", {"source": "startup"})[1]
    ctx = out["hookSpecificOutput"]["additionalContext"]  # type: ignore[index]
    assert "U01" in ctx and "usd_left=1.5" in ctx and len(ctx) <= hooks.MAX_CONTEXT


def test_shim_is_non_blocking_on_garbage_and_denies_via_json() -> None:
    shim = PROJECT / ".claude/hooks/factory_hook.sh"
    env = dict(os.environ, CLAUDE_PROJECT_DIR=str(PROJECT))
    env.pop(hooks.REENTRY_ENV, None)
    bad = subprocess.run(
        [str(shim), "PreToolUse"], input="not json", capture_output=True, text=True, env=env, timeout=60
    )
    assert bad.returncode == 0 and bad.stdout == ""  # garbage payload: no decision, no block
    deny = subprocess.run(
        [str(shim), "PreToolUse"],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        input=json.dumps({"tool_name": "Read", "tool_input": {"file_path": ".env"}, "cwd": str(PROJECT)}),
    )
    assert (
        deny.returncode == 0 and json.loads(deny.stdout)["hookSpecificOutput"]["permissionDecision"] == "deny"
    )


def test_project_settings_wire_every_required_event() -> None:
    settings = json.loads((PROJECT / ".claude/settings.json").read_text())
    assert set(settings["hooks"]) >= {
        "SessionStart",
        "PreToolUse",
        "PostToolUse",
        "PostToolUseFailure",
        "Stop",
    }
    assert "bypassPermissions" not in json.dumps(settings)
    loop = json.loads((PROJECT / ".claude/loop-settings.json").read_text())
    assert loop["sandbox"]["enabled"] is True and loop["sandbox"]["allowUnsandboxedCommands"] is False
    # H04 review: the ledger's -wal/-shm, reports and the virtualenv (.pth) are not the child's to write
    deny = set(loop["sandbox"]["filesystem"]["denyWrite"])
    assert {"./.factory", "./.venv", "./tasks", "./.claude"} <= deny


@pytest.mark.parametrize(
    ("tool", "kw"),
    [
        ("Write", {"file_path": ".FACTORY/evidence/H01/x.json"}),  # case-insensitive FS
        ("Read", {"file_path": ".ENV"}),
        ("Grep", {"path": ".factory"}),  # content search over the whole runtime dir
        ("Read", {"file_path": ".factory/dvc-cache/files/md5/ab/cdef"}),
        ("Read", {"file_path": ".factory/control.sqlite"}),
        ("Write", {"file_path": "tasks/evidence/H01.json"}),
    ],
)
def test_review_regressions_denied(root: Path, tool: str, kw: dict[str, str]) -> None:
    assert _denied(_pre(root, tool, **kw))


def test_reports_and_evidence_are_readable(root: Path) -> None:
    assert _pre(root, "Read", file_path=".factory/evidence/H01/verify-x.json") is None
    assert _pre(root, "Read", file_path=".factory/reports/eda/anomaly/profile.html") is None


def test_loop_check_errors_fail_closed(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _loop(root)

    def broken(*a: object, **k: object) -> None:
        raise AssertionError("policy bug")

    from mlops_factory.agents import guard  # the rules moved to the agent-neutral guard (G07)

    monkeypatch.setattr(guard, "_loop_write_decision", broken)
    assert _denied(_pre(root, "Edit", file_path="src/mlops_factory/x.py"))


def test_loop_without_allowed_paths_denies_writes(root: Path) -> None:
    _loop(root, allowed_paths=[])
    assert _denied(_pre(root, "Edit", file_path="src/mlops_factory/x.py"))


def test_loop_protects_enforcement_code_and_task_state(root: Path) -> None:
    _loop(root, allowed_paths=["src/**", "tasks/**", ".claude/**"])
    for rel in (
        "src/mlops_factory/policy/decide.py",
        "src/mlops_factory/harness/hooks.py",
        "tasks/H01.yaml",
        ".claude/hooks/factory_hook.sh",
    ):
        assert _denied(_pre(root, "Edit", file_path=rel)), rel


@pytest.mark.parametrize(
    "command",
    ["uv run --frozen factory task done U01", "make verify TASK=U01", "uv run factory verify U01"],
)
def test_the_loop_child_never_verifies_or_completes(
    root: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    # H04 review: inside the bounded loop only the controller runs verify/done (as for subagents).
    assert _pre(root, "Bash", command=command) is None  # an interactive session may
    _loop(root)
    assert _denied(_pre(root, "Bash", command=command))
    (root / ".factory/runtime/active_task.json").unlink()
    monkeypatch.setenv("FACTORY_CLAUDE_CHILD", "1")  # the loop's Claude child, even without loop mode
    assert _denied(_pre(root, "Bash", command=command))
