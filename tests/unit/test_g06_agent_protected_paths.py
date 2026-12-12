"""G06-S1: other agents' instruction and settings files, and the guard, adapter and plugin code, cannot be
rewritten by the dev loop or by a parallel implementer, and they are part of the source snapshot (ADR-0080,
design 20 §3.1).

- dev loop: the files are pinned at the loop's start (a change stops it in `waiting_human`), and a task whose
  allowed paths may touch them cannot run in the loop (`protected_overlap`);
- parallel implementers: the paths are shared integration files (only the orchestrator writes them), so a
  claim never includes them and a subagent's write is refused even when its task lists them;
- snapshot: the files are source; an agent home inside the project keeps its login and session logs out.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mlops_factory.contracts.tasks import TaskSpec
from mlops_factory.harness import parallel
from mlops_factory.harness.tasks import load_task
from mlops_factory.loops import protected
from mlops_factory.snapshot import take_snapshot

ROOT = Path(__file__).resolve().parents[2]
CLAIM = "uv run factory task claim {} --owner {}"
# (path, protected group) for each file kind the task names
AGENT_FILES = {
    "AGENTS.md": "prompts",
    "AGENTS.override.md": "prompts",
    ".agents/skills/factory/SKILL.md": "prompts",
    ".codex/config.toml": "hooks",
    ".codex/hooks.json": "hooks",
    ".codex/rules/factory.rules": "hooks",
    ".opencode/plugins/factory-guard.ts": "hooks",
    ".opencode/agents/reviewer.md": "hooks",
    "opencode.json": "hooks",
    "opencode.jsonc": "hooks",
    "src/mlops_factory/agents/__init__.py": "hooks",
    "src/mlops_factory/agents/guard.py": "hooks",
    "src/mlops_factory/plugins/host.py": "hooks",
    "plugins/toy/plugin.py": "hooks",
    "src/mlops_factory/ports/agent.py": "harness",
}
# shared (orchestrator-only) paths a parallel implementer can never write
SHARED = sorted(AGENT_FILES)


def _tree(root: Path) -> Path:
    for rel in AGENT_FILES:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# {rel}\n", encoding="utf-8")
    return root


def _spec(task_id: str, allowed: list[str]) -> TaskSpec:
    """A copy of G06's definition with another id and allowed paths (the paths are what the claim reads)."""
    base = load_task(ROOT, "G06")
    return base.model_copy(update={"id": task_id, "status": "todo", "allowed_paths": allowed})


# ------------------------------------------------------------------ dev loop


def test_the_loop_pins_every_agent_file_in_its_group(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    pinned = protected.capture(root)
    for rel, group in AGENT_FILES.items():
        assert rel in pinned[group], (rel, group, sorted(pinned[group]))


@pytest.mark.parametrize("rel", sorted(AGENT_FILES))
def test_a_changed_agent_file_stops_the_loop(tmp_path: Path, rel: str) -> None:
    root = _tree(tmp_path)
    before = protected.capture(root)
    (root / rel).write_text("# weakened\n", encoding="utf-8")
    diff = protected.changed(before, protected.capture(root))
    assert rel in diff.get(AGENT_FILES[rel], []), diff


def test_a_new_agent_file_stops_the_loop(tmp_path: Path) -> None:
    """A loop that creates the instruction or settings file of another agent changes a protected group."""
    before = protected.capture(tmp_path)
    for rel in ("AGENTS.md", ".codex/hooks.json", "opencode.json", ".opencode/plugins/x.ts"):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x\n", encoding="utf-8")
    diff = protected.changed(before, protected.capture(tmp_path))
    flat = {r for files in diff.values() for r in files}
    assert {"AGENTS.md", ".codex/hooks.json", "opencode.json", ".opencode/plugins/x.ts"} <= flat


@pytest.mark.parametrize(
    "allowed",
    [
        ["AGENTS.md"],
        [".codex/**"],
        [".codex/hooks.json"],
        [".opencode/plugins/guard.ts"],
        ["opencode.json"],
        [".agents/skills/x/SKILL.md"],
        ["src/mlops_factory/agents/**"],
        ["src/mlops_factory/agents/codex.py"],
        ["src/mlops_factory/plugins/host.py"],
        ["plugins/**"],
        ["src/mlops_factory/ports/agent.py"],
        ["src/**"],
    ],
)
def test_a_task_that_may_touch_agent_files_cannot_run_in_the_loop(tmp_path: Path, allowed: list[str]) -> None:
    assert protected.protected_overlap(tmp_path, allowed), allowed


def test_an_unrelated_task_still_runs_in_the_loop(tmp_path: Path) -> None:
    assert protected.protected_overlap(tmp_path, ["src/mlops_factory/cases/anomaly_demo/features.py"]) == []


# ------------------------------------------------------------------ parallel implementers


@pytest.mark.parametrize("rel", SHARED)
def test_agent_files_are_shared_integration_files(rel: str) -> None:
    from mlops_factory.pathrules import match_any

    assert match_any(rel, parallel.SHARED_PATHS), rel


def test_a_claim_never_includes_agent_files(tmp_path: Path) -> None:
    spec = _spec("G99", [*SHARED, ".codex/**", "src/mlops_factory/agents/**", "tests/unit/test_g99.py"])
    record = parallel.claim(tmp_path, spec, "impl-g99")
    assert record["paths"] == ["tests/unit/test_g99.py"]


@pytest.mark.parametrize("rel", SHARED)
def test_a_subagent_write_is_refused_even_when_its_task_lists_the_file(tmp_path: Path, rel: str) -> None:
    spec = _spec("G98", [rel, "tests/unit/test_g98.py"])
    parallel.claim(tmp_path, spec, "impl-g98")
    assert parallel.bind_after_claim(tmp_path, "agent-1", CLAIM.format("G98", "impl-g98")) == "G98"
    # the claim file names only the task's own test file, and the shared one is refused by name
    why = parallel.subagent_write_decision(tmp_path, "agent-1", "factory-implementer", rel)
    assert why is not None and "shared integration file" in why, why
    # its own file stays writable (the refusal is about the path, not the claim)
    own = "tests/unit/test_g98.py"
    assert parallel.subagent_write_decision(tmp_path, "agent-1", "factory-implementer", own) is None


def test_the_hook_refuses_a_subagent_write_to_an_agent_file(tmp_path: Path) -> None:
    from mlops_factory.harness.hooks import pre_tool_use

    spec = _spec("G97", ["tests/unit/test_g97.py"])
    parallel.claim(tmp_path, spec, "impl-g97")
    parallel.bind_after_claim(tmp_path, "agent-2", CLAIM.format("G97", "impl-g97"))
    for rel in ("AGENTS.md", ".codex/hooks.json", "src/mlops_factory/agents/guard.py"):
        out = pre_tool_use(
            {
                "tool_name": "Write",
                "tool_input": {"file_path": str(tmp_path / rel), "content": "x"},
                "cwd": str(tmp_path),
                "agent_id": "agent-2",
                "agent_type": "factory-implementer",
            },
            tmp_path,
        )
        assert out is not None
        text = json.dumps(out)
        assert "deny" in text and "shared integration file" in text, text


# ------------------------------------------------------------------ snapshot


def test_agent_files_are_in_the_source_snapshot(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    snap = take_snapshot(root)
    files = {f["path"] for f in snap.files}
    for rel in AGENT_FILES:
        assert rel in files, rel


def test_an_agent_home_inside_the_project_keeps_its_login_and_logs_out(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    secret = {".codex/auth.json": "secret", ".opencode/auth.json": "secret"}
    runtime = {
        ".codex/sessions/2026/12/05/rollout.jsonl": "runtime-state",
        ".codex/archived_sessions/a.jsonl": "runtime-state",
        ".codex/log/codex-tui.log": "runtime-state",
        ".codex/history.jsonl": "runtime-state",
    }
    for rel in (*secret, *runtime):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("not source\n", encoding="utf-8")
    snap = take_snapshot(root)
    files = {f["path"] for f in snap.files}
    excluded = {e["path"]: e["reason"] for e in snap.excluded}
    for rel, reason in {**secret, **runtime}.items():
        assert rel not in files, rel
        assert excluded.get(rel) == reason, (rel, excluded.get(rel))
    assert ".codex/config.toml" in files  # the project's own settings stay


def test_the_loop_does_not_pin_an_agent_login_or_session_logs(tmp_path: Path) -> None:
    """G06 review: with CODEX_HOME inside the project every call would change a pinned file."""
    root = _tree(tmp_path)
    before = protected.capture(root)
    for rel in (
        ".codex/auth.json",
        ".codex/sessions/2026/r.jsonl",
        ".codex/log/x.log",
        ".codex/history.jsonl",
    ):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("runtime\n", encoding="utf-8")
    assert protected.changed(before, protected.capture(root)) == {}
    (root / ".codex/config.toml").write_text("changed\n", encoding="utf-8")
    assert ".codex/config.toml" in protected.changed(before, protected.capture(root))["hooks"]


def test_the_guard_refuses_reading_an_agent_login(tmp_path: Path) -> None:
    from mlops_factory.agents import claude_code, guard

    for rel in (".codex/auth.json", "sub/.opencode/auth.json"):
        req = claude_code.to_guard(
            {"tool_name": "Read", "tool_input": {"file_path": rel}, "cwd": str(tmp_path)}
        )
        d = guard.decide(req, guard.GuardContext(root=tmp_path))
        assert d.denied and "secret" in (d.reason or ""), rel
