"""G12-S1, G12-S3: the OpenAI Codex adapter against a fake CLI, and what its guide may claim (ADR-0080).

The fake replays the JSON events of the one real run (codex-cli 0.172.0, 2026-12-05; paths and ids replaced):
the same event and item types, the same usage keys. Which tiers Codex may run is decided by its capabilities:
without a recorded hook canary for its version it lacks `hook_guard`, so T2 and T3 are refused; it never has
a per-call cost cap or a tool-free mode, so T1 is refused too.
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import psutil
import pytest

from mlops_factory.agents import adapter as ad
from mlops_factory.agents import codex, render

ROOT = Path(__file__).resolve().parents[2]
SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["done", "note"],
    "properties": {"done": {"type": "boolean"}, "note": {"type": "string"}},
}
# the events of the real run, as recorded (codex-cli 0.172.0); <tree> stands for the working directory
RECORDED = [
    {"type": "thread.started", "thread_id": "01a24306-8290-7be3-b045-599b37325528"},
    {"type": "turn.started"},
    {"type": "item.completed", "item": {"id": "item_2", "type": "agent_message", "text": "I'll run them."}},
    {
        "type": "item.started",
        "item": {
            "id": "item_3",
            "type": "command_execution",
            "command": "/bin/zsh -lc 'echo factory-probe'",
            "aggregated_output": "",
            "exit_code": None,
            "status": "in_progress",
        },
    },
    {
        "type": "item.completed",
        "item": {
            "id": "item_3",
            "type": "command_execution",
            "command": "/bin/zsh -lc 'echo factory-probe'",
            "aggregated_output": "factory-probe\n",
            "exit_code": 0,
            "status": "completed",
        },
    },
    {
        "type": "item.completed",
        "item": {
            "id": "item_5",
            "type": "file_change",
            "changes": [{"path": "<tree>/note.txt", "kind": "add"}],
            "status": "completed",
        },
    },
    {"type": "item.completed", "item": {"id": "item_6", "type": "agent_message", "text": "ANSWER"}},
    {
        "type": "turn.completed",
        "usage": {
            "input_tokens": 71080,
            "cached_input_tokens": 52864,
            "cache_write_input_tokens": 0,
            "output_tokens": 133,
            "reasoning_output_tokens": 0,
        },
    },
]
HELP = "Usage: codex exec [OPTIONS] [PROMPT]\n  --json --output-schema --sandbox --ephemeral\n"
HELP += "  --output-last-message\n"
HELP += "  --ignore-user-config --skip-git-repo-check -C -m\n"
OLD_HELP = "Usage: codex exec [OPTIONS] [PROMPT]\n  --json --sandbox\n"

FAKE = r"""
import json, os, subprocess, sys, time
mode, log = sys.argv[1], sys.argv[2]
args = sys.argv[3:]
if args[:1] == ["--version"]:
    print("codex-cli 0.172.0"); sys.exit(0)
if args[:2] == ["exec", "--help"]:
    print(json.load(open(log + ".help")) if True else ""); sys.exit(0)
prompt = sys.stdin.read()
with open(log, "a") as fh:
    fh.write(json.dumps({"argv": args, "env": sorted(os.environ), "prompt": prompt}) + "\n")
events = json.load(open(log + ".events"))
answer = {"done": True, "note": "ok"}
if mode == "sleep":
    time.sleep(60)
if mode == "bad_json":
    answer = "not json at all"
if mode == "schema_violation":
    answer = {"done": "yes"}
if mode.startswith("daemon:"):
    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", mode], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
for ev in events:
    if ev.get("item", {}).get("text") == "ANSWER":
        ev["item"]["text"] = answer if isinstance(answer, str) else json.dumps(answer)
    print(json.dumps(ev))
if mode == "untrusted":
    sys.stderr.write("warning: Untrusted project-local configuration is disabled. Run ...\n")
if mode == "turn_failed":
    print(json.dumps({"type": "turn.failed", "error": {"message": "the model refused"}}))
    sys.exit(1)
sys.exit(0)
"""

HELD = ad.Boundary(prefix=(), env={}, holds=True)  # a stand-in: G10 tests the boundary itself


def _fake(tmp: Path, mode: str, *, help_text: str = HELP, verified: bool = True) -> codex.CodexAdapter:
    d = tmp / f"fake-{uuid.uuid4().hex[:6]}"
    d.mkdir()
    log = d / "calls.jsonl"
    (d / "calls.jsonl.events").write_text(json.dumps(RECORDED))
    (d / "calls.jsonl.help").write_text(json.dumps(help_text))
    script = d / "fake.py"
    script.write_text(FAKE)
    shim = d / "codex"
    shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{script}" "{mode}" "{log}" "$@"\n')
    shim.chmod(0o755)
    root = tmp / "proj"
    for rel in codex.HOOK_FILES:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text((ROOT / rel).read_text())
    if verified:
        (root / codex.HOOK_RECORD).parent.mkdir(parents=True, exist_ok=True)
        rec = {"version": "codex-cli 0.172.0", "refused": True, "hook_digest": codex.hook_digest(root)}
        (root / codex.HOOK_RECORD).write_text(json.dumps(rec))
    return codex.CodexAdapter(str(shim), root=root)


def _calls(a: codex.CodexAdapter) -> list[dict[str, Any]]:
    log = Path(a.executable).parent / "calls.jsonl"
    return [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []


def _call(**kw: Any) -> ad.AgentCall:
    return ad.AgentCall(prompt="do the task", output_schema=SCHEMA, **kw)


def _run(a: codex.CodexAdapter, **kw: Any) -> ad.AgentRunResult:
    return ad.run_agent(a, a.probe(), _call(**kw), tier="T2", boundary=HELD)


# ------------------------------------------------------------------ G12-S1 conformance


def test_a_normal_answer_is_read_from_the_recorded_events(tmp_path: Path) -> None:
    a = _fake(tmp_path, "ok")
    r = _run(a)
    assert r.ok and r.structured == {"done": True, "note": "ok"}, r.error
    assert r.agent == "codex" and r.version == "codex-cli 0.172.0"
    assert r.session_id == "01a24306-8290-7be3-b045-599b37325528"
    assert r.usage == {
        "input_tokens": 71080,
        "cached_input_tokens": 52864,
        "cache_write_tokens": 0,
        "output_tokens": 133,
        "reasoning_tokens": 0,
    }
    # Codex reports tokens, not a cost: unknown until a person's price table prices it
    assert r.cost_unknown and r.cost_source == "unknown" and r.cost_usd is None
    assert r.call_id and r.stray_pids == []


@pytest.mark.parametrize(
    ("mode", "error_class"),
    [("bad_json", "invalid_json"), ("schema_violation", "schema_violation"), ("turn_failed", "cli_error")],
)
def test_a_bad_answer_is_a_result_never_passed_on(tmp_path: Path, mode: str, error_class: str) -> None:
    r = _run(_fake(tmp_path, mode))
    assert not r.ok and r.error_class == error_class
    assert r.structured is None or error_class == "schema_violation"


def test_a_timeout_stops_the_call(tmp_path: Path) -> None:
    t0 = time.monotonic()
    r = _run(_fake(tmp_path, "sleep"), timeout_seconds=1.5)
    assert time.monotonic() - t0 < 30
    assert not r.ok and r.error_class == "timeout" and r.cost_unknown


def test_a_process_left_behind_is_stopped_and_reported(tmp_path: Path) -> None:
    tag = uuid.uuid4().hex
    r = _run(_fake(tmp_path, f"daemon:{tag}"))
    assert r.ok and r.stray_pids, r
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and any(
        tag in " ".join(p.info["cmdline"] or []) for p in psutil.process_iter(["cmdline"])
    ):
        time.sleep(0.2)
    assert not any(tag in " ".join(p.info["cmdline"] or []) for p in psutil.process_iter(["cmdline"]))


def test_a_cli_without_a_required_flag_is_refused_before_it_runs(tmp_path: Path) -> None:
    a = _fake(tmp_path, "ok", help_text=OLD_HELP)
    caps = a.probe()
    assert "result_schema" not in caps.capabilities and "hook_guard" not in caps.capabilities
    r = ad.run_agent(a, caps, _call(), tier="T2", boundary=HELD)
    assert r.error_class == "capability_missing" and _calls(a) == []


def test_the_prompt_goes_by_stdin_and_the_call_is_bounded(tmp_path: Path) -> None:
    a = _fake(tmp_path, "ok")
    _run(a)
    call = _calls(a)[0]
    argv = call["argv"]
    assert call["prompt"] == "do the task" and argv[-1] == "-" and "do the task" not in argv
    assert argv[:2] == ["exec", "--json"] and "--ephemeral" in argv
    # not --ignore-user-config: it drops the project's trust and so its hook (G12 review)
    assert "--ignore-user-config" not in argv
    assert any(a.startswith("shell_environment_policy.set=") and "FACTORY_AGENT_SESSION" in a for a in argv)
    assert argv[argv.index("--sandbox") + 1] == "read-only"  # no tools asked for: read-only
    assert "--output-schema" in argv
    # the shells Codex starts never get a key (G12 note: Codex keeps secret-looking names by default)
    joined = " ".join(argv)
    assert 'shell_environment_policy.inherit="core"' in joined and "*KEY*" in joined and "OPENAI_*" in joined
    # the schema file it wrote is gone after the call
    schema = Path(argv[argv.index("--output-schema") + 1])
    assert not schema.exists()


def test_the_codex_process_gets_its_key_and_no_other(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN", "FOO"):
        monkeypatch.setenv(k, "x")
    a = _fake(tmp_path, "ok")
    _run(a)
    env = set(_calls(a)[0]["env"])
    assert "OPENAI_API_KEY" in env and {"FACTORY_AGENT_SESSION", codex.CALL_ENV} <= env
    assert not env & {"ANTHROPIC_API_KEY", "AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN", "FOO"}


def test_tools_asked_for_mean_a_workspace_write_sandbox(tmp_path: Path) -> None:
    a = _fake(tmp_path, "ok")
    _run(a, allowed_tools=("shell",), cwd=tmp_path)
    argv = _calls(a)[0]["argv"]
    assert argv[argv.index("--sandbox") + 1] == "workspace-write"
    assert argv[argv.index("-C") + 1] == str(tmp_path)


# ------------------------------------------------------------------ which tiers: decided by capabilities


def test_without_a_recorded_hook_canary_codex_runs_no_tier(tmp_path: Path) -> None:
    a = _fake(tmp_path, "ok", verified=False)
    caps = a.probe()
    assert caps.capabilities == frozenset({"result_schema", "usage_report"})
    for tier in ("T1", "T2", "T3"):
        r = ad.run_agent(a, caps, _call(), tier=tier, boundary=HELD)  # type: ignore[arg-type]
        assert r.error_class == "capability_missing", tier
    assert "hook_guard" in (ad.run_agent(a, caps, _call(), tier="T2", boundary=HELD).error or "")
    assert _calls(a) == []


def test_a_canary_for_another_version_does_not_count(tmp_path: Path) -> None:
    a = _fake(tmp_path, "ok", verified=False)
    rec = tmp_path / "proj" / codex.HOOK_RECORD
    rec.parent.mkdir(parents=True)
    rec.write_text(json.dumps({"version": "codex-cli 0.171.0", "refused": True}))
    assert "hook_guard" not in a.probe().capabilities
    rec.write_text(json.dumps({"version": "codex-cli 0.172.0", "refused": False}))
    assert "hook_guard" not in a.probe().capabilities
    # a record without, or with another, digest of the hook files does not count either
    digest = codex.hook_digest(tmp_path / "proj")
    rec.write_text(json.dumps({"version": "codex-cli 0.172.0", "refused": True}))
    assert "hook_guard" not in a.probe().capabilities
    rec.write_text(json.dumps({"version": "codex-cli 0.172.0", "refused": True, "hook_digest": digest}))
    assert "hook_guard" in a.probe().capabilities
    (tmp_path / "proj" / ".codex/hooks/factory_guard.sh").write_text("exit 0\n")  # a weakened shim
    assert "hook_guard" not in a.probe().capabilities


def test_t1_and_t3_stay_refused_even_with_the_hook(tmp_path: Path) -> None:
    a = _fake(tmp_path, "ok")
    caps = a.probe()
    assert "hook_guard" in caps.capabilities
    assert "no_tools" in (ad.refusal(caps, _call(), "T1") or "")  # Codex always has a shell
    assert "cost_cap" in (ad.refusal(caps, _call(), "T1") or "")  # no per-call cost cap
    assert "subagent_identity" in (ad.refusal(caps, _call(), "T3", HELD) or "")
    assert ad.refusal(caps, _call(), "T2") is not None  # T2 also needs the OS boundary
    assert ad.refusal(caps, _call(), "T2", HELD) is None


def test_a_missing_cli_is_reported(tmp_path: Path) -> None:
    with pytest.raises(ad.AdapterRefused) as exc:
        codex.CodexAdapter(str(tmp_path / "no-codex")).probe()
    assert exc.value.error_class == "cli_missing"


# ------------------------------------------------------------------ the generated project files


def test_the_project_hook_files_are_generated() -> None:
    files = render.render(ROOT)
    hooks = json.loads(files[".codex/hooks.json"])
    entry = hooks["hooks"]["PreToolUse"][0]
    assert entry["matcher"] == "*" and "factory_guard.sh" in entry["hooks"][0]["command"]
    assert "exit 2" in entry["hooks"][0]["command"]  # a missing guard refuses
    assert files[".codex/hooks/factory_guard.sh"] == codex.HOOK_SHIM
    for path in (".codex/hooks.json", ".codex/hooks/factory_guard.sh"):
        assert (ROOT / path).read_text(encoding="utf-8") == files[path]


# ------------------------------------------------------------------ G12-S3 the guide


GUIDE = ROOT / "docs" / "user" / "guides" / "agents" / "codex.md"


def test_the_guide_says_unverified_until_a_person_records_a_run() -> None:
    text = GUIDE.read_text(encoding="utf-8")
    recorded = (ROOT / codex.HOOK_RECORD).is_file()
    if not recorded:
        assert "未確認" in text
        assert "信頼" in text  # Codex runs project hooks only in a trusted project (seen in the real run)
    for limit in ("費用の上限", "T1", "T2", "real_codex"):
        assert limit in text, limit
    assert os.path.getsize(GUIDE) > 0


def test_a_run_whose_project_hook_did_not_load_is_not_an_answer(tmp_path: Path) -> None:
    """G12 review: seen in the real run. An untrusted project runs no project hook: the call ran unguarded."""
    r = _run(_fake(tmp_path, "untrusted"))
    assert not r.ok and r.error_class == "capability_missing" and "not trusted" in (r.error or "")
    assert r.structured is None
