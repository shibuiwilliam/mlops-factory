"""G13-S1, G13-S3: the OpenCode adapter against a fake CLI; no OS boundary, no run; the guide (ADR-0080).

OpenCode is not installed here (the person's decision of 2026-12-05), so the fake follows the documented and
1.x-series shapes only: `opencode run --format json` writes JSON lines with `text` and `step_finish` parts.
"""

from __future__ import annotations

import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.agents import adapter as ad
from mlops_factory.agents import opencode, render

ROOT = Path(__file__).resolve().parents[2]
SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["done"],
    "properties": {"done": {"type": "boolean"}, "note": {"type": "string"}},
}
FAKE = r"""
import json, os, subprocess, sys, time
mode, log = sys.argv[1], sys.argv[2]
args = sys.argv[3:]
if args[:1] == ["--version"]:
    print("opencode 1.0.0 (fake)"); sys.exit(0)
if args[:2] == ["run", "--help"]:
    usage = "opencode run [message..]"
    print(usage + "\n  --format  --model  --agent" if mode != "old_cli" else usage)
    sys.exit(0)
with open(log, "a") as fh:
    fh.write(json.dumps({"argv": args, "env": sorted(os.environ), "cwd": os.getcwd()}) + "\n")
answer = '{"done": true, "note": "ok"}'
if mode == "bad_json":
    answer = "I did it."
if mode == "schema_violation":
    answer = '{"done": "yes"}'
if mode == "sleep":
    time.sleep(60)
if mode.startswith("daemon:"):
    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", mode], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
events = [
    {"type": "step_start", "part": {"type": "step-start"}},
    {"type": "text", "part": {"type": "text", "text": "Here is the answer:\n" + answer}},
    {"type": "step_finish", "part": {"type": "step-finish", "cost": None if mode == "no_cost" else 0.0123,
     "tokens": {"input": 900, "output": 40, "reasoning": 5, "cache": {"read": 300, "write": 0}}}},
]
if mode == "odd_part":
    print(json.dumps({"part": "x"})); print(json.dumps({"type": "noise", "part": [1, 2]}))
if mode == "error":
    events.append({"type": "error", "error": {"name": "ProviderAuthError", "data": {"message": "no key"}}})
for ev in events:
    print(json.dumps(ev))
sys.exit(1 if mode == "error" else 0)
"""

HELD = ad.Boundary(prefix=(), env={}, holds=True)  # a stand-in for a verified boundary (G10 tests it)


def _fake(
    tmp: Path, mode: str, *, verified: bool = True, key_env: tuple[str, ...] = ()
) -> opencode.OpenCodeAdapter:
    d = tmp / f"fake-{uuid.uuid4().hex[:6]}"
    d.mkdir()
    (d / "fake.py").write_text(FAKE)
    shim = d / "opencode"
    shim.write_text(
        f'#!/bin/sh\nexec "{sys.executable}" -I "{d / "fake.py"}" "{mode}" "{d / "calls.jsonl"}" "$@"\n'
    )
    shim.chmod(0o755)
    root = tmp / "proj"
    for rel in opencode.HOOK_FILES:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text((ROOT / rel).read_text())
    if verified:
        (root / opencode.HOOK_RECORD).parent.mkdir(parents=True, exist_ok=True)
        rec = {"version": "opencode 1.0.0 (fake)", "refused": True, "hook_digest": opencode.hook_digest(root)}
        (root / opencode.HOOK_RECORD).write_text(json.dumps(rec))
    return opencode.OpenCodeAdapter(str(shim), root=root, key_env=key_env)


def _calls(a: opencode.OpenCodeAdapter) -> list[dict[str, Any]]:
    log = Path(a.executable).parent / "calls.jsonl"
    return [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []


def _call(**kw: Any) -> ad.AgentCall:
    return ad.AgentCall(prompt="do the task", output_schema=SCHEMA, **kw)


def _run(a: opencode.OpenCodeAdapter, **kw: Any) -> ad.AgentRunResult:
    return ad.run_agent(a, a.probe(), _call(**kw), tier="T2", boundary=HELD)


# ------------------------------------------------------------------ G13-S1 conformance


def test_a_normal_answer_is_read_and_checked(tmp_path: Path) -> None:
    r = _run(_fake(tmp_path, "ok"))
    assert r.ok and r.structured == {"done": True, "note": "ok"}, r.error
    assert r.usage == {
        "input_tokens": 900,
        "output_tokens": 40,
        "reasoning_tokens": 5,
        "cached_input_tokens": 300,
        "cache_write_tokens": 0,
    }
    assert r.cost_usd == pytest.approx(0.0123) and r.cost_source == "cli_estimate" and not r.cost_unknown


@pytest.mark.parametrize(
    ("mode", "error_class"),
    [("bad_json", "invalid_json"), ("schema_violation", "schema_violation"), ("error", "cli_error")],
)
def test_a_bad_answer_is_a_result_never_passed_on(tmp_path: Path, mode: str, error_class: str) -> None:
    r = _run(_fake(tmp_path, mode))
    assert not r.ok and r.error_class == error_class


def test_a_missing_cost_is_unknown(tmp_path: Path) -> None:
    r = _run(_fake(tmp_path, "no_cost"))
    assert r.ok and r.cost_unknown and r.cost_usd is None and r.cost_source == "unknown"


def test_a_timeout_stops_the_call(tmp_path: Path) -> None:
    t0 = time.monotonic()
    r = _run(_fake(tmp_path, "sleep"), timeout_seconds=1.5)
    assert time.monotonic() - t0 < 30 and r.error_class == "timeout"


def test_a_process_left_behind_is_reported(tmp_path: Path) -> None:
    r = _run(_fake(tmp_path, f"daemon:{uuid.uuid4().hex}"))
    assert r.ok and r.stray_pids


def test_a_cli_without_json_output_is_refused_before_it_runs(tmp_path: Path) -> None:
    a = _fake(tmp_path, "old_cli")
    r = ad.run_agent(a, a.probe(), _call(), tier="T2", boundary=HELD)
    assert r.error_class == "capability_missing" and _calls(a) == []


def test_the_call_gets_no_key_unless_a_person_chose_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(k, "x")
    a = _fake(tmp_path, "ok")
    _run(a)
    env = set(_calls(a)[0]["env"])
    assert not env & {"OPENAI_API_KEY", "ANTHROPIC_API_KEY", "AWS_SECRET_ACCESS_KEY"}
    assert {"FACTORY_AGENT_SESSION", "OPENCODE_DISABLE_CLAUDE_CODE", opencode.CALL_ENV} <= env
    b = _fake(tmp_path, "ok", key_env=("ANTHROPIC_API_KEY",))
    _run(b)
    env = set(_calls(b)[0]["env"])
    assert "ANTHROPIC_API_KEY" in env and "OPENAI_API_KEY" not in env


def test_the_prompt_follows_the_option_end_and_asks_for_the_schema(tmp_path: Path) -> None:
    a = _fake(tmp_path, "ok")
    call = ad.AgentCall(prompt="--help me", output_schema=SCHEMA)
    ad.run_agent(a, a.probe(), call, tier="T2", boundary=HELD)
    argv = _calls(a)[0]["argv"]
    assert argv[:3] == ["run", "--format", "json"] and argv[-2] == "--"
    assert argv[-1].startswith("--help me") and '"required":["done"]' in argv[-1]


# ------------------------------------------------------------------ G13-S1: no OS boundary, no run


@pytest.mark.parametrize("tier", ["T1", "T2", "T3"])
def test_without_a_verified_boundary_opencode_never_runs(tmp_path: Path, tier: ad.Tier) -> None:
    a = _fake(tmp_path, "ok")
    caps = a.probe()
    for boundary in (None, ad.Boundary(prefix=("/usr/bin/sandbox-exec",), env={}, holds=False)):
        r = ad.run_agent(a, caps, _call(), tier=tier, boundary=boundary)
        assert r.error_class == "capability_missing", (tier, boundary)
        for cap in ("network_block", "read_deny", "write_confinement"):
            assert cap in (r.error or "")
    assert _calls(a) == []


def test_without_a_recorded_plugin_canary_there_is_no_guard(tmp_path: Path) -> None:
    a = _fake(tmp_path, "ok", verified=False)
    caps = a.probe()
    assert "hook_guard" not in caps.capabilities
    r = ad.run_agent(a, caps, _call(), tier="T2", boundary=HELD)
    assert r.error_class == "capability_missing" and "hook_guard" in (r.error or "")


# ------------------------------------------------------------------ generated files


def test_the_plugin_and_the_config_are_generated() -> None:
    files = render.render(ROOT)
    assert files[opencode.PLUGIN_PATH] == opencode.PLUGIN
    config = json.loads(files["opencode.json"])
    assert config["share"] == "disabled"  # no session is published to a public link
    for path in (opencode.PLUGIN_PATH, "opencode.json"):
        assert (ROOT / path).read_text(encoding="utf-8") == files[path]


# ------------------------------------------------------------------ G13-S3 the guide


GUIDE = ROOT / "docs" / "user" / "guides" / "agents" / "opencode.md"


def test_the_guide_says_unverified_and_requires_the_boundary() -> None:
    text = GUIDE.read_text(encoding="utf-8")
    if not (ROOT / opencode.HOOK_RECORD).is_file():
        assert "未確認" in text
    for must in ("sandboxではない", "OSの境界", "real_opencode", "share", "導入していない"):
        assert must in text, must


# ------------------------------------------------------------------ G13 review


def test_a_changed_plugin_or_config_voids_the_canary(tmp_path: Path) -> None:
    a = _fake(tmp_path, "ok")
    assert "hook_guard" in a.probe().capabilities
    (tmp_path / "proj" / opencode.PLUGIN_PATH).write_text("export const FactoryGuard = async () => ({});\n")
    assert "hook_guard" not in a.probe().capabilities


def test_odd_event_parts_are_a_result_not_an_exception(tmp_path: Path) -> None:
    r = _run(_fake(tmp_path, "odd_part"))
    assert r.call_id is not None and r.ok  # the stray lines are skipped, the answer still read


def test_an_oversized_prompt_is_refused_before_anything_starts(tmp_path: Path) -> None:
    a = _fake(tmp_path, "ok")
    big = ad.AgentCall(prompt="x" * (opencode.MAX_PROMPT_BYTES + 1), output_schema=SCHEMA)
    r = ad.run_agent(a, a.probe(), big, tier="T2", boundary=HELD)
    assert r.error_class == "refused_request" and _calls(a) == []


def test_each_call_has_its_own_config_and_reports_what_it_ignores(tmp_path: Path) -> None:
    a = _fake(tmp_path, "ok")
    r = _run(a, allowed_tools=("shell",), permission_mode="plan")
    env = set(_calls(a)[0]["env"])
    assert {"XDG_CONFIG_HOME", "XDG_DATA_HOME", "FACTORY_GUARD_PYTHON"} <= env
    assert {"allowed_tools", "permission_mode", "--max-budget-usd"} <= set(r.unsupported_optional)
