"""G08: the agent adapter interface and the shared supervisor (ADR-0080, design 20 §3.3).

S1: one conformance suite, run for every adapter against its fake CLI (no service is contacted): a normal
answer, broken JSON, a schema violation, a timeout, a process left behind, and a CLI that lacks a required
flag. Claude Code's argv and child environment are the ones recorded before G08 (`GOLDEN_*`, from commit
30b51ed).

S2: a call that needs a capability the adapter lacks is refused with the reason, and nothing is started.

G12 and G13 add their adapters to `FAKES`; the suite is the same for every agent.
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil
import pytest

from mlops_factory.agents import adapter as ad
from mlops_factory.agents import supervisor
from mlops_factory.agents.claude_code_adapter import ClaudeCodeAdapter, capabilities_of
from mlops_factory.harness import claude_adapter as ca

SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["ok"],
    "properties": {"ok": {"type": "boolean"}, "summary": {"type": "string"}},
}


@dataclass(frozen=True)
class Fake:
    """How to put an adapter in front of its fake CLI: `make(tmp, mode)` returns the adapter."""

    name: str
    make: Callable[[Path, str], ad.AgentAdapter]


def _claude_shim(tmp: Path, mode: str) -> ad.AgentAdapter:
    p = tmp / f"claude-{mode.replace(':', '-')}"
    p.write_text(
        f'#!/bin/sh\nexec "{sys.executable}" -m mlops_factory.testing.fake_claude --fake-mode {mode} "$@"\n'
    )
    p.chmod(0o755)
    return ClaudeCodeAdapter(str(p))


FAKES = [Fake("claude_code", _claude_shim)]
# the fake mode of each conformance case, per adapter (an adapter's fake may name its modes differently)
MODES: dict[str, dict[str, str]] = {
    "claude_code": {
        "ok": "ok",
        "bad_json": "bad_json",
        "schema_violation": "schema_violation",
        "sleep": "sleep",
        "daemon": "daemon_exit_ok:{tag}",
        "old_cli": "old_cli",
        "error_exit": "error_exit",
    }
}


# A stand-in for a verified OS boundary: these tests check the process and the answer, not the boundary
# (tests/security/test_g10_agent_isolation.py does). Claude Code reaches T2 only under one.
HELD = ad.Boundary(prefix=(), env={}, holds=True)


def _call(**kw: Any) -> ad.AgentCall:
    return ad.AgentCall(prompt="do the task", output_schema=SCHEMA, **kw)


def _run(fake: Fake, tmp: Path, case: str, **kw: Any) -> ad.AgentRunResult:
    tag = uuid.uuid4().hex
    a = fake.make(tmp, MODES[fake.name][case].format(tag=tag))
    return ad.run_agent(a, a.probe(), _call(**kw), tier="T2", boundary=HELD)


ids = [f.name for f in FAKES]

# ------------------------------------------------------------------ S1 conformance


@pytest.mark.parametrize("fake", FAKES, ids=ids)
def test_a_normal_answer_is_validated(fake: Fake, tmp_path: Path) -> None:
    r = _run(fake, tmp_path, "ok")
    assert r.ok and r.error_class is None, r.error
    assert r.structured is not None and r.structured["ok"] is True
    assert r.agent == fake.name and r.version
    assert r.call_id and r.stray_pids == []
    assert r.exit_code == 0 and r.duration_seconds > 0


@pytest.mark.parametrize("fake", FAKES, ids=ids)
def test_broken_json_is_never_passed_on(fake: Fake, tmp_path: Path) -> None:
    r = _run(fake, tmp_path, "bad_json")
    assert not r.ok and r.error_class == "invalid_json" and r.structured is None
    assert r.cost_unknown and r.cost_source == "unknown"


@pytest.mark.parametrize("fake", FAKES, ids=ids)
def test_a_schema_violation_is_reported_not_passed_on(fake: Fake, tmp_path: Path) -> None:
    r = _run(fake, tmp_path, "schema_violation")
    assert not r.ok and r.error_class == "schema_violation"


@pytest.mark.parametrize("fake", FAKES, ids=ids)
def test_a_cli_error_is_a_result(fake: Fake, tmp_path: Path) -> None:
    r = _run(fake, tmp_path, "error_exit")
    assert not r.ok and r.error_class == "cli_error" and r.exit_code not in (0, None)


@pytest.mark.parametrize("fake", FAKES, ids=ids)
def test_a_timeout_stops_the_call_and_its_cost_is_unknown(fake: Fake, tmp_path: Path) -> None:
    t0 = time.monotonic()
    r = _run(fake, tmp_path, "sleep", timeout_seconds=1.5)
    assert time.monotonic() - t0 < 30
    assert not r.ok and r.error_class == "timeout" and r.cost_unknown and r.exit_code is None
    assert r.call_id is not None
    assert supervisor.live_call_processes(r.call_id, fake.make(tmp_path, "ok").call_env) == []


def _alive_with(marker: str) -> list[int]:
    out = []
    for p in psutil.process_iter(["cmdline"]):
        try:
            if marker in " ".join(p.info["cmdline"] or []):
                out.append(p.pid)
        except psutil.Error:
            continue
    return out


@pytest.mark.parametrize("fake", FAKES, ids=ids)
def test_a_process_left_behind_is_stopped_and_reported(fake: Fake, tmp_path: Path) -> None:
    tag = uuid.uuid4().hex
    a = fake.make(tmp_path, MODES[fake.name]["daemon"].format(tag=tag))
    r = ad.run_agent(a, a.probe(), _call(), tier="T2", boundary=HELD)
    assert r.ok, r.error
    assert r.stray_pids, "the leftover process was not reported"
    deadline = time.monotonic() + 10
    while _alive_with(tag) and time.monotonic() < deadline:
        time.sleep(0.2)
    assert _alive_with(tag) == []


@pytest.mark.parametrize("fake", FAKES, ids=ids)
def test_a_cli_without_a_required_flag_is_refused_before_it_runs(fake: Fake, tmp_path: Path) -> None:
    a = fake.make(tmp_path, MODES[fake.name]["old_cli"])
    caps = a.probe()
    assert "result_schema" not in caps.capabilities
    started: list[int] = []
    r = ad.run_agent(
        a, caps, _call(), tier="T2", boundary=HELD, on_start=lambda pid, _t, _c: started.append(pid)
    )
    assert not r.ok and r.error_class == "capability_missing" and "result_schema" in (r.error or "")
    assert started == []


@pytest.mark.parametrize("fake", FAKES, ids=ids)
def test_on_start_sees_the_child_and_a_failing_on_start_stops_it(fake: Fake, tmp_path: Path) -> None:
    a = fake.make(tmp_path, MODES[fake.name]["sleep"])
    seen: list[int] = []

    def fail(pid: int, _t: float, _c: str) -> None:
        seen.append(pid)
        raise RuntimeError("cannot record the child")

    with pytest.raises(RuntimeError):
        ad.run_agent(a, a.probe(), _call(timeout_seconds=30), tier="T2", boundary=HELD, on_start=fail)
    assert seen
    deadline = time.monotonic() + 10
    while psutil.pid_exists(seen[0]) and time.monotonic() < deadline:
        try:
            if psutil.Process(seen[0]).status() == psutil.STATUS_ZOMBIE:
                break
        except psutil.Error:
            break
        time.sleep(0.1)
    assert not psutil.pid_exists(seen[0]) or psutil.Process(seen[0]).status() == psutil.STATUS_ZOMBIE


# ------------------------------------------------------------------ S1: Claude Code's call is unchanged

ALL_FLAGS = frozenset(ca.REQUIRED_FLAGS + ca.OPTIONAL_FLAGS)
LOOP = {
    "allowed_tools": ("Read", "Write", "Edit", "MultiEdit", "Glob", "Grep", "Bash"),
    "permission_mode": "dontAsk",
    "max_budget_usd": 0.5,
    "max_turns": 12,
    "model": "sonnet",
    "settings_path": Path("/s/settings.json"),
    "append_system_prompt": "sys",
}
SCHEMA_ARG = '{"type":"object","required":["ok"],"properties":{"ok":{"type":"boolean"}}}'
GOLDEN_ARGV = {
    "minimal": (
        {},
        [
            "/bin/claude", "--print", "--output-format", "json", "--json-schema", SCHEMA_ARG,
            "--permission-mode", "dontAsk", "--max-budget-usd", "0.2500", "--no-session-persistence",
        ],
    ),
    "loop": (
        LOOP,
        [
            "/bin/claude", "--print", "--output-format", "json", "--json-schema", SCHEMA_ARG,
            "--permission-mode", "dontAsk", "--max-budget-usd", "0.5000", "--no-session-persistence",
            "--allowedTools", "Read,Write,Edit,MultiEdit,Glob,Grep,Bash", "--settings", "/s/settings.json",
            "--max-turns", "12", "--model", "sonnet", "--append-system-prompt", "sys",
        ],
    ),
    "proposer": (
        {"allowed_tools": (), "permission_mode": "plan", "max_budget_usd": 0.05},
        [
            "/bin/claude", "--print", "--output-format", "json", "--json-schema", SCHEMA_ARG,
            "--permission-mode", "plan", "--max-budget-usd", "0.0500", "--no-session-persistence",
        ],
    ),
}  # fmt: skip
# the child's environment names recorded before G08, from this parent environment
PARENT_ENV = {
    "PATH": "/usr/bin:/bin",
    "HOME": "/h",
    "LANG": "C",
    "AWS_SECRET_ACCESS_KEY": "x",
    "ANTHROPIC_API_KEY": "k",
    "OPENAI_API_KEY": "o",
    "GITHUB_TOKEN": "g",
    "FOO": "1",
    "SSH_AUTH_SOCK": "/s",
    "CLAUDE_CONFIG_DIR": "/c",
}
GOLDEN_ENV = [
    "ANTHROPIC_API_KEY",
    "CLAUDE_CONFIG_DIR",
    "FACTORY_AGENT_SESSION",
    "FACTORY_CLAUDE_CALL",
    "FACTORY_CLAUDE_CHILD",
    "HOME",
    "LANG",
    "PATH",
    "PYTHONDONTWRITEBYTECODE",
]
PLATFORM_ADDED = {"LC_CTYPE", "__CF_USER_TEXT_ENCODING"}  # macOS and Python add these in the child itself
SMALL_SCHEMA = {"type": "object", "required": ["ok"], "properties": {"ok": {"type": "boolean"}}}


@pytest.mark.parametrize("case", sorted(GOLDEN_ARGV))
def test_claude_code_argv_is_the_recorded_one(case: str) -> None:
    kw, golden = GOLDEN_ARGV[case]
    caps = capabilities_of("/bin/claude", "2.0.0 (Claude Code)", ALL_FLAGS)
    call = ad.AgentCall(prompt="p", output_schema=SMALL_SCHEMA, **kw)
    inv = ClaudeCodeAdapter("/bin/claude").build(caps, call, call_id="c1")
    assert inv.argv == golden
    assert inv.stdin == "p" and inv.unsupported_optional == []
    # and the module the loops call builds the same
    cli = ca.CliCapabilities("/bin/claude", "2.0.0 (Claude Code)", ALL_FLAGS)
    assert ca.build_argv(cli, ca.ClaudeRequest(prompt="p", output_schema=SMALL_SCHEMA, **kw)) == (golden, [])


def test_claude_code_without_max_turns_reports_it_unsupported() -> None:
    caps = capabilities_of("/bin/claude", "v", ALL_FLAGS - {"--max-turns"})
    inv = ClaudeCodeAdapter("/bin/claude").build(
        caps, ad.AgentCall(prompt="p", output_schema=SMALL_SCHEMA, **LOOP), call_id="c"
    )
    assert "--max-turns" not in inv.argv and inv.unsupported_optional == ["--max-turns"]


def _env_dump_shim(tmp: Path) -> tuple[Path, Path]:
    dump = tmp / "env.json"
    shim = tmp / "claude"
    shim.write_text(
        f"#!{sys.executable}\nimport json, os, sys\n"
        f'json.dump(sorted(os.environ), open("{dump}", "w"))\n'
        'sys.argv[1:1] = ["--fake-mode", "ok"]\n'
        "from mlops_factory.testing import fake_claude\n"
        "raise SystemExit(fake_claude.main(sys.argv[1:]))\n"
    )
    shim.chmod(0o755)
    return shim, dump


@pytest.mark.parametrize("path", ["adapter", "claude_adapter.run"])
def test_claude_code_child_environment_is_the_recorded_one(
    path: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shim, dump = _env_dump_shim(tmp_path)
    for k in list(os.environ):
        monkeypatch.delenv(k)
    for k, v in PARENT_ENV.items():
        monkeypatch.setenv(k, v)
    if path == "adapter":
        a = ClaudeCodeAdapter(str(shim))
        call = ad.AgentCall(prompt="p", output_schema={"type": "object"})
        r = ad.run_agent(a, a.probe(), call, tier="T2", boundary=HELD)
        assert r.ok, r.error
    else:
        res = ca.run(ca.probe(str(shim)), ca.ClaudeRequest(prompt="p", output_schema={"type": "object"}))
        assert res.ok, res.error
    names = sorted(set(json.loads(dump.read_text())) - PLATFORM_ADDED)
    assert names == GOLDEN_ENV


def test_the_adapter_and_the_module_agree_on_a_result(tmp_path: Path) -> None:
    fake = FAKES[0]
    a = fake.make(tmp_path, "ok")
    r = ad.run_agent(a, a.probe(), _call(max_turns=3), tier="T2", boundary=HELD)
    old = ca.run(
        ca.probe(a.executable), ca.ClaudeRequest(prompt="do the task", output_schema=SCHEMA, max_turns=3)
    )  # type: ignore[attr-defined]
    assert (r.ok, r.structured, r.cost_usd, r.cost_unknown, r.error_class) == (
        old.ok,
        old.structured,
        old.cost_usd,
        old.cost_unknown,
        old.error_class,
    )
    assert r.cost_source == ("unknown" if old.cost_unknown else "cli_estimate")


# ------------------------------------------------------------------ S2 capability refusal


class _NeverBuilt:
    name = "never"
    call_env = "FACTORY_NEVER_CALL"

    def probe(self, *, timeout: float = 30) -> ad.AgentCapabilities:
        return ad.AgentCapabilities(
            agent="never", version="0", executable="/bin/false", capabilities=frozenset({"result_schema"})
        )

    def build(self, caps: ad.AgentCapabilities, call: ad.AgentCall, *, call_id: str) -> ad.Invocation:
        raise AssertionError("a refused call must not be built")

    def parse(self, *_a: Any) -> ad.AgentRunResult:
        raise AssertionError("a refused call must not be read")


@pytest.mark.parametrize("tier", ["T1", "T2", "T3"])
def test_a_missing_capability_is_refused_with_the_reason(tier: ad.Tier) -> None:
    a = _NeverBuilt()
    caps = a.probe()
    started: list[int] = []
    r = ad.run_agent(a, caps, _call(), tier=tier, on_start=lambda pid, _t, _c: started.append(pid))
    assert not r.ok and r.error_class == "capability_missing" and started == []
    missing = sorted(ad.tier_requirements(tier) - {"result_schema"})
    assert r.error == f"never 0 lacks {', '.join(missing)} required for {tier}"
    assert r.call_id is None and r.structured is None


def test_a_call_can_require_more_than_its_tier() -> None:
    a = _NeverBuilt()
    caps = ad.AgentCapabilities(
        agent="never", version="0", executable="/bin/false", capabilities=ad.TIER_REQUIRES["T1"]
    )
    r = ad.run_agent(a, caps, _call(required=frozenset({"network_block"})), tier="T1")
    assert r.error_class == "capability_missing" and r.error == "never 0 lacks network_block required for T1"


def test_only_a_boundary_that_held_adds_its_capabilities() -> None:
    caps = capabilities_of("/bin/claude", "v", ALL_FLAGS)
    call = _call()
    assert ad.refusal(caps, call, "T2") is not None
    failed = ad.Boundary(prefix=("/usr/bin/sandbox-exec",), env={}, holds=False)
    assert "read_deny" in (ad.refusal(caps, call, "T2", failed) or "")
    assert ad.refusal(caps, call, "T2", HELD) is None
    assert ad.refusal(caps, call, "T3", HELD) is None


def test_claude_code_capabilities_follow_the_probe() -> None:
    full = capabilities_of("/bin/claude", "v", ALL_FLAGS)
    assert full.capabilities == frozenset(
        {"result_schema", "cost_cap", "usage_report", "hook_guard", "subagent_identity"}
    )
    # not claimed (G08 review): default tools stay without an allowlist, settings are additive, a hook that
    # times out lets the call run, and reads, writes and network are a boundary's to confine
    for cap in ("no_tools", "config_isolation", "hook_fail_closed", "read_deny", "write_confinement"):
        assert cap not in full.capabilities
    assert full.missing(ad.tier_requirements("T1")) == ["no_tools"]
    old = capabilities_of("/bin/claude", "v", frozenset({"--print", "--output-format"}))
    assert old.capabilities == frozenset({"usage_report"})


def test_t1_needs_a_per_call_cost_cap() -> None:
    assert "cost_cap" in ad.tier_requirements("T1")


def test_a_refused_build_is_a_result_not_a_process(tmp_path: Path) -> None:
    a = FAKES[0].make(tmp_path, "ok")
    caps = a.probe()
    r = ad.run_agent(a, caps, _call(permission_mode="bypassPermissions"), tier="T2", boundary=HELD)
    assert not r.ok and r.error_class == "refused_request" and r.call_id is None
    r = ad.run_agent(a, caps, _call(max_budget_usd=50), tier="T2", boundary=HELD)
    assert not r.ok and r.error_class == "refused_request"


def test_a_missing_cli_is_reported_by_probe(tmp_path: Path) -> None:
    with pytest.raises(ad.AdapterRefused) as exc:
        ClaudeCodeAdapter(str(tmp_path / "no-such-claude")).probe()
    assert exc.value.error_class == "cli_missing"


# ------------------------------------------------------------------ G08 review: inputs that must pass exactly


def test_whitespace_reaches_the_cli_and_comes_back_exactly() -> None:
    caps = capabilities_of("/bin/claude", "v", ALL_FLAGS)
    kw: dict[str, Any] = {
        "prompt": "  line1\n\n",
        "output_schema": {"type": "object", "properties": {"k": {"enum": [" x "]}}},
        "allowed_tools": (" Read",),
        "append_system_prompt": "sys rules\n",
        "model": " sonnet ",
    }
    inv = ClaudeCodeAdapter("/bin/claude").build(caps, ad.AgentCall(**kw), call_id="c")
    cli = ca.CliCapabilities("/bin/claude", "v", ALL_FLAGS)
    assert inv.argv == ca.build_argv(cli, ca.ClaudeRequest(**kw))[0] and inv.stdin == "  line1\n\n"
    r = ad.AgentRunResult(
        agent="a", version="v", ok=True, structured={"summary": "  hi \n"}, session_id=" s "
    )
    assert r.structured == {"summary": "  hi \n"} and r.session_id == " s "


def _answer_shim(tmp: Path, body: str) -> ClaudeCodeAdapter:
    out = tmp / "answer.json"
    out.write_text(body)
    shim = tmp / "claude"
    shim.write_text(
        f"#!{sys.executable}\nimport sys\n"
        "if '--version' in sys.argv or '--help' in sys.argv:\n"
        "    sys.argv[1:1] = ['--fake-mode', 'ok']\n"
        "    from mlops_factory.testing import fake_claude\n"
        "    raise SystemExit(fake_claude.main(sys.argv[1:]))\n"
        f"sys.stdin.read()\nprint(open({str(out)!r}).read())\n"
    )
    shim.chmod(0o755)
    return ClaudeCodeAdapter(str(shim))


@pytest.mark.parametrize("cost", ["1e400", "-1e400", str(10**400)], ids=["inf", "minus-inf", "huge-int"])
def test_a_cost_no_float_can_hold_is_unknown_not_an_exception(tmp_path: Path, cost: str) -> None:
    a = _answer_shim(tmp_path, '{"total_cost_usd": ' + cost + ', "structured_output": {"ok": true}}')
    r = ad.run_agent(a, a.probe(), _call(), tier="T2", boundary=HELD)
    assert r.ok and r.cost_unknown and r.cost_usd is None and r.cost_source == "unknown"
    assert r.call_id is not None


def test_an_answer_too_deep_to_hold_is_a_result_not_an_exception(tmp_path: Path) -> None:
    deep = '{"a": ' * 400 + "1" + "}" * 400
    body = '{"total_cost_usd": 0.01, "structured_output": {"ok": true, "x": ' + deep + "}}"
    a = _answer_shim(tmp_path, body)
    r = ad.run_agent(a, a.probe(), _call(), tier="T2", boundary=HELD)
    assert not r.ok and r.error_class == "invalid_json" and r.call_id is not None and r.cost_unknown


def test_the_experiment_loop_pins_the_supervisor() -> None:
    """G08 review: the proposer runs the adapter in-process; its supervision code must be pinned with it."""
    from mlops_factory.loops.experiment import workspace

    assert "agents/supervisor.py" in workspace.IN_PROCESS_CODE
    assert "harness/claude_adapter.py" in workspace.IN_PROCESS_CODE
