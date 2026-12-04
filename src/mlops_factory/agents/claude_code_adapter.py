"""Claude Code behind the agent adapter interface (G08, design 20 §3.3).

The same argv, environment and result reading as `harness/claude_adapter.py`, which stays the module the
loops call (ADR-0080 decision 6). Kept apart from the hook translator (`agents.claude_code`) so that the hook,
which runs on every tool call, imports only the guard.
"""

from __future__ import annotations

from typing import Any

from mlops_factory.agents.adapter import (
    AdapterRefused,
    AgentCall,
    AgentCapabilities,
    AgentRunResult,
    Capability,
    Invocation,
)
from mlops_factory.agents.claude_code import AGENT
from mlops_factory.agents.supervisor import Supervised


class ClaudeCodeAdapter:
    """Claude Code behind the agent-neutral interface: the same argv, environment and result reading as
    `harness/claude_adapter.py` (which stays the module the loops call: ADR-0080 decision 6)."""

    name = AGENT
    call_env = "FACTORY_CLAUDE_CALL"

    def __init__(self, executable: str = "claude") -> None:
        self.executable = executable

    def probe(self, *, timeout: float = 30) -> AgentCapabilities:
        from mlops_factory.harness import claude_adapter as ca

        try:
            cli = ca.probe(self.executable, timeout=timeout)
        except ca.AdapterError as exc:
            raise AdapterRefused(
                "cli_missing" if str(exc).startswith("cli_missing") else "cli_incompatible", str(exc)
            ) from exc
        return capabilities_of(cli.executable, cli.version, cli.flags)

    def build(self, caps: AgentCapabilities, call: AgentCall, *, call_id: str) -> Invocation:
        from mlops_factory.harness import claude_adapter as ca

        cli = ca.CliCapabilities(caps.executable, caps.version, caps.flags)
        try:
            argv, unsupported = ca.build_argv(cli, _request(call))
        except ca.AdapterError as exc:
            refused = str(exc).startswith("refused_request")
            raise AdapterRefused("refused_request" if refused else "cli_incompatible", str(exc)) from exc
        return Invocation(argv, ca.child_env(call_id), call.prompt, call.cwd, unsupported)

    def parse(
        self, caps: AgentCapabilities, call: AgentCall, inv: Invocation, done: Supervised
    ) -> AgentRunResult:
        from mlops_factory.harness import claude_adapter as ca

        r = ca.parse(done, _request(call), list(inv.unsupported_optional), list(inv.argv))
        return AgentRunResult(
            agent=AGENT,
            version=caps.version,
            ok=r.ok,
            structured=r.structured,
            cost_usd=r.cost_usd,
            cost_unknown=r.cost_unknown,
            cost_source="unknown" if r.cost_unknown else "cli_estimate",
            usage=_usage(done.stdout) if not done.timed_out else None,
            num_turns=r.num_turns if isinstance(r.num_turns, int) else None,
            session_id=r.session_id if isinstance(r.session_id, str) else None,
            error_class=r.error_class,
            error=r.error,
            duration_seconds=r.duration_seconds,
            exit_code=r.exit_code,
            argv=r.argv,
            unsupported_optional=r.unsupported_optional,
        )


# What Claude Code itself offers (design 20 §2; ADR-0080). From the probe: a schema-checked result, the CLI's
# cost cap (an estimate) and its usage report. By its documentation: PreToolUse hooks that can refuse a call
# (the guard), and the subagent id on a subagent's tool calls. NOT claimed (G08 review): `no_tools` (with no
# allowlist the CLI keeps its default tools), `config_isolation` (`--settings` adds to the user's settings),
# `hook_fail_closed` (a hook that times out lets the call run), and the boundary's read/write/network limits,
# which only a verified OS boundary adds (agents.adapter.BOUNDARY_CAPABILITIES).
_BY_FLAGS: dict[Capability, tuple[str, ...]] = {
    "result_schema": ("--output-format", "--json-schema"),
    "cost_cap": ("--max-budget-usd",),
    "usage_report": ("--output-format",),
}
_DOCUMENTED: frozenset[Capability] = frozenset({"hook_guard", "subagent_identity"})


def capabilities_of(executable: str, version: str, flags: frozenset[str]) -> AgentCapabilities:
    from mlops_factory.harness.claude_adapter import REQUIRED_FLAGS

    have = {cap for cap, needs in _BY_FLAGS.items() if all(f in flags for f in needs)}
    if all(f in flags for f in REQUIRED_FLAGS):
        have |= _DOCUMENTED
    return AgentCapabilities(
        agent=AGENT, version=version, executable=executable, capabilities=frozenset(have), flags=flags
    )


def _request(call: AgentCall) -> Any:
    from mlops_factory.harness.claude_adapter import ClaudeRequest

    return ClaudeRequest(
        prompt=call.prompt,
        output_schema=dict(call.output_schema),
        allowed_tools=tuple(call.allowed_tools),
        permission_mode=call.permission_mode,
        max_budget_usd=call.max_budget_usd,
        timeout_seconds=call.timeout_seconds,
        max_turns=call.max_turns,
        model=call.model,
        settings_path=call.settings_path,
        cwd=call.cwd,
        append_system_prompt=call.append_system_prompt,
    )


# Claude Code's `usage` keys -> the usage record's token fields (agents/usage.py)
USAGE_KEYS = {
    "input_tokens": "input_tokens",
    "cache_read_input_tokens": "cached_input_tokens",
    "cache_creation_input_tokens": "cache_write_tokens",
    "output_tokens": "output_tokens",
}


def _usage(stdout: str) -> dict[str, int] | None:
    """Token counts of Claude Code's JSON result (`usage`), in the usage record's names, when it reports
    them."""
    import json

    try:
        data = json.loads(stdout)
    except ValueError:
        return None
    usage = data.get("usage") if isinstance(data, dict) else None
    if not isinstance(usage, dict):
        return None
    out: dict[str, int] = {}
    for key, v in usage.items():
        name = USAGE_KEYS.get(key, f"other:{key}")
        if isinstance(v, dict):  # e.g. server_tool_use: {web_search_requests: n} (billed apart from tokens)
            v = sum(x for x in v.values() if isinstance(x, int) and not isinstance(x, bool) and x > 0)
            if not v:
                continue
        if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
            out[name] = v  # an unknown kind stays visible, so a price table can never leave it out
    return out if out else None
