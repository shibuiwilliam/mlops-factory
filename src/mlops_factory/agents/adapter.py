"""The agent adapter interface: declare capabilities, build one call, read its result (G08, design 20 §3.3).

An adapter knows one coding agent's CLI: `probe` reads what the installed version offers
(`AgentCapabilities`), `build` turns an agent-neutral `AgentCall` into argv, environment and stdin, and
`parse` reads what the supervised process produced (`supervisor.Supervised`) into an `AgentRunResult`.
`run_agent` is the one path that starts an agent: it refuses, with the reason and without starting anything, a
call whose required capabilities the adapter lacks (G08-S2), and runs every other call under the shared
supervisor (process group, timeout, call id, stray processes).

Capabilities are what the agent's CLI offers by its documentation and probe. They are not guarantees: the
guarantees are what the controller and an OS boundary enforce (design 20 §1). A tier lists the capabilities it
needs from the adapter; T2 and T3 also need the controller's own conditions (operator authentication, guard,
work tree, OS boundary: G05, G07, G10), which `run_agent` does not check.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from pydantic import ConfigDict, Field, JsonValue, ValidationError

from mlops_factory.agents import supervisor
from mlops_factory.contracts.base import FactoryModel, NonNegFloat, PosInt

Capability = Literal[
    "result_schema",  # the final answer is checked against a JSON Schema the call gives
    "no_tools",  # the call can run with no tools at all (a proposal from an empty directory)
    "cost_cap",  # the CLI stops a call at a cost limit (its own estimate, not billing)
    "usage_report",  # the CLI reports tokens (and maybe cost) per call
    "read_deny",  # reads of given paths can be refused before they happen
    "write_confinement",  # writes can be confined to the work tree
    "network_block",  # the tools' network access can be blocked by the agent's sandbox
    "hook_guard",  # a pre-tool hook can refuse a tool call (factory.guard/v1)
    "hook_fail_closed",  # a failing hook refuses the call instead of letting it run
    "subagent_identity",  # a tool call says which subagent made it
    "config_isolation",  # the call's settings replace the user's, and no session is kept
]
CAPABILITIES: tuple[Capability, ...] = Capability.__args__  # type: ignore[attr-defined]
Tier = Literal["T1", "T2", "T3"]
# What an OS boundary adds when it wraps the call and its canary held (isolation/agent_boundary.py, G10):
# these are never credited to an agent's own hooks or settings, which are early notice only (design 20 §1).
BOUNDARY_CAPABILITIES: frozenset[Capability] = frozenset({"read_deny", "write_confinement", "network_block"})
TIER_REQUIRES: dict[Tier, frozenset[Capability]] = {
    # T1: a non-interactive proposal without tools, under a per-call cost cap (design 20 §4)
    "T1": frozenset({"result_schema", "no_tools", "usage_report", "cost_cap"}),
    # T2: a bounded dev loop; the guard sees tool calls, and an OS boundary confines reads, writes and network
    "T2": frozenset(
        {"result_schema", "usage_report", "hook_guard", "read_deny", "write_confinement", "network_block"}
    ),
    # T3: parallel implementers; each tool call must also say which subagent made it
    "T3": frozenset(
        {
            "result_schema",
            "usage_report",
            "hook_guard",
            "read_deny",
            "write_confinement",
            "network_block",
            "subagent_identity",
        }
    ),
}
AgentErrorClass = Literal[
    "cli_missing",
    "cli_incompatible",
    "timeout",
    "cli_error",
    "invalid_json",
    "schema_violation",
    "refused_request",
    "capability_missing",
]
CostSource = Literal["cli_estimate", "price_table", "unknown"]


class AdapterRefused(RuntimeError):
    """`build` cannot make this call: `error_class` is `refused_request` or `cli_incompatible`."""

    def __init__(self, error_class: AgentErrorClass, message: str) -> None:
        super().__init__(message)
        self.error_class = error_class


class AgentCapabilities(FactoryModel):
    # prompts, schemas, tool names and answers pass through exactly (G08 review: the base model strips)
    model_config = ConfigDict(**{**FactoryModel.model_config, "str_strip_whitespace": False})

    agent: str
    version: str
    executable: str
    capabilities: frozenset[Capability]
    flags: frozenset[str] = frozenset()

    def missing(self, required: frozenset[Capability] | set[Capability]) -> list[Capability]:
        return sorted(c for c in required if c not in self.capabilities)


class AgentCall(FactoryModel):
    """One agent call, in agent-neutral terms. `allowed_tools` names the agent's own tools. `required` adds
    capabilities to those of the tier `run_agent` is asked for."""

    # prompts, schemas, tool names and answers pass through exactly (G08 review: the base model strips)
    model_config = ConfigDict(**{**FactoryModel.model_config, "str_strip_whitespace": False})

    prompt: str
    output_schema: dict[str, JsonValue]
    allowed_tools: tuple[str, ...] = ()
    permission_mode: str = "dontAsk"
    max_budget_usd: NonNegFloat = 0.25
    timeout_seconds: NonNegFloat = 900
    max_turns: PosInt | None = None
    model: str | None = None
    settings_path: Path | None = None
    cwd: Path | None = None
    append_system_prompt: str | None = None
    required: frozenset[Capability] = frozenset()


class AgentRunResult(FactoryModel):
    """What one call returned. `structured` is the validated answer when `ok`; on `schema_violation` it is the
    answer that failed validation (for the record), never to be used. `cost_source` says where `cost_usd` came
    from; `cost_unknown` means no trustworthy cost exists (the ledger then refuses the next paid step)."""

    model_config = ConfigDict(**{**FactoryModel.model_config, "str_strip_whitespace": False})

    agent: str
    version: str
    ok: bool
    structured: dict[str, JsonValue] | None = None
    cost_usd: NonNegFloat | None = None
    cost_unknown: bool = True
    cost_source: CostSource = "unknown"
    usage: dict[str, int] | None = None
    num_turns: int | None = None
    session_id: str | None = None
    error_class: AgentErrorClass | None = None
    error: str | None = None
    call_id: str | None = None
    stray_pids: list[int] = Field(default_factory=list)
    duration_seconds: NonNegFloat = 0.0
    exit_code: int | None = None
    argv: list[str] = Field(default_factory=list)
    unsupported_optional: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class Boundary:
    """An OS boundary around the call (G10): the wrapper put before argv, the variables it needs, and whether
    its canary held. Only a boundary that held adds `BOUNDARY_CAPABILITIES`."""

    prefix: tuple[str, ...]
    env: Mapping[str, str]
    holds: bool


@dataclass(frozen=True)
class Invocation:
    """What `build` produced: run `argv` with exactly `env` (it carries `call_env=<call id>`), feed
    `stdin`."""

    argv: list[str]
    env: Mapping[str, str]
    stdin: str
    cwd: Path | None = None
    unsupported_optional: list[str] = field(default_factory=list)


@runtime_checkable
class AgentAdapter(Protocol):
    name: str
    call_env: str  # the environment variable carrying the call id to everything the call starts

    def probe(self, *, timeout: float = 30) -> AgentCapabilities: ...

    def build(self, caps: AgentCapabilities, call: AgentCall, *, call_id: str) -> Invocation: ...

    def parse(
        self, caps: AgentCapabilities, call: AgentCall, inv: Invocation, done: supervisor.Supervised
    ) -> AgentRunResult: ...


def tier_requirements(tier: Tier) -> frozenset[Capability]:
    return TIER_REQUIRES[tier]


def effective(caps: AgentCapabilities, boundary: Boundary | None) -> frozenset[Capability]:
    have = set(caps.capabilities)
    if boundary is not None and boundary.holds:
        have |= BOUNDARY_CAPABILITIES
    return frozenset(have)


def refusal(
    caps: AgentCapabilities,
    call: AgentCall,
    tier: Tier,
    boundary: Boundary | None = None,
    adapter_requires: frozenset[Capability] = frozenset(),
) -> str | None:
    """Why this adapter must not run the call at this tier (None: it may). `adapter_requires` is what the
    agent needs whatever the tier (OpenCode: an OS boundary, since it is no sandbox itself: G13)."""
    have = effective(caps, boundary)
    missing = sorted(c for c in TIER_REQUIRES[tier] | call.required | adapter_requires if c not in have)
    if missing:
        return f"{caps.agent} {caps.version} lacks {', '.join(missing)} required for {tier}"
    return None


def run_agent(
    adapter: AgentAdapter,
    caps: AgentCapabilities,
    call: AgentCall,
    *,
    tier: Tier,
    boundary: Boundary | None = None,
    on_start: Callable[[int, float, str], None] | None = None,
    stop: Callable[[int, str], list[int]] | None = None,
) -> AgentRunResult:
    """The one path that starts an agent, at a tier the caller must name. A call the adapter cannot serve is a
    result, never a process; so is an answer the adapter cannot read."""
    why = refusal(caps, call, tier, boundary, frozenset(getattr(adapter, "requires", frozenset())))
    if why is not None:
        return AgentRunResult(
            agent=caps.agent, version=caps.version, ok=False, error_class="capability_missing", error=why
        )
    call_id = supervisor.new_call_id()
    try:
        inv = adapter.build(caps, call, call_id=call_id)
    except AdapterRefused as exc:
        return AgentRunResult(
            agent=caps.agent,
            version=caps.version,
            ok=False,
            error_class=exc.error_class,
            error=str(exc)[-500:],
        )
    argv, env = list(inv.argv), dict(inv.env)
    if boundary is not None:
        argv = [*boundary.prefix, *argv]
        env.update({k: v for k, v in boundary.env.items() if k not in env or k in BOUNDARY_ENV})
    try:
        done = supervisor.supervise(
            argv,
            env=env,
            call_id=call_id,
            call_env=adapter.call_env,
            stdin_text=inv.stdin,
            timeout_seconds=call.timeout_seconds,
            cwd=inv.cwd,
            on_start=on_start,
            stop=stop,
        )
    except OSError as exc:  # the CLI could not be started (e.g. an argument list too long): a result
        return AgentRunResult(
            agent=caps.agent,
            version=caps.version,
            ok=False,
            error_class="cli_error",
            error=f"not started: {exc}"[-500:],
        )
    try:
        result = adapter.parse(caps, call, inv, done)
    except (ValidationError, ValueError, OverflowError, RecursionError, AttributeError, TypeError) as exc:
        # an answer outside what the result can hold (a non-finite cost, a deep structure): not passed on
        result = AgentRunResult(
            agent=caps.agent,
            version=caps.version,
            ok=False,
            error_class="invalid_json",
            error=f"unreadable answer ({type(exc).__name__})",
            exit_code=done.returncode,
            duration_seconds=done.duration_seconds,
        )
    return result.model_copy(update={"call_id": call_id, "stray_pids": list(done.stray_pids)})


# the variables an OS boundary sets for the agent even when the adapter's environment has them
BOUNDARY_ENV = frozenset({"TMPDIR", "UV_CACHE_DIR", "UV_PROJECT_ENVIRONMENT", "UV_NO_SYNC", "PYTHONPATH"})
