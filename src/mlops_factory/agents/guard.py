"""`factory.guard/v1`: one decision on one tool call of a coding agent (G07, ADR-0080, design 20 §3.2).

An agent's hook hands its tool call to a translator (`agents.claude_code`, later Codex and OpenCode), which
builds a `GuardRequest`; `decide` returns `allow` or `deny(reason)`; the translator writes the agent's answer.
The rules are the ones the Claude Code hook applied before G07 (H02, H04, ADR-0014, Y20), unchanged for the
tool calls that hook knew (tests/unit/test_g07_guard_protocol.py holds the recorded decisions).

Strict mode (inside the bounded loop, or in a process the factory started for an agent) adds what the old hook
let through (G07-S2): a tool the translator does not know (`unknown`), an MCP tool, a network tool, an input
the translator could not read, and a failure of the guard itself are refused. Interactively they are allowed:
the guard is advice there, not a boundary (design 20 §3.2, CLAUDE.md §3).

THE GUARD IS NOT A GUARANTEE: a shell command can do what the text screening does not see. What holds is in
the controller (pinned protected paths, evidence, the ledger) and in an OS boundary (G10).
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import ConfigDict, Field

from mlops_factory.contracts.base import FactoryModel
from mlops_factory.pathrules import is_secret, match_any, resolve_inside
from mlops_factory.snapshot import AGENT_SECRET_GLOBS

SCHEMA_VERSION = "factory.guard/v1"
ToolKind = Literal["read", "write", "patch", "shell", "network", "mcp", "unknown"]
GuardEvent = Literal["pre_tool_use"]

# Reads under .factory are an allowlist (review fix: Grep on `.factory` itself, dvc-cache,
# work, backups, control.sqlite ... were readable under the old deny-list).
FACTORY_READABLE = (
    ".factory/reports/**",
    ".factory/evidence/**",
    ".factory/logs/**",
    "**/manifest.json",
    "**/*.manifest.json",
)
# Evidence summaries are written by `factory task done`, never by file tools.
WRITE_ALWAYS_DENY = (".factory/**", "tasks/evidence/**")
# Interactive sessions: only an actual `claude ... --dangerously-skip-permissions`
# invocation line is refused. Substring screening of whole commands blocked
# legitimate heredocs that merely *mention* protected paths (regression H02-R1).
BASH_ALWAYS_DENY_LINE = re.compile(r"^\s*(?:\w+=\S*\s+)*(?:\S*/)?claude\b.*--dangerously-skip-permissions")
# Loop sessions (bounded, unattended): coarse substring screening on top.
BASH_LOOP_DENY = (
    ".factory/operator",
    "acceptance_labels",
    ".factory/data/raw",
    "claude -p",
    "claude --print",
    "--dangerously-skip-permissions",
    ".env",
)
# The console's write routes (`console/routes/operations.py`). A mention of this prefix in a command that also
# runs an HTTP client (curl, wget, httpie ...), or an interpreter whose script names a network library, is
# treated as an attempt to operate the console (auxiliary: see the module docstring). An interpreter alone is
# not enough: developers edit files with `python - <<EOF` scripts that quote route names (H02-R1).
CONSOLE_WRITE_API = re.compile(r"/api/operations(?:/|\b)")
_LEAD = r"^\s*(?:\w+=\S*\s+)*(?:(?:sudo|command|exec|time|nohup|env(?:\s+\w+=\S*)*)\s+)*"
CONSOLE_HTTP_CLIENT = re.compile(_LEAD + r"(?:\S*/)?(?:curl|wget|http|https|xh|ncat|nc|telnet|socat)(?:\s|$)")
CONSOLE_SCRIPT_CLIENT = re.compile(
    _LEAD
    + r"(?:uv\s+run\s+(?:--\S+\s+)*)*(?:\S*/)?(?:python[0-9.]*|node|deno|bun|perl|ruby|php|pwsh)(?:\s|$)"
)
NETWORK_LIBRARY = re.compile(
    r"\b(?:requests|httpx|urllib|http\.client|HTTPConnection|HTTPSConnection|aiohttp|urlopen|fetch|axios"
    r"|XMLHttpRequest|socket|Net::HTTP|LWP|curl_init)\b"
)
# Environment markers of a process the factory started for an agent (G05, loops/refusals.py)
AGENT_CHILD_ENVS = ("FACTORY_AGENT_SESSION", "FACTORY_CLAUDE_CHILD")


class GuardRequest(FactoryModel):
    """One tool call, in the agent-neutral shape. `paths` are as the agent wrote them (resolved against `cwd`
    and the project root by `decide`); `scratch_dirs` are writable outside the project always, `memory_dirs`
    only interactively (Claude Code's project memory). `readable=False`: the translator could not read the
    agent's input (refused in strict mode)."""

    # paths and commands are judged exactly as the tool will use them: never stripped (G07 review: a trailing
    # newline in a path made the guard judge another file)
    model_config = ConfigDict(**{**FactoryModel.model_config, "str_strip_whitespace": False})

    schema_version: Literal["factory.guard/v1"] = SCHEMA_VERSION
    agent: str
    event: GuardEvent = "pre_tool_use"
    tool_kind: ToolKind
    tool_name: str = ""
    paths: list[str] = Field(default_factory=list)
    command: str | None = None
    cwd: str | None = None
    session_id: str | None = None
    subagent_id: str | None = None
    subagent_type: str | None = None
    scratch_dirs: list[str] = Field(default_factory=list)
    memory_dirs: list[str] = Field(default_factory=list)
    readable: bool = True


class GuardDecision(FactoryModel):
    model_config = ConfigDict(**{**FactoryModel.model_config, "str_strip_whitespace": False})

    schema_version: Literal["factory.guard/v1"] = SCHEMA_VERSION
    decision: Literal["allow", "deny"]
    reason: str | None = None

    @property
    def denied(self) -> bool:
        return self.decision == "deny"


ALLOW = GuardDecision(decision="allow")


def deny(reason: str) -> GuardDecision:
    return GuardDecision(decision="deny", reason=f"[factory] {reason}")


@dataclass(frozen=True)
class GuardContext:
    """Where the call happens: the active task (`.factory/runtime/active_task.json`) and whether the process
    is one the factory started for an agent."""

    root: Path
    active: dict[str, Any] | None = None
    agent_child: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def loop(self) -> bool:
        return bool(self.active and self.active.get("mode") == "loop")

    @property
    def strict(self) -> bool:
        """Unknown tools, unreadable input and guard failures are refused (G07-S2)."""
        return self.loop or self.agent_child


def read_active(root: Path) -> dict[str, Any] | None:
    p = root / ".factory" / "runtime" / "active_task.json"
    try:
        data = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def is_agent_child(environ: Mapping[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    return any(env.get(var) == "1" for var in AGENT_CHILD_ENVS)


def context_for(root: Path, environ: Mapping[str, str] | None = None) -> GuardContext:
    return GuardContext(root=root, active=read_active(root), agent_child=is_agent_child(environ))


def console_write_attempt(cmd: str) -> bool:
    """A HINT, not a boundary: whether a shell command looks like a request to the console's write API.

    It says yes when the command names `/api/operations` and either (a) one of its simple commands is an HTTP
    client (curl, wget, httpie ...) and that same simple command names the route (a backslash-newline
    continuation is one command), or (b) one is a script interpreter and the command (a heredoc or `-c` text)
    names a network library.

    What it does NOT catch, by design and by lack of effort: `bash -c '...'`, `sh -c`, `eval`, `xargs curl`,
    `env curl` after another word, `find -exec`, a script file that is run, a python or node program that
    calls a shell, a route built from pieces, any other client or language, and anything that does not
    spell the route in the command text. False positives exist too: a developer command that quotes the
    route next to a network word (a test script that imports `httpx`, a heredoc that edits a file mentioning
    `fetch`) is denied; the Edit and Write tools, which this guard does not screen for this, are the way
    around it. Do not treat a `False` as safe or make this a security boundary: the console's own checks and
    its audit are."""
    if CONSOLE_WRITE_API.search(cmd) is None:
        return False
    segments = re.split(r"&&|\|\||[;|\n(`]", cmd.replace("\\\n", " "))
    if any(CONSOLE_HTTP_CLIENT.search(seg) and CONSOLE_WRITE_API.search(seg) for seg in segments):
        return True
    return NETWORK_LIBRARY.search(cmd) is not None and any(
        CONSOLE_SCRIPT_CLIENT.search(seg) for seg in segments
    )


def decide(req: GuardRequest, ctx: GuardContext) -> GuardDecision:
    """The decision on one tool call. In strict mode an exception inside is a refusal, never an allow."""
    try:
        return _decide(req, ctx)
    except Exception as exc:
        if ctx.strict:
            return deny(f"guard failed ({type(exc).__name__}); refusing inside the loop")
        raise


def _decide(req: GuardRequest, ctx: GuardContext) -> GuardDecision:
    if not req.readable:
        return deny("the tool input could not be read; refusing inside the loop") if ctx.strict else ALLOW
    if req.tool_kind in ("read", "write", "patch"):
        return _file_decision(req, ctx)
    if req.tool_kind == "shell":
        return _shell_decision(req, ctx)
    # network, mcp, unknown: the old hook let every one of them through
    if ctx.strict:
        return deny(f"tool {req.tool_name or '<unnamed>'} ({req.tool_kind}) is not allowed inside the loop")
    return ALLOW


def _file_decision(req: GuardRequest, ctx: GuardContext) -> GuardDecision:
    if not req.paths:
        if ctx.strict and req.tool_kind in ("write", "patch"):
            return deny(f"{req.tool_name or 'a write'} without a path; refusing inside the loop")
        return ALLOW
    for raw in req.paths:
        d = (_write_path if req.tool_kind in ("write", "patch") else _read_path)(raw, req, ctx)
        if d.denied:
            return d
    return ALLOW


def _secret(rel: str) -> bool:
    """The shared secret list, plus an agent login inside the project (`.codex/auth.json`, G06 review)."""
    return is_secret(rel) or match_any(rel, AGENT_SECRET_GLOBS)


def _write_path(raw: str, req: GuardRequest, ctx: GuardContext) -> GuardDecision:
    root = ctx.root
    rel = resolve_inside(root, raw, req.cwd)
    if rel is None:
        # agent memory only interactively: a child of the factory must not leave instructions for later
        # sessions
        if _outside_write_allowed(raw, req, ctx.strict):
            return ALLOW
        return deny(f"write outside the project: {raw}")
    if match_any(rel, WRITE_ALWAYS_DENY):
        return deny("runtime state and evidence are written by the controller, not by file tools")
    if _secret(rel):
        return deny(f"secret material: {rel}")
    if req.subagent_id:  # a subagent in parallel development (ADR-0014)
        from mlops_factory.harness.parallel import subagent_write_decision

        why = subagent_write_decision(root, req.subagent_id, req.subagent_type, rel)
        if why is not None:
            return deny(why)
    if ctx.loop and ctx.active is not None:
        try:
            return _loop_write_decision(root, rel, ctx.active, req.agent)
        except Exception as exc:  # noqa: BLE001 - inside the loop a broken check must fail closed
            return deny(f"policy check failed ({type(exc).__name__}); refusing inside the loop")
    return ALLOW


def _read_path(raw: str, req: GuardRequest, ctx: GuardContext) -> GuardDecision:
    rel = resolve_inside(ctx.root, raw, req.cwd)
    if rel is None:
        return ALLOW  # outside the project: not this guard's concern
    if _secret(rel):
        return deny(f"secret material is not readable into context: {rel}")
    if match_any(rel, (".factory/**",)) and not match_any(rel, FACTORY_READABLE):
        return deny(
            "raw/derived data, labels and operator material stay out of the context; "
            "use EDA reports and manifests instead"
        )
    return ALLOW


def _shell_decision(req: GuardRequest, ctx: GuardContext) -> GuardDecision:
    cmd = req.command or ""
    # A subagent, the bounded loop's agent child, and any session while a loop runs never verify or complete a
    # task themselves: the controller does (ADR-0014; H04 review).
    if req.subagent_id or ctx.loop or ctx.agent_child:
        from mlops_factory.harness.parallel import is_orchestrator_only

        if is_orchestrator_only(cmd):
            return deny(
                "verify/done/sweep/release run only in the orchestrator, one task at a time "
                "(ADR-0014); inside the bounded loop the controller runs them (ADR-0031)"
            )
    segments = re.split(r"&&|\|\||[;|\n]", cmd)  # each simple command of a pipeline/list
    if any(BASH_ALWAYS_DENY_LINE.search(seg) for seg in segments):
        return deny("starting Claude with --dangerously-skip-permissions is not allowed")
    if console_write_attempt(cmd):
        return deny(
            "the agent does not call the console's write API (/api/operations/...): stop, resume, cancel "
            "and review are a person's operations (use the console screen or the CLI). Auxiliary "
            "refusal: the console's own checks and its audit stand regardless (ADR-0073)"
        )
    if ctx.loop:
        for frag in BASH_LOOP_DENY:
            if frag in cmd:
                return deny(f"not allowed inside the bounded loop ({frag})")
    return ALLOW


def _outside_write_allowed(raw: str, req: GuardRequest, strict: bool) -> bool:
    """The session's scratch directories (always) and the agent's own memory directories (interactive)."""
    p = Path(raw).expanduser()
    p = (p if p.is_absolute() else Path(req.cwd or ".") / p).resolve()
    allowed = [Path(d).resolve() for d in req.scratch_dirs if d]
    if not strict:
        allowed += [Path(d).expanduser().resolve() for d in req.memory_dirs if d]
    return any(p == a or a in p.parents for a in allowed)


def _loop_write_decision(root: Path, rel: str, active: dict[str, Any], agent: str) -> GuardDecision:
    """Ask the C02 decision function (the controller's rules) about a loop write."""
    from datetime import UTC, datetime

    from mlops_factory.contracts.base import Role
    from mlops_factory.contracts.contracts import AutonomyContract
    from mlops_factory.contracts.registry import load_document
    from mlops_factory.policy.decide import (
        ActorClaim,
        OperationRequest,
        PolicyContext,
        decide,
        hash_token,
        load_policy,
    )

    case = active.get("case") or "anomaly_demo"
    try:
        auto = load_document(root / "contracts/cases" / case / "autonomy.yaml", expect=AutonomyContract)
        policy = load_policy(root)
    except Exception as exc:  # noqa: BLE001 - fail closed inside the loop
        return deny(f"policy unavailable: {type(exc).__name__}")
    assert isinstance(auto, AutonomyContract)
    allowed = list(active.get("allowed_paths") or [])
    if not allowed or not match_any(rel, allowed):
        return deny(f"path not in task {active.get('task_id')} allowed_paths: {rel}")
    # the actor name is the one the loop has always used for Claude ("claude-loop", ADR-0080 decision 6: saved
    # names are kept); the policy treats it as the agent role whatever the agent is
    actor = "claude-loop"
    token = "loop-session"  # noqa: S105 - not a secret: in-process identity for decide()
    ctx = PolicyContext(
        policy=policy,
        autonomy=auto,
        now=datetime.now(UTC),
        token_hashes={actor: (hash_token(token), Role.agent)},
    )
    d = decide(
        OperationRequest("edit_source", ActorClaim(actor, Role.agent, token), case=case, paths=[rel]), ctx
    )
    del agent  # recorded by the translator's log, not by the policy decision
    return ALLOW if d.allowed else deny("; ".join(d.reasons))
