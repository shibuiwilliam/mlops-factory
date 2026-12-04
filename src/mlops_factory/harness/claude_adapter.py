"""Bounded, non-interactive Claude Code invocation (H02).

The adapter is the only way the Factory starts Claude. It:
- probes the real CLI (`--version`, `--help`) and refuses to run when a required
  flag is missing; optional flags (e.g. `--max-turns`) are used only if present;
- builds argv (never a shell string) with print mode, JSON output, a JSON
  Schema for the result, an explicit tool allowlist, a permission mode that is
  never `bypassPermissions`, a client-side USD cap and a session settings file;
- passes an environment allowlist (no cloud credentials, no SSH agent);
- enforces a parent wall-clock timeout by killing the whole process group;
- reports the child to the caller as soon as it starts (`on_start`), and after every call stops
  whatever the call left running: its process group and any process carrying the call id
  (`FACTORY_CLAUDE_CALL`), reported as `stray_pids` (H04 review, ADR-0031);
- validates the structured output against the schema;
- reports the CLI's *estimated* cost, or `cost_unknown` if it is missing, so
  the budget ledger can refuse further paid operations (W03).
`--max-budget-usd` is a client-side estimate, not a billing limit.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import jsonschema

from mlops_factory.agents import supervisor

REQUIRED_FLAGS = (
    "--print",
    "--output-format",
    "--json-schema",
    "--allowedTools",
    "--permission-mode",
    "--max-budget-usd",
    "--settings",
    "--no-session-persistence",
)
OPTIONAL_FLAGS = ("--max-turns", "--model", "--append-system-prompt")
SAFE_PERMISSION_MODES = ("default", "dontAsk", "plan", "acceptEdits")
ENV_ALLOW = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "TERM",
    "SHELL",
    "ANTHROPIC_API_KEY",
    "CLAUDE_CONFIG_DIR",
)
CALL_ENV = "FACTORY_CLAUDE_CALL"  # a per-call id inherited by everything the call starts
ENV_DENY_PREFIXES = ("AWS_", "GOOGLE_", "AZURE_", "GCLOUD_", "SSH_", "GITHUB_TOKEN", "GH_TOKEN", "DOCKER_")

ErrorClass = Literal[
    "cli_missing",
    "cli_incompatible",
    "timeout",
    "cli_error",
    "invalid_json",
    "schema_violation",
    "refused_request",
]


class AdapterError(RuntimeError):
    pass


@dataclass(frozen=True)
class CliCapabilities:
    executable: str
    version: str
    flags: frozenset[str]

    def supports(self, flag: str) -> bool:
        return flag in self.flags


@dataclass(frozen=True)
class ClaudeRequest:
    prompt: str
    output_schema: dict[str, Any]
    allowed_tools: Sequence[str] = ()
    permission_mode: str = "dontAsk"
    max_budget_usd: float = 0.25
    timeout_seconds: float = 900
    max_turns: int | None = None
    model: str | None = None
    settings_path: Path | None = None
    cwd: Path | None = None
    append_system_prompt: str | None = None
    # G10: an OS boundary's wrapper put before the CLI (`sandbox-exec -f <profile>`), and the variables the
    # boundary needs (temporary directory, Python environment). Neither can change the markers or the call id.
    argv_prefix: Sequence[str] = ()
    extra_env: tuple[tuple[str, str], ...] = ()


@dataclass
class ClaudeResult:
    ok: bool
    structured: dict[str, Any] | None
    cost_usd: float | None
    cost_unknown: bool
    num_turns: int | None
    session_id: str | None
    duration_seconds: float
    exit_code: int | None
    error_class: ErrorClass | None = None
    error: str | None = None
    unsupported_optional: list[str] = field(default_factory=list)
    argv: list[str] = field(default_factory=list)
    call_id: str | None = None
    # processes of this call still alive after it ended (stopped by the adapter): a call must not
    # leave anything running, so the caller treats a non-empty list as a violation
    stray_pids: list[int] = field(default_factory=list)


def probe(executable: str = "claude", *, timeout: float = 30) -> CliCapabilities:
    exe = shutil.which(executable) or (executable if Path(executable).exists() else None)
    if exe is None:
        raise AdapterError(f"cli_missing: {executable} not found")
    env = safe_env()
    ver = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=timeout, env=env)
    hlp = subprocess.run([exe, "--help"], capture_output=True, text=True, timeout=timeout, env=env)
    if ver.returncode != 0 or hlp.returncode != 0:
        raise AdapterError("cli_incompatible: --version/--help failed")
    flags = frozenset(re.findall(r"(--[a-zA-Z][a-zA-Z0-9-]+)", hlp.stdout + hlp.stderr))
    return CliCapabilities(exe, (ver.stdout.strip().splitlines() or ["unknown"])[0][:80], flags)


def safe_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k in ENV_ALLOW and not k.startswith(ENV_DENY_PREFIXES)}
    env.update(extra or {})
    return env


def build_argv(cap: CliCapabilities, req: ClaudeRequest) -> tuple[list[str], list[str]]:
    missing = [f for f in REQUIRED_FLAGS if not cap.supports(f)]
    if missing:
        raise AdapterError(f"cli_incompatible: {cap.version} lacks {missing}")
    if req.permission_mode not in SAFE_PERMISSION_MODES:
        raise AdapterError(f"refused_request: permission mode {req.permission_mode!r} is not allowed")
    if not 0 < req.max_budget_usd <= 10:
        raise AdapterError("refused_request: max_budget_usd must be in (0, 10]")
    argv = [
        cap.executable,
        "--print",
        "--output-format",
        "json",
        "--json-schema",
        json.dumps(req.output_schema, separators=(",", ":")),
        "--permission-mode",
        req.permission_mode,
        "--max-budget-usd",
        f"{req.max_budget_usd:.4f}",
        "--no-session-persistence",
    ]
    argv += ["--allowedTools", ",".join(req.allowed_tools)] if req.allowed_tools else []
    if req.settings_path is not None:
        argv += ["--settings", str(req.settings_path)]
    unsupported: list[str] = []
    if req.max_turns is not None:
        if cap.supports("--max-turns"):
            argv += ["--max-turns", str(req.max_turns)]
        else:
            unsupported.append("--max-turns")  # enforced by wall timeout + budget instead
    if req.model:
        argv += ["--model", req.model]
    if req.append_system_prompt:
        argv += ["--append-system-prompt", req.append_system_prompt]
    # The prompt goes through stdin, never argv: a variadic option such as
    # --allowedTools cannot swallow it, and prompt text cannot be parsed as a flag.
    return argv, unsupported


# Process supervision lives in `agents/supervisor.py` (G08), shared by every agent adapter. These names stay
# here, with this adapter's call variable, so callers and tests that read or replace them keep working.
def _kill_tree(proc: subprocess.Popen[str], grace: float = 5.0) -> None:
    supervisor.kill_tree(proc, grace)


def live_call_processes(call_id: str) -> list[int]:
    """Pids of live processes that carry `call_id` in their environment (same-UID only; a process
    that replaced its environment or runs a binary whose environment macOS hides is not seen)."""
    return supervisor.live_call_processes(call_id, CALL_ENV)


def _group_members(pgid: int) -> list[int]:
    return supervisor.group_members(pgid)


def _stop_call(pgid: int, call_id: str, grace: float = 5.0) -> list[int]:
    """Stop everything the call left running; return the pids that were still alive."""
    stray = sorted(set(_group_members(pgid)) | set(live_call_processes(call_id)))
    return supervisor.stop_pids(pgid, stray, grace)


def child_env(call_id: str) -> dict[str, str]:
    """The child's environment: the allowlist, the agent-session markers and the call id."""
    # no bytecode from the child's own test runs: the loop refuses new .pyc files (H04 review)
    # the markers of an agent session (`loops.refusals`): a child never makes a person's decision (G05)
    markers = {"FACTORY_AGENT_SESSION": "1", "FACTORY_CLAUDE_CHILD": "1"}
    return safe_env({**markers, CALL_ENV: call_id, "PYTHONDONTWRITEBYTECODE": "1"})


def _fail(cls: ErrorClass, error: str, **kw: Any) -> ClaudeResult:
    defaults: dict[str, Any] = dict(
        structured=None,
        cost_usd=None,
        cost_unknown=True,
        num_turns=None,
        session_id=None,
        duration_seconds=0.0,
        exit_code=None,
    )
    defaults.update(kw)
    return ClaudeResult(ok=False, error_class=cls, error=error[-500:], **defaults)


def run(
    cap: CliCapabilities,
    req: ClaudeRequest,
    *,
    on_start: Callable[[int, float, str], None] | None = None,
) -> ClaudeResult:
    """Run one bounded call. `on_start(pid, create_time, call_id)` runs as soon as the child exists, before
    the prompt is sent, so a caller can record the child durably; if it raises, the child is
    stopped and the exception propagates. Whatever the call leaves running is stopped afterwards
    and reported in `stray_pids`."""
    try:
        argv, unsupported = build_argv(cap, req)
    except AdapterError as exc:
        refused = str(exc).startswith("refused_request")
        return _fail("refused_request" if refused else "cli_incompatible", str(exc))
    call_id = supervisor.new_call_id()
    env = child_env(call_id)
    fixed = set(env) & {CALL_ENV, "FACTORY_AGENT_SESSION", "FACTORY_CLAUDE_CHILD", "PYTHONDONTWRITEBYTECODE"}
    env.update({k: v for k, v in req.extra_env if k not in fixed})
    done = supervisor.supervise(
        [*req.argv_prefix, *argv],
        env=env,
        call_id=call_id,
        call_env=CALL_ENV,
        stdin_text=req.prompt,
        timeout_seconds=req.timeout_seconds,
        cwd=req.cwd,
        on_start=on_start,
        stop=lambda pgid, cid: _stop_call(pgid, cid),
    )
    result = parse(done, req, unsupported, argv)
    result.call_id = call_id
    result.stray_pids = done.stray_pids
    return result


def parse(
    done: supervisor.Supervised, req: ClaudeRequest, unsupported: list[str], argv: list[str]
) -> ClaudeResult:
    """The result of one supervised call (the CLI's JSON, validated against the request's schema)."""
    meta: dict[str, Any] = {"unsupported_optional": unsupported, "argv": _redacted(argv, len(req.prompt))}
    if done.timed_out:
        return _fail(
            "timeout", f"exceeded {req.timeout_seconds}s", duration_seconds=done.duration_seconds, **meta
        )
    out, err = done.stdout, done.stderr
    meta.update(duration_seconds=done.duration_seconds, exit_code=done.returncode)
    try:
        data = json.loads(out)
        if not isinstance(data, dict):
            raise ValueError("not an object")
    except ValueError:
        return _fail("cli_error" if done.returncode != 0 else "invalid_json", err or out, **meta)
    cost = data.get("total_cost_usd")
    if isinstance(cost, int | float) and not isinstance(cost, bool) and cost >= 0:
        try:
            usd = float(cost)
        except OverflowError:  # an integer too large for a float is no cost (G08 review)
            usd = math.inf
        if math.isfinite(usd):
            meta.update(cost_usd=usd, cost_unknown=False)
    meta.update(num_turns=data.get("num_turns"), session_id=data.get("session_id"))
    if done.returncode != 0 or data.get("is_error"):
        return _fail("cli_error", str(data.get("result") or err), **meta)
    structured = data.get("structured_output")
    if structured is None and isinstance(data.get("result"), str):
        try:
            structured = json.loads(data["result"])
        except ValueError:
            structured = None
    if not isinstance(structured, dict):
        return _fail("invalid_json", "no structured output", **meta)
    try:
        jsonschema.validate(structured, req.output_schema)
    except jsonschema.ValidationError as exc:
        return _fail("schema_violation", exc.message, structured=structured, **meta)
    meta.setdefault("cost_usd", None)
    meta.setdefault("cost_unknown", True)
    return ClaudeResult(ok=True, structured=structured, **meta)


def _redacted(argv: list[str], prompt_chars: int) -> list[str]:
    # keep evidence small: the schema JSON is summarized, the prompt is only counted
    out = [a if len(a) <= 200 else f"<{len(a)} chars>" for a in argv]
    return [*out, f"<stdin prompt {prompt_chars} chars>"]
