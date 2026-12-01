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

import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import jsonschema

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


def _kill_tree(proc: subprocess.Popen[str], grace: float = 5.0) -> None:
    """TERM then KILL the whole group *and* every descendant (some may have left the group)."""
    import psutil

    try:
        family = [psutil.Process(proc.pid), *psutil.Process(proc.pid).children(recursive=True)]
    except psutil.Error:
        family = []
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGTERM)
    _gone, alive = psutil.wait_procs(family, timeout=grace)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)
    for p in alive:
        with contextlib.suppress(psutil.Error):
            p.kill()


def live_call_processes(call_id: str) -> list[int]:
    """Pids of live processes that carry `call_id` in their environment (same-UID only; a process
    that replaced its environment or runs a binary whose environment macOS hides is not seen)."""
    import psutil

    out = []
    for p in psutil.process_iter():
        try:
            if p.pid == os.getpid() or p.status() == psutil.STATUS_ZOMBIE:
                continue
            if p.environ().get(CALL_ENV) == call_id:
                out.append(p.pid)
        except (psutil.Error, OSError, SystemError):
            # psutil 7.2.2 on macOS raises SystemError from proc_environ for a process whose
            # KERN_PROCARGS2 read fails with errno 0 ("returned a result with an exception set");
            # such a process is unreadable, like AccessDenied (regression H02-R2, found by L03)
            continue
    return out


def _group_members(pgid: int) -> list[int]:
    import psutil

    out = []
    for p in psutil.process_iter():
        try:
            if p.pid != os.getpid() and os.getpgid(p.pid) == pgid and p.status() != psutil.STATUS_ZOMBIE:
                out.append(p.pid)
        except (OSError, psutil.Error, SystemError):  # SystemError: see live_call_processes (H02-R2)
            continue
    return out


def _stop_call(pgid: int, call_id: str, grace: float = 5.0) -> list[int]:
    """Stop everything the call left running; return the pids that were still alive."""
    import psutil

    stray = sorted(set(_group_members(pgid)) | set(live_call_processes(call_id)))
    if not stray:
        return []
    procs = []
    for pid in stray:
        with contextlib.suppress(psutil.Error):
            procs.append(psutil.Process(pid))
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGTERM)
    for p in procs:
        with contextlib.suppress(psutil.Error):
            p.terminate()
    _gone, alive = psutil.wait_procs(procs, timeout=grace)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGKILL)
    for p in alive:
        with contextlib.suppress(psutil.Error):
            p.kill()
    psutil.wait_procs(alive, timeout=grace)
    return stray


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
    t0 = time.perf_counter()
    try:
        argv, unsupported = build_argv(cap, req)
    except AdapterError as exc:
        refused = str(exc).startswith("refused_request")
        return _fail("refused_request" if refused else "cli_incompatible", str(exc))
    call_id = uuid.uuid4().hex
    # no bytecode from the child's own test runs: the loop refuses new .pyc files (H04 review)
    # the markers of an agent session (`loops.refusals`): a child never makes a person's decision (G05)
    markers = {"FACTORY_AGENT_SESSION": "1", "FACTORY_CLAUDE_CHILD": "1"}
    env = safe_env({**markers, CALL_ENV: call_id, "PYTHONDONTWRITEBYTECODE": "1"})
    proc = subprocess.Popen(
        argv,
        cwd=req.cwd,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    if on_start is not None:
        try:
            import psutil

            on_start(proc.pid, psutil.Process(proc.pid).create_time(), call_id)
        except BaseException:
            _kill_tree(proc)
            _stop_call(proc.pid, call_id)
            with contextlib.suppress(Exception):
                proc.communicate(timeout=10)
            raise
    try:
        result = _communicate(proc, req, unsupported, argv, t0)
    finally:
        stray = _stop_call(proc.pid, call_id)
    result.call_id = call_id
    result.stray_pids = stray
    return result


def _communicate(
    proc: subprocess.Popen[str],
    req: ClaudeRequest,
    unsupported: list[str],
    argv: list[str],
    t0: float,
) -> ClaudeResult:
    meta: dict[str, Any] = {"unsupported_optional": unsupported, "argv": _redacted(argv, len(req.prompt))}
    try:
        out, err = proc.communicate(input=req.prompt, timeout=req.timeout_seconds)
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        try:
            proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            # an escaped descendant still holds the pipes: stop reading instead of hanging
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    stream.close()
            proc.wait(timeout=10)
        return _fail(
            "timeout", f"exceeded {req.timeout_seconds}s", duration_seconds=time.perf_counter() - t0, **meta
        )
    meta.update(duration_seconds=time.perf_counter() - t0, exit_code=proc.returncode)
    try:
        data = json.loads(out)
        if not isinstance(data, dict):
            raise ValueError("not an object")
    except ValueError:
        return _fail("cli_error" if proc.returncode != 0 else "invalid_json", err or out, **meta)
    cost = data.get("total_cost_usd")
    if isinstance(cost, int | float) and not isinstance(cost, bool) and cost >= 0:
        meta.update(cost_usd=float(cost), cost_unknown=False)
    meta.update(num_turns=data.get("num_turns"), session_id=data.get("session_id"))
    if proc.returncode != 0 or data.get("is_error"):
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
