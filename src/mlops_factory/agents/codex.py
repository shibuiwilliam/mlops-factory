"""OpenAI Codex CLI: the guard translator, the hook entry and the adapter (G12, ADR-0080, design 20).

What was seen in the one real run (codex-cli 0.172.0, 2026-12-05, recorded in the ledger as `report:codex`):
`codex exec --json` writes JSON lines (`thread.started`, `turn.started`, `item.started`/`item.completed` with
`agent_message`, `command_execution`, `file_change`, `error` items, `turn.completed` with token usage); the
final answer is the last `agent_message`. The project's `.codex/hooks.json` did NOT run: Codex disables
project-local configuration until the project is trusted (`codex exec --trust`, which a person records in
their own configuration), and `--dangerously-bypass-hook-trust` does not change that.

So the adapter never credits `hook_guard` from documentation: only a hook canary recorded for the same Codex
version (`HOOK_RECORD`: a `real_codex` run, made by a person, showing a refused call) does. Until then Codex
is refused T2 and T3 with the reason (G12-S2), and T1 too (no per-call cost cap, and it always has a shell).

The hook input shapes below are Codex's documentation (hooks page, read 2026-11-30 and 2026-12-05), not yet
seen in a real run: `tool_name` `Bash` with `tool_input.command`; `apply_patch` with the patch text in
`tool_input.command` (the matcher also accepts `Edit`/`Write`); MCP tools `mcp__<server>__<tool>`. A deny is
`hookSpecificOutput.permissionDecision = "deny"` or exit 2; an error, timeout or malformed answer lets the
call run (fail open), which is why the guard's failure in strict mode answers exit 2.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import jsonschema

from mlops_factory.agents.adapter import (
    AdapterRefused,
    AgentCall,
    AgentCapabilities,
    AgentRunResult,
    Capability,
    Invocation,
)
from mlops_factory.agents.guard import GuardDecision, GuardRequest, ToolKind
from mlops_factory.agents.supervisor import Supervised

AGENT = "codex"
SHELL_TOOLS = frozenset({"Bash", "shell", "exec_command", "local_shell"})
PATCH_TOOLS = frozenset({"apply_patch", "Edit", "Write"})
# Codex trims patch header lines, so an indented header still names a file (G12 review)
PATCH_PATH = re.compile(r"^\s*\*\*\* (?:Add File|Update File|Delete File|Move to): (.+?)\s*$", re.MULTILINE)
PATCH_MARK = re.compile(r"^\s*\*\*\*(?: |$)(.*)$", re.MULTILINE)
PATCH_KNOWN = re.compile(
    r"^(?:Begin Patch|End Patch|End of File|(?:Add File|Update File|Delete File|Move to): .+)\s*$"
)
# a shell command that is nothing but `apply_patch <<'EOF' ... EOF` (anything else is judged as shell)
SHELL_PATCH = re.compile(r"\A\s*apply_patch\s*<<-?\s*(['\"]?)(\w+)\1[ \t]*\n(.*)\n\2\s*\Z", re.DOTALL)
HOOK_RECORD = ".factory/agents/codex/hook-canary.json"
REQUIRED_FLAGS = ("--json", "--output-schema", "--sandbox", "--ephemeral")
# Codex's warning when the project's own configuration (its hooks) is not loaded (seen in the real run)
UNTRUSTED = "Untrusted project-local configuration is disabled"
CALL_ENV = "FACTORY_CODEX_CALL"
ENV_ALLOW = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR", "TERM", "SHELL", "CODEX_HOME")
KEY_ENV = ("OPENAI_API_KEY",)  # handed to the Codex process only, never to the shells it starts
# the shells Codex starts get the core variables only, without any secret-looking name (G12 note: Codex keeps
# names with KEY, SECRET or TOKEN unless told otherwise)
SHELL_POLICY = (
    "-c",
    'shell_environment_policy.inherit="core"',
    "-c",
    "shell_environment_policy.ignore_default_excludes=false",
    "-c",
    'shell_environment_policy.exclude=["*KEY*", "*TOKEN*", "*SECRET*", "*PASSWORD*", "OPENAI_*", '
    '"ANTHROPIC_*"]',
)
USAGE_KEYS = {
    "input_tokens": "input_tokens",
    "cached_input_tokens": "cached_input_tokens",
    "cache_write_input_tokens": "cache_write_tokens",
    "output_tokens": "output_tokens",
    "reasoning_output_tokens": "reasoning_tokens",
}


# ------------------------------------------------------------------ the guard translator


def _text(v: Any) -> str:
    s = v if isinstance(v, str) else str(v)
    return s.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def patch_paths(patch: str) -> list[str] | None:
    """The paths a Codex patch adds, updates, deletes or moves to; None when a `***` line is not one this
    reader knows (a file it cannot see would escape the guard)."""
    for m in PATCH_MARK.finditer(patch):
        if not PATCH_KNOWN.match(m.group(1).strip()):
            return None
    return [m.group(1) for m in PATCH_PATH.finditer(patch)]


def tool_kind(tool: str) -> ToolKind:
    if tool in SHELL_TOOLS:
        return "shell"
    if tool in PATCH_TOOLS:
        return "patch"
    if tool.startswith("mcp__"):
        return "mcp"
    if tool in ("WebSearch", "web_search", "WebFetch"):
        return "network"
    return "unknown"


def to_guard(payload: Any) -> GuardRequest:
    """The guard request of one Codex PreToolUse payload. A patch whose paths cannot be read is unreadable."""
    if not isinstance(payload, dict) or not isinstance(payload.get("tool_name"), str):
        return GuardRequest(agent=AGENT, tool_kind="unknown", readable=False)
    tool = payload["tool_name"]
    tin = payload.get("tool_input")
    tin = {} if tin is None else tin
    cwd = _text(payload["cwd"]) if payload.get("cwd") else None
    base: dict[str, Any] = {
        "agent": AGENT,
        "tool_name": _text(tool),
        "cwd": cwd,
        "session_id": _text(payload["session_id"]) if payload.get("session_id") else None,
    }
    kind = tool_kind(tool)
    if kind in ("shell", "patch"):
        raw = tin.get("command", tin.get("cmd")) if isinstance(tin, dict) else None
        if not isinstance(
            raw, str
        ):  # no command, or not text: unreadable, never "an empty command" (G12 review)
            return GuardRequest(**base, tool_kind=kind, readable=False)
        command = _text(raw)
        if kind == "shell":
            m = SHELL_PATCH.match(command)
            if m is None:  # judged as a shell command, whatever patch text it may carry
                return GuardRequest(**base, tool_kind="shell", command=command)
            command = m.group(3)  # exactly `apply_patch <<EOF ... EOF`: the patch alone
        paths = patch_paths(command)
        if not paths:
            return GuardRequest(**base, tool_kind="patch", command=command, readable=False)
        return GuardRequest(**base, tool_kind="patch", paths=[_text(p) for p in paths], command=command)
    return GuardRequest(**base, tool_kind=kind)


def to_hook_output(decision: GuardDecision) -> dict[str, Any] | None:
    if not decision.denied:
        return None
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": decision.reason or "[factory] denied",
        }
    }


def hook_main(argv: list[str] | None = None) -> int:
    """`python -I -m mlops_factory.agents.codex PreToolUse` (the generated `.codex/hooks.json` runs it).
    Exit 0 with the answer on stdout, or 2 to refuse: in strict mode any failure refuses (Codex fails
    open)."""
    from mlops_factory.agents.guard import context_for, decide, is_agent_child

    args = sys.argv[1:] if argv is None else argv
    event = args[0] if args else ""
    payload: Any
    try:
        payload = json.loads(sys.stdin.read() or "{}")
    except (ValueError, RecursionError, MemoryError):
        payload = None
    try:
        if event != "PreToolUse":
            return 0
        from mlops_factory.paths import find_project_root

        cwd = payload.get("cwd") if isinstance(payload, dict) else None
        root = find_project_root(Path(str(cwd)) if cwd else Path.cwd(), use_env=True)
        out = to_hook_output(decide(to_guard(payload), context_for(root)))
    except Exception as exc:  # noqa: BLE001 - strict mode refuses; interactively a broken hook stays advice
        if is_agent_child() or _loop_active():
            print(
                f"[factory] the guard failed ({type(exc).__name__}); refusing inside the loop",
                file=sys.stderr,
            )
            return 2
        print(f"factory hook error: {type(exc).__name__}", file=sys.stderr)
        return 1
    if out is not None:
        print(json.dumps(out, ensure_ascii=False))
    return 0


def _loop_active() -> bool:
    from mlops_factory.agents.guard import read_active
    from mlops_factory.paths import find_project_root

    try:
        active = read_active(find_project_root(Path.cwd()))
    except Exception:  # noqa: BLE001 - cannot tell: not strict
        return False
    return bool(active and active.get("mode") == "loop")


# ------------------------------------------------------------------ the generated project files
# (render.EXTRA)


HOOK_SHIM = """#!/bin/sh
# MLOps Factory guard for OpenAI Codex (G12). Generated by `factory agents render`; do not edit.
# Codex runs project hooks only in a trusted project, and lets a call run when a hook fails or times out;
# this shim therefore answers exit 2 (refuse) whenever the guard cannot answer inside the loop or an agent
# process the factory started. NOT YET SEEN IN A REAL RUN (docs/user/guides/agents/codex.md).
# the project root: the nearest directory above the working directory that holds this shim (a throwaway work
# tree has no .git)
# the HIGHEST such directory wins: a shim planted deeper (in an allowed path) is never the guard (G12 review)
ROOT=""
d="$PWD"
while :; do
  [ -f "$d/.codex/hooks/factory_guard.sh" ] && ROOT="$d"
  [ "$d" = "/" ] && break
  d="$(dirname "$d")"
done
# the guard's Python: the one the factory names (outside any work tree), else the project's environment
PY="${FACTORY_GUARD_PYTHON:-$ROOT/.venv/bin/python}"
strict() {
  [ "$FACTORY_AGENT_SESSION" = "1" ] && return 0
  grep -Eq '"mode"[[:space:]]*:[[:space:]]*"loop"' "$ROOT/.factory/runtime/active_task.json" 2>/dev/null
}
if [ -z "$ROOT" ] || [ ! -x "$PY" ]; then
  if strict; then echo "[factory] the guard cannot run; refusing" >&2; exit 2; fi
  exit 1
fi
"$PY" -I -m mlops_factory.agents.codex "$@"
rc=$?
if [ "$rc" -ne 0 ] && [ "$rc" -ne 2 ] && strict; then
  echo "[factory] the guard failed (exit $rc); refusing" >&2
  exit 2
fi
exit "$rc"
"""


HOOK_COMMAND = (
    'r=""; d="$PWD"; while :; do [ -f "$d/.codex/hooks/factory_guard.sh" ] && r="$d"; '
    '[ "$d" = / ] && break; d="$(dirname "$d")"; done; '
    '[ -n "$r" ] || { echo "[factory] the guard is missing; refusing" >&2; exit 2; }; '
    'exec sh "$r/.codex/hooks/factory_guard.sh" PreToolUse'
)


def hooks_json(_root: Path) -> str:
    """Every tool to the guard (matcher `*`); a missing guard refuses the call (exit 2)."""
    command = HOOK_COMMAND
    doc = {"hooks": {"PreToolUse": [{"matcher": "*", "hooks": [{"type": "command", "command": command}]}]}}
    return json.dumps(doc, indent=2) + "\n"


def hook_shim(_root: Path) -> str:
    return HOOK_SHIM


# ------------------------------------------------------------------ the adapter


HOOK_FILES = (".codex/hooks.json", ".codex/hooks/factory_guard.sh")
BLOCKED = "blocked by PreToolUse hook"  # Codex's words for a refused call (from the 0.172.0 binary)


def hook_digest(root: Path) -> str | None:
    """The digest of the hook files a canary ran against (None: one is missing)."""
    from mlops_factory.canonical import digest_bytes

    parts = []
    for rel in HOOK_FILES:
        p = root / rel
        if not p.is_file():
            return None
        parts.append(rel.encode() + b"\0" + p.read_bytes())
    return digest_bytes(b"\0".join(parts))


def hook_verified(root: Path, version: str) -> bool:
    """Whether a person's `real_codex` canary saw Codex block a call through these very hook files, for this
    Codex version. A same-user process can write the record (a limit, as for every local file: ADR-0073 D-3);
    a changed hook, shim or version makes it count for nothing."""
    try:
        rec = json.loads((root / HOOK_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return bool(
        isinstance(rec, dict)
        and rec.get("version") == version
        and rec.get("refused") is True
        and rec.get("hook_digest") is not None
        and rec.get("hook_digest") == hook_digest(root)
    )


def capabilities_of(
    executable: str, version: str, flags: frozenset[str], *, hook_ok: bool
) -> AgentCapabilities:
    have: set[Capability] = set()
    if {"--json", "--output-schema"} <= flags:
        have |= {"result_schema", "usage_report"}
    if hook_ok and all(f in flags for f in REQUIRED_FLAGS):
        have.add("hook_guard")
    return AgentCapabilities(
        agent=AGENT, version=version, executable=executable, capabilities=frozenset(have), flags=flags
    )


def child_env(call_id: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k in ENV_ALLOW or k in KEY_ENV}
    env.update(
        {
            "FACTORY_AGENT_SESSION": "1",
            CALL_ENV: call_id,
            "PYTHONDONTWRITEBYTECODE": "1",
            "FACTORY_GUARD_PYTHON": sys.executable,  # the hook's Python, outside the agent's tree
        }
    )
    return env


class CodexAdapter:
    name = AGENT
    call_env = CALL_ENV

    def __init__(self, executable: str = "codex", *, root: Path | None = None) -> None:
        self.executable = executable
        self.root = root

    def probe(self, *, timeout: float = 30) -> AgentCapabilities:
        exe = shutil.which(self.executable) or (self.executable if Path(self.executable).exists() else None)
        if exe is None:
            raise AdapterRefused("cli_missing", f"cli_missing: {self.executable} not found")
        env = {k: v for k, v in os.environ.items() if k in ENV_ALLOW}
        try:
            ver = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=timeout, env=env)
            hlp = subprocess.run(
                [exe, "exec", "--help"], capture_output=True, text=True, timeout=timeout, env=env
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise AdapterRefused("cli_incompatible", f"cli_incompatible: {type(exc).__name__}") from exc
        if ver.returncode != 0 or hlp.returncode != 0:
            raise AdapterRefused("cli_incompatible", "cli_incompatible: --version or exec --help failed")
        version = (ver.stdout.strip().splitlines() or ["unknown"])[0][:80]
        flags = frozenset(re.findall(r"(--[a-zA-Z][a-zA-Z0-9-]+)", hlp.stdout + hlp.stderr))
        hook_ok = self.root is not None and hook_verified(self.root, version)
        return capabilities_of(exe, version, flags, hook_ok=hook_ok)

    def build(self, caps: AgentCapabilities, call: AgentCall, *, call_id: str) -> Invocation:
        missing = [f for f in REQUIRED_FLAGS if f not in caps.flags]
        if missing:
            raise AdapterRefused("cli_incompatible", f"cli_incompatible: {caps.version} lacks {missing}")
        if call.permission_mode not in ("dontAsk", "plan", "default"):
            raise AdapterRefused(
                "refused_request", f"refused_request: permission mode {call.permission_mode!r}"
            )
        work = Path(tempfile.mkdtemp(prefix=f"factory-codex-{call_id[:12]}-"))
        schema = work / "schema.json"
        # the shells Codex starts keep the factory's markers (G05 refusals, stray-process search: G12 review)
        markers = f'shell_environment_policy.set={{FACTORY_AGENT_SESSION="1",{CALL_ENV}="{call_id}"}}'
        schema.write_text(json.dumps(call.output_schema), encoding="utf-8")
        argv = [
            caps.executable,
            "exec",
            "--json",
            "--ephemeral",
            "--sandbox",
            "workspace-write" if call.allowed_tools else "read-only",
            "--output-schema",
            str(schema),
            # not --ignore-user-config: it also drops the project's trust, and with it the project's hook
            *SHELL_POLICY,
            "-c",
            markers,
        ]
        if call.cwd is not None:
            argv += ["-C", str(call.cwd)]
        if call.model:
            argv += ["-m", call.model]
        argv.append("-")  # the prompt comes on stdin, never as an argument
        unsupported = ["--max-turns"] if call.max_turns is not None else []
        if call.max_budget_usd:
            unsupported.append(
                "--max-budget-usd"
            )  # Codex has no per-call cost cap: the ledger and the wall time
        return Invocation(argv, child_env(call_id), call.prompt, call.cwd, unsupported)

    def parse(
        self, caps: AgentCapabilities, call: AgentCall, inv: Invocation, done: Supervised
    ) -> AgentRunResult:
        work = Path(inv.argv[inv.argv.index("--output-schema") + 1]).parent
        try:
            return _parse(caps, call, inv, done)
        finally:
            shutil.rmtree(work, ignore_errors=True)


def _parse(caps: AgentCapabilities, call: AgentCall, inv: Invocation, done: Supervised) -> AgentRunResult:
    base: dict[str, Any] = {
        "agent": AGENT,
        "version": caps.version,
        "duration_seconds": done.duration_seconds,
        "exit_code": done.returncode,
        "argv": [a if len(a) <= 200 else f"<{len(a)} chars>" for a in inv.argv],
        "unsupported_optional": list(inv.unsupported_optional),
    }
    if done.timed_out:
        return AgentRunResult(
            **base, ok=False, error_class="timeout", error=f"exceeded {call.timeout_seconds}s"
        )
    events: list[dict[str, Any]] = []
    for line in done.stdout.splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if isinstance(ev, dict):
            events.append(ev)
    usage: dict[str, int] = {}
    for ev in events:
        if ev.get("type") == "turn.completed" and isinstance(ev.get("usage"), dict):
            for key, v in ev["usage"].items():
                if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
                    name = USAGE_KEYS.get(key, f"other:{key}")
                    usage[name] = usage.get(name, 0) + v
    base["usage"] = usage or None
    base["session_id"] = next(
        (str(e["thread_id"]) for e in events if e.get("type") == "thread.started"), None
    )
    if UNTRUSTED in done.stderr or any(UNTRUSTED in json.dumps(e) for e in events):
        # the project's hook (the guard) did not load: whatever the run did, it ran unguarded (G12-S2)
        return AgentRunResult(
            **base,
            ok=False,
            error_class="capability_missing",
            error="Codex did not load the project's hook (project not trusted): the call ran unguarded",
        )
    failed = [e for e in events if e.get("type") in ("turn.failed", "error")]
    if done.returncode != 0 or failed:
        why = json.dumps(failed[-1])[:500] if failed else (done.stderr[-500:] or f"exit {done.returncode}")
        return AgentRunResult(**base, ok=False, error_class="cli_error", error=why)
    messages = [
        e["item"].get("text")
        for e in events
        if e.get("type") == "item.completed"
        and isinstance(e.get("item"), dict)
        and e["item"].get("type") == "agent_message"
    ]
    final = messages[-1] if messages else None
    try:
        structured = json.loads(final) if isinstance(final, str) else None
    except ValueError:
        structured = None
    if not isinstance(structured, dict):
        return AgentRunResult(**base, ok=False, error_class="invalid_json", error="no structured answer")
    try:
        jsonschema.validate(structured, dict(call.output_schema))
    except jsonschema.ValidationError as exc:
        return AgentRunResult(
            **base, ok=False, structured=structured, error_class="schema_violation", error=exc.message[:500]
        )
    # Codex reports tokens, not a cost: the cost is unknown unless a person's price table prices it (G09)
    return AgentRunResult(**base, ok=True, structured=structured, cost_unknown=True, cost_source="unknown")


if __name__ == "__main__":
    raise SystemExit(hook_main())
