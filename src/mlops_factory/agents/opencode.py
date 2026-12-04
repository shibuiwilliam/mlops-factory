"""OpenCode: the guard translator, the plugin and the adapter; an OS boundary is required (G13, ADR-0080).

OpenCode is not a sandbox: its documentation says the shell "runs with the host user's filesystem, process,
and network authority", and its permissions allow everything by default. So the adapter REQUIRES, for every
tier, what only a verified OS boundary gives (`read_deny`, `write_confinement`, `network_block`: G10): a call
without one is refused before anything starts (G13-S1).

Nothing here has been seen running: OpenCode is not installed on this machine and, by the person's decision of
2026-12-05, is not installed for this work. What the code follows (documentation read 2026-12-05, plus the
plugin shape of the 1.x series, whose authoring page was unreachable):

- plugins: `.js`/`.ts` files in `.opencode/plugins/` are loaded; a plugin returns hooks, and
  `tool.execute.before(input, output)` sees `input.tool` and `output.args`; throwing refuses the call. The
  generated plugin (`PLUGIN`) asks this module's hook process and throws on a deny AND on any failure (no
  answer, unreadable answer, missing guard), so a broken guard never lets a call through;
- tool names: `read`, `glob`, `grep`, `list`, `edit`, `write`, `patch`, `bash` (1.x) / `shell` (2.x), `task` /
  `subagent`, `webfetch`, `websearch`, `todowrite`, ...; file arguments `filePath` (1.x) or `path` (2.x), a
  patch in `patchText` with `*** Add File` / `*** Update File` / `*** Delete File` sections;
- AGENTS.md wins over CLAUDE.md in a directory; `OPENCODE_DISABLE_CLAUDE_CODE=1` also skips `.claude` skills;
- `opencode run --format json` (1.x): JSON lines; a `text` part carries the answer, a `step_finish` part the
  tokens and a cost estimate. NOT documented on the pages read; parsed defensively.

What a plugin that fails to LOAD does is not documented: the canary (`HOOK_RECORD`, written by a person's
`real_opencode` run showing a refused call) is the only thing that credits `hook_guard`.
"""

from __future__ import annotations

import json
import math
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
    BOUNDARY_CAPABILITIES,
    AdapterRefused,
    AgentCall,
    AgentCapabilities,
    AgentRunResult,
    Capability,
    Invocation,
)
from mlops_factory.agents.codex import patch_paths
from mlops_factory.agents.guard import GuardDecision, GuardRequest, ToolKind
from mlops_factory.agents.supervisor import Supervised

AGENT = "opencode"
READ_TOOLS = frozenset({"read", "glob", "grep", "list"})
WRITE_TOOLS = frozenset({"edit", "write", "multiedit"})
PATCH_TOOLS = frozenset({"patch", "apply_patch"})
PATCH_KEYS = ("patchText", "patch", "command")
MAX_PROMPT_BYTES = 128 * 1024  # the prompt is an argument (no stdin): bounded, never "argument list too long"
SHELL_TOOLS = frozenset({"bash", "shell"})
NETWORK_TOOLS = frozenset({"webfetch", "websearch", "browser"})
PATH_KEYS = ("filePath", "path")
HOOK_RECORD = ".factory/agents/opencode/plugin-canary.json"
REQUIRED_FLAGS = ("--format",)
CALL_ENV = "FACTORY_OPENCODE_CALL"
ENV_ALLOW = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR", "TERM", "SHELL")
PLUGIN_PATH = ".opencode/plugins/factory-guard.js"


# ------------------------------------------------------------------ the guard translator


def _text(v: Any) -> str:
    s = v if isinstance(v, str) else str(v)
    return s.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def tool_kind(tool: str) -> ToolKind:
    if tool in READ_TOOLS:
        return "read"
    if tool in WRITE_TOOLS:
        return "write"
    if tool in PATCH_TOOLS:
        return "patch"
    if tool in SHELL_TOOLS:
        return "shell"
    if tool in NETWORK_TOOLS:
        return "network"
    return "unknown"  # task/subagent, todowrite, question, skill, execute, MCP tools ...


def to_guard(payload: Any) -> GuardRequest:
    """The guard request the plugin sends: `{tool, args, cwd, sessionID}`."""
    if not isinstance(payload, dict) or not isinstance(payload.get("tool"), str):
        return GuardRequest(agent=AGENT, tool_kind="unknown", readable=False)
    tool = payload["tool"]
    args = payload.get("args")
    args = {} if args is None else args
    base: dict[str, Any] = {
        "agent": AGENT,
        "tool_name": _text(tool),
        "cwd": _text(payload["cwd"]) if payload.get("cwd") else None,
        "session_id": _text(payload["sessionID"]) if payload.get("sessionID") else None,
    }
    kind = tool_kind(tool)
    if kind == "unknown" or kind == "network":
        return GuardRequest(**base, tool_kind=kind)
    if not isinstance(args, dict):
        return GuardRequest(**base, tool_kind=kind, readable=False)
    if kind in ("read", "write"):
        given = [args[k] for k in PATH_KEYS if k in args and args[k] is not None]
        # every path key present is judged; two that disagree, or one not text, is unreadable (G13 review)
        if any(not isinstance(v, str) or not v for v in given) or len(set(given)) > 1:
            return GuardRequest(**base, tool_kind=kind, readable=False)
        if kind == "write" and not given:
            return GuardRequest(**base, tool_kind="write", readable=False)
        return GuardRequest(**base, tool_kind=kind, paths=[_text(given[0])] if given else [])
    if kind == "patch":
        texts = [args[k] for k in PATCH_KEYS if k in args and args[k] is not None]
        text = texts[0] if len(texts) == 1 and isinstance(texts[0], str) else None
        paths = patch_paths(text) if text is not None else []
        if not paths:
            return GuardRequest(**base, tool_kind="patch", readable=False)
        return GuardRequest(**base, tool_kind="patch", paths=[_text(p) for p in paths])
    command = args.get("command", args.get("cmd"))
    if not isinstance(command, str):
        return GuardRequest(**base, tool_kind="shell", readable=False)
    return GuardRequest(**base, tool_kind="shell", command=_text(command))


def answer(decision: GuardDecision) -> dict[str, str]:
    return (
        {"decision": "deny", "reason": decision.reason or "[factory] denied"}
        if decision.denied
        else {"decision": "allow"}
    )


def hook_main(argv: list[str] | None = None) -> int:
    """`python -I -m mlops_factory.agents.opencode PreToolUse`, run by the generated plugin. Always prints an
    answer on success; any failure is a non-zero exit, which the plugin turns into a refusal."""
    from mlops_factory.agents.guard import context_for, decide

    args = sys.argv[1:] if argv is None else argv
    if (args[0] if args else "") != "PreToolUse":
        return 2
    payload: Any
    try:
        payload = json.loads(sys.stdin.read() or "{}")
    except (ValueError, RecursionError, MemoryError):
        payload = None
    try:
        from mlops_factory.paths import find_project_root

        cwd = payload.get("cwd") if isinstance(payload, dict) else None
        root = find_project_root(Path(str(cwd)) if cwd else Path.cwd(), use_env=True)
        out = answer(decide(to_guard(payload), context_for(root)))
    except Exception as exc:  # noqa: BLE001 - the plugin refuses on any failure
        print(f"[factory] the guard failed ({type(exc).__name__})", file=sys.stderr)
        return 2
    print(json.dumps(out, ensure_ascii=False))
    return 0


# ------------------------------------------------------------------ generated project files (render.EXTRA)


PLUGIN = """// MLOps Factory guard for OpenCode (G13). Generated by `factory agents render`; do not edit.
// Every tool call goes to the factory's guard first. A deny, a guard that cannot run, an unreadable answer or
// a missing guard all THROW, which refuses the call: a broken guard never lets a call through.
// NOT YET SEEN IN A REAL RUN (docs/user/guides/agents/opencode.md). OpenCode is no sandbox: the factory runs
// it only inside an OS boundary.
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, join } from "node:path";

import { fileURLToPath } from "node:url";

// the project is where THIS file lives (<root>/.opencode/plugins/factory-guard.js), never one found by
// searching; the guard's Python is the one the factory names (FACTORY_GUARD_PYTHON, outside any
// work tree), else the project's own environment (G13 review)
function projectRoot() {
  try {
    const root = dirname(dirname(dirname(fileURLToPath(import.meta.url))));
    return existsSync(join(root, ".opencode", "plugins", "factory-guard.js")) ? root : null;
  } catch {
    return null;
  }
}

export const FactoryGuard = async (ctx) => {
  const base = (ctx && (ctx.directory || ctx.worktree)) || process.cwd();
  return {
    "tool.execute.before": async (input, output) => {
      const root = projectRoot();
      if (!root) throw new Error("[factory] the guard is missing; refusing");
      const payload = JSON.stringify({
        tool: input && input.tool,
        args: (output && output.args) || {},
        cwd: base,
        sessionID: (input && input.sessionID) || null,
      });
      const python = process.env.FACTORY_GUARD_PYTHON || join(root, ".venv", "bin", "python");
      const args = ["-I", "-m", "mlops_factory.agents.opencode", "PreToolUse"];
      const run = spawnSync(python, args, {
        input: payload,
        encoding: "utf8",
        timeout: 15000,
      });
      if (run.error || run.status !== 0) {
        const why = run.error ? run.error.code : "exit " + run.status;
        throw new Error(`[factory] the guard failed (${why}); refusing`);
      }
      let decision;
      try {
        decision = JSON.parse(run.stdout);
      } catch {
        throw new Error("[factory] the guard's answer is unreadable; refusing");
      }
      if (!decision || decision.decision !== "allow") {
        throw new Error((decision && decision.reason) || "[factory] denied");
      }
    },
  };
};
"""

# `share` off: OpenCode can publish a session to a public link (design 20: the sharing feature is disabled)
CONFIG = {"$schema": "https://opencode.ai/config.json", "share": "disabled"}


def plugin_js(_root: Path) -> str:
    return PLUGIN


def config_json(_root: Path) -> str:
    return json.dumps(CONFIG, indent=2) + "\n"


# ------------------------------------------------------------------ the adapter


HOOK_FILES = (PLUGIN_PATH, "opencode.json")


def hook_digest(root: Path) -> str | None:
    """The digest of the plugin and config a canary ran against (None: one is missing)."""
    from mlops_factory.canonical import digest_bytes

    parts = []
    for rel in HOOK_FILES:
        p = root / rel
        if not p.is_file():
            return None
        parts.append(rel.encode() + b"\0" + p.read_bytes())
    return digest_bytes(b"\0".join(parts))


def hook_verified(root: Path, version: str) -> bool:
    """A person's `real_opencode` canary for this version and these very plugin and config files (a changed
    plugin, config or version counts for nothing; a same-user process can write the record: a limit)."""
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
    if "--format" in flags:
        have |= {"result_schema", "usage_report"}  # the adapter checks the answer against the schema itself
    if hook_ok and "--format" in flags:
        have.add("hook_guard")
    return AgentCapabilities(
        agent=AGENT, version=version, executable=executable, capabilities=frozenset(have), flags=flags
    )


class OpenCodeAdapter:
    name = AGENT
    call_env = CALL_ENV
    # OpenCode is no sandbox: whatever the tier, only a verified OS boundary may wrap it (G13-S1)
    requires: frozenset[Capability] = BOUNDARY_CAPABILITIES

    def __init__(
        self, executable: str = "opencode", *, root: Path | None = None, key_env: tuple[str, ...] = ()
    ) -> None:
        self.executable = executable
        self.root = root
        self.key_env = key_env  # the provider's key a person chose to hand to OpenCode (none by default)

    def probe(self, *, timeout: float = 30) -> AgentCapabilities:
        exe = shutil.which(self.executable) or (self.executable if Path(self.executable).exists() else None)
        if exe is None:
            raise AdapterRefused("cli_missing", f"cli_missing: {self.executable} not found")
        env = {k: v for k, v in os.environ.items() if k in ENV_ALLOW}
        try:
            ver = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=timeout, env=env)
            hlp = subprocess.run(
                [exe, "run", "--help"], capture_output=True, text=True, timeout=timeout, env=env
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise AdapterRefused("cli_incompatible", f"cli_incompatible: {type(exc).__name__}") from exc
        if ver.returncode != 0 or hlp.returncode != 0:
            raise AdapterRefused("cli_incompatible", "cli_incompatible: --version or run --help failed")
        version = (ver.stdout.strip().splitlines() or ["unknown"])[0][:80]
        flags = frozenset(re.findall(r"(--[a-zA-Z][a-zA-Z0-9-]+)", hlp.stdout + hlp.stderr))
        hook_ok = self.root is not None and hook_verified(self.root, version)
        return capabilities_of(exe, version, flags, hook_ok=hook_ok)

    def build(self, caps: AgentCapabilities, call: AgentCall, *, call_id: str) -> Invocation:
        missing = [f for f in REQUIRED_FLAGS if f not in caps.flags]
        if missing:
            raise AdapterRefused("cli_incompatible", f"cli_incompatible: {caps.version} lacks {missing}")
        if len(call.prompt.encode("utf-8")) > MAX_PROMPT_BYTES:
            raise AdapterRefused("refused_request", f"refused_request: prompt over {MAX_PROMPT_BYTES} bytes")
        env = {k: v for k, v in os.environ.items() if k in ENV_ALLOW or k in self.key_env}
        # its own configuration and data per call: no global plugin, MCP server or stored login (G13 review)
        own = Path(tempfile.mkdtemp(prefix=f"factory-opencode-{call_id[:12]}-"))
        env.update(
            {
                "XDG_CONFIG_HOME": str(own / "config"),
                "XDG_DATA_HOME": str(own / "data"),
                "XDG_STATE_HOME": str(own / "state"),
                "XDG_CACHE_HOME": str(own / "cache"),
                "FACTORY_GUARD_PYTHON": sys.executable,
                "FACTORY_AGENT_SESSION": "1",
                CALL_ENV: call_id,
                "PYTHONDONTWRITEBYTECODE": "1",
                # no .claude skills or CLAUDE.md: AGENTS.md is its contract
                "OPENCODE_DISABLE_CLAUDE_CODE": "1",
            }
        )
        argv = [caps.executable, "run", "--format", "json"]
        if call.model:
            argv += ["--model", call.model]
        schema = json.dumps(call.output_schema, separators=(",", ":"))
        ask = "Answer last with one JSON object matching this JSON Schema, and nothing else:"
        prompt = f"{call.prompt}\n\n{ask}\n{schema}"
        argv += ["--", prompt]
        # what the call asks that OpenCode's `run` cannot take: recorded, never dropped silently (G13 review)
        asked = (
            ("--max-turns", call.max_turns),
            ("--max-budget-usd", True),
            ("allowed_tools", call.allowed_tools),
            ("permission_mode", call.permission_mode != "dontAsk"),
            ("append_system_prompt", call.append_system_prompt),
            ("settings_path", call.settings_path),
        )
        unsupported = [f for f, v in asked if v]
        return Invocation(argv, env, "", call.cwd, unsupported)

    def parse(
        self, caps: AgentCapabilities, call: AgentCall, inv: Invocation, done: Supervised
    ) -> AgentRunResult:
        try:
            return _parse(caps, call, inv, done)
        finally:
            own = inv.env.get("XDG_CONFIG_HOME")
            if own:
                shutil.rmtree(Path(own).parent, ignore_errors=True)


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
    texts: list[str] = []
    usage: dict[str, int] = {}
    cost = 0.0
    cost_seen = True
    for ev in events:
        raw_part = ev.get("part")
        part: dict[str, Any] = raw_part if isinstance(raw_part, dict) else ev
        kind = ev.get("type") or part.get("type")
        if kind == "text" and isinstance(part.get("text"), str):
            texts.append(part["text"])
        if kind == "step_finish":
            raw_tokens = part.get("tokens")
            tokens: dict[str, Any] = raw_tokens if isinstance(raw_tokens, dict) else {}
            for key, name in (
                ("input", "input_tokens"),
                ("output", "output_tokens"),
                ("reasoning", "reasoning_tokens"),
            ):
                v = tokens.get(key)
                if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
                    usage[name] = usage.get(name, 0) + v
            raw_cache = tokens.get("cache")
            cache: dict[str, Any] = raw_cache if isinstance(raw_cache, dict) else {}
            for key, name in (("read", "cached_input_tokens"), ("write", "cache_write_tokens")):
                v = cache.get(key)
                if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
                    usage[name] = usage.get(name, 0) + v
            c = part.get("cost")
            if isinstance(c, int | float) and not isinstance(c, bool) and math.isfinite(c) and c >= 0:
                cost += float(c)
            else:
                cost_seen = False

    def kind_of(e: dict[str, Any]) -> Any:
        part = e.get("part")
        return e.get("type") or (part.get("type") if isinstance(part, dict) else None)

    steps = [e for e in events if kind_of(e) == "step_finish"]
    known = bool(steps) and cost_seen
    base.update(usage=usage or None, cost_usd=cost if known else None, cost_unknown=not known)
    base["cost_source"] = "cli_estimate" if known else "unknown"
    errors = [e for e in events if e.get("type") == "error"]
    if done.returncode != 0 or errors:
        why = json.dumps(errors[-1])[:500] if errors else (done.stderr[-500:] or f"exit {done.returncode}")
        return AgentRunResult(**base, ok=False, error_class="cli_error", error=why)
    final = texts[-1].strip() if texts else ""
    match = re.search(r"\{.*\}\s*$", final, re.DOTALL)
    try:
        structured = json.loads(match.group(0)) if match else None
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
    return AgentRunResult(**base, ok=True, structured=structured)


if __name__ == "__main__":
    raise SystemExit(hook_main())
