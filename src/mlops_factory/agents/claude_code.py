"""Claude Code's PreToolUse hook input and output, translated to and from `factory.guard/v1` (G07).

Tool kinds: Claude Code's file tools are `read`/`write`, `Bash` is `shell`, `WebFetch`/`WebSearch` are
`network`, `mcp__<server>__<tool>` is `mcp`, every other name is `unknown` (the guard refuses them inside the
loop; interactively it allows them, as the hook did before G07). `.claude/settings.json` sends every tool to
the hook (matcher `*`, G07-S3): a tool the matcher does not name would never reach the guard.

Answer: Claude Code reads `hookSpecificOutput.permissionDecision = "deny"` (exit 0). A guard failure inside
the loop is answered with exit 2 by `harness/hooks.py`, the only exit code Claude Code treats as a refusal.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mlops_factory.agents.guard import GuardDecision, GuardRequest, ToolKind

AGENT = "claude_code"
WRITE_TOOLS = frozenset({"Write", "Edit", "MultiEdit", "NotebookEdit"})
READ_TOOLS = frozenset({"Read", "Grep", "Glob", "NotebookRead"})
SHELL_TOOLS = frozenset({"Bash"})
NETWORK_TOOLS = frozenset({"WebFetch", "WebSearch"})
PATH_KEYS = ("file_path", "notebook_path", "path")
# Claude Code's own project memory: writable interactively, never inside the loop
MEMORY_DIR = Path.home() / ".claude" / "projects"


def tool_kind(tool: str) -> ToolKind:
    if tool in WRITE_TOOLS:
        return "write"
    if tool in READ_TOOLS:
        return "read"
    if tool in SHELL_TOOLS:
        return "shell"
    if tool in NETWORK_TOOLS:
        return "network"
    if tool.startswith("mcp__"):
        return "mcp"
    return "unknown"


def _text(v: Any) -> str:
    """A string the guard can hold: a lone surrogate (invalid UTF-16 that JSON can carry) becomes U+FFFD,
    as Node does when it writes the text, instead of failing validation outside the decision (G07 review)."""
    s = v if isinstance(v, str) else str(v)
    return s.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def to_guard(payload: Any) -> GuardRequest:
    """The guard request of one PreToolUse payload. An input that is not the documented shape is returned as
    `readable=False` (refused in strict mode), never guessed."""
    if not isinstance(payload, dict):
        return GuardRequest(agent=AGENT, tool_kind="unknown", readable=False)
    tool = payload.get("tool_name")
    tin = payload.get("tool_input")
    if tin is None:
        tin = {}
    if not isinstance(tool, str) or not isinstance(tin, dict):
        return GuardRequest(agent=AGENT, tool_kind="unknown", tool_name=str(tool or ""), readable=False)
    kind = tool_kind(tool)
    paths: list[str] = []
    command: str | None = None
    if kind in ("read", "write"):
        raw = next((tin[k] for k in PATH_KEYS if isinstance(tin.get(k), str) and tin.get(k)), None)
        paths = [_text(raw)] if raw is not None else []
    elif kind == "shell":
        command = _text(tin.get("command", ""))
    scratch = payload.get("scratchpad_dir")
    return GuardRequest(
        agent=AGENT,
        tool_kind=kind,
        tool_name=_text(tool),
        paths=paths,
        command=command,
        # a falsy cwd means "the project root", as it did in the hook before G07
        cwd=_text(payload["cwd"]) if payload.get("cwd") else None,
        session_id=_opt_str(payload.get("session_id")),
        subagent_id=_text(payload["agent_id"]) if payload.get("agent_id") else None,
        subagent_type=_opt_str(payload.get("agent_type")),
        scratch_dirs=[_text(scratch)] if scratch else [],
        memory_dirs=[str(MEMORY_DIR)],
    )


def to_hook_output(decision: GuardDecision) -> dict[str, Any] | None:
    """Claude Code's answer: nothing to allow (the normal permission flow continues), a deny otherwise."""
    if not decision.denied:
        return None
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": decision.reason or "[factory] denied",
        }
    }


def _opt_str(v: Any) -> str | None:
    return None if v is None else _text(v)
