"""Claude Code hook entry point (H02).

Invoked by `.claude/hooks/factory_hook.sh <Event>` with the hook payload on stdin.

Design (docs/dev/adr/0006-claude-adapter-and-hooks.md):
- Hooks are supplementary. Real limits live in the controller/executor. Interactively a hook
  error (any exit code other than 2) never blocks work. In strict mode (the bounded loop, or a
  process the factory started for an agent) a PreToolUse failure refuses the call: `main` exits 2,
  and the shell shim turns any other failure (an import error, a missing environment) into exit 2
  (G07). A hook that times out is still a non-blocking error for Claude Code (limit).
- PreToolUse goes through the agent-neutral guard (`agents.guard`, `factory.guard/v1`, G07); the
  rules below are the guard's.
- Always enforced (interactive and loop): file tools must not write `.factory/**`
  or outside the project, and must not read secrets, raw/derived data, operator
  material or acceptance labels.
- Loop mode only (`.factory/runtime/active_task.json` with mode=loop): writes are
  checked with the C02 decision function against the task's allowed paths and
  protected paths, and Stop requires passing evidence from the current snapshot.
- Always enforced, Bash: an agent's command that sends a request to the management console's write API
  (`/api/operations/...`) with an HTTP client or a script interpreter is refused (Y20, ADR-0073 decision 7).
  THIS IS AN AUXILIARY REFUSAL, NOT A GUARANTEE (CLAUDE.md §3: hooks are supplementary): the console has no
  login, so anything on this Mac that can reach its loopback port can operate it, and a command can reach it
  in ways a text match cannot see (a script file, string concatenation, another client). The controls that
  hold stay in the console and the controller: Host, Origin and CSRF checks, the operating subject's human
  role through `policy.decide`, the audit intent row, and the audit itself (`via=console_open`), which is
  where a self-approval would be found after the fact.
- Re-entry guard: a hook never runs nested inside another hook, and never starts
  Claude or training.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from mlops_factory.layout import STATUS_DOC

REENTRY_ENV = "FACTORY_IN_HOOK"
# The rules moved to the agent-neutral guard (G07, `factory.guard/v1`); the names stay importable here.
from mlops_factory.agents.claude_code import PATH_KEYS, READ_TOOLS, WRITE_TOOLS  # noqa: E402
from mlops_factory.agents.guard import (  # noqa: E402
    BASH_ALWAYS_DENY_LINE,
    BASH_LOOP_DENY,
    CONSOLE_HTTP_CLIENT,
    CONSOLE_SCRIPT_CLIENT,
    CONSOLE_WRITE_API,
    FACTORY_READABLE,
    NETWORK_LIBRARY,
    WRITE_ALWAYS_DENY,
    console_write_attempt,
)

__all__ = [
    "BASH_ALWAYS_DENY_LINE",
    "BASH_LOOP_DENY",
    "CONSOLE_HTTP_CLIENT",
    "CONSOLE_SCRIPT_CLIENT",
    "CONSOLE_WRITE_API",
    "FACTORY_READABLE",
    "NETWORK_LIBRARY",
    "PATH_KEYS",
    "READ_TOOLS",
    "WRITE_ALWAYS_DENY",
    "WRITE_TOOLS",
    "console_write_attempt",
    "handle",
    "main",
    "pre_tool_use",
]

MAX_CONTEXT = 9000


def _root(payload: Any) -> Path:
    env = os.environ.get("CLAUDE_PROJECT_DIR") or os.environ.get("FACTORY_PROJECT_ROOT")
    if env:
        return Path(env).resolve()
    from mlops_factory.paths import find_project_root

    cwd = payload.get("cwd") if isinstance(payload, dict) else None
    return find_project_root(Path(cwd or ".")).resolve()


def _active(root: Path) -> dict[str, Any] | None:
    p = root / ".factory" / "runtime" / "active_task.json"
    try:
        data: dict[str, Any] = json.loads(p.read_text())
        return data
    except (OSError, ValueError):
        return None


def _log(root: Path, record: dict[str, Any]) -> None:
    try:
        from mlops_factory.obs.log import JsonlLogger

        JsonlLogger(root / ".factory" / "logs" / "hooks.jsonl", max_bytes=2 * 1024 * 1024).log(
            record.pop("event"), **record
        )
    except Exception:  # noqa: BLE001, S110 - logging must never break a hook
        pass


def pre_tool_use(payload: Any, root: Path) -> dict[str, Any] | None:
    """Claude Code's tool call through the agent-neutral guard (G07): translate, decide, answer."""
    from mlops_factory.agents import claude_code
    from mlops_factory.agents.guard import context_for, decide

    return claude_code.to_hook_output(decide(claude_code.to_guard(payload), context_for(root)))


def session_start(_payload: dict[str, Any], root: Path) -> dict[str, Any]:
    active = _active(root)
    lines = [
        "MLOps Factory: read CLAUDE.md and the active task before acting.",
        "Never load raw SMS text, images, customer histories or labels into the conversation; "
        "use EDA reports and manifests.",
    ]
    if active:
        lines.append(f"Active task: {active.get('task_id')} (mode={active.get('mode')}).")
        budget = active.get("budget") or {}
        if budget:
            lines.append("Remaining budget: " + ", ".join(f"{k}={v}" for k, v in budget.items()))
        if active.get("mode") == "loop":
            lines.append(
                "Finish only with passing `make verify TASK=<ID>` evidence from the current sources."
            )
    else:
        lines.append("No active task is set (interactive bootstrap). Status: " + STATUS_DOC + ".")
    text = "\n".join(lines)[:MAX_CONTEXT]
    return {"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": text}}


def post_tool_use(payload: dict[str, Any], root: Path, *, failure: bool) -> None:
    if not failure and payload.get("agent_id") and payload.get("tool_name") == "Bash":
        from mlops_factory.harness.parallel import bind_after_claim

        bind_after_claim(
            root, str(payload["agent_id"]), str((payload.get("tool_input") or {}).get("command", ""))
        )
    rec: dict[str, Any] = {
        "event": "post_tool_use_failure" if failure else "post_tool_use",
        "tool_name": payload.get("tool_name"),
        "tool_use_id": payload.get("tool_use_id"),
        "duration_ms": payload.get("duration_ms"),
        "session_id": payload.get("session_id"),
    }
    if failure:
        err = str(payload.get("error", ""))
        rec["error_head"] = err.splitlines()[0][:200] if err else ""
        rec["is_interrupt"] = bool(payload.get("is_interrupt"))
    else:
        body = json.dumps(payload.get("tool_response"), sort_keys=True, default=str).encode()
        rec["response_bytes"] = len(body)
        rec["response_sha256"] = hashlib.sha256(body).hexdigest()
    _log(root, rec)


def stop(payload: dict[str, Any], root: Path) -> dict[str, Any] | None:
    if payload.get("stop_hook_active"):
        return None  # already continuing because of a stop hook: never block twice
    active = _active(root)
    if not active or active.get("mode") != "loop" or not active.get("require_evidence_on_stop"):
        return None
    task = str(active.get("task_id"))
    from mlops_factory.harness.evidence import latest_evidence
    from mlops_factory.harness.tasks import source_current
    from mlops_factory.snapshot import take_snapshot

    found = latest_evidence(root / ".factory" / "evidence" / task)
    current = take_snapshot(root)
    # records (hand-off, report, status page, evidence summaries) may change after verification (I07)
    if found and found[1].status == "pass" and source_current(found[1], current):
        return None
    why = "no passing evidence" if not found or found[1].status != "pass" else "sources changed after verify"
    return {
        "decision": "block",
        "reason": f"[factory] {why} for {task}: run `make verify TASK={task}` "
        "or report the failure; do not claim completion.",
    }


def handle(event: str, payload: Any) -> tuple[int, dict[str, Any] | None]:
    """`payload` is the decoded stdin; anything but an object reaches only the guard (as unreadable input)."""
    if os.environ.get(REENTRY_ENV) == "1":
        return 0, None
    os.environ[REENTRY_ENV] = "1"
    root = _root(payload)
    out: dict[str, Any] | None = None
    if event == "PreToolUse":
        out = pre_tool_use(payload, root)
        if out is not None:
            reason = out["hookSpecificOutput"]["permissionDecisionReason"]
            tool = payload.get("tool_name") if isinstance(payload, dict) else None
            _log(root, {"event": "pre_tool_use_deny", "tool_name": tool, "reason": reason})
        return 0, out
    if not isinstance(payload, dict):
        payload = {}
    if event == "SessionStart":
        out = session_start(payload, root)
    elif event == "PostToolUse":
        post_tool_use(payload, root, failure=False)
    elif event == "PostToolUseFailure":
        post_tool_use(payload, root, failure=True)
    elif event == "Stop":
        out = stop(payload, root)
        if out is not None:
            _log(root, {"event": "stop_blocked", "reason": out["reason"]})
    return 0, out


UNREADABLE = object()  # stdin that is not JSON: the guard's unreadable input


def _strict_now() -> bool:
    """Inside the loop or a process the factory started for an agent (G07-S2): a guard failure refuses."""
    from mlops_factory.agents.guard import is_agent_child, read_active

    if is_agent_child():
        return True
    try:
        active = read_active(_root({}))
    except Exception:  # noqa: BLE001 - cannot tell: not strict (an interactive hook never blocks on error)
        return False
    return bool(active and active.get("mode") == "loop")


def main(argv: list[str] | None = None) -> int:
    """Exit codes (Claude Code): 0 with the answer on stdout; 2 refuses the call (the reason on stderr); any
    other code is a non-blocking hook error. PreToolUse in strict mode never ends with a non-blocking error:
    a guard failure there exits 2 (G07-S2)."""
    args = sys.argv[1:] if argv is None else argv
    event = args[0] if args else ""
    payload: Any
    try:
        payload = json.loads(sys.stdin.read() or "{}")
    except (ValueError, RecursionError, MemoryError):  # deep nesting is unreadable too (G07 review)
        payload = UNREADABLE
    if event != "PreToolUse" and not isinstance(payload, dict):
        payload = {}
    try:
        code, out = handle(event, payload)
    except Exception as exc:  # noqa: BLE001 - interactive: a broken hook must not block work (exit != 2)
        msg = f"factory hook error: {type(exc).__name__}: {exc}"[:300]
        if event == "PreToolUse" and _strict_now():
            print(f"[factory] guard failed ({type(exc).__name__}); refusing inside the loop", file=sys.stderr)
            return 2
        print(msg, file=sys.stderr)
        return 1
    if out is not None:
        print(json.dumps(out, ensure_ascii=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
