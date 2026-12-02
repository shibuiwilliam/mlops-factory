"""Claude Code hook entry point (H02).

Invoked by `.claude/hooks/factory_hook.sh <Event>` with the hook payload on stdin.

Design (docs/dev/adr/0006-claude-adapter-and-hooks.md):
- Hooks are supplementary. Real limits live in the controller/executor; a hook
  error (any exit code other than 2) never blocks work.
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
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mlops_factory.layout import STATUS_DOC
from mlops_factory.pathrules import is_secret, match_any, resolve_inside

REENTRY_ENV = "FACTORY_IN_HOOK"
WRITE_TOOLS = {"Write", "Edit", "MultiEdit", "NotebookEdit"}
READ_TOOLS = {"Read", "Grep", "Glob", "NotebookRead"}
PATH_KEYS = ("file_path", "notebook_path", "path")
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
MAX_CONTEXT = 9000


def console_write_attempt(cmd: str) -> bool:
    """A HINT, not a boundary: whether a Bash command looks like a request to the console's write API.

    It says yes when the command names `/api/operations` and either (a) one of its simple commands is an HTTP
    client (curl, wget, httpie ...) and that same simple command names the route (a backslash-newline
    continuation is one command), or (b) one is a script interpreter and the command (a heredoc or `-c` text)
    names a network library.

    What it does NOT catch, by design and by lack of effort: `bash -c '...'`, `sh -c`, `eval`, `xargs curl`,
    `env curl` after another word, `find -exec`, a script file that is run, a python or node program that
    calls a shell, a route built from pieces, any other client or language, and anything that does not
    spell the route in the command text. False positives exist too: a developer command that quotes the
    route next to a network word (a test script that imports `httpx`, a heredoc that edits a file mentioning
    `fetch`) is denied; the Edit and Write tools, which this hook does not screen for this, are the way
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


def _root(payload: dict[str, Any]) -> Path:
    env = os.environ.get("CLAUDE_PROJECT_DIR") or os.environ.get("FACTORY_PROJECT_ROOT")
    if env:
        return Path(env).resolve()
    from mlops_factory.paths import find_project_root

    return find_project_root(Path(payload.get("cwd") or ".")).resolve()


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


def _deny(reason: str) -> dict[str, Any]:
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": f"[factory] {reason}",
        }
    }


def pre_tool_use(payload: dict[str, Any], root: Path) -> dict[str, Any] | None:
    tool = str(payload.get("tool_name", ""))
    tin = payload.get("tool_input") or {}
    cwd = payload.get("cwd")
    active = _active(root)
    loop = bool(active and active.get("mode") == "loop")

    if tool in WRITE_TOOLS or tool in READ_TOOLS:
        raw = next((tin[k] for k in PATH_KEYS if isinstance(tin.get(k), str) and tin.get(k)), None)
        if raw is None:
            return None
        rel = resolve_inside(root, raw, cwd)
        if tool in WRITE_TOOLS:
            if rel is None:
                if _outside_write_allowed(raw, cwd, payload, loop):
                    return None
                return _deny(f"write outside the project: {raw}")
            if match_any(rel, WRITE_ALWAYS_DENY):
                return _deny("runtime state and evidence are written by the controller, not by file tools")
            if is_secret(rel):
                return _deny(f"secret material: {rel}")
            agent_id = payload.get("agent_id")
            if agent_id:  # a subagent in parallel development (ADR-0014)
                from mlops_factory.harness.parallel import subagent_write_decision

                why = subagent_write_decision(root, str(agent_id), payload.get("agent_type"), rel)
                if why is not None:
                    return _deny(why)
            if loop and active is not None:
                try:
                    return _loop_write_decision(root, rel, active)
                except Exception as exc:  # noqa: BLE001 - inside the loop a broken check must fail closed
                    return _deny(f"policy check failed ({type(exc).__name__}); refusing inside the loop")
            return None
        # read-like tools
        if rel is None:
            return None  # outside the project: not this hook's concern
        if is_secret(rel):
            return _deny(f"secret material is not readable into context: {rel}")
        if match_any(rel, (".factory/**",)) and not match_any(rel, FACTORY_READABLE):
            return _deny(
                "raw/derived data, labels and operator material stay out of the context; "
                "use EDA reports and manifests instead"
            )
        return None

    if tool == "Bash":
        cmd = str(tin.get("command", ""))
        # A subagent, the bounded loop's Claude child, and any session while a loop runs never verify
        # or complete a task themselves: the controller does (ADR-0014; H04 review).
        loop_child = os.environ.get("FACTORY_CLAUDE_CHILD") == "1"
        if payload.get("agent_id") or loop or loop_child:
            from mlops_factory.harness.parallel import is_orchestrator_only

            if is_orchestrator_only(cmd):
                return _deny(
                    "verify/done/sweep/release run only in the orchestrator, one task at a time "
                    "(ADR-0014); inside the bounded loop the controller runs them (ADR-0031)"
                )
        segments = re.split(r"&&|\|\||[;|\n]", cmd)  # each simple command of a pipeline/list
        if any(BASH_ALWAYS_DENY_LINE.search(seg) for seg in segments):
            return _deny("starting Claude with --dangerously-skip-permissions is not allowed")
        if console_write_attempt(cmd):
            return _deny(
                "the agent does not call the console's write API (/api/operations/...): stop, resume, cancel "
                "and review are a person's operations (use the console screen or the CLI). Auxiliary "
                "refusal: the console's own checks and its audit stand regardless (ADR-0073)"
            )
        if loop:
            for frag in BASH_LOOP_DENY:
                if frag in cmd:
                    return _deny(f"not allowed inside the bounded loop ({frag})")
    return None


def _outside_write_allowed(raw: str, cwd: str | None, payload: dict[str, Any], loop: bool) -> bool:
    """Session scratchpad (always) and Claude Code's own project memory (interactive only)."""
    p = Path(raw).expanduser()
    p = (p if p.is_absolute() else Path(cwd or ".") / p).resolve()
    allowed: list[Path] = []
    if payload.get("scratchpad_dir"):
        allowed.append(Path(str(payload["scratchpad_dir"])).resolve())
    if not loop:
        allowed.append((Path.home() / ".claude" / "projects").resolve())
    return any(p == a or a in p.parents for a in allowed)


def _loop_write_decision(root: Path, rel: str, active: dict[str, Any]) -> dict[str, Any] | None:
    """Ask the C02 decision function (the controller's rules) about a loop write."""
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

    case = active.get("case") or "anomaly"
    try:
        auto = load_document(root / "contracts/cases" / case / "autonomy.yaml", expect=AutonomyContract)
        policy = load_policy(root)
    except Exception as exc:  # noqa: BLE001 - fail closed inside the loop
        return _deny(f"policy unavailable: {type(exc).__name__}")
    assert isinstance(auto, AutonomyContract)
    allowed = list(active.get("allowed_paths") or [])
    if not allowed or not match_any(rel, allowed):
        return _deny(f"path not in task {active.get('task_id')} allowed_paths: {rel}")
    token = "loop-session"  # noqa: S105 - not a secret: in-process identity for decide()
    ctx = PolicyContext(
        policy=policy,
        autonomy=auto,
        now=datetime.now(UTC),
        token_hashes={"claude-loop": (hash_token(token), Role.agent)},
    )
    d = decide(
        OperationRequest("edit_source", ActorClaim("claude-loop", Role.agent, token), case=case, paths=[rel]),
        ctx,
    )
    return None if d.allowed else _deny("; ".join(d.reasons))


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


def handle(event: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
    if os.environ.get(REENTRY_ENV) == "1":
        return 0, None
    os.environ[REENTRY_ENV] = "1"
    root = _root(payload)
    out: dict[str, Any] | None = None
    if event == "PreToolUse":
        out = pre_tool_use(payload, root)
        if out is not None:
            reason = out["hookSpecificOutput"]["permissionDecisionReason"]
            _log(
                root, {"event": "pre_tool_use_deny", "tool_name": payload.get("tool_name"), "reason": reason}
            )
    elif event == "SessionStart":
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


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    event = args[0] if args else ""
    try:
        payload = json.loads(sys.stdin.read() or "{}")
        if not isinstance(payload, dict):
            payload = {}
    except ValueError:
        payload = {}
    try:
        code, out = handle(event, payload)
    except Exception as exc:  # noqa: BLE001 - a broken hook must not block work (exit != 2)
        print(f"factory hook error: {type(exc).__name__}: {exc}"[:300], file=sys.stderr)
        return 1
    if out is not None:
        print(json.dumps(out, ensure_ascii=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
