#!/bin/sh
# MLOps Factory hook shim (H02). Runs the project's locked Python in isolated
# mode (-I: no cwd/PYTHONPATH/user-site on sys.path). The controller re-checks
# every critical rule itself; the hook is an early notice.
#
# Exit codes (Claude Code): 0 answers, 2 refuses the call, anything else is a
# non-blocking error. Interactively a broken hook (a missing environment, an
# import error) stays non-blocking. In strict mode (G07: a process the factory
# started for an agent, or while the bounded loop runs) a PreToolUse hook that
# fails in any way refuses the call (exit 2): a broken guard never lets a tool
# call through.
ROOT="${CLAUDE_PROJECT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
PY="$ROOT/.venv/bin/python"
EVENT="$1"

strict() {
  [ "$FACTORY_AGENT_SESSION" = "1" ] && return 0
  [ "$FACTORY_CLAUDE_CHILD" = "1" ] && return 0
  grep -Eq '"mode"[[:space:]]*:[[:space:]]*"loop"' "$ROOT/.factory/runtime/active_task.json" 2>/dev/null
}

if [ ! -x "$PY" ]; then
  echo "factory hook: $PY missing (run make setup)" >&2
  if [ "$EVENT" = "PreToolUse" ] && strict; then
    echo "[factory] the guard cannot run; refusing inside the loop" >&2
    exit 2
  fi
  exit 1
fi
CLAUDE_PROJECT_DIR="$ROOT" "$PY" -I -m mlops_factory.harness.hooks "$@"
rc=$?
if [ "$EVENT" = "PreToolUse" ] && [ "$rc" -ne 0 ] && [ "$rc" -ne 2 ] && strict; then
  echo "[factory] the guard failed (exit $rc); refusing inside the loop" >&2
  exit 2
fi
exit "$rc"
