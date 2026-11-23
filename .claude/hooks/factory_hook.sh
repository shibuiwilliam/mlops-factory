#!/bin/sh
# MLOps Factory hook shim (H02). Runs the project's locked Python in isolated
# mode (-I: no cwd/PYTHONPATH/user-site on sys.path). A missing environment is a
# non-blocking hook error (exit 1), never a silent allow of protected actions:
# the controller re-checks every critical rule itself.
ROOT="${CLAUDE_PROJECT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || { echo "factory hook: $PY missing (run make setup)" >&2; exit 1; }
CLAUDE_PROJECT_DIR="$ROOT" exec "$PY" -I -m mlops_factory.harness.hooks "$@"
