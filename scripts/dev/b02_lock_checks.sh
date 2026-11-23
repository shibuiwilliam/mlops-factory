#!/usr/bin/env bash
# B02: rebuild from an empty venv using only the lock, check Intel CPU-core
# wheels, and audit dependencies. Writes results under .factory/evidence/B02/.
set -uo pipefail
cd "$(dirname "$0")/../.."
OUT=.factory/evidence/B02
mkdir -p "$OUT"
TMPV=$(mktemp -d)/venv
start=$(date +%s)
UV_PROJECT_ENVIRONMENT="$TMPV" uv sync --frozen --no-install-project --all-groups >"$OUT/rebuild.log" 2>&1
rc_sync=$?
"$TMPV/bin/python" -c "import pydantic, sklearn, skops, mlflow, duckdb, torch, timm, sentence_transformers, evidently; print('imports-ok')" >>"$OUT/rebuild.log" 2>&1
rc_import=$?
end=$(date +%s)
echo "{\"rebuild_exit\": $rc_sync, \"import_exit\": $rc_import, \"seconds\": $((end-start))}" > "$OUT/rebuild.json"
rm -rf "$(dirname "$TMPV")"
# Intel Mac: CPU core (project dependencies only) must have binary wheels
uv export --frozen --no-hashes --no-dev --no-emit-project --format requirements-txt > "$OUT/core-requirements.txt" 2>/dev/null
# antlr4-python3-runtime ships only a pure-Python sdist (it came with DVC, retired in J04, and is no longer
# in the lock); the exclusion is kept so that a package like it is still recorded separately.
grep -v '^antlr4-python3-runtime' "$OUT/core-requirements.txt" > "$OUT/core-requirements-binary.txt"
uv pip compile --python-version 3.12 --python-platform x86_64-apple-darwin --only-binary :all: \
  "$OUT/core-requirements-binary.txt" -o "$OUT/intel-core-resolved.txt" >"$OUT/intel-core.log" 2>&1
echo "{\"intel_core_binary_resolution_exit\": $?}" > "$OUT/intel.json"
# Vulnerability audit of the locked environment (needs network)
uv export --frozen --no-hashes --all-groups --no-emit-project --format requirements-txt > "$OUT/all-requirements.txt" 2>/dev/null
IGNORES=$(.venv/bin/python -c "import yaml;print(' '.join('--ignore-vuln '+e['id'] for e in yaml.safe_load(open('assets/audit-exceptions.yaml'))['exceptions']))")
.venv/bin/pip-audit -r "$OUT/all-requirements.txt" --no-deps --disable-pip $IGNORES --format json -o "$OUT/pip-audit.json" >"$OUT/pip-audit.log" 2>&1
echo "{\"pip_audit_exit\": $?}" > "$OUT/audit.json"
cat "$OUT/rebuild.json" "$OUT/intel.json" "$OUT/audit.json"
