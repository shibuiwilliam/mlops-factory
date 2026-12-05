<!-- translation-of: docs/user/runbooks/mlflow.md sha256:e563e03aaaa41e3b161b0cc46ee8ad80d6dadea9d2e00a1513df613502d6152f -->
> English translation of [docs/user/runbooks/mlflow.md](../../../user/runbooks/mlflow.md). The Japanese original is canonical; if they differ, the original is right.

# Runbook: MLflow Tracking server (start, stop, backup, reconciliation, aliases and pinned versions)

Scope: `.factory/mlflow/` (R01). A procedure for a single Mac on loopback; this is not HA. MLflow is a **projection**; the source of truth for jobs is the control ledger (`docs/user/runbooks/control-ledger.md`). (For developers: docs/dev/adr/0015-mlflow-tracking.md)

| path | Content |
|---|---|
| `.factory/mlflow/mlflow.db` | Dedicated SQLite for tracking + registry (separate from the control DB) |
| `.factory/mlflow/artifacts/` | Run artifacts (through the server, `mlflow-artifacts:/`) |
| `.factory/mlflow/server.json` | The pid, start time, ownership token and port of the started server |
| `.factory/mlflow/server.log` | The server log (a `--- <時刻> start` line for each start) |
| `.factory/mlflow/home/` | The server's private HOME |

## Start, status, stop

There is a CLI (`factory mlflow start|status|stop|reconcile`; check with `--help`). In the M7 check on the real machine, MLflow was started inside `make demo` (○: `mlflow: ready`) and stopped with `factory stop` (○). There is no record in M7 of running the 3 CLI commands below directly (△).

| Command | Mark | Notes |
|---|---|---|
| `uv run factory mlflow start` | △ | Starts the server of `.factory/mlflow/mlflow.db` on a port of 127.0.0.1 (default 5001). The default wait is 300 seconds |
| `uv run factory mlflow status` | △ | Shows the state of the recorded server |
| `uv run factory mlflow stop` | △ | Stops only what it started itself (only when the pid, start time and token match) |

The way to call the same processing as the CLI directly from Python is as follows.

```bash
uv run --frozen python -c "from mlops_factory.paths import project_paths as p; from mlops_factory.tracking.server import start_server; print(start_server(p().ensure().mlflow, port=5001).describe())"
uv run --frozen python -c "from mlops_factory.paths import project_paths as p; from mlops_factory.tracking.server import server_status; print(server_status(p().mlflow))"
uv run --frozen python -c "from mlops_factory.paths import project_paths as p; from mlops_factory.tracking.server import stop_server; print(stop_server(p().mlflow))"
```

- UI: `http://127.0.0.1:5001` (loopback only). Only `127.0.0.1:5001`/`localhost:5001` are accepted as the Host header.
- Depending on load, starting takes 20 to 60 seconds or more (the default wait is 300 seconds). It does not return until `/health` becomes `OK`.
- If your own server is already running on the same port, it returns that handle (it does not start twice). If it is running on a different port, `AlreadyRunning`.
- If **the port is in use**, it fails with `PortInUse` and does nothing to the other process. Check the owner with `lsof -nP -iTCP:5001 -sTCP:LISTEN`; if it belongs to another project, do not stop it and use a different port.
- `stop` sends SIGTERM → 20 seconds → SIGKILL only to the group of processes whose pid, start time and environment-variable token match. A record that does not match (pid reuse after a Mac restart and so on) is only deleted as `stale`, and nothing is stopped.
- It does not need to be running all the time alongside training and load measurement (its RSS is about 520 MiB). With lite, start it only when you use it. (For developers: ADR-0015)

## MLflow was stopped or did not respond (X05)

While `TrackingUnavailable`, `record_or_queue` leaves the records in the outbox of the control ledger (kind `tracking.record`). The state of the jobs keeps progressing in the ledger. Start the server and then reconcile. `uv run factory mlflow reconcile` (the default of `--url` is `http://127.0.0.1:5001`) does the same processing, but according to the M7 record it has not been run (△). The following is the way to call it directly.

```bash
uv run --frozen python - <<'PY'
from mlops_factory.control.ledger import Ledger
from mlops_factory.paths import project_paths
from mlops_factory.tracking.mlflow_adapter import MlflowTracking
paths = project_paths().ensure()
store = MlflowTracking.for_server("http://127.0.0.1:5001", lock_dir=paths.locks / "tracking")
with Ledger(paths.control_db) as led:
    print(store.reconcile(led).to_json())
PY
```

| Report | Meaning | Human action |
|---|---|---|
| `replayed` | Replayed the records of the outbox (idempotent. If they already exist, nothing is added) | None |
| `attached` | Recorded `external_run_id` on a job for the first time (once per job) | None |
| `terminated` | Closed, as FAILED/KILLED, runs left `RUNNING` for failed/cancelled jobs | None |
| `missing` | A job with a trial key has neither a run nor an unsent record | The training side died before recording. Do not fabricate a run; if needed, rerun as a new attempt |
| `incomplete` | A run that succeeded but whose result has not arrived | Do not mark it FINISHED. Check the artifacts and the manifest, and either resend the records or do not make it a candidate |
| `conflicts` | Different content under the same trial/candidate key | Not fixed automatically. Find out which is correct and record it again with a new key |
| `unavailable` | Still not reaching it | Check the server and rerun. The ledger has not been changed |

If `changed` is false on a rerun, it has converged. Even if the registration response was lost, rerunning `ensure_model_version` with the same `candidate_key` returns the existing numeric version (no new version is created).

## Aliases and pinned versions

- An alias is a mutable pointer. `resolve_alias(name, "champion")` returns the numeric version **at that moment**.
- Release, evaluation and deployment records store `(model name, 数値version)` and the digest of the candidate bundle, not the alias. Even if the alias is moved later, the run, source and tags of the pinned numeric version do not change (checked by R01-S2).
- Registry stages are not used. `factory.candidate_key` is the identity of one candidate = one version, and `factory.duplicate_of` is a mark of a duplicate created by a bypassing writer or the like (the smallest version is the correct one).
- With native, the same OS user can edit the DB directly. Correctness before deployment is confirmed not only by the numeric version but also by matching the digests of the candidate bundle and the artifacts (R02).

## Backup and restore

The MLflow DB and artifacts are not the source of truth for backups (the control ledger, the object store and the asset manifest are). If you still want to keep the history shown in the UI:

```bash
# 1) serverを止める（停止中なら不要）
uv run --frozen python -c "from mlops_factory.paths import project_paths as p; from mlops_factory.tracking.server import stop_server; stop_server(p().mlflow)"
# 2) SQLiteの一貫したcopy（serverが動いていても安全なbackup API）とartifact
mkdir -p .factory/backups
uv run --frozen python -c "import sqlite3; s=sqlite3.connect('.factory/mlflow/mlflow.db'); d=sqlite3.connect('.factory/backups/mlflow-$(date -u +%Y%m%dT%H%M%SZ).db'); s.backup(d); d.close(); s.close()"
rsync -a .factory/mlflow/artifacts/ ".factory/backups/mlflow-artifacts-$(date -u +%Y%m%d)/"
```

Restore: stop the server, put back `mlflow.db` and the artifacts, start it, and then run the reconciliation above. Runs and versions created after the backup disappear from MLflow, but records left in the outbox are replayed; if an `external_run_id` already recorded on a job is not in MLflow, R02's freeze and deployment cannot resolve that run and stop (`KeyError`). Do not re-register that candidate; treat its evidence as invalidated. Backups count towards the storage limit of `.factory` (lite 3 GiB).

## Checking telemetry and external communication

```bash
curl -s http://127.0.0.1:5001/ajax-api/3.0/mlflow/ui-telemetry     # "disable_ui_telemetry": true
ps -E -p "$(python3 -c 'import json;print(json.load(open(".factory/mlflow/server.json"))["pid"])')" | tr ' ' '\n' | grep -E 'MLFLOW_DISABLE_TELEMETRY|DO_NOT_TRACK'
```

The server and the client run with `MLFLOW_DISABLE_TELEMETRY=true` and `DO_NOT_TRACK=true` (`tracking/env.py`). Job execution is disabled, and `--dev` is not used. The absence of communication has not been demonstrated by observing packets. (For developers: ADR-0015)
