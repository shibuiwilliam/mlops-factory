"""MLflow Tracking and Model Registry integration (R01).

- `env`: no-egress environment for the MLflow client and server (telemetry off, loopback without proxy).
- `server`: start/stop a loopback-only `mlflow server` on a dedicated SQLite backend.
- `mlflow_adapter`: `TrackingStore` implementation with idempotent runs/versions and ledger reconciliation.

Importing this package does not import mlflow (it takes tens of seconds on a loaded host).
"""
