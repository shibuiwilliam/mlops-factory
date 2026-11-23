"""No-egress environment for the MLflow client and server (R01; CLAUDE.md §3, §11).

Facts checked in the installed mlflow 3.18.0 (docs/dev/adr/0015-mlflow-tracking.md):
- `mlflow.telemetry.utils.is_telemetry_disabled()` honours `MLFLOW_DISABLE_TELEMETRY=true` and
  `DO_NOT_TRACK=true`; the client decides at `import mlflow` (`set_telemetry_client()`), and the
  server's UI-telemetry config fetch (`fetch_ui_telemetry_config`) uses the same switch.
- The only outbound URLs in the client/server code paths we use are the telemetry config and
  ingestion endpoints, so disabling telemetry removes the egress.
- `requests` (used by the client) honours proxy settings; loopback is forced into `NO_PROXY` so a
  configured system or environment proxy never sees tracking traffic.
"""

from __future__ import annotations

import os
import sys
from collections.abc import MutableMapping

NO_TELEMETRY: dict[str, str] = {
    "MLFLOW_DISABLE_TELEMETRY": "true",
    "DO_NOT_TRACK": "true",
    "MLFLOW_DISABLE_AGENT_HINT": "1",
}
# Bounded client retries: a stopped server is reported in seconds, not minutes (mlflow's default is
# 7 retries with backoff factor 2). Non-idempotent POSTs are never retried after the request may have
# reached the server (mlflow 3.18 `_non_idempotent_write_retry_kwargs`); our adapter's search-before-
# create handles the lost-response case instead.
CLIENT_DEFAULTS: dict[str, str] = {
    "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "2",
    "MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR": "1",
    "MLFLOW_HTTP_REQUEST_TIMEOUT": "60",
}
LOOPBACK_NAMES = ("127.0.0.1", "localhost")


def merge_no_proxy(current: str | None) -> str:
    items = [x.strip() for x in (current or "").split(",") if x.strip()]
    for name in LOOPBACK_NAMES:
        if name not in items:
            items.append(name)
    return ",".join(items)


def apply_client_env(environ: MutableMapping[str, str] | None = None) -> None:
    """Make this process's MLflow client offline-safe. Call before importing mlflow.

    Telemetry switches are forced (the project never sends usage data); retry/timeout values only
    fill defaults, so an operator can still tune them through the environment.
    """
    env = os.environ if environ is None else environ
    env.update(NO_TELEMETRY)
    for key, value in CLIENT_DEFAULTS.items():
        env.setdefault(key, value)
    for key in ("NO_PROXY", "no_proxy"):
        env[key] = merge_no_proxy(env.get(key))
    if environ is None and "mlflow" in sys.modules:
        # mlflow was imported before the switch was set: drop the telemetry client it created
        try:
            from mlflow.telemetry import set_telemetry_client

            set_telemetry_client()  # type: ignore[no-untyped-call]
        except ImportError:  # pragma: no cover - older mlflow without telemetry
            pass
