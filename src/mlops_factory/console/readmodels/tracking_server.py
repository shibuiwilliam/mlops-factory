"""Where the factory's MLflow UI is, for the links of the console (Y41, ADR-0085 decisions 3 and 4).

The one source is the server record that `factory mlflow start` writes, `.factory/mlflow/server.json`,
and the process it names. Nothing is started, stopped or called. The answer is a loopback base URL only
when the record is well formed (the loopback host, a port from 1024 up that is not one the factory gives
another service nor the console's own) and the recorded process is shown to be this project's MLflow
server: started at the recorded time, not a zombie, an MLflow server command on that port, carrying the
record's ownership marker and this project's private HOME in its environment (as `tracking.server`
decides it), and holding a LISTEN socket on the loopback port (the leader or a descendant that carries
the marker). A process that is gone or is another one is `stale`; one that looks right and cannot be
shown to be ours (its environment or sockets cannot be read) is `unverified`; neither is `running`.
Otherwise it is a state and a reason in words, and no URL.

The record holds the ownership marker. It is read only to be compared with the process's own and goes no
further: it is not shown, not logged, not in an answer. This module does not import
`mlops_factory.tracking.server` (that reader keeps the marker in its handle), nor `mlflow`.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any

from mlops_factory.paths import FactoryPaths

from .build import utcnow
from .dashboard import ReadModels
from .files import record_refused, there
from .models import ScopeOnlyQuery
from .scope import global_scope
from .tracking_models import TrackingServerResponse, TrackingServerState
from .wf_common import read_regular_file

RECORD_NAME = "server.json"
MAX_RECORD_BYTES = 16 * 1024
LOOPBACK_HOST = "127.0.0.1"
CREATE_TIME_TOLERANCE_S = 0.05  # the tolerance `factory mlflow stop` uses for the same comparison
TOKEN_ENV = "FACTORY_MLFLOW_SERVER_TOKEN"  # noqa: S105 - the environment variable `tracking.server` marks its process with
MAX_TOKEN = 200
MAX_PROCESSES = 64  # the server's own processes looked at (its leader and descendants)
# `factory mlflow start` takes any port, but an unprivileged process cannot bind below 1024, and the factory
# gives these to its other services (router, blue, green, review page, console) and to Temporal (gRPC, UI):
# a record that names one of them (or the console's own port) is not an MLflow server's
FIXED_PORTS = frozenset({8000, 8101, 8102, 8200, 8300, 7233, 8233})
MIN_PORT = 1024

NOTE_ALIVE = "the recorded MLflow server process is alive; the server was not called"
NOTE_STOPPED = "the MLflow server is not running: no link is offered"
NOTE_STALE = "the MLflow server record is stale: its process is gone, so no link is offered"
NOTE_UNREADABLE = "the MLflow server record cannot be read: no link is offered"
NOTE_UNVERIFIED = (
    "the recorded process could not be shown to be this project's MLflow server: no link is offered"
)


def _port(value: object, console_port: int | None) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if not MIN_PORT <= value <= 65535 or value in FIXED_PORTS or value == console_port:
        return None
    return value


@dataclass(frozen=True)
class _Record:
    """What is taken out of the record. The ownership marker is compared with the process's own and goes no
    further: it is not shown, not logged and not part of any answer (`repr=False`)."""

    pid: int
    create_time: float
    port: int
    marker: str = field(repr=False)


def _read(paths: FactoryPaths, console_port: int | None) -> tuple[str, _Record | None]:
    """(`present`, the record), (`missing`, None) or (`unreadable`, None). The record is opened only
    when it is a plain file below real directories."""
    record = paths.mlflow / RECORD_NAME
    if record_refused(paths.factory, record):
        return "unreadable", None
    raw = read_regular_file(record, MAX_RECORD_BYTES)
    if raw is None:
        return ("unreadable" if there(record) else "missing"), None
    try:
        doc = json.loads(raw)
    except (ValueError, RecursionError):
        return "unreadable", None
    if not isinstance(doc, dict):
        return "unreadable", None
    pid, created, host = doc.get("pid"), doc.get("create_time"), doc.get("host")
    port, marker = _port(doc.get("port"), console_port), doc.get("token")
    if (
        isinstance(pid, bool)
        or not isinstance(pid, int)
        or pid <= 0
        or isinstance(created, bool)
        or not isinstance(created, int | float)
        or not math.isfinite(created)
        or host != LOOPBACK_HOST
        or port is None
        or not isinstance(marker, str)
        or not 0 < len(marker) <= MAX_TOKEN
    ):
        return "unreadable", None
    return "present", _Record(pid, float(created), port, marker)


def _carries(process: Any, marker: str, home: str, env_name: str = TOKEN_ENV) -> bool | None:
    """Whether the process carries the record's marker (in the environment variable `env_name`) and this
    project's private HOME, as `tracking.server._carries` decides it. None: its environment cannot be read
    (that is no proof). `temporal_server` (Y42) uses the same check with its own variable."""
    try:
        env = process.environ()
    except Exception:  # noqa: BLE001 - a denied or vanished process proves nothing
        return None
    return bool(env.get(env_name) == marker and "HOME" in env and os.path.realpath(env["HOME"]) == home)


def _listens(process: Any, port: int) -> bool | None:
    """Whether the process holds a LISTEN socket on the loopback port. None: the sockets cannot be read."""
    try:
        import psutil

        for c in process.net_connections(kind="inet"):
            if (
                c.status == psutil.CONN_LISTEN
                and c.laddr
                and c.laddr.port == port
                and c.laddr.ip == LOOPBACK_HOST
            ):
                return True
    except Exception:  # noqa: BLE001 - a denied or vanished process proves nothing
        return None
    return False


def _check(paths: FactoryPaths, rec: _Record) -> tuple[TrackingServerState, str]:
    """`running` only when the recorded process is the server of this record: started at the recorded time,
    an MLflow server command on the recorded port, carrying the record's marker and this project's HOME,
    and listening on the loopback port (the leader or a descendant that carries the marker). `stale`:
    the process is gone or is another one. `unverified`: it looks right and cannot be shown to be ours.
    No network call."""
    try:
        import psutil

        process = psutil.Process(rec.pid)
        if abs(process.create_time() - rec.create_time) > CREATE_TIME_TOLERANCE_S:
            return "stale", NOTE_STALE
        if process.status() == psutil.STATUS_ZOMBIE:
            return "stale", NOTE_STALE
        argv = process.cmdline()
    except Exception:  # noqa: BLE001 - a process that cannot be looked at is not called alive
        return "stale", NOTE_STALE
    if not ("mlflow" in argv and "server" in argv and str(rec.port) in argv):
        return "stale", NOTE_STALE
    home = os.path.realpath(paths.mlflow / "home")
    if _carries(process, rec.marker, home) is not True:
        return "unverified", NOTE_UNVERIFIED
    members = [process]
    with contextlib.suppress(Exception):  # the leader alone is looked at
        members += [
            c for c in process.children(recursive=True)[:MAX_PROCESSES] if _carries(c, rec.marker, home)
        ]
    if any(_listens(m, rec.port) for m in members):
        return "running", NOTE_ALIVE
    return "unverified", NOTE_UNVERIFIED


def server(
    paths: FactoryPaths, console_port: int | None = None
) -> tuple[TrackingServerState, str | None, str]:
    """(state, base URL or None, the note). The URL exists only for `running`."""
    found, rec = _read(paths, console_port)
    if found == "missing":
        return "stopped", None, NOTE_STOPPED
    if rec is None:
        return "unreadable", None, NOTE_UNREADABLE
    state, note = _check(paths, rec)
    if state == "running":
        return "running", f"http://{LOOPBACK_HOST}:{rec.port}", note
    return state, None, note


def read(rm: ReadModels, q: ScopeOnlyQuery, console_port: int | None = None) -> TrackingServerResponse:
    state, base, note = server(rm.paths, console_port)
    return TrackingServerResponse(
        generated_at=utcnow(),
        sources=[],
        scope=global_scope(q),
        server=state,
        base_url=base,
        note=note,
    )


__all__ = ["read", "server"]
