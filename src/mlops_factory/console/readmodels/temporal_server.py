"""Where the factory's Temporal UI is, for the links of the console to a workflow's own page (Y42, ADR-0085
decision 5).

The one source is the server record that `factory temporal start` writes, `.factory/temporal/server.json`,
and the process it names. Nothing is started, stopped or called. The answer is a loopback base URL only when
the record is well formed (the loopback host, a gRPC and a UI port from 1024 up that differ, neither one the
factory gives another service nor the console's own) and the recorded process is shown to be this project's
Temporal dev server: started at the recorded time, not a zombie, a `temporal server start-dev` command whose
`--ui-port` is the record's, carrying the record's ownership marker and this project's private HOME in its
environment (as `orchestration.runtime.ownership` decides it), and holding a LISTEN socket on the loopback
UI port (the leader or a descendant that carries the marker). A process that is gone or is another one is
`stale`; one that looks right and cannot be shown to be ours is `unverified`; neither is `running`.
Otherwise it is a state and a reason in words, and no URL. The checks are those of the MLflow server
(`tracking_server`, Y41), with Temporal's own variable, command and ports.

What the dev server really is was checked on the locked CLI (temporal 1.6.1, Server 1.30.1, UI 2.45.3) by
starting one on loopback ports: one process, `temporal server start-dev --ip 127.0.0.1 --port <grpc> --ui-
port <ui> ...`, holding LISTEN sockets on 127.0.0.1 for both ports, and carrying the variable the factory
set. The record holds the ownership marker: it is read only to be compared with the process's own and goes
no further (not shown, not logged, not in an answer). This module does not import `orchestration.runtime`
(its handle keeps the marker in its text form), nor `temporalio`.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
from dataclasses import dataclass, field

from mlops_factory.paths import FactoryPaths

from .build import utcnow
from .dashboard import ReadModels
from .files import record_refused, there
from .models import ScopeOnlyQuery
from .scope import global_scope
from .tracking_server import (
    CREATE_TIME_TOLERANCE_S,
    LOOPBACK_HOST,
    MAX_PROCESSES,
    MAX_RECORD_BYTES,
    MAX_TOKEN,
    MIN_PORT,
    _carries,
    _listens,
)
from .wf_common import read_regular_file
from .wf_models import TemporalLinkState, TemporalServerResponse

RECORD_NAME = "server.json"
TOKEN_ENV = "FACTORY_TEMPORAL_SERVER_TOKEN"  # noqa: S105 - the environment variable `orchestration.runtime` marks its process with
BINARY_NAME = "temporal"
# the factory's other services and the console: a record that names one of them as the UI is not Temporal's.
# Temporal's own defaults (7233, 8233) are not listed: `factory temporal start --allow-default-ports` may
# use them
OTHER_SERVICE_PORTS = frozenset({8000, 8101, 8102, 8200, 8300})

NOTE_ALIVE = "the recorded Temporal server process is alive; the server was not called"
NOTE_STOPPED = "the Temporal server is not running: no link is offered"
NOTE_STALE = "the Temporal server record is stale: its process is gone, so no link is offered"
NOTE_UNREADABLE = "the Temporal server record cannot be read: no link is offered"
NOTE_UNVERIFIED = (
    "the recorded process could not be shown to be this project's Temporal server: no link is offered"
)


def _port(value: object, taken: frozenset[int | None]) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if not MIN_PORT <= value <= 65535 or value in OTHER_SERVICE_PORTS or value in taken:
        return None
    return value


@dataclass(frozen=True)
class _Record:
    """What is taken out of the record. The ownership marker is compared with the process's own and goes no
    further: it is not shown, not logged and not part of any answer (`repr=False`)."""

    pid: int
    create_time: float
    grpc_port: int
    ui_port: int
    marker: str = field(repr=False)


def _read(paths: FactoryPaths, console_port: int | None) -> tuple[str, _Record | None]:
    """(`present`, the record), (`missing`, None) or (`unreadable`, None). The record is opened only when it
    is a plain file below real directories."""
    record = paths.factory / "temporal" / RECORD_NAME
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
    grpc = _port(doc.get("grpc_port"), frozenset({console_port}))
    ui = _port(doc.get("ui_port"), frozenset({console_port, grpc}))
    marker = doc.get("token")
    if (
        isinstance(pid, bool)
        or not isinstance(pid, int)
        or pid <= 0
        or isinstance(created, bool)
        or not isinstance(created, int | float)
        or not math.isfinite(created)
        or host != LOOPBACK_HOST
        or grpc is None
        or ui is None
        or not isinstance(marker, str)
        or not 0 < len(marker) <= MAX_TOKEN
    ):
        return "unreadable", None
    return "present", _Record(pid, float(created), grpc, ui, marker)


def _ui_port_of(argv: list[str]) -> str | None:
    """The value of `--ui-port` on a command line (`--ui-port N` or `--ui-port=N`)."""
    for index, word in enumerate(argv):
        if word == "--ui-port":
            return argv[index + 1] if index + 1 < len(argv) else None
        if word.startswith("--ui-port="):
            return word.partition("=")[2]
    return None


def _check(paths: FactoryPaths, rec: _Record) -> tuple[TemporalLinkState, str]:
    """`running` only when the recorded process is the server of this record. `stale`: the process is gone or
    is another one. `unverified`: it looks right and cannot be shown to be ours. No network call."""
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
    if not (
        argv
        and os.path.basename(argv[0]) == BINARY_NAME
        and "server" in argv
        and "start-dev" in argv
        and _ui_port_of(argv) == str(rec.ui_port)
    ):
        return "stale", NOTE_STALE
    home = os.path.realpath(paths.factory / "temporal" / "home")
    if _carries(process, rec.marker, home, TOKEN_ENV) is not True:
        return "unverified", NOTE_UNVERIFIED
    members = [process]
    with contextlib.suppress(Exception):  # the leader alone is looked at
        members += [
            c
            for c in process.children(recursive=True)[:MAX_PROCESSES]
            if _carries(c, rec.marker, home, TOKEN_ENV)
        ]
    if any(_listens(m, rec.ui_port) for m in members):
        return "running", NOTE_ALIVE
    return "unverified", NOTE_UNVERIFIED


def server(paths: FactoryPaths, console_port: int | None = None) -> tuple[TemporalLinkState, str | None, str]:
    """(state, base URL or None, the note). The URL exists only for `running`."""
    found, rec = _read(paths, console_port)
    if found == "missing":
        return "stopped", None, NOTE_STOPPED
    if rec is None:
        return "unreadable", None, NOTE_UNREADABLE
    state, note = _check(paths, rec)
    if state == "running":
        return "running", f"http://{LOOPBACK_HOST}:{rec.ui_port}", note
    return state, None, note


def read(rm: ReadModels, q: ScopeOnlyQuery, console_port: int | None = None) -> TemporalServerResponse:
    state, base, note = server(rm.paths, console_port)
    return TemporalServerResponse(
        generated_at=utcnow(),
        sources=[],
        scope=global_scope(q),
        server=state,
        base_url=base,
        note=note,
    )


__all__ = ["read", "server"]
