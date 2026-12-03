"""Read-only reads of the control ledger that the dashboard does not aggregate (Y02).

The jobs, the kill switch's flag, the improvement requests, the release operations, the permits and
the A/B plans are listed row by row. The connection is read-only (`mode=ro`, `PRAGMA query_only`), so
nothing here can write; a table an older ledger lacks, or a ledger that cannot be opened, gives
`None` (unreadable), which the callers show as `not_measured` with the reason, never as an empty
list. Columns that can hold free text or payloads (`payload_json`, `result_json`, `reason`,
`detail_json`, the permit request) are never selected.

A ledger is not opened when `.factory` or a directory down to it is a link, or when the ledger or a
journal file beside it is not a plain file (`ledger_refused`, Y38): SQLite would block on a pipe.
"""

from __future__ import annotations

import sqlite3
import stat
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import Any

from mlops_factory.paths import FactoryPaths

from .files import directory_state

BUSY_MS = 2000
SIDECARS = ("-journal", "-wal", "-shm")


def ledger_refused(paths: FactoryPaths) -> bool:
    """Whether the ledger is there in a form that is not opened: `.factory` or a directory down to the ledger
    is a link or not a directory, or the ledger or a journal file beside it is a link, a pipe or anything
    else that is not a plain file. What is above `.factory` (the project root and its parents) is not looked
    at. A ledger that is not there is not refused. A swap between this check and the open is not
    prevented."""
    db = paths.control_db
    state, _problem = directory_state(paths.factory, db.parent)
    if state != "present":
        return state != "missing"
    for path in (db, *(db.with_name(db.name + suffix) for suffix in SIDECARS)):
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            continue
        except OSError:
            return True
        if not stat.S_ISREG(mode):
            return True
    return False


class LedgerReader:
    def __init__(self, conn: sqlite3.Connection | None) -> None:
        self.conn = conn

    def has(self, table: str) -> bool:
        if self.conn is None:
            return False
        try:
            return (
                self.conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
                ).fetchone()
                is not None
            )
        except sqlite3.Error:
            return False

    def query(self, sql: str, args: Sequence[Any] = ()) -> list[sqlite3.Row] | None:
        """Rows, or None when the ledger or a table cannot be read."""
        if self.conn is None:
            return None
        try:
            return list(self.conn.execute(sql, tuple(args)).fetchall())
        except sqlite3.Error:
            return None

    def count(self, sql: str, args: Sequence[Any] = ()) -> int | None:
        rows = self.query(sql, args)
        return None if not rows else int(rows[0][0])


@contextmanager
def open_reader(paths: FactoryPaths) -> Generator[LedgerReader]:
    path = paths.control_db
    conn: sqlite3.Connection | None = None
    if not ledger_refused(paths) and path.is_file():
        try:
            conn = sqlite3.connect(
                path.resolve().as_uri() + "?mode=ro",
                uri=True,
                timeout=BUSY_MS / 1000,
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only=1")
            conn.execute(f"PRAGMA busy_timeout={BUSY_MS}")
        except sqlite3.Error:
            if conn is not None:
                conn.close()
            conn = None
    try:
        yield LedgerReader(conn)
    finally:
        if conn is not None:
            conn.close()


JOB_COLUMNS = (
    "job_id, operation, case_id, state, attempt, failure_class, exit_code, cancel_requested,"
    " pid, created_at, updated_at, heartbeat_at, ended_at"
)
