"""Read-only reads of the control ledger that the dashboard does not aggregate (Y02).

The jobs, the kill switch's flag, the improvement requests, the release operations, the permits and
the A/B plans are listed row by row. The connection is read-only (`mode=ro`, `PRAGMA query_only`), so
nothing here can write; a table an older ledger lacks, or a ledger that cannot be opened, gives
`None` (unreadable), which the callers show as `not_measured` with the reason, never as an empty
list. Columns that can hold free text or payloads (`payload_json`, `result_json`, `reason`,
`detail_json`, the permit request) are never selected.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from mlops_factory.paths import FactoryPaths

BUSY_MS = 2000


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
def open_reader(paths: FactoryPaths) -> Iterator[LedgerReader]:
    path = paths.control_db
    conn: sqlite3.Connection | None = None
    if path.is_file():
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
