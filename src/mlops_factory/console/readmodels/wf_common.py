"""Safe reading helpers of the workflow views (Y05).

Everything a view shows is picked from a stored document by name and checked against a closed
vocabulary or a shape; a value that fails is replaced by a marker (an identifier) or by `other` (a word),
never shown. Stores are opened read-only (`mode=ro`, `query_only`); a file is read only when it is a
regular file of bounded size and is parsed as JSON (never pickle, never `eval`).
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import sqlite3
import stat
from collections.abc import Generator, Iterable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, get_args

from .build import (
    Sources,
    count_measure,
    marker,
    measured_value,
    missing_value,
    parse_time,
)
from .models import Measure, Reason

MAX_JSON_BYTES = 256 * 1024  # a stored detail or record larger than this is refused, not parsed
MAX_FILE_BYTES = 1024 * 1024
BUSY_MS = 2000
SQLITE_MAGIC = b"SQLite format 3\x00"
MARKER_RX = re.compile(r"text-sha256:[0-9a-f]{16}")


def word_or(value: object, allowed: Iterable[str], fallback: str = "other") -> str:
    """`value` when it is exactly one of the allowed words, else `fallback` (the text is never shown)."""
    return value if isinstance(value, str) and value in set(allowed) else fallback


def word_or_none(value: object, allowed: Iterable[str]) -> str | None:
    return value if isinstance(value, str) and value in set(allowed) else None


def literal_words(literal: Any) -> tuple[str, ...]:
    return tuple(str(a) for a in get_args(literal))


def shaped(value: object, shapes: Sequence[re.Pattern[str]]) -> str | None:
    """`value` when it fully matches one of the shapes; the marker of its bytes when it is some other string;
    None when it is not a string at all."""
    if not isinstance(value, str):
        return None
    if any(rx.fullmatch(value) for rx in shapes):
        return value
    return marker(value)


def shaped_or_none(value: object, shapes: Sequence[re.Pattern[str]]) -> str | None:
    """`value` when it fully matches one of the shapes, else None (nothing is shown for it)."""
    return value if isinstance(value, str) and any(rx.fullmatch(value) for rx in shapes) else None


def as_int(value: object, low: int = 0, high: int = 10**9) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if low <= value <= high else None


def as_number(value: object) -> float | int | None:
    """A finite number (never a bool), else None."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def as_time(value: object) -> datetime | None:
    return parse_time(value) if isinstance(value, str) and len(value) <= 40 else None


def epoch_time(value: object) -> datetime | None:
    """A UTC time from a numeric epoch (seconds), or None."""
    from datetime import UTC

    n = as_number(value)
    if n is None or not 0 < n < 4_102_444_800:
        return None
    try:
        return datetime.fromtimestamp(float(n), tz=UTC)
    except (OverflowError, OSError, ValueError):
        return None


def json_object(text: object) -> dict[str, Any] | None:
    """A JSON object from stored text, or None (not text, too large, not JSON, not an object)."""
    if not isinstance(text, str | bytes) or len(text) > MAX_JSON_BYTES:
        return None
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def read_regular_file(path: Path, limit: int = MAX_FILE_BYTES) -> bytes | None:
    """The bytes of a regular, non-symlink file no larger than `limit`, else None."""
    try:
        st = path.lstat()
        if not stat.S_ISREG(st.st_mode) or st.st_size > limit:
            return None
        with path.open("rb") as fh:
            data = fh.read(limit + 1)
    except OSError:
        return None
    return data if len(data) <= limit else None


def _plain_sidecars(path: Path) -> bool:
    """Whether every journal file that is beside the database is a plain file (not a link, not a pipe)."""
    for suffix in ("-journal", "-wal", "-shm"):
        try:
            mode = path.with_name(path.name + suffix).lstat().st_mode
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(mode):
            return False
    return True


@contextlib.contextmanager
def open_sqlite_ro(path: Path) -> Generator[sqlite3.Connection | None]:
    """A read-only connection to an SQLite file that exists, or None (missing, not a file, a symlink, a
    journal file beside it that is not a plain file, not SQLite, locked). No table is created, migrated or
    written; for a WAL database SQLite itself may make the `-wal` and `-shm` sidecars of any reader
    (harmless; the main file is not changed)."""
    conn: sqlite3.Connection | None = None
    try:
        st = path.lstat()
        if stat.S_ISREG(st.st_mode) and not stat.S_ISLNK(st.st_mode) and _plain_sidecars(path):
            with path.open("rb") as fh:
                head = fh.read(len(SQLITE_MAGIC))
            if head == SQLITE_MAGIC:
                conn = sqlite3.connect(
                    path.resolve().as_uri() + "?mode=ro",
                    uri=True,
                    timeout=BUSY_MS / 1000,
                    check_same_thread=False,
                )
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA query_only=1")
                conn.execute(f"PRAGMA busy_timeout={BUSY_MS}")
                conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchall()
    except (OSError, sqlite3.Error):
        if conn is not None:
            with contextlib.suppress(sqlite3.Error):
                conn.close()
        conn = None
    try:
        yield conn
    finally:
        if conn is not None:
            with contextlib.suppress(sqlite3.Error):
                conn.close()


def query(conn: sqlite3.Connection | None, sql: str, args: Sequence[Any] = ()) -> list[sqlite3.Row] | None:
    """Rows, or None when the store could not be read (never an empty list for a failure)."""
    if conn is None:
        return None
    try:
        return list(conn.execute(sql, tuple(args)).fetchall())
    except sqlite3.Error:
        return None


def has_table(conn: sqlite3.Connection | None, table: str) -> bool:
    rows = query(conn, "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,))
    return bool(rows)


# ----------------------------------------------------------------------------- measures


def count_of(
    metric: str, n: int | None, sid: str, src: Sources, *, reason: Reason = "unavailable"
) -> Measure:
    return count_measure(metric, n, [sid], src, reason=reason)


def number_measure(
    metric: str,
    value: object,
    unit: str,
    sid: str,
    src: Sources,
    *,
    reason: Reason = "not_recorded",
    note: str | None = None,
    n: int | None = None,
) -> Measure:
    """A measured finite number, or `not_measured` with the reason (never 0 for a value that is not there)."""
    num = as_number(value)
    if num is None:
        return missing_value(metric, reason, unit, [sid], src, note=note)
    return measured_value(metric, num, unit, [sid], src, n=n, note=note)


def safe_path_ok(path: Path, root: Path) -> bool:
    """Whether `path` lies below `root` with no symlink on the way (the store is not followed through one)."""
    try:
        rel = path.relative_to(root)
    except ValueError:
        return False
    cur = root
    for part in rel.parts:
        cur = cur / part
        if os.path.lexists(cur) and cur.is_symlink():
            return False
    return True
