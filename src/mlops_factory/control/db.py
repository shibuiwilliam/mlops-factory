"""SQLite connection and migrations for `.factory/control.sqlite` (W01).

- WAL journal, `synchronous=FULL` (a committed state survives a crash),
  `busy_timeout` for concurrent writers, `BEGIN IMMEDIATE` for every write
  transaction so two writers never interleave a read-check-write.
- Migrations are numbered SQL files applied once; their checksum is recorded
  and a changed, already-applied migration is refused.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path

from mlops_factory.canonical import sha256_hex

BUSY_TIMEOUT_MS = 15_000


class MigrationError(RuntimeError):
    pass


WAL_ATTEMPTS = 5
WAL_SWITCH_TIMEOUT_MS = 200


def connect(path: Path) -> sqlite3.Connection:
    """A connection in WAL mode. Switching a fresh database to WAL needs an exclusive lock that
    SQLite takes without its busy handler, so of two processes opening a new database at once one
    can get "database is locked" immediately; the switch is retried briefly (review of S07: X08 failed
    3 of 8 runs when two workers opened a fresh control database together)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(
        path, isolation_level=None, timeout=BUSY_TIMEOUT_MS / 1000, check_same_thread=False
    )
    try:
        conn.row_factory = sqlite3.Row
        # a short busy timeout while switching to WAL, so the bounded retries do not each wait the
        # full BUSY_TIMEOUT_MS (review of S07: 5 x 15 s); the normal timeout applies afterwards
        conn.execute(f"PRAGMA busy_timeout={WAL_SWITCH_TIMEOUT_MS}")
        for attempt in range(WAL_ATTEMPTS):
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                break
            except sqlite3.OperationalError:
                if attempt == WAL_ATTEMPTS - 1:
                    raise
                time.sleep(0.05 * (attempt + 1))
        conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("PRAGMA foreign_keys=ON")
    except BaseException:
        conn.close()
        raise
    return conn


@contextmanager
def write_tx(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """A short IMMEDIATE transaction: all statements commit together or not at all."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


def _migrations() -> list[tuple[int, str, str]]:
    pkg = resources.files("mlops_factory.control") / "migrations"
    out = []
    for entry in pkg.iterdir():
        name = entry.name
        if name.endswith(".sql"):
            out.append((int(name.split("_", 1)[0]), name, entry.read_text(encoding="utf-8")))
    return sorted(out)


def migrate(conn: sqlite3.Connection) -> list[str]:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY, name TEXT NOT NULL,"
        " checksum TEXT NOT NULL, applied_at TEXT NOT NULL)"
    )
    applied = {r["version"]: r for r in conn.execute("SELECT * FROM schema_migrations")}
    done: list[str] = []
    for version, name, sql in _migrations():
        checksum = sha256_hex(sql.encode())
        if version in applied:
            if applied[version]["checksum"] != checksum:
                raise MigrationError(f"migration {name} changed after it was applied")
            continue
        conn.execute("BEGIN IMMEDIATE")
        # Re-check under the write lock: a concurrent process may have applied it since the first
        # read (two workers opening a fresh ledger together; found in S02, regression W01-R1).
        again = conn.execute("SELECT checksum FROM schema_migrations WHERE version=?", (version,)).fetchone()
        if again is not None:
            conn.execute("ROLLBACK")
            if again["checksum"] != checksum:
                raise MigrationError(f"migration {name} changed after it was applied")
            continue
        try:
            # executescript would COMMIT implicitly; run statements one by one instead
            for stmt in _split_sql(sql):
                conn.execute(stmt)
            conn.execute(
                "INSERT INTO schema_migrations(version, name, checksum, applied_at) VALUES (?,?,?,?)",
                (version, name, checksum, datetime.now(UTC).isoformat()),
            )
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")
        done.append(name)
    return done


def _split_sql(sql: str) -> list[str]:
    """Split on ';' outside of CREATE TRIGGER ... END blocks."""
    stmts, buf, in_trigger = [], [], False
    for line in sql.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("--"):
            continue
        buf.append(line)
        upper = stripped.upper()
        if upper.startswith("CREATE TRIGGER"):
            in_trigger = True
        if in_trigger:
            if upper.startswith("END;") or upper == "END":
                stmts.append("\n".join(buf))
                buf, in_trigger = [], False
        elif stripped.endswith(";"):
            stmts.append("\n".join(buf))
            buf = []
    if buf:
        stmts.append("\n".join(buf))
    return stmts


def backup(conn: sqlite3.Connection, dest: Path) -> Path:
    """Consistent online copy using the SQLite backup API (W04 restore procedure)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    target = sqlite3.connect(dest)
    try:
        conn.backup(target)
    finally:
        target.close()
    return dest
