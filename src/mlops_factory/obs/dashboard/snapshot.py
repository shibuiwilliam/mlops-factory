"""A consistent, read-only copy of the control ledger (O01).

The dashboard never reads the live database while it aggregates. `take(paths)` opens
`.factory/control.sqlite` read-only (`file:...?mode=ro`, `PRAGMA query_only`) and copies it with the
SQLite backup API in one step into an in-memory database: the copy is one read transaction, so it
holds every committed transaction whole and none in part. In WAL mode (the ledger's mode, W01) a
reader never blocks a writer, and the read lasts only for the copy (`read_ms` is reported); all
aggregation then runs on the copy. Nothing is written to the database file: the read-only connection
can only create SQLite's WAL index and an empty `-wal` file when none exist (the WAL protocol needs
them; a writer would create the same files).

A missing ledger is not created: the snapshot is empty and `present` is False, so every value that
needs it is `unavailable`. The whole read, the copy included, ends by `timeout_s`: SQLite's busy wait is
set to the time left, and the copy's progress callback aborts it once the deadline passes (CPython's
`backup` otherwise retries a locked source forever). A ledger that stays locked (a non-WAL ledger with a
writer) is reported as `ledger_busy`, never waited for.

Memory: a build holds the copy and the DuckDB tables. Measured on a 170 MiB ledger of 200 000
prediction events, the process's peak RSS grew by 3.3 times the ledger size (`MEMORY_FACTOR` adds a
margin). The dashboard may use `DASHBOARD_SHARE` of the profile's Factory RSS target (02-mac-runtime:
lite 2 GiB, standard 6 GiB, extended 10 GiB), so a ledger above `max_ledger_bytes(profile)` (lite:
128 MiB) is not copied: the snapshot is empty with `ledger_too_large` and the reason, and every value
that needs it is `unavailable`.

The copy holds what the ledger holds (labels and response bodies included): it lives only in this
process's memory and is closed after the dashboard is built; nothing of it is written anywhere.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from mlops_factory.paths import FactoryPaths

DEFAULT_TIMEOUT_S = 2.0
GIB = 1024**3
MIB = 1024**2
MEMORY_FACTOR = 4.0  # RSS growth of a build per ledger byte (measured 3.3 on 170 MiB; with margin)
DASHBOARD_SHARE = 0.25  # of the profile's Factory RSS target; serving and training need the rest


def max_ledger_bytes(profile: object) -> int:
    """The largest ledger (database + WAL) a build copies under `profile` (a `profiles.Profile`)."""
    target = float(getattr(profile, "rss_target_gib", 2.0))
    return int(target * GIB * DASHBOARD_SHARE / MEMORY_FACTOR)


PROFILE_FILE = "profile.json"  # written by `factory setup` (`make setup PROFILE=...`) under .factory/runtime/


def resolve_profile(paths: FactoryPaths, requested: str | None) -> tuple[str, str]:
    """(profile name, where it came from): the caller's choice, else the profile `make setup` recorded in
    `.factory/runtime/profile.json`, else `lite` - said so, since it may be smaller than this machine's."""
    from mlops_factory.profiles import PROFILES

    if requested is not None:
        return requested, "option"
    recorded = paths.runtime / PROFILE_FILE
    try:
        import json

        name = json.loads(recorded.read_text(encoding="utf-8")).get("name")
    except (OSError, ValueError, AttributeError):
        name = None
    if isinstance(name, str) and name in PROFILES:
        return name, "recorded by setup (.factory/runtime/profile.json)"
    return "lite", "not recorded (make setup PROFILE=...): lite assumed"


class _Deadline(Exception):
    """The copy did not finish by the deadline (the source stayed locked)."""


class SnapshotError(RuntimeError):
    pass


@dataclass
class LedgerSnapshot:
    conn: sqlite3.Connection
    path: Path
    present: bool
    taken_at: datetime
    read_ms: float | None = None
    journal_mode: str | None = None
    bytes: int | None = None
    tables: frozenset[str] = frozenset()
    columns: dict[str, frozenset[str]] = field(default_factory=dict)
    migrations: tuple[int, ...] = ()
    problem: str | None = None
    profile: str | None = None
    profile_source: str | None = None
    max_bytes: int | None = None

    def has(self, table: str, *columns: str) -> bool:
        if table not in self.tables:
            return False
        have = self.columns.get(table, frozenset())
        return all(c in have for c in columns)

    def close(self) -> None:
        self.conn.close()

    def describe(self, root: Path) -> dict[str, object]:
        try:
            rel = self.path.relative_to(root).as_posix()
        except ValueError:
            rel = self.path.name
        return {
            "path": rel,
            "present": self.present,
            "taken_at": self.taken_at.isoformat().replace("+00:00", "Z"),
            "read_ms": None if self.read_ms is None else round(self.read_ms, 3),
            "journal_mode": self.journal_mode,
            "bytes": self.bytes,
            "migrations": list(self.migrations),
            "tables": sorted(self.tables),
            "problem": self.problem,
            "method": "sqlite backup API from a read-only connection (one read transaction) into memory",
            "profile": self.profile,
            "profile_source": self.profile_source,
            "max_ledger_bytes": self.max_bytes,
        }


def _empty(path: Path, *, present: bool, problem: str | None) -> LedgerSnapshot:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return LedgerSnapshot(conn, path, present, datetime.now(UTC), problem=problem)


def _ledger_bytes(path: Path) -> int:
    total = 0
    for p in (path, path.with_name(path.name + "-wal")):
        try:
            total += p.stat().st_size
        except OSError:
            continue
    return total


def take(
    paths: FactoryPaths,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_bytes: int | None = None,
    profile: str = "lite",
) -> LedgerSnapshot:
    """The ledger's committed state now (see the module docstring)."""
    path = paths.control_db
    if not path.is_file():
        return _empty(path, present=False, problem="ledger_missing")
    if max_bytes is None:
        from mlops_factory.profiles import get_profile

        max_bytes = max_ledger_bytes(get_profile(profile))
    size = _ledger_bytes(path)
    if size > max_bytes:
        return _empty(
            path,
            present=True,
            problem=(
                f"ledger_too_large: {size / MIB:.0f} MiB > {max_bytes / MIB:.0f} MiB, the dashboard's"
                f" share of the {profile} profile's RSS target ({DASHBOARD_SHARE:g}, memory factor"
                f" {MEMORY_FACTOR:g}); not read"
            ),
        )
    uri = path.resolve().as_uri() + "?mode=ro"
    deadline = time.monotonic() + max(0.1, timeout_s)

    def left_ms() -> int:
        return max(1, int((deadline - time.monotonic()) * 1000))

    def progress(_status: int, _remaining: int, _total: int) -> None:
        if time.monotonic() >= deadline:
            raise _Deadline  # aborts the copy (called after every step, also a busy one)

    last: str | None = None
    while True:
        try:
            src = sqlite3.connect(
                uri, uri=True, isolation_level=None, timeout=left_ms() / 1000, check_same_thread=False
            )
        except sqlite3.Error as exc:
            return _empty(path, present=True, problem=f"ledger_unreadable: {type(exc).__name__}")
        try:
            src.execute("PRAGMA query_only=1")
            src.execute(f"PRAGMA busy_timeout={left_ms()}")
            mode = str(src.execute("PRAGMA journal_mode").fetchone()[0])
            mem = sqlite3.connect(":memory:", check_same_thread=False)
            try:
                t0 = time.perf_counter()
                src.execute(f"PRAGMA busy_timeout={left_ms()}")
                # pages=-1: the whole database in one step, under one read lock; sleep between busy retries
                src.backup(mem, pages=-1, progress=progress, sleep=0.02)
                read_ms = (time.perf_counter() - t0) * 1000.0
            except BaseException:
                mem.close()
                raise
            taken = datetime.now(UTC)
            break
        except _Deadline:
            return _empty(
                path, present=True, problem="ledger_busy: the copy did not finish within the timeout"
            )
        except sqlite3.OperationalError as exc:  # locked or busy: retried until the deadline
            last = type(exc).__name__ + ": " + str(exc)[:80]
            if time.monotonic() >= deadline:
                return _empty(path, present=True, problem=f"ledger_busy: {last}")
            time.sleep(0.05)
        except sqlite3.Error as exc:  # not a database, corrupt: nothing is read, nothing is guessed
            return _empty(path, present=True, problem=f"ledger_unreadable: {type(exc).__name__}")
        finally:
            src.close()
    mem.row_factory = sqlite3.Row
    tables = frozenset(
        str(r[0]) for r in mem.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    )
    columns = {t: frozenset(str(c[1]) for c in mem.execute(f'PRAGMA table_info("{t}")')) for t in tables}
    migrations: tuple[int, ...] = ()
    if "schema_migrations" in tables:
        migrations = tuple(
            int(r[0]) for r in mem.execute("SELECT version FROM schema_migrations ORDER BY version")
        )
    mem.execute("PRAGMA query_only=1")  # the copy is read, never changed
    return LedgerSnapshot(
        conn=mem,
        path=path,
        present=True,
        taken_at=taken,
        read_ms=read_ms,
        journal_mode=mode,
        bytes=size,
        tables=tables,
        columns=columns,
        migrations=migrations,
    )
