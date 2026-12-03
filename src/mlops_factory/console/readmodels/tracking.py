"""The Tracking read models (Y32, ADR-0077 decision 2, design 17 section 8.2): the experiments, runs, metric
histories and the Model Registry of the factory's MLflow store, `.factory/mlflow/mlflow.db`.

mlflow is never imported: importing it sets environment variables, and its client creates or migrates
tables. The database is opened with plain SQLite, as the search's study database is (`search.py`):

* the connection is `mode=ro` and `query_only`; an authorizer then allows only `SELECT` of the tables and
  columns of `ALLOWED` (and a few functions), so a column that holds a path, a URI, a user or a free text
  (`artifact_uri`, `artifact_location`, `source`, `source_name`, `user_id`, `description` ...) cannot be
  read at all, and nothing can be written;
* a symbolic link at `.factory`, `.factory/mlflow`, the database or one of its journal files is refused, and
  so is a journal file that is not a regular file (SQLite would block on a pipe) and a database that is not a
  regular SQLite file with the expected tables and columns. `immutable` is
  not used (it would ignore the write-ahead log). For a database in WAL mode SQLite itself may create the
  `-wal` and `-shm` sidecars of any reader; the main file is not changed. MLflow's store uses the rollback
  journal: a locked database is `locked`, one left with a hot journal (a writer that died) is
  `needs_recovery` (a read-only connection does not roll it back);
* every query is bounded (pages, `LIMIT`, a bound on the bytes of every stored value read).

One row or value that cannot be read refuses that item only; a store that cannot be read is said with a code,
and its lists are null with a total that is not measured, never empty and never 0.
"""

from __future__ import annotations

import contextlib
import math
import sqlite3
import stat
import sys
from collections.abc import Generator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mlops_factory.paths import FactoryPaths

from . import tracking_vocab as tv
from .build import Sources, marker, measured_value, missing_value, refused_measure, utcnow
from .dashboard import ReadModels, StoreUnreadable
from .models import Measure
from .scope import global_scope
from .tracking_models import (
    TrackingExperimentDetailResponse,
    TrackingExperimentItem,
    TrackingExperimentsResponse,
    TrackingMetricItem,
    TrackingModelItem,
    TrackingModelsResponse,
    TrackingParamItem,
    TrackingPointItem,
    TrackingQuery,
    TrackingRunDetailResponse,
    TrackingRunItem,
    TrackingRunsQuery,
    TrackingRunsResponse,
    TrackingTagItem,
    TrackingVersionItem,
    TrackingVersionTagItem,
)
from .wf_common import SQLITE_MAGIC, count_of

DB_NAME = "mlflow.db"
SOURCE_PATH = ".factory/mlflow/mlflow.db"
BUSY_MS = 2000
SIDECARS = ("-journal", "-wal", "-shm")
MAX_BYTES = 16 * 1024  # a stored value of more bytes than this is not read (the item is refused)
MAX_ROWS = 1000  # parameters, tags or metrics of one run read at most
MAX_SHOWN = 200  # listed parameters, tags or metrics of one run
MAX_METRICS = 100
MAX_POINTS = 200  # points of one metric (the latest ones)
MAX_RUN_POINTS = 2000  # points of all metrics of one answer
MAX_VERSIONS = 20
MAX_ALIASES = 20
MAX_ID = 2**63 - 1
MAX_MS = 4_102_444_800_000  # 2100-01-01
INFINITE = sys.float_info.max  # MLflow stores an infinite metric as the largest finite float of its sign

# the tables and the columns that may be read; nothing else can be (see `_authorize`)
ALLOWED: dict[str, tuple[str, ...]] = {
    "experiments": ("experiment_id", "name", "lifecycle_stage", "creation_time", "last_update_time"),
    "runs": ("run_uuid", "name", "status", "start_time", "end_time", "lifecycle_stage", "experiment_id"),
    "params": ("key", "value", "run_uuid"),
    "tags": ("key", "value", "run_uuid"),
    "metrics": ("key", "value", "timestamp", "run_uuid", "step", "is_nan"),
    "latest_metrics": ("key", "value", "timestamp", "step", "is_nan", "run_uuid"),
    "registered_models": ("name", "creation_time", "last_updated_time", "workspace"),
    "model_versions": (
        "name",
        "version",
        "creation_time",
        "last_updated_time",
        "current_stage",
        "run_id",
        "status",
        "workspace",
    ),
    "model_version_tags": ("key", "value", "name", "version", "workspace"),
    "registered_model_aliases": ("alias", "version", "name", "workspace"),
}
ALLOWED_FUNCTIONS = frozenset({"count", "length"})

NOTE_SOURCE = "MLflow tracking store (read only)"
NOTE_MISSING = "the MLflow store does not exist: nothing was recorded here"
NOTE_UNREADABLE = "the MLflow store cannot be read"
NOTE_OPTIMISTIC = "dev or valid value of the tracking store: optimistic after selection"
NOTE_NAN = "recorded value is not a number (NaN)"
NOTE_INFINITE = "recorded value is infinite"

_STAGES = {
    "None": "none",
    "Staging": "staging",
    "Production": "production",
    "Archived": "archived",
}
_VERSION_STATES = {
    "READY": "ready",
    "PENDING_REGISTRATION": "pending_registration",
    "FAILED_REGISTRATION": "failed_registration",
}
_RUN_STATES = {
    "RUNNING": "running",
    "SCHEDULED": "scheduled",
    "FINISHED": "finished",
    "FAILED": "failed",
    "KILLED": "killed",
}


# ----------------------------------------------------------------------------- the store


@dataclass(frozen=True)
class Undecodable:
    """A stored TEXT value that is not UTF-8."""

    raw: bytes


def _decode(raw: bytes) -> str | Undecodable:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return Undecodable(raw)


@dataclass(frozen=True)
class Store:
    state: str  # present | missing | refused | unreadable
    problem: str | None = None
    conn: sqlite3.Connection | None = None


class _Failed(Exception):
    """A query of an opened store failed."""

    def __init__(self, state: str, problem: str) -> None:
        super().__init__(problem)
        self.state, self.problem = state, problem


def db_path(paths: FactoryPaths) -> Path:
    return paths.mlflow / DB_NAME


def classify(exc: BaseException) -> tuple[str, str]:
    """(state, problem code) of an SQLite error. No message of the database is ever shown."""
    name = str(getattr(exc, "sqlite_errorname", "") or "")
    text = str(exc).lower()
    if name.startswith(("SQLITE_BUSY", "SQLITE_LOCKED")) or "locked" in text:
        return "unreadable", "locked"
    if name.startswith("SQLITE_READONLY") or "readonly database" in text:
        return "unreadable", "needs_recovery"
    if name.startswith("SQLITE_NOTADB") or "not a database" in text:
        return "refused", "not_a_database"
    if name.startswith("SQLITE_CORRUPT") or "malformed" in text:
        return "unreadable", "corrupt_db"
    if "no such table" in text or "no such column" in text:
        return "refused", "unexpected_schema"
    return "unreadable", "unreadable"


def _inspect(paths: FactoryPaths) -> tuple[str, str | None]:
    """The state of the database file before it is opened: `present` only for a regular SQLite file that no
    symbolic link leads to."""
    db = db_path(paths)
    chain = [paths.factory, paths.mlflow, db, *(db.with_name(db.name + s) for s in SIDECARS)]
    if any(p.is_symlink() for p in chain):
        return "refused", "symlink_in_path"
    try:
        st = db.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return "missing", None
    except OSError:
        return "unreadable", "unreadable"
    if not stat.S_ISREG(st.st_mode):
        return "refused", "not_a_file"
    for sidecar in chain[3:]:  # SQLite opens an existing one: a pipe would block the reader for ever
        try:
            mode = sidecar.lstat().st_mode
        except FileNotFoundError:
            continue
        except OSError:
            return "unreadable", "unreadable"
        if not stat.S_ISREG(mode):
            return "refused", "not_a_file"
    if st.st_size == 0:
        return "refused", "unexpected_schema"
    try:
        with db.open("rb") as fh:
            head = fh.read(len(SQLITE_MAGIC))
    except OSError:
        return "unreadable", "unreadable"
    if head != SQLITE_MAGIC:
        return "refused", "not_a_database"
    return "present", None


def connect_ro(db: Path) -> sqlite3.Connection:
    """A read-only connection (`mode=ro`, `query_only`). Writing through it fails."""
    conn = sqlite3.connect(
        db.resolve().as_uri() + "?mode=ro", uri=True, timeout=BUSY_MS / 1000, check_same_thread=False
    )
    conn.row_factory = sqlite3.Row
    conn.text_factory = _decode
    conn.execute("PRAGMA query_only=1")
    conn.execute(f"PRAGMA busy_timeout={BUSY_MS}")
    return conn


def _authorize(action: int, first: str | None, second: str | None, _db: str | None, _src: str | None) -> int:
    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and str(second).lower() in ALLOWED_FUNCTIONS:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ and first in ALLOWED and (not second or second in ALLOWED[str(first)]):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _schema_ok(conn: sqlite3.Connection) -> bool:
    """Whether every allowlisted table exists and has every allowlisted column (SQLite would read a quoted
    name that is no column as a string, so the schema itself is read, before the authorizer forbids it)."""
    for table, columns in ALLOWED.items():
        have = {str(r[1]) for r in conn.execute(f'PRAGMA table_info("{table}")')}
        if not set(columns) <= have:
            return False
    return True


@contextlib.contextmanager
def open_store(paths: FactoryPaths) -> Generator[Store]:
    """The MLflow database, checked and opened read-only, restricted to the allowlisted columns."""
    state, problem = _inspect(paths)
    conn: sqlite3.Connection | None = None
    if state == "present":
        try:
            conn = connect_ro(db_path(paths))
            if _schema_ok(conn):
                conn.set_authorizer(_authorize)
            else:
                state, problem = "refused", "unexpected_schema"
        except (sqlite3.Error, OSError, ValueError) as exc:
            state, problem = classify(exc)
    try:
        yield Store(state, problem, conn if state == "present" else None)
    finally:
        if conn is not None:
            with contextlib.suppress(sqlite3.Error):
                conn.close()


def _rows(store: Store, sql: str, args: Sequence[Any] = ()) -> list[sqlite3.Row]:
    assert store.conn is not None
    try:
        return list(store.conn.execute(sql, tuple(args)).fetchall())
    except sqlite3.Error as exc:
        raise _Failed(*classify(exc)) from None
    except (OverflowError, ValueError):
        raise _Failed("unreadable", "unreadable") from None


def _count(store: Store, sql: str, args: Sequence[Any] = ()) -> int:
    value = _rows(store, sql, args)[0][0]
    return int(value)


def _bounded(column: str, alias: str | None = None) -> str:
    """A column read only up to `MAX_BYTES` bytes; a longer one reads as a blob (refused). The bytes are
    counted (`CAST` to a blob): `length` of a text stops at its first NUL."""
    name = alias or column
    return (
        f"CASE WHEN length(CAST({column} AS BLOB)) > {MAX_BYTES} THEN X'00' ELSE {column} END AS \"{name}\""
    )


# ----------------------------------------------------------------------------- values


def ms_time(value: object) -> datetime | None:
    """A UTC time from MLflow's epoch milliseconds, or None (absent, 0, negative, past 2100, not an
    integer)."""
    if isinstance(value, bool) or not isinstance(value, int) or not 0 < value < MAX_MS:
        return None
    try:
        return datetime.fromtimestamp(value / 1000, tz=UTC)
    except (OverflowError, OSError, ValueError):
        return None


def _int(value: object, low: int, high: int) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if low <= value <= high else None


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _readable(*values: object) -> bool:
    """Whether every stored string is a string or NULL (not a blob, too long or not UTF-8)."""
    return all(v is None or isinstance(v, str) for v in values)


def _experiment_ref(value: object) -> str | None:
    n = _int(value, 0, MAX_ID)
    return None if n is None else str(n)


def _shown_ref(value: object) -> str:
    """The marker of a stored id of the wrong shape."""
    return marker(value.raw if isinstance(value, Undecodable) else value)


def _run_ref(value: object) -> str | None:
    return value if isinstance(value, str) and tv.RUN_HEX_RX.fullmatch(value) else None


def _lifecycle(value: object) -> str | None:
    if value is None:
        return None
    return value if isinstance(value, str) and value in ("active", "deleted") else "other"


def _mapped(value: object, table: dict[str, str]) -> str | None:
    if value is None:
        return None
    return table.get(value, "other") if isinstance(value, str) else "other"


# ----------------------------------------------------------------------------- sources


def _source(paths: FactoryPaths, src: Sources, *, present: bool) -> str:
    sid = src.book.file(SOURCE_PATH, None, present=present, kind="file", note=NOTE_SOURCE)
    src.use([sid])
    return sid


def _no_total(store: Store, sid: str, src: Sources) -> Measure:
    note = NOTE_MISSING if store.state == "missing" else NOTE_UNREADABLE
    return missing_value("total", "unavailable", "count", [sid], src, note=note)


# ----------------------------------------------------------------------------- experiments


def _experiment_item(
    row: sqlite3.Row, counts: dict[int, dict[str, int] | None] | None, sid: str, src: Sources
) -> TrackingExperimentItem:
    exp = _experiment_ref(row["experiment_id"])
    name = _text(row["name"])
    shown, kind, case, quick = (
        tv.shown_experiment(name) if name is not None else (None, "unreadable", None, None)
    )
    bad = exp is None or name is None or not _readable(row["lifecycle_stage"])

    def count(metric: str, lifecycle: str) -> Measure:
        found = None if counts is None or exp is None else counts.get(int(exp), {})
        if found is None:
            return refused_measure(metric, "unreadable", "count", [sid], src=src)
        return measured_value(metric, found.get(lifecycle, 0), "count", [sid], src)

    return TrackingExperimentItem(
        experiment_id=exp if exp is not None else _shown_ref(row["experiment_id"]),
        integrity="unreadable" if bad else "ok",
        experiment_name=shown,
        kind=kind,  # ty: ignore[invalid-argument-type]
        case=case,  # ty: ignore[invalid-argument-type]
        quick_run=quick,
        lifecycle=_lifecycle(row["lifecycle_stage"]),  # ty: ignore[invalid-argument-type]
        run_count=count("run_count", "active"),
        deleted_run_count=count("deleted_run_count", "deleted"),
        created_at=ms_time(row["creation_time"]),
        updated_at=ms_time(row["last_update_time"]),
        source_ids=[sid],
    )


def _refused_experiment(raw_id: object, sid: str, src: Sources) -> TrackingExperimentItem:
    exp = _experiment_ref(raw_id)
    return TrackingExperimentItem(
        experiment_id=exp if exp is not None else _shown_ref(raw_id),
        integrity="unreadable",
        kind="unreadable",
        run_count=refused_measure("run_count", "unreadable", "count", [sid], src=src),
        deleted_run_count=refused_measure("deleted_run_count", "unreadable", "count", [sid], src=src),
        source_ids=[sid],
    )


_EXPERIMENT_COLUMNS = ", ".join(
    _bounded(c) for c in ("experiment_id", "name", "lifecycle_stage", "creation_time", "last_update_time")
)


def _run_counts(store: Store, ids: list[int]) -> dict[int, dict[str, int] | None] | None:
    """The runs of each experiment by lifecycle. An experiment with a run whose lifecycle cannot be read is
    None: that run may be of either count, so neither is known. None for all of them: the query failed."""
    if not ids:
        return {}
    marks = ",".join("?" for _ in ids)
    try:
        rows = _rows(
            store,
            f"SELECT experiment_id, {_bounded('lifecycle_stage')}, COUNT(*) AS n FROM runs"  # noqa: S608
            f" WHERE experiment_id IN ({marks}) GROUP BY runs.experiment_id, runs.lifecycle_stage",
            ids,
        )
    except _Failed:
        return None
    out: dict[int, dict[str, int] | None] = {}
    for r in rows:
        exp, stage = r["experiment_id"], r["lifecycle_stage"]
        if not isinstance(exp, int):
            continue
        if not isinstance(stage, str):
            out[exp] = None
            continue
        found = out.setdefault(exp, {})
        if found is not None:
            found[stage] = int(r["n"])
    return out


def _experiment_items(
    store: Store, rows: list[sqlite3.Row], sid: str, src: Sources
) -> tuple[list[TrackingExperimentItem], int]:
    counts = _run_counts(
        store, [r["experiment_id"] for r in rows if _experiment_ref(r["experiment_id"]) is not None]
    )
    items: list[TrackingExperimentItem] = []
    bad = 0
    for r in rows:
        try:
            item = _experiment_item(r, counts, sid, src)
        except Exception:  # noqa: BLE001 - one unreadable row must not hide the others
            item = _refused_experiment(r["experiment_id"], sid, src)
        bad += item.integrity != "ok"
        items.append(item)
    return items, bad


def experiments(rm: ReadModels, q: TrackingQuery) -> TrackingExperimentsResponse:
    src = Sources()
    with open_store(rm.paths) as store:
        state, problem = store.state, store.problem
        sid = _source(rm.paths, src, present=state != "missing")
        items: list[TrackingExperimentItem] | None = None
        bad, total = 0, 0
        if state == "present":
            try:
                total = _count(store, "SELECT COUNT(*) FROM experiments")
                rows = _rows(
                    store,
                    f"SELECT {_EXPERIMENT_COLUMNS} FROM experiments"  # noqa: S608
                    " ORDER BY experiments.experiment_id DESC LIMIT ? OFFSET ?",
                    [q.limit, q.offset],
                )
                items, bad = _experiment_items(store, rows, sid, src)
            except _Failed as exc:
                state, problem, items = exc.state, exc.problem, None
        failed = Store(state, problem)
        total_measure = (
            _no_total(failed, sid, src)
            if items is None
            else measured_value("total", total, "count", [sid], src, n=total)
        )
    return TrackingExperimentsResponse(
        generated_at=utcnow(),
        sources=src.items(),
        scope=global_scope(q),
        store=state,  # ty: ignore[invalid-argument-type]
        problem=problem,  # ty: ignore[invalid-argument-type]
        total=total_measure,
        offset=q.offset,
        limit=q.limit,
        refused=count_of("refused", None if items is None else bad, sid, src),
        items=items,
    )


def _find_experiment(store: Store, exp: int, sid: str, src: Sources) -> TrackingExperimentItem | None:
    rows = _rows(
        store,
        f"SELECT {_EXPERIMENT_COLUMNS} FROM experiments WHERE experiment_id = ? LIMIT 1",  # noqa: S608
        [exp],
    )
    if not rows:
        return None
    return _experiment_items(store, rows, sid, src)[0][0]


def experiment_detail(rm: ReadModels, experiment: str) -> TrackingExperimentDetailResponse | None:
    """One experiment by its id. None: no such experiment (or no store at all); a store that cannot be read
    raises `StoreUnreadable`."""
    exp = int(experiment)
    if exp > MAX_ID:
        return None
    src = Sources()
    with open_store(rm.paths) as store:
        if store.state == "missing":
            return None
        if store.state != "present":
            raise StoreUnreadable("the MLflow store cannot be read")
        sid = _source(rm.paths, src, present=True)
        try:
            item = _find_experiment(store, exp, sid, src)
        except _Failed:
            raise StoreUnreadable("the MLflow store cannot be read") from None
    if item is None:
        return None
    return TrackingExperimentDetailResponse(generated_at=utcnow(), sources=src.items(), item=item)


def find_experiment_id(paths: FactoryPaths, name: str, src: Sources) -> tuple[str, str | None]:
    """Where the experiment of this name is, for a screen that links to it: (`found`, its id), (`not_found`,
    None), or what the store is when it cannot say (`store_missing`, `store_refused`, `store_unreadable`)."""
    with open_store(paths) as store:
        _source(paths, src, present=store.state != "missing")
        if store.state != "present":
            return f"store_{store.state}", None
        try:
            rows = _rows(
                store,
                "SELECT experiment_id FROM experiments WHERE name = ?"
                " ORDER BY experiments.experiment_id LIMIT 1",
                [name],
            )
        except _Failed as exc:
            return f"store_{exc.state}", None
    if not rows:
        return "not_found", None
    found = _experiment_ref(rows[0]["experiment_id"])
    return ("store_unreadable", None) if found is None else ("found", found)


# ----------------------------------------------------------------------------- runs

_RUN_COLUMNS = ", ".join(
    _bounded(c)
    for c in ("run_uuid", "name", "status", "lifecycle_stage", "start_time", "end_time", "experiment_id")
)


def _experiment_names(store: Store, ids: list[int]) -> dict[int, str]:
    if not ids:
        return {}
    marks = ",".join("?" for _ in ids)
    rows = _rows(
        store,
        f"SELECT {_bounded('experiment_id')}, {_bounded('name')} FROM experiments"  # noqa: S608
        f" WHERE experiment_id IN ({marks})",
        ids,
    )
    return {r["experiment_id"]: r["name"] for r in rows if isinstance(r["name"], str)}


def _run_item(row: sqlite3.Row, names: dict[int, str], sid: str) -> TrackingRunItem:
    run = _run_ref(row["run_uuid"])
    exp = _experiment_ref(row["experiment_id"])
    name = row["name"]
    experiment_name = names.get(int(exp)) if exp is not None else None
    shown_exp, quick = None, None
    if experiment_name is not None:
        shown_exp, _kind, _case, quick = tv.shown_experiment(experiment_name)
    bad = run is None or exp is None or not _readable(name, row["status"], row["lifecycle_stage"])
    return TrackingRunItem(
        run_id=run if run is not None else _shown_ref(row["run_uuid"]),
        integrity="unreadable" if bad else "ok",
        experiment_id=exp,
        experiment_name=shown_exp,
        quick_run=quick,
        run_name=tv.shown_run_name(name) if isinstance(name, str) and name != "" else None,
        run_state=_mapped(row["status"], _RUN_STATES),  # ty: ignore[invalid-argument-type]
        lifecycle=_lifecycle(row["lifecycle_stage"]),  # ty: ignore[invalid-argument-type]
        started_at=ms_time(row["start_time"]),
        ended_at=ms_time(row["end_time"]),
        source_ids=[sid],
    )


def _run_items(store: Store, rows: list[sqlite3.Row], sid: str) -> tuple[list[TrackingRunItem], int]:
    ids = sorted({r["experiment_id"] for r in rows if _experiment_ref(r["experiment_id"]) is not None})
    names = _experiment_names(store, ids)
    items: list[TrackingRunItem] = []
    bad = 0
    for r in rows:
        try:
            item = _run_item(r, names, sid)
        except Exception:  # noqa: BLE001 - one unreadable row must not hide the others
            item = TrackingRunItem(
                run_id=_run_ref(r["run_uuid"]) or _shown_ref(r["run_uuid"]),
                integrity="unreadable",
                source_ids=[sid],
            )
        bad += item.integrity != "ok"
        items.append(item)
    return items, bad


def runs(rm: ReadModels, q: TrackingRunsQuery) -> TrackingRunsResponse:
    src = Sources()
    wanted = None if q.experiment is None else int(q.experiment)
    with open_store(rm.paths) as store:
        state, problem = store.state, store.problem
        sid = _source(rm.paths, src, present=state != "missing")
        items: list[TrackingRunItem] | None = None
        bad, total = 0, 0
        if state == "present":
            where: str = ""
            args: list[int] = []
            if wanted is not None and wanted > MAX_ID:
                where = " WHERE 0"  # no stored id is that large
            elif wanted is not None:
                where, args = " WHERE experiment_id = ?", [wanted]
            try:
                total = _count(store, f"SELECT COUNT(*) FROM runs{where}", args)  # noqa: S608
                rows = _rows(
                    store,
                    f"SELECT {_RUN_COLUMNS} FROM runs{where}"  # noqa: S608
                    " ORDER BY runs.start_time DESC, runs.run_uuid LIMIT ? OFFSET ?",
                    [*args, q.limit, q.offset],
                )
                items, bad = _run_items(store, rows, sid)
            except _Failed as exc:
                state, problem, items = exc.state, exc.problem, None
        total_measure = (
            _no_total(Store(state, problem), sid, src)
            if items is None
            else measured_value("total", total, "count", [sid], src, n=total)
        )
    return TrackingRunsResponse(
        generated_at=utcnow(),
        sources=src.items(),
        scope=global_scope(q),
        store=state,  # ty: ignore[invalid-argument-type]
        problem=problem,  # ty: ignore[invalid-argument-type]
        experiment=None if wanted is None else str(wanted),
        total=total_measure,
        offset=q.offset,
        limit=q.limit,
        refused=count_of("refused", None if items is None else bad, sid, src),
        items=items,
    )


# ----------------------------------------------------------------------------- the registry

_VERSION_COLUMNS = ", ".join(
    _bounded(c)
    for c in (
        "name",
        "version",
        "creation_time",
        "last_updated_time",
        "current_stage",
        "run_id",
        "status",
        "workspace",
    )
)


_VERSION_WHERE = " WHERE name = ? AND workspace = ? AND version = ?"


def _version_tag_item(row: sqlite3.Row) -> TrackingVersionTagItem:
    name, value = str(row["key"]), row["value"]
    try:
        if isinstance(value, str):
            shown, kind = tv.shown_tag(name, value)
            return TrackingVersionTagItem(tag_name=name, setting=shown, value_kind=kind)  # ty: ignore[invalid-argument-type]
    except Exception:  # noqa: BLE001, S110 - one value that cannot be shown refuses that item only
        pass
    return TrackingVersionTagItem(tag_name=name, setting=None, value_kind="unreadable")


def _version_tags(store: Store, key: list[Any]) -> tuple[list[TrackingVersionTagItem], int]:
    """(the listed tags of a version, how many other tags it has). The listed names are asked for by name, so
    no number of other tags can push one out of the answer."""
    total = _count(store, f"SELECT COUNT(*) FROM model_version_tags{_VERSION_WHERE}", key)  # noqa: S608
    marks = ",".join("?" for _ in tv.VERSION_TAG_NAMES)
    rows = _rows(
        store,
        f"SELECT {_bounded('key')}, {_bounded('value')} FROM model_version_tags"  # noqa: S608
        f"{_VERSION_WHERE} AND key IN ({marks}) ORDER BY model_version_tags.key LIMIT ?",
        [*key, *tv.VERSION_TAG_NAMES, MAX_ROWS],
    )
    return [_version_tag_item(r) for r in rows], total - len(rows)


def _aliases(store: Store, key: list[Any]) -> tuple[list[str], bool]:
    """(the shown aliases of a version, whether some were left out). The factory's own aliases come first."""
    marks = ",".join("?" for _ in tv.ALIASES)
    select = f"SELECT {_bounded('alias')} FROM registered_model_aliases{_VERSION_WHERE}"  # noqa: S608
    order = " ORDER BY registered_model_aliases.alias LIMIT ?"
    own = _rows(store, f"{select} AND alias IN ({marks}){order}", [*key, *tv.ALIASES, MAX_ALIASES])
    room = MAX_ALIASES - len(own)
    others = _rows(
        store,
        f"{select} AND (alias IS NULL OR alias NOT IN ({marks})){order}",
        [*key, *tv.ALIASES, room + 1],
    )
    shown = [
        tv.shown_alias(a["alias"]) if isinstance(a["alias"], str) else _shown_ref(a["alias"])
        for a in [*own, *others[:room]]
    ]
    return shown, len(others) > room


def _version_item(store: Store, row: sqlite3.Row, shown_name: str) -> TrackingVersionItem:
    name, workspace = row["name"], row["workspace"]
    version = _int(row["version"], 1, 10**9)
    run = row["run_id"]
    aliases: list[str] | None = None
    aliases_more = False
    tags: list[TrackingVersionTagItem] | None = None
    hidden: int | None = None
    if version is not None and isinstance(name, str) and isinstance(workspace, str):
        key: list[Any] = [name, workspace, version]
        try:
            aliases, aliases_more = _aliases(store, key)
        except _Failed:
            aliases, aliases_more = None, False
        try:
            tags, hidden = _version_tags(store, key)
        except _Failed:
            tags, hidden = None, None
    run_ref = None if run in (None, "") else (_run_ref(run) or _shown_ref(run))
    return TrackingVersionItem(
        model_name=shown_name,
        version=version,
        integrity="ok" if version is not None else "unreadable",
        stage=_mapped(row["current_stage"], _STAGES),  # ty: ignore[invalid-argument-type]
        version_state=_mapped(row["status"], _VERSION_STATES),  # ty: ignore[invalid-argument-type]
        run_id=run_ref,
        aliases=aliases,
        aliases_more=aliases_more,
        tags=tags,
        hidden_tag_count=hidden,
        created_at=ms_time(row["creation_time"]),
        updated_at=ms_time(row["last_updated_time"]),
    )


def _version_or_refused(store: Store, row: sqlite3.Row, shown_name: str) -> TrackingVersionItem:
    try:
        return _version_item(store, row, shown_name)
    except Exception:  # noqa: BLE001 - one unreadable version must not hide the others
        return TrackingVersionItem(
            model_name=shown_name,
            integrity="unreadable",
            aliases=None,
            aliases_more=False,
            tags=None,
        )


def _model_item(store: Store, row: sqlite3.Row, sid: str, src: Sources) -> TrackingModelItem:
    name, workspace = row["name"], row["workspace"]
    created, updated = ms_time(row["creation_time"]), ms_time(row["last_updated_time"])
    if not isinstance(name, str) or not isinstance(workspace, str):
        return TrackingModelItem(
            model_name=_shown_ref(name),
            integrity="unreadable",
            version_count=refused_measure("version_count", "unreadable", "count", [sid], src=src),
            versions=None,
            versions_more=False,
            created_at=created,
            updated_at=updated,
            source_ids=[sid],
        )
    shown, case = tv.shown_model(name)
    versions: list[TrackingVersionItem] | None = None
    more = False
    try:
        count = _count(
            store, "SELECT COUNT(*) FROM model_versions WHERE name = ? AND workspace = ?", [name, workspace]
        )
        found = _rows(
            store,
            f"SELECT {_VERSION_COLUMNS} FROM model_versions"  # noqa: S608
            " WHERE name = ? AND workspace = ? ORDER BY model_versions.version DESC LIMIT ?",
            [name, workspace, MAX_VERSIONS + 1],
        )
        versions = [_version_or_refused(store, v, shown) for v in found[:MAX_VERSIONS]]
        more = len(found) > MAX_VERSIONS
        version_count = measured_value("version_count", count, "count", [sid], src)
    except _Failed:
        version_count = refused_measure("version_count", "unreadable", "count", [sid], src=src)
    return TrackingModelItem(
        model_name=shown,
        integrity="ok" if versions is not None else "unreadable",
        case=case,  # ty: ignore[invalid-argument-type]
        version_count=version_count,
        versions=versions,
        versions_more=more,
        created_at=created,
        updated_at=updated,
        source_ids=[sid],
    )


def models(rm: ReadModels, q: TrackingQuery) -> TrackingModelsResponse:
    src = Sources()
    with open_store(rm.paths) as store:
        state, problem = store.state, store.problem
        sid = _source(rm.paths, src, present=state != "missing")
        items: list[TrackingModelItem] | None = None
        bad, total = 0, 0
        if state == "present":
            try:
                total = _count(store, "SELECT COUNT(*) FROM registered_models")
                rows = _rows(
                    store,
                    f"SELECT {_bounded('name')}, {_bounded('workspace')},"  # noqa: S608
                    f" {_bounded('creation_time')}, {_bounded('last_updated_time')}"
                    " FROM registered_models ORDER BY registered_models.name,"
                    " registered_models.workspace LIMIT ? OFFSET ?",
                    [q.limit, q.offset],
                )
                items = []
                for r in rows:
                    try:
                        item = _model_item(store, r, sid, src)
                    except Exception:  # noqa: BLE001 - one unreadable model must not hide the others
                        item = TrackingModelItem(
                            model_name=_shown_ref(r["name"]),
                            integrity="unreadable",
                            version_count=refused_measure(
                                "version_count", "unreadable", "count", [sid], src=src
                            ),
                            versions=None,
                            versions_more=False,
                            source_ids=[sid],
                        )
                    bad += item.integrity != "ok"
                    items.append(item)
            except _Failed as exc:
                state, problem, items = exc.state, exc.problem, None
        total_measure = (
            _no_total(Store(state, problem), sid, src)
            if items is None
            else measured_value("total", total, "count", [sid], src, n=total)
        )
    return TrackingModelsResponse(
        generated_at=utcnow(),
        sources=src.items(),
        scope=global_scope(q),
        store=state,  # ty: ignore[invalid-argument-type]
        problem=problem,  # ty: ignore[invalid-argument-type]
        total=total_measure,
        offset=q.offset,
        limit=q.limit,
        refused=count_of("refused", None if items is None else bad, sid, src),
        items=items,
    )


# ----------------------------------------------------------------------------- one run


@dataclass
class _Listed:
    """The rows of one run's parameters, tags or metrics that are on the allowlist."""

    rows: list[sqlite3.Row] | None
    hidden: int | None
    more: bool


def _listed(store: Store, table: str, columns: str, run: str, listed: Any, cap: int) -> _Listed:
    try:
        rows = _rows(
            store,
            f"SELECT {columns} FROM {table} WHERE run_uuid = ?"  # noqa: S608 - names of this module
            f" ORDER BY {table}.key LIMIT ?",
            [run, MAX_ROWS + 1],
        )
    except _Failed:
        return _Listed(None, None, False)
    cut = len(rows) > MAX_ROWS
    rows = rows[:MAX_ROWS]
    keep = [r for r in rows if isinstance(r["key"], str) and listed(r["key"])]
    # when the read was cut, the number of other names is not known
    hidden = None if cut else len(rows) - len(keep)
    return _Listed(keep[:cap], hidden, cut or len(keep) > cap)


def _hidden(metric: str, found: _Listed, sid: str, src: Sources) -> Measure:
    if found.rows is None:
        return refused_measure(metric, "unreadable", "count", [sid], src=src)
    if found.hidden is None:
        return missing_value(metric, "unavailable", "count", [sid], src)
    return measured_value(metric, found.hidden, "count", [sid], src)


def _param_item(row: sqlite3.Row) -> TrackingParamItem:
    name, value = str(row["key"]), row["value"]
    try:
        if isinstance(value, str):
            shown, kind = tv.shown_param(name, value)
            return TrackingParamItem(param_name=name, setting=shown, value_kind=kind)  # ty: ignore[invalid-argument-type]
    except Exception:  # noqa: BLE001, S110 - one value that cannot be shown refuses that item only
        pass
    return TrackingParamItem(param_name=name, setting=None, value_kind="unreadable")


def _tag_item(row: sqlite3.Row) -> TrackingTagItem:
    name, value = str(row["key"]), row["value"]
    try:
        if isinstance(value, str):
            shown, kind = tv.shown_tag(name, value)
            return TrackingTagItem(tag_name=name, setting=shown, value_kind=kind)  # ty: ignore[invalid-argument-type]
    except Exception:  # noqa: BLE001, S110 - one value that cannot be shown refuses that item only
        pass
    return TrackingTagItem(tag_name=name, setting=None, value_kind="unreadable")


def metric_reading(
    value: object, is_nan: object, unit: str, sid: str, src: Sources, *, optimistic: bool = False
) -> tuple[str, Measure]:
    """(how the value is recorded, its measure). Only a finite number is measured; a dev or valid value
    carries the note that it is optimistic, whatever its unit."""
    note = NOTE_OPTIMISTIC if optimistic else None
    if is_nan not in (0, 1) or isinstance(is_nan, bool):
        return "unreadable", refused_measure("metric_value", "unreadable", unit, [sid], src=src)
    if is_nan == 1:
        return "nan", missing_value("metric_value", "unknown", unit, [sid], src, note=NOTE_NAN)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return "unreadable", refused_measure("metric_value", "unreadable", unit, [sid], src=src)
    if isinstance(value, float) and math.isnan(value):
        return "nan", missing_value("metric_value", "unknown", unit, [sid], src, note=NOTE_NAN)
    if abs(value) >= INFINITE:
        kind = "positive_infinity" if value > 0 else "negative_infinity"
        return kind, missing_value("metric_value", "unknown", unit, [sid], src, note=NOTE_INFINITE)
    return "finite", measured_value("metric_value", value, unit, [sid], src, note=note)


def _history(store: Store, run: str, name: str, cap: int, sid: str, src: Sources) -> list[Any]:
    """The latest `cap` points of one metric, in step (then time) order."""
    rows = _rows(
        store,
        f"SELECT {_bounded('value')}, {_bounded('timestamp')}, {_bounded('step')},"  # noqa: S608
        f" {_bounded('is_nan')} FROM metrics WHERE run_uuid = ? AND key = ?"
        " ORDER BY metrics.step DESC, metrics.timestamp DESC LIMIT ?",
        [run, name, cap],
    )
    unit, optimistic = tv.metric_unit(name) or "value", tv.metric_optimistic(name)
    out: list[TrackingPointItem] = []
    for r in reversed(rows):
        try:
            recorded, reading = metric_reading(r["value"], r["is_nan"], unit, sid, src, optimistic=optimistic)
            point = TrackingPointItem(
                step=_int(r["step"], -MAX_ID, MAX_ID),
                at=ms_time(r["timestamp"]),
                recorded=recorded,  # ty: ignore[invalid-argument-type]
                reading=reading,
            )
        except Exception:  # noqa: BLE001 - one point that cannot be shown is refused, not the others
            point = TrackingPointItem(
                recorded="unreadable",
                reading=refused_measure("metric_value", "unreadable", unit, [sid], src=src),
            )
        out.append(point)
    return out


def _point_counts(store: Store, run: str, names: list[str]) -> dict[str, int] | None:
    """How many points each of these metrics has (only the listed names are counted)."""
    if not names:
        return {}
    marks = ",".join("?" for _ in names)
    try:
        rows = _rows(
            store,
            f"SELECT {_bounded('key')}, COUNT(*) AS n FROM metrics"  # noqa: S608
            f" WHERE run_uuid = ? AND key IN ({marks}) GROUP BY metrics.key",
            [run, *names],
        )
    except _Failed:
        return None
    return {r["key"]: int(r["n"]) for r in rows if isinstance(r["key"], str)}


def _metric_item(
    store: Store, run: str, row: sqlite3.Row, n: int | None, budget: int, sid: str, src: Sources
) -> TrackingMetricItem:
    """One metric. `points_state` says what became of its recorded points: `listed`, `too_few` (fewer than
    two: no series), `over_budget` (the answer's budget of points is used up) or `unreadable`."""
    name = str(row["key"])
    unit, optimistic = tv.metric_unit(name) or "value", tv.metric_optimistic(name)
    recorded, latest = metric_reading(row["value"], row["is_nan"], unit, sid, src, optimistic=optimistic)
    points: list[TrackingPointItem] = []
    state = "unreadable"
    if n is None:
        count = refused_measure("point_count", "unreadable", "count", [sid], src=src)
    else:
        count = measured_value("point_count", n, "count", [sid], src)
        cap = min(MAX_POINTS, budget)
        if n < 2:
            state = "too_few"
        elif cap < 2:
            state = "over_budget"
        else:
            try:
                points = _history(store, run, name, cap, sid, src)
            except _Failed:
                points = []
            state = "listed" if points else "unreadable"
    return TrackingMetricItem(
        metric_name=name,
        optimistic=optimistic,
        recorded=recorded,  # ty: ignore[invalid-argument-type]
        latest=latest,
        point_count=count,
        points=points,
        points_state=state,
        points_more=n is not None and n >= 2 and len(points) < n,
    )


def _refused_metric(name: str, sid: str, src: Sources) -> TrackingMetricItem:
    unit = tv.metric_unit(name) or "value"
    return TrackingMetricItem(
        metric_name=name,
        optimistic=tv.metric_optimistic(name),
        recorded="unreadable",
        latest=refused_measure("metric_value", "unreadable", unit, [sid], src=src),
        point_count=refused_measure("point_count", "unreadable", "count", [sid], src=src),
        points=[],
        points_state="unreadable",
        points_more=False,
    )


def _metrics(
    store: Store, run: str, found: _Listed, sid: str, src: Sources
) -> tuple[list[TrackingMetricItem] | None, bool]:
    if found.rows is None:
        return None, False
    counts = _point_counts(store, run, [str(r["key"]) for r in found.rows])
    out: list[TrackingMetricItem] = []
    left = MAX_RUN_POINTS
    for row in found.rows:
        name = str(row["key"])
        try:
            n = None if counts is None else counts.get(name, 0)
            item = _metric_item(store, run, row, n, left, sid, src)
        except Exception:  # noqa: BLE001 - one metric that cannot be shown must not hide the others
            item = _refused_metric(name, sid, src)
        left -= len(item.points)
        out.append(item)
    return out, found.more


def _run_versions(store: Store, run: str) -> tuple[list[TrackingVersionItem] | None, bool]:
    try:
        rows = _rows(
            store,
            f"SELECT {_VERSION_COLUMNS} FROM model_versions WHERE run_id = ?"  # noqa: S608
            " ORDER BY model_versions.name, model_versions.version DESC LIMIT ?",
            [run, MAX_VERSIONS + 1],
        )
    except _Failed:
        return None, False
    items = [
        _version_or_refused(
            store,
            r,
            tv.shown_model(r["name"])[0] if isinstance(r["name"], str) else _shown_ref(r["name"]),
        )
        for r in rows[:MAX_VERSIONS]
    ]
    return items, len(rows) > MAX_VERSIONS


# ----------------------------------------------------------------------------- the dev metrics of one run


@dataclass(frozen=True)
class DevMetric:
    name: str
    recorded: str
    reading: Measure


@dataclass(frozen=True)
class RunDevMetrics:
    """The `dev.` and `valid_` metrics of one run, for the candidate screen (Y33). `state` is `recorded`,
    `none_recorded`, `run_not_found` or `store_missing` / `store_refused` / `store_unreadable`. `metrics` is
    None unless the run was read; `hidden` (names that are not on the allowlist, only counted) is None when it
    is not known."""

    state: str
    problem: str | None
    sid: str
    deleted: bool | None = None
    metrics: list[DevMetric] | None = None
    more: bool = False
    hidden: int | None = None


def run_dev_metrics(paths: FactoryPaths, run: str, src: Sources) -> RunDevMetrics:
    """The latest recorded dev and valid metrics of the run `run` (only the allowlisted names, each marked
    optimistic), read like every Tracking value."""
    with open_store(paths) as store:
        sid = _source(paths, src, present=store.state != "missing")
        if store.state != "present":
            return RunDevMetrics(f"store_{store.state}", store.problem, sid)
        try:
            found = _rows(
                store,
                f"SELECT {_bounded('lifecycle_stage')} FROM runs WHERE run_uuid = ? LIMIT 1",  # noqa: S608
                [run],
            )
            if not found:
                return RunDevMetrics("run_not_found", None, sid)
            rows = _rows(
                store,
                f"SELECT {_bounded('key')}, {_bounded('value')}, {_bounded('is_nan')}"  # noqa: S608
                " FROM latest_metrics WHERE run_uuid = ? ORDER BY latest_metrics.key LIMIT ?",
                [run, MAX_ROWS + 1],
            )
        except _Failed as exc:
            return RunDevMetrics(f"store_{exc.state}", exc.problem, sid)
    lifecycle = _lifecycle(found[0]["lifecycle_stage"])
    cut = len(rows) > MAX_ROWS
    rows = rows[:MAX_ROWS]
    dev = [r for r in rows if not isinstance(r["key"], str) or tv.metric_optimistic(r["key"])]
    listed = [r for r in dev if isinstance(r["key"], str) and tv.metric_unit(r["key"]) is not None]
    out: list[DevMetric] = []
    for row in listed[:MAX_METRICS]:
        name = str(row["key"])
        unit = tv.metric_unit(name) or "value"
        try:
            recorded, reading = metric_reading(row["value"], row["is_nan"], unit, sid, src, optimistic=True)
        except Exception:  # noqa: BLE001 - one value that cannot be shown refuses that metric only
            recorded, reading = (
                "unreadable",
                refused_measure("metric_value", "unreadable", unit, [sid], src=src),
            )
        out.append(DevMetric(name, recorded, reading))
    more = cut or len(listed) > MAX_METRICS
    return RunDevMetrics(
        "recorded" if out or cut else "none_recorded",
        None,
        sid,
        deleted=None if lifecycle in (None, "other") else lifecycle == "deleted",
        metrics=out,
        more=more,
        hidden=None if cut else len(dev) - len(listed),
    )


def run_detail(rm: ReadModels, run: str) -> TrackingRunDetailResponse | None:
    """One run by its id. None: no such run (or no store at all); a store that cannot be read raises
    `StoreUnreadable`."""
    src = Sources()
    with open_store(rm.paths) as store:
        if store.state == "missing":
            return None
        if store.state != "present":
            raise StoreUnreadable("the MLflow store cannot be read")
        sid = _source(rm.paths, src, present=True)
        try:
            rows = _rows(store, f"SELECT {_RUN_COLUMNS} FROM runs WHERE run_uuid = ? LIMIT 1", [run])  # noqa: S608
            if not rows:
                return None
            item = _run_items(store, rows, sid)[0][0]
            experiment = (
                None
                if item.experiment_id is None
                else _find_experiment(store, int(item.experiment_id), sid, src)
            )
        except _Failed:
            raise StoreUnreadable("the MLflow store cannot be read") from None
        params = _listed(
            store, "params", f"{_bounded('key')}, {_bounded('value')}", run, tv.param_listed, MAX_SHOWN
        )
        tags = _listed(
            store, "tags", f"{_bounded('key')}, {_bounded('value')}", run, tv.tag_listed, MAX_SHOWN
        )
        metrics = _listed(
            store,
            "latest_metrics",
            f"{_bounded('key')}, {_bounded('value')}, {_bounded('is_nan')}",
            run,
            lambda name: tv.metric_unit(name) is not None,
            MAX_METRICS,
        )
        metric_items, metrics_more = _metrics(store, run, metrics, sid, src)
        versions, versions_more = _run_versions(store, run)
        return TrackingRunDetailResponse(
            generated_at=utcnow(),
            item=item,
            experiment=experiment,
            params=None if params.rows is None else [_param_item(r) for r in params.rows],
            params_more=params.more,
            hidden_params=_hidden("hidden_params", params, sid, src),
            tags=None if tags.rows is None else [_tag_item(r) for r in tags.rows],
            tags_more=tags.more,
            hidden_tags=_hidden("hidden_tags", tags, sid, src),
            metrics=metric_items,
            metrics_more=metrics_more,
            hidden_metrics=_hidden("hidden_metrics", metrics, sid, src),
            versions=versions,
            versions_more=versions_more,
            sources=src.items(),
        )


__all__ = [
    "ALLOWED",
    "classify",
    "connect_ro",
    "db_path",
    "experiment_detail",
    "experiments",
    "find_experiment_id",
    "models",
    "ms_time",
    "open_store",
    "run_detail",
    "run_dev_metrics",
    "runs",
]
