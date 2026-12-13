"""The readers of the Inference supplement (Y36, ADR-0077, design 17 section 8.6): what the serving writers
stored, read only. Nothing here writes, creates or changes a file.

What is read, and nothing else:

* the control ledger (`serving.records`, `runtime.releases`, `batch`): of `prediction_events` (one event per
  record of every answered attempt; only record 0, which counts the attempt) the status and, of the event
  document, `case`, `release_id`, `candidate`, `latency_ms` and, of a failed attempt, the error code
  `output.error`; the keys that say whether a request is simulated (the provenance rule of the dashboard,
  `obs.dashboard.collect`); the ids of the recorded releases; of `batch_jobs` the case, candidate, state
  and the row counts. Only the columns of the `*_ALLOWED` tables can be read (an SQLite authorizer). The rest
  of an event document (outputs, input references, summaries, times) is parsed in memory and dropped; no
  request key, id, response body or digest of an input leaves this module;
* the asynchronous job store (`serving.jobs`, `.factory/inference-jobs/jobs.sqlite`): case, candidate, state
  and number of records, never an owner, a key, an id, a file reference or a digest;
* the online explanation log (`serving.explain`, `.factory/events/explanations/<date>.jsonl`): of a line the
  candidate, the case, how many explanations it returned and whether one was truncated. The numbers, the keyed
  input digests and every other field of a line are dropped.

Files: a store is opened only when every directory from the project root down to it is a real directory and
the database and its sidecars are regular files with one name (`readmodels.files`). SQLite is opened so that
it creates and changes nothing: with both `-wal` and `-shm` present as a reader that does not write the shared
index (`mode=ro&readonly_shm=1`); with no sidecar at all as an immutable file, and the answer is used only if
no sidecar appeared and the file did not change while it was read; with only some sidecars it is not opened
(`needs_recovery`). The raw database file is never opened here (closing a second descriptor of a database
would drop the locks of this process's own connections).
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import sqlite3
import stat
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.obs.dashboard.collect import REPLAY_PROJECT_FILE
from mlops_factory.obs.dashboard.frames import REPLAY_KEY
from mlops_factory.paths import FactoryPaths

from .files import directory_state, file_problem, read_file
from .vocab import case_word

# bounds: a store beyond them is not aggregated, and the answer says so (never a part shown as the whole)
ATTEMPT_BOUND = 100_000  # answered attempts (record 0 of an attempt) aggregated at most
EVENT_BYTES = 256 * 1024  # a stored event longer than this is not parsed: that attempt is unreadable
TOTAL_EVENT_BYTES = 128 * 1024 * 1024  # event documents read at most in one answer
KEY_BOUND = 200_000  # request keys of one provenance list, recorded releases
PLAN_BOUND = 1000  # A/B plans read
PLAN_BYTES = 64 * 1024  # a longer plan is not parsed: its requests are neither live nor simulated
JOB_BOUND = 100_000  # jobs of one store aggregated at most
EXPLANATION_FILES = 400  # files of the explanation log read at most (the newest by name)
EXPLANATION_FILE_BYTES = 16 * 1024 * 1024
EXPLANATION_TOTAL_BYTES = 64 * 1024 * 1024
EXPLANATION_LINE_BYTES = 1024 * 1024
EXPLANATION_LINES = 200_000  # lines of the log read at most (whole files; the rest are counted as not read)
MAX_EXPLAINED = 10_000  # explanations of one logged request
MAX_LATENCY_MS = 1e9
BUSY_MS = 2000
DEADLINE_S = 10.0
SIDECARS = ("-journal", "-wal", "-shm")

EXPLANATION_SCHEMA = "factory.explanation.online/v1"  # `serving.explain.RECORD_SCHEMA` (a test compares)
EXPLANATION_NAME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\.jsonl")
JOBS_DB = ("inference-jobs", "jobs.sqlite")  # `serving.jobs` (a test compares)
STATUSES = ("ok", "error", "rejected")  # the status of a prediction event
TIMEOUT_CODE = "timeout"
_CASES = frozenset(CASES)
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_IDENTIFIER = re.compile(r"[a-z0-9][a-z0-9_.:\-]{0,127}")  # a release id (`contracts.base.Identifier`)

PREDICTION_ALLOWED: dict[str, tuple[str, ...]] = {
    "prediction_events": (
        "seq",
        "idempotency_key",
        "prediction_id",
        "record_index",
        "status",
        "event_json",
    ),
    "prediction_requests": ("idempotency_key", "ab_plan_digest"),
    "route_requests": ("idempotency_key",),
    "feedback_inputs": ("prediction_id",),
    "ab_plans": ("plan_digest", "plan_json"),
    "events": ("entity", "kind", "to_state"),
}
BATCH_ALLOWED: dict[str, tuple[str, ...]] = {
    "batch_jobs": ("case_id", "candidate", "state", "n_rows", "failed_rows")
}
ASYNC_ALLOWED: dict[str, tuple[str, ...]] = {"inference_jobs": ("case_id", "candidate", "state", "n_records")}
ALLOWED_FUNCTIONS = frozenset({"count", "length", "typeof"})
# a column that an older ledger lacks without that being a fault (added by a later migration)
OPTIONAL_COLUMNS = frozenset({("prediction_requests", "ab_plan_digest")})


class NotRead(Exception):
    """A store that gives no answer: `state` (`missing`, `refused`, `unreadable`, `over_bound`) and why."""

    def __init__(self, state: str, problem: str | None = None) -> None:
        super().__init__(state, problem)
        self.state = state
        self.problem = problem


# ----------------------------------------------------------------------------- opening a store


def _look(path: Path) -> os.stat_result | None:
    """The status of a file of a store, None when it is not there; refused when it is not a plain file."""
    try:
        st = path.lstat()
    except FileNotFoundError:
        return None
    except OSError:
        raise NotRead("unreadable", "unreadable") from None
    if (why := file_problem(st)) is not None:
        raise NotRead("refused", why)
    return st


def _identity(st: os.stat_result) -> tuple[int, ...]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _beside(db: Path) -> dict[str, os.stat_result | None]:
    return {suffix: _look(db.with_name(db.name + suffix)) for suffix in SIDECARS}


def _authorizer(allowed: Mapping[str, Sequence[str]]) -> Callable[..., int]:
    def authorize(action: int, first: str | None, second: str | None, *_: object) -> int:
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and str(second).lower() in ALLOWED_FUNCTIONS:
            return sqlite3.SQLITE_OK
        if (
            action == sqlite3.SQLITE_READ
            and first in allowed
            and (not second or second in allowed[str(first)])
        ):
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    return authorize


def _decode(raw: bytes) -> str | bytes:
    """A stored TEXT value; one that is not UTF-8 stays bytes (and is unreadable where it is used)."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw


def _problem_of(exc: sqlite3.Error) -> str:
    name = str(getattr(exc, "sqlite_errorname", ""))
    if name.startswith("SQLITE_NOTADB"):
        return "not_a_database"
    if name.startswith("SQLITE_BUSY") or name.startswith("SQLITE_LOCKED"):
        return "locked"
    if name.startswith("SQLITE_READONLY"):  # a log or journal only a writer can recover
        return "needs_recovery"
    return "unreadable"


@dataclass(frozen=True)
class Store:
    conn: sqlite3.Connection
    tables: frozenset[str]  # the allowed tables the database has
    columns: Mapping[str, frozenset[str]]


@contextmanager
def open_store(root: Path, db: Path, allowed: Mapping[str, Sequence[str]]) -> Generator[Store]:
    """A read-only connection to `db`, limited to the columns of `allowed`; `NotRead` when it cannot be had
    without creating or changing a file. Every query inside the block reads one state of the database."""
    state, problem = directory_state(root, db.parent)
    if state != "present":
        raise NotRead(state, problem)
    main = _look(db)
    beside = _beside(db)
    journal, wal, shm = (beside[s] for s in SIDECARS)
    if main is None:
        if any(beside.values()):  # a log without its database: records may be in it
            raise NotRead("unreadable", "needs_recovery")
        raise NotRead("missing")
    if main.st_size == 0:
        raise NotRead("unreadable", "not_a_database")
    if not os.access(db, os.R_OK):
        raise NotRead("unreadable", "unreadable")
    if (wal is None) != (shm is None) or (wal is None and journal is not None):
        raise NotRead("unreadable", "needs_recovery")
    immutable = wal is None
    query = "?mode=ro&immutable=1" if immutable else "?mode=ro&readonly_shm=1"
    conn: sqlite3.Connection | None = None
    try:
        try:
            conn = sqlite3.connect(
                db.resolve().as_uri() + query,
                uri=True,
                timeout=BUSY_MS / 1000,
                isolation_level=None,
                check_same_thread=False,
            )
            conn.text_factory = _decode
            conn.execute("PRAGMA query_only=1")
            conn.execute(f"PRAGMA busy_timeout={BUSY_MS}")
            conn.execute("BEGIN")
            names = {
                str(r[0])
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')")
            }
            columns: dict[str, frozenset[str]] = {}
            for table, wanted in allowed.items():
                if table not in names:
                    continue
                have = frozenset(str(r[1]) for r in conn.execute(f'PRAGMA table_info("{table}")'))
                if any(c not in have and (table, c) not in OPTIONAL_COLUMNS for c in wanted):
                    raise NotRead("unreadable", "missing_column")
                columns[table] = have
            deadline = time.monotonic() + DEADLINE_S
            conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
            conn.set_authorizer(_authorizer(allowed))
            yield Store(conn, frozenset(columns), columns)
        except sqlite3.Error as exc:
            raise NotRead("unreadable", _problem_of(exc)) from None
        except (OverflowError, ValueError, TypeError, MemoryError):
            raise NotRead("unreadable", "unreadable") from None
    finally:
        if conn is not None:
            with contextlib.suppress(sqlite3.Error):
                conn.close()
    if immutable:  # the answer stands only if nothing wrote while it was read
        after = _look(db)
        if after is None or _identity(after) != _identity(main) or any(_beside(db).values()):
            raise NotRead("unreadable", "changed_during_read")


def _bounded(column: str, limit: int = 300) -> str:
    """A column read only up to `limit` bytes; a longer one reads as a blob (unreadable where it is used)."""
    return f"CASE WHEN length(CAST({column} AS BLOB)) > {limit} THEN X'00' ELSE {column} END"


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _word(value: object, words: Sequence[str] | frozenset[str]) -> str | None:
    return value if isinstance(value, str) and value in words else None


def _shaped(value: object, shape: re.Pattern[str]) -> str | None:
    return value if isinstance(value, str) and shape.fullmatch(value) else None


def _whole(value: object, low: int, high: int) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if low <= value <= high else None


# ----------------------------------------------------------------------------- strict JSON

_HUGE = object()  # an integer too long to be a count or a latency
_REPEATED = object()  # a name written twice: neither value is taken


def _parse_int(text: str) -> object:
    return int(text) if len(text) <= 20 else _HUGE


def _no_constant(text: str) -> object:
    raise ValueError("NaN and Infinity are not JSON")


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        out[key] = _REPEATED if key in out else value
    return out


def strict_object(text: str) -> dict[str, Any] | None:
    """A JSON object, or None (not JSON, NaN or Infinity, nested too deeply, not an object)."""
    try:
        value = json.loads(text, parse_int=_parse_int, parse_constant=_no_constant, object_pairs_hook=_pairs)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


# ----------------------------------------------------------------------------- the prediction records


@dataclass(frozen=True)
class Attempt:
    """One answered attempt. None: the record does not give this in a form that can be used."""

    case: str | None = None
    release: str | None = None
    candidate: str | None = None
    provenance: str | None = None  # `live` or `simulated`
    status: str | None = None  # `ok`, `error` or `rejected`
    timeout: bool | None = None  # of an `error`: whether its code is the timeout's
    latency_ms: float | None = None  # of an `ok` attempt only


@dataclass(frozen=True)
class AttemptsRead:
    state: str  # `present`, `missing`, `refused`, `unreadable`, `over_bound`
    problem: str | None = None
    recorded: int | None = None  # the attempts the ledger holds, when they were counted
    attempts: tuple[Attempt, ...] = ()
    releases: frozenset[str] = frozenset()  # the release ids that a release record names


def replay_project(paths: FactoryPaths) -> bool:
    """Whether the project is marked as a replay copy (everything in it is simulated). `NotRead` when that
    cannot be established: a record is then neither live nor simulated."""
    directory = paths.factory / "replays"
    state, _problem = directory_state(paths.root, directory)
    if state == "missing":
        return False
    if state == "present":
        try:
            st = (directory / REPLAY_PROJECT_FILE).lstat()
        except FileNotFoundError:
            return False
        except OSError:
            raise NotRead("unreadable", "replay_marker") from None
        if stat.S_ISREG(st.st_mode) and st.st_nlink == 1:
            return True
    raise NotRead("unreadable", "replay_marker")


def _bounded_rows(conn: sqlite3.Connection, sql: str, limit: int, args: Sequence[Any] = ()) -> list[Any]:
    rows = conn.execute(f"{sql} LIMIT ?", (*args, limit + 1)).fetchall()
    if len(rows) > limit:
        raise NotRead("over_bound", "too_many_records")
    return rows


@dataclass(frozen=True)
class _Marks:
    """What says a request key is simulated, or leaves it unknown (`obs.dashboard.collect.key_prov`)."""

    replay: bool
    bound: frozenset[str]
    routed: frozenset[str]
    simulated_plan: frozenset[str]
    unknown_plan: frozenset[str]

    def provenance(self, key: str | None) -> str | None:
        if self.replay:
            return "simulated"
        if key is None:
            return None
        if key in self.bound:
            return "simulated"
        if REPLAY_KEY.fullmatch(key) and key not in self.routed:
            return "simulated"
        if key in self.simulated_plan:
            return "simulated"
        return None if key in self.unknown_plan else "live"


def _marks(store: Store, replay: bool) -> _Marks:
    conn = store.conn
    bound: set[str] = set()
    routed: set[str] = set()
    simulated: set[str] = set()
    unknown: set[str] = set()
    if "feedback_inputs" in store.tables:
        sql = (
            f"SELECT DISTINCT {_bounded('e.idempotency_key')} FROM feedback_inputs f"  # noqa: S608
            " JOIN prediction_events e ON e.prediction_id = f.prediction_id"
        )
        bound = {k for (k,) in _bounded_rows(conn, sql, KEY_BOUND) if isinstance(k, str)}
    if "route_requests" in store.tables:
        sql = f"SELECT DISTINCT {_bounded('idempotency_key')} FROM route_requests"  # noqa: S608
        routed = {k for (k,) in _bounded_rows(conn, sql, KEY_BOUND) if isinstance(k, str)}
    if "ab_plan_digest" in store.columns.get("prediction_requests", frozenset()):
        plans: dict[str, str | None] = {}  # plan digest -> its evidence word, None when it cannot be read
        if "ab_plans" in store.tables:
            sql = f"SELECT {_bounded('plan_digest')}, {_bounded('plan_json', PLAN_BYTES)} FROM ab_plans"  # noqa: S608
            for digest, text in _bounded_rows(conn, sql, PLAN_BOUND):
                doc = strict_object(text) if isinstance(text, str) else None
                evidence = None if doc is None else doc.get("evidence")
                if isinstance(digest, str):
                    plans[digest] = evidence if isinstance(evidence, str) else None
        sql = (
            f"SELECT {_bounded('idempotency_key')}, {_bounded('ab_plan_digest')} FROM prediction_requests"  # noqa: S608
            " WHERE ab_plan_digest IS NOT NULL"
        )
        for key, digest in _bounded_rows(conn, sql, KEY_BOUND):
            if not isinstance(key, str):
                continue
            evidence = plans.get(digest) if isinstance(digest, str) else None
            if evidence == "simulated":
                simulated.add(key)
            elif evidence is None:
                unknown.add(key)
    return _Marks(replay, frozenset(bound), frozenset(routed), frozenset(simulated), frozenset(unknown))


def _releases(store: Store) -> frozenset[str]:
    if "events" not in store.tables:
        return frozenset()
    sql = (
        f"SELECT DISTINCT {_bounded('to_state')} FROM events"  # noqa: S608
        " WHERE entity = 'release' AND kind = 'release_recorded'"
    )
    return frozenset(r for (r,) in _bounded_rows(store.conn, sql, KEY_BOUND) if isinstance(r, str))


def _attempt(status: object, document: object, provenance: str | None) -> Attempt:
    word = _word(status, STATUSES)
    event = strict_object(document) if isinstance(document, str) else None
    if event is None:
        return Attempt(provenance=provenance, status=word)
    timeout: bool | None = None
    latency: float | None = None
    if word == "error":
        output = event.get("output")
        code = output.get("error") if isinstance(output, dict) else None
        timeout = None if not isinstance(code, str) else code == TIMEOUT_CODE
    elif word == "ok":
        value = event.get("latency_ms")
        if (
            isinstance(value, int | float)
            and not isinstance(value, bool)
            and math.isfinite(value)
            and 0 <= value <= MAX_LATENCY_MS
        ):
            latency = float(value)
    return Attempt(
        case=case_word(event.get("case")),
        release=_shaped(event.get("release_id"), _IDENTIFIER),
        candidate=_shaped(event.get("candidate"), _DIGEST),
        provenance=provenance,
        status=word,
        timeout=timeout,
        latency_ms=latency,
    )


def _predictions(store: Store, replay: bool) -> AttemptsRead:
    conn = store.conn
    if "prediction_events" not in store.tables:
        return AttemptsRead("missing")
    recorded = int(
        conn.execute("SELECT count(*) FROM prediction_events WHERE record_index = 0").fetchone()[0]
    )
    # a record index that is no integer: it may or may not count an attempt, and nothing else of it is used
    odd = int(
        conn.execute(
            "SELECT count(*) FROM prediction_events WHERE typeof(record_index) != 'integer'"
        ).fetchone()[0]
    )
    if recorded + odd > ATTEMPT_BOUND:
        return AttemptsRead("over_bound", "too_many_records", recorded + odd)
    try:
        marks = _marks(store, replay)
        releases = _releases(store)
    except NotRead as exc:
        if exc.state != "over_bound":
            raise
        return AttemptsRead("over_bound", "too_many_keys", recorded + odd)
    cursor = conn.execute(
        f"SELECT {_bounded('idempotency_key')}, {_bounded('status', 16)},"  # noqa: S608
        " length(CAST(event_json AS BLOB)),"
        f" CASE WHEN typeof(event_json) = 'text' AND length(CAST(event_json AS BLOB)) <= {EVENT_BYTES}"
        " THEN event_json END"
        " FROM prediction_events WHERE record_index = 0 ORDER BY seq"
    )
    attempts: list[Attempt] = []
    total = 0
    for key, status, size, document in cursor:
        total += min(int(size or 0), EVENT_BYTES)
        if total > TOTAL_EVENT_BYTES:
            return AttemptsRead("over_bound", "too_large", recorded + odd)
        attempts.append(_attempt(status, document, marks.provenance(_text(key))))
    cursor.close()
    attempts.extend(Attempt() for _ in range(odd))
    return AttemptsRead("present", None, recorded + odd, tuple(attempts), releases)


def read_attempts(paths: FactoryPaths) -> AttemptsRead:
    """Every answered attempt the control ledger holds now, or why that cannot be given."""
    try:
        with open_store(paths.root, paths.control_db, PREDICTION_ALLOWED) as store:
            found = _predictions(store, replay_project(paths))
    except NotRead as exc:
        return AttemptsRead(exc.state, exc.problem)
    return found


# ----------------------------------------------------------------------------- the batch and async jobs


@dataclass(frozen=True)
class Job:
    case: str | None
    status: str | None
    candidate: str | None  # None with `no_candidate`: none yet; else it cannot be read
    no_candidate: bool
    items: int | None  # the rows of a batch job, the records of an asynchronous one; None: not usable
    failed: int | None  # the failed rows of a batch job
    failed_recorded: bool  # whether the job records a number of failed rows at all


@dataclass(frozen=True)
class JobsRead:
    state: str
    problem: str | None = None
    jobs: tuple[Job, ...] = ()
    recorded: int | None = None  # the jobs a store holds, when they are more than are counted


def _read_jobs(
    root: Path,
    db: Path,
    table: str,
    allowed: Mapping[str, Sequence[str]],
    statuses: Sequence[str],
    *,
    batch: bool,
) -> JobsRead:
    items_column = "n_rows" if batch else "n_records"
    failed_column = "failed_rows" if batch else "NULL"
    try:
        with open_store(root, db, allowed) as store:
            held = 0
            if table in store.tables:
                held = int(store.conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0])  # noqa: S608
            if table not in store.tables:
                # a ledger without the batch table recorded no batch job; the asynchronous store is that one
                # table, so a database without it cannot be read as the store, and it does exist
                found = JobsRead("missing") if batch else JobsRead("unreadable", "missing_table")
            elif held > JOB_BOUND:
                found = JobsRead("over_bound", "too_many_records", recorded=held)
            else:
                sql = (
                    f"SELECT {_bounded('case_id', 64)}, {_bounded('state', 64)},"  # noqa: S608
                    f" {_bounded('candidate', 100)}, {_bounded(items_column, 32)},"
                    f" {'NULL' if not batch else _bounded(failed_column, 32)} FROM {table}"
                )
                jobs = tuple(
                    Job(
                        case=case_word(case),
                        status=_word(status, statuses),
                        candidate=_shaped(candidate, _DIGEST),
                        no_candidate=candidate is None,
                        items=_whole(items, 0, 10**12),
                        failed=_whole(failed, 0, 10**12),
                        failed_recorded=failed is not None,
                    )
                    for case, status, candidate, items, failed in store.conn.execute(sql).fetchall()
                )
                found = JobsRead("present", None, jobs)
    except NotRead as exc:
        return JobsRead(exc.state, exc.problem)
    return found


def read_batch_jobs(paths: FactoryPaths, statuses: Sequence[str]) -> JobsRead:
    return _read_jobs(paths.root, paths.control_db, "batch_jobs", BATCH_ALLOWED, statuses, batch=True)


def read_async_jobs(paths: FactoryPaths, statuses: Sequence[str]) -> JobsRead:
    db = paths.factory.joinpath(*JOBS_DB)
    return _read_jobs(paths.root, db, "inference_jobs", ASYNC_ALLOWED, statuses, batch=False)


# ----------------------------------------------------------------------------- the online explanation log


@dataclass(frozen=True)
class ExplanationLine:
    """One logged (answered) explanation request. None: that part cannot be used."""

    candidate: str | None = None
    case: str | None = None
    explanations: int | None = None
    truncated: bool | None = None

    @property
    def complete(self) -> bool:
        return None not in (self.candidate, self.case, self.explanations, self.truncated)


@dataclass(frozen=True)
class ExplanationLog:
    state: str  # `present`, `missing`, `refused`, `unreadable`
    problem: str | None = None
    lines: tuple[ExplanationLine, ...] = ()
    files_read: int = 0
    files_refused: int = 0  # files of the log that are not read (a link, a pipe, too long, no access ...)
    files_cut: int = 0  # files beyond what is read

    @property
    def complete(self) -> bool:
        """Whether every file of the log was read (its lines are judged one by one)."""
        return self.state in ("present", "missing") and not self.files_refused and not self.files_cut


def _line(raw: bytes) -> ExplanationLine:
    if len(raw) > EXPLANATION_LINE_BYTES:
        return ExplanationLine()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return ExplanationLine()
    doc = strict_object(text)
    if doc is None or doc.get("schema_version") != EXPLANATION_SCHEMA:
        return ExplanationLine()
    inputs, truncated = doc.get("inputs"), doc.get("truncated")
    explained = len(inputs) if isinstance(inputs, list) and 1 <= len(inputs) <= MAX_EXPLAINED else None
    return ExplanationLine(
        candidate=_shaped(doc.get("candidate"), _DIGEST),
        case=case_word(doc.get("case")),
        explanations=explained,
        truncated=truncated if isinstance(truncated, bool) else None,
    )


def read_explanations(paths: FactoryPaths) -> ExplanationLog:
    """The lines of the online explanation log (`serving.explain`: one per answered request)."""
    directory = paths.events / "explanations"
    state, problem = directory_state(paths.root, directory)
    if state != "present":
        return ExplanationLog(state, problem)
    try:
        with os.scandir(directory) as entries:
            names = sorted((e.name for e in entries if EXPLANATION_NAME.fullmatch(e.name)), reverse=True)
    except OSError:
        return ExplanationLog("unreadable", "unreadable")
    lines: list[ExplanationLine] = []
    read = refused = total = 0
    cut = max(0, len(names) - EXPLANATION_FILES)
    chosen = names[:EXPLANATION_FILES]
    for index, name in enumerate(chosen):
        found = read_file(directory / name, EXPLANATION_FILE_BYTES)
        if found.data is None:
            refused += 1
            continue
        total += len(found.data)
        if total > EXPLANATION_TOTAL_BYTES or len(lines) + found.data.count(b"\n") > EXPLANATION_LINES:
            cut += len(chosen) - index
            break
        read += 1
        parts = found.data.split(b"\n")
        tail = parts.pop()  # what follows the last newline: empty, or a line that is not written completely
        lines.extend(_line(p) for p in parts)
        if tail:
            lines.append(ExplanationLine())
    return ExplanationLog("present", None, tuple(lines), read, refused, cut)


__all__ = [
    "ATTEMPT_BOUND",
    "Attempt",
    "AttemptsRead",
    "ExplanationLine",
    "ExplanationLog",
    "Job",
    "JobsRead",
    "NotRead",
    "open_store",
    "read_async_jobs",
    "read_attempts",
    "read_batch_jobs",
    "read_explanations",
]
