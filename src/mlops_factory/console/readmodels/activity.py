"""The Activity time series and the two Overview counts (Y37, ADR-0077, design 17 section 8.7). Read only:
nothing here writes, creates or changes a file.

One row per recorded run, from the stores the other screens read:

* `quick`: the verified manifest of each run of `factory quick run` (`readmodels.quick`);
* `pipeline`: one row per run of a workflow in the ledger's `pipeline_workflow` events (the state rules of
  `readmodels.pipelines`; the link opens the workflow, whose screen shows its latest run);
* `tuning` / `experiment_loop`: one row per experiment loop: `tuning` when its first event records a parameter
  search, else `experiment_loop`; when that cannot be read the row says so and neither number is measured;
* `batch`: `batch_jobs`; `async_job`: the asynchronous job store (`serving.jobs`);
* `case_run`: one row per attempt of a case-run step (ledger jobs of `report.case_step`);
* `acceptance`: one row per intake row (`evaluation_intake`): its intake state only, never a verdict.

Development loops, operations loops and factory loops are not listed. Only the columns of the `*_ALLOWED`
tables are read, through the opener of the Inference supplement (`inference_reads.open_store`: no link, no
second name, no file created or changed). No argument, path, value, reason or event detail leaves this module.

Each source is read on its own, newest first and bounded: one that cannot be read is said to be so (never a
count of 0), one that is not there records nothing, and what is not listed is counted.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.paths import FactoryPaths

from . import asyncjobs, data_reports, evaluations, inference_reads, pipelines, quick, search, tracking
from .activity_models import (
    ActivityItem,
    ActivityKind,
    ActivityKindCount,
    ActivityOrigin,
    ActivityRecentResponse,
    ActivityResponse,
    ActivityState,
    ActivityStoreItem,
)
from .build import Sources, marker, measured_value, missing_value, utcnow
from .dashboard import ReadModels
from .files import directory_state, file_problem
from .inference_reads import NotRead, open_store
from .models import Measure, PageQuery, ScopeOnlyQuery
from .scope import global_scope
from .tracking_models import TrackingQuery
from .vocab import CASE_RECORD_NAMES, case_word
from .wf_common import epoch_time, json_object, literal_words, word_or_none

SOURCE_BOUND = 2000  # the newest runs of one ledger or job source that are listed
QUICK_BOUND = quick.SCAN_LIMIT  # the newest quick runs (by id, its date first) whose manifest is read
EVENT_SCAN = 100_000  # pipeline events read, the newest first; with more, the runs cannot be counted
MAX_DETAIL_BYTES = 64 * 1024  # a longer stored detail is not read (the run is unreadable)
MAX_FIELD_BYTES = 300
RECENT_DAYS = 7

ORIGINS: tuple[str, ...] = literal_words(ActivityOrigin)
KINDS: tuple[str, ...] = literal_words(ActivityKind)
_STATES = frozenset(literal_words(ActivityState))
KINDS_OF: Mapping[str, tuple[str, ...]] = {
    o: ("tuning", "experiment_loop") if o == "experiment_loops" else (o,) for o in ORIGINS
}
LOOP_STATES = ("observing", "proposing", "checking", "running", "comparing", "waiting_human", "stopped")
LOOP_FINAL = ("frozen", "kept", "halted")
INTAKE_STATES = ("admitted", "running", "completed", "refused")
_CASES = frozenset(CASES)

NOTE_RECORDS = "activity time series: run records (read only)"
NOTE_NOT_READ = "refused or unreadable: not read"
NOTE_UNREAD_COUNT = "the source of these runs cannot be read"
NOTE_CUT = "not established: only the newest runs were read"
NOTE_UNCOUNTED = "not established: not every event was read, so the runs cannot be counted"
NOTE_SEARCH = "not established: whether a loop searches parameters cannot be read"
NOTE_RECENT_BROKEN = "not established: a record cannot be read, so it may be a recent run"
NOTE_RECENT = "quick runs created in the last 7 days"

PIPELINE_ALLOWED: dict[str, tuple[str, ...]] = {
    "events": ("seq", "ts", "entity", "entity_id", "kind", "detail_json"),
    "jobs": ("operation", "case_id", "state"),
}
LOOP_ALLOWED: dict[str, tuple[str, ...]] = {
    "events": ("seq", "ts", "entity", "entity_id", "kind", "to_state", "detail_json")
}
BATCH_ALLOWED: dict[str, tuple[str, ...]] = {"batch_jobs": ("job_key", "case_id", "state", "created_at")}
ASYNC_ALLOWED: dict[str, tuple[str, ...]] = {
    "inference_jobs": ("job_id", "case_id", "state", "created_epoch")
}
CASE_ALLOWED: dict[str, tuple[str, ...]] = {
    "jobs": ("job_id", "operation", "idempotency_key", "state", "failure_class", "created_at")
}
INTAKE_ALLOWED: dict[str, tuple[str, ...]] = {
    "evaluation_intake": ("intake_id", "case_id", "state", "report", "admitted_at")
}


@dataclass(frozen=True)
class Run:
    kind: str
    state: str
    ref: str
    link: str | None = None
    time: datetime | None = None
    case: str | None = None
    broken: bool = False
    search_established: bool = True


@dataclass(frozen=True)
class Read:
    """What one source gave. `recorded` is the exact number of runs it records; None: it was not read, or (a
    `present` source) its runs cannot be counted."""

    origin: str
    store: str  # present | missing | refused | unreadable
    bound: int
    problem: str | None = None
    runs: tuple[Run, ...] = ()
    recorded: int | None = None

    @property
    def cut(self) -> int | None:
        return None if self.recorded is None else max(self.recorded - len(self.runs), 0)


def _time(value: object) -> datetime | None:
    """A recorded text time as an aware datetime, else None (never a guess)."""
    return quick.when(value)


def _ref(value: object, ok: bool) -> str:
    return value if ok and isinstance(value, str) else marker(value)


def _bounded(column: str, limit: int = MAX_FIELD_BYTES) -> str:
    """A column read only up to `limit` bytes; a longer one reads as a blob (refused)."""
    return f"CASE WHEN length(CAST({column} AS BLOB)) > {limit} THEN X'00' ELSE {column} END"


# ----------------------------------------------------------------------------- quick runs


def _odd_entries(root: Path) -> set[str]:
    """Names shaped like a run id that are not plain directories (a link, a file): refused, never skipped."""
    try:
        with os.scandir(root) as entries:
            return {
                e.name
                for e in entries
                if quick.RUN_RX.fullmatch(e.name) and not e.is_dir(follow_symlinks=False)
            }
    except FileNotFoundError:
        return set()


def _quick_run(paths: FactoryPaths, run_id: str, odd: bool) -> Run:
    broken = Run("quick", "unreadable", run_id, None if odd else "quick", broken=True)
    if odd:
        return broken
    try:
        st = (quick.quick_dir(paths, run_id) / "manifest.json").lstat()
        if file_problem(st) is not None:
            return broken
        manifest = quick.read_manifest(paths, run_id)
    except Exception:  # noqa: BLE001 - one run that cannot be read is a refused row
        return broken
    if manifest is None or manifest.state not in _STATES:
        return broken
    return Run("quick", manifest.state, run_id, "quick", manifest.created_at)


def read_quick(paths: FactoryPaths) -> Read:
    roots = (paths.factory / "quick", paths.reports / "quick")
    try:
        states = [directory_state(paths.root, root) for root in roots]
        for wanted in ("refused", "unreadable"):
            for state, problem in states:
                if state == wanted:
                    return Read("quick", wanted, QUICK_BOUND, problem)
        if all(state == "missing" for state, _ in states):
            return Read("quick", "missing", QUICK_BOUND, recorded=0)
        found = quick.run_ids(paths)
        odd = _odd_entries(roots[0]) | _odd_entries(roots[1])
        if found is None:
            return Read("quick", "unreadable", QUICK_BOUND, "unreadable")
        ids = sorted(found | odd, reverse=True)
        runs = tuple(_quick_run(paths, rid, rid in odd) for rid in ids[:QUICK_BOUND])
    except Exception:  # noqa: BLE001 - the source cannot be read: said so, never a failed list
        return Read("quick", "unreadable", QUICK_BOUND, "unreadable")
    return Read("quick", "present", QUICK_BOUND, runs=runs, recorded=len(ids))


# ----------------------------------------------------------------------------- the stores


Reader = Callable[[sqlite3.Connection], tuple[list[Run], int | None]]


def _store(
    paths: FactoryPaths,
    origin: str,
    db: Path,
    allowed: Mapping[str, Sequence[str]],
    read: Reader,
    *,
    needs: str,
) -> Read:
    """One source of an SQLite store. `needs` is the table the runs are in: a database without it cannot be
    read (`unreadable`), which is not a store that records nothing."""
    try:
        with open_store(paths.root, db, allowed) as store:
            if needs not in store.tables:
                raise NotRead("unreadable", "missing_table")
            store.conn.row_factory = sqlite3.Row
            runs, recorded = read(store.conn)
    except NotRead as exc:
        if exc.state == "missing":
            return Read(origin, "missing", SOURCE_BOUND, recorded=0)
        state = "refused" if exc.state == "refused" else "unreadable"
        return Read(origin, state, SOURCE_BOUND, exc.problem or "unreadable")
    except Exception:  # noqa: BLE001 - the source cannot be read: said so, never a failed list
        return Read(origin, "unreadable", SOURCE_BOUND, "unreadable")
    return Read(origin, "present", SOURCE_BOUND, runs=tuple(runs), recorded=recorded)


def _count(conn: sqlite3.Connection, sql: str, args: Sequence[object] = ()) -> int:
    return int(conn.execute(sql, tuple(args)).fetchone()[0])


# -- pipeline runs


def _active_cases(conn: sqlite3.Connection) -> frozenset[str] | None:
    """The cases with a stage job planned, reserved or running now; None when the jobs cannot be read."""
    try:
        rows = conn.execute(
            "SELECT DISTINCT case_id FROM jobs WHERE operation = ?"
            " AND state IN ('planned','reserved','running')",
            (pipelines.STAGE_OPERATION,),
        ).fetchall()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc):
            return None
        raise
    except sqlite3.Error:
        return None
    return frozenset(c for r in rows if (c := case_word(r[0])) is not None)


@dataclass
class _Events:
    """What the events of one run of a workflow record. They are read newest first."""

    last: int  # the newest event of the run
    started: object = None
    finished: dict[str, object] | None = None
    case: object = None
    broken: bool = False  # an event of the run has a kind that cannot be read


def _pipeline_run(
    wid: object, seen: _Events, *, lost: bool, newest: Mapping[str, int], active: frozenset[str] | None
) -> Run:
    """One run of a workflow, with the state rules of the Pipelines screen (`pipelines._workflow_item`).
    `lost`: an event of the workflow belongs to no run that can be told, so an end may be missing."""
    shaped = isinstance(wid, str) and pipelines.WORKFLOW_RX.fullmatch(wid) is not None
    case = pipelines._case_of(str(wid), seen.case)
    case = case if case in _CASES else None
    if seen.broken:
        state = "unreadable"
    elif seen.finished is not None:  # a recorded end whose state cannot be read is not "unfinished"
        state = word_or_none(seen.finished.get("state"), pipelines.FINISHED) or "unknown"
    elif lost or active is None:
        state = "unknown"
    elif case is not None and case in active and newest.get(case) == seen.last:
        state = "running"
    else:
        state = "unfinished"
    link = "workflow" if shaped else None
    return Run("pipeline", state, _ref(wid, shaped), link, _time(seen.started), case, seen.broken)


def _read_pipelines(conn: sqlite3.Connection) -> tuple[list[Run], int | None]:
    """One row per run of a workflow (an event names its run, `orchestration.ledger.mirror_outcome`). The
    number of runs is given only when every event was read and belongs to a run that can be told."""
    where = "FROM events WHERE entity = ?"
    events = _count(conn, f"SELECT count(*) {where}", (pipelines.ENTITY,))
    cursor = conn.execute(
        f"SELECT seq, {_bounded('ts')}, {_bounded('entity_id')}, {_bounded('kind')},"
        f" {_bounded('detail_json', MAX_DETAIL_BYTES)} {where} ORDER BY seq DESC LIMIT ?",
        (pipelines.ENTITY, EVENT_SCAN),
    )
    runs: dict[tuple[object, str], _Events] = {}  # newest first
    lost: dict[object, int] = {}  # workflow -> its newest event that belongs to no run that can be told
    newest: dict[str, int] = {}  # case -> the newest workflow event of the case
    for seq, ts, wid, kind, raw in cursor:
        for name in CASE_RECORD_NAMES:  # (a workflow of the old name counts for the same case)
            if isinstance(wid, str) and wid.startswith(f"pipeline-{name}-"):
                newest.setdefault(str(case_word(name)), int(seq))
        detail = json_object(raw) if isinstance(raw, str) else None
        if detail is None:
            lost.setdefault(wid, int(seq))
            continue
        seen = runs.setdefault((wid, str(detail.get("run_id", ""))), _Events(int(seq)))
        if seen.case is None:
            seen.case = detail.get("case")
        if not isinstance(kind, str):
            seen.broken = True
        elif kind == "workflow_started":
            seen.started = ts
        elif kind == "workflow_finished" and seen.finished is None:
            seen.finished = detail
    active = _active_cases(conn)
    found = [(seen.last, wid, seen) for (wid, _), seen in runs.items()]
    unplaced = [(seq, wid, None) for wid, seq in lost.items()]
    listed = sorted([*found, *unplaced], key=lambda f: f[0], reverse=True)[:SOURCE_BOUND]
    out = []
    for _, wid, events_of in listed:
        if events_of is None:  # the events that cannot be read, as one refused row of their workflow
            shaped = isinstance(wid, str) and pipelines.WORKFLOW_RX.fullmatch(wid) is not None
            link = "workflow" if shaped else None
            named = pipelines._case_of(str(wid), None) if shaped else None
            named = named if named in _CASES else None
            out.append(Run("pipeline", "unreadable", _ref(wid, shaped), link, None, named, True))
        else:
            out.append(_pipeline_run(wid, events_of, lost=wid in lost, newest=newest, active=active))
    counted = not lost and events <= EVENT_SCAN
    return out, len(runs) if counted else None


# -- experiment loops (tuning and others)


def _loop_run(conn: sqlite3.Connection, lid: object, ts: object, raw: object) -> Run:
    shaped = isinstance(lid, str) and len(lid) <= 96 and search.EXP_LOOP_RX.fullmatch(lid) is not None
    ref = _ref(lid, shaped)
    link = "loop" if shaped else None
    try:
        detail = json_object(raw) if isinstance(raw, str) else None
        searched = None if detail is None else search._searched(detail)
    except Exception:  # noqa: BLE001 - a first event that cannot be read says nothing
        detail, searched = None, None
    kind = "tuning" if searched is True else "experiment_loop"
    case = None if detail is None else case_word(detail.get("case"))
    time = _time(ts)
    unsure = searched is None
    broken = Run(kind, "unreadable", ref, link, time, case, True, not unsure)
    if detail is None:
        return broken
    try:
        unread = _count(
            conn,
            "SELECT count(*) FROM events WHERE entity = ? AND entity_id = ? AND typeof(kind) != 'text'",
            (search.EXPERIMENT, lid),
        )
        last = conn.execute(
            f"SELECT {_bounded('to_state')} FROM events WHERE entity = ? AND entity_id = ?"  # noqa: S608
            " AND kind = 'transition' ORDER BY seq DESC LIMIT 1",
            (search.EXPERIMENT, lid),
        ).fetchone()
    except sqlite3.OperationalError:
        raise  # the store itself, not this loop
    except Exception:  # noqa: BLE001 - one loop that cannot be read is a refused row
        return broken
    # `observing` is the state of a loop with no transition (`loops.experiment.store.ExpView`)
    state = "observing" if last is None else last[0]
    if unread:  # an event of unknown kind may be a later transition
        return Run(kind, "unknown", ref, link, time, case, True, not unsure)
    if state not in (*LOOP_STATES, *LOOP_FINAL):
        return broken
    return Run(kind, str(state), ref, link, time, case, False, not unsure)


def _read_loops(conn: sqlite3.Connection) -> tuple[list[Run], int]:
    # a loop is an id with an event other than a refused start (recorded under a request's name before a loop
    # exists: `loop_detail.NOT_A_LOOP_KINDS`)
    named = "FROM events WHERE entity = ? AND kind != 'start_refused'"
    total = _count(conn, f"SELECT count(DISTINCT entity_id) {named}", (search.EXPERIMENT,))
    created = "FROM events WHERE entity = ? AND kind = 'created'"
    heads = conn.execute(
        f"SELECT {_bounded('entity_id')}, {_bounded('ts')},"
        f" {_bounded('detail_json', MAX_DETAIL_BYTES)} {created} ORDER BY seq DESC LIMIT ?",
        (search.EXPERIMENT, SOURCE_BOUND),
    ).fetchall()
    first: dict[object, tuple[object, object]] = {}
    for lid, ts, raw in heads:
        first.setdefault(lid, (ts, raw))
    runs = [_loop_run(conn, lid, ts, raw) for lid, (ts, raw) in first.items()]
    # a loop with events and no first event that can be read: listed as a refused row, never left out
    headless = conn.execute(
        f"SELECT DISTINCT {_bounded('entity_id')} {named}"
        f" AND entity_id NOT IN (SELECT entity_id {created}) LIMIT ?",
        (search.EXPERIMENT, search.EXPERIMENT, max(SOURCE_BOUND - len(runs), 0)),
    ).fetchall()
    runs += [_loop_run(conn, row[0], None, None) for row in headless]
    return runs, total


# -- batch jobs, asynchronous jobs, case-run steps, intake rows


def _job_run(
    kind: str, ref: str, link: str | None, state: str | None, time: datetime | None, case: object
) -> Run:
    known = case_word(case)
    if state is None:
        return Run(kind, "unreadable", ref, link, time, known, True)
    return Run(kind, state, ref, link, time, known)


def _read_batch(conn: sqlite3.Connection) -> tuple[list[Run], int]:
    total = _count(conn, "SELECT count(*) FROM batch_jobs")
    rows = conn.execute(
        f"SELECT {_bounded('job_key')}, {_bounded('case_id')}, {_bounded('state')},"  # noqa: S608
        f" {_bounded('created_at')} FROM batch_jobs ORDER BY created_at DESC, job_key LIMIT ?",
        (SOURCE_BOUND,),
    ).fetchall()
    runs = []
    for key, case, state, created in rows:
        ref = asyncjobs._batch_ref(str(key))
        link = "job" if asyncjobs.BATCH_REF_RX.fullmatch(ref) else None
        word = word_or_none(state, asyncjobs._BATCH_STATUSES)
        runs.append(_job_run("batch", ref, link, word, _time(created), case))
    return runs, total


def _read_async(conn: sqlite3.Connection) -> tuple[list[Run], int]:
    total = _count(conn, "SELECT count(*) FROM inference_jobs")
    rows = conn.execute(
        f"SELECT {_bounded('job_id')}, {_bounded('case_id')}, {_bounded('state')},"  # noqa: S608
        f" {_bounded('created_epoch')} FROM inference_jobs ORDER BY created_epoch DESC, job_id LIMIT ?",
        (SOURCE_BOUND,),
    ).fetchall()
    runs = []
    for job, case, state, created in rows:
        shaped = isinstance(job, str) and asyncjobs.ASYNC_JOB_RX.fullmatch(job) is not None
        word = word_or_none(state, asyncjobs._STATUSES)
        link = "job" if shaped else None
        runs.append(_job_run("async_job", _ref(job, shaped), link, word, epoch_time(created), case))
    return runs, total


def _read_case_runs(conn: sqlite3.Connection) -> tuple[list[Run], int]:
    operation = (data_reports.OPERATION,)
    total = _count(conn, "SELECT count(*) FROM jobs WHERE operation = ?", operation)
    rows = conn.execute(
        f"SELECT {_bounded('job_id')}, {_bounded('idempotency_key')}, {_bounded('state')},"  # noqa: S608
        f" {_bounded('failure_class')}, {_bounded('created_at')} FROM jobs WHERE operation = ?"
        " ORDER BY created_at DESC, job_id LIMIT ?",
        (*operation, SOURCE_BOUND),
    ).fetchall()
    runs = []
    for job, key, state, failure, created in rows:
        shaped = isinstance(job, str) and pipelines.JOB_RX.fullmatch(job) is not None
        named = data_reports._KEY_RX.fullmatch(key) if isinstance(key, str) else None
        word = word_or_none(state, data_reports.JOB_STATES)
        if word == "cancelled":  # a step that stopped to wait for a person is cancelled with that class
            if failure == "waiting_human":
                word = "waiting_human"
            elif isinstance(failure, bytes):
                word = "unknown"
        link = "job" if shaped else None
        case = None if named is None else named.group(2)
        runs.append(_job_run("case_run", _ref(job, shaped), link, word, _time(created), case))
    return runs, total


def _read_intakes(conn: sqlite3.Connection) -> tuple[list[Run], int]:
    total = _count(conn, "SELECT count(*) FROM evaluation_intake")
    rows = conn.execute(
        f"SELECT {_bounded('intake_id')}, {_bounded('case_id')}, {_bounded('state')},"  # noqa: S608
        f" {_bounded('report')}, {_bounded('admitted_at')} FROM evaluation_intake"
        " ORDER BY admitted_at DESC, intake_id LIMIT ?",
        (SOURCE_BOUND,),
    ).fetchall()
    runs = []
    for intake, case, state, report, admitted in rows:
        # the report's screen when the row names one; else the intake id, which has no screen
        has_report = isinstance(report, str) and quick.DIGEST_RX.fullmatch(report) is not None
        ident = isinstance(intake, str) and evaluations._INTAKE_ID.fullmatch(intake) is not None
        ref = str(report) if has_report else _ref(intake, ident)
        word = word_or_none(state, INTAKE_STATES)
        link = "evaluation" if has_report else None
        if report is not None and not has_report:  # a report is recorded and cannot be read: never "none"
            word = None
        runs.append(_job_run("acceptance", ref, link, word, _time(admitted), case))
    return runs, total


def read_source(paths: FactoryPaths, origin: str) -> Read:
    """One source by its name (nothing is cached: a failed read is read again)."""
    if origin == "quick":
        return read_quick(paths)
    ledger = paths.control_db
    if origin == "pipeline":
        return _store(paths, origin, ledger, PIPELINE_ALLOWED, _read_pipelines, needs="events")
    if origin == "experiment_loops":
        return _store(paths, origin, ledger, LOOP_ALLOWED, _read_loops, needs="events")
    if origin == "batch":
        return _store(paths, origin, ledger, BATCH_ALLOWED, _read_batch, needs="batch_jobs")
    if origin == "async_job":
        db = paths.factory.joinpath(*inference_reads.JOBS_DB)
        return _store(paths, origin, db, ASYNC_ALLOWED, _read_async, needs="inference_jobs")
    if origin == "case_run":
        return _store(paths, origin, ledger, CASE_ALLOWED, _read_case_runs, needs="jobs")
    if origin != "acceptance":
        raise ValueError("unknown source")
    return _store(paths, origin, ledger, INTAKE_ALLOWED, _read_intakes, needs="evaluation_intake")


# ----------------------------------------------------------------------------- the answers


_TABLES = {
    "pipeline": "events",
    "experiment_loops": "events",
    "batch": "batch_jobs",
    "case_run": "jobs",
    "acceptance": "evaluation_intake",
}


def _source_id(read: Read, src: Sources) -> str:
    present = read.store == "present"
    note = NOTE_NOT_READ if read.store in ("refused", "unreadable") else NOTE_RECORDS
    if read.origin == "quick":
        sid = src.book.file(".factory/quick", None, present=present, kind="directory", note=note)
    elif read.origin == "async_job":
        path = ".factory/" + "/".join(inference_reads.JOBS_DB)
        sid = src.book.file(path, None, present=present, kind="document", note=note)
    elif present:
        sid = src.book.rows(_TABLES[read.origin], note=note)
    else:
        sid = src.book.table(_TABLES[read.origin], present=False, note=note)
    src.use([sid])
    return sid


def _measure(metric: str, value: int | None, note: str, sid: str, src: Sources) -> Measure:
    if value is None:
        return missing_value(metric, "unavailable", "count", [sid], src, note=note)
    return measured_value(metric, value, "count", [sid], src)


def _why_uncounted(read: Read) -> str:
    return NOTE_UNCOUNTED if read.store == "present" else NOTE_UNREAD_COUNT


def _store_item(read: Read, sid: str, src: Sources) -> ActivityStoreItem:
    known = read.store in ("present", "missing")  # the source was read (a missing store records nothing)
    return ActivityStoreItem(
        origin=read.origin,  # ty: ignore[invalid-argument-type]
        store=read.store,  # ty: ignore[invalid-argument-type]
        problem=read.problem,  # ty: ignore[invalid-argument-type]
        bound=read.bound,
        run_count=_measure("recorded_run_count", read.recorded, _why_uncounted(read), sid, src),
        listed_count=len(read.runs) if known else None,
        cut_count=read.cut,
        unreadable_count=sum(r.broken for r in read.runs) if known else None,
    )


def _kind_count(read: Read, kind: str, sid: str, src: Sources) -> ActivityKindCount:
    value: int | None = None
    note = _why_uncounted(read)
    if read.recorded is not None:
        if read.origin != "experiment_loops":
            value = read.recorded
        elif read.cut:  # which of the loops that are not listed search parameters is not read
            note = NOTE_CUT
        elif any(not r.search_established for r in read.runs):
            note = NOTE_SEARCH
        else:
            value = sum(r.kind == kind for r in read.runs)
    return ActivityKindCount(kind=kind, run_count=_measure("recorded_run_count", value, note, sid, src))  # ty: ignore[invalid-argument-type]


def ordered(runs: Sequence[Run]) -> list[Run]:
    """Newest first; equal times by kind and id, so the order does not change between reads. Runs without a
    usable time come last."""
    ties = sorted(runs, key=lambda r: (KINDS.index(r.kind), r.ref))
    timed = [r for r in ties if r.time is not None]
    timed.sort(key=lambda r: r.time, reverse=True)  # type: ignore[arg-type, return-value]  # ty: ignore[no-matching-overload] # (a stable sort)
    return [*timed, *(r for r in ties if r.time is None)]


def activity(rm: ReadModels, q: PageQuery) -> ActivityResponse:
    src = Sources()
    reads = [read_source(rm.paths, origin) for origin in ORIGINS]
    sids = {read.origin: _source_id(read, src) for read in reads}
    series = ordered([run for read in reads for run in read.runs])
    page = series[q.offset : q.offset + q.limit]
    origin_of = {kind: origin for origin, kinds in KINDS_OF.items() for kind in kinds}
    items = [
        ActivityItem(
            kind=r.kind,  # ty: ignore[invalid-argument-type]
            run_state=r.state,  # ty: ignore[invalid-argument-type]
            integrity="unreadable" if r.broken else "ok",
            time=r.time,
            time_state="usable" if r.time is not None else "not_usable",
            case=r.case,  # ty: ignore[invalid-argument-type]
            ref=r.ref,
            link=r.link,  # ty: ignore[invalid-argument-type]
            search_established=r.search_established,
            source_ids=[sids[origin_of[r.kind]]],
        )
        for r in page
    ]
    unread = any(read.store not in ("present", "missing") for read in reads)
    uncounted = any(read.recorded is None for read in reads)
    complete = not uncounted and not any(read.cut for read in reads)
    total_value = sum(read.recorded or 0 for read in reads) if complete else None
    all_sids = list(dict.fromkeys(sids.values()))
    note = NOTE_UNREAD_COUNT if unread else NOTE_UNCOUNTED if uncounted else NOTE_CUT
    total = (
        missing_value("total", "unavailable", "count", all_sids, src, note=note)
        if total_value is None
        else measured_value("total", total_value, "count", all_sids, src, n=total_value)
    )
    by_origin = {read.origin: read for read in reads}
    return ActivityResponse(
        generated_at=utcnow(),
        sources=src.items(),
        scope=global_scope(q),
        total=total,
        offset=q.offset,
        limit=q.limit,
        items=items if any(read.store in ("present", "missing") for read in reads) else None,
        listed_count=len(series),
        untimed_count=sum(r.time is None for r in series),
        complete=complete,
        stores=[_store_item(read, sids[read.origin], src) for read in reads],
        kinds=[_kind_count(by_origin[origin_of[kind]], kind, sids[origin_of[kind]], src) for kind in KINDS],
    )


def recent(rm: ReadModels, q: ScopeOnlyQuery) -> ActivityRecentResponse:
    """The two counts of the Overview. A count is measured only when every record it rests on was read."""
    src = Sources()
    read = read_source(rm.paths, "quick")
    sid = _source_id(read, src)
    now = utcnow()
    since = now - timedelta(days=RECENT_DAYS)
    value: int | None = None
    note = NOTE_UNREAD_COUNT
    if read.recorded is not None:
        if read.cut:
            note = NOTE_CUT
        elif any(r.broken or r.time is None for r in read.runs):
            note = NOTE_RECENT_BROKEN
        else:
            # a time after now is not a run of the last days
            value = sum(since <= r.time <= now for r in read.runs if r.time is not None)
            note = NOTE_RECENT
    quick_measure = (
        missing_value("recent_quick_run_count", "unavailable", "count", [sid], src, note=note)
        if value is None
        else measured_value("recent_quick_run_count", value, "count", [sid], src, note=note)
    )
    # the Tracking screen's own count of experiments (also its words when the store is not there)
    try:
        listed = tracking.experiments(rm, TrackingQuery(limit=1))
        store, total = listed.store, listed.total
        ids = list(total.source_ids)
        extra = [s for s in listed.sources if s.id in ids]
        experiments = total.model_copy(update={"metric": "mlflow_experiment_count", "n": None})
    except Exception:  # noqa: BLE001 - the count is then not measured, never 0
        store = "unreadable"
        tsid = src.book.file(
            ".factory/mlflow/mlflow.db", None, present=False, kind="document", note=NOTE_NOT_READ
        )
        src.use([tsid])
        experiments = missing_value(
            "mlflow_experiment_count", "unavailable", "count", [tsid], src, note=NOTE_UNREAD_COUNT
        )
        extra = []
    return ActivityRecentResponse(
        generated_at=utcnow(),
        sources=[*src.items(), *extra],
        scope=global_scope(q),
        quick_store=read.store,  # ty: ignore[invalid-argument-type]
        recent_quick=quick_measure,
        tracking_store=store,
        tracking_experiments=experiments,
    )


__all__ = ["ORIGINS", "SOURCE_BOUND", "activity", "ordered", "read_source", "recent"]
