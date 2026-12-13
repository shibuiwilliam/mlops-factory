"""What is running now, from the records (Y39, ADR-0085, design 17 section 8.7). Read only: nothing here
writes, creates or changes a file, and nothing asks Temporal.

A light read for a pane that is polled from every screen, so it does not read what `/api/activity` reads. Per
source it asks for the rows that are running (at most `RUNNING_ROWS`, one more to know that there are more),
and for the newest few that failed and that completed, newest by their end time:

* `quick`: the manifest of the newest `QUICK_ROWS` runs (`readmodels.quick`);
* `pipeline`: the newest `PIPELINE_EVENTS` events of the workflows in the ledger, with the state rules of the
  Activity time series (`activity._pipeline_run`): running only while a stage job of its case is live and it
  is the newest workflow of the case;
* `loop`: the newest `LOOP_EVENTS` created and transition events of the experiment loops;
* `batch`, `async_job`, `job` (ledger jobs; the stage jobs of the pipelines are the `pipeline` source's),
  `acceptance` (the intake rows) and `release_operation` (a deploy, rollback or reconcile that has not ended).

The end time of a row without an end column (a batch job, an intake row) is its last update, which for a
final state is when it reached it. Only the columns of `LEDGER_ALLOWED` are read, through the opener of the
Inference supplement (no link, no second name, no file created or changed); a reason, an error, an argument,
a payload or an event detail is never selected, so none can leave this module. A source that cannot be read is
said to be so (never "nothing running"), one that is not there records nothing.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.paths import FactoryPaths

from . import activity, asyncjobs, details, evaluations, inference_reads, pipelines, quick, search
from .activity_models import (
    ActivityNowItem,
    ActivityNowResponse,
    ActivityNowStore,
)
from .build import Sources, marker, measured_value, missing_value, utcnow
from .dashboard import ReadModels
from .files import directory_state, file_problem
from .inference_reads import NotRead, open_store
from .models import ScopeOnlyQuery
from .scope import global_scope
from .vocab import case_names, case_word
from .wf_common import epoch_time, json_object, word_or_none

RUNNING_ROWS = 20  # running rows of one source read (one more tells that there are more)
RUNNING_SHOWN = 20  # running items in the answer
TERMINAL_ROWS = 3  # newest rows read of one final phase
QUICK_ROWS = 10  # the newest quick runs (by the time of their manifest) that give a latest result
QUICK_SCAN = 50  # manifests read at most: the newest runs and every run touched in the last day
QUICK_LIST = 2000  # run directories listed at most (more: the listing is cut)
PIPELINE_FINISHED = 100  # the newest `workflow_finished` events read for the latest result of a workflow
MAX_DETAIL_BYTES = 64 * 1024

ORIGINS: tuple[str, ...] = (
    "release_operation",
    "pipeline",
    "job",
    "batch",
    "async_job",
    "quick",
    "loop",
    "acceptance",
)
_CASES = frozenset(CASES)
_LEDGER_ORIGINS = tuple(o for o in ORIGINS if o not in ("quick", "async_job"))

# the columns of the ledger this read can use (an SQLite authorizer denies every other)
LEDGER_ALLOWED: dict[str, tuple[str, ...]] = {
    "events": ("seq", "ts", "entity", "entity_id", "kind", "to_state", "detail_json"),
    "jobs": ("job_id", "operation", "case_id", "state", "created_at", "ended_at"),
    "batch_jobs": ("job_key", "case_id", "state", "created_at", "updated_at", "lease_expires_at"),
    "evaluation_intake": ("intake_id", "case_id", "state", "report", "admitted_at", "updated_at"),
    "release_operations": (
        "op_id",
        "case_id",
        "state",
        "to_release",
        "started_epoch",
        "ended_epoch",
        "lease_expires_epoch",
    ),
}
ASYNC_ALLOWED: dict[str, tuple[str, ...]] = {
    "inference_jobs": ("job_id", "case_id", "state", "created_epoch", "finished_epoch", "deadline_epoch")
}
_TABLES = {
    "release_operation": "release_operations",
    "pipeline": "events",
    "job": "jobs",
    "batch": "batch_jobs",
    "async_job": "inference_jobs",
    "loop": "events",
    "acceptance": "evaluation_intake",
}

LOOP_RUNNING = ("observing", "proposing", "checking", "running", "comparing")
LOOP_FAILED = ("halted",)
LOOP_COMPLETED = ("frozen", "kept")


@dataclass(frozen=True)
class Cand:
    """One row of a source, normalised. `ref` is an id of its kind, or a marker when the id cannot be read."""

    kind: str
    phase: str
    state: str
    ref: str
    resource: str | None
    started: datetime | None = None
    ended: datetime | None = None
    case: str | None = None
    stale: bool = False  # recorded as running, but its own lease or deadline says nobody runs it


@dataclass(frozen=True)
class NowRead:
    origin: str
    store: str  # present | missing | refused | unreadable
    problem: str | None = None
    cands: tuple[Cand, ...] = ()
    cut: bool = False
    unreadable: int = 0
    final_cut: bool = False  # the newest final results may lie beyond what was read

    @property
    def readable(self) -> bool:
        return self.store in ("present", "missing")


@dataclass
class _Rows:
    cands: list[Cand] = field(default_factory=list)
    cut: bool = False
    unreadable: int = 0
    final_cut: bool = False


def _text_time(value: object) -> datetime | None:
    return quick.when(value)


def _case(value: object) -> str | None:
    return case_word(value)


# ----------------------------------------------------------------------------- the SQL sources


@dataclass(frozen=True)
class Spec:
    """A table read for one source: running rows by `running` (a SQL term), and the newest rows of each final
    phase by `failed` and `completed` (state words), ordered by `end`."""

    origin: str
    table: str
    ident: str
    state: str
    start: str
    end: str
    running: str
    failed: tuple[str, ...]
    completed: tuple[str, ...]
    case: str | None = "case_id"
    epoch: bool = False
    where: str = ""  # a term every query has
    extra: str | None = None  # one more column the identity needs
    lease: str | None = None  # the column that says whether a running row is still held (`LEASES`)


def _ident(origin: str, row: sqlite3.Row) -> tuple[str, str | None]:
    """(the id of the item, the kind of its detail screen or None)."""
    raw = row["r_id"]
    if origin == "release_operation":
        ok = isinstance(raw, str) and details.RELEASE_ID_RX.fullmatch(raw) is not None
        return (raw, "release") if ok else (marker(raw), None)
    if origin == "batch":
        ref = asyncjobs._batch_ref(raw) if isinstance(raw, str) else marker(raw)
        return ref, "job" if asyncjobs.BATCH_REF_RX.fullmatch(ref) else None
    if origin == "async_job":
        ok = isinstance(raw, str) and asyncjobs.ASYNC_JOB_RX.fullmatch(raw) is not None
        return (raw, "job") if ok else (marker(raw), None)
    if origin == "job":
        ok = isinstance(raw, str) and pipelines.JOB_RX.fullmatch(raw) is not None
        return (raw, "job") if ok else (marker(raw), None)
    report = row["r_extra"]  # acceptance: the report's screen when the row names one
    if isinstance(report, str) and quick.DIGEST_RX.fullmatch(report):
        return report, "evaluation"
    ok = isinstance(raw, str) and evaluations._INTAKE_ID.fullmatch(raw) is not None
    return (raw if ok else marker(raw)), None


def _time_of(value: object, spec: Spec) -> datetime | None:
    return epoch_time(value) if spec.epoch else _text_time(value)


def _is_stale(raw: object, spec: Spec, now_epoch: float) -> bool:
    """Whether a running row's own lease or deadline (an instant) has passed. A row with none recorded is
    taken as recorded. A ledger job's `heartbeat_at` is not used: it is written once, when the job starts, so
    its age says nothing about whether the job lives."""
    if spec.lease is None or raw is None:
        return False
    held_until = epoch_time(raw)
    return held_until is not None and held_until.timestamp() < now_epoch


def _spec_read(conn: sqlite3.Connection, spec: Spec) -> _Rows:
    out = _Rows()
    bound = activity._bounded
    case = f"{bound(spec.case)}" if spec.case else "NULL"
    extra = f"{bound(spec.extra)}" if spec.extra else "NULL"
    lease = f"{bound(spec.lease)}" if spec.lease else "NULL"
    select = (
        f"SELECT {bound(spec.ident)} AS r_id, {bound(spec.state)} AS r_state,"  # noqa: S608
        f" {bound(spec.start)} AS r_start, {bound(spec.end)} AS r_end, {case} AS r_case, {extra} AS r_extra,"
        f" {lease} AS r_lease FROM {spec.table}"
    )
    base = f" AND ({spec.where})" if spec.where else ""
    now_epoch = utcnow().timestamp()

    def collect(rows: list[sqlite3.Row], phase: str) -> None:
        for row in rows:
            ref, resource = _ident(spec.origin, row)
            state = word_or_none(row["r_state"], _STATE_WORDS)
            ended = None if phase == "running" else _time_of(row["r_end"], spec)
            if state is None or (phase != "running" and ended is None):
                out.unreadable += 1  # a row that cannot be placed: counted, never listed as something else
                continue
            if ref.startswith("text-sha256:"):
                out.unreadable += 1  # listed, but its id cannot be read (a marker): it opens nothing
            stale = phase == "running" and _is_stale(row["r_lease"], spec, now_epoch)
            out.cands.append(
                Cand(
                    spec.origin,
                    phase,
                    state,
                    ref,
                    resource,
                    _time_of(row["r_start"], spec),
                    ended,
                    _case(row["r_case"]),
                    stale,
                )
            )

    running = conn.execute(
        f"{select} WHERE ({spec.running}){base} ORDER BY {bound(spec.start)} DESC LIMIT ?",
        (RUNNING_ROWS + 1,),
    ).fetchall()
    out.cut = len(running) > RUNNING_ROWS
    collect(running[:RUNNING_ROWS], "running")
    for phase, words in (("failed", spec.failed), ("completed", spec.completed)):
        if not words:
            continue
        marks = ",".join("?" * len(words))
        rows = conn.execute(
            f"{select} WHERE {spec.state} IN ({marks}){base} ORDER BY {bound(spec.end)} DESC LIMIT ?",
            (*words, TERMINAL_ROWS),
        ).fetchall()
        collect(rows, phase)
    return out


_STATE_WORDS = frozenset(
    {
        "running", "queued", "observing", "proposing", "checking", "comparing", "started", "green_ready",
        "checked", "shadowed", "admitted", "switching", "routed", "recorded", "succeeded", "completed",
        "frozen", "kept", "failed", "tolerance_exceeded", "refused", "halted", "aborted", "rolled_back",
        "lost",
    }
)  # fmt: skip

SPECS: dict[str, Spec] = {
    "release_operation": Spec(
        "release_operation",
        "release_operations",
        "to_release",
        "state",
        "started_epoch",
        "ended_epoch",
        "ended_epoch IS NULL",
        ("aborted", "rolled_back"),
        ("completed",),
        epoch=True,
        lease="lease_expires_epoch",
    ),
    "job": Spec(
        "job",
        "jobs",
        "job_id",
        "state",
        "created_at",
        "ended_at",
        "state = 'running'",
        ("failed", "lost"),
        ("succeeded",),
        where=f"operation != '{pipelines.STAGE_OPERATION}'",
    ),
    "batch": Spec(
        "batch",
        "batch_jobs",
        "job_key",
        "state",
        "created_at",
        "updated_at",
        "state = 'running'",
        ("failed", "tolerance_exceeded"),
        ("completed",),
        lease="lease_expires_at",
    ),
    "acceptance": Spec(
        "acceptance",
        "evaluation_intake",
        "intake_id",
        "state",
        "admitted_at",
        "updated_at",
        "state IN ('admitted','running')",
        (),  # a refused admission is a decision, not a run that failed: it is neither a failure nor a result
        ("completed",),
        extra="report",
    ),
    "async_job": Spec(
        "async_job",
        "inference_jobs",
        "job_id",
        "state",
        "created_epoch",
        "finished_epoch",
        "state IN ('queued','running')",
        ("failed",),
        ("succeeded",),
        epoch=True,
        lease="deadline_epoch",
    ),
}


# ----------------------------------------------------------------------------- the event sources

NEWER = (
    "NOT EXISTS (SELECT 1 FROM events n WHERE n.entity = e.entity AND n.entity_id = e.entity_id"
    " AND n.kind IN ('created','transition') AND n.seq > e.seq)"
)  # the event is the newest state event of its loop


def _read_loops(conn: sqlite3.Connection) -> _Rows:
    """A loop's state is its newest `created` or `transition` event. Each phase is asked for directly (the
    loops whose newest event is in its states), so no cap on the number of events can hide a running loop."""
    bound = activity._bounded
    out = _Rows()
    select = (
        f"SELECT {bound('e.entity_id')} AS r_id, {bound('e.ts')} AS r_ts, {bound('e.kind')} AS r_kind,"  # noqa: S608
        f" {bound('e.to_state')} AS r_state, (SELECT {bound('c.ts')} FROM events c WHERE c.entity = e.entity"
        " AND c.entity_id = e.entity_id AND c.kind = 'created' ORDER BY c.seq LIMIT 1) AS r_start"
        " FROM events e WHERE e.entity = ? AND "
    )
    running_states = ",".join(f"'{w}'" for w in LOOP_RUNNING)
    queries = (
        (
            "running",
            f"(e.kind = 'created' OR (e.kind = 'transition' AND e.to_state IN ({running_states})))",
            RUNNING_ROWS + 1,
        ),
        (
            "failed",
            f"e.kind = 'transition' AND e.to_state IN ({','.join(repr(w) for w in LOOP_FAILED)})",
            TERMINAL_ROWS,
        ),
        (
            "completed",
            f"e.kind = 'transition' AND e.to_state IN ({','.join(repr(w) for w in LOOP_COMPLETED)})",
            TERMINAL_ROWS,
        ),
    )
    for phase, term, limit in queries:
        rows = conn.execute(
            f"{select}{term} AND {NEWER} ORDER BY e.seq DESC LIMIT ?",
            (search.EXPERIMENT, limit),
        ).fetchall()
        if phase == "running" and len(rows) > RUNNING_ROWS:
            out.cut = True
            rows = rows[:RUNNING_ROWS]
        for lid, ts, kind, to_state, start in rows:
            state = "observing" if kind == "created" else to_state
            ended = None if phase == "running" else _text_time(ts)
            if (
                not isinstance(lid, str)
                or search.EXP_LOOP_RX.fullmatch(lid) is None
                or state not in _STATE_WORDS
            ):
                out.unreadable += 1
                continue
            if phase != "running" and ended is None:
                out.unreadable += 1
                continue
            out.cands.append(Cand("loop", phase, state, lid, "loop", _text_time(start), ended))
    return out


def _orphans(conn: sqlite3.Connection, case: str, out: _Rows) -> list[Cand]:
    """A live stage job of a case whose newest workflow is not running (it has no workflow event, or that one
    has finished): the job is listed as a job of its own, never lost. When none of them is in state `running`
    (they are only planned or reserved), whether anything runs is not established: the source is cut."""
    bound = activity._bounded
    names = case_names(case)  # (a job written before the rename holds the old name of the case)
    rows = conn.execute(
        f"SELECT {bound('job_id')}, {bound('created_at')} FROM jobs WHERE operation = ?"  # noqa: S608
        f" AND case_id IN ({','.join('?' for _ in names)})"
        f" AND state = 'running' ORDER BY {bound('created_at')} DESC LIMIT ?",
        (pipelines.STAGE_OPERATION, *names, RUNNING_ROWS + 1),
    ).fetchall()
    if not rows or len(rows) > RUNNING_ROWS:
        out.cut = True
    found: list[Cand] = []
    for job, created in rows[:RUNNING_ROWS]:
        shaped = isinstance(job, str) and pipelines.JOB_RX.fullmatch(job) is not None
        if not shaped:
            out.unreadable += 1
        ref = job if shaped else marker(job)
        found.append(
            Cand("job", "running", "running", ref, "job" if shaped else None, _text_time(created), None, case)
        )
    return found


def _read_pipelines(conn: sqlite3.Connection) -> _Rows:
    """Running: of each case that has a live stage job, the run holding the case's newest workflow event, when
    it has no `workflow_finished` (the state rule of the Activity series, asked per case, so no cap on the
    number of events can hide it). Results: the newest `PIPELINE_FINISHED` finish events; when that many were
    read and one phase is not among them, the answer says its latest result is not established."""
    bound = activity._bounded
    active = activity._active_cases(conn)
    if active is None:  # whether a stage is live cannot be told: the source is not read
        raise NotRead("unreadable", "missing_table")
    out = _Rows()
    cands: list[Cand] = []
    for case in sorted(active):
        # the workflow ids of the case form a range of the index (`pipeline-<case>-` up to `pipeline-<case>.`)
        newest = conn.execute(
            f"SELECT {bound('entity_id')}, {bound('detail_json', MAX_DETAIL_BYTES)} FROM events"  # noqa: S608
            " WHERE entity = ? AND entity_id >= ? AND entity_id < ? ORDER BY seq DESC LIMIT 1",
            (pipelines.ENTITY, f"pipeline-{case}-", f"pipeline-{case}."),
        ).fetchone()
        if newest is None:
            cands.extend(_orphans(conn, case, out))
            continue
        wid, raw = newest
        detail = json_object(raw) if isinstance(raw, str) else None
        if detail is None or not isinstance(wid, str) or pipelines.WORKFLOW_RX.fullmatch(wid) is None:
            out.unreadable += 1
            out.cut = True  # a workflow that may be running cannot be told
            continue
        run_id = str(detail.get("run_id", ""))
        started: object = None
        finished = False
        for ts, kind, body in conn.execute(
            f"SELECT {bound('ts')}, {bound('kind')}, {bound('detail_json', MAX_DETAIL_BYTES)} FROM events"  # noqa: S608
            " WHERE entity = ? AND entity_id = ? ORDER BY seq DESC LIMIT 200",
            (pipelines.ENTITY, wid),
        ):
            one = json_object(body) if isinstance(body, str) else None
            if one is None or str(one.get("run_id", "")) != run_id:
                continue
            if kind == "workflow_finished":
                finished = True
            elif kind == "workflow_started":
                started = ts
        if not finished:
            cands.append(
                Cand("pipeline", "running", "running", wid, "workflow", _text_time(started), None, case)
            )
        else:
            cands.extend(_orphans(conn, case, out))
    rows = conn.execute(
        f"SELECT {bound('ts')}, {bound('entity_id')}, {bound('detail_json', MAX_DETAIL_BYTES)} FROM events"  # noqa: S608
        " WHERE entity = ? AND kind = 'workflow_finished' ORDER BY seq DESC LIMIT ?",
        (pipelines.ENTITY, PIPELINE_FINISHED),
    ).fetchall()
    for ts, wid, raw in rows:
        detail = json_object(raw) if isinstance(raw, str) else None
        state = None if detail is None else word_or_none(detail.get("state"), pipelines.FINISHED)
        ended = _text_time(ts)
        shaped = isinstance(wid, str) and pipelines.WORKFLOW_RX.fullmatch(wid) is not None
        if state is None or ended is None or not shaped:
            out.unreadable += 1
        elif state in ("succeeded", "failed"):
            phase = "completed" if state == "succeeded" else "failed"
            cands.append(
                Cand(
                    "pipeline",
                    phase,
                    state,
                    str(wid),
                    "workflow",
                    None,
                    ended,
                    pipelines._case_of(str(wid), None),
                )
            )
    _split(cands, out, running_cut=False)
    kept = {c.phase for c in out.cands}
    out.final_cut = len(rows) >= PIPELINE_FINISHED and not {"failed", "completed"} <= kept
    return out


def _split(cands: list[Cand], out: _Rows, *, running_cut: bool) -> _Rows:
    """The running candidates (at most `RUNNING_ROWS`) and the newest few of each final phase (a list that
    is already newest first, or sorted here by its end)."""
    running = [c for c in cands if c.phase == "running"]
    out.cut = out.cut or running_cut or len(running) > RUNNING_ROWS
    out.cands.extend(running[:RUNNING_ROWS])
    for phase in ("failed", "completed"):
        finals = [c for c in cands if c.phase == phase and c.ended is not None]
        finals.sort(key=lambda c: c.ended.timestamp() if c.ended else 0.0, reverse=True)
        out.cands.extend(finals[:TERMINAL_ROWS])
    return out


_READERS: dict[str, Callable[[sqlite3.Connection], _Rows]] = {
    "pipeline": _read_pipelines,
    "loop": _read_loops,
    **{origin: (lambda conn, spec=spec: _spec_read(conn, spec)) for origin, spec in SPECS.items()},
}


def _ledger_reads(paths: FactoryPaths) -> dict[str, NowRead]:
    """The ledger is opened once; each source in it is read on its own (a failing one fails alone)."""
    out: dict[str, NowRead] = {}
    try:
        with open_store(paths.root, paths.control_db, LEDGER_ALLOWED) as store:
            store.conn.row_factory = sqlite3.Row
            for origin in _LEDGER_ORIGINS:
                if _TABLES[origin] not in store.tables:
                    out[origin] = NowRead(origin, "unreadable", "missing_table")
                    continue
                out[origin] = _guarded(origin, lambda o=origin: _READERS[o](store.conn))
    except NotRead as exc:
        return {o: _not_read(o, exc) for o in _LEDGER_ORIGINS}
    except Exception:  # noqa: BLE001 - the source cannot be read: said so, never a failed answer
        return {o: NowRead(o, "unreadable", "unreadable") for o in _LEDGER_ORIGINS}
    return out


def _not_read(origin: str, exc: NotRead) -> NowRead:
    if exc.state == "missing":
        return NowRead(origin, "missing")
    return NowRead(origin, "refused" if exc.state == "refused" else "unreadable", exc.problem or "unreadable")


def _guarded(origin: str, read: Callable[[], _Rows]) -> NowRead:
    try:
        rows = read()
    except NotRead as exc:
        return _not_read(origin, exc)
    except Exception:  # noqa: BLE001 - the source cannot be read: said so, never a failed answer
        return NowRead(origin, "unreadable", "unreadable")
    return NowRead(origin, "present", None, tuple(rows.cands), rows.cut, rows.unreadable, rows.final_cut)


def _read_async(paths: FactoryPaths) -> NowRead:
    db: Path = paths.factory.joinpath(*inference_reads.JOBS_DB)
    try:
        with open_store(paths.root, db, ASYNC_ALLOWED) as store:
            if "inference_jobs" not in store.tables:
                return NowRead("async_job", "unreadable", "missing_table")
            store.conn.row_factory = sqlite3.Row
            return _guarded("async_job", lambda: _spec_read(store.conn, SPECS["async_job"]))
    except NotRead as exc:
        return _not_read("async_job", exc)
    except Exception:  # noqa: BLE001
        return NowRead("async_job", "unreadable", "unreadable")


def _quick_candidates(root: Path) -> tuple[list[tuple[float, str]], int, bool]:
    """(the run directories of `root` that hold a regular `manifest.json` with the time it was last written,
    the entries named like a run that are not plain directories, whether the listing was cut). A directory
    without a manifest is not a run and takes no place."""
    found: list[tuple[float, str]] = []
    odd = 0
    seen = 0
    try:
        with os.scandir(root) as entries:
            for entry in entries:
                if quick.RUN_RX.fullmatch(entry.name) is None:
                    continue
                seen += 1
                if seen > QUICK_LIST:
                    return found, odd, True
                if not entry.is_dir(follow_symlinks=False):
                    odd += 1
                    continue
                try:
                    st = (Path(entry.path) / "manifest.json").lstat()
                except FileNotFoundError:
                    continue
                if file_problem(st) is not None:
                    odd += 1
                    continue
                found.append((st.st_mtime, entry.name))
    except FileNotFoundError:
        return [], 0, False
    return found, odd, False


def _read_quick(paths: FactoryPaths) -> NowRead:
    """The runs of `.factory/quick`, newest first by the time their manifest was written: the newest
    `QUICK_ROWS` give the latest results, and the manifests of up to `QUICK_SCAN` (the newest and every run
    written in the last day) are read for the runs that are running. More runs than that: cut."""
    roots = (paths.factory / "quick", paths.reports / "quick")
    try:
        states = [directory_state(paths.root, root) for root in roots]
        for wanted in ("refused", "unreadable"):
            for state, problem in states:
                if state == wanted:
                    return NowRead("quick", wanted, problem or "unreadable")
        if all(state == "missing" for state, _ in states):
            return NowRead("quick", "missing")
        found, odd, listing_cut = _quick_candidates(roots[0])
        found.sort(reverse=True)
        wanted_ids = [rid for _mtime, rid in found]
        out = _Rows(unreadable=odd)
        out.cut = listing_cut or len(wanted_ids) > QUICK_SCAN  # a run not read may be a running one
        cands: list[Cand] = []
        for rid in wanted_ids[:QUICK_SCAN]:
            manifest = _manifest(paths, rid)
            if manifest is None:
                out.unreadable += 1
                continue
            if manifest.state not in ("running", "succeeded", "failed"):
                continue  # a stopped run is neither running nor a result
            phase = {"running": "running", "succeeded": "completed", "failed": "failed"}[manifest.state]
            ended = None if phase == "running" else manifest.updated_at
            if phase != "running" and ended is None:
                out.unreadable += 1
                continue
            cands.append(Cand("quick", phase, manifest.state, rid, "quick", manifest.created_at, ended))
        _split(cands, out, running_cut=False)
        out.final_cut = out.cut
    except Exception:  # noqa: BLE001 - the source cannot be read: said so, never a failed answer
        return NowRead("quick", "unreadable", "unreadable")
    return NowRead("quick", "present", None, tuple(out.cands), out.cut, out.unreadable, out.final_cut)


def _manifest(paths: FactoryPaths, run_id: str) -> quick.Manifest | None:
    try:
        st = (quick.quick_dir(paths, run_id) / "manifest.json").lstat()
        if file_problem(st) is not None:
            return None
        return quick.read_manifest(paths, run_id)
    except Exception:  # noqa: BLE001 - one run that cannot be read is counted, not listed
        return None


def read_all(paths: FactoryPaths) -> dict[str, NowRead]:
    """Every source, read now (nothing is cached: a failed read is read again)."""
    reads = _ledger_reads(paths)
    reads["async_job"] = _read_async(paths)
    reads["quick"] = _read_quick(paths)
    return {origin: reads[origin] for origin in ORIGINS}


# ----------------------------------------------------------------------------- the answer

NOTE_RECORDS = activity.NOTE_RECORDS
NOTE_NOT_READ = activity.NOTE_NOT_READ
NOTE_STALE = "not established: a run is recorded as running but its lease or deadline has passed"
ROW_BOUNDS = {"quick": QUICK_SCAN, "pipeline": PIPELINE_FINISHED}


def _source_id(read: NowRead, src: Sources) -> str:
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


def _newest_first(cands: list[Cand]) -> list[Cand]:
    ties = sorted(cands, key=lambda c: (ORIGINS.index(c.kind), c.ref))
    timed = [c for c in ties if c.started is not None]
    timed.sort(key=lambda c: c.started, reverse=True)  # type: ignore[arg-type, return-value]  # ty: ignore[no-matching-overload]
    return [*timed, *(c for c in ties if c.started is None)]


def _latest(cands: list[Cand], phase: str) -> Cand | None:
    found = [c for c in cands if c.phase == phase and c.ended is not None]
    if not found:
        return None
    found.sort(key=lambda c: (ORIGINS.index(c.kind), c.ref))
    return max(found, key=lambda c: c.ended)  # type: ignore[arg-type, return-value]


def now(rm: ReadModels, q: ScopeOnlyQuery) -> ActivityNowResponse:
    src = Sources()
    reads = read_all(rm.paths)
    sids = {origin: _source_id(read, src) for origin, read in reads.items()}

    def item(c: Cand) -> ActivityNowItem:
        return ActivityNowItem(
            kind=c.kind,  # ty: ignore[invalid-argument-type]
            phase=c.phase,  # ty: ignore[invalid-argument-type]
            run_state=c.state,  # ty: ignore[invalid-argument-type]
            started_at=c.started,
            ended_at=c.ended,
            case=c.case,  # ty: ignore[invalid-argument-type]
            resource_kind=c.resource,  # ty: ignore[invalid-argument-type]
            resource_id=c.ref,
            source_ids=[sids[c.kind]],
        )

    cands = [c for read in reads.values() if read.readable for c in read.cands]
    running = _newest_first([c for c in cands if c.phase == "running" and not c.stale])
    stale = _newest_first([c for c in cands if c.phase == "running" and c.stale])
    unread = any(not read.readable for read in reads.values())
    cut = any(read.cut for read in reads.values())
    all_sids = list(dict.fromkeys(sids.values()))
    if unread or cut or stale:
        count = missing_value(
            "running_count",
            "unavailable",
            "count",
            all_sids,
            src,
            note=activity.NOTE_UNREAD_COUNT if unread else activity.NOTE_CUT if cut else NOTE_STALE,
        )
    else:
        count = measured_value("running_count", len(running), "count", all_sids, src)
    # the latest results are exact only when every source was read and none of them may hold a newer one
    # beyond what was read, and no row that could be one could not be read
    complete = not unread and not any(r.final_cut or r.unreadable for r in reads.values())
    failure = completion = None
    if not running:
        failure, completion = _latest(cands, "failed"), _latest(cands, "completed")
    return ActivityNowResponse(
        generated_at=utcnow(),
        sources=src.items(),
        scope=global_scope(q),
        activity="running" if running else "unknown" if unread or cut or stale else "idle",
        running=[item(c) for c in running[:RUNNING_SHOWN]],
        running_count=count,
        stale=[item(c) for c in stale[:RUNNING_SHOWN]],
        latest_failure=None if failure is None else item(failure),
        latest_completion=None if completion is None else item(completion),
        results_complete=complete,
        stores=[
            ActivityNowStore(
                origin=read.origin,  # ty: ignore[invalid-argument-type]
                store=read.store,  # ty: ignore[invalid-argument-type]
                problem=read.problem,  # ty: ignore[invalid-argument-type]
                read_bound=ROW_BOUNDS.get(read.origin, RUNNING_ROWS),
                cut=read.cut if read.readable else None,
                final_cut=read.final_cut if read.readable else None,
                unreadable_count=read.unreadable if read.readable else None,
            )
            for read in reads.values()
        ],
    )


__all__ = ["ORIGINS", "now", "read_all"]
