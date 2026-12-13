"""Asynchronous inference jobs and batch jobs for the console (Y05).

Asynchronous jobs (`/v1/jobs`, V04) live in `.factory/inference-jobs/jobs.sqlite`, the job API's own store.
It is opened read-only (`mode=ro`, `query_only`) and never through `JobStore`, which creates directories,
the digest key and the schema. A store that does not exist is `absent` (the job API was not used here),
which is not an empty list; one that cannot be read is `unreadable`.

Only counts and states are selected. The owner, the input and result files, their digests and the
idempotency key are never shown, and the key is not even selected: a reference derived from a client's key
could be reversed for a guessable key, so only `deduplicated_by_client` (whether the client chose a key at
all, from the `client_key` column) is shown. `job_id` identifies the job.

Batch jobs (J05, S03) are rows of the control ledger (`batch_jobs`, `batch_chunks`): the state, the counts
of rows and chunks, never a row, a score, a manifest path or an error text.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, NamedTuple

from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.paths import FactoryPaths

from .build import Sources, marker, measured_value, missing_value, refused_measure, utcnow
from .dashboard import ReadModels, StoreUnreadable
from .ledger import open_reader
from .models import Measure
from .scope import scope_of, select, sql_where
from .vocab import case_names, case_word
from .wf_common import (
    as_int,
    as_time,
    count_of,
    epoch_time,
    has_table,
    literal_words,
    open_sqlite_ro,
    query,
    shaped,
    shaped_or_none,
    word_or,
    word_or_none,
)
from .wf_models import (
    AsyncJobItem,
    AsyncJobQuery,
    AsyncJobReason,
    AsyncJobsResponse,
    AsyncJobStatus,
    BatchJobItem,
    BatchJobQuery,
    BatchJobsResponse,
    BatchJobStatus,
    StatusCount,
)

JOBS_DIR = "inference-jobs"
DB_NAME = "jobs.sqlite"
UNREADABLE = "the table or the ledger cannot be read"
ASYNC_JOB_RX = re.compile(r"ij-[0-9]{10}-[0-9]{10}-[0-9]{9}")
BATCH_KEY_RX = re.compile(r"bj-([0-9a-f]{64})")
BATCH_REF_RX = re.compile(r"bj-[0-9a-f]{16}")
RELEASE_RX = re.compile(r"rel-[0-9a-f]{64}")
DIGEST_RX = re.compile(r"sha256:[0-9a-f]{64}")
_CASES = frozenset(CASES)
_STATUSES = literal_words(AsyncJobStatus)
_REASONS = literal_words(AsyncJobReason)
_BATCH_STATUSES = literal_words(BatchJobStatus)
JOB_COLUMNS = (
    "job_id, client_key, case_id, n_records, state, reason, http_status, attempt, release_id,"
    " candidate, model_version, workflow_id, result_ref, result_bytes, created_epoch, deadline_epoch,"
    " started_epoch, finished_epoch, expires_epoch"
)


def _workflow_of(job_id: str, recorded: object) -> str | None:
    """The job's Temporal workflow id as the job store recorded it (`set_workflow`, after the workflow
    started): only `inference-` and this job's own id (`orchestration.inference.workflow_id_for`); any other
    text is not one (Y42)."""
    return recorded if isinstance(recorded, str) and recorded == f"inference-{job_id}" else None


def _store_path(paths: FactoryPaths) -> Path | None:
    """The job database path, or None when a symlink is on the way (the store is not followed through one)."""
    parts = [paths.factory, paths.factory / JOBS_DIR, paths.factory / JOBS_DIR / DB_NAME]
    return None if any(p.is_symlink() for p in parts) else parts[-1]


def _job_item(r: Any, sid: str, src: Sources) -> AsyncJobItem:
    job_id = str(r["job_id"])
    n_records = as_int(r["n_records"], 1, 10**7)
    status = word_or_none(r["state"], _STATUSES)
    reason = r["reason"]
    result_bytes = as_int(r["result_bytes"], 0, 10**12)
    return AsyncJobItem(
        job_id=shaped(job_id, [ASYNC_JOB_RX]) or marker(job_id),
        case=case_word(r["case_id"]),  # ty: ignore[invalid-argument-type]
        workflow_id=_workflow_of(job_id, r["workflow_id"]) if ASYNC_JOB_RX.fullmatch(job_id) else None,
        status=status,  # ty: ignore[invalid-argument-type]
        reason=None if reason is None else word_or(reason, _REASONS),  # ty: ignore[invalid-argument-type]
        record_count=missing_value("record_count", "not_recorded", "count", [sid], src)
        if n_records is None
        else measured_value("record_count", n_records, "count", [sid], src),
        attempt=as_int(r["attempt"], 0, 10**4),
        deduplicated_by_client=bool(r["client_key"]),
        release_id=shaped(r["release_id"], [RELEASE_RX]),
        candidate=shaped_or_none(r["candidate"], [DIGEST_RX]),
        model_version=as_int(r["model_version"], 0, 10**6),
        http_status=as_int(r["http_status"], 100, 599),
        result_available=status == "succeeded" and bool(r["result_ref"]),
        result_bytes=missing_value("result_bytes", "not_recorded", "bytes", [sid], src)
        if result_bytes is None
        else measured_value("result_bytes", result_bytes, "bytes", [sid], src),
        created_at=epoch_time(r["created_epoch"]),
        started_at=epoch_time(r["started_epoch"]),
        finished_at=epoch_time(r["finished_epoch"]),
        deadline_at=epoch_time(r["deadline_epoch"]),
        expires_at=epoch_time(r["expires_epoch"]),
        source_ids=[sid],
    )


def _refused_job(job_id: str, sid: str, src: Sources) -> AsyncJobItem:
    return AsyncJobItem(
        job_id=shaped(job_id, [ASYNC_JOB_RX]) or marker(job_id),
        integrity="unreadable",
        record_count=refused_measure("record_count", "unreadable", "count", [sid], src=src),
        result_bytes=refused_measure("result_bytes", "unreadable", "bytes", [sid], src=src),
        source_ids=[sid],
    )


def async_jobs(rm: ReadModels, q: AsyncJobQuery) -> AsyncJobsResponse:
    paths = rm.paths
    src = Sources()
    sel = select(rm, q)
    db = _store_path(paths)
    sid = src.book.file(
        f".factory/{JOBS_DIR}/{DB_NAME}",
        None,
        present=db is not None and db.exists(),
        kind="document",
        note="asynchronous job store",
    )
    src.use([sid])
    store: Any = "unreadable"
    items: list[AsyncJobItem] | None = None
    counts: list[StatusCount] | None = None
    total: Measure | None = None  # set with store = "present"
    bad = 0
    why: Any = "unavailable"
    note: str | None = UNREADABLE
    unattributed = False  # a job with no candidate yet is kept under a model (it has no model to name)
    if db is None:
        pass
    elif not db.exists():
        store, note = "absent", "the job store does not exist: the job API was not used here"
    else:
        with open_sqlite_ro(db) as conn:
            ok = conn is not None and has_table(conn, "inference_jobs")
            if conn is not None and ok:
                where, args = sql_where(sel, "case_id", "candidate", nullable=True)
                count_where_terms, count_args = list(where), list(args)  # the selection, before the status
                if q.status is not None:
                    where.append("state = ?")
                    args.append(q.status)
                clause = (" WHERE " + " AND ".join(where)) if where else ""
                total_rows = query(conn, f"SELECT COUNT(*) FROM inference_jobs{clause}", args)  # noqa: S608
                rows = query(
                    conn,
                    f"SELECT {JOB_COLUMNS} FROM inference_jobs{clause}"  # noqa: S608
                    " ORDER BY created_epoch DESC, job_id LIMIT ? OFFSET ?",
                    [*args, q.limit, q.offset],
                )
                # the counts cover the selection (all statuses: a status filter would zero the others)
                count_where = (" WHERE " + " AND ".join(count_where_terms)) if count_where_terms else ""
                by_state = query(
                    conn,
                    f"SELECT state, COUNT(*) AS n FROM inference_jobs{count_where} GROUP BY state",  # noqa: S608
                    count_args,
                )
                if sel.digests is not None:  # jobs with no candidate yet: queued, running, failed, cancelled
                    names = case_names(sel.project) if sel.project is not None else ()
                    none_yet = query(
                        conn,
                        "SELECT COUNT(*) FROM inference_jobs"  # noqa: S608
                        f" WHERE case_id IN ({','.join('?' for _ in names)}) AND candidate IS NULL",
                        [*names],
                    )
                    unattributed = bool(none_yet and int(none_yet[0][0]) > 0)
                if total_rows is not None and rows is not None and by_state is not None:
                    store = "present"
                    items = []
                    for r in rows:
                        try:
                            items.append(_job_item(r, sid, src))
                        except Exception:  # noqa: BLE001 - one unreadable row must not hide the others
                            items.append(_refused_job(str(r["job_id"]), sid, src))
                            bad += 1
                    seen = {str(r["state"]): int(r["n"]) for r in by_state}
                    counts = [
                        StatusCount(
                            status=s,  # ty: ignore[invalid-argument-type]
                            # the model's digests may be incomplete: no number rather than a wrong one
                            count=missing_value(
                                "job_count", "unavailable", "count", [sid], src, note=sel.why_incomplete
                            )
                            if not sel.complete
                            else measured_value("job_count", seen.get(s, 0), "count", [sid], src),
                        )
                        for s in _STATUSES
                    ]
                    total = measured_value(
                        "total", int(total_rows[0][0]), "count", [sid], src, n=int(total_rows[0][0])
                    )
    if store != "present" or total is None:
        total = missing_value("total", why, "count", [sid], src, note=note)
    elif not sel.complete:  # the model's candidates may be incomplete: no number rather than a wrong one
        total = missing_value("total", "unavailable", "count", [sid], src, note=sel.why_incomplete)
    return AsyncJobsResponse(
        generated_at=utcnow(),
        sources=src.items(),
        scope=scope_of(sel, ["model"] if unattributed else ()),
        total=total,
        offset=q.offset,
        limit=q.limit,
        refused=count_of("refused", bad, sid, src),
        store=store,
        status_counts=counts,
        items=items,
    )


def async_job(rm: ReadModels, job_id: str, src: Sources) -> AsyncJobItem | None:
    """One asynchronous job by its id (`ij-...`), read from the job store like the list does. None when the
    store does not exist (the job API was not used here) or holds no such job (the caller says 404). A store
    that exists and cannot be read (not SQLite, locked, no jobs table, a symlink on the way) raises
    `StoreUnreadable`: an id is never called unknown because its store could not be read. A row that cannot
    be built is listed as an unreadable job (`integrity` `unreadable`), never as a missing one."""
    if ASYNC_JOB_RX.fullmatch(job_id) is None:
        return None
    db = _store_path(rm.paths)
    if db is None:
        raise StoreUnreadable("the job store is reached through a symlink")
    if not db.exists():
        return None
    sid = src.book.file(
        f".factory/{JOBS_DIR}/{DB_NAME}", None, present=True, kind="document", note="asynchronous job store"
    )
    src.use([sid])
    with open_sqlite_ro(db) as conn:
        if conn is None or not has_table(conn, "inference_jobs"):
            raise StoreUnreadable("the job store cannot be read")
        rows = query(conn, f"SELECT {JOB_COLUMNS} FROM inference_jobs WHERE job_id = ?", [job_id])  # noqa: S608
        if rows is None:
            raise StoreUnreadable("the job store cannot be read")
        if not rows:
            return None
        try:
            return _job_item(rows[0], sid, src)
        except Exception:  # noqa: BLE001 - one unreadable row is shown as such
            return _refused_job(job_id, sid, src)


# ----------------------------------------------------------------------------- batch jobs

BATCH_COLUMNS = (
    "b.job_key AS job_key, b.case_id AS case_id, b.candidate AS candidate, b.release_id AS release_id,"
    " b.state AS state, b.attempt AS attempt, b.cancel_requested AS cancel_requested, b.n_rows AS n_rows,"
    " b.n_chunks AS n_chunks, b.failed_rows AS failed_rows, b.created_at AS created_at,"
    " b.updated_at AS updated_at, b.ended_at AS ended_at,"
    " (SELECT COUNT(*) FROM batch_chunks c WHERE c.job_key = b.job_key AND c.state = 'committed')"
    " AS committed"
)


def _count(metric: str, n: int | None, sid: str, src: Sources, reason: Any = "not_recorded") -> Measure:
    if n is None:
        return missing_value(metric, reason, "count", [sid], src)
    return measured_value(metric, n, "count", [sid], src)


def _batch_ref(job_key: str) -> str:
    m = BATCH_KEY_RX.fullmatch(job_key)
    return f"bj-{m.group(1)[:16]}" if m else marker(job_key)


def _batch_item(r: Any, sid: str, src: Sources) -> BatchJobItem:
    state = word_or_none(r["state"], _BATCH_STATUSES)
    failed = as_int(r["failed_rows"], 0, 10**9)
    return BatchJobItem(
        job_id=_batch_ref(str(r["job_key"])),
        case=case_word(r["case_id"]),  # ty: ignore[invalid-argument-type]
        status=state,  # ty: ignore[invalid-argument-type]
        candidate=shaped_or_none(r["candidate"], [DIGEST_RX]),
        release_id=shaped(r["release_id"], [RELEASE_RX]),
        attempt=as_int(r["attempt"], 1, 10**4),
        cancel_requested=bool(r["cancel_requested"]),
        row_count=_count("row_count", as_int(r["n_rows"], 1, 10**9), sid, src),
        chunk_count=_count("chunk_count", as_int(r["n_chunks"], 1, 10**9), sid, src),
        committed_chunk_count=_count("committed_chunk_count", as_int(r["committed"], 0, 10**9), sid, src),
        # a job that has not ended has no failed-row count yet: not recorded, which is not 0
        failed_row_count=_count("failed_row_count", failed, sid, src),
        created_at=as_time(r["created_at"]),
        updated_at=as_time(r["updated_at"]),
        ended_at=as_time(r["ended_at"]),
        source_ids=[sid],
    )


def _refused_batch(job_key: str, sid: str, src: Sources) -> BatchJobItem:
    def bad(metric: str) -> Measure:
        return refused_measure(metric, "unreadable", "count", [sid], src=src)

    return BatchJobItem(
        job_id=_batch_ref(job_key),
        integrity="unreadable",
        row_count=bad("row_count"),
        chunk_count=bad("chunk_count"),
        committed_chunk_count=bad("committed_chunk_count"),
        failed_row_count=bad("failed_row_count"),
        source_ids=[sid],
    )


def batch_job(rm: ReadModels, ref: str, src: Sources) -> BatchJobItem | None:
    """One batch job by the reference the console shows (`bj-` and the first 16 hex of its key); None when no
    job, or more than one, has that reference (an ambiguous reference names no job). A ledger or a batch table
    that cannot be read raises `StoreUnreadable` (never "no such job")."""
    if re.fullmatch(r"bj-[0-9a-f]{16}", ref) is None:
        return None
    sid = src.book.rows("batch_jobs", {})
    src.use([sid])
    with open_reader(rm.paths) as led:
        if not (led.has("batch_jobs") and led.has("batch_chunks")):
            raise StoreUnreadable("the batch job tables cannot be read")
        rows = led.query(
            f"SELECT {BATCH_COLUMNS} FROM batch_jobs b WHERE b.job_key LIKE ? LIMIT 2",  # noqa: S608
            [f"bj-{ref[3:]}%"],
        )
    if rows is None:
        raise StoreUnreadable("the batch job tables cannot be read")
    if len(rows) != 1:
        return None
    try:
        return _batch_item(rows[0], sid, src)
    except Exception:  # noqa: BLE001 - one unreadable row is shown as such
        return _refused_batch(str(rows[0]["job_key"]), sid, src)


JOB_REF_COLUMNS = (
    "release_id",
    "candidate",
)  # the columns a job can be looked up by (fixed names, never input)


class JobRefs(NamedTuple):
    """The jobs that name a release or a candidate, newest first. A list is None when its store could not be
    read (never `[]`: nothing is known); `[]` is a store that was read and names none (or does not exist)."""

    async_ids: list[str] | None
    batch_refs: list[str] | None
    more: bool


def job_refs(rm: ReadModels, column: str, value: str, limit: int) -> JobRefs:
    """The asynchronous jobs and the batch jobs that name `value` in `column` (the release or the
    candidate they ran on), newest first. A job store that does not exist names nothing; one that
    exists and cannot be read is None in the answer."""
    if column not in JOB_REF_COLUMNS:
        raise ValueError("a job is looked up by its release or its candidate only")
    async_ids: list[str] | None = []
    batch_refs: list[str] | None = []
    db = _store_path(rm.paths)
    if db is None:
        async_ids = None
    elif db.exists():
        with open_sqlite_ro(db) as conn:
            rows = (
                query(
                    conn,
                    f"SELECT job_id FROM inference_jobs WHERE {column} = ?"  # noqa: S608 - `column` is checked above
                    " ORDER BY created_epoch DESC, job_id LIMIT ?",
                    [value, limit + 1],
                )
                if conn is not None and has_table(conn, "inference_jobs")
                else None
            )
        async_ids = (
            None
            if rows is None
            else [str(r["job_id"]) for r in rows if ASYNC_JOB_RX.fullmatch(str(r["job_id"]))]
        )
    with open_reader(rm.paths) as led:
        rows = (
            led.query(
                f"SELECT job_key FROM batch_jobs WHERE {column} = ?"  # noqa: S608 - `column` is checked above
                " ORDER BY created_at DESC, job_key LIMIT ?",
                [value, limit + 1],
            )
            if led.has("batch_jobs")
            else None
        )
    if rows is not None:
        batch_refs = [r for r in (_batch_ref(str(x["job_key"])) for x in rows) if BATCH_REF_RX.fullmatch(r)]
    else:
        batch_refs = None
    more = len(async_ids or []) > limit or len(batch_refs or []) > limit
    return JobRefs(
        None if async_ids is None else async_ids[:limit],
        None if batch_refs is None else batch_refs[:limit],
        more,
    )


def batch_jobs(rm: ReadModels, q: BatchJobQuery) -> BatchJobsResponse:
    src = Sources()
    sel = select(rm, q)
    sid = src.book.rows("batch_jobs", {"state": q.status, "case": sel.project})
    src.use([sid])
    items: list[BatchJobItem] | None = None
    bad = 0
    with open_reader(rm.paths) as led:
        usable = led.has("batch_jobs") and led.has("batch_chunks")
        where, args = sql_where(sel, "b.case_id", "b.candidate")
        if q.status is not None:
            where.append("b.state = ?")
            args.append(q.status)
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        n = led.count(f"SELECT COUNT(*) FROM batch_jobs b{clause}", args) if usable else None  # noqa: S608
        rows = (
            led.query(
                f"SELECT {BATCH_COLUMNS} FROM batch_jobs b{clause}"  # noqa: S608
                " ORDER BY b.created_at DESC, b.job_key LIMIT ? OFFSET ?",
                [*args, q.limit, q.offset],
            )
            if n is not None
            else None
        )
        if rows is not None:
            items = []
            for r in rows:
                try:
                    items.append(_batch_item(r, sid, src))
                except Exception:  # noqa: BLE001 - one unreadable row must not hide the others
                    items.append(_refused_batch(str(r["job_key"]), sid, src))
                    bad += 1
    total = (
        missing_value("total", "unavailable", "count", [sid], src, note=UNREADABLE)
        if rows is None or n is None
        else measured_value("total", n, "count", [sid], src, n=n)
    )
    if not sel.complete and rows is not None and n is not None:  # no number rather than a wrong one
        total = missing_value("total", "unavailable", "count", [sid], src, note=sel.why_incomplete)
    return BatchJobsResponse(
        generated_at=utcnow(),
        sources=src.items(),
        scope=scope_of(sel),
        total=total,
        offset=q.offset,
        limit=q.limit,
        refused=count_of("refused", bad, sid, src),
        items=items,
    )


__all__ = ["async_job", "async_jobs", "batch_job", "batch_jobs", "job_refs"]
