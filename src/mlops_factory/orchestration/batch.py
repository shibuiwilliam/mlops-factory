"""The activities of `BatchInferenceWorkflow`, the request builder and the worker registration (J05).

The workflow (`mlops_factory.batch.workflow`) only orders; this module touches the project. Every activity
is a thin async shell around a synchronous function of the same name that calls `batch.steps` (the SAME
runner as `factory batch run`: same Predictor call through the backend registry, same chunk files, same
ledger transitions, same staging and settlement):

    prepare_sync          check the request against the profile, verify the candidate, plan the job, check
                          that the plan IS the job the request names, claim the job (create, continue, take
                          over, or find it final)
    run_next_chunk_sync   score, write and commit the first chunk that is not committed, under the compute
                          lease (a live training or load test defers it)
    finish_sync           stage, let the ledger decide, move the staging into place
    release_sync          give the job up as `failed` (resumable)
    check_stop            the kill switch (read only)

The shell (`BatchActivities`) runs the synchronous function in a thread, heartbeats while it runs (a worker
that dies stops heartbeating: the workflow ends `worker_lost`), and on cancellation stops the chunk between
two sub-batches (nothing of it is written), waits for the thread, then re-raises: the workflow's cancel path
then releases the job.

One activity slot, shared with the pipeline stages: `worker.build_worker` registers these activities on the
pipeline queue (`max_concurrent_activities=1`), so a chunk and a stage (a training) never run at the same
time; a chunk waits in the queue behind a running stage, and a stage behind a running chunk. A chunk is
bounded by the profile's chunk size and time limit.

Stop: the worker's kill-switch bridge cancels PIPELINE workflows only. A batch run looks at the kill switch
itself: between chunks (the workflow's `check_stop`) and, while a chunk runs, in the activity's own loop
(about once a second): a set switch stops the chunk between two sub-batches, the run ends `stopped`
(resumable).

Nothing is retried here or by Temporal (`maximum_attempts=1` on everything that changes the ledger or the
files): a repeated start resumes from the ledger.

What stays out of every payload and message: rows, row ids, scores, paths, exception text. Failures are
reported as a closed reason (`BatchReason`) and a 40-character code note (`code_note`).

Process mix: the long-lived worker loads the Predictor in its own process; see `batch.steps.process_conflict`
for the booster-and-torch rule and its limit. Each step re-reads and re-verifies the input snapshot unless the
prepared job is still cached (one job at a time), so a restarted worker pays one read per chunk until its
first prepare.
"""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal, TypeVar

from temporalio import activity
from temporalio.client import Client
from temporalio.worker import Worker

from mlops_factory.batch import steps
from mlops_factory.batch.job import (
    BatchError,
    BatchInProgress,
    BatchIntegrityError,
    BatchRequestError,
    LostOwnership,
    load_job,
)
from mlops_factory.batch.limits import BatchLimitError, limits_for
from mlops_factory.batch.run import PreparedJob, prepare_request
from mlops_factory.batch.steps import (
    BatchSession,
    ChunkReport,
    LeaseReleaseError,
    ProcessConflict,
    Summary,
)
from mlops_factory.batch.workflow import (
    CHECK_STOP,
    FINISH,
    JOB_STATE,
    PREPARE,
    RELEASE,
    RUN_NEXT_CHUNK,
    TASK_QUEUE,
    BatchInferenceWorkflow,
    BatchJobRequest,
    BatchReason,
    BatchRunResult,
    ChunkResult,
    FinishResult,
    JobFacts,
    PrepareResult,
    ReleaseRequest,
    StartOutcome,
    StateResult,
    job_digest,
    job_key_of,
    owner_token_for,
    start_batch_workflow,
    workflow_id_of,
)
from mlops_factory.interfaces.batch import BatchRequest
from mlops_factory.interfaces.predictor import PredictorLoadError
from mlops_factory.orchestration.ledger import read_kill_switch
from mlops_factory.orchestration.payloads import PayloadModel, ProfileName, code_note
from mlops_factory.paths import FactoryPaths
from mlops_factory.runtime import exclusive

T = TypeVar("T")

MAX_CONCURRENT_ACTIVITIES = 1  # the pipeline worker's slot count: one stage OR one chunk at a time
HEARTBEAT_FLUSH = timedelta(seconds=2)
KILL_POLL_SECONDS = 1.0  # how often a running chunk reads the kill switch
UNREADABLE_LIMIT = 3  # consecutive unreadable reads before a running chunk fails safe and stops
CANCEL_WAIT_SECONDS = 120.0  # how long a cancelled chunk may take to stop between two sub-batches
PREPARED_CACHE_SIZE = 1  # one prepared job (its input table is in memory) per worker process
LEASE_HOLDERS = frozenset(exclusive.KINDS)


class BatchHeartbeat(PayloadModel):
    """The details of a heartbeat: which step, how long. Nothing of the data."""

    step: Literal["prepare", "chunk", "finish"]
    elapsed_s: int


# ----------------------------------------------------------------------------- the request


def request_of(paths: FactoryPaths, req: BatchJobRequest) -> BatchRequest:
    """The CLI's request for the snapshot the payload names (the path is built here, never carried)."""
    return BatchRequest(
        case=req.case,
        candidate=req.candidate,
        input_path=steps.staged_input_path(paths, req.snapshot),
        release_id=req.release_id,
        chunk_rows=req.chunk_size,
    )


def build_request(
    paths: FactoryPaths,
    *,
    case: str,
    candidate: str,
    source: Path,
    chunk_rows: int,
    release_id: str | None = None,
    profile: ProfileName | None = None,
    heartbeat_s: int = 60,
    defer_s: int = 30,
    max_deferrals: int = 120,
    request_id: str | None = None,
) -> BatchJobRequest:
    """Stage the input as a snapshot, plan the job with the CLI's own rule and return the payload request.

    The limits are checked FIRST (a request above them starts nothing, nothing is staged): `profile=None` is
    the machine's ACTIVE profile, a named profile may only be at or below it (`steps.effective_profile`),
    the chunk size is within the profile's cap and the input makes at most `max_chunks` chunks (from the
    Parquet footer). The job key comes from
    `prepare_request` (the front half of `run_batch`): the same key `factory batch run` computes for the same
    input, candidate and settings, which is what the workflow id is made from. Loading the Predictor here is
    the price of that rule; it is the same load the CLI does."""
    effective = steps.effective_profile(profile)
    lim = limits_for(effective)
    lim.check_chunk_rows(chunk_rows)
    lim.check_chunk_count(-(-steps.input_row_count(Path(source)) // chunk_rows))
    snapshot = steps.stage_input(paths, source)
    request = BatchRequest(
        case=case,
        candidate=candidate,
        input_path=steps.staged_input_path(paths, snapshot),
        release_id=release_id,
        chunk_rows=chunk_rows,
    )
    with steps.profile_threads(effective):
        prepared = prepare_request(paths, request)
    return BatchJobRequest(
        case=case,  # type: ignore[arg-type]
        candidate=candidate,  # type: ignore[arg-type]
        snapshot=snapshot,  # type: ignore[arg-type]
        job=job_digest(prepared.plan.job_key),  # type: ignore[arg-type]
        chunk_size=chunk_rows,
        release_id=release_id,  # type: ignore[arg-type]
        profile=effective,  # type: ignore[arg-type]
        heartbeat_s=heartbeat_s,
        defer_s=defer_s,
        max_deferrals=max_deferrals,
        request_id=request_id,  # type: ignore[arg-type]
    )


# ----------------------------------------------------------------------------- facts


def facts_of(s: Summary) -> JobFacts:
    return JobFacts(
        state=s.state,  # type: ignore[arg-type]
        n_input=s.n_input,
        n_failed=s.n_failed,
        chunks_total=s.chunks_total,
        chunks_committed=s.chunks_committed,
        attempt=s.attempt,
        output_digest=s.output_digest,  # type: ignore[arg-type]
        manifest_digest=s.manifest_digest,  # type: ignore[arg-type]
        failed_digest=s.failed_digest,  # type: ignore[arg-type]
    )


_STATE_REASON: dict[str, BatchReason] = {
    "completed": "completed",
    "tolerance_exceeded": "tolerance",
    "cancelled": "job_cancelled",
}


class PreparedCache:
    """The prepared jobs of this worker process, keyed by job digest (one at a time: the input table of a
    prepared job is held in memory). A thread lock keeps the dict consistent; the jobs are immutable."""

    def __init__(self, size: int = PREPARED_CACHE_SIZE) -> None:
        self._size = size
        self._items: dict[str, PreparedJob] = {}
        self._lock = threading.Lock()

    def get(self, job: str) -> PreparedJob | None:
        with self._lock:
            return self._items.get(job)

    def put(self, job: str, prepared: PreparedJob) -> None:
        with self._lock:
            self._items[job] = prepared
            while len(self._items) > self._size:
                self._items.pop(next(iter(self._items)))

    def drop(self, job: str) -> None:
        with self._lock:
            self._items.pop(job, None)


# ----------------------------------------------------------------------------- the synchronous steps


def _usable(cached: PreparedJob | None, req: BatchJobRequest) -> PreparedJob | None:
    """A cached prepared job is used only if it is exactly the request's: the same case, candidate and input
    snapshot (the job key is compared by the caller)."""
    if cached is None:
        return None
    plan = cached.plan
    if plan.case != req.case or plan.candidate != req.candidate or plan.input_digest != req.snapshot:
        return None
    return cached


def _session(
    root: Path, req: BatchJobRequest, owner: str, cache: PreparedCache | None
) -> tuple[BatchSession | None, PrepareResult | None]:
    """A session for the request, or the typed refusal. Everything a forged or stale request could get wrong
    is checked here, on the server side, BEFORE the candidate is loaded: the profile (the machine's active
    one is the authority: a request may only ask for at most that), the chunk size within the profile's cap,
    the number of chunks from the input's footer; and after the load that the plan IS the job the request
    names (so a request cannot attach to, or run, another job).

    Nothing is added to the cache here: a prepared job (its input table and Predictor) is cached only after
    the owner proved it owns the job (`_remember`), so a refused or failed request holds nothing."""
    paths = FactoryPaths(root)
    try:
        profile = steps.effective_profile(req.profile)
        lim = limits_for(profile)
        lim.check_chunk_rows(req.chunk_size)
        cached = _usable(cache.get(req.job), req) if cache is not None else None
        if cached is None:
            lim.check_chunk_count(
                -(-steps.input_row_count(steps.staged_input_path(paths, req.snapshot)) // req.chunk_size)
            )
        session = BatchSession(paths, request_of(paths, req), owner=owner, prepared=cached, profile=profile)
    except BatchLimitError:
        return None, PrepareResult(status="refused", reason="over_limit")
    except ProcessConflict as exc:
        return None, PrepareResult(status="refused", reason="process_conflict", note=code_note(exc.code))
    except PredictorLoadError:
        return None, PrepareResult(status="refused", reason="candidate_refused")
    except BatchRequestError as exc:
        reason: BatchReason = "no_snapshot" if "input" in str(exc).lower() else "bad_request"
        return None, PrepareResult(status="refused", reason=reason)
    if session.key != job_key_of(req.job) or session.prepared.plan.input_digest != req.snapshot:
        session.close()
        if cache is not None:
            cache.drop(req.job)
        return None, PrepareResult(status="refused", reason="job_mismatch")
    return session, None


def _remember(cache: PreparedCache | None, req: BatchJobRequest, session: BatchSession) -> None:
    if cache is not None:
        cache.put(req.job, session.prepared)


def prepare_sync(
    root: Path, req: BatchJobRequest, owner: str, cache: PreparedCache | None = None
) -> PrepareResult:
    """The first step: see the module docstring. A job already final is not run again (status `final`)."""
    session, refused = _session(root, req, owner, cache)
    if refused is not None or session is None:
        assert refused is not None
        return refused
    with session:
        try:
            opened = session.open()
        except BatchInProgress:
            return PrepareResult(status="refused", reason="in_progress")
        except BatchIntegrityError:
            return PrepareResult(status="refused", reason="integrity")
        except LostOwnership:
            return PrepareResult(status="refused", reason="lost_owner")
        facts = facts_of(opened.summary)
        if not opened.owned:
            if cache is not None:
                cache.drop(req.job)
            if not opened.summary.final:  # the attempt failed while reconciling: it was given up
                return PrepareResult(status="refused", reason="chunk_failed", facts=facts)
            return PrepareResult(
                status="final",
                reason=_STATE_REASON[opened.summary.state],
                facts=facts,
                resumed=opened.summary.resumed,  # a job completed by an earlier attempt says so
            )
        _remember(cache, req, session)  # only an owner holds the table and the Predictor
        return PrepareResult(status="ready", facts=facts, resumed=opened.summary.resumed)


def run_next_chunk_sync(
    root: Path,
    req: BatchJobRequest,
    owner: str,
    stop: Callable[[], bool] | None = None,
    cache: PreparedCache | None = None,
) -> ChunkResult:
    """The next chunk (`BatchSession.next_chunk`), reported as a typed `ChunkResult`."""
    session, refused = _session(root, req, owner, cache)
    if refused is not None or session is None:
        assert refused is not None
        return ChunkResult(status="failed", reason=refused.reason or "bad_request", note=refused.note)
    with session:
        try:
            report: ChunkReport = session.next_chunk(stop)
        except LostOwnership:
            if cache is not None:
                cache.drop(req.job)
            return ChunkResult(status="failed", reason="lost_owner")
        except LeaseReleaseError as exc:
            # the chunk may be committed, but this process still holds the compute lease: give the job up so
            # the failure is visible (the workflow ends failed, the job is resumable) and say what happened
            session.release("lease_release_failed")
            if cache is not None:
                cache.drop(req.job)
            return ChunkResult(status="failed", reason="integrity", note=code_note(type(exc).__name__))
        except BatchError as exc:
            if cache is not None:
                cache.drop(req.job)
            return ChunkResult(status="failed", reason="integrity", note=code_note(type(exc).__name__))
        facts = facts_of(session.summary())
        if report.status == "failed":
            if cache is not None:
                cache.drop(req.job)  # the job was given up: a failed job keeps no table and no Predictor
        else:
            _remember(cache, req, session)  # this owner owns the job (the chunk was begun or found done)
    holder: Literal["none", "training", "load_test"] = (
        report.holder if report.holder in LEASE_HOLDERS else "none"  # type: ignore[assignment]
    )
    reason: BatchReason | None = "chunk_failed" if report.status == "failed" else None
    return ChunkResult(
        status=report.status,
        reason=reason,
        index=report.index,
        remaining=report.remaining,
        scored=report.scored,
        failed=report.failed,
        holder=holder,
        note=code_note(report.reason) if report.reason else "",
        facts=facts,
    )


def finish_sync(
    root: Path, req: BatchJobRequest, owner: str, cache: PreparedCache | None = None
) -> FinishResult:
    """The last step: decide the job and publish it (or not). The prepared job is dropped from the cache
    whether the job ended or not (a failed finish gave the job up)."""
    session, refused = _session(root, req, owner, cache)
    if refused is not None or session is None:
        assert refused is not None
        return FinishResult(reason=refused.reason or "bad_request", note=refused.note)
    with session:
        try:
            summary = session.finish()
        except LostOwnership:
            if cache is not None:
                cache.drop(req.job)
            return FinishResult(reason="lost_owner")
        except BatchError as exc:
            if cache is not None:
                cache.drop(req.job)
            return FinishResult(reason="integrity", note=code_note(type(exc).__name__))
    if cache is not None:
        cache.drop(req.job)
    if summary.state in _STATE_REASON:
        return FinishResult(reason=_STATE_REASON[summary.state], facts=facts_of(summary))
    job = load_job(FactoryPaths(root).control_db, session.key)
    note = code_note(job.last_error or "") if job is not None else ""
    return FinishResult(reason="chunk_failed", note=note, facts=facts_of(summary))


def release_sync(
    root: Path, req: BatchJobRequest, reason: str, owner: str, cache: PreparedCache | None = None
) -> bool:
    """Give the job up as `failed` (resumable). No Predictor is loaded. False: it is not this owner's."""
    if cache is not None:
        cache.drop(req.job)
    return steps.release_job(FactoryPaths(root), job_key_of(req.job), owner, reason)


def job_state_sync(root: Path, req: BatchJobRequest) -> JobFacts | None:
    """The job's state in the ledger, read only (no Predictor, no claim): what a cancelled workflow reports,
    so that a job that completed while the cancel arrived is never reported as cancelled."""
    summary = steps.read_summary(FactoryPaths(root), job_key_of(req.job))
    return facts_of(summary) if summary is not None else None


def check_stop_sync(root: Path) -> bool:
    return read_kill_switch(root)


# ----------------------------------------------------------------------------- the activities


@dataclass
class Probe:
    """Test seam: called in the worker thread, with the step name and the activity's stop event, before the
    step does anything. Production leaves it unset."""

    before: Callable[[str, threading.Event], None] | None = None


class BatchActivities:
    """Holds what must not travel in a payload (the project root) and exposes the activities."""

    def __init__(
        self,
        root: Path,
        *,
        heartbeat_seconds: float | None = None,
        cancel_wait: float = CANCEL_WAIT_SECONDS,
        probe: Probe | None = None,
    ) -> None:
        self.root = root
        self.heartbeat_seconds = heartbeat_seconds  # None: a third of the request's heartbeat timeout
        self.cancel_wait = cancel_wait
        self.cache = PreparedCache()
        self.probe = probe or Probe()

    async def _run(
        self,
        step: Literal["prepare", "chunk", "finish"],
        req: BatchJobRequest,
        fn: Callable[[threading.Event], T],
    ) -> T:
        stop = threading.Event()
        started = time.monotonic()
        interval = self.heartbeat_seconds or max(0.5, req.heartbeat_s / 3)

        def work() -> T:
            if self.probe.before is not None:
                self.probe.before(step, stop)
            return fn(stop)

        task = asyncio.ensure_future(asyncio.to_thread(work))
        watch = step == "chunk"  # only a chunk can be stopped midway (between two sub-batches)
        poll = min(interval, KILL_POLL_SECONDS) if watch else interval
        last_beat = time.monotonic()
        unreadable = 0
        try:
            while True:
                done, _ = await asyncio.wait({task}, timeout=poll)
                if done:
                    return task.result()
                if watch and not stop.is_set():
                    # The kill-switch bridge of the worker cancels pipeline workflows only; a running chunk
                    # looks at the ledger flag itself (a cheap read, about once a second). A set switch stops
                    # the chunk between two sub-batches (nothing of it is written) and the workflow ends
                    # `stopped`, resumable. An unreadable ledger is unknown: stop after three misses.
                    try:
                        flag = await asyncio.to_thread(check_stop_sync, self.root)
                        unreadable = 0
                    except sqlite3.Error:
                        unreadable += 1
                        flag = unreadable >= UNREADABLE_LIMIT
                    if flag:
                        stop.set()
                if time.monotonic() - last_beat >= interval:
                    last_beat = time.monotonic()
                    activity.heartbeat(BatchHeartbeat(step=step, elapsed_s=int(last_beat - started)))
        except asyncio.CancelledError:
            stop.set()  # the chunk stops between two sub-batches; nothing of it is written
            with contextlib.suppress(Exception):
                await asyncio.wait_for(asyncio.shield(task), timeout=self.cancel_wait)
            raise

    def _owner(self) -> str:
        return owner_token_for(activity.info().workflow_id or "")

    @activity.defn(name=PREPARE)
    async def prepare(self, req: BatchJobRequest) -> PrepareResult:
        owner = self._owner()
        return await self._run("prepare", req, lambda _stop: prepare_sync(self.root, req, owner, self.cache))

    @activity.defn(name=RUN_NEXT_CHUNK)
    async def run_next_chunk(self, req: BatchJobRequest) -> ChunkResult:
        owner = self._owner()
        return await self._run(
            "chunk", req, lambda stop: run_next_chunk_sync(self.root, req, owner, stop.is_set, self.cache)
        )

    @activity.defn(name=FINISH)
    async def finish(self, req: BatchJobRequest) -> FinishResult:
        owner = self._owner()
        return await self._run("finish", req, lambda _stop: finish_sync(self.root, req, owner, self.cache))

    @activity.defn(name=RELEASE)
    async def release(self, rel: ReleaseRequest) -> bool:
        owner = self._owner()
        return await asyncio.to_thread(release_sync, self.root, rel.job, rel.reason, owner, self.cache)

    @activity.defn(name=CHECK_STOP)
    async def check_stop(self) -> bool:
        return await asyncio.to_thread(check_stop_sync, self.root)

    @activity.defn(name=JOB_STATE)
    async def job_state(self, req: BatchJobRequest) -> StateResult:
        return StateResult(facts=await asyncio.to_thread(job_state_sync, self.root, req))


def activity_list(acts: BatchActivities) -> list[Any]:
    return [acts.prepare, acts.run_next_chunk, acts.finish, acts.release, acts.check_stop, acts.job_state]


# ----------------------------------------------------------------------------- the worker


def batch_registrations(root: Path, **kw: Any) -> tuple[list[Any], list[Any]]:
    """`(workflows, activities)` to add to a worker (`worker.build_worker` registers them on the pipeline
    queue, whose ONE activity slot a stage shares with a chunk)."""
    acts = BatchActivities(root, **kw)
    return [BatchInferenceWorkflow], activity_list(acts)


def build_batch_worker(
    client: Client,
    root: Path,
    *,
    task_queue: str = TASK_QUEUE,
    activities: BatchActivities | None = None,
) -> Worker:
    """A worker for the batch workflow alone (tests and a dedicated batch worker): one activity slot, the
    heartbeat flush of the pipeline worker, so a cancel reaches a running chunk within seconds."""
    acts = activities or BatchActivities(root)
    return Worker(
        client,
        task_queue=task_queue,
        workflows=[BatchInferenceWorkflow],
        activities=activity_list(acts),
        max_concurrent_activities=MAX_CONCURRENT_ACTIVITIES,
        max_concurrent_workflow_tasks=4,
        max_concurrent_workflow_task_polls=2,
        max_concurrent_activity_task_polls=1,
        graceful_shutdown_timeout=timedelta(seconds=5),
        max_heartbeat_throttle_interval=HEARTBEAT_FLUSH,
        default_heartbeat_throttle_interval=HEARTBEAT_FLUSH,
    )


# ----------------------------------------------------------------------------- client helpers


async def submit_batch(
    client: Client,
    paths: FactoryPaths,
    *,
    case: str,
    candidate: str,
    source: Path,
    chunk_rows: int,
    release_id: str | None = None,
    profile: ProfileName = "lite",
    heartbeat_s: int = 60,
    defer_s: int = 30,
    max_deferrals: int = 120,
    request_id: str | None = None,
    task_queue: str = TASK_QUEUE,
    retry_failed: bool = False,
) -> tuple[BatchJobRequest, StartOutcome]:
    """Stage the input, plan the job and start (or resume, or find) its workflow. Starts nothing for a bad
    request (`BatchRequestError`, `PredictorLoadError`, `BatchLimitError`). Raises `BatchConflict` (409) for
    another identity under the same workflow id."""
    request = await asyncio.to_thread(
        build_request,
        paths,
        case=case,
        candidate=candidate,
        source=source,
        chunk_rows=chunk_rows,
        release_id=release_id,
        profile=profile,
        heartbeat_s=heartbeat_s,
        defer_s=defer_s,
        max_deferrals=max_deferrals,
        request_id=request_id,
    )
    outcome = await start_batch_workflow(client, request, task_queue=task_queue, retry_failed=retry_failed)
    return request, outcome


async def wait_result(client: Client, workflow_id: str, *, timeout: float = 600.0) -> BatchRunResult:
    """The result of the current run of `workflow_id` (follows a resumed run)."""
    handle = client.get_workflow_handle(workflow_id, result_type=BatchRunResult)
    return await asyncio.wait_for(handle.result(), timeout)


__all__ = [
    "MAX_CONCURRENT_ACTIVITIES",
    "BatchActivities",
    "BatchHeartbeat",
    "PreparedCache",
    "Probe",
    "batch_registrations",
    "build_batch_worker",
    "build_request",
    "check_stop_sync",
    "facts_of",
    "finish_sync",
    "prepare_sync",
    "release_sync",
    "request_of",
    "run_next_chunk_sync",
    "submit_batch",
    "wait_result",
    "workflow_id_of",
]
