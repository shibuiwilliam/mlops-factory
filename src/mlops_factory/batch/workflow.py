"""`BatchInferenceWorkflow`: a batch job as a Temporal workflow (J05, ADR-0068, docs/design/16 section 4).

This module is imported INSIDE the Temporal workflow sandbox, so it holds only what is safe there: the
payload models, the workflow, the pure functions of the identity (job digest, workflow id, owner token) and
the client-side start helper (never called from workflow code). `tests/unit/test_j05_batch_workflow.py`
parses this file and fails on `time`, `datetime.now`, `random`, `os`, `open`, `uuid`, `subprocess`, sockets
and HTTP clients.
Everything that touches the project (ledger, files, the Predictor) lives in the activities
(`orchestration/batch.py`) which call `batch.steps`.

What the workflow does
1. `prepare` (activity): check the request, verify the candidate, plan the job (the SAME rule as the CLI: the
   job key hashes the input snapshot, the candidate, the release, the chunking, the Predictor's identity, the
   bundle, the deployment contract and the code) and claim the job in the ledger: create it, continue it,
   take it over after a crash, or find it final (then there is nothing to run).
2. Before EVERY chunk, `check_stop` (the kill switch). A set switch gives the job up as resumable and ends the
   run `stopped`.
3. `run_next_chunk` (activity) per chunk, one at a time: the first chunk that is not committed is scored by
   the same Predictor, written, fsynced, renamed and committed in the ledger. Chunks the ledger already holds
   committed (an earlier attempt) are never scored again. The activity is never retried
   (`maximum_attempts=1`): a retry is a new start (below), which resumes from the ledger.
   While a live training or load test holds the compute lease, the chunk is `deferred`; the workflow waits
   (a Temporal timer) and asks again, at most `max_deferrals` times.
4. `finish` (activity): everything is staged first, then ONE ledger transaction decides, then the staging is
   moved into place. The manifest of a completed job exists only after its files were checked against the
   ledger; a cancel that was accepted wins and publishes nothing.
5. Cancellation (the workflow is cancelled, the worker shuts down gracefully): the running chunk is stopped
   between two sub-batches, nothing of it is written, the job is given up as `failed` (resumable) and the run
   ends `cancelled` (`stopped` when the kill switch is set). A cancel of the JOB (`factory batch cancel`)
   is different: it is final, the run ends `cancelled` with reason `job_cancelled` and is never resumed.

Identity: the workflow id is derived from the JOB KEY (`bj-<64 hex>`), the existing rule that names a batch
job from its input snapshot, candidate and settings. The payload carries the key as a digest (`sha256:<hex>`,
because a bare hex run is refused as secret-like by the payload guard) and `prepare` recomputes the key from
the real input, candidate and code: a request whose key does not match is refused (`job_mismatch`).
`start_batch_workflow` returns the SAME workflow for the same id and refuses another identity with
`BatchConflict` (HTTP 409 semantics). A run that ended `stopped`, `cancelled` by the workflow, or `failed`
with `worker_lost` is resumed by starting the same request again (a new run of the same id, attempt + 1, the
committed chunks reused); a failure that needs a decision (`chunk_failed`, `blocked`, `activity_failed`) is
reported as `existing_failed` unless the caller passes `retry_failed=True`.

Payloads carry refs and digests only: case, candidate digest, input snapshot digest, release id, counts,
codes. Never a row, a row id, a score, a path or the text of an exception.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, Field, StringConstraints
from temporalio import workflow
from temporalio.common import RetryPolicy, WorkflowIDConflictPolicy, WorkflowIDReusePolicy
from temporalio.exceptions import ActivityError, CancelledError, TimeoutType
from temporalio.exceptions import TimeoutError as TemporalTimeout
from temporalio.service import RPCError, RPCStatusCode

with workflow.unsafe.imports_passed_through():
    from temporalio.client import Client, WorkflowExecutionStatus, WorkflowHandle

    from mlops_factory.batch.limits import limits_for
    from mlops_factory.canonical import digest_json, is_digest
    from mlops_factory.contracts.base import Digest
    from mlops_factory.contracts.payload_base import (
        CaseSafeId,
        Note,
        PayloadModel,
        ProfileName,
        SafeId,
        WorkflowSafeId,
        word_tokens,
    )

WORKFLOW_NAME = "factory.batch.run"
TASK_QUEUE = "factory-pipelines"  # the pipeline worker's queue: ONE activity slot, shared with the stages
PREPARE = "factory.batch.prepare"
RUN_NEXT_CHUNK = "factory.batch.run_next_chunk"
FINISH = "factory.batch.finish"
RELEASE = "factory.batch.release"
CHECK_STOP = "factory.batch.check_stop"
JOB_STATE = "factory.batch.job_state"
MEMO_DIGEST = "request_digest"
MEMO_ATTEMPT = "attempt"
MEMO_CASE = "case"
IDENTITY_SCHEMA = "factory.batch.identity/v1"
OWNER_SCHEMA = "factory.batch.owner/v1"
ID_PREFIX = "batch"
ID_HASH_BITS = 96
ID_DIGITS = 29  # 2**96 has 29 decimal digits
ID_GROUPS = (10, 10, 9)
MAX_CASE_CHARS = 20
MAX_CHUNK_ROWS = 1_000_000
SHORT_TIMEOUT = timedelta(seconds=30)
RELEASE_WAIT = timedelta(seconds=30)
# only the idempotent read may be retried; every activity that changes the ledger or the files never is
NO_RETRY = RetryPolicy(maximum_attempts=1)
READ_RETRY = RetryPolicy(maximum_attempts=3, initial_interval=timedelta(seconds=1))

JOB_KEY = re.compile(r"^bj-[0-9a-f]{64}$")
_CASE = re.compile(r"^[a-z0-9]+(_[a-z0-9]+)*$")  # `<case>_demo` (V16) has one `_`
_RELEASE = re.compile(r"^[a-z0-9][a-z0-9_.:\-]{0,63}$")

BatchState = Literal["completed", "tolerance_exceeded", "cancelled", "failed", "stopped"]
PrepareStatus = Literal["ready", "final", "refused"]
ChunkStatus = Literal["committed", "done", "deferred", "cancel_requested", "interrupted", "failed"]
Holder = Literal["none", "training", "load_test"]
# a closed vocabulary; every value is at most three word-like tokens so the payload guard accepts it
BatchReason = Literal[
    "completed",
    "tolerance",
    "job_cancelled",
    "bad_request",
    "over_limit",
    "candidate_refused",
    "process_conflict",
    "job_mismatch",
    "in_progress",
    "integrity",
    "no_snapshot",
    "chunk_failed",
    "worker_lost",
    "workflow_cancelled",
    "kill_switch",
    "blocked",
    "activity_failed",
    "interrupted",
    "lost_owner",
    "not_final",
]
RESUMABLE_REASONS = frozenset({"worker_lost", "workflow_cancelled", "kill_switch"})
FINAL_REASONS = frozenset({"completed", "tolerance", "job_cancelled"})


def _not_wordlike(value: str) -> str:
    if len(word_tokens(value)) > 3:
        raise ValueError("identifier has word-like structure")
    return value


ReleaseRef = Annotated[
    str,
    StringConstraints(pattern=_RELEASE.pattern, max_length=64),
    AfterValidator(_not_wordlike),
]
"""A release id as a payload value: the identifier pattern of the contracts, at most 64 characters and three
word-like tokens (a longer, prose-like release id is refused: it would look like free text)."""

Count = Annotated[int, Field(ge=0, le=10**9)]


# ----------------------------------------------------------------------------- payloads


class BatchJobRequest(PayloadModel):
    """What a batch run is for. The IDENTITY (workflow id, conflict digest) is the case and the job key; the
    key already covers the input snapshot, candidate, release, chunking, Predictor, bundle, contract and code.
    `profile`, `attempt`, `heartbeat_s`, `defer_s`, `max_deferrals` and `request_id` are NOT identity."""

    case: CaseSafeId
    candidate: Digest
    snapshot: Digest  # the input snapshot: SHA-256 of the staged Parquet file
    job: Digest  # the job key `bj-<hex>` as `sha256:<hex>`
    chunk_size: Annotated[
        int, Field(ge=1, le=MAX_CHUNK_ROWS)
    ]  # rows per chunk (not `chunk_rows`: the guard bans `rows`)
    release_id: ReleaseRef | None = None
    profile: ProfileName = "lite"
    attempt: Annotated[int, Field(ge=1, le=1000)] = 1
    heartbeat_s: Annotated[int, Field(ge=2, le=600)] = 60
    defer_s: Annotated[int, Field(ge=1, le=600)] = 30  # wait between two asks while the compute lease is held
    max_deferrals: Annotated[int, Field(ge=1, le=1000)] = 120  # capped by the profile's limit
    request_id: SafeId | None = None


class ReleaseRequest(PayloadModel):
    job: BatchJobRequest
    reason: BatchReason


class JobFacts(PayloadModel):
    """The ledger's view of the job: counts and digests. `n_failed` is known once the job decided."""

    state: Literal["running", "failed", "completed", "tolerance_exceeded", "cancelled"]
    n_input: Count
    n_failed: Count | None = None
    chunks_total: Count
    chunks_committed: Count
    attempt: Annotated[int, Field(ge=1, le=10**6)]
    output_digest: Digest | None = None
    manifest_digest: Digest | None = None
    failed_digest: Digest | None = None


class PrepareResult(PayloadModel):
    status: PrepareStatus
    reason: BatchReason | None = None  # why a request was refused (status refused)
    note: Note = ""
    facts: JobFacts | None = None
    resumed: bool = False


class ChunkResult(PayloadModel):
    status: ChunkStatus
    reason: BatchReason | None = None
    index: Count | None = None
    remaining: Count = 0
    scored: Count = 0
    failed: Count = 0
    holder: Holder = "none"
    note: Note = ""
    facts: JobFacts | None = None


class StateResult(PayloadModel):
    """The ledger's state of the job (read only); `facts` is None when no such job exists."""

    facts: JobFacts | None = None


class FinishResult(PayloadModel):
    reason: BatchReason
    note: Note = ""
    facts: JobFacts | None = None


class BatchRunResult(PayloadModel):
    """The typed end of a run. `completed` is the only success; `coverage` is scored / input once the job
    decided. `chunks_reused` counts chunks an earlier attempt had committed (not scored again)."""

    workflow_id: WorkflowSafeId
    case: CaseSafeId
    request_digest: Digest
    attempt: Annotated[int, Field(ge=1, le=1000)]
    state: BatchState
    reason: BatchReason
    facts: JobFacts | None = None
    coverage: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] | None = None
    chunks_run: Count = 0
    chunks_reused: Count = 0
    deferrals: Count = 0
    resumed: bool = False


# ----------------------------------------------------------------------------- the identity (pure)


def job_digest(job_key: str) -> str:
    """`bj-<64 hex>` -> `sha256:<64 hex>` (the payload guard refuses a bare hex run)."""
    if not JOB_KEY.match(job_key):
        raise ValueError("not a batch job key (bj-<64 hex>)")
    return "sha256:" + job_key[3:]


def job_key_of(digest: str) -> str:
    if not is_digest(digest):
        raise ValueError("not a digest")
    return "bj-" + digest[len("sha256:") :]


def identity_doc(case: str, job: str) -> dict[str, Any]:
    """Exactly what makes two requests the same workflow: the case and the job key. Nothing else."""
    if not isinstance(case, str) or not _CASE.match(case) or len(case) > MAX_CASE_CHARS:
        raise ValueError("case must be 1 to 20 characters of [a-z0-9_]")
    if not is_digest(job):
        raise ValueError("job must be a sha256 digest")
    return {"schema": IDENTITY_SCHEMA, "case": case, "job": job}


def request_digest(req: BatchJobRequest) -> str:
    return str(digest_json(identity_doc(req.case, req.job)))


def workflow_id_for(case: str, job: str) -> str:
    """`batch-<case>-<10 digits>-<10 digits>-<9 digits>` from the job key (decimal groups: a hex run of 24 or
    more characters would be refused by the payload guard as secret-like)."""
    doc = digest_json(identity_doc(case, job))
    number = int(hashlib.sha256(doc.encode()).hexdigest()[: ID_HASH_BITS // 4], 16)
    digits = str(number).zfill(ID_DIGITS)
    groups: list[str] = []
    at = 0
    for width in ID_GROUPS:
        groups.append(digits[at : at + width])
        at += width
    return f"{ID_PREFIX}-{case}-" + "-".join(groups)


def workflow_id_of(req: BatchJobRequest) -> str:
    return workflow_id_for(req.case, req.job)


def owner_token_for(workflow_id: str) -> str:
    """The ledger owner token of every step of one workflow (32 hex): the activities of the workflow share it,
    so that they are one owner, while a CLI run or another workflow has another."""
    return hashlib.sha256(f"{OWNER_SCHEMA}:{workflow_id}".encode()).hexdigest()[:32]


# ----------------------------------------------------------------------------- the workflow


def activity_options(req: BatchJobRequest) -> dict[str, Any]:
    """Keyword arguments of the activities that change the ledger or the files: never retried, the profile's
    time limit, a heartbeat so that a lost worker is noticed, the workflow waits for the cancel path."""
    return {
        "start_to_close_timeout": timedelta(minutes=limits_for(req.profile).max_chunk_minutes),
        "heartbeat_timeout": timedelta(seconds=req.heartbeat_s),
        "retry_policy": NO_RETRY,
        "cancellation_type": workflow.ActivityCancellationType.WAIT_CANCELLATION_COMPLETED,
    }


@workflow.defn(name=WORKFLOW_NAME)
class BatchInferenceWorkflow:
    def __init__(self) -> None:
        self._progress = {"committed": 0, "total": 0}

    @workflow.query
    def progress(self) -> dict[str, int]:
        """Chunks committed and chunks in total, as of the last activity."""
        return dict(self._progress)

    @workflow.run
    async def run(self, req: BatchJobRequest) -> BatchRunResult:
        wid = workflow.info().workflow_id
        digest = request_digest(req)
        lim = limits_for(req.profile)
        counts = {"run": 0, "reused": 0, "deferrals": 0}
        facts: list[JobFacts] = []
        resumed = [False]

        def result(state: BatchState, reason: BatchReason) -> BatchRunResult:
            last = facts[-1] if facts else None
            coverage = None
            if last is not None and last.n_failed is not None and last.n_input > 0:
                coverage = (last.n_input - last.n_failed) / last.n_input
            return BatchRunResult(
                workflow_id=wid,
                case=req.case,
                request_digest=digest,
                attempt=req.attempt,
                state=state,
                reason=reason,
                facts=last,
                coverage=coverage,
                chunks_run=counts["run"],
                chunks_reused=counts["reused"],
                deferrals=counts["deferrals"],
                resumed=resumed[0],
            )

        async def stop_state() -> str:
            """`set`, `clear` or `unreadable` (the ledger cannot be read: unknown, fail safe)."""
            try:
                flag = await workflow.execute_activity(
                    CHECK_STOP,
                    result_type=bool,
                    start_to_close_timeout=SHORT_TIMEOUT,
                    retry_policy=READ_RETRY,
                )
            except ActivityError as exc:
                if isinstance(exc.cause, CancelledError):
                    raise
                return "unreadable"
            return "set" if flag else "clear"

        async def give_up(reason: BatchReason) -> None:
            """Release the job as resumable. Best effort: the next start takes it over in any case."""
            try:
                await workflow.execute_activity(
                    RELEASE,
                    ReleaseRequest(job=req, reason=reason),
                    result_type=bool,
                    start_to_close_timeout=SHORT_TIMEOUT,
                    schedule_to_start_timeout=RELEASE_WAIT,
                    retry_policy=NO_RETRY,
                )
            except ActivityError as exc:
                if isinstance(exc.cause, CancelledError):
                    raise

        async def read_state() -> JobFacts | None:
            """The job's state in the ledger (read only), None when it cannot be read."""
            try:
                state = await workflow.execute_activity(
                    JOB_STATE,
                    req,
                    result_type=StateResult,
                    start_to_close_timeout=SHORT_TIMEOUT,
                    schedule_to_start_timeout=RELEASE_WAIT,
                    retry_policy=READ_RETRY,
                )
                facts: JobFacts | None = state.facts
                return facts
            except ActivityError as exc:
                if isinstance(exc.cause, CancelledError):
                    raise
                return None

        def from_job(f: JobFacts, reason_if_failed: BatchReason) -> BatchRunResult:
            facts.append(f)
            if f.state == "completed":
                return result("completed", "completed")
            if f.state == "tolerance_exceeded":
                return result("tolerance_exceeded", "tolerance")
            if f.state == "cancelled":
                return result("cancelled", "job_cancelled")
            return result("failed", reason_if_failed)

        try:
            prep = await workflow.execute_activity(
                PREPARE, req, result_type=PrepareResult, **activity_options(req)
            )
            if prep.facts is not None:
                facts.append(prep.facts)
                self._progress = {"committed": prep.facts.chunks_committed, "total": prep.facts.chunks_total}
            resumed[0] = prep.resumed
            if prep.status == "refused":
                return result("failed", prep.reason or "bad_request")
            assert prep.facts is not None
            if prep.status == "final":
                counts["reused"] = prep.facts.chunks_committed  # a job an earlier attempt completed
                return from_job(prep.facts, "not_final")
            counts["reused"] = prep.facts.chunks_committed
            total = prep.facts.chunks_total
            while True:
                flag = await stop_state()
                if flag != "clear":
                    await give_up("kill_switch")
                    return result("stopped", "kill_switch")
                chunk = await workflow.execute_activity(
                    RUN_NEXT_CHUNK, req, result_type=ChunkResult, **activity_options(req)
                )
                if chunk.facts is not None:
                    facts.append(chunk.facts)
                if chunk.status == "committed":
                    counts["run"] += 1
                    self._progress = {
                        "committed": min(total, counts["reused"] + counts["run"]),
                        "total": total,
                    }
                    if counts["run"] > total:  # the ledger and the plan disagree: never loop
                        await give_up("integrity")
                        return result("failed", "integrity")
                    continue
                if chunk.status in ("done", "cancel_requested"):
                    break
                if chunk.status == "deferred":
                    counts["deferrals"] += 1
                    if counts["deferrals"] > min(req.max_deferrals, lim.max_deferrals):
                        await give_up("blocked")
                        return result("failed", "blocked")
                    await asyncio.sleep(req.defer_s)
                    continue
                if chunk.status == "failed":  # the activity gave the job up as failed (resumable)
                    return result("failed", chunk.reason or "chunk_failed")
                # interrupted: the chunk stopped between two sub-batches because the activity saw the kill
                # switch (or was asked to stop). Nothing of it was written.
                if await stop_state() != "clear":
                    await give_up("kill_switch")
                    return result("stopped", "kill_switch")
                await give_up("interrupted")
                return result("failed", "interrupted")
            fin = await workflow.execute_activity(
                FINISH, req, result_type=FinishResult, **activity_options(req)
            )
            if fin.facts is None:
                return result("failed", fin.reason)
            self._progress = {"committed": fin.facts.chunks_committed, "total": fin.facts.chunks_total}
            return from_job(fin.facts, fin.reason)
        except asyncio.CancelledError:
            return await self._after_cancel(give_up, stop_state, result, read_state, from_job)
        except ActivityError as exc:
            if isinstance(exc.cause, CancelledError):
                return await self._after_cancel(give_up, stop_state, result, read_state, from_job)
            # a heartbeat that stopped means the worker was lost (kill -9, a crash): resumable by a normal
            # start, the next claim takes the job over; any other failure needs a decision
            if isinstance(exc.cause, TemporalTimeout) and exc.cause.type == TimeoutType.HEARTBEAT:
                return result("failed", "worker_lost")
            await give_up("activity_failed")
            return result("failed", "activity_failed")

    async def _after_cancel(
        self,
        give_up: Any,
        stop_state: Any,
        result: Callable[[BatchState, BatchReason], BatchRunResult],
        read_state: Any,
        from_job: Callable[[JobFacts, BatchReason], BatchRunResult],
    ) -> BatchRunResult:
        """The run was cancelled (the workflow was cancelled, the worker shut down gracefully). The chunk
        that ran was stopped by the activity's cancel path (WAIT_CANCELLATION_COMPLETED): nothing of it was
        written. FIRST read what the ledger says: a `finish` that was running when the cancel arrived is not
        interrupted and may have completed and published the job, and that is then the true end (reported as
        such, never as cancelled). Otherwise give the job up as resumable; a set (or unreadable) kill switch
        makes it `stopped`."""
        facts = await read_state()
        if facts is not None and facts.state in ("completed", "tolerance_exceeded", "cancelled"):
            return from_job(facts, "not_final")
        await give_up("workflow_cancelled")
        state = await stop_state()
        if state != "clear":
            return result("stopped", "kill_switch")
        return result("cancelled", "workflow_cancelled")


# ----------------------------------------------------------------------------- client side: start


class BatchConflict(RuntimeError):
    """The id exists with a different identity (HTTP 409 semantics). Nothing was started."""

    code = "request_conflict"
    http_status = 409


@dataclass(frozen=True)
class StartOutcome:
    """`disposition`: started (a new workflow), existing_running (same id and identity, still running),
    existing_finished (it ended with a final job state: completed, tolerance_exceeded or a cancelled job; not
    run again), existing_failed (it ended without a final state and needs a decision: `state`/`reason` say
    how; pass `retry_failed=True` to start a new attempt), resumed (a stopped, workflow-cancelled or
    worker-lost run continues as a new run with a higher attempt)."""

    workflow_id: str
    run_id: str
    request_digest: str
    attempt: int
    disposition: Literal["started", "existing_running", "existing_finished", "existing_failed", "resumed"]
    state: str | None = None
    reason: str | None = None


async def _describe(handle: WorkflowHandle[Any, Any]) -> Any | None:
    try:
        return await handle.describe()
    except RPCError as exc:
        if exc.status == RPCStatusCode.NOT_FOUND:
            return None
        raise


async def memo_of(client: Client, workflow_id: str, run_id: str | None = None) -> dict[str, Any]:
    desc = await _describe(client.get_workflow_handle(workflow_id, run_id=run_id))
    if desc is None:
        return {}
    return dict(await desc.memo())


async def start_batch_workflow(
    client: Client,
    request: BatchJobRequest,
    *,
    workflow_id: str | None = None,
    task_queue: str = TASK_QUEUE,
    retry_failed: bool = False,
) -> StartOutcome:
    """Start the batch workflow once per id. See the module docstring and `StartOutcome`.

    The id is derived from the job key, so another identity under the same id can only be a forged or
    colliding start (an explicit `workflow_id`, a hash collision, a tampered memo): it raises `BatchConflict`,
    as does an id whose run has no digest at all and a start that lost a race to a different identity."""
    wid = workflow_id or workflow_id_of(request)
    digest = request_digest(request)
    attempt = request.attempt
    disposition: Literal["started", "resumed"] = "started"
    handle = client.get_workflow_handle(wid, result_type=BatchRunResult)
    desc = await _describe(handle)
    if desc is not None:
        memo = dict(await desc.memo())
        if memo.get(MEMO_DIGEST) != digest:
            raise BatchConflict("the workflow id exists with a different identity")
        previous = memo.get(MEMO_ATTEMPT)
        previous_attempt = previous if isinstance(previous, int) and not isinstance(previous, bool) else 1
        if desc.status == WorkflowExecutionStatus.RUNNING:
            return StartOutcome(wid, desc.run_id, digest, previous_attempt, "existing_running")
        prior: BatchRunResult | None = None
        if desc.status == WorkflowExecutionStatus.COMPLETED:
            prior = await handle.result(follow_runs=False)
        if prior is not None and prior.reason in FINAL_REASONS:
            return StartOutcome(
                wid, desc.run_id, digest, previous_attempt, "existing_finished", prior.state, prior.reason
            )
        resumable = desc.status == WorkflowExecutionStatus.CANCELED or (
            prior is not None and prior.reason in RESUMABLE_REASONS
        )
        if not resumable and not retry_failed:
            state = prior.state if prior is not None else str(desc.status.name).lower()
            reason = prior.reason if prior is not None else None
            return StartOutcome(wid, desc.run_id, digest, previous_attempt, "existing_failed", state, reason)
        attempt = max(request.attempt, previous_attempt + 1)
        disposition = "resumed"
    started = await client.start_workflow(
        WORKFLOW_NAME,
        request.model_copy(update={"attempt": attempt}),
        id=wid,
        task_queue=task_queue,
        memo={MEMO_DIGEST: digest, MEMO_ATTEMPT: attempt, MEMO_CASE: request.case},
        id_conflict_policy=WorkflowIDConflictPolicy.USE_EXISTING,
        id_reuse_policy=WorkflowIDReusePolicy.ALLOW_DUPLICATE,
    )
    actual = await memo_of(client, wid, started.result_run_id)
    if actual.get(MEMO_DIGEST) != digest:
        raise BatchConflict("the workflow id was taken by a different request")
    return StartOutcome(wid, started.result_run_id or "", digest, attempt, disposition)


__all__ = [
    "CHECK_STOP",
    "FINISH",
    "ID_PREFIX",
    "JOB_STATE",
    "PREPARE",
    "RELEASE",
    "RUN_NEXT_CHUNK",
    "TASK_QUEUE",
    "WORKFLOW_NAME",
    "BatchConflict",
    "BatchInferenceWorkflow",
    "BatchJobRequest",
    "BatchRunResult",
    "ChunkResult",
    "FinishResult",
    "JobFacts",
    "PrepareResult",
    "ReleaseRequest",
    "StartOutcome",
    "StateResult",
    "activity_options",
    "identity_doc",
    "job_digest",
    "job_key_of",
    "memo_of",
    "owner_token_for",
    "request_digest",
    "start_batch_workflow",
    "workflow_id_for",
    "workflow_id_of",
]
