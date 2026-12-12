"""`InferenceJobWorkflow`: an asynchronous inference job as a Temporal workflow (V04, ADR-0068 decision 10,
ADR-0070 D, docs/design/16-serving-backends.md section 4).

The API (`serving/app.py`, `serving/jobs.py`) accepts a job, stores it in the job ledger (SQLite, the
source of truth) and starts this workflow. The workflow only orders; the activities touch the project:

    run     claim the job in the ledger, check the kill switch, wait while a training holds the compute lease,
            check the candidate, read the stored input and POST it to the ROUTER (`/v1/{case}/predict`), then
            store the answer in the ledger (state `succeeded`) or the failure (state `failed`)
    settle  end a job whose `run` ended abnormally (the worker was lost, the activity timed out, the workflow
            was cancelled) so that no job stays `running` without an execution

Why through the router. The router is the one place that applies the release, the A/B assignment and the
durable prediction record (07-serving): the job's request is an ordinary prediction request with an
`Idempotency-Key` derived from the job id. The worker behind the router reserves the key and the release
BEFORE it predicts and records the prediction BEFORE it answers (503 `record_unavailable` when it cannot),
so a job never produces a success that was not recorded. No process is started for a job: with one request
per job, at most the two serving slots (Blue and Green) exist, and nothing here loads a model.

One job, one release. A job is ONE routed request (at most `info.max_batch` records, see `JobLimits`). The
worker reserves the key for the release that was routed; a resend of the same key (a retry after a lost
answer, a restarted worker) is sent by the router to the retained worker of that release or answered from
the stored body, never to another release, and a worker of another release refuses it (409
`release_mismatch`). So a job completes in the release it was first routed to, also across a Blue/Green
switch; if that release cannot answer any more the job FAILS (`upstream_unavailable` after the attempts),
it is never moved. The release and the candidate that answered are in the job's record.

No raw data in the history. Payloads carry the job id, the case, small numbers and closed reason codes
(`PayloadModel`, the J02 guard on encode and decode). The records, the predictions and the release/candidate
ids stay in the ledger and its files. Failures reach the history as a reason code only.

Retries. The inference request is idempotent by construction (the key), unlike a training stage, so the `run`
activity may be retried by Temporal: a transient answer (router or worker not ready, overloaded, unreachable,
`record_unavailable`, a timeout, a request still in progress) raises a retryable error up to `attempts`; the
last attempt ends the job `failed` with the reason and the HTTP status (503 for `record_unavailable`).
Everything else (422, 409, 413, a failing predictor) is final at once. A worker that dies mid-attempt stops
heartbeating: Temporal retries the activity on the next worker, which repeats the same key (the prediction is
replayed or resumed, never duplicated). If no worker comes back, the ledger's deadline expires the job
(`expired`, reason `deadline`) and `JobService.recover` fails or restarts what is left after a restart.

Cancel is final. `DELETE /v1/jobs/{id}` sets `cancelled` in the ledger first; a `run` that finishes later
finds the job no longer `running` and its result is discarded. The workflow is cancelled on top of that
(best effort).

Resources. The activities are registered on the pipeline queue (`worker.build_worker`), whose ONE activity
slot a training stage and a batch chunk share: a job attempt never runs at the same time as a stage of
this worker. A training that runs outside the workflow holds the compute lease (`runtime.exclusive`); the
job does not take the lease (it would refuse a training start) but WAITS while a live `training` holder
exists, up to `training_wait_s`, and then fails `training_active` (explicit, never a silent hang)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import sqlite3
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field
from temporalio import activity, workflow
from temporalio.common import RetryPolicy, WorkflowIDConflictPolicy, WorkflowIDReusePolicy
from temporalio.exceptions import (
    ActivityError,
    ApplicationError,
    CancelledError,
    TimeoutType,
    WorkflowAlreadyStartedError,
)
from temporalio.exceptions import TimeoutError as TemporalTimeout
from temporalio.service import RPCError, RPCStatusCode
from temporalio.worker import Worker

with workflow.unsafe.imports_passed_through():
    import httpx
    from temporalio.client import Client, WorkflowExecutionStatus

    from mlops_factory.canonical import is_digest
    from mlops_factory.orchestration.ledger import read_kill_switch
    from mlops_factory.orchestration.payloads import (
        CaseSafeId,
        PayloadModel,
        SafeId,
        guarded_data_converter,
    )
    from mlops_factory.paths import FactoryPaths
    from mlops_factory.runtime import exclusive
    from mlops_factory.serving.jobs import (
        FINAL,
        ActorTokenAuthenticator,
        InputLost,
        JobAuthenticator,
        JobLimits,
        JobReason,
        JobRecord,
        JobService,
        JobStore,
    )

WORKFLOW_NAME = "factory.inference.job"
RUN = "factory.inference.run"
SETTLE = "factory.inference.settle"
TASK_QUEUE = "factory-pipelines"  # the pipeline worker's queue: ONE activity slot, shared with the stages
WORKFLOW_ID_PREFIX = "inference"
DEFAULT_ROUTER_URL = "http://127.0.0.1:8000"
MAX_CONCURRENT_ACTIVITIES = 1
HEARTBEAT_FLUSH = timedelta(seconds=2)
SHORT_TIMEOUT = timedelta(seconds=30)
SETTLE_RETRY = RetryPolicy(maximum_attempts=3, initial_interval=timedelta(seconds=1))
KEY_PREFIX = "job-"
_RELEASE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:\-]{0,127}")
_ERROR_CODE = re.compile(r"[a-z][a-z0-9_]{0,63}")

Final = Literal["succeeded", "failed", "cancelled", "expired"]


# ----------------------------------------------------------------------------- payloads


class InferenceJobRequest(PayloadModel):
    """What the workflow needs: which job, in which case, and the time limits. Nothing of the input."""

    job: SafeId
    case: CaseSafeId
    attempts: Annotated[int, Field(ge=1, le=10)] = 4  # attempts of `run` (a lost worker uses one)
    deadline_s: Annotated[int, Field(ge=10, le=86_400)] = 900  # all attempts together
    attempt_s: Annotated[int, Field(ge=5, le=3_600)] = 180  # one attempt, with the training wait
    heartbeat_s: Annotated[int, Field(ge=2, le=300)] = 30
    backoff_s: Annotated[int, Field(ge=1, le=300)] = 2
    request_id: SafeId | None = None


class RunOutcome(PayloadModel):
    """The end of a job as the ledger holds it (a closed state and reason; the result stays in the ledger)."""

    job: SafeId
    state: Final
    reason: JobReason
    http_status: Annotated[int, Field(ge=100, le=599)] | None = None
    attempt: Annotated[int, Field(ge=0, le=1_000)] = 0


class SettleRequest(PayloadModel):
    job: SafeId
    how: Literal["cancelled", "failed"]
    reason: JobReason


class InferenceHeartbeat(PayloadModel):
    elapsed_s: Annotated[int, Field(ge=0, le=10**7)]


# ----------------------------------------------------------------------------- the identity (pure)


def workflow_id_for(job_id: str) -> str:
    """`inference-<job id>`: one workflow per job, so a repeated start finds the same one."""
    return f"{WORKFLOW_ID_PREFIX}-{job_id}"


def idempotency_key_for(job_id: str) -> str:
    """The `Idempotency-Key` of the job's routed request: the same for every attempt of the job."""
    return f"{KEY_PREFIX}{job_id}"


def run_options(req: InferenceJobRequest) -> dict[str, Any]:
    """Options of the `run` activity: retries only for transient answers (the request is idempotent), a
    heartbeat so that a lost worker is noticed, and the workflow waits for the cancel path to finish."""
    return {
        "start_to_close_timeout": timedelta(seconds=req.attempt_s),
        "schedule_to_close_timeout": timedelta(seconds=req.deadline_s),
        "heartbeat_timeout": timedelta(seconds=req.heartbeat_s),
        "retry_policy": RetryPolicy(
            maximum_attempts=req.attempts,
            initial_interval=timedelta(seconds=req.backoff_s),
            backoff_coefficient=2.0,
            maximum_interval=timedelta(seconds=max(req.backoff_s, 30)),
        ),
        "cancellation_type": workflow.ActivityCancellationType.WAIT_CANCELLATION_COMPLETED,
    }


def _reason_of(exc: ActivityError) -> JobReason:
    cause = exc.cause
    if isinstance(cause, TemporalTimeout):
        return "worker_lost" if cause.type == TimeoutType.HEARTBEAT else "timeout"
    return "activity_failed"


# ----------------------------------------------------------------------------- the workflow


@workflow.defn(name=WORKFLOW_NAME)
class InferenceJobWorkflow:
    @workflow.run
    async def run(self, req: InferenceJobRequest) -> RunOutcome:
        try:
            outcome: RunOutcome = await workflow.execute_activity(
                RUN, req, result_type=RunOutcome, **run_options(req)
            )
            return outcome
        except asyncio.CancelledError:
            return await self._settle(req, "cancelled", "workflow_cancelled")
        except ActivityError as exc:
            if isinstance(exc.cause, CancelledError):
                return await self._settle(req, "cancelled", "workflow_cancelled")
            return await self._settle(req, "failed", _reason_of(exc))

    async def _settle(
        self, req: InferenceJobRequest, how: Literal["cancelled", "failed"], reason: JobReason
    ) -> RunOutcome:
        """End the job in the ledger if it is not final (idempotent; the activity reports the final state)."""
        outcome: RunOutcome = await workflow.execute_activity(
            SETTLE,
            SettleRequest(job=req.job, how=how, reason=reason),
            result_type=RunOutcome,
            start_to_close_timeout=SHORT_TIMEOUT,
            retry_policy=SETTLE_RETRY,
        )
        return outcome


# ----------------------------------------------------------------------------- classification (pure)


_TRANSIENT_UPSTREAM = frozenset(
    {
        "not_ready",
        "overloaded",
        "upstream_unavailable",
        "upstream_unidentified",
        "upstream_mismatch",
        "reserved_release_unavailable",
        "experiment_unavailable",
        "request_in_progress",
    }
)


def classify(status: int | None, code: str | None) -> tuple[Literal["ok", "transient", "fatal"], JobReason]:
    """How an answer of the router counts: `ok` (a recorded prediction), `transient` (retry the same key) or
    `fatal` (the job fails now), with the job's reason. `status` None: no answer at all (transport error)."""
    if status is None:
        return "transient", "upstream_unavailable"
    if status == 200:
        return "ok", "completed"
    if code == "record_unavailable":
        return "transient", "record_unavailable"
    if code in ("timeout", "upstream_timeout") or status == 504:
        return "transient", "timeout"
    if code in _TRANSIENT_UPSTREAM or status in (502, 503):
        return "transient", "upstream_unavailable"
    if code == "release_mismatch":
        return "fatal", "release_mismatch"
    if code in ("invalid_input", "mixed_subjects", "unknown_subject", "invalid_subject") or status == 422:
        return "fatal", "invalid_input"
    if status == 413:
        return "fatal", "too_large"
    if status >= 500:
        return "fatal", "predict_failed"
    return "fatal", "upstream_refused"


def error_code_of(content: bytes) -> str | None:
    """The `error` code of a router/worker error body (our own JSON), never any other text."""
    if len(content) > 65_536:
        return None
    try:
        code = json.loads(content).get("error")
    except (ValueError, AttributeError):
        return None
    return code if isinstance(code, str) and _ERROR_CODE.fullmatch(code) else None


# ----------------------------------------------------------------------------- the activities


@dataclass
class Probe:
    """Test seam: called with the step (`claimed`, `answered`) and the attempt number, in the activity.
    Production leaves it unset."""

    before: Callable[[str, int], None] | None = None


class InferenceActivities:
    """Holds what must not travel in a payload (the project root, the router address) and exposes the
    activities."""

    def __init__(
        self,
        root: Path,
        *,
        router_url: str | Mapping[str, str] = DEFAULT_ROUTER_URL,
        store: JobStore | None = None,
        limits: JobLimits | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        probe: Probe | None = None,
        verify: Callable[[str], object] | None = None,
        recorded: Callable[[str], tuple[str, str, str] | None] | None = None,
        verify_ttl_s: float = 30.0,
        training_wait_s: float = 60.0,
        poll_s: float = 1.0,
        request_timeout_s: float = 30.0,
    ) -> None:
        from mlops_factory.runtime.router import loopback_upstream

        self.root = root
        self.paths = FactoryPaths(root)
        urls = {"*": router_url} if isinstance(router_url, str) else dict(router_url)
        self.router_urls = {case: loopback_upstream(url) for case, url in urls.items()}
        self._store = store
        self._limits = limits
        self.transport = transport
        self.probe = probe or Probe()
        self.verify = verify or self._verify_bundle
        self.recorded = recorded or self._lookup_record
        self.verify_ttl_s = verify_ttl_s
        self.training_wait_s = training_wait_s
        self.poll_s = poll_s
        self.request_timeout_s = request_timeout_s
        self._verified_at: dict[str, float] = {}

    # -------------------------------------------------------------- helpers

    @property
    def store(self) -> JobStore:
        """The job ledger, opened on first use: a pipeline worker that never runs a job creates nothing."""
        if self._store is None:
            self._store = JobStore.open(self.paths, limits=self._limits)
        return self._store

    def _verify_bundle(self, candidate: str) -> object:
        from mlops_factory.serving.loader import verified_bundle

        return verified_bundle(self.paths, candidate)

    def _lookup_record(self, key: str) -> tuple[str, str, str] | None:
        """`(state, release id, candidate)` of the prediction record of an Idempotency-Key, read only from the
        control ledger (`prediction_requests`, S02), or None. An unreadable ledger raises (a retry)."""
        db = self.paths.control_db
        if not db.exists():
            return None
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5.0)
        try:
            try:
                row = conn.execute(
                    "SELECT state, release_id, candidate FROM prediction_requests WHERE idempotency_key=?",
                    (key,),
                ).fetchone()
            except sqlite3.OperationalError as exc:
                if "no such table" in str(exc):
                    return None
                raise
        finally:
            conn.close()
        return None if row is None else (str(row[0]), str(row[1]), str(row[2]))

    async def _candidate_ok(self, candidate: str) -> bool:
        """The candidate's frozen bundle re-verifies (R02), cached for `verify_ttl_s`. A candidate that does
        not verify is never served for a job."""
        now = time.monotonic()
        seen = self._verified_at.get(candidate)
        if seen is not None and now - seen < self.verify_ttl_s:
            return True
        try:
            await asyncio.to_thread(self.verify, candidate)
        except Exception:  # noqa: BLE001 - any verification failure refuses; nothing is logged but the verdict
            self._verified_at.pop(candidate, None)
            return False
        self._verified_at[candidate] = now
        return True

    def _route_candidate(self, case: str) -> str | None:
        from mlops_factory.runtime.router import RouteError, read_route

        try:
            doc = read_route(self.paths, case)
        except (RouteError, ValueError):
            return None
        return None if doc is None else str(doc.candidate)

    def _router_for(self, case: str) -> str | None:
        return self.router_urls.get(case) or self.router_urls.get("*")

    async def _current(self, job_id: str) -> RunOutcome:
        """The job as the ledger holds it now, as a typed outcome (a job that is not final is `failed`)."""
        rec = await asyncio.to_thread(self.store.peek, job_id)
        if rec is None or rec.state not in FINAL:
            return RunOutcome(job=job_id, state="failed", reason="activity_failed")
        reason: JobReason = rec.reason or "already_final"  # type: ignore[assignment]  # ty: ignore[invalid-assignment]
        return RunOutcome(
            job=job_id,
            state=rec.state,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
            reason=reason,
            http_status=rec.http_status,
            attempt=rec.attempt,
        )

    async def _end(self, job: JobRecord, reason: JobReason, http_status: int | None) -> RunOutcome:
        await asyncio.to_thread(self.store.finish_failure, job.job_id, reason, http_status)
        return await self._current(job.job_id)

    async def _training_busy(self) -> bool:
        """Wait while a live training holds the compute lease (heartbeats go on meanwhile); True when it still
        does after `training_wait_s`."""
        deadline = time.monotonic() + self.training_wait_s
        while True:
            holder = await asyncio.to_thread(exclusive.current_holder, self.paths)
            if holder is None or holder.kind != "training":
                return False
            if time.monotonic() >= deadline:
                return True
            await asyncio.sleep(self.poll_s)

    # -------------------------------------------------------------- the attempt

    async def _attempt(self, job: JobRecord, req: InferenceJobRequest, last: bool) -> RunOutcome:
        try:
            stopped = await asyncio.to_thread(read_kill_switch, self.root)
        except sqlite3.Error:
            stopped = True  # unknown is treated as set (fail safe)
        if stopped:
            return await self._end(job, "kill_switch", 503)
        if await self._training_busy():
            return await self._end(job, "training_active", 503)
        route_candidate = await asyncio.to_thread(self._route_candidate, job.case)
        if route_candidate is not None and not await self._candidate_ok(route_candidate):
            return await self._end(job, "candidate_unverified", 503)
        router = self._router_for(job.case)
        if router is None:
            return await self._end(job, "upstream_unavailable", 503)
        try:
            records = await asyncio.to_thread(self.store.read_input, job)
        except InputLost:
            return await self._end(job, "input_lost", 500)
        body = json.dumps(
            {"records": records}, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Idempotency-Key": idempotency_key_for(job.job_id),
            "X-Request-ID": f"{KEY_PREFIX}{job.job_id}-a{job.attempt}",
        }
        status: int | None = None
        response: httpx.Response | None = None
        try:
            async with httpx.AsyncClient(
                trust_env=False,  # never a proxy: the router is loopback
                timeout=httpx.Timeout(self.request_timeout_s, connect=2.0),
                transport=self.transport,
                follow_redirects=False,
            ) as client:
                response = await client.post(f"{router}/v1/{job.case}/predict", content=body, headers=headers)
            status = response.status_code
        except httpx.HTTPError:
            response = None
        if self.probe.before is not None:
            self.probe.before("answered", job.attempt)
        code = error_code_of(response.content) if response is not None and status != 200 else None
        kind, reason = classify(status, code)
        if kind == "ok" and response is not None:
            return await self._accept(job, response)
        if kind == "transient":
            if not last:
                await asyncio.to_thread(self.store.note_attempt_failed, job.job_id, reason, status)
                raise ApplicationError("transient", type="StageFailure")
            return await self._end(job, reason, status if status is not None else 503)
        return await self._end(job, reason, status)

    async def _accept(self, job: JobRecord, response: httpx.Response) -> RunOutcome:
        """A 200 of the router is a recorded prediction. It is stored for the owner only if the answer is what
        a recorded prediction looks like and names a verified candidate; the store refuses it if the job was
        cancelled or expired meanwhile."""
        release = response.headers.get("x-factory-release")
        if release is None or not _RELEASE.fullmatch(release):
            return await self._end(job, "bad_answer", 502)
        # The router checked that its upstream answered as the worker of the routed release and candidate
        # (`upstream_mismatch` otherwise) and does not pass the candidate header on: the candidate is the one
        # the answer's own body names.
        try:
            doc = json.loads(response.content)
            candidate = doc["candidate"]
            predictions = doc["predictions"]
            ok = (
                is_digest(candidate)
                and isinstance(predictions, list)
                and len(predictions) == job.n_records
                and all(isinstance(p, dict) for p in predictions)
            )
            version = doc.get("model_version")
        except (ValueError, KeyError, TypeError, AttributeError):
            ok, version, candidate = False, None, ""
        if not ok or isinstance(version, bool) or not (version is None or isinstance(version, int)):
            return await self._end(job, "bad_answer", 502)
        if not await self._candidate_ok(candidate):
            return await self._end(job, "candidate_unverified", 503)
        # a 200 alone is not enough: the prediction record of the job's key must exist (state ok) for this
        # very release and candidate, read from the ledger the worker wrote it to before it answered
        found = await asyncio.to_thread(self.recorded, idempotency_key_for(job.job_id))
        if found != ("ok", release, candidate):
            return await self._end(job, "record_missing", 502)
        await asyncio.to_thread(
            self.store.finish_success,
            job.job_id,
            response.content,
            release_id=release,
            candidate=candidate,
            model_version=version,
        )
        return await self._current(job.job_id)

    async def _with_heartbeat(
        self, req: InferenceJobRequest, make: Callable[[], Awaitable[RunOutcome]]
    ) -> RunOutcome:
        """Run the attempt and heartbeat while it runs (a worker that dies stops heartbeating). On
        cancellation the attempt is cancelled (the request is dropped) and waited for, then the cancel is
        re-raised."""
        task = asyncio.ensure_future(make())
        interval = max(0.2, req.heartbeat_s / 3)
        started = time.monotonic()
        try:
            while True:
                done, _ = await asyncio.wait({task}, timeout=interval)
                if done:
                    return task.result()
                activity.heartbeat(InferenceHeartbeat(elapsed_s=int(time.monotonic() - started)))
        except asyncio.CancelledError:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
            raise

    # -------------------------------------------------------------- the activities

    @activity.defn(name=RUN)
    async def run(self, req: InferenceJobRequest) -> RunOutcome:
        attempt = activity.info().attempt
        job = await asyncio.to_thread(self.store.claim_run, req.job)
        if job is None:  # final already (cancelled, expired, done by an earlier attempt)
            return await self._current(req.job)
        if self.probe.before is not None:
            self.probe.before("claimed", attempt)
        if job.case != req.case:
            return await self._end(job, "upstream_refused", 409)
        return await self._with_heartbeat(req, lambda: self._attempt(job, req, attempt >= req.attempts))

    @activity.defn(name=SETTLE)
    async def settle(self, req: SettleRequest) -> RunOutcome:
        if req.how == "cancelled":
            await asyncio.to_thread(self.store.system_cancel, req.job, req.reason)
        else:
            await asyncio.to_thread(self.store.finish_failure, req.job, req.reason, 503)
        return await self._current(req.job)


def activity_list(acts: InferenceActivities) -> list[Any]:
    return [acts.run, acts.settle]


def inference_registrations(root: Path, **kw: Any) -> tuple[list[Any], list[Any]]:
    """`(workflows, activities)` to add to a worker (`worker.build_worker` registers them on the pipeline
    queue, whose ONE activity slot a stage and a batch chunk share)."""
    acts = InferenceActivities(root, **kw)
    return [InferenceJobWorkflow], activity_list(acts)


def build_inference_worker(
    client: Client,
    root: Path,
    *,
    task_queue: str = TASK_QUEUE,
    activities: InferenceActivities | None = None,
) -> Worker:
    """A worker for the job workflow alone (tests, a dedicated worker): one activity slot, the heartbeat flush
    of the pipeline worker, so a cancel reaches a running attempt within seconds."""
    acts = activities or InferenceActivities(root)
    return Worker(
        client,
        task_queue=task_queue,
        workflows=[InferenceJobWorkflow],
        activities=activity_list(acts),
        max_concurrent_activities=MAX_CONCURRENT_ACTIVITIES,
        max_concurrent_workflow_tasks=4,
        max_concurrent_workflow_task_polls=2,
        max_concurrent_activity_task_polls=1,
        graceful_shutdown_timeout=timedelta(seconds=5),
        max_heartbeat_throttle_interval=HEARTBEAT_FLUSH,
        default_heartbeat_throttle_interval=HEARTBEAT_FLUSH,
    )


# ----------------------------------------------------------------------------- client side: the submitter


@dataclass(frozen=True)
class InferenceSettings:
    """The time limits a job is started with (the workflow's request carries them; they are not identity)."""

    attempts: int = 4
    attempt_s: int = 180
    heartbeat_s: int = 30
    backoff_s: int = 2


def request_of(job: JobRecord, settings: InferenceSettings, now: float) -> InferenceJobRequest:
    """The workflow request of a job: its remaining time to the deadline bounds all attempts."""
    remaining = int(job.deadline_epoch - now) + 1
    return InferenceJobRequest(
        job=job.job_id,
        case=job.case,
        attempts=settings.attempts,
        deadline_s=max(10, min(86_400, remaining)),
        attempt_s=settings.attempt_s,
        heartbeat_s=settings.heartbeat_s,
        backoff_s=settings.backoff_s,
    )


class TemporalSubmitter:
    """`serving.jobs.JobSubmitter` on a Temporal client (connected lazily, reconnected after an error)."""

    def __init__(
        self,
        address: str | Callable[[], str],
        *,
        task_queue: str = TASK_QUEUE,
        settings: InferenceSettings | None = None,
        client: Client | None = None,
        clock: Callable[[], float] = time.time,
        connect_timeout_s: float = 5.0,
    ) -> None:
        self._address = address
        self.task_queue = task_queue
        self.settings = settings or InferenceSettings()
        self._client = client
        self._clock = clock
        self._connect_timeout_s = connect_timeout_s
        self._lock: asyncio.Lock | None = None  # created in the loop that uses it

    async def _get(self) -> Client:
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            if self._client is None:
                address = self._address if isinstance(self._address, str) else self._address()
                self._client = await asyncio.wait_for(connect(address), self._connect_timeout_s)
            return self._client

    def _reset(self) -> None:
        self._client = None

    async def start(self, job: JobRecord) -> str:
        wid = workflow_id_for(job.job_id)
        client = await self._get()
        try:
            await client.start_workflow(
                WORKFLOW_NAME,
                request_of(job, self.settings, self._clock()),
                id=wid,
                task_queue=self.task_queue,
                memo={"case": job.case},
                id_conflict_policy=WorkflowIDConflictPolicy.USE_EXISTING,
                id_reuse_policy=WorkflowIDReusePolicy.REJECT_DUPLICATE,
            )
        except WorkflowAlreadyStartedError:
            pass  # this job's workflow exists (running or ended): started once per job
        except RPCError:
            self._reset()
            raise
        return wid

    async def cancel(self, job: JobRecord) -> None:
        client = await self._get()
        try:
            await client.get_workflow_handle(workflow_id_for(job.job_id)).cancel()
        except RPCError as exc:
            if exc.status != RPCStatusCode.NOT_FOUND:
                self._reset()
                raise

    async def state(self, job: JobRecord) -> Literal["running", "closed", "absent"]:
        client = await self._get()
        try:
            desc = await client.get_workflow_handle(workflow_id_for(job.job_id)).describe()
        except RPCError as exc:
            if exc.status == RPCStatusCode.NOT_FOUND:
                return "absent"
            self._reset()
            raise
        return "running" if desc.status == WorkflowExecutionStatus.RUNNING else "closed"


async def connect(address: str) -> Client:
    """A client with the guarded data converter. Loopback never goes through a proxy."""
    import os

    from mlops_factory.tracking.env import merge_no_proxy

    for var in ("no_proxy", "NO_PROXY"):
        os.environ[var] = merge_no_proxy(os.environ.get(var))
    return await Client.connect(address, data_converter=guarded_data_converter())


def build_job_service(
    paths: FactoryPaths,
    *,
    address: str | Callable[[], str] | None = None,
    limits: JobLimits | None = None,
    settings: InferenceSettings | None = None,
    authenticator: JobAuthenticator | None = None,
    submitter: TemporalSubmitter | None = None,
) -> JobService:
    """The job service of a project: its job ledger, the Temporal submitter (the supervised dev server's
    address unless given) and the actor-token authenticator. `serving.app.create_app(jobs=...)` mounts it."""

    def server_address() -> str:
        from mlops_factory.orchestration.worker import server_address as resolve

        return resolve(paths.factory)

    store = JobStore.open(paths, limits=limits)
    return JobService(
        store,
        submitter or TemporalSubmitter(address or server_address, settings=settings),
        authenticator or ActorTokenAuthenticator(paths),
    )


__all__ = [
    "MAX_CONCURRENT_ACTIVITIES",
    "RUN",
    "SETTLE",
    "TASK_QUEUE",
    "WORKFLOW_NAME",
    "InferenceActivities",
    "InferenceHeartbeat",
    "InferenceJobRequest",
    "InferenceJobWorkflow",
    "InferenceSettings",
    "Probe",
    "RunOutcome",
    "SettleRequest",
    "TemporalSubmitter",
    "activity_list",
    "build_inference_worker",
    "build_job_service",
    "classify",
    "connect",
    "error_code_of",
    "idempotency_key_for",
    "inference_registrations",
    "request_of",
    "run_options",
    "workflow_id_for",
]
