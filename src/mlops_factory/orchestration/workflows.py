"""`CasePipelineWorkflow`: the deterministic interpreter of a case's pipeline spec (J03, ADR-0068).

This module is imported INSIDE the Temporal workflow sandbox, so it holds only what is safe there:
the payload models, the workflow, the pure functions of the idempotency key, and the client-side start
helper (never called from workflow code). `tests/unit/test_j03_workflows.py` parses this file and fails
on `time`, `datetime.now`, `random`, `os`, `open`, `uuid`, `subprocess`, sockets and HTTP clients.
Everything that touches the project (spec, ledger, files, processes) lives in activities
(`activities.py`, and the ledger activities in `worker.py`, which use `ledger.py`); the workflow only orders
them.

What the workflow does
1. `load_plan` (activity): the spec's stage names and edges as data. The workflow runs a topological
   order of its own over `depends_on` (declaration order among the ready stages), so a stage added to
   the spec adds no workflow code.
2. Before EVERY stage, `check_kill_switch` (activity, a ledger flag read). A set switch ends the run as
   `stopped` (never `succeeded`): the remaining stages stay `pending`.
3. One stage at a time (a training is never concurrent with anything), each with `run_stage` and
   `stage_activity_options()`: `maximum_attempts=1`, the profile's timeouts,
   `WAIT_CANCELLATION_COMPLETED`. A `hit` is recorded as a cache hit (`trained` is false, it is
   never a new training). A failed or cancelled stage ends the run with a typed result; nothing is
   retried here (a retry is the controller's decision, state-machines.md).
4. Each outcome is mirrored into the ledger by `record_outcome` (idempotent: a re-delivery does not
   record twice). The ledger stays the source of truth for budget, approval and state; this workflow
   is execution history.
5. Cancellation (`factory stop` through the worker's bridge, or `factory temporal workflow cancel`)
   reaches the running stage through the activity's cancel path (SIGTERM, grace, SIGKILL, outputs
   quarantined, hold settled); the workflow then returns `stopped` when the kill switch is set and
   `cancelled` otherwise.

Idempotency key: the IDENTITY of a request is the case, the input digest, the params digest, the code
digest (spec, every code dependency, interpreter, thread caps: the stage cache key's facts), the profile
and the budget scopes. `workflow_id_for(...)` and the memo's request digest are both derived from exactly
that, so editing stage code is a new workflow (the stage cache then decides which stages are hits), a
different `request_id` or attempt is the same workflow, and a conflict can only be a forged or colliding
start. `start_pipeline` returns the SAME workflow for the same id and refuses a different identity with
`PipelineConflict` (HTTP 409 semantics). A workflow that ended `stopped`, `cancelled` or `failed` with
`worker_lost` (its heartbeat stopped: the worker died) is resumed by starting the same request again: a new
run of the same id with the attempt number raised (a new attempt after the cause was classified,
state-machines.md; the stage cache's `owner_dead` marker still blocks a blind restart of a stage whose
process may still run). Any other failure is returned as `existing_failed` unless the caller passes
`retry_failed=True`.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Annotated, Any, Literal

from pydantic import Field
from temporalio import workflow
from temporalio.common import RetryPolicy, WorkflowIDConflictPolicy, WorkflowIDReusePolicy
from temporalio.exceptions import ActivityError, CancelledError, TimeoutType
from temporalio.exceptions import TimeoutError as TemporalTimeout
from temporalio.service import RPCError, RPCStatusCode

with workflow.unsafe.imports_passed_through():
    from temporalio.client import Client, WorkflowExecutionStatus, WorkflowHandle

    from mlops_factory.canonical import digest_json, is_digest
    from mlops_factory.contracts.base import Digest
    from mlops_factory.orchestration.activities import RUN_STAGE_ACTIVITY, stage_activity_options
    from mlops_factory.orchestration.payloads import (
        CaseSafeId,
        PayloadModel,
        ProfileName,
        SafeId,
        ScopeId,
        StageName,
        StageRequest,
        StageResult,
        WorkflowSafeId,
    )

WORKFLOW_NAME = "factory.pipeline.case"
TASK_QUEUE = "factory-pipelines"
LOAD_PLAN = "factory.pipeline.load_plan"
CHECK_KILL_SWITCH = "factory.pipeline.check_kill_switch"
RECORD_OUTCOME = "factory.pipeline.record_outcome"
MEMO_DIGEST = "request_digest"
MEMO_ATTEMPT = "attempt"
MEMO_CASE = "case"
REQUEST_SCHEMA = "factory.pipeline.identity/v2"
ID_PREFIX = "pipeline"
ID_HASH_BITS = 96
ID_DIGITS = 29  # 2**96 has 29 decimal digits
ID_GROUPS = (10, 10, 9)
MAX_CASE_CHARS = 20
SHORT_TIMEOUT = timedelta(seconds=30)
# idempotent reads and the idempotent ledger mirror may be retried; the stage activity never is
SHORT_RETRY = RetryPolicy(maximum_attempts=3, initial_interval=timedelta(seconds=1))

PipelineState = Literal["succeeded", "failed", "stopped", "cancelled"]
PipelineReason = Literal[
    "completed",
    "kill_switch",
    "cancelled",
    "stage_failed",
    "stage_cancelled",
    "plan_failed",
    "request_stale",
    "activity_failed",
    "inputs_changed",
    "worker_lost",
    "kill_switch_unreadable",
]
StageState = Literal["pending", "running", "ran", "hit", "failed", "cancelled"]
EventKind = Literal["started", "stage", "finished"]

_CASE = re.compile(r"^[a-z0-9]+(_[a-z0-9]+)*$")  # `<case>_demo` (V16) has one `_`


# ----------------------------------------------------------------------------- payloads


class PipelineRequest(PayloadModel):
    """What a pipeline run is for. The IDENTITY (what the workflow id and the conflict digest cover) is the
    case, the digest of its inputs, of its params and of its stage code and environment (`code_digest`: the
    spec, every code dependency, the interpreter and the profile's thread caps, the facts the stage cache
    key uses), the profile that sets the limits and the budget scopes. `attempt` and `request_id` are NOT
    identity: the attempt is the controller's counter, `request_id` is metadata for the ledger mirror."""

    case: CaseSafeId
    input_digest: Digest
    params_digest: Digest
    code_digest: Digest
    profile: ProfileName = "lite"
    attempt: Annotated[int, Field(ge=1, le=1000)] = 1
    budget_scopes: Annotated[list[ScopeId], Field(max_length=8)] = []
    request_id: SafeId | None = None


class PipelinePlan(PayloadModel):
    """The spec as the workflow needs it: stage names, edges, and whether the request still describes
    the project (params and inputs unchanged since the request was made)."""

    order: Annotated[list[StageName], Field(min_length=1, max_length=16)]
    depends_on: dict[StageName, list[StageName]]
    spec_digest: Digest
    request_current: bool


class OutcomeRecord(PayloadModel):
    """What the workflow tells the ledger: the start, each stage's result, the end. Codes and digests."""

    workflow_id: WorkflowSafeId
    case: CaseSafeId
    request_digest: Digest
    attempt: Annotated[int, Field(ge=1, le=1000)]
    request_id: SafeId | None = None
    event: EventKind
    stage: StageName | None = None
    stage_result: StageResult | None = None
    state: PipelineState | None = None
    reason: PipelineReason | None = None


class PipelineResult(PayloadModel):
    """The typed end of a run. `stopped` is not success. `training_runs` counts stages that ran a
    training; a cache hit never adds to it."""

    workflow_id: WorkflowSafeId
    case: CaseSafeId
    request_digest: Digest
    attempt: Annotated[int, Field(ge=1, le=1000)]
    state: PipelineState
    reason: PipelineReason
    failed_stage: StageName | None = None
    stages: dict[StageName, StageState]
    stage_results: dict[StageName, StageResult] = {}
    training_runs: int = 0
    cache_hits: int = 0


# ----------------------------------------------------------------------------- the idempotency key


def identity_doc(
    case: str,
    input_digest: str,
    params_digest: str,
    code_digest: str,
    profile: str = "lite",
    budget_scopes: Sequence[str] = (),
) -> dict[str, Any]:
    """Exactly what makes two requests the same workflow. Nothing else (no attempt, no request id)."""
    if not isinstance(case, str) or not _CASE.match(case) or len(case) > MAX_CASE_CHARS:
        raise ValueError("case must be 1 to 20 characters of [a-z0-9_]")
    for label, value in (
        ("input_digest", input_digest),
        ("params_digest", params_digest),
        ("code_digest", code_digest),
    ):
        if not is_digest(value):
            raise ValueError(f"{label} must be a sha256 digest")
    return {
        "schema": REQUEST_SCHEMA,
        "case": case,
        "input_digest": input_digest,
        "params_digest": params_digest,
        "code_digest": code_digest,
        "profile": profile,
        "budget_scopes": sorted(budget_scopes),
    }


def request_digest(req: PipelineRequest) -> str:
    """The identity digest: the workflow id is derived from it and a memo stores it, so a conflict can only
    mean a forged or colliding start (the same id with another identity)."""
    return str(
        digest_json(
            identity_doc(
                req.case,
                req.input_digest,
                req.params_digest,
                req.code_digest,
                req.profile,
                req.budget_scopes,
            )
        )
    )


def workflow_id_for(
    case: str,
    input_digest: str,
    params_digest: str,
    code_digest: str,
    profile: str = "lite",
    budget_scopes: Sequence[str] = (),
) -> str:
    """`pipeline-<case>-<10 digits>-<10 digits>-<9 digits>` (at most 60 characters with the longest case id,
    `recommendation_demo`; matches `WorkflowSafeId`).

    The 96-bit hash covers the identity as a canonical JSON, so no two different identities share an
    encoding. It is written in decimal groups on purpose: a hex run of 24 or more characters is refused by
    the payload guard as secret-like, and a group of letters would count as a word."""
    doc = digest_json(identity_doc(case, input_digest, params_digest, code_digest, profile, budget_scopes))
    number = int(hashlib.sha256(doc.encode()).hexdigest()[: ID_HASH_BITS // 4], 16)
    digits = str(number).zfill(ID_DIGITS)
    groups: list[str] = []
    at = 0
    for width in ID_GROUPS:
        groups.append(digits[at : at + width])
        at += width
    return f"{ID_PREFIX}-{case}-" + "-".join(groups)


def workflow_id_of(req: PipelineRequest) -> str:
    return workflow_id_for(
        req.case, req.input_digest, req.params_digest, req.code_digest, req.profile, req.budget_scopes
    )


def topological_order(order: list[str], depends_on: dict[str, list[str]]) -> list[str]:
    """The stages in an order where every stage follows its dependencies; declaration order among the
    ready ones. Raises ValueError for an unknown dependency or a cycle (a validated spec has neither)."""
    known = set(order)
    for name, deps in depends_on.items():
        if name not in known or any(d not in known for d in deps):
            raise ValueError("a dependency names an unknown stage")
    done: list[str] = []
    pending = list(order)
    while pending:
        ready = [n for n in pending if all(d in done for d in depends_on.get(n, []))]
        if not ready:
            raise ValueError("the stage dependencies are cyclic")
        done.append(ready[0])
        pending.remove(ready[0])
    return done


# ----------------------------------------------------------------------------- the workflow


@workflow.defn(name=WORKFLOW_NAME)
class CasePipelineWorkflow:
    def __init__(self) -> None:
        self._states: dict[str, str] = {}

    @workflow.query
    def stage_states(self) -> dict[str, str]:
        """stage -> pending | running | ran | hit | failed | cancelled."""
        return dict(self._states)

    @workflow.run
    async def run(self, req: PipelineRequest) -> PipelineResult:
        info = workflow.info()
        wid = info.workflow_id
        digest = request_digest(req)
        results: dict[str, StageResult] = {}

        def result(state: PipelineState, reason: PipelineReason, failed: str | None = None) -> PipelineResult:
            return PipelineResult(
                workflow_id=wid,
                case=req.case,
                request_digest=digest,
                attempt=req.attempt,
                state=state,
                reason=reason,
                failed_stage=failed,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
                stages=dict(self._states),  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
                stage_results=dict(results),  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
                training_runs=sum(1 for r in results.values() if r.trained),
                cache_hits=sum(1 for r in results.values() if r.status == "hit"),
            )

        async def mirror(
            event: EventKind,
            *,
            stage: str | None = None,
            stage_result: StageResult | None = None,
            state: PipelineState | None = None,
            reason: PipelineReason | None = None,
        ) -> None:
            await workflow.execute_activity(
                RECORD_OUTCOME,
                OutcomeRecord(
                    workflow_id=wid,
                    case=req.case,
                    request_digest=digest,
                    attempt=req.attempt,
                    request_id=req.request_id,
                    event=event,
                    stage=stage,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
                    stage_result=stage_result,
                    state=state,
                    reason=reason,
                ),
                result_type=bool,
                start_to_close_timeout=SHORT_TIMEOUT,
                retry_policy=SHORT_RETRY,
            )

        async def kill_switch_state() -> str:
            """`set`, `clear` or `unreadable` (the ledger cannot be read: the switch is unknown)."""
            try:
                flag = await workflow.execute_activity(
                    CHECK_KILL_SWITCH,
                    result_type=bool,
                    start_to_close_timeout=SHORT_TIMEOUT,
                    retry_policy=SHORT_RETRY,
                )
            except ActivityError as exc:
                if isinstance(exc.cause, CancelledError):
                    raise
                return "unreadable"
            return "set" if flag else "clear"

        async def finish(
            state: PipelineState,
            reason: PipelineReason,
            failed: str | None = None,
            best_effort: bool = False,
        ) -> PipelineResult:
            """The typed end, mirrored into the ledger. `best_effort`: the ledger may be the thing that is
            broken (reason `kill_switch_unreadable`), so a failed mirror must not turn the stop into a
            crash; reconcile then reports the end as `workflow_ahead`."""
            out = result(state, reason, failed)
            try:
                await mirror("finished", state=state, reason=reason)
            except ActivityError as exc:
                if not best_effort or isinstance(exc.cause, CancelledError):
                    raise
            return out

        async def stop_now(failed: str | None = None, *, unreadable: bool = False) -> PipelineResult:
            if unreadable:
                return await finish("stopped", "kill_switch_unreadable", failed, best_effort=True)
            return await finish("stopped", "kill_switch", failed)

        current: str | None = None
        try:
            await mirror("started")
            try:
                plan = await workflow.execute_activity(
                    LOAD_PLAN,
                    req,
                    result_type=PipelinePlan,
                    start_to_close_timeout=SHORT_TIMEOUT,
                    retry_policy=SHORT_RETRY,
                )
                names = topological_order(list(plan.order), {k: list(v) for k, v in plan.depends_on.items()})
            except (ActivityError, ValueError) as exc:
                if isinstance(exc, ActivityError) and isinstance(exc.cause, CancelledError):
                    raise
                return await finish("failed", "plan_failed")
            self._states = dict.fromkeys(names, "pending")
            if not plan.request_current:
                return await finish("failed", "request_stale")
            for name in names:
                state = await kill_switch_state()
                if state != "clear":
                    return await stop_now(unreadable=state == "unreadable")
                current = name
                self._states[name] = "running"
                res = await workflow.execute_activity(
                    RUN_STAGE_ACTIVITY,
                    StageRequest(
                        case=req.case,
                        stage=name,
                        attempt=req.attempt,
                        profile=req.profile,
                        budget_scopes=req.budget_scopes,
                        request_id=req.request_id,
                        workflow_id=wid,
                    ),
                    result_type=StageResult,
                    **stage_activity_options(req.profile),
                )
                current = None
                results[name] = res
                self._states[name] = res.status
                await mirror("stage", stage=name, stage_result=res)
                if res.status == "hit" or (res.status == "ran" and res.reason != "inputs_changed"):
                    continue
                if res.status == "cancelled":
                    state = await kill_switch_state()
                    if state != "clear":
                        return await stop_now(name, unreadable=state == "unreadable")
                    return await finish("cancelled", "stage_cancelled", name)
                if res.reason == "inputs_changed":
                    return await finish("failed", "inputs_changed", name)
                return await finish("failed", "stage_failed", name)
            return await finish("succeeded", "completed")
        except asyncio.CancelledError:
            return await self._after_cancel(current, finish, kill_switch_state)
        except ActivityError as exc:
            if isinstance(exc.cause, CancelledError):
                return await self._after_cancel(current, finish, kill_switch_state)
            if current is not None:
                self._states[current] = "failed"
                # a heartbeat that stopped means the worker was lost (kill -9, a crash): the run is
                # resumable by a normal start (the stage cache's owner_dead marker still blocks a blind
                # restart of the stage); any other activity failure is a genuine failure
                if isinstance(exc.cause, TemporalTimeout) and exc.cause.type == TimeoutType.HEARTBEAT:
                    return await finish("failed", "worker_lost", current)
            return await finish("failed", "activity_failed", current)

    async def _after_cancel(
        self, current: str | None, finish: Callable[..., Awaitable[PipelineResult]], kill_switch_state: Any
    ) -> PipelineResult:
        """The run was cancelled (kill switch bridge, graceful worker shutdown, `workflow cancel`). The
        stage that was running has already been stopped by the activity's cancel path
        (WAIT_CANCELLATION_COMPLETED). An unreadable ledger counts as a stop: it is the fail-safe."""
        if current is not None:
            self._states[current] = "cancelled"
        state = await kill_switch_state()
        if state == "set":
            return await finish("stopped", "kill_switch", current)
        if state == "unreadable":
            return await finish("stopped", "kill_switch_unreadable", current, best_effort=True)
        return await finish("cancelled", "cancelled", current)


# ----------------------------------------------------------------------------- client side: start


class PipelineConflict(RuntimeError):
    """The id exists with different content (HTTP 409 semantics). Nothing was started."""

    code = "request_conflict"
    http_status = 409


@dataclass(frozen=True)
class StartOutcome:
    """`disposition`: started (a new workflow), existing_running (same id and digest, still running),
    existing_finished (same id and digest, ended with success; not run again), existing_failed (it ended
    without success and is not resumable without a decision: `state`/`reason` say how; pass
    `retry_failed=True` to start a new attempt), resumed (a stopped, cancelled or worker-lost run
    continues as a new run with a higher attempt)."""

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
    """The request digest and attempt stored with the run ({} when the run has none)."""
    desc = await _describe(client.get_workflow_handle(workflow_id, run_id=run_id))
    if desc is None:
        return {}
    return dict(await desc.memo())


async def start_pipeline(
    client: Client,
    request: PipelineRequest,
    *,
    workflow_id: str | None = None,
    task_queue: str = TASK_QUEUE,
    retry_failed: bool = False,
) -> StartOutcome:
    """Start the pipeline once per id. See the module docstring and `StartOutcome` for the dispositions.

    The id is derived from the identity, so a different identity under the same id can only be a forged or
    colliding start (an explicit `workflow_id`, a hash collision, a tampered memo): it raises
    `PipelineConflict`, as does an id whose run has no digest at all (not started by this function) and a
    start that lost a race to a different identity (checked on the run the server actually returned)."""
    wid = workflow_id or workflow_id_of(request)
    digest = request_digest(request)
    attempt = request.attempt
    disposition: Literal["started", "resumed"] = "started"
    handle = client.get_workflow_handle(wid, result_type=PipelineResult)
    desc = await _describe(handle)
    if desc is not None:
        memo = dict(await desc.memo())
        if memo.get(MEMO_DIGEST) != digest:
            raise PipelineConflict("the workflow id exists with a different identity")
        previous = memo.get(MEMO_ATTEMPT)
        previous_attempt = previous if isinstance(previous, int) and not isinstance(previous, bool) else 1
        if desc.status == WorkflowExecutionStatus.RUNNING:
            return StartOutcome(wid, desc.run_id, digest, previous_attempt, "existing_running")
        prior: PipelineResult | None = None
        if desc.status == WorkflowExecutionStatus.COMPLETED:
            prior = await handle.result(follow_runs=False)
        if prior is not None and prior.state == "succeeded":
            return StartOutcome(wid, desc.run_id, digest, previous_attempt, "existing_finished", "succeeded")
        resumable = (
            desc.status == WorkflowExecutionStatus.CANCELED
            or (prior is not None and prior.state in ("stopped", "cancelled"))
            or (prior is not None and prior.state == "failed" and prior.reason == "worker_lost")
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
        raise PipelineConflict("the workflow id was taken by a different request")
    return StartOutcome(wid, started.result_run_id or "", digest, attempt, disposition)


__all__ = [
    "CHECK_KILL_SWITCH",
    "ID_PREFIX",
    "LOAD_PLAN",
    "MEMO_ATTEMPT",
    "MEMO_CASE",
    "MEMO_DIGEST",
    "RECORD_OUTCOME",
    "TASK_QUEUE",
    "WORKFLOW_NAME",
    "CasePipelineWorkflow",
    "OutcomeRecord",
    "PipelineConflict",
    "PipelinePlan",
    "PipelineRequest",
    "PipelineResult",
    "StartOutcome",
    "identity_doc",
    "memo_of",
    "request_digest",
    "start_pipeline",
    "topological_order",
    "workflow_id_for",
    "workflow_id_of",
]
