"""The local Orchestrator: the project's Temporal dev server and its pipeline workflow behind the port (design
19 §3, P08, ADR-0068).

A plan is run as one Temporal workflow whose id is the run key (`id_prefix` + key; the run id the port returns
is the key). What the plan means, which workflow type and task queue run it, what is written to the memo and
how the workflow's typed end becomes the port's state is a `WorkflowBinding`. The product's binding is
`PipelineBinding`: the plan is the identity document of a pipeline request (`orchestration.workflows.
identity_doc`, so the plan digest IS today's request digest), the workflow is `CasePipelineWorkflow` on the
`factory-pipelines` queue, and the memo is the one `start_pipeline` writes (request digest, attempt, case). A
workflow started through the port is therefore the workflow `start_pipeline` starts for the same request
(attempt 1, no request id), and each recognises the other's runs.

- `start`: the plan's canonical digest must be `plan_digest` (`CorruptData`, nothing started). If the workflow
  id exists, its memo's digest must be the plan digest (`IdempotencyConflict` otherwise, as `PipelineConflict`
  today) and the existing run is returned - also a run that ended: the port never starts a second run under a
  key while Temporal keeps that run's history (after the namespace's retention drops a closed run, a re-sent
  `start` runs again, as `start_pipeline` does today). A new attempt of a stopped, cancelled or worker-lost
  pipeline (today's `start_pipeline` "resumed") is the controller's decision and stays outside this port.
  Otherwise the workflow is started (`USE_EXISTING`, `REJECT_DUPLICATE`) and the run the server answers with
  is checked again.
- `describe`: the newest run of the id. A run whose history holds a cancel request is `cancelled` (a late
  result is never accepted); otherwise RUNNING is `running`, a completed run is what the binding reads from
  its result, CANCELED is `cancelled`, FAILED, TERMINATED and TIMED_OUT are `failed` with that status as the
  failure class.
- `cancel`: a running run gets Temporal's cancel request (with `reason`, which must pass the payload guard of
  `orchestration.payloads`) and is `cancelled` from then on; the workflow then stops its running stage through
  its cancel path, which can take the stage's grace period. A run that already ended is returned unchanged.
- `result`: waits at most `timeout_s` for the end: `Cancelled`, `WorkFailed`, or the outputs by digest.

Errors (two phases, as the other local adapters): the input check (key pattern, plan and memo through the
binding and the payload guard, the cancel reason) raises `Refused` before Temporal is asked. Then: Temporal's
NOT_FOUND -> `NotFound`; INVALID_ARGUMENT -> `Refused`; every other RPC status, a server that is not running
(`WorkerError`) or cannot be reached, an `OSError` and a payload refused on decode -> `PortUnavailable`; a
wait that did not end in time -> `PortTimeout`. Temporal's errors are kept as the `__cause__`.

Time limits: each call runs through `BoundedCalls` and its own event loop (`asyncio.run`, bounded by the same
`timeout_s`); a new client is connected per call. Building the adapter imports no Temporal module and starts
nothing.

Limitations: the run id is the workflow id, so a resume by `start_pipeline` (a new Temporal run under the same
id) is what `describe` shows afterwards. The cancel request is decisive for the port; the pipeline's own typed
end and its ledger mirror may still say `stopped` (kill switch) or, in a race with the last stage,
`succeeded`.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from pydantic import JsonValue, TypeAdapter

from mlops_factory.adapters.local._calls import BoundedCalls, check_timeout
from mlops_factory.canonical import digest_json
from mlops_factory.paths import FactoryPaths
from mlops_factory.ports.common import IdempotencyKey
from mlops_factory.ports.errors import (
    Cancelled,
    Conflict,
    CorruptData,
    IdempotencyConflict,
    NotFound,
    PortError,
    PortTimeout,
    PortUnavailable,
    Refused,
    WorkFailed,
)
from mlops_factory.ports.orchestrator import OrchestrationRun, RunResult, RunState

if TYPE_CHECKING:
    from temporalio.client import Client, WorkflowExecutionDescription, WorkflowHandle

_KEY: TypeAdapter[str] = TypeAdapter(IdempotencyKey)
_CANCELLED = "cancelled"
_REFUSED_RPC = frozenset({"INVALID_ARGUMENT"})


@dataclass(frozen=True)
class RunEnd:
    """What the binding reads from a completed workflow's typed result."""

    state: RunState
    failure_class: str | None = None
    outputs: Mapping[str, str] | None = None  # output name -> digest, for a succeeded run


class WorkflowBinding(Protocol):
    """How a plan of the port runs as one Temporal workflow type."""

    @property
    def workflow(self) -> str:
        """The workflow type name."""
        ...

    @property
    def task_queue(self) -> str: ...

    @property
    def identity_memo(self) -> str:
        """The memo key that holds the plan digest (a run is the same run iff it holds the same digest)."""
        ...

    @property
    def result_type(self) -> type:
        """The type the workflow returns (decoded with the guarded data converter)."""
        ...

    def input_of(self, plan: Mapping[str, JsonValue], workflow_id: str) -> Any:
        """The workflow's argument for `plan`; a `ValueError` refuses the plan (nothing is started)."""
        ...

    def memo_of(self, argument: Any, plan_digest: str) -> dict[str, Any]:
        """The memo written at the start; it holds `plan_digest` under `identity_memo`."""
        ...

    def end_of(self, result: Any) -> RunEnd:
        """The port's state of a completed run, from the workflow's typed result."""
        ...


class PipelineBinding:
    """The case pipeline (`orchestration.workflows.CasePipelineWorkflow`), as `start_pipeline` starts it.

    The plan is `pipeline_plan(request)`: exactly `identity_doc` of the request (schema, case, the input,
    params and code digests, profile, sorted budget scopes), so its canonical digest is
    `request_digest(request)`. The attempt (the controller's counter) and the request id (ledger metadata) are
    not part of the plan: the run is attempt 1 without a request id. The key must be a workflow id the
    pipeline accepts (`SafeId`, e.g. `workflow_id_of(request)`). A succeeded run's outputs are the
    stages' output digests by output path."""

    def __init__(self, *, task_queue: str | None = None) -> None:
        self._task_queue = task_queue

    @property
    def workflow(self) -> str:
        from mlops_factory.orchestration.workflows import WORKFLOW_NAME

        return WORKFLOW_NAME

    @property
    def task_queue(self) -> str:
        from mlops_factory.orchestration.workflows import TASK_QUEUE

        return self._task_queue or TASK_QUEUE

    @property
    def identity_memo(self) -> str:
        from mlops_factory.orchestration.workflows import MEMO_DIGEST

        return MEMO_DIGEST

    @property
    def result_type(self) -> type:
        from mlops_factory.orchestration.workflows import PipelineResult

        return PipelineResult

    def input_of(self, plan: Mapping[str, JsonValue], workflow_id: str) -> Any:
        from mlops_factory.contracts.payload_base import WorkflowSafeId
        from mlops_factory.orchestration.workflows import PipelineRequest

        TypeAdapter(WorkflowSafeId).validate_python(workflow_id)
        fields = dict(plan)
        fields.pop("schema", None)
        request = PipelineRequest.model_validate(fields)  # a pydantic ValidationError is a ValueError
        if dict(plan) != pipeline_plan(request):
            raise ValueError(
                "the plan is not the identity document of a pipeline request (see pipeline_plan)"
            )
        return request

    def memo_of(self, argument: Any, plan_digest: str) -> dict[str, Any]:
        from mlops_factory.orchestration.workflows import MEMO_ATTEMPT, MEMO_CASE, MEMO_DIGEST

        return {MEMO_DIGEST: plan_digest, MEMO_ATTEMPT: argument.attempt, MEMO_CASE: argument.case}

    def end_of(self, result: Any) -> RunEnd:
        if result.state == "succeeded":
            outputs: dict[str, str] = {}
            for stage in result.stage_results.values():
                outputs.update(stage.output_digests)
            return RunEnd("succeeded", None, outputs)
        if result.state == "failed":
            return RunEnd("failed", str(result.reason))
        return RunEnd("cancelled", str(result.reason))  # `cancelled`, or `stopped` by the kill switch


def pipeline_plan(request: Any) -> dict[str, JsonValue]:
    """The plan of a pipeline request for `PipelineBinding` (its identity document)."""
    from mlops_factory.orchestration.workflows import identity_doc

    doc: dict[str, JsonValue] = identity_doc(
        request.case,
        request.input_digest,
        request.params_digest,
        request.code_digest,
        request.profile,
        request.budget_scopes,
    )
    return doc


def _rpc_status(exc: BaseException) -> str | None:
    from temporalio.service import RPCError

    if isinstance(exc, RPCError):
        return str(exc.status.name)
    return None


def port_error(exc: BaseException) -> PortError | None:
    """The port exception for an exception Temporal or today's orchestration code raised while it was called
    (after the input check), or None for one that is not a Temporal, server or store failure (a programming
    error is not converted)."""
    from mlops_factory.orchestration.payloads import PayloadRefused
    from mlops_factory.orchestration.worker import WorkerError

    if isinstance(exc, PortError):
        return exc
    status = _rpc_status(exc)
    if status == "NOT_FOUND":
        return NotFound(f"Temporal: not found ({status})")
    if status in _REFUSED_RPC:
        return Refused(f"Temporal refused the request ({status})")
    if status is not None:
        return PortUnavailable(f"Temporal failed ({status})")
    if isinstance(exc, WorkerError):
        return PortUnavailable(f"[{exc.code}] {exc.detail}")
    if isinstance(exc, PayloadRefused):  # a stored payload the guard refuses on decode
        return PortUnavailable(f"Temporal answered with a payload that cannot be used ({exc.code})")
    if isinstance(exc, TimeoutError):
        return PortTimeout(f"{type(exc).__name__}: {exc}")
    if isinstance(exc, OSError):
        return PortUnavailable(f"{type(exc).__name__}: {exc}")
    return None


def _check_key(key: str) -> None:
    _KEY.validate_python(key)  # a pydantic ValidationError is a ValueError: `Refused`


def refusal(exc: ValueError) -> Refused:
    text = str(exc)
    return Refused(text.splitlines()[0] if text else type(exc).__name__)


class _ConnectFailed(Exception):
    """The Temporal client could not connect (the cause is the SDK's error)."""


async def _default_connect(address: str) -> Client:
    from mlops_factory.orchestration.worker import connect

    return await connect(address)


class LocalOrchestrator:
    """The Orchestrator port over the project's Temporal dev server (see the module docstring)."""

    def __init__(
        self,
        paths: FactoryPaths,
        *,
        address: str | None = None,
        binding: WorkflowBinding | None = None,
        id_prefix: str = "",
        calls: BoundedCalls | None = None,
        connect: Callable[[str], Awaitable[Client]] | None = None,
    ) -> None:
        """`address` is the dev server (`host:port`); None reads the supervised server of the project at each
        call (`factory temporal start`). `id_prefix` keeps the runs of different users of one namespace apart
        (tests). `connect` replaces today's `orchestration.worker.connect` (a test that counts starts)."""
        self.paths = paths
        self.address = address
        self.binding: WorkflowBinding = binding or PipelineBinding()
        self.id_prefix = id_prefix
        self._calls = calls or BoundedCalls()
        self._connect = connect or _default_connect

    def __repr__(self) -> str:
        return f"LocalOrchestrator({self.paths.root}, address={self.address!r}, prefix={self.id_prefix!r})"

    # ------------------------------------------------------------------ plumbing

    def _address(self) -> str:
        if self.address is not None:
            return self.address
        from mlops_factory.orchestration.worker import server_address

        return server_address(self.paths.factory)

    async def _client(self) -> Client:
        address = self._address()
        try:
            return await self._connect(address)
        except Exception as exc:
            raise _ConnectFailed(type(exc).__name__) from exc

    def _run[T](
        self,
        op: str,
        fn: Callable[[Client], Awaitable[T]],
        timeout_s: float,
        *,
        check: Callable[[], None] | None = None,
    ) -> T:
        """Run `check` (the input check: a `ValueError` is `Refused`), then `fn` with a connected client in
        its own event loop (errors mapped by `port_error`), all within `timeout_s`."""
        check_timeout(op, timeout_s)

        def call(_stop: threading.Event) -> T:
            if check is not None:
                try:
                    check()
                except ValueError as exc:
                    raise refusal(exc) from exc

            async def go() -> T:
                return await fn(await self._client())

            try:
                return asyncio.run(asyncio.wait_for(go(), timeout_s))
            except _ConnectFailed as exc:
                raise PortUnavailable(f"Temporal could not be reached ({exc})") from exc.__cause__
            except Exception as exc:
                mapped = port_error(exc)
                if mapped is None or mapped is exc:
                    raise
                raise mapped from exc

        return self._calls.run(op, call, timeout_s)

    def _wid(self, key: str) -> str:
        return self.id_prefix + key

    @staticmethod
    async def _describe(handle: WorkflowHandle[Any, Any]) -> WorkflowExecutionDescription | None:
        from temporalio.service import RPCError, RPCStatusCode

        try:
            return await handle.describe()
        except RPCError as exc:
            if exc.status == RPCStatusCode.NOT_FOUND:
                return None
            raise

    async def _cancel_requested(self, handle: WorkflowHandle[Any, Any]) -> bool:
        """The run's history holds a cancel request (durable on the server once the request returned)."""
        from temporalio.api.enums.v1 import EventType

        async for event in handle.fetch_history_events():
            if event.event_type == EventType.EVENT_TYPE_WORKFLOW_EXECUTION_CANCEL_REQUESTED:
                return True
        return False

    async def _end(self, client: Client, wid: str, desc: WorkflowExecutionDescription) -> RunEnd:
        from temporalio.client import WorkflowExecutionStatus

        handle = client.get_workflow_handle(wid, run_id=desc.run_id, result_type=self.binding.result_type)
        if await self._cancel_requested(handle):
            return RunEnd("cancelled", _CANCELLED)
        status = desc.status
        if status == WorkflowExecutionStatus.COMPLETED:
            return self.binding.end_of(await handle.result(follow_runs=False))
        if status == WorkflowExecutionStatus.CANCELED:
            return RunEnd("cancelled", _CANCELLED)
        if status in (
            WorkflowExecutionStatus.FAILED,
            WorkflowExecutionStatus.TERMINATED,
            WorkflowExecutionStatus.TIMED_OUT,
        ):
            return RunEnd("failed", status.name.lower())
        return RunEnd("running")  # RUNNING (and CONTINUED_AS_NEW: the chain goes on)

    async def _known(self, client: Client, key: str) -> tuple[WorkflowExecutionDescription, str]:
        """The newest run of `key` and its plan digest (`NotFound`; `Conflict` for a run without one)."""
        desc = await self._describe(client.get_workflow_handle(self._wid(key)))
        if desc is None:
            raise NotFound(f"no run with key {key}")
        digest = (await desc.memo()).get(self.binding.identity_memo)
        if not isinstance(digest, str):
            raise Conflict(f"run {key} carries no plan digest (it was not started through this port)")
        return desc, digest

    async def _run_of(self, client: Client, key: str) -> OrchestrationRun:
        desc, digest = await self._known(client, key)
        end = await self._end(client, self._wid(key), desc)
        return OrchestrationRun(
            run_id=key, key=key, plan_digest=digest, state=end.state, failure_class=end.failure_class
        )

    def _check_plan(self, plan: Mapping[str, JsonValue], plan_digest: str) -> None:
        """The plan's canonical digest is `plan_digest` (corrupt bytes are never started)."""
        if digest_json(dict(plan)) != plan_digest:
            raise CorruptData("the plan does not match its digest; nothing was started")

    def _same_run(self, stored: str, plan_digest: str) -> bool:
        return stored == plan_digest

    # ------------------------------------------------------------------ the port

    def start(
        self,
        plan: Mapping[str, JsonValue],
        *,
        plan_digest: str,
        key: str,
        timeout_s: float,
    ) -> OrchestrationRun:
        start_args: list[tuple[Any, dict[str, Any]]] = []

        def check() -> None:
            from mlops_factory.orchestration.payloads import ensure_payload_safe, ensure_value_safe

            self._check_plan(plan, plan_digest)
            _check_key(key)
            argument = self.binding.input_of(plan, self._wid(key))
            memo = self.binding.memo_of(argument, plan_digest)
            if memo.get(self.binding.identity_memo) != plan_digest:
                raise ValueError("the binding's memo does not hold the plan digest")
            if hasattr(argument, "model_dump"):
                ensure_payload_safe(argument)
            else:
                ensure_value_safe(argument)
            ensure_value_safe(memo)
            start_args.append((argument, memo))

        async def go(client: Client) -> OrchestrationRun:
            from temporalio.common import WorkflowIDConflictPolicy, WorkflowIDReusePolicy
            from temporalio.exceptions import WorkflowAlreadyStartedError

            argument, memo = start_args[-1]
            if await self._describe(client.get_workflow_handle(self._wid(key))) is None:
                # another start that won the race (or a run that ended meanwhile) is read below
                with contextlib.suppress(WorkflowAlreadyStartedError):
                    await client.start_workflow(
                        self.binding.workflow,
                        argument,
                        id=self._wid(key),
                        task_queue=self.binding.task_queue,
                        memo=memo,
                        id_conflict_policy=WorkflowIDConflictPolicy.USE_EXISTING,
                        id_reuse_policy=WorkflowIDReusePolicy.REJECT_DUPLICATE,
                    )
            _, stored = await self._known(client, key)
            if not self._same_run(stored, plan_digest):
                raise IdempotencyConflict(f"run key {key} names another plan; nothing was started")
            return await self._run_of(client, key)

        return self._run("start", go, timeout_s, check=check)

    def describe(self, run_id: str, *, timeout_s: float) -> OrchestrationRun:
        async def go(client: Client) -> OrchestrationRun:
            return await self._run_of(client, run_id)

        return self._run("describe", go, timeout_s, check=lambda: _check_key(run_id))

    def cancel(self, run_id: str, *, reason: str, timeout_s: float) -> OrchestrationRun:
        def check() -> None:
            from mlops_factory.orchestration.payloads import ensure_value_safe

            _check_key(run_id)
            ensure_value_safe(reason)  # the reason is kept in the workflow's history: no free text

        async def go(client: Client) -> OrchestrationRun:
            from temporalio.service import RPCError, RPCStatusCode

            run = await self._run_of(client, run_id)
            if run.state != "running":
                return run  # an ended (or already cancelled) run is returned unchanged
            desc, _ = await self._known(client, run_id)
            try:
                await client.get_workflow_handle(self._wid(run_id), run_id=desc.run_id).cancel(reason=reason)
            except RPCError as exc:
                if exc.status != RPCStatusCode.NOT_FOUND:  # NOT_FOUND: it ended meanwhile
                    raise
            return await self._run_of(client, run_id)

        return self._run("cancel", go, timeout_s, check=check)

    def result(self, run_id: str, *, timeout_s: float) -> RunResult:
        async def go(client: Client) -> RunResult:
            from temporalio.client import WorkflowFailureError

            desc, _ = await self._known(client, run_id)
            end = await self._end(client, self._wid(run_id), desc)
            if end.state == "running":
                handle = client.get_workflow_handle(
                    self._wid(run_id), run_id=desc.run_id, result_type=self.binding.result_type
                )
                with contextlib.suppress(WorkflowFailureError):  # it ended without a result: read below
                    await handle.result(follow_runs=False)
                desc, _ = await self._known(client, run_id)
                end = await self._end(client, self._wid(run_id), desc)
            if end.state == "cancelled":
                raise Cancelled(f"run {run_id} was cancelled ({end.failure_class})")
            if end.state == "failed":
                raise WorkFailed(f"run {run_id} failed ({end.failure_class})")
            if end.state != "succeeded":
                raise PortUnavailable(f"run {run_id} is {end.state} after its end")
            return RunResult(run_id=run_id, outputs=dict(end.outputs or {}))

        return self._run("result", go, timeout_s, check=lambda: _check_key(run_id))
