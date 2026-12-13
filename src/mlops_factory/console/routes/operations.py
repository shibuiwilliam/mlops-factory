"""`POST /api/operations/...` write endpoints (Y06; no login: Y20, ADR-0073). Each one is a thin wrapper of
`actions.ConsoleActions`.

| route | operation |
|---|---|
| `/api/operations/kill-switch/stop`, `/resume` | set / clear the kill switch (reason required) |
| `/api/operations/jobs/cancel`, `/workflows/cancel` | cancel one ledger job / one Temporal workflow |
| `/api/operations/review/decide` | hold or reject one review item with a reason code |

There is no permit route: a release permit is issued and revoked only by `factory permit` and the :8200
screen (ADR-0073 decision 4). Every route depends on `require_operator`, so a request without an operating
subject is refused (403) before anything else, and the guard (`security.ConsoleGuard`) has already checked the
Host, the Origin and the CSRF value (double submit). These routes are NOT part of `default_routers()`: the
read API stays GET only (its tests say so). They are added through `create_app(routers=...)`
(`operation_routers()`), which is how `factory console serve` serves them.

The request body is parsed here, not by FastAPI: a bad body is an *attempt* and gets its audit row, and
its error names field names and rules only. The documented request schema is attached to the route as
`openapi_extra` (inline, so the response-schema guard stays about responses). Responses are
`ConsoleResponse` models: codes, ids, digests and counts, never a free string of the console's own.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Request
from pydantic import Field, ValidationError
from starlette.concurrency import run_in_threadpool

from mlops_factory.canonical import CanonicalError, loads_strict

from ..actions import (
    OPERATIONS,
    WORKFLOW_ID,
    ActionRequest,
    ActionResult,
    CancelJobRequest,
    CancelWorkflowRequest,
    ConsoleActions,
    ResumeRequest,
    ReviewDecideRequest,
    StopRequest,
    validation_reasons,
)
from ..auth import Subject
from ..schemas import ConsoleResponse, ErrorResponse, RequestModel
from ..security import ConsoleError, require_operator

OperationName = Literal[
    "stop",
    "resume",
    "cancel_job",
    "cancel_workflow",
    "review_decide",
]
TargetRef = Annotated[
    str,
    Field(
        pattern=(
            r"^(job-[0-9a-f]{16}|ri-[0-9a-f]{24}|kill-switch"
            r"|pipeline-[a-z]+(?:_demo)?-[0-9]{10}-[0-9]{10}-[0-9]{9})$"
        )
    ),
]
ResultCode = Literal[
    "set",
    "clear",
    "planned",
    "reserved",
    "running",
    "succeeded",
    "failed",
    "cancelled",
    "lost",
    "cancel_requested",
    "already_finished",
    "held",
    "rejected",
]


class ActionResponse(ConsoleResponse):
    """What a carried-out operation did. `replayed`: the same request id and content was sent before and
    nothing was done again; `already_done`: the state was already what the operation asks for."""

    operation: OperationName
    outcome: Literal["done", "already_done", "replayed"]
    at: datetime
    target: TargetRef | None
    result: ResultCode | None
    jobs_handled: int | None


OP_ERRORS: dict[int | str, dict[str, Any]] = {
    403: {
        "model": ErrorResponse,
        "description": "refused: host, origin, CSRF, no operating subject, or the policy",
    },
    404: {"model": ErrorResponse, "description": "no such job, workflow or item"},
    409: {"model": ErrorResponse, "description": "inconclusive, conflict or stale"},
    415: {"model": ErrorResponse, "description": "the body is not JSON"},
    422: {"model": ErrorResponse, "description": "invalid request (field names and rules only)"},
    503: {"model": ErrorResponse, "description": "a module the operation needs is unavailable"},
}

Operator = Annotated[Subject, Depends(require_operator)]


_CREATE_LOCK = threading.Lock()


def console_actions(request: Request) -> ConsoleActions:
    """The operations of this app: created on first use from its runtime (tests may set
    `app.state.console_actions` to inject providers)."""
    state = request.app.state
    acts = getattr(state, "console_actions", None)
    if acts is None:
        # a sync dependency runs in the threadpool: two first requests must not build two instances (each has
        # its own lock table and result cache, so one request id would be done twice)
        with _CREATE_LOCK:
            acts = getattr(state, "console_actions", None)
            if acts is None:
                acts = state.console_actions = ConsoleActions(state.console)
    assert isinstance(acts, ConsoleActions)
    return acts


Actions = Annotated[ConsoleActions, Depends(console_actions)]


def request_schema(model: type[RequestModel]) -> dict[str, Any]:
    """The documented request body of a route (inline JSON schema of the request model)."""
    return {
        "requestBody": {
            "required": True,
            "content": {"application/json": {"schema": model.model_json_schema(mode="validation")}},
        }
    }


async def _parse[M: RequestModel](
    request: Request, sess: Subject, acts: ConsoleActions, operation: str, model: type[M]
) -> M:
    """The body as `model`, or a refusal that is itself audited (names and rules only, never a value)."""

    async def refuse(status: int, code: str, reasons: list[str]) -> ConsoleError:
        await run_in_threadpool(acts.record_invalid, sess, operation, [f"{code}: {r}" for r in reasons])
        return ConsoleError(status, code, reasons)

    ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if ctype != "application/json":
        raise await refuse(415, "unsupported_media_type", ["the body must be application/json"])
    raw = await request.body()
    try:
        data = loads_strict(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, CanonicalError, RecursionError):
        raise await refuse(400, "invalid_json", ["the body is not strict JSON"]) from None
    if not isinstance(data, dict):
        raise await refuse(422, "invalid_request", ["the body must be a JSON object"])
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise await refuse(422, "invalid_request", validation_reasons(exc)) from None


def _response(result: ActionResult) -> ActionResponse:
    return ActionResponse(
        operation=result.operation,  # ty: ignore[invalid-argument-type]
        outcome=result.outcome,
        at=result.at,
        target=result.target,
        result=result.result,  # ty: ignore[invalid-argument-type]
        jobs_handled=result.jobs_handled,
    )


def build_operations_router() -> APIRouter:
    router = APIRouter(prefix="/api/operations", responses=OP_ERRORS)

    async def run[M: RequestModel](
        request: Request,
        sess: Subject,
        acts: ConsoleActions,
        operation: str,
        model: type[M],
        call: Callable[[Subject, Any], ActionResult],
    ) -> ActionResponse:
        req = await _parse(request, sess, acts, operation, model)
        return _response(await run_in_threadpool(call, sess, req))

    @router.post(
        "/kill-switch/stop",
        response_model=ActionResponse,
        openapi_extra=request_schema(StopRequest),
        operation_id="operation_stop",
    )
    async def stop(request: Request, sess: Operator, acts: Actions) -> ActionResponse:
        return await run(request, sess, acts, "stop", StopRequest, acts.stop)

    @router.post(
        "/kill-switch/resume",
        response_model=ActionResponse,
        openapi_extra=request_schema(ResumeRequest),
        operation_id="operation_resume",
    )
    async def resume(request: Request, sess: Operator, acts: Actions) -> ActionResponse:
        return await run(request, sess, acts, "resume", ResumeRequest, acts.resume)

    @router.post(
        "/jobs/cancel",
        response_model=ActionResponse,
        openapi_extra=request_schema(CancelJobRequest),
        operation_id="operation_cancel_job",
    )
    async def cancel_job(request: Request, sess: Operator, acts: Actions) -> ActionResponse:
        return await run(request, sess, acts, "cancel_job", CancelJobRequest, acts.cancel_job)

    @router.post(
        "/workflows/cancel",
        response_model=ActionResponse,
        openapi_extra=request_schema(CancelWorkflowRequest),
        operation_id="operation_cancel_workflow",
    )
    async def cancel_workflow(request: Request, sess: Operator, acts: Actions) -> ActionResponse:
        return await run(request, sess, acts, "cancel_workflow", CancelWorkflowRequest, acts.cancel_workflow)

    @router.post(
        "/review/decide",
        response_model=ActionResponse,
        openapi_extra=request_schema(ReviewDecideRequest),
        operation_id="operation_review_decide",
    )
    async def review_decide(request: Request, sess: Operator, acts: Actions) -> ActionResponse:
        return await run(request, sess, acts, "review_decide", ReviewDecideRequest, acts.review_decide)

    return router


def operation_routers() -> list[APIRouter]:
    """The routers to pass as `create_app(routers=...)`. A fresh router per call (one per app)."""
    return [build_operations_router()]


__all__ = [
    "OPERATIONS",
    "WORKFLOW_ID",
    "ActionRequest",
    "ActionResponse",
    "build_operations_router",
    "console_actions",
    "operation_routers",
]
