"""`POST /api/operations/...` write endpoints (Y06). Each one is a thin wrapper of `actions.ConsoleActions`.

| route | operation |
|---|---|
| `/api/operations/kill-switch/stop`, `/resume` | set / clear the kill switch (reason required) |
| `/api/operations/jobs/cancel`, `/workflows/cancel` | cancel one ledger job / one Temporal workflow |
| `/api/operations/permits/preview` | the review packet of one report (audited as presented) |
| `/api/operations/permits/issue`, `/revoke` | issue / revoke a release permit (the :8200 path) |
| `/api/operations/review/decide` | hold or reject one review item with a reason code |

Every route depends on `require_human`, so the agent and the service are refused (403
`read_only_role`) before anything else, and the guard (`security.ConsoleGuard`) has already checked the
Host, the Origin, the session and the CSRF token. These routes are NOT part of `default_routers()`: the
read API stays GET only (its tests say so). They are added through `create_app(routers=...)`
(`operation_routers()`), which is how `factory console serve` serves them.

The request body is parsed here, not by FastAPI: a bad body is an *attempt* and gets its audit row, and
its error names field names and rules only. The documented request schema is attached to the route as
`openapi_extra` (inline, so the response-schema guard stays about responses). Responses are
`ConsoleResponse` models: codes, ids, digests and counts, never a free string of the console's own.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Request
from pydantic import Field, ValidationError
from starlette.concurrency import run_in_threadpool

from mlops_factory.canonical import CanonicalError, loads_strict
from mlops_factory.contracts.base import CaseId

from ..actions import (
    OPERATIONS,
    PERMIT_ID,
    RELEASE_ID,
    WORKFLOW_ID,
    ActionRequest,
    ActionResult,
    CancelJobRequest,
    CancelWorkflowRequest,
    ConsoleActions,
    PermitIssueRequest,
    PermitPreviewRequest,
    PermitRevokeRequest,
    PreviewResult,
    ResumeRequest,
    ReviewDecideRequest,
    StopRequest,
    validation_reasons,
)
from ..auth import Session
from ..schemas import ConsoleResponse, ErrorResponse, RequestModel
from ..security import ConsoleError, require_human

OperationName = Literal[
    "stop",
    "resume",
    "cancel_job",
    "cancel_workflow",
    "permit_preview",
    "permit_issue",
    "permit_revoke",
    "review_decide",
]
TargetRef = Annotated[
    str,
    Field(
        pattern=(
            r"^(sha256:[0-9a-f]{64}|permit-[0-9a-f]{16}|job-[0-9a-f]{16}|ri-[0-9a-f]{24}|kill-switch"
            r"|pipeline-[a-z]+-[0-9]{10}-[0-9]{10}-[0-9]{9})$"
        )
    ),
]
PermitRef = Annotated[str, Field(pattern=PERMIT_ID)]
ReleaseRef = Annotated[str, Field(pattern=RELEASE_ID)]
DigestRef = Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]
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
    "revoked",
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
    permit_id: PermitRef | None
    permit_digest: DigestRef | None
    expires_at: datetime | None
    candidate: DigestRef | None
    evaluation_report: DigestRef | None
    jobs_handled: int | None


class PermitPreviewResponse(ConsoleResponse):
    """The review packet of one report: digests, the verdict and counts. `problems` are the desk's own
    sentences (clipped), the same shape as an error."""

    review: DigestRef
    candidate: DigestRef
    evaluation_report: DigestRef
    case: CaseId
    verdict: Literal["pass", "fail", "inconclusive"] | None
    current_release: ReleaseRef | None
    issuable: bool
    problem_count: int
    problems: ErrorResponse | None
    settings_set: bool
    default_expiry_hours: float | None
    max_expiry_hours: float | None
    at: datetime


OP_ERRORS: dict[int | str, dict[str, Any]] = {
    401: {"model": ErrorResponse, "description": "no live session"},
    403: {
        "model": ErrorResponse,
        "description": "refused: origin, CSRF, read-only role, wrong token or the policy",
    },
    404: {"model": ErrorResponse, "description": "no such job, workflow, permit or item"},
    409: {"model": ErrorResponse, "description": "inconclusive, conflict or stale"},
    415: {"model": ErrorResponse, "description": "the body is not JSON"},
    422: {"model": ErrorResponse, "description": "invalid request (field names and rules only)"},
    503: {"model": ErrorResponse, "description": "a module the operation needs is unavailable"},
}

Human = Annotated[Session, Depends(require_human)]


def console_actions(request: Request) -> ConsoleActions:
    """The operations of this app: created on first use from its runtime (tests may set
    `app.state.console_actions` to inject providers)."""
    state = request.app.state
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
    request: Request, sess: Session, acts: ConsoleActions, operation: str, model: type[M]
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
        operation=result.operation,  # type: ignore[arg-type]
        outcome=result.outcome,
        at=result.at,
        target=result.target,
        result=result.result,  # type: ignore[arg-type]
        permit_id=result.permit_id,
        permit_digest=result.permit_digest,
        expires_at=result.expires_at,
        candidate=result.candidate,
        evaluation_report=result.evaluation_report,
        jobs_handled=result.jobs_handled,
    )


def _preview(result: PreviewResult) -> PermitPreviewResponse:
    return PermitPreviewResponse(
        review=result.review,
        candidate=result.candidate,
        evaluation_report=result.evaluation_report,
        case=result.case,  # type: ignore[arg-type]
        verdict=result.verdict,  # type: ignore[arg-type]
        current_release=result.current_release,
        issuable=result.issuable,
        problem_count=result.problem_count,
        problems=ErrorResponse(error="review_blocked", reasons=list(result.problems))
        if result.problems
        else None,
        settings_set=result.settings_set,
        default_expiry_hours=result.default_expiry_hours,
        max_expiry_hours=result.max_expiry_hours,
        at=result.at,
    )


def build_operations_router() -> APIRouter:
    router = APIRouter(prefix="/api/operations", responses=OP_ERRORS)

    async def run[M: RequestModel](
        request: Request,
        sess: Session,
        acts: ConsoleActions,
        operation: str,
        model: type[M],
        call: Callable[[Session, Any], ActionResult],
    ) -> ActionResponse:
        req = await _parse(request, sess, acts, operation, model)
        return _response(await run_in_threadpool(call, sess, req))

    @router.post(
        "/kill-switch/stop",
        response_model=ActionResponse,
        openapi_extra=request_schema(StopRequest),
        operation_id="operation_stop",
    )
    async def stop(request: Request, sess: Human, acts: Actions) -> ActionResponse:
        return await run(request, sess, acts, "stop", StopRequest, acts.stop)

    @router.post(
        "/kill-switch/resume",
        response_model=ActionResponse,
        openapi_extra=request_schema(ResumeRequest),
        operation_id="operation_resume",
    )
    async def resume(request: Request, sess: Human, acts: Actions) -> ActionResponse:
        return await run(request, sess, acts, "resume", ResumeRequest, acts.resume)

    @router.post(
        "/jobs/cancel",
        response_model=ActionResponse,
        openapi_extra=request_schema(CancelJobRequest),
        operation_id="operation_cancel_job",
    )
    async def cancel_job(request: Request, sess: Human, acts: Actions) -> ActionResponse:
        return await run(request, sess, acts, "cancel_job", CancelJobRequest, acts.cancel_job)

    @router.post(
        "/workflows/cancel",
        response_model=ActionResponse,
        openapi_extra=request_schema(CancelWorkflowRequest),
        operation_id="operation_cancel_workflow",
    )
    async def cancel_workflow(request: Request, sess: Human, acts: Actions) -> ActionResponse:
        return await run(request, sess, acts, "cancel_workflow", CancelWorkflowRequest, acts.cancel_workflow)

    @router.post(
        "/permits/preview",
        response_model=PermitPreviewResponse,
        openapi_extra=request_schema(PermitPreviewRequest),
        operation_id="operation_permit_preview",
    )
    async def permit_preview(request: Request, sess: Human, acts: Actions) -> PermitPreviewResponse:
        req = await _parse(request, sess, acts, "permit_preview", PermitPreviewRequest)
        return _preview(await run_in_threadpool(acts.permit_preview, sess, req))

    @router.post(
        "/permits/issue",
        response_model=ActionResponse,
        openapi_extra=request_schema(PermitIssueRequest),
        operation_id="operation_permit_issue",
    )
    async def permit_issue(request: Request, sess: Human, acts: Actions) -> ActionResponse:
        return await run(request, sess, acts, "permit_issue", PermitIssueRequest, acts.permit_issue)

    @router.post(
        "/permits/revoke",
        response_model=ActionResponse,
        openapi_extra=request_schema(PermitRevokeRequest),
        operation_id="operation_permit_revoke",
    )
    async def permit_revoke(request: Request, sess: Human, acts: Actions) -> ActionResponse:
        return await run(request, sess, acts, "permit_revoke", PermitRevokeRequest, acts.permit_revoke)

    @router.post(
        "/review/decide",
        response_model=ActionResponse,
        openapi_extra=request_schema(ReviewDecideRequest),
        operation_id="operation_review_decide",
    )
    async def review_decide(request: Request, sess: Human, acts: Actions) -> ActionResponse:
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
    "PermitPreviewResponse",
    "build_operations_router",
    "console_actions",
    "operation_routers",
]
