"""`GET /api/...` read endpoints (Y02). Read-only: every route is a GET, nothing writes to the ledger.

| route | answer |
|---|---|
| `/api/overview` | state, budget, kill switch, running processes |
| `/api/cases` | the six cases: contract versions, baseline and comparison models, current candidate |
| `/api/candidates`, `/api/candidates/{digest}` | digest, case, registry version, card, explanation, backend |
| `/api/releases` | release records, the route of each case (current and retained slot), active operations |
| `/api/releases/operations`, `/permits`, `/experiments` | deploy/rollback operations, permits, A/B plans |
| `/api/inference` | request, error and latency aggregates |
| `/api/drift`, `/api/feedback`, `/api/review-queue` | the dashboard's drift, label/quality and review rows |
| `/api/ledger/jobs`, `/api/ledger/budget`, `/api/kill-switch` | jobs, budget, the stop flag (read now) |

Reading needs no session (ADR-0072): every route takes `Viewer` (the live session if the cookie has one, else
the anonymous read-only viewer), and the answer is the same for both. With `--require-login` the guard
refuses a request without a session before it gets here.

Lists take `limit` (at most 100, else 422) and `offset`; unknown query parameters are refused.
"""

from __future__ import annotations

import threading
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request

from mlops_factory.paths import FactoryPaths

from ..auth import Session
from ..readmodels import api
from ..readmodels.dashboard import DashboardUnavailable, ReadModels
from ..readmodels.models import (
    BudgetResponse,
    CandidateResponse,
    CandidatesResponse,
    CaseFilterQuery,
    CasesResponse,
    DashboardRowsResponse,
    JobQuery,
    JobsResponse,
    KillSwitchResponse,
    OverviewResponse,
    PageQuery,
    ReleasesResponse,
    RowsResponse,
)
from ..schemas import ErrorResponse
from ..security import ConsoleError, current_viewer

_LOCK = threading.Lock()
READ_ERRORS: dict[int | str, dict[str, Any]] = {
    401: {"model": ErrorResponse, "description": "no live session"},
    404: {"model": ErrorResponse, "description": "no such resource"},
    422: {"model": ErrorResponse, "description": "invalid query (field names only)"},
    503: {"model": ErrorResponse, "description": "the read model could not be built"},
}


def read_models(request: Request) -> ReadModels:
    """The read models of this app (created once, on first use, from the runtime's project paths)."""
    state = request.app.state
    with _LOCK:
        rm = getattr(state, "read_models", None)
        if rm is None:
            paths: FactoryPaths | None = state.console.paths
            if paths is None:
                raise ConsoleError(503, "no_project", ["the console has no project"])
            rm = state.read_models = ReadModels(paths)
    assert isinstance(rm, ReadModels)
    return rm


Models = Annotated[ReadModels, Depends(read_models)]
Viewer = Annotated[Session, Depends(current_viewer)]  # the session, or the anonymous viewer (ADR-0072)


def _guard(fn: Any, *args: Any) -> Any:
    try:
        return fn(*args)
    except DashboardUnavailable:
        raise ConsoleError(
            503, "dashboard_unavailable", ["the dashboard read model could not be built"]
        ) from None


def build_read_router() -> APIRouter:
    router = APIRouter(prefix="/api", responses=READ_ERRORS)

    @router.get("/overview", response_model=OverviewResponse)
    def overview(rm: Models, _s: Viewer) -> OverviewResponse:
        return _guard(api.overview, rm)  # type: ignore[no-any-return]

    @router.get("/cases", response_model=CasesResponse)
    def cases(rm: Models, _s: Viewer) -> CasesResponse:
        return _guard(api.cases, rm)  # type: ignore[no-any-return]

    @router.get("/candidates", response_model=CandidatesResponse)
    def candidates(rm: Models, _s: Viewer, q: Annotated[CaseFilterQuery, Query()]) -> CandidatesResponse:
        return api.candidates(rm, q)

    @router.get("/candidates/{digest}", response_model=CandidateResponse)
    def candidate(digest: str, rm: Models, _s: Viewer) -> CandidateResponse:
        import re

        if re.fullmatch(r"sha256:[0-9a-f]{64}", digest) is None:
            raise ConsoleError(422, "invalid_digest", ["the path is not a sha256 digest"])
        found = api.candidate(rm, digest)
        if found is None:
            raise ConsoleError(404, "not_found", ["no such candidate"])
        return found

    @router.get("/releases", response_model=ReleasesResponse)
    def releases(rm: Models, _s: Viewer, q: Annotated[PageQuery, Query()]) -> ReleasesResponse:
        return _guard(api.releases, rm, q)  # type: ignore[no-any-return]

    @router.get("/releases/operations", response_model=RowsResponse)
    def operations(rm: Models, _s: Viewer, q: Annotated[PageQuery, Query()]) -> RowsResponse:
        return api.operations(rm, q)

    @router.get("/releases/permits", response_model=RowsResponse)
    def permits(rm: Models, _s: Viewer, q: Annotated[PageQuery, Query()]) -> RowsResponse:
        return api.permits(rm, q)

    @router.get("/releases/experiments", response_model=RowsResponse)
    def experiments(rm: Models, _s: Viewer, q: Annotated[PageQuery, Query()]) -> RowsResponse:
        return api.experiments(rm, q)

    @router.get("/inference", response_model=DashboardRowsResponse)
    def inference(rm: Models, _s: Viewer, q: Annotated[PageQuery, Query()]) -> DashboardRowsResponse:
        return _guard(api.inference, rm, q)  # type: ignore[no-any-return]

    @router.get("/drift", response_model=DashboardRowsResponse)
    def drift(rm: Models, _s: Viewer, q: Annotated[PageQuery, Query()]) -> DashboardRowsResponse:
        return _guard(api.drift, rm, q)  # type: ignore[no-any-return]

    @router.get("/feedback", response_model=DashboardRowsResponse)
    def feedback(rm: Models, _s: Viewer, q: Annotated[PageQuery, Query()]) -> DashboardRowsResponse:
        return _guard(api.feedback, rm, q)  # type: ignore[no-any-return]

    @router.get("/review-queue", response_model=DashboardRowsResponse)
    def review_queue(rm: Models, _s: Viewer, q: Annotated[PageQuery, Query()]) -> DashboardRowsResponse:
        return _guard(api.review_queue, rm, q)  # type: ignore[no-any-return]

    @router.get("/ledger/jobs", response_model=JobsResponse)
    def ledger_jobs(rm: Models, _s: Viewer, q: Annotated[JobQuery, Query()]) -> JobsResponse:
        return _guard(api.jobs, rm, q)  # type: ignore[no-any-return]

    @router.get("/ledger/budget", response_model=BudgetResponse)
    def ledger_budget(rm: Models, _s: Viewer) -> BudgetResponse:
        return _guard(api.budget, rm)  # type: ignore[no-any-return]

    @router.get("/kill-switch", response_model=KillSwitchResponse)
    def kill_switch(rm: Models, _s: Viewer) -> KillSwitchResponse:
        return _guard(api.kill_switch, rm)  # type: ignore[no-any-return]

    return router
