"""`GET /api/...` workflow views (Y05): pipeline runs, the parameter search, the loops and the jobs.

| route | answer |
|---|---|
| `/api/pipelines` | pipeline workflows: state, stages, cache hits, time, memory; the Temporal server |
| `/api/tuning` | parameter searches: study, ranges, trials, best and adopted trials, stop reason |
| `/api/development` | experiment loops and development loops: state, counts, stop reason |
| `/api/async-jobs` | asynchronous inference jobs: state and counts (the key only as a reference) |
| `/api/batch-jobs` | batch inference jobs: state and counts |

Read-only: every route is a GET and nothing is written. The filters are query parameters (no path
parameter), and unknown query parameters are refused. A store that is missing or unreadable is an explicit
state in the answer, never an empty list and never a crash.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Any

from fastapi import APIRouter, Query

from ..readmodels import asyncjobs, pipelines, search
from ..readmodels.wf_models import (
    AsyncJobQuery,
    AsyncJobsResponse,
    BatchJobQuery,
    BatchJobsResponse,
    LoopQuery,
    LoopsResponse,
    PipelineQuery,
    PipelinesResponse,
    SearchesResponse,
    SearchQuery,
)
from ..security import ConsoleError
from .read import READ_ERRORS, Models, Viewer


def _guard[T](build: Callable[[], T]) -> T:
    """A read model never raises on a missing or damaged store; anything else is a 503 with no detail."""
    try:
        return build()
    except ConsoleError:
        raise
    except Exception:  # noqa: BLE001 - the cause is never put in an answer
        raise ConsoleError(503, "workflow_view_unavailable", ["the view could not be built"]) from None


def build_workflow_router() -> APIRouter:
    router = APIRouter(prefix="/api", responses=READ_ERRORS)

    @router.get("/pipelines", response_model=PipelinesResponse)
    def pipelines_(rm: Models, _s: Viewer, q: Annotated[PipelineQuery, Query()]) -> Any:
        return _guard(lambda: pipelines.pipelines(rm, q))

    @router.get("/tuning", response_model=SearchesResponse)
    def tuning(rm: Models, _s: Viewer, q: Annotated[SearchQuery, Query()]) -> Any:
        return _guard(lambda: search.searches(rm, q))

    @router.get("/development", response_model=LoopsResponse)
    def development(rm: Models, _s: Viewer, q: Annotated[LoopQuery, Query()]) -> Any:
        return _guard(lambda: search.loops(rm, q))

    @router.get("/async-jobs", response_model=AsyncJobsResponse)
    def async_jobs(rm: Models, _s: Viewer, q: Annotated[AsyncJobQuery, Query()]) -> Any:
        return _guard(lambda: asyncjobs.async_jobs(rm, q))

    @router.get("/batch-jobs", response_model=BatchJobsResponse)
    def batch_jobs(rm: Models, _s: Viewer, q: Annotated[BatchJobQuery, Query()]) -> Any:
        return _guard(lambda: asyncjobs.batch_jobs(rm, q))

    return router
