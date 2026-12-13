"""`GET /api/...` read endpoints (Y02). Read-only: every route is a GET, nothing writes to the ledger.

| route | answer |
|---|---|
| `/api/overview` | state, budget, kill switch, running processes |
| `/api/cases` | the six cases: contract versions, baseline and comparison models, current candidate |
| `/api/candidates`, `/api/candidates/{digest}` | digest, case, registry version, card, explanation, backend |
| `/api/releases` | release records, the route of each case (current and retained slot), active operations |
| `/api/releases/operations`, `/permits`, `/experiments` | deploy/rollback operations, permits, A/B plans |
| `/api/cases/{case}`, `/api/releases/{release}`, `/api/permits/{permit}` | one case, release, permit (Y18) |
| `/api/pipelines/{workflow}`, `/api/experiments/{request}`, `/api/jobs/{job}` | one workflow, request, job |
| `/api/quick`, `/api/quick/{run}` | the quick modeling runs (Y31): a page, and one run |
| `/api/tracking`, `/runs`, `/models` | the MLflow experiments, runs and registered models (Y32): pages |
| `/api/tracking/experiments/{experiment}`, `/api/tracking/runs/{mlrun}` | one experiment, one run |
| `/api/tracking/server` | where the MLflow UI is (loopback base of its record, or why none; Y41) |
| `/api/temporal/server` | where the Temporal UI is (loopback base of its record, or why none; Y42) |
| `/api/evaluations`, `/intakes`, `/{report}` | evaluation reports and acceptance intake rows (Y33) |
| `/api/devmetrics/{digest}` | the dev metrics recorded for a candidate's tracking run (Y33) |
| `/api/development/{loop}` | one experiment loop: its proposals, results, stop reason and search (Y34) |
| `/api/data/manifests`, `/cards`, `/runs` | data manifests, Data and Model Cards, case runs (Y35) |
| `/api/inference` | request, error and latency aggregates |
| `/api/inference/by-candidate`, `/by-release`, `/by-backend` | answered attempts by group (Y36) |
| `/api/inference/job-summary`, `/explanations` | batch and async job counts; explanation state (Y36) |
| `/api/activity`, `/api/activity/recent` | every recorded run in one time series; two Overview counts (Y37) |
| `/api/activity/now` | what is running now, else the latest failure and completion; a light read (Y39) |
| `/api/drift`, `/api/feedback`, `/api/review-queue` | the dashboard's drift, label/quality and review rows |
| `/api/ledger/jobs`, `/api/ledger/budget`, `/api/kill-switch` | jobs, budget, the stop flag (read now) |

Reading is open (ADR-0072; there is no login, ADR-0073): anyone who reaches the console gets the same answers.

Every route but the by-id and health routes takes the optional `project` (a case) and `model` (a model of
that case): a closed vocabulary, else 422; `model` needs `project`. The answer carries a `scope` that says
what that did: `none` (no project), `filtered`, `partial` (with the sections left unfiltered) or `global`
(about the whole factory: `/api/overview`, `/api/ledger/budget`, `/api/kill-switch`). The decision for every
route, and why, is in `readmodels/scope.py`; a test lists every route against it.

Lists take `limit` (at most 100, else 422) and `offset`; unknown query parameters are refused.

The detail routes (a candidate's and the six of Y18) are addressed by an id and are class `by_id`: they take
no `project`, carry no `scope`, and answer 422 for an id of the wrong shape, 404 for an id that names nothing,
and 503 when the store they read cannot be read at all.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request

from mlops_factory.paths import FactoryPaths

from ..readmodels import (
    activity,
    activity_now,
    api,
    data_reports,
    details,
    evaluations,
    loop_detail,
    quick,
    temporal_server,
    tracking,
    tracking_server,
)
from ..readmodels import inference as inference_breakdown
from ..readmodels.activity_models import ActivityNowResponse, ActivityRecentResponse, ActivityResponse
from ..readmodels.dashboard import DashboardUnavailable, ReadModels, StoreUnreadable
from ..readmodels.data_reports_models import (
    CardsResponse,
    ManifestsQuery,
    ManifestsResponse,
    RunsResponse,
)
from ..readmodels.detail_models import (
    CaseDetailResponse,
    ExperimentDetailResponse,
    JobDetailResponse,
    PermitDetailResponse,
    ReleaseDetailResponse,
    WorkflowDetailResponse,
)
from ..readmodels.evaluations_models import (
    CandidateDevMetricsResponse,
    EvaluationIntakesResponse,
    EvaluationReportResponse,
    EvaluationReportsResponse,
    EvaluationsQuery,
)
from ..readmodels.inference_models import (
    ExplanationStateResponse,
    InferenceGroupsResponse,
    JobSummaryResponse,
)
from ..readmodels.loop_detail_models import LOOP_ID_PATTERN, MAX_LOOP_ID, LoopDetailResponse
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
    ScopeOnlyQuery,
)
from ..readmodels.quick_models import (
    RUN_ID_PATTERN,
    QuickRunDetailResponse,
    QuickRunsQuery,
    QuickRunsResponse,
)
from ..readmodels.tracking_models import (
    EXPERIMENT_ID_PATTERN,
    TrackingExperimentDetailResponse,
    TrackingExperimentsResponse,
    TrackingModelsResponse,
    TrackingQuery,
    TrackingRunDetailResponse,
    TrackingRunsQuery,
    TrackingRunsResponse,
    TrackingServerResponse,
)
from ..readmodels.tracking_models import RUN_ID_PATTERN as MLFLOW_RUN_PATTERN
from ..readmodels.vocab import NAME_PATTERN
from ..readmodels.wf_models import TemporalServerResponse
from ..schemas import ErrorResponse
from ..security import ConsoleError

_LOCK = threading.Lock()
_SINGLE = ("project", "model", "case", "experiment")  # named by this code: safe to echo
READ_ERRORS: dict[int | str, dict[str, Any]] = {
    404: {"model": ErrorResponse, "description": "no such resource"},
    422: {"model": ErrorResponse, "description": "invalid query (field names only)"},
    503: {"model": ErrorResponse, "description": "the read model could not be built"},
}


def read_models(request: Request) -> ReadModels:
    """The read models of this app (created once, on first use, from the runtime's project paths)."""
    for key in _SINGLE:  # a repeated parameter would be "the last one wins": refused, as an unknown one is
        if len(request.query_params.getlist(key)) > 1:
            raise ConsoleError(422, "invalid_request", [f"query.{key}: repeated"])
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


def _guard[T](fn: Callable[..., T], *args: Any) -> T:
    try:
        return fn(*args)
    except DashboardUnavailable:
        raise ConsoleError(
            503, "dashboard_unavailable", ["the dashboard read model could not be built"]
        ) from None


def _tracking[T](build: Callable[[], T]) -> T:
    """A Tracking list: an unexpected failure is 503 with a fixed code (the cause is never put in an
    answer; a store that cannot be read is an answer of its own, not a failure)."""
    try:
        return build()
    except ConsoleError:
        raise
    except Exception:  # noqa: BLE001 - the cause is never put in an answer
        raise ConsoleError(503, "tracking_unavailable", ["the tracking store could not be read"]) from None


def _temporal[T](build: Callable[[], T]) -> T:
    """The Temporal server record (Y42): an unexpected failure is 503 with a fixed code, the cause is never
    put in an answer."""
    try:
        return build()
    except ConsoleError:
        raise
    except Exception:  # noqa: BLE001 - the cause is never put in an answer
        raise ConsoleError(
            503, "temporal_unavailable", ["the Temporal server record could not be read"]
        ) from None


def _inference[T](build: Callable[[], T]) -> T:
    """A list of the Inference supplement: an unexpected failure is 503 with a fixed code (a store that cannot
    be read is an answer of its own, not a failure)."""
    try:
        return build()
    except ConsoleError:
        raise
    except Exception:  # noqa: BLE001 - the cause is never put in an answer
        raise ConsoleError(
            503, "inference_unavailable", ["the inference records could not be read"]
        ) from None


def _evaluations[T](build: Callable[[], T]) -> T:
    """An Evaluations list: an unexpected failure is 503 with a fixed code (a report or a ledger that cannot
    be read is an answer of its own, not a failure)."""
    try:
        return build()
    except ConsoleError:
        raise
    except Exception:  # noqa: BLE001 - the cause is never put in an answer
        raise ConsoleError(503, "evaluations_unavailable", ["the evaluations could not be read"]) from None


def _data[T](build: Callable[[], T]) -> T:
    """A Data & Reports list: an unexpected failure is 503 with a fixed code (a file or a ledger that cannot
    be read is an answer of its own, not a failure)."""
    try:
        return build()
    except ConsoleError:
        raise
    except Exception:  # noqa: BLE001 - the cause is never put in an answer
        raise ConsoleError(503, "data_unavailable", ["the data and reports could not be read"]) from None


def _activity[T](build: Callable[[], T]) -> T:
    """The Activity answers: an unexpected failure is 503 with a fixed code (a source that cannot be read is
    an answer of its own, not a failure)."""
    try:
        return build()
    except ConsoleError:
        raise
    except Exception:  # noqa: BLE001 - the cause is never put in an answer
        raise ConsoleError(503, "activity_unavailable", ["the activity could not be read"]) from None


def _by_id[T](what: str, shape: str, text: str, build: Callable[[], T | None]) -> T:
    """The answer of a detail route: 422 when `text` is not the shape of an id (no read is made), 404 when it
    names nothing, 503 when what it reads cannot be read at all. No message carries the id back."""
    if re.fullmatch(shape, text) is None:
        raise ConsoleError(422, f"invalid_{what}", [f"the path is not a {what} id"])
    try:
        found = build()
    except StoreUnreadable:
        raise ConsoleError(503, f"{what}_unavailable", [f"the {what} could not be read"]) from None
    except DashboardUnavailable:
        raise ConsoleError(
            503, "dashboard_unavailable", ["the dashboard read model could not be built"]
        ) from None
    except ConsoleError:
        raise
    except Exception:  # noqa: BLE001 - the cause is never put in an answer
        raise ConsoleError(503, f"{what}_unavailable", [f"the {what} could not be read"]) from None
    if found is None:
        raise ConsoleError(404, "not_found", [f"no such {what}"])
    return found


def no_query(request: Request) -> None:
    """A route addressed by an id accepts no query parameter at all (not `project`, `model` or `case`, not a
    page): the id is everything it is asked, so a parameter that would have filtered it is refused, never
    ignored."""
    names = sorted(set(request.query_params.keys()))
    if names:
        shown = [f"query.{n}: not accepted" for n in names[:5] if re.fullmatch(r"[A-Za-z_]{1,24}", n)]
        raise ConsoleError(422, "invalid_request", shown or ["query: a parameter is not accepted"])


NoQuery = Depends(no_query)


def build_read_router() -> APIRouter:
    router = APIRouter(prefix="/api", responses=READ_ERRORS)

    @router.get("/overview", response_model=OverviewResponse)
    def overview(rm: Models, q: Annotated[ScopeOnlyQuery, Query()]) -> OverviewResponse:
        return _guard(api.overview, rm, q)

    @router.get("/cases", response_model=CasesResponse)
    def cases(rm: Models, q: Annotated[ScopeOnlyQuery, Query()]) -> CasesResponse:
        return _guard(api.cases, rm, q)

    @router.get("/candidates", response_model=CandidatesResponse)
    def candidates(rm: Models, q: Annotated[CaseFilterQuery, Query()]) -> CandidatesResponse:
        return api.candidates(rm, q)

    @router.get("/candidates/{digest}", response_model=CandidateResponse, dependencies=[NoQuery])
    def candidate(digest: str, rm: Models) -> CandidateResponse:
        if re.fullmatch(r"sha256:[0-9a-f]{64}", digest) is None:
            raise ConsoleError(422, "invalid_digest", ["the path is not a sha256 digest"])
        try:
            found = api.candidate(rm, digest)
        except (StoreUnreadable, DashboardUnavailable):
            raise ConsoleError(503, "candidate_unavailable", ["the candidate could not be read"]) from None
        if found is None:
            raise ConsoleError(404, "not_found", ["no such candidate"])
        return found

    @router.get("/releases", response_model=ReleasesResponse)
    def releases(rm: Models, q: Annotated[PageQuery, Query()]) -> ReleasesResponse:
        return _guard(api.releases, rm, q)

    @router.get("/releases/operations", response_model=RowsResponse)
    def operations(rm: Models, q: Annotated[PageQuery, Query()]) -> RowsResponse:
        return api.operations(rm, q)

    @router.get("/releases/permits", response_model=RowsResponse)
    def permits(rm: Models, q: Annotated[PageQuery, Query()]) -> RowsResponse:
        return api.permits(rm, q)

    @router.get("/releases/experiments", response_model=RowsResponse)
    def experiments(rm: Models, q: Annotated[PageQuery, Query()]) -> RowsResponse:
        return api.experiments(rm, q)

    # -- the detail routes (Y18): by id, after the literal `/releases/...` routes, which they must not shadow
    @router.get("/cases/{case}", response_model=CaseDetailResponse, dependencies=[NoQuery])
    def case_detail(case: str, rm: Models) -> CaseDetailResponse:
        return _by_id(
            "case",
            # a name has this shape (a case id: `anomaly_demo`); one that is not a case is not found (404)
            r"[a-z]{1,32}(?:_demo)?",
            case,
            lambda: details.case_detail(rm, case),
        )

    @router.get("/releases/{release}", response_model=ReleaseDetailResponse, dependencies=[NoQuery])
    def release_detail(release: str, rm: Models) -> ReleaseDetailResponse:
        return _by_id("release", r"rel-[0-9a-f]{64}", release, lambda: details.release_detail(rm, release))

    @router.get("/permits/{permit}", response_model=PermitDetailResponse, dependencies=[NoQuery])
    def permit_detail(permit: str, rm: Models) -> PermitDetailResponse:
        return _by_id("permit", r"permit-[0-9a-f]{16}", permit, lambda: details.permit_detail(rm, permit))

    @router.get("/pipelines/{workflow}", response_model=WorkflowDetailResponse, dependencies=[NoQuery])
    def workflow_detail(workflow: str, rm: Models) -> WorkflowDetailResponse:
        return _by_id(
            "workflow",
            details.WORKFLOW_ID_RX.pattern,
            workflow,
            lambda: details.workflow_detail(rm, workflow),
        )

    @router.get("/experiments/{request}", response_model=ExperimentDetailResponse, dependencies=[NoQuery])
    def experiment_detail(request: str, rm: Models) -> ExperimentDetailResponse:
        return _by_id(
            "request",
            NAME_PATTERN,
            request,
            lambda: details.experiment_detail(rm, request),
        )

    @router.get("/jobs/{job}", response_model=JobDetailResponse, dependencies=[NoQuery])
    def job_detail(job: str, rm: Models) -> JobDetailResponse:
        return _by_id(
            "job",
            r"job-[0-9a-f]{16}|ij-[0-9]{10}-[0-9]{10}-[0-9]{9}|bj-[0-9a-f]{16}",
            job,
            lambda: details.job_detail(rm, job),
        )

    # -- the Quick screens (Y31): the runs of `factory quick run`, from two files of each run
    @router.get("/quick", response_model=QuickRunsResponse)
    def quick_runs(rm: Models, q: Annotated[QuickRunsQuery, Query()]) -> QuickRunsResponse:
        try:
            return quick.quick_runs(rm, q)
        except ConsoleError:
            raise
        except Exception:  # noqa: BLE001 - the cause is never put in an answer
            raise ConsoleError(503, "quick_unavailable", ["the quick runs could not be read"]) from None

    @router.get("/quick/{run}", response_model=QuickRunDetailResponse, dependencies=[NoQuery])
    def quick_detail(run: str, rm: Models) -> QuickRunDetailResponse:
        return _by_id("run", RUN_ID_PATTERN, run, lambda: quick.run_detail(rm, run))

    # -- the Tracking screens (Y32): the MLflow store, read-only (mlflow is not imported)
    @router.get("/tracking", response_model=TrackingExperimentsResponse)
    def tracking_experiments(rm: Models, q: Annotated[TrackingQuery, Query()]) -> TrackingExperimentsResponse:
        return _tracking(lambda: tracking.experiments(rm, q))

    @router.get("/tracking/runs", response_model=TrackingRunsResponse)
    def tracking_runs(rm: Models, q: Annotated[TrackingRunsQuery, Query()]) -> TrackingRunsResponse:
        return _tracking(lambda: tracking.runs(rm, q))

    @router.get("/tracking/server", response_model=TrackingServerResponse)
    def tracking_server_read(
        request: Request, rm: Models, q: Annotated[ScopeOnlyQuery, Query()]
    ) -> TrackingServerResponse:
        port = getattr(request.app.state.console, "port", None)
        return _tracking(lambda: tracking_server.read(rm, q, port if isinstance(port, int) else None))

    # -- where the Temporal UI is (Y42): the server's record and process, never a call
    @router.get("/temporal/server", response_model=TemporalServerResponse)
    def temporal_server_read(
        request: Request, rm: Models, q: Annotated[ScopeOnlyQuery, Query()]
    ) -> TemporalServerResponse:
        port = getattr(request.app.state.console, "port", None)
        return _temporal(lambda: temporal_server.read(rm, q, port if isinstance(port, int) else None))

    @router.get("/tracking/models", response_model=TrackingModelsResponse)
    def tracking_models(rm: Models, q: Annotated[TrackingQuery, Query()]) -> TrackingModelsResponse:
        return _tracking(lambda: tracking.models(rm, q))

    @router.get(
        "/tracking/experiments/{experiment}",
        response_model=TrackingExperimentDetailResponse,
        dependencies=[NoQuery],
    )
    def tracking_experiment(experiment: str, rm: Models) -> TrackingExperimentDetailResponse:
        return _by_id(
            "mlflow_experiment",
            EXPERIMENT_ID_PATTERN,
            experiment,
            lambda: tracking.experiment_detail(rm, experiment),
        )

    @router.get("/tracking/runs/{mlrun}", response_model=TrackingRunDetailResponse, dependencies=[NoQuery])
    def tracking_run(mlrun: str, rm: Models) -> TrackingRunDetailResponse:
        # (the path parameter has no `_`: the tests find the frontend's routes by `[a-z0-9/{}-]`)
        return _by_id("mlflow_run", MLFLOW_RUN_PATTERN, mlrun, lambda: tracking.run_detail(rm, mlrun))

    # -- the Evaluations screens (Y33): reports and intake rows, view only (nothing runs or issues anything)
    @router.get("/evaluations", response_model=EvaluationReportsResponse)
    def evaluation_reports(rm: Models, q: Annotated[EvaluationsQuery, Query()]) -> EvaluationReportsResponse:
        return _evaluations(lambda: evaluations.reports(rm, q))

    @router.get("/evaluations/intakes", response_model=EvaluationIntakesResponse)
    def evaluation_intakes(rm: Models, q: Annotated[EvaluationsQuery, Query()]) -> EvaluationIntakesResponse:
        return _evaluations(lambda: evaluations.intakes(rm, q))

    # after the literal `/evaluations/intakes`, which it must not shadow
    @router.get("/evaluations/{report}", response_model=EvaluationReportResponse, dependencies=[NoQuery])
    def evaluation_report(report: str, rm: Models) -> EvaluationReportResponse:
        return _by_id("report", r"sha256:[0-9a-f]{64}", report, lambda: evaluations.report_detail(rm, report))

    @router.get("/devmetrics/{digest}", response_model=CandidateDevMetricsResponse, dependencies=[NoQuery])
    def candidate_dev_metrics(digest: str, rm: Models) -> CandidateDevMetricsResponse:
        return _by_id(
            "candidate",
            r"sha256:[0-9a-f]{64}",
            digest,
            lambda: evaluations.candidate_dev_metrics(rm, digest),
        )

    # -- one experiment loop (Y34): view only; the list of loops is `/api/development` (workflows.py)
    @router.get("/development/{loop}", response_model=LoopDetailResponse, dependencies=[NoQuery])
    def development_loop(loop: str, rm: Models) -> LoopDetailResponse:
        return _by_id(
            "loop",
            rf"(?=[a-z0-9_-]{{1,{MAX_LOOP_ID}}}$){LOOP_ID_PATTERN}",
            loop,
            lambda: loop_detail.loop_detail(rm, loop),
        )

    # -- Data & Reports (Y35): manifests, cards and case runs, view only (nothing fetches, writes or runs)
    @router.get("/data/manifests", response_model=ManifestsResponse)
    def data_manifests(rm: Models, q: Annotated[ManifestsQuery, Query()]) -> ManifestsResponse:
        return _data(lambda: data_reports.manifests(rm, q))

    @router.get("/data/cards", response_model=CardsResponse)
    def data_cards(rm: Models, q: Annotated[ScopeOnlyQuery, Query()]) -> CardsResponse:
        return _data(lambda: data_reports.cards(rm, q))

    @router.get("/data/runs", response_model=RunsResponse)
    def data_runs(rm: Models, q: Annotated[ScopeOnlyQuery, Query()]) -> RunsResponse:
        return _data(lambda: data_reports.runs(rm, q))

    # -- the Activity time series (Y37): every recorded run, view only (nothing starts anything)
    @router.get("/activity", response_model=ActivityResponse)
    def activity_series(rm: Models, q: Annotated[PageQuery, Query()]) -> ActivityResponse:
        return _activity(lambda: activity.activity(rm, q))

    @router.get("/activity/recent", response_model=ActivityRecentResponse)
    def activity_recent(rm: Models, q: Annotated[ScopeOnlyQuery, Query()]) -> ActivityRecentResponse:
        return _activity(lambda: activity.recent(rm, q))

    @router.get("/activity/now", response_model=ActivityNowResponse)
    def activity_now_read(rm: Models, q: Annotated[ScopeOnlyQuery, Query()]) -> ActivityNowResponse:
        return _activity(lambda: activity_now.now(rm, q))

    @router.get("/inference", response_model=DashboardRowsResponse)
    def inference(rm: Models, q: Annotated[PageQuery, Query()]) -> DashboardRowsResponse:
        return _guard(api.inference, rm, q)

    # -- the Inference supplement (Y36): aggregates only; a store that cannot be read is an answer of its own
    @router.get("/inference/by-candidate", response_model=InferenceGroupsResponse)
    def inference_by_candidate(rm: Models, q: Annotated[PageQuery, Query()]) -> InferenceGroupsResponse:
        return _inference(lambda: inference_breakdown.by_candidate(rm, q))

    @router.get("/inference/by-release", response_model=InferenceGroupsResponse)
    def inference_by_release(rm: Models, q: Annotated[PageQuery, Query()]) -> InferenceGroupsResponse:
        return _inference(lambda: inference_breakdown.by_release(rm, q))

    @router.get("/inference/by-backend", response_model=InferenceGroupsResponse)
    def inference_by_backend(rm: Models, q: Annotated[PageQuery, Query()]) -> InferenceGroupsResponse:
        return _inference(lambda: inference_breakdown.by_backend(rm, q))

    @router.get("/inference/job-summary", response_model=JobSummaryResponse)
    def inference_job_summary(rm: Models, q: Annotated[PageQuery, Query()]) -> JobSummaryResponse:
        return _inference(lambda: inference_breakdown.job_summary(rm, q))

    @router.get("/inference/explanations", response_model=ExplanationStateResponse)
    def inference_explanations(rm: Models, q: Annotated[PageQuery, Query()]) -> ExplanationStateResponse:
        return _inference(lambda: inference_breakdown.explanations(rm, q))

    @router.get("/drift", response_model=DashboardRowsResponse)
    def drift(rm: Models, q: Annotated[PageQuery, Query()]) -> DashboardRowsResponse:
        return _guard(api.drift, rm, q)

    @router.get("/feedback", response_model=DashboardRowsResponse)
    def feedback(rm: Models, q: Annotated[PageQuery, Query()]) -> DashboardRowsResponse:
        return _guard(api.feedback, rm, q)

    @router.get("/review-queue", response_model=DashboardRowsResponse)
    def review_queue(rm: Models, q: Annotated[PageQuery, Query()]) -> DashboardRowsResponse:
        return _guard(api.review_queue, rm, q)

    @router.get("/ledger/jobs", response_model=JobsResponse)
    def ledger_jobs(rm: Models, q: Annotated[JobQuery, Query()]) -> JobsResponse:
        return _guard(api.jobs, rm, q)

    @router.get("/ledger/budget", response_model=BudgetResponse)
    def ledger_budget(rm: Models, q: Annotated[ScopeOnlyQuery, Query()]) -> BudgetResponse:
        return _guard(api.budget, rm, q)

    @router.get("/kill-switch", response_model=KillSwitchResponse)
    def kill_switch(rm: Models, q: Annotated[ScopeOnlyQuery, Query()]) -> KillSwitchResponse:
        return _guard(api.kill_switch, rm, q)

    return router
