/** Read queries of the screens (Y04): one hook per endpoint, polled, keyed by the page it asks for. */
import type { UseQueryResult } from "@tanstack/react-query";
import { stamp } from "../scope/sent";
import { useScopeQuery } from "../scope/useScope";
import { useApi } from "./context";
import type {
  Activity,
  ActivityNow,
  ActivityRecent,
  AsyncJobs,
  AsyncJobsQuery,
  BatchJobs,
  BatchJobsQuery,
  Budget,
  Candidate,
  Candidates,
  CandidatesQuery,
  CaseRuns,
  Cases,
  DashboardRows,
  DataCards,
  DataManifests,
  ExplanationState,
  InferenceGroups,
  JobSummary,
  EvaluationIntakes,
  EvaluationReports,
  JobsQuery,
  Jobs,
  KillSwitchRead,
  Loops,
  LoopsQuery,
  Overview,
  PageQuery,
  Pipelines,
  PipelinesQuery,
  QuickRuns,
  Releases,
  RowsPage,
  SearchQuery,
  Searches,
  ScopeQuery,
  TrackingExperiments,
  TrackingModels,
  TrackingRuns,
  TrackingRunsQuery,
  TrackingServer,
  TemporalServer,
} from "./client";
import type { ApiError } from "./errors";
import { usePolled } from "./polling";

type Q<T> = UseQueryResult<T, ApiError | Error>;

/**
 * The selection in the key of every scoped read (Y15): the Project and Model are part of what is asked, so switching
 * them is another query and never shows the rows of the previous selection. The scope is read here, from the address,
 * so a screen cannot forget it. The kill switch is the one read that does not carry it: it is one flag for the whole
 * factory, shared by the banner on every page, and a change of selection must not make it "unknown" for a moment.
 */
/** Record on the answer what it was asked for (the selection), so a note can compare it with what the answer says it did. */
async function sent<T extends object>(scope: ScopeQuery, request: Promise<T>): Promise<T> {
  return stamp(await request, scope);
}

function scopeKey(scope: ScopeQuery): readonly string[] {
  return [scope.project ?? "", scope.model ?? ""];
}

export function useOverview(): Q<Overview> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["overview", ...scopeKey(scope)], () => sent(scope, api.overview(scope)));
}
export function useCases(): Q<Cases> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["cases", ...scopeKey(scope)], () => sent(scope, api.cases(scope)));
}
export function useCandidates(q: CandidatesQuery): Q<Candidates> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["candidates", q.limit, q.offset, q.case ?? "", ...scopeKey(scope)], () => sent(scope, api.candidates({ ...q, ...scope })));
}
export function useCandidate(digest: string): Q<Candidate> {
  const api = useApi();
  return usePolled(["candidate", digest], () => api.candidate(digest));
}
export function useReleases(q: PageQuery): Q<Releases> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["releases", q.limit, q.offset, ...scopeKey(scope)], () => sent(scope, api.releases({ ...q, ...scope })));
}
export function useOperations(q: PageQuery): Q<RowsPage> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["operations", q.limit, q.offset, ...scopeKey(scope)], () => sent(scope, api.operations({ ...q, ...scope })));
}
export function usePermits(q: PageQuery): Q<RowsPage> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["permits", q.limit, q.offset, ...scopeKey(scope)], () => sent(scope, api.permits({ ...q, ...scope })));
}
export function useExperiments(q: PageQuery): Q<RowsPage> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["experiments", q.limit, q.offset, ...scopeKey(scope)], () => sent(scope, api.experiments({ ...q, ...scope })));
}
export function useInference(q: PageQuery): Q<DashboardRows> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["inference", q.limit, q.offset, ...scopeKey(scope)], () => sent(scope, api.inference({ ...q, ...scope })));
}
export function useInferenceByCandidate(q: PageQuery): Q<InferenceGroups> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["inference-by-candidate", q.limit, q.offset, ...scopeKey(scope)], () => sent(scope, api.inferenceByCandidate({ ...q, ...scope })));
}
export function useInferenceByRelease(q: PageQuery): Q<InferenceGroups> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["inference-by-release", q.limit, q.offset, ...scopeKey(scope)], () => sent(scope, api.inferenceByRelease({ ...q, ...scope })));
}
export function useInferenceByBackend(q: PageQuery): Q<InferenceGroups> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["inference-by-backend", q.limit, q.offset, ...scopeKey(scope)], () => sent(scope, api.inferenceByBackend({ ...q, ...scope })));
}
export function useInferenceJobSummary(q: PageQuery): Q<JobSummary> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["inference-job-summary", q.limit, q.offset, ...scopeKey(scope)], () => sent(scope, api.inferenceJobSummary({ ...q, ...scope })));
}
export function useInferenceExplanations(q: PageQuery): Q<ExplanationState> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["inference-explanations", q.limit, q.offset, ...scopeKey(scope)], () => sent(scope, api.inferenceExplanations({ ...q, ...scope })));
}
export function useDrift(q: PageQuery): Q<DashboardRows> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["drift", q.limit, q.offset, ...scopeKey(scope)], () => sent(scope, api.drift({ ...q, ...scope })));
}
export function useFeedback(q: PageQuery): Q<DashboardRows> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["feedback", q.limit, q.offset, ...scopeKey(scope)], () => sent(scope, api.feedback({ ...q, ...scope })));
}
export function useReviewQueue(q: PageQuery): Q<DashboardRows> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["review-queue", q.limit, q.offset, ...scopeKey(scope)], () => sent(scope, api.reviewQueue({ ...q, ...scope })));
}
export function useLedgerJobs(q: JobsQuery): Q<Jobs> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["ledger-jobs", q.limit, q.offset, q.case ?? "", q.state ?? "", ...scopeKey(scope)], () => sent(scope, api.ledgerJobs({ ...q, ...scope })));
}
export function useBudget(): Q<Budget> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["ledger-budget", ...scopeKey(scope)], () => sent(scope, api.ledgerBudget(scope)));
}
/** The kill switch is read every 2 s, by one query shared by the banner and the overview. */
export function useKillSwitch(): Q<KillSwitchRead> {
  const api = useApi();
  return usePolled(["kill-switch"], () => api.killSwitch(), "killSwitch");
}

export function usePipelines(q: PipelinesQuery): Q<Pipelines> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["pipelines", q.limit, q.offset, q.case ?? "", ...scopeKey(scope)], () => sent(scope, api.pipelines({ ...q, ...scope })));
}
export function useSearches(q: SearchQuery): Q<Searches> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["tuning", q.limit, q.offset, q.case ?? "", ...scopeKey(scope)], () => sent(scope, api.tuning({ ...q, ...scope })));
}
export function useLoops(q: LoopsQuery): Q<Loops> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["development", q.limit, q.offset, q.case ?? "", q.kind ?? "", ...scopeKey(scope)], () => sent(scope, api.development({ ...q, ...scope })));
}
export function useAsyncJobs(q: AsyncJobsQuery): Q<AsyncJobs> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["async-jobs", q.limit, q.offset, q.case ?? "", q.status ?? "", ...scopeKey(scope)], () => sent(scope, api.asyncJobs({ ...q, ...scope })));
}
export function useBatchJobs(q: BatchJobsQuery): Q<BatchJobs> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["batch-jobs", q.limit, q.offset, q.case ?? "", q.status ?? "", ...scopeKey(scope)], () => sent(scope, api.batchJobs({ ...q, ...scope })));
}
export function useQuickRuns(q: PageQuery): Q<QuickRuns> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["quick", q.limit, q.offset, ...scopeKey(scope)], () => sent(scope, api.quickRuns({ ...q, ...scope })));
}
export function useTrackingExperiments(q: PageQuery): Q<TrackingExperiments> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["tracking-experiments", q.limit, q.offset, ...scopeKey(scope)], () => sent(scope, api.trackingExperiments({ ...q, ...scope })));
}
export function useTrackingRuns(q: TrackingRunsQuery): Q<TrackingRuns> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["tracking-runs", q.limit, q.offset, q.experiment ?? "", ...scopeKey(scope)], () => sent(scope, api.trackingRuns({ ...q, ...scope })));
}
/** Where the MLflow UI is (Y41). The answer is about the factory's one server: the selection is sent like every global read, and only echoed. */
export function useTrackingServer(): Q<TrackingServer> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["tracking-server", ...scopeKey(scope)], () => sent(scope, api.trackingServer(scope)));
}
/** Where the Temporal UI is (Y42). The answer is about the factory's one server: the selection is sent like every global read, and only echoed. */
export function useTemporalServer(): Q<TemporalServer> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["temporal-server", ...scopeKey(scope)], () => sent(scope, api.temporalServer(scope)));
}
export function useTrackingModels(q: PageQuery): Q<TrackingModels> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["tracking-models", q.limit, q.offset, ...scopeKey(scope)], () => sent(scope, api.trackingModels({ ...q, ...scope })));
}
export function useEvaluationReports(q: PageQuery): Q<EvaluationReports> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["evaluations", q.limit, q.offset, ...scopeKey(scope)], () => sent(scope, api.evaluationReports({ ...q, ...scope })));
}
export function useEvaluationIntakes(q: PageQuery): Q<EvaluationIntakes> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["evaluation-intakes", q.limit, q.offset, ...scopeKey(scope)], () => sent(scope, api.evaluationIntakes({ ...q, ...scope })));
}
export function useDataManifests(q: PageQuery): Q<DataManifests> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["data-manifests", q.limit, q.offset, ...scopeKey(scope)], () => sent(scope, api.dataManifests({ ...q, ...scope })));
}
export function useDataCards(): Q<DataCards> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["data-cards", ...scopeKey(scope)], () => sent(scope, api.dataCards(scope)));
}
export function useActivity(q: PageQuery): Q<Activity> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["activity", q.limit, q.offset, ...scopeKey(scope)], () => sent(scope, api.activity({ ...q, ...scope })));
}
/** What is running now (Y39). The answer is about the whole factory, so no Project or Model is sent. */
export function useActivityNow(): Q<ActivityNow> {
  const api = useApi();
  return usePolled(["activity-now"], () => api.activityNow());
}
export function useActivityRecent(): Q<ActivityRecent> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["activity-recent", ...scopeKey(scope)], () => sent(scope, api.activityRecent(scope)));
}
export function useCaseRuns(): Q<CaseRuns> {
  const api = useApi();
  const scope = useScopeQuery();
  return usePolled(["data-runs", ...scopeKey(scope)], () => sent(scope, api.dataRuns(scope)));
}
