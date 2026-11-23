/** Read queries of the screens (Y04): one hook per endpoint, polled, keyed by the page it asks for. */
import type { UseQueryResult } from "@tanstack/react-query";
import { useApi } from "./context";
import type {
  AsyncJobs,
  AsyncJobsQuery,
  BatchJobs,
  BatchJobsQuery,
  Budget,
  Candidate,
  Candidates,
  CandidatesQuery,
  Cases,
  DashboardRows,
  JobsQuery,
  Jobs,
  KillSwitchRead,
  Loops,
  LoopsQuery,
  Overview,
  PageQuery,
  Pipelines,
  PipelinesQuery,
  Releases,
  RowsPage,
  SearchQuery,
  Searches,
} from "./client";
import type { ApiError } from "./errors";
import { usePolled } from "./polling";

type Q<T> = UseQueryResult<T, ApiError | Error>;

export function useOverview(): Q<Overview> {
  const api = useApi();
  return usePolled(["overview"], () => api.overview());
}
export function useCases(): Q<Cases> {
  const api = useApi();
  return usePolled(["cases"], () => api.cases());
}
export function useCandidates(q: CandidatesQuery): Q<Candidates> {
  const api = useApi();
  return usePolled(["candidates", q.limit, q.offset, q.case ?? ""], () => api.candidates(q));
}
export function useCandidate(digest: string): Q<Candidate> {
  const api = useApi();
  return usePolled(["candidate", digest], () => api.candidate(digest));
}
export function useReleases(q: PageQuery): Q<Releases> {
  const api = useApi();
  return usePolled(["releases", q.limit, q.offset], () => api.releases(q));
}
export function useOperations(q: PageQuery): Q<RowsPage> {
  const api = useApi();
  return usePolled(["operations", q.limit, q.offset], () => api.operations(q));
}
export function usePermits(q: PageQuery): Q<RowsPage> {
  const api = useApi();
  return usePolled(["permits", q.limit, q.offset], () => api.permits(q));
}
export function useExperiments(q: PageQuery): Q<RowsPage> {
  const api = useApi();
  return usePolled(["experiments", q.limit, q.offset], () => api.experiments(q));
}
export function useInference(q: PageQuery): Q<DashboardRows> {
  const api = useApi();
  return usePolled(["inference", q.limit, q.offset], () => api.inference(q));
}
export function useDrift(q: PageQuery): Q<DashboardRows> {
  const api = useApi();
  return usePolled(["drift", q.limit, q.offset], () => api.drift(q));
}
export function useFeedback(q: PageQuery): Q<DashboardRows> {
  const api = useApi();
  return usePolled(["feedback", q.limit, q.offset], () => api.feedback(q));
}
export function useReviewQueue(q: PageQuery): Q<DashboardRows> {
  const api = useApi();
  return usePolled(["review-queue", q.limit, q.offset], () => api.reviewQueue(q));
}
export function useLedgerJobs(q: JobsQuery): Q<Jobs> {
  const api = useApi();
  return usePolled(["ledger-jobs", q.limit, q.offset, q.case ?? "", q.state ?? ""], () => api.ledgerJobs(q));
}
export function useBudget(): Q<Budget> {
  const api = useApi();
  return usePolled(["ledger-budget"], () => api.ledgerBudget());
}
/** The kill switch is read every 2 s, by one query shared by the banner and the overview. */
export function useKillSwitch(): Q<KillSwitchRead> {
  const api = useApi();
  return usePolled(["kill-switch"], () => api.killSwitch(), "killSwitch");
}

export function usePipelines(q: PipelinesQuery): Q<Pipelines> {
  const api = useApi();
  return usePolled(["pipelines", q.limit, q.offset, q.case ?? ""], () => api.pipelines(q));
}
export function useSearches(q: SearchQuery): Q<Searches> {
  const api = useApi();
  return usePolled(["tuning", q.limit, q.offset, q.case ?? ""], () => api.tuning(q));
}
export function useLoops(q: LoopsQuery): Q<Loops> {
  const api = useApi();
  return usePolled(["development", q.limit, q.offset, q.case ?? "", q.kind ?? ""], () => api.development(q));
}
export function useAsyncJobs(q: AsyncJobsQuery): Q<AsyncJobs> {
  const api = useApi();
  return usePolled(["async-jobs", q.limit, q.offset, q.case ?? "", q.status ?? ""], () => api.asyncJobs(q));
}
export function useBatchJobs(q: BatchJobsQuery): Q<BatchJobs> {
  const api = useApi();
  return usePolled(["batch-jobs", q.limit, q.offset, q.case ?? "", q.status ?? ""], () => api.batchJobs(q));
}
