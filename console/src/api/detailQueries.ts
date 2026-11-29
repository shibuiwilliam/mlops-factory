/**
 * The reads of the detail screens (Y18): one resource by its id. They are separate from `queries.ts` because they are
 * not scoped reads: a detail is addressed by its id and takes no Project (the backend's `by_id` class), so these
 * queries carry no selection, in the request or in the key, exactly like the candidate's.
 */
import type { UseQueryResult } from "@tanstack/react-query";
import { useApi } from "./context";
import type {
  CandidateDevMetrics,
  CaseDetail,
  EvaluationReportDetail,
  ExperimentDetail,
  JobDetail,
  LoopDetail,
  PermitDetail,
  QuickRunDetail,
  ReleaseDetail,
  TrackingExperimentDetail,
  TrackingRunDetail,
  WorkflowDetail,
} from "./client";
import type { ApiError } from "./errors";
import { usePolled } from "./polling";

type Q<T> = UseQueryResult<T, ApiError | Error>;

export function useCaseDetail(name: string): Q<CaseDetail> {
  const api = useApi();
  return usePolled(["case-detail", name], () => api.caseDetail(name));
}
export function useReleaseDetail(id: string): Q<ReleaseDetail> {
  const api = useApi();
  return usePolled(["release-detail", id], () => api.releaseDetail(id));
}
export function usePermitDetail(id: string): Q<PermitDetail> {
  const api = useApi();
  return usePolled(["permit-detail", id], () => api.permitDetail(id));
}
export function useWorkflowDetail(id: string): Q<WorkflowDetail> {
  const api = useApi();
  return usePolled(["workflow-detail", id], () => api.workflowDetail(id));
}
export function useExperimentDetail(request: string): Q<ExperimentDetail> {
  const api = useApi();
  return usePolled(["experiment-detail", request], () => api.experimentDetail(request));
}
export function useLoopDetail(loop: string): Q<LoopDetail> {
  const api = useApi();
  return usePolled(["loop-detail", loop], () => api.loopDetail(loop));
}
export function useJobDetail(id: string): Q<JobDetail> {
  const api = useApi();
  return usePolled(["job-detail", id], () => api.jobDetail(id));
}
export function useQuickDetail(id: string): Q<QuickRunDetail> {
  const api = useApi();
  return usePolled(["quick-detail", id], () => api.quickDetail(id));
}
export function useTrackingExperimentDetail(id: string): Q<TrackingExperimentDetail> {
  const api = useApi();
  return usePolled(["tracking-experiment-detail", id], () => api.trackingExperimentDetail(id));
}
export function useTrackingRunDetail(id: string): Q<TrackingRunDetail> {
  const api = useApi();
  return usePolled(["tracking-run-detail", id], () => api.trackingRunDetail(id));
}
export function useEvaluationReport(id: string): Q<EvaluationReportDetail> {
  const api = useApi();
  return usePolled(["evaluation-report", id], () => api.evaluationReport(id));
}
export function useCandidateDevMetrics(digest: string): Q<CandidateDevMetrics> {
  const api = useApi();
  return usePolled(["candidate-dev-metrics", digest], () => api.candidateDevMetrics(digest));
}
