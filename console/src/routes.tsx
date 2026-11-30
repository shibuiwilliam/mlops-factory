import type { ComponentType } from "react";
import { CandidateDetail } from "./views/CandidateDetail";
import { CaseDetail } from "./views/CaseDetail";
import { ExperimentDetail } from "./views/ExperimentDetail";
import { JobDetail } from "./views/JobDetail";
import { QuickDetail } from "./views/QuickDetail";
import { PermitDetail } from "./views/PermitDetail";
import { ReleaseDetail } from "./views/ReleaseDetail";
import { WorkflowDetail } from "./views/WorkflowDetail";
import { Candidates } from "./views/Candidates";
import { AsyncJobs } from "./views/AsyncJobs";
import { Cases } from "./views/Cases";
import { DataReports } from "./views/DataReports";
import { Activity } from "./views/Activity";
import { Development } from "./views/Development";
import { EvaluationDetail } from "./views/EvaluationDetail";
import { Evaluations } from "./views/Evaluations";
import { Inference } from "./views/Inference";
import { LoopDetail } from "./views/LoopDetail";
import { Ledger } from "./views/Ledger";
import { Monitoring } from "./views/Monitoring";
import { Operations } from "./views/Operations";
import { Overview } from "./views/Overview";
import { Pipelines } from "./views/Pipelines";
import { Quick } from "./views/Quick";
import { Tracking } from "./views/Tracking";
import { TrackingExperiment } from "./views/TrackingExperiment";
import { TrackingRun } from "./views/TrackingRun";
import { Releases } from "./views/Releases";
import { Search } from "./views/Search";
import { GettingStarted } from "./views/GettingStarted";

export interface ViewRoute {
  readonly path: string;
  readonly View: ComponentType;
}

/**
 * The views that exist (Y04, Y05). The detail screens (Y18) are addressed by an id; `links/resources.ts` lists their
 * patterns (`DETAIL_PATTERNS`) and a test keeps that list equal to the routes here. A navigation entry whose `task` is null must have a route here, and every
 * `View` named here has a test file `views/<View>.test.tsx` (checked by tests/unit/test_y04_views.py).
 * An entry of `nav.ts` that names a task (none now: Y05 built its views) is shown by `Placeholder`.
 */
export const VIEW_ROUTES: readonly ViewRoute[] = [
  { path: "/getting-started", View: GettingStarted },
  { path: "/", View: Overview },
  { path: "/cases", View: Cases },
  { path: "/models", View: Candidates },
  { path: "/models/:digest", View: CandidateDetail },
  { path: "/cases/:case", View: CaseDetail },
  { path: "/releases/:release", View: ReleaseDetail },
  { path: "/permits/:permit", View: PermitDetail },
  { path: "/pipelines/:workflow", View: WorkflowDetail },
  { path: "/experiments/:request", View: ExperimentDetail },
  { path: "/jobs/:job", View: JobDetail },
  { path: "/quick/:run", View: QuickDetail },
  { path: "/tracking/:experiment", View: TrackingExperiment },
  { path: "/tracking/runs/:run", View: TrackingRun },
  { path: "/evaluations/:report", View: EvaluationDetail },
  { path: "/development/:loop", View: LoopDetail },
  { path: "/release", View: Releases },
  { path: "/inference", View: Inference },
  { path: "/monitoring", View: Monitoring },
  { path: "/ledger", View: Ledger },
  { path: "/operations", View: Operations },
  { path: "/pipelines", View: Pipelines },
  { path: "/search", View: Search },
  { path: "/development", View: Development },
  { path: "/async-jobs", View: AsyncJobs },
  { path: "/quick", View: Quick },
  { path: "/tracking", View: Tracking },
  { path: "/evaluations", View: Evaluations },
  { path: "/data", View: DataReports },
  { path: "/activity", View: Activity },
];
