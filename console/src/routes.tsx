import type { ComponentType } from "react";
// @generated screens:imports begin (from screens.json: uv run python -m mlops_factory.console.screens --write)
import { Activity } from "./views/Activity";
import { AsyncJobs } from "./views/AsyncJobs";
import { CandidateDetail } from "./views/CandidateDetail";
import { Candidates } from "./views/Candidates";
import { CaseDetail } from "./views/CaseDetail";
import { Cases } from "./views/Cases";
import { DataReports } from "./views/DataReports";
import { Development } from "./views/Development";
import { EvaluationDetail } from "./views/EvaluationDetail";
import { Evaluations } from "./views/Evaluations";
import { ExperimentDetail } from "./views/ExperimentDetail";
import { GettingStarted } from "./views/GettingStarted";
import { Inference } from "./views/Inference";
import { JobDetail } from "./views/JobDetail";
import { Ledger } from "./views/Ledger";
import { LoopDetail } from "./views/LoopDetail";
import { Monitoring } from "./views/Monitoring";
import { Operations } from "./views/Operations";
import { Overview } from "./views/Overview";
import { PermitDetail } from "./views/PermitDetail";
import { Pipelines } from "./views/Pipelines";
import { Quick } from "./views/Quick";
import { QuickDetail } from "./views/QuickDetail";
import { ReleaseDetail } from "./views/ReleaseDetail";
import { Releases } from "./views/Releases";
import { Search } from "./views/Search";
import { Tracking } from "./views/Tracking";
import { TrackingExperiment } from "./views/TrackingExperiment";
import { TrackingRun } from "./views/TrackingRun";
import { WorkflowDetail } from "./views/WorkflowDetail";
// @generated screens:imports end

export interface ViewRoute {
  readonly path: string;
  readonly View: ComponentType;
}

/**
 * The views that exist (Y04, Y05). The detail screens (Y18) are addressed by an id; `links/resources.ts` lists their
 * patterns (`DETAIL_PATTERNS`) and a test keeps that list equal to the routes here. A navigation entry whose `task` is null must have a route here, and every
 * `View` named here has a test file `views/<View>.test.tsx` (checked by tests/unit/test_y04_views.py).
 * An entry of `nav.ts` that names a task (none now: Y05 built its views) is shown by `Placeholder`.
 * The imports and the routes are generated from the declaration `screens.json` (I08): each screen, then its detail screens.
 */
export const VIEW_ROUTES: readonly ViewRoute[] = [
  // @generated screens:routes begin (from screens.json: uv run python -m mlops_factory.console.screens --write)
  { path: "/getting-started", View: GettingStarted },
  { path: "/", View: Overview },
  { path: "/cases", View: Cases },
  { path: "/cases/:case", View: CaseDetail },
  { path: "/models", View: Candidates },
  { path: "/models/:digest", View: CandidateDetail },
  { path: "/release", View: Releases },
  { path: "/releases/:release", View: ReleaseDetail },
  { path: "/permits/:permit", View: PermitDetail },
  { path: "/inference", View: Inference },
  { path: "/monitoring", View: Monitoring },
  { path: "/ledger", View: Ledger },
  { path: "/operations", View: Operations },
  { path: "/pipelines", View: Pipelines },
  { path: "/pipelines/:workflow", View: WorkflowDetail },
  { path: "/search", View: Search },
  { path: "/development", View: Development },
  { path: "/experiments/:request", View: ExperimentDetail },
  { path: "/development/:loop", View: LoopDetail },
  { path: "/async-jobs", View: AsyncJobs },
  { path: "/jobs/:job", View: JobDetail },
  { path: "/quick", View: Quick },
  { path: "/quick/:run", View: QuickDetail },
  { path: "/tracking", View: Tracking },
  { path: "/tracking/:experiment", View: TrackingExperiment },
  { path: "/tracking/runs/:run", View: TrackingRun },
  { path: "/evaluations", View: Evaluations },
  { path: "/evaluations/:report", View: EvaluationDetail },
  { path: "/data", View: DataReports },
  { path: "/activity", View: Activity },
  // @generated screens:routes end
];
