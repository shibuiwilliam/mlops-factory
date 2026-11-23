import type { ComponentType } from "react";
import { CandidateDetail } from "./views/CandidateDetail";
import { Candidates } from "./views/Candidates";
import { AsyncJobs } from "./views/AsyncJobs";
import { Cases } from "./views/Cases";
import { Development } from "./views/Development";
import { Inference } from "./views/Inference";
import { Ledger } from "./views/Ledger";
import { Monitoring } from "./views/Monitoring";
import { Operations } from "./views/Operations";
import { Overview } from "./views/Overview";
import { Pipelines } from "./views/Pipelines";
import { Releases } from "./views/Releases";
import { Search } from "./views/Search";

export interface ViewRoute {
  readonly path: string;
  readonly View: ComponentType;
}

/**
 * The views that exist (Y04, Y05). A navigation entry whose `task` is null must have a route here, and every
 * `View` named here has a test file `views/<View>.test.tsx` (checked by tests/unit/test_y04_views.py).
 * An entry of `nav.ts` that names a task (none now: Y05 built its views) is shown by `Placeholder`.
 */
export const VIEW_ROUTES: readonly ViewRoute[] = [
  { path: "/", View: Overview },
  { path: "/cases", View: Cases },
  { path: "/models", View: Candidates },
  { path: "/models/:digest", View: CandidateDetail },
  { path: "/release", View: Releases },
  { path: "/inference", View: Inference },
  { path: "/monitoring", View: Monitoring },
  { path: "/ledger", View: Ledger },
  { path: "/operations", View: Operations },
  { path: "/pipelines", View: Pipelines },
  { path: "/search", View: Search },
  { path: "/development", View: Development },
  { path: "/async-jobs", View: AsyncJobs },
];
