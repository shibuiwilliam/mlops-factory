/**
 * The catalogs of the screens: one file per view (`views/<View>.ts`, keys `views.<view>.<name>`), merged here.
 * Each file is owned by one task (Y26: the first fourteen views, Y29: the rest). The merge is generated from
 * `src/screens.json` (I08): a view of the declaration is merged when its `views/<View>.ts` exists; it is not edited by hand.
 */
// @generated screens:imports begin (from screens.json: uv run python -m mlops_factory.console.screens --write)
import { overview } from "./Overview";
import { cases } from "./Cases";
import { caseDetail } from "./CaseDetail";
import { candidates } from "./Candidates";
import { candidateDetail } from "./CandidateDetail";
import { releases } from "./Releases";
import { releaseDetail } from "./ReleaseDetail";
import { permitDetail } from "./PermitDetail";
import { inference } from "./Inference";
import { monitoring } from "./Monitoring";
import { ledger } from "./Ledger";
import { operations } from "./Operations";
import { pipelines } from "./Pipelines";
import { workflowDetail } from "./WorkflowDetail";
import { search } from "./Search";
import { development } from "./Development";
import { experimentDetail } from "./ExperimentDetail";
import { loopDetail } from "./LoopDetail";
import { asyncJobs } from "./AsyncJobs";
import { jobDetail } from "./JobDetail";
import { quick } from "./Quick";
import { quickDetail } from "./QuickDetail";
import { tracking } from "./Tracking";
import { trackingExperiment } from "./TrackingExperiment";
import { trackingRun } from "./TrackingRun";
import { evaluations } from "./Evaluations";
import { evaluationDetail } from "./EvaluationDetail";
import { dataReports } from "./DataReports";
import { activity } from "./Activity";
// @generated screens:imports end
import { placeholder } from "./Placeholder";

export const views = {
  // @generated screens:spread begin (from screens.json: uv run python -m mlops_factory.console.screens --write)
  ...overview,
  ...cases,
  ...caseDetail,
  ...candidates,
  ...candidateDetail,
  ...releases,
  ...releaseDetail,
  ...permitDetail,
  ...inference,
  ...monitoring,
  ...ledger,
  ...operations,
  ...pipelines,
  ...workflowDetail,
  ...search,
  ...development,
  ...experimentDetail,
  ...loopDetail,
  ...asyncJobs,
  ...jobDetail,
  ...quick,
  ...quickDetail,
  ...tracking,
  ...trackingExperiment,
  ...trackingRun,
  ...evaluations,
  ...evaluationDetail,
  ...dataReports,
  ...activity,
  // @generated screens:spread end
  ...placeholder,
} as const;
