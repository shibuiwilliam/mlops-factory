/**
 * The catalogs of the screens: one file per view (`views/<View>.ts`, keys `views.<view>.<name>`), merged here.
 * Each file is owned by one task (Y26: the first fourteen views, Y29: the rest); this merge is not edited again.
 */
import { overview } from "./Overview";
import { cases } from "./Cases";
import { caseDetail } from "./CaseDetail";
import { candidates } from "./Candidates";
import { candidateDetail } from "./CandidateDetail";
import { development } from "./Development";
import { experimentDetail } from "./ExperimentDetail";
import { inference } from "./Inference";
import { ledger } from "./Ledger";
import { monitoring } from "./Monitoring";
import { releases } from "./Releases";
import { releaseDetail } from "./ReleaseDetail";
import { permitDetail } from "./PermitDetail";
import { jobDetail } from "./JobDetail";
import { quick } from "./Quick";
import { quickDetail } from "./QuickDetail";
import { tracking } from "./Tracking";
import { trackingExperiment } from "./TrackingExperiment";
import { trackingRun } from "./TrackingRun";
import { evaluations } from "./Evaluations";
import { evaluationDetail } from "./EvaluationDetail";
import { loopDetail } from "./LoopDetail";
import { dataReports } from "./DataReports";
import { activity } from "./Activity";
import { asyncJobs } from "./AsyncJobs";
import { operations } from "./Operations";
import { pipelines } from "./Pipelines";
import { search } from "./Search";
import { workflowDetail } from "./WorkflowDetail";
import { placeholder } from "./Placeholder";

export const views = {
  ...overview,
  ...cases,
  ...caseDetail,
  ...candidates,
  ...candidateDetail,
  ...development,
  ...experimentDetail,
  ...inference,
  ...ledger,
  ...monitoring,
  ...releases,
  ...releaseDetail,
  ...permitDetail,
  ...jobDetail,
  ...quick,
  ...quickDetail,
  ...tracking,
  ...trackingExperiment,
  ...trackingRun,
  ...evaluations,
  ...evaluationDetail,
  ...loopDetail,
  ...dataReports,
  ...activity,
  ...asyncJobs,
  ...operations,
  ...pipelines,
  ...search,
  ...workflowDetail,
  ...placeholder,
} as const;
