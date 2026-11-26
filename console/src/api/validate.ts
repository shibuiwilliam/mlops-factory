/**
 * Runtime guards for the read API (Y04). The generated types say what the backend promises; these guards
 * check that an answer really has that shape before a screen renders it, so a malformed or half-empty
 * answer becomes an explicit "unexpected answer" and never a blank cell.
 *
 * A `Measure` is checked for honesty as the backend checks it: a value exactly when it is measured, a
 * reason exactly when it is not. An answer that breaks this is refused here (a `not_measured` value of 0,
 * or a `measured` one without a value, would otherwise be shown as a number or as nothing).
 */
import type { components } from "./generated/schema";

type S = components["schemas"];

export type Guard<T> = (v: unknown) => v is T;
type Spec<T> = { readonly [K in keyof T]-?: Guard<T[K]> };

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

const str = (v: unknown): v is string => typeof v === "string";
/** True for "", whitespace and zero-width characters only: such a string would render as a blank cell. */
export function isBlank(text: string): boolean {
  return text.replace(/[\s\u200B-\u200D\u2060\uFEFF\u00AD]/g, "") === "";
}
const word = (v: unknown): v is string => typeof v === "string" && !isBlank(v);
const num = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const bool = (v: unknown): v is boolean => typeof v === "boolean";
const nul = (v: unknown): v is null => v === null;

function lit<const T extends string | number>(...allowed: readonly T[]): Guard<T> {
  return (v: unknown): v is T => allowed.some((a) => a === v);
}
function or<A, B>(a: Guard<A>, b: Guard<B>): Guard<A | B> {
  return (v: unknown): v is A | B => a(v) || b(v);
}
function opt<T>(g: Guard<T>): Guard<T | null | undefined> {
  return (v: unknown): v is T | null | undefined => v === undefined || v === null || g(v);
}
function nullable<T>(g: Guard<T>): Guard<T | null> {
  return (v: unknown): v is T | null => v === null || g(v);
}
function arr<T>(g: Guard<T>): Guard<readonly T[]> {
  return (v: unknown): v is readonly T[] => Array.isArray(v) && v.every((x) => g(x));
}
function rec<T>(g: Guard<T>): Guard<{ readonly [key: string]: T }> {
  return (v: unknown): v is { readonly [key: string]: T } => isObject(v) && Object.values(v).every((x) => g(x));
}
function obj<T extends object>(spec: Spec<T>): Guard<T> {
  const keys = Object.keys(spec) as (keyof T & string)[];
  return (v: unknown): v is T => isObject(v) && keys.every((k) => spec[k](v[k]));
}

export const MEASURE_STATES = ["measured", "not_measured", "refused"] as const;
const reasons = [
  "not_measured",
  "not_arrived",
  "immature",
  "insufficient",
  "unknown",
  "unavailable",
  "not_recorded",
  "not_applicable",
  "integrity_mismatch",
  "unreadable",
] as const;
const cases = ["anomaly", "fraud", "forecast", "recommendation", "vision", "nlp"] as const;
const problem = lit(
  "ledger_missing",
  "ledger_too_large",
  "ledger_busy",
  "ledger_unreadable",
  "section_failed",
  "other",
);

const measureShape = obj<S["Measure"]>({
  metric: word,
  state: lit(...MEASURE_STATES),
  reason: opt(lit(...reasons)),
  value: opt(or(num, word)),
  unit: word,
  n: opt(num),
  simulated: bool,
  estimated: bool,
  note: opt(word),
  source_ids: arr(str),
});

export const isMeasure: Guard<S["Measure"]> = (v: unknown): v is S["Measure"] => {
  if (!measureShape(v)) return false;
  const hasValue = v.value !== undefined && v.value !== null;
  const hasReason = v.reason !== undefined && v.reason !== null;
  return v.state === "measured" ? hasValue && !hasReason : !hasValue && hasReason;
};

const isSource = obj<S["SourceItem"]>({
  id: str,
  kind: lit("ledger_rows", "ledger_event", "ledger_table", "file", "document", "directory"),
  table: opt(str),
  where: rec(or(or(str, num), or(bool, nul))),
  seq_first: opt(num),
  seq_last: opt(num),
  row_count: opt(num),
  path: opt(str),
  digest: opt(str),
  present: bool,
  note: opt(str),
});

export const isRow = obj<S["Row"]>({
  id: str,
  section: lit(
    "errors",
    "latency",
    "records",
    "releases",
    "labels",
    "quality",
    "drift",
    "experiments",
    "review",
    "operations",
    "queues",
    "budget",
    "requests",
    "processes",
    "jobs",
    "routes",
    "permits",
  ),
  family: lit("operational", "release", "quality", "experiment", "human", "budget", "ledger"),
  provenance: lit("live", "simulated", "mixed"),
  dimensions: rec(nullable(str)),
  values: arr(isMeasure),
});

const isLedger = obj<S["LedgerInfo"]>({
  present: bool,
  taken_at: opt(str),
  problem_code: opt(problem),
  size_bytes: opt(num),
  profile: opt(lit("lite", "standard", "extended")),
});

const header = {
  schema_version: lit("factory.console.read/v1"),
  generated_at: str,
  sources: arr(isSource),
} as const;
const isScope = obj<S["Scope"]>({
  project: opt(lit(...cases)),
  model: opt(code<NonNullable<S["Scope"]["model"]>>()),
  applied: lit("none", "filtered", "partial", "global"),
  unfiltered_sections: arr(code<NonNullable<S["Scope"]["unfiltered_sections"]>[number]>()),
});
const scoped = { ...header, scope: isScope } as const; // every answer but a candidate's own (by id)
const dashboard = {
  ...scoped,
  as_of: str,
  ledger: isLedger,
  replay_project: bool,
  problems: arr(problem),
} as const;
const paged = { total: isMeasure, offset: num, limit: num, max_limit: lit(100) } as const;
const scanned = { scanned: isMeasure, truncated: bool, truncation_note: opt(str) } as const;
const rows = arr(isRow);
const measures = arr(isMeasure);

export const isOverview = obj<S["OverviewResponse"]>({
  ...dashboard,
  profile: isMeasure,
  kill_switch: isMeasure,
  claude_cost: measures,
  jobs: rows,
  requests: rows,
  running: nullable(rows),
  running_total: isMeasure,
  release_operations_active: nullable(rows),
  release_operations_active_total: isMeasure,
});

const isContract = obj<S["ContractEntry"]>({
  name: lit("autonomy", "business", "data", "deployment", "evaluation", "experiment", "experiment.v2", "other"),
  version: isMeasure,
  digest: isMeasure,
});
const isCaseItem = obj<S["CaseItem"]>({
  case: lit(...cases),
  contracts: arr(isContract),
  baseline_model: isMeasure,
  comparison_models: measures,
  current_candidate: isMeasure,
  route_generation: isMeasure,
  newest_candidate: isMeasure,
  candidate_count: isMeasure,
});
export const isCases = obj<S["CasesResponse"]>({ ...dashboard, ...scanned, items: arr(isCaseItem) });

export const isCandidateItem = obj<S["CandidateItem"]>({
  candidate: str,
  integrity: lit("verified", "digest_mismatch", "unreadable"),
  case: opt(lit(...cases)),
  model_id: opt(str),
  schema_version: opt(str),
  created_at: opt(str),
  registry_model: isMeasure,
  registry_version: isMeasure,
  inference_backend: isMeasure,
  backend_format: isMeasure,
  model_card: isMeasure,
  explanation: isMeasure,
  explanation_reports: isMeasure,
  source_ids: arr(str),
});
export const isCandidates = obj<S["CandidatesResponse"]>({
  ...scoped,
  ...paged,
  ...scanned,
  items: arr(isCandidateItem),
});
export const isCandidate = obj<S["CandidateResponse"]>({
  ...header,
  item: isCandidateItem,
  releases: nullable(rows),
  releases_more: bool,
  permits: nullable(rows),
  permits_more: bool,
});

export const isReleases = obj<S["ReleasesResponse"]>({
  ...dashboard,
  ...paged,
  items: rows,
  routes: rows,
  operations_active: nullable(rows),
  operations_active_total: isMeasure,
});
export const isRowsPage = obj<S["RowsResponse"]>({
  ...scoped,
  ...paged,
  refused: isMeasure,
  items: nullable(rows),
});
export const isDashboardRows = obj<S["DashboardRowsResponse"]>({ ...dashboard, ...paged, items: rows });
export const isJobs = obj<S["JobsResponse"]>({
  ...dashboard,
  ...paged,
  refused: isMeasure,
  aggregates: rows,
  items: nullable(rows),
});
export const isBudget = obj<S["BudgetResponse"]>({ ...dashboard, items: rows });
export const isKillSwitch = obj<S["KillSwitchResponse"]>({
  ...scoped,
  kill_switch: isMeasure,
  set_by: isMeasure,
  since: isMeasure,
  last_changed_by: isMeasure,
  last_changed_at: isMeasure,
});

/**
 * The kill switch state alone, for an answer whose other fields failed validation: a measured `set` or
 * `clear`. Anything else is null (the caller then says "unknown": it never guesses a state).
 */
export function killSwitchState(payload: unknown): S["Measure"] | null {
  if (!isObject(payload) || !isObject(payload.kill_switch)) return null;
  const { state, value } = payload.kill_switch;
  if (state !== "measured" || (value !== "set" && value !== "clear")) return null;
  return {
    metric: "kill_switch",
    state: "measured",
    value,
    unit: "flag",
    simulated: false,
    estimated: false,
    source_ids: [],
  };
}

// ----------------------------------------------------------------------------- the workflow views (Y05)

/** A word of a long closed vocabulary (a reason code): checked to be a non-blank string, shown as text. */
function code<T extends string>(): Guard<T> {
  return (v: unknown): v is T => word(v);
}
const sourceIds = arr(str);
const stageName = lit("validate", "split", "features", "train", "predict_dev");
const caseName = lit(...cases);

const isStage = obj<S["StageItem"]>({
  budget: opt(lit("none", "settled", "released", "denied")),
  cache: opt(lit("hit", "recorded", "inputs_changed_during_run", "not_recorded")),
  cache_key_digest: opt(str),
  job_id: opt(str),
  peak_rss_mib: isMeasure,
  quarantined: bool,
  reason: opt(code<NonNullable<S["StageItem"]["reason"]>>()),
  stage: stageName,
  status: lit("pending", "running", "ran", "hit", "failed", "cancelled", "unknown"),
  trained: bool,
  wall_seconds: isMeasure,
});
const isWorkflow = obj<S["WorkflowItem"]>({
  attempt: opt(num),
  cache_hits: isMeasure,
  case: opt(caseName),
  ended_at: opt(str),
  integrity: lit("ok", "unreadable"),
  reason: opt(code<NonNullable<S["WorkflowItem"]["reason"]>>()),
  request_digest: opt(str),
  source_ids: sourceIds,
  stages: arr(isStage),
  started_at: opt(str),
  status: lit("running", "unfinished", "succeeded", "failed", "stopped", "cancelled", "unreadable"),
  temporal_ui: opt(str),
  training_runs: isMeasure,
  workflow_id: word,
});
const isRunnerRecord = obj<S["RunnerRecordItem"]>({
  cache_hit_stages: arr(stageName),
  case: caseName,
  exit_code: isMeasure,
  integrity: lit("ok", "unreadable"),
  ran_stages: arr(stageName),
  source_ids: sourceIds,
  started_at: opt(str),
  status: opt(lit("succeeded", "failed", "stopped", "cancelled")),
  training_runs: isMeasure,
  wall_seconds: isMeasure,
  workflow_id: opt(str),
});
const isTemporal = obj<S["TemporalInfo"]>({
  note: opt(str),
  server: lit("running", "stale", "stopped", "unknown", "unreadable"),
  ui_url: opt(str),
});
export const isPipelines = obj<S["PipelinesResponse"]>({
  ...scoped,
  ...paged,
  refused: isMeasure,
  temporal: isTemporal,
  items: nullable(arr(isWorkflow)),
  last_runs: arr(isRunnerRecord),
});

const paramValue = or(or(num, bool), word);
const isDimension = obj<S["DimensionItem"]>({
  choices: arr(paramValue),
  high: opt(num),
  kind: lit("int", "float", "choice"),
  log: bool,
  low: opt(num),
  path: word,
});
const isRange = obj<S["RangeItem"]>({
  closed: bool,
  dimensions: arr(isDimension),
  points: num,
  proposal: num,
  space_digest: opt(str),
  trials_per_range: opt(num),
});
const isParam = obj<S["ParamItem"]>({ path: word, setting: paramValue });
const isTrial = obj<S["TrialItem"]>({
  decision: opt(lit("adopted", "kept")),
  dev_value: isMeasure,
  loop_trial: opt(num),
  params: arr(isParam),
  proposal: num,
  reason: opt(code<NonNullable<S["TrialItem"]["reason"]>>()),
  status: lit("complete", "failed", "cancelled", "pruned", "running", "not_recorded"),
  study_trial: opt(num),
  workflow_id: opt(str),
});
const isStudy = obj<S["StudyInfo"]>({
  db: lit("present", "missing", "refused", "too_large", "unreadable"),
  db_trials: isMeasure,
  refusal: opt(code<NonNullable<S["StudyInfo"]["refusal"]>>()),
  studies: isMeasure,
});
const loopStatus = code<S["SearchItem"]["status"]>();
const loopReason = opt(code<NonNullable<S["SearchItem"]["stop_reason"]>>());
const isSearch = obj<S["SearchItem"]>({
  adopted_chain: arr(num),
  best_dev_value: isMeasure,
  best_trial: opt(num),
  case: opt(caseName),
  dev_values_optimistic: (v: unknown): v is true => v === true,
  direction: opt(lit("maximize", "minimize")),
  incumbent_trial: opt(num),
  integrity: lit("ok", "unreadable"),
  loop_id: word,
  ranges: arr(isRange),
  sampler: opt(lit("tpe")),
  seed: opt(num),
  source_ids: sourceIds,
  status: loopStatus,
  stop_reason: loopReason,
  study: isStudy,
  trial_count: isMeasure,
  trials: arr(isTrial),
  trials_per_range: opt(num),
  trials_truncated: bool,
});
export const isSearches = obj<S["SearchesResponse"]>({
  ...scoped,
  ...paged,
  refused: isMeasure,
  optimism_notice: str as Guard<S["SearchesResponse"]["optimism_notice"]>,
  search_count: isMeasure,
  items: nullable(arr(isSearch)),
});

const isLoop = obj<S["LoopItem"]>({
  attempts: isMeasure,
  case: opt(caseName),
  created_at: opt(str),
  fixes: isMeasure,
  hypotheses: isMeasure,
  incumbent_trial: opt(num),
  integrity: lit("ok", "unreadable"),
  kind: lit("experiment", "development"),
  loop_id: word,
  resumes: isMeasure,
  searched: bool,
  source_ids: sourceIds,
  stagnation: isMeasure,
  status: code<S["LoopItem"]["status"]>(),
  stop_reason: opt(code<NonNullable<S["LoopItem"]["stop_reason"]>>()),
  trials: isMeasure,
  updated_at: opt(str),
});
export const isLoops = obj<S["LoopsResponse"]>({ ...scoped, ...paged, refused: isMeasure, items: nullable(arr(isLoop)) });

const jobStatus = lit("queued", "running", "succeeded", "failed", "cancelled", "expired", "deleted");
const isAsyncJob = obj<S["AsyncJobItem"]>({
  attempt: opt(num),
  candidate: opt(str),
  case: opt(caseName),
  created_at: opt(str),
  deadline_at: opt(str),
  expires_at: opt(str),
  finished_at: opt(str),
  http_status: opt(num),
  deduplicated_by_client: bool,
  integrity: lit("ok", "unreadable"),
  job_id: word,
  model_version: opt(num),
  reason: opt(code<NonNullable<S["AsyncJobItem"]["reason"]>>()),
  record_count: isMeasure,
  release_id: opt(str),
  result_available: bool,
  result_bytes: isMeasure,
  source_ids: sourceIds,
  started_at: opt(str),
  status: opt(jobStatus),
});
const isStatusCount = obj<S["StatusCount"]>({ count: isMeasure, status: jobStatus });
export const isAsyncJobs = obj<S["AsyncJobsResponse"]>({
  ...scoped,
  ...paged,
  refused: isMeasure,
  store: lit("present", "absent", "unreadable"),
  status_counts: nullable(arr(isStatusCount)),
  items: nullable(arr(isAsyncJob)),
});

const isBatchJob = obj<S["BatchJobItem"]>({
  attempt: opt(num),
  cancel_requested: bool,
  candidate: opt(str),
  case: opt(caseName),
  chunk_count: isMeasure,
  committed_chunk_count: isMeasure,
  created_at: opt(str),
  ended_at: opt(str),
  failed_row_count: isMeasure,
  integrity: lit("ok", "unreadable"),
  job_id: word,
  release_id: opt(str),
  row_count: isMeasure,
  source_ids: sourceIds,
  status: opt(lit("running", "failed", "completed", "tolerance_exceeded", "cancelled")),
  updated_at: opt(str),
});
export const isBatchJobs = obj<S["BatchJobsResponse"]>({
  ...scoped,
  ...paged,
  refused: isMeasure,
  items: nullable(arr(isBatchJob)),
});

// ----------------------------------------------------------------------------- the detail screens (Y18)

/** An id of a detail answer: checked to be a non-blank string (the screens check its shape before they link it). */
const isTemporalUi = isTemporal;

export const isCaseDetail = obj<S["CaseDetailResponse"]>({
  ...header,
  item: isCaseItem,
  routes: rows,
  releases: rows,
  releases_more: bool,
  candidates: nullable(arr(isCandidateItem)),
  candidates_more: bool,
  workflows: nullable(arr(isWorkflow)),
  workflows_more: bool,
  loops: nullable(arr(isLoop)),
  loops_more: bool,
});

export const isReleaseDetail = obj<S["ReleaseDetailResponse"]>({
  ...header,
  release: word,
  entry: nullable(isRow),
  case: nullable(caseName),
  candidate: nullable(str),
  permit: nullable(str),
  slot: lit("current", "retained", "not_routed", "unknown"),
  operations: nullable(rows),
  operations_more: bool,
  routes: rows,
  permit_entry: nullable(isRow),
  permit_read: lit("found", "not_named", "absent", "unreadable"),
  async_jobs: nullable(arr(str)),
  batch_jobs: nullable(arr(str)),
  jobs_more: bool,
});

export const isPermitDetail = obj<S["PermitDetailResponse"]>({
  ...header,
  permit: word,
  entry: isRow,
  operations: nullable(rows),
  operations_more: bool,
  releases: nullable(rows),
  releases_more: bool,
  candidate: nullable(str),
  case: nullable(caseName),
});

export const isWorkflowDetail = obj<S["WorkflowDetailResponse"]>({
  ...header,
  item: isWorkflow,
  temporal: isTemporalUi,
  stage_jobs: nullable(arr(str)),
  experiment_loops: nullable(arr(str)),
});

export const isExperimentDetail = obj<S["ExperimentDetailResponse"]>({
  ...header,
  case: nullable(caseName),
  request_state: nullable(code<NonNullable<S["ExperimentDetailResponse"]["request_state"]>>()),
  created_at: nullable(str),
  updated_at: nullable(str),
  loops: arr(isLoop),
  searches: arr(isSearch),
  budget: nullable(rows),
  workflows: nullable(arr(str)),
  optimism_notice: str as Guard<S["ExperimentDetailResponse"]["optimism_notice"]>,
});

export const isJobDetail = obj<S["JobDetailResponse"]>({
  ...header,
  kind: lit("ledger", "async", "batch"),
  ledger_job: nullable(isRow),
  async_job: nullable(isAsyncJob),
  batch_job: nullable(isBatchJob),
  workflows: nullable(arr(str)),
});
