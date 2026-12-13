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
const cases = ["anomaly_demo", "fraud_demo", "forecast_demo", "recommendation_demo", "vision_demo", "nlp_demo"] as const;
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
  run_id: opt(str),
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
const withheldWord = lit("not_tunable", "outside_range", "wrong_type", "seed_not_admitted", "unreadable", "case_unknown", "too_long");
const isDimension = obj<S["DimensionItem"]>({
  choices: arr(paramValue),
  choices_not_listed: num,
  high: opt(num),
  kind: opt(lit("int", "float", "choice")),
  log: bool,
  low: opt(num),
  path: word,
  withheld: opt(withheldWord),
});
const isRange = obj<S["RangeItem"]>({
  closed: bool,
  dimensions: arr(isDimension),
  dimensions_not_listed: num,
  limit_unreadable: bool,
  points: num,
  proposal: num,
  space_digest: opt(str),
  trials_per_range: opt(num),
});
const isParam = obj<S["ParamItem"]>({ path: word, setting: opt(paramValue), withheld: opt(withheldWord) });
const isTrial = obj<S["TrialItem"]>({
  decision: opt(lit("adopted", "kept")),
  decision_unreadable: bool,
  dev_value: isMeasure,
  integrity: lit("ok", "unreadable"),
  loop_trial: opt(num),
  params: arr(isParam),
  params_not_listed: num,
  params_state: lit("read", "not_recorded", "unreadable"),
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
  decisions_unreadable: bool,
  ranges_not_listed: num,
  sampler: opt(lit("tpe")),
  searched: nullable(bool),
  seed: opt(num),
  seed_withheld: bool,
  source_ids: sourceIds,
  status: loopStatus,
  stop_reason: loopReason,
  stop_state: opt(lit("not_stopped", "recorded", "not_recorded", "unreadable")),
  unreadable_fields: arr(lit("case", "sampler", "seed", "trials_per_range", "direction")),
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
  incumbent_unreadable: bool,
  integrity: lit("ok", "unreadable"),
  kind: lit("experiment", "development"),
  loop_id: word,
  resumes: isMeasure,
  searched: nullable(bool),
  source_ids: sourceIds,
  stagnation: isMeasure,
  status: code<S["LoopItem"]["status"]>(),
  stop_reason: opt(code<NonNullable<S["LoopItem"]["stop_reason"]>>()),
  stop_state: opt(lit("not_stopped", "recorded", "not_recorded", "unreadable")),
  trials: isMeasure,
  updated_at: opt(str),
});
export const isLoops = obj<S["LoopsResponse"]>({ ...scoped, ...paged, refused: isMeasure, items: nullable(arr(isLoop)) });

// ----------------------------------------------------------------------------- one experiment loop (Y34)

const loopWithheld = withheldWord;
const loopSentence = obj<S["LoopSentence"]>({
  availability: lit("marked", "not_recorded", "invalid", "unreadable"),
  part: lit("observation", "change", "mechanism", "refute_if", "proposer_note"),
  text_digest: opt(word),
  text_length: opt(num),
});
const loopParam = obj<S["LoopParamItem"]>({ path: word, setting: opt(paramValue), withheld: opt(loopWithheld) });
const loopRange = obj<S["LoopRangeItem"]>({ choices: arr(paramValue), choices_not_listed: num, high: opt(num), low: opt(num), path: word, withheld: opt(loopWithheld) });
const loopHypothesis = obj<S["LoopHypothesis"]>({
  availability: lit("read", "not_recorded", "invalid", "unreadable"),
  expected_direction: opt(lit("increase", "decrease")),
  expected_metric: opt(word),
  min_effect: isMeasure,
  model_name: opt(word),
  params: arr(loopParam),
  params_not_listed: num,
  ranges: arr(loopRange),
  ranges_not_listed: num,
  scope_paths: opt(num),
  invalid_fields: arr(lit("model_name", "expected_metric", "expected_direction", "params", "ranges", "scope_paths", "min_effect")),
  min_effect_withheld: bool,
  unreadable_fields: arr(lit("model_name", "expected_metric", "expected_direction", "params", "ranges", "scope_paths", "min_effect")),
});
const loopProposer = lit("deterministic", "claude", "optuna", "other");
const loopIteration = obj<S["LoopIteration"]>({
  action: opt(lit("propose", "stop", "invalid", "other")),
  attempt_count: isMeasure,
  claim_differs: opt(bool),
  delta: isMeasure,
  delta_lower: isMeasure,
  delta_upper: isMeasure,
  dev_lower: isMeasure,
  dev_upper: isMeasure,
  dev_value: isMeasure,
  failure_class: opt(code<NonNullable<S["LoopIteration"]["failure_class"]>>()),
  hypothesis: opt(loopHypothesis),
  incumbent_trial: opt(num),
  incumbent_value: isMeasure,
  integrity: lit("ok", "unreadable"),
  loop_trial: opt(num),
  metric_name: opt(word),
  progress: lit("adopted", "kept", "failed", "refused", "range_admitted", "proposer_stop", "open", "not_checked", "unknown"),
  proposal: num,
  proposer: opt(loopProposer),
  range_closed: opt(bool),
  range_points: opt(num),
  range_proposal: opt(num),
  refusal_codes: arr(code<NonNullable<S["LoopIteration"]["refusal_codes"]>[number]>()),
  sentences: arr(loopSentence),
  study_status: opt(lit("complete", "failed", "cancelled", "pruned", "running", "not_recorded")),
  study_trial: opt(num),
  threshold: isMeasure,
  unreadable_fields: arr(lit("proposer", "action", "refusal_codes", "verdict", "metric_name", "incumbent_trial", "failure_class", "range_point", "study_trial", "study_status", "workflow")),
  verdict: opt(lit("supported", "refuted", "inconclusive")),
  workflow_id: opt(word),
  workflow_recorded: bool,
  workflow_run_id: opt(str),
});
const loopStart = obj<S["LoopStart"]>({
  availability: lit("recorded", "not_recorded", "unreadable"),
  dev_lower: isMeasure,
  dev_upper: isMeasure,
  dev_value: isMeasure,
  metric_name: opt(word),
  row_count: isMeasure,
  unreadable_fields: arr(lit("metric_name")),
});
export const isLoopDetail = obj<S["LoopDetailResponse"]>({
  ...header,
  best_trial: opt(num),
  case: opt(caseName),
  events_truncated: bool,
  integrity: lit("ok", "unreadable"),
  iteration_count: isMeasure,
  iterations: arr(loopIteration),
  iterations_not_listed: num,
  loop_id: word,
  metric_direction: opt(lit("maximize", "minimize")),
  model_name: opt(word),
  not_listed_values: isMeasure,
  optimism_notice: str as Guard<S["LoopDetailResponse"]["optimism_notice"]>,
  outcome: opt(lit("incumbent_kept", "candidate_frozen", "acceptance_cap", "test_hook_not_frozen", "other")),
  primary_metric: opt(word),
  proposer: opt(loopProposer),
  search: opt(isSearch),
  search_state: lit("not_a_search", "read", "incomplete", "unreadable", "unknown"),
  start: loopStart,
  stop_state: lit("not_stopped", "recorded", "not_recorded", "unreadable"),
  summary: isLoop,
  time_refused: bool,
  unreadable_fields: arr(lit("case", "model_name", "proposer", "primary_metric", "metric_direction", "search_setting", "stop_reason", "outcome", "best_trial")),
  unreadable_events: isMeasure,
  withheld_values: isMeasure,
});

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
  workflow_id: opt(str),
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

// ----------------------------------------------------------------------------- the Quick screens (Y31)

const quickVerdict = lit("better", "worse", "no_detectable_difference", "inconclusive");
const quickStep = code<S["QuickStepItem"]["step"]>();
const quickFamily = code<NonNullable<S["QuickRunDetailResponse"]["best_family"]>>();
const quickReason = code<NonNullable<S["QuickRunItem"]["reason"]>>();
const quickMetric = code<NonNullable<S["QuickRunItem"]["primary_metric"]>>();

export const isQuickRunItem = obj<S["QuickRunItem"]>({
  created_at: opt(str),
  direction: opt(lit("maximize", "minimize")),
  integrity: lit("ok", "unreadable"),
  primary_metric: opt(quickMetric),
  reason: opt(quickReason),
  run_id: word,
  run_state: lit("running", "succeeded", "failed", "stopped", "unreadable"),
  source_ids: sourceIds,
  summary_state: lit("present", "absent", "unreadable"),
  task: opt(lit("binary", "multiclass", "regression")),
  test_value: isMeasure,
  updated_at: opt(str),
  verdict_vs_dummy: opt(quickVerdict),
  verdict_vs_linear: opt(quickVerdict),
});
export const isQuickRuns = obj<S["QuickRunsResponse"]>({
  ...scoped,
  ...paged,
  ...scanned,
  refused: isMeasure,
  items: nullable(arr(isQuickRunItem)),
});

const isQuickStep = obj<S["QuickStepItem"]>({
  attempt: opt(num),
  reason: opt(quickReason),
  step: quickStep,
  step_state: lit("pending", "done", "failed", "unknown"),
});
const isQuickFamilyItem = obj<S["QuickFamilyItem"]>({
  allocated_trials: opt(num),
  best_value: isMeasure,
  completed_trials: opt(num),
  dropped: opt(bool),
  failed_trials: opt(num),
  family: quickFamily,
  skipped_budget: opt(bool),
  time_cut: opt(bool),
});
const isQuickComparison = obj<S["QuickComparison"]>({
  baseline: lit("dummy", "linear"),
  difference: isMeasure,
  interval_high: isMeasure,
  interval_low: isMeasure,
  verdict: quickVerdict,
});
const isQuickInterval = obj<S["QuickIntervalItem"]>({
  bootstrap_count: opt(num),
  high: isMeasure,
  low: isMeasure,
  method: lit("paired_bootstrap", "cluster_bootstrap", "block_bootstrap"),
});
const isQuickWarning = obj<S["QuickWarningItem"]>({
  code: code<S["QuickWarningItem"]["code"]>(),
  count: opt(num),
  step: opt(quickStep),
});
const isQuickImportance = obj<S["QuickImportanceItem"]>({
  column_name: word,
  importance: isMeasure,
  position: num,
});
const isQuickClass = obj<S["QuickClassItem"]>({
  class_name: word,
  index: num,
  predicted: num,
  support: num,
  true_positive: num,
});
const isQuickEvent = obj<S["QuickEventItem"]>({
  at: opt(str),
  attempt: opt(num),
  catch_up: bool,
  counts: arr(obj<S["QuickEventCount"]>({ name: code<S["QuickEventCount"]["name"]>(), amount: num })),
  kind: lit("started", "step_done", "finished", "failed", "stopped"),
  primary_metric: opt(quickMetric),
  reason: opt(quickReason),
  result_digest: opt(str),
  seq: num,
  step: opt(quickStep),
  test_value: opt(isMeasure),
  verdict_vs_dummy: opt(quickVerdict),
  verdict_vs_linear: opt(quickVerdict),
});
const isQuickCommand = obj<S["QuickCommand"]>({ command: word, kind: lit("run", "resume", "report") });

export const isQuickDetail = obj<S["QuickRunDetailResponse"]>({
  ...header,
  attempt: opt(num),
  best_family: opt(quickFamily),
  best_search_value: isMeasure,
  classes: arr(isQuickClass),
  commands: arr(isQuickCommand),
  comparisons: arr(isQuickComparison),
  dummy_value: isMeasure,
  events: nullable(arr(isQuickEvent)),
  events_more: bool,
  experiment: word,
  tracking_state: lit("found", "not_found", "store_missing", "store_refused", "store_unreadable"),
  tracking_experiment_id: opt(word),
  families: arr(isQuickFamilyItem),
  feature_count: isMeasure,
  importance_model: opt(lit("search_stage_train_only")),
  importances: arr(isQuickImportance),
  interval: opt(isQuickInterval),
  item: isQuickRunItem,
  linear_value: isMeasure,
  model_digest: opt(str),
  model_family: opt(quickFamily),
  profile: opt(lit("lite", "standard", "extended")),
  report_path: opt(str),
  report_present: bool,
  run_path: opt(str),
  small_sample_caution: opt(bool),
  small_sample_threshold: opt(num),
  split_strategy: opt(lit("time", "group", "stratified", "random")),
  steps: arr(isQuickStep),
  test_count: isMeasure,
  test_split_used_once: opt(bool),
  time_cut: opt(bool),
  train_count: isMeasure,
  trials_completed: isMeasure,
  trials_failed: isMeasure,
  trials_requested: isMeasure,
  valid_count: isMeasure,
  valid_value: isMeasure,
  warnings: arr(isQuickWarning),
});

// ----------------------------------------------------------------------------- the Tracking screens (Y32)

const trackingStore = lit("present", "missing", "refused", "unreadable");
const trackingProblem = lit("symlink_in_path", "not_a_file", "not_a_database", "unexpected_schema", "locked", "needs_recovery", "corrupt_db", "unreadable");
const trackingKind = lit("default", "case", "quick", "other", "unreadable");
const trackingLifecycle = lit("active", "deleted", "other");
const trackingRunState = lit("running", "scheduled", "finished", "failed", "killed", "other");
const trackingValueKind = lit("number", "boolean", "digest", "word", "withheld", "unreadable");
const trackingRecorded = lit("finite", "nan", "positive_infinity", "negative_infinity", "unreadable");

const isTrackingExperimentItem = obj<S["TrackingExperimentItem"]>({
  case: opt(lit(...cases)),
  created_at: opt(str),
  deleted_run_count: isMeasure,
  experiment_id: word,
  experiment_name: opt(word),
  integrity: lit("ok", "unreadable"),
  kind: trackingKind,
  lifecycle: opt(trackingLifecycle),
  quick_run: opt(word),
  run_count: isMeasure,
  source_ids: sourceIds,
  updated_at: opt(str),
});
export const isTrackingExperiments = obj<S["TrackingExperimentsResponse"]>({
  ...scoped,
  ...paged,
  refused: isMeasure,
  store: trackingStore,
  problem: opt(trackingProblem),
  items: nullable(arr(isTrackingExperimentItem)),
});
/** Where the MLflow UI is (Y41): the loopback base the backend read from the server's record, or why there is none. */
export const isTrackingServer = obj<S["TrackingServerResponse"]>({
  ...scoped,
  server: lit("running", "stale", "stopped", "unreadable", "unverified"),
  base_url: opt(word),
  note: word,
});
/** Where the Temporal UI is (Y42): the loopback base the backend read from the server's record, or why there is none. */
export const isTemporalServer = obj<S["TemporalServerResponse"]>({
  ...scoped,
  server: lit("running", "stale", "stopped", "unreadable", "unverified"),
  base_url: opt(word),
  note: word,
});
export const isTrackingExperimentDetail = obj<S["TrackingExperimentDetailResponse"]>({ ...header, item: isTrackingExperimentItem });

const isTrackingRunItem = obj<S["TrackingRunItem"]>({
  ended_at: opt(str),
  experiment_id: opt(word),
  experiment_name: opt(word),
  integrity: lit("ok", "unreadable"),
  lifecycle: opt(trackingLifecycle),
  quick_run: opt(word),
  run_id: word,
  run_name: opt(word),
  run_state: opt(trackingRunState),
  source_ids: sourceIds,
  started_at: opt(str),
});
export const isTrackingRuns = obj<S["TrackingRunsResponse"]>({
  ...scoped,
  ...paged,
  refused: isMeasure,
  store: trackingStore,
  problem: opt(trackingProblem),
  experiment: opt(word),
  items: nullable(arr(isTrackingRunItem)),
});

const isTrackingVersionTag = obj<S["TrackingVersionTagItem"]>({ tag_name: word, setting: opt(word), value_kind: trackingValueKind });
const isTrackingVersion = obj<S["TrackingVersionItem"]>({
  aliases: nullable(arr(word)),
  aliases_more: bool,
  created_at: opt(str),
  hidden_tag_count: opt(num),
  integrity: lit("ok", "unreadable"),
  model_name: word,
  run_id: opt(word),
  stage: opt(lit("none", "staging", "production", "archived", "other")),
  tags: nullable(arr(isTrackingVersionTag)),
  updated_at: opt(str),
  version: opt(num),
  version_state: opt(lit("ready", "pending_registration", "failed_registration", "other")),
});
const isTrackingModelItem = obj<S["TrackingModelItem"]>({
  case: opt(lit(...cases)),
  created_at: opt(str),
  integrity: lit("ok", "unreadable"),
  model_name: word,
  source_ids: sourceIds,
  updated_at: opt(str),
  version_count: isMeasure,
  versions: nullable(arr(isTrackingVersion)),
  versions_more: bool,
});
export const isTrackingModels = obj<S["TrackingModelsResponse"]>({
  ...scoped,
  ...paged,
  refused: isMeasure,
  store: trackingStore,
  problem: opt(trackingProblem),
  items: nullable(arr(isTrackingModelItem)),
});

const isTrackingParam = obj<S["TrackingParamItem"]>({ param_name: word, setting: opt(or(num, word)), value_kind: trackingValueKind });
const isTrackingTag = obj<S["TrackingTagItem"]>({ tag_name: word, setting: opt(word), value_kind: trackingValueKind });
const isTrackingPoint = obj<S["TrackingPointItem"]>({ at: opt(str), reading: isMeasure, recorded: trackingRecorded, step: opt(num) });
const isTrackingMetric = obj<S["TrackingMetricItem"]>({
  latest: isMeasure,
  metric_name: word,
  optimistic: bool,
  point_count: isMeasure,
  points: arr(isTrackingPoint),
  points_more: bool,
  points_state: lit("listed", "too_few", "over_budget", "unreadable"),
  recorded: trackingRecorded,
});
export const isTrackingRunDetail = obj<S["TrackingRunDetailResponse"]>({
  ...header,
  experiment: opt(isTrackingExperimentItem),
  hidden_metrics: isMeasure,
  hidden_params: isMeasure,
  hidden_tags: isMeasure,
  item: isTrackingRunItem,
  metrics: nullable(arr(isTrackingMetric)),
  metrics_more: bool,
  params: nullable(arr(isTrackingParam)),
  params_more: bool,
  tags: nullable(arr(isTrackingTag)),
  tags_more: bool,
  versions: nullable(arr(isTrackingVersion)),
  versions_more: bool,
});

// ----------------------------------------------------------------------------- the Evaluations screens (Y33)

const verdict = lit("pass", "fail", "inconclusive");
const evaluationStore = lit("present", "missing", "refused", "unreadable");
const evaluationStoreProblem = lit("symlink_in_path", "not_a_directory", "not_a_file", "unreadable");
const reasonCode = code<NonNullable<S["EvaluationReportItem"]["reason_codes"]>[number]>();
const isolation = lit("native_logical", "isolated_vm");
const contractState = lit("found", "not_found", "unreadable");
const intakeField = code<S["EvaluationIntakeItem"]["refused_fields"][number]>();

const isEvaluationMetric = obj<S["EvaluationMetricItem"]>({
  estimate: isMeasure,
  lower_bound: isMeasure,
  metric_name: word,
  metric_role: lit("candidate", "baseline", "delta"),
  primary: opt(bool),
  sample_count: opt(num),
  upper_bound: isMeasure,
});
const isEvaluationItem = obj<S["EvaluationReportItem"]>({
  baseline: opt(word),
  candidate: opt(word),
  candidate_state: opt(lit("verified", "digest_mismatch", "unreadable", "not_found", "not_read")),
  case: opt(lit(...cases)),
  contract_state: opt(contractState),
  created_at: opt(str),
  integrity: lit("verified", "refused"),
  isolation: opt(isolation),
  ledger_match: opt(lit("matches", "differs", "not_named", "unavailable")),
  model_id: opt(word),
  primary_metric: opt(word),
  primary_value: opt(isEvaluationMetric),
  problem: opt(lit("symlink_in_path", "not_a_file", "too_large", "unreadable", "schema_mismatch", "digest_mismatch", "missing")),
  provenance: opt(lit("ledger_backed", "not_backed", "test_hook")),
  reason_codes: opt(arr(reasonCode)),
  report: word,
  source_ids: sourceIds,
  verdict: opt(verdict),
});
export const isEvaluationReports = obj<S["EvaluationReportsResponse"]>({
  ...scoped,
  ...paged,
  ...scanned,
  refused: isMeasure,
  store: evaluationStore,
  problem: opt(evaluationStoreProblem),
  items: nullable(arr(isEvaluationItem)),
  not_listed: opt(num),
  beyond_window: bool,
});
const isEvaluationIntake = obj<S["EvaluationIntakeItem"]>({
  admitted_at: opt(str),
  attempts: opt(num),
  baseline: opt(word),
  candidate: opt(word),
  case: opt(lit(...cases)),
  evaluation_contract: opt(word),
  evaluator: opt(word),
  holdout_seq: opt(num),
  intake_id: opt(word),
  intake_state: opt(lit("admitted", "running", "completed", "refused", "other")),
  refusal: opt(code<NonNullable<S["EvaluationIntakeItem"]["refusal"]>>()),
  refused_fields: arr(intakeField),
  report: opt(word),
  request_seq: opt(num),
  source_ids: sourceIds,
  updated_at: opt(str),
  verdict: opt(verdict),
});
export const isEvaluationIntakes = obj<S["EvaluationIntakesResponse"]>({
  ...scoped,
  ...paged,
  refused: isMeasure,
  store: evaluationStore,
  problem: opt(evaluationStoreProblem),
  items: nullable(arr(isEvaluationIntake)),
});
const isEvaluationContract = obj<S["EvaluationContractRef"]>({
  ci_method: opt(lit("paired_bootstrap", "cluster_bootstrap", "block_bootstrap")),
  contract_digest: word,
  contract_state: contractState,
  contract_version: opt(num),
  primary_metric: opt(word),
});
const isEvaluationSlice = obj<S["EvaluationSliceItem"]>({ slice_name: word, verdict });
const isEvaluationPermit = obj<S["EvaluationPermitRef"]>({
  candidate: opt(word),
  case: opt(lit(...cases)),
  issued_at: opt(str),
  permit_id: word,
  refused_fields: arr(lit("case", "candidate", "issued_at")),
});
export const isEvaluationReport = obj<S["EvaluationReportResponse"]>({
  ...header,
  contract: opt(isEvaluationContract),
  data_manifest_digest: opt(word),
  evaluator: opt(word),
  intakes: nullable(arr(isEvaluationIntake)),
  intakes_more: bool,
  item: isEvaluationItem,
  metrics: opt(arr(isEvaluationMetric)),
  metrics_more: bool,
  permits: nullable(arr(isEvaluationPermit)),
  permits_more: bool,
  slices: opt(arr(isEvaluationSlice)),
  slices_more: bool,
});
/** Every dev metric of a candidate is optimistic: an answer that says otherwise is not accepted. */
const isTrue = (v: unknown): v is true => v === true;
const isDevMetric = obj<S["CandidateDevMetricItem"]>({ metric_name: word, optimistic: isTrue, reading: isMeasure, recorded: trackingRecorded });
export const isCandidateDevMetrics = obj<S["CandidateDevMetricsResponse"]>({
  ...header,
  candidate: word,
  hidden_metrics: isMeasure,
  items: nullable(arr(isDevMetric)),
  items_more: bool,
  problem: opt(trackingProblem),
  run_deleted: opt(bool),
  run_id: opt(word),
  dev_state: lit("recorded", "none_recorded", "candidate_not_verified", "no_run_recorded", "run_id_unusable", "store_missing", "store_refused", "store_unreadable", "run_not_found"),
});

// ----------------------------------------------------------------------------- Data & Reports (Y35)

const dataStore = lit("present", "missing", "refused", "unreadable");
const dataStoreProblem = lit("symlink_in_path", "not_a_directory", "not_a_file", "linked_file", "unreadable");
/** The ids a card's section headings can have, and the fields of a manifest that can be named invalid (a test compares both with the backend): an id outside them is an unexpected answer, never a message the screen lacks. */
export const CARD_SECTIONS = [
  "identity", "intended_use", "outside_scope", "data", "data_limits", "development_metrics", "search_not_tied", "search_optimistic",
  "acceptance_evaluation", "explanations", "explanation_report", "thresholds", "monitoring", "recovery", "owners", "evidence", "decision",
  "report_limits", "sources_rights", "split", "forbidden_columns", "time_labels", "eda_report", "data_known_limits", "facts", "known_limits",
  "eda_split",
] as const;
export const MANIFEST_FIELDS = [
  "asset_id", "kind", "case", "source", "publisher", "license_name", "source_url", "retrieved_at", "created_at", "row_count", "split_counts",
  "exclusions", "files", "parents", "notes",
] as const;
const cardSection: Guard<NonNullable<S["CardItem"]["section_ids"]>[number]> = lit(...CARD_SECTIONS);
const manifestField: Guard<S["ManifestItem"]["invalid_fields"][number]> = lit(...MANIFEST_FIELDS);
const isManifestSplit = obj<S["ManifestSplitCount"]>({ split_name: word, split_name_length: opt(num), row_count: opt(num) });
const isManifestFile = obj<S["ManifestFileItem"]>({ file_state: lit("listed", "operator_area", "invalid"), file_digest: opt(word), size_bytes: opt(num) });
const isManifest = obj<S["ManifestItem"]>({
  file_asset_id: word,
  file_asset_id_length: opt(num),
  manifest_state: lit("read", "refused"),
  problem: opt(lit("symlink_in_path", "not_a_file", "linked_file", "too_large", "unreadable", "invalid_json", "not_a_manifest")),
  asset_id: opt(word),
  asset_id_length: opt(num),
  name_matches: opt(bool),
  contract_check: opt(lit("valid", "invalid")),
  manifest_digest: opt(word),
  file_digest: opt(word),
  kind: opt(lit("raw", "derived", "split", "labels_original", "labels_review", "fixture", "synthetic")),
  case: opt(lit(...cases)),
  publisher: opt(word),
  publisher_length: opt(num),
  license_name: opt(word),
  license_length: opt(num),
  source_kind: opt(lit("https", "derived", "generated", "review", "feedback", "other")),
  source_url: opt(word),
  source_url_length: opt(num),
  retrieved_at: opt(str),
  created_at: opt(str),
  row_count: opt(num),
  split_counts: opt(arr(isManifestSplit)),
  split_counts_not_listed: num,
  exclusion_count: opt(num),
  excluded_row_count: opt(num),
  file_count: opt(num),
  files: opt(arr(isManifestFile)),
  files_not_listed: num,
  operator_file_count: opt(num),
  parent_count: opt(num),
  note_count: opt(num),
  invalid_fields: arr(manifestField),
  source_ids: sourceIds,
});
export const isDataManifests = obj<S["ManifestsResponse"]>({
  ...scoped,
  ...paged,
  refused: isMeasure,
  store: dataStore,
  problem: opt(dataStoreProblem),
  items: nullable(arr(isManifest)),
  not_listed: opt(num),
  beyond_window: bool,
});
const isDataCard = obj<S["CardItem"]>({
  card_kind: lit("data_card", "model_card"),
  place: lit("split_card", "report_card", "local_card"),
  case: lit(...cases),
  card_state: lit("present", "not_generated", "refused", "unreadable"),
  problem: opt(lit("symlink_in_path", "not_a_directory", "not_a_file", "linked_file", "too_large", "unreadable")),
  card_path: opt(word),
  name_digest_prefix: opt(word),
  size_bytes: opt(num),
  file_digest: opt(word),
  modified_at: opt(str),
  title_state: opt(lit("as_generated", "other", "not_utf8")),
  model_id: opt(word),
  model_id_length: opt(num),
  section_ids: opt(arr(cardSection)),
  other_heading_count: opt(num),
  candidate_line: opt(lit("none", "one", "several")),
  candidate: opt(word),
  candidate_state: opt(lit("verified", "digest_mismatch", "unreadable", "not_found", "not_read")),
  name_matches_candidate: opt(bool),
  source_ids: sourceIds,
});
const isLocalCardStore = obj<S["LocalCardStoreItem"]>({
  case: lit(...cases),
  store: dataStore,
  problem: opt(dataStoreProblem),
  card_count: opt(num),
  not_listed: opt(num),
  unrecognised_count: opt(num),
});
export const isDataCards = obj<S["CardsResponse"]>({
  ...scoped,
  slots: arr(isDataCard),
  local_stores: arr(isLocalCardStore),
  local_cards: arr(isDataCard),
});
const stepState = lit("done", "not_run", "failed", "interrupted", "unfinished", "waiting_human", "approved_not_rerun", "unknown");
const isCaseStep = obj<S["CaseStepItem"]>({
  step: lit("setup", "doctor", "fetch", "check", "demo", "acceptance", "smoke"),
  step_state: stepState,
  attempt_count: opt(num),
  exit_code: opt(num),
  duration_seconds: opt(num),
  peak_rss_mib: opt(num),
  output_digest: opt(word),
  updated_at: opt(str),
  invalid_fields: arr(lit("exit_code", "duration_seconds", "peak_rss_mib", "output_digest", "updated_at")),
});
const isCaseRun = obj<S["CaseRunItem"]>({
  run_kind: lit("case_run", "offline_replay"),
  case: lit(...cases),
  profile: opt(lit("lite", "standard", "extended")),
  profile_basis: lit("recorded", "none", "only_unlisted", "not_established"),
  run_state: lit("all_done", "not_run", "partial", "unknown"),
  done_count: opt(num),
  step_total: num,
  steps: arr(isCaseStep),
});
export const isCaseRuns = obj<S["RunsResponse"]>({
  ...scoped,
  store: dataStore,
  problem: opt(dataStoreProblem),
  items: nullable(arr(isCaseRun)),
  record_count: isMeasure,
  unattributed: isMeasure,
  unlisted: isMeasure,
  truncated: bool,
  complete: bool,
});


const activityKind = lit("quick", "pipeline", "tuning", "experiment_loop", "batch", "async_job", "case_run", "acceptance");
const activityStore = lit("present", "missing", "refused", "unreadable");
const isActivityItem = obj<S["ActivityItem"]>({
  kind: activityKind,
  run_state: lit(
    "planned", "reserved", "queued", "admitted", "running", "observing", "proposing", "checking", "comparing",
    "waiting_human", "unfinished", "succeeded", "completed", "frozen", "kept", "failed", "tolerance_exceeded",
    "refused", "stopped", "halted", "cancelled", "lost", "expired", "deleted", "unknown", "unreadable",
  ),
  integrity: lit("ok", "unreadable"),
  time: opt(str),
  time_state: lit("usable", "not_usable"),
  case: opt(lit(...cases)),
  ref: word,
  link: opt(lit("quick", "workflow", "loop", "job", "evaluation")),
  search_established: bool,
  source_ids: sourceIds,
});
const isActivityStore = obj<S["ActivityStoreItem"]>({
  origin: lit("quick", "pipeline", "experiment_loops", "batch", "async_job", "case_run", "acceptance"),
  store: activityStore,
  problem: opt(
    lit(
      "symlink_in_path", "not_a_directory", "not_a_file", "linked_file", "unreadable", "not_a_database",
      "missing_column", "missing_table", "locked", "needs_recovery", "changed_during_read",
    ),
  ),
  bound: num,
  run_count: isMeasure,
  listed_count: opt(num),
  cut_count: opt(num),
  unreadable_count: opt(num),
});
const isActivityKindCount = obj<S["ActivityKindCount"]>({ kind: activityKind, run_count: isMeasure });
export const isActivity = obj<S["ActivityResponse"]>({
  ...scoped,
  ...paged,
  items: nullable(arr(isActivityItem)),
  listed_count: num,
  untimed_count: num,
  complete: bool,
  stores: arr(isActivityStore),
  kinds: arr(isActivityKindCount),
});
export const isActivityRecent = obj<S["ActivityRecentResponse"]>({
  ...scoped,
  window_days: lit(7),
  quick_store: activityStore,
  recent_quick: isMeasure,
  tracking_store: activityStore,
  tracking_experiments: isMeasure,
});

const nowKind = lit("quick", "pipeline", "loop", "batch", "async_job", "job", "acceptance", "release_operation");
const isActivityNowItem = obj<S["ActivityNowItem"]>({
  kind: nowKind,
  phase: lit("running", "failed", "completed"),
  run_state: lit(
    "running", "queued", "observing", "proposing", "checking", "comparing", "started", "green_ready", "checked",
    "shadowed", "admitted", "switching", "routed", "recorded", "succeeded", "completed", "frozen", "kept", "failed",
    "tolerance_exceeded", "refused", "halted", "aborted", "rolled_back", "lost", "unknown",
  ),
  started_at: opt(str),
  ended_at: opt(str),
  case: opt(lit(...cases)),
  resource_kind: opt(lit("quick", "workflow", "loop", "job", "evaluation", "release")),
  resource_id: word,
  source_ids: sourceIds,
});
const isActivityNowStore = obj<S["ActivityNowStore"]>({
  origin: nowKind,
  store: activityStore,
  problem: opt(
    lit(
      "symlink_in_path", "not_a_directory", "not_a_file", "linked_file", "unreadable", "not_a_database",
      "missing_column", "missing_table", "locked", "needs_recovery", "changed_during_read",
    ),
  ),
  read_bound: num,
  cut: opt(bool),
  final_cut: opt(bool),
  unreadable_count: opt(num),
});
export const isActivityNow = obj<S["ActivityNowResponse"]>({
  ...scoped,
  activity: lit("running", "idle", "unknown"),
  running: arr(isActivityNowItem),
  running_count: isMeasure,
  stale: arr(isActivityNowItem),
  latest_failure: nullable(isActivityNowItem),
  latest_completion: nullable(isActivityNowItem),
  results_complete: bool,
  stores: arr(isActivityNowStore),
});

const inferenceStore = lit("present", "missing", "refused", "unreadable", "over_bound");
const inferenceProblem = lit(
  "symlink_in_path",
  "not_a_directory",
  "not_a_file",
  "linked_file",
  "unreadable",
  "not_a_database",
  "missing_column",
  "missing_table",
  "locked",
  "needs_recovery",
  "changed_during_read",
  "replay_marker",
  "too_many_records",
  "too_many_keys",
  "too_large",
);
const candidateDocument = lit("verified", "digest_mismatch", "unreadable", "not_found");
const isInferenceGroup = obj<S["InferenceGroupItem"]>({
  id: str,
  case: lit(...cases),
  provenance: lit("live", "simulated"),
  candidate: nullable(word),
  candidate_document: nullable(candidateDocument),
  release_id: nullable(word),
  release_page: nullable(lit("recorded", "not_recorded")),
  backend: isMeasure,
  served_candidates: isMeasure,
  served_releases: isMeasure,
  attempts: isMeasure,
  ok_responses: isMeasure,
  inference_errors: isMeasure,
  timeouts: isMeasure,
  rejected: isMeasure,
  error_rate: isMeasure,
  latency_p50: isMeasure,
  latency_p95: isMeasure,
  complete: bool,
});
export const isInferenceGroups = obj<S["InferenceGroupsResponse"]>({
  ...scoped,
  ...paged,
  by: lit("candidate", "release", "backend"),
  store: inferenceStore,
  problem: nullable(inferenceProblem),
  attempt_bound: num,
  recorded_attempts: isMeasure,
  grouped_attempts: isMeasure,
  unassigned_attempts: isMeasure,
  complete: bool,
  items: nullable(arr(isInferenceGroup)),
});
const isJobSummaryItem = obj<S["JobSummaryItem"]>({
  id: str,
  kind: lit("batch", "async"),
  case: lit(...cases),
  status: nullable(lit("running", "failed", "completed", "tolerance_exceeded", "cancelled", "queued", "succeeded", "expired", "deleted")),
  attribution: lit("not_applied", "of_model", "no_candidate_yet"),
  jobs: isMeasure,
  item_count: isMeasure,
  failed_count: isMeasure,
  complete: bool,
});
export const isJobSummary = obj<S["JobSummaryResponse"]>({
  ...scoped,
  ...paged,
  job_bound: num,
  batch_store: inferenceStore,
  batch_problem: nullable(inferenceProblem),
  batch_recorded: isMeasure,
  batch_unassigned: isMeasure,
  async_store: inferenceStore,
  async_problem: nullable(inferenceProblem),
  async_recorded: isMeasure,
  async_unassigned: isMeasure,
  items: nullable(arr(isJobSummaryItem)),
});
const isExplanationItem = obj<S["ExplanationItem"]>({
  id: str,
  candidate: word,
  case: nullable(lit(...cases)),
  candidate_document: candidateDocument,
  explanation: isMeasure,
  explanation_reports: isMeasure,
  online_requests: isMeasure,
  online_explanations: isMeasure,
  online_truncated: isMeasure,
});
export const isExplanationState = obj<S["ExplanationStateResponse"]>({
  ...scoped,
  ...paged,
  candidate_store: lit("present", "missing", "unreadable"),
  online_store: lit("present", "missing", "refused", "unreadable"),
  online_problem: nullable(inferenceProblem),
  online_files: isMeasure,
  online_files_unread: isMeasure,
  online_unreadable_lines: isMeasure,
  items: nullable(arr(isExplanationItem)),
});
