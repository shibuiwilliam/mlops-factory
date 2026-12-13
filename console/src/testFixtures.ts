/**
 * Typed fixtures of the read API for the view tests: every builder returns a type generated from the
 * backend's OpenAPI document, so a fixture that the schema no longer allows fails the type check. They
 * are test support only (nothing in the application imports this file).
 */
import type {
  Activity,
  ActivityItem,
  ActivityNow,
  ActivityRecent,
  ActivityStoreItem,
  CandidateDevMetrics,
  CaseRunItem,
  CaseRuns,
  CaseStepItem,
  ExplanationItem,
  ExplanationState,
  InferenceGroupItem,
  InferenceGroups,
  JobSummary,
  JobSummaryItem,
  DataCardItem,
  DataCards,
  DataManifestItem,
  DataManifests,
  LocalCardStore,
  CaseDetail,
  EvaluationIntakeItem,
  EvaluationIntakes,
  EvaluationMetricItem,
  EvaluationReportDetail,
  EvaluationReportItem,
  EvaluationReports,
  ExperimentDetail,
  JobDetail,
  PermitDetail,
  QuickRunDetail,
  QuickRunItem,
  QuickRuns,
  ReleaseDetail,
  TrackingExperimentDetail,
  TrackingExperimentItem,
  TrackingExperiments,
  TrackingMetricItem,
  TrackingModelItem,
  TrackingModels,
  TrackingRunDetail,
  TrackingRunItem,
  TrackingRuns,
  TrackingServer,
  TemporalServer,
  TrackingVersionItem,
  WorkflowDetail,
  AsyncJobItem,
  AsyncJobs,
  BatchJobItem,
  BatchJobs,
  Budget,
  CandidateItem,
  Candidate,
  Candidates,
  CaseName,
  Cases,
  DashboardRows,
  Jobs,
  KillSwitch,
  LoopDetail,
  LoopHypothesis,
  LoopItem,
  LoopIteration,
  Loops,
  Measure,
  ModelId,
  Overview,
  Pipelines,
  Releases,
  Row,
  RowsPage,
  ScopeSection,
  SearchItem,
  Searches,
  SourceItem,
  StageItem,
  WorkflowItem,
} from "./api/client";
import { TIME_DIMENSIONS } from "./format/timeDimensions";
import type { Locale } from "./i18n/locale";
import { en } from "./i18n/messages/en";
import { ja } from "./i18n/messages/ja";
import { consoleTexts, englishSentences, japaneseTexts } from "./i18n/mixed";
import { describeFindings, scanFiles } from "./i18n/scan";
import { translate, type MessageKey } from "./i18n/translate";
import { cleanup, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { CSRF, ME, QUIET_POLLING, createApiClient, json, renderApp, scriptedFetch, settle, type Handler } from "./testing";

export const DIGEST_A = `sha256:${"a1b2c3d4".repeat(8)}`;
export const DIGEST_B = `sha256:${"0f".repeat(32)}`;
export const DIGEST_C = `sha256:${"9e".repeat(32)}`;
export const NOW = "2026-11-21T07:30:00Z";

export function measured(
  metric: string,
  value: number | string,
  unit = "count",
  extra: Partial<Measure> = {},
): Measure {
  return { metric, state: "measured", value, unit, simulated: false, estimated: false, source_ids: ["src-000000000001"], ...extra };
}

export function notMeasured(metric: string, reason: NonNullable<Measure["reason"]> = "not_measured", unit = "count"): Measure {
  return { metric, state: "not_measured", reason, unit, simulated: false, estimated: false, source_ids: ["src-000000000001"] };
}

export function refused(metric: string, reason: NonNullable<Measure["reason"]> = "integrity_mismatch", unit = "count"): Measure {
  return { metric, state: "refused", reason, unit, simulated: false, estimated: false, source_ids: ["src-000000000001"] };
}

export const SOURCE: SourceItem = {
  id: "src-000000000001",
  kind: "ledger_table",
  table: "jobs",
  where: { case_id: "anomaly_demo" },
  row_count: 3,
  present: true,
};

/**
 * One dimension for every name the backend gives a time (`vocab._TIMES`), alternating the two shapes it writes:
 * with a `Z` and with fractional seconds and `+00:00`. A screen that prints a dimension raw shows them as ISO text.
 */
export const TIME_DIMENSION_VALUES: Readonly<Record<string, string>> = Object.fromEntries(
  TIME_DIMENSIONS.map((name, index) => [name, index % 2 === 0 ? "2026-11-21T07:30:00Z" : "2026-11-21T07:30:00.123456+00:00"]),
);

/** A row whose dimensions are all the time-valued ones. */
export function timeRow(id: string, over: Partial<Row> = {}): Row {
  return row(id, { dimensions: { case: "anomaly_demo", ...TIME_DIMENSION_VALUES }, ...over });
}

export function row(id: string, over: Partial<Row> = {}): Row {
  return {
    id,
    section: "jobs",
    family: "ledger",
    provenance: "live",
    dimensions: { case: "anomaly_demo", state: "running" },
    values: [measured("jobs", 2)],
    ...over,
  };
}

const header = { schema_version: "factory.console.read/v1", generated_at: NOW, sources: [SOURCE] } as const;
const scoped = {
  ...header,
  scope: { project: null, model: null, applied: "none", unfiltered_sections: [] },
} as const;
const dashboard = {
  ...scoped,
  as_of: NOW,
  ledger: { present: true, taken_at: NOW, problem_code: null, size_bytes: 4096, profile: "lite" },
  replay_project: false,
  problems: [],
} as const;
/** The answers about the whole factory (the overview, the budget, the kill switch) say `global`, also with no project asked for. */
const GLOBAL_SCOPE = { project: null, model: null, applied: "global", unfiltered_sections: [] } as const;
const paged = (n: number, limit = 50, offset = 0) =>
  ({ total: measured("total", n), offset, limit, max_limit: 100 }) as const;

export function overview(over: Partial<Overview> = {}): Overview {
  return {
    ...dashboard,
    scope: GLOBAL_SCOPE,
    profile: measured("profile", "lite", "profile"),
    kill_switch: measured("kill_switch", "clear", "flag"),
    claude_cost: [measured("claude_cost_usd", 0.4, "usd", { estimated: true }), notMeasured("claude_cost_limit", "unknown", "usd")],
    jobs: [row("row-000000000001")],
    requests: [row("row-000000000002", { section: "requests", family: "operational", dimensions: { case: "anomaly_demo" }, values: [measured("requests", 3)] })],
    running: [row("row-000000000003", { section: "processes", dimensions: { job: "job-0123456789abcdef" }, values: [measured("pid", 4242, "pid")] })],
    running_total: measured("running_total", 1),
    release_operations_active: [],
    release_operations_active_total: measured("release_operations_active_total", 0),
    ...over,
  };
}

export function candidateItem(over: Partial<CandidateItem> = {}): CandidateItem {
  return {
    candidate: DIGEST_A,
    integrity: "verified",
    case: "anomaly_demo",
    model_id: "isolation-forest",
    schema_version: "factory.candidate/v1",
    created_at: NOW,
    registry_model: measured("registry_model", "anomaly-detector", "model_name"),
    registry_version: measured("registry_version", 3, "version"),
    inference_backend: measured("inference_backend", "legacy", "backend"),
    backend_format: measured("backend_format", "legacy", "format"),
    model_card: measured("model_card", DIGEST_B, "digest"),
    explanation: measured("explanation_status", "faithful", "status"),
    explanation_reports: measured("explanation_reports", 1),
    source_ids: ["src-000000000001"],
    ...over,
  };
}

export function candidates(items: CandidateItem[] = [candidateItem()], over: Partial<Candidates> = {}): Candidates {
  return {
    ...scoped,
    ...paged(items.length),
    scanned: measured("scanned", items.length),
    truncated: false,
    truncation_note: null,
    items,
    ...over,
  };
}

export function candidate(item: CandidateItem = candidateItem(), over: Partial<Candidate> = {}): Candidate {
  return { ...header, item, releases: [], releases_more: false, permits: [], permits_more: false, ...over };
}

export function cases(over: Partial<Cases> = {}): Cases {
  const names = ["anomaly_demo", "fraud_demo", "forecast_demo", "recommendation_demo", "vision_demo", "nlp_demo"] as const;
  return {
    ...dashboard,
    scanned: measured("scanned", 6),
    truncated: false,
    truncation_note: null,
    items: names.map((name, index) => ({
      case: name,
      contracts: [
        { name: "data", version: measured("contract_version", "factory.data/v1", "schema_version"), digest: measured("contract_digest", DIGEST_B, "digest") },
        { name: "evaluation", version: notMeasured("contract_version", "not_recorded", "schema_version"), digest: refused("contract_digest", "unreadable", "digest") },
      ],
      baseline_model: measured("baseline_model", `${name}-baseline`, "model_name"),
      comparison_models: [measured("comparison_model", `${name}-linear`, "model_name")],
      current_candidate: index === 0 ? measured("current_candidate", DIGEST_A, "digest") : notMeasured("current_candidate", "not_recorded", "digest"),
      route_generation: index === 0 ? measured("route_generation", 2, "generation") : notMeasured("route_generation", "not_recorded", "generation"),
      newest_candidate: index === 0 ? measured("newest_candidate", DIGEST_C, "digest") : notMeasured("newest_candidate", "not_recorded", "digest"),
      candidate_count: measured("candidate_count", index === 0 ? 3 : 0),
    })),
    ...over,
  };
}

export function releases(over: Partial<Releases> = {}): Releases {
  return {
    ...dashboard,
    ...paged(1),
    items: [row("row-0000000000a1", { section: "releases", family: "release", dimensions: { case: "anomaly_demo", release_id: "rel-1" }, values: [measured("release_version", 1, "version")] })],
    routes: [row("row-0000000000a2", { section: "routes", family: "release", dimensions: { case: "anomaly_demo", slot: "blue" }, values: [measured("route_generation", 2, "generation")] })],
    operations_active: [],
    operations_active_total: measured("operations_active_total", 0),
    ...over,
  };
}

export function rowsPage(rows: Row[] | null, over: Partial<RowsPage> = {}): RowsPage {
  return {
    ...scoped,
    ...(rows === null
      ? { total: notMeasured("total", "unavailable"), offset: 0, limit: 50, max_limit: 100 as const }
      : paged(rows.length)),
    refused: rows === null ? notMeasured("refused", "unavailable") : measured("refused", rows.filter((r) => r.values.some((v) => v.state === "refused")).length),
    items: rows,
    ...over,
  };
}

export function dashboardRows(rows: Row[], over: Partial<DashboardRows> = {}): DashboardRows {
  return { ...dashboard, ...paged(rows.length), items: rows, ...over };
}

export function jobs(rows: Row[] | null, over: Partial<Jobs> = {}): Jobs {
  return {
    ...dashboard,
    ...(rows === null
      ? { total: notMeasured("total", "unavailable"), offset: 0, limit: 50, max_limit: 100 as const }
      : paged(rows.length)),
    refused: rows === null ? notMeasured("refused", "unavailable") : measured("refused", 0),
    aggregates: [row("row-0000000000b1", { section: "queues", dimensions: { state: "running" }, values: [measured("jobs", 1)] })],
    items: rows,
    ...over,
  };
}

export function budget(over: Partial<Budget> = {}): Budget {
  return {
    ...dashboard,
    scope: GLOBAL_SCOPE,
    items: [row("row-0000000000c1", { section: "budget", family: "budget", dimensions: { scope: "session:claude" }, values: [measured("llm_usd_held", 0.6, "usd")] })],
    ...over,
  };
}

export function killSwitch(state: "clear" | "set" | "unmeasured" | "refused" = "clear"): KillSwitch {
  const base = { ...scoped, scope: GLOBAL_SCOPE, last_changed_by: measured("last_changed_by", "operator", "actor_id"), last_changed_at: measured("last_changed_at", NOW, "time") };
  if (state === "set") {
    return { ...base, kill_switch: measured("kill_switch", "set", "flag"), set_by: measured("set_by", "operator", "actor_id"), since: measured("since", NOW, "time") };
  }
  const missing = state === "refused" ? refused("kill_switch", "unreadable", "flag") : notMeasured("kill_switch", "unavailable", "flag");
  if (state === "clear") {
    return { ...base, kill_switch: measured("kill_switch", "clear", "flag"), set_by: notMeasured("set_by", "not_applicable", "actor_id"), since: notMeasured("since", "not_applicable", "time") };
  }
  return { ...base, kill_switch: missing, set_by: notMeasured("set_by", "unavailable", "actor_id"), since: notMeasured("since", "unavailable", "time") };
}

// ----------------------------------------------------------------------------- the workflow views (Y05)

export const WORKFLOW_ID = "pipeline-fraud_demo-0000000007-0000000007-000000007";
export const WORKFLOW_ID_B = "pipeline-anomaly_demo-0000000011-0000000011-000000011";
export const OPTIMISM = "The dev value of a trial a search selected from is optimistic: it is a search result, never an acceptance result.";

export function stage(name: StageItem["stage"], status: StageItem["status"], over: Partial<StageItem> = {}): StageItem {
  const hit = status === "hit";
  const idle = status === "pending" || status === "running";
  return {
    stage: name,
    status,
    reason: hit ? "cache_hit" : status === "ran" ? "executed" : null,
    cache: hit ? "hit" : status === "ran" ? "recorded" : null,
    cache_key_digest: idle ? null : DIGEST_B,
    trained: status === "ran" && name === "train",
    budget: hit ? "none" : status === "ran" ? "settled" : null,
    quarantined: false,
    job_id: status === "ran" ? "job-0123456789abcdef" : null,
    wall_seconds:
      status === "ran"
        ? measured("wall_seconds", 12.5, "seconds")
        : notMeasured("wall_seconds", hit ? "not_applicable" : "not_recorded", "seconds"),
    peak_rss_mib:
      status === "ran"
        ? measured("peak_rss_mib", 301.2, "mib")
        : notMeasured("peak_rss_mib", hit ? "not_applicable" : "not_recorded", "mib"),
    ...over,
  };
}

export function workflow(over: Partial<WorkflowItem> = {}): WorkflowItem {
  const stages = over.stages ?? [
    stage("validate", "hit"),
    stage("split", "hit"),
    stage("features", "ran"),
    stage("train", "ran"),
    stage("predict_dev", "hit"),
  ];
  return {
    workflow_id: WORKFLOW_ID,
    integrity: "ok",
    case: "fraud_demo",
    status: "succeeded",
    reason: "completed",
    attempt: 1,
    started_at: NOW,
    ended_at: NOW,
    request_digest: DIGEST_A,
    training_runs: measured("training_runs", stages.filter((s) => s.trained).length),
    cache_hits: measured("cache_hits", stages.filter((s) => s.status === "hit").length),
    stages,
    temporal_ui: null,
    source_ids: ["src-000000000001"],
    ...over,
  };
}

export function pipelines(items: WorkflowItem[] | null = [workflow()], over: Partial<Pipelines> = {}): Pipelines {
  return {
    ...scoped,
    ...(items === null
      ? { total: notMeasured("total", "unavailable"), offset: 0, limit: 50, max_limit: 100 as const }
      : paged(items.length)),
    refused: measured("refused", 0),
    temporal: { server: "stopped", ui_url: null, note: "the Temporal server is not running: workflow history is not live" },
    items,
    last_runs: [],
    ...over,
  };
}

export function search(over: Partial<SearchItem> = {}): SearchItem {
  const trial = (n: number, value: number | null, decision: "adopted" | "kept" | null) => ({
    study_trial: n,
    loop_trial: n + 1,
    proposal: n + 1,
    status: value === null ? ("failed" as const) : ("complete" as const),
    reason: value === null ? ("tell_refused" as const) : null,
    params: [
      { path: "train.hgb.max_iter", setting: 100 + n, withheld: null },
      { path: "train.hgb.loss", setting: "poisson", withheld: null },
    ],
    integrity: "ok" as const,
    params_state: "read" as const,
    params_not_listed: 0,
    decision_unreadable: false,
    dev_value:
      value === null
        ? notMeasured("dev_objective_value", "not_applicable", "dev_metric")
        : measured("dev_objective_value", value, "dev_metric", { note: "dev value of a search trial: optimistic after selection, not an acceptance result" }),
    decision,
    workflow_id: null,
  });
  return {
    loop_id: "exploop-req-forecast-1",
    integrity: "ok",
    case: "forecast_demo",
    status: "kept",
    stop_reason: "trial_cap",
    stop_state: "recorded",
    searched: true,
    decisions_unreadable: false,
    seed_withheld: false,
    unreadable_fields: [],
    ranges_not_listed: 0,
    sampler: "tpe",
    seed: 0,
    direction: "maximize",
    trials_per_range: 3,
    trial_count: measured("trial_count", 3),
    trials_truncated: false,
    dev_values_optimistic: true,
    study: { db: "present", refusal: null, studies: measured("studies", 1), db_trials: measured("db_trials", 3) },
    ranges: [
      {
        proposal: 0,
        space_digest: DIGEST_C,
        dimensions: [
          { path: "train.hgb.max_iter", kind: "int", low: 50, high: 400, choices: [], log: false, withheld: null, choices_not_listed: 0 },
          { path: "train.hgb.loss", kind: "choice", low: null, high: null, choices: ["squared_error", "poisson"], log: false, withheld: null, choices_not_listed: 0 },
        ],
        dimensions_not_listed: 0,
        limit_unreadable: false,
        points: 3,
        closed: true,
        trials_per_range: 3,
      },
    ],
    trials: [trial(0, 0.61, "kept"), trial(1, null, null), trial(2, 0.64, "adopted")],
    best_trial: 2,
    best_dev_value: measured("best_dev_value", 0.64, "dev_metric", { n: 2, note: "dev value of a search trial: optimistic after selection, not an acceptance result" }),
    incumbent_trial: 3,
    adopted_chain: [3],
    source_ids: ["src-000000000001"],
    ...over,
  };
}

export function searches(items: SearchItem[] | null = [search()], over: Partial<Searches> = {}): Searches {
  return {
    ...scoped,
    ...(items === null
      ? { total: notMeasured("total", "unavailable"), offset: 0, limit: 50, max_limit: 100 as const }
      : paged(items.length)),
    refused: measured("refused", 0),
    optimism_notice: OPTIMISM,
    search_count: items === null ? notMeasured("search_count", "unavailable") : measured("search_count", items.length),
    items,
    ...over,
  };
}

export function loopItem(over: Partial<LoopItem> = {}): LoopItem {
  return {
    loop_id: "exploop-req-forecast-1",
    kind: "experiment",
    integrity: "ok",
    case: "forecast_demo",
    status: "kept",
    stop_reason: "trial_cap",
    created_at: NOW,
    updated_at: NOW,
    trials: measured("trials", 3),
    hypotheses: measured("hypotheses", 4),
    attempts: measured("attempts", 3),
    fixes: notMeasured("fixes", "not_applicable"),
    stagnation: measured("stagnation", 1),
    resumes: measured("resumes", 0),
    incumbent_unreadable: false,
    incumbent_trial: 3,
    searched: true,
    source_ids: ["src-000000000001"],
    ...over,
  };
}

export function loops(items: LoopItem[] | null = [loopItem()], over: Partial<Loops> = {}): Loops {
  return {
    ...scoped,
    ...(items === null
      ? { total: notMeasured("total", "unavailable"), offset: 0, limit: 50, max_limit: 100 as const }
      : paged(items.length)),
    refused: measured("refused", 0),
    items,
    ...over,
  };
}

export function asyncJob(over: Partial<AsyncJobItem> = {}): AsyncJobItem {
  return {
    job_id: "ij-0000000001-0000000001-000000001",
    integrity: "ok",
    case: "fraud_demo",
    status: "succeeded",
    reason: "completed",
    record_count: measured("record_count", 3),
    attempt: 1,
    deduplicated_by_client: true,
    release_id: `rel-${"a".repeat(64)}`,
    candidate: DIGEST_C,
    model_version: 2,
    http_status: null,
    result_available: true,
    result_bytes: measured("result_bytes", 512, "bytes"),
    created_at: NOW,
    started_at: NOW,
    finished_at: NOW,
    deadline_at: NOW,
    expires_at: NOW,
    source_ids: ["src-000000000001"],
    ...over,
  };
}

export function asyncJobs(items: AsyncJobItem[] | null = [asyncJob()], over: Partial<AsyncJobs> = {}): AsyncJobs {
  const names = ["queued", "running", "succeeded", "failed", "cancelled", "expired", "deleted"] as const;
  return {
    ...scoped,
    ...(items === null
      ? { total: notMeasured("total", "unavailable"), offset: 0, limit: 50, max_limit: 100 as const }
      : paged(items.length)),
    refused: measured("refused", 0),
    store: items === null ? "absent" : "present",
    status_counts: items === null ? null : names.map((n) => ({ status: n, count: measured("job_count", items.filter((i) => i.status === n).length) })),
    items,
    ...over,
  };
}

export function batchJob(over: Partial<BatchJobItem> = {}): BatchJobItem {
  return {
    job_id: `bj-${"a".repeat(16)}`,
    integrity: "ok",
    case: "fraud_demo",
    status: "running",
    candidate: DIGEST_C,
    release_id: `rel-${"b".repeat(64)}`,
    attempt: 1,
    cancel_requested: false,
    row_count: measured("row_count", 1000),
    chunk_count: measured("chunk_count", 4),
    committed_chunk_count: measured("committed_chunk_count", 2),
    failed_row_count: notMeasured("failed_row_count", "not_recorded"),
    created_at: NOW,
    updated_at: NOW,
    ended_at: null,
    source_ids: ["src-000000000001"],
    ...over,
  };
}

export function batchJobs(items: BatchJobItem[] | null = [batchJob()], over: Partial<BatchJobs> = {}): BatchJobs {
  return {
    ...scoped,
    ...(items === null
      ? { total: notMeasured("total", "unavailable"), offset: 0, limit: 50, max_limit: 100 as const }
      : paged(items.length)),
    refused: measured("refused", 0),
    items,
    ...over,
  };
}

// ----------------------------------------------------------------------------- Data & Reports (Y35)

const CASE_NAMES = ["anomaly_demo", "fraud_demo", "forecast_demo", "recommendation_demo", "vision_demo", "nlp_demo"] as const;

/** A read manifest of the anomaly dataset as the backend answers it. */
export function manifestItem(over: Partial<DataManifestItem> = {}): DataManifestItem {
  return {
    file_asset_id: "ai4i2020",
    file_asset_id_length: null,
    manifest_state: "read",
    problem: null,
    asset_id: "ai4i2020",
    asset_id_length: null,
    name_matches: true,
    contract_check: "valid",
    manifest_digest: DIGEST_A,
    file_digest: DIGEST_B,
    kind: "raw",
    case: "anomaly_demo",
    publisher: "UCI Machine Learning Repository",
    publisher_length: null,
    license_name: "CC BY 4.0",
    license_length: null,
    source_kind: "https",
    source_url: "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip",
    source_url_length: null,
    retrieved_at: NOW,
    created_at: NOW,
    row_count: 10000,
    split_counts: [{ split_name: "train", split_name_length: null, row_count: 6000 }, { split_name: "<NA>", split_name_length: null, row_count: 0 }],
    split_counts_not_listed: 0,
    exclusion_count: 1,
    excluded_row_count: 203,
    file_count: 2,
    files: [
      { file_state: "listed", file_digest: DIGEST_C, size_bytes: 1234 },
      { file_state: "operator_area", file_digest: null, size_bytes: null },
    ],
    files_not_listed: 0,
    operator_file_count: 1,
    parent_count: 1,
    note_count: 3,
    invalid_fields: [],
    source_ids: ["src-000000000001"],
    ...over,
  };
}

/** A manifest file the console refuses: the id of its file name, why, and nothing of its content. */
export function refusedManifest(over: Partial<DataManifestItem> = {}): DataManifestItem {
  const nothing = {
    asset_id: null, name_matches: null, contract_check: null, manifest_digest: null, file_digest: null, kind: null, case: null,
    publisher: null, license_name: null, source_kind: null, source_url: null, retrieved_at: null, created_at: null, row_count: null,
    split_counts: null, exclusion_count: null, excluded_row_count: null, file_count: null, files: null, operator_file_count: null,
    parent_count: null, note_count: null,
  } as const;
  return manifestItem({ ...nothing, file_asset_id: "text-sha256:1111111111111111", file_asset_id_length: 21, manifest_state: "refused", problem: "symlink_in_path", ...over });
}

export function dataManifests(items: DataManifestItem[] | null = [manifestItem(), refusedManifest()], over: Partial<DataManifests> = {}): DataManifests {
  return {
    ...header,
    scope: GLOBAL_SCOPE,
    ...(items === null ? { total: notMeasured("total", "unavailable"), offset: 0, limit: 50, max_limit: 100 as const } : paged(items.length)),
    refused: items === null ? notMeasured("refused", "unavailable") : measured("refused", items.filter((i) => i.manifest_state === "refused").length),
    store: items === null ? "refused" : "present",
    problem: items === null ? "symlink_in_path" : null,
    items,
    not_listed: items === null ? null : 0,
    beyond_window: false,
    ...over,
  };
}

/** A card that is there, naming a candidate whose document verifies. */
export function cardItem(over: Partial<DataCardItem> = {}): DataCardItem {
  return {
    card_kind: "model_card",
    place: "report_card",
    case: "anomaly_demo",
    card_state: "present",
    problem: null,
    card_path: "docs/dev/report/cards/anomaly_demo/model-card.md",
    name_digest_prefix: null,
    size_bytes: 4096,
    file_digest: DIGEST_B,
    modified_at: NOW,
    title_state: "as_generated",
    model_id: "iforest",
    model_id_length: null,
    section_ids: ["identity", "data", "data_limits"],
    other_heading_count: 0,
    candidate_line: "one",
    candidate: DIGEST_A,
    candidate_state: "verified",
    name_matches_candidate: null,
    source_ids: ["src-000000000001"],
    ...over,
  };
}

/** A card with a fixed place and no file. */
export function missingCard(over: Partial<DataCardItem> = {}): DataCardItem {
  return cardItem({
    card_state: "not_generated", size_bytes: null, file_digest: null, modified_at: null, title_state: null, model_id: null,
    section_ids: null, other_heading_count: null, candidate_line: null, candidate: null, candidate_state: null, ...over,
  });
}

export function localCardStore(name: LocalCardStore["case"] = "anomaly_demo", over: Partial<LocalCardStore> = {}): LocalCardStore {
  return { case: name, store: "present", problem: null, card_count: 1, not_listed: 0, unrecognised_count: 0, ...over };
}

export function dataCards(over: Partial<DataCards> = {}): DataCards {
  return {
    ...header,
    scope: GLOBAL_SCOPE,
    slots: [
      cardItem(),
      cardItem({ card_kind: "data_card", place: "split_card", card_path: "docs/user/cards/data/anomaly_demo.md", model_id: null, candidate_line: "none", candidate: null, candidate_state: null, section_ids: ["facts", "known_limits"], other_heading_count: 2 }),
      missingCard({ card_kind: "data_card", case: "fraud_demo", card_path: "docs/dev/report/cards/fraud_demo/data-card.md" }),
    ],
    local_stores: CASE_NAMES.map((name) => localCardStore(name, name === "anomaly_demo" ? {} : { store: "missing", card_count: null, not_listed: null, unrecognised_count: null })),
    local_cards: [cardItem({ place: "local_card", card_path: `.factory/reports/model-cards/anomaly_demo/iforest-${"a".repeat(16)}.md`, name_digest_prefix: "a".repeat(16), name_matches_candidate: true })],
    ...over,
  };
}

export function caseStep(step: CaseStepItem["step"], over: Partial<CaseStepItem> = {}): CaseStepItem {
  return { step, step_state: "not_run", attempt_count: 0, exit_code: null, duration_seconds: null, peak_rss_mib: null, output_digest: null, updated_at: null, invalid_fields: [], ...over };
}

export function doneStep(step: CaseStepItem["step"], over: Partial<CaseStepItem> = {}): CaseStepItem {
  return caseStep(step, { step_state: "done", attempt_count: 1, exit_code: 0, duration_seconds: 12.3456, peak_rss_mib: 256.5, output_digest: DIGEST_C, updated_at: NOW, ...over });
}

export function caseRun(over: Partial<CaseRunItem> = {}): CaseRunItem {
  const steps = [doneStep("setup"), doneStep("doctor"), caseStep("fetch", { step_state: "failed", attempt_count: 2, exit_code: 1, updated_at: NOW }), caseStep("check"), caseStep("demo"), caseStep("acceptance")];
  return { run_kind: "case_run", case: "anomaly_demo", profile: "lite", profile_basis: "recorded", run_state: "partial", done_count: 2, step_total: 6, steps, ...over };
}

export function caseRuns(items: CaseRunItem[] | null = [caseRun(), caseRun({ run_kind: "offline_replay", case: "fraud_demo", profile: null, profile_basis: "none", run_state: "not_run", done_count: 0, step_total: 2, steps: [caseStep("smoke"), caseStep("demo")] })], over: Partial<CaseRuns> = {}): CaseRuns {
  const count = (metric: string, n: number) => (items === null ? notMeasured(metric, "unavailable") : measured(metric, n));
  return {
    ...header,
    scope: GLOBAL_SCOPE,
    store: items === null ? "unreadable" : "present",
    problem: items === null ? "unreadable" : null,
    items,
    record_count: count("case_record_count", 5),
    unattributed: count("unattributed_records", 0),
    unlisted: count("unlisted_records", 0),
    truncated: false,
    complete: items !== null,
    ...over,
  };
}

// ----------------------------------------------------------------------------- Activity (Y37)

export function activityItem(over: Partial<ActivityItem> = {}): ActivityItem {
  return { kind: "batch", run_state: "completed", integrity: "ok", time: NOW, time_state: "usable", case: "anomaly_demo", ref: "bj-0123456789abcdef", link: "job", search_established: true, source_ids: ["src-000000000001"], ...over };
}

export function activityStore(origin: ActivityStoreItem["origin"], over: Partial<ActivityStoreItem> = {}): ActivityStoreItem {
  return { origin, store: "present", problem: null, bound: 2000, run_count: measured("recorded_run_count", 1), listed_count: 1, cut_count: 0, unreadable_count: 0, ...over };
}

const ACTIVITY_ORIGINS: readonly ActivityStoreItem["origin"][] = ["quick", "pipeline", "experiment_loops", "batch", "async_job", "case_run", "acceptance"];
const ACTIVITY_KINDS: readonly ActivityItem["kind"][] = ["quick", "pipeline", "tuning", "experiment_loop", "batch", "async_job", "case_run", "acceptance"];

/** One row of every kind, as the backend orders them; `items` null: no source could be read. */
export function activity(
  items: ActivityItem[] | null = [
    activityItem({ kind: "quick", run_state: "succeeded", case: null, ref: QUICK_RUN_A, link: "quick" }),
    activityItem({ kind: "pipeline", run_state: "unfinished", ref: WORKFLOW_ID, link: "workflow" }),
    activityItem({ kind: "tuning", run_state: "frozen", ref: LOOP_A, link: "loop" }),
    activityItem({ kind: "experiment_loop", run_state: "unreadable", integrity: "unreadable", ref: LOOP_B, link: "loop", search_established: false, time: null, time_state: "not_usable", case: null }),
    activityItem({ ref: BATCH_JOB_A }),
    activityItem({ kind: "async_job", run_state: "queued", ref: ASYNC_JOB_A }),
    activityItem({ kind: "case_run", run_state: "waiting_human", ref: JOB_A }),
    activityItem({ kind: "acceptance", run_state: "admitted", ref: "eval-0123456789abcdef", link: null }),
  ],
  over: Partial<Activity> = {},
): Activity {
  const read = items !== null;
  return {
    ...header,
    scope: GLOBAL_SCOPE,
    total: read ? measured("total", items.length) : notMeasured("total", "unavailable"),
    offset: 0,
    limit: 50,
    max_limit: 100,
    items,
    listed_count: items?.length ?? 0,
    untimed_count: items?.filter((i) => i.time === null).length ?? 0,
    complete: read,
    stores: ACTIVITY_ORIGINS.map((origin) =>
      read ? activityStore(origin) : activityStore(origin, { store: "unreadable", problem: "unreadable", run_count: notMeasured("recorded_run_count", "unavailable"), listed_count: null, cut_count: null, unreadable_count: null }),
    ),
    kinds: ACTIVITY_KINDS.map((kind) => ({ kind, run_count: read ? measured("recorded_run_count", 1) : notMeasured("recorded_run_count", "unavailable") })),
    ...over,
  };
}

/** A source of the light read of what is running (Y39), read completely. */
export function activityNowStore(origin: ActivityNow["stores"][number]["origin"], over: Partial<ActivityNow["stores"][number]> = {}): ActivityNow["stores"][number] {
  return { origin, store: "present", problem: null, read_bound: 20, cut: false, final_cut: false, unreadable_count: 0, ...over };
}

const ACTIVITY_NOW_ORIGINS: readonly ActivityNow["stores"][number]["origin"][] = ["quick", "pipeline", "loop", "batch", "async_job", "job", "acceptance", "release_operation"];

export function activityNowItem(over: Partial<ActivityNow["running"][number]> = {}): ActivityNow["running"][number] {
  return { kind: "quick", phase: "running", run_state: "running", started_at: NOW, ended_at: null, case: null, resource_kind: "quick", resource_id: QUICK_RUN_A, source_ids: ["src-000000000001"], ...over };
}

/** What is running now (Y39): idle and complete by default (nothing running, no result found); `over` says the rest. */
export function activityNow(over: Partial<ActivityNow> = {}): ActivityNow {
  return {
    ...header,
    scope: GLOBAL_SCOPE,
    activity: "idle",
    running: [],
    running_count: measured("running_count", 0),
    stale: [],
    latest_failure: null,
    latest_completion: null,
    results_complete: true,
    stores: ACTIVITY_NOW_ORIGINS.map((origin) => activityNowStore(origin)),
    ...over,
  };
}

export function activityRecent(over: Partial<ActivityRecent> = {}): ActivityRecent {
  return {
    ...header,
    scope: GLOBAL_SCOPE,
    window_days: 7,
    quick_store: "present",
    recent_quick: measured("recent_quick_run_count", 2),
    tracking_store: "present",
    tracking_experiments: measured("mlflow_experiment_count", 3),
    ...over,
  };
}

// ----------------------------------------------------------------------------- the Inference supplement (Y36)

export function inferenceGroup(over: Partial<InferenceGroupItem> = {}): InferenceGroupItem {
  return {
    id: "row-0000000000b1",
    case: "anomaly_demo",
    provenance: "live",
    candidate: DIGEST_A,
    candidate_document: "verified",
    release_id: null,
    release_page: null,
    backend: measured("inference_backend", "legacy", "backend"),
    served_candidates: measured("served_candidates", 1),
    served_releases: measured("served_releases", 1),
    attempts: measured("attempts", 24),
    ok_responses: measured("ok_responses", 21),
    inference_errors: measured("inference_errors", 1),
    timeouts: measured("timeouts", 2),
    rejected: measured("rejected", 0),
    error_rate: measured("error_rate", 0.125, "ratio", { n: 24 }),
    latency_p50: measured("inference_latency_p50", 4.5, "ms", { n: 21 }),
    latency_p95: measured("inference_latency_p95", 12.123456, "ms", { n: 21 }),
    complete: true,
    ...over,
  };
}

export function inferenceGroups(by: InferenceGroups["by"] = "candidate", items: InferenceGroupItem[] | null = [inferenceGroup(by === "release" ? { release_id: `rel-${"a".repeat(64)}`, release_page: "recorded" } : by === "backend" ? { candidate: null, candidate_document: null } : {})], over: Partial<InferenceGroups> = {}): InferenceGroups {
  const read = items !== null;
  const count = (metric: string, n: number) => (read ? measured(metric, n) : refused(metric, "unreadable"));
  return {
    ...scoped,
    ...paged(items?.length ?? 0),
    total: read ? measured("total", items.length) : notMeasured("total", "unavailable"),
    by,
    store: read ? "present" : "unreadable",
    problem: read ? null : "unreadable",
    attempt_bound: 100000,
    recorded_attempts: notMeasured("recorded_attempts", "not_applicable"),
    grouped_attempts: count("grouped_attempts", 24),
    unassigned_attempts: count("unassigned_attempts", 0),
    complete: read,
    items,
    ...over,
  };
}

export function jobSummaryItem(over: Partial<JobSummaryItem> = {}): JobSummaryItem {
  return {
    id: "row-0000000000c1",
    kind: "batch",
    case: "anomaly_demo",
    status: "completed",
    attribution: "not_applied",
    jobs: measured("summary_jobs", 2),
    item_count: measured("summary_items", 200),
    failed_count: measured("summary_failed", 0),
    complete: true,
    ...over,
  };
}

export function jobSummary(items: JobSummaryItem[] | null = [jobSummaryItem(), jobSummaryItem({ id: "row-0000000000c2", kind: "async", case: "fraud_demo", status: "failed", failed_count: notMeasured("summary_failed", "not_applicable") })], over: Partial<JobSummary> = {}): JobSummary {
  const read = items !== null;
  const store = read ? "present" : "unreadable";
  const count = (metric: string, n: number) => (read ? measured(metric, n) : refused(metric, "unreadable"));
  return {
    ...scoped,
    ...paged(items?.length ?? 0),
    total: read ? measured("total", items.length) : notMeasured("total", "unavailable"),
    job_bound: 100000,
    batch_recorded: notMeasured("recorded_jobs", "not_applicable"),
    async_recorded: notMeasured("recorded_jobs", "not_applicable"),
    batch_store: store,
    batch_problem: read ? null : "unreadable",
    batch_unassigned: count("unassigned_jobs", 0),
    async_store: store,
    async_problem: read ? null : "unreadable",
    async_unassigned: count("unassigned_jobs", 0),
    items,
    ...over,
  };
}

export function explanationItem(over: Partial<ExplanationItem> = {}): ExplanationItem {
  return {
    id: "row-0000000000d9",
    candidate: DIGEST_A,
    case: "anomaly_demo",
    candidate_document: "verified",
    explanation: measured("explanation_status", "unfaithful", "status"),
    explanation_reports: measured("explanation_reports", 2),
    online_requests: measured("online_explanation_requests", 3),
    online_explanations: measured("online_explanations", 5),
    online_truncated: measured("online_truncated", 0),
    ...over,
  };
}

export function explanationState(items: ExplanationItem[] | null = [explanationItem()], over: Partial<ExplanationState> = {}): ExplanationState {
  const read = items !== null;
  return {
    ...scoped,
    ...paged(items?.length ?? 0),
    total: read ? measured("total", items.length) : notMeasured("total", "unavailable"),
    candidate_store: read ? "present" : "unreadable",
    online_store: read ? "present" : "unreadable",
    online_problem: read ? null : "unreadable",
    online_files: read ? measured("online_files", 1) : refused("online_files", "unreadable"),
    online_files_unread: read ? measured("online_files_unread", 0) : refused("online_files_unread", "unreadable"),
    online_unreadable_lines: read ? measured("online_unreadable_lines", 0) : refused("online_unreadable_lines", "unreadable"),
    items,
    ...over,
  };
}

export type Routes = Record<string, Handler>;

/** A scripted API that answers every read endpoint with a healthy fixture; `over` replaces some of them. */
export function readRoutes(over: Routes = {}, who: object = ME): Routes {
  const ok = (body: unknown): Handler => () => json(200, body);
  return {
    "GET /api/me": ok(who),
    "GET /api/csrf": ok(CSRF),
    "GET /api/overview": ok(overview()),
    "GET /api/cases": ok(cases()),
    "GET /api/candidates": ok(candidates()),
    [`GET /api/candidates/${DIGEST_A}`]: ok(candidate()),
    "GET /api/releases": ok(releases()),
    "GET /api/releases/operations": ok(rowsPage([])),
    "GET /api/releases/permits": ok(rowsPage([row("row-0000000000d1", { section: "permits", family: "release", dimensions: { status: "unknown" }, values: [measured("permits", 1)] })])),
    "GET /api/releases/experiments": ok(rowsPage([])),
    "GET /api/inference": ok(dashboardRows([row("row-0000000000e1", { section: "latency", family: "operational", dimensions: { case: "anomaly_demo" }, values: [measured("latency_p95", 12.5, "ms")] })])),
    "GET /api/drift": ok(dashboardRows([row("row-0000000000e2", { section: "drift", family: "quality", dimensions: { case: "anomaly_demo" }, values: [measured("verdict", "no_drift", "status")] })])),
    "GET /api/feedback": ok(dashboardRows([row("row-0000000000e3", { section: "labels", family: "quality", dimensions: { case: "anomaly_demo" }, values: [notMeasured("label_coverage", "not_arrived", "ratio")] })])),
    "GET /api/review-queue": ok(dashboardRows([row("row-0000000000e4", { section: "review", family: "human", dimensions: { case: "anomaly_demo" }, values: [measured("queued", 4)] })])),
    "GET /api/ledger/jobs": ok(jobs([row("row-0000000000f1", { dimensions: { job: "job-0123456789abcdef", state: "running" }, values: [measured("age", 12, "s")] })])),
    "GET /api/ledger/budget": ok(budget()),
    "GET /api/kill-switch": ok(killSwitch("clear")),
    "GET /api/pipelines": ok(pipelines()),
    "GET /api/tuning": ok(searches()),
    "GET /api/development": ok(loops()),
    "GET /api/async-jobs": ok(asyncJobs()),
    "GET /api/batch-jobs": ok(batchJobs()),
    "GET /api/quick": ok(quickRuns()),
    "GET /api/tracking": ok(trackingExperiments()),
    "GET /api/tracking/runs": ok(trackingRuns()),
    "GET /api/tracking/models": ok(trackingModels()),
    "GET /api/tracking/server": ok(trackingServer()),
    "GET /api/temporal/server": ok(temporalServer()),
    "GET /api/evaluations": ok(evaluationReports()),
    "GET /api/evaluations/intakes": ok(evaluationIntakes()),
    [`GET /api/devmetrics/${DIGEST_A}`]: ok(devMetrics()),
    "GET /api/data/manifests": ok(dataManifests()),
    "GET /api/data/cards": ok(dataCards()),
    "GET /api/data/runs": ok(caseRuns()),
    "GET /api/activity": ok(activity()),
    "GET /api/activity/now": ok(activityNow()),
    "GET /api/activity/recent": ok(activityRecent()),
    "GET /api/inference/by-candidate": ok(inferenceGroups("candidate")),
    "GET /api/inference/by-release": ok(inferenceGroups("release")),
    "GET /api/inference/by-backend": ok(inferenceGroups("backend")),
    "GET /api/inference/job-summary": ok(jobSummary()),
    "GET /api/inference/explanations": ok(explanationState()),
    ...over,
  };
}

/** What an answer says the Project and Model did to it (Y15): `scope` replaced on a fixture of any scoped read. */
export function withScope<T extends object>(
  body: T,
  scope: {
    applied: "none" | "filtered" | "partial" | "global";
    project?: CaseName | null;
    model?: ModelId | null;
    unfiltered_sections?: readonly ScopeSection[];
  },
): T {
  return {
    ...body,
    scope: { project: scope.project ?? null, model: scope.model ?? null, applied: scope.applied, unfiltered_sections: [...(scope.unfiltered_sections ?? [])] },
  };
}

/**
 * Every scoped read of `readRoutes` answering with its fixture and the given `scope` (what the backend would say for that
 * project); `only` narrows it to some routes. The kill switch, `/api/me` and the by-id candidate keep their own answers.
 */
export function scopedReads(scope: Parameters<typeof withScope>[1], only?: (key: string) => boolean): Routes {
  const out: Routes = {};
  for (const [key, handler] of Object.entries(readRoutes())) {
    const reads = key.startsWith("GET /api/") && !/\/api\/(me|csrf|kill-switch|activity\/now)$/.test(key) && !key.includes("/candidates/sha256");
    if (!reads || (only !== undefined && !only(key))) continue;
    out[key] = async (call) => json(200, withScope((await (await handler(call)).json()) as object, scope));
  }
  return out;
}


// ----------------------------------------------------------------------------- the detail screens and the links (Y18)

/** Ids with the real shapes (what `links/resources.ts` accepts and the backend's detail routes validate). */
export const REL_A = `rel-${"a".repeat(64)}`;
export const REL_B = `rel-${"b".repeat(64)}`;
export const PERMIT_A = "permit-0123456789abcdef";
export const PERMIT_B = "permit-fedcba9876543210";
export const JOB_A = "job-0123456789abcdef";
export const ASYNC_JOB_A = "ij-0000000001-0000000001-000000001";
export const BATCH_JOB_A = `bj-${"a".repeat(16)}`;
export const REQUEST_A = "req-forecast";
export const OP_A = `op-${"1".repeat(32)}`;

const detailHeader = { schema_version: "factory.console.read/v1", generated_at: NOW, sources: [SOURCE] } as const;

/** A row with the dimensions and values of a release record (the dashboard's `releases` section). */
export function releaseRow(release = REL_A, over: Partial<Row["dimensions"]> = {}): Row {
  return row("row-0000000000r1", {
    section: "releases",
    family: "release",
    dimensions: { case: "anomaly_demo", release_id: release, candidate: DIGEST_A, permit_id: PERMIT_A, current: "yes", ...over },
    values: [measured("route_generation", 2, "generation"), measured("candidate_model", "iforest", "model_id")],
  });
}

export function operationRow(): Row {
  return row("row-0000000000o1", {
    section: "releases",
    family: "release",
    dimensions: { op_id: OP_A, case: "anomaly_demo", kind: "deploy", state: "completed", from_release: REL_B, to_release: REL_A, candidate: DIGEST_A, permit_id: PERMIT_A },
    values: [measured("from_generation", 1, "generation"), measured("to_generation", 2, "generation")],
  });
}

export function permitRow(permit = PERMIT_A): Row {
  return row("row-0000000000p1", {
    section: "permits",
    family: "release",
    dimensions: { permit_id: permit, case: "anomaly_demo", candidate: DIGEST_A, status: "used", used_by_release: REL_A },
    values: [measured("validity_s", 3600, "s")],
  });
}

export function routeRow(role: "current" | "retained" = "current", release = REL_A): Row {
  return row(role === "current" ? "row-0000000000q1" : "row-0000000000q2", {
    section: "routes",
    family: "release",
    dimensions: { case: "anomaly_demo", role, release_id: release, candidate: DIGEST_A },
    values: [measured("route_generation", 2, "generation")],
  });
}

export function caseDetail(name: CaseName = "anomaly_demo", over: Partial<CaseDetail> = {}): CaseDetail {
  const item = cases().items.find((i) => i.case === name) ?? cases().items[0];
  if (item === undefined) throw new Error("no case");
  return {
    ...detailHeader,
    item: {
      ...item,
      baseline_model: measured("baseline_model", "robust-distance", "model_id"),
      comparison_models: [measured("comparison_model", "iforest", "model_id")],
    },
    routes: [routeRow()],
    releases: [releaseRow()],
    releases_more: false,
    candidates: [candidateItem({ model_id: "iforest" }), candidateItem({ candidate: DIGEST_C, model_id: "robust-distance" })],
    candidates_more: true,
    workflows: [workflow({ workflow_id: WORKFLOW_ID_B, case: "anomaly_demo" })],
    workflows_more: false,
    loops: [loopItem()],
    loops_more: false,
    ...over,
  };
}

export function releaseDetail(release = REL_A, over: Partial<ReleaseDetail> = {}): ReleaseDetail {
  return {
    ...detailHeader,
    release,
    entry: releaseRow(release),
    case: "anomaly_demo",
    candidate: DIGEST_A,
    permit: PERMIT_A,
    slot: "current",
    operations: [operationRow()],
    operations_more: false,
    routes: [routeRow(), routeRow("retained", REL_B)],
    permit_entry: permitRow(),
    permit_read: "found",
    async_jobs: [ASYNC_JOB_A],
    batch_jobs: [BATCH_JOB_A],
    jobs_more: false,
    ...over,
  };
}

export function permitDetail(permit = PERMIT_A, over: Partial<PermitDetail> = {}): PermitDetail {
  return { ...detailHeader, permit, entry: permitRow(permit), operations: [operationRow()], operations_more: false, releases: [releaseRow()], releases_more: false, candidate: DIGEST_A, case: "anomaly_demo", ...over };
}

export function workflowDetail(item: WorkflowItem = workflow(), over: Partial<WorkflowDetail> = {}): WorkflowDetail {
  return {
    ...detailHeader,
    item,
    temporal: { server: "stopped", ui_url: null, note: "the Temporal server is not running: workflow history is not live" },
    stage_jobs: [JOB_A],
    experiment_loops: [`exploop-${REQUEST_A}-1`],
    ...over,
  };
}

export function experimentDetail(request = REQUEST_A, over: Partial<ExperimentDetail> = {}): ExperimentDetail {
  return {
    ...detailHeader,
    case: "forecast_demo",
    request_state: "Frozen",
    created_at: NOW,
    updated_at: NOW,
    loops: [loopItem({ loop_id: `exploop-${request}-1` })],
    searches: [search({ loop_id: `exploop-${request}-1` })],
    budget: [row("row-0000000000b2", { section: "budget", family: "budget", dimensions: { dimension: "trials" }, values: [measured("limit", 10, "trials"), measured("committed", 3, "trials")] })],
    workflows: [WORKFLOW_ID],
    optimism_notice: OPTIMISM,
    ...over,
  };
}

// ----------------------------------------------------------------------------- one experiment loop (Y34)

export const LOOP_A = `exploop-${REQUEST_A}-1`;
const LOOP_NOTE = "dev value of a loop trial: optimistic after selection, not an acceptance result";
const loopValue = (metric: string, value: number) => measured(metric, value, "dev_metric", { note: LOOP_NOTE });
const marked = (part: NonNullable<LoopIteration["sentences"]>[number]["part"], digit: string) =>
  ({ part, availability: "marked", text_digest: `text-sha256:${digit.repeat(16)}`, text_length: 42 }) as const;

export function loopHypothesis(over: Partial<LoopHypothesis> = {}): LoopHypothesis {
  return {
    availability: "read",
    model_name: "hgb",
    expected_metric: "mae",
    expected_direction: "decrease",
    min_effect: measured("min_effect", 1.5, "dev_metric"),
    params: [
      { path: "train.hgb.max_iter", setting: 250, withheld: null },
      { path: "text-sha256:0123456789abcdef", setting: null, withheld: "not_tunable" },
    ],
    params_not_listed: 0,
    ranges: [],
    ranges_not_listed: 0,
    scope_paths: 0,
    unreadable_fields: [],
    invalid_fields: [],
    min_effect_withheld: false,
    ...over,
  };
}

/** A proposal with a trial that ran; `trial: false` gives one with none (refused, a stop ...). */
export function loopIteration(over: Partial<LoopIteration> = {}, trial = true): LoopIteration {
  const value = (metric: string, v: number) => (trial ? loopValue(metric, v) : notMeasured(metric, "not_applicable", "dev_metric"));
  return {
    proposal: 0,
    integrity: "ok",
    unreadable_fields: [],
    proposer: "deterministic",
    action: "propose",
    progress: "adopted",
    refusal_codes: [],
    claim_differs: false,
    hypothesis: loopHypothesis(),
    sentences: [marked("observation", "a"), marked("change", "b"), marked("mechanism", "c"), marked("refute_if", "d")],
    loop_trial: trial ? 1 : null,
    attempt_count: trial ? measured("attempts", 1) : notMeasured("attempts", "not_applicable"),
    verdict: trial ? "supported" : null,
    failure_class: null,
    metric_name: trial ? "mae" : null,
    dev_value: value("loop_dev_value", 40.123456),
    dev_lower: value("loop_dev_lower_bound", 38.5),
    dev_upper: value("loop_dev_upper_bound", 41.75),
    incumbent_value: value("loop_incumbent_value", 45.5),
    delta: value("loop_delta", 5.376544),
    delta_lower: value("loop_delta_lower_bound", 2.25),
    delta_upper: value("loop_delta_upper_bound", 8.5),
    threshold: value("loop_adopt_threshold", 0),
    incumbent_trial: trial ? 0 : null,
    range_proposal: null,
    range_points: null,
    range_closed: null,
    study_trial: null,
    study_status: null,
    workflow_id: null,
    workflow_recorded: false,
    ...over,
  };
}

export function loopDetail(loop = LOOP_A, over: Partial<LoopDetail> = {}): LoopDetail {
  const point = loopIteration({
    proposal: 2,
    proposer: "optuna",
    progress: "kept",
    verdict: "refuted",
    range_proposal: 1,
    study_trial: 0,
    study_status: "complete",
    workflow_id: WORKFLOW_ID,
    workflow_recorded: true,
  });
  const range = loopIteration(
    {
      proposal: 1,
      progress: "range_admitted",
      range_points: 1,
      range_closed: true,
      hypothesis: loopHypothesis({ params: [], ranges: [{ path: "train.hgb.max_iter", low: 50, high: null, choices: [], withheld: null, choices_not_listed: 0 }] }),
    },
    false,
  );
  const refused = loopIteration({ proposal: 0, progress: "refused", refusal_codes: ["not_tunable", "out_of_range"], claim_differs: true }, false);
  const stop = loopIteration({ proposal: 3, action: "stop", progress: "proposer_stop", hypothesis: null, sentences: [marked("proposer_note", "e")] }, false);
  return {
    ...detailHeader,
    loop_id: loop,
    integrity: "ok",
    summary: loopItem({ loop_id: loop }),
    case: "forecast_demo",
    model_name: "hgb",
    proposer: "deterministic",
    primary_metric: "mae",
    metric_direction: "minimize",
    stop_state: "recorded",
    outcome: "candidate_frozen",
    best_trial: 1,
    time_refused: false,
    unreadable_events: measured("unreadable_events", 0),
    events_truncated: false,
    unreadable_fields: [],
    start: {
      availability: "recorded",
      unreadable_fields: [],
      metric_name: "mae",
      dev_value: loopValue("loop_dev_value", 45.5),
      dev_lower: loopValue("loop_dev_lower_bound", 43),
      dev_upper: loopValue("loop_dev_upper_bound", 48),
      row_count: measured("loop_dev_row_count", 800),
    },
    iteration_count: measured("iteration_count", 4),
    iterations: [refused, range, point, stop],
    iterations_not_listed: 0,
    search_state: "read",
    search: search({ loop_id: loop }),
    withheld_values: measured("withheld_values", 0),
    not_listed_values: measured("not_listed_values", 0),
    optimism_notice: OPTIMISM,
    ...over,
  };
}

/** A search with every kind of damaged, withheld and cut part, and one that stopped without a recorded reason. */
export function damagedSearches() {
  const [first] = search().trials;
  if (first === undefined) throw new Error("fixture has no trial");
  const reasons = ["not_tunable", "outside_range", "wrong_type", "seed_not_admitted", "unreadable", "case_unknown", "too_long"] as const;
  const [range] = search().ranges;
  const [dimension] = range?.dimensions ?? [];
  if (range === undefined || dimension === undefined) throw new Error("fixture has no range");
  const damaged = search({
    status: "unreadable",
    stop_reason: null,
    stop_state: "unreadable",
    seed: null,
    seed_withheld: true,
    sampler: null,
    unreadable_fields: ["sampler", "trials_per_range"],
    ranges_not_listed: 4,
    decisions_unreadable: true,
    adopted_chain: [],
    incumbent_trial: null,
    ranges: [
      {
        ...range,
        limit_unreadable: true,
        trials_per_range: null,
        dimensions_not_listed: 3,
        dimensions: [
          { ...dimension, path: "train.hgb.loss", kind: null, low: null, high: null, withheld: "unreadable" },
          { ...dimension, path: "train.hgb.class_weight", kind: "choice", low: null, high: null, withheld: "too_long", choices_not_listed: 18000 },
        ],
      },
    ],
    trials: [
      { ...first, study_trial: 0, params_not_listed: 2, params: reasons.map((why, i) => ({ path: `train.hgb.p${String(i)}`, setting: null, withheld: why })) },
      { ...first, study_trial: 1, proposal: 1, integrity: "unreadable", status: "not_recorded", decision: null, params: [], params_state: "unreadable" },
      { ...first, study_trial: 2, proposal: 2, params: [], params_state: "not_recorded", decision: null, decision_unreadable: true },
    ],
  });
  const unsure = search({ loop_id: "exploop-req-forecast-3", integrity: "unreadable", searched: null, status: "unreadable", ranges: [], trials: [] });
  const unrecorded = search({ loop_id: "exploop-req-forecast-2", status: "halted", stop_reason: null, stop_state: "not_recorded", seed: null, unreadable_fields: ["seed"] });
  return searches([damaged, unrecorded, unsure]);
}

export const LOOP_B = "exploop-req-forecast-9";

/** A loop whose record is partly unreadable: every refusal, withheld reason, failed and unknown proposal, no search. */
export function damagedLoopDetail(loop = LOOP_B): LoopDetail {
  const bad = (metric: string, unit = "count") => refused(metric, "unreadable", unit);
  const unknown = (metric: string) => notMeasured(metric, "unavailable", "dev_metric");
  const failed = loopIteration(
    {
      proposal: 150,
      progress: "failed",
      failure_class: "timeout",
      loop_trial: 4,
      attempt_count: measured("attempts", 2),
      dev_value: notMeasured("loop_dev_value", "not_recorded", "dev_metric"),
      verdict: null,
      hypothesis: loopHypothesis({
        availability: "unreadable",
        min_effect: refused("min_effect", "unreadable", "dev_metric"),
        params: (["not_tunable", "outside_range", "wrong_type", "seed_not_admitted", "unreadable", "case_unknown"] as const).map((why, i) => ({ path: `text-sha256:${String(i).repeat(16)}`, setting: null, withheld: why })),
        params_not_listed: 3,
        ranges: [
          { path: "train.hgb.learning_rate", low: null, high: null, choices: [], withheld: "outside_range", choices_not_listed: 0 },
          { path: "train.hgb.loss", low: null, high: null, choices: ["poisson", "squared_error"], withheld: null, choices_not_listed: 0 },
          { path: "train.hgb.class_weight", low: null, high: null, choices: [], withheld: "too_long", choices_not_listed: 18000 },
        ],
        ranges_not_listed: 2,
        scope_paths: null,
      }),
      sentences: [
        { part: "observation", availability: "unreadable", text_digest: null, text_length: null },
        { part: "change", availability: "not_recorded", text_digest: null, text_length: null },
      ],
    },
    false,
  );
  const dead = loopIteration(
    { proposal: 151, integrity: "unreadable", progress: "unknown", claim_differs: null, proposer: null, action: null, hypothesis: null, sentences: [], attempt_count: bad("attempts"), dev_value: bad("loop_dev_value", "dev_metric") },
    false,
  );
  const empty = loopIteration({ proposal: 152, progress: "not_checked", hypothesis: loopHypothesis({ availability: "not_recorded", params: [] }), dev_value: unknown("loop_dev_value") }, false);
  // every stored fact of this proposal is present and is not what the loop writes
  const wrong = loopIteration({
    proposal: 155,
    progress: "unknown",
    unreadable_fields: ["proposer", "action", "refusal_codes", "verdict", "metric_name", "incumbent_trial", "failure_class", "range_point", "study_trial", "study_status", "workflow"],
    proposer: null,
    action: null,
    verdict: null,
    metric_name: null,
    incumbent_trial: null,
    hypothesis: loopHypothesis({
      availability: "unreadable",
      unreadable_fields: ["model_name", "expected_metric", "expected_direction", "params", "ranges", "scope_paths"],
      model_name: null,
      expected_metric: null,
      expected_direction: null,
      params: [],
      scope_paths: null,
      min_effect: refused("min_effect", "unreadable", "dev_metric"),
    }),
    sentences: [],
  });
  // read, and holding values a hypothesis may not hold; and a predicted effect too large to show
  const bad_values = loopIteration(
    {
      proposal: 156,
      progress: "refused",
      refusal_codes: ["not_falsifiable"],
      hypothesis: loopHypothesis({
        availability: "invalid",
        invalid_fields: ["model_name", "expected_metric", "expected_direction", "params", "ranges", "scope_paths", "min_effect"],
        model_name: null,
        expected_metric: null,
        expected_direction: null,
        params: [],
        scope_paths: null,
        min_effect: notMeasured("min_effect", "not_applicable", "dev_metric"),
      }),
      sentences: [{ part: "observation", availability: "invalid", text_digest: null, text_length: null }],
    },
    false,
  );
  const large = loopIteration(
    { proposal: 157, progress: "refused", hypothesis: loopHypothesis({ min_effect_withheld: true, min_effect: notMeasured("min_effect", "not_applicable", "dev_metric") }) },
    false,
  );
  const missing = loopIteration({ proposal: 153, progress: "open", workflow_id: WORKFLOW_ID_B, workflow_recorded: false, study_trial: 2, study_status: "running", hypothesis: null, sentences: [] });
  const range = loopIteration({ proposal: 154, progress: "range_admitted", claim_differs: null, range_points: null, range_closed: null, hypothesis: null, sentences: [] }, false);
  return loopDetail(loop, {
    integrity: "unreadable",
    summary: loopItem({ loop_id: loop, integrity: "unreadable", status: "unreadable", stop_reason: null, created_at: null, trials: bad("trials"), attempts: bad("attempts"), stagnation: bad("stagnation"), incumbent_trial: null }),
    case: null,
    model_name: null,
    proposer: null,
    primary_metric: null,
    metric_direction: null,
    stop_state: "unreadable",
    outcome: null,
    best_trial: null,
    time_refused: true,
    unreadable_events: measured("unreadable_events", 3),
    events_truncated: true,
    unreadable_fields: ["case", "model_name", "proposer", "primary_metric", "metric_direction", "search_setting", "stop_reason", "outcome", "best_trial"],
    start: { availability: "unreadable", unreadable_fields: ["metric_name"], metric_name: null, dev_value: unknown("loop_dev_value"), dev_lower: unknown("loop_dev_lower_bound"), dev_upper: unknown("loop_dev_upper_bound"), row_count: notMeasured("loop_dev_row_count", "unavailable") },
    iteration_count: notMeasured("iteration_count", "unavailable"),
    iterations: [failed, dead, empty, missing, range, wrong, bad_values, large],
    iterations_not_listed: 150,
    search_state: "incomplete",
    search: null,
    withheld_values: notMeasured("withheld_values", "not_applicable"),
    not_listed_values: notMeasured("not_listed_values", "not_applicable"),
  });
}

export function jobDetail(kind: "ledger" | "async" | "batch" = "ledger", over: Partial<JobDetail> = {}): JobDetail {
  const ledger = row("row-0000000000j1", {
    dimensions: { job_id: JOB_A, operation: "train", case: "anomaly_demo", state: "succeeded" },
    values: [measured("attempt", 1, "count")],
  });
  return {
    ...detailHeader,
    kind,
    ledger_job: kind === "ledger" ? ledger : null,
    async_job: kind === "async" ? asyncJob({ job_id: ASYNC_JOB_A, release_id: REL_A, candidate: DIGEST_A, case: "anomaly_demo" }) : null,
    batch_job: kind === "batch" ? batchJob({ job_id: BATCH_JOB_A, release_id: REL_A, candidate: DIGEST_A, case: "anomaly_demo" }) : null,
    workflows: kind === "ledger" ? [WORKFLOW_ID] : [],
    ...over,
  };
}

// ----------------------------------------------------------------------------- the Quick screens (Y31)

export const QUICK_RUN_A = "20261120-3b9f0e2a-6c1d-4f4e-9a57-0d8c2b1e7a10";
export const QUICK_RUN_B = "20261121-0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d";
export const QUICK_RUN_C = "20261121-00000000-0000-4000-8000-000000000001";

/** A finished quick run as the list shows it: a binary task, a test value with a long decimal part, two verdicts. */
export function quickRun(over: Partial<QuickRunItem> = {}): QuickRunItem {
  return {
    run_id: QUICK_RUN_A,
    integrity: "ok",
    run_state: "succeeded",
    reason: null,
    summary_state: "present",
    task: "binary",
    primary_metric: "average_precision",
    direction: "maximize",
    test_value: measured("test_value", 0.6123456, "score", { note: "quick modeling: dev result, the test split was used once" }),
    verdict_vs_dummy: "inconclusive",
    verdict_vs_linear: "no_detectable_difference",
    created_at: NOW,
    updated_at: NOW,
    source_ids: ["src-000000000001"],
    ...over,
  };
}

/** A run that is still running: it has a manifest and no summary yet, so its values are not measured (never 0). */
export function runningQuickRun(run = QUICK_RUN_B): QuickRunItem {
  return quickRun({
    run_id: run,
    run_state: "running",
    summary_state: "absent",
    task: null,
    primary_metric: null,
    direction: null,
    test_value: notMeasured("test_value", "not_measured", "score"),
    verdict_vs_dummy: null,
    verdict_vs_linear: null,
  });
}

/** A run whose manifest cannot be read or verified: a refused item that hides no other run. */
export function unreadableQuickRun(run = QUICK_RUN_C): QuickRunItem {
  return quickRun({
    run_id: run,
    integrity: "unreadable",
    run_state: "unreadable",
    reason: "run_corrupt",
    summary_state: "unreadable",
    task: null,
    primary_metric: null,
    direction: null,
    test_value: refused("test_value", "unreadable", "score"),
    verdict_vs_dummy: null,
    verdict_vs_linear: null,
    created_at: null,
    updated_at: null,
  });
}

export function quickRuns(items: QuickRunItem[] | null = [quickRun(), runningQuickRun()], over: Partial<QuickRuns> = {}): QuickRuns {
  return {
    ...header,
    scope: GLOBAL_SCOPE,
    ...(items === null
      ? { total: notMeasured("total", "unavailable"), offset: 0, limit: 50, max_limit: 100 as const }
      : paged(items.length)),
    scanned: items === null ? notMeasured("scanned", "unavailable") : measured("scanned", items.length),
    truncated: false,
    refused: measured("refused", items === null ? 0 : items.filter((i) => i.integrity === "unreadable").length),
    items,
    ...over,
  };
}

const QUICK_STEPS = ["intake", "profile", "split", "screen", "features", "baseline", "tune", "final", "record", "report"] as const;

/** The detail of a finished run (every step done), with a small test part, hostile names shown as markers and three commands. */
export function quickDetail(run = QUICK_RUN_A, over: Partial<QuickRunDetail> = {}): QuickRunDetail {
  const item = quickRun({ run_id: run });
  const optimistic = "quick modeling: valid value of a search-stage model, optimistic after selection";
  return {
    ...detailHeader,
    item,
    profile: "lite",
    attempt: 1,
    steps: QUICK_STEPS.map((step) => ({ step, step_state: "done" as const, attempt: 1, reason: null })),
    split_strategy: "stratified",
    train_count: measured("train_count", 98),
    valid_count: measured("valid_count", 21),
    test_count: measured("test_count", 21),
    feature_count: measured("feature_count", 4),
    test_split_used_once: true,
    small_sample_caution: true,
    small_sample_threshold: 200,
    time_cut: false,
    trials_requested: measured("trials_requested", 4),
    trials_completed: measured("trials_completed", 4),
    trials_failed: measured("trials_failed", 0),
    families: [
      { family: "hgb", allocated_trials: 2, completed_trials: 2, failed_trials: 0, skipped_budget: false, dropped: false, time_cut: false, best_value: measured("best_value", 0.6746032, "score", { note: optimistic }) },
      { family: "logistic", allocated_trials: 2, completed_trials: 2, failed_trials: 0, skipped_budget: false, dropped: false, time_cut: true, best_value: measured("best_value", 0.8491489, "score", { note: optimistic }) },
    ],
    best_family: "logistic",
    best_search_value: measured("best_search_value", 0.8491489, "score", { note: optimistic }),
    valid_value: measured("valid_value", 0.8491489, "score", { note: optimistic }),
    dummy_value: measured("dummy_value", 0.5238095, "score"),
    linear_value: measured("linear_value", 0.6101234, "score"),
    interval: { method: "paired_bootstrap", bootstrap_count: 1000, low: measured("interval_low", 0.4012345, "score"), high: measured("interval_high", 0.8123456, "score") },
    comparisons: [
      { baseline: "dummy", verdict: "inconclusive", difference: measured("difference", 0.0885361, "score"), interval_low: measured("interval_low", -0.1012345, "score"), interval_high: measured("interval_high", 0.2812345, "score") },
      { baseline: "linear", verdict: "no_detectable_difference", difference: measured("difference", 0.0022222, "score"), interval_low: measured("interval_low", -0.0123456, "score"), interval_high: measured("interval_high", 0.0212345, "score") },
    ],
    warnings: [
      { code: "small_data", step: "intake", count: null },
      { code: "booster_unavailable", step: "tune", count: 2 },
    ],
    importance_model: "search_stage_train_only",
    importances: [
      { position: 0, column_name: "amount", importance: measured("importance", 0.2310626, "score") },
      { position: 1, column_name: "text-sha256:0123456789abcdef", importance: measured("importance", 0.0207543, "score") },
    ],
    classes: [
      { index: 0, class_name: "legit", support: 10, predicted: 12, true_positive: 10 },
      { index: 1, class_name: "text-sha256:fedcba9876543210", support: 11, predicted: 9, true_positive: 9 },
    ],
    model_family: "logistic",
    model_digest: DIGEST_B,
    run_path: `.factory/quick/${run}`,
    report_path: `.factory/reports/quick/${run}`,
    report_present: true,
    experiment: `quick/${run}`,
    // the MLflow store of the fixtures holds the experiment of the first quick run only (`quickExperiment`)
    tracking_state: run === QUICK_RUN_A ? ("found" as const) : ("not_found" as const),
    tracking_experiment_id: run === QUICK_RUN_A ? "2" : null,
    events: [
      { seq: 2, at: NOW, kind: "started", attempt: 1, step: null, result_digest: null, reason: null, counts: [], catch_up: false, primary_metric: null, test_value: null, verdict_vs_dummy: null, verdict_vs_linear: null },
      { seq: 3, at: NOW, kind: "step_done", attempt: 1, step: "intake", result_digest: DIGEST_A, reason: null, counts: [{ name: "n_rows", amount: 140 }], catch_up: false, primary_metric: null, test_value: null, verdict_vs_dummy: null, verdict_vs_linear: null },
      { seq: 4, at: NOW, kind: "finished", attempt: 1, step: null, result_digest: null, reason: null, counts: [], catch_up: true, primary_metric: "average_precision", test_value: measured("test_value", 0.6123456, "score"), verdict_vs_dummy: "inconclusive", verdict_vs_linear: "no_detectable_difference" },
    ],
    events_more: false,
    commands: [
      { kind: "run", command: "uv run factory quick run --data <path-to-csv-or-parquet> --target <column>" },
      { kind: "report", command: `uv run factory quick report ${run}` },
    ],
    ...over,
  };
}

/** The detail of a run still running: no summary, so every value is not measured (with its reason) and nothing is 0. */
export function runningQuickDetail(run = QUICK_RUN_B): QuickRunDetail {
  const item = runningQuickRun(run);
  const none = (metric: string, unit = "score") => notMeasured(metric, "not_measured", unit);
  return quickDetail(run, {
    item,
    steps: QUICK_STEPS.map((step, i) => ({ step, step_state: i < 3 ? ("done" as const) : ("pending" as const), attempt: i < 3 ? 1 : 0, reason: null })),
    split_strategy: null,
    train_count: none("train_count", "count"),
    valid_count: none("valid_count", "count"),
    test_count: none("test_count", "count"),
    feature_count: none("feature_count", "count"),
    test_split_used_once: false,
    small_sample_caution: null,
    small_sample_threshold: null,
    time_cut: null,
    trials_requested: none("trials_requested", "count"),
    trials_completed: none("trials_completed", "count"),
    trials_failed: none("trials_failed", "count"),
    families: [],
    best_family: null,
    best_search_value: none("best_search_value"),
    valid_value: none("valid_value"),
    dummy_value: none("dummy_value"),
    linear_value: none("linear_value"),
    interval: null,
    comparisons: [],
    warnings: [],
    importance_model: null,
    importances: [],
    classes: [],
    model_family: null,
    model_digest: null,
    report_path: null,
    report_present: false,
    events: [],
    commands: [
      { kind: "run", command: "uv run factory quick run --data <path-to-csv-or-parquet> --target <column>" },
      { kind: "resume", command: `uv run factory quick run --resume ${run}` },
    ],
  });
}

/** The detail of a run whose manifest cannot be read: only its id, the reason and the commands; every measure is refused. */
export function unreadableQuickDetail(run = QUICK_RUN_C): QuickRunDetail {
  const bad = (metric: string, unit = "score") => refused(metric, "unreadable", unit);
  const item = unreadableQuickRun(run);
  return quickDetail(run, {
    item,
    profile: null,
    attempt: null,
    steps: QUICK_STEPS.map((step) => ({ step, step_state: "unknown" as const, attempt: null, reason: null })),
    split_strategy: null,
    train_count: bad("train_count", "count"),
    valid_count: bad("valid_count", "count"),
    test_count: bad("test_count", "count"),
    feature_count: bad("feature_count", "count"),
    test_split_used_once: null,
    small_sample_caution: null,
    small_sample_threshold: null,
    time_cut: null,
    trials_requested: bad("trials_requested", "count"),
    trials_completed: bad("trials_completed", "count"),
    trials_failed: bad("trials_failed", "count"),
    families: [],
    best_family: null,
    best_search_value: bad("best_search_value"),
    valid_value: bad("valid_value"),
    dummy_value: bad("dummy_value"),
    linear_value: bad("linear_value"),
    interval: null,
    comparisons: [],
    warnings: [],
    importance_model: null,
    importances: [],
    classes: [],
    model_family: null,
    model_digest: null,
    run_path: null,
    report_path: null,
    report_present: false,
    events: [],
    commands: [{ kind: "run", command: "uv run factory quick run --data <path-to-csv-or-parquet> --target <column>" }],
  });
}

// ----------------------------------------------------------------------------- the Tracking screens (Y32)

export const TRACKING_RUN_A = "3f2b1c0d9e8a47b6a5c4d3e2f1a0b9c8";
export const TRACKING_RUN_B = "0a1b2c3d4e5f60718293a4b5c6d7e8f9";
export const TRACKING_RUN_Q = "9c8b7a6f5e4d3c2b1a0f9e8d7c6b5a40";
export const TRACKING_TRIAL_A = "anomaly-iforest-0123456789abcdef0123";

/** An experiment of the MLflow store: of the anomaly case, with two active runs and one deleted. */
export function trackingExperiment(over: Partial<TrackingExperimentItem> = {}): TrackingExperimentItem {
  return {
    experiment_id: "1",
    integrity: "ok",
    experiment_name: "anomaly_demo",
    kind: "case",
    case: "anomaly_demo",
    quick_run: null,
    lifecycle: "active",
    run_count: measured("run_count", 2),
    deleted_run_count: measured("deleted_run_count", 1),
    created_at: NOW,
    updated_at: NOW,
    source_ids: ["src-000000000001"],
    ...over,
  };
}

/** The experiment of a quick run (it links to the Quick detail). */
export function quickExperiment(over: Partial<TrackingExperimentItem> = {}): TrackingExperimentItem {
  return trackingExperiment({
    experiment_id: "2",
    experiment_name: `quick/${QUICK_RUN_A}`,
    kind: "quick",
    case: null,
    quick_run: QUICK_RUN_A,
    run_count: measured("run_count", 1),
    deleted_run_count: measured("deleted_run_count", 0),
    ...over,
  });
}

/** A stored experiment row that cannot be read: refused, its name and counts not shown. */
export function unreadableExperiment(over: Partial<TrackingExperimentItem> = {}): TrackingExperimentItem {
  return trackingExperiment({
    experiment_id: "text-sha256:0123456789abcdef",
    integrity: "unreadable",
    experiment_name: null,
    kind: "unreadable",
    case: null,
    lifecycle: null,
    run_count: refused("run_count", "unreadable", "count"),
    deleted_run_count: refused("deleted_run_count", "unreadable", "count"),
    created_at: null,
    updated_at: null,
    ...over,
  });
}

export function trackingExperiments(
  items: TrackingExperimentItem[] | null = [quickExperiment(), trackingExperiment()],
  over: Partial<TrackingExperiments> = {},
): TrackingExperiments {
  return {
    ...header,
    scope: GLOBAL_SCOPE,
    ...(items === null ? { total: notMeasured("total", "unavailable"), offset: 0, limit: 50, max_limit: 100 as const } : paged(items.length)),
    refused: items === null ? notMeasured("refused", "unavailable") : measured("refused", items.filter((i) => i.integrity !== "ok").length),
    store: items === null ? "unreadable" : "present",
    problem: items === null ? "locked" : null,
    items,
    ...over,
  };
}

export function trackingExperimentDetail(item: TrackingExperimentItem = trackingExperiment()): TrackingExperimentDetail {
  return { ...detailHeader, item };
}

/** The MLflow server's record (Y41): alive on the loopback, by default; `over` says another state. */
export const MLFLOW_BASE = "http://127.0.0.1:5001";
export function trackingServer(over: Partial<TrackingServer> = {}): TrackingServer {
  return {
    ...header,
    scope: GLOBAL_SCOPE,
    server: "running",
    base_url: MLFLOW_BASE,
    note: "the recorded MLflow server process is alive; the server was not called",
    ...over,
  };
}

/** The Temporal server's record (Y42): alive on the loopback UI port, by default; `over` says another state. */
export const TEMPORAL_BASE = "http://127.0.0.1:17234";
export function temporalServer(over: Partial<TemporalServer> = {}): TemporalServer {
  return {
    ...header,
    scope: GLOBAL_SCOPE,
    server: "running",
    base_url: TEMPORAL_BASE,
    note: "the recorded Temporal server process is alive; the server was not called",
    ...over,
  };
}

export function trackingRun(over: Partial<TrackingRunItem> = {}): TrackingRunItem {
  return {
    run_id: TRACKING_RUN_A,
    integrity: "ok",
    experiment_id: "1",
    experiment_name: "anomaly_demo",
    quick_run: null,
    run_name: TRACKING_TRIAL_A,
    run_state: "finished",
    lifecycle: "active",
    started_at: NOW,
    ended_at: NOW,
    source_ids: ["src-000000000001"],
    ...over,
  };
}

export function trackingRuns(
  items: TrackingRunItem[] | null = [
    trackingRun(),
    trackingRun({ run_id: TRACKING_RUN_B, run_name: "text-sha256:fedcba9876543210", run_state: "running", started_at: null, ended_at: null }),
  ],
  over: Partial<TrackingRuns> = {},
): TrackingRuns {
  return {
    ...header,
    scope: GLOBAL_SCOPE,
    ...(items === null ? { total: notMeasured("total", "unavailable"), offset: 0, limit: 50, max_limit: 100 as const } : paged(items.length)),
    refused: items === null ? notMeasured("refused", "unavailable") : measured("refused", items.filter((i) => i.integrity !== "ok").length),
    store: items === null ? "unreadable" : "present",
    problem: items === null ? "corrupt_db" : null,
    experiment: "1",
    items,
    ...over,
  };
}

export function trackingVersion(over: Partial<TrackingVersionItem> = {}): TrackingVersionItem {
  return {
    model_name: "anomaly-iforest",
    version: 2,
    integrity: "ok",
    stage: "none",
    version_state: "ready",
    run_id: TRACKING_RUN_A,
    aliases: ["live"],
    aliases_more: false,
    tags: [
      { tag_name: "factory.candidate_key", setting: TRACKING_TRIAL_A, value_kind: "word" },
      { tag_name: "model_dir", setting: "iforest", value_kind: "word" },
    ],
    hidden_tag_count: 1,
    created_at: NOW,
    updated_at: NOW,
    ...over,
  };
}

export function trackingModel(over: Partial<TrackingModelItem> = {}): TrackingModelItem {
  return {
    model_name: "anomaly-iforest",
    integrity: "ok",
    case: "anomaly_demo",
    version_count: measured("version_count", 2),
    versions: [trackingVersion(), trackingVersion({ version: 1, aliases: [], hidden_tag_count: 0, run_id: null })],
    versions_more: false,
    created_at: NOW,
    updated_at: NOW,
    source_ids: ["src-000000000001"],
    ...over,
  };
}

export function trackingModels(items: TrackingModelItem[] | null = [trackingModel()], over: Partial<TrackingModels> = {}): TrackingModels {
  return {
    ...header,
    scope: GLOBAL_SCOPE,
    ...(items === null ? { total: notMeasured("total", "unavailable"), offset: 0, limit: 50, max_limit: 100 as const } : paged(items.length)),
    refused: items === null ? notMeasured("refused", "unavailable") : measured("refused", items.filter((i) => i.integrity !== "ok").length),
    store: items === null ? "refused" : "present",
    problem: items === null ? "symlink_in_path" : null,
    items,
    ...over,
  };
}

const OPTIMISTIC_NOTE = "dev or valid value of the tracking store: optimistic after selection";

/** A metric with one point (a value, never a trend). */
export function trackingMetric(over: Partial<TrackingMetricItem> = {}): TrackingMetricItem {
  return {
    metric_name: "dev.average_precision",
    optimistic: true,
    recorded: "finite",
    latest: measured("metric_value", 0.8123456, "dev_metric", { note: OPTIMISTIC_NOTE }),
    point_count: measured("point_count", 1),
    points: [],
    points_state: "too_few",
    points_more: false,
    ...over,
  };
}

/** A metric with three recorded points, one of them not a number. */
export function trackingSeries(over: Partial<TrackingMetricItem> = {}): TrackingMetricItem {
  return trackingMetric({
    metric_name: "fit.last_batch_loss",
    optimistic: false,
    latest: measured("metric_value", 0.2512345, "value"),
    point_count: measured("point_count", 3),
    points: [
      { step: 0, at: NOW, recorded: "finite", reading: measured("metric_value", 0.7512345, "value") },
      { step: 1, at: null, recorded: "nan", reading: notMeasured("metric_value", "unknown", "value") },
      { step: 2, at: NOW, recorded: "finite", reading: measured("metric_value", 0.2512345, "value") },
    ],
    points_state: "listed",
    ...over,
  });
}

export function trackingRunDetail(over: Partial<TrackingRunDetail> = {}): TrackingRunDetail {
  return {
    ...detailHeader,
    item: trackingRun(),
    experiment: trackingExperiment(),
    params: [
      { param_name: "hp.learning_rate", setting: 0.00001, value_kind: "number" },
      { param_name: "family", setting: "isolation_forest", value_kind: "word" },
      { param_name: "code_digest", setting: DIGEST_A, value_kind: "digest" },
      { param_name: "training_cutoff", setting: "text-sha256:0123456789abcdef", value_kind: "withheld" },
      { param_name: "seed", setting: null, value_kind: "unreadable" },
    ],
    params_more: false,
    hidden_params: measured("hidden_params", 2),
    tags: [
      { tag_name: "factory.case_id", setting: "anomaly_demo", value_kind: "word" },
      { tag_name: "factory.trial_key", setting: TRACKING_TRIAL_A, value_kind: "word" },
    ],
    tags_more: false,
    hidden_tags: measured("hidden_tags", 1),
    metrics: [
      trackingMetric(),
      trackingSeries(),
      trackingMetric({ metric_name: "dev.recall_at_alert_rate", recorded: "positive_infinity", latest: notMeasured("metric_value", "unknown", "dev_metric") }),
    ],
    metrics_more: false,
    hidden_metrics: measured("hidden_metrics", 0),
    versions: [trackingVersion()],
    versions_more: false,
    ...over,
  };
}

/** The final run of a quick run: it links back to the Quick detail and says dev only. */
export function quickTrackingRunDetail(): TrackingRunDetail {
  return trackingRunDetail({
    item: trackingRun({ run_id: TRACKING_RUN_Q, experiment_id: "2", experiment_name: `quick/${QUICK_RUN_A}`, quick_run: QUICK_RUN_A, run_name: `quick-${QUICK_RUN_A}-final` }),
    experiment: quickExperiment(),
    params: [{ param_name: "model", setting: "final", value_kind: "word" }],
    tags: [{ tag_name: "quick", setting: "1", value_kind: "number" }],
    metrics: [trackingMetric({ metric_name: "test_average_precision", optimistic: false, latest: measured("metric_value", 0.6123456, "score") })],
    versions: [],
  });
}

/**
 * A world in which every id a screen links to has a detail answer: the list screens show the real shapes of ids, the
 * names of models of the case they belong to, and the detail routes answer for exactly those ids and no other (any
 * other id is not scripted, so a link to it fails the test). The crawl of `links/crawl.test.tsx` follows every link of every screen in it.
 */
export function linkWorld(): Routes {
  const ok = (body: unknown): Handler => () => json(200, body);
  const flow = workflow({ workflow_id: WORKFLOW_ID, case: "fraud_demo" });
  const flowB = workflow({ workflow_id: WORKFLOW_ID_B, case: "anomaly_demo" });
  const world: Routes = {
    "GET /api/cases": ok(caseWorld()),
    "GET /api/candidates": ok(candidates([candidateItem({ model_id: "iforest" }), candidateItem({ candidate: DIGEST_C, model_id: "robust-distance" })])),
    [`GET /api/candidates/${DIGEST_A}`]: ok(candidate(candidateItem({ model_id: "iforest" }), { releases: [releaseRow()], permits: [permitRow()] })),
    [`GET /api/candidates/${DIGEST_C}`]: ok(candidate(candidateItem({ candidate: DIGEST_C, model_id: "robust-distance" }))),
    "GET /api/releases": ok(releases({ items: [releaseRow()], routes: [routeRow(), routeRow("retained", REL_B)], ...{ total: measured("total", 1) } })),
    "GET /api/releases/operations": ok(rowsPage([operationRow()])),
    "GET /api/releases/permits": ok(rowsPage([permitRow(), permitRow(PERMIT_B)])),
    "GET /api/ledger/jobs": ok(jobs([row("row-0000000000f1", { dimensions: { job_id: JOB_A, case: "anomaly_demo", state: "running" }, values: [measured("age", 12, "s")] })])),
    "GET /api/pipelines": ok(pipelines([flow, flowB])),
    "GET /api/tuning": ok(searches([search()])),
    "GET /api/development": ok(loops([loopItem(), loopItem({ loop_id: "devloop-K01-1", kind: "development", case: null, searched: false })])),
    "GET /api/async-jobs": ok(asyncJobs([asyncJob({ job_id: ASYNC_JOB_A, release_id: REL_A, candidate: DIGEST_A, case: "anomaly_demo" })])),
    "GET /api/batch-jobs": ok(batchJobs([batchJob({ job_id: BATCH_JOB_A, release_id: REL_A, candidate: DIGEST_A, case: "anomaly_demo" })])),
    "GET /api/quick": ok(quickRuns([quickRun(), runningQuickRun()])),
    "GET /api/overview": ok(overview({ running: [row("row-000000000003", { section: "processes", dimensions: { job_id: JOB_A, case: "anomaly_demo" }, values: [measured("pid", 4242, "pid")] })] })),
    "GET /api/inference": ok(dashboardRows([row("row-0000000000e1", { section: "latency", family: "operational", dimensions: { case: "anomaly_demo", candidate: DIGEST_A, release_id: REL_A }, values: [measured("inference_latency_p95", 12.5, "ms")] })])),
    "GET /api/drift": ok(dashboardRows([row("row-0000000000e2", { section: "drift", family: "quality", dimensions: { case: "anomaly_demo", candidate: DIGEST_A }, values: [measured("verdict", "no_drift", "status")] })])),
    "GET /api/feedback": ok(dashboardRows([row("row-0000000000e3", { section: "labels", family: "quality", dimensions: { case: "anomaly_demo" }, values: [notMeasured("coverage_due", "not_arrived", "ratio")] })])),
    "GET /api/review-queue": ok(dashboardRows([row("row-0000000000e4", { section: "review", family: "human", dimensions: { case: "anomaly_demo", candidate: DIGEST_A }, values: [measured("waiting", 4)] })])),
    // the detail routes: exactly the ids the screens above show
    ...Object.fromEntries(CASE_NAMES.map((name) => [`GET /api/cases/${name}`, ok(caseDetail(name))])),
    [`GET /api/releases/${REL_A}`]: ok(releaseDetail(REL_A)),
    [`GET /api/releases/${REL_B}`]: ok(releaseDetail(REL_B, { slot: "retained" })),
    [`GET /api/permits/${PERMIT_A}`]: ok(permitDetail(PERMIT_A)),
    [`GET /api/permits/${PERMIT_B}`]: ok(permitDetail(PERMIT_B)),
    [`GET /api/pipelines/${WORKFLOW_ID}`]: ok(workflowDetail(flow)),
    [`GET /api/pipelines/${WORKFLOW_ID_B}`]: ok(workflowDetail(flowB, { experiment_loops: [], stage_jobs: [] })),
    [`GET /api/experiments/${REQUEST_A}`]: ok(experimentDetail(REQUEST_A)),
    [`GET /api/development/${LOOP_A}`]: ok(loopDetail()),
    [`GET /api/development/${LOOP_B}`]: ok(damagedLoopDetail()),
    [`GET /api/jobs/${JOB_A}`]: ok(jobDetail("ledger")),
    [`GET /api/jobs/${ASYNC_JOB_A}`]: ok(jobDetail("async")),
    [`GET /api/jobs/${BATCH_JOB_A}`]: ok(jobDetail("batch")),
    [`GET /api/quick/${QUICK_RUN_A}`]: ok(quickDetail(QUICK_RUN_A)),
    [`GET /api/quick/${QUICK_RUN_B}`]: ok(runningQuickDetail(QUICK_RUN_B)),
    "GET /api/tracking": ok(trackingExperiments()),
    "GET /api/tracking/runs": ok(trackingRuns()),
    "GET /api/tracking/models": ok(trackingModels()),
    "GET /api/tracking/experiments/1": ok(trackingExperimentDetail()),
    "GET /api/tracking/experiments/2": ok(trackingExperimentDetail(quickExperiment())),
    [`GET /api/tracking/runs/${TRACKING_RUN_A}`]: ok(trackingRunDetail()),
    [`GET /api/tracking/runs/${TRACKING_RUN_B}`]: ok(trackingRunDetail({ item: trackingRun({ run_id: TRACKING_RUN_B }), versions: [] })),
    "GET /api/evaluations": ok(evaluationReports()),
    "GET /api/evaluations/intakes": ok(evaluationIntakes()),
    [`GET /api/evaluations/${REPORT_A}`]: ok(evaluationDetail()),
    [`GET /api/evaluations/${REPORT_B}`]: ok(evaluationDetail({ item: evaluationItem({ report: REPORT_B, candidate: DIGEST_C, case: "anomaly_demo", model_id: "robust-distance" }) })),
    [`GET /api/evaluations/${REPORT_REFUSED}`]: ok(evaluationDetail({ item: refusedReport(), contract: null, evaluator: null, data_manifest_digest: null, metrics: null, slices: null, intakes: [], permits: [] })),
    [`GET /api/devmetrics/${DIGEST_A}`]: ok(devMetrics()),
    [`GET /api/devmetrics/${DIGEST_B}`]: ok(devMetrics({ candidate: DIGEST_B, dev_state: "none_recorded", items: [] })),
    [`GET /api/devmetrics/${DIGEST_C}`]: ok(devMetrics({ candidate: DIGEST_C })),
    "GET /api/data/manifests": ok(dataManifests()),
    "GET /api/data/cards": ok(dataCards()),
    "GET /api/data/runs": ok(caseRuns()),
    "GET /api/activity": ok(activity()),
    "GET /api/activity/recent": ok(activityRecent()),
    "GET /api/inference/by-candidate": ok(inferenceGroups("candidate")),
    "GET /api/inference/by-release": ok(inferenceGroups("release", [inferenceGroup({ release_id: REL_A, release_page: "recorded" })])),
    "GET /api/inference/by-backend": ok(inferenceGroups("backend")),
    "GET /api/inference/job-summary": ok(jobSummary()),
    "GET /api/inference/explanations": ok(explanationState()),
  };
  return world;
}

/** The six cases with models that belong to them (so the model links of the Cases screen are links). */
function caseWorld(): Cases {
  const base = cases();
  return {
    ...base,
    items: base.items.map((item) =>
      item.case === "anomaly_demo"
        ? {
            ...item,
            baseline_model: measured("baseline_model", "robust-distance", "model_id"),
            comparison_models: [measured("comparison_model", "iforest", "model_id")],
          }
        : item,
    ),
  };
}

/**
 * `linkWorld()` as the backend answers it for the Project and Model of each request: a list says it was filtered to what
 * was asked (the overview and the budget say `global` and echo it, and `none` when nothing was asked), and a detail answer
 * carries no scope, as a `by_id` answer does not.
 */
export function linkWorldScoped(): Routes {
  const world = { ...readRoutes(), ...linkWorld() };
  const out: Routes = {};
  for (const [key, handler] of Object.entries(world)) {
    const path = key.replace(/^GET /, "");
    const scoped = /^\/api\/(?:cases|candidates|releases|releases\/operations|releases\/permits|releases\/experiments|inference|inference\/(?:by-candidate|by-release|by-backend|job-summary|explanations)|drift|feedback|review-queue|ledger\/jobs|pipelines|tuning|development|async-jobs|batch-jobs)$/.test(path);
    const whole = /^\/api\/(?:overview|ledger\/budget|quick|tracking|tracking\/runs|tracking\/models|data\/manifests|data\/cards|data\/runs|activity|activity\/recent)$/.test(path);
    const evaluations = /^\/api\/evaluations(?:\/intakes)?$/.test(path);
    out[key] =
      scoped || whole || evaluations
        ? async (call) => {
            const params = new URLSearchParams(call.url.split("?")[1] ?? "");
            const project = (params.get("project") ?? null) as CaseName | null;
            const model = (params.get("model") ?? null) as ModelId | null;
            const applied = whole ? "global" : project === null ? "none" : "filtered";
            return json(200, withScope((await (await handler(call)).json()) as object, { applied, project, model }));
          }
        : handler;
  }
  return out;
}

// ----------------------------------------------------------------------------- the Evaluations screens (Y33)

export const REPORT_A = `sha256:${"5e".repeat(32)}`;
export const REPORT_B = `sha256:${"6f".repeat(32)}`;
export const REPORT_REFUSED = `sha256:${"7a".repeat(32)}`;
const ACCEPTANCE_NOTE = "acceptance evaluation value: computed by the evaluator on the acceptance split";

export function evaluationMetric(over: Partial<EvaluationMetricItem> = {}): EvaluationMetricItem {
  return {
    metric_name: "average_precision",
    metric_role: "candidate",
    primary: true,
    estimate: measured("estimate", 0.41236789, "value", { note: ACCEPTANCE_NOTE }),
    lower_bound: measured("lower_bound", 0.2512345, "value", { note: ACCEPTANCE_NOTE }),
    upper_bound: measured("upper_bound", 0.5798765, "value", { note: ACCEPTANCE_NOTE }),
    sample_count: 1500,
    ...over,
  };
}

export function evaluationItem(over: Partial<EvaluationReportItem> = {}): EvaluationReportItem {
  return {
    report: REPORT_A,
    integrity: "verified",
    problem: null,
    candidate: DIGEST_A,
    candidate_state: "verified",
    case: "anomaly_demo",
    model_id: "iforest",
    baseline: DIGEST_C,
    verdict: "inconclusive",
    reason_codes: ["threshold_pending", "slice_too_small", "recomputed"],
    isolation: "native_logical",
    contract_state: "found",
    primary_metric: "average_precision",
    primary_value: evaluationMetric(),
    created_at: NOW,
    ledger_match: "matches",
    provenance: "ledger_backed",
    source_ids: ["src-000000000001"],
    ...over,
  };
}

/** A report the console refuses: nothing of its content, only why. */
export function refusedReport(over: Partial<EvaluationReportItem> = {}): EvaluationReportItem {
  return {
    report: REPORT_REFUSED,
    integrity: "refused",
    problem: "digest_mismatch",
    candidate: null,
    candidate_state: null,
    case: null,
    model_id: null,
    baseline: null,
    verdict: null,
    reason_codes: null,
    isolation: null,
    contract_state: null,
    primary_metric: null,
    primary_value: null,
    created_at: null,
    ledger_match: null,
    provenance: null,
    source_ids: ["src-000000000001"],
    ...over,
  };
}

export function evaluationReports(items: EvaluationReportItem[] | null = [evaluationItem(), refusedReport()], over: Partial<EvaluationReports> = {}): EvaluationReports {
  return {
    ...scoped,
    ...(items === null ? { total: notMeasured("total", "unavailable"), offset: 0, limit: 50, max_limit: 100 as const } : paged(items.length)),
    scanned: items === null ? notMeasured("scanned", "unavailable") : measured("scanned", items.length),
    refused: items === null ? notMeasured("refused", "unavailable") : measured("refused", items.filter((i) => i.integrity === "refused").length),
    truncated: false,
    truncation_note: null,
    not_listed: items === null ? null : 0,
    beyond_window: false,
    store: items === null ? "refused" : "present",
    problem: items === null ? "symlink_in_path" : null,
    items,
    ...over,
  };
}

export function evaluationIntake(over: Partial<EvaluationIntakeItem> = {}): EvaluationIntakeItem {
  return {
    intake_id: "eval-0123456789abcdef",
    candidate: DIGEST_A,
    case: "anomaly_demo",
    intake_state: "completed",
    verdict: "inconclusive",
    refusal: null,
    report: REPORT_A,
    baseline: DIGEST_C,
    evaluator: DIGEST_B,
    evaluation_contract: DIGEST_B,
    holdout_seq: 2,
    request_seq: 1,
    attempts: 1,
    admitted_at: NOW,
    updated_at: NOW,
    refused_fields: [],
    source_ids: ["src-000000000001"],
    ...over,
  };
}

/** A refused admission (no report) and a row with a value that cannot be shown. */
export function refusedIntake(): EvaluationIntakeItem {
  return evaluationIntake({ intake_id: "eval-fedcba9876543210", intake_state: "refused", verdict: null, refusal: "predictor_error", report: null, admitted_at: null, refused_fields: ["updated_at"], updated_at: null });
}

export function evaluationIntakes(items: EvaluationIntakeItem[] | null = [evaluationIntake(), refusedIntake()], over: Partial<EvaluationIntakes> = {}): EvaluationIntakes {
  return {
    ...scoped,
    ...(items === null ? { total: notMeasured("total", "unavailable"), offset: 0, limit: 50, max_limit: 100 as const } : paged(items.length)),
    refused: items === null ? notMeasured("refused", "unavailable") : measured("refused", items.filter((i) => i.refused_fields.length > 0).length),
    store: items === null ? "unreadable" : "present",
    problem: items === null ? "unreadable" : null,
    items,
    ...over,
  };
}

export function evaluationDetail(over: Partial<EvaluationReportDetail> = {}): EvaluationReportDetail {
  const item = over.item ?? evaluationItem();
  return {
    ...header,
    contract: { contract_digest: DIGEST_B, contract_state: "found", contract_version: 2, ci_method: "paired_bootstrap", primary_metric: "average_precision" },
    evaluator: DIGEST_B,
    data_manifest_digest: DIGEST_C,
    metrics: [
      evaluationMetric(),
      evaluationMetric({ metric_role: "baseline" }),
      evaluationMetric({ metric_role: "delta", lower_bound: notMeasured("lower_bound", "not_recorded", "value"), sample_count: null }),
      evaluationMetric({ metric_name: "recall_at_alert_rate", primary: false, estimate: notMeasured("estimate", "not_recorded", "value") }),
    ],
    metrics_more: false,
    slices: [{ slice_name: "type_h", verdict: "inconclusive" }],
    slices_more: false,
    intakes: [evaluationIntake()],
    intakes_more: false,
    permits: [{ permit_id: "permit-0123456789abcdef", case: "anomaly_demo", candidate: DIGEST_A, issued_at: NOW, refused_fields: [] }],
    permits_more: false,
    ...over,
    item,
  };
}

export function devMetrics(over: Partial<CandidateDevMetrics> = {}): CandidateDevMetrics {
  return {
    ...header,
    candidate: DIGEST_A,
    dev_state: "recorded",
    problem: null,
    run_id: TRACKING_RUN_A,
    run_deleted: false,
    items: [
      { metric_name: "dev.average_precision", optimistic: true, recorded: "finite", reading: measured("metric_value", 0.14419066879, "dev_metric", { note: OPTIMISTIC_NOTE }) },
      { metric_name: "dev.recall_at_alert_rate", optimistic: true, recorded: "nan", reading: notMeasured("metric_value", "unknown", "dev_metric") },
    ],
    items_more: false,
    hidden_metrics: measured("hidden_metrics", 0),
    ...over,
  };
}

/**
 * The answer as the backend gives it in each state: the run is named whenever a verified candidate names a usable one
 * (also when the store or the run could not be read), and the values are there only when the run was read.
 */
export function devMetricsIn(dev_state: CandidateDevMetrics["dev_state"]): CandidateDevMetrics {
  const noRun = dev_state === "candidate_not_verified" || dev_state === "no_run_recorded" || dev_state === "run_id_unusable";
  const read = dev_state === "recorded" || dev_state === "none_recorded";
  return devMetrics({
    dev_state,
    run_id: noRun ? null : TRACKING_RUN_A,
    run_deleted: read ? false : null,
    problem: dev_state === "store_refused" ? "symlink_in_path" : dev_state === "store_unreadable" ? "locked" : null,
    items: dev_state === "recorded" ? devMetrics().items : dev_state === "none_recorded" ? [] : null,
    hidden_metrics: read ? measured("hidden_metrics", 0) : notMeasured("hidden_metrics", "unavailable"),
  });
}

/** A message the screen is expected to show: its key, and the values of its `{name}` placeholders when it has any. */
export type ExpectedMessage = MessageKey | readonly [MessageKey, Readonly<Record<string, string | number>>];

const squash = (text: string): string => text.replace(/\s+/g, " ").trim();

/**
 * The messages of `expected` that the screen does NOT show in `locale` (empty: it shows them all). A message counts as
 * shown when its text, in that language, is part of the screen's text (also an aria-label, a title or an alt) or of the
 * text of a cell: the catalog text itself is compared, so a view that shows the other language's text, or a key that
 * is not the one the view uses, is a miss.
 */
export function missingMessages(root: Element, locale: Locale, expected: readonly ExpectedMessage[]): string[] {
  const haystack = [squash(root.textContent), ...consoleTexts(root)];
  return expected
    .filter((item) => {
      const [key, params] = typeof item === "string" ? [item, undefined] : item;
      const text = squash(translate(locale, key, params));
      return !haystack.some((h) => h.includes(text));
    })
    .map((item) => (typeof item === "string" ? item : item[0]));
}

/**
 * The English messages of the catalog of one view (`views.<name>.`) that a screen still shows although the screen is in
 * Japanese: the text of the English catalog found in what the screen shows as console text (a sentence of three words
 * or more anywhere in it; a two-word text only as a whole text). What the view itself owns must never be here, whatever a
 * shared component or a chart still says. A message that is the same in both languages (a name) is not a leak.
 */
export function englishLeftOfView(root: Element, prefix: string): string[] {
  // the explanation chips are the glossary's (their texts are not the view's); a single word is also a value the API
  // may send (`unknown`, `none`): the shown-in-Japanese check covers a one-word label
  const own = root.cloneNode(true) as Element;
  for (const chip of own.querySelectorAll("[data-info-chip-wrap]")) chip.remove();
  const texts = consoleTexts(own);
  const out: string[] = [];
  for (const key of Object.keys(en).filter((k) => k.startsWith(prefix))) {
    const english = (en as Readonly<Record<string, string>>)[key] ?? "";
    const words = english.split(/\s+/).length;
    // one word: a value the API may send too; two words the same in both languages: a name (`Model Card`); but a
    // sentence that is the same in both languages is an English sentence left in the Japanese catalog
    if (words < 2 || (words < 3 && english === (ja as Readonly<Record<string, string>>)[key])) continue;
    const pattern = squash(english)
      .replace(/[.*+?^$()|[\]\\]/g, "\\$&")
      .replace(/\{[A-Za-z_]+\}/g, ".+");
    const sentence = words >= 3;
    const found = new RegExp(sentence ? pattern : `^${pattern}$`);
    const hit = texts.find((t) => found.test(t));
    if (hit !== undefined) out.push(`${key}: ${hit}`);
  }
  return out;
}

/**
 * Render one screen in `locale` (the language the address has none of: the fallback of the provider) and return the view
 * itself (`<main>`: not the header with the language select, which names both languages by design) once every selector
 * of `ready` is on the page and the loading has settled. `routes` is the whole scripted API of the screen.
 */
export async function renderIn(locale: Locale, path: string, routes: Routes, ready: readonly string[]): Promise<HTMLElement> {
  cleanup();
  const { fetch } = scriptedFetch(routes);
  const { container } = renderApp(createApiClient(fetch), path, QUIET_POLLING, { locale });
  await waitFor(() => {
    for (const selector of ready) expect(container.querySelector(selector), selector).not.toBeNull();
  });
  await settle();
  const main = container.querySelector("main");
  if (main === null) throw new Error("the screen has no <main>");
  return main;
}

/**
 * What a screen shows that is a value or an identifier and not console text: the text of every `code`, of every
 * element that carries the exact value (`data-raw`) or is marked as an identifier (`data-i18n-skip`), and the ids of
 * the resources it links to. These must read the same in both languages.
 */
export function identifiersOf(root: Element): string[] {
  // the moment a screen was fetched is the wall clock (it differs between two renders), not a value of the ledger
  const clock = (text: string): boolean => {
    const m = /^(\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d) \(UTC\)$/.exec(text);
    return m !== null && Math.abs(Date.parse(`${m[1] ?? ""}T${m[2] ?? ""}Z`) - Date.now()) < 300_000;
  };
  const text = [...root.querySelectorAll("code, [data-raw], [data-i18n-skip]")]
    .map((el) => squash(el.textContent))
    .filter((t) => !clock(t));
  const ids = [...root.querySelectorAll("[data-resource-id]")].map((el) => el.getAttribute("data-resource-id") ?? "");
  return [...text, ...ids].sort();
}

/** One state of a screen to render in both languages: the scripted API, what to wait for, and the messages it must show. */
export interface ScreenState {
  readonly name: string;
  readonly routes: Routes;
  /** Selectors that are all on the page once the screen has loaded. */
  readonly ready: readonly string[];
  readonly expected: readonly ExpectedMessage[];
  /** The address when it is not the screen's own path. */
  readonly path?: string;
}

/**
 * The tests of Y26 for one view (the same for every view, so that the checks cannot differ): its source holds no
 * written text, each state renders in English with the existing text and no Japanese, and in Japanese with the
 * Japanese messages and none of the view's English, values and identifiers read the same in both, every message of the
 * view is rendered by some state (or named in `notRendered` with the reason), and the whole screen has no English
 * sentence (that last one needs the shared components and charts done: it is the check of the end of M10).
 */
export function describeScreenTexts(spec: {
  readonly view: string;
  readonly sources: readonly string[];
  /** `views.<name>.`: the keys of the view's catalog. */
  readonly prefix: string;
  readonly path: string;
  readonly states: readonly ScreenState[];
  /** Keys of the view that no fixture here can reach, each with the reason. */
  readonly notRendered?: Readonly<Record<string, string>>;
}): void {
  const at = (state: ScreenState) => state.path ?? spec.path;
  describe(`${spec.view} i18n (Y26)`, () => {
    it("has no text written into its source: every text is a message", () => {
      expect(describeFindings(scanFiles(spec.sources))).toBe("");
    });

    for (const state of spec.states) {
      it(`en: shows its messages in English and no Japanese: ${state.name}`, async () => {
        const main = await renderIn("en", at(state), state.routes, state.ready);
        expect(missingMessages(main, "en", state.expected)).toEqual([]);
        expect(japaneseTexts(main)).toEqual([]);
      });

      it(`ja: shows its messages in Japanese and none of its English: ${state.name}`, async () => {
        const main = await renderIn("ja", at(state), state.routes, state.ready);
        expect(missingMessages(main, "ja", state.expected)).toEqual([]);
        expect(englishLeftOfView(main, spec.prefix)).toEqual([]);
      });
    }

    it("values and identifiers read the same in both languages", async () => {
      for (const state of spec.states) {
        const english = identifiersOf(await renderIn("en", at(state), state.routes, state.ready));
        const japanese = identifiersOf(await renderIn("ja", at(state), state.routes, state.ready));
        expect(japanese, state.name).toEqual(english);
      }
    });

    it("every message of the view is rendered by a state here, or is named as not rendered with a reason", () => {
      const shown = new Set(
        spec.states.flatMap((state) => state.expected.map((item) => (typeof item === "string" ? item : item[0]))),
      );
      const named = Object.keys(spec.notRendered ?? {});
      const all = Object.keys(en).filter((key) => key.startsWith(spec.prefix));
      expect(all.filter((key) => !shown.has(key as MessageKey) && !named.includes(key))).toEqual([]);
      expect(named.filter((key) => shown.has(key as MessageKey) || !all.includes(key))).toEqual([]);
      for (const reason of Object.values(spec.notRendered ?? {})) expect(reason.split(/\s+/).length).toBeGreaterThanOrEqual(3);
    });

    // EXPECTED TO HOLD ONLY AFTER Y25 (components), Y29 (the other views) and Y30 (charts) are done: until then a shared
    // component or a chart on the screen can still say English. The orchestrator runs it at verify time, after all of them.
    it("ja: the whole screen holds no English sentence outside an identifier (needs Y25, Y29 and Y30 done)", async () => {
      for (const state of spec.states) {
        const main = await renderIn("ja", at(state), state.routes, state.ready);
        expect(englishSentences(main), state.name).toEqual([]);
      }
    });
  });
}
