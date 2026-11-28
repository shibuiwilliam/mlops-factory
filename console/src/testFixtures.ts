/**
 * Typed fixtures of the read API for the view tests: every builder returns a type generated from the
 * backend's OpenAPI document, so a fixture that the schema no longer allows fails the type check. They
 * are test support only (nothing in the application imports this file).
 */
import type {
  CaseDetail,
  ExperimentDetail,
  JobDetail,
  PermitDetail,
  ReleaseDetail,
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
  LoopItem,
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
  where: { case_id: "anomaly" },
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
  return row(id, { dimensions: { case: "anomaly", ...TIME_DIMENSION_VALUES }, ...over });
}

export function row(id: string, over: Partial<Row> = {}): Row {
  return {
    id,
    section: "jobs",
    family: "ledger",
    provenance: "live",
    dimensions: { case: "anomaly", state: "running" },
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
    requests: [row("row-000000000002", { section: "requests", family: "operational", dimensions: { case: "anomaly" }, values: [measured("requests", 3)] })],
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
    case: "anomaly",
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
  const names = ["anomaly", "fraud", "forecast", "recommendation", "vision", "nlp"] as const;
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
    items: [row("row-0000000000a1", { section: "releases", family: "release", dimensions: { case: "anomaly", release_id: "rel-1" }, values: [measured("release_version", 1, "version")] })],
    routes: [row("row-0000000000a2", { section: "routes", family: "release", dimensions: { case: "anomaly", slot: "blue" }, values: [measured("route_generation", 2, "generation")] })],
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

export const WORKFLOW_ID = "pipeline-fraud-0000000007-0000000007-000000007";
export const WORKFLOW_ID_B = "pipeline-anomaly-0000000011-0000000011-000000011";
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
    case: "fraud",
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
      { path: "train.hgb.max_iter", setting: 100 + n },
      { path: "train.hgb.loss", setting: "poisson" },
    ],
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
    case: "forecast",
    status: "kept",
    stop_reason: "trial_cap",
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
          { path: "train.hgb.max_iter", kind: "int", low: 50, high: 400, choices: [], log: false },
          { path: "train.hgb.loss", kind: "choice", low: null, high: null, choices: ["squared_error", "poisson"], log: false },
        ],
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
    case: "forecast",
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
    case: "fraud",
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
    case: "fraud",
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
    "GET /api/inference": ok(dashboardRows([row("row-0000000000e1", { section: "latency", family: "operational", dimensions: { case: "anomaly" }, values: [measured("latency_p95", 12.5, "ms")] })])),
    "GET /api/drift": ok(dashboardRows([row("row-0000000000e2", { section: "drift", family: "quality", dimensions: { case: "anomaly" }, values: [measured("verdict", "no_drift", "status")] })])),
    "GET /api/feedback": ok(dashboardRows([row("row-0000000000e3", { section: "labels", family: "quality", dimensions: { case: "anomaly" }, values: [notMeasured("label_coverage", "not_arrived", "ratio")] })])),
    "GET /api/review-queue": ok(dashboardRows([row("row-0000000000e4", { section: "review", family: "human", dimensions: { case: "anomaly" }, values: [measured("queued", 4)] })])),
    "GET /api/ledger/jobs": ok(jobs([row("row-0000000000f1", { dimensions: { job: "job-0123456789abcdef", state: "running" }, values: [measured("age", 12, "s")] })])),
    "GET /api/ledger/budget": ok(budget()),
    "GET /api/kill-switch": ok(killSwitch("clear")),
    "GET /api/pipelines": ok(pipelines()),
    "GET /api/tuning": ok(searches()),
    "GET /api/development": ok(loops()),
    "GET /api/async-jobs": ok(asyncJobs()),
    "GET /api/batch-jobs": ok(batchJobs()),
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
    const reads = key.startsWith("GET /api/") && !/\/api\/(me|csrf|kill-switch)$/.test(key) && !key.includes("/candidates/sha256");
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
    dimensions: { case: "anomaly", release_id: release, candidate: DIGEST_A, permit_id: PERMIT_A, current: "yes", ...over },
    values: [measured("route_generation", 2, "generation"), measured("candidate_model", "iforest", "model_id")],
  });
}

export function operationRow(): Row {
  return row("row-0000000000o1", {
    section: "releases",
    family: "release",
    dimensions: { op_id: OP_A, case: "anomaly", kind: "deploy", state: "completed", from_release: REL_B, to_release: REL_A, candidate: DIGEST_A, permit_id: PERMIT_A },
    values: [measured("from_generation", 1, "generation"), measured("to_generation", 2, "generation")],
  });
}

export function permitRow(permit = PERMIT_A): Row {
  return row("row-0000000000p1", {
    section: "permits",
    family: "release",
    dimensions: { permit_id: permit, case: "anomaly", candidate: DIGEST_A, status: "used", used_by_release: REL_A },
    values: [measured("validity_s", 3600, "s")],
  });
}

export function routeRow(role: "current" | "retained" = "current", release = REL_A): Row {
  return row(role === "current" ? "row-0000000000q1" : "row-0000000000q2", {
    section: "routes",
    family: "release",
    dimensions: { case: "anomaly", role, release_id: release, candidate: DIGEST_A },
    values: [measured("route_generation", 2, "generation")],
  });
}

export function caseDetail(name: CaseName = "anomaly", over: Partial<CaseDetail> = {}): CaseDetail {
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
    workflows: [workflow({ workflow_id: WORKFLOW_ID_B, case: "anomaly" })],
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
    case: "anomaly",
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
  return { ...detailHeader, permit, entry: permitRow(permit), operations: [operationRow()], operations_more: false, releases: [releaseRow()], releases_more: false, candidate: DIGEST_A, case: "anomaly", ...over };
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
    case: "forecast",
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

export function jobDetail(kind: "ledger" | "async" | "batch" = "ledger", over: Partial<JobDetail> = {}): JobDetail {
  const ledger = row("row-0000000000j1", {
    dimensions: { job_id: JOB_A, operation: "train", case: "anomaly", state: "succeeded" },
    values: [measured("attempt", 1, "count")],
  });
  return {
    ...detailHeader,
    kind,
    ledger_job: kind === "ledger" ? ledger : null,
    async_job: kind === "async" ? asyncJob({ job_id: ASYNC_JOB_A, release_id: REL_A, candidate: DIGEST_A, case: "anomaly" }) : null,
    batch_job: kind === "batch" ? batchJob({ job_id: BATCH_JOB_A, release_id: REL_A, candidate: DIGEST_A, case: "anomaly" }) : null,
    workflows: kind === "ledger" ? [WORKFLOW_ID] : [],
    ...over,
  };
}

/**
 * A world in which every id a screen links to has a detail answer: the list screens show the real shapes of ids, the
 * names of models of the case they belong to, and the detail routes answer for exactly those ids and no other (any
 * other id is not scripted, so a link to it fails the test). The crawl of `links/crawl.test.tsx` follows every link of every screen in it.
 */
export function linkWorld(): Routes {
  const ok = (body: unknown): Handler => () => json(200, body);
  const flow = workflow({ workflow_id: WORKFLOW_ID, case: "fraud" });
  const flowB = workflow({ workflow_id: WORKFLOW_ID_B, case: "anomaly" });
  const world: Routes = {
    "GET /api/cases": ok(caseWorld()),
    "GET /api/candidates": ok(candidates([candidateItem({ model_id: "iforest" }), candidateItem({ candidate: DIGEST_C, model_id: "robust-distance" })])),
    [`GET /api/candidates/${DIGEST_A}`]: ok(candidate(candidateItem({ model_id: "iforest" }), { releases: [releaseRow()], permits: [permitRow()] })),
    [`GET /api/candidates/${DIGEST_C}`]: ok(candidate(candidateItem({ candidate: DIGEST_C, model_id: "robust-distance" }))),
    "GET /api/releases": ok(releases({ items: [releaseRow()], routes: [routeRow(), routeRow("retained", REL_B)], ...{ total: measured("total", 1) } })),
    "GET /api/releases/operations": ok(rowsPage([operationRow()])),
    "GET /api/releases/permits": ok(rowsPage([permitRow(), permitRow(PERMIT_B)])),
    "GET /api/ledger/jobs": ok(jobs([row("row-0000000000f1", { dimensions: { job_id: JOB_A, case: "anomaly", state: "running" }, values: [measured("age", 12, "s")] })])),
    "GET /api/pipelines": ok(pipelines([flow, flowB])),
    "GET /api/tuning": ok(searches([search()])),
    "GET /api/development": ok(loops([loopItem(), loopItem({ loop_id: "devloop-K01-1", kind: "development", case: null, searched: false })])),
    "GET /api/async-jobs": ok(asyncJobs([asyncJob({ job_id: ASYNC_JOB_A, release_id: REL_A, candidate: DIGEST_A, case: "anomaly" })])),
    "GET /api/batch-jobs": ok(batchJobs([batchJob({ job_id: BATCH_JOB_A, release_id: REL_A, candidate: DIGEST_A, case: "anomaly" })])),
    "GET /api/overview": ok(overview({ running: [row("row-000000000003", { section: "processes", dimensions: { job_id: JOB_A, case: "anomaly" }, values: [measured("pid", 4242, "pid")] })] })),
    "GET /api/inference": ok(dashboardRows([row("row-0000000000e1", { section: "latency", family: "operational", dimensions: { case: "anomaly", candidate: DIGEST_A, release_id: REL_A }, values: [measured("inference_latency_p95", 12.5, "ms")] })])),
    "GET /api/drift": ok(dashboardRows([row("row-0000000000e2", { section: "drift", family: "quality", dimensions: { case: "anomaly", candidate: DIGEST_A }, values: [measured("verdict", "no_drift", "status")] })])),
    "GET /api/feedback": ok(dashboardRows([row("row-0000000000e3", { section: "labels", family: "quality", dimensions: { case: "anomaly" }, values: [notMeasured("coverage_due", "not_arrived", "ratio")] })])),
    "GET /api/review-queue": ok(dashboardRows([row("row-0000000000e4", { section: "review", family: "human", dimensions: { case: "anomaly", candidate: DIGEST_A }, values: [measured("waiting", 4)] })])),
    // the detail routes: exactly the ids the screens above show
    ...Object.fromEntries((["anomaly", "fraud", "forecast", "recommendation", "vision", "nlp"] as const).map((name) => [`GET /api/cases/${name}`, ok(caseDetail(name))])),
    [`GET /api/releases/${REL_A}`]: ok(releaseDetail(REL_A)),
    [`GET /api/releases/${REL_B}`]: ok(releaseDetail(REL_B, { slot: "retained" })),
    [`GET /api/permits/${PERMIT_A}`]: ok(permitDetail(PERMIT_A)),
    [`GET /api/permits/${PERMIT_B}`]: ok(permitDetail(PERMIT_B)),
    [`GET /api/pipelines/${WORKFLOW_ID}`]: ok(workflowDetail(flow)),
    [`GET /api/pipelines/${WORKFLOW_ID_B}`]: ok(workflowDetail(flowB, { experiment_loops: [], stage_jobs: [] })),
    [`GET /api/experiments/${REQUEST_A}`]: ok(experimentDetail(REQUEST_A)),
    [`GET /api/jobs/${JOB_A}`]: ok(jobDetail("ledger")),
    [`GET /api/jobs/${ASYNC_JOB_A}`]: ok(jobDetail("async")),
    [`GET /api/jobs/${BATCH_JOB_A}`]: ok(jobDetail("batch")),
  };
  return world;
}

/** The six cases with models that belong to them (so the model links of the Cases screen are links). */
function caseWorld(): Cases {
  const base = cases();
  return {
    ...base,
    items: base.items.map((item) =>
      item.case === "anomaly"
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
    const scoped = /^\/api\/(?:cases|candidates|releases|releases\/operations|releases\/permits|releases\/experiments|inference|drift|feedback|review-queue|ledger\/jobs|pipelines|tuning|development|async-jobs|batch-jobs)$/.test(path);
    const whole = /^\/api\/(?:overview|ledger\/budget)$/.test(path);
    out[key] =
      scoped || whole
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
