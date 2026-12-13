/**
 * The answers the placed charts are tested with (Y17): the link world of the console's fixtures, with the answers whose
 * charts need richer data (a budget with a limit, queue aggregates by state, a drift report with its windows, routes with
 * an upstream, latency percentiles, a search with one value). Every metric name, unit and dimension is one the real
 * backend sends (checked against `tests/integration/test_y17_chart_placement.py`, which records the real answers).
 */
import type { CaseName, ModelId, Row } from "../../api/client";
import { json, type Handler } from "../../testing";
import {
  DIGEST_A,
  REL_A,
  REL_B,
  asyncJobs,
  asyncJob,
  budget,
  dashboardRows,
  jobs,
  linkWorldScoped,
  loopItem,
  loops,
  measured,
  notMeasured,
  refused,
  overview,
  releaseDetail,
  releaseRow,
  releases,
  routeRow,
  row,
  search,
  searches,
  withScope,
  type Routes,
} from "../../testFixtures";

const ESTIMATED = { estimated: true } as const;

/** Budget rows as the ledger gives them: with a limit, near it, over it, with no limit, and the cost row (no committed). */
export function budgetRows(): Row[] {
  const used = (id: string, scope: string, dimension: string, limit: number | null, committed: number, unit: string, extra: object = {}, held = 0): Row =>
    row(id, {
      section: "budget",
      family: "budget",
      dimensions: { scope, dimension },
      values: [
        ...(limit === null ? [] : [measured("limit", limit, unit, extra)]),
        measured("committed", committed, unit, { n: 1, ...extra }),
        measured("held", held, unit, { n: 1, ...extra }),
      ],
    });
  return [
    used("row-b00000000001", "claude", "llm_usd_estimated", 10, 0.4, "llm_usd_estimated", ESTIMATED),
    // 3 committed and 7 held of a limit of 10: nothing is left to reserve, whatever the committed part alone says
    used("row-b00000000002", "text-sha256:87ab129e9ed2a43a", "trials", 10, 3, "trials", {}, 7),
    used("row-b00000000003", "claude", "minutes", 10, 12, "minutes"),
    used("row-b00000000004", "claude", "cpu_hours", null, 1.23456, "cpu_hours"),
    row("row-b00000000005", {
      section: "budget",
      family: "budget",
      dimensions: { scope: "claude", dimension: "llm_usd_estimated" },
      values: [measured("claude_cost_usd", 0.4, "usd_estimated", { n: 1, ...ESTIMATED }), notMeasured("claude_cost_held_usd", "not_measured", "usd_estimated")],
    }),
  ];
}

/** Queue aggregates by operation: one with every state, one that lacks `lost` and has an unmeasured `failed`. */
export function queueRows(): Row[] {
  return [
    row("row-a00000000001", {
      section: "queues",
      family: "operational",
      dimensions: { operation: "train" },
      values: [
        // 10 jobs, 4 of them cancelled: the five bars hold 6, the other 4 are in no bar
        measured("jobs", 10),
        measured("waiting", 1, "count", { n: 1 }),
        measured("running", 1, "count", { n: 1 }),
        measured("succeeded", 3, "count", { n: 1 }),
        measured("failed", 1, "count", { n: 1 }),
        measured("lost", 0, "count", { n: 1 }),
        measured("queue_wait_p50", 20.123456, "s", { n: 1 }),
      ],
    }),
    row("row-a00000000002", {
      section: "queues",
      family: "operational",
      dimensions: { operation: "evaluate" },
      values: [measured("jobs", 3), measured("waiting", 0, "count", { n: 1 }), measured("running", 0, "count", { n: 1 }), measured("succeeded", 3, "count", { n: 1 }), notMeasured("failed", "not_recorded")],
    }),
  ];
}

/** A drift report (a verdict and signals with the rows of their windows, one with 0 rows) and a case with no report. */
export function driftRows(): Row[] {
  return [
    row("row-d00000000001", {
      section: "drift",
      family: "quality",
      dimensions: { case: "anomaly_demo", target: "unattributed", window_end: "2026-11-20T10:00:00Z", config_status: "default" },
      values: [
        measured("verdict", "drift", "verdict", { n: 240 }),
        measured("quality_signal", "ok", "verdict"),
        measured("input_signal", "no_drift", "verdict", { n: 240 }),
        measured("prediction_signal", "inconclusive", "verdict", { n: 0 }),
        measured("reports", 3),
      ],
    }),
    row("row-d00000000002", {
      section: "drift",
      family: "quality",
      dimensions: { case: "fraud_demo" },
      values: [notMeasured("verdict", "not_measured", "verdict")],
    }),
  ];
}

/** Latency percentiles (one row has long decimals, one has an unmeasured p50) and a row with no latency at all. */
export function inferenceRows(): Row[] {
  return [
    row("row-e00000000001", {
      section: "latency",
      family: "operational",
      dimensions: { case: "anomaly_demo" },
      values: [measured("inference_latency_p50", 4.2, "ms", { n: 10 }), measured("inference_latency_p95", 12.5, "ms", { n: 10 }), measured("error_rate", 0.1, "ratio", { n: 10 })],
    }),
    row("row-e00000000002", {
      section: "latency",
      family: "operational",
      dimensions: { case: "fraud_demo" },
      values: [notMeasured("inference_latency_p50", "not_measured", "ms"), measured("inference_latency_p95", 9.87654321, "ms", { n: 3 })],
    }),
    row("row-e00000000003", { section: "errors", family: "operational", dimensions: { case: "forecast_demo" }, values: [measured("attempts", 4)] }),
  ];
}

const route = (name: CaseName, role: "current" | "retained", release: string, upstream: string, generation: number | null): Row =>
  row(`row-q${name}${role}`.slice(0, 16), {
    section: "routes",
    family: "release",
    dimensions: { case: name, role, release_id: release, candidate: DIGEST_A, upstream, written_at: "2026-11-20T10:00:00Z" },
    values: [generation === null ? notMeasured("route_generation", "not_applicable", "generation") : measured("route_generation", generation, "generation")],
  });

/** Routes: anomaly on Blue with a retained Green, fraud on a port that is neither (not placed), forecast with no route. */
export function routeRows(): Row[] {
  return [
    route("anomaly_demo", "current", REL_A, "http://127.0.0.1:8101", 2),
    route("anomaly_demo", "retained", REL_B, "http://127.0.0.1:8102", null),
    route("fraud_demo", "current", REL_A, "http://127.0.0.1:9999", 4),
    // two releases on the Blue port: the document records no slot to tell them apart
    route("nlp_demo", "current", REL_A, "http://127.0.0.1:8101", 3),
    route("nlp_demo", "retained", REL_B, "http://127.0.0.1:8101", null),
    // a route document that could not be read (the ledger's own row: a refused generation)
    row("row-qvision", { section: "routes", family: "release", dimensions: { case: "vision_demo", role: "current" }, values: [refused("route_generation", "unreadable", "generation")] }),
    row("row-qforecast", { section: "routes", family: "release", dimensions: { case: "forecast_demo", role: "current" }, values: [notMeasured("route_generation", "not_recorded", "generation")] }),
  ];
}

export function operationRows(): Row[] {
  const op = (n: number, state: string, started: string | null, kind = "deploy"): Row =>
    row(`row-o0000000000${String(n)}`, {
      section: "releases",
      family: "release",
      dimensions: { op_id: `op-${String(n).repeat(32)}`, case: "anomaly_demo", kind, state, from_release: REL_B, to_release: REL_A, ...(started === null ? {} : { started_at: started }) },
      values: [],
    });
  return [op(3, "rolled_back", "2026-11-22T10:00:00Z", "rollback"), op(2, "completed", "2026-11-21T09:30:00.123456+00:00"), op(1, "aborted", null)];
}

/** Searches: the usual one (a kept trial, a failed one, an adopted one), one with a single value, one with no trial. */
export function searchItems() {
  const base = search();
  const first = base.trials[0];
  if (first === undefined) throw new Error("no trial");
  return [
    base,
    search({ loop_id: "exploop-req-single-1", trials: [first], trial_count: measured("trial_count", 1), best_trial: 0 }),
    search({ loop_id: "exploop-req-none-1", trials: [], trial_count: measured("trial_count", 0), best_trial: null, best_dev_value: notMeasured("best_dev_value", "not_recorded", "dev_metric") }),
  ];
}

function scoped(body: (call: { url: string }) => object, whole = false): Handler {
  return (call) => {
    const params = new URLSearchParams(call.url.split("?")[1] ?? "");
    const project = (params.get("project") ?? null) as CaseName | null;
    const model = (params.get("model") ?? null) as ModelId | null;
    return json(200, withScope(body(call), { applied: whole ? "global" : project === null ? "none" : "filtered", project, model }));
  };
}

/** What the screens read, with the rich answers (every scoped read says what it was asked for). */
export function richWorld(over: Routes = {}): Routes {
  const world = linkWorldScoped();
  return {
    ...world,
    "GET /api/ledger/budget": scoped(() => budget({ items: budgetRows() }), true),
    "GET /api/overview": scoped(() => overview({ jobs: queueRows() }), true),
    "GET /api/ledger/jobs": scoped(() => jobs([row("row-0000000000f1", { dimensions: { job_id: "job-0123456789abcdef", state: "running" }, values: [measured("attempt", 1)] })], { aggregates: queueRows() })),
    "GET /api/drift": scoped(() => dashboardRows(driftRows())),
    "GET /api/inference": scoped(() => dashboardRows(inferenceRows())),
    "GET /api/releases": scoped(() => releases({ items: [releaseRow()], routes: routeRows() })),
    [`GET /api/releases/${REL_A}`]: () => json(200, releaseDetail(REL_A, { routes: [routeRows()[0] ?? routeRow(), routeRows()[1] ?? routeRow("retained", REL_B)], operations: operationRows() })),
    "GET /api/tuning": scoped(() => searches(searchItems())),
    "GET /api/development": scoped(() =>
      loops([
        loopItem(),
        loopItem({ loop_id: "exploop-req-two-1", trials: measured("trials", 7) }),
        loopItem({ loop_id: "devloop-Y17-1", kind: "development", case: null, searched: false, trials: notMeasured("trials", "not_applicable"), fixes: measured("fixes", 2), attempts: measured("attempts", 3) }),
      ]),
    ),
    "GET /api/async-jobs": scoped(() => asyncJobs([asyncJob(), asyncJob({ job_id: "ij-0000000002-0000000002-000000002", status: "failed" })])),
    ...over,
  };
}
