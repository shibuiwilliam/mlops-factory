import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { NAV } from "./nav";
import { GLOSSARY } from "./glossary";
import { translate } from "./i18n/translate";
import { createApiClient, json, renderApp, scriptedFetch, NO_ACTOR, type Handler } from "./testing";
import {
  activity,
  activityItem,
  activityRecent,
  activityStore,

  DIGEST_A,
  asyncJob,
  asyncJobs,
  batchJob,
  batchJobs,
  candidateItem,
  cardItem,
  caseRun,
  caseRuns,
  caseStep,
  dataCards,
  dataManifests,
  doneStep,
  manifestItem,
  missingCard,
  refusedManifest,
  candidates,
  dashboardRows,
  REPORT_A,
  REPORT_REFUSED,
  devMetrics,
  evaluationIntake,
  evaluationIntakes,
  evaluationItem,
  evaluationReports,
  refusedIntake,
  refusedReport,
  ASYNC_JOB_A,
  BATCH_JOB_A,
  JOB_A,
  LOOP_A,
  LOOP_B,
  QUICK_RUN_A,
  QUICK_RUN_B,
  QUICK_RUN_C,
  quickRun,
  quickRuns,
  runningQuickRun,
  unreadableQuickDetail,
  unreadableQuickRun,
  TRACKING_RUN_A,
  TRACKING_RUN_Q,
  quickExperiment,
  quickTrackingRunDetail,
  trackingExperimentDetail,
  trackingExperiments,
  trackingMetric,
  trackingModel,
  trackingModels,
  trackingRunDetail,
  trackingVersion,
  unreadableExperiment,
  PERMIT_A,
  REL_A,
  REL_B,
  REQUEST_A,
  WORKFLOW_ID,
  linkWorld,
  killSwitch,
  loopItem,
  loops,
  measured,
  notMeasured,
  pipelines,
  readRoutes,
  refused,
  scopedReads,
  row,
  search,
  searches,
  stage,
  workflow,
  type Routes,
} from "./testFixtures";

/**
 * Y13-S2: coverage. Every screen is rendered from fixtures, and a checker looks for what needs a chip and has none.
 *
 * WHAT NEEDS A CHIP (the definition, one rule per kind; the checker is `chipProblems`):
 *  - H: every heading (h2, h3, h4): its chip is the next element after it, in the same `.heading-row`;
 *  - C: every column header (any `th` that is not a row header, so also a plain `th`);
 *  - F: every fact or dimension label (`dt`): a chip in it, or (inside a table) a `data-legend` mark;
 *  - T: every TERM ELEMENT: a state or status badge (`.badge`), a metric name beside a value (`.measure-metric`), the
 *       reason a value is not measured (`.measure-reason`), and a flag that is a word (`.flag`: simulated, estimated,
 *       mixed, refused row). Beside a single value its chip is the next element after it. Inside a table it carries
 *       `data-legend="<term id>"` instead, and the table is inside a `LegendScope` with ONE legend chip: a table with a
 *       term element and no legend fails. A term element in a live region (the kill switch banner) needs neither: the
 *       region's own chip sits beside it;
 *  - L: every form label (`label`): the chip is the next element after it;
 *  - O: every operation panel (`.action-panel`): its heading chip is an `operation.*` term, and so is the chip of its
 *       confirmation step; every button that performs an operation (`button.danger`) is inside such a panel;
 *  - the two bars (operations status, kill switch) each hold a chip.
 * What does not need one: the header of a row (`th[scope=row]`: it is the data of the row), a table caption (it repeats
 * its section's heading), the navigation (each screen's heading has the chip), the pager's buttons, and the column
 * headers of a chart's own table (`figure.chart table.chart-table`, Y17: the chart's title has the chip).
 * And every chip and every legend mark on the page must name a term the glossary has (a chip that says "no entry" is a
 * failure), and a legend scope has exactly one legend chip.
 */
const KNOWN_FLAG_WORDS = new Set(["simulated", "estimated", "mixed", "refused row"]);

export function chipProblems(root: ParentNode): string[] {
  const out: string[] = [];
  const text = (el: Element) => (el.textContent || el.getAttribute("aria-label") || el.tagName).replace(/\s+/g, " ").trim().slice(0, 50);
  const isChip = (el: Element | null) => el !== null && el.classList.contains("info-chip");
  const hasChip = (el: Element) => el.querySelector("[data-info-chip]") !== null;
  const inLegend = (el: Element) => el.closest(".legend-scope")?.querySelector("[data-info-chip='legend']") !== null && el.closest(".legend-scope") !== null;
  for (const h of root.querySelectorAll("h2, h3, h4")) {
    if (!(h.parentElement?.classList.contains("heading-row") === true && isChip(h.nextElementSibling)))
      out.push(`heading without a chip: ${text(h)}`);
  }
  for (const th of root.querySelectorAll("th:not([scope='row'])")) {
    // Y17: the ONE exception. A column header of a chart's own table (the table a chart switches to, `ChartFrame`'s
    // `DataTable`) is chart-internal: the chart's title has the chip that explains the whole chart and its table.
    // It is limited to `table.chart-table` inside `figure.chart`; any other header still needs its chip.
    if (th.closest("figure.chart table.chart-table") !== null) continue;
    if (!hasChip(th)) out.push(`column header without a chip: ${text(th)}`);
  }
  for (const dt of root.querySelectorAll("dt")) {
    if (!hasChip(dt) && !(dt.hasAttribute("data-legend") && inLegend(dt))) out.push(`label without a chip: ${text(dt)}`);
  }
  for (const el of root.querySelectorAll(".badge, .measure-metric, .measure-reason, .flag")) {
    if (el.classList.contains("flag") && !KNOWN_FLAG_WORDS.has(el.textContent.trim().toLowerCase())) continue;
    if (el.closest("[aria-live]") !== null) continue;
    const inTable = el.closest("table") !== null;
    if (el.hasAttribute("data-legend")) {
      if (!inLegend(el)) out.push(`term marked for a legend that is not there: ${text(el)}`);
    } else if (inTable) {
      out.push(`term in a table without a legend mark: ${text(el)}`);
    } else if (!isChip(el.nextElementSibling)) {
      out.push(`term without a chip: ${text(el)}`);
    }
  }
  for (const scope of root.querySelectorAll(".legend-scope")) {
    if (scope.querySelectorAll("[data-info-chip='legend']").length !== 1) out.push(`a legend scope without exactly one legend chip: ${text(scope)}`);
  }
  for (const label of root.querySelectorAll("label")) {
    if (!isChip(label.nextElementSibling)) out.push(`form label without a chip: ${text(label)}`);
  }
  for (const panel of root.querySelectorAll(".action-panel")) {
    const title = panel.querySelector(".heading-row > [data-info-chip]") ?? panel.querySelector(".heading-row [data-info-chip]");
    if (!(title?.getAttribute("data-info-chip") ?? "").startsWith("operation."))
      out.push(`operation without an operation chip: ${text(panel)}`);
    const confirm = panel.querySelector("[data-operation-chip] [data-info-chip]");
    if (panel.getAttribute("data-phase") === "confirm" && !(confirm?.getAttribute("data-info-chip") ?? "").startsWith("operation."))
      out.push(`confirmation without an operation chip: ${text(panel)}`);
  }
  for (const button of root.querySelectorAll("button.danger")) {
    if (button.closest(".action-panel") === null) out.push(`an operation button outside an operation panel: ${text(button)}`);
  }
  for (const bar of root.querySelectorAll("[data-testid='operations-bar'], .killswitch-row")) {
    if (!hasChip(bar)) out.push(`bar without a chip: ${text(bar)}`);
  }
  for (const chip of root.querySelectorAll("[data-info-chip]")) {
    const id = chip.getAttribute("data-info-chip") ?? "";
    if (id === "legend") continue;
    if (GLOSSARY[id] === undefined || chip.getAttribute("data-info-missing") === "true") out.push(`a chip names a term the glossary lacks: ${id}`);
  }
  for (const mark of root.querySelectorAll("[data-legend]")) {
    const id = mark.getAttribute("data-legend") ?? "";
    if (GLOSSARY[id] === undefined) out.push(`a legend mark names a term the glossary lacks: ${id}`);
  }
  return out;
}

// ----------------------------------------------------------------------------- the fixtures: real names, every kind of cell

/** Fixture names that are test inventions are written under the name the backend really uses (`vocab.py`, the dashboard). */
const REAL_METRIC: Readonly<Record<string, string>> = {
  claude_cost_limit: "limit",
  latency_p95: "inference_latency_p95",
  label_coverage: "coverage_due",
  release_version: "route_generation",
  llm_usd_held: "held",
  permits: "validity_s",
  age: "oldest_waiting",
  queued: "waiting",
};
const REAL_DIMENSION: Readonly<Record<string, string>> = { slot: "layer", job: "job_id" };

function realNames(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(realNames);
  if (value !== null && typeof value === "object") {
    const out: Record<string, unknown> = {};
    for (const [key, inner] of Object.entries(value as Record<string, unknown>)) {
      if (key === "metric" && typeof inner === "string") out[key] = REAL_METRIC[inner] ?? inner;
      else if (key === "dimensions" && typeof inner === "object" && inner !== null && !Array.isArray(inner)) {
        out[key] = Object.fromEntries(Object.entries(inner).map(([name, v]) => [REAL_DIMENSION[name] ?? name, v]));
      } else out[key] = realNames(inner);
    }
    return out;
  }
  return value;
}

function named(routes: Routes): Routes {
  const out: Routes = {};
  for (const [key, handler] of Object.entries(routes)) {
    const wrapped: Handler = async (call) => {
      const response = await handler(call);
      if (!response.ok || key === "GET /api/me" || key === "GET /api/csrf") return response;
      return json(response.status, realNames(await response.json()));
    };
    out[key] = wrapped;
  }
  return out;
}

const STATE_ROWS = ["running", "planned", "routed", "Operating", "active", "unknown"].map((state, i) =>
  row(`row-00000000f${String(i)}`, { dimensions: { case: "fraud_demo", state, provenance: "simulated" }, values: [measured("jobs", i), refused("jobs"), notMeasured("jobs", "not_arrived")] }),
);

const RICH: Routes = {
  "GET /api/kill-switch": () => json(200, killSwitch("set")),
  "GET /api/inference": () => json(200, dashboardRows([...STATE_ROWS, row("row-00000000e9", { section: "errors", family: "operational", provenance: "mixed", values: [measured("error_rate", 0.5, "ratio", { estimated: true, n: 4 })] })])),
  "GET /api/candidates": () => json(200, candidates([candidateItem(), candidateItem({ candidate: DIGEST_A.replace("a1", "b2"), integrity: "digest_mismatch" }), candidateItem({ candidate: DIGEST_A.replace("a1", "c3"), integrity: "unreadable", inference_backend: measured("inference_backend", "xgboost", "backend") })])),
  "GET /api/pipelines": () =>
    json(200, pipelines([
      workflow({ stages: [stage("validate", "hit"), stage("train", "ran"), stage("predict_dev", "failed"), stage("split", "pending"), stage("features", "unknown")] }),
      workflow({ workflow_id: "pipeline-anomaly_demo-0000000011-0000000011-000000011", status: "running", integrity: "ok" }),
    ])),
  "GET /api/tuning": () => json(200, searches([search(), search({ loop_id: "exploop-req-fraud-1", status: "halted", study: { db: "too_large", refusal: "pickle_in_db", studies: refused("studies"), db_trials: notMeasured("db_trials", "unavailable") } })])),
  "GET /api/development": () => json(200, loops([loopItem(), loopItem({ loop_id: "devloop-1", kind: "development", status: "fixing", case: null, searched: false }), loopItem({ loop_id: "devloop-2", status: "waiting_human" })])),
  "GET /api/async-jobs": () => json(200, asyncJobs([asyncJob(), asyncJob({ job_id: "ij-0000000002-0000000002-000000002", status: "expired" })])),
  "GET /api/batch-jobs": () => json(200, batchJobs([batchJob(), batchJob({ job_id: `bj-${"b".repeat(16)}`, status: "tolerance_exceeded" })])),
  // every state of a quick run (Y31): finished with verdicts, running, stopped before its report, a refused one
  "GET /api/quick": () =>
    json(200, quickRuns([
      quickRun({ verdict_vs_dummy: "better", verdict_vs_linear: "worse" }),
      runningQuickRun(),
      quickRun({ run_id: "20261122-3b9f0e2a-6c1d-4f4e-9a57-0d8c2b1e7a10", run_state: "stopped", reason: "kill_switch_set", summary_state: "absent", task: null, primary_metric: null, verdict_vs_dummy: null, verdict_vs_linear: null }),
      unreadableQuickRun(),
    ])),
  [`GET /api/quick/${QUICK_RUN_C}`]: () => json(200, unreadableQuickDetail(QUICK_RUN_C)),
  // the Tracking screens (Y32): every kind of experiment, a refused one, versions with and without aliases and tags
  "GET /api/tracking": () => json(200, trackingExperiments([quickExperiment(), unreadableExperiment()])),
  "GET /api/tracking/models": () =>
    json(200, trackingModels([
      trackingModel({ versions: [trackingVersion(), trackingVersion({ version: 1, aliases: null, tags: null })], versions_more: true }),
      trackingModel({ model_name: "fraud-xgboost", case: "fraud_demo", versions: null, version_count: refused("version_count") }),
    ])),
  "GET /api/tracking/experiments/9": () => json(200, trackingExperimentDetail(unreadableExperiment())),
  [`GET /api/tracking/runs/${TRACKING_RUN_A}`]: () =>
    json(200, trackingRunDetail({
      metrics: [
        ...(trackingRunDetail().metrics ?? []),
        trackingMetric({ metric_name: "dev.f1", recorded: "unreadable", latest: refused("metric_value", "unreadable", "dev_metric") }),
      ],
      metrics_more: true,
    })),
  [`GET /api/tracking/runs/${TRACKING_RUN_Q}`]: () => json(200, quickTrackingRunDetail()),
  // the Evaluations screens (Y33): every verdict word, a refused report and intake rows of every state
  "GET /api/evaluations": () =>
    json(200, evaluationReports([
      evaluationItem(),
      evaluationItem({ report: `sha256:${"1".repeat(64)}`, verdict: "pass", candidate_state: "not_found", ledger_match: "differs", provenance: "not_backed" }),
      evaluationItem({ report: `sha256:${"2".repeat(64)}`, verdict: "fail", primary_metric: null, primary_value: null, reason_codes: ["other", "test_hook"], provenance: "test_hook" }),
      refusedReport(),
    ])),
  "GET /api/evaluations/intakes": () =>
    json(200, evaluationIntakes([evaluationIntake(), refusedIntake(), evaluationIntake({ intake_id: "eval-1111111111111111", intake_state: "running", verdict: null, report: null })])),
  [`GET /api/devmetrics/${DIGEST_A}`]: () =>
    json(200, devMetrics({ items: [...(devMetrics().items ?? []), { metric_name: "dev.f1", optimistic: true, recorded: "unreadable", reading: refused("metric_value", "unreadable", "dev_metric") }] })),
  // Activity (Y37): an untimed and an unreadable row, a row with no detail, a cut and a refused source
  "GET /api/activity": () =>
    json(200, activity(
      [activityItem(), activityItem({ kind: "experiment_loop", run_state: "unreadable", integrity: "unreadable", ref: "exploop-req-b-1", link: "loop", search_established: false, time: null, time_state: "not_usable", case: null }), activityItem({ kind: "acceptance", run_state: "admitted", ref: "eval-0123456789abcdef", link: null })],
      {
        complete: false,
        untimed_count: 1,
        total: notMeasured("total", "unavailable"),
        stores: [activityStore("batch", { cut_count: 3 }), activityStore("quick", { store: "refused", problem: "symlink_in_path", run_count: notMeasured("recorded_run_count", "unavailable"), listed_count: null, cut_count: null, unreadable_count: null })],
      },
    )),
  "GET /api/activity/recent": () =>
    json(200, activityRecent({ quick_store: "refused", recent_quick: notMeasured("recent_quick_run_count", "unavailable"), tracking_store: "missing", tracking_experiments: notMeasured("mlflow_experiment_count", "unavailable") })),
  // Data & Reports (Y35): read and refused manifests, every card state, runs with every step state
  "GET /api/data/manifests": () => json(200, dataManifests([manifestItem(), refusedManifest(), manifestItem({ file_asset_id: "sms-spam", invalid_fields: ["row_count"], row_count: null })], { not_listed: 2 })),
  "GET /api/data/cards": () => json(200, dataCards({ slots: [cardItem(), missingCard({ case: "fraud_demo" }), cardItem({ case: "nlp_demo", candidate_state: "unreadable" })] })),
  "GET /api/data/runs": () =>
    json(200, caseRuns([caseRun({ run_state: "unknown", done_count: null, steps: [doneStep("setup"), caseStep("doctor", { step_state: "unknown", attempt_count: null }), caseStep("fetch", { step_state: "waiting_human" }), caseStep("check"), caseStep("demo", { step_state: "unfinished" }), caseStep("acceptance", { step_state: "interrupted" })] })], { truncated: true })),
};

/** The answers of the detail screens (Y18): the by-id reads of the link world. */
const DETAILS: Routes = Object.fromEntries(
  Object.entries(linkWorld()).filter(([key]) => /^GET \/api\/(?:cases|releases|permits|pipelines|experiments|jobs|quick|tracking\/experiments|tracking\/runs|evaluations(?!\/intakes$)|development)\/[^/]+$/.test(key)),
);

function open(path: string, over: Routes = {}, who?: object) {
  const routes = named(readRoutes({ ...DETAILS, ...RICH, ...over }, who));
  const { fetch } = scriptedFetch(routes);
  return renderApp(createApiClient(fetch), path);
}

async function settled(): Promise<void> {
  await screen.findByRole("navigation", { name: "Views" });
  const quiet = () => {
    expect(document.body.textContent).not.toMatch(/Loading|Reading the|reading…/);
  };
  await waitFor(quiet);
  await new Promise((resolve) => setTimeout(resolve, 30));
  await waitFor(quiet);
}

const SCREENS: readonly (readonly [string, string])[] = [
  ...NAV.map((n) => [n.label, n.path] as const),
  ["Candidate detail", `/models/${DIGEST_A}`],
  // the detail screens (Y18): each heading, fact label, column and word on them has its chip
  ["Case detail", "/cases/anomaly_demo"],
  ["Release detail", `/releases/${REL_A}`],
  ["Release detail (retained slot)", `/releases/${REL_B}`],
  ["Permit detail", `/permits/${PERMIT_A}`],
  ["Workflow detail", `/pipelines/${WORKFLOW_ID}`],
  ["Experiment detail", `/experiments/${REQUEST_A}`],
  ["Job detail (ledger)", `/jobs/${JOB_A}`],
  ["Job detail (asynchronous)", `/jobs/${ASYNC_JOB_A}`],
  ["Job detail (batch)", `/jobs/${BATCH_JOB_A}`],
  // the Quick run screen (Y31): finished, still running, unreadable
  ["Quick run (finished)", `/quick/${QUICK_RUN_A}`],
  ["Quick run (running)", `/quick/${QUICK_RUN_B}`],
  ["Quick run (unreadable)", `/quick/${QUICK_RUN_C}`],
  // the Tracking detail screens (Y32): an experiment, a quick one, an unreadable one; a run and a quick run
  ["MLflow experiment", "/tracking/1"],
  ["MLflow experiment (quick)", "/tracking/2"],
  ["MLflow experiment (unreadable)", "/tracking/9"],
  ["MLflow run", `/tracking/runs/${TRACKING_RUN_A}`],
  ["MLflow run (quick)", `/tracking/runs/${TRACKING_RUN_Q}`],
  // the evaluation report screen (Y33): a verified report and a refused one
  ["Evaluation report", `/evaluations/${REPORT_A}`],
  ["Evaluation report (refused)", `/evaluations/${REPORT_REFUSED}`],
  // one experiment loop (Y34): a finished one with its search, and one whose record is partly unreadable
  ["Experiment loop", `/development/${LOOP_A}`],
  ["Experiment loop (partly unreadable)", `/development/${LOOP_B}`],
];

// ----------------------------------------------------------------------------- the checker is not blind

function fragment(html: string): HTMLElement {
  return new DOMParser().parseFromString(html, "text/html").body;
}
const CHIP = `<span class="info-chip"><button type="button" data-info-chip="concept.case" data-info-missing="false" aria-label="Explain: Case"></button></span>`;

const LEGEND_CHIP = `<span class="info-chip"><button type="button" data-info-chip="legend" data-info-missing="false" aria-label="Explain: the terms in this table"></button></span>`;
const scoped = (inner: string) => `<div class="legend-scope"><div class="legend-row">${LEGEND_CHIP}</div>${inner}</div>`;

describe("the checker itself (so a clean page cannot be a blind check)", () => {
  it("passes a page where everything has its chip", () => {
    const good = fragment(
      `<div class="heading-row"><h3>Budget</h3>${CHIP}</div>` +
        `<table><thead><tr><th scope="col">Case${CHIP}</th><th>Plain${CHIP}</th></tr></thead><tbody><tr><th scope="row">anomaly</th></tr></tbody></table>` +
        `<dl class="facts"><dt>Digest${CHIP}</dt><dd>x</dd></dl><span class="badge">running</span>${CHIP}` +
        `<span class="measure-metric">jobs: </span>${CHIP}<label>Case <select></select></label>${CHIP}` +
        scoped(`<table><tbody><tr><td><span class="badge" data-legend="word.running">running</span><dl><dt data-legend="dimension.case">case</dt></dl></td></tr></tbody></table>`),
    );
    expect(chipProblems(good)).toEqual([]);
  });

  it.each([
    ["a heading without a chip", `<div class="heading-row"><h3>Budget</h3></div>`, "heading without a chip"],
    ["a heading outside a heading row", `<h2>Budget</h2>${CHIP}`, "heading without a chip"],
    ["a column header without a chip", `<table><thead><tr><th scope="col">Case</th></tr></thead></table>`, "column header without a chip"],
    ["a plain header without a chip", `<table><thead><tr><th>Case</th></tr></thead></table>`, "column header without a chip"],
    ["a fact label without a chip", `<dl class="facts"><dt>Digest</dt><dd>x</dd></dl>`, "label without a chip"],
    ["a dimension label with a mark but no legend", `<dl><dt data-legend="dimension.case">case</dt></dl>`, "label without a chip"],
    ["a badge without a chip", `<span class="badge">running</span>`, "term without a chip"],
    ["a reason without a chip", `<span class="measure-reason">unavailable</span>`, "term without a chip"],
    ["a flag that is a word, without a chip", `<span class="flag"> simulated</span>`, "term without a chip"],
    ["a metric name without a chip", `<span class="measure-metric">jobs: </span>`, "term without a chip"],
    ["a state word in a table with no legend mark", `<table><tbody><tr><td><span class="badge">running</span>${CHIP}</td></tr></tbody></table>`, "term in a table without a legend mark"],
    ["a state word marked for a legend that is not there", `<table><tbody><tr><td><span class="badge" data-legend="word.running">running</span></td></tr></tbody></table>`, "legend that is not there"],
    ["a legend mark naming a term the glossary lacks", scoped(`<span class="badge" data-legend="word.no_such_word">x</span>`), "legend mark names a term the glossary lacks"],
    ["a legend scope with no legend chip", `<div class="legend-scope"><table></table></div>`, "exactly one legend chip"],
    ["a form label without a chip", `<label>Case <select></select></label>`, "form label without a chip"],
    ["an operation panel without an operation chip", `<section class="action-panel"><div class="heading-row"><h3>Stop</h3>${CHIP}</div></section>`, "operation without an operation chip"],
    ["a confirmation without an operation chip", `<section class="action-panel" data-phase="confirm"><div class="heading-row"><h3>Stop</h3>${CHIP.replace("concept.case", "operation.stop")}</div></section>`, "confirmation without an operation chip"],
    ["an operation button outside an operation panel", `<button class="danger">Stop everything</button>`, "outside an operation panel"],
    ["a bar without a chip", `<section data-testid="operations-bar">open</section>`, "bar without a chip"],
    ["a chip for a term the glossary lacks", CHIP.replace("concept.case", "metric.no_such_metric"), "glossary lacks"],
    ["a chip that says it has no entry", CHIP.replace('data-info-missing="false"', 'data-info-missing="true"'), "glossary lacks"],
  ])("finds %s", (_label, html, expected) => {
    const found = chipProblems(fragment(html));
    expect(found.some((line) => line.includes(expected)), found.join("; ")).toBe(true);
  });

  it("does not ask a chip of a column header inside a chart's own table, and only there", () => {
    const header = `<thead><tr><th scope="col">Value</th></tr></thead>`;
    expect(chipProblems(fragment(`<figure class="chart" data-chart="bar"><table class="chart-table">${header}</table></figure>`))).toEqual([]);
    for (const [label, html] of [
      ["a plain table", `<table>${header}</table>`],
      ["a chart-table class outside a chart", `<table class="chart-table">${header}</table>`],
      ["a table inside a chart that is not its own chart table", `<figure class="chart"><table>${header}</table></figure>`],
      ["a table of rows next to a chart", `<figure class="chart"></figure><table class="rows">${header}</table>`],
    ] as const) {
      expect(chipProblems(fragment(html)).some((p) => p.includes("column header without a chip")), label).toBe(true);
    }
  });

  it("does not ask a live region's term for a chip (the region's own chip is beside it)", () => {
    const live = fragment(`<section aria-live="polite"><span class="badge">measured</span></section>`);
    expect(chipProblems(live)).toEqual([]);
  });

  it("does not ask a flag that is a plain sentence for a chip", () => {
    expect(chipProblems(fragment(`<span class="flag">only the first trials are listed</span>`))).toEqual([]);
  });
});

// ----------------------------------------------------------------------------- every screen

describe("Y13: every label, heading, state and operation of every screen has a chip with an entry", () => {
  it.each(SCREENS)("%s (%s)", async (_label, path) => {
    open(path);
    await settled();
    const found = chipProblems(document.body);
    expect(found, found.join("\n")).toEqual([]);
    // the screen did render content to check (a blank page has no problem either)
    expect(document.querySelectorAll("[data-info-chip]").length).toBeGreaterThan(5);
  });

  it.each(SCREENS)("%s (%s) with every chart switched to its table: nothing else needs a chip", async (_label, path) => {
    open(path);
    await settled();
    const toggles = [...document.querySelectorAll<HTMLButtonElement>("figure.chart button.chart-toggle")];
    for (const button of toggles) fireEvent.click(button);
    expect(document.querySelectorAll("figure.chart [data-chart-table]").length).toBe(toggles.length);
    const found = chipProblems(document.body);
    expect(found, found.join("\n")).toEqual([]);
    // every chart title of the screen has its chip, and a chart's table carries none of its own
    for (const figure of document.querySelectorAll("figure.chart")) {
      expect(figure.querySelectorAll(".heading-row [data-info-chip]").length, path).toBeGreaterThanOrEqual(1);
      expect(figure.querySelectorAll("table.chart-table [data-info-chip]"), path).toHaveLength(0);
    }
  });

  it("the Operations screen with a confirmation open on every panel, and with nobody resolved", async () => {
    open("/operations", { "GET /api/kill-switch": () => json(200, killSwitch("clear")) });
    await settled();
    await waitFor(() => {
      expect(screen.getByTestId("operations-bar").getAttribute("data-operations")).toBe("open");
    });
    for (const name of ["Stop", "Cancel a job", "Cancel a workflow", "Hold or reject an item"]) {
      const panel = (await screen.findByRole("heading", { name })).closest("section") as HTMLElement;
      for (const [label, value] of [["Job id", "job-0123456789abcdef"], ["Workflow id", "pipeline-anomaly_demo-0123456789-0123456789-012345678"], ["Item id", `ri-${"0".repeat(24)}`], ["Revision you saw", "0"], ["Reason", "maintenance window"]] as const) {
        const field = within(panel).queryByLabelText(label);
        if (field !== null) fireEvent.change(field, { target: { value } });
      }
      fireEvent.click(within(panel).getByRole("button", { name: "Review and confirm" }));
      expect(panel.getAttribute("data-phase"), name).toBe("confirm");
    }
    const found = chipProblems(document.body);
    expect(found, found.join("\n")).toEqual([]);
    expect(document.querySelectorAll(".action-panel [data-operation-chip] [data-info-chip^='operation.']")).toHaveLength(4);
  });

  it("the Operations screen when nobody could be resolved (locked panels keep their chips)", async () => {
    open("/operations", {}, NO_ACTOR);
    await settled();
    const found = chipProblems(document.body);
    expect(found, found.join("\n")).toEqual([]);
    expect(document.querySelectorAll(".action-panel .heading-row [data-info-chip^='operation.']").length).toBeGreaterThanOrEqual(4);
  });

  it("the Operations screen when the kill switch is set offers Resume with its chip", async () => {
    open("/operations");
    await settled();
    const panel = (await screen.findByRole("heading", { name: "Resume" })).closest("section") as HTMLElement;
    expect(panel.querySelector(".heading-row [data-info-chip='operation.resume']")).not.toBeNull();
  });

  it("the terms of a table's rows are listed by its ONE legend: exactly the terms in the table, with the glossary's text", async () => {
    open("/inference");
    await settled();
    const scope = document.querySelector("[data-legend-scope]") as HTMLElement;
    const inTable = [...new Set(Array.from(scope.querySelectorAll("[data-legend]"), (e) => e.getAttribute("data-legend") ?? ""))];
    expect(inTable.length).toBeGreaterThan(8);
    for (const prefix of ["dimension.", "metric.", "section.", "family.", "state.", "word."]) {
      expect(inTable.some((id) => id.startsWith(prefix)), prefix).toBe(true);
    }
    // no chip in the rows: only the header chips and the legend
    const rowChips = scope.querySelectorAll("tbody [data-info-chip]");
    expect(rowChips).toHaveLength(0);
    const legend = scope.querySelector("[data-info-chip='legend']") as HTMLElement;
    fireEvent.click(legend);
    const list = scope.querySelector("[data-info-legend-list]") as HTMLElement;
    expect(legend.getAttribute("aria-describedby")).toBe(list.id);
    const shown = Array.from(list.querySelectorAll("[data-legend-item]"), (e) => e.getAttribute("data-legend-item"));
    expect([...shown].sort()).toEqual([...inTable].sort());
    for (const id of inTable) {
      const item = list.querySelector(`[data-legend-item="${id}"]`) as HTMLElement;
      const entry = GLOSSARY[id];
      expect(entry, id).toBeDefined();
      for (const part of [entry?.term, entry?.meaning, entry?.reading, entry?.caution]) expect(item.textContent, id).toContain(part);
    }
    fireEvent.keyDown(document.body, { key: "Escape" });
    expect(scope.querySelector("[data-info-legend-list]")).toBeNull();
  });

  it("a term of a table that has no entry fails the check and is listed by the legend as having none", async () => {
    const odd = row("row-00000000d9", { dimensions: { case: "fraud_demo", state: "running" }, values: [measured("a_metric_with_no_entry", 1)] });
    open("/inference", { "GET /api/inference": () => json(200, dashboardRows([odd])) });
    await settled();
    expect(chipProblems(document.body).some((p) => p.includes("legend mark names a term the glossary lacks: metric.a_metric_with_no_entry"))).toBe(true);
    const scope = document.querySelector("[data-legend-scope]") as HTMLElement;
    fireEvent.click(scope.querySelector("[data-info-chip='legend']") as HTMLElement);
    const item = scope.querySelector("[data-legend-item='metric.a_metric_with_no_entry']") as HTMLElement;
    expect(item.getAttribute("data-info-missing")).toBe("true");
    // the screen is in English here (the default language): the chip says it from the English catalog
    expect(item.textContent).toContain(translate("en", "chip.missing"));
  });
});

describe("Y13: a page of 100 rows has no more chips than a page of 1 row", () => {
  const manyRows = (n: number) =>
    Array.from({ length: n }, (_, i) =>
      row(`row-${String(i).padStart(12, "0")}`, {
        dimensions: { case: "fraud_demo", state: i % 2 === 0 ? "running" : "failed", provenance: "simulated", release_id: `rel-${"a".repeat(64)}` },
        values: [measured("jobs", i), notMeasured("jobs", "not_arrived"), refused("jobs", "unreadable"), measured("error_rate", 0.5, "ratio", { estimated: true })],
      }),
    );
  const chips = () => document.querySelectorAll("[data-info-chip]").length;

  it("rows add no tab stop: the chips of the page do not depend on the number of rows", async () => {
    const one = open("/inference", { "GET /api/inference": () => json(200, dashboardRows(manyRows(1))) });
    await settled();
    const few = chips();
    one.unmount();
    open("/inference", { "GET /api/inference": () => json(200, dashboardRows(manyRows(100))) });
    await settled();
    expect(document.querySelectorAll("tbody tr[data-refused]").length).toBe(100);
    expect(chips()).toBe(few);
    const scope = document.querySelector("[data-legend-scope]") as HTMLElement;
    // headers (Row, Dimensions, Values) + the one legend
    expect(scope.querySelectorAll("[data-info-chip]")).toHaveLength(4);
  });

  it("the same holds for a table of candidates", async () => {
    const items = (n: number) => Array.from({ length: n }, (_, i) => candidateItem({ candidate: `sha256:${String(i).padStart(64, "0")}` }));
    const base = open("/models", { "GET /api/candidates": () => json(200, candidates(items(1))) });
    await settled();
    const few = chips();
    base.unmount();
    open("/models", { "GET /api/candidates": () => json(200, candidates(items(100), { limit: 100 })) });
    await settled();
    expect(document.querySelectorAll("tbody tr[data-integrity]").length).toBe(100);
    expect(chips()).toBe(few);
  });
});

describe("Y15: the Project and Model controls and the scope notes have their chips", () => {
  const WORDS = ["candidate_scan", "unattributed_candidates", "model", "contracts", "baseline_model", "aggregates", "temporal", "records"] as const;

  it.each(SCREENS)("%s (%s) with a Project and a Model selected, whatever the answers say they filtered", async (_label, path) => {
    for (const scope of [
      { applied: "filtered", project: "fraud_demo", model: "xgboost" },
      { applied: "partial", project: "fraud_demo", model: "xgboost", unfiltered_sections: [...WORDS] },
      { applied: "global", project: "fraud_demo", model: "xgboost" },
      { applied: "none" },
    ] as const) {
      const { unmount } = open(`${path}${path.includes("?") ? "&" : "?"}project=fraud_demo&model=xgboost`, scopedReads(scope));
      await settled();
      const found = chipProblems(document.body);
      expect(found, `${path} ${scope.applied}: ${found.join("\n")}`).toEqual([]);
      expect(document.querySelector("[data-info-chip='control.model']"), path).not.toBeNull();
      unmount();
    }
  });

  it("the notice of an address that cannot be used has its chip too", async () => {
    open("/models?project=nowhere&model=xgboost");
    await settled();
    expect(document.querySelector("[data-scope-ignored]")).not.toBeNull();
    const found = chipProblems(document.body);
    expect(found, found.join("\n")).toEqual([]);
  });
});
