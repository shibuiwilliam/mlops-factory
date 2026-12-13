import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ME, createApiClient, json, renderApp, scriptedFetch } from "./testing";
import {
  DIGEST_A,
  budget,
  candidate,
  candidateItem,
  candidates,
  cases,
  dashboardRows,
  jobs,
  killSwitch,
  measured,
  notMeasured,
  overview,
  QUICK_RUN_A,
  quickDetail,
  TRACKING_RUN_A,
  trackingExperiment,
  trackingExperimentDetail,
  trackingExperiments,
  trackingModel,
  trackingModels,
  trackingRun,
  trackingRunDetail,
  trackingRuns,
  trackingVersion,
  trackingMetric,
  quickRun,
  quickRuns,
  readRoutes,
  REPORT_A,
  devMetrics,
  evaluationDetail,
  LOOP_A,
  loopDetail,
  loopHypothesis,
  loopItem,
  loopIteration,
  evaluationIntake,
  evaluationIntakes,
  evaluationItem,
  evaluationMetric,
  evaluationReports,
  releases,
  row,
  rowsPage,
  type Routes,
  cardItem,
  caseRun,
  caseRuns,
  dataCards,
  dataManifests,
  doneStep,
  manifestItem,
  explanationItem,
  explanationState,
  activity,
  activityItem,
  activityRecent,
  activityStore,
  inferenceGroup,
  inferenceGroups,
  jobSummary,
  jobSummaryItem,
} from "./testFixtures";

/** What an external anchor may lead to (Y41, Y42): this machine's loopback, its own port, and either a hash path of plain segments (MLflow) or the workflow page of the Temporal UI (a workflow id and, if recorded, a run id). */
const LOOPBACK_ADDRESS =
  /^https?:\/\/(?:127\.0\.0\.1|localhost|\[::1\])(?::[1-9][0-9]{0,4})?\/(?:#\/[A-Za-z0-9._~/-]+|namespaces\/default\/workflows\/(?:pipeline-[a-z]+(?:_demo)?|inference-ij)-[0-9]{10}-[0-9]{10}-[0-9]{9}(?:\/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})?)$/;

const IMG = "<img src=x onerror=window.pwned=1>";
const SCRIPT = "<script>window.pwned=1</script>";
const JS = "javascript:window.pwned=1";
const ATTR = '" onmouseover="window.pwned=1';
const SVG = "<svg onload=window.pwned=1>";

function hostileRow(id: string) {
  return row(id, {
    dimensions: { [IMG]: JS, case: SCRIPT, scope: ATTR },
    values: [
      measured(`${SVG}_metric`, IMG, JS, { note: JS }),
      notMeasured(SCRIPT, "unknown", ATTR),
    ],
  });
}
const SOURCES = [
  { id: IMG, kind: "file", table: SCRIPT, path: JS, digest: ATTR, where: { [SVG]: IMG }, present: true, note: JS },
] as const;

function hostileRoutes(): Routes {
  const hostileMeasure = measured("kill_switch", IMG, JS, { note: SCRIPT });
  return readRoutes({
    "GET /api/me": () => json(200, { ...ME, actor_id: IMG }),
    "GET /api/overview": () =>
      json(200, { ...overview({ running: [hostileRow("row-000000000001")], jobs: [hostileRow("row-000000000002")], requests: [hostileRow("row-000000000003")] }), sources: SOURCES }),
    "GET /api/cases": () => json(200, { ...cases({ truncated: true, truncation_note: IMG }), sources: SOURCES }),
    "GET /api/candidates": () =>
      json(
        200,
        candidates([candidateItem({ model_id: IMG, schema_version: SCRIPT, created_at: JS, registry_model: measured("registry_model", SVG, "model_name") })], {
          truncated: true,
          truncation_note: ATTR,
          sources: SOURCES,
        }),
      ),
    [`GET /api/candidates/${DIGEST_A}`]: () =>
      json(200, { ...candidate(candidateItem({ model_id: IMG, schema_version: SCRIPT, created_at: JS })), sources: SOURCES }),
    "GET /api/releases": () => json(200, { ...releases({ items: [hostileRow("row-000000000004")], routes: [hostileRow("row-000000000005")] }), sources: SOURCES }),
    "GET /api/releases/permits": () => json(200, { ...rowsPage([hostileRow("row-000000000006")]), sources: SOURCES }),
    "GET /api/inference": () => json(200, dashboardRows([hostileRow("row-000000000007")])),
    "GET /api/drift": () => json(200, dashboardRows([hostileRow("row-000000000008")])),
    "GET /api/feedback": () => json(200, dashboardRows([hostileRow("row-000000000009")])),
    "GET /api/review-queue": () => json(200, dashboardRows([hostileRow("row-00000000000a")])),
    "GET /api/ledger/jobs": () => json(200, jobs([hostileRow("row-00000000000b")])),
    "GET /api/ledger/budget": () => json(200, budget({ items: [hostileRow("row-00000000000c")] })),
    "GET /api/kill-switch": () => json(200, { ...killSwitch("set"), set_by: hostileMeasure, since: measured("since", JS, "time") }),
    // the Quick screens (Y31): a column and a class name, a path, the experiment name, a command and a note that are markup
    "GET /api/quick": () =>
      json(200, {
        ...quickRuns([quickRun({ test_value: measured("test_value", 0.5, "score", { note: JS }), reason: null })], { truncated: true, truncation_note: IMG }),
        sources: SOURCES,
      }),
    [`GET /api/quick/${QUICK_RUN_A}`]: () =>
      json(200, {
        ...quickDetail(QUICK_RUN_A, {
          importances: [{ position: 0, column_name: IMG, importance: measured("importance", 0.5, "score", { note: ATTR }) }],
          classes: [{ index: 0, class_name: SCRIPT, support: 1, predicted: 1, true_positive: 1 }],
          run_path: JS,
          report_path: ATTR,
          experiment: SVG,
          commands: [{ kind: "run", command: IMG }],
        }),
        sources: SOURCES,
      }),
    // the Tracking screens (Y32): names, values, a note and an id that are markup or a script address
    // one experiment loop (Y34): every string of the answer that is not a fixed word
    [`GET /api/development/${LOOP_A}`]: () =>
      json(200, {
        ...loopDetail(LOOP_A, {
          summary: loopItem({ loop_id: LOOP_A, stop_reason: IMG as never }),
          model_name: SCRIPT,
          primary_metric: ATTR,
          iterations: [
            loopIteration({
              metric_name: SVG,
              refusal_codes: [IMG as never],
              failure_class: SCRIPT as never,
              workflow_id: JS,
              hypothesis: loopHypothesis({ model_name: IMG, expected_metric: SCRIPT, params: [{ path: ATTR, setting: SVG, withheld: null }], ranges: [{ path: JS, low: null, high: null, choices: [IMG], withheld: null, choices_not_listed: 0 }] }),
              sentences: [{ part: "observation", availability: "marked", text_digest: JS, text_length: 1 }],
              dev_value: measured("loop_dev_value", 0.5, "dev_metric", { note: ATTR }),
            }),
          ],
          search: null,
          search_state: "not_a_search",
        }),
        sources: SOURCES,
      }),
    "GET /api/tracking": () =>
      json(200, {
        ...trackingExperiments([trackingExperiment({ experiment_id: IMG, experiment_name: SCRIPT, quick_run: JS, kind: "other", run_count: measured("run_count", 1, "count", { note: ATTR }) })]),
        sources: SOURCES,
      }),
    "GET /api/tracking/models": () =>
      json(200, trackingModels([trackingModel({ model_name: IMG, versions: [trackingVersion({ model_name: SCRIPT, run_id: JS, aliases: [ATTR], tags: [{ tag_name: SVG, setting: IMG, value_kind: "word" }] })] })])),
    "GET /api/tracking/experiments/1": () => json(200, { ...trackingExperimentDetail(trackingExperiment({ experiment_name: IMG })), sources: SOURCES }),
    "GET /api/tracking/runs": () => json(200, trackingRuns([trackingRun({ run_id: JS, run_name: IMG, experiment_name: SCRIPT })])),
    [`GET /api/tracking/runs/${TRACKING_RUN_A}`]: () =>
      json(200, {
        ...trackingRunDetail({
          item: trackingRun({ run_name: IMG, experiment_name: SCRIPT }),
          experiment: trackingExperiment({ experiment_name: SCRIPT }),
          params: [{ param_name: JS, setting: IMG, value_kind: "word" }],
          tags: [{ tag_name: ATTR, setting: SVG, value_kind: "word" }],
          metrics: [trackingMetric({ metric_name: SCRIPT, latest: measured("metric_value", 0.5, "value", { note: ATTR }) })],
          versions: [trackingVersion({ model_name: IMG })],
        }),
        sources: SOURCES,
      }),
    // the Evaluations screens (Y33): names, codes, digests, ids and notes that are markup or a script address
    "GET /api/evaluations": () =>
      json(200, {
        ...evaluationReports([
          evaluationItem({ candidate: IMG, model_id: SCRIPT, baseline: ATTR, primary_metric: SVG, created_at: JS, primary_value: evaluationMetric({ metric_name: IMG, estimate: measured("estimate", 0.5, "value", { note: ATTR }) }) }),
        ]),
        sources: SOURCES,
      }),
    "GET /api/evaluations/intakes": () => json(200, evaluationIntakes([evaluationIntake({ intake_id: IMG, candidate: SCRIPT, report: JS, evaluator: ATTR, refusal: "other", admitted_at: SVG })])),
    [`GET /api/evaluations/${REPORT_A}`]: () =>
      json(200, {
        ...evaluationDetail({
          item: evaluationItem({ candidate: IMG, model_id: SCRIPT }),
          evaluator: SVG,
          data_manifest_digest: ATTR,
          metrics: [evaluationMetric({ metric_name: SCRIPT })],
          slices: [{ slice_name: JS, verdict: "inconclusive" }],
          intakes: [evaluationIntake({ intake_id: ATTR })],
          permits: [{ permit_id: JS, case: "anomaly_demo", candidate: IMG, issued_at: SCRIPT, refused_fields: [] }],
        }),
        sources: SOURCES,
      }),
    [`GET /api/devmetrics/${DIGEST_A}`]: () =>
      json(200, {
        ...devMetrics({ run_id: JS, items: [{ metric_name: IMG, optimistic: true, recorded: "finite", reading: measured("metric_value", 0.5, SCRIPT, { note: ATTR }) }] }),
        sources: SOURCES,
      }),
    // Data & Reports (Y35): ids, publishers, addresses, digests, paths and times that are markup or a script address
    "GET /api/data/manifests": () =>
      json(200, {
        ...dataManifests([
          manifestItem({
            file_asset_id: IMG, file_asset_id_length: 9, asset_id: SCRIPT, publisher: ATTR, license_name: SVG, source_url: JS, manifest_digest: IMG, file_digest: SCRIPT, created_at: JS, retrieved_at: SVG,
            split_counts: [{ split_name: ATTR, split_name_length: 3, row_count: 1 }], files: [{ file_state: "listed", file_digest: JS, size_bytes: 1 }],
          }),
        ]),
        sources: SOURCES,
      }),
    "GET /api/data/cards": () =>
      json(200, {
        ...dataCards({
          slots: [cardItem({ card_path: IMG, name_digest_prefix: SCRIPT, model_id: ATTR, file_digest: SVG, candidate: JS, modified_at: IMG })],
          local_cards: [cardItem({ place: "local_card", candidate: SCRIPT, candidate_state: "not_found" })],
        }),
        sources: SOURCES,
      }),
    "GET /api/data/runs": () => json(200, { ...caseRuns([caseRun({ steps: [doneStep("setup", { output_digest: JS, updated_at: SVG })] })]), sources: SOURCES }),
    // Activity and the Overview counts (Y37): ids, times, source paths and notes that are markup or a script address
    "GET /api/activity": () =>
      json(200, {
        ...activity([activityItem({ ref: IMG, time: SVG }), activityItem({ ref: JS, link: null })], {
          stores: [activityStore("quick", { run_count: measured("recorded_run_count", 1, SCRIPT, { note: ATTR }) })],
        }),
        sources: SOURCES,
      }),
    "GET /api/activity/recent": () =>
      json(200, { ...activityRecent({ recent_quick: measured("recent_quick_run_count", 1, JS, { note: SVG }), tracking_experiments: measured("mlflow_experiment_count", 1, IMG, { note: SCRIPT }) }), sources: SOURCES }),
    // the Inference supplement (Y36): digests, release ids, backend words and notes that are markup or a script address
    "GET /api/inference/by-candidate": () =>
      json(200, { ...inferenceGroups("candidate", [inferenceGroup({ candidate: IMG, backend: measured("inference_backend", SCRIPT, "backend", { note: JS }) })]), sources: SOURCES }),
    "GET /api/inference/by-release": () =>
      json(200, { ...inferenceGroups("release", [inferenceGroup({ release_id: JS, release_page: "recorded", candidate: SVG, latency_p50: measured("inference_latency_p50", 1, ATTR, { note: IMG }) })]), sources: SOURCES }),
    "GET /api/inference/by-backend": () => json(200, { ...inferenceGroups("backend", [inferenceGroup({ candidate: null, candidate_document: null, backend: measured("inference_backend", IMG, "backend") })]), sources: SOURCES }),
    "GET /api/inference/job-summary": () => json(200, { ...jobSummary([jobSummaryItem({ jobs: measured("summary_jobs", SCRIPT, JS, { note: ATTR }) })]), sources: SOURCES }),
    "GET /api/inference/explanations": () => json(200, { ...explanationState([explanationItem({ candidate: ATTR, explanation: measured("explanation_status", SVG, "status", { note: IMG }) })]), sources: SOURCES }),
  });
}

/** Nothing the API said became markup: no element, handler, link target or style came from it. */
function assertInert(path: string) {
  const w = window as unknown as { pwned?: number };
  expect(w.pwned, path).toBeUndefined();
  for (const tag of ["img", "script", "iframe", "object", "embed", "form", "style", "link", "base"]) {
    expect(document.body.querySelector(tag), `${path}: <${tag}>`).toBeNull();
  }
  // Y16/Y17: the one place an `<svg>` may be is the picture of a chart, drawn by the chart frame (the console's own
  // component, from numbers and escaped text); an `<svg>` anywhere else would be markup that came from somewhere else
  for (const svg of document.body.querySelectorAll("svg")) {
    const own = svg.closest("figure.chart[data-chart]") !== null && svg.classList.contains("chart-svg");
    expect(own, `${path}: an <svg> that is not the picture of a chart`).toBe(true);
  }
  for (const el of document.body.querySelectorAll("*")) {
    for (const attr of el.getAttributeNames()) {
      expect(attr.startsWith("on"), `${path}: ${attr}`).toBe(false);
      expect(attr, `${path}: style attribute`).not.toBe("style");
      expect(["src", "srcdoc", "srcset", "action", "formaction", "poster"], `${path}: ${attr}`).not.toContain(attr);
    }
    const href = el.getAttribute("href");
    if (href !== null) {
      expect(href.startsWith("javascript:")).toBe(false);
      for (const hostile of [IMG, SCRIPT, JS, ATTR, SVG]) expect(href, `${path}: a hostile string in an address`).not.toContain(hostile);
      if (el.hasAttribute("data-external-link")) {
        // Y41: the one external anchor is made by `components/ExternalLink` and by nothing else: a loopback address (this
        // machine's host, its own port, a hash path of plain segments), opened in a new tab that is told nothing of this one
        expect(el.getAttribute("data-external-link"), `${path}: an external link that is not the dedicated component's`).toBe("open");
        expect(el.getAttribute("rel"), `${path}: rel`).toBe("noopener noreferrer");
        expect(el.getAttribute("target"), `${path}: target`).toBe("_blank");
        expect(href, `${path}: not a loopback address`).toMatch(LOOPBACK_ADDRESS);
        continue;
      }
      if (el.closest("nav") === null) {
        // a link outside the navigation is a resource link (Y18): an address of this console built from an id that has the shape
        // of one (an id that has not is text); it is never an address the API wrote
        expect(
          el.hasAttribute("data-resource-kind") || el.hasAttribute("data-list-link") || el.classList.contains("chart-link"),
          `${path}: a link that is not a resource link`,
        ).toBe(true);
        expect(href, `${path}: not an address of this console`).toMatch(/^\/[a-z]/);
        // the two screens addressed by a digest (a candidate; an evaluation report, Y33) have its colon in the address
        const digestAddress = href.startsWith("/models/sha256:") || /^\/evaluations\/sha256:[0-9a-f]{64}(?:\?|$)/.test(href);
        expect(href.includes("//") || href.includes(":") && !digestAddress, `${path}: ${href}`).toBe(false);
      }
    }
  }
}

const PAGES: [string, string][] = [
  ["/", IMG],
  ["/cases", IMG],
  ["/models", IMG],
  [`/models/${DIGEST_A}`, IMG],
  ["/release", IMG],
  ["/inference", IMG],
  ["/monitoring", IMG],
  ["/ledger", IMG],
  ["/quick", IMG],
  [`/quick/${QUICK_RUN_A}`, IMG],
  ["/tracking", IMG],
  ["/tracking/1", IMG],
  [`/tracking/runs/${TRACKING_RUN_A}`, IMG],
  ["/evaluations", IMG],
  [`/evaluations/${REPORT_A}`, IMG],
  ["/data", IMG],
  ["/activity", IMG],
  [`/development/${LOOP_A}`, IMG],
];

describe("every string the API sends is rendered as text", () => {
  it.each(PAGES)("%s: markup, script, javascript: and attribute breakouts stay text", async (path, needle) => {
    const { fetch } = scriptedFetch(hostileRoutes());
    renderApp(createApiClient(fetch), path);
    await waitFor(() => {
      expect(document.body.textContent).toContain(needle);
    });
    // wait for the lists of the page to settle (every request answered)
    await waitFor(() => {
      expect(screen.queryByText(/^Loading/)).toBeNull();
    });
    assertInert(path);
  });

  it("the kill switch banner shows a hostile actor name as text", async () => {
    const { fetch } = scriptedFetch(hostileRoutes());
    renderApp(createApiClient(fetch), "/cases");
    const banner = await screen.findByRole("status", { name: "Kill switch" });
    await waitFor(() => {
      expect(banner.textContent).toContain("Kill switch is SET.");
    });
    expect(banner.textContent).toContain(IMG);
    expect(banner.textContent).toContain(JS);
    assertInert("banner");
  });

  it("each hostile literal appears as text where it was put, and nowhere as an element", async () => {
    const { fetch } = scriptedFetch(hostileRoutes());
    renderApp(createApiClient(fetch), "/ledger");
    await screen.findByRole("table", { name: "Jobs" });
    const text = document.body.textContent;
    for (const hostile of [IMG, SCRIPT, JS, ATTR, SVG]) expect(text, hostile).toContain(hostile);
    assertInert("/ledger");
  });

  it("a copied digest control and titles never use the API string as a link or handler", async () => {
    const { fetch } = scriptedFetch(hostileRoutes());
    renderApp(createApiClient(fetch), "/models");
    await screen.findByRole("table", { name: "Candidates" });
    for (const button of document.querySelectorAll("button")) {
      expect(button.getAttribute("type")).toBe("button");
    }
    assertInert("/models");
  });

  it("the failure to read who operations run as shows a hostile reason as text", async () => {
    const { fetch } = scriptedFetch(readRoutes({ "GET /api/me": () => json(503, { error: "x_y", reasons: [IMG, JS] }) }));
    renderApp(createApiClient(fetch), "/operations");
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain(IMG);
    expect(alert.textContent).toContain(JS);
    assertInert("error");
  });
});
