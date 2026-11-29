import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import * as fx from "../testFixtures";
import type { Routes, ScreenState } from "../testFixtures";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { describeFindings, scanFiles } from "../i18n/scan";
import {
  DIGEST_A,
  QUICK_RUN_A,
  TRACKING_RUN_A,
  TRACKING_RUN_Q,
  quickTrackingRunDetail,
  readRoutes,
  trackingMetric,
  trackingRun,
  trackingRunDetail,
  trackingSeries,
} from "../testFixtures";

const answer = (body: object, run = TRACKING_RUN_A): Routes => ({ [`GET /api/tracking/runs/${run}`]: () => json(200, body) });
function open(over: Routes = answer(trackingRunDetail()), path = `/tracking/runs/${TRACKING_RUN_A}`) {
  const { fetch, calls } = scriptedFetch(readRoutes(over));
  renderApp(createApiClient(fetch), path);
  return calls;
}
const view = () => screen.getByLabelText("View");
const metrics = () => screen.findByRole("table", { name: "Latest value of each metric" });
const metric = (name: string) => view().querySelector(`tr[data-metric-name='${name}']`) as HTMLElement;

describe("MLflow run", () => {
  it("reads the run by its id only and links its experiment", async () => {
    const calls = open();
    await metrics();
    expect(calls.map((c) => c.url)).toContain(`/api/tracking/runs/${TRACKING_RUN_A}`);
    expect(view().querySelector("dl a[data-resource-kind='tracking_experiment']")?.getAttribute("href")).toBe("/tracking/1");
    expect(view().querySelector("[data-run-id]")?.textContent).toBe(TRACKING_RUN_A);
  });

  it("rounds a metric with the exact value kept, and marks dev values optimistic", async () => {
    open();
    await metrics();
    const row = metric("dev.average_precision");
    const num = row.querySelector(".num") as HTMLElement;
    expect(num.textContent).toBe("0.812");
    expect(num.getAttribute("data-raw")).toBe("0.8123456");
    expect(row.querySelector("[data-optimistic]")?.textContent).toContain("optimistic");
    expect(metric("fit.last_batch_loss").querySelector("[data-optimistic]")).toBeNull();
  });

  it("shows an infinite value as not measured with how it was recorded, never as a number or 0", async () => {
    open();
    await metrics();
    const row = metric("dev.recall_at_alert_rate");
    expect(row.querySelector("[data-metric='metric_value']")?.getAttribute("data-state")).toBe("not_measured");
    expect(row.querySelector("[data-recorded='positive_infinity']")?.textContent).toContain("positive infinity");
    expect(row.querySelector("td:nth-child(2) .measure-value")).toBeNull();
  });

  it("lists the history only for two or more points; a single point is not called a trend", async () => {
    open();
    await metrics();
    expect(view().querySelector("[data-history='dev.average_precision']")).toBeNull();
    const history = view().querySelector("[data-history='fit.last_batch_loss']") as HTMLElement;
    const points = history.querySelectorAll("tr[data-point]");
    expect(points).toHaveLength(3);
    expect(points[1]?.querySelector("[data-recorded='nan']")?.textContent).toContain("not a number");
    expect(points[1]?.querySelector("[data-metric='metric_value']")?.getAttribute("data-state")).toBe("not_measured");
    expect(points[1]?.querySelector("td:nth-child(2)")?.textContent).toBe("not recorded");
    expect(view().textContent).not.toMatch(/trend/i);
  });

  it("names every metric whose points are not shown, with why: left out is not unreadable", async () => {
    const many = { point_count: fx.measured("point_count", 400), points_more: true };
    open(
      answer(
        trackingRunDetail({
          metrics: [
            trackingMetric(),
            trackingMetric({ ...many, metric_name: "dev.f1", points_state: "over_budget" }),
            trackingMetric({ metric_name: "dev.mae", points_state: "unreadable", points_more: false, point_count: fx.refused("point_count", "unreadable", "count") }),
            trackingMetric({ ...many, metric_name: "dev.rmse", points_state: "unreadable" }),
          ],
        }),
      ),
    );
    await metrics();
    const reason = (name: string) => view().querySelector(`li[data-history='${name}']`);
    expect(reason("dev.f1")?.getAttribute("data-points-state")).toBe("over_budget");
    expect(reason("dev.f1")?.textContent).toContain("not listed: the limit of points in one answer is used up");
    for (const name of ["dev.mae", "dev.rmse"]) {
      expect(reason(name)?.getAttribute("data-points-state"), name).toBe("unreadable");
      expect(reason(name)?.textContent, name).toContain("unreadable: the recorded points could not be read");
    }
    expect(reason("dev.average_precision")).toBeNull(); // one point: nothing is missing
    expect(view().querySelector("section[data-history]")).toBeNull(); // no empty table of points
  });

  it("says nothing about missing points when none are missing", async () => {
    open();
    await metrics();
    expect(view().querySelector("[data-histories-missing]")).toBeNull();
  });

  it("shows parameter values by their kind: a tiny number exactly, a digest short, a withheld value as a marker", async () => {
    open();
    await metrics();
    const param = (name: string) => view().querySelector(`tr[data-param='${name}']`) as HTMLElement;
    expect(param("hp.learning_rate").querySelector("td")?.textContent).toBe("1e-5"); // exact, never rounded to <0.001
    expect(param("code_digest").querySelector("[data-digest]")?.getAttribute("data-digest")).toBe(DIGEST_A);
    expect(param("training_cutoff").getAttribute("data-value-kind")).toBe("withheld");
    expect(param("training_cutoff").querySelector("[data-digest]")?.getAttribute("data-digest")).toBe("text-sha256:0123456789abcdef");
    expect(param("seed").textContent).toContain("unreadable");
    expect(view().querySelector("[data-hidden='hidden_params']")?.textContent).toContain("2");
    expect(view().querySelector("[data-hidden='hidden_tags']")?.textContent).toContain("1");
  });

  it("a quick run says dev only and links back to the Quick detail", async () => {
    open(answer(quickTrackingRunDetail(), TRACKING_RUN_Q), `/tracking/runs/${TRACKING_RUN_Q}`);
    await metrics();
    const note = view().querySelector("[data-quick-dev-only]") as HTMLElement;
    expect(note.textContent).toContain("dev only");
    expect(note.querySelector("a[data-resource-kind='quick']")?.getAttribute("href")).toBe(`/quick/${QUICK_RUN_A}`);
    expect(view().textContent).not.toMatch(/合格|配備可|因果|\bpass(ed)?\b|deployable|causal/i);
  });

  it("lists that cannot be read are said so, never as empty", async () => {
    open(answer(trackingRunDetail({ params: null, tags: null, metrics: null, versions: null, hidden_params: fx.refused("hidden_params", "unreadable") })));
    await screen.findByText(/Unreadable|could not be read/, { selector: "[data-panel='tracking-params'] p" });
    for (const id of ["tracking-params", "tracking-tags", "tracking-metrics", "tracking-run-versions"]) {
      expect(view().querySelector(`[data-panel='${id}'] [data-unreadable]`), id).not.toBeNull();
      expect(view().querySelector(`[data-panel='${id}'] [data-empty]`), id).toBeNull();
    }
  });

  it("offers nothing that writes", async () => {
    open();
    await metrics();
    expect(view().querySelector("form, input, button.danger")).toBeNull();
  });

  it("refuses an id of the wrong shape without a request, and a missing run is a not-found panel", async () => {
    const calls = open(answer(trackingRunDetail()), "/tracking/runs/xyz");
    await screen.findByRole("alert");
    expect(calls.some((c) => c.url.startsWith("/api/tracking/runs/"))).toBe(false);
    const other = "f".repeat(32);
    open({ [`GET /api/tracking/runs/${other}`]: () => json(404, { error: "not_found", reasons: ["no such mlflow_run"] }) }, `/tracking/runs/${other}`);
    await waitFor(() => {
      expect(document.querySelector("[data-kind='not_found']")).not.toBeNull();
    });
  });

  it("names a 503", async () => {
    open({ [`GET /api/tracking/runs/${TRACKING_RUN_A}`]: () => json(503, { error: "mlflow_run_unavailable", reasons: ["the mlflow_run could not be read"] }) });
    await waitFor(() => {
      expect(view().querySelector("[role='alert']")).not.toBeNull();
    });
    expect(view().querySelector("table")).toBeNull();
  });
});

// ---- Y32: the texts of the view are messages of the catalog, in English and in Japanese -------------------------
const everything = trackingRunDetail({
  metrics: [
    trackingMetric(),
    trackingSeries({ points_more: true }),
    trackingMetric({ metric_name: "dev.f1", recorded: "nan", latest: fx.notMeasured("metric_value", "unknown", "dev_metric") }),
    trackingMetric({ metric_name: "dev.mae", recorded: "positive_infinity", latest: fx.notMeasured("metric_value", "unknown", "dev_metric") }),
    trackingMetric({ metric_name: "dev.rmse", recorded: "negative_infinity", latest: fx.notMeasured("metric_value", "unknown", "dev_metric") }),
    trackingMetric({ metric_name: "dev.accuracy", recorded: "unreadable", latest: fx.refused("metric_value", "unreadable", "dev_metric") }),
    trackingMetric({ metric_name: "dev.macro_f1", points_state: "over_budget", points_more: true, point_count: fx.measured("point_count", 400) }),
    trackingMetric({ metric_name: "dev.spam_recall", points_state: "unreadable", points_more: true, point_count: fx.measured("point_count", 400) }),
  ],
  metrics_more: true,
  params_more: true,
  tags_more: true,
  versions_more: true,
});
const states: readonly ScreenState[] = [
  {
    name: "a run with every kind of value and cut lists",
    routes: readRoutes(answer(everything)),
    ready: ["table[data-tracking-metrics]", "[data-history]"],
    expected: [
      "views.tracking_run.title",
      "views.tracking_run.trail_tracking",
      "views.tracking_run.run_id",
      "views.tracking_run.run_name",
      "views.tracking_run.experiment",
      "views.tracking_run.state",
      "views.tracking_run.lifecycle",
      "views.tracking_run.started",
      "views.tracking_run.ended",
      "views.tracking_run.optimistic",
      "views.tracking_run.col_name",
      "views.tracking_run.col_value",
      "views.tracking_run.col_kind",
      "views.tracking_run.metrics.title",
      "views.tracking_run.metrics.caption",
      "views.tracking_run.metrics.col_name",
      "views.tracking_run.metrics.col_latest",
      "views.tracking_run.metrics.col_points",
      "views.tracking_run.metrics.more",
      "views.tracking_run.recorded.nan",
      "views.tracking_run.recorded.positive_infinity",
      "views.tracking_run.recorded.negative_infinity",
      "views.tracking_run.recorded.unreadable",
      "views.tracking_run.history.caption",
      "views.tracking_run.history.col_step",
      "views.tracking_run.history.col_time",
      "views.tracking_run.history.col_value",
      "views.tracking_run.history.more",
      "views.tracking_run.history.missing_title",
      "views.tracking_run.history.over_budget",
      "views.tracking_run.history.unreadable",
      "views.tracking_run.params.title",
      "views.tracking_run.params.caption",
      "views.tracking_run.params.more",
      "views.tracking_run.tags.title",
      "views.tracking_run.tags.caption",
      "views.tracking_run.tags.more",
      "views.tracking_run.versions.title",
      "views.tracking_run.versions.caption",
      "views.tracking_run.versions.more",
    ],
  },
  {
    name: "a quick run",
    path: `/tracking/runs/${TRACKING_RUN_Q}`,
    routes: readRoutes(answer(quickTrackingRunDetail(), TRACKING_RUN_Q)),
    ready: ["[data-quick-dev-only]"],
    expected: ["views.tracking_run.quick_dev_only"],
  },
  {
    name: "a run with nothing listed and a row that cannot be read",
    routes: readRoutes(answer(trackingRunDetail({ item: trackingRun({ integrity: "unreadable", experiment_id: null }), params: [], tags: [], metrics: [], versions: [] }))),
    ready: ["[data-panel='tracking-metrics'] [data-empty]"],
    expected: [
      "views.tracking_run.unreadable",
      "views.tracking_run.metrics.empty",
      "views.tracking_run.params.empty",
      "views.tracking_run.tags.empty",
      "views.tracking_run.versions.empty",
    ],
  },
  {
    name: "an address that is not a run id",
    path: "/tracking/runs/xyz",
    routes: readRoutes(),
    ready: ["[data-kind='invalid']"],
    expected: ["views.tracking_run.not_a_run"],
  },
];

fx.describeScreenTexts({
  view: "TrackingRun",
  sources: ["src/views/TrackingRun.tsx"],
  prefix: "views.tracking_run.",
  path: `/tracking/runs/${TRACKING_RUN_A}`,
  states,
  notRendered: { "views.tracking_run.hidden": "filled with the title of one of the lists above; its sentence is checked by name in this file" },
});

describe("MLflow run texts are in the catalog (Y32)", () => {
  it("the source holds no written text", () => {
    expect(describeFindings(scanFiles(["src/views/TrackingRun.tsx"]))).toBe("");
  });

  it("says how many names are not shown, for each list", async () => {
    open();
    await metrics();
    expect(view().querySelector("[data-hidden='hidden_params']")?.textContent).toContain("Stored names not on the console's list, counted and not shown (Parameters):");
  });
});
