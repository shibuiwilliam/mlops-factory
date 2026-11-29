import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import * as fx from "../testFixtures";
import type { Routes, ScreenState } from "../testFixtures";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { describeFindings, scanFiles } from "../i18n/scan";
import {
  QUICK_RUN_A,
  TRACKING_RUN_A,
  TRACKING_RUN_B,
  quickExperiment,
  readRoutes,
  trackingExperiment,
  trackingExperimentDetail,
  trackingRuns,
  trackingRun,
  unreadableExperiment,
} from "../testFixtures";

const detail = (item = trackingExperiment()): Routes => ({
  "GET /api/tracking/experiments/1": () => json(200, trackingExperimentDetail(item)),
  "GET /api/tracking/runs": () => json(200, trackingRuns()),
});
function open(over: Routes = detail(), path = "/tracking/1") {
  const { fetch, calls } = scriptedFetch(readRoutes(over));
  renderApp(createApiClient(fetch), path);
  return calls;
}
const view = () => screen.getByLabelText("View");
const runs = () => screen.findByRole("table", { name: "MLflow runs, newest start first" });

describe("MLflow experiment", () => {
  it("reads the experiment by its id and its runs filtered to it, and links every run", async () => {
    const calls = open();
    const table = await runs();
    expect(calls.map((c) => c.url)).toContain("/api/tracking/experiments/1");
    expect(calls.map((c) => c.url)).toContain("/api/tracking/runs?limit=50&offset=0&experiment=1");
    const first = table.querySelector(`tr[data-run='${TRACKING_RUN_A}']`) as HTMLElement;
    expect(first.querySelector("a[data-resource-kind='tracking_run']")?.getAttribute("href")).toBe(`/tracking/runs/${TRACKING_RUN_A}`);
    expect(first.querySelector(".badge")?.getAttribute("data-status")).toBe("finished");
    const second = table.querySelector(`tr[data-run='${TRACKING_RUN_B}']`) as HTMLElement;
    // a time the store does not hold is said, never 1970
    expect(second.querySelector("td:nth-child(5)")?.textContent).toBe("not recorded");
    expect(second.textContent).toContain("text-sha256:fedcba9876543210");
    expect(view().textContent).not.toContain("1970");
    const crumbs = screen.getByRole("navigation", { name: /breadcrumb|path/i });
    expect(within(crumbs).getByRole("link", { name: "Tracking" }).getAttribute("href")).toBe("/tracking");
  });

  it("a quick experiment links to its quick run's own screen", async () => {
    open(detail(quickExperiment({ experiment_id: "1" })));
    await runs();
    const link = view().querySelector("dl a[data-resource-kind='quick']") as HTMLElement;
    expect(link.getAttribute("href")).toBe(`/quick/${QUICK_RUN_A}`);
  });

  it("a row whose name cannot be read still lists the runs of its id", async () => {
    const calls = open(detail(unreadableExperiment({ experiment_id: "1" })));
    await runs();
    expect(view().querySelector("[data-unreadable='true']")?.textContent).toContain("could not be read in full");
    expect(calls.map((c) => c.url)).toContain("/api/tracking/runs?limit=50&offset=0&experiment=1");
  });

  it("an experiment whose id cannot be read says so and asks for no runs", async () => {
    const calls = open(detail(unreadableExperiment()));
    await screen.findByText("This stored experiment row could not be read in full.");
    expect(view().querySelector("[data-metric='run_count']")?.getAttribute("data-state")).toBe("refused");
    expect(calls.some((c) => c.url.startsWith("/api/tracking/runs"))).toBe(false);
  });

  it("an experiment with no run says so; runs that cannot be read are an unreadable panel", async () => {
    open({ ...detail(), "GET /api/tracking/runs": () => json(200, trackingRuns([])) });
    await screen.findByText("This experiment has no run.");
    open({ ...detail(), "GET /api/tracking/runs": () => json(200, trackingRuns(null)) });
    await screen.findByText("Unreadable: the runs of this experiment");
  });

  it("refuses an id of the wrong shape without a request", async () => {
    const calls = open(detail(), "/tracking/runs");
    await screen.findByRole("alert");
    expect(calls.some((c) => c.url.startsWith("/api/tracking/experiments"))).toBe(false);
  });

  it("an experiment that is not there is a not-found panel, and a store that cannot be read a 503", async () => {
    open({ "GET /api/tracking/experiments/9": () => json(404, { error: "not_found", reasons: ["no such mlflow_experiment"] }) }, "/tracking/9");
    await waitFor(() => {
      expect(view().querySelector("[data-kind='not_found']")).not.toBeNull();
    });
    open({ "GET /api/tracking/experiments/1": () => json(503, { error: "mlflow_experiment_unavailable", reasons: ["the mlflow_experiment could not be read"] }) });
    await waitFor(() => {
      expect(screen.getAllByLabelText("View").at(-1)?.querySelector("[role='alert']")).not.toBeNull();
    });
  });

  it("says there is no chart and why", async () => {
    open();
    await runs();
    expect(view().querySelector("[data-not-charted='TrackingExperiment']")?.textContent).toContain("No chart here");
  });
});

// ---- Y32: the texts of the view are messages of the catalog, in English and in Japanese -------------------------
const states: readonly ScreenState[] = [
  {
    name: "an experiment with its runs",
    routes: readRoutes(detail()),
    ready: ["table[data-tracking-runs]"],
    expected: [
      "views.tracking_experiment.title",
      "views.tracking_experiment.trail_tracking",
      "views.tracking_experiment.experiment_id",
      "views.tracking_experiment.experiment_name",
      "views.tracking_experiment.kind",
      "views.tracking_experiment.lifecycle",
      "views.tracking_experiment.run_count",
      "views.tracking_experiment.deleted_run_count",
      "views.tracking_experiment.created",
      "views.tracking_experiment.updated",
      "views.tracking_experiment.runs_title",
      "views.tracking_experiment.pager_title",
    ],
  },
  {
    name: "no run",
    routes: readRoutes({ ...detail(), "GET /api/tracking/runs": () => json(200, trackingRuns([])) }),
    ready: ["[data-panel='tracking-experiment-runs'] [data-empty]"],
    expected: ["views.tracking_experiment.runs_empty"],
  },
  {
    name: "runs that cannot be read",
    routes: readRoutes({ ...detail(), "GET /api/tracking/runs": () => json(200, trackingRuns(null)) }),
    ready: ["[data-unreadable='true']"],
    expected: ["views.tracking_experiment.runs_unreadable_what"],
  },
  {
    name: "a row that cannot be read",
    routes: readRoutes(detail(unreadableExperiment())),
    ready: ["[data-unreadable='true']"],
    expected: ["views.tracking_experiment.unreadable"],
  },
  {
    name: "an address that is not an experiment id",
    path: "/tracking/abc",
    routes: readRoutes({ "GET /api/tracking/runs": () => json(200, trackingRuns([trackingRun()])) }),
    ready: ["[data-kind='invalid']"],
    expected: ["views.tracking_experiment.not_an_experiment"],
  },
];

fx.describeScreenTexts({
  view: "TrackingExperiment",
  sources: ["src/views/TrackingExperiment.tsx"],
  prefix: "views.tracking_experiment.",
  path: "/tracking/1",
  states,
  notRendered: { "views.tracking_experiment.runs_loading": "shown only while the read is pending, which no settled state keeps on the page" },
});

describe("MLflow experiment texts are in the catalog (Y32)", () => {
  it("the source holds no written text", () => {
    expect(describeFindings(scanFiles(["src/views/TrackingExperiment.tsx"]))).toBe("");
  });
});
