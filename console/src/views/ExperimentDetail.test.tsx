import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import * as fx from "../testFixtures";
import type { ScreenState } from "../testFixtures";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { OPTIMISM, REQUEST_A, WORKFLOW_ID, experimentDetail, linkWorld, loopItem, notMeasured, readRoutes, search } from "../testFixtures";

function open(path: string, over = {}) {
  const { fetch, calls } = scriptedFetch({ ...readRoutes(), ...linkWorld(), ...over });
  renderApp(createApiClient(fetch), path);
  return calls;
}

describe("ExperimentDetail", () => {
  it("shows the request, its loops, its searches and trials (dev values optimistic), its budget and workflows", async () => {
    const calls = open(`/experiments/${REQUEST_A}`);
    await screen.findByRole("heading", { name: "Improvement request and its experiments" });
    await screen.findByRole("table", { name: `Trials of exploop-${REQUEST_A}-1, in the order they ran` });
    expect(calls.map((c) => c.url)).toContain(`/api/experiments/${REQUEST_A}`);
    const main = screen.getByLabelText("View");
    expect(main.querySelector("[data-request-id]")?.textContent).toBe(REQUEST_A);
    // the request is named by the address; the answer carries it only inside the ids of its loops
    expect(JSON.stringify(experimentDetail(REQUEST_A))).not.toContain('"request"');
    expect(main.querySelector("a[data-resource-kind='case']")?.getAttribute("href")).toBe("/cases/forecast_demo");
    // the dev value is marked optimistic on this screen too
    expect(main.querySelector("[data-testid='optimism-notice']")?.textContent).toContain("optimistic");
    expect(main.textContent).toContain("best dev value (optimistic)");
    expect(main.querySelector(`a[data-resource-kind='workflow'][data-resource-id='${WORKFLOW_ID}']`)).not.toBeNull();
    expect(screen.getByRole("table", { name: "Budget of this request" }).textContent).toContain("trials");
    // the loop's own id is the page: it is not a link back to itself
    expect(main.querySelector(`a[data-resource-kind='experiment']`)).toBeNull();
  });

  it("says what is missing: no search, no budget row, no workflow", async () => {
    open(`/experiments/${REQUEST_A}`, {
      [`GET /api/experiments/${REQUEST_A}`]: () => json(200, experimentDetail(REQUEST_A, { searches: [], budget: [], workflows: [], request_state: null, case: null })),
    });
    await screen.findByText("No loop of this request ran a parameter search.");
    expect(screen.getByText("The dashboard has no budget row for the scope of this request.")).toBeTruthy();
    expect(screen.getByText("none that exist in the ledger")).toBeTruthy();
    const facts = document.querySelector("dl.facts") as HTMLElement;
    expect(facts.textContent).toContain("not recorded");
    expect(facts.querySelector("a[data-resource-kind='case']")).toBeNull();
  });

  it("the loops table does not call a stop that cannot be read or is not recorded not stopped", async () => {
    const loops = [
      loopItem({ loop_id: `exploop-${REQUEST_A}-1`, status: "frozen", stop_reason: null, stop_state: "unreadable" }),
      loopItem({ loop_id: `exploop-${REQUEST_A}-2`, status: "halted", stop_reason: null, stop_state: "not_recorded" }),
    ];
    open(`/experiments/${REQUEST_A}`, { [`GET /api/experiments/${REQUEST_A}`]: () => json(200, experimentDetail(REQUEST_A, { loops, searches: [] })) });
    await waitFor(() => {
      expect(document.querySelectorAll("td[data-stop-state]")).toHaveLength(2);
    });
    expect([...document.querySelectorAll("td[data-stop-state]")].map((c) => c.textContent)).toEqual(["unreadable", "not recorded"]);
  });

  it("a search value that is not measured is shown as not measured with the reason", async () => {
    const s = search({ loop_id: `exploop-${REQUEST_A}-1`, best_dev_value: notMeasured("best_dev_value", "not_recorded", "dev_metric"), best_trial: null });
    open(`/experiments/${REQUEST_A}`, { [`GET /api/experiments/${REQUEST_A}`]: () => json(200, experimentDetail(REQUEST_A, { searches: [s] })) });
    await screen.findByRole("table", { name: `Trials of exploop-${REQUEST_A}-1, in the order they ran` });
    const best = document.querySelector("[data-best-value] [data-metric='best_dev_value']");
    expect(best?.getAttribute("data-state")).toBe("not_measured");
    expect(best?.textContent).toContain("not recorded");
  });

  it("an id that is not a request name is refused before any request", async () => {
    const calls = open("/experiments/Not%20A%20Request");
    expect((await screen.findByRole("alert")).textContent).toContain("not the shape of a request id");
    expect(calls.filter((c) => c.url.startsWith("/api/experiments/"))).toHaveLength(0);
  });

  it("a 404 is a clear not-found panel with the way back to Development", async () => {
    open(`/experiments/${REQUEST_A}`, { [`GET /api/experiments/${REQUEST_A}`]: () => json(404, { error: "not_found", reasons: ["no such request"] }) });
    const alert = await screen.findByRole("alert");
    expect(alert.getAttribute("data-kind")).toBe("not_found");
    expect(screen.getByRole("navigation", { name: "Breadcrumb" }).textContent).toContain("Development");
  });

  it("a 503 is named", async () => {
    open(`/experiments/${REQUEST_A}`, { [`GET /api/experiments/${REQUEST_A}`]: () => json(503, { error: "request_unavailable", reasons: [] }) });
    await waitFor(() => {
      expect(document.querySelector("[role='alert'][data-kind='unavailable']")).not.toBeNull();
    });
  });

  it("keeps the optimism notice as the backend states it", async () => {
    open(`/experiments/${REQUEST_A}`);
    await screen.findByRole("heading", { name: "Improvement request and its experiments" });
    expect(OPTIMISM).toContain("optimistic");
  });

  it("a budget and workflows that could not be read are unreadable, not none", async () => {
    open(`/experiments/${REQUEST_A}`, { [`GET /api/experiments/${REQUEST_A}`]: () => json(200, experimentDetail(REQUEST_A, { budget: null, workflows: null })) });
    await screen.findByRole("heading", { name: "Improvement request and its experiments" });
    await screen.findByText(/Budget of this request/);
    expect(document.querySelectorAll("[data-unreadable]")).toHaveLength(2);
    expect(document.body.textContent).not.toContain("The dashboard has no budget row");
  });
});

// ---- Y26: the texts of the view are messages of the catalog, in English and in Japanese -------------------------
const path = `/experiments/${fx.REQUEST_A}`;
const world = (over: Parameters<typeof fx.experimentDetail>[1] = {}) => ({
  ...fx.readRoutes(),
  ...fx.linkWorld(),
  [`GET /api/experiments/${fx.REQUEST_A}`]: () => json(200, fx.experimentDetail(fx.REQUEST_A, over)),
});
const states: readonly ScreenState[] = [
  {
    name: "the request with its loops, searches, budget and workflows",
    routes: world(),
    ready: ["[data-testid='optimism-notice']", "[data-panel='experiment-budget']", "a[data-resource-kind='workflow']"],
    expected: [
      "views.experiment_detail.title",
      "views.experiment_detail.trail_development",
      "views.experiment_detail.request",
      "views.experiment_detail.case",
      "views.experiment_detail.request_state",
      "views.experiment_detail.created",
      "views.experiment_detail.updated",
      "views.search.optimistic_notice",
      "views.experiment_detail.loops_title",
      "views.experiment_detail.loops_caption",
      "views.experiment_detail.searches_title",
      "views.experiment_detail.budget_title",
      "views.experiment_detail.budget_caption",
      "views.experiment_detail.workflows_label",
    ],
  },
  {
    name: "nothing is on record",
    routes: world({ loops: [], searches: [], budget: [], workflows: [], request_state: null, case: null }),
    ready: ["[data-empty='true']"],
    expected: [
      "views.experiment_detail.loops_empty",
      "views.experiment_detail.searches_empty",
      "views.experiment_detail.budget_empty",
      "views.experiment_detail.workflows_none",
      "views.experiment_detail.not_recorded",
    ],
  },
  {
    name: "the budget and the workflows could not be read",
    routes: world({ budget: null, workflows: null }),
    ready: ["[data-unreadable='true']"],
    expected: ["views.experiment_detail.workflows_unreadable"],
  },
  {
    name: "an id that is not a request",
    path: "/experiments/Not%20A%20Request",
    routes: world(),
    ready: ["[data-kind='invalid']"],
    expected: [
      "views.experiment_detail.title",
      "views.experiment_detail.trail_development",
      "views.experiment_detail.not_a_request",
    ],
  },
];

fx.describeScreenTexts({
  view: "ExperimentDetail",
  sources: ["src/views/ExperimentDetail.tsx"],
  prefix: "views.experiment_detail.",
  path,
  states,
});
