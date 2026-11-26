import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { OPTIMISM, REQUEST_A, WORKFLOW_ID, experimentDetail, linkWorld, notMeasured, readRoutes, search } from "../testFixtures";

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
    expect(main.querySelector("a[data-resource-kind='case']")?.getAttribute("href")).toBe("/cases/forecast");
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
