import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import * as fx from "../testFixtures";
import type { ScreenState } from "../testFixtures";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { dashboardRows, measured, notMeasured, readRoutes, refused, row } from "../testFixtures";

function open(over = {}) {
  const { fetch, calls } = scriptedFetch(readRoutes(over));
  renderApp(createApiClient(fetch), "/monitoring");
  return calls;
}
const panel = (name: string) => screen.getByRole("heading", { name }).closest("section") as HTMLElement;

describe("Monitoring", () => {
  it("shows drift, feedback and the review queue as counts and status", async () => {
    const calls = open();
    await screen.findByRole("table", { name: "Review queue" });
    expect(calls.map((c) => c.url)).toEqual(
      expect.arrayContaining(["/api/drift?limit=50&offset=0", "/api/feedback?limit=50&offset=0", "/api/review-queue?limit=50&offset=0"]),
    );
    expect(panel("Drift").querySelector("[data-metric='verdict']")?.textContent).toContain("no_drift");
    expect(panel("Review queue").querySelector("[data-metric='queued']")?.textContent).toContain("4");
  });

  it("an immature or not-arrived label measure is shown as not measured with its reason, not 0", async () => {
    open();
    await screen.findByRole("table", { name: "Feedback and label quality" });
    const coverage = panel("Feedback and label quality").querySelector("[data-metric='label_coverage']");
    expect(coverage?.getAttribute("data-state")).toBe("not_measured");
    expect(coverage?.textContent).toContain("not arrived");
    expect(coverage?.querySelector(".measure-value")).toBeNull();
  });

  it("says drift does not retrain or promote", async () => {
    open();
    await screen.findByRole("table", { name: "Drift" });
    expect(screen.getByText(/does not retrain or promote anything/)).toBeTruthy();
  });

  it("each section fails on its own: a 503 of drift leaves the review queue", async () => {
    open({ "GET /api/drift": () => json(503, { error: "dashboard_unavailable", reasons: [] }) });
    await waitFor(() => {
      expect(panel("Drift").querySelector("[role='alert'][data-kind='unavailable']")).not.toBeNull();
    });
    expect(await screen.findByRole("table", { name: "Review queue" })).toBeTruthy();
  });

  it("a refused drift row is shown as refused", async () => {
    open({
      "GET /api/drift": () =>
        json(200, dashboardRows([row("row-0000000000e2", { section: "drift", values: [refused("verdict", "integrity_mismatch", "status")] })])),
    });
    await screen.findByRole("table", { name: "Drift" });
    expect(panel("Drift").querySelector("tr[data-refused='true']")).not.toBeNull();
    expect(panel("Drift").textContent).toContain("integrity mismatch");
  });

  it("an empty review queue says no rows, an unreadable one is not shown as empty", async () => {
    open({
      "GET /api/review-queue": () => json(200, dashboardRows([])),
      "GET /api/feedback": () =>
        json(200, dashboardRows([row("row-0000000000e3", { values: [measured("n", 1), notMeasured("m", "immature")] })])),
    });
    await screen.findByRole("table", { name: "Feedback and label quality" });
    expect(panel("Review queue").textContent).toContain("No rows on this page.");
  });
});

// ---- Y26: the texts of the view are messages of the catalog, in English and in Japanese -------------------------
const states: readonly ScreenState[] = [
  {
    name: "drift, feedback and the review queue",
    routes: fx.readRoutes(),
    ready: ["table.rows"],
    expected: [
      "views.monitoring.title",
      "views.monitoring.hint",
      "views.monitoring.drift",
      "views.monitoring.feedback",
      "views.monitoring.review",
    ],
  },
];

fx.describeScreenTexts({
  view: "Monitoring",
  sources: ["src/views/Monitoring.tsx"],
  prefix: "views.monitoring.",
  path: "/monitoring",
  states,
});
