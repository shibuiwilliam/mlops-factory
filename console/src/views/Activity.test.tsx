import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { describeFindings, scanFiles } from "../i18n/scan";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { activity, activityItem, activityRecent, activityStore, measured, notMeasured, readRoutes } from "../testFixtures";

function open(over = {}, path = "/activity") {
  const { fetch, calls } = scriptedFetch(readRoutes(over));
  renderApp(createApiClient(fetch), path);
  return calls;
}
const view = () => screen.getByLabelText("View");
const one = (selector: string) => view().querySelector(selector) as HTMLElement;
const all = (selector: string) => Array.from(view().querySelectorAll<HTMLElement>(selector));
const series = () => screen.findByRole("table", { name: /Runs of every kind, newest first/ });

describe("Activity", () => {
  it("lists every kind in the order of the answer, each with a typed link to its detail screen", async () => {
    const calls = open();
    await series();
    expect(calls.map((c) => c.url)).toContain("/api/activity?limit=50&offset=0");
    expect(all("table[data-activity] tbody tr").map((r) => r.getAttribute("data-kind"))).toEqual(["quick", "pipeline", "tuning", "experiment_loop", "batch", "async_job", "case_run", "acceptance"]);
    const link = (kind: string) => one(`table[data-activity] tr[data-kind='${kind}'] a[data-resource-kind]:not([data-resource-kind='case'])`);
    expect(link("quick").getAttribute("href")).toBe("/quick/20261120-3b9f0e2a-6c1d-4f4e-9a57-0d8c2b1e7a10");
    expect(link("pipeline").getAttribute("href")).toBe("/pipelines/pipeline-fraud_demo-0000000007-0000000007-000000007");
    expect(link("tuning").getAttribute("href")).toBe("/development/exploop-req-forecast-1");
    expect(link("batch").getAttribute("href")).toBe(`/jobs/bj-${"a".repeat(16)}`);
    expect(link("async_job").getAttribute("href")).toBe("/jobs/ij-0000000001-0000000001-000000001");
    expect(link("case_run").getAttribute("href")).toBe("/jobs/job-0123456789abcdef");
    // an intake row with no report has no screen: its id is text, with the reason
    const intake = one("table[data-activity] tr[data-kind='acceptance'] [data-no-detail]");
    expect(intake.textContent).toBe("eval-0123456789abcdef (no report recorded: no detail screen)");
  });

  it("links an acceptance row to its report", async () => {
    const report = `sha256:${"c".repeat(64)}`;
    open({ "GET /api/activity": () => json(200, activity([activityItem({ kind: "acceptance", run_state: "completed", ref: report, link: "evaluation" })])) });
    await series();
    expect(one("tr[data-kind='acceptance'] a[data-resource-kind='evaluation']").getAttribute("href")).toBe(`/evaluations/${report}`);
  });

  it("says a missing time, a loop of unknown search and a run of no case in words, never a made-up value", async () => {
    open();
    await series();
    const loop = one("table[data-activity] tr[data-kind='experiment_loop']");
    expect(loop.textContent).toContain("no usable time");
    expect(loop.querySelector("[data-search-unknown]")?.textContent).toBe("whether it searches parameters cannot be read");
    expect(loop.textContent).toContain("unreadable");
    expect(one("table[data-activity] tr[data-kind='quick']").textContent).toContain("belongs to no case");
    expect(one("[data-untimed]").textContent).toContain("1");
  });

  it("shows a source that was not read as not read, never as 0, and does not call the series empty", async () => {
    const unread = activityStore("batch", { store: "refused", problem: "linked_file", run_count: notMeasured("recorded_run_count", "unavailable"), listed_count: null, cut_count: null, unreadable_count: null });
    open({ "GET /api/activity": () => json(200, activity([], { complete: false, total: notMeasured("total", "unavailable"), stores: [unread] })) });
    await screen.findByRole("table", { name: "What was read of each source" });
    const row = one("tr[data-origin='batch']");
    expect(row.textContent).toContain("refused: not read");
    expect(row.textContent).toContain("the file has a second name (a hard link)");
    for (const cell of ["listed", "cut", "unreadable"]) expect(row.querySelector(`[data-cell='${cell}']`)?.textContent).toBe("not read");
    expect(row.querySelector("[data-cell='recorded']")?.textContent).toContain("not measured");
    expect(row.querySelector("[data-cell='recorded']")?.textContent).not.toContain("0");
    expect(one("[data-incomplete]")).not.toBeNull();
    expect(one("[data-empty-unknown]")).not.toBeNull();
    expect(one("[data-empty]")).toBeNull();
  });

  it("says that nothing is recorded only when every source was read and records nothing", async () => {
    open({ "GET /api/activity": () => json(200, activity([], { total: measured("total", 0) })) });
    await screen.findByText("No run is recorded in this factory.");
    expect(one("[data-incomplete]")).toBeNull();
    expect(one("[data-empty-unknown]")).toBeNull();
  });

  it("shows no list at all when no source can be read", async () => {
    open({ "GET /api/activity": () => json(200, activity(null)) });
    await screen.findByRole("table", { name: "What was read of each source" });
    expect(one("[data-panel='activity-series'] [data-unreadable]")).not.toBeNull();
    expect(one("table[data-activity]")).toBeNull();
    expect(one("[data-empty]")).toBeNull();
  });

  it("says how many runs of a cut source are not listed, with the bound", async () => {
    const cut = activityStore("batch", { run_count: measured("recorded_run_count", 2005), listed_count: 2000, cut_count: 5 });
    open({ "GET /api/activity": () => json(200, activity([activityItem()], { complete: false, total: notMeasured("total", "unavailable"), listed_count: 2000, stores: [cut] })) });
    await series();
    const cell = within(one("tr[data-origin='batch']"));
    expect(cell.getByText("2005")).not.toBeNull();
    expect(one("tr[data-origin='batch'] [data-cell='cut']").textContent).toContain("5");
    expect(one("tr[data-origin='batch'] [data-cell='cut']").textContent).toContain("at most 2000");
    expect(one("[data-incomplete]")).not.toBeNull();
  });

  it("says that what is not listed is not counted for a source that was read and cannot be counted", async () => {
    const uncounted = activityStore("pipeline", { run_count: notMeasured("recorded_run_count", "unavailable"), cut_count: null });
    open({ "GET /api/activity": () => json(200, activity([activityItem()], { complete: false, total: notMeasured("total", "unavailable"), stores: [uncounted] })) });
    await series();
    expect(one("tr[data-origin='pipeline'] [data-cell='cut']").textContent).toBe("not counted");
    expect(one("tr[data-origin='pipeline'] [data-cell='listed']").textContent).toBe("1");
    expect(one("[data-incomplete]")).not.toBeNull();
  });

  it("a page past the end says so and not that nothing is recorded", async () => {
    open({ "GET /api/activity": () => json(200, activity([], { total: measured("total", 3), listed_count: 3, offset: 50 })) }, "/activity?offset=50");
    await screen.findByText("This page starts after the last listed run.");
    expect(one("[data-empty]")).toBeNull();
  });

  it("shows an error with a retry when the answer is 503, and no table", async () => {
    open({ "GET /api/activity": () => json(503, { error: "activity_unavailable", reasons: ["the activity could not be read"] }) });
    await screen.findByRole("alert");
    expect(view().textContent).toContain("the activity could not be read");
    expect(view().querySelector("table")).toBeNull();
    expect(view().textContent).not.toContain("No run is recorded");
  });

  it("offers no operation: the only buttons page the list or explain a word", async () => {
    open();
    await series();
    for (const button of all("button")) {
      expect(button.closest(".pager, .sources") !== null || button.className.includes("chip") || button.className.includes("copy"), button.outerHTML).toBe(true);
    }
    expect(view().querySelector("form")).toBeNull();
  });

  it("writes no text into the source", () => {
    expect(describeFindings(scanFiles(["src/views/Activity.tsx", "src/views/RecentActivity.tsx"]))).toBe("");
  });
});

describe("Overview: recent runs and experiments", () => {
  const panel = () => one("[data-panel='overview-activity']");
  const ready = () =>
    waitFor(() => {
      expect(panel().querySelector("[data-metric='recent_quick_run_count']")).not.toBeNull();
    });

  it("shows the two counts", async () => {
    const calls = open({}, "/");
    await ready();
    expect(calls.map((c) => c.url)).toContain("/api/activity/recent");
    expect(panel().querySelector("[data-metric='recent_quick_run_count']")?.textContent).toContain("2");
    expect(panel().querySelector("[data-metric='mlflow_experiment_count']")?.textContent).toContain("3");
    expect(panel().querySelector("[data-recent-store]")).toBeNull();
  });

  it("shows a count that cannot be measured as not measured with its reason, never as 0", async () => {
    const answer = activityRecent({
      quick_store: "refused",
      recent_quick: notMeasured("recent_quick_run_count", "unavailable"),
      tracking_store: "missing",
      tracking_experiments: notMeasured("mlflow_experiment_count", "unavailable"),
    });
    open({ "GET /api/activity/recent": () => json(200, answer) }, "/");
    await ready();
    for (const metric of ["recent_quick_run_count", "mlflow_experiment_count"]) {
      const shown = panel().querySelector(`[data-metric='${metric}']`)?.textContent ?? "";
      expect(shown).toContain("not measured");
      expect(shown).not.toContain("0");
    }
    expect(panel().querySelector("[data-recent-store='quick']")?.textContent).toBe("The quick run directory is not read: the count is not known.");
    expect(panel().querySelector("[data-recent-store='tracking']")?.textContent).toBe("The MLflow store does not exist: nothing was recorded there.");
  });

  it("says a store that is not there, and that it is still loading", async () => {
    const answer = activityRecent({ quick_store: "missing", recent_quick: measured("recent_quick_run_count", 0), tracking_store: "unreadable", tracking_experiments: notMeasured("mlflow_experiment_count", "unavailable") });
    open({ "GET /api/activity/recent": () => json(200, answer) }, "/");
    await ready();
    expect(panel().querySelector("[data-recent-store='quick']")?.textContent).toBe("No quick run directory exists: no quick run is recorded.");
    expect(panel().querySelector("[data-recent-store='tracking']")?.textContent).toBe("The MLflow store is not read: the count is not known.");
  });

  it("keeps the rest of the Overview when the counts answer 503", async () => {
    open({ "GET /api/activity/recent": () => json(503, { error: "activity_unavailable", reasons: ["the activity could not be read"] }) }, "/");
    await waitFor(() => {
      expect(panel().textContent).toContain("the activity could not be read");
    });
    expect(view().textContent).toContain("Running processes");
    expect(panel().querySelector("[data-metric]")).toBeNull();
  });
});
