import { fireEvent, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import * as fx from "../testFixtures";
import type { ScreenState } from "../testFixtures";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { loopItem, loops, measured, notMeasured, readRoutes } from "../testFixtures";

function open(over = {}, path = "/development") {
  const { fetch, calls } = scriptedFetch(readRoutes(over));
  renderApp(createApiClient(fetch), path);
  return calls;
}

const dev = loopItem({
  loop_id: "devloop-Y05-1",
  kind: "development",
  case: null,
  status: "waiting_human",
  stop_reason: "same_failure_twice",
  trials: notMeasured("trials", "not_applicable"),
  hypotheses: notMeasured("hypotheses", "not_applicable"),
  attempts: measured("attempts", 2),
  fixes: measured("fixes", 1),
  stagnation: notMeasured("stagnation", "not_applicable"),
  incumbent_trial: null,
  searched: false,
});

describe("Development", () => {
  it("lists experiment and development loops with state, counts and stop reason", async () => {
    open({ "GET /api/development": () => json(200, loops([loopItem(), dev])) });
    const table = await screen.findByRole("table", { name: "Loops, newest first" });
    const rows = [...table.querySelectorAll("tbody tr")] as HTMLElement[];
    expect(rows.map((r) => r.getAttribute("data-loop-kind"))).toEqual(["experiment", "development"]);
    expect(rows[0]?.textContent).toContain("exploop-req-forecast-1");
    // the experiment loop opens its own screen (Y34) and its improvement request's; a development loop opens neither
    expect(rows[0]?.querySelector("a[data-resource-kind='loop']")?.getAttribute("href")).toBe("/development/exploop-req-forecast-1");
    expect(rows[0]?.querySelector("a[data-resource-kind='experiment']")?.getAttribute("href")).toBe("/experiments/req-forecast");
    expect(rows[1]?.querySelector("a[data-resource-kind='loop'], a[data-resource-kind='experiment']")).toBeNull();
    expect(rows[0]?.textContent).toContain("with a parameter search");
    expect(rows[0]?.textContent).toContain("trial cap");
    expect(rows[0]?.querySelector("[data-metric='trials'] .measure-value")?.textContent).toBe("3");
    expect(rows[0]?.textContent).toContain("incumbent: trial 3");
    expect(rows[1]?.textContent).toContain("devloop-Y05-1");
    expect(rows[1]?.textContent).toContain("same failure twice");
    expect(rows[1]?.querySelector("[data-metric='fixes'] .measure-value")?.textContent).toBe("1");
  });

  it("says that a case filter hides the development loops", async () => {
    open();
    await screen.findByRole("table", { name: "Loops, newest first" });
    const note = document.querySelector("[data-case-filter-note]");
    expect(note?.textContent).toContain("experiment loops of that case only");
    expect(note?.textContent).toContain("hidden while a case is chosen");
    expect(screen.getByText("Last recorded state")).toBeTruthy();
  });

  it("a counter that does not apply to a kind is not measured, not 0", async () => {
    open({ "GET /api/development": () => json(200, loops([dev])) });
    const table = await screen.findByRole("table", { name: "Loops, newest first" });
    for (const metric of ["trials", "hypotheses", "stagnation"]) {
      const m = table.querySelector(`[data-metric='${metric}']`);
      expect(m?.getAttribute("data-state")).toBe("not_measured");
      expect(m?.textContent).toContain("not applicable");
      expect(m?.querySelector(".measure-value")).toBeNull();
    }
  });

  it("a loop that is still working says it is not stopped", async () => {
    open({ "GET /api/development": () => json(200, loops([loopItem({ status: "running", stop_reason: null })])) });
    const table = await screen.findByRole("table", { name: "Loops, newest first" });
    expect(table.textContent).toContain("not stopped");
  });

  it("filters by kind and case; the filter is in the request and the address", async () => {
    const calls = open();
    await screen.findByRole("table", { name: "Loops, newest first" });
    fireEvent.change(screen.getByLabelText("Kind"), { target: { value: "development" } });
    await waitFor(() => {
      expect(calls.map((c) => c.url)).toContain("/api/development?limit=50&offset=0&kind=development");
    });
    fireEvent.change(screen.getByLabelText("Case"), { target: { value: "fraud_demo" } });
    await waitFor(() => {
      expect(calls.map((c) => c.url)).toContain("/api/development?limit=50&offset=0&case=fraud_demo&kind=development");
    });
    expect(screen.getByTestId("location").textContent).toContain("kind=development");
  });

  it("an unreadable list is not an empty list", async () => {
    open({ "GET /api/development": () => json(200, loops(null)) });
    await screen.findByText("Unreadable: Loops");
    expect(screen.queryByText("No loop has been recorded.")).toBeNull();
    expect(document.querySelector("table.rows")).toBeNull();
  });

  it("an empty list says no loop has been recorded", async () => {
    open({ "GET /api/development": () => json(200, loops([])) });
    await screen.findByText("No loop has been recorded.");
  });

  it("a loop that cannot be read is marked and counted", async () => {
    const bad = loopItem({ loop_id: "devloop-Y05-2", kind: "development", integrity: "unreadable", status: "unreadable", trials: notMeasured("trials", "unreadable") });
    open({ "GET /api/development": () => json(200, loops([bad], { refused: measured("refused", 1) })) });
    const table = await screen.findByRole("table", { name: "Loops, newest first" });
    expect(table.querySelector("tr[data-integrity='unreadable']")).not.toBeNull();
    expect(document.querySelector("[data-refused-count]")?.textContent).toContain("1");
  });

  it("a stop that cannot be read or is not recorded is not called not stopped, and an unknown search is said", async () => {
    const unreadable = loopItem({ loop_id: "exploop-req-forecast-4", status: "frozen", stop_reason: null, stop_state: "unreadable", searched: null });
    const unrecorded = loopItem({ loop_id: "exploop-req-forecast-5", status: "halted", stop_reason: null, stop_state: "not_recorded", searched: false });
    const unknownStatus = loopItem({ loop_id: "exploop-req-forecast-6", status: "unreadable", stop_reason: null, searched: false });
    open({ "GET /api/development": () => json(200, loops([unreadable, unrecorded, unknownStatus])) });
    const table = await screen.findByRole("table", { name: "Loops, newest first" });
    const rows = [...table.querySelectorAll("tbody tr")] as HTMLElement[];
    const stop = (n: number) => rows[n]?.querySelector("td[data-stop-state]")?.textContent;
    expect(stop(0)).toBe("unreadable");
    expect(stop(1)).toBe("not recorded");
    expect(stop(2)).toBe("unreadable");
    expect(table.textContent).not.toContain("not stopped");
    expect(rows[0]?.querySelector("[data-searched='unknown']")?.textContent).toContain("cannot be read");
    expect(rows[1]?.querySelector("[data-searched]")).toBeNull();
  });

  it("an incumbent that cannot be told is said, and so is an unknown search of an unreadable loop", async () => {
    const undecided = loopItem({ loop_id: "exploop-req-forecast-7", incumbent_trial: null, incumbent_unreadable: true });
    const refusedLoop = loopItem({ loop_id: "exploop-req-forecast-8", integrity: "unreadable", status: "unreadable", searched: null, incumbent_trial: null });
    open({ "GET /api/development": () => json(200, loops([undecided, refusedLoop])) });
    const table = await screen.findByRole("table", { name: "Loops, newest first" });
    const rows = [...table.querySelectorAll("tbody tr")] as HTMLElement[];
    expect(rows[0]?.querySelector("[data-incumbent='unreadable']")?.textContent.trim()).toBe("incumbent trial: unreadable");
    expect(rows[1]?.querySelector("[data-searched='unknown']")?.textContent).toContain("cannot be read");
    expect(rows[1]?.querySelector("[data-incumbent]")).toBeNull();
  });

  it("pager: the next page is asked for", async () => {
    const calls = open({ "GET /api/development": () => json(200, { ...loops([loopItem()]), total: measured("total", 200), limit: 50 }) });
    await screen.findByRole("table", { name: "Loops, newest first" });
    fireEvent.click(screen.getByRole("navigation", { name: "Loops pages" }).querySelectorAll("button")[1] as HTMLButtonElement);
    await waitFor(() => {
      expect(calls.map((c) => c.url)).toContain("/api/development?limit=50&offset=50");
    });
  });

  it("a 503 is named and no loop is shown", async () => {
    open({ "GET /api/development": () => json(503, { error: "workflow_view_unavailable", reasons: ["x"] }) });
    await waitFor(() => {
      expect(document.querySelector("[role='alert'][data-kind='unavailable']")).not.toBeNull();
    });
    expect(document.querySelector("table.rows")).toBeNull();
  });

  it("hostile strings are text", async () => {
    const evil = "<img src=x onerror=alert(1)>";
    open({ "GET /api/development": () => json(200, loops([loopItem({ stop_reason: evil as never })])) });
    await screen.findByRole("table", { name: "Loops, newest first" });
    expect(screen.getByLabelText("View").querySelector("img")).toBeNull();
    expect(screen.getByLabelText("View").textContent).toContain(evil);
  });
});

// ---- Y26: the texts of the view are messages of the catalog, in English and in Japanese -------------------------
const never = () => new Promise<Response>(() => undefined);
const runningLoop = fx.loopItem({ loop_id: "exploop-req-forecast-2", status: "running", stop_reason: null });
const noCaseLoop = fx.loopItem({ loop_id: "devloop-Y05-1", kind: "development", case: null, searched: false, incumbent_trial: null });
const states: readonly ScreenState[] = [
  {
    name: "loops listed",
    routes: fx.readRoutes({ "GET /api/development": () => json(200, fx.loops([fx.loopItem(), runningLoop, noCaseLoop])) }),
    ready: ["table[data-loops='true']", "[data-not-charted='Development']"],
    expected: [
      "views.development.title",
      "views.development.hint",
      "views.development.case_filter_note",
      "views.development.kind",
      "views.development.all_kinds",
      "views.development.case",
      "views.development.all_cases",
      "views.development.refused",
      "views.development.caption",
      "views.development.col_loop",
      "views.development.col_state",
      "views.development.col_stop_reason",
      "views.development.col_hypotheses",
      "views.development.col_trials",
      "views.development.col_attempts",
      "views.development.col_fixes",
      "views.development.col_stagnation",
      "views.development.col_resumes",
      "views.development.col_times",
      "views.development.with_search",
      "views.development.case_prefix",
      ["views.development.incumbent", { trial: "3" }],
      "views.development.not_recorded",
      "views.development.not_stopped",
      "views.development.started",
      "views.development.last_event",
      "views.development.pager",
    ],
  },
  {
    name: "the list could not be read",
    routes: fx.readRoutes({ "GET /api/development": () => json(200, fx.loops(null)) }),
    ready: ["[data-unreadable='true']"],
    expected: ["views.development.unreadable_what"],
  },
  {
    name: "no loop recorded",
    routes: fx.readRoutes({ "GET /api/development": () => json(200, fx.loops([])) }),
    ready: ["[data-empty='true']"],
    expected: ["views.development.none"],
  },
  {
    name: "nothing has answered yet",
    routes: fx.readRoutes({ "GET /api/development": never }),
    ready: ["[role='status']"],
    expected: ["views.development.loading"],
  },
];

fx.describeScreenTexts({
  view: "Development",
  sources: ["src/views/Development.tsx"],
  prefix: "views.development.",
  path: "/development",
  states,
});
