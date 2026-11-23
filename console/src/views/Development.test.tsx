import { fireEvent, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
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
    fireEvent.change(screen.getByLabelText("Case"), { target: { value: "fraud" } });
    await waitFor(() => {
      expect(calls.map((c) => c.url)).toContain("/api/development?limit=50&offset=0&case=fraud&kind=development");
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
