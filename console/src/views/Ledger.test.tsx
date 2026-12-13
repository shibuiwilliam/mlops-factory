import { fireEvent, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import * as fx from "../testFixtures";
import type { ScreenState } from "../testFixtures";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { budget, jobs, measured, notMeasured, readRoutes, refused, row } from "../testFixtures";

function open(over = {}, path = "/ledger") {
  const { fetch, calls } = scriptedFetch(readRoutes(over));
  renderApp(createApiClient(fetch), path);
  return calls;
}
const panel = (name: string) => screen.getByRole("heading", { name }).closest("section") as HTMLElement;

describe("Ledger", () => {
  it("lists jobs (id, state) with queue aggregates and budget holds", async () => {
    const calls = open();
    await screen.findByRole("table", { name: "Jobs" });
    expect(calls.map((c) => c.url)).toContain("/api/ledger/jobs?limit=50&offset=0");
    expect(panel("Jobs").textContent).toContain("job-0123456789abcdef");
    expect(panel("Jobs").textContent).toContain("running");
    expect(panel("Jobs").textContent).toContain("12 s");
    expect(panel("Queue aggregates").textContent).toContain("jobs");
    expect((await screen.findByRole("table", { name: "Budget holds and limits" })).textContent).toContain("0.6 usd");
  });

  it("says a job's input and result are never shown", async () => {
    open();
    await screen.findByRole("table", { name: "Jobs" });
    expect(screen.getByText(/input and result are never shown/)).toBeTruthy();
  });

  it("null jobs is an unreadable panel with the reason, not an empty table, and the refused count is not 0", async () => {
    open({ "GET /api/ledger/jobs": () => json(200, jobs(null)) });
    await screen.findByText("Unreadable: Jobs");
    const jobsPanel = panel("Jobs");
    expect(jobsPanel.querySelector("table.rows")).toBeNull();
    expect(jobsPanel.textContent).toContain("unavailable");
    expect(jobsPanel.querySelector("[data-refused-count]")?.textContent).toContain("not measured");
  });

  it("refused job rows are counted and marked", async () => {
    open({
      "GET /api/ledger/jobs": () =>
        json(200, jobs([row("row-0000000000f1", { values: [refused("row", "unreadable", "row")] })], { refused: measured("refused", 3) })),
    });
    await screen.findByRole("table", { name: "Jobs" });
    expect(panel("Jobs").querySelector("[data-refused-count]")?.textContent).toContain("3");
    expect(panel("Jobs").querySelector("tr[data-refused='true']")).not.toBeNull();
  });

  it("a budget hold that is not measured says why", async () => {
    open({
      "GET /api/ledger/budget": () =>
        json(200, budget({ items: [row("row-0000000000c1", { section: "budget", family: "budget", values: [notMeasured("llm_usd_limit", "unknown", "usd")] })] })),
    });
    await screen.findByRole("table", { name: "Budget holds and limits" });
    const limit = document.querySelector("[data-metric='llm_usd_limit']");
    expect(limit?.getAttribute("data-state")).toBe("not_measured");
    expect(limit?.textContent).toContain("unknown");
  });

  it("an empty budget says so", async () => {
    open({ "GET /api/ledger/budget": () => json(200, budget({ items: [] })) });
    await screen.findByText(/returned no budget row/);
  });

  it("filters jobs by state and case; the filter is in the request and the address", async () => {
    const calls = open();
    await screen.findByRole("table", { name: "Jobs" });
    fireEvent.change(screen.getByLabelText("State"), { target: { value: "failed" } });
    await waitFor(() => {
      expect(calls.map((c) => c.url)).toContain("/api/ledger/jobs?limit=50&offset=0&state=failed");
    });
    fireEvent.change(screen.getByLabelText("Case"), { target: { value: "fraud_demo" } });
    await waitFor(() => {
      expect(calls.map((c) => c.url)).toContain("/api/ledger/jobs?limit=50&offset=0&case=fraud_demo&state=failed");
    });
    expect(screen.getByTestId("location").textContent).toContain("state=failed");
  });

  it("a large list is paged: next page, and never a page size above 100", async () => {
    const calls = open({
      "GET /api/ledger/jobs": () => json(200, { ...jobs([row("row-0000000000f1")]), total: measured("total", 1000), limit: 50 }),
    });
    await screen.findByRole("table", { name: "Jobs" });
    fireEvent.click(screen.getByRole("navigation", { name: "Jobs pages" }).querySelectorAll("button")[1] as HTMLButtonElement);
    await waitFor(() => {
      expect(calls.map((c) => c.url)).toContain("/api/ledger/jobs?limit=50&offset=50");
    });
    const select = await screen.findByLabelText<HTMLSelectElement>(/Rows per page/);
    expect(Math.max(...[...select.options].map((o) => Number(o.value)))).toBe(100);
  });

  it("limit=500 in the address is not sent to the console", async () => {
    const calls = open({}, "/ledger?limit=500&offset=-3");
    await screen.findByRole("table", { name: "Jobs" });
    expect(document.querySelector("[data-invalid-page]")?.textContent).toMatch(/limit must be/);
    expect(calls.some((c) => /limit=500|offset=-3/.test(c.url))).toBe(false);
  });

  it("a 422 from the console is shown, not hidden", async () => {
    open({ "GET /api/ledger/jobs": () => json(422, { error: "invalid_query", reasons: ["limit"] }) });
    await waitFor(() => {
      expect(panel("Jobs").querySelector("[role='alert'][data-kind='invalid']")).not.toBeNull();
    });
  });

  it("a 503 of the jobs is named, and the budget (a separate answer) is still shown", async () => {
    open({ "GET /api/ledger/jobs": () => json(503, { error: "dashboard_unavailable", reasons: ["read model"] }) });
    await waitFor(() => {
      expect(panel("Jobs").querySelector("[role='alert'][data-kind='unavailable']")).not.toBeNull();
    });
    expect(panel("Jobs").textContent).toContain("dashboard_unavailable");
    expect(panel("Jobs").querySelector("table.rows")).toBeNull();
    expect(await screen.findByRole("table", { name: "Budget holds and limits" })).toBeTruthy();
  });

  it("a 503 of the budget is named and the jobs are still shown", async () => {
    open({ "GET /api/ledger/budget": () => json(503, { error: "dashboard_unavailable", reasons: [] }) });
    await screen.findByRole("table", { name: "Jobs" });
    await waitFor(() => {
      expect(panel("Budget").querySelector("[role='alert'][data-kind='unavailable']")).not.toBeNull();
    });
  });

  it("a 401 while polling is shown as an answer the screen does not understand: there is no sign-in to send the user to", async () => {
    let refuse = false;
    const { fetch } = scriptedFetch(
      readRoutes({
        "GET /api/ledger/jobs": () => (refuse ? json(401, { error: "not_authenticated", reasons: [] }) : json(200, jobs([row("row-0000000000f1")]))),
      }),
    );
    renderApp(createApiClient(fetch), "/ledger", { defaultMs: 30, killSwitchMs: 3_600_000 });
    await screen.findByRole("table", { name: "Jobs" });
    refuse = true;
    await waitFor(() => {
      expect(document.querySelector("[role='alert'][data-kind='unexpected']")).not.toBeNull();
    });
    expect(screen.queryByLabelText("Actor token")).toBeNull();
    expect(screen.queryByRole("button", { name: /sign in/i })).toBeNull();
    expect(screen.getByRole("heading", { name: "Ledger" })).toBeTruthy(); // the screen stays
  });
});

// ---- Y26: the texts of the view are messages of the catalog, in English and in Japanese -------------------------
const never = () => new Promise<Response>(() => undefined);
const states: readonly ScreenState[] = [
  {
    name: "jobs, aggregates and budget",
    routes: fx.readRoutes(),
    ready: ["#ledger-aggregates", "#ledger-jobs-title", "table.rows"],
    expected: [
      "views.ledger.title",
      "views.ledger.budget",
      "views.ledger.budget_caption",
      "views.ledger.case",
      "views.ledger.all_cases",
      "views.ledger.state",
      "views.ledger.all_states",
      "views.ledger.aggregates_title",
      "views.ledger.aggregates_caption",
      "views.ledger.jobs_title",
      "views.ledger.jobs_note",
    ],
  },
  {
    name: "no budget row and no aggregate",
    routes: fx.readRoutes({
      "GET /api/ledger/budget": () => json(200, fx.budget({ items: [] })),
      "GET /api/ledger/jobs": () => json(200, fx.jobs([], { aggregates: [] })),
    }),
    ready: ["#ledger-aggregates", "[data-empty='true']"],
    expected: ["views.ledger.budget_none", "views.ledger.aggregates_none"],
  },
  {
    name: "the budget is still loading",
    routes: fx.readRoutes({ "GET /api/ledger/budget": never }),
    ready: ["#ledger-budget ~ [role='status'], [role='status']"],
    expected: ["views.ledger.loading_budget"],
  },
];

fx.describeScreenTexts({
  view: "Ledger",
  sources: ["src/views/Ledger.tsx"],
  prefix: "views.ledger.",
  path: "/ledger",
  states,
});
