import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { NO_ACTOR, createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { type ScreenState, describeScreenTexts, measured, notMeasured, overview, readRoutes, refused, row } from "../testFixtures";

function open(over = {}) {
  const { fetch, calls } = scriptedFetch(readRoutes(over));
  renderApp(createApiClient(fetch), "/");
  return calls;
}
const panel = (name: string) => screen.getByRole("heading", { name }).closest("section") as HTMLElement;

describe("Overview", () => {
  it("shows state, budget, running jobs and the kill switch from the API", async () => {
    const calls = open();
    await screen.findByRole("heading", { name: "State" });
    const state = panel("State");
    expect(state.textContent).toContain("lite");
    expect(state.textContent).toContain("Running processes");
    expect(panel("Budget").textContent).toContain("0.4 usd");
    expect(panel("Budget").textContent).toContain("estimated");
    expect(within(panel("Running processes")).getByRole("table")).toBeTruthy();
    expect(panel("Running processes").textContent).toContain("4242");
    expect(panel("Kill switch, read now").textContent).toContain("clear");
    expect(calls.map((c) => c.url)).toContain("/api/overview");
    expect(calls.map((c) => c.url)).toContain("/api/kill-switch");
  });

  it("shows the budget's unmeasured limit as not measured with its reason, not as 0", async () => {
    open();
    await screen.findByRole("heading", { name: "Budget" });
    const budget = panel("Budget");
    const limit = budget.querySelector("[data-metric='claude_cost_limit']");
    expect(limit?.getAttribute("data-state")).toBe("not_measured");
    expect(limit?.textContent).toContain("not measured");
    expect(limit?.textContent).toContain("unknown");
    expect(limit?.querySelector(".measure-value")).toBeNull();
  });

  it("null running list is an unreadable panel with the reason, not an empty table", async () => {
    open({
      "GET /api/overview": () =>
        json(200, overview({ running: null, running_total: notMeasured("running_total", "unavailable") })),
    });
    await screen.findByText("Unreadable: running processes");
    const running = panel("Running processes");
    expect(running.querySelector("table")).toBeNull();
    expect(running.textContent).toContain("unavailable");
    expect(running.textContent).not.toContain("No process is running now");
  });

  it("null active release operations is unreadable too; an empty list says none is in progress", async () => {
    open({
      "GET /api/overview": () =>
        json(
          200,
          overview({
            release_operations_active: null,
            release_operations_active_total: refused("release_operations_active_total", "unreadable"),
          }),
        ),
    });
    await screen.findByText("Unreadable: active release operations");
    expect(panel("Release operations in progress").textContent).toContain("refused");
  });

  it("an empty running list is said in words (a measured 0 is not unreadable)", async () => {
    open({ "GET /api/overview": () => json(200, overview({ running: [], running_total: measured("running_total", 0) })) });
    await screen.findByText("No process is running now.");
    expect(screen.queryByText(/Unreadable/)).toBeNull();
  });

  it("a refused row in the queue is marked refused", async () => {
    open({
      "GET /api/overview": () =>
        json(200, overview({ jobs: [row("row-00000000aaaa", { values: [refused("row", "unreadable", "row")] })] })),
    });
    await screen.findByText(/refused row/);
  });

  it("shows when the answer is from, and what the dashboard could not read", async () => {
    open({
      "GET /api/overview": () =>
        json(200, overview({ problems: ["ledger_busy"], replay_project: true, ledger: { present: false } })),
    });
    // Y17: the overview reads two answers (the overview and the budget its chart draws), and each says when it is from
    const asOf = await screen.findAllByText(
      (_, element) => element?.tagName === "SPAN" && /^as of 2026-11-21 07:30:00 \(UTC\)$/.test(element.textContent),
    );
    // the overview, the budget and (Y37) the recent runs and experiments are each read and dated on their own
    expect(asOf).toHaveLength(3);
    expect(screen.getByText(/ledger busy/)).toBeTruthy();
    expect(screen.getByText(/ledger: not present/)).toBeTruthy();
    expect(screen.getByText(/replay project/)).toBeTruthy();
  });

  it("names the failure when the overview cannot be read (503), without a success shown", async () => {
    open({ "GET /api/overview": () => json(503, { error: "dashboard_unavailable", reasons: ["read model"] }) });
    await waitFor(() => {
      expect(screen.getByText(/dashboard_unavailable/)).toBeTruthy();
    });
    expect(screen.queryByRole("heading", { name: "State" })).toBeNull();
  });

  it("shows who the operations run as and says they are open", async () => {
    open();
    await waitFor(() => {
      expect(screen.getByTestId("actor").textContent).toBe("alice");
    });
    expect(screen.getByTestId("role").textContent).toBe("reviewer");
    expect(screen.getByTestId("access").textContent).toContain("open");
    expect(screen.getByTestId("access").textContent).toContain("anyone who can reach this port can operate");
  });

  it("says the console is read-only, with no actor, when nobody was resolved", async () => {
    open({ "GET /api/me": () => json(200, NO_ACTOR) });
    await waitFor(() => {
      expect(screen.getByTestId("access").textContent).toContain("disabled");
    });
    expect(screen.getByTestId("actor").textContent).toBe("none");
    expect(screen.getByTestId("role").textContent).toBe("none");
  });
});

// ---- Y26: the texts of the view are messages of the catalog, in English and in Japanese -------------------------
const never = () => new Promise<Response>(() => undefined);
const states: readonly ScreenState[] = [
  {
    name: "everything is read",
    routes: readRoutes(),
    ready: ["[data-not-charted='Overview']", "#overview-requests"],
    expected: [
      "views.overview.title",
      "views.overview.operating_actor",
      "views.overview.role",
      "views.overview.operations",
      "views.overview.access_open",
      "views.overview.state",
      "views.overview.profile",
      "views.overview.kill_switch_here",
      "views.overview.running_processes",
      "views.overview.release_operations_active",
      "views.overview.budget",
      "views.overview.cost_hint",
      "views.overview.release_operations",
      "views.overview.no_release_operation",
      "views.overview.job_queue",
      "views.overview.job_queue_caption",
      "views.overview.requests",
      "views.overview.requests_caption",
      "views.overview.kill_read_now",
      "views.overview.kill_state",
      "views.overview.set_by",
      "views.overview.since",
      "views.overview.last_changed_by",
      "views.overview.last_changed_at",
    ],
  },
  {
    name: "empty lists, no cost and nobody to operate",
    routes: readRoutes(
      {
        "GET /api/overview": () =>
          json(
            200,
            overview({
              running: null,
              running_total: notMeasured("running_total", "unavailable"),
              jobs: [],
              requests: [],
              claude_cost: [],
            }),
          ),
      },
      NO_ACTOR,
    ),
    ready: ["[data-unreadable='true']", "[data-not-charted='Overview']"],
    expected: [
      "views.overview.running_unreadable_what",
      "views.overview.no_release_operation",
      "views.overview.no_queue_aggregate",
      "views.overview.no_request_aggregate",
      "views.overview.cost_empty",
      "views.overview.access_disabled",
      "views.overview.none",
    ],
  },
  {
    name: "no process, and the active release operations unreadable",
    routes: readRoutes({
      "GET /api/overview": () =>
        json(
          200,
          overview({
            running: [],
            running_total: measured("running_total", 0),
            release_operations_active: null,
            release_operations_active_total: refused("release_operations_active_total", "unreadable"),
          }),
        ),
    }),
    ready: ["[data-unreadable='true']", "[data-empty='true']"],
    expected: ["views.overview.no_process", "views.overview.release_operations_unreadable_what"],
  },
  {
    name: "nothing has answered yet",
    routes: readRoutes({ "GET /api/overview": never, "GET /api/me": never, "GET /api/kill-switch": never }),
    ready: ["[role='status']"],
    expected: ["views.overview.loading", "views.overview.unknown", "views.overview.reading_kill"],
  },
  {
    name: "the overview is read, the budget is still loading",
    routes: readRoutes({ "GET /api/ledger/budget": never }),
    ready: ["section[aria-labelledby='overview-budget'] [role='status']"],
    expected: ["views.overview.loading_budget"],
  },
];

describeScreenTexts({
  view: "Overview",
  sources: ["src/views/Overview.tsx"],
  prefix: "views.overview.",
  path: "/",
  states,
  notRendered: {
    "views.overview.details_unreadable": "needs an answer with fields the screen cannot validate, which no fixture builds",
  },
});
