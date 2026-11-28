import { render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { afterEach, describe, expect, it } from "vitest";
import { App } from "../App";
import { I18nProvider } from "../i18n/I18nProvider";
import { createQueryClient } from "../queryClient";
import { Root } from "../Root";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { measured, overview, readRoutes } from "../testFixtures";
import { BACKOFF_CAP_MS, consecutiveFailures, DEFAULT_POLL_MS, KILL_SWITCH_MAX_MS, KILL_SWITCH_POLL_MS, backoffMs } from "./polling";

function setVisibility(state: "visible" | "hidden") {
  Object.defineProperty(document, "visibilityState", { value: state, configurable: true });
  document.dispatchEvent(new Event("visibilitychange", { bubbles: true }));
}
afterEach(() => {
  setVisibility("visible");
});

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

describe("polling intervals", () => {
  it("are 5 s by default and 2 s for the kill switch", () => {
    expect(DEFAULT_POLL_MS).toBe(5_000);
    expect(KILL_SWITCH_POLL_MS).toBe(2_000);
  });

  it("are what the queries really use when nothing overrides them (TanStack refetchInterval)", async () => {
    const { fetch } = scriptedFetch(readRoutes());
    const queryClient = createQueryClient();
    render(
      <Root
        api={createApiClient(fetch)}
        queryClient={queryClient}
        router={
          <MemoryRouter initialEntries={["/"]}>
            <I18nProvider>
              <App />
            </I18nProvider>
          </MemoryRouter>
        }
      />,
    );
    await screen.findByRole("heading", { name: "State" });
    const interval = (name: string, failures = 0) => {
      const query = queryClient.getQueryCache().find({ queryKey: ["read", name], exact: false });
      const option = query?.observers[0]?.options.refetchInterval;
      expect(typeof option, `${name}: refetchInterval is a function of the failure count`).toBe("function");
      if (typeof option !== "function") throw new Error("not a function");
      // what the query reports to the option after `failures` failures in a row
      return option({ state: { status: "error", errorUpdateCount: failures } } as never);
    };
    const options = (name: string) => {
      const query = queryClient.getQueryCache().find({ queryKey: ["read", name], exact: false });
      expect(query, `no query ${name}`).toBeDefined();
      const observer = query?.observers[0];
      return observer?.options;
    };
    expect(interval("overview")).toBe(5_000);
    expect(interval("kill-switch")).toBe(2_000);
    expect(options("overview")?.refetchIntervalInBackground).toBe(false);
    expect(options("kill-switch")?.refetchIntervalInBackground).toBe(false);
  });
});

describe("polling backs off while reads fail", () => {
  it("default reads go 5 s, 10 s, 30 s (cap) and return to 5 s after a success", () => {
    expect([0, 1, 2, 3, 10].map((n) => backoffMs(DEFAULT_POLL_MS, n, "default"))).toEqual([5_000, 10_000, 30_000, 30_000, 30_000]);
    expect(BACKOFF_CAP_MS).toBe(30_000);
    expect(backoffMs(DEFAULT_POLL_MS, 0, "default")).toBe(5_000); // a success resets the failure count to 0
  });

  it("the kill switch goes 2 s, 4 s, 5 s and never slower than 5 s", () => {
    expect([0, 1, 2, 3, 50].map((n) => backoffMs(KILL_SWITCH_POLL_MS, n, "killSwitch"))).toEqual([2_000, 4_000, 5_000, 5_000, 5_000]);
    expect(KILL_SWITCH_MAX_MS).toBe(5_000);
  });

  it("counts failures in a row: a success resets the count", () => {
    const query = { state: { status: "success", errorUpdateCount: 0 } };
    expect(consecutiveFailures(query)).toBe(0);
    query.state = { status: "error", errorUpdateCount: 1 };
    expect(consecutiveFailures(query)).toBe(1);
    query.state = { status: "error", errorUpdateCount: 2 };
    expect(consecutiveFailures(query)).toBe(2);
    query.state = { status: "success", errorUpdateCount: 2 }; // errors so far stay in the total, not in the streak
    expect(consecutiveFailures(query)).toBe(0);
    query.state = { status: "error", errorUpdateCount: 3 };
    expect(consecutiveFailures(query)).toBe(1);
  });

  it("a base already above the cap is not shortened", () => {
    expect(backoffMs(60_000, 0, "default")).toBe(60_000);
    expect(backoffMs(60_000, 2, "default")).toBe(60_000);
  });

  it("the queries use it: the option reads the failure count of the query", async () => {
    const { fetch } = scriptedFetch(readRoutes());
    const queryClient = createQueryClient();
    render(
      <Root
        api={createApiClient(fetch)}
        queryClient={queryClient}
        router={
          <MemoryRouter initialEntries={["/"]}>
            <I18nProvider>
              <App />
            </I18nProvider>
          </MemoryRouter>
        }
      />,
    );
    await screen.findByRole("heading", { name: "State" });
    const option = (name: string, failures: number) => {
      const fn = queryClient.getQueryCache().find({ queryKey: ["read", name], exact: false })?.observers[0]?.options.refetchInterval;
      if (typeof fn !== "function") throw new Error("refetchInterval is not a function");
      return fn({ state: { status: "error", errorUpdateCount: failures } } as never);
    };
    expect([0, 1, 2, 5].map((n) => option("overview", n))).toEqual([5_000, 10_000, 30_000, 30_000]);
    expect([0, 1, 2, 5].map((n) => option("kill-switch", n))).toEqual([2_000, 4_000, 5_000, 5_000]);
  });

  // timing against the wall clock: on a machine loaded by the other test files of `make verify` both windows hold only
// a few calls and the two rates cannot be told apart, so a failed attempt is retried (twice at most)
it("really slows down on failures and speeds up again after a success", { retry: 2 }, async () => {
    let failing = true;
    const { fetch, calls } = scriptedFetch(
      readRoutes({
        "GET /api/overview": () => (failing ? json(503, { error: "down", reasons: [] }) : json(200, overview())),
      }),
    );
    renderApp(createApiClient(fetch), "/", { defaultMs: 20, killSwitchMs: 3_600_000 });
    const overviewCalls = () => calls.filter((c) => c.url === "/api/overview").length;
    await waitFor(() => {
      expect(overviewCalls()).toBeGreaterThanOrEqual(2);
    });
    const start = overviewCalls();
    await sleep(500); // unbacked-off: ~25 more calls; 20 -> 40 -> 120 ms: about 5
    const failingCalls = overviewCalls() - start;
    expect(failingCalls).toBeLessThan(12);
    failing = false;
    await waitFor(() => {
      expect(document.querySelector("[data-metric='running_total']")).not.toBeNull();
    });
    const afterSuccess = overviewCalls();
    await sleep(300); // back to 20 ms: about 12-15 calls
    const recoveredCalls = overviewCalls() - afterSuccess;
    // compared as RATES, so that a loaded machine (fewer calls in every window) cannot fail it: after a success the
    // interval is back to the base one, which is far more frequent than the backed-off one (about 2.6x here)
    expect(recoveredCalls).toBeGreaterThanOrEqual(2);
    expect(recoveredCalls / 300).toBeGreaterThan((failingCalls / 500) * 1.5);
  });
});

describe("a view refreshes by itself and pauses in a hidden tab", () => {
  it("re-reads the overview on its interval", async () => {
    const { fetch, calls } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch), "/", { defaultMs: 30, killSwitchMs: 30 });
    await screen.findByRole("heading", { name: "State" });
    await waitFor(() => {
      expect(calls.filter((c) => c.url === "/api/overview").length).toBeGreaterThanOrEqual(3);
    });
  });

  it("shows a changed value without a reload", async () => {
    let jobs = 1;
    const { fetch } = scriptedFetch(
      readRoutes({
        "GET /api/overview": () => json(200, overview({ running_total: measured("running_total", jobs) })),
      }),
    );
    renderApp(createApiClient(fetch), "/", { defaultMs: 30, killSwitchMs: 3_600_000 });
    await waitFor(() => {
      expect(document.querySelector("[data-metric='running_total'] .measure-value")?.textContent).toBe("1");
    });
    jobs = 2;
    await waitFor(() => {
      expect(document.querySelector("[data-metric='running_total'] .measure-value")?.textContent).toBe("2");
    });
  });

  it("makes no request while the tab is hidden and catches up when it is visible", async () => {
    const { fetch, calls } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch), "/", { defaultMs: 30, killSwitchMs: 30 });
    await screen.findByRole("heading", { name: "State" });
    await waitFor(() => {
      expect(calls.length).toBeGreaterThan(6);
    });
    setVisibility("hidden");
    await sleep(80);
    const before = calls.length;
    await sleep(250);
    expect(calls.length).toBe(before);
    setVisibility("visible");
    await waitFor(() => {
      expect(calls.length).toBeGreaterThan(before);
    });
  });

  it("sends no conditional header: the console sends no ETag, and none is invented", async () => {
    const { fetch, calls } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch), "/", { defaultMs: 30, killSwitchMs: 30 });
    await waitFor(() => {
      expect(calls.filter((c) => c.url === "/api/overview").length).toBeGreaterThanOrEqual(2);
    });
    for (const call of calls) {
      expect(Object.keys(call.headers).map((h) => h.toLowerCase())).not.toContain("if-none-match");
    }
  });
});
