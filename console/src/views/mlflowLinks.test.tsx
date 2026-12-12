import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { DIGEST_A, MLFLOW_BASE, QUICK_RUN_A, REPORT_A, TRACKING_RUN_A, linkWorld, readRoutes, trackingServer } from "../testFixtures";
import type { Routes } from "../testFixtures";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";

/**
 * Y41: the Tracking, candidate, evaluation and Quick screens link to MLflow's own screens (the experiment, the run, the model
 * version) through the one external-link component, from the loopback base the backend read from the server's record and the
 * ids the console read. A server that is not running is a sentence, never a link.
 */
const view = () => screen.getByLabelText("View");
const anchors = () => [...view().querySelectorAll("a[data-external-link]")] as HTMLAnchorElement[];
const hrefs = () => anchors().map((a) => a.getAttribute("href"));

function open(path: string, server: Routes = {}) {
  const { fetch, calls } = scriptedFetch({ ...readRoutes(), ...linkWorld(), ...server });
  renderApp(createApiClient(fetch), path);
  return calls;
}
const serverRoute = (over: Parameters<typeof trackingServer>[0]): Routes => ({ "GET /api/tracking/server": () => json(200, trackingServer(over)) });

/** Why the link is not offered, per state of the record (the text of the catalog, in English). */
const WHY = {
  stopped: /MLflow server is not running/,
  stale: /record is stale/,
  unreadable: /record cannot be read/,
  unverified: /could not be shown to be this project/,
} as const;

describe("the MLflow links of the screens (Y41)", () => {
  it("Tracking links to the MLflow UI, each experiment, each run and each model version", async () => {
    open("/tracking");
    await screen.findByRole("table", { name: /experiments/i });
    await waitFor(() => {
      expect(hrefs()).toContain(`${MLFLOW_BASE}/#/experiments`);
    });
    await waitFor(() => {
      expect(hrefs()).toContain(`${MLFLOW_BASE}/#/experiments/1`);
    });
    expect(hrefs()).toContain(`${MLFLOW_BASE}/#/models/anomaly-iforest/versions/2`);
    for (const a of anchors()) {
      expect(a.getAttribute("rel")).toBe("noopener noreferrer");
      expect(a.getAttribute("target")).toBe("_blank");
    }
    expect(view().querySelector("iframe, embed, object")).toBeNull();
    expect(view().querySelector("[data-mlflow-write-note]")?.textContent).toContain("can change or delete records");
  });

  it("one run links to its experiment and itself, and each registry version to its model version", async () => {
    open(`/tracking/runs/${TRACKING_RUN_A}`);
    await waitFor(() => {
      expect(hrefs()).toContain(`${MLFLOW_BASE}/#/experiments/1/runs/${TRACKING_RUN_A}`);
    });
    expect(hrefs()).toContain(`${MLFLOW_BASE}/#/experiments/1`);
    await waitFor(() => {
      expect(hrefs().some((h) => h?.includes("/#/models/") && h.includes("/versions/"))).toBe(true);
    });
  });

  it("an experiment screen links to its MLflow experiment", async () => {
    open("/tracking/1");
    await waitFor(() => {
      expect(hrefs()).toContain(`${MLFLOW_BASE}/#/experiments/1`);
    });
  });

  it("a candidate links to its run and its registry version (registry names it, the run is found in the store)", async () => {
    open(`/models/${DIGEST_A}`);
    await waitFor(() => {
      expect(hrefs()).toContain(`${MLFLOW_BASE}/#/runs/${TRACKING_RUN_A}`);
    });
    expect(hrefs()).toContain(`${MLFLOW_BASE}/#/models/anomaly-detector/versions/3`);
  });

  it("an evaluation links to the candidate's run and version and says the acceptance record is not in MLflow", async () => {
    open(`/evaluations/${REPORT_A}`);
    await waitFor(() => {
      expect(hrefs()).toContain(`${MLFLOW_BASE}/#/runs/${TRACKING_RUN_A}`);
    });
    expect(hrefs()).toContain(`${MLFLOW_BASE}/#/models/anomaly-detector/versions/3`);
    const panel = view().querySelector("[data-panel='evaluation-mlflow']") as HTMLElement;
    expect(panel.querySelector("[data-mlflow-not-acceptance]")?.textContent).toMatch(/acceptance record is NOT in MLflow/);
    expect(panel.textContent).toMatch(/ledger/);
    // no link leaves from the evaluation's own facts: only the panel holds an external anchor
    expect(anchors().every((a) => panel.contains(a))).toBe(true);
  });

  it("a quick run links to its experiment, from the id the backend found in the store", async () => {
    open(`/quick/${QUICK_RUN_A}`);
    await waitFor(() => {
      expect(hrefs()).toContain(`${MLFLOW_BASE}/#/experiments/2`);
    });
  });

  it.each(["stopped", "stale", "unreadable", "unverified"] as const)("a server that is %s gives a reason and no link on any screen", async (state) => {
    for (const path of ["/tracking", `/tracking/runs/${TRACKING_RUN_A}`, `/models/${DIGEST_A}`, `/evaluations/${REPORT_A}`, `/quick/${QUICK_RUN_A}`]) {
      const { unmount } = renderIn(path, serverRoute({ server: state, base_url: null, note: "the MLflow server is not running: no link is offered" }));
      await waitFor(() => {
        expect(view().querySelector("[data-external-link='none']")?.textContent).toMatch(WHY[state]);
      });
      expect(view().querySelector("a[data-external-link]")).toBeNull();
      expect(view().textContent).not.toContain(MLFLOW_BASE);
      expect(view().querySelector(`[href*='${MLFLOW_BASE}']`)).toBeNull();
      unmount();
    }
  });

  it("a read that fails after a good one takes the link away: a server that stopped does not outlive the failing read", async () => {
    let calls = 0;
    const { fetch } = scriptedFetch({
      ...readRoutes(),
      ...linkWorld(),
      "GET /api/tracking/server": () => {
        calls += 1;
        return calls === 1 ? json(200, trackingServer()) : json(503, { error: "tracking_unavailable", reasons: ["the tracking store could not be read"] });
      },
    });
    renderApp(createApiClient(fetch), "/tracking", { defaultMs: 25, killSwitchMs: 25 });
    await waitFor(() => {
      expect(hrefs()).toContain(`${MLFLOW_BASE}/#/experiments`);
    });
    await waitFor(
      () => {
        expect(view().querySelector("a[data-external-link]")).toBeNull();
        expect(view().querySelector("[data-external-link='none']")?.textContent).toMatch(/could not be read/);
      },
      { timeout: 4000 },
    );
    expect(calls).toBeGreaterThan(1);
  });

  it("a server read that fails gives a sentence, and no link", async () => {
    open("/tracking", { "GET /api/tracking/server": () => json(503, { error: "tracking_unavailable", reasons: ["the tracking store could not be read"] }) });
    await waitFor(
      () => {
        expect(view().querySelector("[data-external-link='none']")?.textContent).toMatch(/could not be read/);
      },
      { timeout: 4000 },
    );
    expect(view().querySelector("a[data-external-link]")).toBeNull();
  });

  it.each([
    "http://127.0.0.1@evil.example:5001",
    "http://127.0.0.1.evil.example:5001",
    "http://evil.example:5001",
    "http://2130706433:5001",
    "http://[::ffff:127.0.0.1]:5001",
    "javascript:alert(1)",
    "data:text/html,x",
    "http://127.0.0.1:5001/path",
  ])("a base the backend should never send (%s) is refused by the component: no anchor is made", async (base) => {
    open("/tracking", serverRoute({ base_url: base }));
    await waitFor(() => {
      expect(view().querySelector("[data-external-link='refused']")).not.toBeNull();
    });
    expect(view().querySelector("a[data-external-link]")).toBeNull();
    expect(view().querySelector("a[href*='evil'], a[href^='javascript'], a[href^='data']")).toBeNull();
  });

  it("no browser storage is used for any of it", async () => {
    const set = vi.spyOn(Storage.prototype, "setItem");
    open(`/models/${DIGEST_A}`);
    await waitFor(() => {
      expect(anchors().length).toBeGreaterThan(0);
    });
    expect(set.mock.calls.filter(([key]) => key.includes("mlflow"))).toEqual([]);
    set.mockRestore();
  });
});

function renderIn(path: string, server: Routes) {
  const { fetch } = scriptedFetch({ ...readRoutes(), ...linkWorld(), ...server });
  return renderApp(createApiClient(fetch), path);
}
