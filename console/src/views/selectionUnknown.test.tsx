import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import * as fx from "../testFixtures";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import type { Row } from "../api/client";
import { en } from "../i18n/messages/en";

/**
 * Y35 re-check: an empty list of which it is not known that there is none (a candidate document that is not read, so
 * the Model's candidates may be incomplete, or a candidate list whose size is not measured) is never said to be "none".
 */
const CUT = { applied: "partial", project: "anomaly_demo", model: "iforest", unfiltered_sections: ["candidate_scan"] } as const;
const unknown = (metric: string) => fx.notMeasured(metric, "unavailable");
const message = (key: keyof typeof en): string => en[key];
const AT = "?project=anomaly_demo&model=iforest";

function open(path: string, over: Parameters<typeof fx.readRoutes>[0]) {
  const { fetch } = scriptedFetch(fx.readRoutes(over));
  return renderApp(createApiClient(fetch), path);
}

const empties = (container: HTMLElement) => Array.from(container.querySelectorAll("p.none[data-empty]")).map((e) => e.textContent);
const unknowns = (container: HTMLElement) => Array.from(container.querySelectorAll("[data-empty-unknown]")).map((e) => e.textContent);

describe("an empty list under an incomplete selection", () => {
  it("Release: routes, the operations in progress and the pages say it is not known, never that there is none", async () => {
    const page = () => json(200, fx.withScope(fx.rowsPage([], { total: unknown("total") }), CUT));
    const view = open(`/release${AT}`, {
      "GET /api/releases": () =>
        json(200, fx.withScope(fx.releases({ items: [], total: unknown("total"), routes: [], operations_active: [], operations_active_total: unknown("operations_active_total") }), CUT)),
      "GET /api/releases/operations": page,
      "GET /api/releases/permits": page,
      "GET /api/releases/experiments": () => json(200, fx.withScope(fx.rowsPage([]), { applied: "partial", project: "anomaly_demo", model: "iforest", unfiltered_sections: ["model"] })),
    });
    // routes, active operations, release records, operations, permits (the experiments rest on no candidate)
    await waitFor(() => {
      expect(unknowns(view.container)).toHaveLength(5);
    });
    expect(empties(view.container)).toEqual([message("components.paged.no_rows")]);
    expect(view.container.textContent).not.toContain(message("views.releases.active_none"));
    expect(view.container.textContent).not.toContain(message("views.releases.routes_none"));
    // the diagram of the routes does not say that none is published either
    expect(view.container.textContent).toContain("its candidates may be incomplete");
  });

  it("Jobs: neither list says there is no job", async () => {
    const view = open(`/async-jobs${AT}`, {
      "GET /api/async-jobs": () => json(200, fx.withScope(fx.asyncJobs([], { total: unknown("total") }), CUT)),
      "GET /api/batch-jobs": () => json(200, fx.withScope(fx.batchJobs([], { total: unknown("total") }), CUT)),
    });
    await waitFor(() => {
      expect(unknowns(view.container)).toHaveLength(2);
    });
    expect(empties(view.container)).toEqual([]);
  });

  it("Models: a list whose size is not measured is not said to hold no candidate", async () => {
    const view = open("/models", {
      "GET /api/candidates": () => json(200, fx.candidates([], { total: unknown("total"), scanned: unknown("scanned") })),
    });
    await screen.findByText(message("components.empty_unknown"), { exact: false });
    expect(view.container.textContent).not.toContain(message("views.candidates.none"));
  });

  it("Release: a current release that is not in the answer is not said to be another model's", async () => {
    // the current release's candidate document is not read: only the retained row of a readable candidate is answered
    const retained = (n: number): Row =>
      fx.row(`row-00000000009${String(n)}`, {
        section: "routes",
        family: "release",
        dimensions: { case: "anomaly_demo", role: "retained", release_id: `rel-${String(n).repeat(64)}`, candidate: fx.DIGEST_A, upstream: `http://127.0.0.1:810${String(n)}` },
        values: [fx.notMeasured("route_generation", "not_applicable", "generation")],
      });
    for (const rows of [[retained(2)], [retained(1), retained(2)]]) {
      const view = open(`/release${AT}`, {
        "GET /api/releases": () => json(200, fx.withScope(fx.releases({ items: [], total: unknown("total"), routes: rows }), CUT)),
      });
      const note = await waitFor(() => {
        const found = view.container.querySelector("[data-route-current-missing]");
        expect(found).not.toBeNull();
        return found as Element;
      });
      expect(note.textContent).toContain("Whether it is for the selected model is not known");
      expect(note.textContent).not.toContain("it is not for the selected model");
      expect(note.textContent).toContain(rows.length === 1 ? "only the retained release is drawn" : "only the retained releases are drawn");
      view.unmount();
    }
  });

  it("Models: a project that recorded no candidate store has no candidate (missing is not unreadable)", async () => {
    const view = open("/models", {
      "GET /api/candidates": () =>
        json(200, fx.candidates([], { total: fx.notMeasured("total", "not_recorded"), scanned: unknown("scanned") })),
    });
    await screen.findByText(message("views.candidates.none"));
    expect(unknowns(view.container)).toEqual([]);
  });

  it("a page that is empty with a measured total, or for another reason than the selection, still says no rows", async () => {
    const view = open("/inference", {
      "GET /api/inference": () => json(200, fx.dashboardRows([], { total: fx.notMeasured("total") })),
    });
    await screen.findByText(message("components.paged.no_rows"));
    expect(unknowns(view.container)).toEqual([]);
  });
});
