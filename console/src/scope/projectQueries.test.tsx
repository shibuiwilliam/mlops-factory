import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { NAV } from "../nav";
import { createApiClient, json, renderApp, scriptedFetch, settle, type Call } from "../testing";
import { DIGEST_A, DIGEST_B, candidateItem, candidates, readRoutes, trackingExperimentDetail } from "../testFixtures";

/**
 * How the backend treats `project` (mlops_factory.console.readmodels.scope.ROUTE_CLASSES; tests/unit/test_y15_project_selector.py
 * checks that this table is the backend's): `scoped` and `global` routes take it (a global one answers `global`), a route by id
 * and the routes that are not data take none. The kill switch is a global route that the console does NOT call with a selection:
 * it is one flag for the whole factory, read on every page by the banner, and it must not turn unknown when the selection changes.
 */
export const ROUTE_CLASSES: Readonly<Record<string, "scoped" | "global" | "by_id" | "not_data">> = {
  // @generated screens:route-classes begin (from screens.json: uv run python -m mlops_factory.console.screens --write)
  "/api/overview": "global",
  "/api/cases": "scoped",
  "/api/cases/{case}": "by_id",
  "/api/candidates": "scoped",
  "/api/candidates/{digest}": "by_id",
  "/api/releases": "scoped",
  "/api/releases/operations": "scoped",
  "/api/releases/permits": "scoped",
  "/api/releases/experiments": "scoped",
  "/api/releases/{release}": "by_id",
  "/api/permits/{permit}": "by_id",
  "/api/inference": "scoped",
  "/api/inference/by-candidate": "scoped",
  "/api/inference/by-release": "scoped",
  "/api/inference/by-backend": "scoped",
  "/api/inference/job-summary": "scoped",
  "/api/inference/explanations": "scoped",
  "/api/drift": "scoped",
  "/api/feedback": "scoped",
  "/api/review-queue": "scoped",
  "/api/ledger/jobs": "scoped",
  "/api/ledger/budget": "global",
  "/api/pipelines": "scoped",
  "/api/pipelines/{workflow}": "by_id",
  "/api/tuning": "scoped",
  "/api/development": "scoped",
  "/api/development/{loop}": "by_id",
  "/api/experiments/{request}": "by_id",
  "/api/async-jobs": "scoped",
  "/api/batch-jobs": "scoped",
  "/api/jobs/{job}": "by_id",
  "/api/quick": "global",
  "/api/quick/{run}": "by_id",
  "/api/tracking": "global",
  "/api/tracking/runs": "global",
  "/api/tracking/models": "global",
  "/api/tracking/server": "global",
  "/api/temporal/server": "global",
  "/api/tracking/experiments/{experiment}": "by_id",
  "/api/tracking/runs/{mlrun}": "by_id",
  "/api/evaluations": "scoped",
  "/api/evaluations/intakes": "scoped",
  "/api/evaluations/{report}": "by_id",
  "/api/devmetrics/{digest}": "by_id",
  "/api/data/manifests": "global",
  "/api/data/cards": "global",
  "/api/data/runs": "global",
  "/api/activity": "global",
  "/api/activity/recent": "global",
  "/api/kill-switch": "global",
  "/api/activity/now": "global",
  "/api/health": "not_data",
  "/api/me": "not_data",
  "/api/csrf": "not_data",
  // @generated screens:route-classes end
};
const NOT_SENT_A_SELECTION = new Set(["/api/kill-switch", "/api/activity/now", "/api/me", "/api/csrf", "/api/health"]);

/** The route a concrete path belongs to: a path with an id in it is the route of its kind (`/api/cases/anomaly_demo` is `/api/cases/{case}`). */
const BY_ID: Readonly<Record<string, string>> = {
  candidates: "{digest}",
  cases: "{case}",
  releases: "{release}",
  permits: "{permit}",
  pipelines: "{workflow}",
  experiments: "{request}",
  jobs: "{job}",
  quick: "{run}",
  evaluations: "{report}",
  devmetrics: "{digest}",
  development: "{loop}",
};
const LISTS_UNDER_RELEASES = new Set(["operations", "permits", "experiments"]);
const TRACKING_BY_ID: Readonly<Record<string, string>> = { experiments: "{experiment}", runs: "{mlrun}" };
function templateOf(path: string): string {
  const tracked = /^\/api\/tracking\/(experiments|runs)\/[^/]+$/.exec(path)?.[1];
  if (tracked !== undefined) return `/api/tracking/${tracked}/${TRACKING_BY_ID[tracked] ?? ""}`;
  const found = /^\/api\/([a-z]+)\/([^/]+)$/.exec(path);
  const placeholder = found?.[1] === undefined ? undefined : BY_ID[found[1]];
  if (found === null || placeholder === undefined || (found[1] === "releases" && LISTS_UNDER_RELEASES.has(found[2] ?? ""))) return path;
  if (found[1] === "evaluations" && found[2] === "intakes") return path;
  return `/api/${found[1] ?? ""}/${placeholder}`;
}
const reads = (calls: Call[]) => calls.filter((c) => c.method === "GET" && c.url.startsWith("/api/"));
const queryOf = (call: Call) => new URLSearchParams(call.url.split("?")[1] ?? "");
const pathOf = (call: Call) => templateOf(call.url.split("?")[0] ?? "");

describe("every read carries the Project and Model of the address", () => {
  it("sends project and model once to every route that takes them, and nothing to the kill switch, by-id and not-data routes", async () => {
    const seen = new Set<string>();
    // the runs of one experiment are a list of a detail screen (Y32): it is opened too, so that list is read with a selection
    for (const item of [...NAV, { path: "/tracking/1" }]) {
      const { fetch, calls } = scriptedFetch(readRoutes({ "GET /api/tracking/experiments/1": () => json(200, trackingExperimentDetail()) }));
      const { unmount } = renderApp(createApiClient(fetch), `${item.path}?project=fraud_demo&model=xgboost`);
      await settle(120);
      const sent = reads(calls);
      expect(sent.length, item.path).toBeGreaterThan(0);
      for (const call of sent) {
        const path = pathOf(call);
        seen.add(path);
        expect(ROUTE_CLASSES[path], `${item.path}: ${call.url} is not a route the backend classifies`).toBeDefined();
        const query = queryOf(call);
        if (NOT_SENT_A_SELECTION.has(path) || ROUTE_CLASSES[path] === "by_id") {
          expect(query.has("project") || query.has("model"), `${item.path}: ${call.url}`).toBe(false);
        } else {
          expect(query.getAll("project"), `${item.path}: ${call.url}`).toEqual(["fraud_demo"]);
          expect(query.getAll("model"), `${item.path}: ${call.url}`).toEqual(["xgboost"]);
          expect(query.has("case"), `the screen's own Case filter is locked to the project: ${call.url}`).toBe(false);
        }
      }
      unmount();
    }
    // the run is not vacuous: every scoped or global route the backend has (but the kill switch) was read with a selection
    const expected = Object.entries(ROUTE_CLASSES)
      .filter(([path, kind]) => (kind === "scoped" || kind === "global") && !NOT_SENT_A_SELECTION.has(path))
      .map(([path]) => path);
    expect([...seen]).toEqual(expect.arrayContaining(expected));
  });

  it("sends a project alone when there is no model, and neither when nothing is selected", async () => {
    const withProject = scriptedFetch(readRoutes());
    const a = renderApp(createApiClient(withProject.fetch), "/inference?project=nlp_demo");
    await settle(80);
    const url = reads(withProject.calls).find((c) => c.url.startsWith("/api/inference"))?.url;
    expect(url).toBe("/api/inference?limit=50&offset=0&project=nlp_demo");
    a.unmount();
    const none = scriptedFetch(readRoutes());
    renderApp(createApiClient(none.fetch), "/inference");
    await settle(80);
    expect(reads(none.calls).find((c) => c.url.startsWith("/api/inference"))?.url).toBe("/api/inference?limit=50&offset=0");
  });

  it("keeps the other parameters of the screen: its page, and a filter that is not the Project's", async () => {
    const { fetch, calls } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch), "/ledger?project=anomaly_demo&state=running&limit=25&offset=25");
    await screen.findByRole("heading", { name: "Jobs" });
    const call = reads(calls).find((c) => c.url.startsWith("/api/ledger/jobs"));
    expect(queryOf(call as Call).toString()).toBe("limit=25&offset=25&state=running&project=anomaly_demo");
  });

  it("locks the screen's own Case filter to the Project, says the ignored case, and does not bring it back with All projects", async () => {
    const { fetch, calls } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch), "/models?case=anomaly_demo&project=fraud_demo");
    await screen.findByRole("table", { name: "Candidates" });
    const filter = screen.getByLabelText<HTMLSelectElement>("Case");
    expect(filter.disabled).toBe(true);
    expect(filter.value).toBe("fraud_demo");
    expect(reads(calls).filter((c) => c.url.startsWith("/api/candidates")).every((c) => !queryOf(c).has("case"))).toBe(true);
    // the hidden filter is not silent: the address says it is ignored
    const notice = document.querySelector<HTMLElement>("[data-scope-ignored]");
    expect(notice?.querySelector("[data-problem='case_ignored']")?.textContent).toContain('case "anomaly_demo" is ignored while the Project fraud_demo is selected');
    fireEvent.change(screen.getByLabelText("Project"), { target: { value: "" } });
    await waitFor(() => {
      expect(screen.getByLabelText<HTMLSelectElement>("Case").disabled).toBe(false);
    });
    // the overridden `case` is gone from the address: All projects shows all cases, as it says
    expect(screen.getByTestId("location").textContent).toBe("/models");
    expect(screen.getByLabelText<HTMLSelectElement>("Case").value).toBe("");
    expect(document.querySelector("[data-scope-ignored]")).toBeNull();
    await waitFor(() => {
      expect(reads(calls).some((c) => c.url === "/api/candidates?limit=50&offset=0")).toBe(true);
    });
    expect(reads(calls).some((c) => c.url.includes("case=anomaly_demo"))).toBe(false);
  });

  it("keeps a Case that agrees with the Project (nothing was overridden), and the Case filter alone when no Project is selected", async () => {
    const { fetch, calls } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch), "/models?case=fraud_demo&project=fraud_demo");
    await screen.findByRole("table", { name: "Candidates" });
    expect(document.querySelector("[data-scope-ignored]")).toBeNull();
    fireEvent.change(screen.getByLabelText("Project"), { target: { value: "" } });
    expect(screen.getByTestId("location").textContent).toBe("/models?case=fraud_demo");
    await waitFor(() => {
      expect(reads(calls).some((c) => c.url === "/api/candidates?limit=50&offset=0&case=fraud_demo")).toBe(true);
    });
  });

  it("never shows the rows of the previous selection while another one loads", async () => {
    const byProject = (call: Call) => {
      const project = queryOf(call).get("project");
      return json(
        200,
        candidates([
          project === "fraud_demo"
            ? candidateItem({ candidate: DIGEST_B, case: "fraud_demo", model_id: "xgboost" })
            : candidateItem({ candidate: DIGEST_A, case: "anomaly_demo", model_id: "iforest" }),
        ]),
      );
    };
    const { fetch } = scriptedFetch(readRoutes({ "GET /api/candidates": byProject }));
    renderApp(createApiClient(fetch), "/models?project=anomaly_demo");
    await waitFor(() => {
      expect(document.querySelector(`th code[title='${DIGEST_A}']`)).not.toBeNull();
    });
    fireEvent.change(screen.getByLabelText("Project"), { target: { value: "fraud_demo" } });
    // right after the change the anomaly_demo row is not shown for fraud_demo (another query, not the cached rows)
    expect(document.querySelector(`th code[title='${DIGEST_A}']`)).toBeNull();
    await waitFor(() => {
      expect(document.querySelector(`th code[title='${DIGEST_B}']`)).not.toBeNull();
    });
    expect(document.querySelector(`th code[title='${DIGEST_A}']`)).toBeNull();
    // and back: the rows of anomaly_demo return only as anomaly_demo's
    fireEvent.change(screen.getByLabelText("Project"), { target: { value: "anomaly_demo" } });
    expect(document.querySelector(`th code[title='${DIGEST_B}']`)).toBeNull();
    await waitFor(() => {
      expect(document.querySelector(`th code[title='${DIGEST_A}']`)).not.toBeNull();
    });
  });

  it("separates the answers of two models of one project", async () => {
    const byModel = (call: Call) =>
      json(
        200,
        candidates([
          queryOf(call).get("model") === "lightgbm"
            ? candidateItem({ candidate: DIGEST_B, case: "fraud_demo", model_id: "lightgbm" })
            : candidateItem({ candidate: DIGEST_A, case: "fraud_demo", model_id: "xgboost" }),
        ]),
      );
    const { fetch } = scriptedFetch(readRoutes({ "GET /api/candidates": byModel }));
    renderApp(createApiClient(fetch), "/models?project=fraud_demo&model=xgboost");
    await waitFor(() => {
      expect(document.querySelector(`th code[title='${DIGEST_A}']`)).not.toBeNull();
    });
    fireEvent.change(screen.getByLabelText("Model"), { target: { value: "lightgbm" } });
    expect(document.querySelector(`th code[title='${DIGEST_A}']`)).toBeNull();
    await waitFor(() => {
      expect(document.querySelector(`th code[title='${DIGEST_B}']`)).not.toBeNull();
    });
  });

  it("keeps polling the selected scope on the interval", async () => {
    const { fetch, calls } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch), "/models?project=fraud_demo&model=lightgbm", { defaultMs: 25, killSwitchMs: 3_600_000 });
    await waitFor(
      () => {
        const polled = reads(calls).filter((c) => c.url.startsWith("/api/candidates"));
        expect(polled.length).toBeGreaterThanOrEqual(3);
        expect(polled.every((c) => c.url === "/api/candidates?limit=50&offset=0&project=fraud_demo&model=lightgbm")).toBe(true);
      },
      { timeout: 3000 },
    );
  });

  it("shows the console's own error panel, with its reason, when the backend refuses a scope (422)", async () => {
    const { fetch } = scriptedFetch(
      readRoutes({
        "GET /api/candidates": () => json(422, { error: "invalid_request", reasons: ["model is not a model of the project"] }),
      }),
    );
    renderApp(createApiClient(fetch), "/models?project=fraud_demo&model=xgboost");
    const panel = await screen.findByRole("alert");
    expect(panel.getAttribute("data-kind")).toBe("invalid");
    expect(within(panel).getByText("HTTP 422 · invalid_request")).toBeTruthy();
    expect(within(panel).getByText("model is not a model of the project")).toBeTruthy();
    // the selector is still there to change the selection
    expect((screen.getByLabelText<HTMLSelectElement>("Project")).value).toBe("fraud_demo");
  });

  it("does not make a request at all when the client is given a selection the backend would refuse", async () => {
    const { fetch, calls } = scriptedFetch(readRoutes());
    const api = createApiClient(fetch);
    await expect(api.candidates({ limit: 10, offset: 0, project: "fraud_demo", model: "iforest" })).rejects.toMatchObject({ status: 422, code: "invalid_scope" });
    await expect(api.releases({ limit: 10, offset: 0, model: "xgboost" })).rejects.toMatchObject({ code: "invalid_scope" });
    await expect(api.cases({ project: "nowhere" as never })).rejects.toMatchObject({ code: "invalid_scope" });
    await expect(api.ledgerJobs({ limit: 10, offset: 0, project: "fraud_demo", case: "anomaly_demo" })).rejects.toMatchObject({ code: "invalid_scope" });
    expect(calls).toEqual([]);
    await api.ledgerJobs({ limit: 10, offset: 0, project: "fraud_demo", case: "fraud_demo" });
    expect(calls.map((c) => c.url)).toEqual(["/api/ledger/jobs?limit=10&offset=0&case=fraud_demo&project=fraud_demo"]);
  });
});
