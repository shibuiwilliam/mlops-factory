import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import * as fx from "../testFixtures";
import type { ScreenState } from "../testFixtures";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { DIGEST_A, DIGEST_C, PERMIT_A, caseDetail, linkWorld, measured, notMeasured, readRoutes } from "../testFixtures";

function open(path: string, over = {}) {
  const { fetch, calls } = scriptedFetch({ ...readRoutes(), ...linkWorld(), ...over });
  renderApp(createApiClient(fetch), path);
  return calls;
}
const link = (root: ParentNode, kind: string) => [...root.querySelectorAll<HTMLAnchorElement>(`a[data-resource-kind='${kind}']`)];

describe("CaseDetail", () => {
  it("shows the facts of the case, its models and candidates as links, and what belongs to it", async () => {
    const calls = open("/cases/anomaly_demo");
    await screen.findByRole("heading", { name: "Case" });
    await screen.findByText(/Newest candidates of anomaly/);
    expect(calls.map((c) => c.url)).toContain("/api/cases/anomaly_demo");
    const main = screen.getByRole("main");
    // the models of the case are links that set the Project and Model (they are not details by id)
    const models = link(main, "model").map((a) => a.getAttribute("href"));
    expect(models).toContain("/models?project=anomaly_demo&model=robust-distance");
    expect(models).toContain("/models?project=anomaly_demo&model=iforest");
    // the candidates, the workflow and the loops are links to their own screens
    expect(link(main, "candidate").map((a) => a.getAttribute("data-resource-id"))).toEqual(expect.arrayContaining([DIGEST_A, DIGEST_C]));
    expect(link(main, "workflow").length).toBeGreaterThan(0);
    expect(link(main, "experiment").map((a) => a.getAttribute("href"))).toContain("/experiments/req-forecast");
    expect(link(main, "release").length).toBeGreaterThan(0);
    // a release record of the case names its permit
    expect(link(main, "permit").map((a) => a.getAttribute("href"))).toContain(`/permits/${PERMIT_A}`);
  });

  it("has a path back: Cases > the case, and the list is a link", async () => {
    open("/cases/anomaly_demo?project=anomaly_demo");
    await screen.findByRole("heading", { name: "Case" });
    const path = within(screen.getByRole("navigation", { name: "Breadcrumb" }));
    expect(path.getByRole("link", { name: "Cases" }).getAttribute("href")).toBe("/cases?project=anomaly_demo");
    expect(screen.getByRole("navigation", { name: "Breadcrumb" }).textContent).toContain("anomaly_demo");
    expect(screen.getByRole("navigation", { name: "Breadcrumb" }).querySelector("[aria-current='page']")?.textContent).toBe("anomaly_demo");
  });

  it("says a short list is short and links to the whole list of the Project", async () => {
    open("/cases/anomaly_demo");
    await screen.findByText(/Newest candidates of anomaly/);
    const more = document.querySelector("[data-more]") as HTMLElement;
    expect(more.textContent).toContain("Only the newest are listed");
    expect(more.querySelector("a[data-list-link='/models']")?.getAttribute("href")).toBe("/models?project=anomaly_demo");
  });

  it("says what is not there: no candidate, and a value that is not measured is not a link", async () => {
    const base = caseDetail("anomaly_demo");
    open("/cases/anomaly_demo", {
      "GET /api/cases/anomaly_demo": () =>
        json(200, {
          ...base,
          candidates: [],
          candidates_more: false,
          item: { ...base.item, current_candidate: notMeasured("current_candidate", "not_recorded", "digest"), baseline_model: measured("baseline_model", "text-sha256:0123456789abcdef", "model_id") },
        }),
    });
    await screen.findByText("No candidate of this case is on record.");
    const facts = document.querySelector("dl.facts") as HTMLElement;
    expect(facts.querySelector("[data-metric='current_candidate']")?.getAttribute("data-state")).toBe("not_measured");
    expect(facts.querySelector("[data-metric='current_candidate'] a")).toBeNull();
    // a marker is shown as the marker with the reason, never as a link
    const baseline = facts.querySelector("[data-metric='baseline_model']") as HTMLElement;
    expect(baseline.querySelector("a")).toBeNull();
    expect(baseline.querySelector("[data-resource-link='no']")?.textContent).toContain("marker");
  });

  it("an id that is not a case is refused before any request", async () => {
    const calls = open("/cases/nowhere");
    expect((await screen.findByRole("alert")).textContent).toContain("not the shape of a case id");
    expect(calls.filter((c) => c.url.startsWith("/api/cases/"))).toHaveLength(0);
  });

  it("a markup id in the address is not echoed and not requested", async () => {
    const calls = open("/cases/%3Cimg%20src=x%20onerror=alert(1)%3E");
    expect((await screen.findByRole("alert")).textContent).not.toContain("onerror");
    expect(document.querySelector("img")).toBeNull();
    expect(calls.filter((c) => c.url.startsWith("/api/cases/"))).toHaveLength(0);
  });

  it("a 404 is a clear not-found panel with the way back, not a blank page", async () => {
    open("/cases/fraud_demo", { "GET /api/cases/fraud_demo": () => json(404, { error: "not_found", reasons: ["no such case"] }) });
    const alert = await screen.findByRole("alert");
    expect(alert.getAttribute("data-kind")).toBe("not_found");
    expect(alert.textContent).toContain("Not found");
    expect(alert.textContent).toContain("no such case");
    expect(screen.getByRole("heading", { name: "Case" })).toBeTruthy();
    expect(within(screen.getByRole("navigation", { name: "Breadcrumb" })).getByRole("link", { name: "Cases" })).toBeTruthy();
  });

  it("a 503 is named and shows no case", async () => {
    open("/cases/anomaly_demo", { "GET /api/cases/anomaly_demo": () => json(503, { error: "dashboard_unavailable", reasons: [] }) });
    await waitFor(() => {
      expect(document.querySelector("[role='alert'][data-kind='unavailable']")).not.toBeNull();
    });
    expect(document.querySelector("dl.facts")).toBeNull();
  });

  it("says it is addressed by its id and not filtered by Project when a Project is selected", async () => {
    open("/cases/anomaly_demo?project=fraud_demo");
    await screen.findByRole("heading", { name: "Case" });
    const note = document.querySelector("[data-scope-detail]") as HTMLElement;
    expect(note.textContent).toContain("not filtered by Project");
  });

  it("a list whose store could not be read is unreadable, not none", async () => {
    const base = caseDetail("anomaly_demo");
    open("/cases/anomaly_demo", {
      "GET /api/cases/anomaly_demo": () => json(200, { ...base, candidates: null, workflows: null, loops: null }),
    });
    await screen.findByText(/Newest release records of anomaly/);
    for (const title of ["Newest candidates", "Newest pipeline workflows", "Newest experiment loops"]) {
      expect(screen.getByRole("heading", { name: title }).closest("section")?.querySelector("[data-unreadable]"), title).not.toBeNull();
    }
    expect(document.body.textContent).not.toContain("No candidate of this case is on record");
    expect(document.body.textContent).not.toContain("No pipeline workflow of this case is on record");
  });

  it("says the release records are the newest, newest first", async () => {
    open("/cases/anomaly_demo");
    await screen.findByRole("heading", { name: "Newest release records, newest first" });
  });
});

// ---- Y26: the texts of the view are messages of the catalog, in English and in Japanese -------------------------
const world = (over: Record<string, () => Response> = {}) => ({ ...fx.readRoutes(), ...fx.linkWorld(), ...over });
const caseAnswer = (over: Parameters<typeof fx.caseDetail>[1]) => ({
  "GET /api/cases/anomaly_demo": () => json(200, fx.caseDetail("anomaly_demo", over)),
});
const anomaly_demo = { case: "anomaly_demo" } as const;
const states: readonly ScreenState[] = [
  {
    name: "the case with its lists",
    routes: world(),
    ready: ["[data-placed='case-stages']", "[data-more='true']"],
    expected: [
      "views.case_detail.title",
      "views.case_detail.trail_cases",
      "views.case_detail.stages_title",
      "views.case_detail.newest_workflow",
      "views.case_detail.routes_title",
      ["views.case_detail.routes_caption", anomaly_demo],
      "views.case_detail.candidates_title",
      ["views.case_detail.candidates_caption", anomaly_demo],
      "views.case_detail.only_newest",
      ["views.case_detail.candidates_all", anomaly_demo],
      "views.case_detail.releases_title",
      ["views.case_detail.releases_caption", anomaly_demo],
      "views.case_detail.workflows_title",
      ["views.case_detail.workflows_caption", anomaly_demo],
      "views.case_detail.loops_title",
      ["views.case_detail.loops_caption", anomaly_demo],
    ],
  },
  {
    name: "every list is cut short",
    routes: world(caseAnswer({ candidates_more: true, releases_more: true, workflows_more: true, loops_more: true })),
    ready: ["[data-list-link='/development']"],
    expected: [
      ["views.case_detail.candidates_all", anomaly_demo],
      ["views.case_detail.releases_all", anomaly_demo],
      ["views.case_detail.workflows_all", anomaly_demo],
      ["views.case_detail.loops_all", anomaly_demo],
    ],
  },
  {
    name: "nothing is on record",
    routes: world(caseAnswer({ routes: [], releases: [], candidates: [], workflows: [], loops: [] })),
    ready: ["[data-empty='true']"],
    expected: [
      "views.case_detail.stages_empty",
      "views.case_detail.routes_empty",
      "views.case_detail.candidates_empty",
      "views.case_detail.releases_empty",
      "views.case_detail.workflows_empty",
      "views.case_detail.loops_empty",
    ],
  },
  {
    name: "the lists could not be read",
    routes: world(caseAnswer({ candidates: null, workflows: null, loops: null })),
    ready: ["[data-unreadable='true']"],
    expected: ["views.case_detail.stages_unreadable"],
  },
  {
    name: "the newest workflow could not be read",
    routes: world(caseAnswer({ workflows: [fx.workflow({ integrity: "unreadable" })] })),
    ready: ["[data-unreadable='true']"],
    expected: ["views.case_detail.stages_newest_unreadable"],
  },
  {
    name: "an id that is not a case",
    path: "/cases/nowhere",
    routes: world(),
    ready: ["[data-kind='invalid']"],
    expected: ["views.case_detail.title", "views.case_detail.trail_cases", "views.case_detail.not_a_case"],
  },
];

fx.describeScreenTexts({
  view: "CaseDetail",
  sources: ["src/views/CaseDetail.tsx"],
  prefix: "views.case_detail.",
  path: "/cases/anomaly_demo",
  states,
});
