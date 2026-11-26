import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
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
    const calls = open("/cases/anomaly");
    await screen.findByRole("heading", { name: "Case" });
    await screen.findByText(/Newest candidates of anomaly/);
    expect(calls.map((c) => c.url)).toContain("/api/cases/anomaly");
    const main = screen.getByRole("main");
    // the models of the case are links that set the Project and Model (they are not details by id)
    const models = link(main, "model").map((a) => a.getAttribute("href"));
    expect(models).toContain("/models?project=anomaly&model=robust-distance");
    expect(models).toContain("/models?project=anomaly&model=iforest");
    // the candidates, the workflow and the loops are links to their own screens
    expect(link(main, "candidate").map((a) => a.getAttribute("data-resource-id"))).toEqual(expect.arrayContaining([DIGEST_A, DIGEST_C]));
    expect(link(main, "workflow").length).toBeGreaterThan(0);
    expect(link(main, "experiment").map((a) => a.getAttribute("href"))).toContain("/experiments/req-forecast");
    expect(link(main, "release").length).toBeGreaterThan(0);
    // a release record of the case names its permit
    expect(link(main, "permit").map((a) => a.getAttribute("href"))).toContain(`/permits/${PERMIT_A}`);
  });

  it("has a path back: Cases > the case, and the list is a link", async () => {
    open("/cases/anomaly?project=anomaly");
    await screen.findByRole("heading", { name: "Case" });
    const path = within(screen.getByRole("navigation", { name: "Breadcrumb" }));
    expect(path.getByRole("link", { name: "Cases" }).getAttribute("href")).toBe("/cases?project=anomaly");
    expect(screen.getByRole("navigation", { name: "Breadcrumb" }).textContent).toContain("anomaly");
    expect(screen.getByRole("navigation", { name: "Breadcrumb" }).querySelector("[aria-current='page']")?.textContent).toBe("anomaly");
  });

  it("says a short list is short and links to the whole list of the Project", async () => {
    open("/cases/anomaly");
    await screen.findByText(/Newest candidates of anomaly/);
    const more = document.querySelector("[data-more]") as HTMLElement;
    expect(more.textContent).toContain("Only the newest are listed");
    expect(more.querySelector("a[data-list-link='/models']")?.getAttribute("href")).toBe("/models?project=anomaly");
  });

  it("says what is not there: no candidate, and a value that is not measured is not a link", async () => {
    const base = caseDetail("anomaly");
    open("/cases/anomaly", {
      "GET /api/cases/anomaly": () =>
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
    open("/cases/fraud", { "GET /api/cases/fraud": () => json(404, { error: "not_found", reasons: ["no such case"] }) });
    const alert = await screen.findByRole("alert");
    expect(alert.getAttribute("data-kind")).toBe("not_found");
    expect(alert.textContent).toContain("Not found");
    expect(alert.textContent).toContain("no such case");
    expect(screen.getByRole("heading", { name: "Case" })).toBeTruthy();
    expect(within(screen.getByRole("navigation", { name: "Breadcrumb" })).getByRole("link", { name: "Cases" })).toBeTruthy();
  });

  it("a 503 is named and shows no case", async () => {
    open("/cases/anomaly", { "GET /api/cases/anomaly": () => json(503, { error: "dashboard_unavailable", reasons: [] }) });
    await waitFor(() => {
      expect(document.querySelector("[role='alert'][data-kind='unavailable']")).not.toBeNull();
    });
    expect(document.querySelector("dl.facts")).toBeNull();
  });

  it("says it is addressed by its id and not filtered by Project when a Project is selected", async () => {
    open("/cases/anomaly?project=fraud");
    await screen.findByRole("heading", { name: "Case" });
    const note = document.querySelector("[data-scope-detail]") as HTMLElement;
    expect(note.textContent).toContain("not filtered by Project");
  });

  it("a list whose store could not be read is unreadable, not none", async () => {
    const base = caseDetail("anomaly");
    open("/cases/anomaly", {
      "GET /api/cases/anomaly": () => json(200, { ...base, candidates: null, workflows: null, loops: null }),
    });
    await screen.findByText(/Newest release records of anomaly/);
    for (const title of ["Newest candidates", "Newest pipeline workflows", "Newest experiment loops"]) {
      expect(screen.getByRole("heading", { name: title }).closest("section")?.querySelector("[data-unreadable]"), title).not.toBeNull();
    }
    expect(document.body.textContent).not.toContain("No candidate of this case is on record");
    expect(document.body.textContent).not.toContain("No pipeline workflow of this case is on record");
  });

  it("says the release records are the newest, newest first", async () => {
    open("/cases/anomaly");
    await screen.findByRole("heading", { name: "Newest release records, newest first" });
  });
});
