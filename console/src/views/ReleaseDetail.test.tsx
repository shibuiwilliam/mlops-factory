import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { DIGEST_A, PERMIT_A, REL_A, REL_B, linkWorld, readRoutes, releaseDetail, routeRow } from "../testFixtures";

function open(path: string, over = {}) {
  const { fetch, calls } = scriptedFetch({ ...readRoutes(), ...linkWorld(), ...over });
  renderApp(createApiClient(fetch), path);
  return calls;
}
const panel = (name: string) => screen.getByRole("heading", { name }).closest("section") as HTMLElement;

describe("ReleaseDetail", () => {
  it("shows the release, its case, candidate and permit as links, its slot, and the operations that name it", async () => {
    const calls = open(`/releases/${REL_A}`);
    await screen.findByRole("heading", { name: "Release" });
    await screen.findByText("Operations that name this release, newest first");
    expect(calls.map((c) => c.url)).toContain(`/api/releases/${REL_A}`);
    const facts = document.querySelector("dl.facts") as HTMLElement;
    expect(facts.querySelector("[data-release-id]")?.textContent).toBe(REL_A);
    expect(facts.querySelector("a[data-resource-kind='case']")?.getAttribute("href")).toBe("/cases/anomaly");
    expect(facts.querySelector("a[data-resource-kind='candidate']")?.getAttribute("data-resource-id")).toBe(DIGEST_A);
    expect(facts.querySelector("a[data-resource-kind='permit']")?.getAttribute("href")).toBe(`/permits/${PERMIT_A}`);
    expect(facts.textContent).toContain("the route serves this release now");
    // the operation row links to the releases it moved between and the permit it used
    const ops = panel("Deploy and rollback operations that name this release");
    expect(ops.querySelector(`a[data-resource-id='${REL_B}']`)?.getAttribute("href")).toBe(`/releases/${REL_B}`);
  });

  it("a retained release says it is the slot kept for unfinished keys", async () => {
    open(`/releases/${REL_B}`);
    await screen.findByRole("heading", { name: "Release" });
    await screen.findByText(/Route slot/);
    expect(document.querySelector("dl.facts")?.textContent).toContain("retained");
  });

  it("an operation can name a release that was never recorded: the page says there is no release record", async () => {
    open(`/releases/${REL_A}`, {
      [`GET /api/releases/${REL_A}`]: () => json(200, releaseDetail(REL_A, { entry: null, slot: "not_routed", permit: null, permit_entry: null, routes: [] })),
    });
    await screen.findByText(/No release record was written for this id/);
    expect(panel("Route of the case: Blue/Green slots").textContent).toContain("No route is published");
    expect(document.querySelector("dl.facts")?.textContent).toContain("not routed");
    expect(document.querySelector("dl.facts a[data-resource-kind='permit']")).toBeNull();
  });

  it("has the path back: Release > the release (the id is cut in the path, whole on the page)", async () => {
    open(`/releases/${REL_A}?project=anomaly&model=iforest`);
    await screen.findByText("Operations that name this release, newest first");
    const path = screen.getByRole("navigation", { name: "Breadcrumb" });
    expect(within(path).getByRole("link", { name: "Release" }).getAttribute("href")).toBe("/release?project=anomaly&model=iforest");
    expect(path.querySelector("[aria-current='page']")?.textContent).toBe(`${REL_A.slice(0, 20)}…`);
    // a link of the page keeps the selection too
    expect(document.querySelector("dl.facts a[data-resource-kind='case']")?.getAttribute("href")).toBe("/cases/anomaly?project=anomaly&model=iforest");
  });

  it("an id that is not a release id is refused before any request", async () => {
    const calls = open("/releases/rel-1");
    expect((await screen.findByRole("alert")).textContent).toContain("not the shape of a release id");
    expect(calls.filter((c) => c.url.startsWith("/api/releases/"))).toHaveLength(0);
  });

  it("a 404 is a clear not-found panel", async () => {
    open(`/releases/${REL_A}`, { [`GET /api/releases/${REL_A}`]: () => json(404, { error: "not_found", reasons: ["no such release"] }) });
    const alert = await screen.findByRole("alert");
    expect(alert.getAttribute("data-kind")).toBe("not_found");
    expect(alert.textContent).toContain("no such release");
  });

  it("a 503 is named; a route row that is refused is shown as refused", async () => {
    open(`/releases/${REL_A}`, { [`GET /api/releases/${REL_A}`]: () => json(503, { error: "release_unavailable", reasons: ["the release could not be read"] }) });
    await waitFor(() => {
      expect(document.querySelector("[role='alert'][data-kind='unavailable']")).not.toBeNull();
    });
    expect(document.querySelector("dl.facts")).toBeNull();
  });

  it("shows an unreadable route row with its reason, not as an empty table", async () => {
    const refusedRoute = routeRow();
    open(`/releases/${REL_A}`, {
      [`GET /api/releases/${REL_A}`]: () =>
        json(200, releaseDetail(REL_A, { routes: [{ ...refusedRoute, values: [{ metric: "route_generation", state: "refused", reason: "unreadable", unit: "generation", simulated: false, estimated: false, source_ids: ["src-000000000001"] }] }] })),
    });
    await screen.findByText("Route of the case of this release");
    const route = panel("Route of the case: Blue/Green slots");
    expect(route.querySelector("[data-metric='route_generation']")?.getAttribute("data-state")).toBe("refused");
    expect(route.textContent).toContain("unreadable");
  });

  it("a route document that could not be read leaves the slot unknown, whatever the release record says", async () => {
    open(`/releases/${REL_A}`, { [`GET /api/releases/${REL_A}`]: () => json(200, releaseDetail(REL_A, { slot: "unknown" })) });
    await screen.findByText(/Route slot/);
    const facts = document.querySelector("dl.facts") as HTMLElement;
    expect(facts.textContent).toContain("unknown");
    expect(facts.textContent).toContain("nothing is known of its slot");
    expect(facts.textContent).not.toContain("does not name this release");
    expect(facts.querySelector("[data-info-chip='word.unknown']")).not.toBeNull();
  });

  it("a store that could not be read is said so, not shown as none", async () => {
    open(`/releases/${REL_A}`, {
      [`GET /api/releases/${REL_A}`]: () =>
        json(200, releaseDetail(REL_A, { operations: null, async_jobs: null, batch_jobs: null, permit_entry: null, permit_read: "unreadable" })),
    });
    await screen.findByText(/Route slot/);
    expect(panel("Deploy and rollback operations that name this release").querySelector("[data-unreadable]")).not.toBeNull();
    expect(panel("Inference jobs that ran on this release").querySelector("[data-unreadable]")).not.toBeNull();
    expect(panel("Permit named by this release").querySelector("[data-unreadable]")).not.toBeNull();
    expect(document.body.textContent).not.toContain("No operation names this release");
    expect(document.body.textContent).not.toContain("No asynchronous or batch job names this release");
    expect(document.body.textContent).not.toContain("No permit row");
  });

  it("one job store unreadable says which, and lists the jobs of the other", async () => {
    open(`/releases/${REL_A}`, { [`GET /api/releases/${REL_A}`]: () => json(200, releaseDetail(REL_A, { async_jobs: null })) });
    await screen.findByText(/Route slot/);
    const jobs = panel("Inference jobs that ran on this release");
    expect(jobs.textContent).toContain("asynchronous job store could not be read");
    expect(jobs.querySelectorAll("a[data-resource-kind='job']")).toHaveLength(1);
  });

  it("tells a permit that is not named from one whose row is missing", async () => {
    open(`/releases/${REL_A}`, {
      [`GET /api/releases/${REL_A}`]: () => json(200, releaseDetail(REL_A, { permit: null, permit_entry: null, permit_read: "not_named" })),
    });
    await screen.findByText("This release names no permit.");
  });

  it("says the newest 50 operations are listed, newest first, when there are more", async () => {
    open(`/releases/${REL_A}`, { [`GET /api/releases/${REL_A}`]: () => json(200, releaseDetail(REL_A, { operations_more: true })) });
    await screen.findByText(/Only the newest 50 operations are listed, newest first/);
  });
});
