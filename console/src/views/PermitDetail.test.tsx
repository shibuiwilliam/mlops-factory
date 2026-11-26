import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { DIGEST_A, PERMIT_A, REL_A, linkWorld, notMeasured, permitDetail, permitRow, readRoutes } from "../testFixtures";

function open(path: string, over = {}) {
  const { fetch, calls } = scriptedFetch({ ...readRoutes(), ...linkWorld(), ...over });
  renderApp(createApiClient(fetch), path);
  return calls;
}

describe("PermitDetail", () => {
  it("is view-only: it shows the status, what used the permit, and says where permits are issued and revoked", async () => {
    const calls = open(`/permits/${PERMIT_A}`);
    await screen.findByRole("heading", { name: "Permit" });
    await screen.findByRole("table", { name: "Permit" });
    expect(calls.map((c) => c.url)).toContain(`/api/permits/${PERMIT_A}`);
    const note = document.querySelector("[data-permit-note]") as HTMLElement;
    expect(note.textContent).toContain("view-only");
    expect(note.textContent).toContain("factory permit");
    expect(note.textContent).toContain(":8200");
    // nothing here issues or revokes a permit
    expect(screen.queryAllByRole("button").filter((b) => /issue|revoke|permit/i.test(b.textContent))).toHaveLength(0);
    const table = screen.getByRole("table", { name: "Permit" });
    expect(table.textContent).toContain("used");
    expect(table.querySelector(`a[data-resource-id='${REL_A}']`)?.getAttribute("href")).toBe(`/releases/${REL_A}`);
    expect(table.querySelector(`a[data-resource-id='${DIGEST_A}']`)).not.toBeNull();
  });

  it("links the case and the candidate, and the operations and releases that name the permit", async () => {
    open(`/permits/${PERMIT_A}`);
    await screen.findByRole("table", { name: "Operations that used this permit, newest first" });
    expect(document.querySelector("dl.facts a[data-resource-kind='case']")?.getAttribute("href")).toBe("/cases/anomaly");
    expect(screen.getByRole("table", { name: "Release records that name this permit, newest first" })).toBeTruthy();
  });

  it("a permit whose status cannot be told is shown as unknown, with its reason", async () => {
    const unknown = { ...permitRow(), dimensions: { ...permitRow().dimensions, status: "unknown" }, values: [notMeasured("validity_s", "unavailable", "s")] };
    open(`/permits/${PERMIT_A}`, { [`GET /api/permits/${PERMIT_A}`]: () => json(200, permitDetail(PERMIT_A, { entry: unknown })) });
    const table = await screen.findByRole("table", { name: "Permit" });
    expect(table.textContent).toContain("unknown");
    expect(table.querySelector("[data-metric='validity_s']")?.getAttribute("data-state")).toBe("not_measured");
  });

  it("says when nothing used the permit", async () => {
    open(`/permits/${PERMIT_A}`, { [`GET /api/permits/${PERMIT_A}`]: () => json(200, permitDetail(PERMIT_A, { operations: [], releases: [] })) });
    await screen.findByText("No deploy or rollback operation names this permit.");
    expect(screen.getByText("No release record names this permit.")).toBeTruthy();
  });

  it("an id that is not a permit id is refused before any request", async () => {
    const calls = open("/permits/not-a-permit");
    expect((await screen.findByRole("alert")).textContent).toContain("not the shape of a permit id");
    expect(calls.filter((c) => c.url.startsWith("/api/permits/"))).toHaveLength(0);
  });

  it("a 404 is a clear not-found panel with the way back", async () => {
    open(`/permits/${PERMIT_A}`, { [`GET /api/permits/${PERMIT_A}`]: () => json(404, { error: "not_found", reasons: ["no such permit"] }) });
    const alert = await screen.findByRole("alert");
    expect(alert.getAttribute("data-kind")).toBe("not_found");
    expect(screen.getByRole("navigation", { name: "Breadcrumb" }).textContent).toContain("Release");
  });

  it("a 503 is named", async () => {
    open(`/permits/${PERMIT_A}`, { [`GET /api/permits/${PERMIT_A}`]: () => json(503, { error: "permit_unavailable", reasons: [] }) });
    await waitFor(() => {
      expect(document.querySelector("[role='alert'][data-kind='unavailable']")).not.toBeNull();
    });
  });

  it("operations and releases that could not be read are unreadable, not none", async () => {
    open(`/permits/${PERMIT_A}`, { [`GET /api/permits/${PERMIT_A}`]: () => json(200, permitDetail(PERMIT_A, { operations: null, releases: null })) });
    await screen.findByRole("table", { name: "Permit" });
    expect(document.querySelectorAll("[data-unreadable]")).toHaveLength(2);
    expect(document.body.textContent).not.toContain("No deploy or rollback operation names this permit");
  });
});
