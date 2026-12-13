import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import * as fx from "../testFixtures";
import type { ScreenState } from "../testFixtures";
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
    expect(document.querySelector("dl.facts a[data-resource-kind='case']")?.getAttribute("href")).toBe("/cases/anomaly_demo");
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

// ---- Y26: the texts of the view are messages of the catalog, in English and in Japanese -------------------------
const world = (over: Parameters<typeof fx.permitDetail>[1] = {}) => ({
  ...fx.readRoutes(),
  ...fx.linkWorld(),
  [`GET /api/permits/${fx.PERMIT_A}`]: () => json(200, fx.permitDetail(fx.PERMIT_A, over)),
});
const states: readonly ScreenState[] = [
  {
    name: "the permit with its operations and release records",
    routes: world({ operations_more: true, releases_more: true }),
    ready: ["[data-panel='permit-releases']", "[data-more='true']"],
    expected: [
      "views.permit_detail.title",
      "views.permit_detail.trail_release",
      "views.permit_detail.note_before",
      "views.permit_detail.note_after",
      "views.permit_detail.permit_id",
      "views.permit_detail.case",
      "views.permit_detail.candidate",
      "views.permit_detail.entry_title",
      "views.permit_detail.entry_caption",
      "views.permit_detail.operations_title",
      "views.permit_detail.operations_caption",
      "views.permit_detail.operations_more",
      "views.permit_detail.releases_title",
      "views.permit_detail.releases_caption",
      "views.permit_detail.releases_more",
    ],
  },
  {
    name: "nothing names the permit",
    routes: world({ operations: [], releases: [], case: null, candidate: null }),
    ready: ["[data-empty='true']"],
    expected: [
      "views.permit_detail.not_recorded",
      "views.permit_detail.operations_empty",
      "views.permit_detail.releases_empty",
    ],
  },
  {
    name: "an id that is not a permit",
    path: "/permits/nowhere",
    routes: world(),
    ready: ["[data-kind='invalid']"],
    expected: ["views.permit_detail.title", "views.permit_detail.trail_release", "views.permit_detail.not_a_permit"],
  },
];

fx.describeScreenTexts({
  view: "PermitDetail",
  sources: ["src/views/PermitDetail.tsx"],
  prefix: "views.permit_detail.",
  path: `/permits/${fx.PERMIT_A}`,
  states,
});
