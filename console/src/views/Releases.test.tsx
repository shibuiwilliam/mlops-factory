import { fireEvent, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import * as fx from "../testFixtures";
import type { ScreenState } from "../testFixtures";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { measured, notMeasured, readRoutes, refused, releases, row, rowsPage } from "../testFixtures";

function open(over = {}, path = "/release") {
  const { fetch, calls } = scriptedFetch(readRoutes(over));
  renderApp(createApiClient(fetch), path);
  return calls;
}
const panel = (name: string) => screen.getByRole("heading", { name }).closest("section") as HTMLElement;

describe("Releases", () => {
  it("shows routes (Blue/Green slots and generation), release records, permits and experiments", async () => {
    open();
    await screen.findByRole("heading", { name: "Routes: Blue/Green slots and route generation" });
    const routes = panel("Routes: Blue/Green slots and route generation");
    expect(routes.textContent).toContain("blue");
    expect(routes.querySelector("[data-metric='route_generation']")?.textContent).toContain("2");
    expect(await screen.findByRole("table", { name: "Release records" })).toBeTruthy();
    expect(panel("Permits").textContent).toContain("unknown");
    expect(panel("A/B experiments").textContent).toContain("No rows on this page.");
    expect(panel("Deploy and rollback operations").textContent).toContain("No rows on this page.");
  });

  it("a permit whose status is unknown is shown as unknown (and the page says it is not valid)", async () => {
    open();
    await screen.findByRole("table", { name: "Permits" });
    const permits = panel("Permits");
    expect(permits.querySelector("dd")?.textContent).toBe("unknown");
    expect(permits.textContent).toContain("shown as unknown, not as valid");
  });

  it("active operations: an unreadable list is an unreadable panel, not an empty table", async () => {
    open({
      "GET /api/releases": () =>
        json(200, releases({ operations_active: null, operations_active_total: notMeasured("operations_active_total", "unavailable") })),
    });
    await screen.findByText("Unreadable: active operations");
    expect(panel("Operations in progress").querySelector("table")).toBeNull();
    expect(panel("Operations in progress").textContent).toContain("unavailable");
  });

  it("active operations are listed when there are some", async () => {
    open({
      "GET /api/releases": () =>
        json(
          200,
          releases({
            operations_active: [row("row-0000000000a9", { section: "operations", family: "release", dimensions: { operation: "deploy", state: "switching" }, values: [measured("age", 4, "s")] })],
            operations_active_total: measured("operations_active_total", 1),
          }),
        ),
    });
    await screen.findByRole("table", { name: "Operations in progress" });
    expect(panel("Operations in progress").textContent).toContain("switching");
  });

  it("null permits (ledger table missing) is unreadable, with the reason, and no total of 0", async () => {
    open({ "GET /api/releases/permits": () => json(200, rowsPage(null)) });
    await screen.findByText("Unreadable: Permits");
    const permits = panel("Permits");
    expect(permits.querySelector("table.rows")).toBeNull();
    expect(permits.textContent).toContain("unavailable");
    expect(permits.querySelector("[data-refused-count]")?.textContent).toContain("not measured");
    expect(permits.textContent).not.toMatch(/Total: measured 0/);
  });

  it("refused rows are counted, shown and listed as refused rows", async () => {
    open({
      "GET /api/releases/operations": () =>
        json(200, rowsPage([row("row-0000000000b1", { section: "operations", values: [refused("row", "unreadable", "row")] })])),
    });
    await screen.findByRole("table", { name: "Deploy and rollback operations" });
    const ops = panel("Deploy and rollback operations");
    expect(ops.querySelector("[data-refused-count]")?.textContent).toContain("1");
    expect(ops.querySelector("[data-refused-count]")?.textContent).toContain("cannot be verified or read");
    expect(ops.querySelector("tr[data-refused='true']")).not.toBeNull();
  });

  it("each list pages on its own and the address keeps them apart", async () => {
    const calls = open({
      "GET /api/releases/permits": () =>
        json(200, { ...rowsPage([row("row-0000000000d1", { section: "permits" })]), total: measured("total", 120) }),
    });
    await screen.findByRole("table", { name: "Permits" });
    expect(calls.map((c) => c.url)).toContain("/api/releases/permits?limit=50&offset=0");
    const next = screen.getByRole("navigation", { name: "Permits pages" }).querySelectorAll("button")[1] as HTMLButtonElement;
    fireEvent.click(next);
    await waitFor(() => {
      expect(calls.map((c) => c.url)).toContain("/api/releases/permits?limit=50&offset=50");
    });
    expect(screen.getByTestId("location").textContent).toBe("/release?pm_limit=50&pm_offset=50");
    // the other lists stayed on their first page
    expect(calls.filter((c) => c.url.startsWith("/api/releases/operations")).every((c) => c.url.endsWith("offset=0"))).toBe(true);
  });

  it("names a 503 of the releases and still shows the other lists", async () => {
    open({ "GET /api/releases": () => json(503, { error: "dashboard_unavailable", reasons: [] }) });
    await screen.findByText(/dashboard_unavailable/);
    expect(await screen.findByRole("table", { name: "Permits" })).toBeTruthy();
  });

  it("a failed refresh marks the shown permits STALE (after a success)", async () => {
    let failing = false;
    const { fetch } = scriptedFetch(
      readRoutes({
        "GET /api/releases/permits": () =>
          failing ? json(503, { error: "ledger_down", reasons: [] }) : json(200, rowsPage([row("row-0000000000d1", { section: "permits" })])),
      }),
    );
    const { queryClient } = renderApp(createApiClient(fetch), "/release", { defaultMs: 30, killSwitchMs: 3_600_000 });
    await screen.findByRole("table", { name: "Permits" });
    expect(panel("Permits").querySelector("[data-stale='true']")).toBeNull();
    failing = true;
    await waitFor(() => {
      expect(panel("Permits").querySelector("[data-stale='true']")).not.toBeNull();
    });
    expect(panel("Permits").textContent).toContain("STALE");
    expect(panel("Permits").querySelector("table.rows")).not.toBeNull(); // the old rows stay, marked
    expect(queryClient).toBeTruthy();
  });
});

// ---- Y26: the texts of the view are messages of the catalog, in English and in Japanese -------------------------
const never = () => new Promise<Response>(() => undefined);
const states: readonly ScreenState[] = [
  {
    name: "routes, release records, permits and experiments",
    routes: fx.readRoutes(),
    ready: ["#release-routes", "#release-permits-title", "table.rows"],
    expected: [
      "views.releases.title",
      "views.releases.routes_title",
      "views.releases.routes_caption",
      "views.releases.active_title",
      "views.releases.active_none",
      "views.releases.records",
      "views.releases.operations",
      "views.releases.permits",
      "views.releases.permits_note",
      "views.releases.experiments",
    ],
  },
  {
    name: "no route and the active operations unreadable",
    routes: fx.readRoutes({
      "GET /api/releases": () =>
        json(
          200,
          fx.releases({
            routes: [],
            operations_active: null,
            operations_active_total: fx.notMeasured("operations_active_total", "unavailable"),
          }),
        ),
    }),
    ready: ["[data-unreadable='true']", "[data-empty='true']"],
    expected: ["views.releases.routes_none", "views.releases.active_unreadable_what"],
  },
  {
    name: "an operation in progress",
    routes: fx.readRoutes({
      "GET /api/releases": () =>
        json(
          200,
          fx.releases({
            operations_active: [
              fx.row("row-0000000000a9", {
                section: "operations",
                family: "release",
                dimensions: { operation: "deploy", state: "switching" },
                values: [fx.measured("age", 4, "s")],
              }),
            ],
            operations_active_total: fx.measured("operations_active_total", 1),
          }),
        ),
    }),
    ready: ["section[aria-labelledby='release-active'] table.rows"],
    expected: ["views.releases.active_caption"],
  },
  {
    name: "nothing has answered yet",
    routes: fx.readRoutes({ "GET /api/releases": never }),
    ready: ["[role='status']"],
    expected: ["views.releases.loading"],
  },
];

fx.describeScreenTexts({
  view: "Releases",
  sources: ["src/views/Releases.tsx"],
  prefix: "views.releases.",
  path: "/release",
  states,
});
