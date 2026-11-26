import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createApiClient, json, renderApp, scriptedFetch } from "./testing";
import { killSwitch, readRoutes } from "./testFixtures";
import { NAV } from "./nav";
import { VIEW_ROUTES } from "./routes";

const PATHS = [
  ...VIEW_ROUTES.filter((r) => !r.path.includes(":")).map((r) => r.path),
  ...NAV.filter((n) => n.task !== null).map((n) => n.path),
  "/no/such/view",
];

describe("the layout", () => {
  it("every navigation entry with no task has a route", () => {
    const routed = new Set(VIEW_ROUTES.map((r) => r.path));
    for (const item of NAV.filter((n) => n.task === null)) expect(routed.has(item.path), item.path).toBe(true);
  });

  it.each(PATHS)("%s shows the kill switch banner, read live", async (path) => {
    const { fetch, calls } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch), path);
    const banner = await screen.findByRole("status", { name: "Kill switch" });
    await waitFor(() => {
      expect(banner.getAttribute("data-kill-switch")).toBe("clear");
    });
    expect(calls.map((c) => c.url)).toContain("/api/kill-switch");
  });

  it("the banner changes on every page when the switch is set, while the user stays where they are", async () => {
    let state: "clear" | "set" = "clear";
    const { fetch } = scriptedFetch(readRoutes({ "GET /api/kill-switch": () => json(200, killSwitch(state)) }));
    renderApp(createApiClient(fetch), "/inference", { defaultMs: 3_600_000, killSwitchMs: 30 });
    const banner = await screen.findByRole("status", { name: "Kill switch" });
    await waitFor(() => {
      expect(banner.getAttribute("data-kill-switch")).toBe("clear");
    });
    state = "set";
    await waitFor(() => {
      expect(banner.getAttribute("data-kill-switch")).toBe("set");
    });
    fireEvent.click(screen.getByRole("link", { name: "Ledger" }));
    await screen.findByRole("heading", { name: "Ledger" });
    // the banner polls every 30 ms and shows "(STALE ...)" when an answer is older than two periods, so on a
    // heavily loaded machine the first read can be stale: wait for a fresh answer instead of racing it
    await waitFor(() => {
      expect(screen.getByRole("status", { name: "Kill switch" }).textContent).toContain("Kill switch is SET.");
    });
  });

  it.each([
    ["a 503", () => json(503, { error: "registry_unavailable", reasons: [] })],
    ["a 401", () => json(401, { error: "not_authenticated", reasons: [] })],
  ])("shows the screen and the kill switch when who operations run as cannot be read (%s)", async (_name, answer) => {
    const { fetch } = scriptedFetch(readRoutes({ "GET /api/me": answer }));
    renderApp(createApiClient(fetch), "/");
    await screen.findByRole("heading", { name: "Overview" });
    expect(await screen.findByRole("status", { name: "Kill switch" })).toBeTruthy();
    await waitFor(() => {
      expect(screen.getByTestId("operations-bar").getAttribute("data-operations")).toBe("unknown");
    });
    expect(screen.queryByLabelText("Actor token")).toBeNull();
  });

  it("has the landmarks: banner, navigation, main; the nav marks the current view", async () => {
    const { fetch } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch), "/ledger");
    await screen.findByRole("heading", { name: "Ledger" });
    expect(screen.getByRole("banner")).toBeTruthy();
    expect(screen.getByRole("navigation", { name: "Views" })).toBeTruthy();
    expect(screen.getByRole("main")).toBeTruthy();
    expect(screen.getByRole("link", { name: "Ledger" }).getAttribute("aria-current")).toBe("page");
    expect(screen.getByRole("link", { name: "Overview" }).getAttribute("aria-current")).toBeNull();
  });

  it("keeps the models entry current on a candidate page", async () => {
    const { fetch } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch), `/models/sha256:${"a1b2c3d4".repeat(8)}`);
    await screen.findByRole("heading", { name: "Candidate" });
    const nav = within(screen.getByRole("navigation", { name: "Views" }));
    expect(nav.getByRole("link", { name: "Models" }).getAttribute("aria-current")).toBe("page");
  });

  it("moves the focus to the view after a navigation (a hash route does not reload)", async () => {
    const { fetch } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch), "/");
    await screen.findByRole("heading", { name: "Overview" });
    fireEvent.click(screen.getByRole("link", { name: "Cases" }));
    await screen.findByRole("heading", { name: "Cases" });
    expect(document.activeElement).toBe(screen.getByRole("main"));
  });

  it("every table of every view has a caption and column headers", async () => {
    for (const path of ["/", "/cases", "/models", "/release", "/inference", "/monitoring", "/ledger"]) {
      const { fetch } = scriptedFetch(readRoutes());
      const { unmount } = renderApp(createApiClient(fetch), path);
      await screen.findByRole("heading", { level: 2 });
      await waitFor(() => {
        expect(document.querySelector("table")).not.toBeNull();
      });
      for (const table of document.querySelectorAll("table")) {
        expect(table.querySelector("caption"), path).not.toBeNull();
        expect(table.querySelectorAll("thead th[scope='col']").length, path).toBeGreaterThan(0);
      }
      unmount();
    }
  });
});
