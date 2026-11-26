import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createApiClient } from "./api/client";
import { NAV } from "./nav";
import { ME, ME_AUTO, NO_ACTOR, json, renderApp, scriptedFetch } from "./testing";
import { killSwitch, readRoutes } from "./testFixtures";

const BAR = () => screen.getByTestId("operations-bar");

describe("the console opens with no login and no session", () => {
  it("shows the first screen at once: no sign-in view, no token field, no sign-in or sign-out button", async () => {
    const { fetch, calls } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch));
    await screen.findByRole("heading", { name: "Overview" });
    expect(screen.queryByLabelText(/token/i)).toBeNull();
    expect(screen.queryByRole("button", { name: /sign (in|out)/i })).toBeNull();
    expect(screen.queryByTestId("anonymous-notice")).toBeNull();
    expect(document.querySelector("input[type='password']")).toBeNull();
    // it never asked for a session and it only read
    expect(calls.map((c) => c.url).join(" ")).not.toContain("/api/session");
    expect(calls.every((c) => c.method === "GET")).toBe(true);
  });

  it("names who the operations run as in the header and in the bar", async () => {
    const { fetch } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch));
    await waitFor(() => {
      expect(screen.getByTestId("who").textContent).toBe("operations run as alice · reviewer");
    });
    expect(BAR().getAttribute("data-operations")).toBe("open");
  });

  it("shows read-only, with no actor, when the console resolved nobody", async () => {
    const { fetch } = scriptedFetch(readRoutes({ "GET /api/me": () => json(200, NO_ACTOR) }));
    renderApp(createApiClient(fetch));
    await waitFor(() => {
      expect(screen.getByTestId("who").textContent).toBe("read-only · no operating actor");
    });
    expect(BAR().getAttribute("data-operations")).toBe("disabled");
  });
});

describe("the warning bar (operations are open)", () => {
  it("says, on every page, who operations run as and that anyone who can reach the port can operate", async () => {
    const { fetch } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch), "/ledger");
    await waitFor(() => {
      expect(BAR().textContent).toContain(
        "Operations are open: they run as alice (reviewer). Anyone who can reach this port can operate.",
      );
    });
    expect(screen.getByRole("heading", { name: "Ledger" })).toBeTruthy();
  });

  it.each(NAV.map((n) => n.path))("is on the page %s too (it belongs to the layout, not to the Operations view)", async (path) => {
    const { fetch } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch), path);
    await waitFor(() => {
      expect(BAR().textContent).toContain("Operations are open: they run as alice (reviewer).");
    });
  });

  it("cannot be dismissed: it has no button and no control of any kind", async () => {
    const { fetch } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch));
    await waitFor(() => {
      expect(BAR().getAttribute("data-operations")).toBe("open");
    });
    // the one button is the explanation chip (Y13): it explains the bar and neither closes nor hides it
    expect(BAR().querySelectorAll("button:not([data-info-chip]), input, select, a, [role='button']")).toHaveLength(0);
    expect(BAR().querySelectorAll("button")).toHaveLength(1);
    expect(BAR().getAttribute("aria-hidden")).toBeNull();
    expect(BAR().hasAttribute("hidden")).toBe(false);
  });

  it("says when the console chose the actor itself and how to pin it with --as", async () => {
    const { fetch } = scriptedFetch(readRoutes({ "GET /api/me": () => json(200, ME_AUTO) }));
    renderApp(createApiClient(fetch));
    await waitFor(() => {
      expect(BAR().textContent).toContain("chose this actor itself");
    });
    expect(BAR().textContent).toContain("factory console serve --as alice");
  });

  it("does not say the actor was chosen when --as named it", async () => {
    const { fetch } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch));
    await waitFor(() => {
      expect(BAR().getAttribute("data-operations")).toBe("open");
    });
    expect(BAR().textContent).not.toContain("chose this actor itself");
  });

  it("when nobody was resolved it says read-only, the reason and the commands that fix it", async () => {
    const { fetch } = scriptedFetch(readRoutes({ "GET /api/me": () => json(200, NO_ACTOR) }));
    renderApp(createApiClient(fetch));
    await waitFor(() => {
      expect(BAR().getAttribute("data-operations")).toBe("disabled");
    });
    expect(BAR().textContent).toContain("Read-only");
    expect(BAR().textContent).toContain("no actor is registered");
    expect(BAR().textContent).toContain("factory permit actor-add");
    expect(BAR().textContent).toContain("factory console serve --as <actor-id>");
    expect(BAR().textContent).not.toContain("Operations are open");
  });

  it.each([
    ["no_actor_registered", /no actor is registered/],
    ["no_human_actor", /agent or service actors/],
    ["several_human_actors", /several human actors/],
    ["subject_changed", /no longer registered/],
    ["registry_unavailable", /could not be read/],
  ] as const)("says the reason %s in words", async (reason, words) => {
    const { fetch } = scriptedFetch(readRoutes({ "GET /api/me": () => json(200, { ...NO_ACTOR, reason }) }));
    renderApp(createApiClient(fetch));
    await waitFor(() => {
      expect(BAR().textContent).toMatch(words);
    });
  });

  it("never calls the open operations safe or secured", async () => {
    for (const me of [ME, ME_AUTO, NO_ACTOR]) {
      const { fetch } = scriptedFetch(readRoutes({ "GET /api/me": () => json(200, me) }));
      const { unmount } = renderApp(createApiClient(fetch));
      await waitFor(() => {
        expect(BAR().getAttribute("data-operations")).not.toBe("unknown");
      });
      expect(BAR().textContent).not.toMatch(/\b(safe|safely|secure|secured|protected|authenticated|trusted)\b/i);
      unmount();
    }
  });
});

describe("explicit error states", () => {
  const cases: [number, string][] = [
    [503, "unavailable"],
    [408, "timeout"],
    [403, "forbidden"],
    [500, "server"],
  ];
  it.each(cases)("HTTP %i on GET /api/me keeps every screen, says it does not know who operations run as, and disables them", async (status) => {
    const { fetch } = scriptedFetch(readRoutes({ "GET /api/me": () => json(status, { error: "some_code", reasons: ["a reason"] }) }));
    renderApp(createApiClient(fetch));
    await screen.findByRole("heading", { name: "Overview" });
    await waitFor(() => {
      expect(BAR().textContent).toContain(`HTTP ${String(status)}`);
    });
    expect(BAR().getAttribute("data-operations")).toBe("unknown");
    expect(BAR().textContent).toContain("operations are disabled");
    expect(screen.getByRole("navigation", { name: "Views" })).toBeTruthy();
    expect(screen.queryByText("Operations are open", { exact: false })).toBeNull();
  });

  it("no answer at all is said, and the screen stays", async () => {
    const { fetch } = scriptedFetch(
      readRoutes({
        "GET /api/me": () => {
          throw new TypeError("Failed to fetch");
        },
      }),
    );
    renderApp(createApiClient(fetch));
    await screen.findByRole("heading", { name: "Overview" });
    await waitFor(() => {
      expect(BAR().textContent).toContain("no answer");
    });
  });

  it("a failed refresh after an answer keeps what was known and says it may be out of date", async () => {
    let fail = false;
    const { fetch } = scriptedFetch(
      readRoutes({ "GET /api/me": () => (fail ? json(503, { error: "x_y", reasons: [] }) : json(200, ME)) }),
    );
    renderApp(createApiClient(fetch), "/", { defaultMs: 30, killSwitchMs: 3_600_000 });
    await waitFor(() => {
      expect(BAR().getAttribute("data-operations")).toBe("open");
    });
    fail = true;
    await screen.findByTestId("me-refresh-warning");
    expect(BAR().textContent).toContain("Operations are open: they run as alice (reviewer)");
    expect(BAR().textContent).toContain("may be out of date");
  });

  it("follows the registry: when the console later refuses (subject_changed) the bar and the controls follow", async () => {
    let changed = false;
    const { fetch } = scriptedFetch(
      readRoutes({ "GET /api/me": () => json(200, changed ? { ...NO_ACTOR, reason: "subject_changed" } : ME) }),
    );
    renderApp(createApiClient(fetch), "/", { defaultMs: 30, killSwitchMs: 3_600_000 });
    await waitFor(() => {
      expect(BAR().getAttribute("data-operations")).toBe("open");
    });
    changed = true;
    await waitFor(() => {
      expect(BAR().getAttribute("data-operations")).toBe("disabled");
    });
    expect(BAR().textContent).toContain("no longer registered");
  });

  it("a failing overview is shown as that failure while who operations run as is known", async () => {
    const { fetch } = scriptedFetch(
      readRoutes({ "GET /api/overview": () => json(503, { error: "dashboard_unavailable", reasons: ["down"] }) }),
    );
    renderApp(createApiClient(fetch));
    const alert = await screen.findByText(/dashboard_unavailable/);
    expect(alert.closest("[role=alert]")?.getAttribute("data-kind")).toBe("unavailable");
    expect(screen.getByTestId("who")).toBeTruthy();
  });

  it("escapes what the console says: markup in a reason is text", async () => {
    const { fetch } = scriptedFetch(
      readRoutes({ "GET /api/overview": () => json(503, { error: "x_y", reasons: ["<img src=x onerror=alert(1)>"] }) }),
    );
    const { container } = renderApp(createApiClient(fetch));
    const alert = await screen.findByText(/<img src=x onerror=alert\(1\)>/);
    expect(alert.textContent).toContain("<img src=x onerror=alert(1)>");
    expect(container.querySelector("img")).toBeNull();
  });
});

describe("navigation", () => {
  it("lists every view, each one a page of its own; an address that is no view says so and shows no data", async () => {
    const { fetch } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch), "/nowhere");
    const placeholder = await screen.findByTestId("placeholder");
    expect(placeholder.textContent).toContain("Not implemented yet");
    expect(placeholder.textContent).not.toContain("Y05");
    // the navigation lists every view (a link elsewhere, such as the first-visit banner's, is not an entry of it)
    const links = within(screen.getByRole("navigation", { name: "Views" })).getAllByRole("link").map((a) => a.textContent);
    expect(links).toEqual(NAV.map((n) => n.label));
    // no navigation entry is still waiting for a task: every one has a view
    expect(NAV.filter((n) => n.task !== null)).toEqual([]);
  });
});

describe("the kill switch banner", () => {
  it("is shown, read on its own, whatever GET /api/me says", async () => {
    const { fetch, calls } = scriptedFetch(
      readRoutes({
        "GET /api/me": () => json(503, { error: "registry_unavailable", reasons: ["down"] }),
        "GET /api/kill-switch": () => json(200, killSwitch("set")),
      }),
    );
    renderApp(createApiClient(fetch));
    const banner = await screen.findByRole("status", { name: "Kill switch" });
    await waitFor(() => {
      expect(banner.getAttribute("data-kill-switch")).toBe("set");
    });
    expect(banner.textContent).toContain("Kill switch is SET");
    expect(calls.map((c) => c.url)).toContain("/api/kill-switch");
    expect(screen.getByRole("navigation", { name: "Views" })).toBeTruthy(); // the layout is there as well
  });

  it("says unknown when the kill switch call itself fails, and never offers a sign-in for it", async () => {
    const { fetch } = scriptedFetch(
      readRoutes({ "GET /api/kill-switch": () => json(401, { error: "not_authenticated", reasons: [] }) }),
    );
    renderApp(createApiClient(fetch));
    const banner = await screen.findByRole("status", { name: "Kill switch" });
    await waitFor(() => {
      expect(banner.textContent).toContain("Kill switch: unknown (it could not be read).");
    });
    expect(banner.textContent).not.toContain("clear");
    expect(banner.textContent).not.toMatch(/sign in/i);
  });
});
