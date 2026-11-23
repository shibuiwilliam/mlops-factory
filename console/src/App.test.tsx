import { fireEvent, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createApiClient } from "./api/client";
import { NAV } from "./nav";
import { AGENT, CSRF, ME, json, renderApp, scriptedFetch, type Handler } from "./testing";
import { killSwitch, readRoutes } from "./testFixtures";

const unauthenticated: Handler = () => json(401, { error: "not_authenticated", reasons: ["sign in first"] });

function signIn(token: string) {
  fireEvent.change(screen.getByLabelText("Actor token"), { target: { value: token } });
  fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
}

// A console started with `--require-login` answers every read with 401: the full-page login is shown then.
// The default (reads open, ADR-0072) is tested in openRead.test.tsx.
describe("login flow (--require-login: the console answers 401 without a session)", () => {
  it("shows the login view without a session, signs in and shows the actor", async () => {
    let signedIn = false;
    const { fetch, calls } = scriptedFetch({
      ...readRoutes(),
      "GET /api/me": (c) => (signedIn ? json(200, ME) : unauthenticated(c)),
      "POST /api/session": () => {
        signedIn = true;
        return json(200, ME);
      },
    });
    renderApp(createApiClient(fetch));
    await screen.findByRole("heading", { name: "MLOps Factory console" });
    signIn("tok-1");
    expect((await screen.findByTestId("who")).textContent).toBe("alice · reviewer");
    expect((await screen.findByTestId("actor")).textContent).toBe("alice");
    expect(screen.getByTestId("access").textContent).toContain("can operate");
    const login = calls.find((c) => c.method === "POST");
    expect(login?.url).toBe("/api/session");
    expect(login?.body).toBe(JSON.stringify({ token: "tok-1" }));
    expect(login?.credentials).toBe("same-origin");
  });

  it("does not keep the token: field cleared, nothing in storage, cookies or the page", async () => {
    let signedIn = false;
    const { fetch } = scriptedFetch({
      ...readRoutes(),
      "GET /api/me": (c) => (signedIn ? json(200, ME) : unauthenticated(c)),
      "POST /api/session": () => {
        signedIn = true;
        return json(200, ME);
      },
    });
    renderApp(createApiClient(fetch));
    await screen.findByLabelText("Actor token");
    signIn("tok-very-secret");
    expect(screen.getByLabelText<HTMLInputElement>("Actor token").value).toBe("");
    await screen.findByTestId("who");
    expect(window.localStorage.length).toBe(0);
    expect(window.sessionStorage.length).toBe(0);
    expect(document.cookie).not.toContain("tok-very-secret");
    expect(document.body.textContent).not.toContain("tok-very-secret");
    expect(document.body.querySelector("[value='tok-very-secret']")).toBeNull();
    expect(window.location.href).not.toContain("tok-very-secret");
  });

  it("says why a wrong token was refused, and stays on the login view", async () => {
    const { fetch } = scriptedFetch({
      ...readRoutes(),
      "GET /api/me": unauthenticated,
      "POST /api/session": () =>
        json(401, { error: "invalid_credentials", reasons: ["the token is not a registered actor's"] }),
    });
    renderApp(createApiClient(fetch));
    await screen.findByLabelText("Actor token");
    signIn("wrong");
    const alert = await screen.findByRole("alert");
    // a fixed sentence for the kind of failure and the status; the console's own words are not echoed (Y09)
    expect(alert.textContent).toContain("Could not sign in");
    expect(alert.textContent).toContain("Check the token");
    expect(alert.textContent).toContain("HTTP 401");
    expect(alert.textContent).not.toContain("invalid_credentials");
    expect(alert.textContent).not.toContain("registered actor");
    expect(screen.getByLabelText("Actor token")).toBeTruthy();
  });

  it("an agent is shown as read-only", async () => {
    const { fetch } = scriptedFetch({
      ...readRoutes(),
      "GET /api/me": () => json(200, AGENT),
    });
    renderApp(createApiClient(fetch));
    expect((await screen.findByTestId("who")).textContent).toBe("claude · agent · read-only");
    expect(screen.getByTestId("access").textContent).toBe("read-only");
  });
});

describe("explicit error states", () => {
  const cases: [number, string, string][] = [
    [503, "unavailable", "The console is not ready"],
    [408, "timeout", "The request timed out"],
    [403, "forbidden", "Refused"],
    [500, "server", "The console failed"],
  ];
  it.each(cases)("HTTP %i on the session check is shown as %s, not as signed out", async (status, kind, title) => {
    const { fetch } = scriptedFetch({
      ...readRoutes(),
      "GET /api/me": () => json(status, { error: "some_code", reasons: ["a reason"] }),
    });
    renderApp(createApiClient(fetch));
    const alert = await screen.findByRole("alert");
    expect(alert.getAttribute("data-kind")).toBe(kind);
    expect(alert.textContent).toContain(title);
    expect(alert.textContent).toContain(`HTTP ${String(status)}`);
    expect(screen.queryByLabelText("Actor token")).toBeNull();
    expect(screen.getByRole("button", { name: "Try again" })).toBeTruthy();
  });

  it("no answer at all is shown as unreachable", async () => {
    const { fetch } = scriptedFetch({
      ...readRoutes(),
      "GET /api/me": () => {
        throw new TypeError("Failed to fetch");
      },
    });
    renderApp(createApiClient(fetch));
    const alert = await screen.findByRole("alert");
    expect(alert.getAttribute("data-kind")).toBe("network");
    expect(alert.textContent).toContain("no answer");
  });

  it("a failing overview is shown as that failure while the session is fine", async () => {
    const { fetch } = scriptedFetch({
      ...readRoutes(),
      "GET /api/me": () => json(200, ME),
      "GET /api/overview": () => json(503, { error: "dashboard_unavailable", reasons: ["down"] }),
    });
    renderApp(createApiClient(fetch));
    const alert = await screen.findByText(/dashboard_unavailable/);
    expect(alert.closest("[role=alert]")?.getAttribute("data-kind")).toBe("unavailable");
    expect(screen.getByTestId("who")).toBeTruthy();
  });

  it("escapes what the console says: markup in a reason is text", async () => {
    const { fetch } = scriptedFetch({
      ...readRoutes(),
      "GET /api/me": () => json(503, { error: "x_y", reasons: ["<img src=x onerror=alert(1)>"] }),
    });
    const { container } = renderApp(createApiClient(fetch));
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("<img src=x onerror=alert(1)>");
    expect(container.querySelector("img")).toBeNull();
  });
});

describe("sign out (--require-login: a read without a session is a 401, so the login view follows)", () => {
  it("sends the CSRF header, then shows the login view again", async () => {
    let signedIn = true;
    const { fetch, calls } = scriptedFetch({
      ...readRoutes(),
      "GET /api/me": (c) => (signedIn ? json(200, ME) : unauthenticated(c)),
      "GET /api/csrf": () => json(200, CSRF),
      "DELETE /api/session": () => {
        signedIn = false;
        return json(200, { status: "ok" });
      },
    });
    renderApp(createApiClient(fetch));
    await screen.findByTestId("who");
    fireEvent.click(screen.getByRole("button", { name: "Sign out" }));
    await screen.findByLabelText("Actor token");
    const del = calls.find((c) => c.method === "DELETE");
    expect(del?.headers["X-CSRF-Token"]).toBe(CSRF.csrf);
  });

  it("a 403 on sign out is shown, and the user stays signed in", async () => {
    const { fetch } = scriptedFetch({
      ...readRoutes(),
      "GET /api/me": () => json(200, ME),
      "GET /api/csrf": () => json(200, CSRF),
      "DELETE /api/session": () => json(403, { error: "csrf_invalid", reasons: ["wrong"] }),
    });
    renderApp(createApiClient(fetch));
    await screen.findByTestId("who");
    fireEvent.click(screen.getByRole("button", { name: "Sign out" }));
    expect((await screen.findByRole("alert")).textContent).toContain("csrf_invalid");
    expect(screen.getByTestId("who")).toBeTruthy();
  });
});

describe("navigation", () => {
  it("lists every view, each one a page of its own; an address that is no view says so and shows no data", async () => {
    const { fetch } = scriptedFetch({
      ...readRoutes(),
      "GET /api/me": () => json(200, ME),
    });
    renderApp(createApiClient(fetch), "/nowhere");
    const placeholder = await screen.findByTestId("placeholder");
    expect(placeholder.textContent).toContain("Not implemented yet");
    expect(placeholder.textContent).not.toContain("Y05");
    const links = screen.getAllByRole("link").map((a) => a.textContent);
    expect(links).toEqual(NAV.map((n) => n.label));
    // no navigation entry is still waiting for a task: every one has a view
    expect(NAV.filter((n) => n.task !== null)).toEqual([]);
  });
});

describe("the kill switch banner outside the layout", () => {
  it.each([
    ["503", () => json(503, { error: "registry_unavailable", reasons: ["down"] })],
    [
      "no answer",
      () => {
        throw new TypeError("Failed to fetch");
      },
    ],
  ])("is shown, read on its own, when the session check fails (%s)", async (_name, failure) => {
    const { fetch, calls } = scriptedFetch({
      ...readRoutes(),
      "GET /api/me": failure,
      "GET /api/kill-switch": () => json(200, killSwitch("set")),
    });
    renderApp(createApiClient(fetch));
    await screen.findByText(/Unexpected|The console/);
    const banner = await screen.findByRole("status", { name: "Kill switch" });
    await waitFor(() => {
      expect(banner.getAttribute("data-kill-switch")).toBe("set");
    });
    expect(banner.textContent).toContain("Kill switch is SET");
    expect(calls.map((c) => c.url)).toContain("/api/kill-switch");
    expect(screen.queryByRole("navigation", { name: "Views" })).toBeNull(); // the layout really is gone
  });

  it("says unknown (sign in) when the kill switch call itself is a 401", async () => {
    const { fetch } = scriptedFetch({
      ...readRoutes(),
      "GET /api/me": () => json(503, { error: "registry_unavailable", reasons: [] }),
      "GET /api/kill-switch": unauthenticated,
    });
    renderApp(createApiClient(fetch));
    const banner = await screen.findByRole("status", { name: "Kill switch" });
    await waitFor(() => {
      expect(banner.textContent).toContain("Kill switch: unknown (sign in).");
    });
    expect(banner.textContent).not.toContain("clear");
  });

  it("is not on the login view (it needs no session)", async () => {
    const { fetch } = scriptedFetch({ ...readRoutes(), "GET /api/me": unauthenticated });
    renderApp(createApiClient(fetch));
    await screen.findByLabelText("Actor token");
    expect(screen.queryByRole("status", { name: "Kill switch" })).toBeNull();
  });
});
