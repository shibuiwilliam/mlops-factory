/**
 * Y09 (ADR-0072): the console opens without a login. The anonymous viewer (`GET /api/me`: authenticated
 * false, role null, read-only) sees every screen; an operation needs a sign-in, asked for only when the
 * person presses "Sign in", and the token is sent once and kept nowhere.
 */
import type { QueryClient } from "@tanstack/react-query";
import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createApiClient } from "./api/client";
import { NAV } from "./nav";
import { ANONYMOUS, AGENT, CSRF, ME, json, renderApp, scriptedFetch, type Call, type Handler } from "./testing";
import { readRoutes } from "./testFixtures";

const TOKEN = "fct_operator-token-0123456789abcdef";
const WRITES = new Set(["POST", "PUT", "PATCH", "DELETE"]);
const writes = (calls: Call[]) => calls.filter((c) => WRITES.has(c.method));
const unauthenticated: Handler = () => json(401, { error: "not_authenticated", reasons: ["sign in first"] });

/** TanStack Query keeps a mutation's variables and state until it is collected: the token must not be in them. */
function expectNoTokenInMutations(queryClient: QueryClient) {
  const mutations = queryClient.getMutationCache().getAll();
  const seen = JSON.stringify(mutations.map((m) => ({ variables: m.state.variables ?? null, state: m.state })));
  expect(seen).not.toContain(TOKEN);
  for (const m of mutations) expect(m.state.variables).toBeUndefined();
}

/** An anonymous viewer who can sign in as alice (the scripted backend remembers the session). */
function openConsole(over: Record<string, Handler> = {}, path = "/") {
  let signedIn = false;
  const { fetch, calls } = scriptedFetch(
    readRoutes({
      "GET /api/me": () => json(200, signedIn ? ME : ANONYMOUS),
      "POST /api/session": () => {
        signedIn = true;
        return json(200, ME);
      },
      "DELETE /api/session": () => {
        signedIn = false;
        return json(200, { status: "ok" });
      },
      ...over,
    }),
  );
  const rendered = renderApp(createApiClient(fetch), path);
  return { calls, ...rendered };
}

describe("Y09-S1: every screen is shown without signing in", () => {
  it.each(NAV.map((n) => [n.label, n.path] as const))(
    "%s (%s) renders for the anonymous viewer: no login wall, read-only notice, GET only",
    async (label, path) => {
      const { calls } = openConsole({}, path);
      await screen.findByRole("navigation", { name: "Views" });
      expect(screen.queryByLabelText("Actor token")).toBeNull();
      expect(screen.queryByRole("heading", { name: "MLOps Factory console", level: 1 })).toBeNull();
      const notice = screen.getByTestId("anonymous-notice");
      expect(notice.textContent).toContain("Read-only");
      expect(notice.textContent).toContain("without signing in");
      expect(notice.textContent).toContain("Sign in");
      expect(screen.getByRole("link", { name: label })).toBeTruthy();
      // the main region holds the view, not an error
      const main = screen.getByRole("main", { name: "View" });
      await waitFor(() => {
        expect(main.querySelector("h2")).not.toBeNull();
      });
      expect(screen.queryByRole("alert")).toBeNull();
      expect(writes(calls)).toEqual([]);
      expect(calls.every((c) => c.method === "GET")).toBe(true);
    },
  );

  it("shows the viewer as anonymous and read-only on the overview (a null role is handled)", async () => {
    openConsole();
    expect((await screen.findByTestId("who")).textContent).toBe("(anonymous) · read-only");
    expect((await screen.findByTestId("actor")).textContent).toBe("(anonymous)");
    expect(screen.getByTestId("role").textContent).toBe("none (not signed in)");
    expect(screen.getByTestId("access").textContent).toContain("read-only");
    expect(screen.getByTestId("access").textContent).toContain("not signed in");
  });

  it("makes no write call and offers no sign-in form until Sign in is pressed", async () => {
    const { calls } = openConsole();
    await screen.findByTestId("anonymous-notice");
    expect(screen.queryByRole("dialog", { name: "Sign in" })).toBeNull();
    expect(screen.queryByLabelText("Actor token")).toBeNull();
    expect(screen.queryByRole("button", { name: "Sign out" })).toBeNull();
    expect(writes(calls)).toEqual([]);
  });

  it("a console started with --require-login (reads answer 401) still asks for the sign-in", async () => {
    const { fetch } = scriptedFetch(readRoutes({ "GET /api/me": unauthenticated }));
    renderApp(createApiClient(fetch), "/");
    await screen.findByLabelText("Actor token");
    expect(screen.queryByTestId("anonymous-notice")).toBeNull();
    expect(screen.queryByRole("navigation", { name: "Views" })).toBeNull();
  });

  it("a failure of the session check is the failure, not a wall and not 'anonymous'", async () => {
    const { fetch } = scriptedFetch(
      readRoutes({ "GET /api/me": () => json(503, { error: "registry_unavailable", reasons: ["down"] }) }),
    );
    renderApp(createApiClient(fetch), "/");
    const alert = await screen.findByRole("alert");
    expect(alert.getAttribute("data-kind")).toBe("unavailable");
    expect(screen.queryByTestId("anonymous-notice")).toBeNull();
    expect(screen.queryByLabelText("Actor token")).toBeNull();
  });
});

describe("Y09-S2: signing in is the person's choice, for an operation", () => {
  it("Sign in opens a panel (not a wall); the token goes out once, is cleared, and the layout becomes the actor's", async () => {
    const { calls } = openConsole();
    await screen.findByTestId("anonymous-notice");
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    const dialog = await screen.findByRole("dialog", { name: "Sign in" });
    const field = within(dialog).getByLabelText<HTMLInputElement>("Actor token");
    expect(field.type).toBe("password");
    // the view behind the panel is still there
    expect(screen.getByRole("navigation", { name: "Views" })).toBeTruthy();
    fireEvent.change(field, { target: { value: TOKEN } });
    fireEvent.click(within(dialog).getByRole("button", { name: "Sign in" }));
    expect(within(dialog).getByLabelText<HTMLInputElement>("Actor token").value).toBe("");
    await waitFor(() => {
      expect(screen.getByTestId("who").textContent).toBe("alice · reviewer");
    });
    expect(screen.queryByRole("dialog", { name: "Sign in" })).toBeNull();
    expect(screen.queryByTestId("anonymous-notice")).toBeNull();
    expect(screen.getByRole("button", { name: "Sign out" })).toBeTruthy();
    const logins = calls.filter((c) => c.method === "POST");
    expect(logins).toHaveLength(1);
    expect(logins[0]?.url).toBe("/api/session");
    expect(logins[0]?.body).toBe(JSON.stringify({ token: TOKEN }));
    expect(logins[0]?.credentials).toBe("same-origin");
  });

  it("the token is kept nowhere: no storage, no cookie, no URL, no page text, no query cache", async () => {
    const { queryClient } = openConsole();
    await screen.findByTestId("anonymous-notice");
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    const dialog = await screen.findByRole("dialog", { name: "Sign in" });
    fireEvent.change(within(dialog).getByLabelText("Actor token"), { target: { value: TOKEN } });
    fireEvent.click(within(dialog).getByRole("button", { name: "Sign in" }));
    await waitFor(() => {
      expect(screen.getByTestId("who").textContent).toBe("alice · reviewer");
    });
    expect(window.localStorage.length).toBe(0);
    expect(window.sessionStorage.length).toBe(0);
    expect(document.cookie).not.toContain(TOKEN);
    expect(window.location.href).not.toContain(TOKEN);
    expect(document.body.textContent).not.toContain(TOKEN);
    expect(document.body.querySelector(`[value='${TOKEN}']`)).toBeNull();
    const cached = JSON.stringify(queryClient.getQueryCache().getAll().map((q) => q.state.data ?? null));
    expect(cached).not.toContain(TOKEN);
    expectNoTokenInMutations(queryClient);
  });

  it("the token is not in the mutation cache after a refused sign-in either (variables and state)", async () => {
    const { queryClient } = openConsole({
      "POST /api/session": () => json(401, { error: "invalid_credentials", reasons: ["no"] }),
    });
    await screen.findByTestId("anonymous-notice");
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    const dialog = await screen.findByRole("dialog", { name: "Sign in" });
    fireEvent.change(within(dialog).getByLabelText("Actor token"), { target: { value: TOKEN } });
    fireEvent.click(within(dialog).getByRole("button", { name: "Sign in" }));
    await within(dialog).findByRole("alert");
    expect(queryClient.getMutationCache().getAll().length).toBeGreaterThan(0); // the mutation is there to look at
    expectNoTokenInMutations(queryClient);
  });

  it("a wrong token is shown as a fixed sentence and the status, never the console's reasons; the viewer stays anonymous", async () => {
    const { calls } = openConsole({
      "POST /api/session": () =>
        json(401, { error: "invalid_credentials", reasons: ["the token is not a registered actor's <b>x</b>"] }),
    });
    await screen.findByTestId("anonymous-notice");
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    const dialog = await screen.findByRole("dialog", { name: "Sign in" });
    fireEvent.change(within(dialog).getByLabelText("Actor token"), { target: { value: "wrong" } });
    fireEvent.click(within(dialog).getByRole("button", { name: "Sign in" }));
    const alert = await within(dialog).findByRole("alert");
    expect(alert.textContent).toContain("Could not sign in");
    expect(alert.textContent).toContain("Check the token");
    expect(alert.textContent).toContain("HTTP 401");
    expect(alert.textContent).not.toContain("registered actor");
    expect(alert.textContent).not.toContain("invalid_credentials");
    expect(screen.getByTestId("anonymous-notice")).toBeTruthy();
    expect(calls.filter((c) => c.method === "POST")).toHaveLength(1);
  });

  it.each([
    [429, "Wait a while"],
    [403, "refused"],
    [503, "did not answer"],
  ])("a sign-in answered with HTTP %i says a fixed thing for it, not the console's words", async (status, phrase) => {
    openConsole({ "POST /api/session": () => json(status, { error: "some_code", reasons: ["SERVER-WORDS"] }) });
    await screen.findByTestId("anonymous-notice");
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    const dialog = await screen.findByRole("dialog", { name: "Sign in" });
    fireEvent.change(within(dialog).getByLabelText("Actor token"), { target: { value: "wrong" } });
    fireEvent.click(within(dialog).getByRole("button", { name: "Sign in" }));
    const alert = await within(dialog).findByRole("alert");
    expect(alert.textContent).toContain(phrase);
    expect(alert.textContent).toContain(`HTTP ${String(status)}`);
    expect(alert.textContent).not.toContain("SERVER-WORDS");
    expect(alert.textContent).not.toContain("some_code");
  });

  it("the panel can be closed without signing in (nothing is sent)", async () => {
    const { calls } = openConsole();
    await screen.findByTestId("anonymous-notice");
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    const dialog = await screen.findByRole("dialog", { name: "Sign in" });
    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("dialog", { name: "Sign in" })).toBeNull();
    expect(writes(calls)).toEqual([]);
  });

  it("Sign out returns to the anonymous, read-only layout (not to a wall)", async () => {
    let signedIn = true;
    const { fetch, calls } = scriptedFetch(
      readRoutes({
        "GET /api/me": () => json(200, signedIn ? ME : ANONYMOUS),
        "GET /api/csrf": () => json(200, CSRF),
        "DELETE /api/session": () => {
          signedIn = false;
          return json(200, { status: "ok" });
        },
      }),
    );
    renderApp(createApiClient(fetch), "/ledger");
    await screen.findByTestId("who");
    expect(screen.queryByTestId("anonymous-notice")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Sign out" }));
    await screen.findByTestId("anonymous-notice");
    expect(screen.queryByLabelText("Actor token")).toBeNull();
    expect(screen.getByRole("heading", { name: "Ledger" })).toBeTruthy();
    expect(calls.find((c) => c.method === "DELETE")?.headers["X-CSRF-Token"]).toBe(CSRF.csrf);
  });

  it("an agent is signed in and read-only: no anonymous notice, its own note, no operation (unchanged)", async () => {
    const { fetch } = scriptedFetch(readRoutes({}, AGENT));
    renderApp(createApiClient(fetch), "/operations");
    expect((await screen.findByTestId("who")).textContent).toBe("claude · agent · read-only");
    expect(screen.queryByTestId("anonymous-notice")).toBeNull();
    await screen.findByText(/role is read-only in the console/);
    expect(screen.queryByRole("button", { name: "Review and confirm" })).toBeNull();
  });
});

describe("Y09-S2: the operations are locked for the anonymous viewer, open after signing in", () => {
  it("every operation panel is shown, disabled, with the reason; clicking sends nothing", async () => {
    const { calls } = openConsole({}, "/operations");
    for (const name of ["Stop", "Cancel a job", "Cancel a workflow", "Issue a permit", "Revoke a permit", "Hold or reject an item"]) {
      const heading = await screen.findByRole("heading", { name });
      const panel = heading.closest("section") as HTMLElement;
      expect(panel.getAttribute("data-locked"), name).toBe("true");
      expect(within(panel).getByText(/Operations need you to sign in/), name).toBeTruthy();
      for (const control of within(panel).queryAllByRole("textbox")) expect(control.hasAttribute("disabled"), name).toBe(true);
      for (const control of within(panel).queryAllByRole("combobox")) expect(control.hasAttribute("disabled"), name).toBe(true);
      for (const button of within(panel).getAllByRole("button")) {
        expect(button.hasAttribute("disabled"), `${name}: ${button.textContent}`).toBe(true);
        fireEvent.click(button);
      }
      expect(within(panel).queryByLabelText(/Your actor token/)).toBeNull();
    }
    expect(writes(calls)).toEqual([]);
  });

  it("locked fields cannot be filled in and the confirmation cannot be reached", async () => {
    const { calls } = openConsole({}, "/operations");
    const panel = (await screen.findByRole("heading", { name: "Cancel a job" })).closest("section") as HTMLElement;
    fireEvent.change(within(panel).getByLabelText("Job id"), { target: { value: "job-0123456789abcdef" } });
    fireEvent.change(within(panel).getByLabelText("Reason"), { target: { value: "maintenance window" } });
    fireEvent.click(within(panel).getByRole("button", { name: "Review and confirm" }));
    expect(panel.getAttribute("data-phase")).toBe("edit");
    expect(within(panel).queryByLabelText(/Your actor token/)).toBeNull();
    expect(writes(calls)).toEqual([]);
  });

  it("after signing in the same panels are enabled and an operation works as before (CSRF, confirm, token again)", async () => {
    const { calls } = openConsole({
      "GET /api/csrf": () => json(200, CSRF),
      "POST /api/operations/jobs/cancel": () =>
        json(200, {
          operation: "cancel_job",
          outcome: "done",
          at: "2026-11-23T09:00:00Z",
          target: "job-0123456789abcdef",
          result: "cancelled",
          permit_id: null,
          permit_digest: null,
          expires_at: null,
          candidate: null,
          evaluation_report: null,
          jobs_handled: null,
        }),
    }, "/operations");
    const heading = await screen.findByRole("heading", { name: "Cancel a job" });
    const panel = heading.closest("section") as HTMLElement;
    expect(panel.getAttribute("data-locked")).toBe("true");
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    const dialog = await screen.findByRole("dialog", { name: "Sign in" });
    fireEvent.change(within(dialog).getByLabelText("Actor token"), { target: { value: TOKEN } });
    fireEvent.click(within(dialog).getByRole("button", { name: "Sign in" }));
    await waitFor(() => {
      expect(screen.getByTestId("who").textContent).toBe("alice · reviewer");
    });
    const unlocked = (await screen.findByRole("heading", { name: "Cancel a job" })).closest("section") as HTMLElement;
    await waitFor(() => {
      expect(unlocked.getAttribute("data-locked")).toBeNull();
    });
    expect(within(unlocked).queryByText(/Operations need you to sign in/)).toBeNull();
    fireEvent.change(within(unlocked).getByLabelText("Job id"), { target: { value: "job-0123456789abcdef" } });
    fireEvent.change(within(unlocked).getByLabelText("Reason"), { target: { value: "maintenance window" } });
    fireEvent.click(within(unlocked).getByRole("button", { name: "Review and confirm" }));
    fireEvent.change(within(unlocked).getByLabelText(/Your actor token/), { target: { value: TOKEN } });
    fireEvent.click(within(unlocked).getByRole("button", { name: "Cancel the job" }));
    await waitFor(() => {
      expect(calls.some((c) => c.url === "/api/operations/jobs/cancel")).toBe(true);
    });
    const call = calls.find((c) => c.url === "/api/operations/jobs/cancel");
    expect(call?.headers["X-CSRF-Token"]).toBe(CSRF.csrf);
    expect(JSON.parse(call?.body ?? "{}")).toMatchObject({ token: TOKEN, job_id: "job-0123456789abcdef" });
  });

  it("when the session ends while a confirmation is open, the panel is locked again and nothing is sent", async () => {
    let signedIn = true;
    const { fetch, calls } = scriptedFetch(
      readRoutes({
        "GET /api/me": () => json(200, signedIn ? ME : ANONYMOUS),
        "GET /api/csrf": () => json(200, CSRF),
        "DELETE /api/session": () => json(200, { status: "ok" }),
      }),
    );
    const { queryClient } = renderApp(createApiClient(fetch), "/operations");
    const panel = (await screen.findByRole("heading", { name: "Cancel a job" })).closest("section") as HTMLElement;
    fireEvent.change(within(panel).getByLabelText("Job id"), { target: { value: "job-0123456789abcdef" } });
    fireEvent.change(within(panel).getByLabelText("Reason"), { target: { value: "maintenance window" } });
    fireEvent.click(within(panel).getByRole("button", { name: "Review and confirm" }));
    expect(panel.getAttribute("data-phase")).toBe("confirm");
    signedIn = false;
    await act(async () => {
      await queryClient.invalidateQueries({ queryKey: ["me"] });
    });
    await waitFor(() => {
      expect(panel.getAttribute("data-locked")).toBe("true");
    });
    expect(within(panel).queryByLabelText(/Your actor token/)).toBeNull();
    expect(writes(calls)).toEqual([]);
  });
});

describe("Y09-S1: nothing raw and nothing from outside", () => {
  it("renders an actor id from the console as text, never as markup", async () => {
    const { fetch } = scriptedFetch(
      readRoutes({ "GET /api/me": () => json(200, { ...ANONYMOUS, actor_id: "<img src=x onerror=alert(1)>" }) }),
    );
    const { container } = renderApp(createApiClient(fetch), "/");
    await screen.findByTestId("anonymous-notice");
    expect(screen.getByTestId("who").textContent).toContain("<img src=x onerror=alert(1)>");
    expect(container.querySelector("img")).toBeNull();
  });

  it("calls only same-origin /api paths", async () => {
    const { calls } = openConsole();
    await screen.findByTestId("anonymous-notice");
    for (const path of ["/models", "/inference", "/monitoring"]) fireEvent.click(screen.getByRole("link", { name: new RegExp(path === "/models" ? "Models" : path === "/inference" ? "^Inference$" : "Monitoring") }));
    await waitFor(() => {
      expect(calls.length).toBeGreaterThan(3);
    });
    expect(calls.every((c) => c.url.startsWith("/api/"))).toBe(true);
  });
});

describe("Y09 follow-ups", () => {
  it("a panel locked in its confirmation step comes back as a fresh edit step after the next sign-in (no token kept)", async () => {
    let signedIn = true;
    const { fetch } = scriptedFetch(
      readRoutes({
        "GET /api/me": () => json(200, signedIn ? ME : ANONYMOUS),
        "GET /api/csrf": () => json(200, CSRF),
        "POST /api/session": () => {
          signedIn = true;
          return json(200, ME);
        },
      }),
    );
    const { queryClient } = renderApp(createApiClient(fetch), "/operations");
    const heading = await screen.findByRole("heading", { name: "Cancel a job" });
    const panel = heading.closest("section") as HTMLElement;
    fireEvent.change(within(panel).getByLabelText("Job id"), { target: { value: "job-0123456789abcdef" } });
    fireEvent.change(within(panel).getByLabelText("Reason"), { target: { value: "maintenance window" } });
    fireEvent.click(within(panel).getByRole("button", { name: "Review and confirm" }));
    fireEvent.change(within(panel).getByLabelText(/Your actor token/), { target: { value: TOKEN } });
    expect(panel.getAttribute("data-phase")).toBe("confirm");
    signedIn = false;
    await act(async () => {
      await queryClient.invalidateQueries({ queryKey: ["me"] });
    });
    await waitFor(() => {
      expect(panel.getAttribute("data-locked")).toBe("true");
    });
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    const dialog = await screen.findByRole("dialog", { name: "Sign in" });
    fireEvent.change(within(dialog).getByLabelText("Actor token"), { target: { value: "login-token" } });
    fireEvent.click(within(dialog).getByRole("button", { name: "Sign in" }));
    await waitFor(() => {
      expect(panel.getAttribute("data-locked")).toBeNull();
    });
    // not the old confirmation with the old token: the edit step, and a new confirmation has an empty token field
    expect(panel.getAttribute("data-phase")).toBe("edit");
    expect(within(panel).queryByLabelText(/Your actor token/)).toBeNull();
    fireEvent.click(within(panel).getByRole("button", { name: "Review and confirm" }));
    expect(within(panel).getByLabelText<HTMLInputElement>(/Your actor token/).value).toBe("");
    expect(document.body.textContent).not.toContain(TOKEN);
  });

  it("a failed refresh of the session state keeps the layout and the half-typed panel, with a small warning", async () => {
    let mode: "ok" | "down" = "ok";
    const { fetch } = scriptedFetch(
      readRoutes({
        "GET /api/me": () => (mode === "ok" ? json(200, ME) : json(503, { error: "registry_unavailable", reasons: ["down"] })),
      }),
    );
    const { queryClient } = renderApp(createApiClient(fetch), "/operations");
    const panel = (await screen.findByRole("heading", { name: "Cancel a job" })).closest("section") as HTMLElement;
    fireEvent.change(within(panel).getByLabelText("Job id"), { target: { value: "job-0123456789abcdef" } });
    mode = "down";
    await act(async () => {
      await queryClient.invalidateQueries({ queryKey: ["me"] });
    });
    const warning = await screen.findByTestId("me-refresh-warning");
    expect(warning.textContent).toContain("Could not refresh");
    expect(warning.textContent).toContain("HTTP 503");
    expect(screen.getByRole("navigation", { name: "Views" })).toBeTruthy();
    expect(screen.getByTestId("who").textContent).toBe("alice · reviewer");
    expect(within(panel).getByLabelText<HTMLInputElement>("Job id").value).toBe("job-0123456789abcdef");
    expect(panel.isConnected).toBe(true);
    // one notice for the failed refresh (the layout's), not a second one inside the screen
    expect(screen.queryAllByRole("alert")).toEqual([]);
    mode = "ok";
    await act(async () => {
      await queryClient.invalidateQueries({ queryKey: ["me"] });
    });
    await waitFor(() => {
      expect(screen.queryByTestId("me-refresh-warning")).toBeNull();
    });
  });

  it("the first check failing (nothing known yet) is still the full-page failure", async () => {
    const { fetch } = scriptedFetch(readRoutes({ "GET /api/me": () => json(503, { error: "x_y", reasons: [] }) }));
    renderApp(createApiClient(fetch), "/");
    await screen.findByRole("alert");
    expect(screen.queryByRole("navigation", { name: "Views" })).toBeNull();
    expect(screen.queryByTestId("me-refresh-warning")).toBeNull();
  });

  it("opening the sign-in panel moves focus to the token field; closing it returns focus to Sign in", async () => {
    openConsole();
    const opener = (await screen.findByTestId("anonymous-notice")).querySelector("button") as HTMLButtonElement;
    expect(opener.getAttribute("aria-expanded")).toBe("false");
    fireEvent.click(opener);
    const dialog = await screen.findByRole("dialog", { name: "Sign in" });
    expect(opener.getAttribute("aria-expanded")).toBe("true");
    expect(opener.getAttribute("aria-controls")).toBe(dialog.id);
    expect(dialog.id).not.toBe("");
    await waitFor(() => {
      expect(document.activeElement).toBe(within(dialog).getByLabelText("Actor token"));
    });
    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(document.activeElement).toBe(opener);
    fireEvent.click(opener);
    await screen.findByRole("dialog", { name: "Sign in" });
    fireEvent.keyDown(screen.getByLabelText("Actor token"), { key: "Escape" });
    expect(screen.queryByRole("dialog", { name: "Sign in" })).toBeNull();
    expect(document.activeElement).toBe(opener);
  });

  it("every disabled control of a locked panel is tied to the reason (aria-describedby)", async () => {
    openConsole({}, "/operations");
    const panel = (await screen.findByRole("heading", { name: "Issue a permit" })).closest("section") as HTMLElement;
    const controls = [...panel.querySelectorAll("input, select, button")];
    expect(controls.length).toBeGreaterThanOrEqual(5);
    for (const control of controls) {
      expect(control.hasAttribute("disabled")).toBe(true);
      const ids = (control.getAttribute("aria-describedby") ?? "").split(" ");
      const reason = ids.map((id) => document.getElementById(id)).find((el) => el?.textContent.includes("sign in"));
      expect(reason, `${control.outerHTML.slice(0, 60)} is not tied to the reason`).toBeTruthy();
    }
  });
});
