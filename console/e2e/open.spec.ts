import { expect, test } from "@playwright/test";
import { NAV } from "../src/nav";
import { dumpPage, getJson, go, heading, loaded, openAnonymous, openSignIn, ORIGIN, watch } from "./helpers";
import { TOKEN_HUMAN } from "./env";

/**
 * ADR-0072: the console opens with no sign-in. Every screen is shown, read-only; nothing is asked of the person until
 * they press "Sign in" to operate. This runs in a browser that has never signed in (no cookie, no storage) against a
 * console started the way a person starts it (`factory console serve`), and asserts what the browser did as well as
 * what it showed: no request to another origin, no CSP violation, no console error, no script error, no write.
 */

const STATE_CHANGING = new Set(["POST", "PUT", "PATCH", "DELETE"]);
const WRITE_STOP = `${ORIGIN}/api/operations/kill-switch/stop`;

test("with no sign-in, every screen is shown read-only and the browser asks, stores and changes nothing", async ({
  page,
  context,
}) => {
  const seen = await watch(page);
  const writes: { method: string; url: string }[] = [];
  page.on("request", (request) => {
    if (STATE_CHANGING.has(request.method())) writes.push({ method: request.method(), url: request.url() });
  });

  await test.step("the page: security headers, the layout, the read-only notice, no sign-in wall", async () => {
    const response = await page.goto("/");
    const headers = response?.headers() ?? {};
    expect(headers["content-security-policy"]).toContain("default-src 'self'");
    expect(headers["content-security-policy"]).toContain("frame-ancestors 'none'");
    expect(headers["x-content-type-options"]).toBe("nosniff");
    expect(Object.keys(headers).filter((h) => h.startsWith("access-control-"))).toEqual([]);
    await expect(page.getByTestId("anonymous-notice")).toBeVisible();
    await expect(page.getByTestId("anonymous-notice")).toContainText("Read-only");
    await expect(page.getByTestId("anonymous-notice")).toContainText("without signing in");
    await expect(page.getByTestId("who")).toHaveText("(anonymous) · read-only");
    await expect(page.getByRole("navigation", { name: "Views" })).toBeVisible();
    // no wall: nothing asks for a token, there is no sign-in dialog and no Sign out
    await expect(page.getByLabel("Actor token")).toHaveCount(0);
    await expect(page.getByRole("dialog")).toHaveCount(0);
    await expect(page.getByRole("button", { name: "Sign out" })).toHaveCount(0);
    await expect(page.getByRole("heading", { level: 1, name: "MLOps Factory console" })).toHaveCount(0);
  });

  await test.step("every view of the navigation is shown, with its own heading and no error", async () => {
    const routes = NAV.map((item) => item.path);
    expect(routes.length).toBeGreaterThanOrEqual(12);
    for (const item of NAV) {
      await go(page, item.path, heading(item.path));
      await expect(page.getByRole("link", { name: item.label, exact: true })).toBeVisible();
      await expect(page.getByTestId("anonymous-notice"), `${item.path}: the notice stays`).toBeVisible();
      await expect(page.getByLabel("Actor token"), `${item.path}: no sign-in wall`).toHaveCount(0);
      await expect(page.locator("main").getByRole("alert"), `${item.path}: an error is shown`).toHaveCount(0);
      await dumpPage(page, "open", "anonymous", item.path, seen);
    }
  });

  await test.step("the data is there: candidates by digest, a release with its permits, a pipeline, the kill switch", async () => {
    await go(page, "/models", heading("/models"));
    const rows = page.locator("main tr[data-integrity]");
    expect(await rows.count()).toBeGreaterThanOrEqual(3);
    await expect(rows.first()).toContainText("sha256:");
    await rows.first().getByRole("button", { name: "Details" }).click();
    await loaded(page, "Candidate");
    await expect(page.locator("main")).toContainText("sha256:");
    await expect(page.locator("main img")).toHaveCount(0); // no part of the console shows an image

    await go(page, "/release", heading("/release"));
    await expect(page.locator("main")).toContainText(/rel-[0-9a-f]{16}/);
    await expect(page.locator("main")).toContainText(/permit-[0-9a-f]{16}/);
    await expect(page.locator("main")).toContainText(/revoked/i);

    await go(page, "/pipelines", heading("/pipelines"));
    await expect(page.locator('[data-workflow-card][data-workflow-status="succeeded"]').first()).toBeVisible();

    await go(page, "/", heading("/"));
    await expect(page.locator("main")).toContainText("(anonymous)");
    await expect(page.locator("main")).toContainText("not signed in");
    await expect(page.locator("main")).not.toContainText("can operate");
    await expect(page.getByTestId("role")).toHaveText("none (not signed in)");
    await expect(page.locator("[data-kill-switch]").first()).toBeVisible();
  });

  await test.step("each candidate's own page and a route that does not exist", async () => {
    const list = await getJson(page, "/api/candidates?limit=100");
    expect(list.status).toBe(200);
    const digests = (list.body as { items: { candidate: string }[] }).items.map((i) => i.candidate);
    expect(digests.length).toBeGreaterThanOrEqual(3);
    for (const digest of digests) {
      await page.goto(`/#/models/${digest}`);
      await loaded(page, "Candidate");
      await dumpPage(page, "open", "anonymous", `/models/${digest}`, seen);
    }
    await page.goto("/#/no-such-view");
    await expect(page.locator("main")).toContainText("Not found");
    await dumpPage(page, "open", "anonymous", "/no-such-view", seen);
  });

  await test.step("the server's own view of this browser: anonymous, read-only, with nothing to write with", async () => {
    const me = await getJson(page, "/api/me");
    expect(me.status).toBe(200);
    expect(me.body).toMatchObject({
      authenticated: false,
      role: null,
      read_only: true,
      actor_id: "(anonymous)",
    });
    expect((await getJson(page, "/api/overview")).status).toBe(200);
    expect((await getJson(page, "/api/csrf")).status).toBe(401); // no session, so no CSRF value
    // a write from this browser, with the page's own Origin and a valid token typed into the body: not a session.
    // (Sent from a second page of the same browser, so the console errors of the screens stay a clean record: the
    // browser logs a 401 answer as a console error.)
    const probe = await context.newPage();
    await probe.goto(`${ORIGIN}/api/health`);
    const refused = await probe.evaluate(
      async ({ url, token }) => {
        const r = await fetch(url, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ token, request_id: "e2e-open-stop-0001", reason: "anonymous tries" }),
        });
        return { status: r.status, error: ((await r.json()) as { error: string }).error };
      },
      { url: WRITE_STOP, token: TOKEN_HUMAN },
    );
    expect(refused).toEqual({ status: 401, error: "not_authenticated" });
    await probe.close();
    const logout = await page.request.delete(`${ORIGIN}/api/session`, { headers: { Origin: ORIGIN } });
    expect(logout.status()).toBe(401);
    const sw = await getJson(page, "/api/kill-switch");
    expect(sw.status).toBe(200);
  });

  // the whole visit of the screens: reads only (the refused write above came from another page)
  expect(writes.map((r) => `${r.method} ${r.url}`)).toEqual([]);
  expect((await context.cookies()).map((c) => c.name)).toEqual([]); // reading set no cookie
  expect(await page.evaluate(() => localStorage.length + sessionStorage.length + document.cookie.length)).toBe(0);
  expect(seen.external, "requests to another origin").toEqual([]);
  expect(seen.csp, "CSP violations reported to the console").toEqual([]);
  expect(seen.pageErrors, "uncaught script errors").toEqual([]);
  expect(seen.dialogs, "alert, confirm or prompt dialogs").toEqual([]);
  expect(seen.consoleErrors, "console errors").toEqual([]);
  await seen.save("open-anonymous");
});

test("operations are shown locked with the reason; nothing can be typed or sent without signing in", async ({
  page,
}) => {
  const seen = await watch(page);
  const writes: string[] = [];
  page.on("request", (request) => {
    if (STATE_CHANGING.has(request.method())) writes.push(`${request.method()} ${request.url()}`);
  });
  await openAnonymous(page, "/#/operations");
  await loaded(page, heading("/operations"));
  const panels = page.locator(".action-panel");
  expect(await panels.count()).toBeGreaterThanOrEqual(3);
  for (const panel of await panels.all()) {
    await expect(panel).toHaveAttribute("data-locked", "true");
    await expect(panel.locator("[data-locked-reason]")).toContainText("sign in");
    for (const control of await panel.locator("input, select, textarea, button").all()) {
      await expect(control).toBeDisabled();
    }
  }
  await expect(page.getByRole("button", { name: "Review and confirm" }).first()).toBeDisabled();
  // forcing the click on a disabled control does nothing: no confirmation, no token field, no request
  await page.getByRole("button", { name: "Review and confirm" }).first().click({ force: true });
  await expect(page.getByLabel(/Your actor token/)).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Stop everything" })).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Resume", exact: true })).toHaveCount(0);
  expect(writes).toEqual([]);
  await dumpPage(page, "open", "anonymous", "/operations (locked)", seen);
  expect(seen.consoleErrors).toEqual([]);
  expect(seen.external).toEqual([]);
  await seen.save("open-operations");
});

test("Sign in opens a panel over the view, with the token field focused; Escape and Cancel close it and nothing is sent", async ({
  page,
  context,
}) => {
  const seen = await watch(page);
  const writes: string[] = [];
  page.on("request", (request) => {
    if (STATE_CHANGING.has(request.method())) writes.push(`${request.method()} ${request.url()}`);
  });
  await openAnonymous(page, "/#/models");
  await loaded(page, heading("/models"));
  const opener = page.getByTestId("anonymous-notice").getByRole("button", { name: "Sign in" });
  const dialog = await openSignIn(page);
  await expect(dialog.getByLabel("Actor token")).toHaveAttribute("type", "password");
  await expect(opener).toHaveAttribute("aria-expanded", "true");
  // the view behind the panel is still there
  await expect(page.locator("main tr[data-integrity]").first()).toBeVisible();
  await dumpPage(page, "open", "anonymous", "sign-in-panel", seen);
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).toHaveCount(0);
  await expect(opener).toBeFocused(); // back to the control that opened it
  await openSignIn(page);
  await page.getByRole("dialog", { name: "Sign in" }).getByRole("button", { name: "Cancel" }).click();
  await expect(page.getByRole("dialog")).toHaveCount(0);
  expect(writes).toEqual([]);
  expect((await context.cookies()).map((c) => c.name)).toEqual([]);
  expect(seen.consoleErrors).toEqual([]);
  expect(seen.external).toEqual([]);
  expect(seen.csp).toEqual([]);
  await seen.save("open-sign-in");
});
