import { expect, test } from "@playwright/test";
import {
  heading,
  ORIGIN,
  cspReports,
  getJson,
  go,
  loaded,
  openAnonymous,
  openSignIn,
  sessionCookie,
  signIn,
  watch,
} from "./helpers";
import { TOKEN_HUMAN } from "./env";

/** Typed by a person as the reason of an operation: it is plain text, and must stay text on every screen. */
const HOSTILE_REASON = '<img src=x onerror="window.__xss=1"> maintenance window';

test("a wrong token is refused with a fixed sentence and nothing is stored; the console stays open to read", async ({
  page,
  context,
}) => {
  const seen = await watch(page);
  await openAnonymous(page);
  const dialog = await openSignIn(page);
  const field = dialog.getByLabel("Actor token");
  await expect(field).toHaveAttribute("type", "password");
  await field.fill("fct_this-is-not-a-registered-token-0123456789");
  await dialog.getByRole("button", { name: "Sign in", exact: true }).click();
  const notice = dialog.getByRole("alert");
  await expect(notice).toContainText("Could not sign in");
  await expect(notice).toContainText("HTTP 401");
  // the server's own code and reasons are not echoed next to the token field
  await expect(notice).not.toContainText("invalid_credentials");
  await expect(notice).not.toContainText("not_authenticated");
  await expect(page.getByTestId("who")).toHaveText("(anonymous) · read-only");
  await expect(page.getByTestId("anonymous-notice")).toBeVisible();
  expect((await context.cookies()).filter((c) => c.name.startsWith("fct_console_"))).toHaveLength(0);
  await expect(field).toHaveValue(""); // not kept in the field after the call
  expect(await page.evaluate(() => localStorage.length + sessionStorage.length)).toBe(0);
  // the failed sign-in did not close the view: it is still readable
  await page.goto("/#/models");
  await expect(page.locator("main tr[data-integrity]").first()).toBeVisible();
  expect((await getJson(page, "/api/me")).body).toMatchObject({ authenticated: false, actor_id: "(anonymous)" });
  expect(seen.external).toEqual([]);
  expect(await cspReports(page)).toEqual([]);
  expect(seen.csp).toEqual([]);
  await seen.save("flow-wrong-token");
});

test("anonymous, sign in, overview, models, release, pipelines, stop and resume, sign out to anonymous", async ({ page, context }) => {
  const seen = await watch(page);

  await test.step("the anonymous page: security headers, read-only, no wall, no cookie", async () => {
    const response = await page.goto("/");
    expect(response).not.toBeNull();
    const headers = response?.headers() ?? {};
    expect(headers["content-security-policy"]).toContain("default-src 'self'");
    expect(headers["content-security-policy"]).toContain("frame-ancestors 'none'");
    expect(headers["x-content-type-options"]).toBe("nosniff");
    expect(headers["cache-control"]).toBe("no-store");
    expect(Object.keys(headers).filter((h) => h.startsWith("access-control-"))).toEqual([]);
    await expect(page.getByTestId("anonymous-notice")).toBeVisible();
    await expect(page.getByLabel("Actor token")).toHaveCount(0);
    expect((await context.cookies()).filter((c) => c.name.startsWith("fct_console_"))).toHaveLength(0);
  });

  await test.step("sign in from the notice: an HttpOnly, SameSite=Strict session cookie replaces the token", async () => {
    await signIn(page, TOKEN_HUMAN);
    await expect(page.getByTestId("who")).toContainText("operator");
    await expect(page.getByTestId("who")).not.toContainText("read-only");
    await expect(page.getByRole("button", { name: "Sign out" })).toBeVisible();
    const cookie = await sessionCookie(context);
    expect(cookie.httpOnly).toBe(true);
    expect(cookie.sameSite).toBe("Strict");
    expect(cookie.value).not.toContain(TOKEN_HUMAN);
    expect(await page.evaluate(() => document.cookie)).toBe(""); // the script cannot read it
    expect(await page.evaluate(() => localStorage.length + sessionStorage.length)).toBe(0);
    await expect(page.getByLabel("Actor token")).toHaveCount(0);
    expect((await getJson(page, "/api/me")).body).toMatchObject({ authenticated: true, read_only: false });
  });

  await test.step("overview: state, budget and the kill switch, each value with its state", async () => {
    await go(page, "/", heading("/"));
    const main = page.locator("main");
    await expect(main).toContainText("operator");
    await expect(main).toContainText("can operate");
    await expect(main).toContainText("Kill switch");
    await expect(main).toContainText("measured clear");
    await expect(main).toContainText("not measured"); // an unmeasured value says so, it is not 0 or empty
    await expect(page.locator("[data-kill-switch]").first()).toHaveAttribute("data-kill-switch", "clear");
  });

  await test.step("models: the candidates by digest, and one candidate's page", async () => {
    await page.getByRole("link", { name: "Models", exact: true }).click();
    await loaded(page, heading("/models"));
    const rows = page.locator("main tr[data-integrity]");
    expect(await rows.count()).toBeGreaterThanOrEqual(3);
    await expect(rows.first()).toContainText("sha256:");
    await rows.first().getByRole("button", { name: "Details" }).click();
    await loaded(page, "Candidate");
    await expect(page.locator("main")).toContainText("sha256:");
    await expect(page.locator("main img")).toHaveCount(0); // no part of the console shows an image
  });

  await test.step("release: the recorded release and the permits, with the revoked one as revoked", async () => {
    await page.getByRole("link", { name: "Release", exact: true }).click();
    await loaded(page, heading("/release"));
    const main = page.locator("main");
    await expect(main).toContainText(/rel-[0-9a-f]{16}/);
    await expect(main).toContainText(/permit-[0-9a-f]{16}/);
    await expect(main).toContainText(/revoked/i);
    await expect(main).toContainText("anomaly");
  });

  await test.step("pipelines: stages with their status, a cache hit that is not a training, Temporal's state", async () => {
    await page.getByRole("link", { name: "Pipelines", exact: true }).click();
    await loaded(page, heading("/pipelines"));
    const finished = page.locator('[data-workflow-card][data-workflow-status="succeeded"]');
    await expect(finished.first()).toBeVisible();
    await expect(finished.first().locator('tr[data-stage="features"]')).toHaveAttribute("data-stage-status", "hit");
    await expect(finished.first().locator('tr[data-stage="train"]')).toHaveAttribute("data-stage-status", "ran");
    await expect(page.locator('[data-workflow-card][data-workflow-status="failed"]').first()).toBeVisible();
    await expect(page.locator('[data-panel="temporal"] [data-temporal-server]')).toBeVisible();
  });

  await test.step("stop: confirm, ask for the token again, the banner follows the ledger", async () => {
    await page.getByRole("link", { name: "Operations", exact: true }).click();
    await loaded(page, heading("/operations"));
    await expect(page.locator("[data-kill-state]")).toHaveAttribute("data-kill-state", "clear");
    const panel = page.locator('[data-panel="ops-stop"]');
    await panel.getByLabel("Reason").fill(HOSTILE_REASON);
    await panel.getByRole("button", { name: "Review and confirm" }).click();
    // the reason is shown back as TEXT: no element is made from it
    await expect(panel.locator("q.quoted")).toHaveText(HOSTILE_REASON);
    await expect(panel.locator("img")).toHaveCount(0);
    await panel.getByLabel(/Your actor token/).fill(TOKEN_HUMAN);
    await panel.getByRole("button", { name: "Stop everything" }).click();
    // the screen now offers Resume where it offered Stop (so this panel, with its result, is replaced)
    await expect(page.locator('[data-panel="ops-resume"]')).toBeVisible();
    await expect(page.locator('[data-panel="ops-stop"]')).toHaveCount(0);
    await expect(page.locator("[data-kill-switch]").first()).toHaveAttribute("data-kill-switch", "set");
    await expect(page.locator("[data-kill-state]")).toHaveAttribute("data-kill-state", "set");
    expect((await getJson(page, "/api/kill-switch")).status).toBe(200);
    expect(await page.evaluate(() => (window as unknown as Record<string, unknown>)["__xss"])).toBeUndefined();
  });

  await test.step("resume: the human operation clears it; a typed reason is again text", async () => {
    const panel = page.locator('[data-panel="ops-resume"]');
    await expect(panel).toBeVisible();
    await panel.getByLabel("Reason").fill("maintenance is over");
    await panel.getByRole("button", { name: "Review and confirm" }).click();
    await panel.getByLabel(/Your actor token/).fill(TOKEN_HUMAN);
    await panel.getByRole("button", { name: "Resume", exact: true }).click();
    await expect(page.locator('[data-panel="ops-stop"]')).toBeVisible();
    await expect(page.locator('[data-panel="ops-resume"]')).toHaveCount(0);
    await expect(page.locator("[data-kill-switch]").first()).toHaveAttribute("data-kill-switch", "clear");
    await expect(page.locator("[data-kill-state]")).toHaveAttribute("data-kill-state", "clear");
  });

  await test.step("sign out: the session ends on the server, the console is read-only again and still shows its data", async () => {
    const before = await sessionCookie(context);
    const csrf = ((await getJson(page, "/api/csrf")).body as { csrf: string }).csrf;
    await page.getByRole("button", { name: "Sign out" }).click();
    // no wall: the same layout, anonymous, with the notice
    await expect(page.getByTestId("anonymous-notice")).toBeVisible();
    await expect(page.getByTestId("who")).toHaveText("(anonymous) · read-only");
    await expect(page.getByLabel("Actor token")).toHaveCount(0);
    const me = await getJson(page, "/api/me");
    expect(me.status).toBe(200);
    expect(me.body).toMatchObject({ authenticated: false, role: null, read_only: true });
    expect((await getJson(page, "/api/csrf")).status).toBe(401);
    expect((await getJson(page, "/api/overview")).status).toBe(200); // reading never needed the session
    // the ended session is dead on the server: the old cookie and CSRF value, replayed, are nobody
    const replay = await page.request.post(`${ORIGIN}/api/operations/kill-switch/stop`, {
      headers: { Cookie: `${before.name}=${before.value}`, Origin: ORIGIN, "X-CSRF-Token": csrf },
      data: { token: TOKEN_HUMAN, request_id: "e2e-replay-stop-0001", reason: "replay of an ended session" },
    });
    expect(replay.status()).toBe(401);
    const replayMe = await page.request.get(`${ORIGIN}/api/me`, { headers: { Cookie: `${before.name}=${before.value}` } });
    expect((await replayMe.json()) as { authenticated: boolean }).toMatchObject({ authenticated: false });
    // the data is still on screen, the operations are locked again
    await page.goto("/#/models");
    await expect(page.locator("main tr[data-integrity]").first()).toBeVisible();
    await page.goto("/#/operations");
    await loaded(page, heading("/operations"));
    await expect(page.locator(".action-panel").first()).toHaveAttribute("data-locked", "true");
    expect((await getJson(page, "/api/kill-switch")).status).toBe(200);
    await expect(page.locator("[data-kill-switch]").first()).toHaveAttribute("data-kill-switch", "clear");
  });

  expect(seen.external, "requests to another origin").toEqual([]);
  expect(seen.csp, "CSP violations reported to the console").toEqual([]);
  expect(seen.pageErrors, "uncaught script errors").toEqual([]);
  expect(seen.dialogs, "alert, confirm or prompt dialogs").toEqual([]);
  await seen.save("flow-main");
  expect(ORIGIN).toMatch(/^http:\/\/127\.0\.0\.1:\d+$/);
});
