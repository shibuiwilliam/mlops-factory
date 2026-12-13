import { expect, test } from "@playwright/test";
import {
  bar,
  csrfCookie,
  expectNoLogin,
  expectOpen,
  getJson,
  go,
  heading,
  loaded,
  openConsole,
  ORIGIN,
  watch,
} from "./helpers";

/** Typed by a person as the reason of an operation: it is plain text, and must stay text on every screen. */
const HOSTILE_REASON = '<img src=x onerror="window.__xss=1"> maintenance window';
const STOP = "/api/operations/kill-switch/stop";

test("a request that carries a secret in its body is no way in: the closed request model refuses it and nothing changes", async ({
  page,
}) => {
  const seen = await watch(page);
  await openConsole(page);
  await expectOpen(page);
  const before = await getJson(page, "/api/kill-switch");
  expect(before.status).toBe(200);
  const refused = await page.evaluate(async (stopPath) => {
    const csrf = ((await (await fetch("/api/csrf")).json()) as { csrf: string }).csrf;
    const call = async (body: unknown, headers: Record<string, string> = {}) => {
      const r = await fetch(stopPath, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-CSRF-Token": csrf, ...headers },
        body: JSON.stringify(body),
      });
      return { status: r.status, error: ((await r.json()) as { error: string }).error };
    };
    const stop = { request_id: "e2e-flow-token-0001", reason: "a token is not a field" };
    return [
      await call({ token: "fct_not-a-real-token-0123456789abcdef", ...stop }),
      await call({ ...stop, session: "x" }, { Authorization: "Bearer fct_not-a-real-token-0123456789abcdef" }),
    ];
  }, STOP);
  for (const r of refused) expect(r).toEqual({ status: 422, error: "invalid_request" });
  const after = await getJson(page, "/api/kill-switch");
  expect((after.body as { kill_switch: unknown }).kill_switch).toEqual((before.body as { kill_switch: unknown }).kill_switch);
  await expect(page.locator("[data-kill-switch]").first()).toHaveAttribute("data-kill-switch", "clear");
  expect(seen.external).toEqual([]);
  await seen.save("flow-token-field");
});

test("overview, models, release, pipelines, stop and resume with a confirmation each, as the operating actor, with no sign-in", async ({
  page,
  context,
}) => {
  const seen = await watch(page);

  await test.step("the page: security headers, the bar, no sign-in, no cookie yet", async () => {
    const response = await page.goto("/");
    expect(response).not.toBeNull();
    const headers = response?.headers() ?? {};
    expect(headers["content-security-policy"]).toContain("default-src 'self'");
    expect(headers["content-security-policy"]).toContain("frame-ancestors 'none'");
    expect(headers["x-content-type-options"]).toBe("nosniff");
    expect(headers["cache-control"]).toBe("no-store");
    expect(Object.keys(headers).filter((h) => h.startsWith("access-control-"))).toEqual([]);
    await expect(bar(page)).toBeVisible();
    await expectOpen(page);
    await expectNoLogin(page);
    expect(await context.cookies()).toEqual([]);
  });

  await test.step("overview: the operating actor, state, budget and the kill switch, each value with its state", async () => {
    await go(page, "/", heading("/"));
    const main = page.locator("main");
    await expect(page.getByTestId("actor")).toHaveText("operator");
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
    await rows.first().locator("a[data-resource-kind='candidate']").click();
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
    await expect(main).toContainText("anomaly_demo");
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

  await test.step("stop: a confirmation first, then the banner follows the ledger; the CSRF cookie is the only cookie", async () => {
    await page.getByRole("link", { name: "Operations", exact: true }).click();
    await loaded(page, heading("/operations"));
    await expect(page.locator("[data-kill-state]")).toHaveAttribute("data-kill-state", "clear");
    const panel = page.locator('[data-panel="ops-stop"]');
    const posts: string[] = [];
    page.on("request", (request) => {
      if (request.method() === "POST") posts.push(request.url());
    });
    await panel.getByLabel("Reason", { exact: true }).fill(HOSTILE_REASON);
    await panel.getByRole("button", { name: "Review and confirm" }).click();
    // the reason is shown back as TEXT: no element is made from it; and nothing was sent yet
    await expect(panel.locator("q.quoted")).toHaveText(HOSTILE_REASON);
    await expect(panel.locator("img")).toHaveCount(0);
    await expect(panel.locator("[data-runs-as]")).toContainText("It runs as operator (");
    expect(posts).toEqual([]);
    await expectNoLogin(page);
    await panel.getByRole("button", { name: "Stop everything" }).click(); // (waits until the button is armed)
    // the screen now offers Resume where it offered Stop (so this panel, with its result, is replaced) ...
    await expect(page.locator('[data-panel="ops-resume"]')).toBeVisible();
    await expect(page.locator('[data-panel="ops-stop"]')).toHaveCount(0);
    // ... and the result of the Stop is still on the screen, whole, in the "Last operation" panel
    const last = page.locator("[data-last-operation]");
    await expect(last).toHaveAttribute("data-last-operation", "done");
    await expect(last).toContainText("Last operation: Stop");
    await expect(last).toContainText("Done.");
    await expect(last).toContainText("Active jobs handled");
    await expect(last).toContainText("Recorded in the audit log");
    await expect(last.locator("time")).toHaveCount(1); // the time, formatted
    await expect(page.locator("[data-kill-switch]").first()).toHaveAttribute("data-kill-switch", "set");
    await expect(page.locator("[data-kill-state]")).toHaveAttribute("data-kill-state", "set");
    expect(posts).toEqual([`${ORIGIN}${STOP}`]);
    expect((await getJson(page, "/api/kill-switch")).status).toBe(200);
    expect(await page.evaluate(() => (window as unknown as Record<string, unknown>)["__xss"])).toBeUndefined();
    // the one cookie: the CSRF value, HttpOnly and SameSite=Strict, which the script cannot read; no session cookie
    const cookie = await csrfCookie(context);
    expect(cookie.httpOnly).toBe(true);
    expect(cookie.sameSite).toBe("Strict");
    expect((await context.cookies()).map((c) => c.name)).toEqual([cookie.name]);
    expect(await page.evaluate(() => document.cookie)).toBe("");
    expect(await page.evaluate(() => localStorage.length + sessionStorage.length)).toBe(0);
  });

  await test.step("resume: a confirmation first; a typed reason is again text", async () => {
    const panel = page.locator('[data-panel="ops-resume"]');
    await expect(panel).toBeVisible();
    await panel.getByLabel("Reason", { exact: true }).fill("maintenance is over");
    await panel.getByRole("button", { name: "Review and confirm" }).click();
    await expect(panel).toHaveAttribute("data-phase", "confirm");
    await panel.getByRole("button", { name: "Resume", exact: true }).click();
    await expect(page.locator('[data-panel="ops-stop"]')).toBeVisible();
    await expect(page.locator("[data-last-operation]")).toContainText("Last operation: Resume"); // replaced by the next
    await expect(page.locator('[data-panel="ops-resume"]')).toHaveCount(0);
    await expect(page.locator("[data-kill-switch]").first()).toHaveAttribute("data-kill-switch", "clear");
    await expect(page.locator("[data-kill-state]")).toHaveAttribute("data-kill-state", "clear");
  });

  await test.step("a stop that is backed out of sends nothing", async () => {
    const panel = page.locator('[data-panel="ops-stop"]');
    await panel.getByLabel("Reason", { exact: true }).fill("a second window");
    await panel.getByRole("button", { name: "Review and confirm" }).click();
    await expect(panel).toHaveAttribute("data-phase", "confirm");
    await panel.getByRole("button", { name: "Back" }).click();
    await expect(panel).toHaveAttribute("data-phase", "edit");
    await expect(page.locator("[data-kill-switch]").first()).toHaveAttribute("data-kill-switch", "clear"); // Back sent nothing
  });

  expect(seen.external, "requests to another origin").toEqual([]);
  expect(seen.csp, "CSP violations reported to the console").toEqual([]);
  expect(seen.pageErrors, "uncaught script errors").toEqual([]);
  expect(seen.dialogs, "alert, confirm or prompt dialogs").toEqual([]);
  await seen.save("flow-main");
  expect(ORIGIN).toMatch(/^http:\/\/127\.0\.0\.1:\d+$/);
});
