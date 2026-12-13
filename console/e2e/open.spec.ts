import { expect, test } from "@playwright/test";
import { NAV } from "../src/nav";
import {
  bar,
  dumpPage,
  expectNoLogin,
  expectOpen,
  expectReadOnly,
  getJson,
  go,
  heading,
  loaded,
  openConsole,
  ORIGIN,
  READ_ONLY_ORIGIN,
  readOnlyPage,
  watch,
} from "./helpers";

/**
 * ADR-0073 decision 9 (Y22): the console has no login. It opens on every screen at once; a bar on every page says the
 * operations are open and who they run as (the console resolved an operating actor when it started: `--as operator`).
 * A console that resolved nobody opens read-only and says why. This runs in a browser that has never been anywhere (no
 * cookie, no storage) and asserts what the browser did as well as what it showed: no request to another origin, no CSP
 * violation, no console error, no script error, and no write while only looking.
 */

const STATE_CHANGING = new Set(["POST", "PUT", "PATCH", "DELETE"]);

test("every screen is shown at once with no sign-in, the bar says the operations are open, and looking changes nothing", async ({
  page,
  context,
}) => {
  const seen = await watch(page);
  const writes: { method: string; url: string }[] = [];
  page.on("request", (request) => {
    if (STATE_CHANGING.has(request.method())) writes.push({ method: request.method(), url: request.url() });
  });

  await test.step("the page: security headers, the layout, the bar, no sign-in of any kind", async () => {
    const response = await page.goto("/");
    const headers = response?.headers() ?? {};
    expect(headers["content-security-policy"]).toContain("default-src 'self'");
    expect(headers["content-security-policy"]).toContain("frame-ancestors 'none'");
    expect(headers["x-content-type-options"]).toBe("nosniff");
    expect(Object.keys(headers).filter((h) => h.startsWith("access-control-"))).toEqual([]);
    expect(headers["set-cookie"]).toBeUndefined(); // opening the page sets nothing
    await expect(bar(page)).toBeVisible();
    await expectOpen(page);
    await expect(page.getByTestId("who")).toContainText("operations run as operator");
    await expect(page.getByRole("navigation", { name: "Views" })).toBeVisible();
    await expectNoLogin(page);
  });

  await test.step("the bar cannot be closed: it holds no control and stays on every view", async () => {
    // the one button is the explanation chip (Y13): it explains the bar and neither closes nor hides it
    await expect(bar(page).locator("button:not([data-info-chip]), input, select, a, [role='button']")).toHaveCount(0);
    await expect(bar(page)).not.toContainText(/\b(safe|safely|secure|secured|protected)\b/i);
  });

  await test.step("every view of the navigation is shown, with its own heading, the bar and no error", async () => {
    expect(NAV.length).toBeGreaterThanOrEqual(12);
    for (const item of NAV) {
      await go(page, item.path, heading(item.path));
      await expect(page.getByRole("link", { name: item.label, exact: true })).toBeVisible();
      await expect(bar(page), `${item.path}: the bar stays`).toBeVisible();
      await expectNoLogin(page);
      await expect(page.locator("main").getByRole("alert"), `${item.path}: an error is shown`).toHaveCount(0);
      await dumpPage(page, "open", "operator", item.path, seen);
    }
  });

  await test.step("the data is there: candidates by digest, a release with its permits, a pipeline, the kill switch", async () => {
    await go(page, "/models", heading("/models"));
    const rows = page.locator("main tr[data-integrity]");
    expect(await rows.count()).toBeGreaterThanOrEqual(3);
    await expect(rows.first()).toContainText("sha256:");
    await rows.first().locator("a[data-resource-kind='candidate']").click();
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
    await expect(page.getByTestId("actor")).toHaveText("operator");
    await expect(page.getByTestId("access")).toContainText("open");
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
      await dumpPage(page, "open", "operator", `/models/${digest}`, seen);
    }
    await page.goto("/#/no-such-view");
    await expect(page.locator("main")).toContainText("Not found");
    await dumpPage(page, "open", "operator", "/no-such-view", seen);
  });

  await test.step("the server's own view: an operating actor, and no route to sign in or out", async () => {
    const me = await getJson(page, "/api/me");
    expect(me.status).toBe(200);
    expect(me.body).toMatchObject({
      can_operate: true,
      read_only: false,
      actor_id: "operator",
      reason: null,
      remedies: [],
      auto_selected: false,
    });
    expect(Object.keys(me.body as object).sort()).toEqual([
      "actor_id",
      "auto_selected",
      "can_operate",
      "read_only",
      "reason",
      "remedies",
      "role",
    ]);
    expect((await getJson(page, "/api/overview")).status).toBe(200);
    // there is no session route any more: no method finds one, and none sets a cookie
    for (const method of ["get", "post", "delete"] as const) {
      const r = await page.request.fetch("/api/session", { method, headers: { Origin: ORIGIN }, failOnStatusCode: false });
      // (a write is refused by the guard before routing: 403; a read finds no route: 404.) That there is NO such route
      // is proved by tests/security/test_y23_console_m9.py (every method, guard satisfied: 404 or 405, and no path in
      // the OpenAPI documents); this only checks, from the browser, that none answers and none sets a cookie.
      expect([403, 404, 405], `${method} /api/session`).toContain(r.status());
      expect(r.headers()["set-cookie"], `${method} /api/session sets a cookie`).toBeUndefined();
    }
  });

  // the whole visit of the screens: reads only
  expect(writes.map((r) => `${r.method} ${r.url}`)).toEqual([]);
  expect((await context.cookies()).map((c) => c.name)).toEqual([]); // reading set no cookie at all
  expect(await page.evaluate(() => localStorage.length + sessionStorage.length + document.cookie.length)).toBe(0);
  expect(seen.external, "requests to another origin").toEqual([]);
  expect(seen.csp, "CSP violations reported to the console").toEqual([]);
  expect(seen.pageErrors, "uncaught script errors").toEqual([]);
  expect(seen.dialogs, "alert, confirm or prompt dialogs").toEqual([]);
  expect(seen.consoleErrors, "console errors").toEqual([]);
  await seen.save("open-operating");
});

test("the detail screens are reached through links: the path back, the Project kept, and a clear page for an id that is not there", async ({
  page,
  context,
}) => {
  const seen = await watch(page);
  const writes: string[] = [];
  page.on("request", (request) => {
    if (STATE_CHANGING.has(request.method())) writes.push(`${request.method()} ${request.url()}`);
  });
  const crumbs = page.getByRole("navigation", { name: "Breadcrumb" });
  const unknownCase = "rel-" + "0".repeat(64);

  await test.step("a case: from the Cases screen by its link; the Project survives the click and the breadcrumb leads back", async () => {
    await go(page, "/cases?project=anomaly_demo", heading("/cases"));
    await page.locator("main a[data-resource-kind='case']").first().click();
    await loaded(page, "Case");
    expect(page.url()).toContain("/cases/anomaly_demo");
    expect(page.url()).toContain("project=anomaly_demo");
    await expect(crumbs).toContainText("Cases");
    await expect(crumbs.locator("[aria-current='page']")).toHaveText("anomaly_demo");
    await expect(page.locator("[data-scope-detail]")).toContainText("not filtered by Project");
    await dumpPage(page, "open", "operator", "/cases/anomaly_demo", seen);
    await crumbs.getByRole("link", { name: "Cases" }).click();
    await loaded(page, heading("/cases"));
    expect(page.url()).toContain("project=anomaly_demo");
  });

  await test.step("a release, its permit and its candidate: each by a link, each with the path back to its list", async () => {
    await go(page, "/release", heading("/release"));
    await page.locator("main a[data-resource-kind='release']").first().click();
    await loaded(page, "Release");
    expect(page.url()).toMatch(/#\/releases\/rel-[0-9a-f]{64}/);
    await expect(crumbs).toContainText("Release");
    await expect(crumbs.locator("[aria-current='page']")).toContainText("rel-");
    await dumpPage(page, "open", "operator", "/releases/<id>", seen);

    await page.locator("dl.facts a[data-resource-kind='permit']").click();
    await loaded(page, "Permit");
    expect(page.url()).toMatch(/#\/permits\/permit-[0-9a-f]{16}/);
    await expect(page.locator("[data-permit-note]")).toContainText(":8200");
    await crumbs.getByRole("link", { name: "Release" }).click();
    await loaded(page, heading("/release"));

    await page.locator("main a[data-resource-kind='release']").first().click();
    await loaded(page, "Release");
    await page.locator("dl.facts a[data-resource-kind='candidate']").click();
    await loaded(page, "Candidate");
    expect(page.url()).toContain("/models/sha256:");
    await expect(crumbs).toContainText("Models");
    await expect(page.locator("main")).toContainText("Release records that serve this candidate");
    await crumbs.getByRole("link", { name: "Models" }).click();
    await loaded(page, heading("/models"));
  });

  await test.step("an id that is not there is a clear page with the path back, not a blank page; a wrong id is refused", async () => {
    for (const [route, list, word] of [
      [`/releases/${unknownCase}`, "Release", "Release"],
      ["/jobs/job-0000000000000000", "Ledger", "Job"],
      ["/permits/permit-0000000000000000", "Release", "Permit"],
    ] as const) {
      await page.goto(`/#${route}`);
      const alert = page.locator("main [role='alert'][data-kind='not_found']");
      await expect(alert).toBeVisible();
      await expect(alert).toContainText("Not found");
      await expect(page.locator("main").getByRole("heading", { level: 2 }).first()).toHaveText(word);
      await expect(crumbs.getByRole("link", { name: list })).toBeVisible();
      await dumpPage(page, "open", "operator", route, seen);
    }
    await page.goto("/#/releases/rel-1");
    await expect(page.locator("main [role='alert'][data-kind='invalid']")).toContainText("not the shape of a release id");
  });

  expect(writes).toEqual([]);
  expect(seen.external, "requests to another origin").toEqual([]);
  expect(seen.csp).toEqual([]);
  expect(seen.pageErrors).toEqual([]);
  // the only failed loads are the reads of the ids that are not there (the browser logs a 404 as a console error)
  const failed = seen.responses.filter((r) => r.status >= 400).map((r) => r.url);
  expect([...new Set(failed)].sort()).toEqual([`/api/jobs/job-0000000000000000`, `/api/permits/permit-0000000000000000`, `/api/releases/${unknownCase}`].sort());
  expect(seen.consoleErrors.every((e) => /404/.test(e))).toBe(true);
  expect((await context.cookies()).map((c) => c.name)).toEqual([]);
  // (no `seen.save`: a network record must be listed in `console/e2echeck.py` NET_LABELS to be scanned)
});

test("the operations screen is enabled, asks for a confirmation before anything is sent, and has no token field and no permit control", async ({
  page,
}) => {
  const seen = await watch(page);
  const writes: string[] = [];
  page.on("request", (request) => {
    if (STATE_CHANGING.has(request.method())) writes.push(`${request.method()} ${request.url()}`);
  });
  await openConsole(page, "/#/operations");
  await loaded(page, heading("/operations"));
  await expectOpen(page);
  const panels = page.locator(".action-panel");
  expect(await panels.count()).toBeGreaterThanOrEqual(3);
  for (const panel of await panels.all()) {
    await expect(panel).not.toHaveAttribute("data-locked", "true");
    await expect(panel.locator("[data-locked-reason]")).toHaveCount(0);
  }
  await expectNoLogin(page);
  // no permit control: the group is a view, with the note that says where a permit is issued and revoked
  const permits = page.locator("[data-group='permits']");
  await expect(permits.locator("[data-permit-note]")).toContainText("factory permit");
  await expect(permits.locator("[data-permit-note]")).toContainText(":8200");
  await expect(permits.locator("button:not([data-info-chip])", { hasText: /issue|revoke|read the review packet/i })).toHaveCount(0);
  await expect(permits.locator("input, textarea")).toHaveCount(0);

  // the bar and the kill switch banner are sticky: after scrolling the page down both are still at the top
  const killBanner = page.getByRole("status", { name: "Kill switch" });
  await page.evaluate(() => {
    document.body.style.minHeight = "4000px"; // (the screen may be short on a tall window: make it scroll)
    window.scrollTo(0, 1500);
  });
  expect(await page.evaluate(() => window.scrollY)).toBeGreaterThan(500);
  const barBox = await bar(page).boundingBox();
  const killBox = await killBanner.boundingBox();
  expect(barBox?.y).toBeCloseTo(0, 0);
  expect(killBox?.y).toBeCloseTo(barBox?.height ?? -1, 0); // directly under the bar: neither hides the other
  await expect(bar(page)).toBeInViewport();
  await expect(bar(page)).toContainText("Operations are open");
  // the bar is a strong amber surface with dark text, not a plain white notice
  const colours = await bar(page).evaluate((el) => {
    const css = getComputedStyle(el);
    return { background: css.backgroundColor, color: css.color, weight: getComputedStyle(el.querySelector("strong") ?? el).fontWeight };
  });
  expect(colours.background).toBe("rgb(255, 243, 196)");
  expect(colours.color).toBe("rgb(27, 31, 36)");
  expect(Number(colours.weight)).toBeGreaterThanOrEqual(700);
  await page.evaluate(() => {
    window.scrollTo(0, 0);
  });

  // the confirmation step: typing and pressing "Review and confirm" sends nothing, and says what will happen
  const stop = page.locator('[data-panel="ops-stop"]');
  await stop.getByLabel("Reason", { exact: true }).fill("maintenance window");
  // a double-click on "Review and confirm": the second click lands where the danger button now is. It is disabled
  // for a moment, so nothing is sent, and keyboard focus moved into the confirmation
  await stop.getByRole("button", { name: "Review and confirm" }).dblclick();
  await expect(stop).toHaveAttribute("data-phase", "confirm");
  await expect(stop.locator(".confirm")).toBeFocused();
  await page.waitForTimeout(150);
  expect(writes).toEqual([]);
  await expect(stop.locator("[data-impact]")).toContainText("Sets the kill switch now");
  await expect(stop.locator("[data-runs-as]")).toContainText("It runs as operator (");
  await expect(stop.getByRole("button", { name: "Stop everything" })).toBeVisible(); // armed after a moment
  await expect(stop.getByRole("button", { name: "Stop everything" })).toBeEnabled();
  await expectNoLogin(page);
  await dumpPage(page, "open", "operator", "operations-confirmation", seen);
  // Back leaves without sending
  await stop.getByRole("button", { name: "Back" }).click();
  await expect(stop).toHaveAttribute("data-phase", "edit");
  await expect(stop.getByRole("button", { name: "Review and confirm" })).toBeFocused(); // focus came back
  expect(writes).toEqual([]);
  expect(seen.consoleErrors).toEqual([]);
  expect(seen.external).toEqual([]);
  await seen.save("open-operations");
});

test("a console that resolved nobody is read-only: it says why, every control is disabled and nothing can be sent", async ({
  browser,
}) => {
  const { page, context } = await readOnlyPage(browser);
  try {
    const seen = await watch(page, READ_ONLY_ORIGIN);
    const writes: string[] = [];
    page.on("request", (request) => {
      if (STATE_CHANGING.has(request.method())) writes.push(`${request.method()} ${request.url()}`);
    });
    await openConsole(page, "/#/operations");
    await loaded(page, heading("/operations"));
    await expectReadOnly(page);
    await expect(page.getByTestId("who")).toHaveText("read-only · no operating actor");
    const me = await getJson(page, "/api/me");
    expect(me.body).toMatchObject({
      can_operate: false,
      read_only: true,
      actor_id: null,
      role: null,
      reason: "several_human_actors",
    });
    const panels = page.locator(".action-panel");
    expect(await panels.count()).toBeGreaterThanOrEqual(3);
    for (const panel of await panels.all()) {
      await expect(panel).toHaveAttribute("data-locked", "true");
      await expect(panel.locator("[data-locked-reason]")).toContainText("several human actors");
      for (const control of await panel.locator("input, select, textarea, button:not([data-info-chip])").all()) {
        await expect(control).toBeDisabled();
      }
    }
    await dumpPage(page, "open", "read_only", "/operations (read-only)", seen);
    // forcing the click on a disabled control does nothing: no confirmation and no request
    await page.getByRole("button", { name: "Review and confirm" }).first().click({ force: true });
    await expect(page.getByRole("button", { name: "Stop everything" })).toHaveCount(0);
    await expect(page.getByRole("button", { name: "Resume", exact: true })).toHaveCount(0);
    expect(writes).toEqual([]);
    // reading is unchanged: the screens are all there
    await go(page, "/models", heading("/models"));
    expect(await page.locator("main tr[data-integrity]").count()).toBeGreaterThanOrEqual(3);
    expect(seen.consoleErrors).toEqual([]);
    expect(seen.external).toEqual([]);
    expect(seen.csp).toEqual([]);
    await seen.save("open-read-only");
  } finally {
    await context.close();
  }
});
