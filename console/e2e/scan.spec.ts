import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import { NAV } from "../src/nav";
import { dumpPage, getJson, heading, loaded, openConsole, READ_ONLY_ORIGIN, readOnlyPage, watch, type Watch } from "./helpers";

/**
 * Every screen, as the browser rendered it, written to `dom/*.json` for the Python scan: the check there reads the
 * visible text and the DOM (attribute values included) for canary strings, actor tokens and hostile markup. The
 * screens are rendered for the console that resolved an operating actor (`operator`: the operations are open) and for
 * the one that resolved nobody (`read_only`). There is no sign-in, so there is no per-person view: what anyone who
 * reaches a console sees is what is scanned. The spec itself records what a page did that it must not: script that
 * ran, elements made from data, a request to another origin, a CSP violation, a console error.
 */
async function everyScreen(page: Page, role: string, seen: Watch): Promise<void> {
  const routes = NAV.map((item) => item.path);
  expect(routes.length).toBeGreaterThanOrEqual(12);
  for (const route of routes) {
    await page.goto(`/#${route}`);
    await loaded(page, heading(route));
    await dumpPage(page, "scan", role, route, seen);
  }
  // every candidate's own page, and a route that does not exist
  const list = await getJson(page, "/api/candidates?limit=100");
  expect(list.status).toBe(200);
  const digests = (list.body as { items: { candidate: string }[] }).items.map((i) => i.candidate);
  expect(digests.length).toBeGreaterThanOrEqual(3);
  for (const digest of digests) {
    await page.goto(`/#/models/${digest}`);
    await loaded(page, "Candidate");
    await dumpPage(page, "scan", role, `/models/${digest}`, seen);
  }
  await page.goto("/#/no-such-view");
  await expect(page.locator("main")).toContainText("Not found");
  await dumpPage(page, "scan", role, "/no-such-view", seen);

  expect(seen.external).toEqual([]);
  expect(seen.csp).toEqual([]);
  expect(seen.pageErrors).toEqual([]);
  expect(seen.dialogs).toEqual([]);
  expect(seen.consoleErrors).toEqual([]);
  await seen.save(`scan-${role}`);
}

test("every screen rendered for the console that resolved an operating actor holds nothing it must not", async ({ page }) => {
  const seen = await watch(page);
  await openConsole(page);
  await everyScreen(page, "operator", seen);
});

test("every screen rendered for the console that resolved nobody holds nothing it must not", async ({ browser }) => {
  const { page, context } = await readOnlyPage(browser);
  try {
    const seen = await watch(page, READ_ONLY_ORIGIN);
    await openConsole(page);
    await everyScreen(page, "read_only", seen);
  } finally {
    await context.close();
  }
});
