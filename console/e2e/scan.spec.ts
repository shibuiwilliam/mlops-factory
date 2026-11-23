import { expect, test } from "@playwright/test";
import { NAV } from "../src/nav";
import { TOKEN_AGENT, TOKEN_HUMAN } from "./env";
import { dumpPage, heading, ORIGIN, getJson, loaded, openAnonymous, openSignIn, signIn, watch } from "./helpers";

/**
 * Every screen, as the browser rendered it, written to `dom/*.json` for the Python scan: the check there reads the
 * visible text and the DOM (attribute values included) for canary strings, actor tokens and hostile markup. The
 * screens are rendered for the anonymous viewer (no sign-in, ADR-0072: what anyone who reaches the console sees), for
 * the human and for the agent. The spec itself records what a page did that it must not: script that ran, elements
 * made from data, a request to another origin, a CSP violation, a console error.
 */
for (const [role, token] of [
  ["anonymous", null],
  ["human", TOKEN_HUMAN],
  ["agent", TOKEN_AGENT],
] as const) {
  test(`every screen rendered for the ${role} holds nothing it must not`, async ({ page }) => {
    const seen = await watch(page);
    if (token === null) {
      await openAnonymous(page);
      // the sign-in panel is part of what an anonymous viewer can open: scanned too
      await openSignIn(page);
      await dumpPage(page, "scan", role, "sign-in-panel", seen);
      await page.keyboard.press("Escape");
      await expect(page.getByRole("dialog")).toHaveCount(0);
    } else {
      await signIn(page, token);
    }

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
    expect(ORIGIN).toContain("127.0.0.1");
  });
}
