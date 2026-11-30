import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import { dumpPage, expectOpen, watch, type Watch } from "./helpers";
import { formatProblems, FULL_TIME, visibleText } from "./m9checks";
import { finish, settled } from "./m10checks";

/**
 * Y38-S2: the screens M12 added or extended, in a REAL chromium against a real console process over the fixture project
 * with the M12 records (`e2efixture.add_m12_data`; ADR-0077, design 17 section 8). Every screen is opened and written to
 * `dom/m12-*.json` for the Python scan for canaries; numbers and times are checked in the console's formats; the links
 * lead to their screens; and no screen offers to start, permit or accept anything (nor does the browser send anything
 * but reads). Not shown: Firefox, WebKit, another operating system.
 *
 * Titles start with `(<point>)`; `tests/integration/test_y38_console_fixture_project.py` pins them.
 */
test.use({ timezoneId: "Asia/Tokyo" });

/** The list screens of M12 (a test compares them with `e2echeck.M12_SCREENS`). */
const SCREENS = ["/", "/quick", "/tracking", "/evaluations", "/development", "/data", "/inference", "/async-jobs", "/search", "/activity"];
/** The detail screens of M12: the pattern, the list its links are on and the kind of those links. */
const DETAILS = [
  { route: "/quick/:run", list: "/quick", kind: "quick" },
  { route: "/tracking/:experiment", list: "/tracking", kind: "tracking_experiment" },
  { route: "/tracking/runs/:run", list: "/tracking", kind: "tracking_run" },
  { route: "/evaluations/:report", list: "/evaluations", kind: "evaluation" },
  { route: "/development/:loop", list: "/development", kind: "loop" },
  { route: "/models/:digest", list: "/evaluations", kind: "candidate" },
] as const;
const DATED = ["/quick", "/tracking", "/evaluations", "/development", "/data", "/activity"];
const PER_KIND = 4;

async function open(page: Page, href: string): Promise<void> {
  await page.goto(`/${href}`);
  await settled(page, href);
}

async function linksOf(page: Page, kind: string): Promise<string[]> {
  const found = await page.locator(`main a[data-resource-kind='${kind}']`).evaluateAll((els) => els.map((e) => e.getAttribute("href") ?? ""));
  return [...new Set(found)];
}

/** Every M12 screen as an address: the lists, and up to `PER_KIND` detail screens of each kind found on its list. */
async function screens(page: Page): Promise<{ route: string; href: string }[]> {
  const out: { route: string; href: string }[] = SCREENS.map((route) => ({ route, href: `#${route}` }));
  for (const detail of DETAILS) {
    await open(page, `#${detail.list}`);
    const hrefs = await linksOf(page, detail.kind);
    expect(hrefs.length, `${detail.list} has no ${detail.kind} link: the fixture lost its data`).toBeGreaterThan(0);
    for (const href of hrefs.slice(0, PER_KIND)) out.push({ route: detail.route, href });
  }
  return out;
}

/**
 * What on a page could start or change something: every control of the view that is not one of the controls a read view
 * has (an explanation chip, a chart's table switch, the pager, the copy of a digest, a list filter), and anything of the
 * operations panels.
 */
async function controlProblems(page: Page, where: string): Promise<string[]> {
  return page.evaluate((at) => {
    const view = (e: Element): boolean =>
      e.matches("button[data-info-chip], button.chart-toggle, button.copy, select") || e.closest("nav.pager") !== null;
    const controls = "main button, main input, main select, main textarea, main form, main [role='button'], main [contenteditable='true'], main .action-panel";
    return [...document.querySelectorAll(controls)]
      .filter((e) => !view(e) || e.closest("form, .action-panel") !== null)
      .map((e) => `${at}: not a view control: ${e.tagName.toLowerCase()} ${e.textContent.trim().slice(0, 60)}`);
  }, where);
}

function reads(seen: Watch): void {
  expect(seen.responses.filter((r) => r.method !== "GET" && r.method !== "HEAD").map((r) => `${r.method} ${r.url}`), "something that is not a read was sent").toEqual([]);
}

test("(1) every M12 screen opens with its records, its numbers rounded and its times in the console's form", async ({ page }) => {
  test.setTimeout(240_000);
  const seen = await watch(page);
  await open(page, "#/");
  await expectOpen(page);
  let rounded = 0;
  for (const { route, href } of await screens(page)) {
    await open(page, href);
    const text = await visibleText(page);
    expect(formatProblems(text, href), href).toEqual([]);
    if (DATED.includes(route)) expect([...text.matchAll(FULL_TIME)].length, `${href}: no time`).toBeGreaterThan(0);
    if (SCREENS.includes(route) && route !== "/") expect(await page.locator("main table tbody tr").count(), `${href}: no row`).toBeGreaterThan(0);
    const long = page.locator("main .num[data-raw='0.6123456']");
    for (let i = 0; i < (await long.count()); i += 1) {
      await expect(long.nth(i), href).toHaveText("0.612");
      rounded += 1;
    }
    if (route === "/evaluations") expect(text).toContain("inconclusive");
    if (route === "/inference") expect(text).toContain("unfaithful");
    await dumpPage(page, "m12", "operator", route, seen);
  }
  expect(rounded, "a long decimal of the fixture on some screen").toBeGreaterThan(0);
  finish(seen);
  await seen.save("m12-screens");
});

test("(2) the links of the M12 screens lead to their screens", async ({ page }) => {
  test.setTimeout(240_000);
  const seen = await watch(page);
  const found = new Map<string, Set<string>>();
  for (const route of SCREENS) {
    await open(page, `#${route}`);
    const links = await page
      .locator("main a[href^='#/']")
      .evaluateAll((els) => els.map((e) => [e.getAttribute("data-resource-kind") ?? (e.getAttribute("href") ?? "").split(/[/?]/)[1] ?? "", e.getAttribute("href") ?? ""] as const));
    for (const [kind, href] of links) found.set(kind, (found.get(kind) ?? new Set<string>()).add(href));
  }
  for (const kind of ["quick", "tracking_experiment", "tracking_run", "evaluation", "loop", "candidate", "workflow", "job"]) {
    expect([...found.keys()], `no ${kind} link on the M12 screens`).toContain(kind);
  }
  for (const hrefs of found.values()) {
    for (const href of [...hrefs].slice(0, 2)) {
      await page.goto("about:blank");
      await open(page, href);
      expect(new URL(page.url()).hash, "the address of the link").toBe(href);
      await expect(page.locator("main [role='alert']"), `${href}: an error panel`).toHaveCount(0);
    }
  }
  // and by a click, from the time series of every run to each kind of screen it names, and back
  for (const kind of ["quick", "workflow", "loop", "job", "evaluation"]) {
    await open(page, "#/activity?limit=100");
    const link = page.locator(`main a[data-resource-kind='${kind}']`).first();
    const href = await link.getAttribute("href");
    expect(href, `/activity has no ${kind} link`).not.toBeNull();
    await link.click();
    await settled(page, href ?? kind);
    expect(new URL(page.url()).hash).toBe(href);
    await page.goBack();
    await expect(page).toHaveURL(/#\/activity/);
  }
  reads(seen);
  finish(seen);
  await seen.save("m12-links");
});

test("(3) no M12 screen offers to start, permit or accept anything, and the browser only reads", async ({ page }) => {
  test.setTimeout(240_000);
  const seen = await watch(page);
  const problems: string[] = [];
  for (const { route, href } of await screens(page)) {
    await open(page, href);
    problems.push(...(await controlProblems(page, href)));
    if (route !== "/") await expect(page.locator("main a[href^='#/operations']"), `${href}: a way to an operation`).toHaveCount(0);
  }
  expect(problems).toEqual([]);
  reads(seen);
  finish(seen);
  await seen.save("m12-controls");
});

test("(self) the control check fails on a start button, a form and an operations panel, and passes the view controls", async ({ page }) => {
  await page.setContent(
    "<main><button>Start run</button><form><select></select></form><div class='action-panel'><button data-info-chip='x'>?</button></div><input></main>",
  );
  // the button, the form, the list inside it, the panel, the chip inside the panel and the text field
  expect(await controlProblems(page, "broken")).toHaveLength(6);
  await page.setContent(
    "<main><button data-info-chip='x'>?</button><button class='chart-toggle'>Show as table</button><nav class='pager'><button>Next</button></nav><select></select></main>",
  );
  expect(await controlProblems(page, "view")).toEqual([]);
});
