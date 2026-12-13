import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import { dumpPage, expectOpen, watch, type Watch } from "./helpers";
import { formatProblems, FULL_TIME, visibleText } from "./m9checks";
import { finish, settled } from "./m10checks";

/**
 * Y38-S2: the screens M12 added or extended, in a REAL chromium against a real console process over the fixture project
 * with the M12 records (`e2efixture.add_m12_data`; ADR-0077, design 17 section 8). Every screen is opened and written to
 * `dom/m12-*.json` for the Python scan for canaries; each list screen's own tables hold the rows of planted records;
 * numbers and times are checked in the console's formats; the links lead to their screens; and no screen offers to
 * start, permit or accept anything (nor does the browser send anything but reads). Not shown: Firefox, WebKit, another
 * operating system.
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

/** Ids of planted records (a test compares them with the fixture's). */
const PLANTED = {
  failedRun: "20261127-7a1d2c3b-4e5f-4a6b-8c7d-9e0f1a2b3c4d",
  loop: "exploop-req-y38-anomaly-1",
  refusedReport: `sha256:${"f".repeat(64)}`,
  batchJob: "bj-3333333333333333",
};

/** A row a screen must hold: in the table with this data attribute (its own table), matching `row` and holding `text`. */
interface Row {
  readonly table: string;
  readonly row: string;
  readonly text?: string;
}

const KINDS = ["quick", "pipeline", "tuning", "experiment_loop", "batch", "async_job", "case_run", "acceptance"];

/** For each list screen, the rows of planted records its own tables must show. */
const ROWS: Record<string, readonly Row[]> = {
  "/quick": [{ table: "data-quick-runs", row: `[data-run='${PLANTED.failedRun}'][data-run-state='failed']` }],
  "/tracking": [
    { table: "data-tracking-experiments", row: "[data-experiment-id='1'][data-kind='case']", text: "anomaly_demo" },
    { table: "data-tracking-experiments", row: "[data-experiment-id='2'][data-kind='quick']" },
  ],
  "/evaluations": [
    { table: "data-evaluation-reports", row: "[data-verdict='inconclusive'][data-integrity='verified']" },
    { table: "data-evaluation-reports", row: `[data-report='${PLANTED.refusedReport}'][data-integrity='refused']` },
    { table: "data-evaluation-intakes", row: "[data-intake-state='refused']", text: "candidate_unverified" },
  ],
  "/development": [{ table: "data-loops", row: `:has([data-resource-id='${PLANTED.loop}'])` }],
  "/data": [
    { table: "data-manifests", row: "[data-manifest='ai4i2020'][data-manifest-state='read']" },
    { table: "data-manifests", row: "[data-manifest='sms-spam'][data-manifest-state='refused']" },
    { table: "data-cards", row: "[data-card='model_card'][data-card-case='anomaly_demo'][data-card-state='present']" },
    { table: "data-case-runs='case_run'", row: "[data-run-case='anomaly_demo'][data-run-profile='lite']" },
  ],
  "/inference": [
    { table: "data-inference-groups='candidate'", row: "[data-group-case='anomaly_demo'][data-provenance='live']" },
    { table: "data-inference-jobs", row: "[data-job-kind='batch'][data-job-status='completed']" },
    { table: "data-inference-explanations", row: "[data-explanation]", text: "unfaithful" },
  ],
  "/async-jobs": [
    { table: "data-async-jobs", row: "[data-job-status='failed']", text: "invalid input" },
    { table: "data-batch-jobs", row: `[data-job='${PLANTED.batchJob}'][data-job-status='completed']` },
  ],
  "/search": [{ table: "data-ranges", row: "", text: "train.hgb.max_iter" }],
  "/activity": [
    { table: "data-activity", row: `[data-kind='quick'][data-run='${PLANTED.failedRun}'][data-state='failed']` },
    { table: "data-activity", row: `[data-kind='experiment_loop'][data-run='${PLANTED.loop}']` },
    ...KINDS.map((kind) => ({ table: "data-activity", row: `[data-kind='${kind}'][data-run]` })),
  ],
};

/** The wanted rows that are not in their table; a row of another table of the page does not count. */
async function rowProblems(page: Page, where: string, wants: readonly Row[]): Promise<string[]> {
  const out: string[] = [];
  for (const want of wants) {
    const rows = page.locator(`main table[${want.table}] > tbody > tr${want.row}`);
    const found = want.text === undefined ? rows : rows.filter({ hasText: want.text });
    if ((await found.count()) === 0) out.push(`${where}: no row ${want.row} ${want.text ?? ""} in the table [${want.table}]`);
  }
  return out;
}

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
    if (SCREENS.includes(route) && route !== "/") {
      const wants = ROWS[route] ?? [];
      expect(wants.length, `${href}: no row is named for this screen`).toBeGreaterThan(0);
      await expect.poll(() => rowProblems(page, href, wants), { message: href }).toEqual([]);
    }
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

test("(self) the row check passes only on a row of the named table that matches and holds the text", async ({ page }) => {
  const wants = [{ table: "data-own", row: "[data-state='failed']", text: "planted" }];
  // the record is in another table; the own table holds the text in a row of another state, and the state without it
  await page.setContent(
    "<main><table data-other><tbody><tr data-state='failed'><td>planted</td></tr></tbody></table>" +
      "<table data-own><thead><tr data-state='failed'><th>planted</th></tr></thead>" +
      "<tbody><tr data-state='done'><td>planted</td></tr><tr data-state='failed'><td>other</td></tr></tbody></table></main>",
  );
  expect(await rowProblems(page, "broken", wants)).toHaveLength(1);
  await page.setContent("<main><table data-own><tbody><tr data-state='failed'><td>planted</td></tr></tbody></table></main>");
  expect(await rowProblems(page, "own", wants)).toEqual([]);
});
