import { expect, test } from "@playwright/test";
import type { Browser, BrowserContext, Page } from "@playwright/test";
import { NAV } from "../src/nav";
import { BASE_URL } from "./env";
import { bar, dumpPage, expectNoLogin, expectOpen, getJson, go, heading, loaded, ORIGIN, watch, type Watch } from "./helpers";
import {
  chartProblems,
  chipProblems,
  colourProblems,
  crawlProblems,
  DISMISSED_KEY,
  expectedTime,
  formatProblems,
  FULL_TIME,
  visibleText,
} from "./m9checks";

/**
 * Y23-S1: what M9 added to the console, in a REAL chromium against a real console process over the fixture project
 * (ADR-0073). One test per point of the request. Every test also asserts what the browser did while it was shown: no
 * request to another origin, no CSP violation, no console error, no script error, no dialog (`finish`). The bar that
 * says the operations are open is asserted (`expectOpen`) on every screen that tests (2)-(5) and (7) walk through and
 * once or more in the others; tests (1), (3), (4)(5) and (6) walk the screens listed in them, not "every screen" of
 * every state. The checks are functions of `m9checks.ts`, which `m9-self.spec.ts` runs on pages that are broken on
 * purpose, and the Python test runs the real console with a fault put into its bundle. What this does not show:
 * Firefox and WebKit (chromium only), another OS.
 *
 * Titles start with `(<point>)`; `tests/integration/test_y23_console_m9_e2e.py` pins them.
 */

/** The screens that are shown under a Project (and the ones under a Project that has no data): dumped for the scan. */
const PROJECT_ROUTES = ["/models?project=anomaly_demo", "/models?project=fraud_demo", "/?project=fraud_demo", "/cases?project=anomaly_demo&model=iforest"];
const ZONE = "Asia/Tokyo";
test.use({ timezoneId: ZONE });

const STATE_CHANGING = new Set(["POST", "PUT", "PATCH", "DELETE"]);

/** What every test asserts about the browser itself at its end, then records the network for the Python scan. */
async function finish(seen: Watch, label: string | null): Promise<void> {
  expect(seen.external, "requests to another origin").toEqual([]);
  expect(seen.csp, "CSP violations").toEqual([]);
  expect(seen.pageErrors, "uncaught script errors").toEqual([]);
  expect(seen.dialogs, "alert, confirm or prompt dialogs").toEqual([]);
  expect(seen.consoleErrors, "console errors").toEqual([]);
  if (label !== null) await seen.save(label);
}

async function newPage(browser: Browser, options: { timezoneId?: string; colorScheme?: "dark" | "light" } = {}): Promise<{ page: Page; context: BrowserContext }> {
  const context = await browser.newContext({ baseURL: BASE_URL, serviceWorkers: "block", locale: "en-US", timezoneId: options.timezoneId ?? ZONE, ...(options.colorScheme === undefined ? {} : { colorScheme: options.colorScheme }) });
  return { page: await context.newPage(), context };
}

const selectProject = (page: Page) => page.getByLabel("Project", { exact: true });
const selectModel = (page: Page) => page.getByLabel("Model", { exact: true });

/** The address of the first resource link of `kind` on the screen `list` (the fixture has one of each kind and more). */
async function firstHref(page: Page, list: string, kind: string): Promise<string> {
  await go(page, list, heading(list));
  const href = await page.locator(`main a[data-resource-kind='${kind}']`).first().getAttribute("href");
  if (href === null) throw new Error(`${list} has no ${kind} link: the fixture lost its data`);
  return href;
}

/** One detail screen of each kind the console has, as addresses (`#/...`). */
async function detailHrefs(page: Page): Promise<Record<string, string>> {
  return {
    case: await firstHref(page, "/cases", "case"),
    candidate: await firstHref(page, "/models", "candidate"),
    release: await firstHref(page, "/release", "release"),
    permit: await firstHref(page, "/release", "permit"),
    workflow: await firstHref(page, "/pipelines", "workflow"),
    experiment: await firstHref(page, "/search", "experiment"),
    job: await firstHref(page, "/ledger", "job"),
  };
}

/** Open the screen at the address `href` (`#/...`) and wait until it has stopped loading. */
async function openHref(page: Page, href: string): Promise<void> {
  await page.goto(`/${href}`);
  const main = page.locator("main");
  await expect(main.getByRole("heading", { level: 2 }).first(), href).toBeVisible();
  await expect(main).not.toContainText(/Loading|Reading|Checking/);
}

test("(2) the Project and Model are chosen at the top, live in the address, survive reload, back and a shared link, and a bad address falls back in words", async ({
  page,
  browser,
}) => {
  const seen = await watch(page);
  const apiUrls: string[] = [];
  page.on("request", (request) => {
    if (request.url().includes("/api/")) apiUrls.push(request.url());
  });
  await go(page, "/models", heading("/models"));
  await expectOpen(page);
  const rows = page.locator("main tr[data-integrity]");
  const all = await rows.count();
  expect(all, "candidates with All projects").toBeGreaterThanOrEqual(3);

  await test.step("choosing a Project writes it to the address and the screen follows it", async () => {
    await expect(selectProject(page)).toHaveValue("");
    await expect(selectModel(page)).toHaveCount(0); // no Model until a Project is chosen
    await selectProject(page).selectOption("fraud_demo");
    await expect(page).toHaveURL(/#\/models\?project=fraud_demo$/);
    await loaded(page, heading("/models"));
    await expect(rows, "the fixture has no fraud_demo candidate").toHaveCount(0);
    await selectProject(page).selectOption("anomaly_demo");
    await expect(page).toHaveURL(/#\/models\?project=anomaly_demo$/);
    await expect(rows.first()).toBeVisible();
    expect(await rows.count()).toBeGreaterThanOrEqual(3);
    await expect(selectModel(page)).toBeVisible();
    await selectModel(page).selectOption("iforest");
    await expect(page).toHaveURL(/#\/models\?project=anomaly_demo&model=iforest$/);
    // the links the screen offers keep the Project
    await loaded(page, heading("/models"));
    const hrefs = await page.locator("main a[data-resource-kind='candidate']").evaluateAll((els) => els.map((e) => e.getAttribute("href") ?? ""));
    expect(hrefs.length).toBeGreaterThanOrEqual(1);
    for (const href of hrefs) expect(href, "a candidate link drops the Project").toContain("project=anomaly_demo");
  });

  await test.step("the choice is the address only: a reload, back and forward and a shared link give the same screen; nothing is stored", async () => {
    const chosen = page.url();
    await page.reload();
    await loaded(page, heading("/models"));
    await expect(selectProject(page)).toHaveValue("anomaly_demo");
    await expect(selectModel(page)).toHaveValue("iforest");
    expect(page.url()).toBe(chosen);
    await page.goBack();
    await expect(page).toHaveURL(/#\/models\?project=anomaly_demo$/);
    await expect(selectProject(page)).toHaveValue("anomaly_demo");
    await expect(selectModel(page)).toHaveValue("");
    await page.goBack();
    await expect(page).toHaveURL(/#\/models\?project=fraud_demo$/);
    await expect(selectProject(page)).toHaveValue("fraud_demo");
    await page.goForward();
    await page.goForward();
    await expect(page).toHaveURL(/#\/models\?project=anomaly_demo&model=iforest$/);
    // a shared link opened in a browser that has never been here
    const { page: guest, context } = await newPage(browser);
    try {
      const guestSeen = await watch(guest);
      await guest.goto(chosen);
      await loaded(guest, heading("/models"));
      await expect(selectProject(guest)).toHaveValue("anomaly_demo");
      await expect(selectModel(guest)).toHaveValue("iforest");
      expect(await guest.evaluate(() => localStorage.length + sessionStorage.length + document.cookie.length)).toBe(0);
      await finish(guestSeen, null);
    } finally {
      await context.close();
    }
    expect(await page.evaluate(() => localStorage.length + sessionStorage.length + document.cookie.length)).toBe(0);
  });

  await test.step("a screen that is not about one Project says so instead of pretending to be filtered", async () => {
    await go(page, "/?project=fraud_demo", heading("/"));
    await expect(page.getByTestId("scope-bar")).toBeVisible();
    await expect(page.locator("main")).toContainText("not filtered by Project");
  });

  await test.step("an address with a bad Project or Model falls back to All, says why in words, and sends the bad value to nobody", async () => {
    apiUrls.length = 0;
    await go(page, "/models?project=nope&model=x", heading("/models"));
    const announce = page.getByTestId("scope-announce");
    await expect(announce).toContainText("Part of the address was ignored");
    await expect(announce).toContainText('project "nope" is not one of anomaly_demo, fraud_demo, forecast_demo, recommendation_demo, vision_demo, nlp_demo');
    await expect(announce.locator("[data-scope-ignored]")).toBeVisible();
    await expect(selectProject(page)).toHaveValue("");
    expect(await page.locator("main tr[data-integrity]").count()).toBeGreaterThanOrEqual(3); // All projects is what is shown
    await go(page, "/models?project=anomaly_demo&model=zzz", heading("/models"));
    await expect(announce).toContainText('model "zzz" is not a model of anomaly_demo');
    await expect(selectProject(page)).toHaveValue("anomaly_demo");
    await expect(selectModel(page)).toHaveValue("");
    expect(apiUrls.filter((u) => /nope|zzz|model=x/.test(u)), "a bad value was sent to the backend").toEqual([]);
    expect(apiUrls.filter((u) => u.includes("project=anomaly_demo")).length, "the valid Project is sent").toBeGreaterThan(0);
  });
  await finish(seen, "m9-project");
});

test("(1) the explanation chips open with Enter and with Space, are named by aria-describedby, close with Escape, and never open on hover", async ({ page }) => {
  const seen = await watch(page);
  await go(page, "/", heading("/"));
  await expectOpen(page);
  const chips = page.locator("main button[data-info-chip]");
  expect(await chips.count(), "chips on the Overview").toBeGreaterThanOrEqual(5);
  expect(await chipProblems(page, chips.first(), "Overview heading chip")).toEqual([]);
  // another chip on the same screen: opening one closes the other, only one note is ever open
  const second = chips.nth(1);
  await chips.first().focus();
  await page.keyboard.press("Enter");
  await second.focus();
  await page.keyboard.press("Enter");
  await expect(second).toHaveAttribute("aria-expanded", "true");
  await expect(chips.first()).toHaveAttribute("aria-expanded", "false");
  await expect(page.locator("[data-info-popover]")).toHaveCount(1);
  await page.keyboard.press("Escape");
  await expect(page.locator("[data-info-popover]")).toHaveCount(0);

  // one chip on each screen of the navigation: the first of the screen (its heading's), exercised by keyboard
  for (const item of NAV) {
    await go(page, item.path, heading(item.path));
    const first = page.locator("main button[data-info-chip]").first();
    await expect(first, `${item.path}: a chip`).toBeVisible();
    expect(await chipProblems(page, first, `${item.path} first chip`), item.path).toEqual([]);
  }

  await go(page, "/operations", heading("/operations"));
  const operationChip = page.locator('[data-panel="ops-stop"] button[data-info-chip]').first();
  await expect(operationChip).toBeVisible();
  expect(await chipProblems(page, operationChip, "the chip of the Stop operation")).toEqual([]);
  await operationChip.focus();
  await page.keyboard.press("Enter");
  const note = page.locator("[data-info-popover]");
  await expect(note).toBeVisible();
  // (the default browser is en-US, so the note is English; M10 made the words language-explicit: the same four facts
  // are asserted in English here and in Japanese on the same screen loaded with `lang=ja`)
  for (const word of ["What happens", "Who can run it", "Whether it can be undone", "What is audited"]) await expect(note).toContainText(word);
  await page.keyboard.press("Escape");
  await page.goto("/#/operations?lang=ja");
  const japaneseChip = page.locator('[data-panel="ops-stop"] button[data-info-chip]').first();
  await expect(japaneseChip).toBeVisible();
  expect(await chipProblems(page, japaneseChip, "the chip of the Stop operation (lang=ja)")).toEqual([]);
  await japaneseChip.focus();
  await page.keyboard.press("Enter");
  const japaneseNote = page.locator("[data-info-popover]");
  await expect(japaneseNote).toBeVisible();
  for (const word of ["何が起きるか", "誰が実行できるか", "元に戻せるか", "監査に残るもの"]) await expect(japaneseNote).toContainText(word);
  for (const word of ["What happens", "Who can run it"]) await expect(japaneseNote).not.toContainText(word);
  await page.keyboard.press("Escape");

  // a chip on a table is the table's legend: it lists the terms of that table
  await go(page, "/models", heading("/models"));
  const legend = page.locator("main button[data-info-chip='legend']").first();
  await expect(legend).toBeVisible();
  await legend.focus();
  await page.keyboard.press("Enter");
  await expect(page.locator("[data-info-legend-list]")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.locator("[data-info-legend-list]")).toHaveCount(0);
  await finish(seen, "m9-chips");
});

test("(3) every chart the fixture has data for is drawn with a title, a description and a table of the same values; a screen without data says so", async ({ page }) => {
  const seen = await watch(page);
  const details = await detailHrefs(page);
  // Each screen with every chart it holds, exactly (a chart appearing, vanishing or flipping between drawn and
  // "no data" fails): `kind` is a drawn chart, `kind:empty` one that says it has no data (and `says` what it says).
  const screens: { path: string; charts: string[]; says?: [string, RegExp][] }[] = [
    { path: "#/", charts: ["bar-compare", "bar-compare", "meter"] },
    { path: "#/cases?project=anomaly_demo", charts: ["bar-compare"] },
    { path: "#/search", charts: ["trend-line"] },
    { path: "#/pipelines", charts: ["stage-flow", "stage-flow", "stage-flow", "stage-flow", "stage-flow"] },
    // the dashboard's latency, and (Y36) one chart of the successful responses per breakdown: the fixture's one live
    // group by candidate, by release and by backend
    { path: "#/inference", charts: ["bar-compare", "bar-compare", "bar-compare", "bar-compare"] },
    { path: "#/ledger", charts: ["bar-compare", "bar-compare", "meter"] },
    { path: "#/release", charts: ["blue-green:empty"], says: [["blue-green", /No case has a published route/]] },
    { path: "#/monitoring", charts: ["bar-compare:empty"], says: [["bar-compare", /No drift report/]] },
    { path: "#/development", charts: ["bar-compare", "bar-compare:empty"], says: [["bar-compare", /No development loop/]] },
    { path: "#/async-jobs", charts: ["bar-compare:empty"], says: [["bar-compare", /job store does not exist/]] },
    { path: details["case"] ?? "", charts: ["stage-flow"] },
    { path: details["candidate"] ?? "", charts: ["lineage-graph"] },
    {
      path: details["release"] ?? "",
      charts: ["blue-green:empty", "state-timeline:empty"],
      says: [
        ["blue-green", /No case has a published route/],
        ["state-timeline", /No operation names this release/],
      ],
    },
    { path: details["workflow"] ?? "", charts: ["stage-flow"] },
    { path: details["experiment"] ?? "", charts: ["state-timeline", "trend-line"] },
  ];
  let drawn = 0;
  for (const screen of screens) {
    expect(screen.path, "a detail screen of the fixture").toMatch(/^#\//);
    await openHref(page, screen.path);
    await expectOpen(page);
    const found = await page.locator("main [data-chart]").evaluateAll((els) => els.map((e) => `${e.getAttribute("data-chart") ?? "?"}${e.hasAttribute("data-empty") ? ":empty" : ""}`).sort());
    expect(found, `${screen.path}: the charts of the screen`).toEqual([...screen.charts].sort());
    const charts = page.locator("main [data-chart]:not([data-empty])");
    for (let i = 0; i < (await charts.count()); i += 1) {
      expect(await chartProblems(charts.nth(i), `${screen.path} #${String(i)}`)).toEqual([]);
      drawn += 1;
    }
    for (const [kind, words] of screen.says ?? []) {
      const none = page.locator(`main [data-chart='${kind}'][data-empty='true']`);
      await expect(none, `${screen.path}: ${kind} says it has no data`).toContainText(words);
      await expect(none.getByRole("button", { name: /Show as table/ })).toHaveCount(0); // nothing is drawn in its place
      await expect(none.locator("svg rect, svg circle, svg polygon")).toHaveCount(0);
    }
  }
  expect(drawn, "drawn charts checked").toBe(screens.reduce((n, s) => n + s.charts.filter((c) => !c.endsWith(":empty")).length, 0));
  expect(drawn).toBeGreaterThanOrEqual(20);

  await test.step("the trial chart says its values are optimistic, and its table holds the rounded values of the screen's table", async () => {
    await go(page, "/search", heading("/search"));
    const trend = page.locator("main [data-chart='trend-line']").first();
    await expect(trend.locator("[data-optimistic]")).toContainText("Optimistic");
    await expect(trend.locator("[data-optimistic-tag]")).toBeVisible();
    await trend.getByRole("button", { name: "Show as table" }).click();
    const table = trend.locator("[data-chart-table]");
    await expect(table).toContainText("0.612");
    await expect(table).toContainText("0.64");
    await expect(table).not.toContainText("0.6123456");
  });
  await finish(seen, "m9-charts");
});

test("(4)(5) numbers are rounded to three decimals and every time reads yyyy-mm-dd hh:mm:ss (zone), on every screen and in the charts", async ({ page, browser }) => {
  const seen = await watch(page);
  const routes = [...NAV.map((item) => item.path), ...PROJECT_ROUTES];
  const found: string[] = [];
  let times = 0;
  for (const route of routes) {
    await go(page, route, heading(route.split("?")[0] ?? route));
    await expectOpen(page);
    const text = await visibleText(page);
    expect(formatProblems(text, route), route).toEqual([]);
    for (const m of text.matchAll(FULL_TIME)) {
      times += 1;
      if (m[7] !== "JST") found.push(`${route}: ${m[0]}`);
    }
    await dumpPage(page, "m9", "operator", route, seen);
  }
  expect(found, "a time that is not in the browser's zone").toEqual([]);
  expect(times, "formatted times on the screens").toBeGreaterThanOrEqual(30);

  await test.step("a long decimal of the data is rounded on the screen, and the exact value is kept where it can be read", async () => {
    await go(page, "/search", heading("/search"));
    const rounded = page.locator("main .num[data-raw='0.6123456']").first();
    await expect(rounded).toHaveText("0.612");
    await expect(rounded).toHaveAttribute("title", /0\.6123456/);
    expect(await visibleText(page)).not.toContain("0.6123456");
  });

  await test.step("the zone is the browser's: the same instant in three more zones, each as the browser's own formatter says", async () => {
    await go(page, "/", heading("/"));
    const instant = (await page.locator("main time[datetime]").first().getAttribute("datetime")) ?? "";
    expect(instant).toMatch(/^\d{4}-\d{2}-\d{2}T/);
    for (const [zone, suffix] of [
      ["Asia/Tokyo", /^\(JST\)$/],
      ["UTC", /^\(UTC\)$/],
      ["America/New_York", /^\((EST|EDT)\)$/],
      ["Europe/London", /^\((GMT|BST|UTC\+00:00|UTC\+01:00)\)$/],
    ] as const) {
      const { page: p, context } = await newPage(browser, { timezoneId: zone });
      try {
        const zoneSeen = await watch(p);
        await go(p, "/", heading("/"));
        const first = p.locator("main time[datetime]").first();
        const shown = (await first.textContent()) ?? "";
        const at = (await first.getAttribute("datetime")) ?? "";
        const expectedText = expectedTime(at, zone);
        expect(shown.startsWith(`${expectedText} `), `${zone}: ${shown} for ${at}`).toBe(true);
        expect(shown.slice(expectedText.length + 1), zone).toMatch(suffix);
        await finish(zoneSeen, null);
      } finally {
        await context.close();
      }
    }
  });
  await finish(seen, "m9-format");
});

const MISSING_RELEASE = "#/releases/rel-" + "0".repeat(64);

test("(6) the page and its panels are light, in a light and in a dark system setting, on every screen, detail and Project view, in an opened chip and in the confirmation step, with no dark or black background anywhere", async ({ browser }) => {
  for (const scheme of ["light", "dark"] as const) {
    const { page, context } = await newPage(browser, { colorScheme: scheme });
    try {
      const seen = await watch(page);
      const details = await detailHrefs(page);
      const hrefs = [
        ...NAV.map((item) => `#${item.path}`),
        ...PROJECT_ROUTES.map((r) => `#${r}`),
        ...Object.values(details),
        MISSING_RELEASE, // the page of an id that is not there
        "#/no-such-view",
      ];
      for (const href of hrefs) {
        await page.goto(`/${href}`);
        await expect(page.locator("main").getByRole("heading", { level: 2 }).first(), href).toBeVisible();
        await expect(page.locator("main")).not.toContainText(/Loading|Reading|Checking/);
        expect(await colourProblems(page, `${scheme} ${href}`), `${scheme} ${href}`).toEqual([]);
        // (an exact match: a REAL release id starts with "0" in 1 run in 16, so a prefix test took a real release
        // for the missing one and expected a 404 from it)
        if (href === MISSING_RELEASE) {
          // the one read that is meant to fail. That it failed is read from the RESPONSES (as open.spec does): the
          // page shows its alert only after the 404 answer, and an answer is always seen. The browser logs a 404
          // as a console error, and that line may arrive a moment after the alert is drawn, so it is allowed here,
          // not required: what must hold is that no console error other than a 404 appears.
          await expect(page.locator("main [role='alert']"), `${scheme} the page of the missing id says so`).toBeVisible();
          expect(
            seen.responses.some((r) => r.status === 404 && r.url.endsWith(`/api/releases/rel-${"0".repeat(64)}`)),
            `${scheme} the 404 answer of the missing id was seen`,
          ).toBe(true);
          expect(seen.consoleErrors.every((e) => /404/.test(e)), "nothing but the 404 of the missing id").toBe(true);
          seen.consoleErrors.length = 0;
        }
      }
      // an opened chip's note (and a table's legend list), over the page
      await go(page, "/operations", heading("/operations"));
      const chip = page.locator('[data-panel="ops-stop"] button[data-info-chip]').first();
      await chip.focus();
      await page.keyboard.press("Enter");
      await expect(page.locator("[data-info-popover]")).toBeVisible();
      expect(await colourProblems(page, `${scheme} an opened chip`)).toEqual([]);
      await page.keyboard.press("Escape");
      await go(page, "/models", heading("/models"));
      await page.locator("main button[data-info-chip='legend']").first().focus();
      await page.keyboard.press("Enter");
      await expect(page.locator("[data-info-legend-list]")).toBeVisible();
      expect(await colourProblems(page, `${scheme} an opened legend`)).toEqual([]);
      await page.keyboard.press("Escape");
      // the operations screen in its confirmation step (its buttons and panels)
      await go(page, "/operations", heading("/operations"));
      await expectOpen(page);
      const stop = page.locator('[data-panel="ops-stop"]');
      await stop.getByLabel("Reason", { exact: true }).fill("theme check");
      await stop.getByRole("button", { name: "Review and confirm" }).click();
      await expect(stop).toHaveAttribute("data-phase", "confirm");
      expect(await colourProblems(page, `${scheme} confirmation step`)).toEqual([]);
      await stop.getByRole("button", { name: "Back" }).click();
      await expect(stop).toHaveAttribute("data-phase", "edit");
      const colour = await page.evaluate(() => ({ scheme: getComputedStyle(document.documentElement).colorScheme, text: getComputedStyle(document.body).color }));
      expect(colour.scheme).toBe("light");
      expect(colour.text).not.toBe("rgb(255, 255, 255)");
      await finish(seen, scheme === "light" ? "m9-theme" : null);
    } finally {
      await context.close();
    }
  }
});

test("(7) every resource link goes to its own page, with the Project kept, and no link leads to a page that is not there", async ({ page }) => {
  const seen = await watch(page);
  const lists: [string, string][] = [
    ["/cases", "case"],
    ["/models", "candidate"],
    ["/release", "release"],
    ["/release", "permit"],
    ["/pipelines", "workflow"],
    ["/search", "experiment"],
    ["/ledger", "job"],
    ["/evaluations", "evaluation"],
    ["/development", "loop"],
  ];

  await test.step("a click on a link of each kind opens that resource's page (an address and a heading), and the breadcrumb leads back", async () => {
    for (const [route, kind] of lists) {
      await go(page, route, heading(route));
      const link = page.locator(`main a[data-resource-kind='${kind}']`).first();
      await expect(link, `${route}: a ${kind} link`).toBeVisible();
      const href = (await link.getAttribute("href")) ?? "";
      expect(href).toMatch(/^#\//);
      await link.click();
      await expect.poll(() => new URL(page.url()).hash, `${kind}: the address after the click`).toBe(href);
      const main = page.locator("main");
      await expect(main.getByRole("heading", { level: 2 }).first()).toBeVisible();
      await expect(main).not.toContainText(/Loading|Reading|Checking/);
      await expect(main.getByRole("alert"), `${kind}: ${href} shows an error`).toHaveCount(0);
      await expect(page.getByRole("navigation", { name: "Breadcrumb" })).toBeVisible();
      await expectOpen(page);
    }
  });

  const hrefs = new Set<string>();
  await test.step("every link of every screen, with and without a Project, is collected", async () => {
    for (const route of [...NAV.map((item) => item.path), "/models?project=anomaly_demo", "/cases?project=anomaly_demo", "/release?project=anomaly_demo"]) {
      await go(page, route, heading(route.split("?")[0] ?? route));
      for (const href of await page.locator("main a[data-resource-kind]").evaluateAll((els) => els.map((e) => e.getAttribute("href") ?? ""))) hrefs.add(href);
    }
    expect(hrefs.size).toBeGreaterThanOrEqual(20);
    const kinds = new Set([...hrefs].map((h) => h.split("/")[1]?.split("?")[0]));
    for (const kind of ["cases", "models", "releases", "permits", "pipelines", "experiments", "jobs", "evaluations", "development"]) expect(kinds, `no link of kind ${kind}`).toContain(kind);
  });

  await test.step("on a Project's screen the links keep the Project", async () => {
    await go(page, "/models?project=anomaly_demo", heading("/models"));
    const carried = await page.locator("main a[data-resource-kind='candidate'], main a[data-resource-kind='case']").evaluateAll((els) => els.map((e) => e.getAttribute("href") ?? ""));
    expect(carried.length).toBeGreaterThanOrEqual(2);
    for (const href of carried) expect(href).toContain("project=anomaly_demo");
  });

  await test.step("opening each address in a fresh load: the address is the href, the screen's own read is made and answers, nothing else answers 400 or more, there is a heading and no error", async () => {
    const problems: string[] = [];
    for (const href of [...hrefs].sort()) problems.push(...(await crawlProblems(page, href)));
    expect(problems, "what is wrong with the destinations of the links").toEqual([]);
  });

  await test.step("the crawl can fail: an id that is not there is reported, by its own read and by its error panel", async () => {
    const missing = await crawlProblems(page, "#/releases/rel-" + "0".repeat(64));
    expect(missing.some((p) => p.includes("its own read /api/releases/rel-") && p.includes("answered 404"))).toBe(true);
    expect(missing.some((p) => p.includes("an error panel is shown"))).toBe(true);
    // (the browser logs that 404 as a console error: it is expected here and nowhere else)
    seen.consoleErrors.length = 0;
    // an address the crawl does not know how to read is refused, never passed
    await expect(crawlProblems(page, "#/nowhere/x")).rejects.toThrow(/no API is known/);
  });
  await finish(seen, "m9-links");
});

test("(8) Getting Started is the first item of the navigation, its banner closes and stays closed, and it comes back when the browser cannot remember", async ({ page, browser }) => {
  const seen = await watch(page);
  const banner = page.getByTestId("first-visit");
  const nav = page.getByRole("navigation", { name: "Views" });

  await test.step("it is the first item, and it opens with every section", async () => {
    await page.goto("/#/cases");
    await loaded(page, heading("/cases"));
    await expect(nav.getByRole("link").first()).toHaveText("Getting Started");
    expect(NAV[0]?.path).toBe("/getting-started");
    await expect(banner).toBeVisible(); // first visit: it points at Getting Started
    await nav.getByRole("link").first().click();
    await expect(page).toHaveURL(/#\/getting-started$/);
    await loaded(page, "Getting Started");
    await expect(page.getByTestId("getting-started")).toBeVisible();
    expect(await page.locator("[data-section]").count()).toBeGreaterThanOrEqual(5);
    await expect(page.getByTestId("cannot-do")).toBeVisible();
    await expect(page.getByTestId("walkthrough")).toBeVisible();
    await expect(page.locator("[data-chart='screen-map']")).toBeVisible();
    await expect(banner, "the banner is not shown on the page it points at").toHaveCount(0);
    await expectNoLogin(page);
    await expectOpen(page);
    // the page's links lead to screens that are there (the walkthrough's)
    const links = await page.getByTestId("walkthrough").locator("a").evaluateAll((els) => els.map((e) => e.getAttribute("href") ?? ""));
    expect(links.length).toBeGreaterThanOrEqual(3);
    for (const href of links) {
      await page.goto(`/${href}`);
      await expect(page.locator("main").getByRole("heading", { level: 2 }).first()).toBeVisible();
      await expect(page.locator("main").getByRole("alert")).toHaveCount(0);
    }
  });

  await test.step("closing the banner keeps it closed on every screen and after a reload; the one thing stored is a constant", async () => {
    await page.goto("/#/ledger");
    await loaded(page, heading("/ledger"));
    await expect(banner).toBeVisible();
    await banner.getByRole("button", { name: "Close" }).click();
    await expect(banner).toHaveCount(0);
    await page.reload();
    await loaded(page, heading("/ledger"));
    await expect(banner).toHaveCount(0);
    for (const route of ["/", "/models", "/operations"]) {
      await go(page, route, heading(route));
      await expect(banner, route).toHaveCount(0);
    }
    expect(await page.evaluate((key) => ({ length: localStorage.length, value: localStorage.getItem(key), session: sessionStorage.length }), DISMISSED_KEY)).toEqual({ length: 1, value: "1", session: 0 });
    // the bar of the operations is not this banner: it is still there
    await expect(bar(page)).toBeVisible();
  });

  await test.step("a browser that blocks storage: the banner closes for the visit, comes back after a reload, and nothing breaks", async () => {
    const context = await browser.newContext({ baseURL: BASE_URL, serviceWorkers: "block", locale: "en-US", timezoneId: ZONE });
    try {
      await context.addInitScript(() => {
        const blocked = (): never => {
          throw new DOMException("storage is blocked", "SecurityError");
        };
        Object.defineProperty(window, "localStorage", { get: blocked });
        Object.defineProperty(window, "sessionStorage", { get: blocked });
      });
      const blockedPage = await context.newPage();
      const blockedSeen = await watch(blockedPage);
      await blockedPage.goto("/#/ledger");
      await loaded(blockedPage, heading("/ledger"));
      const blockedBanner = blockedPage.getByTestId("first-visit");
      await expect(blockedBanner).toBeVisible();
      await blockedBanner.getByRole("button", { name: "Close" }).click();
      await expect(blockedBanner).toHaveCount(0);
      await go(blockedPage, "/models", heading("/models"));
      await expect(blockedBanner, "still closed for this visit").toHaveCount(0);
      await blockedPage.reload();
      await loaded(blockedPage, heading("/models"));
      await expect(blockedBanner, "it comes back when nothing could be remembered").toBeVisible();
      await expectOpen(blockedPage);
      await finish(blockedSeen, null);
    } finally {
      await context.close();
    }
  });
  await finish(seen, "m9-start");
});

test("(9) one real write: Stop and Resume through the screen, each after a confirmation that arms after a moment, run as the operating actor with no token", async ({ page }) => {
  const seen = await watch(page);
  const posts: { url: string; headers: Record<string, string>; body: unknown }[] = [];
  const headerReads: Promise<void>[] = [];
  page.on("request", (request) => {
    if (!STATE_CHANGING.has(request.method())) return;
    const post = { url: request.url(), headers: {} as Record<string, string>, body: request.postDataJSON() as unknown };
    posts.push(post);
    headerReads.push(request.allHeaders().then((headers) => void Object.assign(post.headers, headers))); // (the browser adds Origin itself)
  });
  await go(page, "/operations", heading("/operations"));
  await expectOpen(page);
  await expectNoLogin(page);
  const before = await getJson(page, "/api/kill-switch");
  expect(JSON.stringify(before.body)).toContain("clear");
  await expect(page.locator("[data-kill-state]")).toHaveAttribute("data-kill-state", "clear");

  const stop = page.locator('[data-panel="ops-stop"]');
  await stop.getByLabel("Reason", { exact: true }).fill("Y23 browser check: stop");
  // A MutationObserver inside the page records the confirm button at its first appearance and at every change, with
  // the page's own clock, so the result does not depend on how fast this test runs: it must first be seen disabled
  // (with the words that say it is waiting), a click on it must be swallowed, and it must be seen enabled only later.
  await page.evaluate(() => {
    type Seen = { t: number; disabled: boolean; text: string };
    const log: Seen[] = [];
    (window as unknown as { __confirm: { log: Seen[]; clicks: number } }).__confirm = { log, clicks: 0 };
    new MutationObserver(() => {
      const button = document.querySelector<HTMLButtonElement>('[data-panel="ops-stop"] button.danger');
      if (button === null) return;
      const last = log[log.length - 1];
      if (last?.disabled === button.disabled && last.text === button.textContent) return;
      log.push({ t: performance.now(), disabled: button.disabled, text: button.textContent });
      if (button.disabled) {
        (window as unknown as { __confirm: { clicks: number } }).__confirm.clicks += 1;
        button.click(); // a click on a disabled button: nothing may come of it
      }
    }).observe(document.body, { subtree: true, childList: true, attributes: true, characterData: true });
  });
  await stop.getByRole("button", { name: "Review and confirm" }).click();
  await expect(stop).toHaveAttribute("data-phase", "confirm");
  expect(posts, "the confirmation step sent nothing").toEqual([]);
  const armed = stop.getByRole("button", { name: "Stop everything" });
  await expect(armed).toBeEnabled();
  const seenButton = await page.evaluate(() => (window as unknown as { __confirm: { log: { t: number; disabled: boolean; text: string }[]; clicks: number } }).__confirm);
  const [first, ...later] = seenButton.log;
  expect(first, "the confirm button was seen at its first appearance").toBeDefined();
  expect(first?.disabled, "disabled at its first appearance").toBe(true);
  expect(first?.text).toMatch(/ready in a moment/);
  expect(seenButton.clicks, "a click on the waiting button was made").toBeGreaterThanOrEqual(1);
  expect(posts, "a click on the waiting button sent something").toEqual([]);
  const enabled = later.find((entry) => !entry.disabled);
  expect(enabled?.text, "then it says what it does").toBe("Stop everything");
  expect((enabled?.t ?? 0) - (first?.t ?? 0), "the page kept the button disabled for about the 600 ms wait").toBeGreaterThanOrEqual(500);
  // verified: disabled at first render, a click on it is swallowed, enabled only >= 500 ms later by the page's own
  // clock. Not verified: that a person could not press it sooner by some other means than the button.
  await armed.click();
  await expect(page.locator("[data-last-operation]")).toContainText("Done.");
  await expect(page.locator("[data-kill-switch]").first()).toHaveAttribute("data-kill-switch", "set");
  await expectOpen(page);

  const resume = page.locator('[data-panel="ops-resume"]');
  await resume.getByLabel("Reason", { exact: true }).fill("Y23 browser check: resume");
  await resume.getByRole("button", { name: "Review and confirm" }).click();
  await expect(resume).toHaveAttribute("data-phase", "confirm");
  await resume.getByRole("button", { name: "Resume", exact: true }).click();
  await expect(page.locator("[data-last-operation]")).toContainText("Last operation: Resume");
  await expect(page.locator("[data-kill-switch]").first()).toHaveAttribute("data-kill-switch", "clear");

  await Promise.all(headerReads);
  expect(posts.map((p) => p.url)).toEqual([`${ORIGIN}/api/operations/kill-switch/stop`, `${ORIGIN}/api/operations/kill-switch/resume`]);
  for (const post of posts) {
    expect(Object.keys(post.body as object).sort(), "the body of a write").toEqual(["reason", "request_id"]);
    expect(post.headers["x-csrf-token"], "the CSRF value is sent").toBeTruthy();
    expect(post.headers["authorization"], "no credential is sent").toBeUndefined();
    expect(post.headers["origin"]).toBe(ORIGIN);
  }
  await finish(seen, "m9-write");
});
