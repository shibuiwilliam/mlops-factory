import { expect, test } from "@playwright/test";
import type { Browser, Page } from "@playwright/test";
import { NAV, navKey } from "../src/nav";
import { shell as jaShell } from "../src/i18n/messages/ja/shell";
import { DETAIL_ROUTES, readOnlyPage, READ_ONLY_ORIGIN, watch, type Watch } from "./helpers";
import {
  browserState,
  chipProblems,
  dumpReading,
  finish,
  installMixed,
  languageProblems,
  LANGS,
  newPage,
  readScreen,
  settled,
  storageProblems,
  titleProblems,
  withLang,
  type Lang,
} from "./m10checks";

/**
 * Y28-S1: the console's English/Japanese switch (ADR-0074 decision 2), in a REAL chromium against a real console process
 * over the fixture project. One test per point of the request:
 *
 * (1) in `en` no screen shows Japanese (the language select, which is both languages by design, is left out);
 * (2) in `ja` no screen shows an English sentence outside identifier elements, and no opened chip does either;
 * (3) the select changes the address' `lang`, `<html lang>`, the title and the navigation, and the choice survives a
 *     reload, back and forward and a click on an internal link, and lives beside the Project;
 * (4) the browser's language decides the default, an unknown `lang` is ignored;
 * (5) the browser did nothing it must not (asserted at the end of every test: no console error, no request to another
 *     origin, no CSP violation, no script error, no dialog).
 *
 * The rules of (1) and (2) are those of `console/src/i18n/mixed.ts`, installed in the page from that file (see
 * `m10checks.ts`); residual wording is REPORTED by the failing test with the screen and the text, never filtered out.
 * `m10-self.spec.ts` runs the checks on pages that are broken on purpose. Not shown: Firefox, WebKit, another OS.
 *
 * Titles start with `(<point>)`; `tests/integration/test_y28_console_i18n_e2e.py` pins them.
 */

/** The screens that are shown under a Project (and the one under a Project that has no data): the same as `m9.spec.ts`. */
const PROJECT_ROUTES = ["/models?project=anomaly_demo", "/models?project=fraud_demo", "/?project=fraud_demo", "/cases?project=anomaly_demo&model=iforest"];
const MISSING_RELEASE = "/releases/rel-" + "0".repeat(64);
const NOT_FOUND = "/no-such-view";
test.use({ timezoneId: "Asia/Tokyo" });

/** One detail screen of each kind the console has, as addresses (`#/...`): the first link of the list's own screen. */
async function detailHrefs(page: Page): Promise<Record<string, string>> {
  const first = async (list: string, kind: string): Promise<string> => {
    await page.goto(`/#${list}?lang=en`);
    await settled(page, list);
    const href = await page.locator(`main a[data-resource-kind='${kind}']`).first().getAttribute("href");
    if (href === null) throw new Error(`${list} has no ${kind} link: the fixture lost its data`);
    return href;
  };
  return {
    case: await first("/cases", "case"),
    candidate: await first("/models", "candidate"),
    release: await first("/release", "release"),
    permit: await first("/release", "permit"),
    workflow: await first("/pipelines", "workflow"),
    experiment: await first("/search", "experiment"),
    job: await first("/ledger", "job"),
    quick: await first("/quick", "quick"),
    tracking_experiment: await first("/tracking", "tracking_experiment"),
    tracking_run: await first("/tracking", "tracking_run"),
    evaluation: await first("/evaluations", "evaluation"),
    loop: await first("/development", "loop"),
  };
}

/** Every address the walk visits, with and without a Project (`#/...`, with no `lang`). */
async function allAddresses(page: Page): Promise<{ href: string; name: string }[]> {
  const details = await detailHrefs(page);
  expect(Object.keys(details)).toHaveLength(DETAIL_ROUTES.length);
  return [
    ...NAV.map((item) => ({ href: `#${item.path}`, name: item.path })),
    ...PROJECT_ROUTES.map((route) => ({ href: `#${route}`, name: `${route} (Project)` })),
    ...Object.entries(details).map(([kind, href]) => ({ href, name: `${kind} detail` })),
    { href: `#${MISSING_RELEASE}`, name: "release that is not there (error panel)" },
    { href: `#${NOT_FOUND}`, name: "unknown route" },
  ];
}

/**
 * Walk every address in `lang` (the address carries `lang`), read each screen with the console's rules, open every
 * distinct chip and read its note. Returns what is wrong, the number of screens and of notes read.
 */
async function walk(page: Page, lang: Lang, addresses: { href: string; name: string }[], seen: Watch): Promise<{ problems: string[]; screens: number; notes: number }> {
  const problems: string[] = [];
  const done = new Set<string>();
  let screens = 0;
  let notes = 0;
  for (const { href, name } of addresses) {
    const where = `${lang} ${name}`;
    await page.goto(`/${withLang(href, lang)}`);
    await settled(page, where);
    const reading = await readScreen(page);
    problems.push(...languageProblems(reading, lang, where), ...titleProblems(reading, lang, where));
    const chips = await chipProblems(page, lang, where, done);
    problems.push(...chips.problems);
    dumpReading("m10", lang, name, reading, chips.opened);
    screens += 1;
    notes += chips.opened;
  }
  // the operations screen in its confirmation step: the words of the panel's second step
  const stepWhere = `${lang} /operations (confirmation step)`;
  await page.goto(`/${withLang("#/operations", lang)}`);
  await settled(page, stepWhere);
  const panel = page.locator('[data-panel="ops-stop"]');
  await panel.getByRole("textbox").first().fill("y28 language check");
  await panel.locator("button:not([data-info-chip])").first().click();
  await expect(panel).toHaveAttribute("data-phase", "confirm");
  await expect(panel.locator("button.danger")).toBeEnabled();
  const confirm = await readScreen(page);
  problems.push(...languageProblems(confirm, lang, stepWhere));
  dumpReading("m10", lang, "operations (confirmation step)", confirm, 0);
  screens += 1;
  expect(seen.external).toEqual([]);
  return { problems, screens, notes };
}

async function walkEverything(page: Page, browser: Browser, lang: Lang, seen: Watch): Promise<void> {
  const addresses = await allAddresses(page);
  const found = await walk(page, lang, addresses, seen);
  expect(found.screens, "screens read").toBe(NAV.length + PROJECT_ROUTES.length + DETAIL_ROUTES.length + 2 + 1);
  expect(found.notes, "chip notes read").toBeGreaterThanOrEqual(30);
  // the console that resolved nobody (read-only): its bar and its disabled operations are other words
  const { page: ro, context } = await readOnlyPage(browser);
  try {
    await installMixed(ro);
    const roSeen = await watch(ro, READ_ONLY_ORIGIN);
    const roFound = await walk2(ro, lang, [
      { href: "#/", name: "read-only /" },
      { href: "#/operations", name: "read-only /operations (disabled)" },
    ]);
    found.problems.push(...roFound);
    finish(roSeen);
  } finally {
    await context.close();
  }
  expect(found.problems, `${lang}: what is wrong with the screens (screen: text)`).toEqual([]);
}

/** The read-only console's screens: the page and its chips, no confirmation step (it is disabled). */
async function walk2(page: Page, lang: Lang, addresses: { href: string; name: string }[]): Promise<string[]> {
  const problems: string[] = [];
  const done = new Set<string>();
  for (const { href, name } of addresses) {
    const where = `${lang} ${name}`;
    await page.goto(`/${withLang(href, lang)}`);
    await settled(page, where);
    const reading = await readScreen(page);
    problems.push(...languageProblems(reading, lang, where), ...titleProblems(reading, lang, where));
    problems.push(...(await chipProblems(page, lang, where, done)).problems);
    dumpReading("m10", lang, name, reading, 0);
  }
  return problems;
}

test("(1) in en no screen shows Japanese (every navigation entry, the detail screens, the Project views, the error panel, the confirmation step, every chip's note)", async ({ browser }) => {
  test.setTimeout(240_000); // (about 27 screens and every distinct chip: 25 s on a quiet Mac)
  const { page, context } = await newPage(browser, "en-US");
  try {
    const seen = await watch(page);
    try {
      await walkEverything(page, browser, "en", seen);
      finish(seen, true);
    } finally {
      await seen.save("m10-en"); // (kept even when the walk reports findings: the record is what the browser saw)
    }
  } finally {
    await context.close();
  }
});

test("(2) in ja no screen shows an English sentence outside identifier elements (every navigation entry, the detail screens, the Project views, the error panel, the confirmation step, every chip's note)", async ({ browser }) => {
  test.setTimeout(240_000);
  const { page, context } = await newPage(browser, "en-US");
  try {
    const seen = await watch(page);
    try {
      await walkEverything(page, browser, "ja", seen);
      finish(seen, true);
    } finally {
      await seen.save("m10-ja"); // (kept even when the walk reports findings: the record is what the browser saw)
    }
  } finally {
    await context.close();
  }
});

const select = (page: Page) => page.getByLabel("Language / 言語", { exact: true });
const navFirst = (page: Page) => page.getByRole("navigation").getByRole("link").first();
const htmlLang = (page: Page) => page.evaluate(() => document.documentElement.lang);
const hashOf = (page: Page) => new URL(page.url()).hash;
const queryOf = (page: Page) => new URLSearchParams(hashOf(page).split("?")[1] ?? "");

test("(3) the language select changes the address, <html lang>, the title and the navigation, and the choice survives reload, back and forward, internal links and the Project", async ({ browser }) => {
  const { page, context } = await newPage(browser, "en-US");
  try {
    const seen = await watch(page);
    const apiUrls: string[] = [];
    const apiBodies: string[] = [];
    page.on("request", (request) => {
      if (request.url().includes("/api/")) {
        apiUrls.push(request.url());
        apiBodies.push(request.postData() ?? "");
      }
    });
    await page.goto("/#/");
    await settled(page, "overview");
    await test.step("the select is named, offers the two languages in their own names, and starts at the browser's language", async () => {
      await expect(select(page)).toBeVisible();
      await expect(select(page).locator("option")).toHaveText(["English", "日本語"]);
      await expect(select(page)).toHaveValue("en");
      await expect.poll(() => htmlLang(page)).toBe("en");
      await expect(navFirst(page)).toHaveText("Getting Started");
      await expect.poll(() => page.title()).toBe("MLOps Factory console");
    });

    await test.step("choosing Japanese writes lang=ja, sets <html lang>, the title and the navigation, and replaces the history entry", async () => {
      const entries = await page.evaluate(() => history.length);
      await select(page).selectOption("ja");
      await expect(page).toHaveURL(/#\/\?lang=ja$/);
      await expect.poll(() => htmlLang(page)).toBe("ja");
      await expect(navFirst(page)).toHaveText("はじめに");
      await expect.poll(() => page.title()).toBe("MLOps Factory コンソール");
      await expect(select(page)).toHaveValue("ja");
      expect(await page.evaluate(() => history.length), "choosing a language is not a navigation").toBe(entries);
      await expect(page.getByRole("navigation").getByRole("link")).toHaveText(NAV.map((item) => (jaShell as Readonly<Record<string, string>>)[navKey(item)] ?? item.path));
    });

    await test.step("a reload keeps it, and so does a copy of the address opened in a fresh page", async () => {
      await page.reload();
      await settled(page, "reload");
      await expect(page).toHaveURL(/#\/\?lang=ja$/);
      await expect.poll(() => htmlLang(page)).toBe("ja");
      await expect(navFirst(page)).toHaveText("はじめに");
      await expect(select(page)).toHaveValue("ja");
      const copy = await newPage(browser, "en-US");
      try {
        await copy.page.goto(page.url());
        await settled(copy.page, "copy");
        await expect.poll(() => htmlLang(copy.page)).toBe("ja");
        await expect(navFirst(copy.page)).toHaveText("はじめに");
      } finally {
        await copy.context.close();
      }
    });

    await test.step("a click on an internal link keeps lang (navigation, a resource link, the breadcrumb), and back and forward return to the address as it was", async () => {
      await page.getByRole("navigation").getByRole("link", { name: "ケース", exact: true }).click();
      await expect(page).toHaveURL(/#\/cases\?lang=ja$/);
      await settled(page, "cases");
      await expect.poll(() => htmlLang(page)).toBe("ja");
      const link = page.locator("main a[data-resource-kind='case']").first();
      const href = (await link.getAttribute("href")) ?? "";
      expect(href, "the resource link carries the language").toContain("lang=ja");
      await link.click();
      await expect.poll(() => hashOf(page)).toBe(href);
      await settled(page, "case");
      expect(queryOf(page).get("lang")).toBe("ja");
      await expect.poll(() => htmlLang(page)).toBe("ja");
      const crumb = page.getByRole("navigation").filter({ has: page.locator("a") }).last();
      await expect(crumb).toBeVisible();
      await page.getByRole("navigation").getByRole("link", { name: "モデル", exact: true }).click();
      await expect(page).toHaveURL(/#\/models\?lang=ja$/);
      await page.goBack();
      await expect.poll(() => hashOf(page)).toBe(href);
      await expect.poll(() => htmlLang(page)).toBe("ja");
      await page.goBack();
      await expect(page).toHaveURL(/#\/cases\?lang=ja$/);
      await expect(navFirst(page)).toHaveText("はじめに");
      await page.goBack();
      await expect(page).toHaveURL(/#\/\?lang=ja$/);
      await expect.poll(() => htmlLang(page)).toBe("ja");
      await page.goForward();
      await page.goForward();
      await page.goForward();
      await expect(page).toHaveURL(/#\/models\?lang=ja$/);
      await expect.poll(() => htmlLang(page)).toBe("ja");
      await expect(select(page)).toHaveValue("ja");
    });

    await test.step("lang and the Project live in one address: each change keeps the other", async () => {
      const project = page.locator('[data-testid="scope-bar"] select').first();
      await page.goto("/#/models?lang=ja");
      await settled(page, "models");
      await project.selectOption("anomaly_demo");
      await expect.poll(() => [...queryOf(page).entries()].sort().join("|")).toBe("lang,ja|project,anomaly_demo");
      await select(page).selectOption("en");
      await expect.poll(() => [...queryOf(page).entries()].sort().join("|")).toBe("lang,en|project,anomaly_demo");
      await expect(navFirst(page)).toHaveText("Getting Started");
      await expect.poll(() => htmlLang(page)).toBe("en");
      await settled(page, "models en");
      await expect(project).toHaveValue("anomaly_demo");
      const model = page.locator('[data-testid="scope-bar"] select').nth(1);
      await model.selectOption("iforest");
      await expect.poll(() => [...queryOf(page).entries()].sort().join("|")).toBe("lang,en|model,iforest|project,anomaly_demo");
      await select(page).selectOption("ja");
      await expect.poll(() => [...queryOf(page).entries()].sort().join("|")).toBe("lang,ja|model,iforest|project,anomaly_demo");
      await page.reload();
      await settled(page, "models reload");
      await expect(project).toHaveValue("anomaly_demo");
      await expect(model).toHaveValue("iforest");
      await expect(select(page)).toHaveValue("ja");
      // the links of a Project screen keep both
      const hrefs = await page.locator("main a[data-resource-kind='candidate']").evaluateAll((els) => els.map((e) => e.getAttribute("href") ?? ""));
      expect(hrefs.length).toBeGreaterThanOrEqual(1);
      for (const h of hrefs) {
        expect(h, "a candidate link drops the Project").toContain("project=anomaly_demo");
        expect(h, "a candidate link drops the language").toContain("lang=ja");
      }
      // the Project and Model names are identifiers: the same in both languages
      await expect(project).toHaveValue("anomaly_demo");
    });

    await test.step("the language is never sent to the backend", () => {
      expect(apiUrls.length, "API reads were made").toBeGreaterThan(20);
      expect(apiUrls.filter((u) => /lang|locale|language/i.test(new URL(u).search + new URL(u).pathname))).toEqual([]);
      expect(apiBodies.filter((b) => /lang|locale|language/i.test(b))).toEqual([]);
    });
    finish(seen);
    await seen.save("m10-switch");
  } finally {
    await context.close();
  }
});

test("(4) the browser's language is the default (ja-JP opens in Japanese, en-US in English), an unknown or repeated lang falls back to it, and a lang in the address wins over the browser", async ({ browser }) => {
  const opens = async (locale: string, query: string): Promise<{ lang: string; first: string; title: string }> => {
    const { page, context } = await newPage(browser, locale);
    try {
      const seen = await watch(page);
      await page.goto(`/#/${query}`);
      await settled(page, `${locale} ${query}`);
      const result = { lang: await htmlLang(page), first: (await navFirst(page).textContent()) ?? "", title: await page.title() };
      await expect(select(page)).toHaveValue(result.lang);
      finish(seen);
      return result;
    } finally {
      await context.close();
    }
  };
  const ENGLISH = { lang: "en", first: "Getting Started", title: "MLOps Factory console" };
  const JAPANESE = { lang: "ja", first: "はじめに", title: "MLOps Factory コンソール" };
  expect(await opens("ja-JP", ""), "ja-JP, no lang").toEqual(JAPANESE);
  expect(await opens("ja", ""), "ja, no lang").toEqual(JAPANESE);
  expect(await opens("en-US", ""), "en-US, no lang").toEqual(ENGLISH);
  expect(await opens("en-GB", ""), "en-GB, no lang").toEqual(ENGLISH);
  expect(await opens("fr-FR", ""), "a language the console does not speak").toEqual(ENGLISH);
  // an unknown value is ignored and gives the browser's default; it is not guessed ("fr" is not "en")
  expect(await opens("en-US", "?lang=fr"), "en-US, lang=fr").toEqual(ENGLISH);
  expect(await opens("ja-JP", "?lang=fr"), "ja-JP, lang=fr").toEqual(JAPANESE);
  expect(await opens("en-US", "?lang="), "an empty lang").toEqual(ENGLISH);
  expect(await opens("en-US", "?lang=JA"), "a differently spelled lang").toEqual(ENGLISH);
  expect(await opens("ja-JP", "?lang=ja&lang=en"), "a repeated lang is ignored, not guessed").toEqual(JAPANESE);
  expect(await opens("en-US", "?lang=ja&lang=en"), "a repeated lang is ignored, not guessed").toEqual(ENGLISH);
  // a lang that is named wins over the browser's language
  expect(await opens("ja-JP", "?lang=en"), "ja-JP, lang=en").toEqual(ENGLISH);
  expect(await opens("en-US", "?lang=ja"), "en-US, lang=ja").toEqual(JAPANESE);
  // and the default is only the screen's language: it does not write lang into the address of a screen that has none
  const { page, context } = await newPage(browser, "ja-JP");
  try {
    const seen = await watch(page);
    await page.goto("/#/cases");
    await settled(page, "ja-JP cases");
    expect(hashOf(page), "the default language is not written into the address").toBe("#/cases");
    await select(page).selectOption("en");
    await expect(page).toHaveURL(/#\/cases\?lang=en$/);
    finish(seen);
    await seen.save("m10-default");
  } finally {
    await context.close();
  }
});

test("(5) the browser's own storage holds nothing of the language while the select is used, and the reads of the screens are the only requests", async ({ browser }) => {
  const { page, context } = await newPage(browser, "ja-JP");
  try {
    const seen = await watch(page);
    await page.goto("/#/");
    await settled(page, "start");
    await select(page).selectOption("en");
    await select(page).selectOption("ja");
    await page.goto("/#/models?lang=en&project=anomaly_demo");
    await settled(page, "models");
    expect(storageProblems(await browserState(page), "after the select was used")).toEqual([]);
    expect(LANGS).toEqual(["en", "ja"]);
    finish(seen);
    await seen.save("m10-storage");
  } finally {
    await context.close();
  }
});
