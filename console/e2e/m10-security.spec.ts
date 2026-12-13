import { expect, test } from "@playwright/test";
import type { Page, Request } from "@playwright/test";
import { NAV } from "../src/nav";
import { BASE_URL } from "./env";
import { watch } from "./helpers";
import {
  browserState,
  DISMISSED_KEY,
  dumpReading,
  finish,
  injectionProblems,
  languageProblems,
  LANGS,
  newPage,
  readScreen,
  settled,
  storageProblems,
  withLang,
} from "./m10checks";

/**
 * Y28-S2: the security of the console's English/Japanese switch (ADR-0074 decision 2), in a REAL chromium against a real
 * console process over the fixture project (which holds canary strings and hostile strings as data):
 *
 * (1) the language is never written to localStorage, sessionStorage, IndexedDB, a cookie or the Cache Storage (the
 *     Getting Started banner's mark `"1"` is the one allowed entry), and a browser that blocks storage still switches;
 * (2) a `lang` that is hostile, long, markup or repeated neither breaks the page nor reaches `<html lang>`, the title or
 *     the DOM as markup, and is not sent to anyone;
 * (3) no request to the backend (address, body, header the console sets) and no answer of it carries a language;
 * (4) on every screen, in both languages, no data ran as script or became an element, and the visible text and the wire
 *     are written for the Python scan for the canaries, the secret and the actor tokens (`tests/security/test_y28_*.py`).
 *
 * Titles start with `(<point>)`. Not shown: Firefox, WebKit, another OS.
 */
test.use({ timezoneId: "Asia/Tokyo" });

const TITLES = new Set(["MLOps Factory console", "MLOps Factory コンソール"]);
const LANG_WORDS = /\blang(uage)?\b|locale|i18n/i;

const select = (page: Page) => page.getByLabel("Language / 言語", { exact: true });

/** Every request to the console's API is recorded: address, body and the headers the page itself set. */
function recordApi(page: Page): { requests: { url: string; body: string; headers: Record<string, string> }[] } {
  const record: { requests: { url: string; body: string; headers: Record<string, string> }[] } = { requests: [] };
  page.on("request", (request: Request) => {
    if (!request.url().startsWith(`${BASE_URL}/api/`)) return;
    const entry = { url: request.url(), body: request.postData() ?? "", headers: {} as Record<string, string> };
    record.requests.push(entry);
    void request.allHeaders().then((h) => void Object.assign(entry.headers, h));
  });
  return record;
}

test("(1) the language is never written to localStorage, sessionStorage, IndexedDB, a cookie or the Cache Storage, and a browser that blocks storage still switches and keeps it in the address", async ({ browser }) => {
  const { page, context } = await newPage(browser, "ja-JP");
  try {
    const seen = await watch(page);
    await test.step("the select is used, screens are walked, the back button is used: nothing is stored", async () => {
      await page.goto("/#/");
      await settled(page, "start");
      expect(storageProblems(await browserState(page), "before anything was chosen")).toEqual([]);
      await select(page).selectOption("en");
      await select(page).selectOption("ja");
      for (const item of NAV) {
        await page.goto(`/${withLang(`#${item.path}`, "en")}`);
        await settled(page, item.path);
      }
      await page.goto("/#/models?lang=ja&project=anomaly_demo");
      await settled(page, "models");
      await select(page).selectOption("en");
      await page.goBack();
      await page.goForward();
      // the first-visit banner is still open here (it is closed in the next step): so there is nothing in the browser at all
      expect(await browserState(page)).toEqual({ local: {}, session: {}, cookies: "", databases: [] });
      const cache = await page.evaluate(async () => (await caches.keys()).length);
      expect(cache, "Cache Storage entries").toBe(0);
      expect(await page.evaluate(async () => (await navigator.serviceWorker.getRegistrations()).length), "service workers").toBe(0);
      const cookies = await context.cookies();
      expect(cookies.filter((c) => !c.name.startsWith("fct_csrf_")), "cookies other than the CSRF value").toEqual([]);
      expect(cookies.filter((c) => /lang|locale/i.test(c.name + c.value))).toEqual([]);
    });

    await test.step("the banner's mark is the one thing stored, whichever language it was closed in, and it is a constant", async () => {
      await page.goto("/#/ledger?lang=ja");
      await settled(page, "ledger");
      const banner = page.getByTestId("first-visit");
      await expect(banner).toBeVisible();
      await banner.locator("button:not([data-info-chip])").click();
      await expect(banner).toHaveCount(0);
      await select(page).selectOption("en");
      const state = await browserState(page);
      expect(state.local).toEqual({ [DISMISSED_KEY]: "1" });
      expect(state.session).toEqual({});
      expect(state.databases).toEqual([]);
      expect(storageProblems(state, "after the banner was closed")).toEqual([]);
    });
    finish(seen);
    await seen.save("m10s-storage");
  } finally {
    await context.close();
  }

  // a browser that blocks storage (a setting, a private mode): the language is the address, so it still switches and survives a reload
  const blocked = await browser.newContext({ baseURL: BASE_URL, serviceWorkers: "block", locale: "en-US" });
  try {
    await blocked.addInitScript(() => {
      const refuse = (): never => {
        throw new DOMException("storage is blocked", "SecurityError");
      };
      Object.defineProperty(window, "localStorage", { get: refuse });
      Object.defineProperty(window, "sessionStorage", { get: refuse });
    });
    const p = await blocked.newPage();
    const seen = await watch(p);
    await p.goto("/#/models");
    await settled(p, "blocked");
    await select(p).selectOption("ja");
    await expect(p).toHaveURL(/#\/models\?lang=ja$/);
    await expect.poll(() => p.evaluate(() => document.documentElement.lang)).toBe("ja");
    await p.reload();
    await settled(p, "blocked reload");
    await expect.poll(() => p.evaluate(() => document.documentElement.lang)).toBe("ja");
    await expect(select(p)).toHaveValue("ja");
    finish(seen);
  } finally {
    await blocked.close();
  }
});

/** What a hostile `lang` looks like on the wire of the address: raw text (the browser encodes it), with a marker to find. */
const HOSTILE_VALUES: { name: string; query: string }[] = [
  { name: "markup", query: "lang=%3Cb%20id%3Dy28mark%3EY28MARK%3C%2Fb%3E" },
  { name: "image with a handler", query: "lang=%3Cimg%20src%3Dx%20onerror%3D%22window.__xss%3D1%22%3E" },
  { name: "script", query: "lang=%3Cscript%3Ewindow.__xss%3D1%3C%2Fscript%3E" },
  { name: "svg onload", query: "lang=%3Csvg%20onload%3Dwindow.__xss%3D1%3E" },
  { name: "attribute break", query: "lang=%22%20onmouseover%3D%22window.__xss%3D1%22%20x%3D%22" },
  { name: "javascript url", query: "lang=javascript%3Awindow.__xss%3D1" },
  { name: "very long", query: `lang=${"a".repeat(20_000)}` },
  { name: "very long after ja", query: `lang=ja${"a".repeat(20_000)}` },
  { name: "long run of repeats", query: Array.from({ length: 300 }, () => "lang=ja").join("&") },
  { name: "repeats that disagree", query: "lang=ja&lang=en&lang=ja" },
  { name: "ja then a hostile one", query: "lang=ja&lang=%3Cscript%3Ewindow.__xss%3D1%3C%2Fscript%3E" },
  { name: "NUL and control characters", query: "lang=ja%00%0d%0a" },
  { name: "right-to-left override", query: "lang=%E2%80%AEaj" },
  { name: "full-width letters", query: "lang=%EF%BD%8A%EF%BD%81" },
  { name: "padded", query: "lang=%20ja%20" },
  { name: "capitals", query: "lang=JA" },
  { name: "a list", query: "lang=ja,en" },
  { name: "an array key", query: "lang%5B%5D=ja" },
  { name: "prototype names", query: "lang=__proto__&__proto__=ja&constructor=ja" },
  { name: "percent sign alone", query: "lang=%" },
  { name: "a language tag", query: "lang=ja-JP" },
  { name: "empty", query: "lang=" },
  { name: "no value", query: "lang" },
];

test("(2) a lang that is hostile, long, markup or repeated neither breaks the page nor reaches <html lang>, the title or the DOM as markup, and is sent to nobody", async ({ browser }) => {
  test.setTimeout(240_000);
  const { page, context } = await newPage(browser, "en-US");
  try {
    const seen = await watch(page);
    const api = recordApi(page);
    const problems: string[] = [];
    for (const { name, query } of HOSTILE_VALUES) {
      const where = `lang (${name})`;
      await page.goto(`/#/models?${query}`);
      await settled(page, where);
      const reading = await readScreen(page);
      // not a value the console speaks: the default (en-US) is used, and the page says nothing else
      if (!["en", "ja"].includes(reading.htmlLang)) problems.push(`${where}: <html lang> is ${JSON.stringify(reading.htmlLang.slice(0, 40))}`);
      if (reading.htmlLang !== "en") problems.push(`${where}: <html lang> is ${JSON.stringify(reading.htmlLang)}, not the default en (a value that is not exactly one of the two is ignored)`);
      if (!TITLES.has(reading.title)) problems.push(`${where}: the title is ${JSON.stringify(reading.title.slice(0, 60))}`);
      if (reading.title !== "MLOps Factory console") problems.push(`${where}: the title is not the default's`);
      problems.push(...languageProblems(reading, "en", where), ...(await injectionProblems(page, where)));
      const dom = await page.evaluate(() => ({
        mark: document.getElementById("y28mark") !== null,
        lang: document.documentElement.getAttribute("lang"),
        title: document.title,
        // the value must not have become part of the document's markup
        raw: document.documentElement.outerHTML.includes("<b id=\"y28mark\">") || document.documentElement.outerHTML.includes("onerror=\"window.__xss"),
        selectValue: document.querySelector<HTMLSelectElement>(".language-select select")?.value ?? null,
      }));
      if (dom.mark || dom.raw) problems.push(`${where}: the value became markup of the page`);
      if (dom.selectValue !== "en") problems.push(`${where}: the select shows ${String(dom.selectValue)}, not en`);
      // choosing a language from such an address replaces whatever was there with the one value
      await select(page).selectOption("ja");
      const after = new URL(page.url()).hash;
      const langs = new URLSearchParams(after.split("?")[1] ?? "").getAll("lang");
      if (langs.length !== 1 || langs[0] !== "ja") problems.push(`${where}: after choosing ja the address has lang ${JSON.stringify(langs)}`);
      const set = await expect.poll(() => page.evaluate(() => document.documentElement.lang), { timeout: 5_000 }).toBe("ja").then(() => true, () => false);
      if (!set) problems.push(`${where}: choosing ja did not set <html lang>`);
    }
    expect(problems, "what is wrong with an address whose lang is not one of the two (case: text)").toEqual([]);

    // a `lang` that is exactly ONE of the two still works beside the hostile ones above (the control: the page is not just deaf)
    await page.goto("/#/models?lang=ja");
    await settled(page, "control");
    await expect.poll(() => page.evaluate(() => document.documentElement.lang)).toBe("ja");

    // the values never left the page: no API request holds any part of them
    await Promise.all([page.waitForLoadState("networkidle")]);
    const sent = api.requests.filter((r) => /y28mark|__xss|javascript|onerror|%3C|<|aaaaaaaaaa|__proto__/i.test(decodeURIComponent(r.url) + r.body));
    expect(sent.map((r) => r.url.slice(0, 120)), "API requests that carry a part of a hostile lang").toEqual([]);
    expect(api.requests.length, "API requests were made (the reads are cached: one page load makes them, a hash change does not)").toBeGreaterThanOrEqual(5);
    finish(seen);
    await seen.save("m10s-hostile");
  } finally {
    await context.close();
  }
});

test("(3) no request to the backend and no answer of it carries a language (address, body, the headers the page sets, set-cookie, content-language)", async ({ browser }) => {
  const { page, context } = await newPage(browser, "ja-JP");
  try {
    const seen = await watch(page);
    const api = recordApi(page);
    for (const lang of LANGS) {
      for (const item of NAV) {
        await page.goto(`/${withLang(`#${item.path}`, lang)}`);
        await settled(page, `${lang} ${item.path}`);
      }
    }
    await page.goto("/#/models?lang=ja&project=anomaly_demo&model=iforest");
    await settled(page, "models with project");
    await select(page).selectOption("en");
    await settled(page, "models en");
    await page.waitForLoadState("networkidle");
    await seen.settled();

    expect(api.requests.length, "API requests were made").toBeGreaterThan(30);
    const carried: string[] = [];
    for (const r of api.requests) {
      const url = new URL(r.url);
      if (LANG_WORDS.test(url.search) || LANG_WORDS.test(url.pathname)) carried.push(`address ${r.url.slice(0, 140)}`);
      if (LANG_WORDS.test(r.body)) carried.push(`body of ${r.url.slice(0, 100)}`);
      for (const [name, value] of Object.entries(r.headers)) {
        // `accept-language` is the BROWSER's own header (its configured language), not something the console adds
        if (name === "accept-language") continue;
        if (LANG_WORDS.test(name) || LANG_WORDS.test(value)) carried.push(`header ${name} of ${r.url.slice(0, 100)}`);
      }
    }
    expect(carried, "what of the requests to the backend names a language").toEqual([]);

    const answers = seen.responses.filter((r) => r.url.startsWith("/api/"));
    expect(answers.length, "API answers were read").toBeGreaterThan(30);
    const named: string[] = [];
    for (const r of answers) {
      if (r.headers["content-language"] !== undefined) named.push(`content-language header of ${r.url}`);
      if (/lang|locale/i.test(r.headers["set-cookie"] ?? "")) named.push(`set-cookie of ${r.url}`);
      // the keys of a JSON answer (the values are the ledger's words: a glossary term may say "language")
      const keys = r.body === null ? "" : (r.body.match(/"([A-Za-z_]+)"\s*:/g) ?? []).join(" ");
      if (/"(lang|locale|language|accept_language)"\s*:/i.test(keys)) named.push(`a language key in the answer of ${r.url}`);
    }
    expect(named, "what of the backend's answers names a language").toEqual([]);
    // the address of the page (the hash) never reaches the server: a hash is not sent, so no request had `#`
    expect(api.requests.filter((r) => r.url.includes("#"))).toEqual([]);
    finish(seen);
    await seen.save("m10s-wire");
  } finally {
    await context.close();
  }
});

test("(4) on every screen, in both languages, no data ran as script or became an element, and what the screens and the wire held is written for the scan for canaries, the secret and the tokens", async ({ browser }) => {
  test.setTimeout(240_000);
  const { page, context } = await newPage(browser, "en-US");
  try {
    const seen = await watch(page);
    const problems: string[] = [];
    let screens = 0;
    for (const lang of LANGS) {
      for (const route of [...NAV.map((item) => item.path), "/models?project=anomaly_demo", "/cases?project=anomaly_demo&model=iforest", "/no-such-view"]) {
        const where = `${lang} ${route}`;
        await page.goto(`/${withLang(`#${route}`, lang)}`);
        await settled(page, where);
        const reading = await readScreen(page);
        problems.push(...(await injectionProblems(page, where)));
        if (reading.htmlLang !== lang) problems.push(`${where}: <html lang> is ${reading.htmlLang}`);
        dumpReading("m10s", lang, route, reading, 0);
        screens += 1;
      }
    }
    expect(problems, "what is wrong on the screens").toEqual([]);
    expect(screens).toBe(2 * (NAV.length + 3));
    finish(seen);
    await seen.save("m10s-screens");
  } finally {
    await context.close();
  }
});
