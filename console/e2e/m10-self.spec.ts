import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import {
  browserState,
  chipProblems,
  DISMISSED_KEY,
  injectionProblems,
  installMixed,
  languageProblems,
  LOADING,
  readScreen,
  settled,
  storageProblems,
  titleProblems,
  withLang,
  type Lang,
} from "./m10checks";

/**
 * The checks of `m10.spec.ts` and `m10-security.spec.ts` on pages that are broken ON PURPOSE (and on a good page each, as the
 * control). A check that cannot fail proves nothing: each is shown here to fail on the fault it is meant to find and to
 * pass on the page without it. The pages are written by the test into a blank page; nothing leaves the machine (every
 * request is aborted before it is sent).
 */

const FILLER = "<p>one</p><p>two</p><p>three</p><p>four</p><p>five</p>"; // (a reading of fewer than five pieces of text is "an empty page")

async function blank(page: Page, html: string, lang: string = "en", title = "t"): Promise<void> {
  await page.route("**/*", (route) => route.abort());
  await installMixed(page);
  await page.goto("about:blank");
  await page.setContent(`<title>${title}</title>${html}${FILLER}`);
  await page.evaluate((l) => {
    document.documentElement.lang = l;
  }, lang);
}

const problems = async (page: Page, lang: Lang): Promise<string[]> => languageProblems(await readScreen(page), lang, "page");

test("the rules are the console's own: the page holds the functions of mixed.ts, and they find what they are meant to find", async ({ page }) => {
  await blank(page, "<main>x</main>");
  const names = await page.evaluate(() => Object.keys(window.__mixed).sort());
  expect(names).toEqual(["consoleTexts", "englishSentences", "japaneseTexts"]);
  // the rule of mixed.ts, on three words: a sentence (three words in a row) is one, a term (one or two words) is not
  expect(await page.evaluate(() => window.__mixed.englishSentences(Object.assign(document.createElement("div"), { textContent: "Loading the overview" })))).toEqual(["Loading the overview"]);
  expect(await page.evaluate(() => window.__mixed.englishSentences(Object.assign(document.createElement("div"), { textContent: "Candidate list" })))).toEqual([]);
});

test("the ja check fails on an English sentence in text, in an aria-label, a title and an alt, and passes on identifiers, code, cells and a single English term", async ({ page }) => {
  await blank(page, `<main><h2>候補</h2><p>候補を candidate と呼びます。</p><code>this is a code sentence</code><table><tr><td>some cell value here</td></tr></table><span data-i18n-skip="true">waiting for the worker</span><span data-raw="a raw value here">x</span></main>`, "ja");
  expect(await problems(page, "ja")).toEqual([]);

  await blank(page, `<main><p>これは Loading the overview です。</p></main>`, "ja");
  expect((await problems(page, "ja")).some((p) => p.includes("English sentence in ja") && p.includes("Loading the overview"))).toBe(true);
  await blank(page, `<main><button aria-label="Open the main menu">メニュー</button></main>`, "ja");
  expect((await problems(page, "ja")).some((p) => p.includes("Open the main menu"))).toBe(true);
  await blank(page, `<main><img alt="A chart of three bars" src="data:image/gif;base64,R0lGODlhAQABAAAAACw="><span title="Press to start now">開始</span></main>`, "ja");
  const attrs = await problems(page, "ja");
  expect(attrs.some((p) => p.includes("A chart of three bars"))).toBe(true);
  expect(attrs.some((p) => p.includes("Press to start now"))).toBe(true);
  // an English sentence in the page's own title is read too
  await blank(page, `<main>x</main>`, "ja", "Management console for the factory");
  expect((await problems(page, "ja")).some((p) => p.includes("Management console for the factory"))).toBe(true);
});

test("the en check fails on Japanese in text, in an attribute and in the title, and leaves the language select (both languages by design) alone", async ({ page }) => {
  await blank(page, `<main><h2>Overview</h2><p>All fine here.</p></main><span class="language-select"><span>Language / 言語</span><select aria-label="言語"><option>English</option><option>日本語</option></select></span>`, "en");
  expect(await problems(page, "en")).toEqual([]);

  await blank(page, `<main><p>The 概要 of the case.</p></main>`, "en");
  expect((await problems(page, "en")).some((p) => p.includes("Japanese in en") && p.includes("概要"))).toBe(true);
  await blank(page, `<main><button aria-label="閉じる">x</button></main>`, "en");
  expect((await problems(page, "en")).some((p) => p.includes("閉じる"))).toBe(true);
  await blank(page, `<main>fine</main>`, "en", "コンソール");
  const title = titleProblems(await readScreen(page), "en", "page");
  expect(title.some((p) => p.includes("the title of en holds Japanese"))).toBe(true);
  // the title of ja must hold Japanese
  await blank(page, `<main>fine</main>`, "ja", "console");
  expect(titleProblems(await readScreen(page), "ja", "page").some((p) => p.includes("holds no Japanese"))).toBe(true);
  // a language select that is NOT inside `.language-select` is not left out
  await blank(page, `<main><select aria-label="言語"><option>日本語</option></select></main>`, "en");
  expect((await problems(page, "en")).some((p) => p.includes("日本語") || p.includes("言語"))).toBe(true);
});

test("the language checks fail on a wrong <html lang> and on an empty page, and pass on the right one", async ({ page }) => {
  await blank(page, `<main>fine</main>`, "ja");
  expect((await problems(page, "en")).some((p) => p.includes("<html lang> is \"ja\", not en"))).toBe(true);
  expect((await problems(page, "ja")).filter((p) => p.includes("<html lang>"))).toEqual([]);
  await blank(page, `<main>fine</main>`, "fr");
  expect((await problems(page, "ja")).some((p) => p.includes("<html lang> is \"fr\""))).toBe(true);
  await page.setContent(`<title>t</title><main>x</main>`);
  expect((await problems(page, "en")).some((p) => p.includes("an empty page proves nothing"))).toBe(true);
});

test("the noscript notice is left out of the reading, and a noscript text that is among the visible text is reported", async ({ page }) => {
  await blank(page, `<main>fine</main><noscript>This console needs JavaScript. / このコンソールにはJavaScriptが必要です。</noscript>`, "en");
  const reading = await readScreen(page);
  expect(reading.japanese).toEqual([]);
  expect(reading.noscriptShown).toBe(false);
  expect(await problems(page, "en")).toEqual([]);
  // (the same words as visible text and in a noscript element: it was shown)
  await blank(page, `<main>fine</main><p>This console needs JavaScript.</p><noscript>This console needs JavaScript.</noscript>`, "en");
  expect((await readScreen(page)).noscriptShown).toBe(true);
});

const CHIP = (note: string, live: string, label = "Explain: Kill switch state"): string =>
  `<main><button type="button" class="info-chip-button" data-info-chip="x.term" aria-label="${label}" id="chip"></button><div role="status" data-info-announcer="true" id="live"></div><span id="slot"></span>` +
  `<script>document.getElementById("chip").addEventListener("click",function(){document.getElementById("slot").innerHTML='<span data-info-popover="true">${note}</span>';document.getElementById("live").textContent=${JSON.stringify(live)};});document.addEventListener("keydown",function(e){if(e.key==="Escape")document.getElementById("slot").innerHTML="";});</script></main>`;

test("the chip check fails on an English sentence in an opened note, in the live region and in the label (ja), on Japanese in en, on an empty note, and passes on clean ones", async ({ page }) => {
  // (the page's inline script runs here: this page is the test's own, written into about:blank)
  await blank(page, CHIP("<span data-i18n-skip=\"true\">Kill switch</span> 意味：止める操作。", "止める。", "説明：Kill switch state"), "ja");
  const clean = await chipProblems(page, "ja", "control", new Set());
  expect(clean.problems).toEqual([]);
  expect(clean.opened).toBe(1);

  await blank(page, CHIP("意味：When the switch is set now。", "止める。"), "ja");
  expect((await chipProblems(page, "ja", "note", new Set())).problems.some((p) => p.includes("note (ja)") && p.includes("When the switch is set now"))).toBe(true);
  await blank(page, CHIP("意味：止める。", "Stop the whole factory now。"), "ja");
  expect((await chipProblems(page, "ja", "live", new Set())).problems.some((p) => p.includes("live region (ja)") && p.includes("Stop the whole factory now"))).toBe(true);
  await blank(page, CHIP("Meaning: stops the work.", "stops the work"), "en");
  expect((await chipProblems(page, "en", "control en", new Set())).problems).toEqual([]);
  await blank(page, CHIP("Meaning: 止める操作。", "stops"), "en");
  expect((await chipProblems(page, "en", "note en", new Set())).problems.some((p) => p.includes("note (en)") && p.includes("Japanese"))).toBe(true);
  await blank(page, CHIP("", ""), "ja");
  expect((await chipProblems(page, "ja", "empty", new Set())).problems.some((p) => p.includes("opened an empty note"))).toBe(true);
  // a chip whose label is English text in ja (not the console word + a term): found; and one that is the word + a long English term is not
  await blank(page, CHIP("意味：止める。", "止める。", "Open the long explanation"), "ja");
  expect((await chipProblems(page, "ja", "label", new Set())).problems.some((p) => p.includes("aria-label (ja)") && p.includes("Open the long explanation"))).toBe(true);
  await blank(page, CHIP("意味：止める。", "止める。", "説明：Kill switch state of the whole factory"), "ja");
  expect((await chipProblems(page, "ja", "term", new Set())).problems).toEqual([]);
  // each chip id is opened once per language, the legend every time
  await blank(page, CHIP("意味：止める。", "止める。"), "ja");
  const done = new Set<string>(["x.term"]);
  expect((await chipProblems(page, "ja", "again", done)).opened).toBe(0);
});

test("the storage check fails on a language in local storage, session storage, a cookie or an IndexedDB, and passes on the banner's mark alone", async ({ page, context }) => {
  await context.route("**/*", (route) => (route.request().url().startsWith("http://y28.invalid") ? route.fulfill({ status: 200, contentType: "text/html", body: "<title>t</title><main>x</main>" }) : route.abort()));
  await page.goto("http://y28.invalid/");
  expect(storageProblems(await browserState(page), "empty")).toEqual([]);
  await page.evaluate((key) => { localStorage.setItem(key, "1"); }, DISMISSED_KEY);
  expect(storageProblems(await browserState(page), "the mark")).toEqual([]);
  await page.evaluate((key) => { localStorage.setItem(key, "ja"); }, DISMISSED_KEY);
  expect(storageProblems(await browserState(page), "the mark with another value").length).toBeGreaterThan(0);
  await page.evaluate((key) => { localStorage.setItem(key, "1"); }, DISMISSED_KEY);
  await page.evaluate(() => { localStorage.setItem("lang", "ja"); });
  const local = storageProblems(await browserState(page), "local");
  expect(local.some((p) => p.includes("localStorage holds \"lang\""))).toBe(true);
  expect(local.some((p) => p.includes("names a language"))).toBe(true);
  await page.evaluate(() => { localStorage.removeItem("lang"); });
  await page.evaluate(() => { sessionStorage.setItem("anything", "x"); });
  expect(storageProblems(await browserState(page), "session").some((p) => p.includes("sessionStorage holds"))).toBe(true);
  await page.evaluate(() => { sessionStorage.clear(); });
  await page.evaluate(() => {
    document.cookie = "ui=ja; path=/";
  });
  expect(storageProblems(await browserState(page), "cookie").some((p) => p.includes("document.cookie"))).toBe(true);
  await page.evaluate(() => {
    document.cookie = "ui=; expires=Thu, 01 Jan 1970 00:00:00 GMT; path=/";
  });
  await page.evaluate(() => new Promise<void>((done) => {
    const open = indexedDB.open("lang-db");
    open.onsuccess = () => {
      open.result.close();
      done();
    };
  }));
  expect(storageProblems(await browserState(page), "idb").some((p) => p.includes("IndexedDB database \"lang-db\""))).toBe(true);
});

test("the injection check fails on script that ran, an element made from data and an on* attribute, and passes on a quiet page", async ({ page }) => {
  await blank(page, `<main>text only: &lt;img src=x onerror=1&gt;</main>`);
  expect(await injectionProblems(page, "quiet")).toEqual([]);
  await blank(page, `<main>x</main>`);
  await page.evaluate(() => {
    (window as unknown as Record<string, unknown>)["__xss"] = 1;
  });
  expect(await injectionProblems(page, "ran")).toEqual(["ran: script from data ran"]);
  await blank(page, `<main><img src="x" alt=""></main>`);
  expect((await injectionProblems(page, "img")).some((p) => p.includes("elements were made from data"))).toBe(true);
  await blank(page, `<main><b onmouseover="1">x</b></main>`);
  expect((await injectionProblems(page, "on")).some((p) => p.includes("on* attribute"))).toBe(true);
});

test("the loading words of both languages are recognised, and the address helper keeps the other parameters and replaces lang", () => {
  for (const text of ["Loading the overview…", "Reading the kill switch…", "Checking who operations run as…", "概要を読み込み中…", "操作の主体を確認しています…"]) expect(LOADING.test(text), text).toBe(true);
  expect(LOADING.test("概要 Overview")).toBe(false);
  expect(withLang("#/models?project=anomaly_demo", "ja")).toBe("#/models?project=anomaly_demo&lang=ja");
  expect(withLang("#/models?lang=en&project=anomaly_demo", "ja")).toBe("#/models?lang=ja&project=anomaly_demo");
  expect(withLang("#/", "en")).toBe("#/?lang=en");
});

test("settled() fails on a page that never stops loading", async ({ page }) => {
  await blank(page, `<main><h2>x</h2><p>Loading the overview…</p></main>`);
  await expect(settled(page, "stuck").then(() => "passed", (e: unknown) => String(e instanceof Error ? e.message : e).slice(0, 60))).resolves.toContain("stuck");
});
