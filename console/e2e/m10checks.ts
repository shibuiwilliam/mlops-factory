import type { Browser, BrowserContext, Page } from "@playwright/test";
import { expect } from "@playwright/test";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import ts from "typescript";
import { BASE_URL, OUT_DIR } from "./env";
import type { Watch } from "./helpers";

/**
 * The checks of the console's English/Japanese switch (Y28, ADR-0074 decision 2), written as functions that RETURN what is
 * wrong (an empty list: nothing is). `m10.spec.ts` and `m10-security.spec.ts` assert that the lists are empty on the real
 * console; `m10-self.spec.ts` runs the same functions on pages that are broken on purpose and asserts the lists are NOT
 * empty, so a check that has gone blind (a rule that matches nothing, a selector that finds nothing) fails there.
 *
 * THE RULES ARE THE CONSOLE'S OWN: `console/src/i18n/mixed.ts` (what counts as console text, what is skipped, what an
 * English sentence is) is read from that file, transpiled and installed in the page (`installMixed`), so the browser run
 * applies exactly the function the unit tests of the console apply, not a copy of it. Nothing here widens the skip
 * rules; the only ignore this file makes is the language select of the header, whose name and options are Japanese and
 * English by design (`LANGUAGE_LABEL`, `LANGUAGE_NAMES`).
 */

export type Lang = "en" | "ja";
export const LANGS: readonly Lang[] = ["en", "ja"];

/** What a screen that has not finished loading says (either language): a check must not read such a screen. */
export const LOADING = /Loading|Reading|Checking|読み込み中|確認しています/;

const MIXED = path.join(import.meta.dirname, "..", "src", "i18n", "mixed.ts");

/** The source of `mixed.ts` as a script that sets `window.__mixed = { consoleTexts, englishSentences, japaneseTexts }`. */
export function mixedScript(): string {
  const source = readFileSync(MIXED, "utf8");
  const out = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 } }).outputText;
  // (the file declares the functions the page needs and nothing else: a cheap guard against an import that would not run here)
  if (/\brequire\(/.test(out)) throw new Error("console/src/i18n/mixed.ts imports something: this check cannot install it in the page");
  return `window.__mixed = (function () { var exports = {}; ${out}\n return exports; })();`;
}

interface Mixed {
  consoleTexts(root: Element): string[];
  englishSentences(root: Element): string[];
  japaneseTexts(root: Element): string[];
}
declare global {
  interface Window {
    __mixed: Mixed;
  }
}

/** Install the console's rules in every document `page` opens (a CDP script: it is not subject to the page's CSP). */
export async function installMixed(page: Page): Promise<void> {
  await page.addInitScript({ content: mixedScript() });
}

/** What one screen holds as console text, read by the console's own rules. */
export interface Reading {
  /** every piece of console text (`consoleTexts`), the `<title>` first */
  texts: string[];
  english: string[];
  japanese: string[];
  htmlLang: string;
  title: string;
  /** what a person reads (`innerText`), for the scan of the Python check */
  visible: string;
  /** a <noscript> notice that is displayed (it must not be while JavaScript runs: it is left out of the reading) */
  noscriptShown: boolean;
}

/**
 * Read the screen. Everything of the page is looked at (header, Project bar, status bars, banner, navigation, main,
 * the live region of the explanations) EXCEPT the language select, which shows the two languages by design. An open
 * chip's note is part of the page, so it is read too.
 */
export async function readScreen(page: Page): Promise<Reading> {
  return page.evaluate(() => {
    const m = window.__mixed;
    const clone = document.body.cloneNode(true) as HTMLElement;
    // left out: the language select (both languages by design) and the <noscript> notice of index.html (both languages by
    // design, and not displayed while JavaScript runs: `noscriptShown` fails if its text is among the visible text)
    clone.querySelectorAll(".language-select, noscript").forEach((e) => {
      e.remove();
    });
    const title = document.createElement("div");
    title.setAttribute("title", document.title);
    const texts = [...m.consoleTexts(title), ...m.consoleTexts(clone)];
    const both = document.createElement("div");
    both.append(title, clone);
    return {
      texts,
      english: m.englishSentences(both),
      japanese: m.japaneseTexts(both),
      htmlLang: document.documentElement.lang,
      title: document.title,
      visible: document.body.innerText,
      noscriptShown: [...document.querySelectorAll("noscript")].some((n) => n.textContent.trim() !== "" && document.body.innerText.includes(n.textContent.trim())),
    };
  });
}

/** What is wrong in a reading for `lang`: `ja` must hold no English sentence, `en` no Japanese; `<html lang>` and the title follow. */
export function languageProblems(reading: Reading, lang: Lang, where: string): string[] {
  const out: string[] = [];
  if (lang === "ja") for (const s of reading.english) out.push(`${where}: English sentence in ja: ${JSON.stringify(s.slice(0, 160))}`);
  else for (const s of reading.japanese) out.push(`${where}: Japanese in en: ${JSON.stringify(s.slice(0, 160))}`);
  if (reading.htmlLang !== lang) out.push(`${where}: <html lang> is ${JSON.stringify(reading.htmlLang)}, not ${lang}`);
  if (reading.noscriptShown) out.push(`${where}: the <noscript> notice is displayed while JavaScript runs`);
  if (reading.texts.length < 5) out.push(`${where}: only ${String(reading.texts.length)} pieces of text were read (an empty page proves nothing)`);
  return out;
}

/** The Japanese a title would hold: nothing in en (the title of ja is Japanese by catalog). */
export function titleProblems(reading: Reading, lang: Lang, where: string): string[] {
  const jp = /[぀-ヿ㐀-鿿]/.test(reading.title);
  if (lang === "en" && jp) return [`${where}: the title of en holds Japanese: ${reading.title}`];
  if (lang === "ja" && !jp) return [`${where}: the title of ja holds no Japanese: ${reading.title}`];
  return [];
}

// -------------------------------------------------------------------------------------------------- chips

export interface ChipReading {
  id: string;
  problems: string[];
  /** the text of the opened note and of the live region, and the aria-label of the chip */
  note: string;
}

/**
 * Open every distinct chip of the screen with a click and read its note (and the polite live region that is filled when
 * it opens) by the same rules. `done` keeps the ids already opened in this language (a glossary entry's note does not
 * depend on the screen; the `legend` chip lists the terms of its own table, so it is opened on every screen). The chip
 * is closed again with Escape. Returns what was wrong and how many notes were read.
 */
export async function chipProblems(page: Page, lang: Lang, where: string, done: Set<string>): Promise<{ problems: string[]; opened: number }> {
  const problems: string[] = [];
  // a chip inside a closed <details> cannot be clicked: open them all first (their text is in the DOM either way)
  await page.evaluate(() => {
    document.querySelectorAll("details").forEach((d) => {
      d.open = true;
    });
  });
  const chips = page.locator("button[data-info-chip]");
  const total = await chips.count();
  let opened = 0;
  for (let i = 0; i < total; i += 1) {
    const chip = chips.nth(i);
    const id = (await chip.getAttribute("data-info-chip")) ?? "?";
    // the chip button's own aria-label, by the console's rules (its word, message `chip.explain` in either language, is console text, the term after it is a name)
    const reading = await chip.evaluate((el) => ({ english: window.__mixed.englishSentences(el), japanese: window.__mixed.japaneseTexts(el), label: el.getAttribute("aria-label") ?? "" }));
    if (reading.label.trim() === "") problems.push(`${where}: chip ${id} has no aria-label`);
    const bad = lang === "ja" ? reading.english : reading.japanese;
    for (const s of bad) problems.push(`${where}: chip ${id} aria-label (${lang}): ${JSON.stringify(s.slice(0, 160))}`);
    if (id !== "legend" && done.has(id)) continue;
    done.add(id);
    await chip.click({ timeout: 10_000 });
    const note = page.locator("[data-info-popover]");
    await expect(note, `${where}: chip ${id} opens a note`).toHaveCount(1);
    const found = await page.evaluate(() => {
      const m = window.__mixed;
      const read = (selector: string) => {
        const roots = [...document.querySelectorAll(selector)];
        return { english: roots.flatMap((r) => m.englishSentences(r)), japanese: roots.flatMap((r) => m.japaneseTexts(r)), text: roots.flatMap((r) => m.consoleTexts(r)).join("\n") };
      };
      return { note: read("[data-info-popover]"), live: read("[data-info-announcer]") };
    });
    if (found.note.text.trim() === "") problems.push(`${where}: chip ${id} opened an empty note`);
    if (found.live.text.trim() === "") problems.push(`${where}: chip ${id} filled no live region`);
    for (const [part, text] of [["note", found.note], ["live region", found.live]] as const) {
      for (const s of lang === "ja" ? text.english : text.japanese) {
        problems.push(`${where}: chip ${id} ${part} (${lang}): ${lang === "ja" ? "English sentence" : "Japanese"}: ${JSON.stringify(s.slice(0, 200))}`);
      }
    }
    opened += 1;
    await page.keyboard.press("Escape");
  }
  return { problems, opened };
}

// -------------------------------------------------------------------------------------------------- screens

/** Add `lang` to an address of the console (`#/models?project=anomaly_demo` -> `#/models?project=anomaly_demo&lang=ja`). */
export function withLang(href: string, lang: string): string {
  const [pathPart = "", query = ""] = href.split("?");
  const params = new URLSearchParams(query);
  params.set("lang", lang);
  return `${pathPart}?${params.toString()}`;
}

/** The screen has stopped loading, in either language: a heading, no "loading" words anywhere, and a stable text. */
export async function settled(page: Page, where: string): Promise<void> {
  await page.waitForLoadState("networkidle");
  await expect(page.locator("main").getByRole("heading", { level: 2 }).first(), where).toBeVisible();
  await expect.poll(async () => LOADING.test(await page.evaluate(() => document.body.innerText)), { message: `${where}: still loading`, timeout: 15_000 }).toBe(false);
  // two reads a moment apart agree (a view that fills in late is not read half-drawn)
  let last = "";
  await expect
    .poll(
      async () => {
        const now = await page.evaluate(() => document.body.innerText);
        const same = now === last;
        last = now;
        return same;
      },
      { message: `${where}: the text kept changing`, timeout: 15_000, intervals: [150] },
    )
    .toBe(true);
}

/**
 * The state the browser keeps for the page: local and session storage (every key and its value), cookies and the names
 * of the IndexedDB databases. The language must never be in any of them.
 */
export interface BrowserState {
  local: Record<string, string>;
  session: Record<string, string>;
  cookies: string;
  databases: string[];
}

export async function browserState(page: Page): Promise<BrowserState> {
  return page.evaluate(async () => {
    const dump = (s: Storage): Record<string, string> => Object.fromEntries(Array.from({ length: s.length }, (_, i) => s.key(i) ?? "").map((k) => [k, s.getItem(k) ?? ""]));
    const idb = (indexedDB as unknown as { databases?: () => Promise<{ name?: string }[]> }).databases;
    const databases = idb === undefined ? ["(IndexedDB.databases is not available)"] : (await idb.call(indexedDB)).map((d) => d.name ?? "");
    return { local: dump(localStorage), session: dump(sessionStorage), cookies: document.cookie, databases };
  });
}

/** The key the first-visit banner keeps (`src/gettingStarted/firstVisit.ts`): the one thing that may be stored. */
export const DISMISSED_KEY = "mlops-factory.getting-started.dismissed";

/** What of `state` is a storage of the language: any key or value naming `lang`, `locale`, `language`, `ja` or `en`, whatever else is stored. */
export function storageProblems(state: BrowserState, where: string): string[] {
  const out: string[] = [];
  const named = /lang|locale|language|i18n|^ja$|^en$|ja-JP|en-US/i;
  for (const [scope, entries] of [["localStorage", state.local], ["sessionStorage", state.session]] as const) {
    for (const [key, value] of Object.entries(entries)) {
      if (key === DISMISSED_KEY && value === "1") continue; // the banner's mark: the one allowed entry
      out.push(`${where}: ${scope} holds ${JSON.stringify(key)} = ${JSON.stringify(value.slice(0, 60))}`);
    }
    if (Object.keys(entries).some((k) => named.test(k))) out.push(`${where}: ${scope} has a key that names a language`);
  }
  if (state.cookies !== "") out.push(`${where}: document.cookie is not empty: ${state.cookies.slice(0, 80)}`);
  // IndexedDB: the console has no database at all
  for (const name of state.databases) out.push(`${where}: IndexedDB database ${JSON.stringify(name)}`);
  return out;
}

// -------------------------------------------------------------------------------------------------- the browser

/** What every test asserts about the browser itself at its end (the caller then saves the network record). */
export function finish(seen: Watch, allowed404 = false): void {
  expect(seen.external, "requests to another origin").toEqual([]);
  expect(seen.csp, "CSP violations").toEqual([]);
  expect(seen.pageErrors, "uncaught script errors").toEqual([]);
  expect(seen.dialogs, "alert, confirm or prompt dialogs").toEqual([]);
  if (allowed404) {
    // the one read that is meant to fail (an id that is not there): the browser logs a 404 as a console error
    expect(
      seen.consoleErrors.filter((e) => !/404/.test(e)),
      "console errors other than the 404 of the missing id",
    ).toEqual([]);
  } else expect(seen.consoleErrors, "console errors").toEqual([]);
}

/** A fresh browser context on the console (`locale` is the browser's language), with the console's rules installed. */
export async function newPage(browser: Browser, locale: string): Promise<{ page: Page; context: BrowserContext }> {
  const context = await browser.newContext({ baseURL: BASE_URL, serviceWorkers: "block", locale, timezoneId: "Asia/Tokyo" });
  const page = await context.newPage();
  await installMixed(page);
  return { page, context };
}

const dumps = new Map<string, number>();
/**
 * What a screen showed, written to `i18n/<spec>-<lang>-<n>.json` for the Python check: the console texts, what the rules
 * found, the visible text (for the scan for canaries and tokens). `spec` is `m10` or `m10s`.
 */
export function dumpReading(spec: string, lang: Lang, name: string, reading: Reading, chipsOpened: number): void {
  const dir = path.join(OUT_DIR, "i18n");
  mkdirSync(dir, { recursive: true });
  const key = `${spec}-${lang}`;
  const n = (dumps.get(key) ?? 0) + 1;
  dumps.set(key, n);
  writeFileSync(
    path.join(dir, `${key}-${String(n).padStart(3, "0")}.json`),
    JSON.stringify({
      spec,
      lang,
      route: name,
      texts: reading.texts,
      english: reading.english,
      japanese: reading.japanese,
      html_lang: reading.htmlLang,
      title: reading.title,
      text: reading.visible,
      chips_opened: chipsOpened,
    }),
  );
}

/** Whether data on the screen ran as script or became markup (the canaries of the fixture include hostile strings). */
export async function injectionProblems(page: Page, where: string): Promise<string[]> {
  const probe = await page.evaluate(() => ({
    xss: (window as unknown as Record<string, unknown>)["__xss"] !== undefined,
    elements: document.querySelectorAll('script:not([src]), img[src="x"], svg[onload], iframe, object, embed').length,
    handlers: [...document.querySelectorAll("*")].filter((e) => [...e.attributes].some((a) => /^on/i.test(a.name))).length,
  }));
  const out: string[] = [];
  if (probe.xss) out.push(`${where}: script from data ran`);
  if (probe.elements > 0) out.push(`${where}: ${String(probe.elements)} elements were made from data`);
  if (probe.handlers > 0) out.push(`${where}: ${String(probe.handlers)} elements carry an on* attribute`);
  return out;
}
