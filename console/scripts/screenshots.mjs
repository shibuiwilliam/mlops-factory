// Screenshots of the management console for the user guide (K12). Run by
// `scripts/dev/capture_console_screenshots.py`, which starts the console over the e2e fixture project (synthetic data)
// and gives this script the address, the shot list and the strings that must never be on a captured page.
//
//   node scripts/screenshots.mjs --base-url <url> --out <dir> --manifest <json> --forbidden <json> --results <json>
//
// Rules (each is a test of the Python side as well):
//   - the browser is the chromium of Playwright's own cache; none is downloaded and nothing leaves the loopback
//     address. A missing chromium ends with exit 17 (`browser_missing`), as `factory console-e2e` does;
//   - BEFORE every screenshot the visible text, the HTML and the typed values of the page are searched for every
//     forbidden string (canaries, actor tokens, home paths, the project path, and their encoded forms). A hit writes
//     no image, names the string (never prints it) and ends with exit 20;
//   - the only files written are `<out>/<name>.png` and the results file given by --results.
/* global document, window -- the functions given to page.evaluate run in the browser, not in Node */
import { chromium } from "@playwright/test";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { parseArgs } from "node:util";
import { pathToFileURL } from "node:url";

export const EXIT = { ok: 0, usage: 2, browserMissing: 17, leak: 20, page: 21, other: 22 };
const WIDTH = 1280;
const HEIGHT = 800;
const LOADING = /Loading|Reading|Checking|読み込み中|確認しています/;

/** The names of the forbidden strings that `text` contains (a name, never the string itself). */
export function findLeaks(text, forbidden) {
  const hits = [];
  for (const [name, needle] of Object.entries(forbidden)) {
    if (needle !== "" && text.includes(needle)) hits.push(name);
  }
  return hits;
}

class ShotError extends Error {
  constructor(code, message) {
    super(message);
    this.code = code;
  }
}

function readJson(file) {
  return JSON.parse(readFileSync(file, "utf8"));
}

/** Everything of the page a reader (or a screen reader) could get: text, HTML, titles and the values typed in. */
async function pageText(page) {
  return page.evaluate(() => {
    const values = [...document.querySelectorAll("input, textarea, select")].map((el) => el.value ?? "");
    return [document.title, document.body.innerText, document.documentElement.outerHTML, ...values].join("\n");
  });
}

async function assertClean(page, shot, forbidden) {
  const hits = findLeaks(await pageText(page), forbidden);
  if (hits.length > 0) {
    throw new ShotError(EXIT.leak, `${shot.name}: the page holds forbidden strings (${hits.join(", ")}); no image written`);
  }
}

async function settle(page, shot) {
  const main = page.locator("main");
  await main.getByRole("heading", { level: 2 }).first().waitFor({ state: "visible", timeout: 20_000 });
  await page.waitForFunction((src) => !new RegExp(src).test(document.querySelector("main")?.innerText ?? ""), LOADING.source, {
    timeout: 20_000,
  });
  const alerts = await main.locator('[role="alert"], .notice-error').count();
  if (alerts > 0) throw new ShotError(EXIT.page, `${shot.name}: the page shows an error notice, not the screen`);
  await page.evaluate(() => document.fonts.ready);
  await page.evaluate(() => {
    window.scrollTo(0, 0); // a screen may have moved the page to its heading: every shot starts from the top
  });
}

/** The state of a shot after the page is open: each action is a name in the manifest. */
const ACTIONS = {
  none: async () => undefined,
  /** An explanation chip opened with the keyboard (Enter) and left open. */
  chip: async (page, shot) => {
    const chip = page.locator(`${shot.panel ? `[data-panel="${shot.panel}"] ` : "main "}button[data-info-chip]`).first();
    await chip.waitFor({ state: "visible" });
    await chip.focus();
    await page.keyboard.press("Enter");
    await page.locator("[data-info-popover]").first().waitFor({ state: "visible" });
  },
  /** A reason typed in the stop panel and the confirmation step opened; the confirm button is NOT pressed. */
  confirm: async (page, shot) => {
    const panel = page.locator(`[data-panel="${shot.panel}"]`);
    await panel.locator('input[type="text"]').first().fill(shot.reason);
    await panel.locator("button:not([data-info-chip])").last().click();
    await panel.locator('[data-phase="confirm"], .confirm').first().waitFor({ state: "visible" });
    await page.waitForFunction(
      (id) => {
        const danger = document.querySelector(`[data-panel="${id}"] button.danger`);
        return danger !== null && !danger.disabled;
      },
      shot.panel,
      { timeout: 10_000 },
    );
    await panel.scrollIntoViewIfNeeded();
  },
  /** The first link of a kind on the list opened (a detail screen). */
  follow: async (page, shot) => {
    const href = await page.locator(`main a[data-resource-kind='${shot.link}']`).first().getAttribute("href");
    if (href === null) throw new ShotError(EXIT.page, `${shot.name}: the list has no ${shot.link} link`);
    await page.goto(new URL(`/${href}`, page.url()).href);
    await settle(page, shot);
  },
  /** The language select focused (a native list does not render in a headless screenshot, so it is shown closed). */
  language: async (page) => {
    const select = page.locator(".language-select select");
    await select.waitFor({ state: "visible" });
    await select.focus();
  },
  /** The first chart of the screen switched to its table. */
  table: async (page) => {
    const figure = page.locator('figure.chart[data-view="chart"]').first();
    await figure.waitFor({ state: "visible" });
    await figure.locator("button.chart-toggle").click();
    await page.locator('figure.chart[data-view="table"]').first().waitFor({ state: "visible" });
    await page.locator('figure.chart[data-view="table"]').first().evaluate((el) => {
      el.scrollIntoView({ block: "center" });
    });
  },
};

async function capture(page, shot, baseUrl, out, forbidden) {
  await page.goto(`${baseUrl}/${shot.route}`);
  await settle(page, shot);
  if (shot.require !== undefined && shot.require !== null) {
    const found = await page.locator(shot.require).count();
    if (found === 0) return { name: shot.name, status: "skipped", reason: `the fixture has nothing for ${shot.require}` };
  }
  const action = ACTIONS[shot.action];
  if (action === undefined) throw new ShotError(EXIT.usage, `${shot.name}: unknown action ${shot.action}`);
  await action(page, shot);
  await assertClean(page, shot, forbidden);
  const clip = { x: 0, y: 0, width: WIDTH, height: shot.height ?? HEIGHT };
  const png = await page.screenshot({ clip, type: "png", animations: "disabled" });
  writeFileSync(path.join(out, shot.name), png);
  return { name: shot.name, status: "written", bytes: png.length };
}

async function main() {
  const { values } = parseArgs({
    options: {
      "base-url": { type: "string" },
      out: { type: "string" },
      manifest: { type: "string" },
      forbidden: { type: "string" },
      results: { type: "string" },
    },
  });
  for (const key of ["base-url", "out", "manifest", "forbidden", "results"]) {
    if (values[key] === undefined) throw new ShotError(EXIT.usage, `missing --${key}`);
  }
  const baseUrl = values["base-url"];
  if (!/^http:\/\/127\.0\.0\.1:\d+$/.test(baseUrl)) throw new ShotError(EXIT.usage, "the console must be a loopback address");
  const out = values.out;
  mkdirSync(out, { recursive: true });
  const manifest = readJson(values.manifest);
  const forbidden = readJson(values.forbidden);

  // the check must be able to fail: a doctored text with the first forbidden string is flagged, a clean one is not
  const [first] = Object.entries(forbidden);
  if (first === undefined) throw new ShotError(EXIT.usage, "the list of forbidden strings is empty");
  if (findLeaks(`before ${first[1]} after`, forbidden).length === 0 || findLeaks("a plain page", forbidden).length !== 0) {
    throw new ShotError(EXIT.other, "the self-check of the leak search failed");
  }

  const executable = chromium.executablePath();
  if (!existsSync(executable)) {
    console.error(`browser_missing: chromium is not in Playwright's cache (${path.dirname(executable)}); nothing is downloaded`);
    return EXIT.browserMissing;
  }

  const browser = await chromium.launch({ headless: true });
  const results = [];
  let code = EXIT.ok;
  try {
    const context = await browser.newContext({
      viewport: { width: WIDTH, height: HEIGHT },
      deviceScaleFactor: 1,
      colorScheme: "light",
      timezoneId: "Asia/Tokyo",
      locale: "ja-JP",
      serviceWorkers: "block",
      acceptDownloads: false,
    });
    // nothing but the loopback console is reachable: any other request is aborted (and the shot fails on it)
    const stray = [];
    await context.route("**/*", (route) => {
      const url = route.request().url();
      if (url.startsWith(baseUrl) || url.startsWith("data:") || url.startsWith("blob:")) return route.continue();
      stray.push(new URL(url).origin);
      return route.abort();
    });
    for (const shot of manifest.shots) {
      const page = await context.newPage();
      try {
        const result = await capture(page, shot, baseUrl, out, forbidden);
        if (stray.length > 0) {
          throw new ShotError(EXIT.page, `${shot.name}: the page asked for another origin (${stray.join(", ")})`);
        }
        results.push(result);
        console.log(`${result.status}: ${shot.name}${result.reason ? ` (${result.reason})` : ""}`);
      } catch (error) {
        code = error instanceof ShotError ? error.code : EXIT.other;
        const reason = error instanceof Error ? error.message.split("\n")[0] : "unknown";
        results.push({ name: shot.name, status: "failed", reason });
        console.error(`failed: ${reason}`);
        break; // a failed shot ends the run: the set is all or nothing
      } finally {
        await page.close();
      }
    }
  } finally {
    await browser.close();
    writeFileSync(values.results, JSON.stringify({ code, results }, null, 2));
  }
  return code;
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? "").href) {
  main().then(
    (code) => {
      process.exitCode = code;
    },
    (error) => {
      const code = error instanceof ShotError ? error.code : EXIT.other;
      console.error(error instanceof Error ? error.message.split("\n")[0] : "unknown error");
      process.exitCode = code;
    },
  );
}
