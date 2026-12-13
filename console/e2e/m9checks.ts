import type { Locator, Page, Response } from "@playwright/test";

/**
 * The checks of the M9 screens (Y23), written as functions that RETURN what is wrong (an empty list: nothing is). The
 * live spec (`m9.spec.ts`) asserts that the list is empty on the real console; `m9-self.spec.ts` runs the same
 * functions on pages that are deliberately broken and asserts the list is NOT empty, so a check that has gone blind
 * (a regular expression that matches nothing, a selector that finds no element) fails there instead of passing here.
 */

/** The key the first-visit banner keeps in the browser (`src/gettingStarted/firstVisit.ts`): the one thing stored. */
export const DISMISSED_KEY = "mlops-factory.getting-started.dismissed";

/**
 * A number with four or more decimals: the console rounds those to three (ADR-0073 decision 4). A full stop that ends
 * a sentence after the number (`best 0.6123456.`) does not hide it; a version number (`1.2.3`, `1.2345.6`) is not one.
 */
const LONG_DECIMAL = /(?<![\d.])\d+\.\d{4,}(?!\d)(?!\.\d)/g;
/** An ISO 8601 date and time, as the API sends them: the console never shows one raw (decision 5). */
const ISO_TIME = /\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?/g;
/** A date followed by a time that does not have the shape `hh:mm:ss (zone)`. */
const BARE_DATE = /\d{4}-\d{2}-\d{2}(?!T\d)(?! \d{2}:\d{2}:\d{2} \([A-Za-z][A-Za-z0-9+:-]*\))/g;
/** The form every time of the console has: `yyyy-mm-dd hh:mm:ss (zone)`. */
export const FULL_TIME = /(\d{4})-(\d{2})-(\d{2}) (\d{2}):(\d{2}):(\d{2}) \(([A-Za-z][A-Za-z0-9+:-]*)\)/g;

/** What is wrong in the text a person sees: a long decimal, an ISO time, a date with no `hh:mm:ss (zone)` after it. */
export function formatProblems(text: string, where: string): string[] {
  const out: string[] = [];
  for (const m of text.match(LONG_DECIMAL) ?? []) out.push(`${where}: long decimal ${m}`);
  for (const m of text.match(ISO_TIME) ?? []) out.push(`${where}: ISO time ${m}`);
  for (const m of text.matchAll(BARE_DATE)) {
    const at = m.index;
    out.push(`${where}: date without a time and zone: ${text.slice(Math.max(0, at - 12), at + 34).replace(/\s+/g, " ")}`);
  }
  return out;
}

/** The text of the page as a person reads it, plus the text of drawn SVG labels (a chart's tick labels and marks). */
export async function visibleText(page: Page): Promise<string> {
  return page.evaluate(() => {
    const svg = [...document.querySelectorAll("svg text")].map((e) => e.textContent).join("\n");
    return `${document.body.innerText}\n${svg}`;
  });
}

interface Colours {
  /** elements whose background (at least half opaque) is dark, or, for the page's surfaces, not light */
  notLight: string[];
  /** elements whose background (at least half opaque) is (nearly) black */
  black: string[];
  /** elements that paint a dark colour as a gradient (an image, not a colour, so the colour check misses it) */
  gradients: string[];
  html: string;
  body: string;
  scheme: string;
}

/**
 * What a person sees as the page's background and its panels: the relative luminance (WCAG) of EVERY element's
 * background (a `div`, a `pre`, a `button`, an `input`, a dialog or overlay as much as the listed surfaces), of
 * its gradient colours too. A colour counts when it is at least half opaque (a faint translucent shade does not
 * darken a page; a black overlay at 60% does). Rules: the page, the navigation, the panels, the tables and the
 * charts must be light (0.8 or more); no element at all may be dark (below 0.5) or black (below 0.03), whatever
 * its tag. A status band (`.killswitch`) may be a strong colour, but not black. Marks inside an SVG are fills,
 * not backgrounds, and are not looked at here.
 */
export async function colourProblems(page: Page, where: string): Promise<string[]> {
  const found = await page.evaluate((): Colours => {
    const channels = (css: string): { l: number; a: number } | null => {
      const m = /rgba?\(([^)]+)\)/.exec(css);
      const parts = (m?.[1] ?? "").split(/[,\s/]+/).filter((p) => p !== "").map(Number);
      if (parts.length < 3) return null;
      const lin = (v: number): number => {
        const s = v / 255;
        return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
      };
      return { l: 0.2126 * lin(parts[0] ?? 0) + 0.7152 * lin(parts[1] ?? 0) + 0.0722 * lin(parts[2] ?? 0), a: parts[3] ?? 1 };
    };
    const name = (e: Element): string => `${e.tagName.toLowerCase()}${e.className && typeof e.className === "string" ? `.${e.className.split(" ").join(".")}` : ""}`;
    const surfaces = "html, body, main, nav, header, table, th, td, figure, .topbar, .chart, .notice, .action-panel, details, aside";
    const notLight: string[] = [];
    const black: string[] = [];
    const gradients: string[] = [];
    for (const e of document.querySelectorAll("*")) {
      if (e.closest("svg") !== null) continue;
      const style = getComputedStyle(e);
      const band = e.matches(".killswitch");
      const c = channels(style.backgroundColor);
      if (c !== null && c.a >= 0.5) {
        if (c.l < 0.03) black.push(`${name(e)} ${c.l.toFixed(3)}`);
        if (!band && c.l < 0.5) notLight.push(`${name(e)} ${c.l.toFixed(3)}`);
        if (!band && c.l < 0.8 && e.matches(surfaces)) notLight.push(`${name(e)} ${c.l.toFixed(3)}`);
      }
      for (const piece of style.backgroundImage.match(/rgba?\([^)]*\)/g) ?? []) {
        const g = channels(piece);
        if (g !== null && g.a >= 0.5 && g.l < 0.5 && !band) gradients.push(`${name(e)} ${g.l.toFixed(3)}`);
      }
    }
    return {
      notLight: [...new Set(notLight)],
      black: [...new Set(black)],
      gradients: [...new Set(gradients)],
      html: getComputedStyle(document.documentElement).backgroundColor,
      body: getComputedStyle(document.body).backgroundColor,
      scheme: getComputedStyle(document.documentElement).colorScheme,
    };
  });
  const out = found.notLight.map((x) => `${where}: not a light surface: ${x}`);
  out.push(...found.black.map((x) => `${where}: black background: ${x}`));
  out.push(...found.gradients.map((x) => `${where}: dark gradient: ${x}`));
  // nothing painted on the page: the browser's canvas shows, and it is white only in a light colour scheme
  const clear = (css: string): boolean => /rgba\(\s*\d+,\s*\d+,\s*\d+,\s*0\s*\)|transparent/.test(css);
  if (clear(found.body) && clear(found.html) && found.scheme.includes("dark")) out.push(`${where}: the page is painted by a dark colour scheme`);
  return out;
}

/** Wait until the browser has painted two frames and run a task after them: state set by an event handler is applied. */
async function frames(page: Page): Promise<void> {
  await page.evaluate(
    () => new Promise<void>((done) => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(done, 0)))),
  );
}

/**
 * Whether `chip` opens with Enter and with Space, is named by `aria-describedby`, closes with Escape, and does not
 * open on hover. (A hover handler that opened the chip after more than two painted frames would not be seen.)
 */
export async function chipProblems(page: Page, chip: Locator, where: string): Promise<string[]> {
  const out: string[] = [];
  const state = async (): Promise<string | null> => chip.getAttribute("aria-expanded");
  await chip.focus();
  if ((await state()) !== "false") out.push(`${where}: a focused chip is open before any key was pressed`);
  await chip.hover();
  await frames(page); // what a hover handler does is applied by the time the browser has painted twice
  if ((await state()) !== "false") out.push(`${where}: hover alone opened the chip`);
  for (const key of ["Enter", "Space"]) {
    await chip.focus();
    await page.keyboard.press(key);
    if ((await state()) !== "true") {
      out.push(`${where}: ${key} did not open the chip`);
      continue;
    }
    const target = await chip.getAttribute("aria-describedby");
    const note = target === null ? null : page.locator(`[id="${target}"]`);
    if (note === null || (await note.count()) !== 1) out.push(`${where}: aria-describedby names no note after ${key}`);
    else if (!(await note.isVisible())) out.push(`${where}: the note is not visible after ${key}`);
    else if ((await note.innerText()).trim() === "") out.push(`${where}: the note is empty after ${key}`);
    await page.keyboard.press("Escape");
    if ((await state()) !== "false") out.push(`${where}: Escape did not close the chip opened with ${key}`);
    if (target !== null && (await page.locator(`[id="${target}"]`).count()) !== 0) out.push(`${where}: the note stayed after Escape`);
    if (!(await chip.evaluate((el) => el === document.activeElement))) out.push(`${where}: the focus did not return to the chip after Escape`);
  }
  return out;
}

/** Whether a drawn chart has its title and description, shapes in its picture, and switches to a table and back. */
export async function chartProblems(chart: Locator, where: string): Promise<string[]> {
  const out: string[] = [];
  const toggle = chart.getByRole("button", { name: /Show as table/ });
  if ((await toggle.count()) !== 1) return [`${where}: no "Show as table" switch`];
  const svg = chart.locator("svg[role='img']");
  if ((await svg.count()) !== 1) return [`${where}: ${await svg.count()} pictures, not one`];
  const box = await svg.boundingBox();
  if (box === null || box.width < 100 || box.height < 30) out.push(`${where}: the picture has no size (${JSON.stringify(box)})`);
  if ((await svg.locator("title").count()) < 1) out.push(`${where}: the picture has no <title>`);
  if ((await svg.locator("desc").count()) < 1) out.push(`${where}: the picture has no <desc>`);
  if ((await svg.locator("rect, path, circle, line, polygon, polyline, ellipse").count()) < 1) out.push(`${where}: the picture draws no shapes`);
  await toggle.click();
  if ((await chart.getAttribute("data-view")) !== "table") out.push(`${where}: the switch did not show the table`);
  const rows = await chart.locator("[data-chart-table] table tbody tr").count();
  if (rows < 1) out.push(`${where}: the table has no rows`);
  if ((await chart.locator("svg[role='img']").count()) !== 0) out.push(`${where}: the picture stayed beside the table`);
  const back = chart.getByRole("button", { name: /Show as chart/ });
  if ((await back.count()) !== 1) out.push(`${where}: no way back to the picture`);
  else {
    await back.click();
    if ((await chart.locator("svg[role='img']").count()) !== 1) out.push(`${where}: the picture did not come back`);
  }
  return out;
}

/** The time zone abbreviation (or `UTC+09:00` form) the browser's own formatter gives for `zone` at `iso`. */
export function expectedTime(iso: string, zone: string): string {
  const parts = new Intl.DateTimeFormat("en-US", {
    timeZone: zone,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hourCycle: "h23",
  }).formatToParts(new Date(iso));
  const at = (type: string): string => parts.find((p) => p.type === type)?.value ?? "??";
  return `${at("year")}-${at("month")}-${at("day")} ${at("hour")}:${at("minute")}:${at("second")}`;
}

const API_OF_KIND: Record<string, string> = {
  cases: "cases",
  models: "candidates",
  releases: "releases",
  permits: "permits",
  pipelines: "pipelines",
  experiments: "experiments",
  jobs: "jobs",
  quick: "quick",
  tracking: "tracking",
  evaluations: "evaluations",
  development: "development",
  data: "data/manifests",
  activity: "activity",
};

/** The API path that the screen at `href` (`#/cases/anomaly_demo?project=..`) reads for itself: its own resource or its list. */
export function apiPathOf(href: string): string {
  const [path = ""] = href.replace(/^#/, "").split("?");
  const [, kind = "", ...rest] = path.split("/");
  const api = API_OF_KIND[kind];
  if (api === undefined) throw new Error(`no API is known for ${href}`);
  // an MLflow experiment's screen reads `/api/tracking/experiments/<id>`; a run's `/api/tracking/runs/<id>` (Y32)
  if (kind === "tracking" && rest.length === 1 && rest[0] !== "runs") return ["/api", api, "experiments", decodeURIComponent(rest[0] ?? "")].join("/");
  return ["/api", api, ...rest.map(decodeURIComponent)].join("/");
}

/**
 * Open `href` in a fresh load of the app (so nothing is cached: the destination asks for its own data) and say what is
 * wrong with that destination alone: the address is not the href; the screen's own API read was not made or answered
 * 400 or more; any other API read of that load answered 400 or more; no heading; a "Loading" text left; an error
 * panel. The reads are those of THIS load, attributed to this href.
 */
export async function crawlProblems(page: Page, href: string): Promise<string[]> {
  const out: string[] = [];
  const own = apiPathOf(href);
  const answers: Response[] = [];
  const listener = (r: Response): void => {
    if (new URL(r.url()).pathname.startsWith("/api/")) answers.push(r);
  };
  page.on("response", listener);
  try {
    await page.goto("about:blank");
    const ownAnswer = page.waitForResponse((r) => decodeURIComponent(new URL(r.url()).pathname) === own, { timeout: 15_000 }).catch(() => null);
    await page.goto(`/${href}`);
    const answered = await ownAnswer;
    await page.waitForLoadState("networkidle");
    if (new URL(page.url()).hash !== href) out.push(`${href}: the address became ${new URL(page.url()).hash}`);
    if (answered === null) out.push(`${href}: its own read ${own} was never made`);
    else if (answered.status() >= 400) out.push(`${href}: its own read ${own} answered ${String(answered.status())}`);
    for (const r of answers) if (r.status() >= 400 && r !== answered) out.push(`${href}: ${r.request().method()} ${new URL(r.url()).pathname} answered ${String(r.status())}`);
    const main = page.locator("main");
    if ((await main.getByRole("heading", { level: 2 }).count()) < 1) out.push(`${href}: no heading`);
    if (/Loading|Reading|Checking/.test(await main.innerText())) out.push(`${href}: still loading`);
    if ((await main.getByRole("alert").count()) > 0) out.push(`${href}: an error panel is shown`);
  } finally {
    page.off("response", listener);
  }
  return out;
}
