import { expect, type Browser, type BrowserContext, type Locator, type Page } from "@playwright/test";
import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { BASE_URL, BASE_URL_READ_ONLY, OUT_DIR, readOnlyUrl } from "./env";

export const ORIGIN = new URL(BASE_URL).origin;
/** The origin of the read-only console (empty string when the run has none). */
export const READ_ONLY_ORIGIN = BASE_URL_READ_ONLY === "" ? "" : new URL(BASE_URL_READ_ONLY).origin;

/** What a page did that a console under `default-src 'self'` must never do. */
export interface Watch {
  readonly external: string[];
  readonly csp: string[];
  readonly pageErrors: string[];
  readonly dialogs: string[];
  /** Every console message of the page (text only). */
  readonly consoleMessages: string[];
  /** The console messages of type `error` (a failed resource load is one: a 4xx answer is logged by the browser). */
  readonly consoleErrors: string[];
  /** Every answer of the console this page received: status, headers, cookies and the body (not of /assets/). */
  readonly responses: { url: string; method: string; status: number; headers: Record<string, string>; body: string | null }[];
  /** Wait until every answer seen so far has been read into `responses`. */
  settled(): Promise<void>;
  /** Write what was seen to `net/<label>.json`, for the scan of the Python check (which reads it for secrets). */
  save(label: string): Promise<void>;
}

/** Record every request that leaves the console's origin (`origin`: the default console's), every CSP report, script error and dialog of `page`. */
export async function watch(page: Page, origin: string = ORIGIN): Promise<Watch> {
  const pending: Promise<void>[] = [];
  const seen: Watch = {
    external: [],
    csp: [],
    pageErrors: [],
    dialogs: [],
    consoleMessages: [],
    consoleErrors: [],
    responses: [],
    settled: async () => {
      await Promise.all(pending);
    },
    save: async (label: string) => {
      await Promise.all(pending);
      mkdirSync(path.join(OUT_DIR, "net"), { recursive: true });
      writeFileSync(
        path.join(OUT_DIR, "net", `${label}.json`),
        JSON.stringify({
          label,
          console: seen.consoleMessages,
          console_errors: seen.consoleErrors,
          responses: seen.responses,
        }),
      );
    },
  };
  await page.addInitScript(() => {
    const w = window as unknown as { __csp: string[] };
    w.__csp = [];
    document.addEventListener("securitypolicyviolation", (event) => {
      w.__csp.push(`${event.violatedDirective} ${event.blockedURI}`);
    });
  });
  page.on("request", (request) => {
    const url = request.url();
    if (!url.startsWith("data:") && !url.startsWith("blob:") && new URL(url).origin !== origin) seen.external.push(url);
  });
  page.on("response", (response) => {
    const url = new URL(response.url());
    if (url.origin !== origin) return;
    pending.push(
      (async () => {
        let body: string | null = null;
        if (!url.pathname.startsWith("/assets/")) {
          try {
            body = (await response.body()).toString("utf8");
          } catch {
            body = null; // a redirect, or a response the browser dropped: there is no body to read
          }
        }
        let headers: Record<string, string>;
        try {
          headers = await response.allHeaders();
        } catch {
          // the page was closed while this answer was still being read (the last request of a finished test): the
          // status and the address are known, the headers are not. It is recorded as that, never dropped silently.
          headers = { "x-e2e-unread": "page closed before the headers were read" };
        }
        seen.responses.push({
          url: url.pathname + url.search,
          method: response.request().method(),
          status: response.status(),
          headers,
          body,
        });
      })(),
    );
  });
  page.on("console", (message) => {
    const text = message.text();
    seen.consoleMessages.push(text.slice(0, 500));
    if (message.type() === "error") seen.consoleErrors.push(text.slice(0, 200));
    if (/content security policy|refused to (load|execute|apply|connect)/i.test(text)) seen.csp.push(text.slice(0, 200));
  });
  page.on("pageerror", (error) => {
    seen.pageErrors.push(error.message.slice(0, 200));
  });
  page.on("dialog", (dialog) => {
    seen.dialogs.push(dialog.message().slice(0, 100));
    void dialog.dismiss();
  });
  return seen;
}

export async function cspReports(page: Page): Promise<string[]> {
  return page.evaluate(() => (window as unknown as { __csp?: string[] }).__csp ?? []);
}

/**
 * A page of a fresh browser context on the READ-ONLY console (the one started with no `--as`, which resolved nobody).
 * The context takes the same settings as the project's (`playwright.config.ts`). The caller closes the context.
 */
export async function readOnlyPage(browser: Browser): Promise<{ page: Page; context: BrowserContext }> {
  const context = await browser.newContext({ baseURL: readOnlyUrl(), serviceWorkers: "block", locale: "en-US" });
  return { page: await context.newPage(), context };
}

/** The bar every page carries (`data-testid="operations-bar"`): it has no close button, so it is always there. */
export const bar = (page: Page): Locator => page.getByTestId("operations-bar");

/** Open the console: there is no sign-in, so the layout and the bar are there at once. */
export async function openConsole(page: Page, path = "/"): Promise<void> {
  await page.goto(path);
  await expect(bar(page)).toBeVisible();
}

/** The console resolved an operating actor: the bar says so, in the console's own words. */
export async function expectOpen(page: Page, actor = "operator"): Promise<void> {
  await expect(bar(page)).toHaveAttribute("data-operations", "open");
  await expect(bar(page)).toContainText(`Operations are open: they run as ${actor} (`);
  await expect(bar(page)).toContainText("Anyone who can reach this port can operate.");
}

/** The console resolved nobody: the bar says read-only, why, and the commands that fix it. */
export async function expectReadOnly(page: Page): Promise<void> {
  await expect(bar(page)).toHaveAttribute("data-operations", "disabled");
  await expect(bar(page)).toContainText("Read-only.");
  await expect(bar(page)).toContainText("several human actors");
  await expect(bar(page)).toContainText("factory console serve --as <actor-id>");
  await expect(bar(page)).not.toContainText("Operations are open");
}

/** The words of a console with no login: none of them is on any page. */
export async function expectNoLogin(page: Page): Promise<void> {
  await expect(page.getByLabel(/token/i)).toHaveCount(0);
  await expect(page.locator("input[type='password']")).toHaveCount(0);
  await expect(page.getByRole("dialog")).toHaveCount(0);
  await expect(page.getByRole("button", { name: /sign (in|out)/i })).toHaveCount(0);
  await expect(page.getByRole("heading", { level: 1, name: "MLOps Factory console" })).toHaveCount(0);
}

/**
 * What a page holds that a scan reads (see `scan.spec.ts`, `open.spec.ts`): written to `dom/*.json` for the Python
 * scan, which looks at the visible text and the DOM (attribute values included) for canary strings, actor tokens and
 * hostile markup. The page's own findings (script that ran, elements made from data) are in the file.
 */
const DOM_DIR = path.join(OUT_DIR, "dom");
const dumpCounters = new Map<string, number>();

export async function dumpPage(page: Page, spec: string, role: string, route: string, seen: Watch): Promise<void> {
  const probe = await page.evaluate(() => ({
    text: document.body.innerText,
    html: document.documentElement.outerHTML,
    title: document.title,
    xss_executed: (window as unknown as Record<string, unknown>)["__xss"] !== undefined,
    injected_elements:
      document.querySelectorAll('script:not([src]), img[src="x"], svg[onload], iframe, object, embed').length +
      [...document.querySelectorAll("*")].filter((e) => [...e.attributes].some((a) => /^on/i.test(a.name))).length,
  }));
  mkdirSync(DOM_DIR, { recursive: true });
  const counter = (dumpCounters.get(spec) ?? 0) + 1;
  dumpCounters.set(spec, counter);
  writeFileSync(
    path.join(DOM_DIR, `${spec}-${String(counter).padStart(3, "0")}-${role}.json`),
    JSON.stringify({
      role,
      route,
      ...probe,
      external_requests: [...seen.external],
      csp_violations: [...seen.csp, ...(await cspReports(page))],
      dialogs: [...seen.dialogs],
    }),
  );
}

/** The view has finished loading what it shows: no "Loading ..." or "Checking ..." text is left. */
export async function loaded(page: Page, heading: string | RegExp): Promise<void> {
  const main = page.locator("main");
  await expect(main.getByRole("heading", { level: 2 }).first()).toHaveText(heading);
  await expect(main).not.toContainText(/Loading|Reading|Checking/);
}

export async function go(page: Page, path: string, heading: string | RegExp): Promise<void> {
  await page.goto(`/#${path}`);
  await loaded(page, heading);
}

/** The English heading of each view of the navigation, from the declaration `src/screens.json` (I08). */
export const HEADINGS: Record<string, string> = {
  // @generated screens:headings begin (from screens.json: uv run python -m mlops_factory.console.screens --write)
  "/getting-started": "Getting Started",
  "/": "Overview",
  "/cases": "Cases",
  "/models": "Models and candidates",
  "/release": "Release and deployment",
  "/inference": "Inference",
  "/monitoring": "Monitoring and review",
  "/ledger": "Ledger",
  "/operations": "Operations",
  "/pipelines": "Pipelines",
  "/search": "Parameter search",
  "/development": "Development loops",
  "/async-jobs": "Inference jobs",
  "/quick": "Quick",
  "/tracking": "Tracking",
  "/evaluations": "Evaluations",
  "/data": "Data & Reports",
  "/activity": "Activity",
  // @generated screens:headings end
};

/** The detail screens of the console (one of each kind is read by `m10.spec.ts`), from the declaration. */
export const DETAIL_ROUTES: readonly string[] = [
  // @generated screens:detail-routes begin (from screens.json: uv run python -m mlops_factory.console.screens --write)
  "/cases/:case",
  "/models/:digest",
  "/releases/:release",
  "/permits/:permit",
  "/pipelines/:workflow",
  "/experiments/:request",
  "/development/:loop",
  "/jobs/:job",
  "/quick/:run",
  "/tracking/:experiment",
  "/tracking/runs/:run",
  "/evaluations/:report",
  // @generated screens:detail-routes end
];

/** The heading of the view at `route` (a route with no entry is a bug of the spec, not a pass). */
export function heading(route: string): string {
  const text = HEADINGS[route];
  if (text === undefined) throw new Error(`no heading is known for ${route}`);
  return text;
}

/** The CSRF cookie `GET /api/csrf` sets (`fct_csrf_<port>`): the only cookie of the console. */
export async function csrfCookie(context: BrowserContext) {
  const cookies = (await context.cookies()).filter((c) => c.name.startsWith("fct_csrf_"));
  expect(cookies).toHaveLength(1);
  const [cookie] = cookies;
  if (cookie === undefined) throw new Error("no CSRF cookie");
  return cookie;
}

/** The current answer of a read route of the console the page is on (the page's base URL), as the browser asks it. */
export async function getJson(page: Page, path: string): Promise<{ status: number; body: unknown }> {
  const response = await page.request.get(path);
  const text = await response.text();
  try {
    return { status: response.status(), body: JSON.parse(text) as unknown };
  } catch {
    return { status: response.status(), body: text };
  }
}
