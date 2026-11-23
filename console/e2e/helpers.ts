import { expect, type BrowserContext, type Locator, type Page } from "@playwright/test";
import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { BASE_URL, OUT_DIR } from "./env";

export const ORIGIN = new URL(BASE_URL).origin;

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
        seen.responses.push({
          url: url.pathname + url.search,
          method: response.request().method(),
          status: response.status(),
          headers: await response.allHeaders(),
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

/** Open the console with no sign-in (ADR-0072): the layout is shown, read-only, with the notice that says so. */
export async function openAnonymous(page: Page, path = "/"): Promise<void> {
  await page.goto(path);
  await expect(page.getByTestId("anonymous-notice")).toBeVisible();
}

/** Press "Sign in" in the notice: the sign-in panel (a dialog) opens over the view, with the token field focused. */
export async function openSignIn(page: Page): Promise<Locator> {
  await page.getByTestId("anonymous-notice").getByRole("button", { name: "Sign in" }).click();
  const dialog = page.getByRole("dialog", { name: "Sign in" });
  await expect(dialog).toBeVisible();
  await expect(dialog.getByLabel("Actor token")).toBeFocused();
  return dialog;
}

/**
 * Sign in as the actor whose token this is, the way a person does: open the console (anonymous), press "Sign in",
 * type the token in the panel. The token is typed once and never read back.
 */
export async function signIn(page: Page, token: string): Promise<void> {
  await openAnonymous(page);
  const dialog = await openSignIn(page);
  await dialog.getByLabel("Actor token").fill(token);
  await dialog.getByRole("button", { name: "Sign in", exact: true }).click();
  await expect(page.getByTestId("anonymous-notice")).toHaveCount(0);
  await expect(page.getByRole("dialog", { name: "Sign in" })).toHaveCount(0);
  await expect(page.getByTestId("who")).not.toContainText("(anonymous)");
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

export const HEADINGS: Record<string, string> = {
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
};

/** The heading of the view at `route` (a route with no entry is a bug of the spec, not a pass). */
export function heading(route: string): string {
  const text = HEADINGS[route];
  if (text === undefined) throw new Error(`no heading is known for ${route}`);
  return text;
}

export async function sessionCookie(context: BrowserContext) {
  const cookies = (await context.cookies()).filter((c) => c.name.startsWith("fct_console_"));
  expect(cookies).toHaveLength(1);
  const [cookie] = cookies;
  if (cookie === undefined) throw new Error("no session cookie");
  return cookie;
}

/** The current answer of a read route, through the browser's own cookie (never through a token). */
export async function getJson(page: Page, path: string): Promise<{ status: number; body: unknown }> {
  const response = await page.request.get(`${ORIGIN}${path}`);
  const text = await response.text();
  try {
    return { status: response.status(), body: JSON.parse(text) as unknown };
  } catch {
    return { status: response.status(), body: text };
  }
}
