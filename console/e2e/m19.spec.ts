import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import { NAV } from "../src/nav";
import { getJson, go, heading, loaded, watch } from "./helpers";
import { finish, settled } from "./m10checks";
import { externalLinkProblems, missingReasons, openLinks, paneProblems } from "./m19checks";

/**
 * Y43 (M19, ADR-0085): the activity pane under the header and the links to the MLflow and Temporal screens, in a REAL
 * chromium against a real console process over the fixture project (`factory console-e2e`).
 *
 *   (1) the pane is under the header of every screen of the navigation, reads one light route (`/api/activity/now`, no
 *       Project in the request), says what it is based on, can be closed and opened again and keeps nothing in the browser;
 *   (2) the fixture project has no MLflow or Temporal server record, so the console offers NO link to either tool: each
 *       screen that would link says why instead, and says that the tool is separate and can write;
 *   (3) the links as the console draws them when a server is recorded as running. THIS STUBS the two answers
 *       (`/api/tracking/server`, `/api/temporal/server`) in the browser: no MLflow or Temporal server is started and no
 *       link is followed. It shows what the console builds from a loopback base and a recorded id (and refuses from a base
 *       that is not the loopback); it does NOT show that either tool's own page opens or that the Temporal address without
 *       a run id leads to the latest run: that needs the tools and is not checked here;
 *   (self) the checks fail on pages that are broken on purpose.
 *
 * Reads only: no request that is not a GET is sent, and no request leaves the console's origin. Written so that no check
 * depends on the wording of the console (the checks read data attributes), though the run is in English.
 */

const STATE_CHANGING = new Set(["POST", "PUT", "PATCH", "DELETE"]);
/** The fields of one item of `/api/activity/now`: no reason, argument, path or value is among them. */
const ITEM_FIELDS = ["case", "ended_at", "kind", "phase", "resource_id", "resource_kind", "run_state", "source_ids", "started_at"];
const FORBIDDEN_FIELD = /reason|arg|payload|detail|error|token|marker|ownership|path|value/i;

async function paneSettled(page: Page, where: string): Promise<void> {
  await expect.poll(async () => page.locator("[data-activity-pane]").getAttribute("data-activity"), { message: `${where}: the pane never left reading/unread` }).toMatch(/^(running|idle|unknown)$/);
}

async function open(page: Page, href: string): Promise<void> {
  await page.goto(`/${href}`);
  await settled(page, href);
  await paneSettled(page, href);
}

function reads(seen: { responses: { method: string; url: string }[] }): void {
  expect(seen.responses.filter((r) => r.method !== "GET" && r.method !== "HEAD").map((r) => `${r.method} ${r.url}`), "something that is not a read was sent").toEqual([]);
}

/** What a stub changes of the console's real answer: the state and the address, nothing else (the header fields of the real answer stay, so the console's shape check still applies). */
interface Stub {
  readonly server: string;
  readonly base_url: string | null;
}
const TRACKING = /\/api\/tracking\/server(\?|$)/;
const TEMPORAL = /\/api\/temporal\/server(\?|$)/;

/** Answer the two server routes of the console with `tracking` and `temporal`: the real answer with its state and address replaced. */
async function stubServers(page: Page, tracking: Stub, temporal: Stub): Promise<void> {
  for (const [pattern, stub] of [
    [TRACKING, tracking],
    [TEMPORAL, temporal],
  ] as const) {
    await page.unroute(pattern);
    await page.route(pattern, async (route) => {
      const real = await route.fetch();
      const body = (await real.json()) as Record<string, unknown>;
      await route.fulfill({ response: real, json: { ...body, server: stub.server, base_url: stub.base_url } });
    });
  }
}

test("(1) the activity pane is under the header of every screen, reads one light route, can be closed and opened and keeps nothing", async ({ page, context }) => {
  test.setTimeout(240_000);
  const seen = await watch(page);
  const writes: string[] = [];
  page.on("request", (request) => {
    if (STATE_CHANGING.has(request.method())) writes.push(`${request.method()} ${request.url()}`);
  });

  await test.step("every view of the navigation has the pane, settled, with the checks passing", async () => {
    const states = new Set<string>();
    for (const item of NAV) {
      await go(page, item.path, heading(item.path));
      await paneSettled(page, item.path);
      expect(await paneProblems(page, item.path), item.path).toEqual([]);
      states.add((await page.locator("[data-activity-pane]").getAttribute("data-activity")) ?? "");
    }
    // one read of one light route settles the whole run: the pane is the same for every screen (no Project in the read)
    expect([...states].length, `the pane's state differs between screens: ${[...states].join(", ")}`).toBeLessThanOrEqual(2);
  });

  await test.step("the pane is not filtered by the Project, and the route it reads has no Project in it", async () => {
    await open(page, "#/cases?project=anomaly_demo");
    expect(await paneProblems(page, "/cases?project=anomaly_demo")).toEqual([]);
    await seen.settled();
    const nowReads = seen.responses.filter((r) => r.url.startsWith("/api/activity/now"));
    expect(nowReads.length, "the pane never read /api/activity/now").toBeGreaterThan(0);
    expect(nowReads.map((r) => r.url).filter((u) => /project=|model=|case=/.test(u)), "the pane's read carries a selection").toEqual([]);
    expect(nowReads.map((r) => r.status)).toEqual(nowReads.map(() => 200));
  });

  await test.step("the answer holds no reason, argument, path or value: only the fields of an item", async () => {
    const now = await getJson(page, "/api/activity/now");
    expect(now.status).toBe(200);
    const body = now.body as { running: object[]; stale: object[]; latest_failure?: object | null; latest_completion?: object | null };
    const items = [...body.running, ...body.stale, ...(body.latest_failure === null || body.latest_failure === undefined ? [] : [body.latest_failure]), ...(body.latest_completion === null || body.latest_completion === undefined ? [] : [body.latest_completion])];
    for (const item of items) {
      for (const key of Object.keys(item)) {
        expect(ITEM_FIELDS, `an item field the pane never shows: ${key}`).toContain(key);
        expect(key).not.toMatch(FORBIDDEN_FIELD);
      }
    }
  });

  await test.step("the pane closes and opens again, the headline stays, and the browser keeps nothing of it", async () => {
    await open(page, "#/");
    const pane = page.locator("[data-activity-pane]");
    const toggle = pane.locator("button:not([data-info-chip])");
    const storage = () => page.evaluate(() => localStorage.length + sessionStorage.length + document.cookie.length);
    const before = await storage();
    await expect(toggle).toHaveAttribute("aria-expanded", "true");
    await expect(pane.locator("[data-pane-details]")).toBeVisible();
    await toggle.click();
    await expect(toggle).toHaveAttribute("aria-expanded", "false");
    await expect(pane.locator("[data-pane-details]")).toHaveCount(0);
    await expect(pane.locator("[data-pane-headline]")).toBeVisible();
    expect(await paneProblems(page, "closed")).toEqual([]);
    await toggle.click();
    await expect(toggle).toHaveAttribute("aria-expanded", "true");
    await expect(pane.locator("[data-pane-details]")).toBeVisible();
    expect(await storage(), "the toggle wrote to the browser").toBe(before);
    // (a closed pane is not remembered: a new load shows it open)
    await toggle.click();
    await page.reload();
    await paneSettled(page, "reload");
    await expect(page.locator("[data-activity-pane] button:not([data-info-chip])")).toHaveAttribute("aria-expanded", "true");
  });

  await test.step("a link of the pane leads to its screen and back", async () => {
    await open(page, "#/");
    const link = page.locator("[data-activity-pane] a[data-resource-kind]").first();
    if ((await link.count()) === 0) {
      // no link: then no item may claim a detail screen (an item with one and no link is a defect, not an empty fixture)
      await expect(page.locator("[data-activity-pane] [data-pane-item]:not([data-resource-kind='none'])"), "an item names a detail screen and has no link").toHaveCount(0);
      return;
    }
    const href = await link.getAttribute("href");
    expect(href).toMatch(/^#\//);
    await link.click();
    await expect(page.locator("main").getByRole("heading", { level: 2 }).first()).toBeVisible();
    expect(new URL(page.url()).hash).toBe(href);
    await expect(page.locator("main [role='alert']")).toHaveCount(0);
    await expect(page.locator("[data-activity-pane]")).toHaveCount(1);
  });

  expect(writes).toEqual([]);
  reads(seen);
  finish(seen);
  expect((await context.cookies()).filter((c) => !c.name.startsWith("fct_csrf_")).map((c) => c.name)).toEqual([]);
  await seen.save("m19-pane");
});

test("(2) with no MLflow or Temporal server recorded, no link is offered, each screen says why, and says the tool is separate", async ({ page }) => {
  test.setTimeout(240_000);
  const seen = await watch(page);

  await test.step("the two routes say stopped, give no address, and expose no record's token", async () => {
    for (const route of ["/api/tracking/server", "/api/temporal/server"]) {
      const r = await getJson(page, route);
      expect(r.status, route).toBe(200);
      const body = r.body as Record<string, unknown>;
      expect(body.server, `${route}: the fixture has no server record`).toBe("stopped");
      expect(body.base_url ?? null, `${route}: an address for a server that is not running`).toBeNull();
      expect(typeof body.note, route).toBe("string");
      expect(Object.keys(body).filter((k) => /token|marker|ownership|pid|home|port/i.test(k)), `${route}: a field of the record`).toEqual([]);
    }
  });

  await test.step("Tracking, the experiment, a pipeline and a candidate: no open link, a reason where a link would be, the write note", async () => {
    const reasons = new Set<string>();
    await open(page, "#/tracking");
    expect(await openLinks(page, "mlflow")).toEqual([]);
    await expect(page.locator("[data-mlflow-links]").first(), "/tracking says nothing about MLflow").toBeVisible();
    await expect(page.locator("[data-mlflow-links] [data-external-link='none']").first()).toHaveAttribute("data-mlflow-server", "down");
    await expect(page.locator("[data-mlflow-write-note]").first()).not.toBeEmpty();
    expect(await externalLinkProblems(page, "/tracking")).toEqual([]);
    for (const r of await missingReasons(page)) reasons.add(r);

    const experiment = page.locator("main a[data-resource-kind='tracking_experiment']").first();
    await expect(experiment, "/tracking lists no experiment: the fixture lost its data").toHaveCount(1);
    const href = (await experiment.getAttribute("href")) ?? "";
    await open(page, href);
    expect(await openLinks(page, "mlflow"), href).toEqual([]);
    await expect(page.locator("[data-mlflow-links]").first(), `${href}: no note about MLflow`).toBeVisible();
    expect(await externalLinkProblems(page, href), href).toEqual([]);

    await go(page, "/pipelines", heading("/pipelines"));
    await paneSettled(page, "/pipelines");
    expect(await openLinks(page, "temporal")).toEqual([]);
    // (a card whose workflow id is not one the factory makes has no Temporal line at all: any card with a reason will do)
    await expect(page.locator("[data-workflow-card] [data-external-link='none'][data-temporal-link-server='down']").first(), "no workflow card says why it has no Temporal link").toBeVisible();
    await expect(page.locator("[data-temporal-write-note]").first()).not.toBeEmpty();
    expect(await externalLinkProblems(page, "/pipelines")).toEqual([]);
    for (const r of await missingReasons(page)) reasons.add(r);
    // the reason is a sentence and no address: nothing the person could take for a link
    for (const reason of reasons) expect(reason, "a reason that is empty or holds an address").toMatch(/^(?!.*(?:https?:|127\.0\.0\.1|localhost)).+\S/);

    await go(page, "/models", heading("/models"));
    const candidate = page.locator("main a[data-resource-kind='candidate']").first();
    await candidate.click();
    await loaded(page, "Candidate");
    await expect.poll(async () => page.locator("[data-mlflow-candidate], [data-mlflow-links]").count(), { message: "the candidate page says nothing about MLflow" }).toBeGreaterThan(0);
    expect(await openLinks(page, "mlflow")).toEqual([]);
    expect(await externalLinkProblems(page, "candidate")).toEqual([]);
  });

  await test.step("a workflow's own page and the async-job list keep the note and offer no link", async () => {
    await go(page, "/pipelines", heading("/pipelines"));
    const workflow = page.locator("main a[data-resource-kind='workflow']").first();
    await expect(workflow, "/pipelines lists no workflow link: the fixture lost its data").toHaveCount(1);
    const href = (await workflow.getAttribute("href")) ?? "";
    await open(page, href);
    await expect(page.locator("[data-temporal-write-note]").first()).toBeVisible();
    expect(await openLinks(page, "temporal"), href).toEqual([]);
    expect(await externalLinkProblems(page, href), href).toEqual([]);
    await go(page, "/async-jobs", heading("/async-jobs"));
    expect(await externalLinkProblems(page, "/async-jobs")).toEqual([]);
    expect(await openLinks(page, "temporal")).toEqual([]);
  });

  reads(seen);
  finish(seen);
  await seen.save("m19-links");
});

test("(3) stubbed server answers: the links are loopback only, open a new tab, are never followed, and a base that is not the loopback gives none", async ({ page }) => {
  test.setTimeout(240_000);
  const seen = await watch(page);
  const sent: string[] = [];
  page.on("request", (request) => sent.push(request.url()));

  await test.step("both servers recorded as running on loopback: links, with the checks passing", async () => {
    await stubServers(page, { server: "running", base_url: "http://127.0.0.1:5101" }, { server: "running", base_url: "http://127.0.0.1:8333" });
    await page.goto("about:blank");
    await open(page, "#/tracking");
    const mlflow = await openLinks(page, "mlflow");
    expect(mlflow.length, "/tracking offers no MLflow link").toBeGreaterThan(0);
    for (const href of mlflow) expect(href).toMatch(/^http:\/\/127\.0\.0\.1:5101\/#\/(experiments|runs|models)/);
    expect(await externalLinkProblems(page, "/tracking (stubbed)")).toEqual([]);
    await expect(page.locator("[data-mlflow-write-note]").first()).toBeVisible();

    await page.goto("about:blank");
    await open(page, "#/pipelines");
    const temporal = await openLinks(page, "temporal");
    expect(temporal.length, "/pipelines offers no Temporal link").toBeGreaterThan(0);
    for (const href of temporal) {
      expect(href).toMatch(/^http:\/\/127\.0\.0\.1:8333\/namespaces\/default\/workflows\/pipeline-[a-z]+(?:_demo)?-[0-9]{10}-[0-9]{10}-[0-9]{9}(\/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})?$/);
      expect(href, "a Temporal address of the hash form").not.toContain("#");
    }
    expect(await externalLinkProblems(page, "/pipelines (stubbed)")).toEqual([]);
    await expect(page.locator("[data-temporal-write-note]").first()).toBeVisible();
    const first = page.locator("a[data-external-link='open'][data-external-tool='temporal']").first();
    await expect(first).toHaveAttribute("target", "_blank");
    await expect(first).toHaveAttribute("rel", /noopener/);
    await expect(first).toHaveAttribute("rel", /noreferrer/);
  });

  await test.step("a base that is not the loopback is refused: no anchor, and no address in the page", async () => {
    await stubServers(page, { server: "running", base_url: "http://127.0.0.1.evil.example:5101" }, { server: "running", base_url: "https://evil.example:8333" });
    await page.goto("about:blank");
    await open(page, "#/tracking");
    expect(await openLinks(page, "mlflow")).toEqual([]);
    await expect(page.locator("[data-external-link='refused']").first()).toBeVisible();
    expect(await externalLinkProblems(page, "/tracking (hostile)", true)).toEqual([]);
    expect(await page.locator("main").textContent(), "an address of the refused base is in the page").not.toContain("evil.example");
    await page.goto("about:blank");
    await open(page, "#/pipelines");
    expect(await openLinks(page, "temporal")).toEqual([]);
    expect(await externalLinkProblems(page, "/pipelines (hostile)", true)).toEqual([]);
    // (the Pipelines screen may print the address it was given as plain text, never as a link: no anchor holds it)
    await expect(page.locator("a[href*='evil.example']")).toHaveCount(0);
  });

  await test.step("each way a server can be down gives a different reason and no link", async () => {
    const reasons: string[] = [];
    for (const state of ["stopped", "stale", "unreadable", "unverified"]) {
      await stubServers(page, { server: state, base_url: null }, { server: state, base_url: null });
      await page.goto("about:blank");
      await open(page, "#/tracking");
      expect(await openLinks(page, "mlflow"), state).toEqual([]);
      const [reason, ...rest] = await missingReasons(page);
      expect(rest, `${state}: more than one reason on /tracking`).toEqual([]);
      expect((reason ?? "").length, `${state}: no reason`).toBeGreaterThan(0);
      reasons.push(reason ?? "");
      expect(await externalLinkProblems(page, `/tracking (${state})`)).toEqual([]);
    }
    expect(new Set(reasons).size, `the four states give the same sentence: ${reasons.join(" | ")}`).toBe(4);
  });

  // nothing was followed: no request left the console's origin, and no page of either tool was asked for
  const origin = new URL(page.url()).origin;
  const elsewhere = sent.filter((u) => /^https?:/i.test(u) && new URL(u).origin !== origin);
  expect(elsewhere, "requests to another origin").toEqual([]);
  reads(seen);
  finish(seen);
  await seen.save("m19-stubbed");
});

test("(self) the pane check and the link check fail on pages that are broken on purpose and pass the console's own shapes", async ({ page }) => {
  const good =
    "<header></header><section data-activity-pane='true' data-activity='idle'><p><span data-pane-headline='true'>Nothing</span> <button aria-expanded='true'>Hide</button></p>" +
    "<p data-pane-basis='true'>from records</p><div data-pane-details='true'><ul><li data-pane-item='true' data-kind='quick' data-phase='failed' data-activity-state='failed' data-resource-kind='quick'><a data-resource-kind='quick' href='#/quick/x'>x</a></li></ul></div></section><main></main>";
  await page.setContent(good);
  expect(await paneProblems(page, "good")).toEqual([]);
  const broken: [string, string][] = [
    ["no pane", good.replace("data-activity-pane='true'", "")],
    ["a pane inside main", `<main>${good}</main>`],
    ["a state that never settled", good.replace("data-activity='idle'", "data-activity='reading'")],
    ["no headline", good.replace("data-pane-headline='true'", "")],
    ["a second button", good.replace("<div data-pane-details", "<button>Start</button><div data-pane-details")],
    ["a form", good.replace("<div data-pane-details", "<form></form><div data-pane-details")],
    ["a link that leaves", good.replace("href='#/quick/x'", "href='http://127.0.0.1:1/x'")],
    ["an unknown kind", good.replace("data-kind='quick'", "data-kind='mystery'")],
    ["idle with a running item", good.replace("data-phase='failed'", "data-phase='running'")],
    ["running with none", good.replace("data-activity='idle'", "data-activity='running'")],
    ["no link for an item with a detail screen", good.replace("<a data-resource-kind='quick' href='#/quick/x'>x</a>", "x")],
  ];
  for (const [what, html] of broken) {
    await page.setContent(html);
    expect((await paneProblems(page, what)).length, `the pane check passes ${what}`).toBeGreaterThan(0);
  }

  const link = "<a data-external-link='open' data-external-tool='mlflow' target='_blank' rel='noopener noreferrer' href='http://127.0.0.1:5001/#/experiments'>x</a>";
  await page.setContent(`<main>${link}<span data-external-link='none' data-mlflow-server='down'>not running</span></main>`);
  expect(await externalLinkProblems(page, "good")).toEqual([]);
  const brokenLinks: [string, string][] = [
    ["a host that is not the loopback", link.replace("127.0.0.1:5001", "evil.example")],
    ["a user name that looks like the loopback", link.replace("127.0.0.1:5001", "127.0.0.1@evil.example")],
    ["a decimal loopback", link.replace("127.0.0.1:5001", "2130706433:5001")],
    ["no noreferrer", link.replace("noopener noreferrer", "noopener")],
    ["no new tab", link.replace("target='_blank'", "")],
    ["a plain anchor", "<a href='http://127.0.0.1:5001/'>x</a>"],
    ["an unknown tool", link.replace("mlflow", "grafana")],
    ["a frame", `${link}<iframe src='about:blank'></iframe>`],
    ["a missing link with no reason", "<span data-external-link='none' data-mlflow-server='down'></span>"],
    ["a refused address", "<span data-external-link='refused'>no</span>"],
  ];
  for (const [what, html] of brokenLinks) {
    await page.setContent(`<main>${html}</main>`);
    expect((await externalLinkProblems(page, what)).length, `the link check passes ${what}`).toBeGreaterThan(0);
  }
  await page.setContent("<main><span data-external-link='refused'>no</span></main>");
  expect(await externalLinkProblems(page, "refused is expected", true)).toEqual([]);
});
