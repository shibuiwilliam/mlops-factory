/// <reference types="node" />
/**
 * The link crawl (Y18-S2): every screen is rendered, every link on it is collected and FOLLOWED (the screen it leads to
 * is rendered too, with the answers of the same world), and a link that leads to an address the router does not have, to
 * another origin, or to a screen whose read answers 404 or fails, is a problem. A rendered link whose target is a 404
 * fails the test: the checker is itself tested on a broken world and on bad addresses.
 *
 * The world is the fixtures of `linkWorld()` (every id a screen links to has a detail answer, and only those), or, when
 * `Y18_LIVE_FIXTURES` names a file, the REAL backend's answers recorded by `tests/integration/test_y18_resource_links.py`
 * (every list under no selection and under a project, and the detail answer or the 404 of every id the lists name). In that
 * mode `Y18_LINKS_OUT` is written with every link followed, and the integration test replays each against the backend.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { cleanup, screen, waitFor } from "@testing-library/react";
import { matchPath } from "react-router";
import { describe, expect, it } from "vitest";
import { NAV } from "../nav";
import { VIEW_ROUTES } from "../routes";
import { createApiClient, json, renderApp, scriptedFetch, settle, type Call } from "../testing";
import { REL_A, REL_B, linkWorldScoped, releaseRow, releases, type Routes } from "../testFixtures";
import { detailApiPath, detailPath, isResourceId, type ResourceKind } from "./resources";

/** What an external anchor may lead to (Y41, Y42): this machine's loopback, its own port, and either a hash path of plain segments (MLflow) or the workflow page of the Temporal UI (a workflow id and, if recorded, a run id). */
const LOOPBACK_ADDRESS =
  /^https?:\/\/(?:127\.0\.0\.1|localhost|\[::1\])(?::[1-9][0-9]{0,4})?\/(?:#\/[A-Za-z0-9._~/-]+|namespaces\/default\/workflows\/(?:pipeline-[a-z]+(?:_demo)?|inference-ij)-[0-9]{10}-[0-9]{10}-[0-9]{9}(?:\/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})?)$/;

interface Recorded {
  readonly answers: Record<string, { status: number; body: unknown }>;
  readonly selections: readonly { project: string | null; model: string | null }[];
}
const file = process.env.Y18_LIVE_FIXTURES;
const out = process.env.Y18_LINKS_OUT;
const recorded: Recorded | null = file === undefined || file === "" ? null : (JSON.parse(readFileSync(file, "utf-8")) as Recorded);

/** The routes of the screens (a splat is not a screen: an address only it matches is a dead link). */
const PATTERNS = VIEW_ROUTES.map((r) => r.path);
const KINDS: readonly string[] = ["case", "model", "candidate", "release", "workflow", "experiment", "permit", "job", "quick", "tracking_experiment", "tracking_run", "evaluation", "loop"];

export function routeOf(pathname: string): string | null {
  return PATTERNS.find((pattern) => matchPath(pattern, pathname) !== null) ?? null;
}

/** Why an address (the `href` of a link) leads nowhere or somewhere it must not (empty: it is fine). */
export function addressProblems(href: string): string[] {
  const problems: string[] = [];
  if (!/^\/(?!\/)[^\s\\]*$/.test(href)) return [`${href}: not an address of this console`];
  const [pathname = "", query = ""] = href.split("?");
  if (routeOf(pathname) === null) problems.push(`${href}: no screen has this address`);
  if (/(?:^|&)(?:javascript|data):/i.test(query)) problems.push(`${href}: a scheme in the query`);
  return problems;
}

interface Seen {
  readonly from: string;
  readonly href: string;
  readonly kind: string | null;
  readonly id: string | null;
  readonly api: string | null;
}
interface Report {
  readonly pages: string[];
  readonly links: Seen[];
  readonly problems: string[];
}

/** One distinct (kind, id) of a link, for the replay against the real backend. */
function followed(links: readonly Seen[]): { kind: string; id: string; api: string }[] {
  const byApi = new Map<string, { kind: string; id: string; api: string }>();
  for (const l of links) if (l.api !== null && l.kind !== null && l.id !== null) byApi.set(l.api, { kind: l.kind, id: l.id, api: l.api });
  return [...byApi.values()];
}

async function arrived(url: string): Promise<void> {
  const main = await screen.findByRole("main", { name: "View" });
  await waitFor(() => {
    expect(main.querySelector("h2"), url).not.toBeNull();
  });
  await settle(40);
  await waitFor(() => {
    expect(document.body.textContent, url).not.toMatch(/Loading the|Loading (?:Counts|Permits|Release|Deploy|A\/B)/);
  });
}

/** What is wrong with a rendered screen: a failed read, a not-found panel, a screen that threw, no heading. */
function pageProblems(url: string): string[] {
  const out: string[] = [];
  for (const el of document.querySelectorAll("main [role='alert']:not([data-kill-switch])")) {
    out.push(`${url}: ${el.getAttribute("data-kind") ?? "alert"}: ${el.textContent.slice(0, 80)}`);
  }
  if (document.querySelector("[data-view-failed]") !== null) out.push(`${url}: the screen failed to render`);
  if (document.querySelector("main h2") === null) out.push(`${url}: no heading`);
  return out;
}

/** What is wrong with an anchor out of the console (Y41): it must be the dedicated component's, to a loopback address, with the safe `rel` and `target`. */
function externalProblems(a: Element, href: string): string[] {
  const out: string[] = [];
  if (a.getAttribute("data-external-link") !== "open") out.push(`${href}: an external link that is not the dedicated component's`);
  if (a.getAttribute("rel") !== "noopener noreferrer") out.push(`${href}: rel is not noopener noreferrer`);
  if (a.getAttribute("target") !== "_blank") out.push(`${href}: target is not _blank`);
  if (!LOOPBACK_ADDRESS.test(href)) out.push(`${href}: not a loopback address`);
  return out;
}

/** A link is one of the kinds the console builds; any other `<a>` is one nothing checks. */
function classify(a: Element): "nav" | "resource" | "list" | "chart" | "other" {
  if (a.closest("nav") !== null && !a.hasAttribute("data-resource-kind")) return "nav";
  if (a.hasAttribute("data-resource-kind")) return "resource";
  if (a.hasAttribute("data-list-link")) return "list";
  if (a.classList.contains("chart-link")) return "chart";
  return "other";
}

export async function crawl(routes: Routes, starts: readonly string[], limit = 400): Promise<Report> {
  const report: Report = { pages: [], links: [], problems: [] };
  const queue = [...starts];
  const seen = new Set<string>();
  while (queue.length > 0 && report.pages.length < limit) {
    const url = queue.shift() ?? "";
    if (seen.has(url)) continue;
    seen.add(url);
    cleanup();
    const { fetch } = scriptedFetch(routes);
    renderApp(createApiClient(fetch), url);
    try {
      await arrived(url);
    } catch (error) {
      report.problems.push(`${url}: did not render (${error instanceof Error ? error.message.split("\n")[0]?.slice(0, 100) ?? "" : "error"})`);
      continue;
    }
    report.pages.push(url);
    report.problems.push(...pageProblems(url));
    for (const a of document.querySelectorAll("a[href]")) {
      const href = a.getAttribute("href") ?? "";
      if (a.hasAttribute("data-external-link")) {
        // Y41: a link out of the console is not followed (it is another tool's screen); it is checked for what it is
        report.problems.push(...externalProblems(a, href).map((p) => `${url}: ${p}`));
        continue;
      }
      const kind = classify(a);
      if (kind === "other") report.problems.push(`${url}: a link of no known kind: ${href}`);
      report.problems.push(...addressProblems(href).map((p) => `${url}: ${p}`));
      const resourceKind = a.getAttribute("data-resource-kind");
      const id = a.getAttribute("data-resource-id");
      let api: string | null = null;
      if (resourceKind !== null) {
        if (!KINDS.includes(resourceKind)) report.problems.push(`${url}: ${href}: unknown kind ${resourceKind}`);
        if (id !== null && resourceKind !== "model") {
          const k = resourceKind as Exclude<ResourceKind, "model">;
          if (!isResourceId(k, id)) report.problems.push(`${url}: ${href}: ${id} has not the shape of a ${k} id`);
          if ((href.split("?")[0] ?? "") !== detailPath(k, id)) report.problems.push(`${url}: ${href}: not the screen of ${k} ${id}`);
          api = detailApiPath(k, id);
        }
      }
      report.links.push({ from: url, href, kind: resourceKind, id, api });
      if (kind !== "nav" && kind !== "chart" && !seen.has(href)) queue.push(href);
    }
    // a text that is not a link says why (every value that was refused a link has its reason beside it)
    for (const plain of document.querySelectorAll("[data-resource-link='no']")) {
      if (plain.querySelector("[data-resource-reason]") === null) report.problems.push(`${url}: a value is not a link and says no reason`);
    }
  }
  return report;
}

// ----------------------------------------------------------------------------- the world

const key = (path: string, project: string | null, model: string | null) => `GET ${path}|${project ?? ""}|${model ?? ""}`;
const NO_SELECTION = /^\/api\/(?:kill-switch|me|csrf|health)$/;

function recordedRoutes(r: Recorded): Routes {
  return new Proxy(
    {},
    {
      has: () => true,
      get: (_target, name) => (call: Call) => {
        if (typeof name !== "string") throw new Error("not a route");
        if (call.method !== "GET") throw new Error(`a write: ${call.method} ${call.url}`);
        const [path = "", query = ""] = call.url.split("?");
        const params = new URLSearchParams(query);
        const byId = /^\/api\/(?:cases|releases|permits|pipelines|experiments|jobs|candidates|quick|tracking\/experiments|tracking\/runs|evaluations(?!\/intakes$)|devmetrics|development)\/[^/]+$/.test(path);
        const sel = NO_SELECTION.test(path) || byId ? [null, null] : [params.get("project"), params.get("model")];
        const found = r.answers[key(path, sel[0] ?? null, sel[1] ?? null)];
        if (found === undefined) throw new Error(`a request the recording does not have: ${call.url}`);
        return json(found.status, found.body);
      },
    },
  );
}

const world: Routes = recorded === null ? linkWorldScoped() : recordedRoutes(recorded);
const screens = NAV.map((n) => n.path);
const withProject = (project: string) => screens.map((p) => `${p}?project=${project}`);
const firstProject = recorded?.selections.find((s) => s.project !== null && s.model === null)?.project ?? "anomaly_demo";

describe("the link crawl", () => {
  it("follows every link of every screen and each one leads to a screen that exists and answers", async () => {
    const report = await crawl(world, screens);
    // written first, so that a failing run says what it found (the integration test reads it)
    if (out !== undefined) {
      writeFileSync(
        out,
        JSON.stringify({ mode: recorded === null ? "fixtures" : "recorded", pages: report.pages, followed: followed(report.links), problems: report.problems }),
        "utf-8",
      );
    }
    expect(report.problems).toEqual([]);
    expect(report.pages.length).toBeGreaterThan(screens.length + 5);
    const kinds = new Set(report.links.map((l) => l.kind).filter((k) => k !== null));
    // every kind of resource is linked from some screen, and every detail screen was reached by a link
    expect([...kinds].sort()).toEqual(expect.arrayContaining(["candidate", "case", "job", "permit", "release"]));
    if (recorded === null) expect([...kinds].sort()).toEqual([...KINDS].sort());
    const detail = new Set(report.pages.map((p) => PATTERNS.find((pattern) => matchPath(pattern, p.split("?")[0] ?? "") !== null)));
    for (const pattern of PATTERNS.filter((p) => p.includes(":"))) {
      if (recorded === null || ["/models/:digest", "/cases/:case"].includes(pattern)) expect(detail.has(pattern), pattern).toBe(true);
    }
  }, 240_000);

  it("keeps the Project of the address on every link to a detail, and a model link names its own case", async () => {
    const project = firstProject;
    const report = await crawl(world, withProject(project));
    expect(report.problems).toEqual([]);
    const details = report.links.filter((l) => l.api !== null && l.from.includes(`project=${project}`));
    expect(details.length).toBeGreaterThan(5);
    for (const l of details) expect(l.href, `${l.from} -> ${l.href}`).toContain(`project=${project}`);
    const models = report.links.filter((l) => l.kind === "model");
    for (const l of models) expect(l.href).toMatch(/^\/models\?project=[a-z]+_demo&model=[a-z0-9-]+$/);
  }, 240_000);

  it("every link is one of the kinds the console builds: the navigation, a resource, a list, a chart node", async () => {
    const report = await crawl(world, ["/cases", "/release", "/pipelines"]);
    expect(report.problems.filter((p) => p.includes("a link of no known kind"))).toEqual([]);
  }, 120_000);
});

describe("the checker is not blind", () => {
  it.each([
    ["/nowhere", "no screen has this address"],
    ["/cases", ""],
    ["/cases/anomaly_demo", ""],
    ["/models/sha256:abc", ""],
    ["//evil.example/x", "not an address of this console"],
    ["https://evil.example/x", "not an address of this console"],
    ["javascript:alert(1)", "not an address of this console"],
    ["/cases/anomaly_demo extra", "not an address of this console"],
    ["/jobs", "no screen has this address"],
    ["/cases?x=javascript:alert(1)", ""],
  ])("the address %s", (href, problem) => {
    const found = addressProblems(href);
    if (problem === "") expect(found).toEqual([]);
    else expect(found.join(" ")).toContain(problem);
  });

  it("a link whose target answers 404 FAILS the crawl", async () => {
    // the release list names a release that no detail route answers for
    const broken: Routes = {
      ...world,
      "GET /api/releases": (() => json(200, releases({ items: [releaseRow(`rel-${"c".repeat(64)}`)] }))),
    };
    if (recorded !== null) return; // the recorded world is the backend's: it is broken by editing the recording (see the integration test)
    const report = await crawl(broken, ["/release"]);
    expect(report.problems.length).toBeGreaterThan(0);
    expect(report.problems.join("\n")).toContain(`rel-${"c".repeat(64)}`);
  }, 120_000);

  it("a detail route that says 404 for a linked id FAILS the crawl with the not-found panel named", async () => {
    if (recorded !== null) return;
    const broken: Routes = {
      ...world,
      [`GET /api/releases/${REL_B}`]: () => json(404, { error: "not_found", reasons: ["no such release"] }),
    };
    const report = await crawl(broken, ["/release"]);
    expect(report.problems.some((p) => p.includes("not_found") && p.includes(REL_B.slice(0, 12)))).toBe(true);
    expect(REL_A).not.toBe(REL_B);
  }, 120_000);

  it("a value that is not a link must give its reason", async () => {
    if (recorded !== null) return;
    cleanup();
    const { fetch } = scriptedFetch({ ...world, "GET /api/releases": (() => json(200, releases({ items: [releaseRow("rel-1")] }))) });
    renderApp(createApiClient(fetch), "/release");
    await arrived("/release");
    const plain = [...document.querySelectorAll("[data-resource-link='no']")].find((el) => el.getAttribute("data-resource-kind") === "release");
    expect(plain?.textContent).toContain("rel-1");
    expect(plain?.querySelector("[data-resource-reason]")?.textContent).toContain("not shaped like a release id");
    expect(plain?.closest("a")).toBeNull();
  }, 120_000);
});
