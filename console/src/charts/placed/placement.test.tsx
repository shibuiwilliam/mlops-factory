/// <reference types="node" />
/**
 * Y17: the charts on the screens. Every placed screen is rendered (from the fixtures of `placedFixtures.ts`, or, when
 * `Y17_LIVE_FIXTURES` names a file, from the answers of the REAL backend that `tests/integration/test_y17_chart_placement.py`
 * recorded under several Project and Model selections) and checked for what the task promises:
 *  - S1: each screen has the chart(s) of `PLACEMENT`, and each one switches to its table (the toggle);
 *  - S2: the values of a chart are the values of the API answer AND of the table of the same screen (no second aggregation),
 *    and a value that was not measured is a gap (no bar, no point, no fill), never a 0;
 *  - S3: where a screen has no series, the chart says so and draws nothing (no trend from one point, no dev metric made up).
 */
import { readFileSync, writeFileSync } from "node:fs";
import { cleanup, fireEvent, screen, waitFor } from "@testing-library/react";
import { matchPath } from "react-router";
import { afterAll, describe, expect, it } from "vitest";
import type { Measure, Row } from "../../api/client";
import { STATE_LABEL, measuredNumber } from "../../components/measure";
import { formatNumber } from "../../format";
import { GLOSSARY } from "../../glossary";
import { VIEW_ROUTES } from "../../routes";
import { ME, createApiClient, json, renderApp, scriptedFetch, settle, type Call, type Handler } from "../../testing";
import { DIGEST_A, REL_A, REQUEST_A, WORKFLOW_ID, type Routes } from "../../testFixtures";
import { NO_CHART_FOR, NOT_CHARTED, PLACEMENT } from "../placement";
import { t } from "../testT";
import { MAX_CHARTS, MAX_METERS } from "./common";
import { MAX_LINEAGE_RELEASES } from "./Lineage";
import { MAX_TIMELINE } from "./Routes";
import { richWorld } from "./placedFixtures";

interface Recorded {
  readonly answers: Record<string, { status: number; body: unknown }>;
  readonly selections: readonly { project: string | null; model: string | null }[];
}
const file = process.env["Y17_LIVE_FIXTURES"];
const outFile = process.env["Y17_OUT"];
const recorded: Recorded | null = file === undefined || file === "" ? null : (JSON.parse(readFileSync(file, "utf-8")) as Recorded);

const NO_SELECTION = /^\/api\/(?:kill-switch|me|csrf|health)$/;
const BY_ID = /^\/api\/(?:cases|releases|permits|pipelines|experiments|jobs|candidates|devmetrics|evaluations(?!\/intakes$)|development)\/[^/]+$/;
const key = (path: string, project: string | null, model: string | null) => `GET ${path}|${project ?? ""}|${model ?? ""}`;

function recordedRoutes(r: Recorded): Routes {
  return new Proxy(
    {},
    {
      has: () => true,
      get: (_target, name) => (call: Call) => {
        if (typeof name !== "string") throw new Error("not a route");
        const [path = "", query = ""] = call.url.split("?");
        const params = new URLSearchParams(query);
        const sel = NO_SELECTION.test(path) || BY_ID.test(path) ? [null, null] : [params.get("project"), params.get("model")];
        const found = r.answers[key(path, sel[0] ?? null, sel[1] ?? null)];
        if (found === undefined) throw new Error(`a request the recording does not have: ${call.url}`);
        return json(found.status, found.body);
      },
    },
  );
}

const world: Routes = recorded === null ? { ...richWorld(), "GET /api/me": () => json(200, ME) } : recordedRoutes(recorded);

// ----------------------------------------------------------------------------- the pages

/** The addresses to open: the screens (a detail needs an id that the world has). */
function pagesOf(): string[] {
  if (recorded === null) {
    return [
      "/", "/cases", "/cases/anomaly_demo", `/models/${DIGEST_A}`, "/release", `/releases/${REL_A}`, "/pipelines", `/pipelines/${WORKFLOW_ID}`, "/search",
      `/experiments/${REQUEST_A}`, "/monitoring", "/ledger", "/development", "/async-jobs", "/inference", "/models", "/operations",
      `/development/exploop-${REQUEST_A}-1`,
    ];
  }
  const keys = Object.keys(recorded.answers).filter((k) => recorded.answers[k]?.status === 200);
  const first = (rx: RegExp) => keys.map((k) => rx.exec(k)?.[1]).find((v) => v !== undefined);
  const ids = {
    candidate: first(/^GET \/api\/candidates\/(sha256:[0-9a-f]{64})\|/),
    release: first(/^GET \/api\/releases\/(rel-[0-9a-f]{64})\|/),
    workflow: first(/^GET \/api\/pipelines\/(pipeline-[a-z]+(?:_demo)?-[0-9-]+)\|/),
    request: first(/^GET \/api\/experiments\/([a-z0-9-]+)\|/),
    loop: first(/^GET \/api\/development\/(exploop-[a-z0-9-]+)\|/),
  };
  return [
    "/", "/cases", "/cases/anomaly_demo", ...(ids.candidate === undefined ? [] : [`/models/${ids.candidate}`]), "/release",
    ...(ids.release === undefined ? [] : [`/releases/${ids.release}`]), "/pipelines", ...(ids.workflow === undefined ? [] : [`/pipelines/${ids.workflow}`]),
    "/search", ...(ids.request === undefined ? [] : [`/experiments/${ids.request}`]), "/monitoring", "/ledger", "/development", "/async-jobs", "/inference", "/models", "/operations",
    ...(ids.loop === undefined ? [] : [`/development/${ids.loop}`]),
  ];
}

const PATTERNS = VIEW_ROUTES.map((r) => r.path);
const patternOf = (url: string): string => PATTERNS.find((p) => matchPath(p, url.split("?")[0] ?? "") !== null) ?? "";
/** The name of the view component of a screen's address (what `PLACEMENT` and `NOT_CHARTED` call a screen). */
const viewOf = (pattern: string): string => VIEW_ROUTES.find((r) => r.path === pattern)?.View.name ?? "";
const selectionOf = (url: string): { project: string | null; model: string | null } => {
  const q = new URLSearchParams(url.split("?")[1] ?? "");
  return { project: q.get("project"), model: q.get("model") };
};

async function open(url: string, routes: Routes = world, polling?: { defaultMs: number; killSwitchMs: number }) {
  const { fetch } = scriptedFetch(routes);
  const rendered = renderApp(createApiClient(fetch), url, polling);
  await screen.findByRole("main", { name: "View" });
  const quiet = () => {
    expect(document.body.textContent).not.toMatch(/Loading|Reading the|reading…/);
  };
  await waitFor(quiet, { timeout: 30_000 });
  await settle(40);
  await waitFor(quiet, { timeout: 30_000 });
  return rendered;
}

/** An answer of the world, as the screen at `url` reads it (the selection of the address, or none for a detail). */
async function answer<T>(path: string, url: string): Promise<T> {
  const sel = selectionOf(url);
  const query = NO_SELECTION.test(path) || BY_ID.test(path) ? "" : `?limit=50&offset=0${sel.project === null ? "" : `&project=${sel.project}`}${sel.model === null ? "" : `&model=${sel.model}`}`;
  const handler = world[`GET ${path}`] as Handler;
  const call: Call = { url: `${path}${query}`, method: "GET", headers: {}, body: null, credentials: undefined };
  return (await (await handler(call)).json()) as T;
}

// ----------------------------------------------------------------------------- reading a page

const norm = (s: string | null | undefined) => (s ?? "").replace(/\s+/g, " ").trim();
const token = (s: string) => norm(s).split(" ")[0] ?? "";
const placed = (marker: string): HTMLElement[] => [...document.querySelectorAll<HTMLElement>(`[data-placed="${marker}"]`)];
const figures = (root: ParentNode = document): HTMLElement[] => [...root.querySelectorAll<HTMLElement>("figure.chart[data-chart]")];

/** Switch every chart to its table (the toggle), once. */
function showTables(root: ParentNode = document): void {
  for (const f of figures(root)) {
    if (f.getAttribute("data-empty") === "true") continue;
    const button = f.querySelector<HTMLButtonElement>("button.chart-toggle");
    if (button !== null && f.getAttribute("data-view") === "chart") fireEvent.click(button);
  }
}

interface Cell {
  readonly kind: "value" | "gap";
  readonly text: string;
}
/** The cell of a chart's table for a key (its value, or the gap words), or null when the table has no such key. */
function cellOf(root: ParentNode, k: string): Cell | null {
  for (const el of root.querySelectorAll("[data-table-value], [data-table-gap]")) {
    const v = el.getAttribute("data-table-value");
    if (v !== null && v === k) return { kind: "value", text: norm(el.textContent) };
    const g = el.getAttribute("data-table-gap");
    if (g !== null && g === k) return { kind: "gap", text: norm(el.textContent) };
  }
  return null;
}

/** The chart's cell and the API measure agree: the same number, or a gap that names the same state. */
function agree(problems: string[], label: string, cell: Cell | null, measure: Measure | null | undefined): void {
  if (cell === null) {
    problems.push(`${label}: the chart has no cell`);
    return;
  }
  const number = measure === null || measure === undefined ? null : measuredNumber(measure);
  if (number !== null) {
    if (cell.kind !== "value") problems.push(`${label}: a measured ${String(number)} is drawn as a gap (${cell.text})`);
    else if (token(cell.text) !== token(formatNumber(number))) problems.push(`${label}: the chart says ${cell.text}, the API ${formatNumber(number)}`);
    return;
  }
  if (cell.kind !== "gap") {
    problems.push(`${label}: not a number in the API, but the chart has a value (${cell.text})`);
    return;
  }
  if (measure !== null && measure !== undefined && measure.state !== "measured" && !cell.text.includes(STATE_LABEL[measure.state])) {
    problems.push(`${label}: the gap says ${cell.text}, the API ${measure.state}`);
  }
}

const measureIn = (r: Row, metric: string): Measure | null => r.values.find((v) => v.metric === metric) ?? null;

/** The measure the screen's own table prints for a metric inside `scope`. */
function printed(scope: ParentNode | null, metric: string): { state: string; text: string } | null {
  const el = scope?.querySelector(`.measure[data-metric="${metric}"]`) ?? null;
  if (el === null) return null;
  return { state: el.getAttribute("data-state") ?? "", text: norm(el.querySelector(".measure-value")?.textContent ?? "") };
}
function agreeWithTable(problems: string[], label: string, cell: Cell | null, shown: { state: string; text: string } | null): void {
  if (shown === null) return; // the screen's table does not print this metric (the API check above covers it)
  if (cell === null) {
    problems.push(`${label}: the chart has no cell`);
    return;
  }
  if (shown.state === "measured") {
    if (cell.kind !== "value" || token(cell.text) !== token(shown.text)) problems.push(`${label}: the chart ${cell.text}, the table ${shown.text}`);
  } else if (cell.kind !== "gap") problems.push(`${label}: the table says ${shown.state}, the chart has ${cell.text}`);
}

// ----------------------------------------------------------------------------- the parity of each chart

/** What one page's checks collect: the problems found, and how many values were compared (a run that compares none proves nothing). */
class Ctx {
  checked = 0;
  readonly problems: string[] = [];
  constructor(readonly url: string) {}
  /** Count one comparison and give the list the problem goes into. */
  ok(): string[] {
    this.checked += 1;
    return this.problems;
  }
}

type BudgetAnswer = { items: Row[] };
type OverviewAnswer = { jobs: Row[] };
type JobsAnswer = { aggregates: Row[] };
type CasesAnswer = { items: { case: string; candidate_count: Measure }[] };
type StageItemA = { stage: string; wall_seconds: Measure };
type WorkflowA = { workflow_id: string; integrity: string; stages: StageItemA[] };
type Trial = { dev_value: Measure; status: string };
type SearchA = { loop_id: string; integrity: string; trials: Trial[] };
type LoopA = { loop_id: string; kind: string; trials: Measure; fixes: Measure; status: string; updated_at?: string | null };

const STATES = ["waiting", "running", "succeeded", "failed", "lost"] as const;
const BAR_KEYS = ["jobs", ...STATES] as const;

async function checkBudget(ctx: Ctx, wrappers: HTMLElement[]): Promise<void> {
  const data = await answer<BudgetAnswer>("/api/ledger/budget", ctx.url);
  const wrapper = wrappers[0];
  if (wrapper === undefined) return;
  const metered = data.items.filter((r) => measureIn(r, "committed") !== null);
  const drawn = metered.slice(0, MAX_METERS);
  if (metered.length > drawn.length && wrapper.querySelector("[data-chart-cap]") === null) ctx.problems.push(`${ctx.url}: the cap on the meters is not said`);
  for (const r of metered.slice(MAX_METERS)) {
    if (cellOf(wrapper, `${r.id}:used`) !== null) ctx.problems.push(`${ctx.url}: ${r.id} is beyond the cap and is drawn`);
  }
  for (const r of drawn) {
    const used = measureIn(r, "committed");
    const limit = measureIn(r, "limit");
    const held = measureIn(r, "held") ?? ({ metric: "held", state: "not_measured", reason: "not_recorded", unit: "x", simulated: false, estimated: false, source_ids: [] });
    // what is held counts against the limit as much as what is committed: both are drawn
    agree(ctx.ok(), `${ctx.url} budget ${r.id} held`, cellOf(wrapper, `${r.id}:held`), held);
    agreeWithTable(ctx.problems, `${ctx.url} budget ${r.id} held (table)`, cellOf(wrapper, `${r.id}:held`), printed(document.querySelector(`tr[data-row-id="${r.id}"]`), "held"));
    agree(ctx.ok(), `${ctx.url} budget ${r.id} used`, cellOf(wrapper, `${r.id}:used`), used);
    // a row with no limit has a limit that is a gap (not recorded), never a 0
    agree(ctx.ok(), `${ctx.url} budget ${r.id} limit`, cellOf(wrapper, `${r.id}:limit`), limit ?? { metric: "limit", state: "not_measured", reason: "not_recorded", unit: "x", simulated: false, estimated: false, source_ids: [] });
    const tr = document.querySelector(`tr[data-row-id="${r.id}"]`);
    agreeWithTable(ctx.problems, `${ctx.url} budget ${r.id} used (table)`, cellOf(wrapper, `${r.id}:used`), printed(tr, "committed"));
    agreeWithTable(ctx.problems, `${ctx.url} budget ${r.id} limit (table)`, cellOf(wrapper, `${r.id}:limit`), printed(tr, "limit"));
  }
  // a row with no committed value is not a meter (and is not drawn as a zero)
  for (const r of data.items.filter((x) => measureIn(x, "committed") === null)) {
    if (cellOf(wrapper, `${r.id}:used`) !== null) ctx.problems.push(`${ctx.url}: row ${r.id} has no committed value but the meter has a cell`);
  }
}

async function checkJobStates(ctx: Ctx, wrappers: HTMLElement[]): Promise<void> {
  const rows = ctx.url.startsWith("/ledger") ? (await answer<JobsAnswer>("/api/ledger/jobs", ctx.url)).aggregates : (await answer<OverviewAnswer>("/api/overview", ctx.url)).jobs;
  const shown = rows.slice(0, MAX_CHARTS);
  const root = wrappers[0];
  if (root === undefined) return;
  for (const r of shown) {
    const wrapper = root.querySelector<HTMLElement>(`[data-placed-row="${r.id}"]`);
    if (wrapper === null) {
      ctx.problems.push(`${ctx.url}: no chart for the queue row ${r.id}`);
      continue;
    }
    // the five states are not a partition of the total: the chart says so in words and derives no figure from them
    const note = wrapper.querySelector("[data-chart-states-note]");
    if (note === null) ctx.problems.push(`${ctx.url}: queue row ${r.id} does not say its bars need not add up to the total`);
    else {
      ctx.checked += 1;
      if (/\d/.test(norm(note.textContent))) ctx.problems.push(`${ctx.url}: queue row ${r.id}: the note states a number the API does not give`);
    }
    if (wrapper.querySelector("[data-not-in-bars]") !== null) ctx.problems.push(`${ctx.url}: queue row ${r.id}: a derived "jobs not in the bars" figure is drawn`);
    for (const state of BAR_KEYS) {
      const measure = measureIn(r, state) ?? ({ metric: state, state: "not_measured", reason: "not_recorded", unit: "count", simulated: false, estimated: false, source_ids: [] });
      agree(ctx.ok(), `${ctx.url} jobs ${r.id} ${state}`, cellOf(wrapper, state), measure);
      agreeWithTable(ctx.problems, `${ctx.url} jobs ${r.id} ${state} (table)`, cellOf(wrapper, state), printed(document.querySelector(`tr[data-row-id="${r.id}"]`), state));
    }
  }
  if (rows.length > shown.length && root.querySelector("[data-chart-cap]") === null) ctx.problems.push(`${ctx.url}: the cap on queue charts is not said`);
}

async function checkCases(ctx: Ctx, wrappers: HTMLElement[]): Promise<void> {
  const data = await answer<CasesAnswer>("/api/cases", ctx.url);
  const wrapper = wrappers[0];
  if (wrapper === undefined) return;
  for (const item of data.items) {
    agree(ctx.ok(), `${ctx.url} candidates of ${item.case}`, cellOf(wrapper, item.case), item.candidate_count);
    agreeWithTable(ctx.problems, `${ctx.url} candidates of ${item.case} (table)`, cellOf(wrapper, item.case), printed(document.querySelector(`article[data-case="${item.case}"]`), "candidate_count"));
  }
}

function checkStages(ctx: Ctx, wrapper: HTMLElement, stages: StageItemA[], table: Element | null): void {
  for (const s of stages) {
    agree(ctx.ok(), `${ctx.url} stage ${s.stage} time`, cellOf(wrapper, `${s.stage}:seconds`), s.wall_seconds);
    if (table !== null) {
      agreeWithTable(ctx.problems, `${ctx.url} stage ${s.stage} time (table)`, cellOf(wrapper, `${s.stage}:seconds`), printed(table.querySelector(`tr[data-stage="${s.stage}"]`), "wall_seconds"));
    }
  }
}

async function checkStageFlow(ctx: Ctx, wrappers: HTMLElement[]): Promise<void> {
  const pattern = patternOf(ctx.url);
  const items: WorkflowA[] =
    pattern === "/pipelines/:workflow"
      ? [(await answer<{ item: WorkflowA }>(`/api/pipelines/${ctx.url.split("/")[2]?.split("?")[0] ?? ""}`, ctx.url)).item]
      : ((await answer<{ items: WorkflowA[] | null }>("/api/pipelines", ctx.url)).items ?? []);
  for (const w of items.filter((x) => x.integrity === "ok")) {
    const wrapper = wrappers.find((el) => el.getAttribute("data-workflow") === w.workflow_id);
    if (wrapper === undefined) {
      ctx.problems.push(`${ctx.url}: no stage chart for ${w.workflow_id}`);
      continue;
    }
    checkStages(ctx, wrapper, w.stages, document.querySelector(`table[data-workflow="${w.workflow_id}"]`));
  }
}

async function checkCaseStages(ctx: Ctx, wrappers: HTMLElement[]): Promise<void> {
  const detail = await answer<{ workflows: WorkflowA[] | null }>(`/api/cases/${ctx.url.split("/")[2]?.split("?")[0] ?? ""}`, ctx.url);
  const newest = detail.workflows?.[0];
  const wrapper = wrappers[0];
  if (newest === undefined || wrapper === undefined) return;
  checkStages(ctx, wrapper, newest.stages, null);
}

/** The searches the screen at `url` shows: the list, the request's, or the one of a loop. */
async function searchesOf(url: string): Promise<SearchA[]> {
  const id = url.split("/")[2]?.split("?")[0] ?? "";
  if (patternOf(url) === "/experiments/:request") return (await answer<{ searches: SearchA[] }>(`/api/experiments/${id}`, url)).searches;
  if (patternOf(url) === "/development/:loop") {
    const one = (await answer<{ search: SearchA | null }>(`/api/development/${id}`, url)).search;
    return one === null ? [] : [one];
  }
  return (await answer<{ items: SearchA[] | null }>("/api/tuning", url)).items ?? [];
}

/** The trials of one loop, on its own screen: the chart's number is the API's and the one the screen prints. */
async function checkLoopTrials(ctx: Ctx, wrappers: HTMLElement[]): Promise<void> {
  const detail = await answer<{ summary: LoopA }>(`/api/development/${ctx.url.split("/")[2]?.split("?")[0] ?? ""}`, ctx.url);
  const root = wrappers[0];
  if (root === undefined) return;
  agree(ctx.ok(), `${ctx.url} trials`, cellOf(root, detail.summary.loop_id), detail.summary.trials);
  agreeWithTable(ctx.problems, `${ctx.url} trials (facts)`, cellOf(root, detail.summary.loop_id), printed(document.querySelector("[data-loop-counts]"), "trials"));
}

async function checkTrend(ctx: Ctx, wrappers: HTMLElement[]): Promise<void> {
  const searches = await searchesOf(ctx.url);
  for (const s of searches.filter((x) => x.integrity === "ok")) {
    const wrapper = wrappers.find((el) => el.getAttribute("data-search") === s.loop_id);
    if (wrapper === undefined) {
      ctx.problems.push(`${ctx.url}: no trend for ${s.loop_id}`);
      continue;
    }
    const drawn = s.trials.filter((t) => t.status === "complete" && measuredNumber(t.dev_value) !== null).length;
    if (drawn < 2) {
      // one point (or none) is not a trend: nothing is connected, and the frame says why
      if (wrapper.querySelector("[data-line-run]") !== null) ctx.problems.push(`${ctx.url}: ${s.loop_id} draws a line from ${String(drawn)} point(s)`);
      if (s.trials.length > 0 && wrapper.querySelector("[data-chart-not-drawn]") === null) ctx.problems.push(`${ctx.url}: ${s.loop_id} does not say it is not a trend`);
      continue;
    }
    if (wrapper.querySelector('[data-optimistic="true"]') === null) ctx.problems.push(`${ctx.url}: ${s.loop_id} is not marked optimistic`);
    const card = document.querySelector(`[data-search="${s.loop_id}"]:not([data-placed])`);
    s.trials.forEach((t, i) => {
      // a trial that did not complete has no dev value to draw, whatever its measure says
      const measure: Measure | null = t.status === "complete" ? t.dev_value : { ...t.dev_value, state: "not_measured" };
      agree(ctx.ok(), `${ctx.url} ${s.loop_id} trial ${String(i)}`, cellOf(wrapper, `trial-${String(i)}`), measure);
      const row = card?.querySelectorAll("tr[data-trial]")[i] ?? null;
      if (t.status === "complete") agreeWithTable(ctx.problems, `${ctx.url} ${s.loop_id} trial ${String(i)} (table)`, cellOf(wrapper, `trial-${String(i)}`), printed(row, "dev_objective_value"));
    });
  }
}

/** The chart of a paged list says it covers this page only, with the page's rows and the ANSWER's total (never the page's). */
function checkPageNote(ctx: Ctx, root: HTMLElement, onPage: number, total: Measure): void {
  const note = root.querySelector("[data-chart-page]");
  ctx.checked += 1;
  if (note === null) {
    ctx.problems.push(`${ctx.url}: the chart does not say it covers one page only`);
    return;
  }
  const n = measuredNumber(total);
  const words = norm(note.textContent);
  if (!words.includes(`${formatNumber(onPage)} rows of ${n === null ? "an unmeasured total" : formatNumber(n)} in all`) && !words.includes(`${formatNumber(onPage)} loops of ${n === null ? "an unmeasured total" : formatNumber(n)} in all`) && !words.includes(`${formatNumber(onPage)} groups of ${n === null ? "an unmeasured total" : formatNumber(n)} in all`)) {
    ctx.problems.push(`${ctx.url}: the page note says "${words}", the page has ${String(onPage)} and the answer ${String(n)} in all`);
  }
}

async function checkDrift(ctx: Ctx, wrappers: HTMLElement[]): Promise<void> {
  const answered = await answer<{ items: Row[] | null; total: Measure }>("/api/drift", ctx.url);
  const rows = answered.items ?? [];
  const root = wrappers[0];
  if (root === undefined) return;
  checkPageNote(ctx, root, rows.length, answered.total);
  const signals = ["verdict", "quality_signal", "input_signal", "prediction_signal", "label_prior_signal", "concept_signal", "operational_signal"];
  const reports = rows.filter((r) => signals.some((m) => measureIn(r, m)?.state === "measured"));
  for (const r of reports.slice(0, MAX_CHARTS)) {
    const withN = signals.filter((x) => typeof measureIn(r, x)?.n === "number");
    const withoutN = signals.filter((x) => measureIn(r, x) !== null && typeof measureIn(r, x)?.n !== "number");
    const wrapper = root.querySelector<HTMLElement>(`[data-placed-row="${r.id}"]`);
    if (withN.length === 0) {
      if (wrapper !== null) ctx.problems.push(`${ctx.url}: a drift chart for ${r.id}, which records no window size`);
      continue;
    }
    if (wrapper === null) {
      ctx.problems.push(`${ctx.url}: no drift chart for ${r.id}`);
      continue;
    }
    for (const m of withN) {
      const n = measureIn(r, m)?.n;
      const asN: Measure = { metric: m, state: "measured", value: typeof n === "number" ? n : 0, unit: "rows", simulated: false, estimated: false, source_ids: [] };
      agree(ctx.ok(), `${ctx.url} drift ${r.id} ${m}`, cellOf(wrapper, m), asN);
      const shown = document.querySelector(`tr[data-row-id="${r.id}"] .measure[data-metric="${m}"] .measure-n`);
      if (shown !== null && typeof n === "number" && !norm(shown.textContent).includes(formatNumber(n))) ctx.problems.push(`${ctx.url}: drift ${r.id} ${m}: the table says ${norm(shown.textContent)}, the chart ${formatNumber(n)}`);
    }
    // a signal with no window size is not a bar (neither a number nor a gap column): it is listed, with its word
    for (const m of withoutN) {
      ctx.checked += 1;
      if (cellOf(wrapper, m) !== null) ctx.problems.push(`${ctx.url}: drift ${r.id} ${m} has no window size but is drawn`);
      if (!norm(root.textContent).includes(m.replaceAll("_", " "))) ctx.problems.push(`${ctx.url}: drift ${r.id} ${m} has no window size and is not listed`);
    }
  }
  for (const r of rows.filter((x) => !reports.includes(x))) {
    if (root.querySelector(`[data-placed-row="${r.id}"]`) !== null) ctx.problems.push(`${ctx.url}: a drift chart for ${r.id}, which has no report`);
  }
}

async function checkLoopCounters(ctx: Ctx, wrappers: HTMLElement[]): Promise<void> {
  const answered = await answer<{ items: LoopA[] | null; total: Measure }>("/api/development", ctx.url);
  const items = answered.items ?? [];
  const root = wrappers[0];
  if (root === undefined) return;
  checkPageNote(ctx, root, items.length, answered.total);
  for (const [kind, field] of [["experiment", "trials"], ["development", "fixes"]] as const) {
    for (const l of items.filter((x) => x.kind === kind).slice(0, MAX_CHARTS)) {
      agree(ctx.ok(), `${ctx.url} ${kind} loop ${l.loop_id} ${field}`, cellOf(root, l.loop_id), l[field]);
      const tr = [...document.querySelectorAll(`tr[data-loop-kind="${kind}"]`)].find((el) => el.querySelector("th")?.textContent.includes(l.loop_id) === true) ?? null;
      agreeWithTable(ctx.problems, `${ctx.url} loop ${l.loop_id} (table)`, cellOf(root, l.loop_id), printed(tr, field));
    }
  }
}

async function checkAsync(ctx: Ctx, wrappers: HTMLElement[]): Promise<void> {
  const data = await answer<{ status_counts: { status: string; count: Measure }[] | null }>("/api/async-jobs", ctx.url);
  const wrapper = wrappers[0];
  if (wrapper === undefined) return;
  if (data.status_counts === null) {
    if (wrapper.querySelector("[data-chart-empty]") === null) ctx.problems.push(`${ctx.url}: no store, and the chart does not say so`);
    return;
  }
  const list = document.querySelector("[data-status-counts]");
  for (const c of data.status_counts) {
    agree(ctx.ok(), `${ctx.url} async ${c.status}`, cellOf(wrapper, c.status), c.count);
    const li = [...(list?.querySelectorAll("li") ?? [])].find((el) => norm(el.textContent).startsWith(c.status)) ?? null;
    agreeWithTable(ctx.problems, `${ctx.url} async ${c.status} (table)`, cellOf(wrapper, c.status), printed(li, "job_count"));
  }
}

async function checkInference(ctx: Ctx, wrappers: HTMLElement[]): Promise<void> {
  const answered = await answer<{ items: Row[] | null; total: Measure }>("/api/inference", ctx.url);
  const rows = answered.items ?? [];
  const root = wrappers[0];
  if (root === undefined) return;
  checkPageNote(ctx, root, rows.length, answered.total);
  // the latency covers the answered requests only, and the chart says so (and the n of those requests names each bar)
  if (!norm(root.textContent).includes("status ok")) ctx.problems.push(`${ctx.url}: the latency chart does not say it covers answered requests only`);
  const withLatency = rows.filter((r) => measureIn(r, "inference_latency_p50") !== null || measureIn(r, "inference_latency_p95") !== null);
  for (const r of withLatency.slice(0, MAX_CHARTS)) {
    const wrapper = root.querySelector<HTMLElement>(`[data-placed-row="${r.id}"]`);
    if (wrapper === null) {
      ctx.problems.push(`${ctx.url}: no latency chart for ${r.id}`);
      continue;
    }
    for (const m of ["inference_latency_p50", "inference_latency_p95"]) {
      const measure = measureIn(r, m) ?? ({ metric: m, state: "not_measured", reason: "not_recorded", unit: "ms", simulated: false, estimated: false, source_ids: [] });
      agree(ctx.ok(), `${ctx.url} latency ${r.id} ${m}`, cellOf(wrapper, m), measure);
      agreeWithTable(ctx.problems, `${ctx.url} latency ${r.id} ${m} (table)`, cellOf(wrapper, m), printed(document.querySelector(`tr[data-row-id="${r.id}"]`), m));
    }
  }
  for (const r of rows.filter((x) => !withLatency.includes(x))) {
    if (root.querySelector(`[data-placed-row="${r.id}"]`) !== null) ctx.problems.push(`${ctx.url}: a latency chart for ${r.id}, which carries no latency`);
  }
}

interface GroupAnswer {
  readonly store: string;
  readonly total: Measure;
  readonly items: readonly { readonly id: string; readonly latency_p50: Measure; readonly latency_p95: Measure }[] | null;
}

async function checkInferenceGroups(ctx: Ctx, wrappers: HTMLElement[]): Promise<void> {
  for (const root of wrappers) {
    const by = root.closest("[data-panel]")?.getAttribute("data-panel")?.replace("inference-by-", "") ?? "";
    const answered = await answer<GroupAnswer>(`/api/inference/by-${by}`, ctx.url);
    const groups = answered.items ?? [];
    checkPageNote(ctx, root, groups.length, answered.total);
    if (!norm(root.textContent).includes("status ok")) ctx.problems.push(`${ctx.url}: the ${by} latency chart does not say it covers answered requests only`);
    const timed = groups.filter((g) => measuredNumber(g.latency_p50) !== null || measuredNumber(g.latency_p95) !== null);
    if (timed.length === 0 && root.querySelector("[data-chart-empty], [data-chart-not-drawn]") === null) ctx.problems.push(`${ctx.url}: no latency in the ${by} groups, and the chart does not say why it draws nothing`);
    for (const g of timed.slice(0, MAX_CHARTS)) {
      const wrapper = root.querySelector<HTMLElement>(`[data-placed-row="${g.id}"]`);
      if (wrapper === null) {
        ctx.problems.push(`${ctx.url}: no latency chart for the ${by} group ${g.id}`);
        continue;
      }
      const table = root.closest("[data-panel]")?.querySelector(`tr[data-group="${g.id}"]`) ?? null;
      for (const measure of [g.latency_p50, g.latency_p95]) {
        agree(ctx.ok(), `${ctx.url} ${by} ${g.id} ${measure.metric}`, cellOf(wrapper, measure.metric), measure);
        agreeWithTable(ctx.problems, `${ctx.url} ${by} ${g.id} ${measure.metric} (table)`, cellOf(wrapper, measure.metric), printed(table, measure.metric));
      }
    }
    for (const g of groups.filter((x) => !timed.includes(x))) {
      if (root.querySelector(`[data-placed-row="${g.id}"]`) !== null) ctx.problems.push(`${ctx.url}: a latency chart for the ${by} group ${g.id}, which has no latency`);
    }
  }
}

function slotOf(upstream: string | null | undefined): string | null {
  return upstream === "http://127.0.0.1:8101" ? "blue" : upstream === "http://127.0.0.1:8102" ? "green" : null;
}

function checkRoutes(ctx: Ctx, wrappers: HTMLElement[], rows: Row[]): void {
  const root = wrappers[0];
  if (root === undefined) return;
  const cases = [...new Set(rows.map((r) => r.dimensions["case"]))].filter((c): c is string => typeof c === "string");
  for (const name of cases) {
    const own = rows.filter((r) => r.dimensions["case"] === name);
    const current = own.find((r) => r.dimensions["role"] === "current" && (r.dimensions["release_id"] ?? "") !== "");
    const wrapper = root.querySelector<HTMLElement>(`[data-route-case="${name}"]`);
    // a retained release is a route too: under a Model selection the current row can be out of the answer while a retained one is in
    const anyRelease = own.find((r) => (r.dimensions["release_id"] ?? "") !== "");
    if (anyRelease === undefined) {
      if (wrapper !== null) ctx.problems.push(`${ctx.url}: a route diagram for ${name}, which has no route`);
      // an unreadable route document is said as such, never as "no route is published" (and the other way round)
      const kind = own.some((r) => measureIn(r, "route_generation")?.state === "refused") ? "unreadable" : "absent";
      ctx.checked += 1;
      const note = root.querySelector(`[data-route-problem="${kind}"]`);
      if (note === null || !norm(note.textContent).includes(name)) ctx.problems.push(`${ctx.url}: ${name} has a ${kind} route and the page does not say so`);
      const other = root.querySelector(`[data-route-problem="${kind === "absent" ? "unreadable" : "absent"}"]`);
      if (other !== null && norm(other.textContent).includes(name)) ctx.problems.push(`${ctx.url}: ${name} is named as ${kind === "absent" ? "unreadable" : "absent"}, but its route is ${kind}`);
      continue;
    }
    if (wrapper === null) {
      ctx.problems.push(`${ctx.url}: no route diagram for ${name}`);
      continue;
    }
    if (!own.some((r) => slotOf(r.dimensions["upstream"]) !== null)) {
      // no release of this route is on a default port: the slot cannot be told, so nothing is placed, and the frame says why
      if (wrapper.querySelector("figure[data-empty]") === null || !wrapper.textContent.includes("not a default Blue or Green port")) {
        ctx.problems.push(`${ctx.url}: ${name} has no slot that can be told, and the diagram does not say so`);
      }
      continue;
    }
    if (current === undefined) {
      ctx.checked += 1;
      if (wrapper.querySelector("[data-route-current-missing]") === null) ctx.problems.push(`${ctx.url}: ${name} has a retained release and no current row, and the page does not say the current one is not in the response`);
      if (root.querySelector('[data-route-problem="absent"]')?.textContent.includes(name) === true) ctx.problems.push(`${ctx.url}: ${name} has a route (retained) and is named as having none published`);
    }
    const generation = current === undefined ? null : measureIn(current, "route_generation");
    const cell = wrapper.querySelector('[data-table-value="route-generation"]');
    if (current !== undefined && generation !== null && measuredNumber(generation) !== null) {
      ctx.checked += 1;
      if (token(cell?.textContent ?? "") !== token(formatNumber(measuredNumber(generation) ?? 0))) ctx.problems.push(`${ctx.url}: ${name} route generation differs from the API`);
      const tr = document.querySelector(`tr[data-row-id="${current.id}"]`);
      const shown = printed(tr, "route_generation");
      if (shown !== null && token(shown.text) !== token(cell?.textContent ?? "")) ctx.problems.push(`${ctx.url}: ${name} route generation differs from the table`);
    }
    // each slot named is the slot of the default port; the others are counted, never placed; no weight is invented
    const placedSlots = new Set<string>();
    for (const r of own) {
      ctx.checked += 1;
      const slot = slotOf(r.dimensions["upstream"]);
      if (slot !== null && placedSlots.has(slot)) {
        // two releases on one port: the document records no slot, so the second is not placed, and the page says why
        if (wrapper.querySelector('[data-chart-unplaced="shared-port"]') === null) ctx.problems.push(`${ctx.url}: ${name} has two releases on one port and the page does not say it`);
        continue;
      }
      if (slot !== null) placedSlots.add(slot);
      const rowText = norm([...wrapper.querySelectorAll("tbody tr")].find((tr) => norm(tr.querySelector("th")?.textContent).toLowerCase().startsWith(slot ?? "-"))?.textContent);
      if (slot !== null && !rowText.includes(r.dimensions["role"] ?? "?")) ctx.problems.push(`${ctx.url}: ${name} ${slot} slot does not say ${String(r.dimensions["role"])}`);
    }
    if (wrapper.querySelector("[data-table-value$=':weight']") !== null) ctx.problems.push(`${ctx.url}: ${name} shows a route weight the API does not have`);
    if (!wrapper.textContent.includes("A/B experiment")) ctx.problems.push(`${ctx.url}: ${name} does not say the A/B experiment is separate`);
  }
}

async function checkTimeline(ctx: Ctx, wrappers: HTMLElement[]): Promise<void> {
  const id = ctx.url.split("/")[2]?.split("?")[0] ?? "";
  const detail = await answer<{ operations: Row[] | null }>(`/api/releases/${id}`, ctx.url);
  const wrapper = wrappers[0];
  if (wrapper === undefined) return;
  const ops = (detail.operations ?? []).slice(0, MAX_TIMELINE);
  const tables = [...wrapper.querySelectorAll("tbody tr")];
  if (tables.length !== ops.length) ctx.problems.push(`${ctx.url}: the timeline has ${String(tables.length)} steps for ${String(ops.length)} operations`);
  ops.forEach((op, i) => {
    ctx.checked += 1;
    const state = tables[i]?.querySelectorAll("td")[0]?.textContent ?? "";
    if (norm(state) !== (op.dimensions["state"] ?? "not recorded")) ctx.problems.push(`${ctx.url}: step ${String(i + 1)} says ${state}, the operation ${String(op.dimensions["state"])}`);
    // the screen's own table lists the same operation in the same place
    const rowIds = [...document.querySelectorAll('[data-panel="release-operations"] tr[data-row-id]')].map((el) => el.getAttribute("data-row-id"));
    if (rowIds[i] !== op.id) ctx.problems.push(`${ctx.url}: the order of the timeline is not the order of the table`);
    const shown = document.querySelector(`tr[data-row-id="${op.id}"] time`)?.getAttribute("data-raw");
    const at = tables[i]?.querySelector("time")?.getAttribute("data-raw") ?? null;
    if (shown !== null && shown !== undefined && at !== shown) ctx.problems.push(`${ctx.url}: step ${String(i + 1)} time ${String(at)} differs from the table ${shown}`);
  });
}

async function checkLineage(ctx: Ctx, wrappers: HTMLElement[]): Promise<void> {
  const digest = ctx.url.split("/")[2]?.split("?")[0] ?? "";
  const detail = await answer<{ item: { candidate: string; case?: string | null; model_id?: string | null }; permits: Row[] | null; releases: Row[] | null }>(`/api/candidates/${digest}`, ctx.url);
  const wrapper = wrappers[0];
  if (wrapper === undefined) return;
  const refs = [...wrapper.querySelectorAll("tbody tr")].map((tr) => norm(tr.textContent));
  const has = (ref: string) => {
    ctx.checked += 1;
    return refs.some((text) => text.includes(ref));
  };
  if (!has(detail.item.candidate)) ctx.problems.push(`${ctx.url}: the lineage does not hold the candidate`);
  // each node carries the status the records give it (a revoked permit is not drawn as a live one), or says it is not recorded
  const rowOf = (ref: string) => refs.find((text) => text.includes(ref)) ?? "";
  for (const r of (detail.permits ?? []).slice(0, MAX_LINEAGE_RELEASES)) {
    const id = r.dimensions["permit_id"] ?? "?";
    if (!has(id)) ctx.problems.push(`${ctx.url}: a permit of the candidate is not in the lineage`);
    const status = r.dimensions["status"];
    const word = status === undefined || status === null || status === "" ? "status not recorded" : status.replaceAll("_", " ");
    if (!rowOf(id).includes(word)) ctx.problems.push(`${ctx.url}: permit ${id} is ${word} in the records, and the lineage says "${rowOf(id)}"`);
  }
  for (const r of (detail.releases ?? []).slice(0, MAX_LINEAGE_RELEASES)) {
    const id = r.dimensions["release_id"] ?? "?";
    if (!has(id)) ctx.problems.push(`${ctx.url}: a release of the candidate is not in the lineage`);
    const current = r.dimensions["current"];
    const word = current === "yes" ? "record: current release" : current === "no" ? "record: not current" : "status not recorded";
    if (!rowOf(id).includes(word)) ctx.problems.push(`${ctx.url}: release ${id} is "${word}" in the records, and the lineage says "${rowOf(id)}"`);
  }
  // every node that links goes to an address of this console, by the same function the resource links use
  for (const a of wrapper.querySelectorAll<HTMLAnchorElement>("a.chart-link")) {
    if (!/^\/(?:cases|models|releases|permits)/.test(a.getAttribute("href") ?? "")) ctx.problems.push(`${ctx.url}: a lineage link to ${String(a.getAttribute("href"))}`);
  }
}

async function checkLoopsTimeline(ctx: Ctx, wrappers: HTMLElement[]): Promise<void> {
  const detail = await answer<{ loops: LoopA[] }>(`/api/experiments/${ctx.url.split("/")[2]?.split("?")[0] ?? ""}`, ctx.url);
  const wrapper = wrappers[0];
  if (wrapper === undefined) return;
  const steps = [...wrapper.querySelectorAll("tbody tr")];
  detail.loops.forEach((l, i) => {
    ctx.checked += 1;
    if (norm(steps[i]?.querySelectorAll("td")[0]?.textContent) !== l.status) ctx.problems.push(`${ctx.url}: loop ${l.loop_id} step says ${norm(steps[i]?.textContent)}, the API ${l.status}`);
  });
  if (steps.length !== detail.loops.length) ctx.problems.push(`${ctx.url}: the loop timeline has ${String(steps.length)} steps for ${String(detail.loops.length)} loops`);
}

type Checker = (ctx: Ctx, wrappers: HTMLElement[]) => void | Promise<void>;
const CHECKERS: Readonly<Record<string, Checker>> = {
  "budget-meter": checkBudget,
  "job-states": checkJobStates,
  "cases-candidates": checkCases,
  "case-stages": checkCaseStages,
  "stage-flow": checkStageFlow,
  "trial-trend": checkTrend,
  "drift-evidence": checkDrift,
  "loop-counters": checkLoopCounters,
  "async-status": checkAsync,
  "inference-latency": checkInference,
  "inference-group-latency": checkInferenceGroups,
  "route-diagrams": async (ctx, wrappers) => {
    const pattern = patternOf(ctx.url);
    const rows =
      pattern === "/releases/:release"
        ? (await answer<{ routes: Row[] }>(`/api/releases/${ctx.url.split("/")[2]?.split("?")[0] ?? ""}`, ctx.url)).routes
        : (await answer<{ routes: Row[] }>("/api/releases", ctx.url)).routes;
    checkRoutes(ctx, wrappers, rows);
  },
  "release-timeline": checkTimeline,
  "candidate-lineage": checkLineage,
  "loops-timeline": checkLoopsTimeline,
  "loop-trials": checkLoopTrials,
};

// ----------------------------------------------------------------------------- the generic checks of a page

/** Whether the screen at `url` must show the chart of `marker` (some are replaced by a sentence when the list is empty). */
async function required(marker: string, url: string): Promise<boolean> {
  if (recorded === null) return true;
  const pattern = patternOf(url);
  const id = url.split("/")[2]?.split("?")[0] ?? "";
  if (marker === "trial-trend") return (await searchesOf(url)).some((s) => s.integrity === "ok");
  if (marker === "stage-flow") {
    const list = pattern === "/pipelines/:workflow" ? [(await answer<{ item: WorkflowA }>(`/api/pipelines/${id}`, url)).item] : ((await answer<{ items: WorkflowA[] | null }>("/api/pipelines", url)).items ?? []);
    return list.some((w) => w.integrity === "ok");
  }
  if (marker === "loops-timeline") return (await answer<{ loops: LoopA[] }>(`/api/experiments/${id}`, url)).loops.length > 0;
  if (marker === "case-stages") {
    const w = (await answer<{ workflows: WorkflowA[] | null }>(`/api/cases/${id}`, url)).workflows;
    return w !== null && (w[0] === undefined || w[0].integrity === "ok");
  }
  if (marker === "job-states") {
    return url.startsWith("/ledger") ? (await answer<JobsAnswer>("/api/ledger/jobs", url)).aggregates.length > 0 : (await answer<OverviewAnswer>("/api/overview", url)).jobs.length > 0;
  }
  if (marker === "loop-counters") return ((await answer<{ items: LoopA[] | null }>("/api/development", url)).items ?? null) !== null;
  if (marker === "inference-group-latency") {
    const answered = await answer<GroupAnswer>("/api/inference/by-candidate", url);
    return answered.items !== null && (answered.items.length > 0 || measuredNumber(answered.total) === 0 || answered.store === "missing");
  }
  return true;
}

/** One cell of a chart's table: what the integration test compares, in Python, with the recorded answer of the API. */
interface CellReport {
  readonly marker: string;
  /** the row, workflow, search or case the chart is of (null: the chart is of the whole answer) */
  readonly owner: string | null;
  readonly key: string;
  readonly kind: "value" | "gap";
  readonly text: string;
}

/** A sentence of a chart that says what it does not cover (a cap, a page, a route that cannot be read ...): the integration test checks the words. */
interface NoteReport {
  readonly marker: string;
  readonly kind: string;
  readonly value: string;
  readonly owner: string | null;
  readonly text: string;
}

interface PageReport {
  readonly url: string;
  readonly markers: string[];
  readonly charts: number;
  readonly problems: string[];
  readonly checked: number;
  readonly cells: CellReport[];
  readonly notes: NoteReport[];
}

/** Open a page and check everything the task promises of its charts. */
async function inspect(url: string): Promise<PageReport> {
  cleanup();
  await open(url);
  const pattern = patternOf(url);
  const ctx = new Ctx(url);
  const problems = ctx.problems;
  const view = viewOf(pattern);
  const expected = PLACEMENT.filter((p) => p.screens.includes(view));
  const markers = [...new Set(expected.map((p) => p.marker))];
  for (const marker of markers) {
    if (placed(marker).length === 0 && (await required(marker, url))) problems.push(`${url}: the chart "${marker}" is not on the screen`);
  }
  // a screen (or a part of one) with no series SAYS so, in the words of the one record
  const whyKey = NOT_CHARTED[view] ?? NO_CHART_FOR[view];
  if (whyKey !== undefined) {
    const why = t(whyKey);
    const notes = [...document.querySelectorAll(`[data-not-charted="${view}"]`)];
    if (notes.length !== 1 || !norm(notes[0]?.textContent).includes(why)) problems.push(`${url}: ${view} does not say, in the words of the inventory, where it has no chart`);
  }
  if (view in NOT_CHARTED && figures().length > 0) problems.push(`${url}: ${view} is listed as having no chart, and has ${String(figures().length)}`);
  // every figure on the page is a placed one (a chart nobody listed is a chart nobody checked)
  for (const f of figures()) {
    if (f.closest("[data-placed]") === null) problems.push(`${url}: a chart outside the placement table: ${norm(f.querySelector("h2, h3, h4")?.textContent)}`);
  }
  // one chip beside every title, naming a term the glossary has (the optimistic note has its own)
  for (const f of figures()) {
    const row = f.querySelector(".heading-row");
    const chip = row?.querySelector("[data-info-chip]");
    const id = chip?.getAttribute("data-info-chip") ?? "";
    if (row === null || row.querySelectorAll("[data-info-chip]").length !== 1 || !id.startsWith("concept.chart_") || GLOSSARY[id] === undefined) {
      problems.push(`${url}: a chart title without exactly one chip of its own: ${norm(row?.textContent)} [${id}]`);
    }
  }
  const before = figures().length;
  // a trend of dev values carries the optimistic tag INSIDE its picture too (a copy of the picture alone still says it)
  for (const w of placed("trial-trend")) {
    const f = w.querySelector("figure.chart");
    if (f !== null && f.getAttribute("data-empty") !== "true" && f.querySelector("[data-optimistic-tag]") === null) problems.push(`${url}: a trend without the optimistic tag in its picture`);
  }
  showTables();
  // the toggle: every chart that has data now shows its table, with the same keys the picture had
  for (const f of figures()) {
    if (f.getAttribute("data-empty") === "true") continue;
    if (f.querySelector("[data-chart-table]") === null) problems.push(`${url}: a chart does not switch to its table`);
  }
  for (const marker of markers) {
    const checker = CHECKERS[marker];
    if (checker === undefined) {
      problems.push(`${url}: no parity check for ${marker}`);
      continue;
    }
    await checker(ctx, placed(marker));
  }
  const cells: CellReport[] = [];
  for (const w of document.querySelectorAll("[data-placed]")) {
    const marker = w.getAttribute("data-placed") ?? "";
    for (const el of w.querySelectorAll("[data-table-value], [data-table-gap]")) {
      const value = el.getAttribute("data-table-value");
      const owner = el.closest("[data-placed-row]")?.getAttribute("data-placed-row") ?? el.closest("[data-workflow]")?.getAttribute("data-workflow") ?? el.closest("[data-search]")?.getAttribute("data-search") ?? el.closest("[data-route-case]")?.getAttribute("data-route-case") ?? null;
      cells.push({ marker, owner, key: value ?? el.getAttribute("data-table-gap") ?? "", kind: value === null ? "gap" : "value", text: norm(el.textContent) });
    }
  }
  const notes: NoteReport[] = [];
  const NOTE_ATTRIBUTES = ["data-route-problem", "data-chart-unplaced", "data-chart-states-note", "data-route-current-missing", "data-chart-page", "data-chart-latency-scope", "data-chart-cap", "data-chart-semantics", "data-chart-no-n", "data-chart-skipped"];
  for (const w of document.querySelectorAll("[data-placed]")) {
    const marker = w.getAttribute("data-placed") ?? "";
    for (const attribute of NOTE_ATTRIBUTES) {
      for (const el of w.querySelectorAll(`[${attribute}]`)) {
        const owner = el.closest("[data-placed-row]")?.getAttribute("data-placed-row") ?? el.closest("[data-route-case]")?.getAttribute("data-route-case") ?? null;
        notes.push({ marker, kind: attribute, value: el.getAttribute(attribute) ?? "", owner, text: norm(el.textContent) });
      }
    }
  }
  return { url, markers, charts: before, problems, checked: ctx.checked, cells, notes };
}

// ----------------------------------------------------------------------------- the pages to open

/** Every screen, and (for the recorded world) each list screen under each Project and under one Model of each. */
function targets(): string[] {
  const pages = pagesOf();
  const lists = pages.filter((p) => ["/", "/cases", "/release", "/pipelines", "/search", "/monitoring", "/ledger", "/development", "/async-jobs", "/inference", "/models"].includes(p));
  if (recorded === null) return [...pages, ...["/", "/cases", "/release", "/ledger", "/search", "/monitoring"].map((p) => `${p}?project=anomaly_demo`)];
  const out = [...pages];
  const seen = new Set<string>();
  for (const sel of recorded.selections) {
    if (sel.project === null) continue;
    const tail = `project=${sel.project}${sel.model === null ? "" : `&model=${sel.model}`}`;
    // all of a project's models would be as many renders again: the first model of each project is one of them
    const id = `${sel.project}/${sel.model === null ? "" : "m"}`;
    if (sel.model !== null && seen.has(id)) continue;
    seen.add(id);
    for (const p of lists) out.push(`${p}?${tail}`);
  }
  return out;
}

const reports: PageReport[] = [];

describe("Y17: the charts on every screen", () => {
  it.each(targets())(
    "%s: the assigned charts are drawn, switch to their table, and show the values of the API and of the table of the screen",
    async (url) => {
      const report = await inspect(url);
      reports.push(report);
      expect(report.problems).toEqual([]);
    },
    120_000,
  );

  it("the run was not vacuous: every placed chart was seen on its screen and many values were compared", () => {
    const seen = new Set(reports.filter((r) => r.problems.length === 0 && r.charts > 0).flatMap((r) => r.markers));
    for (const p of PLACEMENT) expect(seen.has(p.marker), p.marker).toBe(true);
    const compared = reports.reduce((n, r) => n + r.checked, 0);
    expect(compared).toBeGreaterThan(100);
    expect(reports.reduce((n, r) => n + r.charts, 0)).toBeGreaterThan(40);
  });

  it("the placed screens are exactly the screens that draw a chart (no other screen draws one)", async () => {
    for (const url of ["/models", "/operations"]) {
      cleanup();
      await open(url);
      expect(figures(), url).toHaveLength(0);
    }
  });
});

afterAll(() => {
  if (outFile === undefined || outFile === "") return;
  writeFileSync(outFile, JSON.stringify({ mode: recorded === null ? "fixtures" : "recorded", pages: reports }), "utf-8");
});

describe("the checker is not blind", () => {
  const measured: Measure = { metric: "m", state: "measured", value: 12.5, unit: "ms", simulated: false, estimated: false, source_ids: [] };
  const missing: Measure = { metric: "m", state: "not_measured", reason: "not_arrived", unit: "ms", simulated: false, estimated: false, source_ids: [] };

  it("agrees when the chart has the API's number", () => {
    const problems: string[] = [];
    agree(problems, "x", { kind: "value", text: "12.5" }, measured);
    agree(problems, "y", { kind: "gap", text: "not measured: not arrived" }, missing);
    expect(problems).toEqual([]);
  });

  const wrong: [string, Cell | null, Measure][] = [
    ["a different number", { kind: "value", text: "12.6" }, measured],
    ["a measured number drawn as a gap", { kind: "gap", text: "not measured: x" }, measured],
    ["a value for a measure that was not measured (a 0 drawn for a gap)", { kind: "value", text: "0" }, missing],
    ["a gap that names another state", { kind: "gap", text: "refused: x" }, missing],
    ["no cell at all", null, measured],
  ];
  it.each(wrong)("finds %s", (_label, cell, measure) => {
    const problems: string[] = [];
    agree(problems, "x", cell, measure);
    expect(problems).not.toEqual([]);
  });

  it("finds a chart that differs from the table of the screen", () => {
    const problems: string[] = [];
    agreeWithTable(problems, "x", { kind: "value", text: "12.5" }, { state: "measured", text: "12.6 ms" });
    agreeWithTable(problems, "y", { kind: "value", text: "0" }, { state: "not_measured", text: "not arrived" });
    expect(problems).toHaveLength(2);
    const fine: string[] = [];
    agreeWithTable(fine, "z", { kind: "value", text: "12.5" }, { state: "measured", text: "12.5 ms" });
    expect(fine).toEqual([]);
  });
});
