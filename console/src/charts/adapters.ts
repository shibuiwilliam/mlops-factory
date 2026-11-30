/**
 * Typed helpers that turn the console's `Measure` and row shapes into chart props (Y17 uses them). They put
 * NOTHING of their own into a chart: a value that is not measured or is refused stays a gap with the API's own
 * reason, a measured value that is not a number (a word) is a "not numeric" gap (it was measured: it is not "not
 * measured"), and a value the row does not carry is a gap with the reason `not_recorded`. No default, no 0, no
 * interpolation. The unit of a measure is carried to the chart, and values in different units are never put on one
 * axis: the chart is told `notDrawn` and says why.
 *
 * This is the only chart file that reads the state of a `Measure`; the value is read through the guarded helper
 * `measuredNumber`.
 */
import type { LoopItem, Measure, Row, SearchItem, StageItem } from "../api/client";
import { formatNumber, isTimeDimension } from "../format";
import { shortDigest } from "../components/DigestText";
import { measuredNumber, measuredWord, unitSuffix, type MeasureState } from "../components/measure";
import type { Translate } from "../i18n";
import type { BarItem, BarRole } from "./BarCompare";
import type { SlotName, SlotView } from "./BlueGreenDiagram";
import type { MeterItem } from "./Meter";
import type { FlowStage, StageStatus } from "./StageFlow";
import type { TimelineEvent } from "./StateTimeline";
import type { TrendPoint } from "./TrendLine";
import type { Datum, Direction, Interval } from "./types";
import { dimensionName, identifierWords, reasonOf, stateWord, type Msg } from "./words";

/** The reason a measured value that is not a number gets: there is nothing to put on an axis (a message, translated where it is shown). */
export const NOT_A_NUMBER: Msg = { key: "charts.reason.not_a_number" };

function stateOf(measure: Measure): MeasureState {
  return measure.state;
}

/** One measure as a datum: its number, or a gap with its own state and reason. */
export function datumOfMeasure(measure: Measure): Datum {
  if (stateOf(measure) === "measured") {
    const amount = measuredNumber(measure);
    return amount === null ? { kind: "not_numeric", reason: NOT_A_NUMBER } : { kind: "measured", amount };
  }
  return { kind: stateOf(measure) === "refused" ? "refused" : "not_measured", reason: measure.reason ?? null };
}

/** A datum with an interval, only when the centre and both ends are measured numbers; otherwise the plain datum (no invented interval). */
export function datumWithInterval(centre: Measure, low: Measure, high: Measure): Datum {
  const datum = datumOfMeasure(centre);
  const lo = measuredNumber(low);
  const hi = measuredNumber(high);
  if (datum.kind !== "measured" || lo === null || hi === null) return datum;
  const interval: Interval = { low: lo, high: hi };
  return { kind: "measured", amount: datum.amount, interval };
}

/** The measure of a row by its metric name, or null when the row does not carry it. */
export function measureOfRow(row: Row, metric: string): Measure | null {
  return row.values.find((v) => v.metric === metric) ?? null;
}

/** A row's metric as a datum; a metric the row does not carry is a gap with the reason `not_recorded`. */
export function datumOfRow(row: Row, metric: string): Datum {
  const measure = measureOfRow(row, metric);
  return measure === null ? { kind: "not_measured", reason: "not_recorded" } : datumOfMeasure(measure);
}

/** The API's "maximize"/"minimize" as the words of the chart; no direction known stays no direction (never a guess). */
export function directionOf(direction: "maximize" | "minimize" | null | undefined): Direction | null {
  if (direction === "maximize") return "higher_is_better";
  if (direction === "minimize") return "lower_is_better";
  return null;
}

/** What the measures of one chart say about their unit. */
export interface UnitCheck {
  /** the unit to print (the measures share one; none for a count, a version ...) */
  readonly unit: string | undefined;
  /** why the values cannot be drawn together, when their units differ; otherwise undefined */
  readonly notDrawn: string | undefined;
}

/**
 * The unit of a set of measures, or why they must not share an axis. Only measured numbers count (a gap has no value
 * to compare). Different raw units (`ratio` and `seconds`, even `count` and `version`) are different quantities.
 */
export function unitCheck(t: Translate, measures: readonly Measure[]): UnitCheck {
  const numeric = measures.filter((m) => stateOf(m) === "measured" && measuredNumber(m) !== null);
  const units = [...new Set(numeric.map((m) => m.unit))];
  if (units.length > 1) {
    return { unit: undefined, notDrawn: t("charts.adapter.different_units", { units: units.map((u) => identifierWords(t, u)).join(", ") }) };
  }
  const first = numeric[0];
  return { unit: first === undefined || unitSuffix(first) === null ? undefined : identifierWords(t, first.unit), notDrawn: undefined };
}

/** Bars from labelled measures, in the order given, with their shared unit (or the reason they cannot share an axis). */
export function barItemsOf(
  t: Translate,
  entries: readonly { readonly id: string; readonly label: string; readonly measure: Measure; readonly role?: BarRole }[],
): { readonly items: BarItem[]; readonly unit: string | undefined; readonly notDrawn: string | undefined } {
  const items = entries.map((entry) => ({
    id: entry.id,
    label: entry.label,
    datum: datumOfMeasure(entry.measure),
    ...(entry.role === undefined ? {} : { role: entry.role }),
  }));
  return { items, ...unitCheck(t, entries.map((e) => e.measure)) };
}

/**
 * A meter from the `used` and `limit` metrics of one row (for example a budget row). When the two are in different
 * units no share is computed: the meter says so.
 */
export function meterItemOfRow(
  t: Translate,
  row: Row,
  parts: { readonly id: string; readonly label: string; readonly used: string; readonly limit: string; readonly held?: string; readonly unit?: string },
): MeterItem {
  const used = measureOfRow(row, parts.used);
  const limit = measureOfRow(row, parts.limit);
  const held = parts.held === undefined ? null : measureOfRow(row, parts.held);
  const check = unitCheck(t, [used, limit, held].filter((m): m is Measure => m !== null));
  return {
    id: parts.id,
    label: parts.label,
    used: datumOfRow(row, parts.used),
    ...(parts.held === undefined ? {} : { held: datumOfRow(row, parts.held) }),
    limit: datumOfRow(row, parts.limit),
    unit: parts.unit ?? check.unit,
    unitConflict: check.notDrawn === undefined ? undefined : t("charts.adapter.used_limit_units"),
  };
}

const STAGE_STATUS: Readonly<Record<StageItem["status"], StageStatus>> = {
  pending: "pending",
  running: "running",
  ran: "ran",
  hit: "cache_hit",
  failed: "failed",
  cancelled: "cancelled",
  unknown: "unknown",
};

/** The API's status of a stage, one to one (`ran` stays `ran`: it says the stage executed, not more). */
export function stageStatusOf(status: StageItem["status"]): StageStatus {
  return STAGE_STATUS[status];
}

const SECOND_UNITS = new Set(["s", "sec", "second", "seconds"]);

/** The wall time of a stage in seconds; a measured value in another unit is not drawn as seconds. */
function secondsOf(measure: Measure): Datum {
  const datum = datumOfMeasure(measure);
  if (datum.kind === "measured" && !SECOND_UNITS.has(measure.unit)) {
    return { kind: "not_numeric", reason: { key: "charts.reason.not_seconds", params: { unit: measure.unit }, identifiers: ["unit"] } };
  }
  return datum;
}

/** The stages of a pipeline run as the flow's stages, in the order the API gives them. */
export function flowStagesOf(t: Translate, stages: readonly StageItem[]): FlowStage[] {
  return stages.map((stage) => ({
    id: stage.stage,
    label: identifierWords(t, stage.stage),
    status: stageStatusOf(stage.status),
    seconds: secondsOf(stage.wall_seconds),
  }));
}

type Trial = SearchItem["trials"][number];

/** A trial that did not complete has no dev value to draw, whatever its measure says: a gap with the trial's status word. */
function trialDatum(trial: Trial): Datum {
  const datum = datumOfMeasure(trial.dev_value);
  if (trial.status === "complete") return datum;
  return { kind: datum.kind === "refused" ? "refused" : "not_measured", reason: { key: "charts.reason.trial", params: { status: trial.status }, identifiers: ["status"] } };
}

/**
 * The trials of a search as trend points. The x axis uses ONE numbering for every trial: the study's trial number when
 * every trial has one, else the proposal number (never a mix). A trial with a decision (adopted or kept) is marked; a
 * trial that did not complete, or whose dev value is not measured, is a gap (with the status word or the reason).
 * `unit` is the dev value's unit, and values in different units are not drawn together.
 */
export function trendPointsOfTrials(t: Translate, trials: SearchItem["trials"]): {
  readonly points: TrendPoint[];
  readonly xName: "study trial" | "proposal";
  readonly unit: string | undefined;
  readonly notDrawn: string | undefined;
} {
  const study = trials.every((t) => t.study_trial !== null && t.study_trial !== undefined);
  const points = trials.map((trial, index) => ({
    id: `trial-${index}`,
    x: study ? (trial.study_trial ?? trial.proposal) : trial.proposal,
    datum: trialDatum(trial),
    kept: trial.decision !== null && trial.decision !== undefined,
    ...(trial.decision_unreadable || trial.integrity === "unreadable" ? { keptUnknown: true } : {}),
  }));
  return { points, xName: study ? "study trial" : "proposal", ...unitCheck(t, trials.filter((t) => t.status === "complete").map((t) => t.dev_value)) };
}

// ----------------------------------------------------------------------------- the screens' adapters (Y17)

/** A row's label: the short form to print and the full text it stands for (they differ when a digest was shortened). */
export interface RowLabel {
  readonly short: string;
  readonly full: string;
}

/**
 * What a row says about itself, as a label: its dimensions as `name value` words, or `fallback` when it has none. A digest
 * is printed in the short form the tables use (`sha256:` and 12 hex digits), and the full text is kept in `full`, so a
 * title never carries a 71-character digest and the whole value is still one step away.
 */
export function rowLabels(row: Row, fallback: string, t: Translate): RowLabel {
  // a time dimension is not part of a name (it is formatted where it is shown, never as raw text in a label)
  const parts = Object.entries(row.dimensions).flatMap(([name, value]) =>
    value === null || value.trim() === "" || isTimeDimension(name, value) ? [] : [{ name: dimensionName(t, name), text: value }],
  );
  if (parts.length === 0) return { short: fallback, full: fallback };
  return {
    short: parts.map((part) => `${part.name} ${shortDigest(part.text) ?? part.text}`).join(", "),
    full: parts.map((part) => `${part.name} ${part.text}`).join(", "),
  };
}

/** The label to print for a row (see `rowLabels`). */
export function rowLabel(row: Row, fallback: string, t: Translate): string {
  return rowLabels(row, fallback, t).short;
}

/**
 * Bars from some metrics of ONE row, in the order given. A metric the row does not carry is a gap with the reason
 * `not_recorded` (never a 0); the unit is the one the present measures share, or the reason they cannot share an axis.
 */
export function barItemsOfRow(
  t: Translate,
  row: Row,
  entries: readonly { readonly id: string; readonly label: string; readonly metric: string }[],
  options: { /** name each bar with the `n` of its measure (the number of observations behind it) */ readonly withN?: boolean } = {},
): { readonly items: BarItem[]; readonly unit: string | undefined; readonly notDrawn: string | undefined } {
  const nameOf = (entry: { readonly label: string; readonly metric: string }): string => {
    if (options.withN !== true) return entry.label;
    const n = measureOfRow(row, entry.metric)?.n;
    return typeof n === "number" ? `${entry.label} (n=${formatNumber(n)})` : t("charts.adapter.n_not_recorded", { label: entry.label });
  };
  const items = entries.map((entry) => ({ id: entry.id, label: nameOf(entry), datum: datumOfRow(row, entry.metric) }));
  const present = entries.flatMap((entry) => {
    const measure = measureOfRow(row, entry.metric);
    return measure === null ? [] : [measure];
  });
  return { items, ...unitCheck(t, present) };
}

/**
 * The sample size (`n`) behind each of some metrics of one row, as bars, each named with the metric's word (a verdict:
 * `no_drift`, `drift` ...). The bar is the number of rows the judgement rests on, never the size of the thing it
 * judges. A metric with no `n` in the answer (the quality signal has none) is NOT a bar: it is listed in `withoutN` with
 * its word, so it is neither drawn as a gap column nor made up.
 */
export function evidenceItemsOfRow(t: Translate, row: Row, metrics: readonly string[]): { readonly items: BarItem[]; readonly withoutN: string[] } {
  const items: BarItem[] = [];
  const withoutN: string[] = [];
  for (const metric of metrics) {
    const measure = measureOfRow(row, metric);
    if (measure === null) continue;
    const word = measuredWord(measure);
    const verdict = word ?? (stateOf(measure) === "measured" ? stateWord(t, "measured") : measure.state === "refused" ? stateWord(t, "refused") : reasonOf(t, measure.reason));
    const n = measure.n;
    if (typeof n !== "number") {
      withoutN.push(`${identifierWords(t, metric)}: ${verdict}`);
      continue;
    }
    items.push({ id: metric, label: `${identifierWords(t, metric)}: ${verdict}`, datum: { kind: "measured", amount: n } });
  }
  return { items, withoutN };
}

/**
 * The meters of a budget answer: one per row that has a `committed` (used) value, against that row's `limit`. A row
 * with a committed value and no limit has a limit that is a gap (`not_recorded`); a row with no committed value at all
 * (the Claude cost row, which has no limit) is not a meter and is counted in `skipped`, so the screen can say so.
 */
export function budgetMeterItemsOf(t: Translate, rows: readonly Row[]): { readonly items: MeterItem[]; readonly skipped: number } {
  const items: MeterItem[] = [];
  let skipped = 0;
  for (const row of rows) {
    const used = measureOfRow(row, "committed");
    if (used === null) {
      skipped += 1;
      continue;
    }
    const estimated = used.estimated ? ` ${t("charts.adapter.estimated")}` : "";
    const scope = row.dimensions.scope ?? t("charts.adapter.no_scope");
    const dimension = row.dimensions.dimension === undefined || row.dimensions.dimension === null ? t("charts.adapter.no_dimension") : identifierWords(t, row.dimensions.dimension);
    // the ledger counts what is held (reserved, not settled) against the limit as well: `remaining = limit - committed - held`
    items.push(meterItemOfRow(t, row, { id: row.id, label: `${scope} · ${dimension}${estimated}`, used: "committed", held: "held", limit: "limit" }));
  }
  return { items, skipped };
}

/** Whether the row carries a measured value for at least one of the metrics (a gap does not count). */
export function hasMeasured(row: Row, metrics: readonly string[]): boolean {
  return metrics.some((metric) => {
    const measure = measureOfRow(row, metric);
    return measure !== null && stateOf(measure) === "measured";
  });
}

/** Whether the row carries at least one of the metrics, in any state (a metric that was not measured is carried: it is a gap). */
export function carriesAny(row: Row, metrics: readonly string[]): boolean {
  return metrics.some((metric) => measureOfRow(row, metric) !== null);
}

/** How many of the points have a value to draw (a trend needs at least two: one point is not a trend). */
export function drawnCount(points: readonly TrendPoint[]): number {
  return points.filter((point) => point.datum.kind === "measured").length;
}

/** The factory's default ports, from `doctor.PORTS` (docs/design/07-serving.md): the route document names no slot, only an upstream. */
export const SLOT_PORTS: Readonly<Record<number, SlotName>> = { 8101: "blue", 8102: "green" };
const UPSTREAM = /^http:\/\/127\.0\.0\.1:([0-9]{1,5})$/;

/** The slot a route's upstream is, by the default ports; null when it is another port (the slot's name is then not known). */
export function slotOfUpstream(upstream: string | null | undefined): SlotName | null {
  if (upstream === null || upstream === undefined) return null;
  const port = UPSTREAM.exec(upstream)?.[1];
  return port === undefined ? null : (SLOT_PORTS[Number(port)] ?? null);
}

/** The route of one case as the router diagram's slots: the current release and the retained ones, placed by their upstream port. */
export function routeSlotsOf(rows: readonly Row[]): {
  readonly slots: SlotView[];
  readonly routeGeneration: number | null;
  /** releases of the route whose slot could not be told: on another port than Blue and Green */
  readonly otherPort: number;
  /** releases of the route that share a port with one already placed: the document records no slot to tell them apart */
  readonly sharedPort: number;
} {
  const slots: SlotView[] = [];
  let routeGeneration: number | null = null;
  let otherPort = 0;
  let sharedPort = 0;
  for (const role of ["current", "retained"] as const) {
    for (const row of rows.filter((r) => r.dimensions.role === role && (r.dimensions.release_id ?? "") !== "")) {
      if (role === "current") {
        const generation = measureOfRow(row, "route_generation");
        routeGeneration = generation === null ? null : measuredNumber(generation);
      }
      const slot = slotOfUpstream(row.dimensions.upstream);
      if (slot === null) {
        otherPort += 1;
        continue;
      }
      if (slots.some((s) => s.slot === slot)) {
        sharedPort += 1;
        continue;
      }
      slots.push({ slot, status: role, digest: row.dimensions.candidate ?? null });
    }
  }
  return { slots, routeGeneration, otherPort, sharedPort };
}

/** The operations of a release as the timeline's events, in the order the API gives (newest first): the last state each recorded, and when it started. */
export function operationEventsOf(t: Translate, rows: readonly Row[]): TimelineEvent[] {
  return rows.map((row) => ({
    id: row.id,
    status: row.dimensions.state ?? t("charts.not_recorded"),
    at: row.dimensions.started_at ?? null,
    note: row.dimensions.kind === undefined || row.dimensions.kind === null ? null : row.dimensions.kind,
  }));
}

/** The loops of a request as the timeline's events, in the order given: the last state each recorded, at its last event. */
export function loopEventsOf(t: Translate, loops: readonly LoopItem[]): TimelineEvent[] {
  return loops.map((loop) => ({
    id: loop.loop_id,
    status: loop.status,
    at: loop.updated_at ?? null,
    note: loop.stop_reason === null || loop.stop_reason === undefined ? null : t("charts.adapter.stopped", { reason: identifierWords(t, loop.stop_reason) }),
  }));
}

/** The number an answer says it has in all (a `total` measure), or null when it is not a measured number. */
export function totalOf(total: Measure): number | null {
  return measuredNumber(total);
}

/**
 * Why a case has no diagram, from its own rows: its route document could not be read (the generation is refused), none is
 * published (the row says so), or the answer holds no current row for it (a Model selection filters the rows by candidate, so
 * the current release may be out of the answer without the route being absent: the screen must not say "none is published").
 */
export function routeProblemOf(rows: readonly Row[]): "unreadable" | "absent" | "not_in_response" {
  const current = rows.find((r) => r.dimensions.role === "current");
  if (current === undefined) return "not_in_response";
  const generation = measureOfRow(current, "route_generation");
  return generation !== null && stateOf(generation) === "refused" ? "unreadable" : "absent";
}
