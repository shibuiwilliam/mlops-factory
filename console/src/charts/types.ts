/**
 * The plain shapes the chart components take (ADR-0073 decision 3). No API type is named here: `adapters.ts`
 * converts the console's `Measure` and row shapes into these WITHOUT inventing a value.
 *
 * The one rule every chart keeps: a value that was not measured (`not_measured`) or whose evidence was refused
 * (`refused`) is a GAP. It has no number, so nothing can draw it as 0 or as a normal point; it is drawn as a
 * hatched marker with its words and its reason.
 */
import type { MessageKey, Translate } from "../i18n";
import { reasonOf, stateWord, type Msg } from "./words";

/** Which way a better value lies. It is always shown in words, never by colour or by an arrow alone. */
export type Direction = "higher_is_better" | "lower_is_better";

/** The message of each direction (the words are `t(DIRECTION_WORDS[direction])`). */
export const DIRECTION_WORDS: Readonly<Record<Direction, MessageKey>> = {
  higher_is_better: "charts.direction.higher_is_better",
  lower_is_better: "charts.direction.lower_is_better",
};

/** A 95% interval around a measured value: `low <= amount <= high` (otherwise it is not drawn and the table says so). */
export interface Interval {
  readonly low: number;
  readonly high: number;
}

/** One value of a chart: a measured number (with an optional interval) or a gap with its reason. */
export type Datum =
  | { readonly kind: "measured"; readonly amount: number; readonly interval?: Interval | undefined }
  | { readonly kind: "not_measured" | "refused"; readonly reason?: string | Msg | null | undefined }
  /** a value that was measured but is not a number (a word, a time): it has no place on an axis */
  | { readonly kind: "not_numeric"; readonly reason?: string | Msg | null | undefined };

/** The message of the word for a value that exists but cannot be drawn on a number axis (it is not "not measured": it was measured). */
export const NOT_NUMERIC: MessageKey = "charts.word.not_numeric";

/** What a chart draws for one datum. A gap has no number at all. */
export type Plotted =
  | { readonly kind: "point"; readonly amount: number; readonly interval: Interval | null; readonly intervalInvalid: boolean }
  | { readonly kind: "gap"; readonly word: string; readonly reason: string };

function validInterval(amount: number, interval: Interval): boolean {
  return (
    Number.isFinite(interval.low) && Number.isFinite(interval.high) && interval.low <= amount && amount <= interval.high
  );
}

/**
 * Decide what a datum is drawn as. A measured value that is not a finite number cannot be drawn either: it is a
 * gap that says so (never a point at 0). An interval that does not contain its value, or is not finite, is
 * dropped and flagged: a wrong whisker would be a claim.
 */
export function plot(datum: Datum, t: Translate): Plotted {
  if (datum.kind === "not_numeric") {
    return { kind: "gap", word: t(NOT_NUMERIC), reason: datum.reason === null || datum.reason === undefined ? t("charts.reason.not_a_number") : reasonOf(t, datum.reason) };
  }
  if (datum.kind !== "measured") {
    return { kind: "gap", word: stateWord(t, datum.kind), reason: reasonOf(t, datum.reason) };
  }
  if (!Number.isFinite(datum.amount)) {
    return { kind: "gap", word: t(NOT_NUMERIC), reason: t("charts.reason.not_finite") };
  }
  if (datum.interval === undefined) return { kind: "point", amount: datum.amount, interval: null, intervalInvalid: false };
  const ok = validInterval(datum.amount, datum.interval);
  return { kind: "point", amount: datum.amount, interval: ok ? datum.interval : null, intervalInvalid: !ok };
}

/** The words of a gap, as a person reads them: `not measured: not arrived`. */
export function gapText(gap: Extract<Plotted, { kind: "gap" }>, t: Translate): string {
  return t("charts.gap.text", { word: gap.word, reason: gap.reason });
}

export function isGap(plotted: Plotted): plotted is Extract<Plotted, { kind: "gap" }> {
  return plotted.kind === "gap";
}
