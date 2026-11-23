/**
 * What a screen may read from a `Measure`. The `value` of a measure is meaningful only when its state is
 * `measured`; these helpers are the only place (besides `MeasureValue`) that look at `state` and `value`,
 * so a value of an unmeasured measure cannot reach a number, a comparison or a cell.
 */
import type { Measure } from "../api/client";
import { isBlank } from "../api/validate";

export type MeasureState = Measure["state"];

export const STATE_LABEL: Readonly<Record<MeasureState, string>> = {
  measured: "measured",
  not_measured: "not measured",
  refused: "refused",
};

/** The number of a measured numeric measure, or null (never 0 for a measure that is not measured). */
export function measuredNumber(measure: Measure): number | null {
  return measure.state === "measured" && typeof measure.value === "number" ? measure.value : null;
}

/** The word of a measured string measure, or null. */
export function measuredWord(measure: Measure): string | null {
  return measure.state === "measured" && typeof measure.value === "string" ? measure.value : null;
}

export function reasonText(reason: string | null | undefined): string {
  return reason === null || reason === undefined || reason === "" ? "no reason given" : reason.replaceAll("_", " ");
}

export function metricText(metric: string): string {
  return metric.replaceAll("_", " ");
}

const SILENT_UNITS = new Set(["count", "generation", "version", "pid", "digest", "flag", "code", "status"]);

/** The text of a measured value: the number or word, and its unit when the unit says something. */
export function valueText(measure: Measure): string | null {
  if (measure.state !== "measured" || measure.value === null || measure.value === undefined) return null;
  const text = String(measure.value);
  if (typeof measure.value === "number" && !SILENT_UNITS.has(measure.unit)) {
    return `${text} ${measure.unit.replaceAll("_", " ")}`;
  }
  return text;
}

/** Text the API may leave empty (a dimension value, a model id): empty or missing is said, never blank. */
export function providedText(text: string | null | undefined): string {
  return text === null || text === undefined || isBlank(text) ? "not provided" : text;
}
