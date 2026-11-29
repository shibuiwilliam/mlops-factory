/**
 * What a screen may read from a `Measure`. The `value` of a measure is meaningful only when its state is
 * `measured`; these helpers are the only place (besides `MeasureValue`) that look at `state` and `value`,
 * so a value of an unmeasured measure cannot reach a number, a comparison or a cell.
 */
import type { Measure } from "../api/client";
import { isBlank } from "../api/validate";
import { formatDateTime, formatNumber } from "../format";
import { en } from "../i18n/messages/en";
import { type MessageKey, type Translate } from "../i18n/translate";

export type MeasureState = Measure["state"];

/** The catalog message that says each state of a value in words (the API's state names stay in `data-state`). */
export const STATE_KEYS: Readonly<Record<MeasureState, MessageKey>> = {
  measured: "components.state.measured",
  not_measured: "components.state.not_measured",
  refused: "components.state.refused",
};

/** The three states of a value in the language of `t`: measured, not measured, refused. */
export function stateLabel(state: MeasureState, t: Translate): string {
  return t(STATE_KEYS[state]);
}

/** The English words of the states, for the tests that read the default language; a screen says them with `stateLabel`. */
export const STATE_LABEL: Readonly<Record<MeasureState, string>> = {
  measured: en[STATE_KEYS.measured],
  not_measured: en[STATE_KEYS.not_measured],
  refused: en[STATE_KEYS.refused],
};

/** The number of a measured numeric measure, or null (never 0 for a measure that is not measured). */
export function measuredNumber(measure: Measure): number | null {
  return measure.state === "measured" && typeof measure.value === "number" ? measure.value : null;
}

/** The word of a measured string measure, or null. */
export function measuredWord(measure: Measure): string | null {
  return measure.state === "measured" && typeof measure.value === "string" ? measure.value : null;
}

/**
 * The reason of a measure as words: the reason code with its underscores read as spaces (a value of the API, never
 * translated), or, when there is none, the console's own words for it, said by `t` in the language of the screen.
 */
export function reasonText(reason: string | null | undefined, t: Translate): string {
  if (reason !== null && reason !== undefined && reason !== "") return reason.replaceAll("_", " ");
  return t("components.measure.no_reason");
}

/**
 * The metrics whose text value is a word of a closed vocabulary (`vocab.VALUE_VOCAB` of the console's read models): a
 * verdict, a backend, `set`/`clear`. Only these values are explained as words; the text value of another metric (a
 * model name, a digest) is not a vocabulary word and gets no chip. A test keeps this list equal to the backend's.
 */
export const WORD_METRICS: ReadonlySet<string> = new Set([
  "kill_switch",
  "evaluation_verdict",
  "evaluation_isolation",
  "inference_backend",
  "backend_format",
  "explanation_status",
  "analysis_verdict",
  "verdict",
  "profile",
  "quality_signal",
  "input_signal",
  "prediction_signal",
  "label_prior_signal",
  "concept_signal",
  "operational_signal",
]);

export function metricText(metric: string): string {
  return metric.replaceAll("_", " ");
}

const SILENT_UNITS = new Set(["count", "generation", "version", "pid", "digest", "flag", "code", "status", "value"]);

/** The unit whose measured text is a point in time (ADR-0073 decision 5); durations are other units (s, ms, seconds). */
export const TIME_UNIT = "time";

/** The unit to print after a number, or null when the unit says nothing (a count, a version, a pid ...). */
export function unitSuffix(measure: Measure): string | null {
  return typeof measure.value === "number" && !SILENT_UNITS.has(measure.unit) ? measure.unit.replaceAll("_", " ") : null;
}

/** What a screen draws for a measured value: a number (with its unit), a time, or a word. */
export type ShownValue =
  | { readonly kind: "number"; readonly number: number; readonly unit: string | null }
  | { readonly kind: "time"; readonly time: string }
  | { readonly kind: "word"; readonly text: string };

/** The measured value to draw, or null when the measure is not measured (its `value` is then never read). */
export function shownValue(measure: Measure): ShownValue | null {
  if (measure.state !== "measured" || measure.value === null || measure.value === undefined) return null;
  if (typeof measure.value === "number") return { kind: "number", number: measure.value, unit: unitSuffix(measure) };
  return measure.unit === TIME_UNIT ? { kind: "time", time: measure.value } : { kind: "word", text: measure.value };
}

/**
 * The text of a measured value as it is shown: a number is rounded for display (`formatNumber`), a value of
 * the unit `time` is a formatted time, other words are as the API gave them; a number gets its unit when
 * the unit says something. The API value itself is never changed (`measure.value` stays what it was).
 */
export function valueText(measure: Measure, t: Translate): string | null {
  if (measure.state !== "measured" || measure.value === null || measure.value === undefined) return null;
  if (typeof measure.value === "string") {
    return measure.unit === TIME_UNIT ? formatDateTime(measure.value, { t }) : measure.value;
  }
  const text = formatNumber(measure.value);
  const unit = unitSuffix(measure);
  return unit === null ? text : `${text} ${unit}`;
}

/** Text the API may leave empty (a dimension value, a model id): empty or missing is said, never blank. */
export function providedText(text: string | null | undefined, t: Translate): string {
  return text === null || text === undefined || isBlank(text) ? t("components.measure.not_provided") : text;
}
