import type { Measure } from "../api/client";
import { DigestText, isDigestLike } from "./DigestText";
import { ResourceLink } from "../links/ResourceLink";
import type { ResourceKind } from "../links/resources";
import { termId } from "../glossary";
import { NameChip, legendMark, useInLegend } from "./InfoChip";
import { StateBadge } from "./StateBadge";
import { Num, Time } from "../format";
import { useT } from "../i18n/I18nProvider";
import { WORD_METRICS, metricText, reasonText, shownValue, type ShownValue } from "./measure";

/**
 * What a measured text value IS, when it names a resource that has a detail screen: a candidate's digest, or a model
 * of a case (`owner`). The value is then a `ResourceLink` (a link only when it has the shape; else text with the reason).
 */
export interface ResourceHint {
  readonly kind: Extract<ResourceKind, "candidate" | "model">;
  readonly owner?: string | null | undefined;
}

/** The names of the two flags (vocabulary words of the glossary: shown, and explained by their chip, as they are named). */
const SIMULATED = "simulated";
const ESTIMATED = "estimated";

/** The measured value as the screen draws it: a rounded number and its unit, a formatted time, a digest, or a word. */
function ShownText({ shown, chips, metric, resource }: { shown: ShownValue; chips: boolean; metric: string; resource?: ResourceHint | undefined }) {
  const inLegend = useInLegend();
  if (shown.kind === "number") {
    return (
      <>
        <Num value={shown.number} />
        {shown.unit === null ? "" : ` ${shown.unit}`}
      </>
    );
  }
  const text = shown.kind === "time" ? shown.time : shown.text;
  if (resource !== undefined && shown.kind === "word") return <ResourceLink kind={resource.kind} id={text} owner={resource.owner} />;
  if (isDigestLike(text)) return <DigestText digest={text} />;
  if (shown.kind === "time") return <Time value={text} />;
  // the value of a metric with a closed vocabulary (a verdict, a backend, `set`/`clear` ...) is a word with its chip
  if (!chips || !WORD_METRICS.has(metric)) return <>{text}</>;
  return (
    <>
      <span {...legendMark(inLegend, termId("word", text))}>{text}</span>
      <NameChip kind="word" name={text} />
    </>
  );
}

/**
 * One API `Measure`, with its state spelled out:
 * - measured: the value (a measured 0 is shown as 0), with its unit, sample size and the simulated or
 *   estimated flags;
 * - not measured: the words "not measured" and the reason;
 * - refused: the word "refused" and the reason (the evidence does not verify, or cannot be read).
 * Nothing here can render an empty cell or a zero for a value that was not measured. Strings are React
 * text; a digest goes through `DigestText`.
 */
export function MeasureValue({
  measure,
  showMetric = false,
  chips = true,
  resource,
}: {
  measure: Measure;
  showMetric?: boolean;
  /** What the measured text names, when it is a resource with a detail screen (a link when it is shaped like one). */
  resource?: ResourceHint | undefined;
  /** false inside a live region (the kill switch banner), where the region's own chip explains what it shows */
  chips?: boolean;
}) {
  const t = useT();
  const inLegend = useInLegend();
  const shown = shownValue(measure);
  const sources = measure.source_ids.join(", ");
  return (
    <span className="measure" data-state={measure.state} data-metric={measure.metric} title={t("components.measure.source_title", { sources })}>
      {showMetric ? (
        <>
          <span className="measure-metric" data-i18n-skip="true" {...legendMark(inLegend && chips, termId("metric", measure.metric))}>
            {metricText(measure.metric)}:{" "}
          </span>
          {chips ? <NameChip kind="metric" name={measure.metric} /> : null}{" "}
        </>
      ) : null}
      <StateBadge state={measure.state} chip={chips} />{" "}
      {shown !== null ? (
        <span className="measure-value">
          <ShownText shown={shown} chips={chips} metric={measure.metric} resource={resource} />
        </span>
      ) : (
        <>
          <span
            className="measure-reason"
            {...(measure.reason === null || measure.reason === undefined ? {} : { "data-i18n-skip": "true" })}
            {...(measure.reason === null || measure.reason === undefined || !chips ? {} : legendMark(inLegend, termId("reason", measure.reason)))}
          >
            {reasonText(measure.reason, t)}
          </span>
          {!chips || measure.reason === null || measure.reason === undefined ? null : <NameChip kind="reason" name={measure.reason} />}
        </>
      )}
      {measure.n !== null && measure.n !== undefined ? <span className="measure-n"> ({t("components.measure.n_label")}<Num value={measure.n} />)</span> : null}
      {measure.simulated ? (
        <>
          <span className="flag" {...legendMark(inLegend && chips, termId("word", SIMULATED))}>
            {" "}
            {t("components.flag.simulated")}
          </span>
          {chips ? <NameChip kind="word" name={SIMULATED} /> : null}
        </>
      ) : null}
      {measure.estimated ? (
        <>
          <span className="flag" {...legendMark(inLegend && chips, termId("word", ESTIMATED))}>
            {" "}
            {t("components.flag.estimated")}
          </span>
          {chips ? <NameChip kind="word" name={ESTIMATED} /> : null}
        </>
      ) : null}
      {measure.note !== null && measure.note !== undefined ? <span className="measure-note" data-i18n-skip="true">
          {" "}
          {measure.note}
        </span> : null}
    </span>
  );
}

/** A list of measures (for example the comparison models of a case), one per line; an empty list says so. */
export function MeasureList({
  measures,
  empty,
  resource,
}: {
  measures: readonly Measure[];
  empty: string;
  resource?: ResourceHint | undefined;
}) {
  if (measures.length === 0) return <span className="none">{empty}</span>;
  return (
    <ul className="plain">
      {measures.map((measure, index) => (
        <li key={`${measure.metric}-${String(index)}`}>
          <MeasureValue measure={measure} showMetric resource={resource} />
        </li>
      ))}
    </ul>
  );
}
