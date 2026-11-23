import type { Measure } from "../api/client";
import { DigestText, isDigestLike } from "./DigestText";
import { StateBadge } from "./StateBadge";
import { metricText, reasonText, valueText } from "./measure";

/**
 * One API `Measure`, with its state spelled out:
 * - measured: the value (a measured 0 is shown as 0), with its unit, sample size and the simulated or
 *   estimated flags;
 * - not measured: the words "not measured" and the reason;
 * - refused: the word "refused" and the reason (the evidence does not verify, or cannot be read).
 * Nothing here can render an empty cell or a zero for a value that was not measured. Strings are React
 * text; a digest goes through `DigestText`.
 */
export function MeasureValue({ measure, showMetric = false }: { measure: Measure; showMetric?: boolean }) {
  const text = valueText(measure);
  const sources = measure.source_ids.join(", ");
  return (
    <span className="measure" data-state={measure.state} data-metric={measure.metric} title={`source: ${sources}`}>
      {showMetric ? <span className="measure-metric">{metricText(measure.metric)}: </span> : null}
      <StateBadge state={measure.state} />{" "}
      {measure.state === "measured" && text !== null ? (
        <span className="measure-value">
          {isDigestLike(text) ? <DigestText digest={text} /> : text}
        </span>
      ) : (
        <span className="measure-reason">{reasonText(measure.reason)}</span>
      )}
      {measure.n !== null && measure.n !== undefined ? <span className="measure-n"> (n={String(measure.n)})</span> : null}
      {measure.simulated ? <span className="flag"> simulated</span> : null}
      {measure.estimated ? <span className="flag"> estimated</span> : null}
      {measure.note !== null && measure.note !== undefined ? <span className="measure-note"> {measure.note}</span> : null}
    </span>
  );
}

/** A list of measures (for example the comparison models of a case), one per line; an empty list says so. */
export function MeasureList({ measures, empty }: { measures: readonly Measure[]; empty: string }) {
  if (measures.length === 0) return <span className="none">{empty}</span>;
  return (
    <ul className="plain">
      {measures.map((measure, index) => (
        <li key={`${measure.metric}-${String(index)}`}>
          <MeasureValue measure={measure} showMetric />
        </li>
      ))}
    </ul>
  );
}
