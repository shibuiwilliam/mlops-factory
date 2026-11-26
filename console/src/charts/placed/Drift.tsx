import type { Row } from "../../api/client";
import { Num } from "../../format";
import { evidenceItemsOfRow, hasMeasured, rowLabel, rowLabels } from "../adapters";
import { BarCompare } from "../BarCompare";
import { CapNote, MAX_CHARTS, PageNote, rawLabelAttributes } from "./common";

/** The metrics of a drift row that name a judgement: the overall verdict and one signal for each kind. */
export const DRIFT_SIGNALS = ["verdict", "quality_signal", "input_signal", "prediction_signal", "label_prior_signal", "concept_signal", "operational_signal"];

/**
 * The drift signals of each report ON THIS PAGE: how many rows of the window each judgement rests on (the `n` of the
 * signal), with the judgement's word in the bar's name. The bar is never the size of a drift. A signal with no `n` (the
 * quality signal has none) is not a bar: it is listed with its word. A row with no report (only an unmeasured verdict) is
 * not drawn and is counted. The chart never covers the other pages of the answer, and says so.
 */
export function DriftEvidence({ rows, total, level = 4 }: { rows: readonly Row[]; total: number | null; level?: 3 | 4 }) {
  const reports = rows.filter((row) => hasMeasured(row, DRIFT_SIGNALS));
  const shown = reports.slice(0, MAX_CHARTS);
  // how many rows of the page the chart leaves out (a row with no report has no signal to draw): a statement of coverage, not a figure of the data
  const without = rows.filter((row) => !hasMeasured(row, DRIFT_SIGNALS)).length;
  const built = shown.map((row) => ({ row, ...evidenceItemsOfRow(row, DRIFT_SIGNALS) }));
  const drawn = built.filter((b) => b.items.length > 0);
  return (
    <div data-placed="drift-evidence">
      {drawn.length === 0 ? (
        <BarCompare
          title="Window rows behind each drift signal"
          term="concept.chart_drift_evidence"
          level={level}
          items={[]}
          direction={null}
          axisName="rows in the window (n)"
          unit="rows"
          emptyText="No drift report on this page records the rows of a window, so no signal is drawn."
        />
      ) : (
        drawn.map(({ row, items }) => (
          <div key={row.id} data-placed-row={row.id} {...rawLabelAttributes(rowLabels(row, "report"))}>
            <BarCompare
              title={`Window rows behind each drift signal: ${rowLabel(row, "report")}`}
              term="concept.chart_drift_evidence"
              level={level}
              items={items}
              direction={null}
              axisName="rows in the window (n)"
              unit="rows"
            />
          </div>
        ))
      )}
      {built.flatMap((b) => (b.withoutN.length === 0 ? [] : [b])).map((b) => (
        <p key={b.row.id} className="hint" data-chart-no-n="true">
          Not drawn for {rowLabel(b.row, "report")}: {b.withoutN.join("; ")} (the report records no window size for {b.withoutN.length === 1 ? "it" : "them"}).
        </p>
      ))}
      <CapNote shown={shown.length} total={reports.length} what="drift reports" of="page" />
      {without > 0 ? (
        <p className="hint" data-chart-skipped="true">
          <Num value={without} /> row{without === 1 ? " has" : "s have"} no drift report and {without === 1 ? "is" : "are"} not drawn.
        </p>
      ) : null}
      <PageNote onPage={rows.length} total={total} what="rows" />
    </div>
  );
}
