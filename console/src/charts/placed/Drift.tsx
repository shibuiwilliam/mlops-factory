import type { Row } from "../../api/client";
import { Num, formatNumber } from "../../format";
import { useT } from "../../i18n";
import { el, rich } from "../rich";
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
  const t = useT();
  const reports = rows.filter((row) => hasMeasured(row, DRIFT_SIGNALS));
  const shown = reports.slice(0, MAX_CHARTS);
  // how many rows of the page the chart leaves out (a row with no report has no signal to draw): a statement of coverage, not a figure of the data
  const without = rows.filter((row) => !hasMeasured(row, DRIFT_SIGNALS)).length;
  const built = shown.map((row) => ({ row, ...evidenceItemsOfRow(t, row, DRIFT_SIGNALS) }));
  const fallback = t("charts.fallback.report");
  const drawn = built.filter((b) => b.items.length > 0);
  return (
    <div data-placed="drift-evidence">
      {drawn.length === 0 ? (
        <BarCompare
          title={t("charts.drift.title")}
          term="concept.chart_drift_evidence"
          level={level}
          items={[]}
          direction={null}
          axisName={t("charts.drift.axis")}
          unit={t("charts.drift.unit")}
          emptyText={t("charts.drift.empty")}
        />
      ) : (
        drawn.map(({ row, items }) => (
          <div key={row.id} data-placed-row={row.id} {...rawLabelAttributes(rowLabels(row, fallback, t))}>
            <BarCompare
              title={t("charts.drift.title_row", { label: rowLabel(row, fallback, t) })}
              term="concept.chart_drift_evidence"
              level={level}
              items={items}
              direction={null}
              axisName={t("charts.drift.axis")}
              unit={t("charts.drift.unit")}
            />
          </div>
        ))
      )}
      {built.flatMap((b) => (b.withoutN.length === 0 ? [] : [b])).map((b) => (
        <p key={b.row.id} className="hint" data-chart-no-n="true">
          {t(b.withoutN.length === 1 ? "charts.drift.no_n.one" : "charts.drift.no_n.other", { label: rowLabel(b.row, fallback, t), list: b.withoutN.join("; ") })}
        </p>
      ))}
      <CapNote shown={shown.length} total={reports.length} what={t("charts.cap.what.drift_reports")} kind="page" />
      {without > 0 ? (
        <p className="hint" data-chart-skipped="true">
          {rich(t, without === 1 ? "charts.drift.skipped.one" : "charts.drift.skipped.other", { n: el(formatNumber(without), <Num value={without} />) }).node}
        </p>
      ) : null}
      <PageNote onPage={rows.length} total={total} what={t("charts.page.rows")} />
    </div>
  );
}
