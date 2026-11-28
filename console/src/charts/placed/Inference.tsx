import type { Row } from "../../api/client";
import { useT, type MessageKey } from "../../i18n";
import { barItemsOfRow, carriesAny, rowLabel, rowLabels } from "../adapters";
import { BarCompare } from "../BarCompare";
import { CapNote, MAX_CHARTS, PageNote, rawLabelAttributes } from "./common";

const LATENCY = [
  { id: "inference_latency_p50", label: "p50", metric: "inference_latency_p50" },
  { id: "inference_latency_p95", label: "p95", metric: "inference_latency_p95" },
];

/** The message of what the latency covers, in words (docs of the dashboard: `n_lat` counts the attempts that answered ok). */
export const LATENCY_SCOPE: MessageKey = "charts.inference.scope";

/**
 * The latency percentiles of each aggregate row of THIS PAGE that has them (lower is better), each bar named with the
 * number of answered requests behind it. They cover answered requests only, and this page only: both are said.
 */
export function InferenceLatency({ rows, total, level = 3 }: { rows: readonly Row[]; total: number | null; level?: 3 | 4 }) {
  const t = useT();
  const withLatency = rows.filter((row) => carriesAny(row, LATENCY.map((entry) => entry.metric)));
  const shown = withLatency.slice(0, MAX_CHARTS);
  return (
    <div data-placed="inference-latency">
      {shown.length === 0 ? (
        <BarCompare
          title={t("charts.inference.title")}
          term="concept.chart_inference_latency"
          level={level}
          items={[]}
          direction="lower_is_better"
          axisName={t("charts.inference.axis")}
          emptyText={t("charts.inference.empty")}
        />
      ) : (
        shown.map((row) => {
          const bars = barItemsOfRow(t, row, LATENCY, { withN: true });
          const fallback = t("charts.fallback.all_requests");
          return (
            <div key={row.id} data-placed-row={row.id} {...rawLabelAttributes(rowLabels(row, fallback, t))}>
              <BarCompare
                title={t("charts.inference.title_row", { label: rowLabel(row, fallback, t) })}
                term="concept.chart_inference_latency"
                level={level}
                items={bars.items}
                direction="lower_is_better"
                axisName={t("charts.inference.axis")}
                unit={bars.unit}
                notDrawn={bars.notDrawn}
              />
            </div>
          );
        })
      )}
      <p className="hint" data-chart-latency-scope="true">
        {t(LATENCY_SCOPE)}
      </p>
      <CapNote shown={shown.length} total={withLatency.length} what={t("charts.cap.what.rows_with_latency")} kind="page" />
      <PageNote onPage={rows.length} total={total} what={t("charts.page.rows")} />
    </div>
  );
}
