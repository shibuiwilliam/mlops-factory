import type { Row } from "../../api/client";
import { barItemsOfRow, carriesAny, rowLabel, rowLabels } from "../adapters";
import { BarCompare } from "../BarCompare";
import { CapNote, MAX_CHARTS, PageNote, rawLabelAttributes } from "./common";

const LATENCY = [
  { id: "inference_latency_p50", label: "p50", metric: "inference_latency_p50" },
  { id: "inference_latency_p95", label: "p95", metric: "inference_latency_p95" },
];

/** What the latency covers, in words (docs of the dashboard: `n_lat` counts the attempts that answered ok). */
export const LATENCY_SCOPE =
  "Latency is of the requests that were answered (status ok) only: errors, timeouts and rejections are not timed here, so this chart does not show them; see the error rate in the table.";

/**
 * The latency percentiles of each aggregate row of THIS PAGE that has them (lower is better), each bar named with the
 * number of answered requests behind it. They cover answered requests only, and this page only: both are said.
 */
export function InferenceLatency({ rows, total, level = 3 }: { rows: readonly Row[]; total: number | null; level?: 3 | 4 }) {
  const withLatency = rows.filter((row) => carriesAny(row, LATENCY.map((entry) => entry.metric)));
  const shown = withLatency.slice(0, MAX_CHARTS);
  return (
    <div data-placed="inference-latency">
      {shown.length === 0 ? (
        <BarCompare
          title="Latency of answered requests"
          term="concept.chart_inference_latency"
          level={level}
          items={[]}
          direction="lower_is_better"
          axisName="latency of answered requests"
          emptyText="No row of this page carries a latency, so nothing is drawn."
        />
      ) : (
        shown.map((row) => {
          const bars = barItemsOfRow(row, LATENCY, { withN: true });
          return (
            <div key={row.id} data-placed-row={row.id} {...rawLabelAttributes(rowLabels(row, "all requests"))}>
              <BarCompare
                title={`Latency of answered requests: ${rowLabel(row, "all requests")}`}
                term="concept.chart_inference_latency"
                level={level}
                items={bars.items}
                direction="lower_is_better"
                axisName="latency of answered requests"
                unit={bars.unit}
                notDrawn={bars.notDrawn}
              />
            </div>
          );
        })
      )}
      <p className="hint" data-chart-latency-scope="true">
        {LATENCY_SCOPE}
      </p>
      <CapNote shown={shown.length} total={withLatency.length} what="rows with a latency" of="page" />
      <PageNote onPage={rows.length} total={total} what="rows" />
    </div>
  );
}
