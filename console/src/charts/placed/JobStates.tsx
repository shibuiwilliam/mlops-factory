import type { AsyncJobs, Row } from "../../api/client";
import { useT, type Translate } from "../../i18n";
import { barItemsOf, barItemsOfRow, rowLabel, rowLabels } from "../adapters";
import { BarCompare } from "../BarCompare";
import { CapNote, MAX_CHARTS, rawLabelAttributes } from "./common";

/** The total, then the five states the queue counts. The total is a bar of its own, drawn as the API gives it. The states are the queue's own names and read the same in every language. */
const jobBars = (t: Translate) => [
  { id: "jobs", label: t("charts.fallback.all_jobs"), metric: "jobs" },
  ...["waiting", "running", "succeeded", "failed", "lost"].map((state) => ({ id: state, label: state, metric: state })),
];

/**
 * The jobs of each aggregate row of the queue: the total and the five states, one chart per row with that row's own counts
 * (nothing is summed across rows, and nothing is subtracted within one: every bar is a number the API gives). The states are
 * counted at different times (`waiting` at the dashboard's time, the others by the jobs' recorded state), so the bars need
 * not add up to the total; the chart says so and derives no figure from it. A state the row does not carry is a gap, never a 0.
 */
export function JobStateBars({ rows, level = 4 }: { rows: readonly Row[]; level?: 3 | 4 }) {
  const t = useT();
  const shown = rows.slice(0, MAX_CHARTS);
  const fallback = t("charts.fallback.all_jobs");
  return (
    <div data-placed="job-states">
      {shown.map((row) => {
        const built = barItemsOfRow(t, row, jobBars(t));
        return (
          <div key={row.id} data-placed-row={row.id} {...rawLabelAttributes(rowLabels(row, fallback, t))}>
            <BarCompare
              title={t("charts.jobs.title", { label: rowLabel(row, fallback, t) })}
              term="concept.chart_job_states"
              level={level}
              items={built.items.map((item) => (item.id === "jobs" ? { ...item, role: "baseline" as const } : item))}
              direction={null}
              axisName={t("charts.jobs.axis")}
              unit={built.unit}
              notDrawn={built.notDrawn}
            />
            <p className="hint" data-chart-states-note="true">
              {t("charts.jobs.states_note", { all: fallback })}
            </p>
          </div>
        );
      })}
      <CapNote shown={shown.length} total={rows.length} what={t("charts.cap.what.queue_rows")} />
    </div>
  );
}

type StatusCounts = NonNullable<AsyncJobs["status_counts"]>;

/** The asynchronous inference jobs by status, from the job store's own counts (of the case filter, when one is chosen); absent or unreadable store: nothing is drawn, and it is said. */
export function AsyncStatusBars({ counts, store, caseFilter, level = 3 }: { counts: StatusCounts | null; store: AsyncJobs["store"]; caseFilter?: string | undefined; level?: 3 | 4 }) {
  const t = useT();
  const bars = barItemsOf(t, (counts ?? []).map((entry) => ({ id: entry.status, label: entry.status, measure: entry.count })));
  return (
    <div data-placed="async-status">
      <BarCompare
        title={t("charts.async.title", { scope: caseFilter === undefined ? t("charts.async.all_cases") : t("charts.async.case", { case: caseFilter }) })}
        term="concept.chart_async_status"
        level={level}
        items={bars.items}
        direction={null}
        axisName={t("charts.jobs.axis")}
        unit={bars.unit}
        notDrawn={bars.notDrawn}
        emptyText={
          counts === null
            ? store === "absent"
              ? t("charts.async.empty_absent")
              : t("charts.async.empty_unreadable")
            : t("charts.async.empty_none")
        }
      />
    </div>
  );
}
