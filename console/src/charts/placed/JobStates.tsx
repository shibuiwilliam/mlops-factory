import type { AsyncJobs, Row } from "../../api/client";
import { barItemsOf, barItemsOfRow, rowLabel, rowLabels } from "../adapters";
import { BarCompare } from "../BarCompare";
import { CapNote, MAX_CHARTS, rawLabelAttributes } from "./common";

/** The total, then the five states the queue counts. The total is a bar of its own, drawn as the API gives it. */
const BARS = [{ id: "jobs", label: "all jobs", metric: "jobs" }, ...["waiting", "running", "succeeded", "failed", "lost"].map((state) => ({ id: state, label: state, metric: state }))];

/**
 * The jobs of each aggregate row of the queue: the total and the five states, one chart per row with that row's own counts
 * (nothing is summed across rows, and nothing is subtracted within one: every bar is a number the API gives). The states are
 * counted at different times (`waiting` at the dashboard's time, the others by the jobs' recorded state), so the bars need
 * not add up to the total; the chart says so and derives no figure from it. A state the row does not carry is a gap, never a 0.
 */
export function JobStateBars({ rows, level = 4 }: { rows: readonly Row[]; level?: 3 | 4 }) {
  const shown = rows.slice(0, MAX_CHARTS);
  return (
    <div data-placed="job-states">
      {shown.map((row) => {
        const bars = barItemsOfRow(row, BARS);
        return (
          <div key={row.id} data-placed-row={row.id} {...rawLabelAttributes(rowLabels(row, "all jobs"))}>
            <BarCompare
              title={`Jobs by state: ${rowLabel(row, "all jobs")}`}
              term="concept.chart_job_states"
              level={level}
              items={bars.items.map((item) => (item.id === "jobs" ? { ...item, role: "baseline" as const } : item))}
              direction={null}
              axisName="jobs"
              unit={bars.unit}
              notDrawn={bars.notDrawn}
            />
            <p className="hint" data-chart-states-note="true">
              The bars are the counts the queue reports: &quot;all jobs&quot; is the queue&apos;s own total, and the states are counted separately (waiting at the
              dashboard&apos;s time, the others by the jobs&apos; recorded state), so the five states need not add up to it. No figure is derived from them here.
            </p>
          </div>
        );
      })}
      <CapNote shown={shown.length} total={rows.length} what="queue rows" />
    </div>
  );
}

type StatusCounts = NonNullable<AsyncJobs["status_counts"]>;

/** The asynchronous inference jobs by status, from the job store's own counts (of the case filter, when one is chosen); absent or unreadable store: nothing is drawn, and it is said. */
export function AsyncStatusBars({ counts, store, caseFilter, level = 3 }: { counts: StatusCounts | null; store: AsyncJobs["store"]; caseFilter?: string | undefined; level?: 3 | 4 }) {
  const bars = barItemsOf((counts ?? []).map((entry) => ({ id: entry.status, label: entry.status, measure: entry.count })));
  return (
    <div data-placed="async-status">
      <BarCompare
        title={`Inference jobs by status (${caseFilter === undefined ? "all cases" : `case ${caseFilter}`})`}
        term="concept.chart_async_status"
        level={level}
        items={bars.items}
        direction={null}
        axisName="jobs"
        unit={bars.unit}
        notDrawn={bars.notDrawn}
        emptyText={
          counts === null
            ? store === "absent"
              ? "The job store does not exist: the job API was not used here, so there is no count to draw (this is not an empty list)."
              : "The job store cannot be read, so no count is drawn."
            : "The job store returned no count."
        }
      />
    </div>
  );
}
