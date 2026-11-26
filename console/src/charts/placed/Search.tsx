import type { LoopItem, SearchItem } from "../../api/client";
import { directionOf, drawnCount, loopEventsOf, trendPointsOfTrials } from "../adapters";
import { StateTimeline } from "../StateTimeline";
import { TrendLine } from "../TrendLine";

/**
 * The dev value of each trial of a search, in the order they ran. The values were chosen from among many tries, so the
 * chart is marked optimistic wherever it is drawn. A trial with no value breaks the line and is hatched; fewer than two
 * trials with a value is not a trend, so nothing is connected and the chart says why.
 */
export function TrialsTrend({ search }: { search: SearchItem }) {
  const { points, xName, unit, notDrawn } = trendPointsOfTrials(search.trials);
  const drawn = drawnCount(points);
  const few =
    points.length > 0 && drawn < 2
      ? `${drawn === 0 ? "No trial has" : "Only one trial has"} a dev value: one point is not a trend, so no line is drawn. The trials are in the table below.`
      : undefined;
  return (
    <div data-placed="trial-trend" data-search={search.loop_id}>
      <TrendLine
        title="Dev value of the trials"
        term="concept.chart_trial_trend"
        level={4}
        points={points}
        xKind="trial"
        xName={xName}
        axisName="dev value"
        unit={unit}
        direction={directionOf(search.direction)}
        notDrawn={notDrawn ?? few}
        keptWord="adopted or kept"
        optimistic
        emptyText="No trial was recorded, so there is no series."
      />
      {search.trials_truncated ? (
        <p className="hint" data-chart-cap="true">
          Only the trials listed are drawn: the search has more.
        </p>
      ) : null}
    </div>
  );
}

/** The experiment loops of one request, oldest first: the last state each recorded, at its last event. */
export function LoopsTimeline({ loops }: { loops: readonly LoopItem[] }) {
  return (
    <div data-placed="loops-timeline">
      <StateTimeline
        title="Loops of this request, oldest first"
        term="concept.chart_loop_timeline"
        level={4}
        events={loopEventsOf(loops)}
        emptyText="No experiment loop is on record for this request."
      />
    </div>
  );
}
