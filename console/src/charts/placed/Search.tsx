import type { LoopItem, SearchItem } from "../../api/client";
import { useT } from "../../i18n";
import { directionOf, drawnCount, loopEventsOf, trendPointsOfTrials } from "../adapters";
import { StateTimeline } from "../StateTimeline";
import { TrendLine } from "../TrendLine";

/**
 * The dev value of each trial of a search, in the order they ran. The values were chosen from among many tries, so the
 * chart is marked optimistic wherever it is drawn. A trial with no value breaks the line and is hatched; fewer than two
 * trials with a value is not a trend, so nothing is connected and the chart says why.
 */
export function TrialsTrend({ search }: { search: SearchItem }) {
  const t = useT();
  const { points, xName, unit, notDrawn } = trendPointsOfTrials(t, search.trials);
  const drawn = drawnCount(points);
  const few =
    points.length > 0 && drawn < 2
      ? t(drawn === 0 ? "charts.search.few_none" : "charts.search.few_one")
      : undefined;
  return (
    <div data-placed="trial-trend" data-search={search.loop_id}>
      <TrendLine
        title={t("charts.search.title")}
        term="concept.chart_trial_trend"
        level={4}
        points={points}
        xKind="trial"
        xName={xName === "study trial" ? t("charts.search.x_study_trial") : t("charts.search.x_proposal")}
        axisName={t("charts.search.axis")}
        unit={unit}
        direction={directionOf(search.direction)}
        notDrawn={notDrawn ?? few}
        keptWord={t("charts.search.kept")}
        optimistic
        emptyText={t("charts.search.empty")}
      />
      {search.trials_truncated ? (
        <p className="hint" data-chart-cap="true">
          {t("charts.search.truncated")}
        </p>
      ) : null}
    </div>
  );
}

/** The experiment loops of one request, oldest first: the last state each recorded, at its last event. */
export function LoopsTimeline({ loops }: { loops: readonly LoopItem[] }) {
  const t = useT();
  return (
    <div data-placed="loops-timeline">
      <StateTimeline
        title={t("charts.search.loops_title")}
        term="concept.chart_loop_timeline"
        level={4}
        events={loopEventsOf(t, loops)}
        emptyText={t("charts.search.loops_empty")}
      />
    </div>
  );
}
