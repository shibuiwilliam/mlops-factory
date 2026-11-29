import type { LoopItem } from "../../api/client";
import { useT, type MessageKey } from "../../i18n";
import { barItemsOf } from "../adapters";
import { BarCompare } from "../BarCompare";
import { CapNote, MAX_CHARTS, PageNote } from "./common";

const WHAT: Readonly<Record<LoopItem["kind"], MessageKey>> = { experiment: "charts.cap.what.experiment_loops", development: "charts.cap.what.development_loops" };
const NONE: Readonly<Record<LoopItem["kind"], MessageKey>> = { experiment: "charts.loops.empty_experiment", development: "charts.loops.empty_development" };
const AXIS: Readonly<Record<"trials" | "fixes", MessageKey>> = { trials: "charts.loops.axis_trials", fixes: "charts.loops.axis_fixes" };

function Counter({ loops, kind, title, field }: { loops: readonly LoopItem[]; kind: LoopItem["kind"]; title: string; field: "trials" | "fixes" }) {
  const t = useT();
  const own = loops.filter((loop) => loop.kind === kind);
  const shown = own.slice(0, MAX_CHARTS);
  const bars = barItemsOf(t, shown.map((loop) => ({ id: loop.loop_id, label: loop.loop_id, measure: loop[field] })));
  return (
    <>
      <BarCompare
        title={title}
        term="concept.chart_loop_counters"
        level={4}
        items={bars.items}
        direction={null}
        axisName={t(AXIS[field])}
        unit={bars.unit}
        notDrawn={bars.notDrawn}
        emptyText={t(NONE[kind])}
      />
      <CapNote shown={shown.length} total={own.length} what={t(WHAT[kind])} kind="page" />
    </>
  );
}

/**
 * The counters of the loops of this page: the trials of each experiment loop and the fixes of each development loop (a
 * counter that does not apply to a kind is not drawn for it). The values are the ones the loop table prints.
 */
export function LoopCounters({ loops, total }: { loops: readonly LoopItem[]; total: number | null }) {
  const t = useT();
  return (
    <div data-placed="loop-counters">
      <Counter loops={loops} kind="experiment" title={t("charts.loops.title_trials")} field="trials" />
      <Counter loops={loops} kind="development" title={t("charts.loops.title_fixes")} field="fixes" />
      <PageNote onPage={loops.length} total={total} what={t("charts.page.loops")} />
    </div>
  );
}

/**
 * The trials of one experiment loop, on its own screen: the counter the loop list charts. Fixes are a development
 * loop's counter, so this screen has none (it says so).
 */
export function LoopTrials({ loop }: { loop: LoopItem }) {
  const t = useT();
  return (
    <div data-placed="loop-trials">
      <Counter loops={[loop]} kind="experiment" title={t("charts.loops.title_trials")} field="trials" />
    </div>
  );
}
