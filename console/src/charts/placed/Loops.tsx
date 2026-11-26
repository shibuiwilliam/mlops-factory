import type { LoopItem } from "../../api/client";
import { barItemsOf } from "../adapters";
import { BarCompare } from "../BarCompare";
import { CapNote, MAX_CHARTS, PageNote } from "./common";

function Counter({ loops, kind, title, field }: { loops: readonly LoopItem[]; kind: LoopItem["kind"]; title: string; field: "trials" | "fixes" }) {
  const own = loops.filter((loop) => loop.kind === kind);
  const shown = own.slice(0, MAX_CHARTS);
  const bars = barItemsOf(shown.map((loop) => ({ id: loop.loop_id, label: loop.loop_id, measure: loop[field] })));
  return (
    <>
      <BarCompare
        title={title}
        term="concept.chart_loop_counters"
        level={4}
        items={bars.items}
        direction={null}
        axisName={field}
        unit={bars.unit}
        notDrawn={bars.notDrawn}
        emptyText={`No ${kind} loop is on this page.`}
      />
      <CapNote shown={shown.length} total={own.length} what={`${kind} loops`} of="page" />
    </>
  );
}

/**
 * The counters of the loops of this page: the trials of each experiment loop and the fixes of each development loop (a
 * counter that does not apply to a kind is not drawn for it). The values are the ones the loop table prints.
 */
export function LoopCounters({ loops, total }: { loops: readonly LoopItem[]; total: number | null }) {
  return (
    <div data-placed="loop-counters">
      <Counter loops={loops} kind="experiment" title="Trials per experiment loop" field="trials" />
      <Counter loops={loops} kind="development" title="Fixes per development loop" field="fixes" />
      <PageNote onPage={loops.length} total={total} what="loops" />
    </div>
  );
}
