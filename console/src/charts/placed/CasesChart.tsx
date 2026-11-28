import type { CaseItem } from "../../api/client";
import { useT } from "../../i18n";
import { barItemsOf } from "../adapters";
import { BarCompare } from "../BarCompare";

/** The number of candidates of each case, from the same `candidate_count` the case panels print. */
export function CasesChart({ items, level = 3 }: { items: readonly CaseItem[]; level?: 3 | 4 }) {
  const t = useT();
  const bars = barItemsOf(t, items.map((item) => ({ id: item.case, label: item.case, measure: item.candidate_count })));
  return (
    <div data-placed="cases-candidates">
      <BarCompare
        title={t("charts.cases.title")}
        term="concept.chart_cases_candidates"
        level={level}
        items={bars.items}
        direction={null}
        axisName={t("charts.cases.axis")}
        unit={bars.unit}
        notDrawn={bars.notDrawn}
        emptyText={t("charts.cases.empty")}
      />
    </div>
  );
}
