import type { Row } from "../../api/client";
import { Num, formatNumber } from "../../format";
import { useT } from "../../i18n";
import { el, rich } from "../rich";
import { budgetMeterItemsOf } from "../adapters";
import { Meter } from "../Meter";
import { MAX_METERS } from "./common";

/**
 * The budget of the ledger as meters: what is committed AND what is held (reserved, not settled) against each limit. The
 * ledger refuses a new reservation when `limit - committed - held` is not enough, so the condition of a meter counts both. A
 * row with no committed amount (the Claude cost, the kill switch) is not a meter; it is counted and is in the table. At most
 * `MAX_METERS` are drawn (the rest is said), in the order the answer gives them.
 */
export function BudgetMeter({ rows, level = 4, where }: { rows: readonly Row[]; level?: 3 | 4; where: "ledger" | "overview" }) {
  const t = useT();
  const { items, skipped } = budgetMeterItemsOf(t, rows);
  const shown = items.slice(0, MAX_METERS);
  return (
    <div data-placed="budget-meter">
      <Meter
        title={t("charts.budget.title")}
        term="concept.chart_budget_meter"
        level={level}
        items={shown}
        emptyText={t("charts.budget.empty")}
      />
      <p className="hint" data-chart-semantics="true">
        {t("charts.budget.semantics")}
      </p>
      {items.length > shown.length ? (
        <p className="hint" data-chart-cap="true">
          {
            rich(t, where === "ledger" ? "charts.budget.cap_ledger" : "charts.budget.cap_overview", {
              shown: el(formatNumber(shown.length), <Num value={shown.length} />),
              total: el(formatNumber(items.length), <Num value={items.length} />),
            }).node
          }
        </p>
      ) : null}
      {skipped > 0 ? (
        <p className="hint" data-chart-skipped="true">
          {rich(t, skipped === 1 ? "charts.budget.skipped.one" : "charts.budget.skipped.other", { n: el(formatNumber(skipped), <Num value={skipped} />) }).node}
        </p>
      ) : null}
    </div>
  );
}
