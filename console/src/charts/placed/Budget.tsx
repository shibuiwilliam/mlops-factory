import type { Row } from "../../api/client";
import { Num } from "../../format";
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
  const { items, skipped } = budgetMeterItemsOf(rows);
  const shown = items.slice(0, MAX_METERS);
  return (
    <div data-placed="budget-meter">
      <Meter
        title="Budget: committed and held against its limit"
        term="concept.chart_budget_meter"
        level={level}
        items={shown}
        emptyText="The ledger holds no limit with a committed amount to draw."
      />
      <p className="hint" data-chart-semantics="true">
        Held is reserved and not yet settled: the ledger counts it against the limit, so the meter does too (remaining = limit - committed - held).
      </p>
      {items.length > shown.length ? (
        <p className="hint" data-chart-cap="true">
          Meters: the first <Num value={shown.length} /> of <Num value={items.length} /> limits are drawn;{" "}
          {where === "ledger" ? "the table above lists all of them" : "the Ledger screen lists all of them"}.
        </p>
      ) : null}
      {skipped > 0 ? (
        <p className="hint" data-chart-skipped="true">
          <Num value={skipped} /> other {skipped === 1 ? "row" : "rows"} of the budget answer {skipped === 1 ? "has" : "have"} no committed amount (the Claude cost, the kill switch) and{" "}
          {skipped === 1 ? "is" : "are"} not drawn as a meter.
        </p>
      ) : null}
    </div>
  );
}
