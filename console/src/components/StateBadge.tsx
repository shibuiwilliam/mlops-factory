import { termId } from "../glossary";
import { NameChip, legendMark, useInLegend } from "./InfoChip";
import { STATE_LABEL, type MeasureState } from "./measure";

/**
 * The state of a value as words (never by colour alone): measured, not measured, refused. Beside a single value the
 * chip says what each means; inside a table (`LegendScope`) the table's one legend does (`data-legend`).
 */
export function StateBadge({ state, chip = true }: { state: MeasureState; chip?: boolean }) {
  const inLegend = useInLegend();
  return (
    <>
      <span
        className={`badge badge-${state === "not_measured" ? "unmeasured" : state}`}
        data-state-badge={state}
        {...legendMark(inLegend && chip, termId("state", state))}
      >
        {STATE_LABEL[state]}
      </span>
      {chip ? <NameChip kind="state" name={state} /> : null}
    </>
  );
}
