import { termId } from "../glossary";
import { NameChip, legendMark, useInLegend } from "./InfoChip";
import { useT } from "../i18n/I18nProvider";
import { stateLabel, type MeasureState } from "./measure";

/**
 * The state of a value as words (never by colour alone): measured, not measured, refused. Beside a single value the
 * chip says what each means; inside a table (`LegendScope`) the table's one legend does (`data-legend`).
 */
export function StateBadge({ state, chip = true }: { state: MeasureState; chip?: boolean }) {
  const t = useT();
  const inLegend = useInLegend();
  return (
    <>
      <span
        className={`badge badge-${state === "not_measured" ? "unmeasured" : state}`}
        data-state-badge={state}
        {...legendMark(inLegend && chip, termId("state", state))}
      >
        {stateLabel(state, t)}
      </span>
      {chip ? <NameChip kind="state" name={state} /> : null}
    </>
  );
}
