import { STATE_LABEL, type MeasureState } from "./measure";

/** The state of a value as words (never by colour alone): measured, not measured, refused. */
export function StateBadge({ state }: { state: MeasureState }) {
  return (
    <span className={`badge badge-${state === "not_measured" ? "unmeasured" : state}`} data-state-badge={state}>
      {STATE_LABEL[state]}
    </span>
  );
}
