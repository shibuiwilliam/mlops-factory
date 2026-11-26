import { describeNumber, describeParameter } from "./number";

/**
 * A number as the screen shows it (see `number.ts`). When the shown text is shorter than the value (it was
 * rounded), the exact value stays reachable in the `title` and in `data-raw`; an unchanged value is plain
 * text, so counts, ids and versions look exactly as before. `parameter` is for a tuning parameter, whose tiny
 * values are shown exactly (`describeParameter`).
 */
export function Num({ value, parameter = false }: { value: number | string; parameter?: boolean }) {
  const shown = parameter && typeof value === "number" ? describeParameter(value) : describeNumber(value);
  if (!shown.changed) return <>{shown.text}</>;
  return (
    <span className="num" title={`exact value: ${shown.raw}`} data-raw={shown.raw}>
      {shown.text}
    </span>
  );
}
