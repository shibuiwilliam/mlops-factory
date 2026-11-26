import { describeDateTime } from "./datetime";

/**
 * A time as the screen shows it (see `datetime.ts`). Empty or missing is said ("not recorded"), never blank
 * and never 1970. The original text stays in the `title` and `data-raw`; a real instant is a `<time>` element.
 */
export function Time({ value, missing = "not recorded" }: { value: string | number | null | undefined; missing?: string }) {
  if (value === null || value === undefined || value === "") return <>{missing}</>;
  const shown = describeDateTime(value);
  if (shown.kind === "invalid") {
    return (
      <span className="time time-invalid" data-raw={shown.raw}>
        {shown.text}
      </span>
    );
  }
  const title = `original: ${shown.raw}`;
  return shown.iso === null ? (
    <span className="time" title={title} data-raw={shown.raw}>
      {shown.text}
    </span>
  ) : (
    <time className="time" dateTime={shown.iso} title={title} data-raw={shown.raw}>
      {shown.text}
    </time>
  );
}
