import { useT } from "../i18n/I18nProvider";
import { describeDateTime } from "./datetime";

/**
 * A time as the screen shows it (see `datetime.ts`). Empty or missing is said ("not recorded"), never blank
 * and never 1970. The original text stays in the `title` and `data-raw`; a real instant is a `<time>` element.
 * The words (not recorded, original, invalid date) are the console's, in the language of the screen; the
 * original value and the digits are not translated.
 */
export function Time({ value, missing }: { value: string | number | null | undefined; missing?: string }) {
  const t = useT();
  if (value === null || value === undefined || value === "") return <>{missing ?? t("format.time.not_recorded")}</>;
  const shown = describeDateTime(value, { t });
  if (shown.kind === "invalid") {
    return (
      <span className="time time-invalid" data-raw={shown.raw}>
        {shown.text}
      </span>
    );
  }
  const title = t("format.time.original", { raw: shown.raw });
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
