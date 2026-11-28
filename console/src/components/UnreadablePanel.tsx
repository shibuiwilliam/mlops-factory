import type { Measure } from "../api/client";
import { useT } from "../i18n/I18nProvider";
import { InfoChip } from "./InfoChip";
import { MeasureValue } from "./MeasureValue";

/**
 * A list the console could not read. It is shown as such, with the reason the API gave for it (the
 * measure of its total), and never as an empty table, which would read as "nothing recorded".
 */
export function UnreadablePanel({ what, reason }: { what: string; reason: Measure }) {
  const t = useT();
  return (
    <div className="notice notice-unreadable" role="note" data-unreadable="true">
      <strong>{t("components.unreadable.title", { what })}</strong>
      <InfoChip term="concept.unreadable" />
      <p>{t("components.unreadable.body")}</p>
      <p>
        {t("components.unreadable.reason")} <MeasureValue measure={reason} showMetric />
      </p>
    </div>
  );
}
