import type { Measure } from "../api/client";
import { InfoChip } from "./InfoChip";
import { MeasureValue } from "./MeasureValue";

/**
 * A list the console could not read. It is shown as such, with the reason the API gave for it (the
 * measure of its total), and never as an empty table, which would read as "nothing recorded".
 */
export function UnreadablePanel({ what, reason }: { what: string; reason: Measure }) {
  return (
    <div className="notice notice-unreadable" role="note" data-unreadable="true">
      <strong>Unreadable: {what}</strong>
      <InfoChip term="concept.unreadable" />
      <p>The list could not be read, so nothing is shown: this is not an empty list.</p>
      <p>
        Reason: <MeasureValue measure={reason} showMetric />
      </p>
    </div>
  );
}
