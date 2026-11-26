import { termId } from "../glossary";
import { NameChip, legendMark, useInLegend } from "./InfoChip";

/**
 * The status of a workflow, stage, loop or job as words (never by colour alone). The status is a closed word of
 * the API; it is shown as text and only marks the element with a data attribute (a style is never built from it).
 * The chip after it explains the word; inside a table the table's legend does.
 */
export function StatusBadge({ status }: { status: string | null | undefined }) {
  const inLegend = useInLegend();
  const missing = status === null || status === undefined || status === "";
  const shown = missing ? "not recorded" : status.replaceAll("_", " ");
  const word = missing ? "not_recorded" : status;
  return (
    <>
      <span className="badge" data-status={status ?? "none"} {...legendMark(inLegend, termId("word", word))}>
        {shown}
      </span>
      <NameChip kind="word" name={word} />
    </>
  );
}
