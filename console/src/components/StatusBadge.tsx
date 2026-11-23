/**
 * The status of a workflow, stage, loop or job as words (never by colour alone). The status is a closed word of
 * the API; it is shown as text and only marks the element with a data attribute (a style is never built from it).
 */
export function StatusBadge({ status }: { status: string | null | undefined }) {
  const shown = status === null || status === undefined || status === "" ? "not recorded" : status.replaceAll("_", " ");
  return (
    <span className="badge" data-status={status ?? "none"}>
      {shown}
    </span>
  );
}

/** A time the API may not have (a job that has not started has no start time): said, never 1970 or blank. */
export function timeText(time: string | null | undefined): string {
  return time === null || time === undefined || time === "" ? "not recorded" : time;
}
