/**
 * What every placed chart shares (Y17): the cap on how many charts one screen draws from a long list, and the sentences
 * that say what a chart covers (a cap, a page). The charts consume the SAME parsed answer as the table of their screen:
 * nothing here adds, averages or re-counts a value.
 */
import type { ReactNode } from "react";
import { Num } from "../../format";
import { NO_CHART_FOR, NOT_CHARTED } from "../placement";
import type { RowLabel } from "../adapters";

/** At most this many charts (or bars) are drawn from one list; the table of the screen still lists every row. */
export const MAX_CHARTS = 6;
/** At most this many budget meters are drawn (a request has a scope of its own, so the rows are not few). */
export const MAX_METERS = 8;

/** Said under a list of charts when the list is longer than what is drawn: the rest is in the table. */
export function CapNote({ shown, total, what, of = "answer" }: { shown: number; total: number; what: string; of?: "answer" | "page" }) {
  if (total <= shown) return null;
  return (
    <p className="hint" data-chart-cap="true">
      Charts: the first <Num value={shown} /> of the <Num value={total} /> {what} of this {of} are drawn; the table lists {of === "page" ? "the whole page" : "all of them"}.
    </p>
  );
}

/**
 * Said under the chart of a PAGED list: it draws the rows of this page only, never the other pages, and the answer has
 * `total` rows in all (null: the answer does not measure its total, and that is said). A page total is never the answer's.
 */
export function PageNote({ onPage, total, what }: { onPage: number; total: number | null; what: string }) {
  return (
    <p className="hint" data-chart-page="true">
      This chart covers this page only: <Num value={onPage} /> {what} of {total === null ? "an unmeasured total" : <Num value={total} />} in all. The other pages are not drawn.
    </p>
  );
}

/**
 * Said on a screen (or a part of one) where there is no series to chart (S3): the reason is the inventory's own sentence
 * (`NOT_CHARTED` for a whole screen, `NO_CHART_FOR` for a part), read from there so that the screen and the inventory cannot
 * drift apart. `children` are for a link to where the series is.
 */
export function NotChartedNote({ of, children }: { of: string; children?: ReactNode }) {
  const why = NOT_CHARTED[of] ?? NO_CHART_FOR[of];
  if (why === undefined) throw new Error(`no reason is recorded for the screen ${of}`);
  return (
    <p className="hint" data-not-charted={of}>
      No chart here: {why}.{children === undefined ? null : <> {children}</>}
    </p>
  );
}

/** The attributes of a chart's wrapper that keep the full text of its label when the label is shortened (a digest). */
export function rawLabelAttributes(label: RowLabel): { title?: string; "data-raw-label"?: string } {
  return label.short === label.full ? {} : { title: label.full, "data-raw-label": label.full };
}
