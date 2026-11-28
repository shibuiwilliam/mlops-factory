import { useId, useState, type ReactNode } from "react";
import type { TermId } from "../glossary";
import { Heading } from "../components/Heading";
import { InfoChip } from "../components/InfoChip";
import { useT, type MessageKey } from "../i18n";
import { CHART_WIDTH, FONT_SMALL } from "./geometry";
import { DIRECTION_WORDS, type Direction } from "./types";
import { Tip, Txt } from "./ui";

/** The message of the note that goes with every dev value a search selected from (ADR-0073 decision 3, ADR-0069): never alone as an outcome. */
export const OPTIMISTIC_TEXT: MessageKey = "charts.frame.optimistic_text";
/** The message of the tag drawn inside the picture, so a copy of the picture alone still says it. */
export const OPTIMISTIC_TAG: MessageKey = "charts.frame.optimistic_tag";
const TAG_ROOM = 18;

/** The cells of a chart's table: a caption, a header row and the rows. The first cell of a row is its row header. */
export function DataTable({
  caption,
  columns,
  rows,
}: {
  caption: string;
  columns: readonly string[];
  rows: readonly { readonly key: string; readonly cells: readonly ReactNode[] }[];
}) {
  return (
    <table className="chart-table">
      <caption className="sr-only">{caption}</caption>
      <thead>
        <tr>
          {columns.map((column) => (
            <th key={column} scope="col">
              {column}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map((row) => (
          <tr key={row.key}>
            {row.cells.map((cell, index) =>
              index === 0 ? (
                <th key="row-header" scope="row">
                  {cell}
                </th>
              ) : (
                cell
              ),
            )}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export interface ChartFrameProps {
  /** which component this is (`data-chart`, for tests and styling) */
  kind: string;
  title: string;
  /** the concept the title names: ONE chip beside the title (a chart marked `optimistic` has one more, for that note) */
  term: TermId;
  level?: 2 | 3 | 4;
  /** what the picture shows, in words (the screen reader's description) */
  desc: string;
  direction?: Direction | null | undefined;
  optimistic?: boolean | undefined;
  /** true: nothing to draw; the frame says so and draws no table */
  empty?: boolean | undefined;
  emptyText?: string | undefined;
  /** the data cannot be drawn truthfully (for example values in different units): the frame says why and draws no picture */
  notDrawn?: string | undefined;
  height: number;
  /** the drawing (SVG children in a box `CHART_WIDTH` wide and `height` high) */
  children: ReactNode;
  /** the same values as a table */
  table: ReactNode;
  /** words under the picture: the key to its shapes, and every gap with its reason */
  notes?: ReactNode;
}

/**
 * The frame of every chart. Once, here: the title as a heading with its chip; the direction in words; the
 * "optimistic" note; an `<svg role="img">` named by its `<Tip>` and `<desc>`; the toggle "Show as table" that
 * swaps the drawing for the SAME values as an HTML table (the default is the drawing); and the explicit
 * "no data" state. The drawing is `viewBox`-based, so it scales with its box and wraps nothing. No `style`
 * attribute and no `<style>` element: the marks are classes of `styles.css` and SVG presentation attributes.
 */
export function ChartFrame(props: ChartFrameProps) {
  const t = useT();
  const uid = useId();
  const [asTable, setAsTable] = useState(false);
  const titleId = `${uid}-title`;
  const descId = `${uid}-desc`;
  const headingId = `${uid}-heading`;
  const viewId = `${uid}-view`;
  const notDrawn = props.notDrawn;
  const empty = props.empty === true || notDrawn !== undefined;
  const optimistic = props.optimistic === true;
  const room = optimistic ? TAG_ROOM : 0;
  const height = props.height + room;
  const directionWords = props.direction === null || props.direction === undefined ? null : t(DIRECTION_WORDS[props.direction]);
  const desc = `${props.desc}${directionWords === null ? "" : ` ${directionWords}`}${optimistic ? ` ${t(OPTIMISTIC_TEXT)}` : ""}`;
  return (
    <figure className="chart" data-chart={props.kind} data-view={asTable ? "table" : "chart"} {...(empty ? { "data-empty": "true" } : {})}>
      <Heading level={props.level ?? 3} id={headingId} term={props.term}>
        {props.title}
      </Heading>
      {props.direction === null || props.direction === undefined || directionWords === null ? null : (
        <p className="chart-direction" data-direction={props.direction}>
          {directionWords}
        </p>
      )}
      {optimistic ? (
        <p className="chart-optimistic" data-optimistic="true">
          {t(OPTIMISTIC_TEXT)}
          <InfoChip term="concept.optimistic_dev_value" />
        </p>
      ) : null}
      {empty ? (
        <>
          <svg className="chart-svg" viewBox={`0 0 ${CHART_WIDTH} 48`} role="img" aria-labelledby={`${titleId} ${descId}`} focusable="false">
            <Tip id={titleId}>{props.title}</Tip>
            <desc id={descId}>
              {notDrawn === undefined
                ? t("charts.frame.no_data_desc", { title: props.title, text: props.emptyText ?? t("charts.frame.nothing_recorded_desc") })
                : t("charts.frame.not_drawn_desc", { title: props.title, text: notDrawn })}
            </desc>
            <Txt className="chart-empty-text" x={CHART_WIDTH / 2} y={28} textAnchor="middle">
              {notDrawn === undefined ? t("charts.frame.no_data") : t("charts.frame.not_drawn")}
            </Txt>
          </svg>
          {notDrawn === undefined ? (
            <p className="chart-empty none" data-chart-empty="true">
              {t("charts.frame.no_data_line", { text: props.emptyText ?? t("charts.frame.nothing_recorded_line") })}
            </p>
          ) : (
            <p className="chart-empty notice notice-warn" data-chart-not-drawn="true">
              {t("charts.frame.not_drawn_line", { text: notDrawn })}
            </p>
          )}
        </>
      ) : (
        <>
          <div className="chart-actions">
            <button type="button" className="chart-toggle" aria-controls={viewId} onClick={() => { setAsTable(!asTable); }}>
              {asTable ? t("charts.frame.show_chart") : t("charts.frame.show_table")}
            </button>
          </div>
          <div id={viewId} className="chart-view">
            {asTable ? (
              <div className="chart-table-wrap" data-chart-table="true">
                {props.table}
              </div>
            ) : (
              <svg
                className="chart-svg"
                viewBox={`0 0 ${CHART_WIDTH} ${height}`}
                role="img"
                aria-labelledby={`${titleId} ${descId}`}
                focusable="false"
                data-chart-height={props.height}
              >
                <Tip id={titleId}>{props.title}</Tip>
                <desc id={descId}>{desc}</desc>
                {optimistic ? (
                  <Txt className="chart-tag" x={CHART_WIDTH - 2} y={FONT_SMALL + 1} textAnchor="end" data-optimistic-tag="true">
                    {t(OPTIMISTIC_TAG)}
                  </Txt>
                ) : null}
                <g transform={`translate(0 ${room})`}>{props.children}</g>
              </svg>
            )}
          </div>
          {props.notes === undefined ? null : <div className="chart-notes">{props.notes}</div>}
        </>
      )}
    </figure>
  );
}
