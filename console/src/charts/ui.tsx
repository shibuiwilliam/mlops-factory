/**
 * Small pieces every chart shares: class names, the hatched gap marker, the table cells that spell a datum the
 * same way the drawing does, and the internal link of a node.
 */
import type { ComponentProps, ReactNode } from "react";
import { Link } from "react-router";
import { Num, formatNumber } from "../format";
import { useT } from "../i18n";
import { FONT_SMALL, fitLabel, hatchSegments } from "./geometry";
import { gapText, isGap, type Interval, type Plotted } from "./types";

/** Class names from parts that are fixed strings (a lookup table, never text of the API). */
export function cx(...parts: readonly (string | false | null | undefined)[]): string {
  return parts.filter((part): part is string => typeof part === "string" && part !== "").join(" ");
}

/**
 * A link target the charts follow: an internal path of the console (`/models/...`). A scheme, a host, a
 * protocol-relative address or anything with a space is not a link, so a hostile value cannot send the browser
 * to another origin or run a script.
 */
export function internalPath(to: string | null | undefined): string | null {
  if (to === null || to === undefined) return null;
  return /^\/(?!\/)[^\s\\]*$/.test(to) ? to : null;
}

/** A node or a label that is a link when it has an internal target, else plain. */
export function MaybeLink({ to, label, children }: { to: string | null | undefined; label: string; children: ReactNode }) {
  const target = internalPath(to);
  if (target === null) return <>{children}</>;
  return (
    <Link to={target} className="chart-link" aria-label={label}>
      {children}
    </Link>
  );
}

/**
 * SVG text, followed by a plain space in the markup (SVG ignores it). The text of a page is read as a string (by a screen
 * reader's "all text" view, by a copy, by a test), and without the space the number of one label runs into the next
 * label: `0.812` and `95% CI` read as `0.81295% CI`.
 */
export function Txt(props: ComponentProps<"text">) {
  return (
    <>
      <text {...props} />{" "}
    </>
  );
}

/**
 * An SVG `<title>` (the full text of a mark), followed by a plain space in the markup (SVG ignores it), for the same
 * reason as `Txt`: the title's number must not run into the number of the label after it.
 */
export function Tip(props: ComponentProps<"title">) {
  return (
    <>
      <title {...props} />{" "}
    </>
  );
}

/** A gap marker: a hatched, dashed box. It has no height that could read as a value; it is the absence of one. */
export function HatchBox({ x, y, width, height, label }: { x: number; y: number; width: number; height: number; label: string }) {
  return (
    <g data-gap-mark="true">
      <Tip>{label}</Tip>
      {hatchSegments(x, y, width, height).map((s) => (
        <line key={[s.x1, s.y1].join(",")} className="chart-hatch" x1={s.x1} y1={s.y1} x2={s.x2} y2={s.y2} />
      ))}
      <rect className="chart-gap-box" x={x} y={y} width={width} height={height} />
    </g>
  );
}

/** The gap's words as SVG text, cut to `maxWidth`; the full words are in the `<title>`. */
export function GapText({
  text,
  x,
  y,
  maxWidth,
  anchor = "start",
  size = FONT_SMALL,
}: {
  text: string;
  x: number;
  y: number;
  maxWidth: number;
  anchor?: "start" | "middle" | "end";
  size?: number;
}) {
  const fitted = fitLabel(text, maxWidth, size);
  return (
    <Txt className="chart-gap-text" x={x} y={y} textAnchor={anchor} data-gap-text="true">
      <Tip>{text}</Tip>
      {fitted.text}
    </Txt>
  );
}

/** A value cell of the table: the number as `Num` shows it (the SVG label uses `formatNumber`: the same text), or the gap's words. */
export function ValueCell({ plotted, cellKey }: { plotted: Plotted; cellKey: string }) {
  const t = useT();
  if (isGap(plotted)) {
    return (
      <td className="chart-gap-cell" data-table-gap={cellKey}>
        {gapText(plotted, t)}
      </td>
    );
  }
  return (
    <td data-table-value={cellKey}>
      <Num value={plotted.amount} />
    </td>
  );
}

/** One end of an interval as a table cell: a number, or why there is none. */
export function IntervalCell({ plotted, which, cellKey }: { plotted: Plotted; which: keyof Interval; cellKey: string }) {
  const t = useT();
  if (isGap(plotted)) return <td className="none">{t("charts.cell.no_value_no_interval")}</td>;
  if (plotted.interval === null) {
    return <td className="none">{plotted.intervalInvalid ? t("charts.cell.interval_not_valid") : t("charts.cell.no_interval")}</td>;
  }
  return (
    <td data-table-value={`${cellKey}:${which}`}>
      <Num value={plotted.interval[which]} />
    </td>
  );
}

/** The number as the drawing prints it (the same text `Num` prints in the table). */
export function shown(amount: number): string {
  return formatNumber(amount);
}
