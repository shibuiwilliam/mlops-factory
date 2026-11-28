import type { TermId } from "../glossary";
import { ChartFrame, DataTable } from "./ChartFrame";
import { CHART_WIDTH, FONT, FONT_SMALL, axisOf, extentOf, fitLabel, linear, squeeze, textWidth, type Axis } from "./geometry";
import { isGap, plot, type Direction, type Plotted, type Datum } from "./types";
import { GapText, HatchBox, IntervalCell, Tip, Txt, ValueCell, shown } from "./ui";
import { formatNumber } from "../format";
import { useT, type MessageKey, type Translate } from "../i18n";
import { rich, el } from "./rich";

export type BarRole = "candidate" | "baseline" | "other";

export interface BarItem {
  /** stable key of the item (also the key of its numbers in the picture and in the table) */
  readonly id: string;
  readonly label: string;
  readonly datum: Datum;
  /** candidate: a solid bar; baseline: an outlined bar; the role is also a word in the table */
  readonly role?: BarRole | undefined;
}

export interface BarCompareProps {
  title: string;
  term: TermId;
  level?: 2 | 3 | 4;
  items: readonly BarItem[];
  /** which way a better value lies (null: no direction applies, for example a count) */
  direction: Direction | null;
  /** the name of what the bars measure: it heads the value column of the table and is printed under the axis */
  axisName: string;
  /** the unit of every value (they share one); missing: none */
  unit?: string | undefined;
  reference?: { readonly label: string; readonly amount: number } | undefined;
  orientation?: "horizontal" | "vertical";
  /** the values are dev values of a search's best trial: marked optimistic (ADR-0069) */
  optimistic?: boolean;
  emptyText?: string;
  /** the values cannot be drawn together (for example different units): the chart says why and draws nothing */
  notDrawn?: string | undefined;
}

const BAR_CLASS: Readonly<Record<BarRole, string>> = {
  candidate: "chart-bar chart-bar-candidate",
  baseline: "chart-bar chart-bar-baseline",
  other: "chart-bar chart-bar-other",
};
const ROLE_WORD: Readonly<Record<BarRole, MessageKey>> = { candidate: "charts.bar.role.candidate", baseline: "charts.bar.role.baseline", other: "charts.bar.role.other" };

const ROW_H = 40;
const TOP = 26;
const LABEL_W = 108;
const PLOT_X0 = 118;
const MIN_VALUE_W = 116;
const MAX_VALUE_W = 190;
const BAR_T = 16;
const GAP_W = 26;
/** A vertical chart wider than this many bars falls back to the horizontal one: its words would run into each other. */
export const MAX_VERTICAL = 6;
const V_PLOT_X0 = 46;
const V_PLOT_X1 = CHART_WIDTH - 8;
const V_PLOT_H = 170;

function roleOf(item: BarItem): BarRole {
  return item.role ?? "other";
}

interface Row {
  readonly item: BarItem;
  readonly plotted: Plotted;
}

/** The numbers the axis must hold: 0 (a bar starts at 0), every value, every drawn whisker and the reference. */
function axisFor(rows: readonly Row[], reference: number | undefined): Axis | null {
  const numbers: number[] = [0];
  let any = false;
  for (const { plotted } of rows) {
    if (plotted.kind !== "point") continue;
    any = true;
    numbers.push(plotted.amount);
    if (plotted.interval !== null) numbers.push(plotted.interval.low, plotted.interval.high);
  }
  if (!any) return null; // nothing measured: no axis is drawn (a scale would be invented)
  if (reference !== undefined && Number.isFinite(reference)) numbers.push(reference);
  const extent = extentOf(numbers) ?? [0, 1];
  return axisOf(extent[0], extent[1], 4);
}

/** The text of the interval line (`95% CI a to b`), with the exact numbers' display. */
function ciText(plotted: Extract<Plotted, { kind: "point" }>, t: Translate): string | null {
  return plotted.interval === null ? null : t("charts.bar.ci_inline", { low: shown(plotted.interval.low), high: shown(plotted.interval.high) });
}

/**
 * Bars for a set of labelled values, with optional 95% confidence whiskers and an optional reference line (a
 * baseline). A bar starts at 0. A value that was not measured or was refused is NOT a bar and not a zero: it is a
 * hatched marker with its words and its reason (and a measured 0 is a real zero, with a tick at the axis). When
 * nothing is measured no axis is drawn at all. An interval that does not hold its value is not drawn, and the chart
 * says so. The direction of "better" is in words above the picture, and a selected dev value is marked optimistic.
 */
export function BarCompare(props: BarCompareProps) {
  const t = useT();
  const rows: Row[] = props.items.map((item) => ({ item, plotted: plot(item.datum, t) }));
  const vertical = props.orientation === "vertical" && rows.length <= MAX_VERTICAL;
  const refAmount = props.reference !== undefined && Number.isFinite(props.reference.amount) ? props.reference.amount : undefined;
  const axis = axisFor(rows, refAmount);
  const gaps = rows.filter((row) => isGap(row.plotted));
  const invalid = rows.filter((row) => row.plotted.kind === "point" && row.plotted.intervalInvalid);
  const measuredCount = rows.length - gaps.length;
  const fellBack = props.orientation === "vertical" && !vertical;
  const unitWords = props.unit === undefined || props.unit === "" ? "" : t("charts.in_unit", { unit: props.unit });

  // the horizontal layout: the value column is as wide as its widest text (up to a limit, then the text is squeezed)
  let needed = 0;
  for (const { plotted } of rows) {
    if (plotted.kind !== "point") continue;
    needed = Math.max(needed, textWidth(shown(plotted.amount), FONT, true));
    const ci = ciText(plotted, t);
    needed = Math.max(needed, ci === null ? (plotted.intervalInvalid ? textWidth(t("charts.bar.interval_not_valid"), FONT_SMALL) : 0) : textWidth(ci, FONT_SMALL));
  }
  const valueW = Math.min(MAX_VALUE_W, Math.max(MIN_VALUE_W, Math.ceil(needed) + 4));
  const plotX1 = CHART_WIDTH - valueW - 8;

  const desc = [
    t(vertical ? "charts.bar.desc.vertical" : "charts.bar.desc.horizontal", {
      axis: props.axisName,
      unit: unitWords,
      items: t(rows.length === 1 ? "charts.bar.items.one" : "charts.bar.items.other", { n: rows.length }),
      measured: measuredCount,
    }),
    axis !== null ? t("charts.axis_runs", { from: axis.labels[0] ?? "", to: axis.labels[axis.labels.length - 1] ?? "" }) : t("charts.bar.desc.no_axis"),
    gaps.length > 0 ? t("charts.bar.desc.gaps", { n: gaps.length }) : "",
    invalid.length > 0 ? t(invalid.length === 1 ? "charts.invalid_intervals.one" : "charts.invalid_intervals.other", { n: invalid.length }) : "",
    refAmount !== undefined && props.reference !== undefined && axis !== null ? t("charts.bar.desc.reference", { label: props.reference.label, value: formatNumber(refAmount) }) : "",
    fellBack ? t("charts.bar.desc.fell_back") : "",
  ]
    .filter((part) => part !== "")
    .join(" ");

  const rolesUsed = new Set(rows.map((row) => roleOf(row.item)));
  const showRoles = props.items.some((item) => item.role !== undefined);

  const height = vertical ? TOP + V_PLOT_H + 62 : TOP + rows.length * ROW_H + (axis === null ? 6 : 42);
  const valueHeader =
    props.unit === undefined || props.unit === "" ? t("charts.table.amount", { axis: props.axisName }) : t("charts.table.amount_unit", { axis: props.axisName, unit: props.unit });

  const table = (
    <DataTable
      caption={t("charts.bar.caption", { title: props.title })}
      columns={[t("charts.table.item"), ...(showRoles ? [t("charts.table.role")] : []), valueHeader, t("charts.table.ci_low"), t("charts.table.ci_high")]}
      rows={[
        ...rows.map(({ item, plotted }) => ({
          key: item.id,
          cells: [
            item.label,
            ...(showRoles ? [<td key="role">{t(ROLE_WORD[roleOf(item)])}</td>] : []),
            <ValueCell key="v" plotted={plotted} cellKey={item.id} />,
            <IntervalCell key="lo" plotted={plotted} which="low" cellKey={item.id} />,
            <IntervalCell key="hi" plotted={plotted} which="high" cellKey={item.id} />,
          ],
        })),
        ...(props.reference !== undefined && refAmount !== undefined
          ? [
              {
                key: "reference",
                cells: [
                  t("charts.bar.reference_row", { label: props.reference.label }),
                  ...(showRoles ? [<td key="role">{t("charts.bar.role.reference")}</td>] : []),
                  <ValueCell key="v" plotted={{ kind: "point", amount: refAmount, interval: null, intervalInvalid: false }} cellKey="reference" />,
                  <td key="lo" className="none">
                    {t("charts.bar.not_applicable")}
                  </td>,
                  <td key="hi" className="none">
                    {t("charts.bar.not_applicable")}
                  </td>,
                ],
              },
            ]
          : []),
      ]}
    />
  );

  const notes = (
    <>
      <p className="hint chart-key" data-chart-key="true">
        {t("charts.bar.key", {
          parts: [
            t("charts.bar.key.bar"),
            rolesUsed.has("candidate") && showRoles ? t("charts.bar.key.candidate") : "",
            rolesUsed.has("baseline") ? t("charts.bar.key.baseline") : "",
            rolesUsed.has("other") && showRoles ? t("charts.bar.key.other") : "",
            rows.some((row) => row.plotted.kind === "point" && row.plotted.interval !== null) ? t("charts.bar.key.whisker") : "",
            invalid.length > 0 ? t("charts.bar.key.no_whisker") : "",
            refAmount !== undefined && axis !== null ? t("charts.bar.key.reference") : "",
            gaps.length > 0 ? t("charts.bar.key.hatched") : "",
          ]
            .filter((part) => part !== "")
            .join("; "),
        })}
      </p>
      {axis === null ? (
        <p className="hint" data-chart-allgaps="true">
          {t("charts.bar.nothing_to_draw")}
        </p>
      ) : null}
      {gaps.length > 0 ? (
        <ul className="plain chart-gaps" data-chart-gaps="true">
          {gaps.map(({ item, plotted }) => (
            <li key={item.id}>
              {t("charts.bar.gap_item", { label: item.label, gap: isGap(plotted) ? t("charts.gap.word_reason", { word: plotted.word, reason: plotted.reason }) : "" })}
            </li>
          ))}
        </ul>
      ) : null}
      {invalid.length > 0 ? (
        <ul className="plain chart-gaps" data-chart-invalid="true">
          {invalid.map(({ item }) => (
            <li key={item.id}>{t("charts.interval.invalid_item", { label: item.label })}</li>
          ))}
        </ul>
      ) : null}
    </>
  );

  return (
    <ChartFrame
      kind="bar-compare"
      title={props.title}
      term={props.term}
      desc={desc}
      direction={props.direction}
      optimistic={props.optimistic}
      empty={rows.length === 0}
      emptyText={props.emptyText}
      notDrawn={props.notDrawn}
      height={height}
      table={table}
      notes={notes}
      {...(props.level === undefined ? {} : { level: props.level })}
    >
      {vertical ? (
        <VerticalBars rows={rows} axis={axis} reference={props.reference} refAmount={refAmount} />
      ) : (
        <HorizontalBars rows={rows} axis={axis} reference={props.reference} refAmount={refAmount} valueW={valueW} plotX1={plotX1} axisName={props.axisName} unit={props.unit} />
      )}
    </ChartFrame>
  );
}

interface BarsProps {
  rows: readonly Row[];
  axis: Axis | null;
  reference: BarCompareProps["reference"];
  refAmount: number | undefined;
}

function HorizontalBars({ rows, axis, reference, refAmount, valueW, plotX1, axisName, unit }: BarsProps & { valueW: number; plotX1: number; axisName: string; unit: string | undefined }) {
  const t = useT();
  const valueX = plotX1 + 8;
  const x = axis === null ? null : linear([axis.lo, axis.hi], [PLOT_X0, plotX1]);
  const zero = x === null ? PLOT_X0 : x(0);
  const bottom = TOP + rows.length * ROW_H;
  const name = `${axisName}${unit === undefined || unit === "" ? "" : ` (${unit})`}`;
  const fittedName = fitLabel(name, plotX1 - PLOT_X0, FONT_SMALL);
  return (
    <g data-orientation="horizontal">
      {axis !== null && x !== null
        ? axis.ticks.map((tick, i) => (
            <g key={tick}>
              <line className="chart-grid" x1={x(tick)} y1={TOP} x2={x(tick)} y2={bottom} />
              <Txt className="chart-axis-text" x={x(tick)} y={bottom + 14} textAnchor="middle" data-tick={tick}>
                {axis.labels[i]}
              </Txt>
            </g>
          ))
        : null}
      {axis !== null ? (
        <>
          <line className="chart-zero" x1={zero} y1={TOP} x2={zero} y2={bottom} />
          <Txt className="chart-axis-name" x={(PLOT_X0 + plotX1) / 2} y={bottom + 30} textAnchor="middle" data-axis-name="true">
            {fittedName.truncated ? <Tip>{name}</Tip> : null}
            {fittedName.text}
          </Txt>
        </>
      ) : null}
      {reference !== undefined && refAmount !== undefined && x !== null ? (
        <g data-reference="true">
          <Tip>{`${reference.label}: ${formatNumber(refAmount)}`}</Tip>
          <line className="chart-reference" x1={x(refAmount)} y1={TOP - 4} x2={x(refAmount)} y2={bottom} data-x={x(refAmount)} />
          <Txt className="chart-axis-text" x={x(refAmount)} y={TOP - 8} textAnchor="middle">
            {fitLabel(reference.label, 120, FONT_SMALL).truncated ? <Tip>{reference.label}</Tip> : null}
            {fitLabel(reference.label, 120, FONT_SMALL).text}
          </Txt>
        </g>
      ) : null}
      {rows.map(({ item, plotted }, index) => {
        const cy = TOP + index * ROW_H + ROW_H / 2;
        const label = fitLabel(item.label, LABEL_W, FONT);
        return (
          <g key={item.id} data-bar-row={item.id}>
            <Txt className="chart-label" x={2} y={cy + 4} data-label-id={item.id}>
              {label.truncated ? <Tip>{item.label}</Tip> : null}
              {label.text}
            </Txt>
            {plotted.kind === "point" && x !== null ? (
              <>
                <rect
                  className={BAR_CLASS[roleOf(item)]}
                  x={Math.min(zero, x(plotted.amount))}
                  y={cy - BAR_T / 2}
                  width={Math.abs(x(plotted.amount) - zero)}
                  height={BAR_T}
                  data-bar={item.id}
                >
                  <Tip>{`${item.label}: ${shown(plotted.amount)}`}</Tip>
                </rect>
                <line className="chart-tick" x1={x(plotted.amount)} y1={cy - BAR_T / 2 - 2} x2={x(plotted.amount)} y2={cy + BAR_T / 2 + 2} />
                {plotted.interval === null ? null : (
                  <g className="chart-whisker" data-whisker={item.id}>
                    <line x1={x(plotted.interval.low)} y1={cy} x2={x(plotted.interval.high)} y2={cy} data-whisker-line={item.id} />
                    <line x1={x(plotted.interval.low)} y1={cy - 5} x2={x(plotted.interval.low)} y2={cy + 5} />
                    <line x1={x(plotted.interval.high)} y1={cy - 5} x2={x(plotted.interval.high)} y2={cy + 5} />
                  </g>
                )}
                <Txt
                  className="chart-value"
                  x={valueX}
                  y={cy - (plotted.interval === null && !plotted.intervalInvalid ? -4 : 2)}
                  data-chart-value={item.id}
                  {...squeeze(shown(plotted.amount), FONT, true, valueW)}
                >
                  {shown(plotted.amount)}
                </Txt>
                {plotted.interval === null ? (
                  plotted.intervalInvalid ? (
                    <Txt className="chart-gap-text" x={valueX} y={cy + 13} data-interval-invalid={item.id}>
                      <Tip>{t("charts.interval.invalid_item", { label: item.label })}</Tip>
                      {t("charts.bar.interval_not_valid")}
                    </Txt>
                  ) : null
                ) : (
                  <Txt className="chart-value-small" x={valueX} y={cy + 13} {...squeeze(ciText(plotted, t) ?? "", FONT_SMALL, false, valueW)}>
                    {
                      rich(t, "charts.bar.ci_inline", {
                        low: el(shown(plotted.interval.low), <tspan data-chart-value={`${item.id}:low`}>{shown(plotted.interval.low)}</tspan>),
                        high: el(shown(plotted.interval.high), <tspan data-chart-value={`${item.id}:high`}>{shown(plotted.interval.high)}</tspan>),
                      }).node
                    }
                  </Txt>
                )}
              </>
            ) : plotted.kind === "gap" ? (
              <>
                <HatchBox
                  x={Math.max(PLOT_X0, Math.min(zero, plotX1 - GAP_W))}
                  y={cy - BAR_T / 2}
                  width={GAP_W}
                  height={BAR_T}
                  label={t("charts.bar.gap_tip", { label: item.label, word: plotted.word, reason: plotted.reason })}
                />
                <Txt className="chart-gap-word" x={valueX} y={cy - 1} data-gap-word={item.id}>
                  {plotted.word}
                </Txt>
                <GapText text={plotted.reason} x={valueX} y={cy + 12} maxWidth={valueW} />
              </>
            ) : null}
          </g>
        );
      })}
    </g>
  );
}

/** Does the value fit its band in bold? (If not it is printed small.) */
function fitsBold(amount: number, band: number): boolean {
  return textWidth(shown(amount), FONT, true) <= band - 2;
}

function VerticalBars({ rows, axis, reference, refAmount }: BarsProps) {
  const t = useT();
  const y = axis === null ? null : linear([axis.lo, axis.hi], [TOP + V_PLOT_H, TOP]);
  const zero = y === null ? TOP + V_PLOT_H : y(0);
  const band = (V_PLOT_X1 - V_PLOT_X0) / Math.max(1, rows.length);
  const barW = Math.min(36, band * 0.55);
  const labelY = TOP + V_PLOT_H + 14;
  return (
    <g data-orientation="vertical">
      {axis !== null && y !== null
        ? axis.ticks.map((tick, i) => (
            <g key={tick}>
              <line className="chart-grid" x1={V_PLOT_X0} y1={y(tick)} x2={V_PLOT_X1} y2={y(tick)} />
              <Txt className="chart-axis-text" x={V_PLOT_X0 - 4} y={y(tick) + 4} textAnchor="end" data-tick={tick}>
                {axis.labels[i]}
              </Txt>
            </g>
          ))
        : null}
      {axis !== null ? <line className="chart-zero" x1={V_PLOT_X0} y1={zero} x2={V_PLOT_X1} y2={zero} /> : null}
      {reference !== undefined && refAmount !== undefined && y !== null ? (
        <g data-reference="true">
          <Tip>{`${reference.label}: ${formatNumber(refAmount)}`}</Tip>
          <line className="chart-reference" x1={V_PLOT_X0} y1={y(refAmount)} x2={V_PLOT_X1} y2={y(refAmount)} data-y={y(refAmount)} />
          <Txt className="chart-axis-text" x={V_PLOT_X1} y={y(refAmount) - 3} textAnchor="end">
            {fitLabel(reference.label, 150, FONT_SMALL).truncated ? <Tip>{reference.label}</Tip> : null}
            {fitLabel(reference.label, 150, FONT_SMALL).text}
          </Txt>
        </g>
      ) : null}
      {rows.map(({ item, plotted }, index) => {
        const centre = V_PLOT_X0 + index * band + band / 2;
        const label = fitLabel(item.label, band - 4, FONT_SMALL);
        return (
          <g key={item.id} data-bar-row={item.id}>
            <Txt className="chart-label-small" x={centre} y={labelY} textAnchor="middle" data-label-id={item.id}>
              {label.truncated ? <Tip>{item.label}</Tip> : null}
              {label.text}
            </Txt>
            {plotted.kind === "point" && y !== null ? (
              <>
                <rect
                  className={BAR_CLASS[roleOf(item)]}
                  x={centre - barW / 2}
                  y={Math.min(zero, y(plotted.amount))}
                  width={barW}
                  height={Math.abs(y(plotted.amount) - zero)}
                  data-bar={item.id}
                >
                  <Tip>{`${item.label}: ${shown(plotted.amount)}`}</Tip>
                </rect>
                <line className="chart-tick" x1={centre - barW / 2 - 2} y1={y(plotted.amount)} x2={centre + barW / 2 + 2} y2={y(plotted.amount)} />
                {plotted.interval === null ? null : (
                  <g className="chart-whisker" data-whisker={item.id}>
                    <line x1={centre} y1={y(plotted.interval.low)} x2={centre} y2={y(plotted.interval.high)} data-whisker-line={item.id} />
                    <line x1={centre - 5} y1={y(plotted.interval.low)} x2={centre + 5} y2={y(plotted.interval.low)} />
                    <line x1={centre - 5} y1={y(plotted.interval.high)} x2={centre + 5} y2={y(plotted.interval.high)} />
                  </g>
                )}
                {/* a value that does not fit its band in bold is printed small, and squeezed when even that does not fit */}
                <Txt
                  className={fitsBold(plotted.amount, band) ? "chart-value" : "chart-value-small"}
                  x={centre}
                  y={labelY + 15}
                  textAnchor="middle"
                  data-chart-value={item.id}
                  {...squeeze(shown(plotted.amount), fitsBold(plotted.amount, band) ? FONT : FONT_SMALL, fitsBold(plotted.amount, band), band - 2)}
                >
                  {shown(plotted.amount)}
                </Txt>
                {plotted.intervalInvalid ? (
                  <Txt className="chart-gap-text chart-gap-word-small" x={centre} y={labelY + 28} textAnchor="middle" data-interval-invalid={item.id} {...squeeze(t("charts.bar.ci_invalid"), FONT_SMALL, true, band - 2)}>
                    <Tip>{t("charts.interval.invalid_item", { label: item.label })}</Tip>
                    {t("charts.bar.ci_invalid")}
                  </Txt>
                ) : null}
              </>
            ) : plotted.kind === "gap" ? (
              <>
                <HatchBox
                  x={centre - GAP_W / 2}
                  y={Math.max(TOP, zero - GAP_W)}
                  width={GAP_W}
                  height={GAP_W}
                  label={t("charts.bar.gap_tip", { label: item.label, word: plotted.word, reason: plotted.reason })}
                />
                <Txt className="chart-gap-word chart-gap-word-small" x={centre} y={labelY + 14} textAnchor="middle" data-gap-word={item.id}>
                  {plotted.word.split(" ").map((word, line, all) => (
                    <tspan key={word} x={centre} dy={line === 0 ? 0 : 12}>
                      {line < all.length - 1 ? `${word} ` : word}
                    </tspan>
                  ))}
                </Txt>
              </>
            ) : null}
          </g>
        );
      })}
    </g>
  );
}
