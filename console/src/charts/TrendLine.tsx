import type { TermId } from "../glossary";
import { ChartFrame, DataTable } from "./ChartFrame";
import { CHART_WIDTH, FONT_SMALL, axisOf, extentOf, fitLabel, linear, pathOf, pointsOf, textWidth, type Point } from "./geometry";
import { gapText, isGap, plot, type Datum, type Direction, type Plotted } from "./types";
import { HatchBox, IntervalCell, Tip, Txt, ValueCell, shown } from "./ui";
import { Num, Time, formatDateTime, formatNumber } from "../format";
import { useT, type Translate } from "../i18n";
import { el, rich } from "./rich";

export interface TrendPoint {
  readonly id: string;
  /** the trial number, or the time (epoch seconds or ISO text) when `xKind` is "time" */
  readonly x: number | string;
  readonly datum: Datum;
  /** the point was adopted or kept (a diamond, and a word in the table) */
  readonly kept?: boolean | undefined;
  /** whether it was cannot be told (the record of its decision cannot be read): the table says so, never "no" */
  readonly keptUnknown?: boolean | undefined;
}

export interface TrendLineProps {
  title: string;
  term: TermId;
  level?: 2 | 3 | 4;
  /** in the order they happened; they are spaced evenly in that order (the axis is the order, not a time scale) */
  points: readonly TrendPoint[];
  xKind: "trial" | "time";
  /** what the horizontal axis counts, for the words ("trial", "time") */
  xName: string;
  /** the name of what is drawn, with its unit: heads the value column of the table */
  axisName: string;
  /** the unit of every value (they share one); missing: none */
  unit?: string | undefined;
  direction: Direction | null;
  /** the values cannot be drawn together (for example different units): the chart says why and draws nothing */
  notDrawn?: string | undefined;
  /** the word for a kept point ("kept", "adopted", "adopted or kept") */
  keptWord?: string;
  optimistic?: boolean;
  emptyText?: string;
}

const TOP = 14;
const PLOT_H = 150;
const X1 = CHART_WIDTH - 12;
/** At most this many ordinary points are drawn; every gap, kept point, first and last point is always drawn, and the table has all. */
export const MAX_DRAWN = 600;
const LIST_CAP = 20;
const PAD = 8;
const GAP_COL = 10;

interface Entry {
  readonly point: TrendPoint;
  readonly plotted: Plotted;
  readonly x: number;
}

/** An entry with a drawn value (never a gap): the only kind a line, a band or a dot is made from. */
interface DrawnEntry extends Entry {
  readonly plotted: Extract<Plotted, { kind: "point" }>;
}

function isDrawn(entry: Entry): entry is DrawnEntry {
  return entry.plotted.kind === "point";
}

function hasInterval(entry: Entry): entry is DrawnEntry & { readonly plotted: { readonly interval: NonNullable<Extract<Plotted, { kind: "point" }>["interval"]> } } {
  return entry.plotted.kind === "point" && entry.plotted.interval !== null;
}

function xText(point: TrendPoint, kind: "trial" | "time", t: Translate): string {
  return kind === "time" ? formatDateTime(point.x, { t }) : formatNumber(point.x);
}

/** Consecutive entries with a drawn value (a gap ends a run, so a line never crosses a missing value). */
function runs<T extends Entry>(entries: readonly Entry[], keep: (entry: Entry) => entry is T): T[][] {
  const out: T[][] = [];
  let current: T[] = [];
  for (const entry of entries) {
    if (keep(entry)) {
      current.push(entry);
    } else if (current.length > 0) {
      out.push(current);
      current = [];
    }
  }
  if (current.length > 0) out.push(current);
  return out;
}

function diamond(cx: number, cy: number, r: number): string {
  return pointsOf([
    [cx, cy - r],
    [cx + r, cy],
    [cx, cy + r],
    [cx - r, cy],
  ]);
}

/**
 * A value over trials or over time: a line through the drawn points, an optional 95% band, a diamond at every
 * adopted or kept point and a hatched column where a value is missing. The line is broken at a gap and never
 * passes through it as 0. The picture says nothing a table does not: the same numbers are one toggle away.
 */
export function TrendLine(props: TrendLineProps) {
  const t = useT();
  const n = props.points.length;
  const plotted = props.points.map((point) => plot(point.datum, t));
  const numbers: number[] = [];
  for (const p of plotted) {
    if (p.kind !== "point") continue;
    numbers.push(p.amount);
    if (p.interval !== null) numbers.push(p.interval.low, p.interval.high);
  }
  const extent = extentOf(numbers);
  const axis = extent === null ? null : axisOf(extent[0], extent[1], 4);
  // the left margin holds the widest tick label
  const X0 = axis === null ? 12 : Math.min(96, Math.max(46, Math.ceil(axis.labels.reduce((most, l) => Math.max(most, textWidth(l, FONT_SMALL)), 0)) + 10));
  const entries: Entry[] = props.points.map((point, index) => ({
    point,
    plotted: plotted[index] ?? plot(point.datum, t),
    x: n === 1 ? (X0 + X1) / 2 : X0 + PAD + (index / (n - 1)) * (X1 - X0 - 2 * PAD),
  }));
  const y = linear([axis?.lo ?? 0, axis?.hi ?? 1], [TOP + PLOT_H, TOP]);
  const bottom = TOP + PLOT_H;
  const keptWord = props.keptWord ?? t("charts.trend.kept");
  const gaps = entries.filter((e) => isGap(e.plotted));
  const kept = entries.filter((e) => e.point.kept === true && e.plotted.kind === "point");
  const invalid = entries.filter((e) => e.plotted.kind === "point" && e.plotted.intervalInvalid);
  const drawn = n - gaps.length;
  // a very long series is thinned for the picture; the table (and the lists) are not
  const stride = Math.max(1, Math.ceil(n / MAX_DRAWN));
  const markGaps = gaps.length <= MAX_DRAWN;
  const shownEntries =
    stride === 1 ? entries : entries.filter((e, i) => i % stride === 0 || i === n - 1 || (markGaps && isGap(e.plotted)) || e.point.kept === true);
  const shownSet = new Set(shownEntries);
  const thinned = shownEntries.length < n;
  const unitWords = props.unit === undefined || props.unit === "" ? "" : t("charts.in_unit", { unit: props.unit });
  const thinnedText = thinned
    ? t(markGaps ? "charts.trend.thinned_missing" : "charts.trend.thinned", { shown: shownEntries.length, n, word: keptWord })
    : "";

  const desc = [
    t("charts.trend.desc.head", {
      axis: props.axisName,
      unit: unitWords,
      x: props.xName,
      points: t(n === 1 ? "charts.trend.points.one" : "charts.trend.points.other", { n }),
      drawn,
    }),
    axis !== null ? t("charts.trend.desc.axis_runs", { from: axis.labels[0] ?? "", to: axis.labels[axis.labels.length - 1] ?? "" }) : t("charts.trend.desc.no_axis"),
    kept.length > 0 ? t(kept.length === 1 ? "charts.trend.kept_marked.one" : "charts.trend.kept_marked.other", { n: kept.length, word: keptWord }) : "",
    gaps.length > 0 ? t("charts.trend.desc.gaps", { n: gaps.length }) : "",
    invalid.length > 0 ? t(invalid.length === 1 ? "charts.invalid_intervals.one" : "charts.invalid_intervals.other", { n: invalid.length }) : "",
    thinnedText,
  ]
    .filter((part) => part !== "")
    .join(" ");

  const table = (
    <DataTable
      caption={t("charts.trend.caption", { title: props.title })}
      columns={[
        props.xName,
        props.unit === undefined || props.unit === "" ? t("charts.table.amount", { axis: props.axisName }) : t("charts.table.amount_unit", { axis: props.axisName, unit: props.unit }),
        t("charts.table.ci_low"),
        t("charts.table.ci_high"),
        keptWord,
      ]}
      rows={entries.map(({ point, plotted }) => ({
        key: point.id,
        cells: [
          props.xKind === "time" ? <Time key="x" value={point.x} /> : <Num key="x" value={point.x} />,
          <ValueCell key="v" plotted={plotted} cellKey={point.id} />,
          <IntervalCell key="lo" plotted={plotted} which="low" cellKey={point.id} />,
          <IntervalCell key="hi" plotted={plotted} which="high" cellKey={point.id} />,
          <td key="kept">{point.keptUnknown === true ? t("charts.trend.unknown") : point.kept === true ? t("charts.trend.yes") : t("charts.trend.no")}</td>,
        ],
      }))}
    />
  );

  const xWords = (point: TrendPoint) => (props.xKind === "time" ? <Time value={point.x} /> : <Num value={point.x} />);
  const more = (list: readonly unknown[]) =>
    list.length > LIST_CAP ? <li>{t("charts.trend.more", { n: list.length - LIST_CAP })}</li> : null;
  const notes = (
    <>
      <p className="hint chart-key" data-chart-key="true">
        {[
          t("charts.trend.key.dot"),
          kept.length > 0 ? t("charts.trend.key.diamond", { word: keptWord }) : "",
          drawn > 0 && entries.some((e) => e.plotted.kind === "point" && e.plotted.interval !== null) ? t("charts.trend.key.band") : "",
          invalid.length > 0 ? t("charts.trend.key.no_band") : "",
          gaps.length > 0 ? t("charts.trend.key.hatched") : "",
        ]
          .filter((part) => part !== "")
          .join(" ")}
      </p>
      {axis === null ? (
        <p className="hint" data-chart-allgaps="true">
          {t("charts.trend.nothing_to_draw")}
        </p>
      ) : null}
      {thinned ? (
        <p className="hint" data-chart-thinned="true">
          {thinnedText}
        </p>
      ) : null}
      {kept.length > 0 ? (
        <ul className="plain chart-kept" data-chart-kept="true">
          {kept.slice(0, LIST_CAP).map(({ point, plotted }) => (
            <li key={point.id}>
              {keptWord}: {props.xName} {xWords(point)}
              {plotted.kind === "point" ? (
                <>
                  {" "}
                  = <Num value={plotted.amount} />
                </>
              ) : null}
            </li>
          ))}
          {more(kept)}
        </ul>
      ) : null}
      {gaps.length > 0 ? (
        <ul className="plain chart-gaps" data-chart-gaps="true">
          {gaps.slice(0, LIST_CAP).map(({ point, plotted }) => (
            <li key={point.id}>
              {rich(t, "charts.trend.gap_item", { x: el(`${props.xName} ${xText(point, props.xKind, t)}`, <>{props.xName} {xWords(point)}</>), gap: isGap(plotted) ? gapText(plotted, t) : "" }).node}
            </li>
          ))}
          {more(gaps)}
        </ul>
      ) : null}
      {invalid.length > 0 ? (
        <ul className="plain chart-gaps" data-chart-invalid="true">
          {invalid.slice(0, LIST_CAP).map(({ point }) => (
            <li key={point.id}>
              {rich(t, "charts.interval.invalid_item", { label: el(`${props.xName} ${xText(point, props.xKind, t)}`, <>{props.xName} {xWords(point)}</>) }).node}
            </li>
          ))}
          {more(invalid)}
        </ul>
      ) : null}
    </>
  );

  const labelEvery = n <= 8 ? 1 : Math.ceil(n / 6);
  const xLabels = entries.flatMap((entry, index) => {
    const last = index === n - 1;
    if (props.xKind === "time") {
      if (index !== 0 && !last) return [];
    } else if (index % labelEvery !== 0 && !last) {
      return [];
    }
    return [{ entry, index, last }];
  });

  // the runs are cut at EVERY gap (drawn or not), then thinned: a line never passes over a missing value
  const thin = <T extends Entry>(list: T[][]): T[][] => list.map((run) => run.filter((e) => shownSet.has(e))).filter((run) => run.length > 0);
  const bandRuns = thin(runs(entries, hasInterval));
  const lineRuns = thin(runs(entries, isDrawn));

  return (
    <ChartFrame
      kind="trend-line"
      title={props.title}
      term={props.term}
      desc={desc}
      direction={props.direction}
      optimistic={props.optimistic}
      empty={n === 0}
      emptyText={props.emptyText}
      notDrawn={props.notDrawn}
      height={TOP + PLOT_H + 38}
      table={table}
      notes={notes}
      {...(props.level === undefined ? {} : { level: props.level })}
    >
      {axis === null
        ? null
        : axis.ticks.map((tick, i) => (
            <g key={tick}>
              <line className="chart-grid" x1={X0} y1={y(tick)} x2={X1} y2={y(tick)} />
              <Txt className="chart-axis-text" x={X0 - 4} y={y(tick) + 4} textAnchor="end" data-tick={tick}>
                {axis.labels[i]}
              </Txt>
            </g>
          ))}
      <line className="chart-zero" x1={X0} y1={bottom} x2={X1} y2={bottom} />
      {shownEntries.filter((e) => isGap(e.plotted)).map(({ point, plotted, x }) =>
        isGap(plotted) ? (
          <HatchBox key={point.id} x={x - GAP_COL / 2} y={TOP} width={GAP_COL} height={PLOT_H} label={`${props.xName} ${xText(point, props.xKind, t)}: ${gapText(plotted, t)}`} />
        ) : null,
      )}
      {bandRuns.map((run) => {
        const first = run[0];
        if (first === undefined) return null;
        if (run.length === 1) {
          const { interval } = first.plotted;
          return (
            <g key={first.point.id} className="chart-whisker" data-whisker={first.point.id}>
              <line x1={first.x} y1={y(interval.low)} x2={first.x} y2={y(interval.high)} />
              <line x1={first.x - 4} y1={y(interval.low)} x2={first.x + 4} y2={y(interval.low)} />
              <line x1={first.x - 4} y1={y(interval.high)} x2={first.x + 4} y2={y(interval.high)} />
            </g>
          );
        }
        const upper = run.map((e): Point => [e.x, y(e.plotted.interval.high)]);
        const lower = run.map((e): Point => [e.x, y(e.plotted.interval.low)]);
        return (
          <g key={first.point.id} data-band={first.point.id}>
            <path className="chart-band" d={pathOf([...upper, ...[...lower].reverse()], true)} />
            <path className="chart-band-edge" d={pathOf(upper)} />
            <path className="chart-band-edge" d={pathOf(lower)} />
          </g>
        );
      })}
      {lineRuns.map((run) =>
        run.length > 1 ? (
          <path
            key={run[0]?.point.id ?? "run"}
            className="chart-line"
            data-line-run={run[0]?.point.id ?? "run"}
            d={pathOf(run.map((e): Point => [e.x, y(e.plotted.amount)]))}
          />
        ) : null,
      )}
      {shownEntries.map(({ point, plotted, x }) =>
        plotted.kind === "point" ? (
          point.kept === true ? (
            <polygon
              key={point.id}
              className="chart-mark chart-mark-kept"
              points={diamond(x, y(plotted.amount), 6)}
              data-mark={point.id}
              data-chart-value={point.id}
              data-value-text={shown(plotted.amount)}
              data-cy={y(plotted.amount)}
            >
              <Tip>{`${props.xName} ${xText(point, props.xKind, t)}: ${shown(plotted.amount)} (${keptWord})`}</Tip>
            </polygon>
          ) : (
            <circle
              key={point.id}
              className="chart-mark"
              cx={x}
              cy={y(plotted.amount)}
              r={3.5}
              data-mark={point.id}
              data-chart-value={point.id}
              data-value-text={shown(plotted.amount)}
            >
              <Tip>{`${props.xName} ${xText(point, props.xKind, t)}: ${shown(plotted.amount)}`}</Tip>
            </circle>
          )
        ) : null,
      )}
      {xLabels.map(({ entry, index, last }) => {
        const anchor = props.xKind === "time" ? (index === 0 ? "start" : "end") : last && n > 1 ? "end" : "middle";
        const fitted = fitLabel(xText(entry.point, props.xKind, t), 190, FONT_SMALL);
        return (
          <g key={entry.point.id}>
            <line className="chart-tick-mark" x1={entry.x} y1={bottom} x2={entry.x} y2={bottom + 4} />
            <Txt className="chart-axis-text" x={props.xKind === "time" ? (index === 0 ? X0 : X1) : entry.x} y={bottom + 16} textAnchor={anchor}>
              {fitted.truncated ? <Tip>{xText(entry.point, props.xKind, t)}</Tip> : null}
              {fitted.text}
            </Txt>
          </g>
        );
      })}
      <Txt className="chart-axis-name" x={(X0 + X1) / 2} y={bottom + 32} textAnchor="middle">
        {props.xKind === "time" ? t("charts.trend.x_time", { x: props.xName }) : props.xName}
      </Txt>
    </ChartFrame>
  );
}
