import type { TermId } from "../glossary";
import { ChartFrame, DataTable } from "./ChartFrame";
import { CHART_WIDTH, FONT, FONT_SMALL, fitLabel, squeeze, textWidth } from "./geometry";
import { gapText, isGap, plot, type Datum, type Plotted } from "./types";
import { HatchBox, Tip, Txt, ValueCell, shown } from "./ui";
import { Num, formatNumber } from "../format";

export interface MeterItem {
  readonly id: string;
  readonly label: string;
  readonly used: Datum;
  /**
   * what is held against the limit besides `used` (reserved, not yet settled). When it is given, the meter counts
   * `used + held` against the limit, as an admission check does: a limit that is spent by holds is not "within the limit".
   * Missing: the meter is `used` against the limit only.
   */
  readonly held?: Datum | undefined;
  readonly limit: Datum;
  /** the unit printed after the numbers ("USD", "MiB"); empty or missing: none */
  readonly unit?: string | undefined;
  /** the used and the limit are in different units (say which): no share is computed and the meter says so */
  readonly unitConflict?: string | undefined;
}

export interface MeterProps {
  title: string;
  term: TermId;
  level?: 2 | 3 | 4;
  items: readonly MeterItem[];
  /** the share of the limit from which a meter says "near the limit" (0.8: from 80%) */
  nearAt?: number;
  emptyText?: string;
}

type Condition = "within" | "near" | "over" | "no_share";

const CONDITION_WORD: Readonly<Record<Condition, string>> = {
  within: "within the limit",
  near: "near the limit",
  over: "over the limit",
  no_share: "no share of the limit",
};
const FILL_CLASS: Readonly<Record<Condition, string>> = {
  within: "chart-meter-fill chart-meter-within",
  near: "chart-meter-fill chart-meter-near",
  over: "chart-meter-fill chart-meter-over",
  no_share: "chart-meter-fill",
};

const ROW_H = 62;
const TRACK_X = 2;
const TRACK_W = CHART_WIDTH - 4;
const TRACK_H = 14;

interface Reading {
  readonly item: MeterItem;
  readonly used: Plotted;
  readonly limit: Plotted;
  /** (used + held) / limit, only when every part is a number, none is negative and the limit is positive */
  readonly share: number | null;
  readonly condition: Condition | null;
}

/** What is held against the limit, as a drawing's value (null: the item has no held amount, the meter is used against the limit only). */
function heldOf(r: Reading): Plotted | null {
  return r.item.held === undefined ? null : plot(r.item.held);
}

function read(item: MeterItem, nearAt: number): Reading {
  const used = plot(item.used);
  const limit = plot(item.limit);
  if (item.unitConflict !== undefined) return { item, used, limit, share: null, condition: null };
  if (used.kind !== "point" || limit.kind !== "point") return { item, used, limit, share: null, condition: null };
  // what is held counts against the limit as much as what is committed (the ledger's remaining is limit - committed - held)
  const held = item.held === undefined ? null : plot(item.held);
  if (held !== null && held.kind !== "point") return { item, used, limit, share: null, condition: null };
  const holding = held === null ? 0 : held.amount;
  if (!(limit.amount > 0) || used.amount < 0 || holding < 0) return { item, used, limit, share: null, condition: "no_share" };
  const share = (used.amount + holding) / limit.amount;
  const condition: Condition = share > 1 ? "over" : share >= nearAt ? "near" : "within";
  return { item, used, limit, share, condition };
}

/** What the meter says in place of a condition: the unit conflict, or that a value is missing (cut to the room right of the label). */
function noCondition(r: Reading) {
  return fitLabel(`no condition: ${r.item.unitConflict ?? "a value is missing"}`, 180, FONT, true);
}

function unitSuffix(unit: string | undefined): string {
  return unit === undefined || unit === "" ? "" : ` ${unit}`;
}

/** The state mark: a different SHAPE for each condition (check, triangle, cross, dash), so colour is never the only cue. */
function Mark({ condition, x, y }: { condition: Condition; x: number; y: number }) {
  if (condition === "within") {
    return <polyline className="chart-icon" points={`${x},${y} ${x + 4},${y + 4} ${x + 11},${y - 5}`} />;
  }
  if (condition === "near") {
    return <polygon className="chart-icon" points={`${x + 6},${y - 7} ${x + 12},${y + 4} ${x},${y + 4}`} />;
  }
  if (condition === "over") {
    return (
      <g className="chart-icon">
        <line x1={x} y1={y - 5} x2={x + 11} y2={y + 5} />
        <line x1={x + 11} y1={y - 5} x2={x} y2={y + 5} />
      </g>
    );
  }
  return <line className="chart-icon" x1={x} y1={y} x2={x + 11} y2={y} />;
}

/**
 * Gauges of used against a limit (a budget, a quota): the track is the limit, the fill is the used part, and the
 * numbers and the condition are in words beside it ("within the limit", "near the limit", "over the limit"), with
 * a different shape for each. A used or limit value that was not measured is a hatched marker with its reason:
 * no fill is drawn and no share is computed from a missing number. An over-limit fill is full and says so.
 */
export function Meter(props: MeterProps) {
  const nearAt = props.nearAt !== undefined && props.nearAt > 0 && props.nearAt <= 1 ? props.nearAt : 0.8;
  const readings = props.items.map((item) => {
    const r = read(item, nearAt);
    return { ...r, held: heldOf(r) };
  });
  const gaps = readings.flatMap((r) => [
    ...(isGap(r.used) ? [{ key: `${r.item.id}:used`, text: `${r.item.label}, used: ${gapText(r.used)}` }] : []),
    ...(r.held !== null && isGap(r.held) ? [{ key: `${r.item.id}:held`, text: `${r.item.label}, held: ${gapText(r.held)}` }] : []),
    ...(isGap(r.limit) ? [{ key: `${r.item.id}:limit`, text: `${r.item.label}, limit: ${gapText(r.limit)}` }] : []),
  ]);

  const desc = [
    `Meters of used against a limit: ${readings.length} ${readings.length === 1 ? "meter" : "meters"}.`,
    ...readings.map((r) => {
      if (r.item.unitConflict !== undefined) return `${r.item.label}: not computed, ${r.item.unitConflict}.`;
      if (r.condition === null) return `${r.item.label}: not computed, a value is missing.`;
      return `${r.item.label}: ${CONDITION_WORD[r.condition]}${r.share === null ? "" : `, ${formatNumber(r.share * 100)}% of the limit`}.`;
    }),
  ].join(" ");

  const withHeld = readings.some((r) => r.held !== null);
  const table = (
    <DataTable
      caption={`${props.title}: used${withHeld ? " and held" : ""} against the limit`}
      columns={["Item", "Used", ...(withHeld ? ["Held"] : []), "Limit", "Unit", withHeld ? "Share of the limit, used + held (%)" : "Share of the limit (%)", "Condition"]}
      rows={readings.map((r) => ({
        key: r.item.id,
        cells: [
          r.item.label,
          <ValueCell key="u" plotted={r.used} cellKey={`${r.item.id}:used`} />,
          ...(r.held === null ? [] : [<ValueCell key="h" plotted={r.held} cellKey={`${r.item.id}:held`} />]),
          <ValueCell key="l" plotted={r.limit} cellKey={`${r.item.id}:limit`} />,
          <td key="n" className={r.item.unit === undefined || r.item.unit === "" ? "none" : undefined}>
            {r.item.unit === undefined || r.item.unit === "" ? "no unit" : r.item.unit}
          </td>,
          r.share === null ? (
            <td key="s" className="none">
              not computed
            </td>
          ) : (
            <td key="s" data-table-value={`${r.item.id}:share`}>
              <Num value={r.share * 100} />
            </td>
          ),
          <td key="c" data-condition={r.condition ?? "unknown"}>
            {r.item.unitConflict !== undefined ? `unknown (${r.item.unitConflict})` : r.condition === null ? "unknown (a value is missing)" : CONDITION_WORD[r.condition]}
          </td>,
        ],
      }))}
    />
  );

  const notes = (
    <>
      <p className="hint chart-key" data-chart-key="true">
        Track: the limit. Fill: the used part.{withHeld ? " Dashed outline: the held part (reserved, not yet settled); the condition counts used plus held, as the ledger's check does." : ""} Check: within the limit. Triangle: near the limit (from {formatNumber(nearAt * 100)}% of it). Cross:
        over the limit. Dash: no share can be computed.
      </p>
      {gaps.length > 0 ? (
        <ul className="plain chart-gaps" data-chart-gaps="true">
          {gaps.map((gap) => (
            <li key={gap.key}>{gap.text} (hatched, never 0)</li>
          ))}
        </ul>
      ) : null}
    </>
  );

  return (
    <ChartFrame
      kind="meter"
      title={props.title}
      term={props.term}
      desc={desc}
      empty={readings.length === 0}
      emptyText={props.emptyText}
      height={readings.length * ROW_H + 4}
      table={table}
      notes={notes}
      {...(props.level === undefined ? {} : { level: props.level })}
    >
      {readings.map((r, index) => {
        const top = index * ROW_H;
        const trackY = top + 22;
        const label = fitLabel(r.item.label, 230, FONT);
        const unit = unitSuffix(r.item.unit);
        const numbersY = trackY + TRACK_H + 16;
        // the text the numbers line prints, to know whether it fits (if not, the browser squeezes it to the track)
        const numbersText = [
          r.used.kind === "point" ? `used ${shown(r.used.amount)}` : `used: ${r.used.word}`,
          r.held === null ? "" : r.held.kind === "point" ? ` + held ${shown(r.held.amount)}` : `; held: ${r.held.word}`,
          r.limit.kind === "point" ? `${r.used.kind === "point" ? " of " : "; limit "}${shown(r.limit.amount)}${unit}` : `; limit: ${r.limit.word}`,
          r.share === null ? "" : ` (${formatNumber(r.share * 100)}%)`,
        ].join("");
        return (
          <g key={r.item.id} data-meter={r.item.id} data-condition={r.condition ?? "unknown"}>
            <Txt className="chart-label" x={2} y={top + 14} data-label-id={r.item.id}>
              {label.truncated ? <Tip>{r.item.label}</Tip> : null}
              {label.text}
            </Txt>
            {r.condition === null ? (
              <Txt className="chart-condition" x={CHART_WIDTH - 2} y={top + 14} textAnchor="end" data-no-condition={r.item.id}>
                {noCondition(r).truncated ? <Tip>{`no condition: ${r.item.unitConflict ?? "a value is missing"}`}</Tip> : null}
                {noCondition(r).text}
              </Txt>
            ) : (
              <g>
                <Mark condition={r.condition} x={CHART_WIDTH - 2 - textWidth(CONDITION_WORD[r.condition], FONT, true) - 17} y={top + 10} />
                <Txt className="chart-condition" x={CHART_WIDTH - 2} y={top + 14} textAnchor="end" data-condition-word={r.item.id}>
                  {CONDITION_WORD[r.condition]}
                </Txt>
              </g>
            )}
            {r.used.kind === "point" && r.limit.kind === "point" && r.item.unitConflict === undefined ? (
              <>
                <rect className="chart-meter-track" x={TRACK_X} y={trackY} width={TRACK_W} height={TRACK_H} data-meter-track={r.item.id} />
                {r.share !== null && r.condition !== null ? (
                  <rect
                    className={FILL_CLASS[r.condition]}
                    x={TRACK_X}
                    y={trackY}
                    width={Math.min(r.used.amount / r.limit.amount, 1) * TRACK_W}
                    height={TRACK_H}
                    data-meter-fill={r.item.id}
                  />
                ) : null}
                {r.share !== null && r.held !== null && r.held.kind === "point" && r.held.amount > 0 ? (
                  <rect
                    className="chart-meter-held"
                    x={TRACK_X + Math.min(r.used.amount / r.limit.amount, 1) * TRACK_W}
                    y={trackY}
                    width={Math.max(0, Math.min(r.share, 1) - Math.min(r.used.amount / r.limit.amount, 1)) * TRACK_W}
                    height={TRACK_H}
                    data-meter-held={r.item.id}
                  />
                ) : null}
                {r.condition === "near" || r.condition === "within" ? (
                  <line className="chart-near-tick" x1={TRACK_X + nearAt * TRACK_W} y1={trackY - 3} x2={TRACK_X + nearAt * TRACK_W} y2={trackY + TRACK_H + 3} />
                ) : null}
              </>
            ) : (
              <>
                <HatchBox
                  x={TRACK_X}
                  y={trackY}
                  width={TRACK_W}
                  height={TRACK_H}
                  label={`${r.item.label}: ${r.item.unitConflict ?? (isGap(r.used) ? `used ${gapText(r.used)}` : `limit ${isGap(r.limit) ? gapText(r.limit) : ""}`)}`}
                />
              </>
            )}
            <Txt className="chart-value-small" x={2} y={numbersY} data-meter-numbers={r.item.id} {...squeeze(numbersText, FONT_SMALL, false, TRACK_W)}>
              {r.used.kind === "point" ? (
                <>
                  used <tspan data-chart-value={`${r.item.id}:used`}>{shown(r.used.amount)}</tspan>
                </>
              ) : (
                `used: ${r.used.word}`
              )}
              {r.held === null ? null : r.held.kind === "point" ? (
                <>
                  {" "}+ held <tspan data-chart-value={`${r.item.id}:held`}>{shown(r.held.amount)}</tspan>
                </>
              ) : (
                `; held: ${r.held.word}`
              )}
              {r.limit.kind === "point" ? (
                <>
                  {r.used.kind === "point" ? " of " : "; limit "}
                  <tspan data-chart-value={`${r.item.id}:limit`}>{shown(r.limit.amount)}</tspan>
                  {unit}
                </>
              ) : (
                `; limit: ${r.limit.word}`
              )}
              {r.share === null ? null : (
                <>
                  {" "}(<tspan data-chart-value={`${r.item.id}:share`}>{formatNumber(r.share * 100)}</tspan>%)
                </>
              )}
            </Txt>
          </g>
        );
      })}
    </ChartFrame>
  );
}
