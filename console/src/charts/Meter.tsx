import type { TermId } from "../glossary";
import { ChartFrame, DataTable } from "./ChartFrame";
import { CHART_WIDTH, FONT, FONT_SMALL, fitLabel, squeeze, textWidth } from "./geometry";
import { gapText, isGap, plot, type Datum, type Plotted } from "./types";
import { HatchBox, Tip, Txt, ValueCell, shown } from "./ui";
import { Num, formatNumber } from "../format";
import { useT, type MessageKey, type Translate } from "../i18n";
import { el, rich } from "./rich";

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

const CONDITION_WORD: Readonly<Record<Condition, MessageKey>> = {
  within: "charts.meter.condition.within",
  near: "charts.meter.condition.near",
  over: "charts.meter.condition.over",
  no_share: "charts.meter.condition.no_share",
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
function heldOf(r: Reading, t: Translate): Plotted | null {
  return r.item.held === undefined ? null : plot(r.item.held, t);
}

function read(item: MeterItem, nearAt: number, t: Translate): Reading {
  const used = plot(item.used, t);
  const limit = plot(item.limit, t);
  if (item.unitConflict !== undefined) return { item, used, limit, share: null, condition: null };
  if (used.kind !== "point" || limit.kind !== "point") return { item, used, limit, share: null, condition: null };
  // what is held counts against the limit as much as what is committed (the ledger's remaining is limit - committed - held)
  const held = item.held === undefined ? null : plot(item.held, t);
  if (held !== null && held.kind !== "point") return { item, used, limit, share: null, condition: null };
  const holding = held === null ? 0 : held.amount;
  if (!(limit.amount > 0) || used.amount < 0 || holding < 0) return { item, used, limit, share: null, condition: "no_share" };
  const share = (used.amount + holding) / limit.amount;
  const condition: Condition = share > 1 ? "over" : share >= nearAt ? "near" : "within";
  return { item, used, limit, share, condition };
}

/** What the meter says in place of a condition: the unit conflict, or that a value is missing (cut to the room right of the label). */
function noConditionText(r: Reading, t: Translate): string {
  return t("charts.meter.no_condition", { why: r.item.unitConflict ?? t("charts.meter.value_missing") });
}

function noCondition(r: Reading, t: Translate) {
  return fitLabel(noConditionText(r, t), 180, FONT, true);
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
  const t = useT();
  const nearAt = props.nearAt !== undefined && props.nearAt > 0 && props.nearAt <= 1 ? props.nearAt : 0.8;
  const readings = props.items.map((item) => {
    const r = read(item, nearAt, t);
    return { ...r, held: heldOf(r, t) };
  });
  const gaps = readings.flatMap((r) => [
    ...(isGap(r.used) ? [{ key: `${r.item.id}:used`, text: t("charts.meter.gap_used", { label: r.item.label, gap: gapText(r.used, t) }) }] : []),
    ...(r.held !== null && isGap(r.held) ? [{ key: `${r.item.id}:held`, text: t("charts.meter.gap_held", { label: r.item.label, gap: gapText(r.held, t) }) }] : []),
    ...(isGap(r.limit) ? [{ key: `${r.item.id}:limit`, text: t("charts.meter.gap_limit", { label: r.item.label, gap: gapText(r.limit, t) }) }] : []),
  ]);

  const desc = [
    t(readings.length === 1 ? "charts.meter.desc.head.one" : "charts.meter.desc.head.other", { n: readings.length }),
    ...readings.map((r) => {
      if (r.item.unitConflict !== undefined) return t("charts.meter.desc.not_computed", { label: r.item.label, why: r.item.unitConflict });
      if (r.condition === null) return t("charts.meter.desc.not_computed_missing", { label: r.item.label });
      return r.share === null
        ? t("charts.meter.desc.condition", { label: r.item.label, condition: t(CONDITION_WORD[r.condition]) })
        : t("charts.meter.desc.condition_share", { label: r.item.label, condition: t(CONDITION_WORD[r.condition]), share: formatNumber(r.share * 100) });
    }),
  ].join(" ");

  const withHeld = readings.some((r) => r.held !== null);
  const table = (
    <DataTable
      caption={t(withHeld ? "charts.meter.caption_held" : "charts.meter.caption", { title: props.title })}
      columns={[
        t("charts.table.item"),
        t("charts.meter.col.used"),
        ...(withHeld ? [t("charts.meter.col.held")] : []),
        t("charts.meter.col.limit"),
        t("charts.meter.col.unit"),
        withHeld ? t("charts.meter.col.share_held") : t("charts.meter.col.share"),
        t("charts.meter.col.condition"),
      ]}
      rows={readings.map((r) => ({
        key: r.item.id,
        cells: [
          r.item.label,
          <ValueCell key="u" plotted={r.used} cellKey={`${r.item.id}:used`} />,
          ...(r.held === null ? [] : [<ValueCell key="h" plotted={r.held} cellKey={`${r.item.id}:held`} />]),
          <ValueCell key="l" plotted={r.limit} cellKey={`${r.item.id}:limit`} />,
          <td key="n" className={r.item.unit === undefined || r.item.unit === "" ? "none" : undefined}>
            {r.item.unit === undefined || r.item.unit === "" ? t("charts.meter.no_unit") : r.item.unit}
          </td>,
          r.share === null ? (
            <td key="s" className="none">
              {t("charts.meter.not_computed")}
            </td>
          ) : (
            <td key="s" data-table-value={`${r.item.id}:share`}>
              <Num value={r.share * 100} />
            </td>
          ),
          <td key="c" data-condition={r.condition ?? "unknown"}>
            {r.item.unitConflict !== undefined
              ? t("charts.meter.unknown", { why: r.item.unitConflict })
              : r.condition === null
                ? t("charts.meter.unknown_missing")
                : t(CONDITION_WORD[r.condition])}
          </td>,
        ],
      }))}
    />
  );

  const notes = (
    <>
      <p className="hint chart-key" data-chart-key="true">
        {t(withHeld ? "charts.meter.key_held" : "charts.meter.key", { near: formatNumber(nearAt * 100) })}
      </p>
      {gaps.length > 0 ? (
        <ul className="plain chart-gaps" data-chart-gaps="true">
          {gaps.map((gap) => (
            <li key={gap.key}>{t("charts.gap.hatched_never_zero", { text: gap.text })}</li>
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
        const value = (name: string, amount: number) => el(shown(amount), <tspan data-chart-value={`${r.item.id}:${name}`}>{shown(amount)}</tspan>);
        // the pieces of the numbers line, each with its plain text (to know whether the line fits: if not, the browser squeezes it to the track)
        const usedPart = r.used.kind === "point" ? rich(t, "charts.meter.used", { value: value("used", r.used.amount) }) : { text: t("charts.meter.used_gap", { word: r.used.word }), node: t("charts.meter.used_gap", { word: r.used.word }) };
        const heldPart =
          r.held === null
            ? null
            : r.held.kind === "point"
              ? rich(t, "charts.meter.held", { value: value("held", r.held.amount) })
              : { text: t("charts.meter.held_gap", { word: r.held.word }), node: t("charts.meter.held_gap", { word: r.held.word }) };
        const limitPart =
          r.limit.kind === "point"
            ? rich(t, r.used.kind === "point" ? "charts.meter.of_limit" : "charts.meter.limit_after_gap", { value: value("limit", r.limit.amount), unit })
            : { text: t("charts.meter.limit_gap", { word: r.limit.word }), node: t("charts.meter.limit_gap", { word: r.limit.word }) };
        const sharePart = r.share === null ? null : { text: ` (${formatNumber(r.share * 100)}%)`, node: <> (<tspan data-chart-value={`${r.item.id}:share`}>{formatNumber(r.share * 100)}</tspan>%)</> };
        const numbersText = [usedPart.text, heldPart?.text ?? "", limitPart.text, sharePart?.text ?? ""].join("");
        return (
          <g key={r.item.id} data-meter={r.item.id} data-condition={r.condition ?? "unknown"}>
            <Txt className="chart-label" x={2} y={top + 14} data-label-id={r.item.id}>
              {label.truncated ? <Tip>{r.item.label}</Tip> : null}
              {label.text}
            </Txt>
            {r.condition === null ? (
              <Txt className="chart-condition" x={CHART_WIDTH - 2} y={top + 14} textAnchor="end" data-no-condition={r.item.id}>
                {noCondition(r, t).truncated ? <Tip>{noConditionText(r, t)}</Tip> : null}
                {noCondition(r, t).text}
              </Txt>
            ) : (
              <g>
                <Mark condition={r.condition} x={CHART_WIDTH - 2 - textWidth(t(CONDITION_WORD[r.condition]), FONT, true) - 17} y={top + 10} />
                <Txt className="chart-condition" x={CHART_WIDTH - 2} y={top + 14} textAnchor="end" data-condition-word={r.item.id}>
                  {t(CONDITION_WORD[r.condition])}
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
                  label={`${r.item.label}: ${r.item.unitConflict ?? (isGap(r.used) ? t("charts.meter.hatch_used", { gap: gapText(r.used, t) }) : t("charts.meter.hatch_limit", { gap: isGap(r.limit) ? gapText(r.limit, t) : "" }))}`}
                />
              </>
            )}
            <Txt className="chart-value-small" x={2} y={numbersY} data-meter-numbers={r.item.id} {...squeeze(numbersText, FONT_SMALL, false, TRACK_W)}>
              {usedPart.node}
              {heldPart?.node ?? null}
              {limitPart.node}
              {sharePart?.node ?? null}
            </Txt>
          </g>
        );
      })}
    </ChartFrame>
  );
}
