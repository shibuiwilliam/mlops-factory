import type { TermId } from "../glossary";
import { ChartFrame, DataTable } from "./ChartFrame";
import { CHART_WIDTH, FONT, FONT_SMALL, arrowHead, fitLabel, linear, pointsOf, squeeze } from "./geometry";
import { gapText, isGap, plot, type Datum, type Plotted } from "./types";
import { GapText, HatchBox, Tip, Txt, ValueCell, shown } from "./ui";
import { Num, formatNumber } from "../format";
import { useT, type MessageKey, type Translate } from "../i18n";
import { el, rich } from "./rich";
import { stateWord } from "./words";

export type SlotName = "blue" | "green";

export interface SlotView {
  readonly slot: SlotName;
  /** the slot's state as the ledger words it (`active`, `green_ready`, ...); missing: not recorded */
  readonly status?: string | null | undefined;
  readonly version?: number | string | null | undefined;
  readonly digest?: string | null | undefined;
  /** the share of the traffic the router sends to this slot, in percent (0 to 100) */
  readonly weight?: Datum | null | undefined;
}

export interface AbArm {
  readonly id: string;
  readonly label: string;
  readonly role?: string | null | undefined;
  /** the share of the traffic allocated to this arm, in percent (0 to 100) */
  readonly weight: Datum;
}

export interface AbOverlay {
  readonly experimentId?: string | null | undefined;
  readonly status?: string | null | undefined;
  readonly arms: readonly AbArm[];
}

export interface BlueGreenProps {
  title: string;
  term: TermId;
  level?: 2 | 3 | 4;
  slots: readonly SlotView[];
  /** the route generation (it advances at every switch); missing: not recorded */
  routeGeneration?: number | null | undefined;
  /** the A/B experiment, a SEPARATE element: undefined or null draws "not recorded", never an invented split */
  ab?: AbOverlay | null | undefined;
  emptyText?: string;
}

const SLOT_W = 196;
const SLOT_H = 96;
const SLOT_Y = 72;
const SLOT_X: Readonly<Record<SlotName, number>> = { blue: 8, green: CHART_WIDTH - 8 - SLOT_W };
const SLOT_WORD: Readonly<Record<SlotName, MessageKey>> = { blue: "charts.bg.slot.blue", green: "charts.bg.slot.green" };
const ROUTER_W = 170;
const ROUTER_H = 34;
const ROUTER_X = (CHART_WIDTH - ROUTER_W) / 2;
const AB_Y = SLOT_Y + SLOT_H + 26;
const ARM_H = 24;
const BAR_X = 130;
const BAR_W = 190;
const NOT_RECORDED: MessageKey = "charts.not_recorded";

/** A weight is a percentage: a measured number outside 0 to 100 is not drawn as a bar (it is a gap that says so). */
function weightOf(datum: Datum | null | undefined, t: Translate): Plotted | null {
  if (datum === null || datum === undefined) return null;
  const plotted = plot(datum, t);
  if (plotted.kind === "point" && (plotted.amount < 0 || plotted.amount > 100)) {
    return { kind: "gap", word: stateWord(t, "not_measured"), reason: t("charts.reason.outside_range") };
  }
  return plotted;
}

function receives(weight: Plotted | null): "yes" | "no" | "unknown" {
  if (weight === null || weight.kind !== "point") return "unknown";
  return weight.amount > 0 ? "yes" : "no";
}

const stateWords = (view: SlotView | undefined, t: Translate) =>
  view === undefined ? t("charts.bg.state_not_recorded") : t("charts.bg.state_is", { status: view.status ?? t(NOT_RECORDED) });
/** The state line, cut to the slot's width (the whole text is in its title and in the table). */
const stateFit = (view: SlotView | undefined, t: Translate) => fitLabel(stateWords(view, t), SLOT_W - 16, FONT_SMALL);

/** The text of the version line (to know whether it fits: if not, the browser squeezes it to the slot, never cuts it). */
const versionLine = (view: SlotView | undefined, t: Translate) =>
  view?.version === null || view?.version === undefined
    ? t("charts.bg.version_not_recorded")
    : t("charts.bg.version", { value: typeof view.version === "number" ? shown(view.version) : view.version });

function Glyph({ slot, x, y }: { slot: SlotName; x: number; y: number }) {
  // a different SHAPE for each slot (square, circle), so the slot is not told by the word "blue" or by colour alone
  return slot === "blue" ? (
    <rect className="chart-slot-glyph" x={x} y={y} width={12} height={12} />
  ) : (
    <circle className="chart-slot-glyph" cx={x + 6} cy={y + 6} r={6.5} />
  );
}

/**
 * Where the model runs and how traffic reaches it. The Blue and Green slots, each with its state, version, digest
 * and route weight, hang under the router (with the route generation). The A/B experiment is a DIFFERENT element
 * below, with its own dashed border and its own arms: Blue-Green is where the model sits, A/B is how traffic is
 * split between candidates, and they are separate states (docs/design/07-serving.md). A weight that was not
 * measured is a hatched marker, never 0; an experiment that is not recorded says so.
 */
export function BlueGreenDiagram(props: BlueGreenProps) {
  const t = useT();
  const notRecorded = t(NOT_RECORDED);
  const found = (name: SlotName) => props.slots.find((s) => s.slot === name);
  const blue = found("blue");
  const green = found("green");
  const empty = blue === undefined && green === undefined;
  const views = ([["blue", blue], ["green", green]] as const).map(([name, view]) => ({
    name,
    view,
    weight: weightOf(view?.weight, t),
  }));
  const ab = props.ab ?? null;
  const arms = ab === null ? [] : ab.arms.map((arm) => ({ arm, weight: weightOf(arm.weight, t) ?? plot(arm.weight, t) }));
  const abHeight = ab === null ? 40 : 34 + Math.max(1, arms.length) * ARM_H + 6;
  const height = AB_Y + abHeight + 4;
  const gaps = [
    ...views.flatMap((v) => (v.weight !== null && isGap(v.weight) ? [t("charts.bg.gap_weight", { slot: t(SLOT_WORD[v.name]), gap: gapText(v.weight, t) })] : [])),
    ...arms.flatMap((a) => (isGap(a.weight) ? [t("charts.bg.gap_arm", { label: a.arm.label, gap: gapText(a.weight, t) })] : [])),
  ];

  const desc = [
    props.routeGeneration === null || props.routeGeneration === undefined
      ? t("charts.bg.desc.router_unrecorded")
      : t("charts.bg.desc.router", { n: formatNumber(props.routeGeneration) }),
    ...views.map((v) => {
      const w = v.weight;
      return v.view === undefined
        ? t("charts.bg.desc.slot_unrecorded", { slot: t(SLOT_WORD[v.name]) })
        : t("charts.bg.desc.slot", {
            slot: t(SLOT_WORD[v.name]),
            state: v.view.status ?? notRecorded,
            weight: w === null ? notRecorded : w.kind === "point" ? `${formatNumber(w.amount)}%` : gapText(w, t),
          });
    }),
    ab === null
      ? t("charts.bg.desc.ab_unrecorded")
      : t("charts.bg.desc.ab", { arms: arms.map((a) => `${a.arm.label} ${isGap(a.weight) ? gapText(a.weight, t) : `${formatNumber(a.weight.amount)}%`}`).join(", ") }),
  ].join(" ");

  const table = (
    <>
      <p data-route-generation-row="true">
        {t("charts.bg.route_generation_row")}{" "}
        {props.routeGeneration === null || props.routeGeneration === undefined ? (
          notRecorded
        ) : (
          <span data-table-value="route-generation">
            <Num value={props.routeGeneration} />
          </span>
        )}
      </p>
      <DataTable
        caption={t("charts.bg.caption_slots", { title: props.title })}
        columns={[t("charts.bg.col.slot"), t("charts.bg.col.status"), t("charts.bg.col.version"), t("charts.bg.col.digest"), t("charts.bg.col.weight"), t("charts.bg.col.receives")]}
        rows={views.map((v) => ({
          key: v.name,
          cells: [
            t(SLOT_WORD[v.name]),
            <td key="s" className={v.view?.status ? undefined : "none"}>
              {v.view === undefined ? notRecorded : (v.view.status ?? notRecorded)}
            </td>,
            <td
              key="v"
              className={v.view?.version === null || v.view?.version === undefined ? "none" : undefined}
              {...(v.view?.version === null || v.view?.version === undefined ? {} : { "data-table-value": `${v.name}:version` })}
            >
              {v.view?.version === null || v.view?.version === undefined ? notRecorded : typeof v.view.version === "number" ? <Num value={v.view.version} /> : v.view.version}
            </td>,
            <td key="d" className={v.view?.digest ? undefined : "none"}>
              {v.view?.digest ? <code>{v.view.digest}</code> : notRecorded}
            </td>,
            v.weight === null ? (
              <td key="w" className="none">
                {notRecorded}
              </td>
            ) : (
              <ValueCell key="w" plotted={v.weight} cellKey={`${v.name}:weight`} />
            ),
            <td key="r">{t({ yes: "charts.bg.yes", no: "charts.bg.no", unknown: "charts.bg.not_known" }[receives(v.weight)] as MessageKey)}</td>,
          ],
        }))}
      />
      {ab === null ? (
        <p className="none" data-ab="none">
          {t("charts.bg.ab_unrecorded_line")}
        </p>
      ) : (
        <DataTable
          caption={t("charts.bg.caption_ab", {
            title: props.title,
            experiment: ab.experimentId ? ` ${ab.experimentId}` : "",
            state: ab.status ? t("charts.bg.ab_state", { status: ab.status }) : "",
          })}
          columns={[t("charts.bg.col.arm"), t("charts.bg.col.role"), t("charts.bg.col.allocation")]}
          rows={arms.map((a) => ({
            key: a.arm.id,
            cells: [
              a.arm.label,
              <td key="r" className={a.arm.role ? undefined : "none"}>
                {a.arm.role ?? notRecorded}
              </td>,
              <ValueCell key="w" plotted={a.weight} cellKey={`ab:${a.arm.id}`} />,
            ],
          }))}
        />
      )}
    </>
  );

  const notes = (
    <>
      <p className="hint chart-key" data-chart-key="true">
        {t("charts.bg.key")}
      </p>
      {gaps.length > 0 ? (
        <ul className="plain chart-gaps" data-chart-gaps="true">
          {gaps.map((text) => (
            <li key={text}>{t("charts.gap.hatched_never_zero", { text })}</li>
          ))}
        </ul>
      ) : null}
    </>
  );

  const barX = linear([0, 100], [BAR_X, BAR_X + BAR_W]);

  return (
    <ChartFrame
      kind="blue-green"
      title={props.title}
      term={props.term}
      desc={desc}
      empty={empty}
      emptyText={props.emptyText}
      height={height}
      table={table}
      notes={notes}
      {...(props.level === undefined ? {} : { level: props.level })}
    >
      <g data-part="router">
        <rect className="chart-router" x={ROUTER_X} y={0} width={ROUTER_W} height={ROUTER_H} rx={4} />
        <Txt className="chart-label" x={CHART_WIDTH / 2} y={15} textAnchor="middle">
          {t("charts.bg.router")}
        </Txt>
        <Txt className="chart-value-small" x={CHART_WIDTH / 2} y={29} textAnchor="middle" data-route-generation="true">
          {props.routeGeneration === null || props.routeGeneration === undefined ? (
            t("charts.bg.route_generation_not_recorded")
          ) : (
            rich(t, "charts.bg.route_generation", {
              n: el(shown(props.routeGeneration), <tspan data-chart-value="route-generation">{shown(props.routeGeneration)}</tspan>),
            }).node
          )}
        </Txt>
      </g>
      {views.map((v) => {
        const x = SLOT_X[v.name];
        const cx0 = x + SLOT_W / 2;
        const rec = receives(v.weight);
        const digest = v.view?.digest ? fitLabel(v.view.digest, SLOT_W - 16, FONT_SMALL) : null;
        const labelY = ROUTER_H + (SLOT_Y - ROUTER_H) / 2 + 4;
        return (
          <g key={v.name} data-slot={v.name} data-receives={rec}>
            <g className="chart-edge" data-edge={`router>${v.name}`}>
              <polyline points={pointsOf([[CHART_WIDTH / 2 + (v.name === "blue" ? -30 : 30), ROUTER_H], [cx0, ROUTER_H + 14], [cx0, SLOT_Y - 6]])} />
              <polygon className="chart-arrow" points={pointsOf(arrowHead(cx0, SLOT_Y, 0, 1))} />
            </g>
            {v.weight === null ? (
              <Txt className="chart-gap-text" x={cx0 + 6} y={labelY} data-gap-word={`${v.name}:weight`}>
                {t("charts.bg.weight_not_recorded")}
              </Txt>
            ) : v.weight.kind === "point" ? (
              <Txt className="chart-value" x={cx0 + 6} y={labelY} data-weight-label={v.name}>
                <tspan data-chart-value={`${v.name}:weight`}>{shown(v.weight.amount)}</tspan>%
              </Txt>
            ) : (
              <GapText text={t("charts.bg.weight_gap", { gap: gapText(v.weight, t) })} x={cx0 + 6} y={labelY} maxWidth={SLOT_W - 10} />
            )}
            <rect
              className={v.view === undefined ? "chart-slot chart-slot-missing" : rec === "yes" ? "chart-slot chart-slot-live" : "chart-slot"}
              x={x}
              y={SLOT_Y}
              width={SLOT_W}
              height={SLOT_H}
              rx={4}
              data-slot-box={v.name}
            />
            <Glyph slot={v.name} x={x + 8} y={SLOT_Y + 8} />
            <Txt className="chart-label" x={x + 26} y={SLOT_Y + 19}>
              {t(SLOT_WORD[v.name])}
            </Txt>
            <Txt className="chart-value-small" x={x + 8} y={SLOT_Y + 38} data-slot-state={v.name}>
              {stateFit(v.view, t).truncated ? <Tip>{stateWords(v.view, t)}</Tip> : null}
              {stateFit(v.view, t).text}
            </Txt>
            <Txt className="chart-value-small" x={x + 8} y={SLOT_Y + 54} {...squeeze(versionLine(v.view, t), FONT_SMALL, false, SLOT_W - 16)}>
              {v.view?.version === null || v.view?.version === undefined ? (
                t("charts.bg.version_not_recorded")
              ) : (
                rich(t, "charts.bg.version", {
                  value: el(
                    typeof v.view.version === "number" ? shown(v.view.version) : v.view.version,
                    <tspan data-chart-value={`${v.name}:version`}>{typeof v.view.version === "number" ? shown(v.view.version) : v.view.version}</tspan>,
                  ),
                }).node
              )}
            </Txt>
            <Txt className="chart-value-small" x={x + 8} y={SLOT_Y + 70}>
              {digest === null ? t("charts.bg.digest_not_recorded") : digest.text}
              {digest?.truncated ? <Tip>{v.view?.digest}</Tip> : null}
            </Txt>
            <Txt className="chart-traffic" x={x + 8} y={SLOT_Y + 87}>
              {rec === "yes" ? t("charts.bg.receives_traffic") : rec === "no" ? t("charts.bg.no_traffic") : t("charts.bg.traffic_not_known")}
            </Txt>
          </g>
        );
      })}
      <g data-part="ab" data-ab={ab === null ? "none" : "recorded"}>
        <rect className="chart-ab" x={8} y={AB_Y} width={CHART_WIDTH - 16} height={abHeight} rx={6} />
        <Txt className="chart-label" x={16} y={AB_Y + 17}>
          {t("charts.bg.ab_title")}
        </Txt>
        {ab === null ? (
          <Txt className="chart-gap-text" x={16} y={AB_Y + 33}>
            {t("charts.bg.ab_unrecorded_svg")}
          </Txt>
        ) : arms.length === 0 ? (
          <Txt className="chart-gap-text" x={16} y={AB_Y + 36}>
            {t("charts.bg.no_arms")}
          </Txt>
        ) : (
          arms.map((a, index) => {
            const y = AB_Y + 26 + index * ARM_H;
            const label = fitLabel(a.arm.label, BAR_X - 24, FONT);
            return (
              <g key={a.arm.id} data-ab-arm={a.arm.id}>
                <Txt className="chart-label" x={16} y={y + 14} data-label-id={`ab:${a.arm.id}`}>
                  {label.truncated ? <Tip>{a.arm.label}</Tip> : null}
                  {label.text}
                </Txt>
                {a.weight.kind === "point" ? (
                  <>
                    <rect className="chart-meter-track" x={BAR_X} y={y + 3} width={BAR_W} height={14} />
                    <rect className="chart-bar chart-bar-candidate" x={BAR_X} y={y + 3} width={barX(a.weight.amount) - BAR_X} height={14} data-ab-bar={a.arm.id} />
                    <Txt className="chart-value-small" x={BAR_X + BAR_W + 6} y={y + 14}>
                      <tspan data-chart-value={`ab:${a.arm.id}`}>{shown(a.weight.amount)}</tspan>%
                    </Txt>
                  </>
                ) : (
                  <>
                    <HatchBox x={BAR_X} y={y + 3} width={BAR_W} height={14} label={`${a.arm.label}: ${gapText(a.weight, t)}`} />
                    <GapText text={a.weight.word} x={BAR_X + BAR_W + 6} y={y + 14} maxWidth={CHART_WIDTH - BAR_X - BAR_W - 14} />
                  </>
                )}
              </g>
            );
          })
        )}
      </g>
    </ChartFrame>
  );
}
