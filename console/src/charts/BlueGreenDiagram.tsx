import type { TermId } from "../glossary";
import { ChartFrame, DataTable } from "./ChartFrame";
import { CHART_WIDTH, FONT, FONT_SMALL, arrowHead, fitLabel, linear, pointsOf, squeeze } from "./geometry";
import { gapText, isGap, plot, type Datum, type Plotted } from "./types";
import { GapText, HatchBox, Tip, Txt, ValueCell, shown } from "./ui";
import { STATE_LABEL } from "../components/measure";
import { Num, formatNumber } from "../format";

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
const SLOT_WORD: Readonly<Record<SlotName, string>> = { blue: "Blue slot", green: "Green slot" };
const ROUTER_W = 170;
const ROUTER_H = 34;
const ROUTER_X = (CHART_WIDTH - ROUTER_W) / 2;
const AB_Y = SLOT_Y + SLOT_H + 26;
const ARM_H = 24;
const BAR_X = 130;
const BAR_W = 190;
const NOT_RECORDED = "not recorded";

/** A weight is a percentage: a measured number outside 0 to 100 is not drawn as a bar (it is a gap that says so). */
function weightOf(datum: Datum | null | undefined): Plotted | null {
  if (datum === null || datum === undefined) return null;
  const plotted = plot(datum);
  if (plotted.kind === "point" && (plotted.amount < 0 || plotted.amount > 100)) {
    return { kind: "gap", word: STATE_LABEL.not_measured, reason: "outside 0 to 100" };
  }
  return plotted;
}

function receives(weight: Plotted | null): "yes" | "no" | "unknown" {
  if (weight === null || weight.kind !== "point") return "unknown";
  return weight.amount > 0 ? "yes" : "no";
}

const stateWords = (view: SlotView | undefined) => (view === undefined ? `state ${NOT_RECORDED}` : `state: ${view.status ?? NOT_RECORDED}`);
/** The state line, cut to the slot's width (the whole text is in its title and in the table). */
const stateFit = (view: SlotView | undefined) => fitLabel(stateWords(view), SLOT_W - 16, FONT_SMALL);

/** The text of the version line (to know whether it fits: if not, the browser squeezes it to the slot, never cuts it). */
const versionLine = (view: SlotView | undefined) =>
  view?.version === null || view?.version === undefined ? `version ${NOT_RECORDED}` : `version ${typeof view.version === "number" ? shown(view.version) : view.version}`;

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
  const found = (name: SlotName) => props.slots.find((s) => s.slot === name);
  const blue = found("blue");
  const green = found("green");
  const empty = blue === undefined && green === undefined;
  const views = ([["blue", blue], ["green", green]] as const).map(([name, view]) => ({
    name,
    view,
    weight: weightOf(view?.weight),
  }));
  const ab = props.ab ?? null;
  const arms = ab === null ? [] : ab.arms.map((arm) => ({ arm, weight: weightOf(arm.weight) ?? plot(arm.weight) }));
  const abHeight = ab === null ? 40 : 34 + Math.max(1, arms.length) * ARM_H + 6;
  const height = AB_Y + abHeight + 4;
  const gaps = [
    ...views.flatMap((v) => (v.weight !== null && isGap(v.weight) ? [`${SLOT_WORD[v.name]} route weight: ${gapText(v.weight)}`] : [])),
    ...arms.flatMap((a) => (isGap(a.weight) ? [`A/B arm ${a.arm.label} allocation: ${gapText(a.weight)}`] : [])),
  ];

  const desc = [
    `Router with ${props.routeGeneration === null || props.routeGeneration === undefined ? "route generation not recorded" : `route generation ${formatNumber(props.routeGeneration)}`}, sending traffic to the Blue and Green slots.`,
    ...views.map((v) => {
      const w = v.weight;
      return `${SLOT_WORD[v.name]}: ${v.view === undefined ? NOT_RECORDED : `state ${v.view.status ?? NOT_RECORDED}, route weight ${w === null ? NOT_RECORDED : w.kind === "point" ? `${formatNumber(w.amount)}%` : gapText(w)}`}.`;
    }),
    ab === null
      ? "A/B experiment, a separate element: not recorded."
      : `A/B experiment, a separate element from Blue-Green: ${arms.map((a) => `${a.arm.label} ${isGap(a.weight) ? gapText(a.weight) : `${formatNumber(a.weight.amount)}%`}`).join(", ")}.`,
  ].join(" ");

  const table = (
    <>
      <p data-route-generation-row="true">
        Route generation:{" "}
        {props.routeGeneration === null || props.routeGeneration === undefined ? (
          NOT_RECORDED
        ) : (
          <span data-table-value="route-generation">
            <Num value={props.routeGeneration} />
          </span>
        )}
      </p>
      <DataTable
        caption={`${props.title}: the Blue and Green slots`}
        columns={["Slot", "State", "Version", "Digest", "Route weight (%)", "Receives traffic"]}
        rows={views.map((v) => ({
          key: v.name,
          cells: [
            SLOT_WORD[v.name],
            <td key="s" className={v.view?.status ? undefined : "none"}>
              {v.view === undefined ? NOT_RECORDED : (v.view.status ?? NOT_RECORDED)}
            </td>,
            <td
              key="v"
              className={v.view?.version === null || v.view?.version === undefined ? "none" : undefined}
              {...(v.view?.version === null || v.view?.version === undefined ? {} : { "data-table-value": `${v.name}:version` })}
            >
              {v.view?.version === null || v.view?.version === undefined ? NOT_RECORDED : typeof v.view.version === "number" ? <Num value={v.view.version} /> : v.view.version}
            </td>,
            <td key="d" className={v.view?.digest ? undefined : "none"}>
              {v.view?.digest ? <code>{v.view.digest}</code> : NOT_RECORDED}
            </td>,
            v.weight === null ? (
              <td key="w" className="none">
                {NOT_RECORDED}
              </td>
            ) : (
              <ValueCell key="w" plotted={v.weight} cellKey={`${v.name}:weight`} />
            ),
            <td key="r">{{ yes: "yes", no: "no", unknown: "not known" }[receives(v.weight)]}</td>,
          ],
        }))}
      />
      {ab === null ? (
        <p className="none" data-ab="none">
          A/B experiment: {NOT_RECORDED}.
        </p>
      ) : (
        <DataTable
          caption={`${props.title}: the A/B experiment${ab.experimentId ? ` ${ab.experimentId}` : ""}${ab.status ? `, state ${ab.status}` : ""} (separate from Blue-Green)`}
          columns={["A/B arm", "Role", "Allocation (%)"]}
          rows={arms.map((a) => ({
            key: a.arm.id,
            cells: [
              a.arm.label,
              <td key="r" className={a.arm.role ? undefined : "none"}>
                {a.arm.role ?? NOT_RECORDED}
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
        Square: Blue slot. Circle: Green slot. Thick border: the slot receives traffic. The dashed panel below is the A/B experiment: a separate state
        from Blue-Green (Blue-Green is where the model sits, A/B is how traffic is split).
      </p>
      {gaps.length > 0 ? (
        <ul className="plain chart-gaps" data-chart-gaps="true">
          {gaps.map((text) => (
            <li key={text}>{text} (hatched, never 0)</li>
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
          router
        </Txt>
        <Txt className="chart-value-small" x={CHART_WIDTH / 2} y={29} textAnchor="middle" data-route-generation="true">
          {props.routeGeneration === null || props.routeGeneration === undefined ? (
            "route generation not recorded"
          ) : (
            <>
              route generation <tspan data-chart-value="route-generation">{shown(props.routeGeneration)}</tspan>
            </>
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
                weight {NOT_RECORDED}
              </Txt>
            ) : v.weight.kind === "point" ? (
              <Txt className="chart-value" x={cx0 + 6} y={labelY} data-weight-label={v.name}>
                <tspan data-chart-value={`${v.name}:weight`}>{shown(v.weight.amount)}</tspan>%
              </Txt>
            ) : (
              <GapText text={`weight ${gapText(v.weight)}`} x={cx0 + 6} y={labelY} maxWidth={SLOT_W - 10} />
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
              {SLOT_WORD[v.name]}
            </Txt>
            <Txt className="chart-value-small" x={x + 8} y={SLOT_Y + 38} data-slot-state={v.name}>
              {stateFit(v.view).truncated ? <Tip>{stateWords(v.view)}</Tip> : null}
              {stateFit(v.view).text}
            </Txt>
            <Txt className="chart-value-small" x={x + 8} y={SLOT_Y + 54} {...squeeze(versionLine(v.view), FONT_SMALL, false, SLOT_W - 16)}>
              {v.view?.version === null || v.view?.version === undefined ? (
                `version ${NOT_RECORDED}`
              ) : (
                <>
                  version <tspan data-chart-value={`${v.name}:version`}>{typeof v.view.version === "number" ? shown(v.view.version) : v.view.version}</tspan>
                </>
              )}
            </Txt>
            <Txt className="chart-value-small" x={x + 8} y={SLOT_Y + 70}>
              {digest === null ? `digest ${NOT_RECORDED}` : digest.text}
              {digest?.truncated ? <Tip>{v.view?.digest}</Tip> : null}
            </Txt>
            <Txt className="chart-traffic" x={x + 8} y={SLOT_Y + 87}>
              {rec === "yes" ? "receives traffic" : rec === "no" ? "no traffic" : "traffic not known"}
            </Txt>
          </g>
        );
      })}
      <g data-part="ab" data-ab={ab === null ? "none" : "recorded"}>
        <rect className="chart-ab" x={8} y={AB_Y} width={CHART_WIDTH - 16} height={abHeight} rx={6} />
        <Txt className="chart-label" x={16} y={AB_Y + 17}>
          A/B experiment (separate from Blue-Green)
        </Txt>
        {ab === null ? (
          <Txt className="chart-gap-text" x={16} y={AB_Y + 33}>
            A/B experiment: {NOT_RECORDED}
          </Txt>
        ) : arms.length === 0 ? (
          <Txt className="chart-gap-text" x={16} y={AB_Y + 36}>
            no arms recorded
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
                    <HatchBox x={BAR_X} y={y + 3} width={BAR_W} height={14} label={`${a.arm.label}: ${gapText(a.weight)}`} />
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
