import type { TermId } from "../glossary";
import { ChartFrame, DataTable } from "./ChartFrame";
import { CHART_WIDTH, FONT, FONT_SMALL, arrowHead, fitLabel, pointsOf, type Point } from "./geometry";
import { gapText, isGap, plot, type Datum, type Plotted } from "./types";
import { HatchBox, Tip, Txt, ValueCell, shown } from "./ui";
import { useT, type MessageKey, type Translate } from "../i18n";
import { el, rich } from "./rich";

export type StageStatus = "succeeded" | "ran" | "cache_hit" | "failed" | "running" | "pending" | "cancelled" | "unknown";

export interface FlowStage {
  readonly id: string;
  readonly label: string;
  readonly status: StageStatus;
  /** the wall time in seconds; missing (null or undefined): not recorded (never shown as 0) */
  readonly seconds?: Datum | null | undefined;
}

export interface StageFlowProps {
  title: string;
  term: TermId;
  level?: 2 | 3 | 4;
  /** in the order the pipeline runs them; drawn left to right, wrapping to the next row on a narrow chart */
  stages: readonly FlowStage[];
  emptyText?: string;
}

/** The message of the word of each status. The ledger's own state names (`succeeded`, `ran`, `failed` ...) read the same in every language. */
export const STAGE_WORD: Readonly<Record<StageStatus, MessageKey>> = {
  succeeded: "charts.stage.word.succeeded",
  ran: "charts.stage.word.ran",
  cache_hit: "charts.stage.word.cache_hit",
  failed: "charts.stage.word.failed",
  running: "charts.stage.word.running",
  pending: "charts.stage.word.pending",
  cancelled: "charts.stage.word.cancelled",
  unknown: "charts.stage.word.unknown",
};

const BOX_CLASS: Readonly<Record<StageStatus, string>> = {
  succeeded: "chart-stage chart-stage-succeeded",
  ran: "chart-stage chart-stage-succeeded",
  cache_hit: "chart-stage chart-stage-cache",
  failed: "chart-stage chart-stage-failed",
  running: "chart-stage chart-stage-running",
  pending: "chart-stage chart-stage-pending",
  cancelled: "chart-stage chart-stage-cancelled",
  unknown: "chart-stage chart-stage-unknown",
};

const BOX_W = 124;
const BOX_H = 62;
const GAP_X = 16;
const GAP_Y = 34;
const PER_ROW = 3;
const MARGIN = (CHART_WIDTH - (PER_ROW * BOX_W + (PER_ROW - 1) * GAP_X)) / 2;

/** The icon of a status: its own SHAPE (check, cross, triangle, circle, two squares, slash, question mark). */
function Icon({ status, x, y }: { status: StageStatus; x: number; y: number }) {
  switch (status) {
    case "succeeded":
    case "ran":
      return <polyline className="chart-icon" points={pointsOf([[x, y + 8], [x + 5, y + 13], [x + 14, y + 2]])} />;
    case "failed":
      return (
        <g className="chart-icon">
          <line x1={x} y1={y + 1} x2={x + 13} y2={y + 14} />
          <line x1={x + 13} y1={y + 1} x2={x} y2={y + 14} />
        </g>
      );
    case "running":
      return <polygon className="chart-icon chart-icon-fill" points={pointsOf([[x, y], [x + 13, y + 7], [x, y + 14]])} />;
    case "pending":
      return <circle className="chart-icon" cx={x + 7} cy={y + 7} r={6} />;
    case "cache_hit":
      return (
        <g className="chart-icon">
          <rect x={x} y={y + 4} width={10} height={10} />
          <rect x={x + 4} y={y} width={10} height={10} />
        </g>
      );
    case "cancelled":
      return (
        <g className="chart-icon">
          <circle cx={x + 7} cy={y + 7} r={6} />
          <line x1={x + 2} y1={y + 12} x2={x + 12} y2={y + 2} />
        </g>
      );
    default:
      return (
        <Txt className="chart-icon-text" x={x + 3} y={y + 13}>
          ?
        </Txt>
      );
  }
}

interface Placed {
  readonly stage: FlowStage;
  readonly plotted: Plotted | null;
  readonly x: number;
  readonly y: number;
}

/** The words under a stage's status when it has no drawn duration: a gap's own word, or "time not recorded" (as the table says). */
function durationLine(plotted: Plotted | null, t: Translate): string {
  if (plotted !== null) return plotted.kind === "point" ? "" : plotted.word;
  return t("charts.stage.time_not_recorded");
}

/** The connector from one box to the next: straight inside a row, an elbow through the gap between rows when it wraps. */
function Connector({ from, to }: { from: Placed; to: Placed }) {
  if (from.y === to.y) {
    const x1 = from.x + BOX_W;
    const x2 = to.x;
    const y = from.y + BOX_H / 2;
    return (
      <g className="chart-edge" data-edge={`${from.stage.id}>${to.stage.id}`}>
        <line x1={x1} y1={y} x2={x2 - 6} y2={y} />
        <polygon className="chart-arrow" points={pointsOf(arrowHead(x2, y, 1, 0))} />
      </g>
    );
  }
  const startX = from.x + BOX_W / 2;
  const startY = from.y + BOX_H;
  const endX = to.x + BOX_W / 2;
  const endY = to.y;
  const midY = startY + GAP_Y / 2;
  const path: Point[] = [
    [startX, startY],
    [startX, midY],
    [endX, midY],
    [endX, endY - 6],
  ];
  return (
    <g className="chart-edge" data-edge={`${from.stage.id}>${to.stage.id}`}>
      <polyline points={pointsOf(path)} />
      <polygon className="chart-arrow" points={pointsOf(arrowHead(endX, endY, 0, 1))} />
    </g>
  );
}

/**
 * The stages of a pipeline as a flow, left to right (wrapping to a new row so each box stays readable on a narrow
 * screen), each with a status that is BOTH a shape and a word, and its duration. A stage with no duration says
 * "duration not recorded"; a duration is never invented or shown as 0. Durations go through the number display.
 */
export function StageFlow(props: StageFlowProps) {
  const t = useT();
  const placed: Placed[] = props.stages.map((stage, index) => ({
    stage,
    plotted: stage.seconds === null || stage.seconds === undefined ? null : plot(stage.seconds, t),
    x: MARGIN + (index % PER_ROW) * (BOX_W + GAP_X),
    y: Math.floor(index / PER_ROW) * (BOX_H + GAP_Y),
  }));
  const rows = Math.ceil(placed.length / PER_ROW);
  const height = rows === 0 ? 0 : rows * BOX_H + (rows - 1) * GAP_Y + 4;
  const gaps = placed.filter((p) => p.plotted !== null && isGap(p.plotted));

  const desc = t(placed.length === 1 ? "charts.stage.desc.one" : "charts.stage.desc.other", {
    n: placed.length,
    list: placed.map((p) => `${p.stage.label} (${t(STAGE_WORD[p.stage.status])})`).join(", "),
  });

  const table = (
    <DataTable
      caption={t("charts.stage.caption", { title: props.title })}
      columns={[t("charts.stage.col.stage"), t("charts.stage.col.status"), t("charts.stage.col.duration")]}
      rows={placed.map((p) => ({
        key: p.stage.id,
        cells: [
          p.stage.label,
          <td key="s" data-stage-status={p.stage.status}>
            {t(STAGE_WORD[p.stage.status])}
          </td>,
          p.plotted === null ? (
            <td key="d" className="none">
              {t("charts.stage.not_recorded")}
            </td>
          ) : (
            <ValueCell key="d" plotted={p.plotted} cellKey={`${p.stage.id}:seconds`} />
          ),
        ],
      }))}
    />
  );

  const notes = (
    <>
      <p className="hint chart-key" data-chart-key="true">
        {t("charts.stage.key")}
      </p>
      {gaps.length > 0 ? (
        <ul className="plain chart-gaps" data-chart-gaps="true">
          {gaps.map((p) => (
            <li key={p.stage.id}>
              {t("charts.stage.gap_item", { label: p.stage.label, gap: p.plotted !== null && isGap(p.plotted) ? gapText(p.plotted, t) : "" })}
            </li>
          ))}
        </ul>
      ) : null}
    </>
  );

  return (
    <ChartFrame
      kind="stage-flow"
      title={props.title}
      term={props.term}
      desc={desc}
      empty={placed.length === 0}
      emptyText={props.emptyText}
      height={height}
      table={table}
      notes={notes}
      {...(props.level === undefined ? {} : { level: props.level })}
    >
      {placed.slice(1).map((to, index) => {
        const from = placed[index];
        return from === undefined ? null : <Connector key={`${from.stage.id}>${to.stage.id}`} from={from} to={to} />;
      })}
      {placed.map((p) => {
        const label = fitLabel(p.stage.label, BOX_W - 32, FONT);
        const line = durationLine(p.plotted, t);
        return (
          <g key={p.stage.id} data-stage={p.stage.id} data-status={p.stage.status}>
            <rect className={BOX_CLASS[p.stage.status]} x={p.x} y={p.y} width={BOX_W} height={BOX_H} rx={4} data-stage-box={p.stage.id} />
            {p.stage.status === "cache_hit" || p.stage.status === "running" ? (
              <rect className="chart-stage-inner" x={p.x + 3} y={p.y + 3} width={BOX_W - 6} height={BOX_H - 6} rx={3} />
            ) : null}
            <Icon status={p.stage.status} x={p.x + 8} y={p.y + 8} />
            <Txt className="chart-label" x={p.x + 28} y={p.y + 20} data-label-id={p.stage.id}>
              {label.truncated ? <Tip>{p.stage.label}</Tip> : null}
              {label.text}
            </Txt>
            <Txt className="chart-stage-word" x={p.x + 8} y={p.y + 38} data-stage-word={p.stage.id}>
              {t(STAGE_WORD[p.stage.status])}
            </Txt>
            {p.plotted !== null && p.plotted.kind === "point" ? (
              <Txt className="chart-value-small" x={p.x + 8} y={p.y + 54}>
                {rich(t, "charts.stage.seconds", { value: el(shown(p.plotted.amount), <tspan data-chart-value={`${p.stage.id}:seconds`}>{shown(p.plotted.amount)}</tspan>) }).node}
              </Txt>
            ) : line === "" ? null : (
              <>
                {p.plotted !== null && isGap(p.plotted) ? (
                  <HatchBox x={p.x + BOX_W - 36} y={p.y + 44} width={28} height={12} label={gapText(p.plotted, t)} />
                ) : null}
              <Txt className={"chart-gap-text"} x={p.x + 8} y={p.y + 54} data-stage-gap={p.stage.id}>
                {p.plotted !== null && isGap(p.plotted) ? <Tip>{gapText(p.plotted, t)}</Tip> : null}
                {fitLabel(line, BOX_W - 12, FONT_SMALL).text}
              </Txt>
              </>
            )}
          </g>
        );
      })}
    </ChartFrame>
  );
}
