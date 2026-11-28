import type { TermId } from "../glossary";
import { ChartFrame, DataTable } from "./ChartFrame";
import { CHART_WIDTH, FONT, FONT_SMALL, arrowHead, fitLabel, pointsOf, type Point } from "./geometry";
import { MaybeLink, Tip, Txt, internalPath } from "./ui";
import { useT, type MessageKey, type Translate } from "../i18n";
import { identifierWords } from "./words";

export interface LineageNode {
  readonly id: string;
  readonly label: string;
  /** what the node is: data, split, train, candidate, evaluation, permit, release ... (printed as a word) */
  readonly kind: string;
  /** a digest or id of the thing (shown shortened; the whole text is in the title and the table) */
  readonly ref?: string | null | undefined;
  /** an internal path of the console (`/models/...`). Anything else is not a link. */
  readonly to?: string | null | undefined;
  /** false: this link of the chain is known to exist but nothing is recorded for it (drawn dashed, "not recorded") */
  readonly recorded?: boolean | undefined;
  /**
   * the status word the records give the thing (a permit that is `revoked`, a release that is not current): drawn in the
   * node and in the table, so a revoked or expired thing never looks like a live one. `null`: the status is NOT recorded
   * (said so). Missing: the kind of node has no status.
   */
  readonly status?: string | null | undefined;
}

export interface LineageEdge {
  readonly from: string;
  readonly to: string;
  readonly label?: string | null | undefined;
}

export interface LineageGraphProps {
  title: string;
  term: TermId;
  level?: 2 | 3 | 4;
  nodes: readonly LineageNode[];
  edges: readonly LineageEdge[];
  emptyText?: string;
}

/** The message of the word for a link of the chain that nothing is recorded for. */
export const NOT_RECORDED: MessageKey = "charts.not_recorded";
const NO_STATUS: MessageKey = "charts.lineage.no_status";

/** The words of the kinds of node the console draws; another kind is printed as it is given. */
const KIND_WORD: Readonly<Record<string, MessageKey>> = {
  data: "charts.lineage.kind.data",
  split: "charts.lineage.kind.split",
  train: "charts.lineage.kind.train",
  candidate: "charts.lineage.kind.candidate",
  evaluation: "charts.lineage.kind.evaluation",
  permit: "charts.lineage.kind.permit",
  release: "charts.lineage.kind.release",
  case: "charts.lineage.kind.case",
  model: "charts.lineage.kind.model",
  unknown: "charts.lineage.kind.unknown",
};

function kindWord(t: Translate, kind: string): string {
  const key = Object.hasOwn(KIND_WORD, kind) ? KIND_WORD[kind] : undefined;
  return key === undefined ? kind : t(key);
}

const NODE_W = 116;
const NODE_H = 54;
const GAP_X = 24;
const GAP_Y = 44;
const PER_ROW = 3;
const LANES = 2;

interface Laid {
  readonly node: LineageNode;
  readonly recorded: boolean;
  readonly implicit: boolean;
  readonly x: number;
  readonly y: number;
  readonly row: number;
}

/** The nodes, plus a not-recorded node for every edge end that no node names (a link that is missing is shown, not skipped). */
function withImplicit(nodes: readonly LineageNode[], edges: readonly LineageEdge[]): { all: LineageNode[]; implicit: Set<string> } {
  const known = new Set(nodes.map((n) => n.id));
  const implicit = new Set<string>();
  const all = [...nodes];
  for (const edge of edges) {
    for (const id of [edge.from, edge.to]) {
      if (!known.has(id)) {
        known.add(id);
        implicit.add(id);
        all.push({ id, label: id, kind: "unknown", recorded: false });
      }
    }
  }
  return { all, implicit };
}

/**
 * Longest-path layers (a source is layer 0), by a topological sort. A cycle cannot be layered: the nodes in or behind it
 * are placed after the others, in the order given, and `cyclic` says so (the caller reports it, never hides it).
 */
export function layerOf(ids: readonly string[], edges: readonly LineageEdge[]): { layers: Map<string, number>; cyclic: boolean } {
  const known = new Set(ids);
  const used = edges.filter((e) => e.from !== e.to && known.has(e.from) && known.has(e.to));
  const indegree = new Map(ids.map((id) => [id, 0]));
  for (const e of used) indegree.set(e.to, (indegree.get(e.to) ?? 0) + 1);
  const layers = new Map<string, number>();
  const queue = ids.filter((id) => indegree.get(id) === 0);
  for (const id of queue) layers.set(id, 0);
  for (let head = 0; head < queue.length; head += 1) {
    const id = queue[head];
    if (id === undefined) break;
    for (const e of used) {
      if (e.from !== id) continue;
      layers.set(e.to, Math.max(layers.get(e.to) ?? 0, (layers.get(id) ?? 0) + 1));
      indegree.set(e.to, (indegree.get(e.to) ?? 0) - 1);
      if (indegree.get(e.to) === 0) queue.push(e.to);
    }
  }
  const cyclic = queue.length < ids.length;
  if (cyclic) {
    const after = Math.max(-1, ...layers.values()) + 1;
    for (const id of ids) if (!layers.has(id)) layers.set(id, after);
  }
  return { layers, cyclic };
}

function layout(all: readonly LineageNode[], implicit: ReadonlySet<string>, layers: ReadonlyMap<string, number>): Laid[] {
  const byLayer = new Map<number, LineageNode[]>();
  for (const node of all) {
    const layer = layers.get(node.id) ?? 0;
    byLayer.set(layer, [...(byLayer.get(layer) ?? []), node]);
  }
  const out: Laid[] = [];
  let row = 0;
  for (const layer of [...byLayer.keys()].sort((a, b) => a - b)) {
    const members = byLayer.get(layer) ?? [];
    for (let start = 0; start < members.length; start += PER_ROW) {
      const chunk = members.slice(start, start + PER_ROW);
      const width = chunk.length * NODE_W + (chunk.length - 1) * GAP_X;
      chunk.forEach((node, i) => {
        out.push({
          node,
          recorded: node.recorded !== false && !implicit.has(node.id),
          implicit: implicit.has(node.id),
          x: (CHART_WIDTH - width) / 2 + i * (NODE_W + GAP_X),
          y: row * (NODE_H + GAP_Y),
          row,
        });
      });
      row += 1;
    }
  }
  return out;
}

function EdgeView({ from, to, label, ordinal, lane }: { from: Laid; to: Laid; label: string; ordinal: number; lane: number }) {
  const sx = from.x + NODE_W / 2;
  const tx = to.x + NODE_W / 2;
  const sy = from.y + NODE_H;
  const ty = to.y;
  let path: Point[];
  let head: Point[];
  let labelAt: { x: number; y: number; anchor: "start" | "middle" | "end" };
  if (to.row === from.row + 1) {
    const midY = ty - 12 - (ordinal % 3) * 9;
    path = [[sx, sy], [sx, midY], [tx, midY], [tx, ty - 6]];
    head = arrowHead(tx, ty, 0, 1);
    labelAt = Math.abs(sx - tx) < 20 ? { x: sx + 5, y: midY - 2, anchor: "start" } : { x: (sx + tx) / 2, y: midY - 3, anchor: "middle" };
  } else if (to.row > from.row) {
    // it skips rows: down the margin, so it does not run through the boxes between
    const laneX = CHART_WIDTH - 4 - lane * 4;
    const midY = ty - 12 - (ordinal % 3) * 9;
    path = [[sx, sy], [sx, sy + 10], [laneX, sy + 10], [laneX, midY], [tx, midY], [tx, ty - 6]];
    head = arrowHead(tx, ty, 0, 1);
    labelAt = { x: (tx + laneX) / 2, y: midY - 3, anchor: "middle" };
  } else {
    // it goes back or sideways: along the right margin into the side of the target
    const laneX = CHART_WIDTH - 4 - lane * 4;
    const ex = to.x + NODE_W;
    const ey = to.y + NODE_H / 2;
    path = [[from.x + NODE_W, from.y + NODE_H / 2], [laneX, from.y + NODE_H / 2], [laneX, ey], [ex + 6, ey]];
    head = arrowHead(ex, ey, -1, 0);
    labelAt = { x: laneX - 3, y: (from.y + ey) / 2, anchor: "end" };
  }
  const fitted = fitLabel(label, 110, FONT_SMALL);
  return (
    <g className="chart-edge" data-edge={`${from.node.id}>${to.node.id}`}>
      <polyline points={pointsOf(path)} />
      <polygon className="chart-arrow" points={pointsOf(head)} />
      {label === "" ? null : (
        <Txt className="chart-edge-label" x={labelAt.x} y={labelAt.y} textAnchor={labelAt.anchor} data-edge-label={`${from.node.id}>${to.node.id}`}>
          {fitted.truncated ? <Tip>{label}</Tip> : null}
          {fitted.text}
        </Txt>
      )}
    </g>
  );
}

/**
 * The chain from data to release as a graph: a box per node (its kind as a word, its label, a shortened
 * reference) and an arrow per edge, with the edge's label. Drawn top to bottom so a long chain stays readable on a
 * narrow screen. A node may link to another screen of the console (an internal path only): the picture is a
 * non-interactive `role="img"`, so the links are a list under it (focusable and announced), not anchors inside it. A link of the chain
 * that is missing, or named only by an edge, is a DASHED box that says "not recorded": it is never left out and
 * never given a made-up value.
 */
export function LineageGraph(props: LineageGraphProps) {
  const t = useT();
  const notRecorded = t(NOT_RECORDED);
  const noStatus = t(NO_STATUS);
  const { all, implicit } = withImplicit(props.nodes, props.edges);
  const { layers, cyclic } = layerOf(
    all.map((n) => n.id),
    props.edges,
  );
  const laid = layout(all, implicit, layers);
  const byId = new Map(laid.map((l) => [l.node.id, l]));
  const rows = laid.reduce((most, l) => Math.max(most, l.row + 1), 0);
  const height = rows === 0 ? 0 : rows * NODE_H + (rows - 1) * GAP_Y + 4;
  const unrecorded = laid.filter((l) => !l.recorded);
  const hasStatus = laid.some((l) => l.node.status !== undefined);
  const statusWords = laid.flatMap((l) => (l.node.status === undefined ? [] : [`${l.node.label} ${l.node.status === null ? noStatus : identifierWords(t, l.node.status)}`]));
  const labelOf = (id: string) => byId.get(id)?.node.label ?? id;

  const desc = [
    t("charts.lineage.desc.head", {
      nodes: t(laid.length === 1 ? "charts.lineage.nodes.one" : "charts.lineage.nodes.other", { n: laid.length }),
      edges: t(props.edges.length === 1 ? "charts.lineage.edges.one" : "charts.lineage.edges.other", { n: props.edges.length }),
    }),
    props.edges.map((e) => `${t("charts.lineage.desc.edge", { from: labelOf(e.from), to: labelOf(e.to) })}${e.label === null || e.label === undefined || e.label === "" ? "" : ` (${e.label})`}`).join("; "),
    unrecorded.length > 0 ? t(unrecorded.length === 1 ? "charts.lineage.desc.unrecorded.one" : "charts.lineage.desc.unrecorded.other", { n: unrecorded.length }) : "",
    statusWords.length > 0 ? t("charts.lineage.desc.status", { list: statusWords.join("; ") }) : "",
    cyclic ? t("charts.lineage.desc.cycle") : "",
  ]
    .filter((part) => part !== "")
    .join(" ");

  const table = (
    <>
      <DataTable
        caption={t("charts.lineage.caption_nodes", { title: props.title })}
        columns={[t("charts.lineage.col.node"), t("charts.lineage.col.kind"), t("charts.lineage.col.reference"), t("charts.lineage.col.recorded"), ...(hasStatus ? [t("charts.lineage.col.status")] : [])]}
        rows={laid.map((l) => ({
          key: l.node.id,
          cells: [
            <MaybeLink key="n" to={l.node.to} label={l.node.label}>
              {l.node.label}
            </MaybeLink>,
            <td key="k">{kindWord(t, l.node.kind)}</td>,
            // the same words as the picture: a node that is not recorded has no reference to show, one without a reference says so
            <td key="r" className={!l.recorded || l.node.ref === null || l.node.ref === undefined || l.node.ref === "" ? "none" : undefined}>
              {!l.recorded ? notRecorded : l.node.ref === null || l.node.ref === undefined || l.node.ref === "" ? t("charts.lineage.no_reference") : l.node.ref}
            </td>,
            <td key="d" data-recorded={l.recorded ? "yes" : "no"}>
              {l.recorded ? t("charts.lineage.recorded") : notRecorded}
            </td>,
            ...(hasStatus
              ? [
                  l.node.status === undefined ? (
                    <td key="s" className="none" data-node-status={l.node.id}>
                      {t("charts.lineage.no_status_kind")}
                    </td>
                  ) : (
                    <td key="s" className={l.node.status === null ? "none" : undefined} data-node-status={l.node.id}>
                      {l.node.status === null ? noStatus : identifierWords(t, l.node.status)}
                    </td>
                  ),
                ]
              : []),
          ],
        }))}
      />
      <DataTable
        caption={t("charts.lineage.caption_edges", { title: props.title })}
        columns={[t("charts.lineage.col.from"), t("charts.lineage.col.to"), t("charts.lineage.col.label")]}
        rows={props.edges.map((e, i) => ({
          key: `${e.from}>${e.to}#${i}`,
          cells: [
            labelOf(e.from),
            <td key="t">{labelOf(e.to)}</td>,
            <td key="l" className={e.label === null || e.label === undefined || e.label === "" ? "none" : undefined}>
              {e.label === null || e.label === undefined || e.label === "" ? t("charts.lineage.no_label") : e.label}
            </td>,
          ],
        }))}
      />
    </>
  );

  const linked = laid.filter((l) => internalPath(l.node.to) !== null);
  const notes = (
    <>
      <p className="hint chart-key" data-chart-key="true">
        {t("charts.lineage.key")}
      </p>
      {linked.length > 0 ? (
        <ul className="plain chart-links" data-chart-links="true" aria-label={t("charts.lineage.open_node")}>
          {linked.map((l) => (
            <li key={l.node.id}>
              <MaybeLink to={l.node.to} label={`${l.node.label} (${kindWord(t, l.node.kind)})`}>
                {l.node.label} ({kindWord(t, l.node.kind)})
              </MaybeLink>
            </li>
          ))}
        </ul>
      ) : null}
      {cyclic ? <p className="notice notice-warn">{t("charts.lineage.cycle_notice")}</p> : null}
    </>
  );

  const ordinals = new Map<number, number>();
  return (
    <ChartFrame
      kind="lineage-graph"
      title={props.title}
      term={props.term}
      desc={desc}
      empty={laid.length === 0}
      emptyText={props.emptyText}
      height={height}
      table={table}
      notes={notes}
      {...(props.level === undefined ? {} : { level: props.level })}
    >
      {props.edges.map((edge, index) => {
        const from = byId.get(edge.from);
        const to = byId.get(edge.to);
        if (from === undefined || to === undefined) return null;
        const ordinal = ordinals.get(to.row) ?? 0;
        ordinals.set(to.row, ordinal + 1);
        return (
          <EdgeView key={`${edge.from}>${edge.to}#${index}`} from={from} to={to} label={edge.label ?? ""} ordinal={ordinal} lane={index % LANES} />
        );
      })}
      {laid.map((l) => {
        const kind = fitLabel(kindWord(t, l.node.kind), NODE_W - 12, FONT_SMALL);
        const label = fitLabel(l.node.label, NODE_W - 12, FONT);
        const ref = l.node.ref === null || l.node.ref === undefined || l.node.ref === "" ? null : l.node.ref;
        const refFit = fitLabel(ref ?? "", NODE_W - 12, FONT_SMALL);
        const isLinked = internalPath(l.node.to) !== null;
        const status = l.node.status;
        const statusText = status === undefined ? "" : status === null ? noStatus : identifierWords(t, status);
        const statusFit = status === undefined ? null : fitLabel(statusText, NODE_W - 12, FONT_SMALL);
        return (
          <g key={l.node.id} data-node={l.node.id} data-recorded={l.recorded ? "yes" : "no"} {...(isLinked ? { "data-linked": "true" } : {})}>
            <Tip>{`${l.node.label} (${kindWord(t, l.node.kind)})${l.recorded ? (ref === null ? "" : `: ${ref}`) : `: ${notRecorded}`}`}</Tip>
            <rect className={l.recorded ? "chart-node" : "chart-node chart-node-missing"} x={l.x} y={l.y} width={NODE_W} height={NODE_H} rx={4} />
            <Txt className="chart-kind" x={l.x + 6} y={l.y + 13}>
              {kind.text}
            </Txt>
            <Txt className="chart-label chart-node-label" x={l.x + 6} y={l.y + (status === undefined ? 30 : 26)}>
              {label.text}
            </Txt>
            <Txt className={l.recorded && ref !== null ? "chart-value-small" : "chart-gap-text"} x={l.x + 6} y={l.y + (status === undefined ? 46 : 38)} data-node-ref={l.node.id}>
              {!l.recorded ? notRecorded : ref === null ? t("charts.lineage.no_reference") : refFit.text}
            </Txt>
            {status === undefined ? null : (
              <Txt className={status === null ? "chart-gap-text" : "chart-value-small"} x={l.x + 6} y={l.y + 50} data-node-status={l.node.id}>
                {statusFit?.truncated === true ? <Tip>{statusText}</Tip> : null}
                {statusFit?.text}
              </Txt>
            )}
          </g>
        );
      })}
    </ChartFrame>
  );
}
