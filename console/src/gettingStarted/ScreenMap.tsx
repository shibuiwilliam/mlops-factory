import { ChartFrame, DataTable } from "../charts/ChartFrame";
import { CHART_WIDTH, FONT, FONT_SMALL, fitLabel } from "../charts/geometry";
import { MaybeLink, Tip, Txt } from "../charts/ui";
import { NAV } from "../nav";
import { useScoped } from "../scope/useScope";
import { SCREEN_NOTES } from "./content";

/**
 * The screens of the console as a map (Y19): a box per entry of the navigation, with its group word, its name and
 * what it shows, in the order of the navigation. It is drawn in the chart frame, so it has what every chart has:
 * a `<title>` and `<desc>`, the toggle "Show as table", and a link list (a picture is not interactive; the links
 * are the list under it and the names in the table). It draws no arrow, because a screen does not lead to another
 * in a fixed order: a walkthrough is the list above it. The destinations keep the Project and Model of the address.
 */
const BOX_W = 196;
const BOX_H = 58;
const GAP_X = 16;
const GAP_Y = 10;
const PER_ROW = 2;
const MARGIN = (CHART_WIDTH - (PER_ROW * BOX_W + (PER_ROW - 1) * GAP_X)) / 2;

const GROUP_WORD = {
  guide: "guide",
  status: "status",
  read: "read",
  operate: "operate",
  develop: "develop",
} as const;

interface Box {
  readonly path: string;
  readonly label: string;
  readonly group: string;
  readonly purpose: string;
  readonly to: string;
  readonly x: number;
  readonly y: number;
}

export function ScreenMap() {
  const scoped = useScoped();
  const boxes: Box[] = NAV.map((item, index) => {
    const note = SCREEN_NOTES[item.path];
    const target = scoped(item.path);
    return {
      path: item.path,
      label: item.label,
      group: note === undefined ? "?" : GROUP_WORD[note.group],
      purpose: note === undefined ? "" : note.purpose,
      to: `${target.pathname}${target.search}`,
      x: MARGIN + (index % PER_ROW) * (BOX_W + GAP_X),
      y: Math.floor(index / PER_ROW) * (BOX_H + GAP_Y),
    };
  });
  const rows = Math.ceil(boxes.length / PER_ROW);
  const height = rows === 0 ? 0 : rows * BOX_H + (rows - 1) * GAP_Y + 4;
  const desc = `Map of ${boxes.length} screens, two per row, in the order of the navigation: ${boxes
    .map((b) => `${b.label} (${b.group}: ${b.purpose})`)
    .join("; ")}.`;
  const table = (
    <DataTable
      caption="Screen map: the screens"
      columns={["Screen", "Group", "What it shows"]}
      rows={boxes.map((b) => ({
        key: b.path,
        cells: [
          <MaybeLink key="n" to={b.to} label={b.label}>
            {b.label}
          </MaybeLink>,
          <td key="g">{b.group}</td>,
          <td key="p">{b.purpose}</td>,
        ],
      }))}
    />
  );
  const notes = (
    <>
      <p className="hint chart-key" data-chart-key="true">
        箱は画面です。矢印は無く、並びはナビと同じです。分類の語：guide（案内）、status（全体の状態）、read（閲覧）、operate（操作）、develop（実行の進み方）。
      </p>
      <ul className="plain chart-links" data-chart-links="true" aria-label="Open a screen">
        {boxes.map((b) => (
          <li key={b.path}>
            <MaybeLink to={b.to} label={`${b.label} (${b.group})`}>
              {b.label}
            </MaybeLink>
            {` ${b.purpose}`}
          </li>
        ))}
      </ul>
    </>
  );
  return (
    <ChartFrame
      kind="screen-map"
      title="Screen map"
      term="concept.start_screen_map"
      desc={desc}
      height={height}
      table={table}
      notes={notes}
    >
      {boxes.map((b) => {
        const purpose = fitLabel(b.purpose, BOX_W - 12, FONT_SMALL);
        return (
          <g key={b.path} data-screen={b.path} data-group={b.group}>
            <Tip>{`${b.label} (${b.group}): ${b.purpose}`}</Tip>
            <rect className="chart-node" x={b.x} y={b.y} width={BOX_W} height={BOX_H} rx={4} />
            <Txt className="chart-kind" x={b.x + 6} y={b.y + 14}>
              {b.group}
            </Txt>
            <Txt className="chart-label chart-node-label" x={b.x + 6} y={b.y + 32}>
              {fitLabel(b.label, BOX_W - 12, FONT, true).text}
            </Txt>
            <Txt className="chart-value-small" x={b.x + 6} y={b.y + 50}>
              {purpose.truncated ? <Tip>{b.purpose}</Tip> : null}
              {purpose.text}
            </Txt>
          </g>
        );
      })}
    </ChartFrame>
  );
}
