import type { TermId } from "../glossary";
import { Tip, Txt } from "./ui";
import { ChartFrame, DataTable } from "./ChartFrame";
import { CHART_WIDTH, FONT, FONT_SMALL, fitLabel } from "./geometry";
import { Num, Time, formatDateTime, formatNumber } from "../format";

export interface TimelineEvent {
  readonly id: string;
  /** the state entered (the ledger's own word: `Exploring`, `green_ready` ...) */
  readonly status: string;
  /** when it was entered (epoch seconds or ISO text); missing: "time not recorded", never a made-up time */
  readonly at?: string | number | null | undefined;
  readonly note?: string | null | undefined;
  /** the state the thing is in now (a double ring and the word "current") */
  readonly current?: boolean | undefined;
}

export interface StateTimelineProps {
  title: string;
  term: TermId;
  level?: 2 | 3 | 4;
  /** in the order they were recorded; drawn top to bottom, in that order (it is not sorted) */
  events: readonly TimelineEvent[];
  emptyText?: string;
}

const ROW_H = 52;
const SPINE_X = 20;
const TEXT_X = 42;
const TEXT_W = CHART_WIDTH - TEXT_X - 4;
const NO_TIME = "time not recorded";

function hasTime(event: TimelineEvent): event is TimelineEvent & { readonly at: string | number } {
  if (event.at === null || event.at === undefined) return false;
  return typeof event.at === "string" ? event.at.trim() !== "" : true;
}

/**
 * The transitions of a state, in the order recorded, top to bottom: a numbered marker on a line, the state in
 * words and the time it was entered (the console's time format). A transition with no time says "time not
 * recorded" and has a dashed marker. The current state has a double ring and the word "current". Nothing is
 * sorted or filled in: the order and the times are the ledger's.
 */
export function StateTimeline(props: StateTimelineProps) {
  const n = props.events.length;
  const height = n === 0 ? 0 : n * ROW_H;
  const untimed = props.events.filter((e) => !hasTime(e));

  const desc = `State timeline with ${n} ${n === 1 ? "transition" : "transitions"} in recorded order: ${props.events
    .map((e) => `${e.status} (${hasTime(e) ? formatDateTime(e.at) : NO_TIME})${e.current === true ? ", current" : ""}`)
    .join("; ")}.`;

  const table = (
    <DataTable
      caption={`${props.title}: the transitions`}
      columns={["Step", "State", "Time", "Note"]}
      rows={props.events.map((e, index) => ({
        key: e.id,
        cells: [
          <Num key="n" value={index + 1} />,
          <td key="s" data-current={e.current === true ? "yes" : "no"}>
            {e.status}
            {e.current === true ? " (current)" : ""}
          </td>,
          hasTime(e) ? (
            <td key="t" data-table-time={e.id}>
              <Time value={e.at} />
            </td>
          ) : (
            <td key="t" className="none" data-table-time={e.id}>
              {NO_TIME}
            </td>
          ),
          <td key="o" className={e.note === null || e.note === undefined || e.note === "" ? "none" : undefined}>
            {e.note === null || e.note === undefined || e.note === "" ? "no note" : e.note}
          </td>,
        ],
      }))}
    />
  );

  const notes = (
    <>
      <p className="hint chart-key" data-chart-key="true">
        Solid ring: a time was recorded. Dashed ring: {NO_TIME}. Double ring: the current state.
      </p>
      {untimed.length > 0 ? (
        <ul className="plain chart-gaps" data-chart-gaps="true">
          {untimed.map((e) => (
            <li key={e.id}>
              {e.status}: {NO_TIME} (shown as words, not as a time)
            </li>
          ))}
        </ul>
      ) : null}
    </>
  );

  return (
    <ChartFrame
      kind="state-timeline"
      title={props.title}
      term={props.term}
      desc={desc}
      empty={n === 0}
      emptyText={props.emptyText}
      height={height}
      table={table}
      notes={notes}
      {...(props.level === undefined ? {} : { level: props.level })}
    >
      {props.events.length > 1 ? <line className="chart-spine" x1={SPINE_X} y1={ROW_H / 2} x2={SPINE_X} y2={(n - 1) * ROW_H + ROW_H / 2} /> : null}
      {props.events.map((e, index) => {
        const cy = index * ROW_H + ROW_H / 2;
        const status = fitLabel(e.status, TEXT_W - (e.current === true ? 70 : 0), FONT);
        const note = e.note === null || e.note === undefined || e.note === "" ? null : fitLabel(e.note, TEXT_W, FONT_SMALL);
        const timed = hasTime(e);
        return (
          <g key={e.id} data-event={e.id} data-timed={timed ? "yes" : "no"} data-current={e.current === true ? "yes" : "no"}>
            <circle className={timed ? "chart-event" : "chart-event chart-event-untimed"} cx={SPINE_X} cy={cy} r={11} />
            {e.current === true ? <circle className="chart-event-current" cx={SPINE_X} cy={cy} r={15} /> : null}
            <Txt className="chart-event-number" x={SPINE_X} y={cy + 4} textAnchor="middle">
              {formatNumber(index + 1)}
            </Txt>
            <Txt className="chart-label" x={TEXT_X} y={cy - 8} data-label-id={e.id}>
              {status.truncated ? <Tip>{e.status}</Tip> : null}
              {status.text}
              {e.current === true ? " (current)" : ""}
            </Txt>
            <Txt className={timed ? "chart-value-small" : "chart-gap-text"} x={TEXT_X} y={cy + 6} data-chart-time={e.id}>
              {timed ? formatDateTime(e.at) : NO_TIME}
            </Txt>
            {note === null ? null : (
              <Txt className="chart-value-small chart-note" x={TEXT_X} y={cy + 19}>
                {note.truncated ? <Tip>{e.note}</Tip> : null}
                {note.text}
              </Txt>
            )}
          </g>
        );
      })}
    </ChartFrame>
  );
}
