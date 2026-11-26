import { createContext, useContext, useEffect, useId, useRef, useState, useSyncExternalStore, type ReactNode, type RefObject } from "react";
import { entryOf, termId, type GlossaryEntry, type TermId, type TermKind } from "../glossary";

/**
 * Which chip is open, and what was said when it opened. At most one chip is open: opening another closes this one.
 * The state lives outside the components so that every chip of a screen sees the same answer; it holds only an id and
 * a glossary text (never a value of the API).
 */
let openChip: string | null = null;
let announced = "";
const listeners = new Set<() => void>();

function notify(): void {
  listeners.forEach((listener) => {
    listener();
  });
}

function setOpenChip(next: string | null, said = ""): void {
  if (openChip === next && announced === said) return;
  openChip = next;
  announced = next === null ? "" : said;
  notify();
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

const OPERATION_ROWS = [
  ["happens", "何が起きるか"],
  ["who", "誰が実行できるか"],
  ["undo", "元に戻せるか"],
  ["audit", "監査に残るもの"],
] as const;

/** The words of an explanation, as the announcer says them. */
export function spoken(entry: GlossaryEntry): string {
  const parts = [`${entry.term}。意味：${entry.meaning}`, `見方：${entry.reading}`, `注意：${entry.caution}`];
  if (entry.operation !== undefined) parts.push(...OPERATION_ROWS.map(([key, label]) => `${label}：${entry.operation?.[key] ?? ""}`));
  return parts.join(" ");
}

/**
 * The one live region of the explanations (`role="status"`, polite). It exists whether or not a chip is open and is
 * filled when one opens, so a screen reader announces the explanation even when it does not read the note the chip
 * points at. It is mounted once, by the layout.
 */
export function ChipAnnouncer() {
  const text = useSyncExternalStore(
    subscribe,
    () => announced,
    () => "",
  );
  return (
    <div role="status" aria-label="Explanation" className="sr-only" data-info-announcer="true">
      {text}
    </div>
  );
}

/** Where the explanation of one entry comes from, as text. */
function SourceLine({ entry }: { entry: GlossaryEntry }) {
  return (
    <>
      <span className="info-line info-source">
        <span className="info-key">出典</span> <code>{entry.source.doc}</code> 「{entry.source.heading}」
      </span>
      {entry.source.adr === undefined ? null : (
        <span className="info-line info-source" data-info-adr="true">
          <span className="info-key">現行</span> <code>{entry.source.adr.doc}</code> 「{entry.source.adr.heading}」
        </span>
      )}
    </>
  );
}

/** The three fields of an entry (and, for an operation, its four facts). */
function Fields({ entry }: { entry: GlossaryEntry }) {
  return (
    <>
      <span className="info-line">
        <span className="info-key">意味</span> {entry.meaning}
      </span>
      <span className="info-line">
        <span className="info-key">見方</span> {entry.reading}
      </span>
      <span className="info-line">
        <span className="info-key">注意</span> {entry.caution}
      </span>
      {entry.operation === undefined
        ? null
        : OPERATION_ROWS.map(([key, label]) => (
            <span className="info-line" key={key} data-operation-fact={key}>
              <span className="info-key">{label}</span> {entry.operation?.[key]}
            </span>
          ))}
    </>
  );
}

const FOOTER = "この説明は画面の読み方の記述です。合否・配備可否・原因の根拠にはなりません。";

/** Opens to the left instead when the note would leave the window (the class is set once, when it is mounted). */
function place(node: HTMLElement | null): void {
  if (node !== null && node.getBoundingClientRect().right > window.innerWidth) node.classList.add("info-popover-end");
}

/**
 * The shell of every chip: a real `<button>`, so Enter and Space open it and no key handler is needed for that;
 * Escape closes it and puts the focus back on the button; a press outside it, or the focus moving away, closes it.
 * It does not depend on hover. While it is open the button has `aria-expanded`, and `aria-describedby` and
 * `aria-controls` name the note that follows it, so a screen reader reads the explanation with the button.
 */
function Chip({
  dataId,
  name,
  missing,
  said,
  onOpen,
  note,
}: {
  dataId: string;
  name: string;
  missing: boolean;
  /** What the announcer says when this chip opens. */
  said: () => string;
  onOpen?: () => void;
  note: (popoverId: string) => ReactNode;
}) {
  const uid = useId();
  const popoverId = `${uid}-note`;
  const open = useSyncExternalStore(
    subscribe,
    () => openChip === uid,
    () => false,
  );
  const button = useRef<HTMLButtonElement>(null);
  const wrapper = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      setOpenChip(null);
      button.current?.focus();
    };
    const onOutside = (event: Event) => {
      if (event.target instanceof Node && wrapper.current?.contains(event.target) === true) return;
      setOpenChip(null);
    };
    document.addEventListener("keydown", onKey);
    document.addEventListener("pointerdown", onOutside);
    document.addEventListener("focusin", onOutside);
    return () => {
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("pointerdown", onOutside);
      document.removeEventListener("focusin", onOutside);
    };
  }, [open]);
  // a chip that goes away while it is open leaves nothing open
  useEffect(
    () => () => {
      if (openChip === uid) setOpenChip(null);
    },
    [uid],
  );

  return (
    <span className="info-chip" ref={wrapper} data-info-chip-wrap={dataId}>
      <button
        type="button"
        ref={button}
        className="info-chip-button"
        data-info-chip={dataId}
        data-info-missing={missing ? "true" : "false"}
        aria-label={`Explain: ${name}`}
        aria-expanded={open}
        {...(open ? { "aria-controls": popoverId, "aria-describedby": popoverId } : {})}
        onClick={() => {
          if (open) {
            setOpenChip(null);
            return;
          }
          onOpen?.();
          setOpenChip(uid, said());
        }}
      />
      {open ? note(popoverId) : null}
    </span>
  );
}

function ChipView({ id }: { id: string }) {
  const entry = entryOf(id);
  return (
    <Chip
      dataId={id}
      name={entry === undefined ? id : entry.term}
      missing={entry === undefined}
      said={() => (entry === undefined ? `${id}。この用語の説明は、用語集にまだありません。` : spoken(entry))}
      note={(popoverId) =>
        entry === undefined ? (
          <span className="info-popover" role="note" id={popoverId} data-info-popover="true">
            <span className="info-term">{id}</span>
            <span className="info-line" data-info-none="true">
              この用語の説明は、用語集にまだありません。
            </span>
          </span>
        ) : (
          <span className="info-popover" role="note" id={popoverId} data-info-popover="true" ref={place}>
            <span className="info-term">{entry.term}</span>
            <Fields entry={entry} />
            <SourceLine entry={entry} />
            <span className="info-line info-footer">{FOOTER}</span>
          </span>
        )
      }
    />
  );
}

/**
 * A table's legend. Inside a `LegendScope` the words, states, metric names and dimension names of the cells carry no
 * chip of their own (a page of 100 rows would be hundreds of tab stops): each carries `data-legend="<term id>"`, and
 * the scope has this ONE chip. When it opens it reads the table it belongs to and lists exactly the terms that occur
 * in it, each with the glossary's explanation. A term with no entry is listed as having none.
 */
function LegendChip({ scope }: { scope: RefObject<HTMLElement | null> }) {
  const [ids, setIds] = useState<string[]>([]);
  const read = (): string[] => {
    const all = Array.from(scope.current?.querySelectorAll("[data-legend]") ?? [], (el) => el.getAttribute("data-legend") ?? "");
    return [...new Set(all.filter((id) => id !== ""))];
  };
  return (
    <Chip
      dataId="legend"
      name="the terms in this table"
      missing={false}
      onOpen={() => {
        setIds(read());
      }}
      said={() => {
        const now = read();
        return `この表の用語、${String(now.length)}件：${now.map((id) => entryOf(id)?.term ?? id).join("、")}`;
      }}
      note={(popoverId) => (
        <span className="info-popover info-legend" role="note" id={popoverId} data-info-popover="true" data-info-legend-list="true" tabIndex={0} ref={place}>
          <span className="info-term">この表に出る用語（{ids.length}）</span>
          {ids.length === 0 ? <span className="info-line">この表に、説明を持つ用語はありません。</span> : null}
          {ids.map((id) => {
            const entry = entryOf(id);
            return (
              <span className="info-item" key={id} data-legend-item={id} data-info-missing={entry === undefined ? "true" : "false"}>
                <span className="info-term">{entry === undefined ? id : entry.term}</span>
                {entry === undefined ? (
                  <span className="info-line">この用語の説明は、用語集にまだありません。</span>
                ) : (
                  <>
                    <Fields entry={entry} />
                    <SourceLine entry={entry} />
                  </>
                )}
              </span>
            );
          })}
          <span className="info-line info-footer">{FOOTER}</span>
        </span>
      )}
    />
  );
}

const LegendContext = createContext(false);

/** True inside a `LegendScope`: the terms of the cells are listed by the scope's legend instead of carrying a chip each. */
export function useInLegend(): boolean {
  return useContext(LegendContext);
}

/** The attribute that lists an element's term in the legend of its scope (nothing outside a scope). */
export function legendMark(inLegend: boolean, id: string): { "data-legend"?: string } {
  return inLegend ? { "data-legend": id } : {};
}

/** A table (or a list of rows) with ONE legend chip for all the terms in its cells. */
export function LegendScope({ children }: { children: ReactNode }) {
  const scope = useRef<HTMLDivElement>(null);
  return (
    <LegendContext value={true}>
      <div className="legend-scope" ref={scope} data-legend-scope="true">
        <div className="legend-row">
          <span className="hint">Terms in this table</span>
          <LegendChip scope={scope} />
        </div>
        {children}
      </div>
    </LegendContext>
  );
}

/** A chip for a term the screen names itself (`term` is checked against the glossary's ids when the code is compiled). */
export function InfoChip({ term }: { term: TermId }) {
  return <ChipView id={term} />;
}

/**
 * A chip for a name the API gives (a metric, a dimension, a section, a state word ...). Inside a `LegendScope` it is
 * nothing: the element it would follow carries `data-legend` and the scope's legend explains it. A name with no
 * entry is NOT hidden: it gets a chip that says the glossary has no entry for it.
 */
export function NameChip({ kind, name }: { kind: TermKind; name: string }) {
  const inLegend = useInLegend();
  if (inLegend) return null;
  return <ChipView id={termId(kind, name)} />;
}
