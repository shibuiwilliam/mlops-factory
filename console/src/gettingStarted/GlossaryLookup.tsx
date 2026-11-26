import { useId, useMemo, useState } from "react";
import { InfoChip } from "../components/InfoChip";
import { GLOSSARY } from "../glossary";
import { Num } from "../format";
import { GLOSSARY_LIMIT } from "./content";

/** The entries whose name, id or meaning holds `query` (case does not matter), in the glossary's own order. Empty query: none. */
export function lookup(query: string): { readonly id: string; readonly term: string; readonly meaning: string; readonly reading: string; readonly caution: string }[] {
  const needle = query.trim().toLowerCase();
  if (needle === "") return [];
  return Object.entries(GLOSSARY)
    .filter(([id, entry]) => `${id}\n${entry.term}\n${entry.meaning}`.toLowerCase().includes(needle))
    .map(([id, entry]) => ({ id, term: entry.term, meaning: entry.meaning, reading: entry.reading, caution: entry.caution }));
}

/**
 * The entrance to the glossary: the explanations the chips show, searchable from here. The text typed stays in this
 * component (it is not sent, not kept and not put in the address). A result shows the name, the id and the meaning; the
 * way to read it and the caution open under it. Every text is the glossary's, written by us and escaped like any
 * other; nothing here is a value of the API.
 */
export function GlossaryLookup() {
  const inputId = useId();
  const [query, setQuery] = useState("");
  const found = useMemo(() => lookup(query), [query]);
  const shown = found.slice(0, GLOSSARY_LIMIT);
  const total = Object.keys(GLOSSARY).length;
  // the screen reader hears the result when the person asks for it (Enter, or leaving the field), not on every key
  const [announced, setAnnounced] = useState("");
  const summary = () =>
    query.trim() === ""
      ? `用語集は${String(total)}項目です。`
      : found.length === 0
        ? "一致する項目はありません。"
        : `${String(found.length)}件に一致しました。${found.length > shown.length ? `先頭の${String(shown.length)}件を出しています。` : ""}`;
  return (
    <div role="search" aria-label="Glossary" data-testid="glossary-lookup">
      <label htmlFor={inputId}>Search the glossary</label>
      <InfoChip term="control.glossary_search" />{" "}
      <input
        id={inputId}
        type="search"
        value={query}
        maxLength={80}
        autoComplete="off"
        onChange={(event) => {
          setQuery(event.target.value);
        }}
        onKeyDown={(event) => {
          if (event.key === "Enter") setAnnounced(summary());
        }}
        onBlur={() => {
          setAnnounced(summary());
        }}
      />
      <p role="status" className="sr-only" data-testid="glossary-announce">
        {announced}
      </p>
      <p className="hint" data-testid="glossary-count">
        {query.trim() === "" ? (
          <>
            用語集には<Num value={total} />項目あります。名前・id・意味の一部を入れてください。
          </>
        ) : found.length === 0 ? (
          <>「{query.trim()}」に一致する項目はありません。</>
        ) : (
          <>
            <Num value={found.length} />件に一致しました。
            {found.length > shown.length ? (
              <>
                先頭の<Num value={shown.length} />件を出しています。言葉を足して絞ってください。
              </>
            ) : null}
          </>
        )}
      </p>
      <ul className="plain glossary-results" data-testid="glossary-results">
        {shown.map((entry) => (
          <li key={entry.id} data-glossary-id={entry.id}>
            <strong>{entry.term}</strong> <code>{entry.id}</code>
            <p>{entry.meaning}</p>
            <details>
              <summary>見方と注意</summary>
              <p>見方：{entry.reading}</p>
              <p>注意：{entry.caution}</p>
            </details>
          </li>
        ))}
      </ul>
    </div>
  );
}
