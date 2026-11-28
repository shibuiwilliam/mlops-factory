import { useId, useMemo, useState } from "react";
import { InfoChip } from "../components/InfoChip";
import { glossaryOf } from "../glossary";
import { Num } from "../format";
import { useLocale, useT, type Locale } from "../i18n";
import { GLOSSARY_LIMIT } from "./content";
import { useRich } from "./rich";

/**
 * The entries whose name, id or meaning holds `query` (case does not matter), in the glossary's own order, searched in
 * the glossary of `locale` (the language of the screen, never the other one). Empty query: none.
 */
export function lookup(query: string, locale: Locale): { readonly id: string; readonly term: string; readonly meaning: string; readonly reading: string; readonly caution: string }[] {
  const needle = query.trim().toLowerCase();
  if (needle === "") return [];
  return Object.entries(glossaryOf(locale))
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
  const t = useT();
  const rich = useRich();
  const { locale } = useLocale();
  const [query, setQuery] = useState("");
  const found = useMemo(() => lookup(query, locale), [query, locale]);
  const shown = found.slice(0, GLOSSARY_LIMIT);
  const total = Object.keys(glossaryOf(locale)).length;
  // the screen reader hears the result when the person asks for it (Enter, or leaving the field), not on every key
  const [announced, setAnnounced] = useState("");
  const matched = (count: number, said: boolean): string =>
    t(
      count === 1
        ? said
          ? "gettingStarted.glossary.said_matched_one"
          : "gettingStarted.glossary.matched_one"
        : said
          ? "gettingStarted.glossary.said_matched_other"
          : "gettingStarted.glossary.matched_other",
      { count },
    );
  const summary = () =>
    query.trim() === ""
      ? t("gettingStarted.glossary.said_total", { total })
      : found.length === 0
        ? t("gettingStarted.glossary.said_none")
        : `${matched(found.length, true)}${found.length > shown.length ? `${t("gettingStarted.glossary.gap")}${t("gettingStarted.glossary.said_limited", { count: shown.length })}` : ""}`;
  return (
    <div role="search" aria-label={t("gettingStarted.glossary.region")} data-testid="glossary-lookup">
      <label htmlFor={inputId}>{t("gettingStarted.glossary.label")}</label>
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
          rich("gettingStarted.glossary.count_empty", { total: <Num value={total} /> })
        ) : found.length === 0 ? (
          t("gettingStarted.glossary.count_none", { query: query.trim() })
        ) : (
          <>
            {rich(found.length === 1 ? "gettingStarted.glossary.matched_one" : "gettingStarted.glossary.matched_other", { count: <Num value={found.length} /> })}
            {found.length > shown.length ? (
              <>
                {t("gettingStarted.glossary.gap")}
                {rich("gettingStarted.glossary.limited", { count: <Num value={shown.length} /> })}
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
              <summary>{t("gettingStarted.glossary.more")}</summary>
              <p>{t("gettingStarted.glossary.reading", { text: entry.reading })}</p>
              <p>{t("gettingStarted.glossary.caution", { text: entry.caution })}</p>
            </details>
          </li>
        ))}
      </ul>
    </div>
  );
}
