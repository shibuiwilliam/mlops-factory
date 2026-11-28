import type { Locale } from "../i18n";
import concepts from "./entries/concepts.json";
import dimensions from "./entries/dimensions.json";
import fields from "./entries/fields.json";
import metrics from "./entries/metrics.json";
import operations from "./entries/operations.json";
import screens from "./entries/screens.json";
import vocabulary from "./entries/vocabulary.json";
import words from "./entries/words.json";
import enConcepts from "./entries/en/concepts.json";
import enDimensions from "./entries/en/dimensions.json";
import enFields from "./entries/en/fields.json";
import enMetrics from "./entries/en/metrics.json";
import enOperations from "./entries/en/operations.json";
import enScreens from "./entries/en/screens.json";
import enVocabulary from "./entries/en/vocabulary.json";
import enWords from "./entries/en/words.json";
import type { EntryText, GlossaryEntry } from "./types";

export type { EntryText, GlossaryAdr, GlossaryEntry, GlossarySource, OperationFacts } from "./types";

/**
 * Every entry in Japanese, by term id (`entries/*.json`): the file that holds the SOURCE of each entry (the design
 * document and heading it rests on), which the English entry shares.
 */
const ALL = { ...screens, ...concepts, ...fields, ...operations, ...dimensions, ...metrics, ...vocabulary, ...words };
/** Every entry in English (`entries/en/*.json`): the same ids, the same four fields, no source of its own. */
const ALL_EN: Readonly<Record<string, EntryText>> = {
  ...enScreens,
  ...enConcepts,
  ...enFields,
  ...enOperations,
  ...enDimensions,
  ...enMetrics,
  ...enVocabulary,
  ...enWords,
};

/** The ids a screen may name statically (a wrong id is a type error). */
export type TermId = Extract<keyof typeof ALL, string>;

const JAPANESE: Readonly<Record<string, GlossaryEntry>> = ALL;
/**
 * The English entries with the source of the Japanese entry of the same id. An id the English files lack is NOT filled
 * in from Japanese (a missing entry is a failing test, and the chip says there is none): it is absent here.
 */
const ENGLISH: Readonly<Record<string, GlossaryEntry>> = Object.fromEntries(
  Object.entries(ALL_EN).flatMap(([id, text]) => {
    const home = JAPANESE[id];
    return home === undefined ? [] : [[id, { ...text, source: home.source }] as const];
  }),
);

/**
 * The glossary in the language of the screen. There is NO fallback to the other language: a term that has no entry in
 * `locale` has none (`entryOf` returns undefined and the chip says so).
 */
export function glossaryOf(locale: Locale): Readonly<Record<string, GlossaryEntry>> {
  return locale === "ja" ? JAPANESE : ENGLISH;
}

/**
 * The glossary in English, the default language: the ids and the shape the checks and the screens compare with. A
 * screen reads the glossary of ITS language with `glossaryOf` / `entryOf`.
 */
export const GLOSSARY: Readonly<Record<string, GlossaryEntry>> = ENGLISH;
/** The glossary in Japanese. */
export const GLOSSARY_JA: Readonly<Record<string, GlossaryEntry>> = JAPANESE;

/** The groups of ids whose second part is a name the backend or the API gives (`metric.average_precision`). */
export type TermKind = "dimension" | "metric" | "section" | "family" | "reason" | "state" | "word";

export function termId(kind: TermKind, name: string): string {
  return `${kind}.${name}`;
}

/** The entry of `id` in `locale`, or undefined: the other language is never used instead. */
export function entryOf(id: string, locale: Locale): GlossaryEntry | undefined {
  return glossaryOf(locale)[id];
}

/** True when the term has an entry (in the Japanese files, the home of every id). */
export function hasTerm(id: string): boolean {
  return JAPANESE[id] !== undefined;
}
