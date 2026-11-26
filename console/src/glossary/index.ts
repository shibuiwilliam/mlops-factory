import concepts from "./entries/concepts.json";
import dimensions from "./entries/dimensions.json";
import fields from "./entries/fields.json";
import metrics from "./entries/metrics.json";
import operations from "./entries/operations.json";
import screens from "./entries/screens.json";
import vocabulary from "./entries/vocabulary.json";
import words from "./entries/words.json";
import type { GlossaryEntry } from "./types";

export type { GlossaryAdr, GlossaryEntry, GlossarySource, OperationFacts } from "./types";

/** Every entry, by term id. The entries are data (`entries/*.json`), one place for all the explanations. */
const ALL = { ...screens, ...concepts, ...fields, ...operations, ...dimensions, ...metrics, ...vocabulary, ...words };

/** The ids a screen may name statically (a wrong id is a type error). */
export type TermId = Extract<keyof typeof ALL, string>;

export const GLOSSARY: Readonly<Record<string, GlossaryEntry>> = ALL;

/** The groups of ids whose second part is a name the backend or the API gives (`metric.average_precision`). */
export type TermKind = "dimension" | "metric" | "section" | "family" | "reason" | "state" | "word";

export function termId(kind: TermKind, name: string): string {
  return `${kind}.${name}`;
}

export function entryOf(id: string): GlossaryEntry | undefined {
  return GLOSSARY[id];
}

export function hasTerm(id: string): boolean {
  return GLOSSARY[id] !== undefined;
}
