/**
 * What the glossary holds (ADR-0073 decision 1, ADR-0074 decision 2). Every entry says what a term MEANS (意味, `meaning`),
 * how to READ it (見方, `reading`) and what to be CAREFUL about (注意, `caution`), and names the design document and the
 * heading it comes from. There are two glossaries, Japanese (`entries/*.json`) and English (`entries/en/*.json`), with
 * exactly the same ids; the English entries do not repeat the source (it is the Japanese entry's, shared). An entry
 * describes; it never decides: no cause, no pass or fail, no advice to deploy (the same stance as
 * docs/design/13-explainability.md). The names the screens use (resource names, columns, metrics) stay English in both
 * so they match the CLI and the API; the explanations are in the language of the screen.
 */

/**
 * An architecture decision record that is the CURRENT word where the design document is known to be stale (the
 * console's operations: ADR-0073 decision 9 replaced the login of docs/design/17 section 4). It is cited besides the
 * design document, never instead of it; when the document is rewritten the entry is pointed at the new section.
 */
export interface GlossaryAdr {
  /** A path such as `docs/dev/adr/0073-console-usability.md`. */
  readonly doc: string;
  readonly heading: string;
  readonly quote?: string;
}

/** The design document and heading an entry rests on (a test checks that both exist). */
export interface GlossarySource {
  /** A path such as `docs/design/06-evaluation.md`. */
  readonly doc: string;
  /** The text of a heading of that document, without the leading `#`. */
  readonly heading: string;
  /** Optional: words of that document the entry rests on (a test checks that they are in it). */
  readonly quote?: string;
  readonly adr?: GlossaryAdr;
}

/** What an operation chip says besides the three fields: what happens, who can run it, whether it can be undone, what is audited. */
export interface OperationFacts {
  readonly happens: string;
  readonly who: string;
  readonly undo: string;
  readonly audit: string;
}

/** What an entry says in one language (an English file holds exactly this per id). */
export interface EntryText {
  /** The English name shown in the chip's title (the name on the screen or in the API); the same in both languages. */
  readonly term: string;
  readonly meaning: string;
  readonly reading: string;
  readonly caution: string;
  readonly operation?: OperationFacts;
}

export interface GlossaryEntry extends EntryText {
  readonly source: GlossarySource;
}
