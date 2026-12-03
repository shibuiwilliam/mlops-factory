/**
 * Mixed-language detection for RENDERED screens (ADR-0074 decision 2, check (c)). The scanner (`scan.ts`) reads the
 * source; this reads what a screen actually shows, so it also catches text that reached the DOM through a variable or a
 * helper the scanner cannot follow.
 *
 * What is looked at: every text node, and the `aria-label`, `title` and `alt` attributes, EXCEPT inside an element that
 * shows a value or an identifier and not a sentence of the console: `code`, `pre`, table cells (`td`, `th`: ledger
 * values, column keys), and anything marked `data-raw` (the exact value of a number) or `data-i18n-skip` (an
 * identifier a view puts in running text, e.g. a state name). Add `data-i18n-skip` ONLY to an element that shows a
 * value or an identifier from the backend (a state name, a reason code, a digest), never to console text.
 *
 * An "English sentence" is three or more ASCII words in a row (`Loading the overview`); a single English term
 * (`candidate`, `Overview`) is not one, so a Japanese sentence may name a resource in English. In `ja` a screen must
 * hold no English sentence; in `en` it must hold no Japanese character.
 */
const SKIP = "code, pre, td, th, [data-raw], [data-i18n-skip]";
const ENGLISH_SENTENCE = /[A-Za-z][A-Za-z'’-]*(?:\s+[A-Za-z][A-Za-z'’-]*){2,}/;
const JAPANESE = /[぀-ヿ㐀-鿿ｦ-ﾟ]/;
const ATTRIBUTES = ["aria-label", "title", "alt"] as const;
/**
 * A chip's `aria-label` is the console's word (the Japanese word or `Explain: `, message `chip.explain`) followed by the glossary
 * TERM, which is an English name by design (ADR-0073/0074: the names of the screens, the CLI and the API). Only the word
 * is console text; the term after it is an identifier, so it is not read as a sentence. Only a label of a chip button is cut.
 */
const CHIP_LABEL = /^(説明：|Explain: )(.+)$/s;

/** Every piece of text the screen shows as console text (see the file header for what is left out). */
export function consoleTexts(root: Element): string[] {
  const out: string[] = [];
  const walk = (node: Node): void => {
    if (node.nodeType === Node.TEXT_NODE) {
      const text = (node.textContent ?? "").replace(/\s+/g, " ").trim();
      if (text !== "") out.push(text);
      return;
    }
    if (node.nodeType !== Node.ELEMENT_NODE) return;
    const el = node as Element;
    if (el.matches(SKIP) || el.tagName === "SCRIPT" || el.tagName === "STYLE") return;
    for (const name of ATTRIBUTES) {
      const value = el.getAttribute(name);
      if (value === null || value.trim() === "") continue;
      const chip = name === "aria-label" && el.matches("button.info-chip-button") ? CHIP_LABEL.exec(value.trim()) : null;
      out.push(chip === null ? value.trim() : (chip[1] ?? "").trim());
    }
    for (const child of Array.from(el.childNodes)) walk(child);
  };
  walk(root);
  return out;
}

/** The English sentences a screen shows as console text. Empty is what `ja` requires. */
export function englishSentences(root: Element): string[] {
  return consoleTexts(root).filter((t) => ENGLISH_SENTENCE.test(t));
}

/** The pieces of console text that contain Japanese. Empty is what `en` requires. */
export function japaneseTexts(root: Element): string[] {
  return consoleTexts(root).filter((t) => JAPANESE.test(t));
}
