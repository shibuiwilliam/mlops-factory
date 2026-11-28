/**
 * A message with elements in it (Y30): a number that is a `<Num>`, a value in a `<tspan>` that a test reads by its
 * `data-chart-value`. The message is translated with a marker in place of each element and then cut at the markers, so
 * the word order is the language's own and the elements stay where the message puts them.
 */
import { Fragment, type ReactNode } from "react";
import type { MessageKey, Translate } from "../i18n";

/** A value of a message: plain text, or an element together with the plain text it stands for (for a length estimate or a title). */
export type Part = string | number | { readonly text: string; readonly node: ReactNode };

const OPEN = "";
const CLOSE = "";
const MARKER = /([A-Za-z_][A-Za-z0-9_]*)/g;

function isElement(part: Part): part is { readonly text: string; readonly node: ReactNode } {
  return typeof part === "object";
}

/** The message `key` with `parts` filled in: `text` (plain) and `node` (with the elements in place). */
export function rich(t: Translate, key: MessageKey, parts: Readonly<Record<string, Part>>): { readonly text: string; readonly node: ReactNode } {
  const call = t as (key: MessageKey, params: Record<string, string | number>) => string;
  const plain: Record<string, string | number> = {};
  const marked: Record<string, string | number> = {};
  for (const [name, part] of Object.entries(parts)) {
    plain[name] = isElement(part) ? part.text : part;
    marked[name] = isElement(part) ? `${OPEN}${name}${CLOSE}` : part;
  }
  const text = call(key, plain);
  const pieces = call(key, marked).split(MARKER);
  const node = pieces.map((piece, index) => {
    if (index % 2 === 0) return piece === "" ? null : <Fragment key={index}>{piece}</Fragment>;
    const part = parts[piece];
    return <Fragment key={index}>{part !== undefined && isElement(part) ? part.node : null}</Fragment>;
  });
  return { text, node };
}

/** An element with the plain text it stands for (a number is given as the text its `<Num>` prints: `formatNumber`). */
export function el(text: string, node: ReactNode): { readonly text: string; readonly node: ReactNode } {
  return { text, node };
}
