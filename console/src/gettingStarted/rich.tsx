import { Fragment, type ReactNode } from "react";
import { translate, useLocale, type MessageKey } from "../i18n";

/** Delimits the name of a slot in a translated text (a control character: it cannot be part of a message). */
const MARK = "\u0001";

/**
 * A message with ELEMENTS in it (a link, a `<code>`, a chip). The message stays one sentence of the catalog and puts
 * `{slot}` where the element goes, so each language orders the words as it needs; the other `{params}` are filled as text
 * (`t` does the same for a message with no element). A slot the message lacks, or a slot it names that is not given,
 * throws, as `translate` does.
 */
export function useRich(): (key: MessageKey, slots: Readonly<Record<string, ReactNode>>, params?: Readonly<Record<string, string | number>>) => ReactNode {
  const { locale } = useLocale();
  return (key, slots, params = {}) => {
    const marks: Record<string, string> = {};
    for (const name of Object.keys(slots)) marks[name] = `${MARK}${name}${MARK}`;
    const text = translate(locale, key, { ...params, ...marks });
    return text.split(MARK).map((part, index) => (index % 2 === 0 ? part : <Fragment key={`${String(index)}-${part}`}>{slots[part]}</Fragment>));
  };
}
