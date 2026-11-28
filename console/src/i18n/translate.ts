import { en, type MessageKey } from "./messages/en";
import { ja } from "./messages/ja";
import type { Locale } from "./locale";

export type { MessageKey };

/** The `{name}` placeholders of a message, read from its English text (a template-literal type). */
type ParamNames<S extends string> = S extends `${string}{${infer P}}${infer Rest}` ? P | ParamNames<Rest> : never;
type NamesOf<K extends MessageKey> = ParamNames<(typeof en)[K]>;

/**
 * The arguments `t` takes for a key: none for a message without placeholders, else an object with each one. For a key
 * that is only known as a union (a lookup table of keys) the arguments of every member are allowed, and a message that
 * still lacks a value throws when it is translated.
 */
export type ParamsFor<K extends MessageKey> = K extends MessageKey
  ? [NamesOf<K>] extends [never]
    ? [params?: undefined]
    : [params: { readonly [P in NamesOf<K>]: string | number }]
  : never;

/** Translate a message of the catalog of the current language; `{name}` is filled from `params`. */
export type Translate = <K extends MessageKey>(key: K, ...args: ParamsFor<K>) => string;

const CATALOGS: Readonly<Record<Locale, Readonly<Record<MessageKey, string>>>> = { en, ja };

const PLACEHOLDER = /\{([A-Za-z_][A-Za-z0-9_]*)\}/g;

/** The placeholder names a message text uses (for the catalog checks). */
export function placeholdersOf(text: string): string[] {
  return [...text.matchAll(PLACEHOLDER)].map((m) => m[1] ?? "");
}

/**
 * The message `key` in `locale`. An unknown key and a placeholder with no value THROW: a missing message is a bug to
 * see, never English shown silently in the Japanese screen; so does a parameter the message does not use. A value is put in as text, in one pass: a value that
 * itself contains `{x}` is not filled again.
 */
export function translate(
  locale: Locale,
  key: MessageKey,
  params?: Readonly<Record<string, string | number>>,
): string {
  const catalog: Readonly<Record<string, string>> = CATALOGS[locale];
  if (!Object.hasOwn(catalog, key)) throw new Error(`unknown message key: ${key}`);
  const text = catalog[key] ?? "";
  // a parameter the message does not use is a mistake too (it also covers a key that is only known as a union)
  const used = placeholdersOf(text);
  for (const name of Object.keys(params ?? {})) {
    if (!used.includes(name)) throw new Error(`message ${key} has no parameter {${name}}`);
  }
  return text.replace(PLACEHOLDER, (_whole, name: string) => {
    const value = params === undefined || !Object.hasOwn(params, name) ? undefined : params[name];
    if (value === undefined) throw new Error(`message ${key} needs the parameter {${name}}`);
    return String(value);
  });
}

/** The catalogs, for the tests of the catalogs themselves. */
export const CATALOG_OF: Readonly<Record<Locale, Readonly<Record<string, string>>>> = CATALOGS;
