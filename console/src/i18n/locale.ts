/**
 * The language of the console (ADR-0074 decision 2, Y24).
 *
 * It lives in the address query only (`#/models?lang=ja`), like the Project and the Model: nothing is stored on the
 * server and nothing in the browser. Every function here is a pure function of a query string (or of the browser's
 * language list), so a reload, a back step and a copied address give the same language.
 */

export type Locale = "en" | "ja";

/** The languages the console speaks, in the order the language select lists them. */
export const LOCALES: readonly Locale[] = ["en", "ja"];

export function isLocale(text: string | null | undefined): text is Locale {
  return LOCALES.some((l) => l === text);
}

/**
 * The language the address asks for, or undefined. Only one `lang`, spelled exactly `en` or `ja`, is used: a missing,
 * empty, unknown or repeated value (`lang=ja&lang=en`: which one is meant?) is ignored, never guessed.
 */
export function parseLang(search: string): Locale | undefined {
  const values = new URLSearchParams(search).getAll("lang");
  const only = values.length === 1 ? values[0] : undefined;
  return isLocale(only) ? only : undefined;
}

const JAPANESE = /^ja(?:[-_]|$)/i;

/**
 * The language when the address names none: Japanese when the browser's (first) language is Japanese (`ja`, `ja-JP`),
 * else English. `languages` is the browser's list in order of preference; only the first entry decides.
 */
export function defaultLocale(languages?: readonly string[]): Locale {
  const list = languages ?? (typeof navigator === "undefined" ? [] : [navigator.language]);
  const first = list[0];
  return first !== undefined && JAPANESE.test(first.trim()) ? "ja" : "en";
}

/**
 * The query after a language is set (or removed, with `undefined`): every other parameter (`project`, `model`, the
 * page of a list) is kept, and an old or repeated `lang` is replaced by the one new value.
 */
export function withLang(search: string, locale: Locale | undefined): string {
  const params = new URLSearchParams(search);
  params.delete("lang");
  if (locale !== undefined) params.set("lang", locale);
  const text = params.toString();
  return text === "" ? "" : `?${text}`;
}
