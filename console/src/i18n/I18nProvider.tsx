import { createContext, useCallback, useContext, useEffect, useMemo, useRef, type ReactNode } from "react";
import { NavigationType, useLocation, useNavigate, useNavigationType } from "react-router";
import { defaultLocale, parseLang, withLang, type Locale } from "./locale";
import { translate, type MessageKey, type Translate } from "./translate";

interface I18n {
  readonly locale: Locale;
  readonly setLocale: (next: Locale) => void;
  readonly t: Translate;
}

const I18nContext = createContext<I18n | null>(null);

function useI18n(): I18n {
  const value = useContext(I18nContext);
  if (value === null) throw new Error("useT / useLocale need an I18nProvider above them (inside the router)");
  return value;
}

/** The current language and a way to change it. `setLocale` rewrites the `lang` of the address (replacing the entry, keeping the other parameters). */
export function useLocale(): { readonly locale: Locale; readonly setLocale: (next: Locale) => void } {
  const { locale, setLocale } = useI18n();
  return { locale, setLocale };
}

/** The translate function of the current language. An unknown key or a missing `{param}` throws. */
export function useT(): Translate {
  return useI18n().t;
}

/**
 * The language of the console. It is read from the `lang` query of the router's location on every render (no second
 * copy that could differ from the address), and when the address names none it is the browser's language: `ja` for a
 * Japanese browser, else `en` (`fallback` and `languages` let a test fix that). It also keeps `<html lang>` and the
 * document title in step. Place it inside the router.
 */
export function I18nProvider({
  children,
  fallback,
  languages,
}: {
  children: ReactNode;
  /** The language when the address has none (a test fixes it; the application leaves it to the browser). */
  fallback?: Locale | undefined;
  /** The browser's language list (a test fixes it; the application leaves it to `navigator`). */
  languages?: readonly string[] | undefined;
}) {
  const { pathname, search, hash } = useLocation();
  const navigate = useNavigate();
  const navigationType = useNavigationType();
  const locale = parseLang(search) ?? fallback ?? defaultLocale(languages);

  const setLocale = useCallback(
    (next: Locale) => {
      void navigate({ pathname, search: withLang(search, next), hash }, { replace: true });
    },
    [navigate, pathname, search, hash],
  );

  // a link that was built without the language (the language is carried by the links of the console, but a missed one
  // must not silently switch the screen back): a step FORWARD to an address with no `lang` at all, from one that had it,
  // gets it back. A back or forward step (POP) is the address as it was and is left alone.
  const carried = useRef<Locale | undefined>(undefined);
  useEffect(() => {
    const named = new URLSearchParams(search).has("lang");
    if (navigationType === NavigationType.Push && !named && carried.current !== undefined) {
      void navigate({ pathname, search: withLang(search, carried.current), hash }, { replace: true });
      return;
    }
    carried.current = parseLang(search);
  }, [navigationType, navigate, pathname, search, hash]);

  useEffect(() => {
    document.documentElement.lang = locale;
    document.title = translate(locale, "shell.title");
  }, [locale]);

  const t = useMemo<Translate>(
    () => (key: MessageKey, params?: Record<string, string | number>) => translate(locale, key, params),
    [locale],
  );
  const value = useMemo<I18n>(() => ({ locale, setLocale, t }), [locale, setLocale, t]);
  return <I18nContext.Provider value={value}>{children}</I18nContext.Provider>;
}
