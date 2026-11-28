import { useId } from "react";
import { useLocale } from "./I18nProvider";
import { isLocale, LOCALES, type Locale } from "./locale";

/** The label of the select, and the name of each language in that language: constants, never translated (a reader who cannot read the screen's language must still find the way back). */
export const LANGUAGE_LABEL = "Language / 言語";
export const LANGUAGE_NAMES: Readonly<Record<Locale, string>> = { en: "English", ja: "日本語" };

/**
 * The language select of the header. It changes the `lang` of the address and nothing else. Its visible name is a
 * span that the select names itself by (not a `label` element: a form label of the console explains a term of the
 * glossary and has a chip, and a language choice is not a term).
 */
export function LanguageSelect() {
  const { locale, setLocale } = useLocale();
  const id = useId();
  return (
    <span className="language-select">
      <span id={id} className="language-label">
        {LANGUAGE_LABEL}
      </span>
      <select
        aria-labelledby={id}
        value={locale}
        onChange={(event) => {
          const picked = event.target.value;
          if (isLocale(picked)) setLocale(picked);
        }}
      >
        {LOCALES.map((l) => (
          <option key={l} value={l}>
            {LANGUAGE_NAMES[l]}
          </option>
        ))}
      </select>
    </span>
  );
}
