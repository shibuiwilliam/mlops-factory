/**
 * Y27-S2: Getting Started and the explanation chips in English and in Japanese, and the switch between them.
 *
 * Fixtures only (the page and the chips read no API of their own), the same ones the existing view tests use. What
 * is checked, for both languages:
 *  - the page shows its text in the language of the address, and the other language's text nowhere: in `en` no
 *    Japanese character is in the console text, in `ja` no English sentence is (`japaneseTexts`, `englishSentences`);
 *  - the values and identifiers are the same in both: the commands, the operation names, the roles, the exact values
 *    of the number examples and the time, the ids of the glossary results;
 *  - the language select switches the page, and the glossary lookup and the chips with it;
 *  - the chips open and close with the keyboard, in both languages, and an explanation DESCRIBES (it never advises,
 *    never gives a cause, never says pass or fail except to deny it).
 */
import { act, fireEvent, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { OPERATION_NAMES } from "../api/operations";
import { ChipAnnouncer, InfoChip, NameChip } from "../components/InfoChip";
import { GLOSSARY, GLOSSARY_JA, entryOf, glossaryOf } from "../glossary";
import { LANGUAGE_LABEL } from "../i18n/LanguageSelect";
import { englishSentences, japaneseTexts, translate, type Locale } from "../i18n";
import { describeFindings, scanFiles } from "../i18n/scan";
import { CATALOG_OF, placeholdersOf } from "../i18n/translate";
import { createApiClient, renderApp, renderUi, scriptedFetch } from "../testing";
import { readRoutes } from "../testFixtures";
import declaration from "../screens.json";

/**
 * The English "describes, never decides" check. A sentence is split at ; : and so / because / but into segments and a
 * segment at commas into parts. A part with a negation, and the parts after it in the same segment, may name what a
 * word does NOT mean; a part with no negation before it may not (a negation elsewhere does not excuse it).
 */
const RULES: readonly RegExp[] = [
  /automatic(?:ally)? (?:retrain|promot|deploy)|guarantee|\bproduction\b|certainly|definitely|absolutely/i,
  /\b(?:safe|safely|secure|secured|protected|trusted|guarded|authori[sz]ed)\b/i,
  /sign[ -]?in|\blog[ -]?in\b|password|credential|anonymous|authenticated|session (?:token|cookie)/i,
  /\bshould\b|\bmust\b(?! not)|\bwe recommend\b|\b(?:is|are) recommended\b|\brecommended to\b|advisable|ought to|best to/i,
  /\bready to (?:deploy|promote|use|ship|go)\b|\b(?:deploy|promote|adopt) (?:it|this|that|the candidate|now|only)\b|\bretrain(?:ing)? (?:it|now|the model)\b/i,
  /\bnothing (?:is )?wrong\b/i,
  /caused by|\bthe cause (?:is|was)\b|\bis the cause\b|\b(?:it|this|that)(?:'s|\u2019s| is| was) the cause\b/i,
  /\b(?:passed|failed)\b[^.]*\b(?:evaluation|acceptance|verdict)\b/i,
];
const VERDICT_ENTRIES = new Set(["word.pass", "word.fail", "metric.evaluation_verdict"]);
function describeProblems(id: string, text: string): string[] {
  const out: string[] = [];
  for (const sentence of text.split(/(?<=[.!?])\s+|\n/).filter((x) => x.trim() !== "")) {
    if (/^(?:deploy|retrain|promote|adopt|use|recommended)\b/i.test(sentence.trim())) out.push("begins with an order or a recommendation");
    for (const segment of sentence.split(/[;:]|\b(?:so|because|but)\b/i)) {
      let negated = false;
      for (const part of segment.split(",")) {
        negated = negated || /\b(?:not|no|cannot|never|without|neither|nor)\b|n't/i.test(part);
        if (negated || part.trim() === "") continue;
        for (const rule of RULES) if (rule.test(part)) out.push(String(rule).slice(0, 40));
        if (!VERDICT_ENTRIES.has(id) && /\bpass\b|\bfail\b/i.test(part)) out.push("a pass or fail verdict in words");
      }
    }
  }
  return out;
}

const LOCALES: readonly Locale[] = ["en", "ja"];
const PAGE = "/getting-started";

async function open(locale: Locale, path = PAGE) {
  const { fetch } = scriptedFetch(readRoutes());
  const rendered = renderApp(createApiClient(fetch), path, undefined, { locale });
  await screen.findByRole("heading", { name: translate(locale, "shell.nav.getting_started"), level: 2 });
  return rendered;
}
const page = () => screen.getByTestId("getting-started");
/** Every label a chip can have in a language: the message `chip.explain` with the glossary's name of a term. */
function chipLabels(locale: Locale): Set<string> {
  const names = [...Object.values(glossaryOf(locale)).map((e) => e.term), ...Object.keys(glossaryOf(locale)), translate(locale, "chip.legend.name")];
  return new Set(names.map((name) => translate(locale, "chip.explain", { name })));
}

describe("Getting Started in two languages (Y27)", () => {
  it("shows its text in English, with no Japanese in the console text", async () => {
    const { unmount } = await open("en");
    expect(screen.getByRole("heading", { name: "Getting Started", level: 2 })).toBeTruthy();
    for (const title of ["What you can and cannot do", "A 3-minute walkthrough", "How to operate", "Glossary"]) {
      expect(screen.getByRole("heading", { name: title, level: 3 }), title).toBeTruthy();
    }
    expect(page().textContent).toContain("Nothing asks you to identify yourself");
    // what the English page says about operating: no identity check of the caller, the role decides, a permit is not issued here
    const operating = page().querySelector("[data-section='operating']")?.textContent ?? "";
    for (const claim of [
      "There is no identity check of the caller",
      "a human and an agent are not told apart",
      "the backend refuses with 403 an operation the role does not allow",
      "can be neither issued nor revoked in this console",
      "its default port is :8200",
      "writes are refused with subject_changed",
    ]) {
      expect(operating, claim).toContain(claim);
    }
    // the open operations are never called safe or protected, and the page offers no login (the same words the Japanese checks refuse)
    const all = page().textContent;
    expect(all).not.toMatch(/sign[ -]?in|sign[ -]?out|log[ -]?in|log[ -]?out|password|\bsession\b|credential|authenticated|anonymous|actor token/i);
    expect(all).not.toMatch(/\b(safe|safely|secure|secured|protected|trusted|guarded|authori[sz]ed)\b/i);
    // the page, and the whole screen but the language select (it names each language in that language)
    expect(japaneseTexts(page())).toEqual([]);
    expect(japaneseTexts(document.body).filter((t) => !/Language|言語|日本語/.test(t))).toEqual([]);
    unmount();
  });

  it("shows its text in Japanese, with no English sentence in the console text", async () => {
    const { unmount } = await open("ja");
    expect(screen.getByRole("heading", { name: "はじめに", level: 2 })).toBeTruthy();
    for (const title of ["できること・できないこと", "3分の案内", "操作のしかた", "用語集"]) {
      expect(screen.getByRole("heading", { name: title, level: 3 }), title).toBeTruthy();
    }
    expect(page().textContent).toContain("ログインはありません。");
    // The label of a chip is the Japanese word of message `chip.explain` + the glossary's English name of the term, and that name is an identifier by design
    // (the same in both languages, as in the CLI and the API): it is taken out of the label, and the label is checked below.
    const withoutNames = (texts: string[]) => texts.filter((t) => !chipLabels("ja").has(t));
    expect(withoutNames(englishSentences(page()))).toEqual([]);
    expect(withoutNames(englishSentences(document.body))).toEqual([]);
    unmount();
  });

  it("labels every chip with the message chip.explain of the language, and that message is Japanese in Japanese", async () => {
    for (const locale of LOCALES) {
      const { unmount } = await open(locale);
      const buttons = [...document.querySelectorAll<HTMLElement>("[data-info-chip]")];
      expect(buttons.length, locale).toBeGreaterThan(8);
      for (const button of buttons) {
        const id = button.getAttribute("data-info-chip") ?? "";
        const name = id === "legend" ? translate(locale, "chip.legend.name") : (entryOf(id, locale)?.term ?? id);
        expect(button.getAttribute("aria-label"), `${locale} ${id}`).toBe(translate(locale, "chip.explain", { name }));
      }
      unmount();
    }
    // the message itself: a label that is English in ja (or Japanese in en) is a failure, whatever name it is given
    expect(translate("ja", "chip.explain", { name: "X" })).toMatch(/^説明/);
    expect(translate("ja", "chip.explain", { name: "X" })).not.toMatch(/[A-Za-z]{2,}/);
    expect(translate("en", "chip.explain", { name: "X" })).toBe("Explain: X");
    expect(translate("ja", "chip.legend.name")).not.toMatch(/[A-Za-z]/);
  });

  it("names the screens as the navigation does in the language of the address (links, map, table)", async () => {
    for (const locale of LOCALES) {
      const { unmount } = await open(locale);
      const nav = (key: "overview" | "cases" | "models" | "operations") => translate(locale, `shell.nav.${key}`);
      const walk = within(screen.getByTestId("walkthrough")).getAllByRole("link");
      expect(walk.map((a) => a.textContent)).toEqual([nav("overview"), nav("cases"), nav("models"), translate(locale, "shell.nav.pipelines"), nav("operations")]);
      const map = page().querySelector("figure[data-chart='screen-map']") as HTMLElement;
      expect(map.querySelectorAll("[data-screen]")).toHaveLength(declaration.screens.length);
      expect(map.textContent).toContain(translate(locale, "gettingStarted.screen.overview"));
      unmount();
    }
  });

  it("keeps the values and the identifiers the same in both languages", async () => {
    const seen: Record<Locale, { code: string[]; ops: string[]; roles: string[]; raw: (string | null)[]; time: string }> = {
      en: { code: [], ops: [], roles: [], raw: [], time: "" },
      ja: { code: [], ops: [], roles: [], raw: [], time: "" },
    };
    for (const locale of LOCALES) {
      const { unmount } = await open(locale);
      seen[locale] = {
        code: [...page().querySelectorAll("code")].map((c) => c.textContent),
        ops: [...screen.getByTestId("operation-list").querySelectorAll("li[data-operation]")].map((li) => li.getAttribute("data-operation") ?? ""),
        roles: [...screen.getByTestId("operation-list").querySelectorAll("[data-roles]")].map((s) => s.getAttribute("data-roles") ?? ""),
        raw: [...screen.getByTestId("number-examples").querySelectorAll("[data-raw]")].map((n) => n.getAttribute("data-raw")),
        time: screen.getByTestId("time-example").textContent,
      };
      unmount();
    }
    expect(seen.en.ops).toEqual([...OPERATION_NAMES]);
    expect(seen.ja).toEqual(seen.en);
    expect(seen.en.code).toContain("factory permit issue");
    expect(seen.en.code).toContain("factory console serve --as <actor-id>");
    expect(seen.en.raw).toEqual(["0.16569", "1.0005", "0.0004"]);
    expect(seen.en.time).toBe("2026-11-26 09:30:00 (UTC)");
  });

  it("switches the page with the language select, and the glossary lookup with it", async () => {
    const { unmount } = await open("en");
    const select = screen.getByRole("combobox", { name: LANGUAGE_LABEL });
    fireEvent.change(within(screen.getByTestId("glossary-lookup")).getByLabelText("Search the glossary"), { target: { value: "kill switch" } });
    const english = screen.getByTestId("glossary-results").querySelector("[data-glossary-id='operation.stop'] p")?.textContent;
    expect(english).toBe(GLOSSARY["operation.stop"]?.meaning);
    // the same page, in Japanese: the language is the address's, so the headings, the lookup's label and its entries change
    fireEvent.change(select, { target: { value: "ja" } });
    expect(await screen.findByRole("heading", { name: "はじめに", level: 2 })).toBeTruthy();
    expect(screen.getByRole("heading", { name: "操作のしかた", level: 3 })).toBeTruthy();
    expect(within(screen.getByTestId("glossary-lookup")).getByLabelText("用語集を検索")).toBeTruthy();
    expect(screen.getByTestId("location").textContent).toContain("lang=ja");
    fireEvent.change(within(screen.getByTestId("glossary-lookup")).getByLabelText("用語集を検索"), { target: { value: "台帳のjob 1件を取り消す" } });
    const found = [...screen.getByTestId("glossary-results").children].map((li) => li.getAttribute("data-glossary-id"));
    expect(found).toContain("operation.cancel_job");
    expect(screen.getByTestId("glossary-results").querySelector("[data-glossary-id='operation.cancel_job'] p")?.textContent).toBe(GLOSSARY_JA["operation.cancel_job"]?.meaning);
    // and back
    fireEvent.change(screen.getByRole("combobox", { name: LANGUAGE_LABEL }), { target: { value: "en" } });
    expect(await screen.findByRole("heading", { name: "Getting Started", level: 2 })).toBeTruthy();
    unmount();
  });

  it("searches the glossary of the language of the screen only", async () => {
    // an English sentence of a meaning finds nothing in the Japanese glossary, and a Japanese phrase nothing in the English one
    for (const [locale, label, query] of [
      ["ja", "用語集を検索", "cancels one job of the ledger"],
      ["en", "Search the glossary", "台帳のjob"],
    ] as const) {
      const { unmount } = await open(locale);
      fireEvent.change(within(screen.getByTestId("glossary-lookup")).getByLabelText(label), { target: { value: query } });
      const found = [...screen.getByTestId("glossary-results").children].map((li) => li.getAttribute("data-glossary-id"));
      expect(found, locale).toEqual([]);
      unmount();
    }
  });
});

describe("the chips in two languages (Y27)", () => {
  const chip = (locale: Locale, term: string) => screen.getByRole("button", { name: translate(locale, "chip.explain", { name: term }) });
  const note = () => document.querySelector<HTMLElement>("[data-info-popover]");
  const mount = (locale: Locale) =>
    renderUi(
      <>
        <InfoChip term="metric.average_precision" />
        <InfoChip term="operation.stop" />
        <button type="button">outside</button>
      </>,
      { locale },
    );

  it("opens with its own labels in English: meaning, how to read, caution, source, and the four facts of an operation", () => {
    const { unmount } = mount("en");
    fireEvent.click(chip("en", "Average Precision"));
    const entry = GLOSSARY["metric.average_precision"];
    const text = note()?.textContent ?? "";
    for (const part of [entry?.meaning, entry?.reading, entry?.caution, entry?.source.doc]) expect(text).toContain(part);
    for (const label of ["Meaning", "How to read", "Caution", "Source"]) expect(text).toContain(label);
    // the heading of the source is the Japanese design document's: the note says so instead of hiding it
    expect(text).toContain("(heading of a Japanese document)");
    expect(text).toContain("It is not a basis for a pass or fail verdict, a deployment decision, or a cause.");
    expect(japaneseTexts(note() as HTMLElement)).toEqual([]);
    fireEvent.click(chip("en", "Stop (kill switch)"));
    for (const label of ["What happens", "Who can run it", "Whether it can be undone", "What is audited"]) expect(note()?.textContent).toContain(label);
    unmount();
  });

  it("opens with its own labels in Japanese, and the term stays the English name", () => {
    const { unmount } = mount("ja");
    fireEvent.click(chip("ja", "Average Precision"));
    const entry = GLOSSARY_JA["metric.average_precision"];
    const text = note()?.textContent ?? "";
    for (const part of [entry?.meaning, entry?.reading, entry?.caution, entry?.source.doc, entry?.source.heading]) expect(text).toContain(part);
    for (const label of ["意味", "見方", "注意", "出典"]) expect(text).toContain(label);
    expect(text).toContain("（日本語の設計文書の見出し）");
    expect(text).toContain("Average Precision");
    expect(englishSentences(note() as HTMLElement)).toEqual([]);
    fireEvent.click(chip("ja", "Stop (kill switch)"));
    for (const label of ["何が起きるか", "誰が実行できるか", "元に戻せるか", "監査に残るもの"]) expect(note()?.textContent).toContain(label);
    unmount();
  });

  it("opens and closes with the keyboard in both languages (Enter and Space press the button, Escape closes it)", () => {
    for (const locale of LOCALES) {
      const { unmount } = mount(locale);
      const button = chip(locale, "Average Precision");
      expect(button.tagName).toBe("BUTTON");
      // a native button turns Enter and Space into a click in the browser: no key handler may swallow either key
      for (const key of ["Enter", " "]) {
        expect(fireEvent.keyDown(button, { key }), `${locale} keydown ${key}`).toBe(true);
        expect(fireEvent.keyUp(button, { key }), `${locale} keyup ${key}`).toBe(true);
      }
      fireEvent.click(button);
      expect(button.getAttribute("aria-expanded"), locale).toBe("true");
      expect(button.getAttribute("aria-describedby"), locale).toBe(note()?.id);
      fireEvent.keyDown(document.body, { key: "Escape" });
      expect(note(), locale).toBeNull();
      expect(document.activeElement, locale).toBe(button);
      // pressed again it opens, and moving the focus away closes it
      fireEvent.click(button);
      expect(note(), locale).not.toBeNull();
      act(() => {
        screen.getByRole("button", { name: "outside" }).focus();
      });
      expect(note(), locale).toBeNull();
      unmount();
    }
  });

  it("announces the explanation in the language of the screen", () => {
    for (const [locale, head] of [
      ["en", "Average Precision. Meaning: "],
      ["ja", "Average Precision。意味："],
    ] as const) {
      const { unmount } = renderUi(
        <>
          <InfoChip term="metric.average_precision" />
          <ChipAnnouncer />
        </>,
        { locale },
      );
      const region = screen.getByRole("status", { name: translate(locale, "chip.announcer") });
      expect(region.textContent).toBe("");
      fireEvent.click(chip(locale, "Average Precision"));
      const glossary = locale === "ja" ? GLOSSARY_JA : GLOSSARY;
      expect(region.textContent, locale).toContain(`${head}${glossary["metric.average_precision"]?.meaning ?? ""}`);
      fireEvent.keyDown(document.body, { key: "Escape" });
      expect(region.textContent, locale).toBe("");
      unmount();
    }
  });

  it("announces a term of three words or more with the term as an identifier: the words around it are Japanese in Japanese", () => {
    for (const id of ["operation.cancel_job", "concept.operations_bar", "concept.chart_job_states"]) {
      for (const locale of LOCALES) {
        const glossary = locale === "ja" ? GLOSSARY_JA : GLOSSARY;
        const entry = glossary[id];
        const { unmount } = renderUi(
          <>
            <InfoChip term={id as "operation.cancel_job"} />
            <ChipAnnouncer />
          </>,
          { locale },
        );
        const region = screen.getByRole("status", { name: translate(locale, "chip.announcer") });
        fireEvent.click(chip(locale, entry?.term ?? id));
        // the spoken text is what it was: the term, then the console words and the entry's fields
        const spoken = translate(locale, "chip.said.head", { term: entry?.term ?? "", meaning: entry?.meaning ?? "" });
        expect(region.textContent, `${locale} ${id}`).toContain(spoken);
        expect(region.textContent).not.toContain("\u0001");
        // the term is an identifier: it sits in its own span, outside what the sweep reads as console text
        const named = [...region.querySelectorAll("[data-i18n-skip]")].map((n) => n.textContent);
        expect(named, `${locale} ${id}`).toContain(entry?.term);
        if (locale === "ja") expect(englishSentences(region), id).toEqual([]);
        else expect(japaneseTexts(region), id).toEqual([]);
        unmount();
      }
    }
  });

  it("says that a term has no entry in the language of the screen, and does not borrow the other language", () => {
    for (const locale of LOCALES) {
      const { unmount } = renderUi(<NameChip kind="word" name="no_such_word" />, { locale });
      const gap = screen.getByRole("button", { name: translate(locale, "chip.explain", { name: "word.no_such_word" }) });
      expect(gap.getAttribute("data-info-missing")).toBe("true");
      fireEvent.click(gap);
      expect(note()?.textContent, locale).toContain(translate(locale, "chip.missing"));
      unmount();
    }
    expect(translate("en", "chip.missing")).not.toMatch(/[\u3040-\u9fff]/);
  });

  it("an explanation describes: no advice, no cause, no verdict, in either language", () => {
    // English: the clause-by-clause check (the same rules as tests/unit/test_y27_glossary_en.py), on every entry
    const bad = Object.entries(GLOSSARY).flatMap(([id, entry]) => {
      const facts = entry.operation;
      const texts = [entry.meaning, entry.reading, entry.caution, ...(facts === undefined ? [] : [facts.happens, facts.who, facts.undo, facts.audit])];
      return texts.flatMap((text) => describeProblems(id, text).map((why) => `${id}: ${why}: ${text}`));
    });
    expect(bad).toEqual([]);
    // Japanese: the same words as before (the Y13 checks go deeper into the Japanese files)
    const advice = /すべき|推奨|お勧め|おすすめ/;
    const cause = /(?:が|の)原因(?:です|である|だ)|原因は.{0,30}(?:です|である)/;
    const verdict = /合格|不合格/;
    for (const [id, entry] of Object.entries(GLOSSARY_JA)) {
      const facts = entry.operation;
      const texts = [entry.meaning, entry.reading, entry.caution, ...(facts === undefined ? [] : [facts.happens, facts.who, facts.undo, facts.audit])];
      for (const sentence of texts.flatMap((t) => t.split(/(?<=[。!?])\s*/))) {
        if (/ない|ません|ではなく/.test(sentence)) continue;
        expect(sentence, `ja ${id}`).not.toMatch(advice);
        expect(sentence, `ja ${id}`).not.toMatch(cause);
        expect(sentence, `ja ${id}`).not.toMatch(verdict);
      }
    }
    // the footer of every note says so in both languages
    expect(translate("en", "chip.footer")).toMatch(/not a basis for a pass or fail verdict, a deployment decision, or a cause/);
    expect(translate("ja", "chip.footer")).toContain("合否・配備可否・原因の根拠にはなりません");
  });

  it("the English check refuses an order, a recommendation, a cause and a verdict even beside a negation, and lets a denial through", () => {
    for (const refused of [
      "Deploy only when the value is good.",
      "It is caused by drift, not by noise.",
      "The model passed the evaluation, so it is ready to deploy.",
      "The candidate failed the evaluation.",
      "Recommended: retrain.",
      "It's the cause of the drop.",
      "Nothing is wrong, so deploy it.",
      "You should deploy the candidate.",
      "The candidate gives a pass.",
    ]) {
      expect(describeProblems("x.y", refused), refused).not.toEqual([]);
    }
    for (const allowed of [
      "It does not decide anything.",
      "This is not a basis to deploy, retrain or promote.",
      "An explanation is not a basis for a cause, a pass or fail, or whether deployment is allowed.",
      "No advice is given; it does not say whether deployment is allowed.",
      "It does not mean that the candidate passed the evaluation.",
    ]) {
      expect(describeProblems("x.y", allowed), allowed).toEqual([]);
    }
    // the entries that NAME the verdict words may use them
    expect(describeProblems("word.pass", "The judgement of an evaluation is pass.")).toEqual([]);
    expect(describeProblems("word.running", "The judgement of an evaluation is pass.")).not.toEqual([]);
  });
});

describe("the texts of Getting Started and the chips are in the catalog (Y27)", () => {
  it("has no text written into the sources of the page, its parts and the chip", () => {
    const findings = scanFiles([
      "src/gettingStarted/FirstVisitBanner.tsx",
      "src/gettingStarted/GlossaryLookup.tsx",
      "src/gettingStarted/ScreenLink.tsx",
      "src/gettingStarted/ScreenMap.tsx",
      "src/gettingStarted/content.ts",
      "src/gettingStarted/rich.tsx",
      "src/views/GettingStarted.tsx",
      "src/components/InfoChip.tsx",
    ]);
    expect(describeFindings(findings)).toBe("");
    expect(findings).toEqual([]);
  });

  it("has the same keys and the same placeholders in English and in Japanese for the gettingStarted and chip areas", () => {
    for (const area of ["gettingStarted.", "chip."]) {
      const en = Object.keys(CATALOG_OF.en).filter((k) => k.startsWith(area));
      const ja = Object.keys(CATALOG_OF.ja).filter((k) => k.startsWith(area));
      expect(en.length, area).toBeGreaterThan(20);
      expect([...ja].sort(), area).toEqual([...en].sort());
      for (const key of en) {
        expect(placeholdersOf(CATALOG_OF.ja[key] ?? "").sort(), key).toEqual(placeholdersOf(CATALOG_OF.en[key] ?? "").sort());
        expect(CATALOG_OF.en[key], key).not.toMatch(/[\u3040-\u30ff\u3400-\u9fff]/);
      }
    }
  });

  it("keeps the English text of the shared labels as it was (the console's English is unchanged)", () => {
    expect(translate("en", "chip.explain", { name: "X" })).toBe("Explain: X");
    expect(translate("en", "chip.announcer")).toBe("Explanation");
    expect(translate("en", "chip.legend.hint")).toBe("Terms in this table");
    expect(translate("en", "chip.legend.name")).toBe("the terms in this table");
    expect(translate("en", "gettingStarted.glossary.label")).toBe("Search the glossary");
    expect(translate("en", "gettingStarted.glossary.region")).toBe("Glossary");
    expect(translate("en", "gettingStarted.banner.close")).toBe("Close");
    expect(translate("en", "gettingStarted.banner.aria")).toBe("First visit");
    expect(translate("en", "gettingStarted.map.title")).toBe("Screen map");
    expect(translate("en", "gettingStarted.operating.list")).toBe("Operations");
  });
});
