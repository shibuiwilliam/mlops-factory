import { describe, expect, it } from "vitest";
import { describeFindings, scanFiles } from "../i18n/scan";
import { englishSentences, japaneseTexts } from "../i18n/mixed";
import { CATALOG_OF, placeholdersOf } from "../i18n/translate";
import { renderApp, renderUi, createApiClient, scriptedFetch } from "../testing";
import { Placeholder } from "./Placeholder";

const note = (container: Element) => container.querySelector("[data-testid='placeholder']")?.textContent;

describe("Placeholder", () => {
  it("says in English that the view is not built yet, with its task, and shows no data", () => {
    const { container } = renderUi(<Placeholder title="Release" task="Y99" />);
    expect(note(container)).toBe("Not implemented yet: this view is planned in task Y99.");
    expect(container.querySelector("h2")?.textContent).toBe("Release");
    expect(japaneseTexts(container)).toEqual([]);
  });

  it("says it in Japanese, with the same task id, and no English sentence", () => {
    const { container } = renderUi(<Placeholder title="リリース" task="Y99" />, { locale: "ja" });
    expect(note(container)).toBe("未実装です。この画面はタスク Y99 で実装する予定です。");
    expect(englishSentences(container)).toEqual([]);
  });

  it("the not-found page of the application is this view, in the language of the address", () => {
    const { fetch } = scriptedFetch({});
    const ja = renderApp(createApiClient(fetch), "/no-such-page?lang=ja");
    expect(ja.container.querySelector("[data-testid='placeholder']")?.textContent).toBe(
      "未実装です。この画面はタスク (none) で実装する予定です。",
    );
    expect(ja.container.querySelector("main h2")?.textContent).toBe("見つかりません");
  });
});

describe("Placeholder texts are in the catalog (Y29)", () => {
  it("no text is written into the source", () => {
    expect(describeFindings(scanFiles(["src/views/Placeholder.tsx"]))).toBe("");
  });

  it("English and Japanese have the same keys and placeholders", () => {
    const keys = (language: "en" | "ja") =>
      Object.keys(CATALOG_OF[language])
        .filter((k) => k.startsWith("views.placeholder."))
        .sort();
    expect(keys("en")).toEqual(["views.placeholder.not_implemented"]);
    expect(keys("ja")).toEqual(keys("en"));
    const key = "views.placeholder.not_implemented";
    expect([...placeholdersOf(CATALOG_OF.ja[key] ?? "")].sort()).toEqual([...placeholdersOf(CATALOG_OF.en[key] ?? "")].sort());
  });
});
