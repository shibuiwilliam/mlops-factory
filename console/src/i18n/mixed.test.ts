import { describe, expect, it } from "vitest";
import { consoleTexts, englishSentences, japaneseTexts } from "./mixed";

function dom(html: string): Element {
  return new DOMParser().parseFromString(`<body>${html}</body>`, "text/html").body;
}

describe("mixed-language detection of a rendered screen", () => {
  it("finds an English sentence in running text, in a label and in a title", () => {
    expect(englishSentences(dom("<p>Loading the overview…</p>"))).toEqual(["Loading the overview…"]);
    expect(englishSentences(dom('<button aria-label="Close this panel">x</button>'))).toEqual(["Close this panel"]);
    expect(englishSentences(dom('<span title="No data was returned">x</span>'))).toEqual(["No data was returned"]);
  });

  it("does not take a term, a number or a Japanese sentence naming a resource for an English sentence", () => {
    expect(englishSentences(dom("<p>candidate</p><p>Overview</p><p>0.166 ms</p>"))).toEqual([]);
    expect(englishSentences(dom("<p>この candidate は固定されています。</p>"))).toEqual([]);
  });

  it("leaves out values and identifiers: code, pre, table cells, data-raw and data-i18n-skip", () => {
    const root = dom(
      '<table><tr><th>reason code here</th><td>the run was stopped early</td></tr></table>' +
        "<code>make verify TASK=Y24</code><pre>uv run factory stop now</pre>" +
        '<span data-i18n-skip="state">stopped by the operator</span><span data-raw="1">a b c d</span>',
    );
    expect(englishSentences(root)).toEqual([]);
  });

  it("finds Japanese text where English is required, and nothing in English text", () => {
    expect(japaneseTexts(dom("<h2>概要</h2><p>Overview</p>"))).toEqual(["概要"]);
    expect(japaneseTexts(dom('<p aria-label="閉じる">x</p>'))).toEqual(["閉じる"]);
    expect(japaneseTexts(dom("<p>Overview</p>"))).toEqual([]);
  });

  it("collapses whitespace and skips script and style", () => {
    expect(consoleTexts(dom("<p>  a \n  b </p><script>one two three</script><style>four five six</style>"))).toEqual(["a b"]);
  });
});
