import { describe, expect, it } from "vitest";
import { GLOSSARY, GLOSSARY_JA, entryOf, glossaryOf, hasTerm } from "./index";

const JAPANESE = /[\u3040-\u30ff\u3400-\u9fff\uff00-\uffef]/;
const ids = Object.keys(GLOSSARY_JA);

describe("the glossary in two languages (Y27)", () => {
  it("has exactly the same ids in English and in Japanese: an entry missing in a language is a failure", () => {
    expect(ids.length).toBeGreaterThan(500);
    const english = Object.keys(GLOSSARY);
    expect(english.filter((id) => !(id in GLOSSARY_JA))).toEqual([]);
    expect(ids.filter((id) => !(id in GLOSSARY))).toEqual([]);
    expect(Object.keys(glossaryOf("en")).sort()).toEqual(Object.keys(glossaryOf("ja")).sort());
  });

  it("gives the entry of the language asked, never the other one", () => {
    for (const id of ids) {
      const en = entryOf(id, "en");
      const ja = entryOf(id, "ja");
      expect(en, id).toBeDefined();
      expect(ja, id).toBeDefined();
      for (const field of [en?.meaning, en?.reading, en?.caution]) expect(field, id).not.toMatch(JAPANESE);
      for (const field of [ja?.meaning, ja?.reading, ja?.caution]) expect(field, id).toMatch(JAPANESE);
      expect(en?.meaning, id).not.toBe(ja?.meaning);
    }
  });

  it("shares the name and the source between the two languages, and the four facts of an operation", () => {
    for (const id of ids) {
      const en = entryOf(id, "en");
      const ja = entryOf(id, "ja");
      expect(en?.term, id).toBe(ja?.term);
      expect(en?.source, id).toEqual(ja?.source);
      expect(en?.operation === undefined, id).toBe(ja?.operation === undefined);
      if (en?.operation !== undefined && ja?.operation !== undefined) {
        for (const fact of ["happens", "who", "undo", "audit"] as const) {
          expect(en.operation[fact].length, `${id} ${fact}`).toBeGreaterThan(10);
          expect(en.operation[fact], `${id} ${fact}`).not.toMatch(JAPANESE);
          expect(ja.operation[fact], `${id} ${fact}`).toMatch(JAPANESE);
        }
      }
    }
  });

  it("does not make up an entry for an id it does not have, in either language", () => {
    for (const locale of ["en", "ja"] as const) {
      expect(entryOf("metric.no_such_metric", locale), locale).toBeUndefined();
      expect(entryOf("", locale), locale).toBeUndefined();
    }
    expect(hasTerm("metric.no_such_metric")).toBe(false);
  });

  it("an English entry that a language lacks is absent, not filled from the other language", () => {
    // the English loader reads only the English files: an id with no English text has no English entry
    const english = glossaryOf("en");
    for (const id of ids) expect(english[id]?.meaning, id).not.toBe(GLOSSARY_JA[id]?.meaning);
  });
});
