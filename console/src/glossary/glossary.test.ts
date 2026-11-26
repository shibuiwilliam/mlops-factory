import { describe, expect, it } from "vitest";
import { GLOSSARY, entryOf, hasTerm, termId } from "./index";

const NAMESPACES = ["screen", "concept", "control", "field", "operation", "dimension", "metric", "section", "family", "reason", "state", "word"];

describe("the glossary", () => {
  const entries = Object.entries(GLOSSARY);

  it("holds many entries, all under a known namespace", () => {
    expect(entries.length).toBeGreaterThan(300);
    for (const [id] of entries) expect(NAMESPACES, id).toContain(id.split(".")[0]);
  });

  it("gives every entry a name, a meaning, a way of reading it, a caution and a source", () => {
    for (const [id, entry] of entries) {
      for (const field of [entry.term, entry.meaning, entry.reading, entry.caution]) {
        expect(typeof field, id).toBe("string");
        expect(field.trim().length, id).toBeGreaterThan(0);
      }
      expect(entry.source.doc, id).toMatch(/^docs\/design\/\d\d-[a-z-]+\.md$/);
      expect(entry.source.heading.trim().length, id).toBeGreaterThan(0);
    }
  });

  it("explains in Japanese (the names stay English)", () => {
    for (const [id, entry] of entries) {
      for (const field of [entry.meaning, entry.reading, entry.caution]) expect(field, id).toMatch(/[぀-ヿ一-鿿]/);
    }
  });

  it("gives an operation its four facts, and gives nothing else one", () => {
    for (const [id, entry] of entries) {
      if (id.startsWith("operation.")) {
        const facts = entry.operation;
        expect(facts, id).toBeDefined();
        for (const text of [facts?.happens, facts?.who, facts?.undo, facts?.audit]) expect((text ?? "").length, id).toBeGreaterThan(10);
      } else expect(entry.operation, id).toBeUndefined();
    }
  });

  it("looks a term up by id, and by kind and name", () => {
    expect(entryOf("metric.average_precision")?.term).toBe("Average Precision");
    expect(hasTerm(termId("word", "running"))).toBe(true);
    expect(hasTerm("metric.no_such_metric")).toBe(false);
    expect(entryOf("metric.no_such_metric")).toBeUndefined();
  });
});
