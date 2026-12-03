/**
 * Y30-S1: the texts of the charts are in the catalog, in English and in Japanese (ADR-0074 decision 2).
 * The sources of `charts/` (the chart components, `placed/*`, the adapters, the descriptions) hold no written text
 * (the scanner of Y24 finds nothing), the catalog's `charts` area has the same keys, with the same `{placeholders}`, in both
 * languages, the Japanese is Japanese, and every key a source asks for is in the catalog (and every key is asked for).
 */
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { en } from "../i18n/messages/en";
import { ja } from "../i18n/messages/ja";
import { placeholdersOf } from "../i18n/translate";
import { describeFindings, directiveUses, scanFiles, scanSource } from "../i18n/scan";

const ROOT = "src/charts";

function walk(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name);
    return statSync(path).isDirectory() ? walk(path) : [path];
  });
}

/** The sources of the charts: everything but the tests and the test support (the fixtures and the English `t` of the tests). */
const SOURCES = walk(ROOT).filter((path) => /\.tsx?$/.test(path) && !/\.test\.tsx?$/.test(path) && !/(placedFixtures|testT)\.ts$/.test(path));

const catalog = (language: Readonly<Record<string, string>>): Record<string, string> =>
  Object.fromEntries(Object.entries(language).filter(([key]) => key.startsWith("charts.")));
const english = catalog(en);
const japanese = catalog(ja);

describe("Y30 charts: no text written into the sources", () => {
  it("the scan of the chart sources is empty", () => {
    expect(SOURCES.length).toBeGreaterThan(20);
    expect(SOURCES.some((path) => path.endsWith("placed/Routes.tsx"))).toBe(true);
    expect(SOURCES.some((path) => path.endsWith("BarCompare.tsx"))).toBe(true);
    expect(describeFindings(scanFiles(SOURCES))).toBe("");
  });

  it("the charts use no i18n-allow directive (every text is a message)", () => {
    const uses = SOURCES.flatMap((path) => directiveUses(readFileSync(path, "utf8"), path));
    expect(uses).toEqual([]);
  });

  it("an English text put back into a chart is found (the scan is not vacuous here)", () => {
    const found = (code: string) => scanSource(code, "Restored.tsx").map((f) => f.text);
    expect(found('export const A = () => <button className="chart-toggle">Show as table</button>;')).toEqual(["Show as table"]);
    expect(found('export const A = () => <svg><desc>{"Nothing is recorded to draw."}</desc></svg>;')).toEqual(["Nothing is recorded to draw."]);
    expect(found('export const A = ({ t }: { t: (k: string) => string }) => <button>{t("charts.frame.show_table")}</button>;')).toEqual([]);
  });
});

describe("Y30 charts: the catalog", () => {
  it("English and Japanese have exactly the same keys, all under charts.", () => {
    expect(Object.keys(english).length).toBeGreaterThan(300);
    expect(Object.keys(japanese).sort()).toEqual(Object.keys(english).sort());
    for (const key of Object.keys(english)) expect(key.startsWith("charts.")).toBe(true);
  });

  it("every message is a non-empty string with the same placeholders in both languages", () => {
    for (const [key, text] of Object.entries(english)) {
      const other = japanese[key] ?? "";
      expect(text.trim(), key).not.toBe("");
      expect(other.trim(), key).not.toBe("");
      expect(placeholdersOf(other).sort(), key).toEqual(placeholdersOf(text).sort());
    }
  });

  it("Japanese is Japanese: a message that has English words differs from English and holds Japanese (the few shared words are named)", () => {
    // identifiers and loanwords the charts keep in both languages: the ledger's own state names and product words
    const SAME: Readonly<Record<string, string>> = {
      "charts.gap.text": "punctuation around two values",
      "charts.timeline.desc_item": "a state and its time",
      "charts.stage.word.succeeded": "the ledger's own state name",
      "charts.stage.word.ran": "the ledger's own state name",
      "charts.stage.word.failed": "the ledger's own state name",
      "charts.stage.word.running": "the ledger's own state name",
      "charts.stage.word.pending": "the ledger's own state name",
      "charts.stage.word.cancelled": "the ledger's own state name",
      "charts.stage.col.stage": "a loanword kept in English",
      "charts.lineage.kind.permit": "a loanword kept in English",
      "charts.lineage.kind.release": "a loanword kept in English",
      "charts.lineage.node.permit": "a loanword kept in English",
      "charts.lineage.node.release": "a loanword kept in English",
      "charts.bg.col.digest": "a loanword kept in English",
      "charts.identifier.style": "a switch (words or raw), not text",
    };
    const JAPANESE = /[぀-ヿ㐀-鿿]/;
    for (const [key, text] of Object.entries(english)) {
      if (!/[A-Za-z]{3,}/.test(text.replace(/\{[A-Za-z_]+\}/g, ""))) continue;
      const other = japanese[key] ?? "";
      if (key === "charts.identifier.style") {
        expect([text, other], key).toEqual(["words", "raw"]);
        continue;
      }
      if (key === "charts.dimension.release_id") {
        expect(other, key).toBe("release の ID"); // the loanword release stays English; the Japanese particle keeps the id out of a run of English words (the rendered check)
        continue;
      }
      if (key in SAME) {
        expect(other, key).toBe(text);
        continue;
      }
      expect(other, key).not.toBe(text);
      expect(JAPANESE.test(other), `${key}: ${other}`).toBe(true);
    }
    for (const key of Object.keys(SAME)) expect(key in english, key).toBe(true);
  });

  it("every key a chart source asks for is in the catalog, and every key of the catalog is asked for by a source", () => {
    const asked = new Set(SOURCES.flatMap((path) => [...readFileSync(path, "utf8").matchAll(/"(charts\.[a-z0-9_.]+)"/gi)].map((m) => m[1] ?? "")));
    expect([...asked].filter((key) => !(key in english))).toEqual([]);
    expect(Object.keys(english).filter((key) => !asked.has(key))).toEqual([]);
  });

  it("a message keeps the ledger's values out: no state name, id or metric is a message of the charts", () => {
    // the words the charts print for the ledger's own states are the same in both languages, so they cannot drift
    for (const state of ["succeeded", "ran", "failed", "running", "pending", "cancelled"]) {
      expect(english[`charts.stage.word.${state}`]).toBe(state);
      expect(japanese[`charts.stage.word.${state}`]).toBe(state);
    }
  });
});
