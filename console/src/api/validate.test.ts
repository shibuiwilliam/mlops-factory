import { describe, expect, it } from "vitest";
import { isCandidates, isKillSwitch, isMeasure, isOverview, isRow, isRowsPage } from "./validate";
import { candidates, killSwitch, measured, notMeasured, overview, refused, row, rowsPage } from "../testFixtures";

describe("isMeasure keeps an unmeasured value from looking measured", () => {
  it("accepts the three honest shapes", () => {
    expect(isMeasure(measured("a", 0))).toBe(true);
    expect(isMeasure(measured("a", "word"))).toBe(true);
    expect(isMeasure(notMeasured("a", "not_arrived"))).toBe(true);
    expect(isMeasure(refused("a", "unreadable"))).toBe(true);
  });
  it("refuses a measured value without a value", () => {
    expect(isMeasure({ ...measured("a", 1), value: null })).toBe(false);
    const without: Record<string, unknown> = { ...measured("a", 1) };
    delete without.value;
    expect(isMeasure(without)).toBe(false);
  });
  it("refuses a measured value with a reason", () => {
    expect(isMeasure({ ...measured("a", 1), reason: "unknown" })).toBe(false);
  });
  it("refuses an unmeasured value that carries a number (a 0 for nothing)", () => {
    expect(isMeasure({ ...notMeasured("a"), value: 0 })).toBe(false);
    expect(isMeasure({ ...refused("a"), value: 0 })).toBe(false);
  });
  it("refuses an unmeasured value without a reason", () => {
    const without: Record<string, unknown> = { ...notMeasured("a") };
    delete without.reason;
    expect(isMeasure(without)).toBe(false);
    expect(isMeasure({ ...notMeasured("a"), reason: null })).toBe(false);
  });
  it("refuses an empty string value (it would render as a blank cell)", () => {
    expect(isMeasure(measured("a", ""))).toBe(false);
  });
  it("refuses a state, reason or shape the API does not define", () => {
    expect(isMeasure({ ...measured("a", 1), state: "unknown" })).toBe(false);
    expect(isMeasure({ ...notMeasured("a"), reason: "because" })).toBe(false);
    expect(isMeasure({ ...measured("a", 1), source_ids: "src-1" })).toBe(false);
    expect(isMeasure({ ...measured("a", Number.NaN) })).toBe(false);
    expect(isMeasure(null)).toBe(false);
    expect(isMeasure([])).toBe(false);
    expect(isMeasure("measured")).toBe(false);
  });
});

describe("response guards", () => {
  it("accept the fixtures of the generated types", () => {
    expect(isOverview(overview())).toBe(true);
    expect(isCandidates(candidates())).toBe(true);
    expect(isKillSwitch(killSwitch("set"))).toBe(true);
    expect(isRow(row("row-000000000001"))).toBe(true);
  });
  it("accept a null items list (an unreadable list) and refuse a missing one", () => {
    expect(isRowsPage(rowsPage(null))).toBe(true);
    const without: Record<string, unknown> = { ...rowsPage([]) };
    delete without.items;
    expect(isRowsPage(without)).toBe(false);
  });
  it("refuse an answer whose nested measure is dishonest", () => {
    const bad = { ...overview(), profile: { ...measured("profile", "lite", "profile"), value: null } };
    expect(isOverview(bad)).toBe(false);
  });
  it("refuse a row whose provenance is not one of the three", () => {
    expect(isRow({ ...row("row-000000000001"), provenance: "guess" })).toBe(false);
  });
  it("refuse a limit ceiling other than 100", () => {
    expect(isRowsPage({ ...rowsPage([]), max_limit: 500 })).toBe(false);
  });
});
