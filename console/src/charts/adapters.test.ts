import { describe, expect, it } from "vitest";
import { measured, notMeasured, refused, row, search, stage } from "../testFixtures";
import {
  NOT_A_NUMBER,
  barItemsOf,
  datumOfMeasure,
  datumOfRow,
  datumWithInterval,
  directionOf,
  flowStagesOf,
  measureOfRow,
  meterItemOfRow,
  stageStatusOf,
  trendPointsOfTrials,
  unitCheck,
} from "./adapters";
import { gapText, isGap, plot } from "./types";
import { t } from "./testT";
import { say } from "./words";

describe("adapters never invent a value", () => {
  it("a measured number is a number, a measured 0 stays 0", () => {
    expect(datumOfMeasure(measured("m", 0.25))).toEqual({ kind: "measured", amount: 0.25 });
    expect(datumOfMeasure(measured("m", 0))).toEqual({ kind: "measured", amount: 0 });
  });

  it("not measured and refused keep their state and the API's reason; their value is never read", () => {
    const nm = datumOfMeasure({ ...notMeasured("m", "immature"), value: 123 });
    const rf = datumOfMeasure({ ...refused("m", "unreadable"), value: 456 });
    expect(nm).toEqual({ kind: "not_measured", reason: "immature" });
    expect(rf).toEqual({ kind: "refused", reason: "unreadable" });
    expect(JSON.stringify([nm, rf])).not.toMatch(/123|456/);
    expect(datumOfMeasure({ ...notMeasured("m"), reason: null })).toEqual({ kind: "not_measured", reason: null });
  });

  it("a measured WORD cannot go on an axis: it is 'not numeric' (it was measured), never 'not measured'", () => {
    const d = datumOfMeasure(measured("verdict", "pass", "status"));
    expect(d).toEqual({ kind: "not_numeric", reason: NOT_A_NUMBER });
    const p = plot(d, t);
    expect(isGap(p) && gapText(p, t)).toBe("not numeric: the value is not a number");
  });

  it("an interval needs the centre and both ends measured; otherwise there is none", () => {
    expect(datumWithInterval(measured("c", 0.5), measured("l", 0.4), measured("h", 0.6))).toEqual({ kind: "measured", amount: 0.5, interval: { low: 0.4, high: 0.6 } });
    for (const [lo, hi] of [[notMeasured("l"), measured("h", 0.6)], [measured("l", 0.4), refused("h")], [measured("l", "x", "word"), measured("h", 0.6)]] as const) {
      expect(datumWithInterval(measured("c", 0.5), lo, hi)).toEqual({ kind: "measured", amount: 0.5 });
    }
    expect(datumWithInterval(notMeasured("c", "not_arrived"), measured("l", 1), measured("h", 2))).toEqual({ kind: "not_measured", reason: "not_arrived" });
  });

  it("a metric the row does not carry is a gap with the reason not_recorded (no default, no 0)", () => {
    const r = row("row-1", { values: [measured("used", 3)] });
    expect(measureOfRow(r, "used")?.metric).toBe("used");
    expect(measureOfRow(r, "limit")).toBeNull();
    expect(datumOfRow(r, "used")).toEqual({ kind: "measured", amount: 3 });
    expect(datumOfRow(r, "limit")).toEqual({ kind: "not_measured", reason: "not_recorded" });
    expect(meterItemOfRow(t, r, { id: "b", label: "Budget", used: "used", limit: "limit", unit: "USD" })).toEqual({
      id: "b",
      label: "Budget",
      used: { kind: "measured", amount: 3 },
      limit: { kind: "not_measured", reason: "not_recorded" },
      unit: "USD",
    });
  });

  it("direction: maximize and minimize are words; anything else is no direction (never a guess)", () => {
    expect(directionOf("maximize")).toBe("higher_is_better");
    expect(directionOf("minimize")).toBe("lower_is_better");
    expect(directionOf(null)).toBeNull();
    expect(directionOf(undefined)).toBeNull();
  });

  it("bars keep their order, their role and their gaps, and carry the shared unit", () => {
    const { items, unit, notDrawn } = barItemsOf(t, [
      { id: "a", label: "A", measure: measured("m", 0.8, "ratio"), role: "candidate" },
      { id: "b", label: "B", measure: notMeasured("m", "not_arrived", "seconds") },
    ]);
    expect(items).toEqual([
      { id: "a", label: "A", datum: { kind: "measured", amount: 0.8 }, role: "candidate" },
      { id: "b", label: "B", datum: { kind: "not_measured", reason: "not_arrived" } },
    ]);
    expect("role" in (items[1] ?? {})).toBe(false);
    expect(unit).toBe("ratio");
    expect(notDrawn).toBeUndefined(); // a gap has no value, so its unit does not count
  });

  it("stages: the API's status one to one (ran stays ran, hit is a cache hit) and the wall time as a datum", () => {
    expect(["pending", "running", "ran", "hit", "failed", "cancelled", "unknown"].map((s) => stageStatusOf(s as Parameters<typeof stageStatusOf>[0]))).toEqual([
      "pending",
      "running",
      "ran",
      "cache_hit",
      "failed",
      "cancelled",
      "unknown",
    ]);
    const flow = flowStagesOf(t, [stage("validate", "hit"), stage("train", "ran"), stage("predict_dev", "pending")]);
    expect(flow.map((s) => [s.id, s.label, s.status])).toEqual([
      ["validate", "validate", "cache_hit"],
      ["train", "train", "ran"],
      ["predict_dev", "predict dev", "pending"],
    ]);
    expect(flow[1]?.seconds).toMatchObject({ kind: "measured" });
    expect(["not_measured", "refused"]).toContain(flow[2]?.seconds?.kind);
  });

  it("trials: one numbering for the x axis, a decision marks the point, a trial that did not complete is a gap with its status", () => {
    const s = search();
    const { points, xName } = trendPointsOfTrials(t, s.trials);
    expect(xName).toBe("study trial");
    expect(points).toHaveLength(s.trials.length);
    points.forEach((p, i) => {
      const t = s.trials[i];
      expect(p.x).toBe(t?.study_trial);
      expect(p.kept).toBe(t?.decision !== null && t?.decision !== undefined);
    });
    expect(new Set(points.map((q) => q.id)).size).toBe(points.length);
    expect(points.some((p) => p.kept === true)).toBe(true);
    const failed = s.trials.findIndex((t) => t.status === "failed");
    // the reason is a message of the catalog (translated where it is shown); in English it reads "trial failed"
    expect(points[failed]?.datum).toEqual({ kind: "not_measured", reason: { key: "charts.reason.trial", params: { status: "failed" }, identifiers: ["status"] } });
    const failedDatum = points[failed]?.datum;
    expect(failedDatum !== undefined && failedDatum.kind !== "measured" && failedDatum.reason !== null && typeof failedDatum.reason === "object" ? say(t, failedDatum.reason) : "").toBe("trial failed");
  });

  it("trials: whether a trial with an unreadable decision or record was kept is unknown, never no", () => {
    const [first, second, third] = search().trials;
    if (first === undefined || second === undefined || third === undefined) throw new Error("no trials");
    const { points } = trendPointsOfTrials(t, [{ ...first, decision: null, decision_unreadable: true }, { ...second, integrity: "unreadable", decision: null }, third]);
    expect(points.map((p) => p.keptUnknown ?? false)).toEqual([true, true, false]);
  });

  it("trials: a trial without a study number puts EVERY trial on the proposal numbering (never a mix)", () => {
    const base = search().trials;
    const mixed = base.map((t, i) => (i === 0 ? { ...t, study_trial: null } : t));
    const { points, xName } = trendPointsOfTrials(t, mixed);
    expect(xName).toBe("proposal");
    expect(points.map((p) => p.x)).toEqual(mixed.map((t) => t.proposal));
  });

  it("trials: pruned, running and cancelled trials are gaps whatever their measure says; a refused one stays refused", () => {
    const base = search().trials[0];
    if (base === undefined) throw new Error("no trial");
    for (const status of ["pruned", "running", "cancelled", "not_recorded"] as const) {
      const { points } = trendPointsOfTrials(t, [{ ...base, status, dev_value: measured("dev_objective_value", 0.9, "dev_metric") }]);
      expect(points[0]?.datum).toEqual({ kind: "not_measured", reason: { key: "charts.reason.trial", params: { status }, identifiers: ["status"] } });
    }
    const { points } = trendPointsOfTrials(t, [{ ...base, status: "failed", dev_value: refused("dev_objective_value", "unreadable", "dev_metric") }]);
    expect(points[0]?.datum).toEqual({ kind: "refused", reason: { key: "charts.reason.trial", params: { status: "failed" }, identifiers: ["status"] } });
  });
});

describe("adapters carry the unit and never mix units on one axis", () => {
  it("the unit of the measures is printed (a count, a version or a pid says nothing)", () => {
    expect(unitCheck(t, [measured("a", 1, "usd"), measured("b", 2, "usd")])).toEqual({ unit: "usd", notDrawn: undefined });
    expect(unitCheck(t, [measured("a", 1, "count"), measured("b", 2, "count")])).toEqual({ unit: undefined, notDrawn: undefined });
    expect(unitCheck(t, [])).toEqual({ unit: undefined, notDrawn: undefined });
  });

  it("different units are refused with a message that names them", () => {
    const check = unitCheck(t, [measured("a", 1, "ratio"), measured("b", 2, "mib")]);
    expect(check.unit).toBeUndefined();
    expect(check.notDrawn).toContain("different units (ratio, mib)");
    expect(barItemsOf(t, [{ id: "a", label: "A", measure: measured("a", 1, "ratio") }, { id: "b", label: "B", measure: measured("b", 2, "seconds") }]).notDrawn).toContain("ratio, seconds");
  });

  it("only measured numbers count: a gap or a word in another unit does not make a conflict", () => {
    expect(unitCheck(t, [measured("a", 1, "ratio"), notMeasured("b", "unknown", "seconds"), measured("c", "word", "status")]).notDrawn).toBeUndefined();
  });

  it("a trend of trials takes the dev value's unit", () => {
    const { unit, notDrawn } = trendPointsOfTrials(t, search().trials);
    expect(unit).toBe("dev metric");
    expect(notDrawn).toBeUndefined();
  });

  it("a meter whose used and limit differ in unit says so (no share), and a stage time in another unit is not seconds", () => {
    const r = row("b", { values: [measured("used", 3, "usd"), measured("limit", 2000, "mib")] });
    const item = meterItemOfRow(t, r, { id: "b", label: "B", used: "used", limit: "limit" });
    expect(item.unitConflict).toBe("used and limit are in different units");
    const ok = meterItemOfRow(t, row("c", { values: [measured("used", 3, "usd"), measured("limit", 5, "usd")] }), { id: "c", label: "C", used: "used", limit: "limit" });
    expect(ok.unitConflict).toBeUndefined();
    expect(ok.unit).toBe("usd");
    const flow = flowStagesOf(t, [stage("train", "ran", { wall_seconds: measured("wall_seconds", 12, "mib") }), stage("split", "ran", { wall_seconds: measured("wall_seconds", 3, "seconds") })]);
    expect(flow[0]?.seconds).toEqual({ kind: "not_numeric", reason: { key: "charts.reason.not_seconds", params: { unit: "mib" }, identifiers: ["unit"] } });
    expect(flow[1]?.seconds).toEqual({ kind: "measured", amount: 3 });
  });
});
