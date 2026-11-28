import { describe, expect, it } from "vitest";
import { MAX_TICKS, arrowHead, axisOf, extentOf, fitLabel, hatchSegments, linear, niceTicks, pathOf, pointsOf, squeeze, textWidth } from "./geometry";
import { gapText, isGap, plot as plotIn } from "./types";
import { t } from "./testT";

const plot = (datum: Parameters<typeof plotIn>[0]) => plotIn(datum, t);

describe("geometry: scales and ticks", () => {
  it("linear maps the domain ends to the range ends and the middle to the middle", () => {
    const x = linear([0, 10], [100, 300]);
    expect(x(0)).toBe(100);
    expect(x(10)).toBe(300);
    expect(x(5)).toBe(200);
    expect(linear([10, 0], [0, 100])(2.5)).toBeCloseTo(75);
  });

  it("a flat domain maps to the middle of the range (no division by zero)", () => {
    expect(linear([3, 3], [0, 100])(3)).toBe(50);
    expect(Number.isFinite(linear([0, 0], [0, 100])(0))).toBe(true);
  });

  it("nice ticks cover the data, are evenly spaced and start and end on the bounds", () => {
    for (const [lo, hi] of [[0, 0.83], [0, 1], [-3.2, 7.7], [0.1234, 0.1299], [0, 123456], [-0.5, 0]] as const) {
      const ticks = niceTicks(lo, hi, 4);
      expect(ticks.length).toBeGreaterThanOrEqual(2);
      expect(ticks[0]).toBeLessThanOrEqual(lo);
      expect(ticks[ticks.length - 1]).toBeGreaterThanOrEqual(hi);
      const step = (ticks[1] ?? 0) - (ticks[0] ?? 0);
      ticks.slice(1).forEach((t, i) => {
        expect(t - (ticks[i] ?? 0)).toBeCloseTo(step, 9);
      });
    }
  });

  it("a flat range still gets a scale around the value", () => {
    const ticks = niceTicks(5, 5);
    expect(ticks[0]).toBeLessThan(5);
    expect(ticks[ticks.length - 1]).toBeGreaterThan(5);
  });
});

describe("geometry: labels, hatching, paths", () => {
  it("fitLabel keeps a short label and cuts a long one with an ellipsis that fits the width", () => {
    expect(fitLabel("short", 200)).toEqual({ text: "short", truncated: false });
    const long = "a very long label that cannot fit in a narrow column of the chart".repeat(2);
    const fitted = fitLabel(long, 100);
    expect(fitted.truncated).toBe(true);
    expect(fitted.text.endsWith("…")).toBe(true);
    expect(textWidth(fitted.text)).toBeLessThanOrEqual(100);
    expect(long.startsWith(fitted.text.slice(0, -1).trimEnd())).toBe(true);
  });

  it("fitLabel counts a character that is two UTF-16 units once and never splits it", () => {
    const fitted = fitLabel("😀😀😀😀😀😀😀😀😀😀😀😀", 40);
    expect(fitted.truncated).toBe(true);
    expect(fitted.text).not.toMatch(/[\ud800-\udbff](?![\udc00-\udfff])/);
  });

  it("fitLabel counts CJK and full-width characters as one em, so they are cut where Latin text is not", () => {
    const cjk = "予測モデルの評価結果と比較";
    const latin = "a".repeat(Array.from(cjk).length);
    expect(textWidth(cjk)).toBeCloseTo(Array.from(cjk).length * 12);
    expect(textWidth(latin)).toBeLessThan(textWidth(cjk) * 0.7);
    const fitted = fitLabel(cjk, 100);
    expect(fitted.truncated).toBe(true);
    expect(textWidth(fitted.text)).toBeLessThanOrEqual(100);
    expect(fitLabel(latin, 100).truncated).toBe(false); // the same number of characters fits in Latin
  });

  it("the width estimate is wider for capitals, % and bold, narrower for i, l and spaces, and never zero for a character", () => {
    expect(textWidth("WWWW")).toBeGreaterThan(textWidth("0000"));
    expect(textWidth("0000")).toBeGreaterThan(textWidth("iiii"));
    expect(textWidth("1234", 12, true)).toBeCloseTo(textWidth("1234") * 1.1);
    expect(textWidth("a b")).toBeGreaterThan(textWidth("ab"));
  });

  it("squeeze asks the browser to fit a text only when its estimate does not fit", () => {
    expect(squeeze("12", 12, false, 100)).toEqual({});
    expect(squeeze("1234567890123456", 12, true, 60)).toEqual({ textLength: 60, lengthAdjust: "spacingAndGlyphs" });
  });

  it("extentOf is a loop: it takes 200 000 numbers (a spread would overflow the stack) and none gives null", () => {
    const many = Array.from({ length: 200_000 }, (_, i) => i - 50_000);
    expect(extentOf(many)).toEqual([-50_000, 149_999]);
    expect(extentOf([])).toBeNull();
    expect(extentOf([3])).toEqual([3, 3]);
  });

  it("hatch segments stay inside the rectangle", () => {
    const segs = hatchSegments(10, 20, 26, 16);
    expect(segs.length).toBeGreaterThan(3);
    for (const s of segs) {
      for (const [px, py] of [[s.x1, s.y1], [s.x2, s.y2]] as const) {
        expect(px).toBeGreaterThanOrEqual(10 - 1e-9);
        expect(px).toBeLessThanOrEqual(36 + 1e-9);
        expect(py).toBeGreaterThanOrEqual(20 - 1e-9);
        expect(py).toBeLessThanOrEqual(36 + 1e-9);
      }
    }
  });

  it("pathOf and pointsOf print coordinates and close on request", () => {
    expect(pathOf([[1, 2], [3, 4]])).toBe("M 1 2 L 3 4");
    expect(pathOf([[1, 2], [3, 4]], true)).toBe("M 1 2 L 3 4 Z");
    expect(pathOf([])).toBe("");
    expect(pointsOf([[1, 2], [3, 4]])).toBe("1,2 3,4");
  });

  it("an arrow head has its tip at the target", () => {
    const [tip] = arrowHead(10, 20, 0, 1);
    expect(tip).toEqual([10, 20]);
  });
});

describe("plot: what a datum is drawn as", () => {
  it("a measured number is a point; a measured 0 is a point at 0", () => {
    expect(plot({ kind: "measured", amount: 0 })).toMatchObject({ kind: "point", amount: 0 });
    expect(plot({ kind: "measured", amount: 0.5 })).toMatchObject({ kind: "point", amount: 0.5, interval: null });
  });

  it("not measured and refused are gaps with their words and reason, and carry no number", () => {
    const a = plot({ kind: "not_measured", reason: "not_arrived" });
    const b = plot({ kind: "refused", reason: "integrity_mismatch" });
    expect(isGap(a) && gapText(a, t)).toBe("not measured: not arrived");
    expect(isGap(b) && gapText(b, t)).toBe("refused: integrity mismatch");
    expect(Object.keys(a)).not.toContain("amount");
    expect(Object.keys(b)).not.toContain("amount");
    const c = plot({ kind: "not_measured" });
    expect(isGap(c) && gapText(c, t)).toBe("not measured: no reason given");
  });

  it("a value that is not a finite number is a gap that says so, never a point", () => {
    for (const amount of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      const p = plot({ kind: "measured", amount });
      expect(isGap(p) && gapText(p, t)).toBe("not numeric: not a finite number");
    }
  });

  it("an interval that does not hold its value, or is not finite, is dropped and flagged", () => {
    for (const interval of [{ low: 0.6, high: 0.7 }, { low: 0.5, high: 0.4 }, { low: Number.NaN, high: 1 }]) {
      const p = plot({ kind: "measured", amount: 0.5, interval });
      expect(p).toMatchObject({ kind: "point", interval: null, intervalInvalid: true });
    }
    expect(plot({ kind: "measured", amount: 0.5, interval: { low: 0.4, high: 0.6 } })).toMatchObject({
      interval: { low: 0.4, high: 0.6 },
      intervalInvalid: false,
    });
  });
});

/** What a label says as a number: a plain or scientific decimal. NaN for `<0.001`, `>-0.001` and words. */
const parse = (label: string) => Number(label);

describe("axisOf: tick labels are distinct and truthful", () => {
  it("0.8120 to 0.8125: four ticks that the 3-decimal display would call 0.812, 0.812, 0.812, 0.813 get exact labels", () => {
    const axis = axisOf(0.812, 0.8125);
    expect(axis.ticks).toEqual([0.812, 0.8122, 0.8124, 0.8126]);
    expect(axis.labels).toEqual(["8.12e-1", "8.122e-1", "8.124e-1", "8.126e-1"]);
    expect(new Set(axis.labels).size).toBe(axis.labels.length);
    axis.labels.forEach((label, i) => {
      expect(parse(label)).toBeCloseTo(axis.ticks[i] ?? 0, 12);
    });
  });

  it("0.0002 to 0.0009: no two different ticks are both '<0.001'", () => {
    const axis = axisOf(0.0002, 0.0009);
    expect(axis.labels.some((l) => l.includes("<"))).toBe(false);
    expect(new Set(axis.labels).size).toBe(axis.labels.length);
    axis.labels.forEach((label, i) => {
      expect(parse(label)).toBeCloseTo(axis.ticks[i] ?? 0, 12);
    });
    expect(axis.ticks[0]).toBeLessThanOrEqual(0.0002);
    expect(axis.ticks[axis.ticks.length - 1]).toBeGreaterThanOrEqual(0.0009);
  });

  it("-0.0005 to 0.0005: the ends are -5e-4 and 5e-4, not -0.001 and 0.001", () => {
    const axis = axisOf(-0.0005, 0.0005);
    expect(axis.labels[0]).toBe("-5e-4");
    expect(axis.labels[axis.labels.length - 1]).toBe("5e-4");
    expect(axis.labels).toContain("0");
    expect(axis.labels.map(parse).every(Number.isFinite)).toBe(true);
  });

  it("0 to 0.0004 (bars of 0.0002 and 0.0004): labels are distinct and the axis ends where the labels say", () => {
    const axis = axisOf(0, 0.0004);
    expect(new Set(axis.labels).size).toBe(axis.labels.length);
    expect(axis.labels[0]).toBe("0");
    expect(parse(axis.labels[axis.labels.length - 1] ?? "")).toBeCloseTo(axis.hi, 12);
    expect(axis.hi).toBeGreaterThanOrEqual(0.0004);
    expect(axis.hi).toBeLessThan(0.0006);
  });

  it("an ordinary range keeps the console's number display (a plain 3-decimal label)", () => {
    const axis = axisOf(0, 0.83);
    expect(axis.labels).toEqual(["0", "0.25", "0.5", "0.75", "1"]);
    expect(axisOf(0, 123456).labels.every((l) => /^\d+$/.test(l))).toBe(true);
  });

  it("no label is a plain decimal with four or more fraction digits (the page scan's raw-decimal shape)", () => {
    for (const [lo, hi] of [[0.812, 0.8125], [0.00012, 0.00019], [1.23456, 1.23459], [-0.0003, 0.0003]] as const) {
      for (const label of axisOf(lo, hi).labels) expect(label).not.toMatch(/\d\.\d{4,}(?![\de])/);
    }
  });
});

describe("axisOf: it cannot throw or run away", () => {
  const check = (lo: number, hi: number, covers = true) => {
    const axis = axisOf(lo, hi);
    expect(axis.ticks.length).toBeGreaterThanOrEqual(2);
    expect(axis.ticks.length).toBeLessThanOrEqual(MAX_TICKS);
    expect(axis.labels).toHaveLength(axis.ticks.length);
    axis.ticks.slice(1).forEach((t, i) => {
      expect(t).toBeGreaterThan(axis.ticks[i] ?? Number.POSITIVE_INFINITY);
    });
    expect(axis.ticks.every(Number.isFinite)).toBe(true);
    if (covers) {
      expect(axis.ticks[0]).toBeLessThanOrEqual(lo);
      expect(axis.ticks[axis.ticks.length - 1]).toBeGreaterThanOrEqual(hi);
    }
    expect(new Set(axis.labels).size).toBe(axis.labels.length);
    expect(axis.lo).toBe(axis.ticks[0]);
    expect(axis.hi).toBe(axis.ticks[axis.ticks.length - 1]);
    return axis;
  };

  it("one ulp apart, all equal, zero, huge and negative flat ranges", () => {
    check(0.8123456789012345, 0.8123456789012347);
    check(5, 5);
    check(0, 0);
    check(1e20, 1e20);
    check(-1e20, -1e20);
    check(1e-320, 1e-320);
    check(Number.MAX_VALUE, Number.MAX_VALUE, false); // beyond the largest number there is no tick to cover it: finite ticks, no throw
    check(-7.25, -7.25);
  });

  it("very wide ranges", () => {
    check(-1e300, 1e300);
    check(0, Number.MAX_VALUE, false);
    check(-Number.MAX_VALUE, Number.MAX_VALUE, false);
    check(1e-300, 1e300);
  });

  it("a range that is not finite falls back to 0..1", () => {
    for (const [lo, hi] of [[Number.NaN, 1], [0, Number.POSITIVE_INFINITY], [Number.NEGATIVE_INFINITY, Number.POSITIVE_INFINITY]] as const) {
      const axis = axisOf(lo, hi);
      expect(axis.ticks[0]).toBe(0);
      expect(axis.ticks[axis.ticks.length - 1]).toBe(1);
    }
  });

  it("fuzz: 4000 random ranges (wide, narrow, ulp-close, huge, negative, equal) never throw and keep every property", () => {
    let seed = 20261124;
    const random = () => {
      seed = (seed * 1664525 + 1013904223) % 4294967296;
      return seed / 4294967296;
    };
    const magnitude = () => Math.pow(10, Math.floor(random() * 80) - 40) * (random() < 0.5 ? -1 : 1) * (0.5 + random() * 9);
    for (let i = 0; i < 4000; i += 1) {
      const kind = i % 6;
      const a = magnitude();
      const b = kind === 0 ? a : kind === 1 ? a + Math.abs(a) * 1e-15 : kind === 2 ? a * (1 + random() * 1e-6) : kind === 3 ? -a : kind === 4 ? magnitude() : a + random() * 3;
      const lo = Math.min(a, b);
      const hi = Math.max(a, b);
      check(lo, hi);
    }
  });

  it("the property also holds for narrow ranges around large numbers (labels stay distinct)", () => {
    for (const lo of [123456789, 1e9, 98765.4321, 1e15]) check(lo, lo + 3);
  });
});
