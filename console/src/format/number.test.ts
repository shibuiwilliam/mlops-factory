import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { describeNumber, describeParameter, formatNumber, parseDecimal, roundDecimalText } from "./index";

/**
 * Y12-S1. The expected texts come from three places that do not share code with `number.ts`: the cases of
 * the ADR (written out here), a list produced by Python's `decimal` module (`oracle.json`, regenerated and
 * compared by tests/unit/test_y12_formatting.py), and properties (the shown value is within half a unit of
 * the last shown digit; the display never changes a value of fewer than four fraction digits).
 */
describe("formatNumber: the cases of ADR-0073", () => {
  it.each([
    [0.16569, "0.166"],
    [1.0005, "1.001"], // the binary toFixed(3) gives 1.000 for this value
    [-0.1255, "-0.126"], // half away from zero, not half up
    [0.0004, "<0.001"],
    [-0.0004, ">-0.001"],
    [0.0005, "0.001"],
    [-0.0005, "-0.001"],
    [0.1, "0.1"],
    [0.1234, "0.123"],
    [0.12349, "0.123"],
    [0.12351, "0.124"],
    [2.00004, "2"],
    [1.9996, "2"],
    [9.9996, "10"],
    [99.99951, "100"],
    [0.9996, "1"],
    [123456.78912, "123456.789"],
    [-123456.78962, "-123456.79"],
  ])("%s is shown as %s", (value, shown) => {
    expect(formatNumber(value)).toBe(shown);
  });

  it("drops the trailing zeros of a rounded value", () => {
    expect(formatNumber("0.10001")).toBe("0.1");
    expect(formatNumber("0.1000")).toBe("0.1");
    expect(formatNumber("12.50004")).toBe("12.5");
    expect(formatNumber("7.0000")).toBe("7");
  });

  it.each([0, 1, 42, -7, 1000000, 3, 4096, 9007199254740991])("an integer is unchanged: %s", (value) => {
    expect(formatNumber(value)).toBe(String(value));
    expect(describeNumber(value).changed).toBe(false);
  });

  it.each([0.5, 0.25, 0.125, 12.5, 301.2, -3.5, 0.001, 0.999, 12.345])(
    "a value of at most three fraction digits is unchanged: %s",
    (value) => {
      expect(formatNumber(value)).toBe(String(value));
      expect(describeNumber(value).changed).toBe(false);
    },
  );

  it("a string that is not a decimal is returned as it is (ids, digests, versions, words)", () => {
    for (const text of [
      `sha256:${"a1b2c3d4".repeat(8)}`,
      "job-0123456789abcdef",
      "factory.candidate/v1",
      "1.2.3.4",
      "2026-11-21",
      "v3",
      "no_drift",
      "",
      "0x1f",
      "12,5",
    ]) {
      expect(formatNumber(text)).toBe(text);
    }
  });

  it("NaN and the infinities are not rounded into something else", () => {
    expect(formatNumber(Number.NaN)).toBe("NaN");
    expect(formatNumber(Number.POSITIVE_INFINITY)).toBe("Infinity");
    expect(formatNumber(Number.NEGATIVE_INFINITY)).toBe("-Infinity");
  });

  it("a number written with an exponent is read as the decimal it is", () => {
    expect(formatNumber(1.5e-7)).toBe("<0.001");
    expect(formatNumber(-1.5e-7)).toBe(">-0.001");
    expect(formatNumber(1e-3)).toBe("0.001");
    expect(formatNumber(2.5e-3)).toBe("0.003");
    expect(formatNumber(1e21)).toBe("1e+21");
    expect(formatNumber(123456789012345680000)).toBe("123456789012345680000");
  });

  it("a STRING is rounded only when it is a plain decimal: ids, hashes and exponents are never altered", () => {
    for (const text of ["12e5", "1e-7", "1.23456e2", "3e0", "0e1234", "5E-9", "+1.23456", "1,23456", " 0.16569", "0.16569 ", "abc1.23456"]) {
      expect(formatNumber(text)).toBe(text);
      expect(describeNumber(text).changed).toBe(false);
    }
    expect(formatNumber("0.16569")).toBe("0.166");
    expect(formatNumber("-0.1255")).toBe("-0.126");
  });

  it("zero is zero, and a negative zero is not a signed zero", () => {
    expect(formatNumber(0)).toBe("0");
    expect(formatNumber(-0)).toBe("0");
    expect(formatNumber("-0.0000")).toBe("0");
    expect(formatNumber("0.0000")).toBe("0");
  });
});

describe("describeNumber: the exact original stays reachable", () => {
  it("keeps the raw text when the display is shorter", () => {
    const shown = describeNumber(0.16569);
    expect(shown).toEqual({ text: "0.166", raw: "0.16569", changed: true });
    const tiny = describeNumber(0.0004);
    expect(tiny).toEqual({ text: "<0.001", raw: "0.0004", changed: true });
  });

  it("an unchanged value has nothing to offer: text and raw are the same", () => {
    expect(describeNumber(12.5)).toEqual({ text: "12.5", raw: "12.5", changed: false });
  });

  it("never touches the argument: the display is not an input of anything", () => {
    const original = 0.16569;
    formatNumber(original);
    expect(original).toBe(0.16569);
  });
});

describe("roundDecimalText and parseDecimal", () => {
  it("rounds on the digits and says when a non-zero value became zero", () => {
    expect(roundDecimalText("0.0004")).toEqual({ rounded: "0", zeroed: true });
    expect(roundDecimalText("0.00000")).toEqual({ rounded: "0", zeroed: false });
    expect(roundDecimalText("-0.0004")).toEqual({ rounded: "0", zeroed: true });
    expect(roundDecimalText("-0.1255")).toEqual({ rounded: "-0.126", zeroed: false });
    expect(roundDecimalText("abc")).toBeNull();
  });

  it("applies an exponent to the digits", () => {
    expect(parseDecimal("1.5e-7")).toEqual({ negative: false, int: "0", frac: "00000015" });
    expect(parseDecimal("-2.5e3")).toEqual({ negative: true, int: "2500", frac: "" });
    expect(parseDecimal("12.345e1")).toEqual({ negative: false, int: "123", frac: "45" });
    expect(parseDecimal("1e999")).toBeNull();
  });
});

interface OracleCase {
  readonly input: string;
  readonly expected: string;
}

describe("formatNumber agrees with Python's decimal module on the oracle list", () => {
  const oracle = JSON.parse(readFileSync(join(import.meta.dirname, "oracle.json"), "utf-8")) as {
    readonly cases: readonly OracleCase[];
  };

  it("has enough cases to mean something", () => {
    expect(oracle.cases.length).toBeGreaterThanOrEqual(400);
    expect(oracle.cases.some((c) => c.expected.startsWith("<0.001"))).toBe(true);
    expect(oracle.cases.some((c) => c.expected.startsWith(">-0.001"))).toBe(true);
    expect(oracle.cases.some((c) => c.input === c.expected)).toBe(true);
  });

  it("every case", () => {
    const wrong = oracle.cases
      .filter((c) => formatNumber(c.input) !== c.expected)
      .map((c) => `${c.input}: ${formatNumber(c.input)} (expected ${c.expected})`);
    expect(wrong).toEqual([]);
  });
});

describe("properties of the display", () => {
  // a small deterministic generator (no Math.random: a failure must be reproducible)
  let state = 12345;
  const next = (): number => {
    state = (state * 1103515245 + 12345) % 2147483648;
    return state / 2147483648;
  };

  it("the shown value is within half a unit of the third decimal of the exact one", () => {
    for (let i = 0; i < 500; i += 1) {
      const value = (next() - 0.5) * 2000 * next();
      const { text } = describeNumber(value);
      if (text.startsWith("<") || text.startsWith(">")) {
        expect(Math.abs(value)).toBeLessThan(0.001);
        continue;
      }
      expect(Math.abs(Number(text) - value)).toBeLessThanOrEqual(0.0005 + 1e-9);
      expect(text).not.toMatch(/\.\d{4,}/);
      expect(text).not.toMatch(/\.\d*0$/);
    }
  });

  it("is stable: showing a shown value again changes nothing", () => {
    for (let i = 0; i < 200; i += 1) {
      const once = formatNumber((next() - 0.5) * 100);
      expect(formatNumber(once)).toBe(once);
    }
  });
});

describe("describeParameter: a tuning parameter keeps its tiny values apart", () => {
  it("a tiny non-zero value is its exact scientific text, so 0.0001 and 0.0004 differ", () => {
    expect(describeParameter(0.0001)).toEqual({ text: "1e-4", raw: "0.0001", changed: true });
    expect(describeParameter(0.0004)).toEqual({ text: "4e-4", raw: "0.0004", changed: true });
    expect(describeParameter(0.00012345).text).toBe("1.2345e-4");
    expect(describeParameter(-0.00012345).text).toBe("-1.2345e-4");
    expect(describeParameter(1.5e-7).text).toBe("1.5e-7");
    expect(new Set([0.0001, 0.0004, 0.0009].map((v) => describeParameter(v).text)).size).toBe(3);
  });

  it("everything else is the ordinary display", () => {
    for (const value of [0, 0.001, 0.0123456, 0.98765432, 100, -3.14159265]) {
      expect(describeParameter(value)).toEqual(describeNumber(value));
    }
  });
});
