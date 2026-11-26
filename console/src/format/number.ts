/**
 * How a number is shown (ADR-0073 decision 4). Display only: the API value, a comparison and a threshold
 * stay the raw number; nothing here is ever used to decide anything.
 *
 * - A value with FOUR or more fraction digits is rounded to three decimals, half away from zero, on its
 *   DECIMAL text (the binary `toFixed` rounds 1.0005 down and 8.345 to 8.35 or 8.34 by accident of the
 *   representation; this does not). Trailing zeros of a rounded value are dropped (`0.100` is `0.1`).
 * - Integers, and values with at most three fraction digits, are left exactly as written (ids, versions,
 *   counts and byte counts are integers and are never touched).
 * - A non-zero value that would round to 0 is `<0.001` (`>-0.001` when negative): never a 0 that looks measured.
 * - The exact original is kept next to the shown text (`describeNumber().raw`) so a screen can offer it in a
 *   title or a copy control.
 */

/** A plain decimal: optional sign, digits, optional fraction, optional exponent (what `String(number)` gives). */
const DECIMAL = /^([+-]?)(\d+)(?:\.(\d+))?(?:[eE]([+-]?\d+))?$/;

/** A decimal as plain text: no sign other than `-`, no exponent, nothing else (what a string must be to be rounded). */
const PLAIN_DECIMAL = /^-?\d+(?:\.\d+)?$/;

/** The most digits an exponent may move the decimal point by: beyond this the number is left as written. */
const MAX_SHIFT = 400;

export const FRACTION_DIGITS = 3;

export interface DecimalParts {
  readonly negative: boolean;
  /** digits before the point, no leading zeros except a single "0" */
  readonly int: string;
  /** digits after the point (may be empty) */
  readonly frac: string;
}

/** Split a decimal text (exponent applied) into sign, integer digits and fraction digits; null if it is not one. */
export function parseDecimal(text: string): DecimalParts | null {
  const m = DECIMAL.exec(text.trim());
  if (m === null) return null;
  const negative = m[1] === "-";
  let int = m[2] ?? "";
  let frac = m[3] ?? "";
  const exponent = m[4] === undefined ? 0 : Number(m[4]);
  if (Math.abs(exponent) > MAX_SHIFT) return null;
  if (exponent > 0) {
    const moved = frac.slice(0, exponent).padEnd(exponent, "0");
    int += moved;
    frac = frac.slice(exponent);
  } else if (exponent < 0) {
    const shift = -exponent;
    const padded = int.padStart(shift, "0");
    frac = padded.slice(padded.length - shift) + frac;
    int = padded.slice(0, padded.length - shift);
  }
  int = int.replace(/^0+(?=\d)/, "");
  return { negative, int: int === "" ? "0" : int, frac };
}

/** Add one unit in the last place of a string of decimal digits (carry included). */
function increment(digits: string): string {
  const out = digits.split("");
  let i = out.length - 1;
  while (i >= 0) {
    if (out[i] === "9") {
      out[i] = "0";
      i -= 1;
    } else {
      out[i] = String(Number(out[i]) + 1);
      return out.join("");
    }
  }
  return `1${out.join("")}`;
}

/**
 * Round decimal text to three decimals, half away from zero, working on the digits. The result has no
 * trailing zeros (`0.100` is `0.1`, `2.0004` is `2`). Returns null when the text is not a decimal. The
 * rounded magnitude 0 of a non-zero input is NOT reported as "0" here: see `formatNumber`.
 */
export function roundDecimalText(text: string): { rounded: string; zeroed: boolean } | null {
  const parts = parseDecimal(text);
  if (parts === null) return null;
  const kept = parts.frac.slice(0, FRACTION_DIGITS).padEnd(FRACTION_DIGITS, "0");
  const next = parts.frac.charAt(FRACTION_DIGITS);
  let digits = parts.int + kept;
  if (next !== "" && next >= "5") digits = increment(digits);
  const intPart = digits.slice(0, digits.length - FRACTION_DIGITS).replace(/^0+(?=\d)/, "");
  const fracPart = digits.slice(digits.length - FRACTION_DIGITS).replace(/0+$/, "");
  const magnitude = fracPart === "" ? intPart : `${intPart}.${fracPart}`;
  const zeroed = magnitude === "0";
  const nonZeroInput = /[1-9]/.test(parts.int + parts.frac);
  return { rounded: zeroed ? "0" : `${parts.negative ? "-" : ""}${magnitude}`, zeroed: zeroed && nonZeroInput };
}

export interface NumberText {
  /** what the screen shows */
  readonly text: string;
  /** the exact original (a number's own text, or the string given) */
  readonly raw: string;
  /** true when `text` differs from `raw` (so the raw value should be offered) */
  readonly changed: boolean;
}

/** The text of a JavaScript number, with an exponent expanded when that is a plain small decimal. */
function numberText(value: number): string {
  return String(value);
}

/**
 * The shown text of a number and its exact original. A STRING is rounded only when it is a plain decimal
 * (`0.16569`): text with an exponent or anything else (an id, a digest or hash such as `12e5`, a version such
 * as `1.2.3.4`, a word) is returned unchanged, so a name that merely looks like a number is never altered. NaN
 * and the infinities are unchanged too. (A JavaScript number written with an exponent, `1.5e-7`, is a number,
 * not a name, and is read as the decimal it is.)
 */
export function describeNumber(value: number | string): NumberText {
  const raw = typeof value === "number" ? numberText(value) : value;
  if (typeof value === "number" && !Number.isFinite(value)) return { text: raw, raw, changed: false };
  if (typeof value === "string" && !PLAIN_DECIMAL.test(value)) return { text: raw, raw, changed: false };
  const parts = parseDecimal(raw);
  if (parts === null) return { text: raw, raw, changed: false };
  // fewer than four fraction digits as written (after an exponent is applied): left alone
  if (parts.frac.length <= FRACTION_DIGITS) {
    // a number written with an exponent that is a whole number or a short decimal (1e-3) reads better expanded
    if (/[eE]/.test(raw) && Math.abs(Number(raw)) < 1e21) {
      const text = `${parts.negative ? "-" : ""}${parts.int}${parts.frac === "" ? "" : `.${parts.frac}`}`;
      return { text, raw, changed: text !== raw };
    }
    return { text: raw, raw, changed: false };
  }
  const result = roundDecimalText(raw);
  if (result === null) return { text: raw, raw, changed: false };
  const text = result.zeroed ? (parts.negative ? ">-0.001" : "<0.001") : result.rounded;
  return { text, raw, changed: text !== raw };
}

/**
 * A tuning parameter (a hyperparameter setting, a searched range, a choice): the same display, except that a
 * non-zero value smaller than 0.001 in magnitude is shown by its shortest EXACT text in scientific form
 * (`4e-4`, `1.2345e-4`), because `<0.001` would make a learning rate of 0.0001 and one of 0.0004 look the same.
 * The exact original stays in `raw` as for every number.
 */
export function describeParameter(value: number): NumberText {
  if (Number.isFinite(value) && value !== 0 && Math.abs(value) < 0.001) {
    const raw = numberText(value);
    const text = value.toExponential();
    return { text, raw, changed: text !== raw };
  }
  return describeNumber(value);
}

/** The shown text of a number: see the module comment. */
export function formatNumber(value: number | string): string {
  return describeNumber(value).text;
}
