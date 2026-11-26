/**
 * Geometry of the charts: scales, tick positions, the hatching of a gap, the fit of a label. Everything here
 * works in SVG user units (the charts are `viewBox`-based, so they scale with their box). None of it prints a
 * number a person reads except the axis labels, which come from `formatNumber` (`format/`) or, where that would
 * be untruthful for a narrow range, from the exact scientific text of the tick (`exactLabel`).
 */
import { formatNumber } from "../format";

/** The width of every chart's viewBox. About a phone's width, so the text is not shrunk when the box is 360 px wide. */
export const CHART_WIDTH = 420;
export const FONT = 12;
export const FONT_SMALL = 10.5;

const NARROW = new Set(["i", "l", "j", "t", "f", "r", "I", ".", ",", ":", ";", "'", "|", "!", "(", ")", "[", "]", "/", "\\", "-", "…"]);
const WIDE = new Set(["W", "M", "m", "w", "@", "%"]);

function charEm(code: number, ch: string): number {
  if (
    (code >= 0x1100 && code <= 0x11ff) ||
    (code >= 0x2e80 && code <= 0xa4cf) ||
    (code >= 0xac00 && code <= 0xd7af) ||
    (code >= 0xf900 && code <= 0xfaff) ||
    (code >= 0xfe30 && code <= 0xfe4f) ||
    (code >= 0xff00 && code <= 0xff60) ||
    (code >= 0xffe0 && code <= 0xffe6) ||
    code >= 0x1f000
  ) {
    return 1;
  }
  if (ch === " ") return 0.32;
  if (NARROW.has(ch)) return 0.4;
  if (WIDE.has(ch)) return 0.88;
  if (ch >= "A" && ch <= "Z") return 0.72;
  return 0.62;
}

/**
 * The width of a piece of text in user units, estimated by character class and deliberately a little too wide (a
 * label that is cut or shrunk by this estimate never overflows). A CJK or full-width character, an emoji and a
 * symbol count as 1 em; a capital or `%@MW` as wider than a digit; an `il.,:;|` or a space as narrow. Bold counts
 * 10% wider.
 */
export function textWidth(text: string, fontSize = FONT, bold = false): number {
  let em = 0;
  for (const ch of text) em += charEm(ch.codePointAt(0) ?? 0, ch);
  return em * fontSize * (bold ? 1.1 : 1);
}

export interface Fitted {
  readonly text: string;
  readonly truncated: boolean;
}

/** A label cut to fit `maxWidth` user units, with an ellipsis; the full label stays in the `<title>` and in the table. */
export function fitLabel(label: string, maxWidth: number, fontSize = FONT, bold = false): Fitted {
  if (textWidth(label, fontSize, bold) <= maxWidth) return { text: label, truncated: false };
  const chars = Array.from(label);
  const ellipsis = textWidth("…", fontSize, bold);
  let kept = 0;
  let used = 0;
  while (kept < chars.length - 1) {
    const next = textWidth(chars[kept] ?? "", fontSize, bold);
    if (kept >= 1 && used + next + ellipsis > maxWidth) break;
    used += next;
    kept += 1;
  }
  return { text: `${chars.slice(0, Math.max(1, kept)).join("").trimEnd()}…`, truncated: true };
}

/**
 * A number that must not be cut (a value, a bound) in a box `avail` wide: when its estimated width does not fit, the
 * attributes that make the browser squeeze it to `avail` (`textLength`), so it is never clipped and never runs on.
 */
export function squeeze(
  text: string,
  fontSize: number,
  bold: boolean,
  avail: number,
): { textLength?: number; lengthAdjust?: "spacingAndGlyphs" } {
  return textWidth(text, fontSize, bold) <= avail ? {} : { textLength: avail, lengthAdjust: "spacingAndGlyphs" };
}

/** The extent of a list of numbers by a loop (a spread of 100 000 arguments would overflow the stack); null for none. */
export function extentOf(values: readonly number[]): readonly [number, number] | null {
  if (values.length === 0) return null;
  let lo = Number.POSITIVE_INFINITY;
  let hi = Number.NEGATIVE_INFINITY;
  for (const v of values) {
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return [lo, hi];
}

/** A linear map from a domain to a range. A flat domain maps to the middle of the range. */
export function linear(domain: readonly [number, number], range: readonly [number, number]): (value: number) => number {
  const [d0, d1] = domain;
  const [r0, r1] = range;
  if (d1 === d0) return () => (r0 + r1) / 2;
  return (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);
}

export const MAX_TICKS = 8;

/** The decimal `n` x 10^exp as the nearest number to that decimal (no accumulated rounding). */
function decimal(n: number, exp: number): number {
  return Number(`${n}e${exp}`);
}

/** An axis: ticks (strictly increasing, at most MAX_TICKS; the first and last are the domain's bounds) and a truthful label each. */
export interface Axis {
  readonly ticks: readonly number[];
  readonly labels: readonly string[];
  readonly lo: number;
  readonly hi: number;
}

/**
 * The exact text of the integer `n` x 10^exp in scientific form (`8.122e-1`, `-2.5e-4`, `5e+2`), built from its
 * digits. It is never a plain decimal with four or more fraction digits, so it is not an unrounded long decimal.
 */
function exactLabel(n: number, exp: number): string {
  if (n === 0) return "0";
  const sign = n < 0 ? "-" : "";
  const all = `${Math.abs(n)}`;
  const digits = all.replace(/0+$/, "");
  const point = exp + (all.length - digits.length) + digits.length - 1; // the exponent of the leading digit
  const mantissa = digits.length > 1 ? `${digits.charAt(0)}.${digits.slice(1)}` : digits;
  if (point === 0 && digits.length <= 4) return `${sign}${mantissa}`;
  return `${sign}${mantissa}e${point > 0 ? "+" : ""}${point}`;
}

/**
 * Ticks for [min, max] and labels that say the truth about them. The ticks are the nice multiples (1, 2, 2.5, 5 times
 * a power of ten) of an exact decimal step, at most MAX_TICKS of them by construction (no loop runs over an unbounded
 * range). The labels are the console's number display (3 decimals) when every label is distinct and within half a step
 * of its tick; otherwise (a range narrower than the display precision) every label is the exact scientific text. A flat
 * or ulp-wide range gets a scale around the value, and a range that is not finite gets 0 to 1: never a throw.
 */
export function axisOf(min: number, max: number, count = 4): Axis {
  let lo = Math.min(min, max);
  let hi = Math.max(min, max);
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
    lo = 0;
    hi = 1;
  }
  const scale = Math.max(Math.abs(lo), Math.abs(hi));
  if (hi - lo <= scale * 1e-9) {
    const mid = lo / 2 + hi / 2;
    const half = scale > 0 ? scale * 0.05 : 1;
    lo = mid - half;
    hi = mid + half;
  }
  const raw = hi / count - lo / count;
  let exp = Math.floor(Math.log10(raw));
  const frac = raw / Number(`1e${exp}`);
  if (!Number.isFinite(frac) || !(raw > 0)) return axisOf(0, 1, count);
  let base = frac <= 1 ? 1 : frac <= 2 ? 2 : frac <= 2.5 ? 25 : frac <= 5 ? 5 : 10;
  if (base === 25) exp -= 1;
  if (base === 10) {
    base = 1;
    exp += 1;
  }
  const step = decimal(base, exp);
  let first = Math.floor(lo / step);
  while (decimal(first * base, exp) > lo) first -= 1;
  let last = Math.max(first + 1, Math.ceil(hi / step));
  while (decimal(last * base, exp) < hi) last += 1;
  const stride = Math.max(1, Math.ceil((last - first) / (MAX_TICKS - 1)));
  const spans = Math.ceil((last - first) / stride);
  const ks = Array.from({ length: spans + 1 }, (_, i) => first + i * stride);
  const ticks = ks.map((k) => decimal(k * base, exp));
  if (!ticks.every((t) => Number.isFinite(t))) return axisOf(0, 1, count);
  const half = decimal(stride * base, exp) / 2;
  const shown = ticks.map((t) => formatNumber(t));
  const truthful = new Set(shown).size === shown.length && shown.every((label, i) => Math.abs(Number(label) - (ticks[i] ?? 0)) <= half);
  const labels = truthful ? shown : ks.map((k) => exactLabel(k * base, exp));
  return { ticks, labels, lo: ticks[0] ?? lo, hi: ticks[ticks.length - 1] ?? hi };
}

/** The tick positions of `axisOf`. */
export function niceTicks(min: number, max: number, count = 4): number[] {
  return [...axisOf(min, max, count).ticks];
}

export type Point = readonly [number, number];

/** SVG path data through the points (`M x y L x y ...`), closed with `Z` when asked. */
export function pathOf(points: readonly Point[], close = false): string {
  const parts: (string | number)[] = [];
  points.forEach(([x, y], index) => {
    parts.push(index === 0 ? "M" : "L", x, y);
  });
  if (close && points.length > 0) parts.push("Z");
  return parts.join(" ");
}

/** `x,y x,y ...` for a polygon or polyline. */
export function pointsOf(points: readonly Point[]): string {
  return points.map(([x, y]) => [x, y].join(",")).join(" ");
}

export interface Segment {
  readonly x1: number;
  readonly y1: number;
  readonly x2: number;
  readonly y2: number;
}

/**
 * The diagonal lines that hatch a rectangle (a gap marker): 45-degree lines every `gap` units, each clipped to the
 * rectangle by arithmetic (no `url(#pattern)` or clip path: the charts reference nothing by URL).
 */
export function hatchSegments(x: number, y: number, width: number, height: number, gap = 5): Segment[] {
  const out: Segment[] = [];
  for (let k = gap; k < width + height; k += gap) {
    // the line x + y' = k (in the rectangle's own coordinates), from its top end to its bottom end
    const topX = Math.min(k, width);
    const topY = k - topX;
    const botY = Math.min(k, height);
    const botX = k - botY;
    out.push({ x1: x + topX, y1: y + topY, x2: x + botX, y2: y + botY });
  }
  return out;
}

/** The three points of an arrow head at (x, y) pointing along (dx, dy) (a unit vector), `size` long. */
export function arrowHead(x: number, y: number, dx: number, dy: number, size = 7): Point[] {
  const bx = x - dx * size;
  const by = y - dy * size;
  const half = size * 0.5;
  return [
    [x, y],
    [bx - dy * half, by + dx * half],
    [bx + dy * half, by - dx * half],
  ];
}
