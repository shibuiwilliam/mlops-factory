/**
 * How a time is shown (ADR-0073 decision 5): `yyyy-mm-dd hh:mm:ss (zone)`, for example
 * `2026-11-23 16:02:04 (JST)`, in the BROWSER's time zone.
 *
 * - The input is epoch seconds (a number, or digits as text) or ISO 8601 text. A time with no zone
 *   (`2026-11-23T07:02:04`) is read as UTC, which is what the ledger writes.
 * - A date with no time (`2026-11-15`) stays a date: no time is invented and no zone is applied.
 * - What cannot be read is `invalid date: <the text>` (said with `options.t`, in the language of the screen; with none it throws): never empty, never a guess, never 1970 (an epoch below
 *   a billion seconds, such as 0, is not a time of this system).
 * - The zone is its letter abbreviation when the platform has one (JST, EST, EDT, CET), else `UTC+09:00`;
 *   UTC is `UTC`. Fractions of a second are cut, not rounded, so a time is never shown later than it was.
 * - A duration (seconds, milliseconds) is not a time and does not go through here.
 */

import type { Translate } from "../i18n/translate";

const ISO =
  /^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2})(?:[.,]\d+)?)?\s*(Z|z|[+-]\d{2}(?::?\d{2})?)?)?$/;
const EPOCH_TEXT = /^\d+(?:\.\d+)?$/;
/**
 * Epoch seconds the console accepts: from 2001-09-09 (a billion seconds) to the year 9999. A smaller number is a
 * counter or a 0, not a time of this system: it is "invalid date", never 1970.
 */
const MIN_EPOCH = 1_000_000_000;
const MAX_EPOCH = 253_402_300_799;
/** Locales tried in this order for a letter abbreviation (the platform's own list differs by locale). */
const ABBREVIATION_LOCALES = ["en-US", "en-GB", "ja-JP"] as const;
const LETTERS = /^[A-Z]{2,5}$/;

export interface TimeOptions {
  /** an IANA zone name; the browser's zone when omitted */
  readonly timeZone?: string;
  /**
   * Says the words of a time that cannot be read ("invalid date: ...") in the language of the screen. A time that is read
   * needs none (the digits are the same in every language); one that is not, with no `t`, THROWS: there is no English
   * fallback that could show in the Japanese screen.
   */
  readonly t?: Translate;
}

export interface TimeText {
  readonly text: string;
  /** the original value as text */
  readonly raw: string;
  /** "datetime" (a point in time), "date" (a day only) or "invalid" */
  readonly kind: "datetime" | "date" | "invalid";
  /** the instant as an ISO 8601 UTC text, for a `<time datetime>` attribute; null unless kind is datetime */
  readonly iso: string | null;
}

const pad = (n: number, width = 2): string => String(n).padStart(width, "0");

const DAYS_IN_MONTH = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31] as const;

function validDay(year: number, month: number, day: number): boolean {
  if (month < 1 || month > 12 || day < 1) return false;
  const leap = (year % 4 === 0 && year % 100 !== 0) || year % 400 === 0;
  return day <= (DAYS_IN_MONTH[month - 1] ?? 0) + (month === 2 && leap ? 1 : 0);
}

/** The instant of an ISO 8601 text in epoch seconds (whole), a date-only marker, or null. */
function parseIso(text: string): { seconds: number } | { date: string } | null {
  const m = ISO.exec(text.trim());
  if (m === null) return null;
  const year = Number(m[1]);
  const month = Number(m[2]);
  const day = Number(m[3]);
  if (!validDay(year, month, day)) return null;
  if (m[4] === undefined) return { date: `${m[1] ?? ""}-${m[2] ?? ""}-${m[3] ?? ""}` };
  const hour = Number(m[4]);
  const minute = Number(m[5]);
  const second = m[6] === undefined ? 0 : Number(m[6]);
  if (hour > 23 || minute > 59 || second > 59) return null;
  let offsetMinutes = 0;
  const zone = m[7];
  if (zone !== undefined && zone !== "Z" && zone !== "z") {
    const sign = zone.startsWith("-") ? -1 : 1;
    const digits = zone.slice(1).replace(":", "");
    const oh = Number(digits.slice(0, 2));
    const om = digits.length > 2 ? Number(digits.slice(2, 4)) : 0;
    if (oh > 23 || om > 59) return null;
    offsetMinutes = sign * (oh * 60 + om);
  }
  // `Date.UTC` maps the years 0-99 to 1900-1999, so the year is set separately
  const at = new Date(0);
  at.setUTCFullYear(year, month - 1, day);
  at.setUTCHours(hour, minute, second, 0);
  return { seconds: at.getTime() / 1000 - offsetMinutes * 60 };
}

function browserZone(): string {
  return new Intl.DateTimeFormat().resolvedOptions().timeZone;
}

function wallParts(seconds: number, timeZone: string): { fields: Record<string, number>; offsetMinutes: number } {
  const formatter = new Intl.DateTimeFormat("en-US", {
    timeZone,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hourCycle: "h23",
  });
  const fields: Record<string, number> = {};
  for (const { type, value: digits } of formatter.formatToParts(new Date(seconds * 1000))) {
    if (type !== "literal") fields[type] = Number(digits);
  }
  // some engines write midnight as 24
  const hour = (fields["hour"] ?? 0) % 24;
  fields["hour"] = hour;
  const wall = new Date(0);
  wall.setUTCFullYear(fields["year"] ?? 0, (fields["month"] ?? 1) - 1, fields["day"] ?? 1);
  wall.setUTCHours(hour, fields["minute"] ?? 0, fields["second"] ?? 0, 0);
  return { fields, offsetMinutes: Math.round((wall.getTime() - seconds * 1000) / 60_000) };
}

function abbreviation(seconds: number, timeZone: string): string | null {
  for (const locale of ABBREVIATION_LOCALES) {
    const parts = new Intl.DateTimeFormat(locale, { timeZone, timeZoneName: "short" }).formatToParts(
      new Date(seconds * 1000),
    );
    for (const { type, value: name } of parts) {
      if (type === "timeZoneName" && LETTERS.test(name)) return name;
    }
  }
  return null;
}

function offsetLabel(offsetMinutes: number): string {
  if (offsetMinutes === 0) return "UTC";
  const sign = offsetMinutes < 0 ? "-" : "+";
  const abs = Math.abs(offsetMinutes);
  return `UTC${sign}${pad(Math.floor(abs / 60))}:${pad(abs % 60)}`;
}

/** The zone label for an instant: UTC, a letter abbreviation (JST), or `UTC+hh:mm`. */
export function zoneLabel(seconds: number, timeZone: string, offsetMinutes: number): string {
  if (timeZone === "UTC" || timeZone === "Etc/UTC" || timeZone === "Etc/UCT" || timeZone === "Etc/Zulu") return "UTC";
  return abbreviation(seconds, timeZone) ?? offsetLabel(offsetMinutes);
}

function invalid(raw: string, t: Translate | undefined): TimeText {
  if (t === undefined) throw new Error("a time that cannot be read is said with `t` (pass { t } to describeDateTime/formatDateTime)");
  const shown = raw.trim() === "" ? t("format.time.empty") : raw;
  return { text: t("format.time.invalid", { raw: shown }), raw, kind: "invalid", iso: null };
}

/** The shown text of a time, with what it was read as. See the module comment. */
export function describeDateTime(value: string | number, options: TimeOptions = {}): TimeText {
  const raw = String(value);
  let seconds: number;
  if (typeof value === "number") {
    if (!Number.isFinite(value) || value < MIN_EPOCH || value > MAX_EPOCH) return invalid(raw, options.t);
    seconds = Math.floor(value);
  } else if (EPOCH_TEXT.test(value.trim())) {
    seconds = Math.floor(Number(value.trim()));
    if (seconds < MIN_EPOCH || seconds > MAX_EPOCH) return invalid(raw, options.t);
  } else {
    const parsed = parseIso(value);
    if (parsed === null) return invalid(raw, options.t);
    if ("date" in parsed) return { text: parsed.date, raw, kind: "date", iso: null };
    seconds = parsed.seconds;
  }
  try {
    const timeZone = options.timeZone ?? browserZone();
    const { fields, offsetMinutes } = wallParts(seconds, timeZone);
    const day = `${pad(fields["year"] ?? 0, 4)}-${pad(fields["month"] ?? 0)}-${pad(fields["day"] ?? 0)}`;
    const clock = `${pad(fields["hour"] ?? 0)}:${pad(fields["minute"] ?? 0)}:${pad(fields["second"] ?? 0)}`;
    return {
      text: `${day} ${clock} (${zoneLabel(seconds, timeZone, offsetMinutes)})`,
      raw,
      kind: "datetime",
      iso: new Date(seconds * 1000).toISOString(),
    };
  } catch {
    // an unknown zone name: say so instead of showing a time in a zone nobody chose
    return invalid(raw, options.t);
  }
}

/** `yyyy-mm-dd hh:mm:ss (zone)` for epoch seconds or ISO 8601 text; see the module comment. */
export function formatDateTime(value: string | number, options: TimeOptions = {}): string {
  return describeDateTime(value, options).text;
}
