import { afterEach, describe, expect, it } from "vitest";
import { translate, type Translate } from "../i18n/translate";
import { describeDateTime, formatDateTime } from "./index";

/** The words of an unreadable time are said with `t`: these tests read the English ones. */
const en = ((key, params) => translate("en", key, params)) as Translate;
const ja = ((key, params) => translate("ja", key, params)) as Translate;

/**
 * Y12-S2. The time zone is the browser's, which here is the process's `TZ`: each test sets it for its own run
 * (and `afterEach` puts back the UTC that `setup.ts` pins), so the same instant is checked in Asia/Tokyo, UTC
 * and America/New_York, and around both daylight-saving changes of New York.
 */
const IN_UTC = "UTC";
function inZone(zone: string, run: () => void): void {
  process.env["TZ"] = zone;
  run();
}
afterEach(() => {
  process.env["TZ"] = IN_UTC;
});

const INSTANT = "2026-11-23T07:02:04Z";
const EPOCH = Date.UTC(2026, 10, 23, 7, 2, 4) / 1000;

describe("formatDateTime: the browser's zone", () => {
  it("Asia/Tokyo: 2026-11-23 16:02:04 (JST)", () => {
    inZone("Asia/Tokyo", () => {
      expect(formatDateTime(INSTANT)).toBe("2026-11-23 16:02:04 (JST)");
      expect(formatDateTime(EPOCH)).toBe("2026-11-23 16:02:04 (JST)");
    });
  });

  it("UTC: the zone is the word UTC", () => {
    inZone("UTC", () => {
      expect(formatDateTime(INSTANT)).toBe("2026-11-23 07:02:04 (UTC)");
      expect(formatDateTime(EPOCH)).toBe("2026-11-23 07:02:04 (UTC)");
    });
  });

  it("America/New_York: standard time in November", () => {
    inZone("America/New_York", () => {
      expect(formatDateTime(INSTANT)).toBe("2026-11-23 02:02:04 (EST)");
    });
  });

  it("the date changes with the zone (late evening UTC is the next morning in Tokyo)", () => {
    inZone("Asia/Tokyo", () => {
      expect(formatDateTime("2026-12-31T23:59:59Z")).toBe("2027-01-01 08:59:59 (JST)");
    });
    inZone("America/New_York", () => {
      expect(formatDateTime("2027-01-01T03:00:00Z")).toBe("2026-12-31 22:00:00 (EST)");
    });
  });

  it("New York spring forward 2026-03-08: 01:59:59 EST, one second later 03:00:00 EDT", () => {
    inZone("America/New_York", () => {
      expect(formatDateTime("2026-03-08T06:59:59Z")).toBe("2026-03-08 01:59:59 (EST)");
      expect(formatDateTime("2026-03-08T07:00:00Z")).toBe("2026-03-08 03:00:00 (EDT)");
    });
  });

  it("New York fall back 2026-11-01: 01:59:59 EDT, then 01:00:00 EST (the same wall hour twice, told apart by the zone)", () => {
    inZone("America/New_York", () => {
      expect(formatDateTime("2026-11-01T05:59:59Z")).toBe("2026-11-01 01:59:59 (EDT)");
      expect(formatDateTime("2026-11-01T06:00:00Z")).toBe("2026-11-01 01:00:00 (EST)");
      expect(formatDateTime("2026-11-01T05:30:00Z")).not.toBe(formatDateTime("2026-11-01T06:30:00Z"));
    });
  });

  it("a zone with no letter abbreviation is UTC+hh:mm (with the half hours)", () => {
    inZone("Asia/Kolkata", () => {
      expect(formatDateTime(INSTANT)).toBe("2026-11-23 12:32:04 (UTC+05:30)");
    });
    inZone("America/Sao_Paulo", () => {
      expect(formatDateTime(INSTANT)).toBe("2026-11-23 04:02:04 (UTC-03:00)");
    });
    inZone("Asia/Kathmandu", () => {
      expect(formatDateTime(INSTANT)).toBe("2026-11-23 12:47:04 (UTC+05:45)");
    });
  });

  it("an explicit zone overrides the browser's", () => {
    inZone("UTC", () => {
      expect(formatDateTime(INSTANT, { timeZone: "Asia/Tokyo" })).toBe("2026-11-23 16:02:04 (JST)");
    });
  });

  it("an unknown zone name is invalid, not a time in some other zone", () => {
    expect(formatDateTime(INSTANT, { timeZone: "Mars/Olympus", t: en })).toMatch(/^invalid date/);
  });
});

describe("formatDateTime: what is accepted", () => {
  it("reads an offset in the text and shows the instant in the browser's zone", () => {
    inZone("UTC", () => {
      expect(formatDateTime("2026-11-23T16:02:04+09:00")).toBe("2026-11-23 07:02:04 (UTC)");
      expect(formatDateTime("2026-11-23T16:02:04+0900")).toBe("2026-11-23 07:02:04 (UTC)");
      expect(formatDateTime("2026-11-22T20:32:04-10:30")).toBe("2026-11-23 07:02:04 (UTC)");
    });
  });

  it("cuts fractions of a second (a time is never shown later than it was)", () => {
    inZone("UTC", () => {
      expect(formatDateTime("2026-11-23T07:02:04.987654+00:00")).toBe("2026-11-23 07:02:04 (UTC)");
      expect(formatDateTime(EPOCH + 0.999)).toBe("2026-11-23 07:02:04 (UTC)");
    });
  });

  it("a time with no zone is read as UTC (the ledger writes UTC)", () => {
    inZone("Asia/Tokyo", () => {
      expect(formatDateTime("2026-11-23T07:02:04")).toBe("2026-11-23 16:02:04 (JST)");
      expect(formatDateTime("2026-11-23 07:02:04")).toBe("2026-11-23 16:02:04 (JST)");
    });
  });

  it("epoch seconds as a number or as digits, and a minute without seconds", () => {
    inZone("UTC", () => {
      expect(formatDateTime(String(EPOCH))).toBe("2026-11-23 07:02:04 (UTC)");
      expect(formatDateTime(1_000_000_000)).toBe("2001-09-09 01:46:40 (UTC)");
      expect(formatDateTime("2026-11-23T07:02Z")).toBe("2026-11-23 07:02:00 (UTC)");
    });
  });

  it("a date alone stays a date in every zone: no time is made up and nothing shifts", () => {
    for (const zone of ["Asia/Tokyo", "UTC", "America/New_York", "Pacific/Kiritimati"]) {
      inZone(zone, () => {
        const shown = describeDateTime("2026-11-15");
        expect(shown.text).toBe("2026-11-15");
        expect(shown.kind).toBe("date");
        expect(shown.iso).toBeNull();
      });
    }
  });

  it("a leap day is a day; a day that does not exist is invalid", () => {
    expect(formatDateTime("2028-02-29")).toBe("2028-02-29");
    expect(formatDateTime("2026-02-29", { t: en })).toMatch(/^invalid date/);
    expect(formatDateTime("2100-02-29", { t: en })).toMatch(/^invalid date/);
    expect(formatDateTime("2000-02-29")).toBe("2000-02-29");
  });
});

describe("formatDateTime: a value that cannot be read is said, with the original", () => {
  it.each([
    "not a date",
    "2026-13-45",
    "2026-11-23T25:00:00Z",
    "2026-11-23T07:61:00Z",
    "2026-11-23T07:02:04+25:00",
    "yesterday",
    "23/11/2026",
    "1763881324000000000000",
    "07:02:04",
    "  ",
  ])("%j", (raw) => {
    const shown = describeDateTime(raw, { t: en });
    expect(shown.kind).toBe("invalid");
    expect(shown.text).toContain("invalid date");
    expect(shown.text).toContain(raw.trim() === "" ? "(empty)" : raw);
    expect(shown.raw).toBe(raw);
    expect(shown.text.trim().length).toBeGreaterThan(0);
  });

  it("an empty string, NaN, a negative or an impossible epoch is invalid (never 1970, never blank)", () => {
    for (const value of ["", Number.NaN, -5, Number.POSITIVE_INFINITY, 1e15]) {
      const shown = describeDateTime(value, { t: en });
      expect(shown.kind).toBe("invalid");
      expect(shown.text).not.toContain("1970");
    }
  });

  it("an epoch below a billion seconds (0, a small counter) is not a time: invalid date, never 1970", () => {
    for (const value of [0, 1, 86_399, 999_999_999, "0", "86399", "999999999", "2026"]) {
      const shown = describeDateTime(value, { t: en });
      expect(shown.kind).toBe("invalid");
      expect(shown.text).toBe(`invalid date: ${String(value)}`);
    }
    expect(describeDateTime(1_000_000_000).kind).toBe("datetime");
    expect(describeDateTime("1000000000").kind).toBe("datetime");
  });
});

describe("describeDateTime: what a screen can offer", () => {
  it("gives the instant as ISO UTC for a <time> element and the original for the title", () => {
    inZone("Asia/Tokyo", () => {
      const shown = describeDateTime("2026-11-23T16:02:04+09:00");
      expect(shown.iso).toBe("2026-11-23T07:02:04.000Z");
      expect(shown.raw).toBe("2026-11-23T16:02:04+09:00");
      expect(shown.kind).toBe("datetime");
    });
  });

  it("always has the shape yyyy-mm-dd hh:mm:ss (zone) for a time", () => {
    for (const zone of ["Asia/Tokyo", "UTC", "America/New_York", "Asia/Kolkata", "Europe/London"]) {
      inZone(zone, () => {
        for (const value of [1_000_000_000, 1_500_000_000, EPOCH, 1_900_000_000, 4_000_000_000]) {
          expect(formatDateTime(value)).toMatch(/^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \([A-Za-z+\-0-9:]+\)$/);
        }
      });
    }
  });
});

describe("an unreadable time needs `t`: there is no English that could show in the Japanese screen", () => {
  it("throws without t, says the words in the language of t, and a time that is read needs none", () => {
    expect(() => describeDateTime("soon")).toThrow(/pass \{ t \}/);
    expect(() => formatDateTime("2026-02-29")).toThrow();
    expect(describeDateTime("soon", { t: ja }).text).toBe("不正な日時: soon");
    expect(describeDateTime("  ", { t: ja }).text).toBe("不正な日時: （空）");
    expect(describeDateTime("soon", { t: ja }).raw).toBe("soon");
    // the digits of a good time are the same whatever the language
    expect(formatDateTime(INSTANT)).toBe(formatDateTime(INSTANT, { t: ja }));
  });
});
