import { render as renderBare } from "@testing-library/react";
import type { ReactNode } from "react";
import { MemoryRouter } from "react-router";
import { describe, expect, it } from "vitest";
import { I18nProvider } from "../i18n/I18nProvider";
import { MeasureValue } from "../components/MeasureValue";
import { measuredNumber } from "../components/measure";
import { RowsTable } from "../components/RowsTable";
import { TIME_DIMENSION_VALUES, measured, notMeasured, row, timeRow } from "../testFixtures";
import { renderUi } from "../testing";
import { Num, Time } from "./index";

/** The components speak in the language of the screen, so they render inside its provider (English here, with nothing else on the page). */
const render = (ui: ReactNode) =>
  renderBare(
    <MemoryRouter>
      <I18nProvider fallback="en" languages={["en-US"]}>
        {ui}
      </I18nProvider>
    </MemoryRouter>,
  );

describe("Num", () => {
  it("a rounded value keeps the exact value in the title and in data-raw", () => {
    const { container } = render(<Num value={0.16569} />);
    const el = container.querySelector(".num");
    expect(el?.textContent).toBe("0.166");
    expect(el?.getAttribute("title")).toBe("exact value: 0.16569");
    expect(el?.getAttribute("data-raw")).toBe("0.16569");
  });

  it("a value that is not rounded is plain text (no element, no title)", () => {
    const { container } = render(<Num value={42} />);
    expect(container.textContent).toBe("42");
    expect(container.children).toHaveLength(0);
  });

  it("<0.001 also keeps the exact value", () => {
    const { container } = render(<Num value={0.0004} />);
    expect(container.querySelector(".num")?.textContent).toBe("<0.001");
    expect(container.querySelector(".num")?.getAttribute("data-raw")).toBe("0.0004");
  });
});

describe("Num as a tuning parameter", () => {
  it("a tiny value is exact and distinct, with the original in the title", () => {
    const a = render(<Num value={0.0001} parameter />).container.querySelector(".num");
    const b = render(<Num value={0.0004} parameter />).container.querySelector(".num");
    expect(a?.textContent).toBe("1e-4");
    expect(b?.textContent).toBe("4e-4");
    expect(a?.getAttribute("data-raw")).toBe("0.0001");
    expect(b?.getAttribute("title")).toBe("exact value: 0.0004");
  });

  it("a value that is not tiny is the ordinary display", () => {
    expect(render(<Num value={0.0123456} parameter />).container.textContent).toBe("0.012");
  });
});

describe("RowsTable: dimensions", () => {
  it("every time-valued dimension of the backend is shown as a time (with the original in the title)", () => {
    const { container } = render(<RowsTable caption="t" rows={[timeRow("row-0000000000a1")]} />);
    const dims = [...container.querySelectorAll(".dims > div")];
    for (const [name, raw] of Object.entries(TIME_DIMENSION_VALUES)) {
      const entry = dims.find((d) => d.querySelector("dt")?.textContent === name.replaceAll("_", " "));
      expect(entry, name).toBeDefined();
      expect(entry?.querySelector("dd")?.textContent, name).toBe("2026-11-21 07:30:00 (UTC)");
      expect(entry?.querySelector("time")?.getAttribute("title"), name).toBe(`original: ${raw}`);
    }
    expect(container.textContent).not.toMatch(/\d{4}-\d{2}-\d{2}T/);
  });

  it("a time-shaped value is a time under any name; other values stay as they are", () => {
    const { container } = renderUi(
      <RowsTable
        caption="t"
        rows={[row("row-0000000000a2", { dimensions: { odd_name: "2026-11-21T07:30:00Z", case: "anomaly_demo", state: "running" } })]}
      />,
    );
    expect(container.textContent).toContain("odd name2026-11-21 07:30:00 (UTC)");
    expect(container.textContent).toContain("caseanomaly");
    expect(container.textContent).toContain("staterunning");
  });
});

describe("Time", () => {
  it("a numeric 0 is not a time: invalid date, never 1970", () => {
    expect(render(<Time value={0} />).container.textContent).toBe("invalid date: 0");
  });

  it("a time is a <time> element with the instant, and the original in the title", () => {
    const { container } = render(<Time value="2026-11-21T16:30:00+09:00" />);
    const el = container.querySelector("time");
    expect(el?.textContent).toBe("2026-11-21 07:30:00 (UTC)"); // setup.ts pins the zone to UTC
    expect(el?.getAttribute("datetime")).toBe("2026-11-21T07:30:00.000Z");
    expect(el?.getAttribute("title")).toBe("original: 2026-11-21T16:30:00+09:00");
  });

  it("a date stays a date and is not a <time> instant", () => {
    const { container } = render(<Time value="2026-11-15" />);
    expect(container.textContent).toBe("2026-11-15");
    expect(container.querySelector("time")).toBeNull();
  });

  it("an unreadable value says invalid date with the original; a missing one says so", () => {
    expect(render(<Time value="soon" />).container.textContent).toBe("invalid date: soon");
    expect(render(<Time value={null} />).container.textContent).toBe("not recorded");
    expect(render(<Time value="" />).container.textContent).toBe("not recorded");
    expect(render(<Time value={undefined} missing="never" />).container.textContent).toBe("never");
  });
});

describe("MeasureValue: numbers, times and durations", () => {
  const text = (measure: Parameters<typeof MeasureValue>[0]["measure"]) =>
    render(<MeasureValue measure={measure} />).container.querySelector(".measure-value")?.textContent;

  it("rounds a long number for display and keeps its unit", () => {
    expect(text(measured("claude_cost_usd", 0.16569, "usd"))).toBe("0.166 usd");
    expect(text(measured("peak_rss_mib", 301.23456, "mib"))).toBe("301.235 mib");
  });

  it("does not touch a count, a version, a generation, a pid or a byte count", () => {
    expect(text(measured("jobs", 1234567))).toBe("1234567");
    expect(text(measured("registry_version", 3, "version"))).toBe("3");
    expect(text(measured("pid", 4242, "pid"))).toBe("4242");
    expect(text(measured("result_bytes", 512, "bytes"))).toBe("512 bytes");
  });

  it("a measured 0 is shown as 0 and a tiny value is <0.001, never 0", () => {
    expect(text(measured("claude_cost_usd", 0, "usd"))).toBe("0 usd");
    expect(text(measured("claude_cost_usd", 0.0004, "usd"))).toBe("<0.001 usd");
  });

  it("a duration is a number of seconds, not a time", () => {
    expect(text(measured("wall_seconds", 3600, "seconds"))).toBe("3600 seconds");
    expect(text(measured("age", 86400.12345, "s"))).toBe("86400.123 s");
    expect(text(measured("validity_s", 1_763_881_324, "s"))).toBe("1763881324 s");
  });

  it("a value of the unit time is a formatted time; an unreadable one says so", () => {
    expect(text(measured("since", "2026-11-21T07:30:00.123456+00:00", "time"))).toBe("2026-11-21 07:30:00 (UTC)");
    expect(text(measured("since", "garbage", "time"))).toBe("invalid date: garbage");
  });

  it("a value that is not measured shows its reason and no number or time", () => {
    const { container } = render(<MeasureValue measure={notMeasured("since", "not_applicable", "time")} />);
    expect(container.querySelector(".measure-value")).toBeNull();
    expect(container.textContent).toContain("not applicable");
  });

  it("the API value is not changed by the display: a comparison still sees the raw number", () => {
    const measure = measured("claude_cost_usd", 0.16569, "usd");
    text(measure);
    expect(measure.value).toBe(0.16569);
    expect(measuredNumber(measure)).toBe(0.16569);
  });
});
