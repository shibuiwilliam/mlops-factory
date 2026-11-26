import { fireEvent, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { renderUi } from "../testing";
import { BarCompare, MAX_VERTICAL, type BarItem } from "./index";
import { textWidth } from "./geometry";

const m = (amount: number, low?: number, high?: number): BarItem["datum"] => ({
  kind: "measured",
  amount,
  ...(low === undefined || high === undefined ? {} : { interval: { low, high } }),
});

function attr(el: Element | null, name: string): number {
  if (el === null) throw new Error(`no element for ${name}`);
  return Number(el.getAttribute(name));
}

describe("BarCompare geometry (computed from the drawing, not from the implementation's constants)", () => {
  const items: BarItem[] = [
    { id: "a", label: "A", datum: m(0.5, 0.4, 0.6) },
    { id: "b", label: "B", datum: m(0.8) },
  ];

  it("a bar starts at the zero line and its length is proportional to its value", () => {
    const { container } = renderUi(<BarCompare title="t" term="concept.search" direction="higher_is_better" axisName="ap" items={items} />);
    const zero = attr(container.querySelector(".chart-zero"), "x1");
    const a = container.querySelector("[data-bar='a']");
    const b = container.querySelector("[data-bar='b']");
    expect(attr(a, "x")).toBeCloseTo(zero);
    expect(attr(b, "x")).toBeCloseTo(zero);
    const scale = attr(a, "width") / 0.5; // units per 1.0 of value
    expect(attr(b, "width")).toBeCloseTo(0.8 * scale);
    expect(scale).toBeGreaterThan(50);
  });

  it("the whisker runs from the low to the high end of the interval on the same scale as the bar", () => {
    const { container } = renderUi(<BarCompare title="t" term="concept.search" direction="higher_is_better" axisName="ap" items={items} />);
    const zero = attr(container.querySelector(".chart-zero"), "x1");
    const scale = attr(container.querySelector("[data-bar='a']"), "width") / 0.5;
    const line = container.querySelector("[data-whisker-line='a']");
    expect(attr(line, "x1")).toBeCloseTo(zero + 0.4 * scale);
    expect(attr(line, "x2")).toBeCloseTo(zero + 0.6 * scale);
    // the value (0.5) lies between the whisker's ends, and the whisker has two caps
    const caps = container.querySelectorAll("[data-whisker='a'] line");
    expect(caps).toHaveLength(3);
    expect(attr(caps[1] ?? null, "x1")).toBeCloseTo(attr(line, "x1"));
    expect(attr(caps[2] ?? null, "x1")).toBeCloseTo(attr(line, "x2"));
    // a bar without an interval has no whisker
    expect(container.querySelector("[data-whisker='b']")).toBeNull();
  });

  it("the reference line sits at its value on the same scale", () => {
    const { container } = renderUi(
      <BarCompare title="t" term="concept.search" direction="higher_is_better" axisName="ap" items={items} reference={{ label: "baseline", amount: 0.65 }} />,
    );
    const zero = attr(container.querySelector(".chart-zero"), "x1");
    const scale = attr(container.querySelector("[data-bar='a']"), "width") / 0.5;
    expect(attr(container.querySelector(".chart-reference"), "x1")).toBeCloseTo(zero + 0.65 * scale);
    expect(container.querySelector("[data-reference] title")?.textContent).toContain("baseline: 0.65");
  });

  it("a measured 0 is a real zero: no gap mark, a zero-length bar and a printed 0", () => {
    const { container } = renderUi(
      <BarCompare title="t" term="concept.search" direction="lower_is_better" axisName="errors" items={[{ id: "z", label: "Z", datum: m(0) }, { id: "o", label: "O", datum: m(2) }]} />,
    );
    expect(attr(container.querySelector("[data-bar='z']"), "width")).toBe(0);
    expect(container.querySelector("[data-chart-value='z']")?.textContent).toBe("0");
    expect(container.querySelector("[data-gap-mark]")).toBeNull();
    expect(container.querySelectorAll(".chart-tick")).toHaveLength(2); // a tick at the end of each bar: the zero is visible
  });

  it("a negative value is a bar to the left of the zero line", () => {
    const { container } = renderUi(
      <BarCompare title="t" term="concept.search" direction={null} axisName="delta" items={[{ id: "n", label: "N", datum: m(-1) }, { id: "p", label: "P", datum: m(1) }]} />,
    );
    const zero = attr(container.querySelector(".chart-zero"), "x1");
    const n = container.querySelector("[data-bar='n']");
    expect(attr(n, "x") + attr(n, "width")).toBeCloseTo(zero);
    expect(attr(container.querySelector("[data-bar='p']"), "x")).toBeCloseTo(zero);
  });

  it("an interval that does not contain its value is not drawn, and the table says why", () => {
    const { container } = renderUi(
      <BarCompare title="t" term="concept.search" direction={null} axisName="x" items={[{ id: "w", label: "W", datum: m(0.5, 0.6, 0.7) }]} />,
    );
    expect(container.querySelector("[data-whisker]")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(container.querySelector("table")?.textContent).toContain("interval not valid, not drawn");
  });
});

describe("BarCompare words and gaps", () => {
  it("a measured value that is not a number is a 'not numeric' gap (it was measured), never 'not measured', never a bar", () => {
    const { container } = renderUi(
      <BarCompare title="t" term="concept.search" direction={null} axisName="x" items={[{ id: "w", label: "W", datum: { kind: "not_numeric", reason: "the value is not a number" } }, { id: "ok", label: "OK", datum: m(1) }]} />,
    );
    expect(container.querySelector("[data-bar='w']")).toBeNull();
    expect(container.querySelector("[data-gap-word='w']")?.textContent).toBe("not numeric");
    expect(container.querySelector("[data-chart-gaps]")?.textContent).toContain("W: not numeric, the value is not a number");
    expect(container.querySelector("[data-bar-row='w']")?.textContent).not.toContain("not measured");
    expect(container.querySelector("[data-chart-gaps]")?.textContent).not.toContain("not measured");
  });

  it("says which way better lies, in words, and says nothing when no direction applies", () => {
    const { container } = renderUi(<BarCompare title="t" term="concept.search" direction="lower_is_better" axisName="x" items={[{ id: "a", label: "A", datum: m(1) }]} />);
    expect(container.querySelector(".chart-direction")?.textContent).toBe("Lower is better.");
    expect(container.querySelector("desc")?.textContent).toContain("Lower is better.");
    const other = renderUi(<BarCompare title="t2" term="concept.search" direction={null} axisName="x" items={[{ id: "a", label: "A", datum: m(1) }]} />);
    expect(other.container.querySelector(".chart-direction")).toBeNull();
  });

  it("a gap has no bar, a hatched marker and its words (not measured / refused) with the reason", () => {
    const { container } = renderUi(
      <BarCompare
        title="t"
        term="concept.search"
        direction="higher_is_better"
        axisName="x"
        items={[
          { id: "g1", label: "G1", datum: { kind: "not_measured", reason: "immature" } },
          { id: "g2", label: "G2", datum: { kind: "refused", reason: "unreadable" } },
          { id: "ok", label: "OK", datum: m(1) },
        ]}
      />,
    );
    expect(container.querySelector("[data-bar='g1']")).toBeNull();
    expect(container.querySelector("[data-bar='g2']")).toBeNull();
    expect(container.querySelectorAll("[data-gap-mark]")).toHaveLength(2);
    expect(container.querySelector("[data-gap-word='g1']")?.textContent).toBe("not measured");
    expect(container.querySelector("[data-gap-word='g2']")?.textContent).toBe("refused");
    const gaps = container.querySelector("[data-chart-gaps]")?.textContent ?? "";
    expect(gaps).toContain("G1: not measured, immature");
    expect(gaps).toContain("G2: refused, unreadable");
    // the axis is not stretched by a missing value: it covers only the measured one
    expect(container.querySelector("desc")?.textContent).toContain("2 not drawn as a bar");
  });

  it("only gaps: no bar, no number and NO axis (a scale would be invented), and the chart says so", () => {
    const { container } = renderUi(
      <BarCompare title="t" term="concept.search" direction={null} axisName="x" items={[{ id: "g", label: "G", datum: { kind: "refused" } }]} />,
    );
    expect(container.querySelector("rect.chart-bar")).toBeNull();
    expect(container.querySelector("[data-chart-value]")).toBeNull();
    expect(container.querySelector("[data-gap-word='g']")?.textContent).toBe("refused");
    expect(container.querySelector(".chart-grid, .chart-zero, [data-tick], [data-axis-name]")).toBeNull();
    expect(container.querySelector("[data-chart-allgaps]")?.textContent).toContain("no axis is drawn");
    expect(container.querySelector("desc")?.textContent).toContain("No axis is drawn");
    expect(container.querySelector("desc")?.textContent).not.toContain("axis runs");
  });

  it("a baseline is an outlined dashed bar, a candidate a solid one, and the key and table say it in words", () => {
    const { container } = renderUi(
      <BarCompare
        title="t"
        term="concept.search"
        direction="higher_is_better"
        axisName="x"
        items={[{ id: "c", label: "C", datum: m(1), role: "candidate" }, { id: "b", label: "B", datum: m(0.9), role: "baseline" }]}
      />,
    );
    expect(container.querySelector("[data-bar='c']")?.getAttribute("class")).toContain("chart-bar-candidate");
    expect(container.querySelector("[data-bar='b']")?.getAttribute("class")).toContain("chart-bar-baseline");
    expect(container.querySelector("[data-chart-key]")?.textContent).toContain("solid bar: candidate");
    expect(container.querySelector("[data-chart-key]")?.textContent).toContain("outlined dashed bar: baseline");
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(Array.from(container.querySelectorAll("tbody tr")).map((r) => r.querySelectorAll("td")[0]?.textContent)).toEqual(["candidate", "baseline"]);
  });
});

describe("BarCompare marks a dev value selected by a search as optimistic", () => {
  const base = { title: "dev", term: "concept.search" as const, direction: "higher_is_better" as const, axisName: "dev objective", items: [{ id: "a", label: "A", datum: m(0.9) }] };

  it("shows the explanation, the tag inside the picture, the description, and the chip of the glossary entry", () => {
    const { container } = renderUi(<BarCompare {...base} optimistic />);
    expect(container.querySelector("[data-optimistic]")?.textContent).toContain("Optimistic");
    expect(container.querySelector("[data-optimistic]")?.textContent).toContain("not an acceptance result");
    expect(container.querySelector("[data-optimistic-tag]")?.textContent).toContain("optimistic dev values");
    expect(container.querySelector("desc")?.textContent).toContain("Optimistic");
    expect(container.querySelector("[data-optimistic] [data-info-chip='concept.optimistic_dev_value']")).not.toBeNull();
    // the tag does not collide with the plot: the drawing is moved down by the room the tag takes
    expect(container.querySelector("svg > g")?.getAttribute("transform")).toBe("translate(0 18)");
  });

  it("shows none of it when the values are not selected dev values", () => {
    const { container } = renderUi(<BarCompare {...base} />);
    expect(container.querySelector("[data-optimistic], [data-optimistic-tag]")).toBeNull();
    expect(container.querySelector("desc")?.textContent).not.toContain("ptimistic");
    expect(container.querySelector("svg > g")?.getAttribute("transform")).toBe("translate(0 0)");
  });

  it("keeps the note in the table view too", () => {
    const { container } = renderUi(<BarCompare {...base} optimistic />);
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(container.querySelector("[data-optimistic]")).not.toBeNull();
  });
});

describe("BarCompare layout", () => {
  it("a vertical chart with more bars than fit side by side is drawn horizontally, and says so", () => {
    const many = Array.from({ length: MAX_VERTICAL + 1 }, (_, i): BarItem => ({ id: `i${i}`, label: `item ${i}`, datum: m(i + 1) }));
    const { container } = renderUi(<BarCompare title="t" term="concept.search" direction={null} axisName="x" orientation="vertical" items={many} />);
    expect(container.querySelector("[data-orientation]")?.getAttribute("data-orientation")).toBe("horizontal");
    expect(container.querySelector("desc")?.textContent).toContain("Drawn horizontally");
    const few = renderUi(<BarCompare title="t2" term="concept.search" direction={null} axisName="x" orientation="vertical" items={many.slice(0, MAX_VERTICAL)} />);
    expect(few.container.querySelector("[data-orientation]")?.getAttribute("data-orientation")).toBe("vertical");
  });

  it("a vertical bar grows upward from the zero line", () => {
    const { container } = renderUi(
      <BarCompare title="t" term="concept.search" direction={null} axisName="x" orientation="vertical" items={[{ id: "a", label: "A", datum: m(2) }, { id: "b", label: "B", datum: m(1) }]} />,
    );
    const zeroY = attr(container.querySelector(".chart-zero"), "y1");
    const a = container.querySelector("[data-bar='a']");
    const b = container.querySelector("[data-bar='b']");
    expect(attr(a, "y") + attr(a, "height")).toBeCloseTo(zeroY);
    expect(attr(b, "y") + attr(b, "height")).toBeCloseTo(zeroY);
    expect(attr(a, "height")).toBeCloseTo(2 * attr(b, "height"));
  });

  it("a long label is cut with an ellipsis, whole in its title and in the table", () => {
    const long = "very long label ".repeat(8).trim();
    const { container } = renderUi(<BarCompare title="t" term="concept.search" direction={null} axisName="x" items={[{ id: "a", label: long, datum: m(1) }]} />);
    const label = container.querySelector("[data-label-id='a']");
    expect(label?.textContent).toContain("…");
    expect(label?.querySelector("title")?.textContent).toBe(long);
    const shown = Array.from(label?.childNodes ?? [])
      .filter((n) => n.nodeType === Node.TEXT_NODE)
      .map((n) => n.textContent)
      .join("")
      .trim();
    expect(shown.endsWith("…")).toBe(true);
    expect(shown.length).toBeLessThan(long.length / 2);
    // its estimated width ends before the plot starts, so it cannot run into the bars (at any box width: the box scales)
    expect(Number(label?.getAttribute("x")) + textWidth(shown)).toBeLessThanOrEqual(118);
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(container.querySelector("tbody th")?.textContent).toBe(long);
  });

  it("a label with markup is text", () => {
    const hostile = '<img src=x onerror="alert(1)"><script>alert(2)</script>';
    const { container } = renderUi(<BarCompare title="t" term="concept.search" direction={null} axisName="x" items={[{ id: "a", label: hostile, datum: m(1) }]} />);
    expect(container.querySelector("img, script")).toBeNull();
    expect(container.querySelector("[data-label-id='a']")?.textContent).toContain("<img");
  });
});

const ticksOf = (c: Element) => Array.from(c.querySelectorAll("[data-tick]"));
const ownText = (el: Element) =>
  Array.from(el.childNodes)
    .filter((n) => n.nodeType === Node.TEXT_NODE || (n as Element).tagName.toLowerCase() === "tspan")
    .map((n) => n.textContent)
    .join("")
    .trim();

describe("BarCompare axis labels say where the ticks are", () => {
  const view = (items: BarItem[], extra: Partial<Parameters<typeof BarCompare>[0]> = {}) =>
    renderUi(<BarCompare title="t" term="concept.search" direction={null} axisName="x" items={items} {...extra} />);

  it("two small bars (0.0002 and 0.0004): the labels are distinct, and each tick is where its label says on the bars' own scale", () => {
    const { container } = view([{ id: "a", label: "A", datum: m(0.0002) }, { id: "b", label: "B", datum: m(0.0004) }]);
    const labels = ticksOf(container).map((t) => ownText(t));
    expect(new Set(labels).size).toBe(labels.length);
    expect(labels.some((l) => l.includes("<"))).toBe(false);
    const zero = attr(container.querySelector(".chart-zero"), "x1");
    const scale = attr(container.querySelector("[data-bar='b']"), "width") / 0.0004;
    const lines = Array.from(container.querySelectorAll(".chart-grid"));
    ticksOf(container).forEach((t, i) => {
      expect(Number.isFinite(Number(ownText(t)))).toBe(true);
      expect(attr(lines[i] ?? null, "x1")).toBeCloseTo(zero + Number(ownText(t)) * scale, 6);
    });
    // the description states the true range: the first and the last tick label
    expect(container.querySelector("desc")?.textContent).toContain(`The axis runs from ${labels[0] ?? ""} to ${labels[labels.length - 1] ?? ""}.`);
    expect(container.querySelector("desc")?.textContent).not.toContain("0.001");
  });

  it("bars of -0.0005 and 0.0005: the end labels are -5e-4 and 5e-4 and sit at the bars' ends", () => {
    const { container } = view([{ id: "a", label: "A", datum: m(-0.0005) }, { id: "b", label: "B", datum: m(0.0005) }]);
    const labels = ticksOf(container).map((t) => ownText(t));
    expect(labels[0]).toBe("-5e-4");
    expect(labels[labels.length - 1]).toBe("5e-4");
    const zero = attr(container.querySelector(".chart-zero"), "x1");
    const b = container.querySelector("[data-bar='b']");
    const lines = Array.from(container.querySelectorAll(".chart-grid"));
    expect(attr(lines[lines.length - 1] ?? null, "x1")).toBeCloseTo(zero + attr(b, "width"), 6);
  });

  it("vertical bars: the same labels, at the right heights", () => {
    const { container } = view([{ id: "a", label: "A", datum: m(0.0002) }, { id: "b", label: "B", datum: m(0.0004) }], { orientation: "vertical" });
    const labels = ticksOf(container).map((t) => ownText(t));
    expect(new Set(labels).size).toBe(labels.length);
    const zeroY = attr(container.querySelector(".chart-zero"), "y1");
    const scale = attr(container.querySelector("[data-bar='b']"), "height") / 0.0004;
    const lines = Array.from(container.querySelectorAll(".chart-grid"));
    ticksOf(container).forEach((t, i) => {
      expect(attr(lines[i] ?? null, "y1")).toBeCloseTo(zeroY - Number(ownText(t)) * scale, 6);
    });
  });

  it("the unit is in the table header, the description and under the axis; the axis name is printed", () => {
    const { container } = view([{ id: "a", label: "A", datum: m(2) }], { axisName: "run time", unit: "seconds" });
    expect(container.querySelector("desc")?.textContent).toContain("bar chart of run time, in seconds");
    expect(container.querySelector("[data-axis-name]")?.textContent).toBe("run time (seconds)");
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(container.querySelector("thead")?.textContent).toContain("Value (run time, seconds)");
  });

  it("a chart that cannot be drawn truthfully (units) says why and draws nothing", () => {
    const { container } = view([{ id: "a", label: "A", datum: m(2) }], { notDrawn: "the values have different units (ratio, mib)" });
    expect(container.querySelector("[data-chart-not-drawn]")?.textContent).toBe("Not drawn: the values have different units (ratio, mib)");
    expect(container.querySelector("rect.chart-bar, [data-tick]")).toBeNull();
    expect(container.querySelector("desc")?.textContent).toContain("not drawn");
    expect(container.querySelector("button.chart-toggle")).toBeNull();
  });
});

describe("BarCompare text always fits its place", () => {
  const view = (items: BarItem[], extra: Partial<Parameters<typeof BarCompare>[0]> = {}) =>
    renderUi(<BarCompare title="t" term="concept.search" direction={null} axisName="x" items={items} {...extra} />);
  const WIDTH = 420;

  /** the right edge the browser will draw a text to, by the same estimate the component used (squeezed texts end at their textLength) */
  const rightEdge = (t: Element, bold: boolean, size: number) => {
    const x = attr(t, "x");
    const squeezed = t.getAttribute("textLength");
    const own = ownText(t);
    return x + (squeezed === null ? textWidth(own, size, bold) : Number(squeezed));
  };

  it.each([
    ["signed", m(-0.123, -0.5, 12.456)],
    ["large", m(1234.5, 1234.5, 98765.4)],
    ["huge", m(123456789012, 123456789012, 987654321098)],
    ["tiny", m(0.00012345, 0.0001, 0.0002)],
  ])("%s values and their interval stay inside the viewBox, right of every bar, and are never cut", (_name, datum) => {
    const { container } = view([{ id: "a", label: "A", datum }, { id: "b", label: "B", datum: m(1) }]);
    for (const t of container.querySelectorAll("[data-chart-value]")) {
      const row = t.closest("[data-bar-row]");
      const valueText = t.tagName.toLowerCase() === "tspan" ? t.closest("text") : t;
      expect(valueText).not.toBeNull();
      if (valueText === null) continue;
      expect(rightEdge(valueText, valueText.getAttribute("class")?.includes("chart-value ") === true || valueText.getAttribute("class") === "chart-value", valueText.getAttribute("class")?.includes("small") === true ? 10.5 : 12)).toBeLessThanOrEqual(WIDTH);
      // it starts to the right of the bar, the whisker and the plot
      const x = attr(valueText, "x");
      for (const r of row?.querySelectorAll("rect") ?? []) expect(attr(r, "x") + attr(r, "width")).toBeLessThanOrEqual(x);
      for (const l of row?.querySelectorAll(".chart-whisker line") ?? []) expect(Math.max(attr(l, "x1"), attr(l, "x2"))).toBeLessThanOrEqual(x);
    }
    // the text of the value and of its interval is complete (nothing is cut off with an ellipsis)
    const texts = Array.from(container.querySelectorAll("[data-bar-row='a'] text")).map((t) => ownText(t));
    expect(texts.some((s) => s.includes("…"))).toBe(false);
    expect(texts.some((s) => s.startsWith("95% CI"))).toBe(true);
  });

  it("a long number makes the value column wider and the plot narrower (the longest text fits, not a fixed 116 units)", () => {
    const narrow = view([{ id: "a", label: "A", datum: m(1, 0.5, 1.5) }]).container;
    const wide = view([{ id: "a", label: "A", datum: m(1234.5, 1234.5, 98765.4) }]).container;
    const valueX = (c: Element) => attr(c.querySelector("[data-chart-value='a']")?.closest("text") ?? null, "x");
    expect(valueX(wide)).toBeLessThan(valueX(narrow));
    expect(valueX(wide)).toBeGreaterThan(200); // the plot keeps a usable width
  });

  it("a value that is longer than any room is squeezed to it by textLength, never run off the box", () => {
    const { container } = view([{ id: "a", label: "A", datum: m(1e20, 1e19, 9.9e20) }]);
    const edge = (el: Element | null | undefined, size: number, bold: boolean): number => {
      if (el === null || el === undefined) throw new Error("no text");
      const squeezed = el.getAttribute("textLength");
      return attr(el, "x") + (squeezed === null ? textWidth(ownText(el), size, bold) : Number(squeezed));
    };
    const value = container.querySelector("[data-chart-value='a']");
    expect(edge(value, 12, true)).toBeLessThanOrEqual(WIDTH);
    const ci = Array.from(container.querySelectorAll("text")).find((e) => ownText(e).startsWith("95% CI"));
    expect(ci?.getAttribute("textLength")).not.toBeNull();
    expect(edge(ci, 10.5, false)).toBeLessThanOrEqual(WIDTH);
  });

  it("vertical: a long value is printed small (or squeezed) inside its own band, not into its neighbour", () => {
    const items: BarItem[] = ["a", "b", "c", "d", "e", "f"].map((id, i) => ({ id, label: id, datum: m(12345.678 * (i + 1)) }));
    const { container } = view(items, { orientation: "vertical" });
    const band = (WIDTH - 8 - 46) / 6;
    for (const id of ["a", "b", "c", "d", "e", "f"]) {
      const t = container.querySelector(`[data-chart-value='${id}']`);
      const centre = attr(t, "x");
      const own = ownText(t as Element);
      const bold = t?.getAttribute("class") === "chart-value";
      const width = t?.getAttribute("textLength") === null ? textWidth(own, bold ? 12 : 10.5, bold) : Number(t?.getAttribute("textLength"));
      expect(width).toBeLessThanOrEqual(band - 2 + 1e-9);
      expect(centre - width / 2).toBeGreaterThanOrEqual(46);
      expect(centre + width / 2).toBeLessThanOrEqual(WIDTH);
    }
  });

  it("a gap marker stays inside the plot even when every measured value is negative (zero is at the right edge)", () => {
    const { container } = view([{ id: "n", label: "N", datum: m(-5) }, { id: "g", label: "G", datum: { kind: "not_measured" } }]);
    const hatch = container.querySelector("[data-bar-row='g'] .chart-gap-box");
    const valueX = attr(container.querySelector("[data-gap-word='g']"), "x");
    expect(attr(hatch, "x") + attr(hatch, "width")).toBeLessThanOrEqual(valueX - 8 + 1e-9);
    expect(attr(hatch, "x")).toBeGreaterThanOrEqual(118);
  });

  it("CJK labels are cut by their real width (a Latin label of the same length is not)", () => {
    const cjk = "予測モデルの評価結果と比較対象の一覧表";
    const { container } = view([{ id: "a", label: cjk, datum: m(1) }]);
    const label = container.querySelector("[data-label-id='a']");
    const shownText = ownText(label as Element);
    expect(shownText.endsWith("…")).toBe(true);
    expect(attr(label, "x") + textWidth(shownText)).toBeLessThanOrEqual(118);
    // an independent bound: a CJK character is one em (12 units), so at most 9 of them (ellipsis included) fit in the 108 units of the column
    expect(Array.from(shownText).length).toBeLessThanOrEqual(9);
    expect(label?.querySelector("title")?.textContent).toBe(cjk);
  });
});

describe("BarCompare says when an interval is not drawn", () => {
  const bad = (id: string): BarItem => ({ id, label: `L${id}`, datum: m(0.5, 0.6, 0.7) });

  it("horizontal: a visible note in the picture, a listed line, the description and a key that does not read as 'no interval'", () => {
    const { container } = renderUi(<BarCompare title="t" term="concept.search" direction={null} axisName="x" items={[bad("w"), { id: "ok", label: "OK", datum: m(1, 0.9, 1.1) }]} />);
    expect(container.querySelector("[data-whisker='w']")).toBeNull();
    expect(ownText(container.querySelector("[data-interval-invalid='w']") as Element)).toBe("interval not valid");
    expect(container.querySelector("[data-chart-invalid]")?.textContent).toContain("Lw: the 95% interval does not contain the value, so it is not drawn");
    expect(container.querySelector("desc")?.textContent).toContain("1 95% interval is not drawn because it does not contain the value");
    const key = container.querySelector("[data-chart-key]")?.textContent ?? "";
    expect(key).toContain("whisker: 95% interval");
    expect(key).toContain("no whisker where the interval is not valid");
    // a bar with no interval recorded at all gets none of this
    const plain = renderUi(<BarCompare title="t2" term="concept.search" direction={null} axisName="x" items={[{ id: "p", label: "P", datum: m(1) }]} />).container;
    expect(plain.querySelector("[data-interval-invalid], [data-chart-invalid]")).toBeNull();
    expect(plain.querySelector("desc")?.textContent).not.toContain("interval");
  });

  it("vertical: a 'CI invalid' mark under the value", () => {
    const { container } = renderUi(<BarCompare title="t" term="concept.search" direction={null} axisName="x" orientation="vertical" items={[bad("w")]} />);
    expect(ownText(container.querySelector("[data-interval-invalid='w']") as Element)).toBe("CI invalid");
    expect(container.querySelector("[data-chart-invalid]")).not.toBeNull();
  });
});
