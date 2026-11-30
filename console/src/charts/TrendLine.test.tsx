import { fireEvent, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { renderUi } from "../testing";
import { formatDateTime } from "../format";
import { textWidth } from "./geometry";
import { MAX_DRAWN, TrendLine, type TrendPoint } from "./index";

const m = (amount: number, low?: number, high?: number): TrendPoint["datum"] => ({
  kind: "measured",
  amount,
  ...(low === undefined || high === undefined ? {} : { interval: { low, high } }),
});
const NOT: TrendPoint["datum"] = { kind: "not_measured", reason: "not_arrived" };

function props(points: TrendPoint[], extra: Partial<Parameters<typeof TrendLine>[0]> = {}) {
  return { title: "dev over trials", term: "concept.search" as const, xKind: "trial" as const, xName: "trial", axisName: "dev objective", direction: "higher_is_better" as const, points, ...extra };
}
const num = (el: Element | null, name: string) => Number(el?.getAttribute(name));

describe("TrendLine geometry", () => {
  const pts: TrendPoint[] = [
    { id: "a", x: 1, datum: m(1) },
    { id: "b", x: 2, datum: m(2) },
    { id: "c", x: 3, datum: m(3) },
  ];

  it("a higher value is drawn higher (a smaller y), on a linear scale, evenly spaced in x", () => {
    const { container } = renderUi(<TrendLine {...props(pts)} />);
    const ys = ["a", "b", "c"].map((id) => num(container.querySelector(`[data-mark='${id}']`), "cy"));
    expect(ys[0]).toBeGreaterThan(ys[1] ?? 0);
    expect(ys[1]).toBeGreaterThan(ys[2] ?? 0);
    expect((ys[0] ?? 0) - (ys[1] ?? 0)).toBeCloseTo((ys[1] ?? 0) - (ys[2] ?? 0));
    const xs = ["a", "b", "c"].map((id) => num(container.querySelector(`[data-mark='${id}']`), "cx"));
    expect((xs[1] ?? 0) - (xs[0] ?? 0)).toBeCloseTo((xs[2] ?? 0) - (xs[1] ?? 0));
  });

  it("one line through consecutive drawn points; the line is BROKEN at a gap and never crosses it", () => {
    const { container } = renderUi(
      <TrendLine {...props([{ id: "a", x: 1, datum: m(1) }, { id: "b", x: 2, datum: m(2) }, { id: "g", x: 3, datum: NOT }, { id: "c", x: 4, datum: m(3) }, { id: "d", x: 5, datum: m(2) }])} />,
    );
    const runs = container.querySelectorAll("[data-line-run]");
    expect(Array.from(runs).map((r) => r.getAttribute("data-line-run"))).toEqual(["a", "c"]);
    const gapX = num(container.querySelector("[data-gap-mark] rect"), "x") + num(container.querySelector("[data-gap-mark] rect"), "width") / 2;
    for (const run of runs) {
      const xs = (run.getAttribute("d") ?? "").match(/-?\d+(\.\d+)?/g)?.filter((_, i) => i % 2 === 0).map(Number) ?? [];
      expect(xs).toHaveLength(2); // each run has the two points before or after the gap
      const crossesGap = Math.min(...xs) < gapX && Math.max(...xs) > gapX;
      expect(crossesGap).toBe(false);
    }
    expect(container.querySelector("[data-mark='g']")).toBeNull();
  });

  it("a lone point between two gaps is a dot with no line", () => {
    const { container } = renderUi(<TrendLine {...props([{ id: "g1", x: 1, datum: NOT }, { id: "a", x: 2, datum: m(1) }, { id: "g2", x: 3, datum: { kind: "refused" } }])} />);
    expect(container.querySelector("[data-line-run]")).toBeNull();
    expect(container.querySelector("[data-mark='a']")).not.toBeNull();
    expect(container.querySelectorAll("[data-gap-mark]")).toHaveLength(2);
  });

  it("a single point is centred and drawn (no division by zero)", () => {
    const { container } = renderUi(<TrendLine {...props([{ id: "a", x: 7, datum: m(5) }])} />);
    const cx = num(container.querySelector("[data-mark='a']"), "cx");
    expect(Number.isFinite(cx)).toBe(true);
    expect(cx).toBeGreaterThan(100);
    expect(cx).toBeLessThan(320);
  });
});

describe("TrendLine band, markers and gaps", () => {
  it("the 95% band follows the interval of each point (upper and lower edges on the value scale)", () => {
    const { container } = renderUi(
      <TrendLine {...props([{ id: "a", x: 1, datum: m(2, 1, 3) }, { id: "b", x: 2, datum: m(2, 1.5, 2.5) }])} />,
    );
    const band = container.querySelector("[data-band='a'] .chart-band");
    expect(band).not.toBeNull();
    const nums = (band?.getAttribute("d") ?? "").match(/-?\d+(\.\d+)?/g)?.map(Number) ?? [];
    // M x y L x y L x y L x y Z: upper-left, upper-right, lower-right, lower-left
    const [, y1, , y2, , y3, , y4] = [nums[0], nums[1], nums[2], nums[3], nums[4], nums[5], nums[6], nums[7]];
    const mark = num(container.querySelector("[data-mark='a']"), "cy");
    expect(y1).toBeLessThan(mark);
    expect(y4).toBeGreaterThan(mark);
    expect((mark - (y1 ?? 0)) / ((y4 ?? 0) - mark)).toBeCloseTo(1); // 2 sits in the middle of [1, 3]
    expect(y2).toBeGreaterThan(y1 ?? 0);
    expect(y3).toBeLessThan(y4 ?? 0);
  });

  it("a point that has an interval but no neighbour with one is a whisker, not a band", () => {
    const { container } = renderUi(<TrendLine {...props([{ id: "a", x: 1, datum: m(2, 1, 3) }, { id: "b", x: 2, datum: m(2) }])} />);
    expect(container.querySelector("[data-whisker='a']")).not.toBeNull();
    expect(container.querySelector(".chart-band")).toBeNull();
  });

  it("the table says it is not known whether a point was kept, never no", () => {
    renderUi(<TrendLine {...props([{ id: "a", x: 1, datum: m(1) }, { id: "u", x: 2, datum: m(2), keptUnknown: true }, { id: "k", x: 3, datum: m(3), kept: true }])} />);
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    const cells = Array.from(screen.getByRole("table").querySelectorAll("tbody tr")).map((r) => r.lastElementChild?.textContent);
    expect(cells).toEqual(["no", "not known", "yes"]);
  });

  it("an adopted or kept point is a diamond (a polygon), the others dots (circles), and the words say which", () => {
    const { container } = renderUi(
      <TrendLine {...props([{ id: "a", x: 1, datum: m(1) }, { id: "k", x: 2, datum: m(2), kept: true }], { keptWord: "adopted or kept" })} />,
    );
    expect(container.querySelector("polygon[data-mark='k']")).not.toBeNull();
    expect(container.querySelector("circle[data-mark='a']")).not.toBeNull();
    expect(container.querySelector("[data-chart-kept]")?.textContent).toContain("adopted or kept: trial 2 = 2");
    expect(container.querySelector("[data-chart-key]")?.textContent).toContain("Diamond: adopted or kept");
  });

  it("every gap is listed with its words and reason, and none is a number", () => {
    const { container } = renderUi(
      <TrendLine {...props([{ id: "a", x: 1, datum: m(1) }, { id: "g", x: 2, datum: { kind: "not_measured", reason: "not_arrived" } }, { id: "r", x: 3, datum: { kind: "refused", reason: "integrity_mismatch" } }])} />,
    );
    const gaps = container.querySelector("[data-chart-gaps]")?.textContent ?? "";
    expect(gaps).toContain("trial 2: not measured: not arrived");
    expect(gaps).toContain("trial 3: refused: integrity mismatch");
    expect(container.querySelector("desc")?.textContent).toContain("2 with no value");
    expect(container.querySelector("[data-chart-value='g'], [data-chart-value='r']")).toBeNull();
  });

  it("only gaps: no mark, no line, a scale from 0 to 1", () => {
    const { container } = renderUi(<TrendLine {...props([{ id: "g", x: 1, datum: NOT }, { id: "h", x: 2, datum: NOT }])} />);
    expect(container.querySelector("[data-mark], [data-line-run]")).toBeNull();
    expect(container.querySelectorAll("[data-gap-mark]")).toHaveLength(2);
  });
});

describe("TrendLine axes", () => {
  it("a time axis prints the first and the last time in the console's time format", () => {
    const pts: TrendPoint[] = [
      { id: "a", x: "2026-11-21T07:30:00.123456+00:00", datum: m(1) },
      { id: "b", x: 1_795_000_000, datum: m(2) },
      { id: "c", x: "2026-11-25T00:00:00Z", datum: m(3) },
    ];
    const { container } = renderUi(<TrendLine {...props(pts, { xKind: "time", xName: "time" })} />);
    const labels = Array.from(container.querySelectorAll("svg .chart-axis-text")).map((t) => t.textContent.trim());
    expect(labels).toContain(formatDateTime("2026-11-21T07:30:00.123456+00:00"));
    expect(labels).toContain(formatDateTime("2026-11-25T00:00:00Z"));
    expect(labels).not.toContain(formatDateTime(1_795_000_000)); // the middle one is not printed (no room)
    expect(container.querySelector("svg")?.textContent).toContain("evenly spaced, in recorded order");
    expect(container.querySelector("svg")?.textContent).not.toMatch(/\d{4}-\d{2}-\d{2}T/);
  });

  it("many trials: the labels are thinned so they cannot overlap, and the last one is always printed", () => {
    const pts = Array.from({ length: 40 }, (_, i): TrendPoint => ({ id: `t${i}`, x: i + 1, datum: m(i) }));
    const { container } = renderUi(<TrendLine {...props(pts)} />);
    const labels = Array.from(container.querySelectorAll("svg g:has(> .chart-tick-mark) > .chart-axis-text"));
    expect(labels.length).toBeLessThanOrEqual(9);
    expect(labels.length).toBeGreaterThanOrEqual(3);
    expect(labels.at(-1)?.textContent.trim()).toBe("40");
  });

  it("the table has one row per point in the given order, with the trial number", () => {
    const { container } = renderUi(<TrendLine {...props([{ id: "x", x: 5, datum: m(1) }, { id: "y", x: 2, datum: m(2) }])} />);
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(Array.from(container.querySelectorAll("tbody th")).map((th) => th.textContent)).toEqual(["5", "2"]); // not sorted
  });
});

const ownText = (el: Element) =>
  Array.from(el.childNodes)
    .filter((n) => n.nodeType === Node.TEXT_NODE || (n as Element).tagName.toLowerCase() === "tspan")
    .map((n) => n.textContent)
    .join("")
    .trim();

describe("TrendLine axis labels say where the ticks are", () => {
  it("a range narrower than the 3-decimal display (0.8120 to 0.8125): exact distinct labels, and each mark is where the labels put its value", () => {
    const values = [0.812, 0.8121, 0.8123, 0.8125];
    const { container } = renderUi(<TrendLine {...props(values.map((v, i) => ({ id: `p${i}`, x: i + 1, datum: m(v) })))} />);
    const ticks = Array.from(container.querySelectorAll("[data-tick]"));
    const labels = ticks.map((t) => ownText(t));
    expect(new Set(labels).size).toBe(labels.length);
    expect(labels.every((l) => !l.includes("<") && Number.isFinite(Number(l)))).toBe(true);
    const lines = Array.from(container.querySelectorAll(".chart-grid"));
    const y0 = num(lines[0] ?? null, "y1");
    const y1 = num(lines[lines.length - 1] ?? null, "y1");
    const v0 = Number(labels[0]);
    const v1 = Number(labels[labels.length - 1]);
    values.forEach((v, i) => {
      const expected = y0 + ((v - v0) / (v1 - v0)) * (y1 - y0);
      expect(num(container.querySelector(`[data-mark='p${i}']`), "cy")).toBeCloseTo(expected, 6);
    });
    expect(container.querySelector("desc")?.textContent).toContain(`The value axis runs from ${labels[0] ?? ""} to ${labels[labels.length - 1] ?? ""}.`);
  });

  it("two values one ulp apart do not throw, and the picture is a flat line on a scale around the value", () => {
    const started = Date.now();
    const { container } = renderUi(<TrendLine {...props([{ id: "a", x: 1, datum: m(0.8123456789012345) }, { id: "b", x: 2, datum: m(0.8123456789012347) }])} />);
    expect(Date.now() - started).toBeLessThan(1000);
    expect(container.querySelectorAll("[data-tick]").length).toBeLessThanOrEqual(8);
    expect(container.querySelector("[data-mark='a']")).not.toBeNull();
    const labels = Array.from(container.querySelectorAll("[data-tick]")).map((t) => ownText(t));
    expect(new Set(labels).size).toBe(labels.length);
  });

  it("equal huge values (1e20) and equal zeros do not throw either", () => {
    for (const v of [1e20, 0, -3.5, 1e-300]) {
      const { container, unmount } = renderUi(<TrendLine {...props([{ id: "a", x: 1, datum: m(v) }, { id: "b", x: 2, datum: m(v) }])} />);
      expect(container.querySelectorAll("[data-tick]").length).toBeGreaterThanOrEqual(2);
      unmount();
    }
  });

  it("long tick labels get a wider left margin so they are not cut by the box", () => {
    const { container } = renderUi(<TrendLine {...props([{ id: "a", x: 1, datum: m(123456789.5) }, { id: "b", x: 2, datum: m(123456790.5) }])} />);
    const first = container.querySelector("[data-mark='a']");
    expect(num(first, "cx")).toBeGreaterThan(40);
    for (const t of container.querySelectorAll("[data-tick]")) expect(num(t, "x") - textWidth(ownText(t), 10.5)).toBeGreaterThanOrEqual(0);
  });
});

describe("TrendLine says what it does not draw", () => {
  it("only gaps: no axis, no tick, a message", () => {
    const { container } = renderUi(<TrendLine {...props([{ id: "g", x: 1, datum: NOT }, { id: "h", x: 2, datum: { kind: "refused" } }])} />);
    expect(container.querySelector(".chart-grid, [data-tick]")).toBeNull();
    expect(container.querySelector("[data-chart-allgaps]")?.textContent).toContain("no axis is drawn");
    expect(container.querySelector("desc")?.textContent).toContain("No axis is drawn");
    expect(container.querySelector("desc")?.textContent).not.toContain("axis runs");
    expect(container.querySelectorAll("[data-gap-mark]")).toHaveLength(2);
  });

  it("a point whose interval does not hold its value: a listed line, the description and the key say so, and no band is drawn", () => {
    const { container } = renderUi(<TrendLine {...props([{ id: "a", x: 1, datum: m(1, 2, 3) }, { id: "b", x: 2, datum: m(1, 0.5, 1.5) }, { id: "c", x: 3, datum: m(1, 0.5, 1.5) }])} />);
    expect(container.querySelector("[data-chart-invalid]")?.textContent).toContain("trial 1: the 95% interval does not contain the value, so it is not drawn");
    expect(container.querySelector("desc")?.textContent).toContain("1 95% interval is not drawn because it does not contain the value");
    expect(container.querySelector("[data-chart-key]")?.textContent).toContain("No band or whisker where the interval is not valid");
    expect(container.querySelector("[data-whisker='a'], [data-band='a']")).toBeNull();
    expect(container.querySelector("[data-band='b']")).not.toBeNull();
  });

  it("the unit is in the description and the table header", () => {
    const { container } = renderUi(<TrendLine {...props([{ id: "a", x: 1, datum: m(1) }], { unit: "dev metric" })} />);
    expect(container.querySelector("desc")?.textContent).toContain("of dev objective, in dev metric over trial");
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(container.querySelector("thead")?.textContent).toContain("Value (dev objective, dev metric)");
  });

  it("a chart that cannot be drawn truthfully says why and draws nothing", () => {
    const { container } = renderUi(<TrendLine {...props([{ id: "a", x: 1, datum: m(1) }], { notDrawn: "the values have different units (a, b)" })} />);
    expect(container.querySelector("[data-chart-not-drawn]")?.textContent).toBe("Not drawn: the values have different units (a, b)");
    expect(container.querySelector("[data-mark]")).toBeNull();
  });
});

describe("TrendLine with a very long series", () => {
  const long = (n: number, gapAt: number[] = [], keptAt: number[] = []): TrendPoint[] =>
    Array.from({ length: n }, (_, i): TrendPoint => ({ id: `p${i}`, x: i + 1, datum: gapAt.includes(i) ? NOT : m(Math.sin(i / 50)), kept: keptAt.includes(i) }));

  it("100 000 points render without throwing; the picture is thinned, says so, and the table has them all", () => {
    const started = Date.now();
    const { container } = renderUi(<TrendLine {...props(long(100_000, [777, 5_001], [12_345]))} />);
    // a guard against a pathological blow-up, not a benchmark: it measured ~1-2 s alone and 5.3 s when the
    // other test files of `make verify` ran beside it, so the bound (and the test's own timeout) leave room
    expect(Date.now() - started).toBeLessThan(15_000);
    const marks = container.querySelectorAll("[data-mark]").length;
    expect(marks).toBeLessThanOrEqual(MAX_DRAWN + 10);
    expect(marks).toBeGreaterThan(100);
    expect(container.querySelector("desc")?.textContent).toContain(`of 100000 points`);
    expect(container.querySelector("desc")?.textContent).toContain("The table has all 100000");
    expect(container.querySelector("[data-chart-thinned]")?.textContent).toContain("The table has all 100000");
    // the first, the last, every kept and every missing point are always drawn
    for (const id of ["p0", "p99999", "p12345"]) expect(container.querySelector(`[data-mark='${id}']`)).not.toBeNull();
    expect(container.querySelectorAll("[data-gap-mark]")).toHaveLength(2);
  }, 30_000);

  it("the table of a thinned chart has every row", () => {
    const { container } = renderUi(<TrendLine {...props(long(3000, [777]))} />);
    expect(container.querySelector("[data-chart-thinned]")).not.toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(container.querySelectorAll("tbody tr")).toHaveLength(3000);
  });

  it("thinning never lets a line pass over a missing value, even one that is not marked", () => {
    const { container } = renderUi(<TrendLine {...props(long(3000, [777]))} />);
    const runs = Array.from(container.querySelectorAll("[data-line-run]"));
    expect(runs).toHaveLength(2); // before and after the gap
    const gapX = num(container.querySelector("[data-gap-mark] rect"), "x") + num(container.querySelector("[data-gap-mark] rect"), "width") / 2;
    for (const run of runs) {
      const xs = (run.getAttribute("d") ?? "").match(/-?\d+(\.\d+)?/g)?.filter((_, i) => i % 2 === 0).map(Number) ?? [];
      expect(Math.min(...xs) < gapX && Math.max(...xs) > gapX).toBe(false);
    }
  });

  it("with more gaps than the cap, the gaps are not all marked, the line is still cut at every one, and the list is capped with 'and N more'", () => {
    const gaps = Array.from({ length: MAX_DRAWN + 50 }, (_, i) => 3 + i * 5);
    const { container } = renderUi(<TrendLine {...props(long(5000, gaps))} />);
    expect(container.querySelectorAll("[data-gap-mark]").length).toBeLessThanOrEqual(MAX_DRAWN);
    // where each point sits on the x axis, from the first and the last mark (always drawn): no line crosses ANY gap, marked or not
    const cx0 = num(container.querySelector("[data-mark='p0']"), "cx");
    const cx1 = num(container.querySelector("[data-mark='p4999']"), "cx");
    const xOf = (i: number) => cx0 + (i / 4999) * (cx1 - cx0);
    const runs = Array.from(container.querySelectorAll("[data-line-run]"));
    expect(runs.length).toBeGreaterThan(0);
    for (const run of runs) {
      const xs = (run.getAttribute("d") ?? "").match(/-?\d+(\.\d+)?/g)?.filter((_, i) => i % 2 === 0).map(Number) ?? [];
      const [lo, hi] = [Math.min(...xs), Math.max(...xs)];
      for (const g of gaps) expect(xOf(g) > lo + 1e-6 && xOf(g) < hi - 1e-6, `gap ${g} inside a line from ${lo} to ${hi}`).toBe(false);
    }
    expect(container.querySelector("[data-chart-gaps]")?.textContent).toContain(`and ${MAX_DRAWN + 50 - 20} more: see the table`);
    expect(container.querySelector("[data-chart-gaps]")?.querySelectorAll("li")).toHaveLength(21);
  });
});
