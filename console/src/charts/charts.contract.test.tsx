import { fireEvent, screen, within } from "@testing-library/react";
import type { ReactElement } from "react";
import { describe, expect, it } from "vitest";
import { renderUi } from "../testing";
import { textWidth } from "./geometry";
import { formatDateTime, formatNumber } from "../format";
import { BarCompare, BlueGreenDiagram, LineageGraph, Meter, StageFlow, StateTimeline, TrendLine } from "./index";

/**
 * The rules every chart keeps (ADR-0073 decision 3, task Y16), run over ALL seven components with fixtures that have
 * long decimals, a measured zero, a not-measured and a refused value, hostile text and long labels:
 *  (a) `<title>`, `<desc>`, role="img", aria-labelledby;
 *  (b) the "Show as table" toggle, and the table holds the SAME numbers, printed the same way;
 *  (c) a value that was not measured or refused is never a number in the picture: a gap mark and its words;
 *  (d) colour is not the only cue; (e) numbers go through the format helpers; (f) the empty state;
 *  (g) long labels are cut (the whole label in `<title>` and in the table); (h) the toggle is a real button.
 */
const TITLE = "Fixture chart <img src=x onerror=alert(1)>";
const LONG = "an extremely long label that can never fit the column of a chart on a 360 px wide screen <b>bold</b>";
const HOSTILE = '"><script>alert(1)</script>';
const TERM = "concept.search" as const;

interface Case {
  readonly name: string;
  readonly element: ReactElement;
  readonly empty: ReactElement;
  /** keys (`data-chart-value`) of values that are drawn */
  readonly valueKeys: readonly string[];
  /** keys of values that must NOT be drawn as numbers */
  readonly gapKeys: readonly string[];
  /** the words and reasons the picture or its notes must say for the gaps */
  readonly gapWords: readonly string[];
  /** the shapes (not colours) that tell the statuses apart, as selectors that must all be present */
  readonly shapes: readonly string[];
  readonly timeKeys?: readonly string[];
  /** the numbers the picture and the table must show, written by hand from the fixture (not read back from the component) */
  readonly expected?: Readonly<Record<string, string>>;
  /** the fixture has a label that is too long to fit (it must be cut in the picture and whole in the table) */
  readonly long: boolean;
}

const D = (amount: number, low?: number, high?: number) =>
  ({ kind: "measured", amount, ...(low === undefined || high === undefined ? {} : { interval: { low, high } }) }) as const;
const NOT = { kind: "not_measured", reason: "not_arrived" } as const;
const REF = { kind: "refused", reason: "integrity_mismatch" } as const;

const CASES: readonly Case[] = [
  {
    name: "BarCompare (horizontal)",
    long: true,
    element: (
      <BarCompare
        title={TITLE}
        term={TERM}
        direction="higher_is_better"
        axisName="average precision"
        reference={{ label: "baseline", amount: 0.7512345 }}
        optimistic
        items={[
          { id: "a", label: LONG, datum: D(0.8123456, 0.7912345, 0.8345678), role: "candidate" },
          { id: "b", label: "baseline model", datum: D(0.7), role: "baseline" },
          { id: "c", label: "late labels", datum: NOT },
          { id: "d", label: HOSTILE, datum: REF },
          { id: "e", label: "zero", datum: D(0) },
        ]}
      />
    ),
    empty: <BarCompare title="t" term={TERM} direction={null} axisName="x" items={[]} />,
    expected: { a: "0.812", "a:low": "0.791", "a:high": "0.835", b: "0.7", e: "0" },
    valueKeys: ["a", "a:low", "a:high", "b", "e"],
    gapKeys: ["c", "d"],
    gapWords: ["not measured", "not arrived", "refused", "integrity mismatch"],
    shapes: ["[data-gap-mark]", ".chart-bar-candidate", ".chart-bar-baseline", ".chart-whisker", "[data-reference]"],
  },
  {
    name: "BarCompare (vertical)",
    long: true,
    element: (
      <BarCompare
        title={TITLE}
        term={TERM}
        direction="lower_is_better"
        axisName="error rate (%)"
        orientation="vertical"
        items={[
          { id: "a", label: LONG, datum: D(12.3456789, 11.1111111, 13.987654) },
          { id: "c", label: "late labels", datum: NOT },
          { id: "d", label: HOSTILE, datum: REF },
        ]}
      />
    ),
    empty: <BarCompare title="t" term={TERM} direction={null} axisName="x" items={[]} orientation="vertical" />,
    expected: { a: "12.346" },
    valueKeys: ["a"],
    gapKeys: ["c", "d"],
    gapWords: ["not measured", "not arrived", "refused", "integrity mismatch"],
    shapes: ["[data-gap-mark]", "[data-orientation='vertical']"],
  },
  {
    name: "TrendLine",
    long: false,
    element: (
      <TrendLine
        title={TITLE}
        term={TERM}
        xKind="trial"
        xName="trial"
        axisName="dev objective"
        direction="higher_is_better"
        optimistic
        keptWord="adopted or kept"
        points={[
          { id: "t1", x: 1, datum: D(0.6123456, 0.5, 0.7) },
          { id: "t2", x: 2, datum: D(0.7123456, 0.6, 0.8), kept: true },
          { id: "t3", x: 3, datum: NOT },
          { id: "t4", x: 4, datum: D(0.7523456, 0.65, 0.85) },
          { id: "t5", x: 5, datum: REF },
          { id: "t6", x: 6, datum: D(0) },
        ]}
      />
    ),
    empty: <TrendLine title="t" term={TERM} xKind="trial" xName="trial" axisName="x" direction={null} points={[]} />,
    expected: { t1: "0.612", t2: "0.712", t4: "0.752", t6: "0" },
    valueKeys: ["t1", "t2", "t4", "t6"],
    gapKeys: ["t3", "t5"],
    gapWords: ["not measured", "not arrived", "refused", "integrity mismatch"],
    shapes: ["[data-gap-mark]", ".chart-mark-kept", ".chart-mark", ".chart-band"],
  },
  {
    name: "Meter",
    long: true,
    element: (
      <Meter
        title={TITLE}
        term="concept.budget"
        items={[
          { id: "usd", label: "Claude cost", used: D(1.2345678), limit: D(2), unit: "USD" },
          { id: "quota", label: LONG, used: NOT, limit: D(10) },
          { id: "over", label: "storage", used: D(3.1415926), limit: D(2), unit: "GiB" },
          { id: "near", label: HOSTILE, used: D(1.9), limit: D(2), unit: "USD" },
          { id: "refused", label: "refused limit", used: D(1), limit: REF },
        ]}
      />
    ),
    empty: <Meter title="t" term="concept.budget" items={[]} />,
    expected: { "usd:used": "1.235", "usd:limit": "2", "usd:share": "61.728", "over:used": "3.142", "near:share": "95" },
    valueKeys: ["usd:used", "usd:limit", "usd:share", "over:used", "near:share"],
    gapKeys: ["quota:used", "quota:share", "refused:limit", "refused:share"],
    gapWords: ["not measured", "refused"],
    shapes: ["[data-gap-mark]", ".chart-icon", "[data-meter-fill]"],
  },
  {
    name: "StageFlow",
    long: true,
    element: (
      <StageFlow
        title={TITLE}
        term="concept.workflow"
        stages={[
          { id: "validate", label: "validate", status: "succeeded", seconds: D(12.3456789) },
          { id: "split", label: "split", status: "cache_hit", seconds: D(0.0004) },
          { id: "features", label: LONG, status: "failed", seconds: NOT },
          { id: "train", label: "train", status: "running", seconds: null },
          { id: "predict_dev", label: HOSTILE, status: "pending", seconds: null },
          { id: "extra", label: "extra", status: "unknown", seconds: null },
          { id: "zero", label: "zero", status: "ran", seconds: D(0) },
        ]}
      />
    ),
    empty: <StageFlow title="t" term="concept.workflow" stages={[]} />,
    expected: { "validate:seconds": "12.346", "split:seconds": "<0.001", "zero:seconds": "0" },
    valueKeys: ["validate:seconds", "split:seconds", "zero:seconds"],
    gapKeys: ["features:seconds"],
    gapWords: ["not measured", "not arrived", "time not recorded"],
    shapes: [".chart-icon", ".chart-stage-failed", ".chart-stage-pending", ".chart-stage-cache", ".chart-edge"],
  },
  {
    name: "LineageGraph",
    long: true,
    element: (
      <LineageGraph
        title={TITLE}
        term="concept.candidate"
        nodes={[
          { id: "data", label: "data", kind: "data", ref: "sha256:0123456789abcdef0123456789abcdef" },
          { id: "split", label: "split", kind: "split", ref: "sha256:aaaaaaaaaaaaaaaaaaaaaaaa" },
          { id: "train", label: LONG, kind: "train", recorded: false },
          { id: "cand", label: HOSTILE, kind: "candidate", ref: "sha256:bbbbbbbbbbbbbbbbbbbbbbbb", to: "/models/sha256:bbbb" },
        ]}
        edges={[
          { from: "data", to: "split", label: "split by time" },
          { from: "split", to: "train", label: LONG },
          { from: "train", to: "cand" },
          { from: "cand", to: "release", label: "released" },
        ]}
      />
    ),
    empty: <LineageGraph title="t" term="concept.candidate" nodes={[]} edges={[]} />,
    valueKeys: [],
    gapKeys: [],
    gapWords: ["not recorded"],
    shapes: [".chart-node-missing", ".chart-node", ".chart-arrow"],
  },
  {
    name: "BlueGreenDiagram",
    long: true,
    element: (
      <BlueGreenDiagram
        title={TITLE}
        term="concept.routes"
        routeGeneration={12.3456789}
        slots={[
          { slot: "blue", status: "active", version: 7, digest: "sha256:0123456789abcdef0123456789abcdef", weight: D(100) },
          { slot: "green", status: HOSTILE, version: "v8-candidate", digest: null, weight: D(0) },
        ]}
        ab={{
          experimentId: "ab-1",
          status: "running",
          arms: [
            { id: "control", label: "control", role: "control", weight: D(50) },
            { id: "treatment", label: LONG, role: "treatment", weight: NOT },
          ],
        }}
      />
    ),
    empty: <BlueGreenDiagram title="t" term="concept.routes" slots={[]} />,
    expected: { "blue:weight": "100", "green:weight": "0", "ab:control": "50", "route-generation": "12.346", "blue:version": "7" },
    valueKeys: ["blue:weight", "green:weight", "ab:control", "route-generation", "blue:version"],
    gapKeys: ["ab:treatment"],
    gapWords: ["not measured", "not arrived"],
    shapes: [".chart-slot", ".chart-slot-live", ".chart-ab", ".chart-slot-glyph", "[data-gap-mark]"],
  },
  {
    name: "StateTimeline",
    long: true,
    element: (
      <StateTimeline
        title={TITLE}
        term="concept.release_record"
        events={[
          { id: "e1", status: "Contracted", at: "2026-11-21T07:30:00.123456+00:00" },
          { id: "e2", status: LONG, at: 1_795_000_000, note: LONG },
          { id: "e3", status: HOSTILE, at: null },
          { id: "e4", status: "Operating", at: "2026-11-22", current: true },
        ]}
      />
    ),
    empty: <StateTimeline title="t" term="concept.release_record" events={[]} />,
    valueKeys: [],
    gapKeys: [],
    gapWords: ["time not recorded"],
    shapes: [".chart-event", ".chart-event-untimed", ".chart-event-current"],
    timeKeys: ["e1", "e2", "e4"],
  },
];

/** The text of an element with a space between every text node, so the cells of a table do not run together. */
function spaced(root: Element): string {
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  const parts: string[] = [];
  for (let node = walker.nextNode(); node !== null; node = walker.nextNode()) parts.push(node.textContent ?? "");
  return parts.join(" ");
}

function figure(container: HTMLElement): HTMLElement {
  const el = container.querySelector<HTMLElement>("figure.chart");
  if (el === null) throw new Error("no figure.chart");
  return el;
}

const attrNumber = (el: Element, name: string) => Number(el.getAttribute(name));

const RAW_LONG_DECIMAL = /\d\.\d{4,}(?![\de])/;

describe.each(CASES)("chart rule set: $name", (c) => {
  it("(a) has a title, a description, role=img and aria-labelledby that names them", () => {
    const { container } = renderUi(c.element);
    const svg = container.querySelector("svg");
    expect(svg).not.toBeNull();
    expect(svg?.getAttribute("role")).toBe("img");
    const ids = (svg?.getAttribute("aria-labelledby") ?? "").split(" ");
    expect(ids).toHaveLength(2);
    const title = svg?.querySelector(`[id="${ids[0] ?? ""}"]`);
    const desc = svg?.querySelector(`[id="${ids[1] ?? ""}"]`);
    expect(title?.tagName.toLowerCase()).toBe("title");
    expect(desc?.tagName.toLowerCase()).toBe("desc");
    expect(title?.textContent).toBe(TITLE);
    expect((desc?.textContent ?? "").length).toBeGreaterThan(20);
    // the same title is the visible heading, with ONE chip beside it
    expect(within(figure(container)).getByRole("heading", { name: TITLE })).toBeTruthy();
    expect(figure(container).querySelectorAll(".heading-row > .info-chip [data-info-chip]")).toHaveLength(1);
  });

  it("(b) switches to the same values as an HTML table and back", () => {
    const { container } = renderUi(c.element);
    const toggle = screen.getByRole("button", { name: "Show as table" });
    expect(toggle.tagName).toBe("BUTTON");
    expect(container.querySelector("table")).toBeNull(); // the picture is the default
    const drawn = new Map<string, string>();
    for (const el of container.querySelectorAll("[data-chart-value]")) {
      drawn.set(el.getAttribute("data-chart-value") ?? "", el.getAttribute("data-value-text") ?? el.textContent);
    }
    const drawnTimes = new Map<string, string>();
    for (const el of container.querySelectorAll("[data-chart-time]")) drawnTimes.set(el.getAttribute("data-chart-time") ?? "", el.textContent);
    for (const key of c.valueKeys) expect(drawn.has(key), `${key} is drawn`).toBe(true);
    // the drawn and the tabled text are also the text written by hand from the fixture, not only equal to each other
    for (const [key, text] of Object.entries(c.expected ?? {})) expect(drawn.get(key), `drawn ${key}`).toBe(text);
    for (const key of c.timeKeys ?? []) expect(drawnTimes.has(key), `${key} time is drawn`).toBe(true);

    fireEvent.click(toggle);
    expect(container.querySelector("svg.chart-svg")).toBeNull();
    expect(container.querySelectorAll("table").length).toBeGreaterThan(0);
    for (const [key, text] of Object.entries(c.expected ?? {})) {
      expect(container.querySelector(`[data-table-value="${key}"]`)?.textContent, `tabled ${key}`).toBe(text);
    }
    for (const [key, text] of drawn) {
      const cell = container.querySelector(`[data-table-value="${key}"]`);
      expect(cell, `table has ${key}`).not.toBeNull();
      expect(cell?.textContent, `table text of ${key}`).toBe(text);
    }
    for (const [key, text] of drawnTimes) {
      expect(container.querySelector(`[data-table-time="${key}"]`)?.textContent, `table time of ${key}`).toBe(text);
    }
    fireEvent.click(screen.getByRole("button", { name: "Show as chart" }));
    expect(container.querySelector("svg.chart-svg")).not.toBeNull();
    expect(container.querySelector("table")).toBeNull();
  });

  it("(c) never draws a value that was not measured or was refused as a number or a point", () => {
    const { container } = renderUi(c.element);
    for (const key of c.gapKeys) {
      expect(container.querySelector(`[data-chart-value="${key}"]`), `${key} is not drawn as a value`).toBeNull();
    }
    const text = figure(container).textContent;
    for (const word of c.gapWords) expect(text, `the words ${word}`).toContain(word);
    if (c.gapKeys.length > 0) expect(container.querySelectorAll("[data-gap-mark]").length).toBeGreaterThanOrEqual(1);
    // the table says it in words too, and holds no number for it
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    for (const key of c.gapKeys) {
      expect(container.querySelector(`[data-table-value="${key}"]`), `${key} has no number in the table`).toBeNull();
    }
    if (c.gapKeys.length > 0) expect(container.querySelectorAll("[data-table-gap]").length).toBeGreaterThanOrEqual(1);
  });

  it("(d) tells its statuses apart by shape, pattern and words, and the key is in words", () => {
    const { container } = renderUi(c.element);
    for (const selector of c.shapes) expect(container.querySelector(selector), selector).not.toBeNull();
    expect(container.querySelector("[data-chart-key]")?.textContent ?? "").not.toBe("");
    // no mark is told apart by a colour attribute written in the markup
    for (const el of container.querySelectorAll("svg *")) {
      for (const attr of ["fill", "stroke", "color"]) expect(el.getAttribute(attr), `${el.tagName} ${attr}`).toBeNull();
    }
  });

  it("(e) prints numbers through the format helpers: no raw long decimal anywhere", () => {
    const { container } = renderUi(c.element);
    // the raw text of the picture (titles, labels and all) never runs one number into the next either
    expect(figure(container).textContent).not.toMatch(RAW_LONG_DECIMAL);
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(spaced(figure(container))).not.toMatch(RAW_LONG_DECIMAL);
    // the rounded text is the one the number display gives
    if (c.name === "BarCompare (horizontal)") {
      fireEvent.click(screen.getByRole("button", { name: "Show as chart" }));
      expect(container.querySelector('[data-chart-value="a"]')?.textContent).toBe(formatNumber(0.8123456));
      expect(formatNumber(0.8123456)).toBe("0.812");
    }
    if (c.name === "StateTimeline") {
      fireEvent.click(screen.getByRole("button", { name: "Show as chart" }));
      expect(container.querySelector('[data-chart-time="e1"]')?.textContent).toBe(formatDateTime("2026-11-21T07:30:00.123456+00:00"));
      expect(container.querySelector('[data-chart-time="e4"]')?.textContent).toBe("2026-11-22"); // a date stays a date
    }
  });

  it("(f) says there is no data, and draws no table toggle, for an empty input", () => {
    const { container } = renderUi(c.empty);
    expect(container.querySelector("[data-chart-empty]")?.textContent).toMatch(/^No data/);
    expect(screen.queryByRole("button", { name: "Show as table" })).toBeNull();
    expect(container.querySelector("table")).toBeNull();
    const svg = container.querySelector("svg");
    expect(svg?.getAttribute("role")).toBe("img");
    expect(svg?.querySelector("title")).not.toBeNull();
    expect(svg?.querySelector("desc")?.textContent).toMatch(/no data/i);
    expect(container.querySelector("[data-gap-mark], rect.chart-bar, circle, polygon")).toBeNull();
  });

  it("(g) cuts a long label (the whole label stays in a title and in the table) and keeps the box a viewBox", () => {
    const { container } = renderUi(c.element);
    const svg = container.querySelector("svg");
    expect(svg?.getAttribute("viewBox")).toMatch(/^0 0 420 \d+(\.\d+)?$/);
    expect(svg?.hasAttribute("width")).toBe(false);
    expect(svg?.hasAttribute("height")).toBe(false);
    // no SVG text is longer than what fits a 420-unit box (the longest line would run off a 360 px screen)
    const ownText = (t: Element) =>
      Array.from(t.childNodes)
        .filter((n) => n.nodeType === Node.TEXT_NODE || (n as Element).tagName.toLowerCase() === "tspan")
        .map((n) => n.textContent)
        .join("")
        .trim();
    for (const t of container.querySelectorAll("svg text")) {
      const small = (t.getAttribute("class") ?? "").match(/small|axis|kind|gap-text|gap-word|note|tag/) !== null;
      const squeezed = t.getAttribute("textLength");
      const width = squeezed === null ? textWidth(ownText(t), small ? 10.5 : 12, t.classList.contains("chart-value")) : Number(squeezed);
      expect(attrNumber(t, "x") + width - (t.getAttribute("text-anchor") === "end" ? width : t.getAttribute("text-anchor") === "middle" ? width / 2 : 0), ownText(t)).toBeLessThanOrEqual(420);
    }
    // a cut label has its whole text in a <title> of its own mark (or of the box it is in)
    const cut = Array.from(container.querySelectorAll("svg text")).filter((t) => ownText(t).includes("…"));
    if (c.long) expect(cut.length).toBeGreaterThan(0);
    for (const t of cut) {
      const kept = ownText(t).replace("…", "").trimEnd();
      const whole = t.querySelector("title")?.textContent ?? t.closest("g")?.querySelector("title")?.textContent ?? "";
      expect(whole, `the whole text of ${kept}`).toContain(kept);
      expect(whole.length).toBeGreaterThan(kept.length);
    }
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    if (c.long) expect(figure(container).textContent).toContain(LONG);
  });

  it("(h) holds no information that only a hover shows: every drawn number and word is also text on the page", () => {
    const { container } = renderUi(c.element);
    expect(container.querySelector("[onmouseover], [onmouseenter], [onclick]")).toBeNull();
    // the toggle is a real button, reachable by keyboard, and it names what it controls
    const toggle = screen.getByRole("button", { name: "Show as table" });
    expect(toggle.getAttribute("type")).toBe("button");
    expect(container.querySelector(`[id="${toggle.getAttribute("aria-controls") ?? ""}"]`)).not.toBeNull();
    // chips are not multiplied: the title's chip, and the optimistic note's chip only when it is shown
    const chips = container.querySelectorAll("[data-info-chip]").length;
    expect(chips).toBe(container.querySelector("[data-optimistic]") === null ? 1 : 2);
  });

  it("escapes hostile text: it is text, never markup, and nothing in the chart loads or runs", () => {
    const { container } = renderUi(c.element);
    expect(container.querySelector("img, script, iframe, object, embed, foreignObject, style")).toBeNull();
    expect(figure(container).textContent).toContain("<img src=x onerror=alert(1)>");
    expect(container.querySelectorAll("[style]")).toHaveLength(0);
    for (const el of container.querySelectorAll("*")) {
      for (const attr of Array.from(el.attributes)) {
        expect(attr.name.startsWith("on"), `${el.tagName} ${attr.name}`).toBe(false);
        expect(attr.value, `${el.tagName} ${attr.name}`).not.toMatch(/url\(|javascript:|https?:\/\//i);
      }
    }
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(container.querySelector("img, script, iframe, object, embed, style")).toBeNull();
  });
});
