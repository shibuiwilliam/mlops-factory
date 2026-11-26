import { fireEvent, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { renderUi } from "../testing";
import { Meter, type MeterItem } from "./index";

const m = (amount: number): MeterItem["used"] => ({ kind: "measured", amount });
const num = (el: Element | null, name: string) => Number(el?.getAttribute(name));

function view(items: MeterItem[], nearAt?: number) {
  return renderUi(<Meter title="budget" term="concept.budget" items={items} {...(nearAt === undefined ? {} : { nearAt })} />);
}

describe("Meter conditions and geometry", () => {
  it("the fill is the used share of the track; the condition is a word and a shape", () => {
    const { container } = view([
      { id: "w", label: "within", used: m(1), limit: m(4) },
      { id: "n", label: "near", used: m(1.9), limit: m(2) },
      { id: "o", label: "over", used: m(3), limit: m(2) },
      { id: "e", label: "exactly", used: m(2), limit: m(2) },
    ]);
    const word = (id: string) => container.querySelector(`[data-condition-word='${id}']`)?.textContent;
    expect(word("w")).toBe("within the limit");
    expect(word("n")).toBe("near the limit");
    expect(word("o")).toBe("over the limit");
    expect(word("e")).toBe("near the limit"); // at the limit is not over it
    const track = num(container.querySelector("[data-meter-track='w']"), "width");
    expect(num(container.querySelector("[data-meter-fill='w']"), "width")).toBeCloseTo(track * 0.25);
    expect(num(container.querySelector("[data-meter-fill='n']"), "width")).toBeCloseTo(track * 0.95);
    // over the limit: the fill is the whole track and does not run past it
    expect(num(container.querySelector("[data-meter-fill='o']"), "width")).toBeCloseTo(track);
    // a different shape each: check polyline, triangle polygon, cross (two lines)
    const icon = (id: string) => container.querySelector(`[data-meter='${id}'] .chart-icon`);
    expect(icon("w")?.tagName.toLowerCase()).toBe("polyline");
    expect(icon("n")?.tagName.toLowerCase()).toBe("polygon");
    expect(icon("o")?.tagName.toLowerCase()).toBe("g");
    expect(container.querySelector("[data-meter='o'] .chart-meter-over")).not.toBeNull();
  });

  it("prints used, limit, share and unit through the number display", () => {
    const { container } = view([{ id: "u", label: "cost", used: m(1.23456), limit: m(2), unit: "USD" }]);
    const text = container.querySelector("[data-meter-numbers='u']")?.textContent ?? "";
    expect(text.replace(/\s+/g, " ").trim()).toBe("used 1.235 of 2 USD (61.728%)");
  });

  it("nearAt moves the line between within and near", () => {
    const items: MeterItem[] = [{ id: "a", label: "a", used: m(5), limit: m(10) }];
    expect(view(items, 0.5).container.querySelector("[data-condition-word='a']")?.textContent).toBe("near the limit");
    expect(view(items, 0.9).container.querySelector("[data-condition-word='a']")?.textContent).toBe("within the limit");
    // an unusable nearAt falls back to 80%
    expect(view([{ id: "b", label: "b", used: m(8.5), limit: m(10) }], 7).container.querySelector("[data-condition-word='b']")?.textContent).toBe("near the limit");
  });

  it("a used of 0 is a real 0: an empty fill, the number 0 and 'within the limit'", () => {
    const { container } = view([{ id: "z", label: "z", used: m(0), limit: m(5) }]);
    expect(num(container.querySelector("[data-meter-fill='z']"), "width")).toBe(0);
    expect(container.querySelector("[data-chart-value='z:used']")?.textContent).toBe("0");
    expect(container.querySelector("[data-condition-word='z']")?.textContent).toBe("within the limit");
  });
});

describe("Meter with values that are missing or cannot give a share", () => {
  it("a used value that was not measured: a hatched track, no fill, no share, no condition", () => {
    const { container } = view([{ id: "q", label: "quota", used: { kind: "not_measured", reason: "not_arrived" }, limit: m(10) }]);
    expect(container.querySelector("[data-meter-fill]")).toBeNull();
    expect(container.querySelector("[data-gap-mark]")).not.toBeNull();
    expect(container.querySelector("[data-chart-value='q:share']")).toBeNull();
    expect(container.querySelector("[data-condition-word]")).toBeNull();
    expect(container.querySelector("[data-meter='q']")?.textContent).toContain("no condition: a value is missing");
    expect(container.querySelector("[data-meter-numbers='q']")?.textContent.replace(/\s+/g, " ")).toContain("used: not measured; limit 10");
    expect(container.querySelector("[data-chart-gaps]")?.textContent).toContain("quota, used: not measured: not arrived");
  });

  it("a refused limit is shown refused, with the used number still printed and no share", () => {
    const { container } = view([{ id: "r", label: "r", used: m(3), limit: { kind: "refused", reason: "integrity_mismatch" } }]);
    expect(container.querySelector("[data-chart-value='r:used']")?.textContent).toBe("3");
    expect(container.querySelector("[data-chart-value='r:limit']")).toBeNull();
    expect(container.querySelector("[data-meter-numbers='r']")?.textContent.replace(/\s+/g, " ")).toContain("limit: refused");
    expect(container.querySelector("[data-chart-gaps]")?.textContent).toContain("limit: refused: integrity mismatch");
  });

  it("a limit of 0 (or less), or a negative used, gives no share and no fill rather than an infinite one", () => {
    const { container } = view([
      { id: "z", label: "zero limit", used: m(1), limit: m(0) },
      { id: "n", label: "negative used", used: m(-1), limit: m(4) },
    ]);
    expect(container.querySelector("[data-meter-fill]")).toBeNull();
    expect(container.querySelector("[data-condition-word='z']")?.textContent).toBe("no share of the limit");
    expect(container.querySelector("[data-condition-word='n']")?.textContent).toBe("no share of the limit");
    expect(container.querySelector("[data-chart-value='z:share']")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(Array.from(container.querySelectorAll("td.none")).filter((c) => c.textContent === "not computed")).toHaveLength(2);
  });
});

describe("Meter units", () => {
  it("the table says the unit the picture prints (and 'no unit' when there is none)", () => {
    const { container } = view([
      { id: "u", label: "cost", used: m(1), limit: m(2), unit: "USD" },
      { id: "n", label: "jobs", used: m(1), limit: m(2) },
    ]);
    expect(container.querySelector("[data-meter-numbers='u']")?.textContent.replace(/\s+/g, " ")).toContain("of 2 USD");
    expect(container.querySelector("[data-meter-numbers='n']")?.textContent.replace(/\s+/g, " ")).not.toMatch(/of 2 \w/);
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    const rows = Array.from(container.querySelectorAll("tbody tr")).map((r) => Array.from(r.children).map((c) => c.textContent));
    expect(container.querySelector("thead")?.textContent).toContain("Unit");
    expect(rows.map((r) => r[3])).toEqual(["USD", "no unit"]);
  });

  it("used and limit in different units: no share, no fill, a hatched track and the reason in words (picture, description, table)", () => {
    const { container } = view([{ id: "x", label: "mixed", used: m(3), limit: m(2000), unitConflict: "used and limit are in different units" }]);
    expect(container.querySelector("[data-meter-fill], [data-condition-word]")).toBeNull();
    expect(container.querySelector("[data-chart-value='x:share']")).toBeNull();
    expect(container.querySelector("[data-gap-mark]")).not.toBeNull();
    expect(container.querySelector("[data-no-condition='x']")?.textContent).toContain("used and limit are in different units");
    expect(container.querySelector("desc")?.textContent).toContain("mixed: not computed, used and limit are in different units.");
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(container.querySelector("tbody")?.textContent).toContain("unknown (used and limit are in different units)");
    expect(container.querySelector("[data-table-value='x:share']")).toBeNull();
  });
});
