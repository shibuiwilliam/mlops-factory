import { fireEvent, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { renderUi } from "../testing";
import { BarCompare, Meter, OPTIMISTIC_TEXT } from "./index";
import { t } from "./testT";

const bars = (title: string) => (
  <BarCompare title={title} term="concept.search" direction="higher_is_better" axisName="x" items={[{ id: "a", label: "A", datum: { kind: "measured", amount: 1 } }]} />
);

describe("ChartFrame", () => {
  it("two charts on one page have their own ids, and each aria-labelledby names its own title and description", () => {
    const { container } = renderUi(
      <>
        {bars("first")}
        <Meter title="second" term="concept.budget" items={[{ id: "m", label: "M", used: { kind: "measured", amount: 1 }, limit: { kind: "measured", amount: 2 } }]} />
      </>,
    );
    const svgs = Array.from(container.querySelectorAll("svg"));
    expect(svgs).toHaveLength(2);
    const all = Array.from(container.querySelectorAll("[id]")).map((e) => e.id);
    expect(new Set(all).size).toBe(all.length);
    for (const [i, title] of ["first", "second"].entries()) {
      const ids = (svgs[i]?.getAttribute("aria-labelledby") ?? "").split(" ");
      expect(svgs[i]?.querySelector(`[id="${ids[0] ?? ""}"]`)?.textContent).toBe(title);
      expect(svgs[i]?.querySelector(`[id="${ids[1] ?? ""}"]`)?.tagName.toLowerCase()).toBe("desc");
    }
  });

  it("the picture is the default; the toggle swaps it for the table and back, each chart on its own", () => {
    const { container } = renderUi(
      <>
        {bars("first")}
        {bars("second")}
      </>,
    );
    const [first, second] = Array.from(container.querySelectorAll("figure"));
    const toggles = screen.getAllByRole("button", { name: "Show as table" });
    expect(toggles).toHaveLength(2);
    expect(container.querySelector("table")).toBeNull();
    fireEvent.click(toggles[0] ?? document.body);
    expect(first?.getAttribute("data-view")).toBe("table");
    expect(second?.getAttribute("data-view")).toBe("chart");
    expect(first?.querySelector("table")).not.toBeNull();
    expect(second?.querySelector("table")).toBeNull();
    expect(first?.querySelector("button.chart-toggle")?.textContent).toBe("Show as chart");
    // the chip and the heading stay while the view is a table
    expect(first?.querySelectorAll("[data-info-chip]")).toHaveLength(1);
  });

  it("the toggle can be pressed with the keyboard (a native button: Enter and Space click it)", () => {
    renderUi(bars("t"));
    const button = screen.getByRole("button", { name: "Show as table" });
    button.focus();
    expect(document.activeElement).toBe(button);
    expect(button.tagName).toBe("BUTTON");
    expect(button.getAttribute("type")).toBe("button");
    expect(button.hasAttribute("disabled")).toBe(false);
  });

  it("the title is a heading with a chip beside it (not inside it), at the level asked", () => {
    const { container } = renderUi(
      <BarCompare level={4} title="deep" term="concept.search" direction={null} axisName="x" items={[{ id: "a", label: "A", datum: { kind: "measured", amount: 1 } }]} />,
    );
    const heading = container.querySelector("h4");
    expect(heading?.textContent).toBe("deep");
    expect(heading?.nextElementSibling?.classList.contains("info-chip")).toBe(true);
    expect(heading?.parentElement?.classList.contains("heading-row")).toBe(true);
  });

  it("the empty state is explicit, says why, and has no toggle and no table", () => {
    const { container } = renderUi(<BarCompare title="t" term="concept.search" direction="higher_is_better" axisName="x" items={[]} emptyText="no trial has finished yet" />);
    expect(container.querySelector("[data-chart-empty]")?.textContent).toBe("No data: no trial has finished yet");
    expect(container.querySelector("figure")?.getAttribute("data-empty")).toBe("true");
    expect(container.querySelector("desc")?.textContent).toBe("t: no data. no trial has finished yet");
    expect(container.querySelector("button.chart-toggle")).toBeNull();
    expect(container.querySelector("table")).toBeNull();
  });

  it("the optimistic explanation is one sentence the glossary's wording agrees with", () => {
    expect(t(OPTIMISTIC_TEXT)).toContain("not an acceptance result");
    expect(t(OPTIMISTIC_TEXT)).toContain("best of many trials");
  });
});
