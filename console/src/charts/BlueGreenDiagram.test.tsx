import { fireEvent, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { renderUi } from "../testing";
import { BlueGreenDiagram, type AbOverlay, type SlotView } from "./index";

const w = (amount: number) => ({ kind: "measured", amount }) as const;
const BLUE: SlotView = { slot: "blue", status: "active", version: 7, digest: `sha256:${"ab".repeat(32)}`, weight: w(100) };
const GREEN: SlotView = { slot: "green", status: "green_ready", version: 8, digest: `sha256:${"cd".repeat(32)}`, weight: w(0) };
const AB: AbOverlay = { experimentId: "ab-1", status: "running", arms: [{ id: "c", label: "control", role: "control", weight: w(50) }, { id: "t", label: "treatment", role: "treatment", weight: w(50) }] };

function view(slots: SlotView[], ab?: AbOverlay | null, generation?: number | null) {
  return renderUi(<BlueGreenDiagram title="serving" term="concept.routes" slots={slots} ab={ab} routeGeneration={generation} />);
}
const num = (el: Element | null, name: string) => Number(el?.getAttribute(name));

describe("BlueGreenDiagram slots", () => {
  it("shows both slots with state, version, digest (shortened, whole in the title) and the route weight", () => {
    const { container } = view([BLUE, GREEN], AB, 12);
    const blue = container.querySelector("[data-slot='blue']");
    const green = container.querySelector("[data-slot='green']");
    expect(blue?.textContent).toContain("Blue slot");
    expect(green?.textContent).toContain("Green slot");
    expect(container.querySelector("[data-slot-state='blue']")?.textContent).toBe("state: active");
    expect(container.querySelector("[data-slot-state='green']")?.textContent).toBe("state: green_ready");
    expect(container.querySelector("[data-chart-value='blue:version']")?.textContent).toBe("7");
    expect(container.querySelector("[data-chart-value='blue:weight']")?.textContent).toBe("100");
    expect(container.querySelector("[data-chart-value='green:weight']")?.textContent).toBe("0"); // a measured 0 stays a 0
    expect(container.querySelector("[data-chart-value='route-generation']")?.textContent).toBe("12");
    expect(blue?.textContent).toContain("sha256:abababab");
    expect(blue?.textContent).toContain("…");
    expect(blue?.textContent).toContain(`sha256:${"ab".repeat(32)}`); // in a title
    expect(blue?.getAttribute("data-receives")).toBe("yes");
    expect(green?.getAttribute("data-receives")).toBe("no");
    expect(blue?.textContent).toContain("receives traffic");
    expect(green?.textContent).toContain("no traffic");
  });

  it("the slot that receives traffic has a thicker border, and the two slots differ in shape as well as name", () => {
    const { container } = view([BLUE, GREEN]);
    expect(container.querySelector("[data-slot-box='blue']")?.getAttribute("class")).toContain("chart-slot-live");
    expect(container.querySelector("[data-slot-box='green']")?.getAttribute("class")).not.toContain("chart-slot-live");
    expect(container.querySelector("[data-slot='blue'] rect.chart-slot-glyph")).not.toBeNull(); // a square
    expect(container.querySelector("[data-slot='green'] circle.chart-slot-glyph")).not.toBeNull(); // a circle
  });

  it("the router sits above both slots and an arrow leads to each, ending on the slot's top edge", () => {
    const { container } = view([BLUE, GREEN]);
    const routerBottom = num(container.querySelector(".chart-router"), "y") + num(container.querySelector(".chart-router"), "height");
    for (const name of ["blue", "green"]) {
      expect(num(container.querySelector(`[data-slot-box='${name}']`), "y")).toBeGreaterThan(routerBottom);
      const tip = (container.querySelector(`[data-edge='router>${name}'] .chart-arrow`)?.getAttribute("points") ?? "").split(" ")[0]?.split(",").map(Number) ?? [];
      expect(tip[1]).toBeCloseTo(num(container.querySelector(`[data-slot-box='${name}']`), "y"));
    }
  });

  it("a slot that is missing is a dashed box that says 'not recorded', and a missing field says so", () => {
    const { container } = view([{ slot: "blue", status: null, version: null, digest: null, weight: null }]);
    expect(container.querySelector("[data-slot-box='green']")?.getAttribute("class")).toContain("chart-slot-missing");
    expect(container.querySelector("[data-slot-state='green']")?.textContent).toBe("state not recorded");
    expect(container.querySelector("[data-slot='blue']")?.textContent).toContain("version not recorded");
    expect(container.querySelector("[data-slot='blue']")?.textContent).toContain("digest not recorded");
    expect(container.querySelector("[data-slot='blue']")?.textContent).toContain("traffic not known");
    expect(container.querySelector("[data-gap-word='blue:weight']")?.textContent).toContain("weight not recorded");
    expect(container.querySelector("[data-route-generation]")?.textContent).toBe("route generation not recorded");
  });

  it("a weight that was not measured is hatched with its reason; one outside 0..100 is not drawn as a number", () => {
    const { container } = view([
      { ...BLUE, weight: { kind: "not_measured", reason: "not_arrived" } },
      { ...GREEN, weight: w(140) },
    ]);
    expect(container.querySelector("[data-chart-value='blue:weight'], [data-chart-value='green:weight']")).toBeNull();
    expect(container.querySelector("[data-chart-gaps]")?.textContent).toContain("Blue slot route weight: not measured: not arrived");
    expect(container.querySelector("[data-chart-gaps]")?.textContent).toContain("Green slot route weight: not measured: outside 0 to 100");
    expect(container.querySelector("[data-slot='blue']")?.getAttribute("data-receives")).toBe("unknown");
  });
});

describe("BlueGreenDiagram keeps A/B a separate state", () => {
  it("the A/B overlay is its own element with its own border, outside both slots", () => {
    const { container } = view([BLUE, GREEN], AB);
    const ab = container.querySelector("[data-part='ab']");
    expect(ab).not.toBeNull();
    expect(ab?.querySelector(".chart-ab")).not.toBeNull();
    expect(ab?.textContent).toContain("A/B experiment (separate from Blue-Green)");
    expect(container.querySelector("[data-slot='blue']")?.contains(ab ?? null)).toBe(false);
    expect(container.querySelector("[data-slot='green']")?.contains(ab ?? null)).toBe(false);
    expect(ab?.querySelector("[data-slot]")).toBeNull();
    expect(ab?.hasAttribute("data-slot")).toBe(false);
    expect(Array.from(container.querySelectorAll("[data-slot]")).map((g) => g.getAttribute("data-slot"))).toEqual(["blue", "green"]);
    // placed below the slots, with its own arms and allocations
    expect(num(ab?.querySelector(".chart-ab") ?? null, "y")).toBeGreaterThan(num(container.querySelector("[data-slot-box='blue']"), "y") + num(container.querySelector("[data-slot-box='blue']"), "height"));
    expect(container.querySelector("[data-chart-value='ab:c']")?.textContent).toBe("50");
    const bars = ab?.querySelectorAll("[data-ab-bar]") ?? [];
    expect(bars).toHaveLength(2);
    expect(num(bars[0] ?? null, "width")).toBeGreaterThan(0);
    expect(container.querySelector("[data-chart-key]")?.textContent).toContain("separate state");
  });

  it("changing the A/B experiment does not change the Blue-Green part of the drawing", () => {
    const withAb = view([BLUE, GREEN], AB).container;
    const without = view([BLUE, GREEN], null).container;
    const slots = (c: Element) => Array.from(c.querySelectorAll("[data-slot]")).map((s) => new XMLSerializer().serializeToString(s));
    expect(slots(withAb)).toEqual(slots(without));
  });

  it("no A/B recorded says so, in the picture and in the table, and invents no split", () => {
    const { container } = view([BLUE, GREEN], null);
    expect(container.querySelector("[data-part='ab']")?.getAttribute("data-ab")).toBe("none");
    expect(container.querySelector("[data-part='ab']")?.textContent).toContain("A/B experiment: not recorded");
    expect(container.querySelector("[data-ab-arm]")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(container.querySelector("[data-ab='none']")?.textContent).toBe("A/B experiment: not recorded.");
    expect(view([BLUE, GREEN]).container.querySelector("[data-part='ab']")?.getAttribute("data-ab")).toBe("none");
  });

  it("an arm whose allocation was not measured is hatched with its words, never a bar", () => {
    const { container } = view([BLUE, GREEN], { arms: [{ id: "c", label: "control", weight: { kind: "refused", reason: "unreadable" } }] });
    expect(container.querySelector("[data-ab-bar='c']")).toBeNull();
    expect(container.querySelector("[data-ab-arm='c'] [data-gap-mark]")).not.toBeNull();
    expect(container.querySelector("[data-chart-gaps]")?.textContent).toContain("A/B arm control allocation: refused: unreadable");
  });

  it("an experiment with no arms says so", () => {
    const { container } = view([BLUE, GREEN], { arms: [] });
    expect(container.querySelector("[data-part='ab']")?.textContent).toContain("no arms recorded");
  });
});
