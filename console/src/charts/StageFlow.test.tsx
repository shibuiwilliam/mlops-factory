import { fireEvent, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { renderUi } from "../testing";
import { STAGE_WORD, StageFlow, type FlowStage, type StageStatus } from "./index";
import { t } from "./testT";

const STATUSES: StageStatus[] = ["succeeded", "ran", "cache_hit", "failed", "running", "pending", "cancelled", "unknown"];
const stage = (id: string, status: StageStatus, seconds?: FlowStage["seconds"]): FlowStage => ({ id, label: id, status, seconds });
const view = (stages: FlowStage[]) => renderUi(<StageFlow title="pipeline" term="concept.workflow" stages={stages} />);
const num = (el: Element | null, name: string) => Number(el?.getAttribute(name));
/** What a text element shows (not the `<title>` it carries, which is what a hover would say). */
const own = (el: Element | null) =>
  Array.from(el?.childNodes ?? [])
    .filter((n) => n.nodeType === Node.TEXT_NODE)
    .map((n) => n.textContent)
    .join("")
    .trim();

describe("StageFlow statuses", () => {
  it("every status has its own word, and the shape of its icon differs from the others' where the meaning differs", () => {
    const { container } = view(STATUSES.map((s) => stage(s, s, { kind: "measured", amount: 1 })));
    const words = STATUSES.map((s) => container.querySelector(`[data-stage-word='${s}']`)?.textContent);
    expect(words).toEqual(STATUSES.map((s) => t(STAGE_WORD[s])));
    expect(new Set(words.filter((w) => w !== "succeeded" && w !== "ran")).size).toBe(6);
    // the icon markup (its shape) is different for every status that means something different
    const shape = (s: StageStatus) => {
      const icon = container.querySelector(`[data-stage='${s}'] .chart-icon, [data-stage='${s}'] .chart-icon-text`);
      // the structure of the icon (its element and the elements it is made of), not where it sits
      return [icon, ...(icon?.querySelectorAll("*") ?? [])].map((el) => el?.tagName).join(">");
    };
    const shapes = STATUSES.filter((s) => s !== "ran").map(shape);
    expect(new Set(shapes).size).toBe(shapes.length);
    expect(shape("ran")).toBe(shape("succeeded")); // ran and succeeded both executed
    // the box outline differs too (dashed for waiting, thick for failed)
    const cls = (s: StageStatus) => container.querySelector(`[data-stage-box='${s}']`)?.getAttribute("class");
    expect(cls("failed")).toContain("chart-stage-failed");
    expect(cls("pending")).toContain("chart-stage-pending");
    expect(cls("cache_hit")).toContain("chart-stage-cache");
  });

  it("durations are printed with the number display; a tiny one is <0.001, not 0", () => {
    const { container } = view([stage("a", "succeeded", { kind: "measured", amount: 12.3456789 }), stage("b", "cache_hit", { kind: "measured", amount: 0.0004 }), stage("c", "ran", { kind: "measured", amount: 0 })]);
    expect(container.querySelector("[data-chart-value='a:seconds']")?.textContent).toBe("12.346");
    expect(container.querySelector("[data-chart-value='b:seconds']")?.textContent).toBe("<0.001");
    expect(container.querySelector("[data-chart-value='c:seconds']")?.textContent).toBe("0"); // a measured zero stays a zero
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(container.querySelector("[data-table-value='b:seconds']")?.textContent).toBe("<0.001");
  });

  it("a stage with no recorded duration says so in the picture as the table does (never 0), whatever its status", () => {
    const { container } = view([stage("a", "succeeded", null), stage("b", "pending", null), stage("c", "running"), stage("d", "failed", { kind: "refused", reason: "unreadable" })]);
    expect(own(container.querySelector("[data-stage-gap='a']"))).toBe("time not recorded");
    expect(own(container.querySelector("[data-stage-gap='b']"))).toBe("time not recorded"); // pending
    expect(own(container.querySelector("[data-stage-gap='c']"))).toBe("time not recorded"); // running
    expect(own(container.querySelector("[data-stage-gap='d']"))).toBe("refused");
    expect(container.querySelector("[data-chart-value]")).toBeNull();
    expect(container.querySelector("[data-chart-gaps]")?.textContent).toContain("d: duration refused: unreadable");
    expect(container.querySelectorAll("[data-gap-mark]")).toHaveLength(1);
  });
});

describe("StageFlow layout", () => {
  it("is left to right, then wraps; one connector between each pair, an elbow where it wraps", () => {
    const { container } = view(Array.from({ length: 7 }, (_, i) => stage(`s${i}`, "succeeded", { kind: "measured", amount: i })));
    const box = (id: string) => container.querySelector(`[data-stage-box='${id}']`);
    const xs = [0, 1, 2].map((i) => num(box(`s${i}`), "x"));
    expect(xs[0]).toBeLessThan(xs[1] ?? 0);
    expect(xs[1]).toBeLessThan(xs[2] ?? 0);
    expect(num(box("s3"), "x")).toBeCloseTo(xs[0] ?? 0); // the fourth starts a new row under the first
    expect(num(box("s3"), "y")).toBeGreaterThan(num(box("s0"), "y"));
    expect(num(box("s2"), "y")).toBeCloseTo(num(box("s0"), "y"));
    expect(container.querySelectorAll(".chart-edge")).toHaveLength(6);
    const wrap = container.querySelector("[data-edge='s2>s3'] polyline");
    expect(wrap).not.toBeNull();
    expect(container.querySelector("[data-edge='s0>s1'] line")).not.toBeNull();
    // every box fits the viewBox
    const width = Number((container.querySelector("svg")?.getAttribute("viewBox") ?? "").split(" ")[2]);
    for (const id of ["s0", "s1", "s2", "s3", "s6"]) expect(num(box(id), "x") + num(box(id), "width")).toBeLessThanOrEqual(width);
  });

  it("the stage's whole label is in a title and in the table when it is cut", () => {
    const long = "a stage with a label that is far too long for its box";
    const { container } = view([stage("l", "succeeded", null), { ...stage("m", "pending"), label: long }]);
    expect(container.querySelector("[data-label-id='m'] title")?.textContent).toBe(long);
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(container.querySelector("tbody")?.textContent).toContain(long);
  });

  it("one stage is a flow of one with no connector", () => {
    const { container } = view([stage("only", "running")]);
    expect(container.querySelector(".chart-edge")).toBeNull();
    expect(container.querySelector("desc")?.textContent).toContain("1 stage,");
  });
});
