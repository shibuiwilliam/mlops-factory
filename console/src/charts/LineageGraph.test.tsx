import { fireEvent, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { renderUi } from "../testing";
import { LineageGraph, NOT_RECORDED, type LineageEdge, type LineageNode } from "./index";
import { layerOf } from "./LineageGraph";
import { t } from "./testT";
import { internalPath } from "./ui";

const CHAIN: LineageNode[] = ["data", "split", "train", "candidate", "evaluation", "permit", "release"].map((kind) => ({ id: kind, label: kind, kind, ref: `sha256:${kind}` }));
const EDGES: LineageEdge[] = CHAIN.slice(1).map((n, i) => ({ from: CHAIN[i]?.id ?? "", to: n.id, label: `step ${i}` }));
const view = (nodes: LineageNode[], edges: LineageEdge[]) => renderUi(<LineageGraph title="lineage" term="concept.candidate" nodes={nodes} edges={edges} />);
const num = (el: Element | null, name: string) => Number(el?.getAttribute(name));
const rectOf = (c: Element, id: string) => c.querySelector(`[data-node='${id}'] rect`);

describe("LineageGraph structure", () => {
  it("draws data to release in order, top to bottom, with an arrow and a label per edge", () => {
    const { container } = view(CHAIN, EDGES);
    const ys = CHAIN.map((n) => num(rectOf(container, n.id), "y"));
    ys.slice(1).forEach((y, i) => {
      expect(y).toBeGreaterThan(ys[i] ?? 0);
    });
    expect(container.querySelectorAll(".chart-edge")).toHaveLength(6);
    expect(container.querySelectorAll(".chart-arrow")).toHaveLength(6);
    expect(Array.from(container.querySelectorAll("[data-edge-label]")).map((e) => e.textContent.trim())).toEqual(EDGES.map((e) => e.label));
    // the arrow's tip is on the top edge of the target box
    const tip = (container.querySelector("[data-edge='data>split'] .chart-arrow")?.getAttribute("points") ?? "").split(" ")[0]?.split(",").map(Number) ?? [];
    expect(tip[1]).toBeCloseTo(num(rectOf(container, "split"), "y"));
  });

  it("a node that is recorded:false, or only named by an edge, is a dashed box that says 'not recorded'", () => {
    const { container } = view(
      [{ id: "a", label: "A", kind: "data", ref: "sha256:aaaa" }, { id: "b", label: "B", kind: "train", recorded: false }],
      [{ from: "a", to: "b" }, { from: "b", to: "ghost", label: "made" }],
    );
    for (const id of ["b", "ghost"]) {
      expect(rectOf(container, id)?.getAttribute("class")).toContain("chart-node-missing");
      expect(container.querySelector(`[data-node-ref='${id}']`)?.textContent).toBe(t(NOT_RECORDED));
      expect(container.querySelector(`[data-node='${id}']`)?.getAttribute("data-recorded")).toBe("no");
    }
    expect(rectOf(container, "a")?.getAttribute("class")).not.toContain("missing");
    expect(container.querySelector("[data-node='ghost'] text")?.textContent).toBeTruthy();
    expect(container.querySelector("desc")?.textContent).toContain("2 nodes are not recorded");
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    const rows = Array.from(container.querySelectorAll("table")[0]?.querySelectorAll("tbody tr") ?? []).map((r) => Array.from(r.children).map((c) => c.textContent));
    expect(rows.find((r) => r[0] === "ghost")).toEqual(["ghost", "unknown", "not recorded", "not recorded"]);
  });

  it("a node with no reference says so, and a reference is shortened with the whole one in the title", () => {
    const whole = `sha256:${"0123456789abcdef".repeat(4)}`;
    const { container } = view([{ id: "a", label: "A", kind: "data", ref: whole }, { id: "b", label: "B", kind: "split" }], [{ from: "a", to: "b" }]);
    expect(container.querySelector("[data-node-ref='b']")?.textContent).toBe("no reference");
    expect(container.querySelector("[data-node-ref='a']")?.textContent).toContain("…");
    expect(container.querySelector("[data-node='a'] title")?.textContent).toContain(whole);
  });

  it("two nodes at one depth sit side by side; more than three wrap to the next row", () => {
    const nodes: LineageNode[] = ["root", "a", "b", "c", "d", "e"].map((id) => ({ id, label: id, kind: "data" }));
    const edges = ["a", "b", "c", "d", "e"].map((to) => ({ from: "root", to }));
    const { container } = view(nodes, edges);
    const pos = (id: string) => [num(rectOf(container, id), "x"), num(rectOf(container, id), "y")] as const;
    expect(pos("a")[1]).toBe(pos("b")[1]);
    expect(pos("a")[0]).toBeLessThan(pos("b")[0]);
    expect(pos("d")[1]).toBeGreaterThan(pos("a")[1]); // the fourth of one layer starts a new row
    const width = Number((container.querySelector("svg")?.getAttribute("viewBox") ?? "").split(" ")[2]);
    for (const id of ["a", "b", "c", "d", "e", "root"]) expect(pos(id)[0] + num(rectOf(container, id), "width")).toBeLessThanOrEqual(width);
  });

  it("an edge that goes back (a cycle) is reported, not hidden, and does not loop forever", () => {
    const { container } = view(
      [{ id: "a", label: "A", kind: "x" }, { id: "b", label: "B", kind: "x" }],
      [{ from: "a", to: "b" }, { from: "b", to: "a" }],
    );
    expect(container.textContent).toContain("contain a cycle");
    expect(container.querySelectorAll(".chart-edge")).toHaveLength(2);
  });

  it("layerOf: longest path, sources first, a cycle flagged", () => {
    expect(layerOf(["a", "b", "c"], [{ from: "a", to: "b" }, { from: "b", to: "c" }, { from: "a", to: "c" }])).toEqual({ layers: new Map([["a", 0], ["b", 1], ["c", 2]]), cyclic: false });
    expect(layerOf(["a", "b"], [{ from: "a", to: "b" }, { from: "b", to: "a" }]).cyclic).toBe(true);
    expect(layerOf(["a"], [{ from: "a", to: "a" }]).cyclic).toBe(false); // a self edge does not move anything
  });
});

describe("LineageGraph links", () => {
  it("the picture is not interactive (role=img): the links are a list under it, focusable and announced", () => {
    const { container } = view(
      [{ id: "a", label: "A", kind: "candidate", to: "/models/sha256:abc" }, { id: "b", label: "B", kind: "x" }],
      [{ from: "a", to: "b" }],
    );
    expect(container.querySelector("svg a")).toBeNull();
    expect(container.querySelector("svg")?.getAttribute("role")).toBe("img");
    const list = container.querySelector("[data-chart-links]");
    expect(list?.getAttribute("aria-label")).toBe("Open a node");
    const anchors = list?.querySelectorAll("a") ?? [];
    expect(anchors).toHaveLength(1);
    expect(anchors[0]?.getAttribute("href")).toBe("/models/sha256:abc");
    expect(anchors[0]?.textContent).toBe("A (candidate)");
    expect(anchors[0]?.getAttribute("aria-label")).toBe("A (candidate)");
    expect(container.querySelector("[data-node='a']")?.getAttribute("data-linked")).toBe("true");
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(container.querySelectorAll("table a")).toHaveLength(1);
    expect(container.querySelectorAll("a")).toHaveLength(2); // the list stays under the table too
  });

  it("no node with a link: no list at all", () => {
    const { container } = view([{ id: "a", label: "A", kind: "x" }], []);
    expect(container.querySelector("[data-chart-links], a")).toBeNull();
  });

  it("the picture and the table say the same about a node: not recorded hides the reference in both, no reference says so in both", () => {
    const { container } = view(
      [
        { id: "u", label: "U", kind: "data", ref: "sha256:feedface", recorded: false },
        { id: "n", label: "N", kind: "data" },
        { id: "r", label: "R", kind: "data", ref: "sha256:cafe" },
      ],
      [],
    );
    const drawn = (id: string) => (container.querySelector(`[data-node-ref='${id}']`)?.textContent ?? "").trim();
    expect(drawn("u")).toBe("not recorded");
    expect(drawn("n")).toBe("no reference");
    expect(drawn("r")).toBe("sha256:cafe");
    expect(container.querySelector("[data-node='u']")?.textContent).not.toContain("feedface"); // not even in the hover title
    const [du, dn, dr] = [drawn("u"), drawn("n"), drawn("r")];
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    const cell = (label: string) => Array.from(container.querySelectorAll("table")[0]?.querySelectorAll("tbody tr") ?? []).find((r) => r.querySelector("th")?.textContent === label)?.querySelectorAll("td")[1]?.textContent;
    expect(cell("U")).toBe(du);
    expect(cell("N")).toBe(dn);
    expect(cell("R")).toBe(dr);
  });

  it("only an internal path is followed: a scheme, a host, //, javascript: or a space is never a link", () => {
    for (const bad of ["https://evil.example/x", "http://localhost/", "//evil.example", "javascript:alert(1)", "data:text/html,x", "/a b", "mailto:a@b", "models/x", "", "/\\evil"]) {
      expect(internalPath(bad), bad).toBeNull();
    }
    expect(internalPath(null)).toBeNull();
    expect(internalPath("/models/abc?x=1#top")).toBe("/models/abc?x=1#top");
    const { container } = view([{ id: "a", label: "A", kind: "x", to: "javascript:alert(1)" }, { id: "b", label: "B", kind: "x", to: "https://evil.example" }], []);
    expect(container.querySelector("a")).toBeNull();
  });
});
