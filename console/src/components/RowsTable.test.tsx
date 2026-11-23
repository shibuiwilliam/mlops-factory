import { screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { DIGEST_A, measured, notMeasured, refused, row } from "../testFixtures";
import { renderUi } from "../testing";
import { RowsTable } from "./RowsTable";

describe("RowsTable", () => {
  it("has a caption and column headers, and a row header per row", () => {
    renderUi(<RowsTable caption="Jobs" rows={[row("row-000000000001")]} />);
    expect(screen.getByRole("table", { name: "Jobs" })).toBeTruthy();
    expect(screen.getAllByRole("columnheader").map((h) => h.textContent)).toEqual(["Row", "Dimensions", "Values"]);
    expect(screen.getAllByRole("rowheader")).toHaveLength(1);
  });

  it("shows each value with its state, never a blank cell", () => {
    renderUi(
      <RowsTable
        caption="x"
        rows={[row("row-000000000001", { values: [measured("jobs", 0), notMeasured("age", "unknown", "s"), refused("digest", "integrity_mismatch", "digest")], dimensions: {} })]}
      />,
    );
    const cells = screen.getAllByRole("cell");
    expect(cells[0]?.textContent).toBe("no dimensions");
    const values = cells[1]?.textContent ?? "";
    expect(values).toContain("measured");
    expect(values).toContain("not measured");
    expect(values).toContain("refused");
    expect(values).toContain("integrity mismatch");
  });

  it("marks a row with a refused value as a refused row", () => {
    renderUi(<RowsTable caption="x" rows={[row("row-000000000001", { values: [refused("row", "unreadable", "row")] })]} />);
    const tr = screen.getAllByRole("row")[1];
    expect(tr?.getAttribute("data-refused")).toBe("true");
    expect(within(tr as HTMLElement).getByText(/refused row/)).toBeTruthy();
  });

  it("a row with no value says so, a null dimension says not provided, a digest dimension is a digest", () => {
    renderUi(<RowsTable caption="x" rows={[row("row-000000000001", { values: [], dimensions: { candidate: DIGEST_A, release_id: null } })]} />);
    expect(screen.getByText("no values")).toBeTruthy();
    expect(screen.getByText("not provided")).toBeTruthy();
    expect(document.querySelector("code")?.getAttribute("title")).toBe(DIGEST_A);
  });

  it("shows simulated and mixed provenance", () => {
    renderUi(<RowsTable caption="x" rows={[row("row-000000000001", { provenance: "simulated" }), row("row-000000000002", { provenance: "mixed" })]} />);
    expect(screen.getByText("simulated")).toBeTruthy();
    expect(screen.getByText("mixed")).toBeTruthy();
  });

  it("dimension names and values are text (markup and javascript: are inert)", () => {
    const { container } = renderUi(
      <RowsTable caption="x" rows={[row("row-000000000001", { dimensions: { case: "<img src=x onerror=alert(1)>", scope: "javascript:alert(1)" } })]} />,
    );
    expect(container.textContent).toContain("<img src=x onerror=alert(1)>");
    expect(container.textContent).toContain("javascript:alert(1)");
    expect(container.querySelector("img, a, [href], script")).toBeNull();
  });
});
