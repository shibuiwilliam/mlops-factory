import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { isBlank, isMeasure, isRow } from "./api/validate";
import { MeasureValue } from "./components/MeasureValue";
import { RowsTable } from "./components/RowsTable";
import { createApiClient, json, renderApp, renderUi, scriptedFetch } from "./testing";
import { candidateItem, candidates, jobs, measured, readRoutes, row } from "./testFixtures";

const BLANKS = ["", "   ", "​", " ", "\t\n", "﻿", "​ ⁠"];

describe("a blank string never reaches a cell", () => {
  it.each(BLANKS)("isBlank(%j)", (text) => {
    expect(isBlank(text)).toBe(true);
  });
  it("a real word is not blank", () => {
    expect(isBlank("a")).toBe(false);
    expect(isBlank(" 0 ")).toBe(false);
  });

  it.each(BLANKS)("isMeasure refuses a measured string value %j", (text) => {
    expect(isMeasure(measured("model", text, "name"))).toBe(false);
  });
  it.each(BLANKS)("isMeasure refuses a blank metric, unit or note %j", (text) => {
    expect(isMeasure({ ...measured("m", 1), metric: text })).toBe(false);
    expect(isMeasure({ ...measured("m", 1), unit: text })).toBe(false);
    expect(isMeasure({ ...measured("m", 1), note: text })).toBe(false);
  });
  it("a number is still a value (0 included)", () => {
    expect(isMeasure(measured("m", 0))).toBe(true);
  });

  it.each(BLANKS)("a view given a measured value %j shows 'unexpected answer', not a blank cell", async (text) => {
    const bad = { ...jobs([row("row-0000000000f1", { values: [measured("age", text, "s")] })]) };
    const { fetch } = scriptedFetch(readRoutes({ "GET /api/ledger/jobs": () => json(200, bad) }));
    renderApp(createApiClient(fetch), "/ledger");
    await waitFor(() => {
      expect(document.querySelector("[role='alert'][data-kind='unexpected']")).not.toBeNull();
    });
    expect(document.body.querySelectorAll("table.rows [data-metric='age']")).toHaveLength(0);
  });

  it.each(BLANKS)("MeasureValue never renders an empty value (%j if it were given one)", (text) => {
    const { container } = renderUi(<MeasureValue measure={measured("model", text, "name")} />);
    // the guard keeps such a measure out; if one got here anyway the state and metric are still words
    expect(container.querySelector("[data-state]")?.textContent.trim().length).toBeGreaterThan(0);
  });

  it.each(BLANKS)("a dimension value %j is rendered as 'not provided', never as an empty <dd>", (text) => {
    const r = row("row-000000000001", { dimensions: { case: text, job: null } });
    expect(isRow(r)).toBe(true); // a display-only quirk does not black out the page
    const { container } = renderUi(<RowsTable caption="x" rows={[r]} />);
    const dds = [...container.querySelectorAll("dd")];
    expect(dds).toHaveLength(2);
    for (const dd of dds) expect(dd.textContent).toBe("not provided");
  });

  it("a dimension name that is blank is shown as 'unnamed'", () => {
    const { container } = renderUi(<RowsTable caption="x" rows={[row("row-000000000001", { dimensions: { "​": "x" } })]} />);
    expect(container.querySelector("dt")?.textContent).toBe("unnamed");
  });

  it.each(BLANKS)("candidate text fields %j are shown as 'not provided'", async (text) => {
    const { fetch } = scriptedFetch(
      readRoutes({ "GET /api/candidates": () => json(200, candidates([candidateItem({ model_id: text, schema_version: text, created_at: text })])) }),
    );
    renderApp(createApiClient(fetch), "/models");
    await screen.findByRole("table", { name: "Candidates" });
    const cell = document.querySelector("table.rows tbody th + td") as HTMLElement;
    expect(cell.textContent).toBe("case: anomaly_demo · model: not provided · schema: not provided");
  });
});
