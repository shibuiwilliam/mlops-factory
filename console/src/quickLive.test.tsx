/// <reference types="node" />
/**
 * The Quick screens on the REAL backend's answers (Y31).
 * `tests/integration/test_y31_quick_console.py` runs the real quick pipeline once on a small synthetic table in a
 * temporary project, serves it with the real console, records the answers of `GET /api/quick` and
 * `GET /api/quick/{run}` into a JSON file and runs this file with `Y31_LIVE_FIXTURES` set to it. Without that variable
 * these tests are skipped here (vitest reports them as skipped, not passed); the integration test fails unless every one
 * of them ran and passed.
 *
 * What is checked: the typed client accepts the real answers; the list and the detail render what the answers say
 * (the numbers rounded to three decimals with the exact value in `data-raw`, the four verdict words, the datetimes in
 * the shape `yyyy-mm-dd hh:mm:ss (zone)`, "dev only", "used once", "optimistic", the small-sample caution for a test part
 * under 200 rows, the commands as text and never as a control), and none of the words a ruling would use.
 */
import { readFileSync } from "node:fs";
import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createApiClient, json, renderApp, scriptedFetch, type Call } from "./testing";

interface Recorded {
  readonly run_id: string;
  readonly answers: Record<string, { status: number; body: unknown }>;
}
const file = process.env.Y31_LIVE_FIXTURES;
const recorded: Recorded | null = file === undefined || file === "" ? null : (JSON.parse(readFileSync(file, "utf-8")) as Recorded);

function liveApp(r: Recorded) {
  return scriptedFetch(
    new Proxy({}, {
      get: () => (call: Call) => {
        const path = call.url.split("?")[0] ?? "";
        const found = r.answers[path];
        if (found === undefined) throw new Error(`a request the recording does not have: ${call.url}`);
        return json(found.status, found.body);
      },
      has: () => true,
    }),
  );
}

const TIME = /^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \(.+\)$/;
const RULING = /合格|不合格|配備可|因果|\bpass(ed)?\b|\bdeployable\b|\bcausal\b/i;
const view = () => screen.getByLabelText("View");

describe.skipIf(recorded === null)("the Quick screens on the real backend's answers", () => {
  it("the typed client accepts the real list and the real detail", async () => {
    if (recorded === null) throw new Error("no recorded answers");
    const { fetch } = liveApp(recorded);
    const api = createApiClient(fetch);
    const list = await api.quickRuns({ limit: 50, offset: 0 });
    const item = list.items?.find((i) => i.run_id === recorded.run_id);
    expect(item?.run_state).toBe("succeeded");
    const detail = await api.quickDetail(recorded.run_id);
    expect(detail.item.run_id).toBe(recorded.run_id);
    expect(detail.steps.map((s) => s.step_state)).toEqual(Array<string>(10).fill("done"));
  });

  it("the list shows the run with rounded numbers, the datetime shape and one of the four verdict words", async () => {
    if (recorded === null) throw new Error("no recorded answers");
    const r = recorded;
    const { fetch } = liveApp(r);
    renderApp(createApiClient(fetch), "/quick");
    const table = await screen.findByRole("table", { name: "Quick runs, newest first" });
    const row = table.querySelector(`tr[data-run='${r.run_id}']`) as HTMLElement;
    expect(row.getAttribute("data-run-state")).toBe("succeeded");
    const num = row.querySelector("[data-metric='test_value'] .measure-value") as HTMLElement;
    const raw = num.querySelector("[data-raw]")?.getAttribute("data-raw") ?? num.textContent;
    expect(Number(raw)).toBeGreaterThan(0);
    const shown = (num.querySelector("[data-raw]") ?? num).textContent;
    expect(shown).toMatch(/^(?:<0\.001|\d+(?:\.\d{1,3})?)$/);
    for (const cell of [row.querySelector("td:nth-child(6) .badge"), row.querySelector("td:nth-child(7) .badge")]) {
      expect(["better", "worse", "no_detectable_difference", "inconclusive"]).toContain(cell?.getAttribute("data-status"));
    }
    expect(row.querySelector("td:nth-child(8)")?.textContent ?? "").toMatch(TIME);
    expect(view().querySelector("[data-dev-only]")?.textContent).toContain("Dev only");
    expect(view().querySelector("[data-test-once]")).not.toBeNull();
    expect(view().querySelector("[data-optimistic-note]")).not.toBeNull();
    expect(view().querySelector("[data-start-command] code")?.textContent).toContain("uv run factory quick run --data");
    expect(view().textContent).not.toMatch(RULING);
  });

  it("the detail shows ten steps, the counts, the baselines and the notes of a dev result", async () => {
    if (recorded === null) throw new Error("no recorded answers");
    const r = recorded;
    const { fetch } = liveApp(r);
    renderApp(createApiClient(fetch), `/quick/${r.run_id}`);
    await screen.findByRole("table", { name: "The ten steps and their state" });
    expect(view().querySelectorAll("tr[data-step]")).toHaveLength(10);
    expect(view().querySelectorAll("tr[data-step-state='done']")).toHaveLength(10);
    expect(view().querySelector("[data-metric='train_count'] .measure-value")?.textContent).toMatch(/^\d+$/);
    expect(view().querySelector("tr[data-baseline='dummy']")).not.toBeNull();
    expect(view().querySelector("tr[data-baseline='linear']")).not.toBeNull();
    // the table is a few dozen rows, under 200 test rows: the caution is on the screen
    expect(view().querySelector("[data-small-sample]")?.textContent).toContain("fewer than 200 rows");
    expect(view().querySelector("[data-importance-model]")?.textContent).toContain("search-stage model");
    expect(view().querySelector("[data-experiment]")?.textContent).toBe(`quick/${r.run_id}`);
    expect(view().querySelector("[data-report-path]")?.textContent).toBe(`.factory/reports/quick/${r.run_id}`);
    const kinds = [...view().querySelectorAll("tr[data-event-kind]")].map((e) => e.getAttribute("data-event-kind"));
    expect(kinds[0]).toBe("started");
    expect(kinds.at(-1)).toBe("finished");
    expect(kinds.filter((k) => k === "step_done")).toHaveLength(10);
    for (const cell of view().querySelectorAll("tr[data-event-kind] td:nth-child(2)")) expect(cell.textContent).toMatch(TIME);
    const commands = [...view().querySelectorAll("tr[data-command-kind] code")].map((c) => c.textContent);
    expect(commands).toContain(`uv run factory quick report ${r.run_id}`);
    expect(view().querySelector("[data-panel='quick-commands'] a, [data-panel='quick-commands'] form")).toBeNull();
    expect(view().textContent).not.toMatch(RULING);
  });
});
