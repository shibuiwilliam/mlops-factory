/// <reference types="node" />
/**
 * A family added after M11, on the REAL backend's answers (V05-S2).
 * `tests/unit/test_v05_quick_descriptors.py` runs the real quick pipeline with a fictional family registered by a
 * descriptor only, serves the project with the real console, records the answers of `GET /api/quick` and
 * `GET /api/quick/{run}` into a JSON file and runs this file with `V05_LIVE_FIXTURES` set to it. Without that variable
 * these tests are skipped here (vitest reports them as skipped, not passed); the Python test fails unless both ran
 * and passed.
 *
 * What is checked: the typed client accepts a family word it has no entry for, and the detail screen shows it by its
 * own word (the families table and the model family), without refusing the answer or failing to render; the warning
 * about a family the run could not use (`family_unavailable`) is listed like every other warning code.
 */
import { readFileSync } from "node:fs";
import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createApiClient, json, renderApp, scriptedFetch, type Call } from "./testing";

interface Recorded {
  readonly run_id: string;
  readonly family: string;
  readonly warning: string;
  readonly answers: Record<string, { status: number; body: unknown }>;
}
const file = process.env.V05_LIVE_FIXTURES;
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

const view = () => screen.getByLabelText("View");

describe.skipIf(recorded === null)("a quick run whose family was added by a descriptor", () => {
  it("the typed client accepts the family word in the real detail", async () => {
    if (recorded === null) throw new Error("no recorded answers");
    const { fetch } = liveApp(recorded);
    const detail = await createApiClient(fetch).quickDetail(recorded.run_id);
    expect(detail.families.map((f) => f.family)).toContain(recorded.family);
    expect(detail.best_family).toBe(recorded.family);
    expect(detail.model_family).toBe(recorded.family);
  });

  it("the detail screen shows the family by its own word in the families table and as the model family", async () => {
    if (recorded === null) throw new Error("no recorded answers");
    const r = recorded;
    const { fetch } = liveApp(r);
    renderApp(createApiClient(fetch), `/quick/${r.run_id}`);
    const table = await screen.findByRole("table", { name: "Model families of the search" });
    const row = table.querySelector(`tr[data-family='${r.family}']`) as HTMLElement;
    expect(row.querySelector("code")?.textContent).toBe(r.family);
    const fact = [...view().querySelectorAll("dt")].find((d) => d.textContent.startsWith("Model family"));
    expect(fact?.nextElementSibling?.textContent).toContain(r.family);
  });

  it("the detail screen lists the warning about a family the run could not use", async () => {
    if (recorded === null) throw new Error("no recorded answers");
    const r = recorded;
    const { fetch } = liveApp(r);
    renderApp(createApiClient(fetch), `/quick/${r.run_id}`);
    await screen.findByRole("table", { name: "Model families of the search" });
    expect(view().querySelector(`tr[data-warning='${r.warning}']`)).not.toBeNull();
  });
});
