/// <reference types="node" />
/**
 * The views against recorded answers of the REAL backend (Y04-S1). `tests/integration/test_y04_views.py`
 * serves a fixture project with `create_app`, records every read answer into a JSON file, and runs this
 * file with `Y04_LIVE_FIXTURES` set to it. Without that variable these tests are skipped here (vitest
 * reports them as skipped, not passed); the integration test fails unless every one of them ran and passed.
 *
 * What is checked: the runtime guards accept the real answers (no "unexpected answer"), every measure on
 * every screen shows its state, an unmeasured one never shows a value or a 0, and none of the canary
 * strings the project was seeded with (raw SMS, labels, tokens ...) appears on any screen.
 */
import { readFileSync } from "node:fs";
import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createApiClient, json, renderApp, scriptedFetch } from "./testing";

interface Recorded {
  readonly routes: Record<string, { status: number; body: unknown }>;
  readonly canaries: readonly string[];
  readonly candidate: string | null;
}

const file = process.env.Y04_LIVE_FIXTURES;
const recorded: Recorded | null = file === undefined || file === "" ? null : (JSON.parse(readFileSync(file, "utf-8")) as Recorded);

const PAGES: [string, string][] = [
  ["/", "Overview"],
  ["/cases", "Cases"],
  ["/models", "Models and candidates"],
  ["/release", "Release and deployment"],
  ["/inference", "Inference"],
  ["/monitoring", "Monitoring and review"],
  ["/ledger", "Ledger"],
];

function routesOf(r: Recorded) {
  return Object.fromEntries(Object.entries(r.routes).map(([key, v]) => [key, () => json(v.status, v.body)]));
}

async function open(path: string, heading: string) {
  if (recorded === null) throw new Error("no recorded answers");
  const { fetch, calls } = scriptedFetch(routesOf(recorded));
  renderApp(createApiClient(fetch), path);
  await screen.findByRole("heading", { level: 2, name: heading });
  await waitFor(() => {
    expect(screen.queryByText(/^Loading/)).toBeNull();
  });
  return calls;
}

describe.skipIf(recorded === null)("the views on recorded answers of the real backend", () => {
  it.each(PAGES)("%s: the answers pass the guards and every measure states its state", async (path, heading) => {
    await open(path, heading);
    // no failure panel: not "unexpected answer", not a network or HTTP error
    expect(document.querySelector("[role='alert']"), `${path}: a failure is shown`).toBeNull();
    const measures = document.querySelectorAll("[data-state]");
    expect(measures.length, `${path}: no measure rendered`).toBeGreaterThan(0);
    for (const m of measures) {
      const state = m.getAttribute("data-state");
      expect(m.textContent.trim().length, `${path}: an empty ${String(state)} measure`).toBeGreaterThan(0);
      if (state === "measured") {
        expect(m.querySelector(".measure-value")?.textContent.trim().length ?? 0, `${path}: measured without a value`).toBeGreaterThan(0);
      } else {
        expect(m.textContent).toContain(state === "refused" ? "refused" : "not measured");
        expect(m.querySelector(".measure-value"), `${path}: a value on a ${String(state)} measure`).toBeNull();
        expect(m.querySelector(".measure-reason")?.textContent.trim().length ?? 0, `${path}: no reason`).toBeGreaterThan(0);
      }
    }
  });

  it.each(PAGES)("%s: no canary string (raw text, label, token ...) appears on the screen", async (path, heading) => {
    await open(path, heading);
    const text = document.body.textContent;
    const attrs = [...document.body.querySelectorAll("*")].flatMap((el) => el.getAttributeNames().map((n) => el.getAttribute(n) ?? ""));
    for (const canary of recorded?.canaries ?? []) {
      expect(text, `${path}: ${canary}`).not.toContain(canary);
      expect(attrs.join("\n"), `${path}: ${canary} in an attribute`).not.toContain(canary);
    }
  });

  it("the candidates list shows each recorded candidate as a digest", async () => {
    await open("/models", "Models and candidates");
    const answer = recorded?.routes["GET /api/candidates"]?.body as { items: { candidate: string }[] };
    expect(answer.items.length).toBeGreaterThan(0);
    const shown = [...document.querySelectorAll("table.rows code[data-digest]")].map((c) => c.getAttribute("data-digest"));
    for (const item of answer.items) expect(shown).toContain(item.candidate);
  });

  it("the jobs list shows one row per recorded job", async () => {
    await open("/ledger", "Ledger");
    const answer = recorded?.routes["GET /api/ledger/jobs"]?.body as { items: unknown[] };
    const table = screen.getByRole("table", { name: "Jobs" });
    expect(table.querySelectorAll("tbody tr").length).toBe(answer.items.length);
  });

  it("the cases page shows every case the API listed", async () => {
    await open("/cases", "Cases");
    const answer = recorded?.routes["GET /api/cases"]?.body as { items: { case: string }[] };
    expect([...document.querySelectorAll("article")].map((a) => a.getAttribute("data-case"))).toEqual(answer.items.map((i) => i.case));
  });

  it("the candidate page shows the recorded candidate", async () => {
    const digest = recorded?.candidate;
    if (digest === null || digest === undefined) throw new Error("no recorded candidate");
    await open(`/models/${digest}`, "Candidate");
    // the integrity line of the facts (not any text that says "verified": the lineage graph's description says it too)
    const integrity = await waitFor(() => {
      const el = document.querySelector("dl.facts [data-integrity]");
      expect(el).not.toBeNull();
      return el as Element;
    });
    expect(integrity.textContent).toMatch(/verified|refused/);
    expect(document.querySelector("dl.facts code[data-digest]")?.getAttribute("data-digest")).toBe(digest);
    expect(document.querySelector("[role='alert']")).toBeNull();
  });

  it("the kill switch banner shows the recorded state", async () => {
    await open("/cases", "Cases");
    const answer = recorded?.routes["GET /api/kill-switch"]?.body as { kill_switch: { state: string; value: string | null } };
    const banner = await screen.findByRole("status", { name: "Kill switch" });
    await waitFor(() => {
      expect(banner.getAttribute("data-kill-switch")).not.toBe("unread");
    });
    const expected = answer.kill_switch.state === "measured" && answer.kill_switch.value === "set" ? "set" : answer.kill_switch.value === "clear" ? "clear" : "unknown";
    expect(banner.getAttribute("data-kill-switch")).toBe(expected);
  });

  it("the second page of the jobs list is the recorded second page, with its own range and total", async () => {
    await open("/ledger?limit=2&offset=2", "Ledger");
    const answer = recorded?.routes["GET /api/ledger/jobs?limit=2&offset=2"]?.body as {
      items: unknown[];
      total: { value: number };
    };
    expect(answer.items.length).toBeGreaterThan(0);
    const table = screen.getByRole("table", { name: "Jobs" });
    expect(table.querySelectorAll("tbody tr").length).toBe(answer.items.length);
    const pager = screen.getByRole("navigation", { name: "Jobs pages" });
    expect(pager.textContent).toContain(`Rows 3-${String(2 + answer.items.length)}.`);
    expect(pager.textContent).toContain(String(answer.total.value));
    expect(document.querySelector("[role='alert']")).toBeNull();
  });

  it("the second page of the candidates list is the recorded second page", async () => {
    await open("/models?limit=2&offset=2", "Models and candidates");
    const answer = recorded?.routes["GET /api/candidates?limit=2&offset=2"]?.body as {
      items: { candidate: string }[];
    };
    expect(answer.items.length).toBeGreaterThan(0);
    const shown = [...document.querySelectorAll("table.rows code[data-digest]")].map((c) => c.getAttribute("data-digest"));
    // the digests of the table rows (not the Model Card digests) are exactly this page's candidates
    for (const item of answer.items) expect(shown).toContain(item.candidate);
    expect(document.querySelectorAll("table.rows tbody tr").length).toBe(answer.items.length);
    expect(screen.getByRole("navigation", { name: "Candidates pages" }).textContent).toContain("Rows 3-");
  });

  it("a refused candidate and its refused measures are shown as refused, with a reason and no value", async () => {
    await open("/models", "Models and candidates");
    const answer = recorded?.routes["GET /api/candidates"]?.body as {
      items: { candidate: string; integrity: string }[];
    };
    const refusedItems = answer.items.filter((i) => i.integrity !== "verified");
    expect(refusedItems.length).toBeGreaterThan(0);
    const rows = [...document.querySelectorAll("tr[data-integrity]")].filter((r) => r.getAttribute("data-integrity") !== "verified");
    expect(rows.length).toBe(refusedItems.length);
    for (const row of rows) {
      expect(row.textContent).toContain("refused: the stored bytes do not match the digest");
      const refused = row.querySelectorAll("[data-state='refused']");
      expect(refused.length).toBeGreaterThan(0);
      for (const m of refused) {
        expect(m.textContent).toContain("refused");
        expect(m.querySelector(".measure-value")).toBeNull();
        expect(m.querySelector(".measure-reason")?.textContent.trim().length ?? 0).toBeGreaterThan(0);
      }
    }
  });
});
