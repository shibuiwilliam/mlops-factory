/// <reference types="node" />
/**
 * The workflow screens against recorded answers of the REAL backend (Y05-S1). `tests/integration/
 * test_y05_workflow_views.py` serves a fixture project (a running pipeline, jobs, a search ...) with
 * `create_app`, records the answer of every workflow endpoint into a JSON file and runs this file with
 * `Y05_LIVE_FIXTURES` set to it. Without the variable the same checks run on typed fixtures (nothing is
 * skipped: a skipped test would not be a pass), so the file is a real check in both modes.
 *
 * What is checked: the runtime guards accept the answers (no "unexpected answer"), a running workflow is
 * shown as running, every job is listed, every measure states its state, and none of the canary strings the
 * project was seeded with (raw text, labels, keys, payloads, exception messages) is on any screen.
 */
import { readFileSync } from "node:fs";
import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createApiClient, json, renderApp, scriptedFetch } from "./testing";
import { asyncJobs, batchJobs, loops, pipelines, readRoutes, searches, stage, workflow } from "./testFixtures";

interface Recorded {
  readonly routes: Record<string, { status: number; body: unknown }>;
  readonly canaries: readonly string[];
}

const file = process.env.Y05_LIVE_FIXTURES;
const FIXTURES: Recorded = {
  routes: {
    "GET /api/pipelines": {
      status: 200,
      body: pipelines([
        workflow({
          status: "running",
          reason: null,
          stages: [stage("validate", "hit"), stage("split", "running"), stage("features", "pending"), stage("train", "pending"), stage("predict_dev", "pending")],
        }),
      ]),
    },
    "GET /api/tuning": { status: 200, body: searches() },
    "GET /api/development": { status: 200, body: loops() },
    "GET /api/async-jobs": { status: 200, body: asyncJobs() },
    "GET /api/batch-jobs": { status: 200, body: batchJobs() },
  },
  canaries: ["CANARY-FIXTURE-TEXT"],
};
const live = file !== undefined && file !== "";
const recorded: Recorded = live ? (JSON.parse(readFileSync(file, "utf-8")) as Recorded) : FIXTURES;

const PAGES: [string, string][] = [
  ["/pipelines", "Pipelines"],
  ["/search", "Parameter search"],
  ["/development", "Development loops"],
  ["/async-jobs", "Inference jobs"],
];

function answers(): Record<string, () => Response> {
  return Object.fromEntries(Object.entries(recorded.routes).map(([key, v]) => [key, () => json(v.status, v.body)]));
}

async function open(path: string, heading: string) {
  const { fetch, calls } = scriptedFetch(readRoutes(answers()));
  renderApp(createApiClient(fetch), path);
  await screen.findByRole("heading", { level: 2, name: heading });
  await waitFor(() => {
    expect(screen.queryByText(/^Loading/)).toBeNull();
  });
  return calls;
}

function body(path: string): { items: { workflow_id?: string; job_id?: string; status?: string | null }[] } {
  const found = recorded.routes[`GET ${path}`];
  if (found === undefined) throw new Error(`no recorded answer for ${path}`);
  return found.body as { items: { workflow_id?: string; job_id?: string; status?: string | null }[] };
}

describe("the workflow screens on recorded answers", () => {
  it.each(PAGES)("%s: the recorded answers pass the guards and every measure states its state", async (path, heading) => {
    await open(path, heading);
    expect(document.querySelector("[role='alert']"), `${path}: a failure is shown`).toBeNull();
    const measures = document.querySelectorAll("[data-state]");
    expect(measures.length, `${path}: no measure rendered`).toBeGreaterThan(0);
    for (const m of measures) {
      const state = m.getAttribute("data-state");
      expect(m.textContent.trim().length, `${path}: an empty ${String(state)} measure`).toBeGreaterThan(0);
      if (state === "measured") {
        expect(m.querySelector(".measure-value")?.textContent.trim().length ?? 0, `${path}: measured without a value`).toBeGreaterThan(0);
      } else {
        expect(m.querySelector(".measure-value"), `${path}: a value on a ${String(state)} measure`).toBeNull();
        expect(m.querySelector(".measure-reason")?.textContent.trim().length ?? 0, `${path}: no reason`).toBeGreaterThan(0);
      }
    }
  });

  it("shows the recorded running workflow as running, and every recorded workflow", async () => {
    await open("/pipelines", "Pipelines");
    const items = body("/api/pipelines").items;
    expect(items.length).toBeGreaterThan(0);
    for (const w of items) {
      const card = document.querySelector(`[data-workflow-card='${String(w.workflow_id)}']`);
      expect(card, `no card for ${String(w.workflow_id)}`).not.toBeNull();
      expect(card?.getAttribute("data-workflow-status") ?? card?.getAttribute("data-integrity")).toBe(w.status);
    }
    const running = items.filter((w) => w.status === "running");
    expect(running.length).toBeGreaterThan(0);
    for (const w of running) {
      const card = document.querySelector(`[data-workflow-card='${String(w.workflow_id)}']`);
      expect(card?.querySelector("tr[data-stage-status='running']")?.textContent).toContain("running per the ledger");
    }
  });

  it("shows each recorded job of the job API and of the batch workflow", async () => {
    await open("/async-jobs", "Inference jobs");
    for (const j of body("/api/async-jobs").items) {
      const row = document.querySelector(`[data-async-jobs] tr[data-job='${String(j.job_id)}']`);
      expect(row, `no row for ${String(j.job_id)}`).not.toBeNull();
      expect(row?.getAttribute("data-job-status")).toBe(j.status ?? "none");
    }
    for (const j of body("/api/batch-jobs").items) {
      expect(document.querySelector(`[data-batch-jobs] tr[data-job='${String(j.job_id)}']`), String(j.job_id)).not.toBeNull();
    }
  });

  it("shows the recorded searches with the optimism notice", async () => {
    await open("/search", "Parameter search");
    expect(screen.getByTestId("optimism-notice").textContent).toContain("optimistic");
    for (const s of body("/api/tuning").items) {
      expect(document.querySelector(`[data-search='${String((s as { loop_id?: string }).loop_id)}']`)).not.toBeNull();
    }
  });

  it.each(PAGES)("%s: no canary string (raw text, label, key, payload, exception) appears on the screen", async (path, heading) => {
    await open(path, heading);
    const text = document.body.textContent;
    const attrs = [...document.body.querySelectorAll("*")].flatMap((el) => el.getAttributeNames().map((n) => el.getAttribute(n) ?? ""));
    expect(recorded.canaries.length).toBeGreaterThan(0);
    for (const canary of recorded.canaries) {
      expect(text, `${path}: ${canary}`).not.toContain(canary);
      expect(attrs.join("\n"), `${path}: ${canary} in an attribute`).not.toContain(canary);
    }
  });
});
