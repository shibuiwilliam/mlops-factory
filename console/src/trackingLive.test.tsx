/// <reference types="node" />
/**
 * The Tracking screens on the REAL backend's answers (Y32).
 * `tests/integration/test_y32_mlflow_readonly.py` writes a real MLflow store in a child process (the real quick pipeline,
 * case runs, a metric history with NaN and infinity, a registry version, hostile names), serves it with the real console,
 * records the answers by the request the frontend sends and runs this file with `Y32_LIVE_FIXTURES` set to it. Without
 * that variable these tests are skipped here (vitest reports them as skipped, not passed); the integration test fails
 * unless every one of them ran and passed.
 */
import { readFileSync } from "node:fs";
import { fireEvent, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createApiClient, json, renderApp, scriptedFetch, type Call } from "./testing";

interface Recorded {
  readonly ids: { readonly quick_run: string; readonly quick_experiment: string; readonly case_run: string };
  readonly answers: Record<string, { status: number; body: unknown }>;
}
const file = process.env.Y32_LIVE_FIXTURES;
const recorded: Recorded | null = file === undefined || file === "" ? null : (JSON.parse(readFileSync(file, "utf-8")) as Recorded);

function liveApp(r: Recorded) {
  return scriptedFetch(
    new Proxy({}, {
      get: () => (call: Call) => {
        const found = r.answers[call.url];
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

describe.skipIf(recorded === null)("the Tracking screens on the real backend's answers", () => {
  it("the typed client accepts every real answer", async () => {
    if (recorded === null) throw new Error("no recorded answers");
    const { fetch } = liveApp(recorded);
    const api = createApiClient(fetch);
    const list = await api.trackingExperiments({ limit: 50, offset: 0 });
    expect(list.store).toBe("present");
    await api.trackingModels({ limit: 50, offset: 0 });
    const runs = await api.trackingRuns({ limit: 50, offset: 0 });
    for (const item of runs.items ?? []) expect((await api.trackingRunDetail(item.run_id)).item.run_id).toBe(item.run_id);
    for (const item of list.items ?? []) {
      expect((await api.trackingExperimentDetail(item.experiment_id)).item.experiment_id).toBe(item.experiment_id);
      await api.trackingRuns({ limit: 50, offset: 0, experiment: item.experiment_id });
    }
  });

  it("from the list, the quick experiment's link opens the Quick detail of that run", async () => {
    if (recorded === null) throw new Error("no recorded answers");
    const r = recorded;
    const { fetch, calls } = liveApp(r);
    renderApp(createApiClient(fetch), "/tracking");
    const table = await screen.findByRole("table", { name: "MLflow experiments, newest first" });
    const row = table.querySelector(`tr[data-experiment-id='${r.ids.quick_experiment}']`) as HTMLElement;
    expect(row.getAttribute("data-kind")).toBe("quick");
    for (const cell of row.querySelectorAll("td:nth-child(7), td:nth-child(8)")) expect(cell.textContent).toMatch(TIME);
    expect(view().querySelector("[data-model='anomaly_demo-iforest'] tr[data-version='1'] [data-alias='live']")).not.toBeNull();
    expect(view().textContent).not.toMatch(RULING);
    fireEvent.click(row.querySelector("a[data-resource-kind='quick']") as HTMLElement);
    await screen.findByRole("table", { name: "The ten steps and their state" });
    expect(calls.map((c) => c.url)).toContain(`/api/quick/${r.ids.quick_run}`);
    expect(view().querySelector("[data-experiment]")?.textContent).toBe(`quick/${r.ids.quick_run}`);
    // and back to the same experiment, by the id the backend found
    expect(view().querySelector("[data-tracking-experiment='found'] a")?.getAttribute("href")).toBe(`/tracking/${r.ids.quick_experiment}`);
  });

  it("the quick experiment's screen lists its runs and links back", async () => {
    if (recorded === null) throw new Error("no recorded answers");
    const r = recorded;
    const { fetch } = liveApp(r);
    renderApp(createApiClient(fetch), `/tracking/${r.ids.quick_experiment}`);
    const table = await screen.findByRole("table", { name: "MLflow runs, newest start first" });
    expect(table.querySelectorAll("tr[data-run]").length).toBeGreaterThan(3);
    expect(view().querySelector("dl a[data-resource-kind='quick']")?.getAttribute("href")).toBe(`/quick/${r.ids.quick_run}`);
  });

  it("a case run renders its metrics with NaN and infinity not measured, the history and the optimistic marks", async () => {
    if (recorded === null) throw new Error("no recorded answers");
    const r = recorded;
    const { fetch } = liveApp(r);
    renderApp(createApiClient(fetch), `/tracking/runs/${r.ids.case_run}`);
    await screen.findByRole("table", { name: "Latest value of each metric" });
    const row = (name: string) => view().querySelector(`tr[data-metric-name='${name}']`) as HTMLElement;
    expect(row("dev.average_precision").querySelector(".num")?.textContent).toBe("0.812");
    expect(row("dev.average_precision").querySelector(".num")?.getAttribute("data-raw")).toBe("0.8123456789");
    expect(row("dev.average_precision").querySelector("[data-optimistic]")).not.toBeNull();
    expect(row("dev.recall_at_alert_rate").querySelector("[data-recorded='nan']")).not.toBeNull();
    expect(row("label.max_coverage_gap").querySelector("[data-recorded='negative_infinity']")).not.toBeNull();
    const history = view().querySelector("[data-history='fit.last_batch_loss']") as HTMLElement;
    expect(history.querySelectorAll("tr[data-point]")).toHaveLength(4);
    await waitFor(() => {
      expect(view().querySelector("[data-panel='tracking-run-versions'] a[data-resource-kind='tracking_run']")).not.toBeNull();
    });
    expect(view().textContent).not.toMatch(/CANARY|\/Users\/|file:/);
    expect(view().textContent).not.toMatch(RULING);
  });
});
