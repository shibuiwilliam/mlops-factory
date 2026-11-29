/// <reference types="node" />
/**
 * The Evaluations screens and the candidate's dev metrics on the REAL backend's answers (Y33).
 * `tests/integration/test_y33_evaluations.py` builds the fixture project (real candidates, a real MLflow store, reports of
 * the real intake), serves it with the real console, records the answers by the request the frontend sends and runs this
 * file with `Y33_LIVE_FIXTURES` set to it. Without that variable these tests are skipped here (vitest reports them as
 * skipped, not passed); the integration test fails unless every one of them ran and passed.
 */
import { readFileSync } from "node:fs";
import { fireEvent, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createApiClient, json, renderApp, scriptedFetch, type Call } from "./testing";

interface Recorded {
  readonly ids: { readonly candidate: string; readonly report: string; readonly run: string };
  readonly answers: Record<string, { status: number; body: unknown }>;
  /** the dev metrics of the same candidate on a copy of the project whose run records none */
  readonly without: unknown;
}
const file = process.env.Y33_LIVE_FIXTURES;
const recorded: Recorded | null = file === undefined || file === "" ? null : (JSON.parse(readFileSync(file, "utf-8")) as Recorded);

function liveApp(r: Recorded, over: Record<string, unknown> = {}) {
  return scriptedFetch(
    new Proxy({}, {
      get: () => (call: Call) => {
        if (call.url in over) return json(200, over[call.url]);
        const found = r.answers[call.url];
        if (found === undefined) throw new Error(`a request the recording does not have: ${call.url}`);
        return json(found.status, found.body);
      },
      has: () => true,
    }),
  );
}

const TIME = /^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \(.+\)$/;
/** Words of its own the console never uses; the evaluator's recorded verdict words are in identifier elements. */
const RULING = /合格|不合格|配備可|因果|\bdeployable\b|\bcausal\b|\bpassed\b/i;
const view = () => screen.getByLabelText("View");

interface DevBody {
  readonly items: readonly { readonly metric_name: string; readonly reading: { readonly value: number } }[];
}

describe.skipIf(recorded === null)("the Evaluations screens on the real backend's answers", () => {
  it("the typed client accepts every real answer", async () => {
    if (recorded === null) throw new Error("no recorded answers");
    const { fetch } = liveApp(recorded);
    const api = createApiClient(fetch);
    const reports = await api.evaluationReports({ limit: 50, offset: 0 });
    expect(reports.store).toBe("present");
    expect((await api.evaluationIntakes({ limit: 50, offset: 0 })).store).toBe("present");
    expect((await api.evaluationReport(recorded.ids.report)).item.report).toBe(recorded.ids.report);
    expect((await api.candidateDevMetrics(recorded.ids.candidate)).dev_state).toBe("recorded");
  });

  it("the list shows each report with its recorded verdict and opens the report's own screen", async () => {
    if (recorded === null) throw new Error("no recorded answers");
    const r = recorded;
    const { fetch, calls } = liveApp(r);
    renderApp(createApiClient(fetch), "/evaluations");
    const table = await screen.findByRole("table", { name: "Evaluation reports, newest first" });
    await screen.findByRole("table", { name: "Acceptance intake rows, newest admission first" });
    const row = table.querySelector(`tr[data-report='${r.ids.report}']`) as HTMLElement;
    const body = r.answers["/api/evaluations?limit=50&offset=0"]?.body as { items: { report: string; verdict: string }[] };
    expect(table.querySelectorAll("tbody tr")).toHaveLength(body.items.length);
    expect(row.getAttribute("data-verdict")).toBe(body.items.find((i) => i.report === r.ids.report)?.verdict);
    expect(row.querySelector("[data-ledger-match='matches']")).not.toBeNull();
    expect(row.querySelector("[data-provenance='ledger_backed']")).not.toBeNull();
    expect(table.querySelector(".notice-warn[data-provenance]")).toBeNull();
    expect([...row.querySelectorAll("td")].some((td) => TIME.test(td.textContent))).toBe(true);
    expect(view().textContent).not.toMatch(RULING);
    fireEvent.click(row.querySelector("a[data-resource-kind='evaluation']") as HTMLElement);
    await screen.findByRole("table", { name: "Values recorded in the report, with their intervals" });
    expect(view().querySelector("[data-provenance='ledger_backed']")).not.toBeNull();
    expect(calls.map((c) => c.url)).toContain(`/api/evaluations/${r.ids.report}`);
    expect(view().querySelector("table[data-evaluation-intakes]")).not.toBeNull();
    expect(view().textContent).not.toMatch(RULING);
  });

  it("the candidate's screen lists its recorded dev metrics, each optimistic, with the run they come from", async () => {
    if (recorded === null) throw new Error("no recorded answers");
    const r = recorded;
    const { fetch } = liveApp(r);
    renderApp(createApiClient(fetch), `/models/${r.ids.candidate}`);
    await waitFor(() => {
      expect(view().querySelector("table[data-dev-metrics]")).not.toBeNull();
    });
    const body = r.answers[`/api/devmetrics/${r.ids.candidate}`]?.body as DevBody;
    const rows = [...view().querySelectorAll("tr[data-dev-metric]")];
    expect(rows.map((x) => x.getAttribute("data-dev-metric"))).toEqual(body.items.map((i) => i.metric_name));
    for (const [index, row] of rows.entries()) {
      expect(row.querySelector("[data-optimistic]")).not.toBeNull();
      // the exact value is kept in `data-raw` when the shown one is rounded; otherwise the shown number is the value
      const exact = row.querySelector("[data-raw]")?.getAttribute("data-raw") ?? row.querySelector(".measure-value")?.textContent.split(" ")[0];
      expect(Number(exact)).toBe(body.items[index]?.reading.value);
    }
    expect(view().querySelector("[data-panel='candidate-dev'] a[data-resource-kind='tracking_run']")?.getAttribute("href")).toBe(`/tracking/runs/${r.ids.run}`);
  });

  it("a candidate whose run records no dev metric says not recorded and shows no value", async () => {
    if (recorded === null) throw new Error("no recorded answers");
    const r = recorded;
    const { fetch } = liveApp(r, { [`/api/devmetrics/${r.ids.candidate}`]: r.without });
    renderApp(createApiClient(fetch), `/models/${r.ids.candidate}`);
    await waitFor(() => {
      expect(view().querySelector("[data-dev-state='none_recorded']")).not.toBeNull();
    });
    const panel = view().querySelector("[data-panel='candidate-dev']") as HTMLElement;
    expect(panel.querySelector("table")).toBeNull();
    expect(panel.textContent).toContain("Not recorded");
    expect(panel.querySelector("[data-metric='metric_value']")).toBeNull();
  });
});
