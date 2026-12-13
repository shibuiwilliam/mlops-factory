import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import * as fx from "../testFixtures";
import type { ScreenState } from "../testFixtures";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { describeFindings, scanFiles } from "../i18n/scan";
import { QUICK_RUN_A, QUICK_RUN_B, QUICK_RUN_C, quickRun, quickRuns, readRoutes, runningQuickRun, unreadableQuickRun } from "../testFixtures";

function open(over = {}, path = "/quick") {
  const { fetch, calls } = scriptedFetch(readRoutes(over));
  renderApp(createApiClient(fetch), path);
  return calls;
}
const table = () => screen.findByRole("table", { name: "Quick runs, newest first" });
const view = () => screen.getByLabelText("View");

describe("Quick", () => {
  it("lists the runs with state, task, metric, a rounded test value and the two verdicts", async () => {
    const calls = open();
    const rows = await table();
    expect(calls.map((c) => c.url)).toContain("/api/quick?limit=50&offset=0");
    const done = rows.querySelector(`tr[data-run='${QUICK_RUN_A}']`) as HTMLElement;
    expect(done.getAttribute("data-run-state")).toBe("succeeded");
    expect(done.querySelector("td:nth-child(3)")?.textContent).toBe("binary");
    expect(done.querySelector("td:nth-child(4)")?.textContent).toBe("average_precision");
    // the test value is rounded to three decimals; the exact value stays in the title and data-raw
    const num = done.querySelector("[data-metric='test_value'] .num") as HTMLElement;
    expect(num.textContent).toBe("0.612");
    expect(num.getAttribute("data-raw")).toBe("0.6123456");
    expect(done.querySelector("td:nth-child(6) .badge")?.textContent).toBe("inconclusive");
    expect(done.querySelector("td:nth-child(7) .badge")?.textContent).toBe("no detectable difference");
    // the run id is a link to its own screen
    expect(done.querySelector(`a[data-resource-kind='quick'][data-resource-id='${QUICK_RUN_A}']`)?.getAttribute("href")).toBe(`/quick/${QUICK_RUN_A}`);
  });

  it("says dev only, the test split is used once, searched values are optimistic, and a small sample is read with care", async () => {
    open();
    await table();
    const notices = view().querySelector("[data-quick-notices]") as HTMLElement;
    expect(notices.querySelector("[data-dev-only]")?.textContent).toContain("Dev only: not connected to acceptance, permits, deployment or the Registry");
    expect(notices.querySelector("[data-test-once]")?.textContent).toContain("The test split is used once per run");
    expect(notices.querySelector("[data-optimistic-note]")?.textContent).toContain("optimistic");
    expect(notices.querySelector("[data-small-sample-note]")?.textContent).toContain("fewer than 200 test rows");
  });

  it("shows the start command as text and offers no way to start a run", async () => {
    open();
    await table();
    const command = view().querySelector("[data-start-command] code") as HTMLElement;
    expect(command.textContent).toBe("uv run factory quick run --data <path-to-csv-or-parquet> --target <column>");
    expect(command.closest("a")).toBeNull();
    // the only controls are the pager's and the chips': nothing that starts, stops or runs
    for (const button of within(view()).queryAllByRole("button")) {
      expect(button.className, button.textContent).not.toContain("danger");
      expect(button.textContent).not.toMatch(/start|run|resume|launch|stop/i);
    }
    expect(view().querySelector("form, input[type='submit']")).toBeNull();
  });

  it("a running run has no summary: its values are not measured with the reason, never 0", async () => {
    open({ "GET /api/quick": () => json(200, quickRuns([runningQuickRun()])) });
    const rows = await table();
    const row = rows.querySelector(`tr[data-run='${QUICK_RUN_B}']`) as HTMLElement;
    expect(row.getAttribute("data-run-state")).toBe("running");
    const test = row.querySelector("[data-metric='test_value']") as HTMLElement;
    expect(test.getAttribute("data-state")).toBe("not_measured");
    expect(test.querySelector(".measure-value")).toBeNull();
    expect(row.textContent).not.toMatch(/\b0\b/);
    expect(row.querySelectorAll("[data-not-measured]")).toHaveLength(4); // task, metric and both verdicts
    expect(row.querySelector("[data-not-measured]")?.textContent).toBe("not measured (the run has not reached its report)");
  });

  it("a run that ended before its report and a run with a missing summary each say why", async () => {
    const stopped = quickRun({ run_id: QUICK_RUN_B, run_state: "stopped", reason: "kill_switch_set", summary_state: "absent", task: null, primary_metric: null, verdict_vs_dummy: null, verdict_vs_linear: null });
    const lost = quickRun({ summary_state: "absent", task: null, verdict_vs_dummy: null });
    open({ "GET /api/quick": () => json(200, quickRuns([stopped, lost])) });
    const rows = await table();
    expect(rows.querySelector(`tr[data-run='${QUICK_RUN_B}']`)?.textContent).toContain("not measured (the run ended before its report)");
    expect(rows.querySelector(`tr[data-run='${QUICK_RUN_B}'] .hint[data-i18n-skip]`)?.textContent).toContain("kill switch set");
    expect(rows.querySelector(`tr[data-run='${QUICK_RUN_A}']`)?.textContent).toContain("not measured (the report summary is missing)");
  });

  it("a run that cannot be read is a refused item and does not hide the others", async () => {
    open({ "GET /api/quick": () => json(200, quickRuns([quickRun(), unreadableQuickRun()])) });
    const rows = await table();
    const bad = rows.querySelector(`tr[data-run='${QUICK_RUN_C}']`) as HTMLElement;
    expect(bad.getAttribute("data-integrity")).toBe("unreadable");
    expect(bad.querySelector("[data-metric='test_value']")?.getAttribute("data-state")).toBe("refused");
    expect(bad.textContent).toContain("not measured (the run could not be read)");
    expect(rows.querySelector(`tr[data-run='${QUICK_RUN_A}'][data-integrity='ok']`)).not.toBeNull();
    expect(view().querySelector("[data-refused-count]")?.textContent).toContain("Runs that could not be read");
  });

  it("verdicts are the four words and never a ruling", async () => {
    const items = (["better", "worse", "no_detectable_difference", "inconclusive"] as const).map((verdict, i) =>
      quickRun({ run_id: `2026112${String(i)}-3b9f0e2a-6c1d-4f4e-9a57-0d8c2b1e7a10`, verdict_vs_dummy: verdict, verdict_vs_linear: verdict }),
    );
    open({ "GET /api/quick": () => json(200, quickRuns(items)) });
    const rows = await table();
    const words = [...rows.querySelectorAll("td:nth-child(6) .badge")].map((b) => b.getAttribute("data-status"));
    expect(words).toEqual(["better", "worse", "no_detectable_difference", "inconclusive"]);
    expect(view().textContent).not.toMatch(/合格|配備可|因果|\bpass(ed)?\b|deployable|causal/i);
  });

  it("an empty list says there is no run and how to start one", async () => {
    open({ "GET /api/quick": () => json(200, quickRuns([])) });
    expect((await screen.findByText(/No quick run was found/)).textContent).toContain("command above");
  });

  it("a list that cannot be read is an unreadable panel, not an empty list", async () => {
    open({ "GET /api/quick": () => json(200, quickRuns(null)) });
    await screen.findByText("Unreadable: the quick runs");
    expect(view().querySelector("table.rows")).toBeNull();
    expect(view().querySelector("[data-empty]")).toBeNull();
  });

  it("says when the list is longer than what was read", async () => {
    open({ "GET /api/quick": () => json(200, { ...quickRuns(), truncated: true, truncation_note: "the list is longer than what was read: only the newest documents were read" }) });
    const note = await screen.findByText(/only the newest run directories were read/);
    expect(note.closest("[data-truncated]")?.textContent).toContain("only the newest documents were read");
  });

  it("pages through the list with limit and offset and never sends a limit above 100", async () => {
    const calls = open({ "GET /api/quick": () => json(200, { ...quickRuns([quickRun()]), total: fx.measured("total", 120), limit: 50 }) }, "/quick?limit=25&offset=25");
    await table();
    expect(calls.map((c) => c.url)).toContain("/api/quick?limit=25&offset=25");
    fireEvent.click(screen.getByRole("button", { name: /next/i }));
    await waitFor(() => {
      expect(calls.map((c) => c.url)).toContain("/api/quick?limit=25&offset=50");
    });
    const big = open({}, "/quick?limit=500");
    await table();
    expect(big.every((c) => !c.url.includes("limit=500"))).toBe(true);
  });

  it("is global: a selected Project is echoed and the screen says it does not filter", async () => {
    const calls = open(
      { "GET /api/quick": () => json(200, fx.withScope(quickRuns(), { applied: "global", project: "anomaly_demo" })) },
      "/quick?project=anomaly_demo",
    );
    await table();
    expect(calls.map((c) => c.url)).toContain("/api/quick?limit=50&offset=0&project=anomaly_demo");
    expect(document.querySelector("[data-scope='global']")).not.toBeNull();
  });

  it("names a 503", async () => {
    open({ "GET /api/quick": () => json(503, { error: "quick_unavailable", reasons: ["the quick runs could not be read"] }) });
    await waitFor(() => {
      expect(document.querySelector("[role='alert']")).not.toBeNull();
    });
    expect(view().querySelector("table.rows")).toBeNull();
  });

  it("says there is no chart and why", async () => {
    open();
    await table();
    expect(view().querySelector("[data-not-charted='Quick']")?.textContent).toContain("No chart here");
  });
});

// ---- Y31: the texts of the view are messages of the catalog, in English and in Japanese -------------------------
const failed = quickRun({ run_id: QUICK_RUN_B, run_state: "failed", reason: "split_too_small", summary_state: "absent", task: null, primary_metric: null, verdict_vs_dummy: null, verdict_vs_linear: null });
const states: readonly ScreenState[] = [
  {
    name: "runs of every state, a refused one and a cut list",
    routes: {
      ...readRoutes(),
      "GET /api/quick": () =>
        json(200, {
          ...quickRuns([quickRun(), runningQuickRun(), failed, quickRun({ run_id: "20261122-3b9f0e2a-6c1d-4f4e-9a57-0d8c2b1e7a10", summary_state: "absent", task: null, primary_metric: null, verdict_vs_dummy: null, verdict_vs_linear: null }), unreadableQuickRun()]),
          truncated: true,
        }),
    },
    ready: ["table[data-quick-runs]", "[data-truncated]"],
    expected: [
      "views.quick.title",
      "views.quick.hint",
      "views.quick.notice.dev_only",
      "views.quick.notice.test_once",
      "views.quick.notice.optimistic",
      "views.quick.notice.small_sample",
      "views.quick.start_command",
      "views.quick.truncated",
      "views.quick.refused",
      "views.quick.table.caption",
      "views.quick.table.col_run",
      "views.quick.table.col_state",
      "views.quick.table.col_task",
      "views.quick.table.col_metric",
      "views.quick.table.col_test_value",
      "views.quick.table.col_vs_dummy",
      "views.quick.table.col_vs_linear",
      "views.quick.table.col_created",
      "views.quick.why.running",
      "views.quick.why.succeeded",
      "views.quick.why.ended",
      "views.quick.why.unreadable",
      "views.quick.pager_title",
    ],
  },
  {
    name: "an empty list",
    routes: { ...readRoutes(), "GET /api/quick": () => json(200, quickRuns([])) },
    ready: ["[data-empty='true']"],
    expected: ["views.quick.empty"],
  },
  {
    name: "a list that cannot be read",
    routes: { ...readRoutes(), "GET /api/quick": () => json(200, quickRuns(null)) },
    ready: ["[data-unreadable='true']"],
    expected: ["views.quick.unreadable_what"],
  },
];

fx.describeScreenTexts({
  view: "Quick",
  sources: ["src/views/Quick.tsx"],
  prefix: "views.quick.",
  path: "/quick",
  states,
  notRendered: {
    "views.quick.loading": "shown only while the read is pending, which no settled state keeps on the page",
    "views.quick.not_measured": "filled with one of the why messages listed above, whose own text differs by language; the English sentence is checked by name",
  },
});

describe("Quick texts are in the catalog (Y31)", () => {
  it("the source holds no written text", () => {
    expect(describeFindings(scanFiles(["src/views/Quick.tsx"]))).toBe("");
  });
});
