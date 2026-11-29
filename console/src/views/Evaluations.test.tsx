import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import * as fx from "../testFixtures";
import type { Routes, ScreenState } from "../testFixtures";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { describeFindings, scanFiles } from "../i18n/scan";
import {
  DIGEST_A,
  REPORT_A,
  REPORT_REFUSED,
  evaluationIntake,
  evaluationIntakes,
  evaluationItem,
  evaluationMetric,
  evaluationReports,
  notMeasured,
  readRoutes,
  refusedReport,
} from "../testFixtures";

function open(over: Routes = {}, path = "/evaluations") {
  const { fetch, calls } = scriptedFetch(readRoutes(over));
  renderApp(createApiClient(fetch), path);
  return calls;
}
const view = () => screen.getByLabelText("View");
const reports = () => screen.findByRole("table", { name: "Evaluation reports, newest first" });
const intakes = () => screen.findByRole("table", { name: "Acceptance intake rows, newest admission first" });
const row = (table: HTMLElement, report: string) => table.querySelector(`tr[data-report='${report}']`) as HTMLElement;

/** Words the console would add of its own: the recorded verdict words are only in identifier elements. */
const RULING = /合格|不合格|配備可|因果|\bdeployable\b|\bcausal\b|\bpassed\b|\bfailed to\b/i;

describe("Evaluations", () => {
  it("reads both lists and shows a report with its recorded verdict, reason codes and primary value", async () => {
    const calls = open();
    const table = await reports();
    await intakes();
    expect(calls.map((c) => c.url)).toEqual(expect.arrayContaining(["/api/evaluations?limit=50&offset=0", "/api/evaluations/intakes?limit=50&offset=0"]));
    const first = row(table, REPORT_A);
    expect(first.querySelector("a[data-resource-kind='evaluation']")?.getAttribute("href")).toBe(`/evaluations/${REPORT_A}`);
    expect(first.querySelector("a[data-resource-kind='candidate']")?.getAttribute("href")).toBe(`/models/${DIGEST_A}`);
    expect(first.getAttribute("data-verdict")).toBe("inconclusive");
    expect(first.querySelector(".badge")?.getAttribute("data-status")).toBe("inconclusive");
    expect(first.querySelector(".badge")?.textContent).toBe("inconclusive");
    const codes = [...first.querySelectorAll("[data-reason-code]")].map((li) => li.getAttribute("data-reason-code"));
    expect(codes).toEqual(["threshold_pending", "slice_too_small", "recomputed"]);
    // each code once, with no count of how often it occurs
    expect(first.querySelector("[data-reason-codes]")?.textContent).not.toMatch(/\d/);
    // the number is rounded for display and the exact one kept
    const estimate = first.querySelector("[data-estimate] [data-raw]") as HTMLElement;
    expect(estimate.getAttribute("data-raw")).toBe("0.41236789");
    expect(estimate.textContent).toBe("0.412");
    expect(first.querySelector("[data-bound='lower'] [data-raw]")?.getAttribute("data-raw")).toBe("0.2512345");
    expect(first.textContent).toContain("acceptance evaluation value");
    expect(first.querySelector("[data-provenance='ledger_backed']")?.textContent).toContain("Backed by the ledger");
    expect(first.querySelector(".notice-warn")).toBeNull();
    expect(first.querySelector("[data-report-integrity='verified']")?.textContent).toBe("content digest verified (the content only)");
    expect(first.textContent).toContain("2026-11-21");
    expect(view().textContent).not.toMatch(RULING);
  });

  it("warns of a report that nothing in the ledger backs, and of a test hook, and claims no evaluator for them", async () => {
    const note = "recorded value of a report that no matching ledger row backs: who computed it is not known";
    const value = evaluationMetric({ estimate: fx.measured("estimate", 0.9, "value", { note }), lower_bound: fx.measured("lower_bound", 0.8, "value", { note }), upper_bound: fx.measured("upper_bound", 0.95, "value", { note }) });
    const items = [
      evaluationItem({ verdict: "pass", ledger_match: "not_named", provenance: "not_backed", primary_value: value }),
      evaluationItem({ report: fx.REPORT_B, provenance: "test_hook", primary_value: value }),
    ];
    open({ "GET /api/evaluations": () => json(200, evaluationReports(items)) });
    const table = await reports();
    const forged = row(table, REPORT_A);
    expect(forged.querySelector(".notice-warn[data-provenance='not_backed']")?.textContent).toContain("nothing in the ledger backs this report");
    expect(row(table, fx.REPORT_B).querySelector(".notice-warn[data-provenance='test_hook']")?.textContent).toContain("test hook");
    expect(table.querySelector("[data-provenance='ledger_backed']")).toBeNull();
    // nowhere on the screen are values said to be computed by the evaluator, unless the ledger backs the report
    expect(table.textContent).not.toMatch(/computed by the evaluator/i);
    expect(view().querySelector("[data-acceptance-note]")?.textContent).toContain("only for a report that the ledger backs");
  });

  it("a page past the listed window is not an empty store: it says so, with the count of files not read", async () => {
    const part = { truncated: true, truncation_note: "the list is longer than what was read: only the newest documents were read", not_listed: 35, total: fx.measured("total", 535) };
    open({ "GET /api/evaluations": () => json(200, evaluationReports([], { ...part, beyond_window: true, offset: 500 })) }, "/evaluations?limit=50&offset=500");
    await waitFor(() => {
      expect(view().querySelector("[data-beyond-window]")).not.toBeNull();
    });
    expect(view().querySelector("[data-beyond-window]")?.textContent).toContain("beyond the listed window");
    expect(view().querySelector("[data-not-listed]")?.textContent).toContain("35");
    expect(view().textContent).not.toContain("No evaluation report is listed.");
    open({ "GET /api/evaluations": () => json(200, evaluationReports([], { ...part, total: notMeasured("total", "unavailable") })) });
    await waitFor(() => {
      expect(screen.getAllByLabelText("View").at(-1)?.querySelector("[data-none-in-window]")).not.toBeNull();
    });
    expect(screen.getAllByLabelText("View").at(-1)?.textContent).not.toContain("No evaluation report is listed.");
  });

  it("no intake row listed with a total that is not known is not said to be none", async () => {
    const total = notMeasured("total", "unavailable");
    open({ "GET /api/evaluations/intakes": () => json(200, evaluationIntakes([], { total })) });
    await waitFor(() => {
      expect(view().querySelector("[data-empty-unknown]")).not.toBeNull();
    });
    expect(view().textContent).not.toContain("No intake row is listed.");
  });

  it("a refused report shows its digest and why, and nothing else of it", async () => {
    open();
    const table = await reports();
    const bad = row(table, REPORT_REFUSED);
    expect(bad.getAttribute("data-integrity")).toBe("refused");
    expect(bad.querySelector("[data-report-integrity='refused']")?.textContent).toBe("refused: its content does not match its digest");
    expect(bad.querySelector(".badge")).toBeNull();
    expect(bad.querySelector("[data-reason-code]")).toBeNull();
    expect(bad.querySelector("a[data-resource-kind='candidate']")).toBeNull();
    expect(bad.querySelectorAll("td").length).toBe(9);
    expect([...bad.querySelectorAll("td")].slice(0, 7).every((td) => td.textContent === "not shown")).toBe(true);
    expect(bad.textContent).not.toMatch(/\b0\b/);
  });

  it("a primary value the report does not hold, or a contract that is not found, is said, never 0", async () => {
    const items = [
      evaluationItem({ primary_value: null }),
      evaluationItem({ report: fx.REPORT_B, primary_metric: null, primary_value: null, contract_state: "not_found" }),
    ];
    open({ "GET /api/evaluations": () => json(200, evaluationReports(items)) });
    const table = await reports();
    expect(row(table, REPORT_A).querySelector("[data-primary='average_precision']")?.textContent).toContain("the report holds no value for it");
    expect(row(table, fx.REPORT_B).querySelector("[data-primary='unknown']")?.textContent).toContain("not known");
    expect(table.querySelector("[data-estimate]")).toBeNull();
  });

  it("an unmeasured bound is not measured with its reason, never 0", async () => {
    const value = evaluationMetric({ lower_bound: notMeasured("lower_bound", "not_recorded", "value") });
    open({ "GET /api/evaluations": () => json(200, evaluationReports([evaluationItem({ primary_value: value })])) });
    const table = await reports();
    const bound = table.querySelector("[data-bound='lower'] .measure") as HTMLElement;
    expect(bound.getAttribute("data-state")).toBe("not_measured");
    expect(bound.textContent).toContain("not recorded");
    expect(bound.querySelector(".measure-value")).toBeNull();
  });

  it("lists the intake rows with a refused one that has no report, and names a value it cannot show", async () => {
    open();
    const table = await intakes();
    const refusedRow = table.querySelector("tr[data-intake='eval-fedcba9876543210']") as HTMLElement;
    expect(refusedRow.getAttribute("data-intake-state")).toBe("refused");
    expect(refusedRow.textContent).toContain("predictor_error");
    expect(refusedRow.querySelector("a[data-resource-kind='evaluation']")).toBeNull();
    expect(refusedRow.querySelector("[data-refused-field='updated_at']")?.textContent).toContain("refused");
    expect(refusedRow.querySelector("td:nth-child(5)")?.textContent).toBe("not recorded");
    const done = table.querySelector("tr[data-intake='eval-0123456789abcdef']") as HTMLElement;
    expect(done.querySelector("a[data-resource-kind='evaluation']")?.getAttribute("href")).toBe(`/evaluations/${REPORT_A}`);
    expect(done.querySelector("[data-intake-state-word='completed']")).not.toBeNull();
  });

  it("a store that cannot be read is an unreadable panel with the reason, and is not an empty list", async () => {
    open({
      "GET /api/evaluations": () => json(200, evaluationReports(null)),
      "GET /api/evaluations/intakes": () => json(200, evaluationIntakes(null)),
    });
    await waitFor(() => {
      expect(view().querySelectorAll("[data-store]")).toHaveLength(2);
    });
    expect(view().querySelector("[data-store-of='reports']")?.textContent).toContain("a symbolic link is on its path");
    expect(view().querySelector("[data-store-of='ledger']")?.getAttribute("data-store")).toBe("unreadable");
    expect(view().querySelector("table[data-evaluation-reports]")).toBeNull();
    expect(view().querySelector("[data-empty]")).toBeNull();
    expect(screen.getByText("Unreadable: the evaluation reports")).toBeTruthy();
  });

  it("a store that does not exist says nothing was recorded, naming it, with no count of 0", async () => {
    open({
      "GET /api/evaluations": () => json(200, evaluationReports(null, { store: "missing", problem: null })),
      "GET /api/evaluations/intakes": () => json(200, evaluationIntakes(null, { store: "missing", problem: null })),
    });
    await waitFor(() => {
      expect(view().querySelectorAll("[data-store='missing']")).toHaveLength(2);
    });
    expect(view().querySelector("[data-store-of='reports']")?.textContent).toContain("the report store does not exist");
    expect(view().querySelector("[data-store-of='ledger']")?.textContent).toContain("the intake ledger does not exist");
    for (const measure of view().querySelectorAll("[data-metric='total'], [data-metric='refused']")) expect(measure.getAttribute("data-state")).toBe("not_measured");
  });

  it("empty lists say so; a cut list says it is a part", async () => {
    open({
      "GET /api/evaluations": () => json(200, evaluationReports([])),
      "GET /api/evaluations/intakes": () => json(200, evaluationIntakes([])),
    });
    await screen.findByText("No evaluation report is listed.");
    await screen.findByText("No intake row is listed.");
    expect(view().querySelector("[data-truncated]")).toBeNull();
    const cut = { truncated: true, truncation_note: "the list is longer than what was read: only the newest documents were read", not_listed: 7 };
    open({ "GET /api/evaluations": () => json(200, evaluationReports([evaluationItem()], cut)) });
    await waitFor(() => {
      expect(screen.getAllByLabelText("View").at(-1)?.querySelector("[data-truncated='true']")?.textContent).toContain("Only a part");
    });
    expect(screen.getAllByLabelText("View").at(-1)?.querySelector("[data-not-listed]")?.textContent).toContain("7");
  });

  it("a 503 of one list names the failure and keeps the other", async () => {
    open({ "GET /api/evaluations": () => json(503, { error: "evaluations_unavailable", reasons: ["the evaluations could not be read"] }) });
    await intakes();
    await waitFor(() => {
      expect(view().querySelector("[role='alert'][data-kind='unavailable']")).not.toBeNull();
    });
    expect(view().querySelector("table[data-evaluation-reports]")).toBeNull();
  });

  it("has no button that runs, admits, issues or revokes anything", async () => {
    open();
    await reports();
    await intakes();
    for (const button of within(view()).queryAllByRole("button")) {
      expect(button.className === "copy" || button.className.includes("info-chip-button") || button.closest(".pager") !== null || button.closest("[data-sources]") !== null || /retry|refresh|source|page|previous|next/i.test(button.textContent)).toBe(true);
      expect(button.textContent).not.toMatch(/run|admit|issue|revoke|accept|evaluate/i);
    }
    expect(view().querySelector("form")).toBeNull();
    expect(view().querySelector("[data-view-only='true']")?.textContent).toContain("View only");
    expect(view().querySelector("[data-not-charted='Evaluations']")?.textContent).toContain("No chart here");
  });
});

// ---- Y33: the texts of the view are messages of the catalog, in English and in Japanese -------------------------
const withItems = (items: Parameters<typeof evaluationReports>[0], over: Parameters<typeof evaluationReports>[1] = {}) => ({
  "GET /api/evaluations": () => json(200, evaluationReports(items, over)),
});
const everyProblem = (["symlink_in_path", "not_a_file", "too_large", "unreadable", "schema_mismatch", "digest_mismatch", "missing"] as const).map((problem, i) =>
  refusedReport({ report: `sha256:${String(i + 1).repeat(64)}`, problem }),
);
const everyState = (["digest_mismatch", "unreadable", "not_found", "not_read"] as const).map((candidate_state, i) =>
  evaluationItem({
    report: `sha256:${String(i + 1).repeat(64)}`,
    candidate_state,
    ledger_match: (["differs", "not_named", "unavailable", "matches"] as const)[i] ?? "matches",
    provenance: (["not_backed", "not_backed", "not_backed", "test_hook"] as const)[i] ?? "not_backed",
  }),
);

const states: readonly ScreenState[] = [
  {
    name: "reports and intake rows",
    routes: readRoutes(),
    ready: ["table[data-evaluation-reports]", "table[data-evaluation-intakes]"],
    expected: [
      "views.evaluations.title",
      "views.evaluations.hint",
      "views.evaluations.notice.view_only",
      "views.evaluations.notice.acceptance",
      "views.evaluations.notice.not_current",
      "views.evaluations.reports.title",
      "views.evaluations.reports.caption",
      "views.evaluations.reports.pager_title",
      "views.evaluations.scanned",
      "views.evaluations.refused",
      "views.evaluations.col.report",
      "views.evaluations.col.candidate",
      "views.evaluations.col.case_and_model",
      "views.evaluations.col.verdict",
      "views.evaluations.col.reasons",
      "views.evaluations.col.primary",
      "views.evaluations.col.isolation",
      "views.evaluations.col.ledger",
      "views.evaluations.col.created",
      "views.evaluations.col.integrity",
      "views.evaluations.integrity.verified",
      "views.evaluations.match.matches",
      "views.evaluations.not_shown",
      "views.evaluations.provenance.ledger_backed",
      "views.evaluations.lower",
      "views.evaluations.upper",
      "views.evaluations.intakes.title",
      "views.evaluations.intakes.hint",
      "views.evaluations.intakes.caption",
      "views.evaluations.intakes.pager_title",
      "views.evaluations.refused_value",
      "views.evaluations.intake_col.intake",
      "views.evaluations.intake_col.case",
      "views.evaluations.intake_col.candidate",
      "views.evaluations.intake_col.state",
      "views.evaluations.intake_col.verdict",
      "views.evaluations.intake_col.refusal",
      "views.evaluations.intake_col.report",
      "views.evaluations.intake_col.holdout_seq",
      "views.evaluations.intake_col.request_seq",
      "views.evaluations.intake_col.attempts",
      "views.evaluations.intake_col.admitted",
      "views.evaluations.intake_col.updated",
    ],
  },
  {
    name: "every reason a report is refused",
    routes: readRoutes(withItems(everyProblem)),
    ready: ["table[data-evaluation-reports]"],
    expected: [
      "views.evaluations.problem.symlink_in_path",
      "views.evaluations.problem.not_a_file",
      "views.evaluations.problem.too_large",
      "views.evaluations.problem.unreadable",
      "views.evaluations.problem.schema_mismatch",
      "views.evaluations.problem.digest_mismatch",
      "views.evaluations.problem.missing",
    ],
  },
  {
    name: "candidate states, ledger matches, unknown values and more reasons",
    routes: readRoutes(
      withItems(
        [
          ...everyState,
          evaluationItem({ report: `sha256:${"8".repeat(64)}`, primary_value: null }),
          evaluationItem({ report: `sha256:${"9".repeat(64)}`, primary_metric: null, primary_value: null }),
        ],
        { truncated: true, truncation_note: "the list is longer than what was read: only the newest documents were read", not_listed: 3 },
      ),
    ),
    ready: ["[data-truncated='true']"],
    expected: [
      "views.evaluations.candidate.digest_mismatch",
      "views.evaluations.candidate.unreadable",
      "views.evaluations.candidate.not_found",
      "views.evaluations.candidate.not_read",
      "views.evaluations.match.differs",
      "views.evaluations.match.not_named",
      "views.evaluations.match.unavailable",
      "views.evaluations.provenance.not_backed",
      "views.evaluations.provenance.test_hook",
      "views.evaluations.not_listed",
      "views.evaluations.primary_not_held",
      "views.evaluations.primary_unknown",
      "views.evaluations.truncated",
    ],
  },
  {
    name: "a page past the listed window",
    routes: readRoutes(withItems([], { truncated: true, not_listed: 3, beyond_window: true })),
    ready: ["[data-beyond-window]"],
    expected: ["views.evaluations.reports.beyond_window"],
  },
  {
    name: "none of the selection among the files read, and intake rows that cannot be counted",
    routes: readRoutes({
      ...withItems([], { truncated: true, not_listed: 3 }),
      "GET /api/evaluations/intakes": () => json(200, evaluationIntakes([], { total: notMeasured("total", "unavailable") })),
    }),
    ready: ["[data-none-in-window]", "[data-empty-unknown]"],
    expected: ["views.evaluations.reports.none_in_window", "views.evaluations.intakes.empty_unknown"],
  },
  {
    name: "stores that do not exist",
    routes: readRoutes({
      "GET /api/evaluations": () => json(200, evaluationReports(null, { store: "missing", problem: null })),
      "GET /api/evaluations/intakes": () => json(200, evaluationIntakes(null, { store: "missing", problem: null })),
    }),
    ready: ["[data-store-of='ledger']"],
    expected: [
      "views.evaluations.reports.unreadable_what",
      "views.evaluations.intakes.unreadable_what",
    ],
  },
  {
    name: "a refused store and an unreadable ledger",
    routes: readRoutes({
      "GET /api/evaluations": () => json(200, evaluationReports(null, { store: "refused", problem: "not_a_directory" })),
      "GET /api/evaluations/intakes": () => json(200, evaluationIntakes(null, { store: "unreadable", problem: "not_a_file" })),
    }),
    ready: ["[data-store-of='ledger']"],
    expected: ["views.evaluations.store_problem.not_a_directory", "views.evaluations.store_problem.not_a_file"],
  },
  {
    name: "other store problems",
    routes: readRoutes({
      "GET /api/evaluations": () => json(200, evaluationReports(null, { store: "refused", problem: "symlink_in_path" })),
      "GET /api/evaluations/intakes": () => json(200, evaluationIntakes(null, { store: "unreadable", problem: "unreadable" })),
    }),
    ready: ["[data-store-of='ledger']"],
    expected: ["views.evaluations.store_problem.symlink_in_path", "views.evaluations.store_problem.unreadable"],
  },
  {
    name: "empty lists",
    routes: readRoutes({
      "GET /api/evaluations": () => json(200, evaluationReports([])),
      "GET /api/evaluations/intakes": () => json(200, evaluationIntakes([evaluationIntake()])),
    }),
    ready: ["[data-panel='evaluation-reports'] [data-empty]", "table[data-evaluation-intakes]"],
    expected: ["views.evaluations.reports.empty"],
  },
  {
    name: "no intake row",
    routes: readRoutes({ "GET /api/evaluations/intakes": () => json(200, evaluationIntakes([])) }),
    ready: ["[data-panel='evaluation-intakes'] [data-empty]"],
    expected: ["views.evaluations.intakes.empty"],
  },
];

fx.describeScreenTexts({
  view: "Evaluations",
  sources: ["src/views/Evaluations.tsx"],
  prefix: "views.evaluations.",
  path: "/evaluations",
  states,
  notRendered: {
    "views.evaluations.reports.loading": "shown only while the read is pending, which no settled state keeps on the page",
    "views.evaluations.intakes.loading": "shown only while the read is pending, which no settled state keeps on the page",
    "views.evaluations.store.what_reports": "a part of the store sentence, shown only inside it",
    "views.evaluations.store.what_ledger": "a part of the store sentence, shown only inside it",
    "views.evaluations.store.missing": "shown with the store's name filled in, checked by a test above",
    "views.evaluations.store.refused": "shown with the store's name and reason filled in",
    "views.evaluations.store.unreadable": "shown with the store's name and reason filled in",
    "views.evaluations.integrity.refused": "shown with the reason filled in, checked by a test above",
    "views.evaluations.candidate.verified": "a verified candidate says nothing: the sentence is only for the others",
    "views.evaluations.role.candidate": "drawn by the report screen, whose test renders it",
    "views.evaluations.role.baseline": "drawn by the report screen, whose test renders it",
    "views.evaluations.role.delta": "drawn by the report screen, whose test renders it",
  },
});

describe("Evaluations texts are in the catalog (Y33)", () => {
  it("the source holds no written text", () => {
    expect(describeFindings(scanFiles(["src/views/Evaluations.tsx"]))).toBe("");
  });
});
