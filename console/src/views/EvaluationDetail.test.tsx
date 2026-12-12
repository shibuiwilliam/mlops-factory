import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import * as fx from "../testFixtures";
import type { Routes, ScreenState } from "../testFixtures";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { describeFindings, scanFiles } from "../i18n/scan";
import { DIGEST_A, DIGEST_C, REPORT_A, REPORT_REFUSED, evaluationDetail, evaluationItem, readRoutes, refusedReport } from "../testFixtures";

const route = (detail = evaluationDetail(), digest = REPORT_A): Routes => ({
  [`GET /api/evaluations/${digest}`]: () => json(200, detail),
});
function open(over: Routes = route(), path = `/evaluations/${REPORT_A}`) {
  const { fetch, calls } = scriptedFetch(readRoutes(over));
  renderApp(createApiClient(fetch), path);
  return calls;
}
const view = () => screen.getByLabelText("View");
const metrics = () => screen.findByRole("table", { name: "Values recorded in the report, with their intervals" });
const RULING = /合格|不合格|配備可|因果|\bdeployable\b|\bcausal\b|\bpassed\b|\bfailed to\b/i;

describe("Evaluation report", () => {
  it("reads the report by its digest and shows its recorded values, intervals and method", async () => {
    const calls = open();
    const table = await metrics();
    expect(calls.map((c) => c.url)).toContain(`/api/evaluations/${REPORT_A}`);
    const rows = [...table.querySelectorAll("tbody tr")];
    expect(rows.map((r) => `${r.getAttribute("data-metric-name") ?? ""}/${r.getAttribute("data-metric-role") ?? ""}`)).toEqual([
      "average_precision/candidate",
      "average_precision/baseline",
      "average_precision/delta",
      "recall_at_alert_rate/candidate",
    ]);
    expect(rows[2]?.textContent).toContain("positive means better");
    const lower = rows[2]?.querySelector("[data-cell='lower'] .measure") as HTMLElement;
    expect(lower.getAttribute("data-state")).toBe("not_measured");
    expect(lower.querySelector(".measure-value")).toBeNull();
    expect(rows[2]?.querySelector("[data-cell='count']")?.textContent).toBe("not recorded");
    expect(rows[3]?.querySelector("[data-cell='estimate'] .measure")?.getAttribute("data-state")).toBe("not_measured");
    expect(view().textContent).toContain("paired_bootstrap");
    expect(view().querySelector("[data-slice='type_h']")?.getAttribute("data-verdict")).toBe("inconclusive");
    expect(view().querySelectorAll("[data-slice] .measure")).toHaveLength(0);
    expect(view().querySelector("[data-reason-code='threshold_pending']")).not.toBeNull();
    expect(view().textContent).not.toMatch(RULING);
    const crumbs = screen.getByRole("navigation", { name: /breadcrumb|path/i });
    expect(within(crumbs).getByRole("link", { name: "Evaluations" }).getAttribute("href")).toBe("/evaluations");
  });

  it("says the ledger backs a report only then, and warns above its content otherwise", async () => {
    open();
    await metrics();
    expect(view().querySelector("[data-provenance='ledger_backed']")?.textContent).toContain("computed by the evaluator");
    expect(view().querySelector(".notice-warn[data-provenance]")).toBeNull();
    for (const provenance of ["not_backed", "test_hook"] as const) {
      const item = evaluationItem({ verdict: "pass", provenance, ledger_match: provenance === "not_backed" ? "not_named" : "matches", primary_value: null });
      open(route(evaluationDetail({ item, metrics: [], intakes: [] })));
      await waitFor(() => {
        expect(screen.getAllByLabelText("View").at(-1)?.querySelector(`.notice-warn[data-provenance='${provenance}']`)).not.toBeNull();
      });
      const shown = screen.getAllByLabelText("View").at(-1) as HTMLElement;
      expect(shown.querySelector("[data-provenance='ledger_backed']")).toBeNull();
      expect(shown.textContent).not.toMatch(/the evaluator computed|computed by the evaluator/i);
      // the warning comes before the verdict it qualifies
      const warning = shown.querySelector("[data-provenance]") as HTMLElement;
      expect(warning.compareDocumentPosition(shown.querySelector("dl") as HTMLElement) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    }
  });

  it("links the candidate, the baseline, the permit and shows permits as view only", async () => {
    open();
    await metrics();
    const links = [...view().querySelectorAll("dl a[data-resource-kind='candidate']")].map((a) => a.getAttribute("href"));
    expect(links).toEqual([`/models/${DIGEST_A}`, `/models/${DIGEST_C}`]);
    const permits = view().querySelector("table[data-evaluation-permits]") as HTMLElement;
    expect(permits.querySelector("a[data-resource-kind='permit']")?.getAttribute("href")).toBe("/permits/permit-0123456789abcdef");
    expect(view().querySelector("[data-permits-view-only]")?.textContent).toContain("outside the console");
    for (const button of within(view()).queryAllByRole("button")) expect(button.textContent).not.toMatch(/admit|issue|revoke|run|evaluate/i);
    expect(view().querySelector("form")).toBeNull();
  });

  it("a refused report shows only why and the ledger rows that name it", async () => {
    const detail = evaluationDetail({
      item: refusedReport({ report: REPORT_REFUSED, problem: "missing" }),
      contract: null,
      evaluator: null,
      data_manifest_digest: null,
      metrics: null,
      slices: null,
    });
    open(route(detail, REPORT_REFUSED), `/evaluations/${REPORT_REFUSED}`);
    await screen.findByText(/This report is refused/);
    expect(view().textContent).toContain("there is no file for it");
    expect(view().querySelector("table[data-evaluation-metrics]")).toBeNull();
    expect(view().querySelector("table[data-evaluation-slices]")).toBeNull();
    expect(view().querySelector("table[data-evaluation-intakes]")).not.toBeNull();
    expect(view().textContent).not.toContain("paired_bootstrap");
  });

  it("an unreadable ledger is said, never an empty list of rows or permits", async () => {
    open(route(evaluationDetail({ item: evaluationItem({ ledger_match: "unavailable" }), intakes: null, permits: null })));
    await metrics();
    expect(view().querySelectorAll("[data-unreadable='true']")).toHaveLength(2);
    expect(view().querySelector("table[data-evaluation-permits]")).toBeNull();
    expect(view().querySelector("[data-ledger-match='unavailable']")).not.toBeNull();
  });

  it("refuses an address that is not a digest without a request; 404 and 503 are named", async () => {
    const calls = open(route(), "/evaluations/not-a-digest");
    expect((await screen.findByRole("alert")).textContent).toContain("not the sha256 digest of a report");
    expect(calls.some((c) => c.url.startsWith("/api/evaluations/sha256"))).toBe(false);
    open({ [`GET /api/evaluations/${REPORT_A}`]: () => json(404, { error: "not_found", reasons: ["no such report"] }) });
    await waitFor(() => {
      expect(screen.getAllByLabelText("View").at(-1)?.querySelector("[data-kind='not_found']")).not.toBeNull();
    });
    open({ [`GET /api/evaluations/${REPORT_A}`]: () => json(503, { error: "report_unavailable", reasons: ["the report could not be read"] }) });
    await waitFor(() => {
      expect(screen.getAllByLabelText("View").at(-1)?.querySelector("[role='alert'][data-kind='unavailable']")).not.toBeNull();
    });
  });

  it("says there is no chart and why", async () => {
    open();
    await metrics();
    expect(view().querySelector("[data-not-charted='EvaluationDetail']")?.textContent).toContain("No chart here");
  });
});

// ---- Y33: the texts of the view are messages of the catalog, in English and in Japanese -------------------------
const base = (detail = evaluationDetail()) => readRoutes(route(detail));
const states: readonly ScreenState[] = [
  {
    name: "a report with everything",
    routes: base(evaluationDetail({ metrics_more: true, slices_more: true, intakes_more: true, permits_more: true })),
    ready: ["table[data-evaluation-metrics]", "table[data-evaluation-permits]"],
    expected: [
      "views.evaluation_detail.title",
      "views.evaluation_detail.trail_evaluations",
      "views.evaluation_detail.report",
      "views.evaluation_detail.integrity",
      "views.evaluation_detail.verdict",
      "views.evaluation_detail.candidate",
      "views.evaluation_detail.case_and_model",
      "views.evaluation_detail.baseline",
      "views.evaluation_detail.isolation",
      "views.evaluation_detail.created",
      "views.evaluation_detail.ledger_match",
      "views.evaluation_detail.match.matches",
      "views.evaluation_detail.evaluator",
      "views.evaluation_detail.data_manifest",
      "views.evaluation_detail.contract_digest",
      "views.evaluation_detail.contract.found",
      "views.evaluation_detail.contract_version",
      "views.evaluation_detail.ci_method",
      "views.evaluation_detail.primary_metric",
      "views.evaluation_detail.mlflow_title",
      "views.evaluation_detail.mlflow_not_acceptance",
      "views.evaluation_detail.reasons.title",
      "views.evaluation_detail.reasons.hint",
      "views.evaluation_detail.metrics.title",
      "views.evaluation_detail.metrics.caption",
      "views.evaluation_detail.metrics.more",
      "views.evaluation_detail.metrics.col_metric",
      "views.evaluation_detail.metrics.col_role",
      "views.evaluation_detail.metrics.col_primary",
      "views.evaluation_detail.metrics.col_estimate",
      "views.evaluation_detail.metrics.col_lower",
      "views.evaluation_detail.metrics.col_upper",
      "views.evaluation_detail.metrics.col_count",
      "views.evaluation_detail.primary_yes",
      "views.evaluation_detail.primary_no",
      "views.evaluation_detail.slices.title",
      "views.evaluation_detail.slices.hint",
      "views.evaluation_detail.slices.caption",
      "views.evaluation_detail.slices.more",
      "views.evaluation_detail.slices.col_name",
      "views.evaluation_detail.slices.col_verdict",
      "views.evaluation_detail.intakes.title",
      "views.evaluation_detail.intakes.caption",
      "views.evaluation_detail.intakes.more",
      "views.evaluation_detail.permits.title",
      "views.evaluation_detail.permits.hint",
      "views.evaluation_detail.permits.caption",
      "views.evaluation_detail.permits.more",
      "views.evaluation_detail.permits.col_permit",
      "views.evaluation_detail.permits.col_case",
      "views.evaluation_detail.permits.col_candidate",
      "views.evaluation_detail.permits.col_issued",
      "views.evaluations.role.candidate",
      "views.evaluations.role.baseline",
      "views.evaluations.role.delta",
    ],
  },
  {
    name: "nothing recorded: no baseline, no value, no slice, no row, no permit",
    routes: base(
      evaluationDetail({
        item: evaluationItem({ baseline: null, ledger_match: "not_named" }),
        contract: { contract_digest: DIGEST_C, contract_state: "not_found" },
        metrics: [],
        slices: [],
        intakes: [],
        permits: [],
      }),
    ),
    ready: ["[data-no-baseline]", "[data-panel='evaluation-permits'] [data-empty]"],
    expected: [
      "views.evaluation_detail.no_baseline",
      "views.evaluation_detail.contract.not_found",
      "views.evaluation_detail.match.not_named",
      "views.evaluation_detail.metrics.empty",
      "views.evaluation_detail.slices.empty",
      "views.evaluation_detail.intakes.empty",
      "views.evaluation_detail.permits.empty",
    ],
  },
  {
    name: "the contract is not known and the primary metric unknown; the ledger differs",
    routes: base(
      evaluationDetail({
        item: evaluationItem({ ledger_match: "differs" }),
        contract: { contract_digest: DIGEST_C, contract_state: "unreadable" },
        metrics: [fx.evaluationMetric({ primary: null })],
      }),
    ),
    ready: ["table[data-evaluation-metrics]"],
    expected: ["views.evaluation_detail.contract.unreadable", "views.evaluation_detail.match.differs", "views.evaluation_detail.primary_unknown"],
  },
  {
    name: "a refused report with an unreadable ledger",
    routes: base(
      evaluationDetail({
        item: refusedReport({ report: REPORT_A }),
        contract: null,
        metrics: null,
        slices: null,
        intakes: null,
        permits: null,
      }),
    ),
    ready: ["[data-unreadable='true']"],
    expected: ["views.evaluation_detail.refused_report"],
  },
  {
    name: "the ledger match of a report whose ledger cannot be read",
    routes: base(evaluationDetail({ item: evaluationItem({ ledger_match: "unavailable" }) })),
    ready: ["[data-ledger-match='unavailable']"],
    expected: ["views.evaluation_detail.match.unavailable"],
  },
  {
    name: "a permit with a value that cannot be shown",
    routes: base(evaluationDetail({ permits: [{ permit_id: "permit-0123456789abcdef", case: null, candidate: null, issued_at: null, refused_fields: ["issued_at"] }] })),
    ready: ["[data-refused-field='issued_at']"],
    expected: ["views.evaluation_detail.permits.refused_value"],
  },
  {
    name: "an address that is not a digest",
    path: "/evaluations/abc",
    routes: readRoutes(),
    ready: ["[data-kind='invalid']"],
    expected: ["views.evaluation_detail.not_a_report", "views.evaluation_detail.invalid"],
  },
];

fx.describeScreenTexts({
  view: "EvaluationDetail",
  sources: ["src/views/EvaluationDetail.tsx"],
  prefix: "views.evaluation_detail.",
  path: `/evaluations/${REPORT_A}`,
  states,
});

describe("Evaluation report texts are in the catalog (Y33)", () => {
  it("the source holds no written text", () => {
    expect(describeFindings(scanFiles(["src/views/EvaluationDetail.tsx"]))).toBe("");
  });
});
