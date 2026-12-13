import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import * as fx from "../testFixtures";
import type { ScreenState } from "../testFixtures";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import type { InferenceGroups } from "../api/client";
import { dashboardRows, explanationItem, explanationState, inferenceGroup, inferenceGroups, jobSummary, jobSummaryItem, measured, notMeasured, readRoutes, refused, row, withScope } from "../testFixtures";

function open(over = {}) {
  const { fetch, calls } = scriptedFetch(readRoutes(over));
  renderApp(createApiClient(fetch), "/inference");
  return calls;
}

describe("Inference", () => {
  it("shows counts, latency and error aggregates from the API", async () => {
    const calls = open({
      "GET /api/inference": () =>
        json(
          200,
          dashboardRows([
            row("row-0000000000e1", { section: "requests", dimensions: { case: "anomaly_demo" }, values: [measured("requests", 120), measured("errors", 0)] }),
            row("row-0000000000e2", { section: "latency", dimensions: { case: "anomaly_demo" }, values: [measured("latency_p95", 12.5, "ms", { n: 120 })] }),
            row("row-0000000000e3", { section: "errors", dimensions: { case: "fraud_demo" }, values: [notMeasured("error_rate", "not_measured", "ratio")] }),
          ]),
        ),
    });
    await screen.findByRole("table", { name: "Counts, latency and errors" });
    expect(calls.map((c) => c.url)).toContain("/api/inference?limit=50&offset=0");
    expect(document.querySelector("[data-metric='requests']")?.textContent).toContain("120");
    expect(document.querySelector("[data-metric='latency_p95']")?.textContent).toContain("12.5 ms");
    expect(document.querySelector("[data-metric='latency_p95']")?.textContent).toContain("n=120");
    // a measured zero error count stays a measured zero ...
    const errors = document.querySelector("[data-metric='errors']");
    expect(errors?.getAttribute("data-state")).toBe("measured");
    expect(errors?.querySelector(".measure-value")?.textContent).toBe("0");
    // ... and an unmeasured rate is not a zero
    const rate = document.querySelector("[data-metric='error_rate']");
    expect(rate?.getAttribute("data-state")).toBe("not_measured");
    expect(rate?.querySelector(".measure-value")).toBeNull();
  });

  it("says it shows aggregates only", async () => {
    open();
    await screen.findByRole("table", { name: "Counts, latency and errors" });
    expect(screen.getByText(/no request input and no prediction is shown/)).toBeTruthy();
  });

  it("an empty answer says so", async () => {
    open({ "GET /api/inference": () => json(200, dashboardRows([])) });
    await screen.findByText("No rows on this page.");
  });

  it.each([
    [503, "unavailable"],
    [500, "server"],
    [408, "timeout"],
    [403, "forbidden"],
    [422, "invalid"],
  ])("HTTP %i is named (%s)", async (status, kind) => {
    open({ "GET /api/inference": () => json(status, { error: "some_code", reasons: ["why"] }) });
    await waitFor(() => {
      expect(document.querySelector(`[role='alert'][data-kind='${kind}']`)).not.toBeNull();
    });
    expect(document.querySelector("table.rows")).toBeNull();
  });
});

// ---- Y36: the breakdown, the job results and the explanation state ------------------------------------------------

const ok = (body: unknown) => () => json(200, body);
const panel = async (id: string): Promise<HTMLElement> =>
  waitFor(() => {
    const found = document.querySelector<HTMLElement>(`[data-panel="${id}"]`);
    expect(found?.querySelector("[data-testid='freshness'], .freshness, table, [data-store], p")).toBeTruthy();
    expect(found?.querySelector("[role='status']")?.textContent ?? "").not.toContain("Loading");
    return found as HTMLElement;
  });
const GROUPS = ["inference-by-candidate", "inference-by-release", "inference-by-backend"] as const;
describe("Inference supplement (Y36)", () => {
  it("lists the groups by candidate, release and backend with the successful responses beside the counts", async () => {
    const calls = open();
    await screen.findByRole("table", { name: "By backend" });
    for (const url of ["by-candidate", "by-release", "by-backend"]) expect(calls.map((c) => c.url)).toContain(`/api/inference/${url}?limit=50&offset=0`);
    for (const id of GROUPS) {
      const found = await panel(id);
      await waitFor(() => {
        expect(found.querySelector("tr[data-group]")).not.toBeNull();
      });
      const group = found.querySelector("tr[data-group]") as HTMLElement;
      expect(group.querySelector("[data-metric='attempts'] .measure-value")?.textContent).toBe("24");
      expect(group.querySelector("[data-metric='ok_responses'] .measure-value")?.textContent).toBe("21");
      expect(group.querySelector("[data-metric='timeouts'] .measure-value")?.textContent).toBe("2");
      expect(group.querySelector("[data-metric='inference_latency_p95']")?.textContent).toContain("12.123 ms");
      expect(group.querySelector("[data-metric='inference_latency_p95']")?.textContent).toContain("n=21");
    }
  });

  it("draws a latency chart for each group with the successful responses beside it", async () => {
    open();
    for (const id of GROUPS) {
      const found = await panel(id);
      await waitFor(() => {
        expect(found.querySelector("[data-placed='inference-group-latency'] figure.chart")).not.toBeNull();
      });
      expect(found.querySelector("figure.chart")?.getAttribute("data-empty")).not.toBe("true");
      expect(found.querySelector("[data-chart-successes] [data-metric='ok_responses'] .measure-value")?.textContent).toBe("21");
    }
  });

  it("draws no chart and says there is no data when no group has a measured latency", async () => {
    const silent = [inferenceGroup({ latency_p50: notMeasured("inference_latency_p50", "not_measured", "ms"), latency_p95: notMeasured("inference_latency_p95", "not_measured", "ms") })];
    open({
      "GET /api/inference/by-candidate": ok(inferenceGroups("candidate", silent)),
      "GET /api/inference/by-release": ok(inferenceGroups("release", [])),
      "GET /api/inference/by-backend": ok(inferenceGroups("backend", [], { store: "missing", total: notMeasured("total", "not_recorded"), complete: true })),
    });
    for (const id of GROUPS) {
      const found = await panel(id);
      const frame = await waitFor(() => {
        const chart = found.querySelector("[data-placed='inference-group-latency'] figure.chart");
        expect(chart).not.toBeNull();
        return chart as HTMLElement;
      });
      expect(frame.getAttribute("data-empty")).toBe("true");
      expect(frame.textContent).toContain("No data");
      expect(frame.querySelector("[data-chart-empty]")?.textContent).toContain("successful response");
      // the frame holds words only: no bar, no axis and no number
      expect(frame.querySelector("rect.chart-bar, .chart-bar, line, [data-table-value]")).toBeNull();
    }
    expect((await panel("inference-by-release")).textContent).toContain("No recorded attempt for this selection.");
    expect((await panel("inference-by-backend")).textContent).toContain("so nothing was recorded");
  });

  it("says how many groups of the page are not drawn when only some have a latency", async () => {
    const mixed = [inferenceGroup(), inferenceGroup({ id: "row-0000000000b7", latency_p50: notMeasured("inference_latency_p50", "unavailable", "ms"), latency_p95: notMeasured("inference_latency_p95", "unavailable", "ms") })];
    open({ "GET /api/inference/by-candidate": ok(inferenceGroups("candidate", mixed)) });
    const found = await panel("inference-by-candidate");
    await waitFor(() => {
      expect(found.querySelector("[data-chart-untimed]")).not.toBeNull();
    });
    expect(found.querySelector("[data-chart-untimed]")?.textContent).toBe("Groups of this page with no measured latency, not drawn (the table says why): 1");
    expect(found.querySelectorAll("[data-placed-row]")).toHaveLength(1);
    expect(found.querySelector("[data-placed-row='row-0000000000b7']")).toBeNull();
  });

  it("a latency that is withheld is not drawn and is not said to be no data", async () => {
    const withheld = [inferenceGroup({ latency_p50: notMeasured("inference_latency_p50", "unavailable", "ms"), latency_p95: notMeasured("inference_latency_p95", "unavailable", "ms"), complete: false })];
    open({ "GET /api/inference/by-candidate": ok(inferenceGroups("candidate", withheld, { complete: false })) });
    const found = await panel("inference-by-candidate");
    const frame = await waitFor(() => {
      const chart = found.querySelector("[data-placed='inference-group-latency'] figure.chart");
      expect(chart).not.toBeNull();
      return chart as HTMLElement;
    });
    expect(frame.getAttribute("data-empty")).toBe("true");
    expect(frame.querySelector("[data-chart-not-drawn]")?.textContent).toContain("is not measured");
    expect(frame.textContent).not.toContain("No data");
    expect(frame.querySelector(".chart-bar")).toBeNull();
  });

  it.each(["refused", "unreadable", "over_bound"] as const)("a %s store draws no chart, lists nothing and never says there is none", async (store) => {
    const unread = (by: InferenceGroups["by"]) => ok(inferenceGroups(by, null, { store, problem: store === "refused" ? "symlink_in_path" : store === "over_bound" ? "too_many_records" : "needs_recovery" }));
    open({
      "GET /api/inference/by-candidate": unread("candidate"),
      "GET /api/inference/by-release": unread("release"),
      "GET /api/inference/by-backend": unread("backend"),
    });
    for (const id of GROUPS) {
      const found = await panel(id);
      await waitFor(() => {
        expect(found.querySelector(`[data-store='${store}']`)).not.toBeNull();
      });
      expect(found.querySelector("[data-placed]")).toBeNull();
      expect(found.querySelector("table.inference-groups")).toBeNull();
      // one notice says why there is no list: "not computed" is not also "could not be read", and the reverse
      if (store === "over_bound") {
        expect(found.querySelector("[data-unreadable]")).toBeNull();
        expect(found.textContent).toContain("Not computed");
        expect(found.textContent).not.toContain("could not be read");
      } else {
        expect(found.querySelector("[data-unreadable]")).not.toBeNull();
        expect(found.textContent).not.toContain("Not computed");
      }
      for (const words of ["No recorded attempt", "nothing was recorded", "No data"]) expect(found.textContent).not.toContain(words);
    }
  });

  it.each([
    ["over_bound", "over_bound", false],
    ["over_bound", "unreadable", false],
    ["refused", "unreadable", true],
  ] as const)("job stores that are %s and %s say why once each", async (batch, async_, unreadable) => {
    open({
      "GET /api/inference/job-summary": ok(
        jobSummary(null, {
          batch_store: batch,
          batch_problem: batch === "over_bound" ? "too_many_records" : "symlink_in_path",
          async_store: async_,
          async_problem: async_ === "over_bound" ? "too_many_records" : "missing_table",
        }),
      ),
    });
    const found = await panel("inference-job-summary");
    await waitFor(() => {
      expect(found.querySelector(`[data-job-store='async'] [data-store='${async_}']`)).not.toBeNull();
    });
    expect(found.querySelector(`[data-job-store='batch'] [data-store='${batch}']`)).not.toBeNull();
    expect(found.querySelector("[data-unreadable]") !== null).toBe(unreadable);
    expect(found.textContent.includes("could not be read")).toBe(unreadable);
    expect(found.querySelector("table.inference-jobs")).toBeNull();
    for (const words of ["so none was recorded", "No batch or asynchronous job", "does not exist"]) expect(found.textContent).not.toContain(words);
  });

  it("a source that was not read or not computed is never said to be not found", async () => {
    const source = (id: string, present: boolean, note: string | null) => ({ id: `src-${id.repeat(12)}`, kind: "directory", table: null, where: {}, seq_first: null, seq_last: null, row_count: null, path: ".factory/events/explanations", digest: null, present, note }) as const;
    open({
      "GET /api/inference/job-summary": ok(
        jobSummary([], {
          sources: [
            source("1", false, "refused or unreadable: not read"),
            source("2", false, "more records than the console aggregates: not computed"),
            source("3", false, "the document is listed by its digest only: no field of it is shown"),
            source("4", false, "the store of these records does not exist: nothing was recorded"),
            source("5", false, null),
            source("6", true, "the document is listed by its digest only: no field of it is shown"),
          ],
        }),
      ),
    });
    const found = await panel("inference-job-summary");
    await waitFor(() => {
      expect(found.querySelectorAll("details.sources tbody tr")).toHaveLength(6);
    });
    expect([...found.querySelectorAll("details.sources tbody tr td:last-child")].map((cell) => cell.textContent)).toEqual([
      "not read: refused or unreadable",
      "not computed: more than the console aggregates",
      "not read: refused or unreadable",
      "no: looked for and not found",
      "no: looked for and not found",
      "yes",
    ]);
  });

  it("an empty list of which it is not known that there is none says so, never that there is none", async () => {
    const cut = { applied: "partial", project: "anomaly_demo", model: "iforest", unfiltered_sections: ["candidate_scan"] } as const;
    const unknown = notMeasured("total", "unavailable");
    const view = open({
      "GET /api/inference/by-candidate": ok(withScope(inferenceGroups("candidate", [], { total: unknown, complete: false }), cut)),
      "GET /api/inference/by-release": ok(withScope(inferenceGroups("release", [], { total: unknown, complete: false }), cut)),
      "GET /api/inference/by-backend": ok(withScope(inferenceGroups("backend", [], { total: unknown, complete: false }), cut)),
      "GET /api/inference/job-summary": ok(withScope(jobSummary([], { total: unknown }), cut)),
      "GET /api/inference/explanations": ok(withScope(explanationState([], { total: unknown }), cut)),
    });
    expect(view.length).toBeGreaterThanOrEqual(0);
    for (const id of [...GROUPS, "inference-job-summary", "inference-explanations"]) {
      const found = await panel(id);
      await waitFor(() => {
        expect(found.querySelector("[data-empty-unknown]")).not.toBeNull();
      });
      expect(found.querySelector("p.none[data-empty]")).toBeNull();
      expect(found.querySelector("[data-placed]")).toBeNull();
    }
  });

  it("says what the records do not hold", async () => {
    open();
    await screen.findByRole("table", { name: "By candidate" });
    const text = document.querySelector("[data-not-recorded]")?.textContent ?? "";
    expect(text).toContain("Not recorded by the attempt: the backend");
    expect(text).toContain("refused before it was reserved");
    expect(text).toContain("router");
    expect(text).toContain("retention");
  });

  it("lists the batch and asynchronous job results as counts and states only", async () => {
    open();
    const table = await screen.findByRole("table", { name: "Batch and asynchronous job results" });
    const rows = within(table).getAllByRole("row").slice(1);
    expect(rows).toHaveLength(2);
    expect(rows[0]?.getAttribute("data-job-status")).toBe("completed");
    expect(rows[0]?.querySelector("[data-metric='summary_items'] .measure-value")?.textContent).toBe("200");
    expect(rows[0]?.querySelector("[data-metric='summary_failed'] .measure-value")?.textContent).toBe("0");
    const asynchronous = rows[1]?.querySelector("[data-metric='summary_failed']");
    expect(asynchronous?.getAttribute("data-state")).toBe("not_measured");
    expect(table.querySelector("a[href*='/jobs/']")).toBeNull();
    expect((await panel("inference-job-summary")).textContent).toContain("Counts and states only");
  });

  it("a job store that cannot be read is said so, and the other store is still listed", async () => {
    open({
      "GET /api/inference/job-summary": ok(
        jobSummary([jobSummaryItem()], { async_store: "unreadable", async_problem: "needs_recovery", async_unassigned: refused("unassigned_jobs", "unreadable"), total: notMeasured("total", "unavailable") }),
      ),
    });
    const found = await panel("inference-job-summary");
    await waitFor(() => {
      expect(found.querySelector("[data-job-store='async'] [data-store='unreadable']")).not.toBeNull();
    });
    expect(found.querySelectorAll("tr[data-job-group]")).toHaveLength(1);
    expect(found.textContent).not.toContain("so none was recorded");
    expect(found.textContent).not.toContain("No batch or asynchronous job");
  });

  it("shows the explanation state of each candidate, and an unfaithful one reads unfaithful", async () => {
    open({
      "GET /api/inference/explanations": ok(
        explanationState([
          explanationItem(),
          explanationItem({ id: "row-0000000000da", candidate: `sha256:${"7".repeat(64)}`, candidate_document: "not_found", explanation: notMeasured("explanation_status", "unavailable", "status"), explanation_reports: notMeasured("explanation_reports", "unavailable") }),
        ]),
      ),
    });
    const table = await screen.findByRole("table", { name: "Explanation state" });
    const rows = within(table).getAllByRole("row").slice(1);
    expect(rows[0]?.querySelector("[data-metric='explanation_status'] .measure-value")?.textContent).toContain("unfaithful");
    expect(rows[0]?.querySelector("[data-metric='online_explanation_requests'] .measure-value")?.textContent).toBe("3");
    expect(rows[1]?.querySelector("[data-metric='explanation_status']")?.getAttribute("data-state")).toBe("not_measured");
    expect(rows[1]?.querySelector("[data-metric='explanation_status'] .measure-value")).toBeNull();
    // a candidate with no document has no screen: it is not a link
    expect(rows[1]?.querySelector("a")?.getAttribute("href") ?? "").not.toContain("/models/");
    const note = document.querySelector("[data-explanation-note]")?.textContent ?? "";
    expect(note).toContain("diagnostic");
    expect(note).toContain("not a cause");
  });

  it("links a release only when a release record names it", async () => {
    open({
      "GET /api/inference/by-release": ok(
        inferenceGroups("release", [
          inferenceGroup({ id: "row-0000000000b2", release_id: `rel-${"a".repeat(64)}`, release_page: "recorded" }),
          inferenceGroup({ id: "row-0000000000b3", release_id: `rel-${"c".repeat(64)}`, release_page: "not_recorded" }),
        ]),
      ),
    });
    await screen.findByRole("table", { name: "By release" });
    const rows = document.querySelectorAll("[data-inference-groups='release'] tr[data-group] [data-part='release']");
    expect(rows[0]?.querySelector("a")?.getAttribute("href")).toBe(`/releases/rel-${"a".repeat(64)}`);
    expect(rows[1]?.querySelector("a")).toBeNull();
    expect(rows[1]?.textContent).toContain("no release record names it");
  });

  it("one panel that fails (503) names the failure and leaves the others", async () => {
    open({ "GET /api/inference/job-summary": () => json(503, { error: "inference_unavailable", reasons: ["why"] }) });
    const found = await panel("inference-job-summary");
    await waitFor(() => {
      expect(found.querySelector("[role='alert'][data-kind='unavailable']")).not.toBeNull();
    });
    expect(found.querySelector("table")).toBeNull();
    await screen.findByRole("table", { name: "Explanation state" });
  });
});

// ---- Y26: the texts of the view are messages of the catalog, in English and in Japanese -------------------------
const incomplete = (by: InferenceGroups["by"]) =>
  fx.inferenceGroups(
    by,
    [
      fx.inferenceGroup({ candidate: null, candidate_document: null, release_id: `rel-${"a".repeat(64)}`, release_page: "not_recorded", complete: false }),
      fx.inferenceGroup({ id: "row-0000000000b4", candidate_document: "not_found", complete: false }),
      fx.inferenceGroup({ id: "row-0000000000b5", candidate_document: "digest_mismatch" }),
      fx.inferenceGroup({ id: "row-0000000000b6", candidate_document: "unreadable" }),
    ],
    { complete: false },
  );
const answered = (body: unknown) => () => json(200, body);
type Problem = NonNullable<InferenceGroups["problem"]>;
/** Every problem word, shown by one panel of one of these states. */
const PROBLEM_SETS: readonly (readonly [Problem, Problem, Problem])[] = [
  ["symlink_in_path", "not_a_directory", "not_a_file"],
  ["linked_file", "unreadable", "not_a_database"],
  ["missing_column", "locked", "needs_recovery"],
  ["changed_during_read", "replay_marker", "too_many_records"],
  ["too_large", "too_many_keys", "missing_table"],
];
const unreadStates: readonly ScreenState[] = PROBLEM_SETS.map(([first, second, third], index) => ({
  name: `stores not read: ${first}`,
  routes: fx.readRoutes({
    "GET /api/inference/by-candidate": answered(fx.inferenceGroups("candidate", null, { store: "refused", problem: first })),
    "GET /api/inference/by-release": answered(fx.inferenceGroups("release", null, { store: "unreadable", problem: second })),
    "GET /api/inference/by-backend": answered(fx.inferenceGroups("backend", null, { store: "over_bound", problem: third })),
    "GET /api/inference/job-summary": answered(
      fx.jobSummary(null, index === 0 ? { batch_store: "over_bound", batch_problem: "too_many_records", batch_recorded: fx.measured("recorded_jobs", 100001), async_store: "unreadable" } : {}),
    ),
    "GET /api/inference/explanations": answered(fx.explanationState(null, { online_store: "refused", online_problem: "linked_file" })),
  }),
  ready: ["[data-inference-breakdown] [data-store='over_bound']", "[data-candidate-store='unreadable']"],
  expected: [
    `views.inference.problem.${first}`,
    `views.inference.problem.${second}`,
    `views.inference.problem.${third}`,
    ...(index === 0
      ? ([
          "views.inference.store.refused",
          "views.inference.store.unreadable",
          "views.inference.store.over_bound",
          "views.inference.groups.subject",
          "views.inference.groups.bound",
          "views.inference.groups.no_chart_unread",
          "views.inference.jobs.batch_subject",
          "views.inference.jobs.bound",
          "views.inference.jobs.async_subject",
          "views.inference.explanations.log_subject",
          "views.inference.explanations.candidates_unreadable",
        ] as const)
      : []),
  ],
}));

const states: readonly ScreenState[] = [
  {
    name: "aggregates listed",
    routes: fx.readRoutes(),
    ready: ["table.rows", "table.inference-groups", "table.inference-jobs", "table.inference-explanations"],
    expected: [
      "views.inference.title",
      "views.inference.rows_title",
      "views.inference.note",
      "views.inference.breakdown.title",
      "views.inference.breakdown.note",
      "views.inference.not_recorded.backend",
      "views.inference.not_recorded.refused_before",
      "views.inference.not_recorded.router",
      "views.inference.not_recorded.retention",
      "views.inference.by.candidate",
      "views.inference.by.release",
      "views.inference.by.backend",
      "views.inference.col.group",
      "views.inference.col.backend",
      "views.inference.col.serving",
      "views.inference.col.responses",
      "views.inference.col.failures",
      "views.inference.col.latency",
      "views.inference.group.case",
      "views.inference.group.provenance",
      "views.inference.group.release",
      "views.inference.group.candidate",
      "views.inference.results.title",
      "views.inference.jobs.title",
      "views.inference.jobs.note",
      "views.inference.jobs.col_kind",
      "views.inference.jobs.col_case",
      "views.inference.jobs.col_status",
      "views.inference.jobs.col_attribution",
      "views.inference.jobs.col_jobs",
      "views.inference.jobs.col_items",
      "views.inference.jobs.col_failed",
      "views.inference.jobs.kind_batch",
      "views.inference.jobs.kind_async",
      "views.inference.jobs.input_rows",
      "views.inference.jobs.input_records",
      "views.inference.jobs.attribution_not_applied",
      "views.inference.explanations.title",
      "views.inference.explanations.note",
      "views.inference.explanations.log_note",
      "views.inference.explanations.col_candidate",
      "views.inference.explanations.col_case",
      "views.inference.explanations.col_reports",
      "views.inference.explanations.col_online",
    ],
  },
  {
    name: "groups, job rows and candidates that are not complete",
    routes: fx.readRoutes({
      "GET /api/inference/by-candidate": answered(incomplete("candidate")),
      "GET /api/inference/by-release": answered(incomplete("release")),
      "GET /api/inference/by-backend": answered(fx.inferenceGroups("backend", [], { total: fx.measured("total", 3) })),
      "GET /api/inference/job-summary": answered(
        fx.jobSummary([fx.jobSummaryItem({ status: null, attribution: "of_model" }), fx.jobSummaryItem({ id: "row-0000000000c3", kind: "async", status: "queued", attribution: "no_candidate_yet" })]),
      ),
      "GET /api/inference/explanations": answered(fx.explanationState([fx.explanationItem({ case: null })])),
    }),
    ready: ["table.inference-groups", "table.inference-jobs", "table.inference-explanations", "[data-empty-page]"],
    expected: [
      "views.inference.groups.incomplete",
      "views.inference.group.incomplete",
      "views.inference.group.no_one_candidate",
      "views.inference.link.no_document",
      "views.inference.link.no_release_record",
      "views.inference.document.digest_mismatch",
      "views.inference.document.unreadable",
      "views.inference.page.empty",
      "views.inference.jobs.status_unreadable",
      "views.inference.jobs.attribution_of_model",
      "views.inference.jobs.attribution_no_candidate_yet",
      "views.inference.explanations.no_case",
    ],
  },
  {
    name: "nothing recorded",
    routes: fx.readRoutes({
      "GET /api/inference/by-candidate": answered(fx.inferenceGroups("candidate", [], { store: "missing", total: fx.notMeasured("total", "not_recorded") })),
      "GET /api/inference/by-release": answered(fx.inferenceGroups("release", [])),
      "GET /api/inference/by-backend": answered(fx.inferenceGroups("backend", [])),
      "GET /api/inference/job-summary": answered(fx.jobSummary([], { batch_store: "missing", async_store: "missing", total: fx.notMeasured("total", "not_recorded") })),
      "GET /api/inference/explanations": answered(fx.explanationState([], { candidate_store: "missing", online_store: "missing", total: fx.notMeasured("total", "not_recorded") })),
    }),
    ready: ["[data-store='missing']", "[data-candidate-store='missing']"],
    expected: [
      "views.inference.groups.missing",
      "views.inference.groups.none",
      "views.inference.jobs.batch_missing",
      "views.inference.jobs.async_missing",
      "views.inference.explanations.log_missing",
      "views.inference.explanations.candidates_missing",
      "views.inference.explanations.nothing_recorded",
    ],
  },
  {
    name: "a selection with no job and no candidate",
    routes: fx.readRoutes({
      "GET /api/inference/job-summary": answered(fx.jobSummary([])),
      "GET /api/inference/explanations": answered(fx.explanationState([])),
    }),
    ready: ["table.inference-groups", "[data-panel='inference-job-summary'] [data-empty]", "[data-panel='inference-explanations'] [data-empty]"],
    expected: ["views.inference.jobs.none", "views.inference.explanations.none"],
  },
  ...unreadStates,
];

fx.describeScreenTexts({
  view: "Inference",
  sources: ["src/views/Inference.tsx"],
  prefix: "views.inference.",
  path: "/inference",
  states,
});
