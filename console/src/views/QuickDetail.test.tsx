import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import * as fx from "../testFixtures";
import type { ScreenState } from "../testFixtures";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { describeFindings, scanFiles } from "../i18n/scan";
import { QUICK_RUN_A, QUICK_RUN_B, QUICK_RUN_C, linkWorld, quickDetail, readRoutes, runningQuickDetail, unreadableQuickDetail } from "../testFixtures";

function open(path: string, over = {}) {
  const { fetch, calls } = scriptedFetch({ ...readRoutes(), ...linkWorld(), ...over });
  renderApp(createApiClient(fetch), path);
  return calls;
}
const view = () => screen.getByLabelText("View");
const panel = (name: string) => view().querySelector(`[data-panel='${name}']`) as HTMLElement;

describe("QuickDetail", () => {
  it("shows the ten steps and their state", async () => {
    const calls = open(`/quick/${QUICK_RUN_A}`);
    await screen.findByRole("heading", { name: "Quick run" });
    await screen.findByRole("table", { name: "The ten steps and their state" });
    expect(calls.map((c) => c.url)).toContain(`/api/quick/${QUICK_RUN_A}`);
    const steps = [...view().querySelectorAll("tr[data-step]")].map((r) => r.getAttribute("data-step"));
    expect(steps).toEqual(["intake", "profile", "split", "screen", "features", "baseline", "tune", "final", "record", "report"]);
    expect(view().querySelectorAll("tr[data-step-state='done']")).toHaveLength(10);
    expect(view().querySelector("[data-run-id]")?.textContent).toBe(QUICK_RUN_A);
  });

  it("shows the split and search counts, the families, and marks the searched values optimistic", async () => {
    open(`/quick/${QUICK_RUN_A}`);
    await screen.findByRole("table", { name: "Model families of the search" });
    const split = panel("quick-split");
    expect(split.textContent).toContain("stratified");
    expect(split.querySelector("[data-metric='train_count'] .measure-value")?.textContent).toBe("98");
    expect(split.querySelector("[data-metric='test_count'] .measure-value")?.textContent).toBe("21");
    const search = panel("quick-search");
    expect(search.querySelector("[data-optimistic-note]")?.textContent).toContain("optimistic");
    expect(search.querySelector("[data-metric='trials_requested'] .measure-value")?.textContent).toBe("4");
    const best = search.querySelector("[data-metric='best_search_value']") as HTMLElement;
    expect(best.textContent).toContain("optimistic after selection");
    expect(best.querySelector(".num")?.textContent).toBe("0.849");
    expect(search.querySelector("tr[data-family='logistic']")?.textContent).toContain("cut by time");
    expect(search.querySelector("tr[data-family='hgb']")?.textContent).toContain("none");
  });

  it("shows the comparison with the baselines: four-word verdicts, the interval with its method, and that tuning is included", async () => {
    open(`/quick/${QUICK_RUN_A}`);
    const table = await screen.findByRole("table", { name: "Paired difference of the final model against each baseline" });
    const dummy = table.querySelector("tr[data-baseline='dummy']") as HTMLElement;
    expect(dummy.querySelector(".badge")?.getAttribute("data-status")).toBe("inconclusive");
    const linear = table.querySelector("tr[data-baseline='linear']") as HTMLElement;
    expect(linear.querySelector(".badge")?.getAttribute("data-status")).toBe("no_detectable_difference");
    // a difference is rounded; the exact value stays in data-raw
    const diff = linear.querySelector("[data-metric='difference'] .num") as HTMLElement;
    expect(diff.textContent).toBe("0.002");
    expect(diff.getAttribute("data-raw")).toBe("0.0022222");
    const comparison = panel("quick-comparison");
    expect(comparison.textContent).toContain("paired_bootstrap");
    expect(comparison.textContent).toContain("1000 resamples");
    expect(comparison.querySelector("[data-tuning-note]")?.textContent).toContain("includes the effect of tuning");
    expect(comparison.querySelector("[data-metric='test_value'] .num")?.textContent).toBe("0.612");
  });

  it("warns when the test part is small, and says dev only, test once and optimistic", async () => {
    open(`/quick/${QUICK_RUN_A}`);
    await screen.findByRole("heading", { name: "Quick run" });
    const small = await screen.findByText(/The test part is small \(fewer than 200 rows\)/);
    expect(small.closest("[data-small-sample]")?.textContent).toContain("a verdict of better can be said on noise");
    expect(view().querySelector("[data-dev-only]")?.textContent).toContain("Dev only: not connected to acceptance, permits, deployment or the Registry");
    expect(view().querySelector("[data-test-once]")).not.toBeNull();
    expect(view().textContent).not.toMatch(/合格|配備可|因果|\bpass(ed)?\b|deployable|causal/i);
  });

  it("no small-sample warning when the test part is large", async () => {
    const large = quickDetail(QUICK_RUN_A, { small_sample_caution: false, test_count: fx.measured("test_count", 450) });
    open(`/quick/${QUICK_RUN_A}`, { [`GET /api/quick/${QUICK_RUN_A}`]: () => json(200, large) });
    await screen.findByRole("table", { name: "The ten steps and their state" });
    expect(view().querySelector("[data-small-sample]")).toBeNull();
  });

  it("shows warnings, the importances labelled as the search-stage model on train only, and the class counts", async () => {
    open(`/quick/${QUICK_RUN_A}`);
    await screen.findByRole("table", { name: "Warnings (reason codes)" });
    expect(view().querySelector("tr[data-warning='small_data']")?.textContent).toContain("intake");
    expect(view().querySelector("tr[data-warning='booster_unavailable']")?.textContent).toContain("2");
    const importance = panel("quick-importance");
    expect(importance.querySelector("[data-importance-model]")?.textContent).toContain("search-stage model, fitted on the train rows only");
    expect(importance.querySelector("tr[data-position='0'] code")?.textContent).toBe("amount");
    // a name that is not in the vocabulary shape arrives as a marker and is shown as such
    expect(importance.querySelector("tr[data-position='1'] code")?.textContent).toBe("text-sha256:0123456789abcdef");
    const classes = panel("quick-classes");
    expect(classes.querySelector("tr[data-class-index='0']")?.textContent).toContain("legit");
    expect(classes.querySelector("tr[data-class-index='1'] code")?.textContent).toMatch(/^text-sha256:[0-9a-f]{16}$/);
  });

  it("shows the model family and digest, the report location, the experiment name and the ledger events", async () => {
    open(`/quick/${QUICK_RUN_A}`);
    await screen.findByRole("table", { name: "Audit events in order" });
    const model = panel("quick-model");
    expect(model.textContent).toContain("logistic");
    expect(model.querySelector("[data-digest], .digest, code")).not.toBeNull();
    expect(model.querySelector("[data-report-path]")?.textContent).toBe(`.factory/reports/quick/${QUICK_RUN_A}`);
    expect(model.querySelector("[data-experiment]")?.textContent).toBe(`quick/${QUICK_RUN_A}`);
    const tracking = model.querySelector("[data-tracking-experiment='found'] a[data-resource-kind='tracking_experiment']");
    expect(tracking?.getAttribute("href")).toBe("/tracking/2"); // Y32: the id the backend found, not the name
    const kinds = [...panel("quick-events").querySelectorAll("tr[data-event-kind]")].map((r) => r.getAttribute("data-event-kind"));
    expect(kinds).toEqual(["started", "step_done", "finished"]);
    expect(panel("quick-events").querySelector("tr[data-seq='3']")?.textContent).toContain("n_rows=140");
  });

  it.each([
    ["not_found", "No link: the MLflow store has no experiment of this name."],
    ["store_missing", "No link: there is no MLflow store."],
    ["store_refused", "No link: the MLflow store is refused and was not read."],
    ["store_unreadable", "No link: the MLflow store cannot be read."],
  ] as const)("says why there is no link to the experiment (%s) and makes none up", async (state, sentence) => {
    open(`/quick/${QUICK_RUN_A}`, { [`GET /api/quick/${QUICK_RUN_A}`]: () => json(200, quickDetail(QUICK_RUN_A, { tracking_state: state, tracking_experiment_id: null })) });
    await screen.findByRole("table", { name: "Audit events in order" });
    const place = panel("quick-model").querySelector(`[data-tracking-experiment='${state}']`);
    expect(place?.textContent).toBe(sentence);
    expect(panel("quick-model").querySelector("a[href^='/tracking']")).toBeNull();
  });

  it("shows the commands as text and never as a control", async () => {
    open(`/quick/${QUICK_RUN_A}`);
    await screen.findByRole("table", { name: "Commands for this run" });
    const commands = panel("quick-commands");
    expect(commands.querySelector("tr[data-command-kind='run'] code")?.textContent).toBe(
      "uv run factory quick run --data <path-to-csv-or-parquet> --target <column>",
    );
    expect(commands.querySelector("tr[data-command-kind='report'] code")?.textContent).toBe(`uv run factory quick report ${QUICK_RUN_A}`);
    expect(within(commands).queryAllByRole("button").filter((b) => !b.classList.contains("info-chip-button"))).toHaveLength(0);
    expect(commands.querySelector("a, form")).toBeNull();
  });

  it("a running run is shown as running with unmeasured values, never 0", async () => {
    open(`/quick/${QUICK_RUN_B}`, { [`GET /api/quick/${QUICK_RUN_B}`]: () => json(200, runningQuickDetail(QUICK_RUN_B)) });
    await screen.findByRole("table", { name: "The ten steps and their state" });
    expect(view().querySelector("[data-run-id]")?.textContent).toBe(QUICK_RUN_B);
    expect(view().querySelectorAll("tr[data-step-state='done']")).toHaveLength(3);
    expect(view().querySelectorAll("tr[data-step-state='pending']")).toHaveLength(7);
    for (const metric of ["train_count", "test_count", "trials_requested", "best_search_value", "valid_value", "test_value"]) {
      const m = view().querySelector(`[data-metric='${metric}']`) as HTMLElement;
      expect(m.getAttribute("data-state"), metric).toBe("not_measured");
      expect(m.querySelector(".measure-value"), metric).toBeNull();
    }
    expect(panel("quick-comparison").querySelector("[data-not-measured]")?.textContent).toContain("the run has not reached its report");
    expect(panel("quick-comparison").textContent).toContain("Not measured: the run has no report summary to say it.");
    expect(panel("quick-importance").textContent).toContain("Not measured");
    expect(view().querySelector("[data-small-sample]")).toBeNull();
    expect(panel("quick-commands").querySelector("tr[data-command-kind='resume'] code")?.textContent).toBe(
      `uv run factory quick run --resume ${QUICK_RUN_B}`,
    );
    expect(panel("quick-events").textContent).toContain("No audit event was found for this run.");
  });

  it("a run whose manifest cannot be read is unreadable and refused, with the way to run again", async () => {
    open(`/quick/${QUICK_RUN_C}`, { [`GET /api/quick/${QUICK_RUN_C}`]: () => json(200, unreadableQuickDetail(QUICK_RUN_C)) });
    await screen.findByRole("table", { name: "The ten steps and their state" });
    expect(view().querySelector("[data-unreadable='true']")?.textContent).toContain("could not be read");
    expect(view().querySelectorAll("tr[data-step-state='unknown']")).toHaveLength(10);
    expect(view().querySelector("[data-metric='train_count']")?.getAttribute("data-state")).toBe("refused");
    expect(view().querySelectorAll("[data-command-kind]")).toHaveLength(1);
    // where the model families would be: not measured with the reason, never "none is recorded"
    expect(panel("quick-search").querySelector("[data-not-measured]")?.textContent).toContain("the run could not be read");
    expect(panel("quick-search").textContent).not.toContain("No model family is recorded");
  });

  it("an events list that could not be read is unreadable, not none", async () => {
    open(`/quick/${QUICK_RUN_A}`, { [`GET /api/quick/${QUICK_RUN_A}`]: () => json(200, quickDetail(QUICK_RUN_A, { events: null })) });
    await screen.findByRole("table", { name: "The ten steps and their state" });
    expect(panel("quick-events").querySelector("[data-unreadable='true']")).not.toBeNull();
    expect(panel("quick-events").querySelector("[data-empty]")).toBeNull();
  });

  it("an id that is not a run id is refused before any request", async () => {
    const calls = open("/quick/20261120-xyz");
    expect((await screen.findByRole("alert")).textContent).toContain("not the shape of");
    expect(calls.filter((c) => c.url.startsWith("/api/quick/"))).toHaveLength(0);
  });

  it("a 404 is a clear not-found panel with the way back to Quick", async () => {
    open(`/quick/${QUICK_RUN_A}`, { [`GET /api/quick/${QUICK_RUN_A}`]: () => json(404, { error: "not_found", reasons: ["no such run"] }) });
    const alert = await screen.findByRole("alert");
    expect(alert.getAttribute("data-kind")).toBe("not_found");
    expect(screen.getByRole("navigation", { name: "Breadcrumb" }).textContent).toContain("Quick");
  });

  it("a 503 is named", async () => {
    open(`/quick/${QUICK_RUN_A}`, { [`GET /api/quick/${QUICK_RUN_A}`]: () => json(503, { error: "run_unavailable", reasons: [] }) });
    await waitFor(() => {
      expect(document.querySelector("[role='alert'][data-kind='unavailable']")).not.toBeNull();
    });
  });

  it("the path back is the Quick list, keeping the Project of the address", async () => {
    open(`/quick/${QUICK_RUN_A}?project=anomaly_demo`);
    await screen.findByRole("heading", { name: "Quick run" });
    await screen.findByRole("table", { name: "The ten steps and their state" });
    const crumbs = screen.getByRole("navigation", { name: "Breadcrumb" });
    expect(within(crumbs).getByRole("link", { name: "Quick" }).getAttribute("href")).toBe("/quick?project=anomaly_demo");
  });

  it("a summary that records little shows not recorded, never 0 or false (counts, flags, resamples, test use)", async () => {
    const sparse = quickDetail(QUICK_RUN_A, {
      families: [
        {
          family: "hgb",
          allocated_trials: null,
          completed_trials: null,
          failed_trials: null,
          skipped_budget: null,
          dropped: null,
          time_cut: null,
          best_value: fx.notMeasured("best_value", "unknown", "score"),
        },
      ],
      interval: { method: "paired_bootstrap", bootstrap_count: null, low: fx.measured("interval_low", 0.1, "score"), high: fx.measured("interval_high", 0.9, "score") },
      test_split_used_once: null,
    });
    open(`/quick/${QUICK_RUN_A}`, { [`GET /api/quick/${QUICK_RUN_A}`]: () => json(200, sparse) });
    const row = (await screen.findByRole("table", { name: "Model families of the search" })).querySelector("tr[data-family='hgb']") as HTMLElement;
    const cells = [...row.querySelectorAll("td")].map((c) => c.textContent);
    expect(cells.slice(0, 3)).toEqual(["not recorded", "not recorded", "not recorded"]);
    expect(cells[4]).toBe("not recorded"); // the notes: no flag is recorded, so "none" is not claimed
    expect(row.textContent).not.toMatch(/\b0\b/);
    expect(panel("quick-comparison").textContent).toContain("resamples: not recorded");
    expect(panel("quick-comparison").textContent).not.toMatch(/\b0 resamples/);
    expect(view().textContent).toContain("not recorded");
    const used = [...view().querySelectorAll("dt")].find((d) => d.textContent.startsWith("Test split"));
    expect(used?.nextElementSibling?.textContent).toBe("not recorded");
  });

  it("a family declared after M11 (V05: a descriptor of quick modeling) is shown by its own word, not refused", async () => {
    const added = quickDetail(QUICK_RUN_A, {
      families: [
        ...quickDetail(QUICK_RUN_A).families,
        {
          family: "toy_mean",
          allocated_trials: 2,
          completed_trials: 2,
          failed_trials: 0,
          skipped_budget: false,
          dropped: false,
          time_cut: false,
          best_value: fx.measured("best_value", 0.91, "score", { note: "quick modeling: valid value of a search-stage model, optimistic after selection" }),
        },
      ],
      best_family: "toy_mean",
      model_family: "toy_mean",
    });
    open(`/quick/${QUICK_RUN_A}`, { [`GET /api/quick/${QUICK_RUN_A}`]: () => json(200, added) });
    const table = await screen.findByRole("table", { name: "Model families of the search" });
    const row = table.querySelector("tr[data-family='toy_mean']") as HTMLElement;
    expect(row.querySelector("code")?.textContent).toBe("toy_mean");
    expect(table.querySelector("tr[data-family='hgb']")).not.toBeNull();
    const family = [...view().querySelectorAll("dt")].find((d) => d.textContent.startsWith("Model family"));
    expect(family?.nextElementSibling?.textContent).toContain("toy_mean");
  });

  it("a run that is running says not measured where a model family would be, not that none is recorded", async () => {
    open(`/quick/${QUICK_RUN_B}`, { [`GET /api/quick/${QUICK_RUN_B}`]: () => json(200, runningQuickDetail(QUICK_RUN_B)) });
    await screen.findByRole("table", { name: "The ten steps and their state" });
    expect(panel("quick-search").querySelector("[data-not-measured]")?.textContent).toContain("the run has not reached its report");
    expect(panel("quick-search").textContent).not.toContain("No model family is recorded");
    expect(panel("quick-search").querySelector("[data-empty]")).toBeNull();
  });

  it("says there is no chart and why", async () => {
    open(`/quick/${QUICK_RUN_A}`);
    await screen.findByRole("table", { name: "The ten steps and their state" });
    expect(view().querySelector("[data-not-charted='QuickDetail']")?.textContent).toContain("No chart here");
  });
});

// ---- Y31: the texts of the view are messages of the catalog, in English and in Japanese -------------------------
const world = (run: string, detail: ReturnType<typeof quickDetail>) => ({
  ...fx.readRoutes(),
  ...fx.linkWorld(),
  [`GET /api/quick/${run}`]: () => json(200, detail),
});
const base = quickDetail(QUICK_RUN_A);
const full = quickDetail(QUICK_RUN_A, {
  events_more: true,
  families: [
    ...base.families,
    { family: "xgboost", allocated_trials: 0, completed_trials: 0, failed_trials: 0, skipped_budget: true, dropped: false, time_cut: false, best_value: fx.notMeasured("best_value", "not_recorded", "score") },
    { family: "lightgbm", allocated_trials: 3, completed_trials: 0, failed_trials: 3, skipped_budget: false, dropped: true, time_cut: false, best_value: fx.notMeasured("best_value", "not_recorded", "score") },
  ],
});
const states: readonly ScreenState[] = [
  {
    name: "a finished run with a small test part",
    routes: world(QUICK_RUN_A, full),
    ready: ["[data-panel='quick-steps']", "[data-panel='quick-events']", "[data-small-sample]", "[data-more='true']"],
    expected: [
      "views.quick_detail.title",
      "views.quick_detail.trail_quick",
      "views.quick_detail.run_id",
      "views.quick_detail.state",
      "views.quick_detail.task",
      "views.quick_detail.metric",
      "views.quick_detail.profile",
      "views.quick_detail.attempt",
      "views.quick_detail.created",
      "views.quick_detail.updated",
      "views.quick_detail.test_used",
      "views.quick_detail.test_used_once",
      ["views.quick_detail.small_sample", { threshold: "200" }],
      "views.quick_detail.no_reason",
      "views.quick_detail.no_count",
      "views.quick_detail.steps_title",
      "views.quick_detail.steps_caption",
      "views.quick_detail.steps_col_step",
      "views.quick_detail.steps_col_state",
      "views.quick_detail.steps_col_attempts",
      "views.quick_detail.steps_col_reason",
      "views.quick_detail.split_title",
      "views.quick_detail.split_strategy",
      "views.quick_detail.train_count",
      "views.quick_detail.valid_count",
      "views.quick_detail.test_count",
      "views.quick_detail.feature_count",
      "views.quick_detail.search_title",
      "views.quick_detail.search_optimistic",
      "views.quick_detail.trials_requested",
      "views.quick_detail.trials_completed",
      "views.quick_detail.trials_failed",
      "views.quick_detail.best_search_value",
      "views.quick_detail.families_caption",
      "views.quick_detail.families_col_family",
      "views.quick_detail.families_col_allocated",
      "views.quick_detail.families_col_completed",
      "views.quick_detail.families_col_failed",
      "views.quick_detail.families_col_best",
      "views.quick_detail.families_col_flags",
      "views.quick_detail.flag_time_cut",
      "views.quick_detail.flag_skipped",
      "views.quick_detail.flag_dropped",
      "views.quick_detail.flag_none",
      "views.quick_detail.comparison_title",
      "views.quick_detail.test_value",
      "views.quick_detail.dummy_value",
      "views.quick_detail.linear_value",
      "views.quick_detail.valid_value",
      "views.quick_detail.interval",
      "views.quick_detail.resamples",
      "views.quick_detail.verdict_vs_dummy",
      "views.quick_detail.verdict_vs_linear",
      "views.quick_detail.comparisons_caption",
      "views.quick_detail.comparisons_col_baseline",
      "views.quick_detail.comparisons_col_verdict",
      "views.quick_detail.comparisons_col_difference",
      "views.quick_detail.comparisons_col_low",
      "views.quick_detail.comparisons_col_high",
      "views.quick_detail.comparisons_tuning",
      "views.quick_detail.warnings_title",
      "views.quick_detail.warnings_caption",
      "views.quick_detail.warnings_col_code",
      "views.quick_detail.warnings_col_step",
      "views.quick_detail.warnings_col_count",
      "views.quick_detail.importance_title",
      "views.quick_detail.importance_model",
      "views.quick_detail.importance_caption",
      "views.quick_detail.importance_col_column",
      "views.quick_detail.importance_col_value",
      "views.quick_detail.classes_title",
      "views.quick_detail.classes_caption",
      "views.quick_detail.classes_col_class",
      "views.quick_detail.classes_col_support",
      "views.quick_detail.classes_col_predicted",
      "views.quick_detail.classes_col_true_positive",
      "views.quick_detail.model_title",
      "views.quick_detail.model_family",
      "views.quick_detail.model_digest",
      "views.quick_detail.run_path",
      "views.quick_detail.report_path",
      "views.quick_detail.experiment",
      "views.quick_detail.experiment_hint",
      "views.quick_detail.experiment_tracking",
      "views.quick_detail.events_title",
      "views.quick_detail.events_hint",
      "views.quick_detail.events_caption",
      "views.quick_detail.events_col_kind",
      "views.quick_detail.events_col_time",
      "views.quick_detail.events_col_attempt",
      "views.quick_detail.events_col_step",
      "views.quick_detail.events_col_values",
      "views.quick_detail.events_catch_up",
      "views.quick_detail.events_more",
      "views.quick_detail.commands_title",
      "views.quick_detail.commands_hint",
      "views.quick_detail.commands_caption",
      "views.quick_detail.commands_col_what",
      "views.quick_detail.commands_col_command",
    ],
  },
  ...(["not_found", "store_missing", "store_refused", "store_unreadable"] as const).map((state) => ({
    name: `no link to the experiment (${state})`,
    routes: world(QUICK_RUN_A, quickDetail(QUICK_RUN_A, { tracking_state: state, tracking_experiment_id: null })),
    ready: [`[data-tracking-experiment='${state}']`],
    expected: [`views.quick_detail.tracking_${state}` as const],
  })),
  {
    name: "a summary that records little",
    routes: world(QUICK_RUN_A, quickDetail(QUICK_RUN_A, { interval: { method: "paired_bootstrap", bootstrap_count: null, low: fx.measured("interval_low", 0.1, "score"), high: fx.measured("interval_high", 0.9, "score") } })),
    ready: ["[data-panel='quick-comparison']"],
    expected: ["views.quick_detail.resamples_not_recorded"],
  },
  {
    name: "a run that is still running",
    path: `/quick/${QUICK_RUN_B}`,
    routes: world(QUICK_RUN_B, runningQuickDetail(QUICK_RUN_B)),
    ready: ["[data-panel='quick-steps']", "[data-empty='true']"],
    expected: [
      "views.quick_detail.test_not_used",
      "views.quick_detail.comparisons_not_measured",
      "views.quick_detail.warnings_not_measured",
      "views.quick_detail.importance_not_measured",
      "views.quick_detail.classes_not_measured",
      "views.quick_detail.report_absent",
      "views.quick_detail.events_none",
    ],
  },
  {
    name: "a run that was read and has no warning, importance or class counts",
    routes: world(
      QUICK_RUN_A,
      quickDetail(QUICK_RUN_A, { families: [], warnings: [], importances: [], classes: [], comparisons: [], small_sample_caution: false, test_count: fx.measured("test_count", 450) }),
    ),
    ready: ["[data-panel='quick-warnings'] [data-empty='true']", "[data-panel='quick-classes'] [data-empty='true']"],
    expected: [
      "views.quick_detail.families_none",
      "views.quick_detail.warnings_none",
      "views.quick_detail.importance_none",
      "views.quick_detail.classes_none",
      "views.quick_detail.comparisons_none",
    ],
  },
  {
    name: "a run whose manifest cannot be read, with an unreadable events list",
    path: `/quick/${QUICK_RUN_C}`,
    routes: world(QUICK_RUN_C, { ...unreadableQuickDetail(QUICK_RUN_C), events: null }),
    ready: ["[data-unreadable='true']"],
    expected: ["views.quick_detail.unreadable", "views.quick_detail.not_recorded"],
  },
  {
    name: "an id that is not a run",
    path: "/quick/nowhere",
    routes: world(QUICK_RUN_A, full),
    ready: ["[data-kind='invalid']"],
    expected: ["views.quick_detail.title", "views.quick_detail.trail_quick", "views.quick_detail.not_a_run"],
  },
];

fx.describeScreenTexts({
  view: "QuickDetail",
  sources: ["src/views/QuickDetail.tsx"],
  prefix: "views.quick_detail.",
  path: `/quick/${QUICK_RUN_A}`,
  states,
});

describe("QuickDetail texts are in the catalog (Y31)", () => {
  it("the source holds no written text", () => {
    expect(describeFindings(scanFiles(["src/views/QuickDetail.tsx"]))).toBe("");
  });
});
