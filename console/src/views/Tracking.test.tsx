import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import * as fx from "../testFixtures";
import type { Routes, ScreenState } from "../testFixtures";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { describeFindings, scanFiles } from "../i18n/scan";
import {
  QUICK_RUN_A,
  TRACKING_RUN_A,
  readRoutes,
  trackingExperiments,
  trackingModel,
  trackingModels,
  trackingRuns,
  trackingVersion,
  unreadableExperiment,
  trackingExperiment,
  quickExperiment,
  trackingExperimentDetail,
} from "../testFixtures";

function open(over: Routes = {}, path = "/tracking") {
  const { fetch, calls } = scriptedFetch(readRoutes(over));
  renderApp(createApiClient(fetch), path);
  return calls;
}
const experiments = () => screen.findByRole("table", { name: "MLflow experiments, newest first" });
const view = () => screen.getByLabelText("View");
const panel = (name: string) => view().querySelector(`[data-panel='${name}']`) as HTMLElement;

describe("Tracking", () => {
  it("lists the experiments with their ids as links, the quick run of a quick experiment and the run counts", async () => {
    const calls = open();
    const table = await experiments();
    expect(calls.map((c) => c.url)).toContain("/api/tracking?limit=50&offset=0");
    expect(calls.map((c) => c.url)).toContain("/api/tracking/models?limit=50&offset=0");
    const quick = table.querySelector("tr[data-experiment-id='2']") as HTMLElement;
    expect(quick.querySelector("a[data-resource-kind='tracking_experiment']")?.getAttribute("href")).toBe("/tracking/2");
    const link = quick.querySelector("a[data-resource-kind='quick']") as HTMLElement;
    expect(link.getAttribute("href")).toBe(`/quick/${QUICK_RUN_A}`);
    expect(link.textContent).toBe("(open the quick run)");
    expect(quick.textContent).toContain(`quick/${QUICK_RUN_A}`);
    const anomaly = table.querySelector("tr[data-experiment-id='1']") as HTMLElement;
    expect(anomaly.querySelector("a[data-resource-kind='case']")?.getAttribute("href")).toContain("/cases/anomaly_demo");
    expect(anomaly.querySelector("[data-metric='run_count'] .measure-value")?.textContent).toBe("2");
    expect(anomaly.querySelector("[data-metric='deleted_run_count'] .measure-value")?.textContent).toBe("1");
  });

  it("an experiment row that cannot be read is refused, has no link and hides no other", async () => {
    open({ "GET /api/tracking": () => json(200, trackingExperiments([trackingExperiment(), unreadableExperiment()])) });
    const table = await experiments();
    const bad = table.querySelector("tr[data-integrity='unreadable']") as HTMLElement;
    expect(bad.querySelector("a")).toBeNull();
    expect(bad.querySelector("[data-resource-link='no'] [data-resource-reason]")).not.toBeNull();
    expect(bad.querySelector("[data-metric='run_count']")?.getAttribute("data-state")).toBe("refused");
    expect(bad.textContent).not.toMatch(/\b0\b/);
    expect(table.querySelector("tr[data-experiment-id='1'][data-integrity='ok']")).not.toBeNull();
  });

  it("shows the registry with versions, aliases, tags and the run each version came from", async () => {
    open();
    await experiments();
    const registry = panel("tracking-registry");
    const model = registry.querySelector("[data-model='anomaly-iforest']") as HTMLElement;
    const v2 = model.querySelector("tr[data-version='2']") as HTMLElement;
    expect(v2.querySelector("[data-alias='live']")).not.toBeNull();
    expect(v2.querySelector("a[data-resource-kind='tracking_run']")?.getAttribute("href")).toBe(`/tracking/runs/${TRACKING_RUN_A}`);
    expect(v2.querySelector("[data-version-tag='model_dir']")?.textContent).toContain("iforest");
    expect(v2.querySelector("[data-hidden-tags]")?.textContent).toContain("1");
    const v1 = model.querySelector("tr[data-version='1']") as HTMLElement;
    expect(v1.textContent).toContain("no alias");
    expect(registry.querySelector("[data-registry-read-only]")?.textContent).toContain("says nothing about deployment");
  });

  it("says that a version has more aliases than are listed, only for that version", async () => {
    const model = trackingModel({ versions: [trackingVersion({ version: 2, aliases_more: true }), trackingVersion({ version: 1 })] });
    open({ "GET /api/tracking/models": () => json(200, trackingModels([model])) });
    await waitFor(() => {
      expect(view().querySelector("tr[data-version='2']")).not.toBeNull();
    });
    expect(view().querySelector("tr[data-version='2'] [data-aliases-more]")?.textContent).toBe("More aliases are recorded and not listed.");
    expect(view().querySelector("tr[data-version='1'] [data-aliases-more]")).toBeNull();
  });

  it("is read-only: no control but the pager and the chips, and no form", async () => {
    open();
    await experiments();
    for (const button of within(view()).queryAllByRole("button")) {
      expect(button.className, button.textContent).not.toContain("danger");
      expect(button.textContent).not.toMatch(/delete|register|promote|restore|start|run now/i);
    }
    expect(view().querySelector("form, input")).toBeNull();
    expect(view().querySelector("[data-read-only]")?.textContent).toContain("Read-only");
    expect(view().querySelector("[data-optimistic-note]")?.textContent).toContain("optimistic");
    expect(view().textContent).not.toMatch(/合格|配備可|因果|\bpass(ed)?\b|deployable|causal/i);
  });

  it("a missing store says nothing was recorded: no empty list and no count of 0", async () => {
    const missing = { store: "missing" as const, problem: null };
    open({
      "GET /api/tracking": () => json(200, trackingExperiments(null, missing)),
      "GET /api/tracking/models": () => json(200, trackingModels(null, missing)),
    });
    await waitFor(() => {
      expect(view().querySelectorAll("[data-store='missing']")).toHaveLength(2);
    });
    expect(view().querySelector("table.rows")).toBeNull();
    expect(view().querySelector("[data-empty]")).toBeNull();
    for (const pager of view().querySelectorAll(".pager-range")) expect(pager.querySelector(".measure")?.getAttribute("data-state")).toBe("not_measured");
  });

  it("a refused or locked store names its reason and shows an unreadable panel", async () => {
    open({ "GET /api/tracking": () => json(200, trackingExperiments(null, { store: "unreadable", problem: "locked" })), "GET /api/tracking/models": () => json(200, trackingModels(null)) });
    await screen.findByText("Unreadable: the experiments");
    expect(view().querySelector("[data-problem='locked']")?.textContent).toContain("The MLflow store could not be read: a writer holds a lock on it");
    await screen.findByText("Unreadable: the registered models");
    expect(view().querySelector("[data-problem='symlink_in_path']")?.textContent).toContain("The MLflow store was refused and not read: a symbolic link is on its path.");
    expect(view().querySelector("table.rows")).toBeNull();
  });

  it("an empty store says so", async () => {
    open({ "GET /api/tracking": () => json(200, trackingExperiments([])), "GET /api/tracking/models": () => json(200, trackingModels([])) });
    await screen.findByText("No experiment is recorded in the MLflow store.");
    await screen.findByText("No model is registered in the MLflow store.");
  });

  it("pages the experiments and the registry apart and never sends a limit above 100", async () => {
    const calls = open(
      { "GET /api/tracking/models": () => json(200, { ...trackingModels(), total: fx.measured("total", 40), limit: 10, offset: 10 }) },
      "/tracking?models_limit=10&models_offset=10",
    );
    await experiments();
    expect(calls.map((c) => c.url)).toContain("/api/tracking/models?limit=10&offset=10");
    expect(calls.map((c) => c.url)).toContain("/api/tracking?limit=50&offset=0");
    await waitFor(() => {
      expect(within(panel("tracking-registry")).getByRole("button", { name: /next/i })).toHaveProperty("disabled", false);
    });
    fireEvent.click(within(panel("tracking-registry")).getByRole("button", { name: /next/i }));
    await waitFor(() => {
      expect(calls.map((c) => c.url)).toContain("/api/tracking/models?limit=10&offset=20");
    });
    const big = open({}, "/tracking?limit=500&models_limit=101");
    await experiments();
    expect(big.every((c) => !/limit=(?:500|101)/.test(c.url))).toBe(true);
  });

  it("is global: a selected Project is echoed and the screen says it does not filter", async () => {
    const calls = open(
      {
        "GET /api/tracking": () => json(200, fx.withScope(trackingExperiments(), { applied: "global", project: "anomaly_demo" })),
        "GET /api/tracking/models": () => json(200, fx.withScope(trackingModels(), { applied: "global", project: "anomaly_demo" })),
      },
      "/tracking?project=anomaly_demo",
    );
    await experiments();
    expect(calls.map((c) => c.url)).toContain("/api/tracking?limit=50&offset=0&project=anomaly_demo");
    expect(document.querySelector("[data-scope='global']")).not.toBeNull();
  });

  it("names a 503", async () => {
    open({ "GET /api/tracking": () => json(503, { error: "tracking_unavailable", reasons: ["the tracking store could not be read"] }) });
    await waitFor(() => {
      expect(panel("tracking-experiments").querySelector("[role='alert']")).not.toBeNull();
    });
    expect(panel("tracking-experiments").querySelector("table.rows")).toBeNull();
  });

  it("says there is no chart and why", async () => {
    open();
    await experiments();
    expect(view().querySelector("[data-not-charted='Tracking']")?.textContent).toContain("No chart here");
  });
});

// ---- Y32: the texts of the view are messages of the catalog, in English and in Japanese -------------------------
const models = trackingModels([
  trackingModel({ versions: [trackingVersion(), trackingVersion({ version: 1, aliases: [], hidden_tag_count: 0 }), trackingVersion({ version: 3, aliases: null, tags: null, stage: null }), trackingVersion({ version: 4, aliases_more: true })], versions_more: true }),
  trackingModel({ model_name: "fraud-xgboost", case: "fraud_demo", versions: null, version_count: fx.refused("version_count", "unreadable"), integrity: "unreadable" }),
  trackingModel({ model_name: "nlp-tfidf-logreg", case: "nlp_demo", versions: [], version_count: fx.measured("version_count", 0) }),
]);
const failing = (experimentsProblem: "symlink_in_path" | "not_a_database" | "locked" | "corrupt_db", modelsProblem: "not_a_file" | "unexpected_schema" | "needs_recovery" | "unreadable", store: "refused" | "unreadable"): ScreenState => ({
  name: `a store that is ${store}: ${experimentsProblem}, ${modelsProblem}`,
  routes: {
    ...readRoutes(),
    "GET /api/tracking": () => json(200, trackingExperiments(null, { store, problem: experimentsProblem })),
    "GET /api/tracking/models": () => json(200, trackingModels(null, { store, problem: modelsProblem })),
  },
  ready: [`[data-problem='${experimentsProblem}']`, `[data-problem='${modelsProblem}']`],
  expected: [
    `views.tracking.problem.${experimentsProblem}`,
    `views.tracking.problem.${modelsProblem}`,
    "views.tracking.experiments.unreadable_what",
    "views.tracking.models.unreadable_what",
  ],
});
const states: readonly ScreenState[] = [
  {
    name: "experiments of every kind and a registry with unreadable and empty models",
    routes: {
      ...readRoutes(),
      "GET /api/tracking": () => json(200, trackingExperiments([quickExperiment(), trackingExperiment(), unreadableExperiment()])),
      "GET /api/tracking/models": () => json(200, models),
    },
    ready: ["table[data-tracking-experiments]", "table[data-tracking-versions]"],
    expected: [
      "views.tracking.title",
      "views.tracking.hint",
      "views.tracking.notice.read_only",
      "views.tracking.notice.optimistic",
      "views.tracking.quick_link",
      "views.tracking.refused",
      "views.tracking.value_unreadable",
      "views.tracking.experiments.title",
      "views.tracking.experiments.pager_title",
      "views.tracking.experiments.caption",
      "views.tracking.experiments.col_id",
      "views.tracking.experiments.col_name",
      "views.tracking.experiments.col_kind",
      "views.tracking.experiments.col_lifecycle",
      "views.tracking.experiments.col_runs",
      "views.tracking.experiments.col_deleted",
      "views.tracking.experiments.col_created",
      "views.tracking.experiments.col_updated",
      "views.tracking.models.title",
      "views.tracking.models.hint",
      "views.tracking.models.pager_title",
      "views.tracking.models.versions",
      "views.tracking.models.created",
      "views.tracking.models.updated",
      "views.tracking.models.versions_unreadable",
      "views.tracking.models.no_version",
      "views.tracking.models.versions_more",
      "views.tracking.versions.caption",
      "views.tracking.versions.col_model",
      "views.tracking.versions.col_version",
      "views.tracking.versions.col_stage",
      "views.tracking.versions.col_state",
      "views.tracking.versions.col_aliases",
      "views.tracking.versions.col_run",
      "views.tracking.versions.col_tags",
      "views.tracking.versions.col_created",
      "views.tracking.versions.no_alias",
      "views.tracking.versions.more_aliases",
      "views.tracking.versions.hidden_tags",
    ],
  },
  {
    name: "no store at all",
    routes: {
      ...readRoutes(),
      "GET /api/tracking": () => json(200, trackingExperiments(null, { store: "missing", problem: null })),
      "GET /api/tracking/models": () => json(200, trackingModels(null, { store: "missing", problem: null })),
    },
    ready: ["[data-store='missing']"],
    expected: ["views.tracking.store.missing"],
  },
  failing("symlink_in_path", "not_a_file", "refused"),
  failing("not_a_database", "unexpected_schema", "refused"),
  failing("locked", "needs_recovery", "unreadable"),
  failing("corrupt_db", "unreadable", "unreadable"),
  {
    name: "an empty store",
    routes: { ...readRoutes(), "GET /api/tracking": () => json(200, trackingExperiments([])), "GET /api/tracking/models": () => json(200, trackingModels([])) },
    ready: ["[data-panel='tracking-experiments'] [data-empty]", "[data-panel='tracking-registry'] [data-empty]"],
    expected: ["views.tracking.experiments.empty", "views.tracking.models.empty"],
  },
  {
    name: "the table of runs, on an experiment's screen",
    path: "/tracking/1",
    routes: { ...readRoutes(), "GET /api/tracking/experiments/1": () => json(200, trackingExperimentDetail()), "GET /api/tracking/runs": () => json(200, trackingRuns()) },
    ready: ["table[data-tracking-runs]"],
    expected: [
      "views.tracking.runs.caption",
      "views.tracking.runs.col_run",
      "views.tracking.runs.col_name",
      "views.tracking.runs.col_state",
      "views.tracking.runs.col_lifecycle",
      "views.tracking.runs.col_started",
      "views.tracking.runs.col_ended",
    ],
  },
];

fx.describeScreenTexts({
  view: "Tracking",
  sources: ["src/views/Tracking.tsx"],
  prefix: "views.tracking.",
  path: "/tracking",
  states,
  notRendered: {
    "views.tracking.experiments.loading": "shown only while the read is pending, which no settled state keeps on the page",
    "views.tracking.models.loading": "shown only while the read is pending, which no settled state keeps on the page",
    "views.tracking.store.refused": "filled with one of the problem messages listed above; the English sentence is checked by name in this file",
    "views.tracking.store.unreadable": "filled with one of the problem messages listed above; the English sentence is checked by name in this file",
  },
});

describe("Tracking texts are in the catalog (Y32)", () => {
  it("the source holds no written text", () => {
    expect(describeFindings(scanFiles(["src/views/Tracking.tsx"]))).toBe("");
  });
});
