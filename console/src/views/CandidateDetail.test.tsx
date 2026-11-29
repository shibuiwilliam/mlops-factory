import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import * as fx from "../testFixtures";
import type { ScreenState } from "../testFixtures";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { DIGEST_A, DIGEST_B, candidate, candidateItem, notMeasured, readRoutes } from "../testFixtures";

function open(path: string, over = {}) {
  const { fetch, calls } = scriptedFetch(readRoutes(over));
  renderApp(createApiClient(fetch), path);
  return calls;
}

describe("CandidateDetail", () => {
  it("shows digest, registry version, Model Card, explanation and backend of the candidate", async () => {
    const calls = open(`/models/${DIGEST_A}`);
    await screen.findByText(/verified: the stored bytes match the digest/);
    expect(calls.map((c) => c.url)).toContain(`/api/candidates/${DIGEST_A}`);
    const text = document.body.textContent;
    expect(text).toContain("Registry version");
    expect(document.querySelector("[data-metric='registry_version']")?.textContent).toContain("3");
    expect(document.querySelector("[data-metric='model_card'] code")?.getAttribute("title")).toBe(DIGEST_B);
    expect(document.querySelector("[data-metric='explanation_status']")?.textContent).toContain("faithful");
    expect(document.querySelector("[data-metric='inference_backend']")?.textContent).toContain("legacy");
  });

  it("a digest that is not a sha256 digest is refused before any request", async () => {
    const calls = open("/models/not-a-digest");
    expect((await screen.findByRole("alert")).textContent).toContain("not a sha256 digest");
    expect(calls.filter((c) => c.url.startsWith("/api/candidates/"))).toHaveLength(0);
  });

  it("markup in the address is not echoed and not requested", async () => {
    const calls = open("/models/%3Cimg%20src=x%20onerror=alert(1)%3E");
    expect((await screen.findByRole("alert")).textContent).not.toContain("onerror");
    expect(document.querySelector("img")).toBeNull();
    expect(calls.filter((c) => c.url.startsWith("/api/candidates/"))).toHaveLength(0);
  });

  it("a 404 is shown as not found", async () => {
    open(`/models/${DIGEST_A}`, {
      [`GET /api/candidates/${DIGEST_A}`]: () => json(404, { error: "not_found", reasons: ["no such candidate"] }),
    });
    await waitFor(() => {
      expect(document.querySelector("[role='alert'][data-kind='not_found']")).not.toBeNull();
    });
    expect(screen.getByRole("alert").textContent).toContain("no such candidate");
  });

  it("shows a refused candidate and its unmeasured values with their reasons", async () => {
    open(`/models/${DIGEST_A}`, {
      [`GET /api/candidates/${DIGEST_A}`]: () =>
        json(
          200,
          candidate(candidateItem({ integrity: "unreadable", explanation: notMeasured("explanation_status", "unavailable", "status") })),
        ),
    });
    await screen.findByText(/refused: the document cannot be read/);
    const explanation = document.querySelector("[data-metric='explanation_status']");
    expect(explanation?.getAttribute("data-state")).toBe("not_measured");
    expect(explanation?.textContent).toContain("unavailable");
  });

  it("a 503 is named", async () => {
    open(`/models/${DIGEST_A}`, {
      [`GET /api/candidates/${DIGEST_A}`]: () => json(503, { error: "dashboard_unavailable", reasons: [] }),
    });
    await waitFor(() => {
      expect(document.querySelector("[role='alert'][data-kind='unavailable']")).not.toBeNull();
    });
  });
});

// ---- Y33: the recorded dev metrics -------------------------------------------------------------------------------
const devRoute = (over: Parameters<typeof fx.devMetrics>[0] = {}) => ({
  [`GET /api/devmetrics/${fx.DIGEST_A}`]: () => json(200, fx.devMetrics(over)),
});
const devPanel = () => document.querySelector("[data-panel='candidate-dev']") as HTMLElement;
async function devTable() {
  await waitFor(() => {
    expect(document.querySelector("table[data-dev-metrics]")).not.toBeNull();
  });
  return document.querySelector("table[data-dev-metrics]") as HTMLElement;
}

describe("CandidateDetail dev metrics (Y33)", () => {
  it("lists the recorded dev metrics, each optimistic, with the tracking run they come from", async () => {
    const calls = open(`/models/${DIGEST_A}`, devRoute());
    const table = await devTable();
    expect(calls.map((c) => c.url)).toContain(`/api/devmetrics/${DIGEST_A}`);
    const rows = [...table.querySelectorAll("tr[data-dev-metric]")];
    expect(rows.map((r) => r.getAttribute("data-dev-metric"))).toEqual(["dev.average_precision", "dev.recall_at_alert_rate"]);
    for (const r of rows) expect(r.querySelector("[data-optimistic]")?.textContent).toContain("optimistic");
    expect(rows[0]?.querySelector("[data-raw]")?.getAttribute("data-raw")).toBe("0.14419066879");
    const nan = rows[1]?.querySelector(".measure") as HTMLElement;
    expect(nan.getAttribute("data-state")).toBe("not_measured");
    expect(nan.querySelector(".measure-value")).toBeNull();
    expect(rows[1]?.textContent).toContain("recorded as not a number");
    expect(devPanel().querySelector("a[data-resource-kind='tracking_run']")?.getAttribute("href")).toBe(`/tracking/runs/${fx.TRACKING_RUN_A}`);
    expect(devPanel().querySelector("[data-dev-source]")?.textContent).toContain("does not cover that store");
    expect(devPanel().textContent).toContain("not acceptance values");
    expect(devPanel().querySelector("figure.chart, svg, [data-bar]")).toBeNull();
  });

  it("says the metrics are not recorded when the record holds none, with no table and no 0", async () => {
    open(`/models/${DIGEST_A}`, devRoute({ dev_state: "none_recorded", items: [] }));
    await waitFor(() => {
      expect(document.querySelector("[data-dev-state='none_recorded']")).not.toBeNull();
    });
    expect(devPanel().textContent).toContain("Not recorded");
    expect(devPanel().querySelector("table")).toBeNull();
    expect(devPanel().querySelector("[data-dev-metric] .measure-value")).toBeNull();
  });

  it("says why when the store or the run cannot be read, and shows no table", async () => {
    for (const dev_state of ["store_missing", "store_refused", "store_unreadable", "run_not_found", "no_run_recorded", "run_id_unusable"] as const) {
      open(`/models/${DIGEST_A}`, devRoute(fx.devMetricsIn(dev_state)));
      await waitFor(() => {
        expect([...document.querySelectorAll(`[data-dev-state='${dev_state}']`)].length).toBeGreaterThan(0);
      });
      const panel = [...document.querySelectorAll("[data-panel='candidate-dev']")].at(-1) as HTMLElement;
      expect(panel.querySelector("table")).toBeNull();
      expect(panel.querySelector("[data-metric='hidden_metrics']")?.getAttribute("data-state")).toBe("not_measured");
    }
  });

  it("links the run only when it was read; a run that could not be read is named in text, with no link", async () => {
    for (const dev_state of ["recorded", "none_recorded", "store_missing", "store_refused", "store_unreadable", "run_not_found"] as const) {
      open(`/models/${DIGEST_A}`, devRoute(fx.devMetricsIn(dev_state)));
      await waitFor(() => {
        expect(document.querySelector(`[data-dev-state='${dev_state}']`)).not.toBeNull();
      });
      const panel = [...document.querySelectorAll("[data-panel='candidate-dev']")].at(-1) as HTMLElement;
      const run = panel.querySelector("[data-dev-run]") as HTMLElement;
      const link = run.querySelector("a");
      if (dev_state === "recorded" || dev_state === "none_recorded") {
        expect(link?.getAttribute("href"), dev_state).toBe(`/tracking/runs/${fx.TRACKING_RUN_A}`);
      } else {
        expect(link, dev_state).toBeNull();
        expect(run.querySelector("code[data-i18n-skip]")?.textContent, dev_state).toBe(fx.TRACKING_RUN_A);
        expect(panel.querySelector(`a[href*='${fx.TRACKING_RUN_A}']`), dev_state).toBeNull();
      }
    }
  });

  it("an unverified candidate names no run: nothing is requested", async () => {
    const calls = open(`/models/${DIGEST_A}`, {
      [`GET /api/candidates/${DIGEST_A}`]: () => json(200, candidate(candidateItem({ integrity: "digest_mismatch" }))),
    });
    await waitFor(() => {
      expect(document.querySelector("[data-dev-state='candidate_not_verified']")).not.toBeNull();
    });
    expect(calls.some((c) => c.url.startsWith("/api/devmetrics/"))).toBe(false);
  });

  it("a failed read of the dev metrics is named and keeps the rest of the candidate", async () => {
    open(`/models/${DIGEST_A}`, { [`GET /api/devmetrics/${DIGEST_A}`]: () => json(503, { error: "candidate_unavailable", reasons: [] }) });
    await waitFor(() => {
      expect(document.querySelector("[data-panel='candidate-dev'] [role='alert']")).not.toBeNull();
    });
    expect(devPanel().querySelector("table")).toBeNull();
    expect(document.querySelector("[data-metric='registry_version']")?.textContent).toContain("3");
  });
});

// ---- Y26: the texts of the view are messages of the catalog, in English and in Japanese -------------------------
const path = `/models/${fx.DIGEST_A}`;
const answer = (over: Parameters<typeof fx.candidate>[1]) => ({
  [`GET /api/candidates/${fx.DIGEST_A}`]: () => json(200, fx.candidate(fx.candidateItem(), over)),
});
const states: readonly ScreenState[] = [
  {
    name: "the candidate with its release records and permits",
    routes: fx.readRoutes(
      answer({ releases: [fx.releaseRow()], releases_more: true, permits: [fx.permitRow()], permits_more: true }),
    ),
    ready: ["[data-not-charted='CandidateDetail']", "[data-more='true']"],
    expected: [
      "views.candidate_detail.title",
      "views.candidate_detail.trail_models",
      "views.candidate_detail.trials_link",
      "views.candidate_detail.releases_title",
      "views.candidate_detail.releases_caption",
      "views.candidate_detail.releases_more",
      "views.candidate_detail.permits_title",
      "views.candidate_detail.permits_caption",
      "views.candidate_detail.permits_more",
      "views.candidate_detail.dev.title",
      "views.candidate_detail.dev.optimistic_note",
      "views.candidate_detail.dev.source",
      "views.candidate_detail.dev.recorded",
      "views.candidate_detail.dev.run",
      "views.candidate_detail.dev.caption",
      "views.candidate_detail.dev.col_name",
      "views.candidate_detail.dev.col_value",
      "views.candidate_detail.dev.optimistic",
      "views.candidate_detail.dev.nan",
      "views.candidate_detail.dev.hidden",
    ],
  },
  ...(
    [
      "none_recorded",
      "candidate_not_verified",
      "no_run_recorded",
      "run_id_unusable",
      "store_missing",
      "store_refused",
      "store_unreadable",
      "run_not_found",
    ] as const
  ).map(
    (dev_state): ScreenState => ({
      name: `dev metrics: ${dev_state}`,
      routes: fx.readRoutes(devRoute(fx.devMetricsIn(dev_state))),
      ready: [`[data-dev-state='${dev_state}']`],
      expected: [`views.candidate_detail.dev.${dev_state}`],
    }),
  ),
  {
    name: "dev metrics: a deleted run, infinities, an unreadable value and a cut list",
    routes: fx.readRoutes(
      devRoute({
        run_deleted: true,
        items_more: true,
        items: [
          { metric_name: "dev.average_precision", optimistic: true, recorded: "positive_infinity", reading: notMeasured("metric_value", "unknown") },
          { metric_name: "dev.rows", optimistic: true, recorded: "negative_infinity", reading: notMeasured("metric_value", "unknown") },
          { metric_name: "dev.threshold", optimistic: true, recorded: "unreadable", reading: fx.refused("metric_value", "unreadable") },
        ],
      }),
    ),
    ready: ["[data-dev-run-deleted]"],
    expected: [
      "views.candidate_detail.dev.run_deleted",
      "views.candidate_detail.dev.positive_infinity",
      "views.candidate_detail.dev.negative_infinity",
      "views.candidate_detail.dev.unreadable_value",
      "views.candidate_detail.dev.more",
    ],
  },
  {
    name: "no release record and no permit",
    routes: fx.readRoutes(answer({})),
    ready: ["[data-empty='true']"],
    expected: ["views.candidate_detail.releases_none", "views.candidate_detail.permits_none"],
  },
  {
    name: "the release records and permits could not be read",
    routes: fx.readRoutes(answer({ releases: null, permits: null })),
    ready: ["[data-unreadable='true']"],
    expected: ["views.candidate_detail.releases_unreadable", "views.candidate_detail.permits_unreadable"],
  },
  {
    name: "an identifier that is not a digest",
    path: "/models/not-a-digest",
    routes: fx.readRoutes(),
    ready: ["[data-kind='invalid']"],
    expected: [
      "views.candidate_detail.title",
      "views.candidate_detail.trail_models",
      "views.candidate_detail.not_a_digest",
      "views.candidate_detail.invalid",
    ],
  },
];

fx.describeScreenTexts({
  view: "CandidateDetail",
  sources: ["src/views/CandidateDetail.tsx"],
  prefix: "views.candidate_detail.",
  path,
  states,
  notRendered: { "views.candidate_detail.dev.loading": "shown only while the read is pending, which no settled state keeps on the page" },
});
