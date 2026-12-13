/**
 * Y17, the findings of the independent review, each pinned by a test that FAILS on the code the review read:
 *  1. a Project and Model selection that hides the current row of a route does not make the Release screen say "no route is
 *     published" (a retained release is a route; and when both rows are out, the sentence is about the selected model);
 *  2. the queue chart does not invent "jobs not in these bars" (no second aggregation, no guessed cause);
 *  3. the candidate page does not draw an empty "dev metrics" frame: it says in words that a candidate record carries none,
 *     and links to where the trials are;
 *  4. a screen or a part with no series SAYS so, in the words of `NOT_CHARTED` / `NO_CHART_FOR` (one source, so they cannot
 *     drift): every entry of both is visible on its screen;
 *  5. a digest in a chart title has the short form of the table, with the full value kept;
 *  6. the empty stage chart of a case is placed like the full one.
 */
import { cleanup, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { Row, Scope } from "../../api/client";
import { ME, createApiClient, json, renderApp, renderUi, scriptedFetch, settle } from "../../testing";
import {
  DIGEST_A,
  QUICK_RUN_A, REPORT_A, TRACKING_RUN_A,
  JOB_A,
  PERMIT_A,
  REL_A,
  REL_B,
  caseDetail,
  candidate,
  candidateItem,
  measured,
  notMeasured,
  releases,
  row,
  withScope,
  type Routes,
} from "../../testFixtures";
import { NO_CHART_FOR, NOT_CHARTED } from "../placement";
import { t } from "../testT";
import { RouteDiagrams } from "./Routes";
import { JobStateBars } from "./JobStates";
import { DriftEvidence } from "./Drift";
import { InferenceLatency } from "./Inference";
import { CandidateLineage } from "./Lineage";
import { queueRows, richWorld } from "./placedFixtures";

const text = (el: Element | null | undefined) => (el?.textContent ?? "").replace(/\s+/g, " ").trim();
const q = (sel: string) => document.querySelector(sel);
const all = (sel: string) => [...document.querySelectorAll(sel)];

async function openScreen(url: string, routes: Routes) {
  const { fetch } = scriptedFetch({ ...routes, "GET /api/me": () => json(200, ME) });
  const rendered = renderApp(createApiClient(fetch), url);
  await screen.findByRole("main", { name: "View" });
  await waitFor(
    () => {
      expect(document.body.textContent).not.toMatch(/Loading|Reading the|reading…/);
    },
    { timeout: 30_000 },
  );
  await settle(40);
  return rendered;
}

const scopeOf = (applied: Scope["applied"], project: Exclude<Scope["project"], undefined>, model: Exclude<Scope["model"], undefined>): Scope => ({ applied, project, model, unfiltered_sections: [] });

const ROUTE_DIMS = { case: "anomaly_demo", release_id: REL_B, candidate: DIGEST_A, upstream: "http://127.0.0.1:8102" } as const;
const retainedOnly = (): Row =>
  row("row-retained", {
    section: "routes",
    family: "release",
    dimensions: { ...ROUTE_DIMS, role: "retained" },
    values: [notMeasured("route_generation", "not_applicable", "generation")],
  });

// ----------------------------------------------------------------------------- 1. routes under a model selection

describe("finding 1: a model selection that hides the current route row", () => {
  const modelScope = scopeOf("filtered", "anomaly_demo", "iforest");

  it("does not say 'no route is published' for a case that still has a retained release: it draws the retained slot and says the current one is not in this response", () => {
    renderUi(<RouteDiagrams rows={[retainedOnly()]} scope={modelScope} />);
    expect(q('[data-route-problem="absent"]')).toBeNull();
    expect(document.body.textContent).not.toContain("No route is published");
    const wrapper = q('[data-route-case="anomaly_demo"]') as HTMLElement;
    expect(wrapper).not.toBeNull();
    // the retained release is on Green (8102), as the row's own upstream says
    expect(wrapper.querySelector('[data-slot="green"]')).not.toBeNull();
    expect(text(q("[data-route-current-missing]"))).toContain("not in this response");
    expect(text(q("[data-route-current-missing]"))).toContain("selected model");
  });

  it("says 'no route for the selected model in this response' (not 'no case has a published route') when both rows are filtered out", () => {
    renderUi(<RouteDiagrams rows={[]} scope={modelScope} />);
    const empty = text(q("[data-chart-empty]"));
    expect(empty).toContain("No route for the selected model is in this response");
    expect(empty).not.toContain("No case has a published route");
    expect(empty).not.toContain("is published");
  });

  it("keeps the whole-answer wording when nothing narrowed the answer (no scope, a project only, or none applied)", () => {
    for (const scope of [undefined, scopeOf("none", null, null), scopeOf("filtered", "anomaly_demo", null)]) {
      cleanup();
      renderUi(<RouteDiagrams rows={[row("r", { section: "routes", dimensions: { case: "forecast_demo", role: "current" }, values: [] })]} {...(scope === undefined ? {} : { scope })} />);
      expect(text(q("[data-chart-empty]"))).toContain("No case has a published route");
    }
  });

  it("is told by the Release screen from the answer's own scope (the page passes it on)", async () => {
    const routes = richWorld({
      "GET /api/releases": () => json(200, withScope(releases({ items: [], routes: [retainedOnly()] }), { applied: "filtered", project: "anomaly_demo", model: "iforest" })),
    });
    await openScreen("/release?project=anomaly_demo&model=iforest", routes);
    expect(q('[data-route-problem="absent"]')).toBeNull();
    expect(q('[data-placed="route-diagrams"] [data-route-current-missing]')).not.toBeNull();
  });
});

// ----------------------------------------------------------------------------- 2. no derived 'jobs not in bars'

describe("finding 2: the queue chart shows the API's own counts and no derived subtraction", () => {
  it("has no 'not in these bars' number and no guessed cause, and the total is the API's own", () => {
    renderUi(<JobStateBars rows={queueRows()} />);
    expect(q("[data-not-in-bars]")).toBeNull();
    expect(q("[data-chart-not-in-bars]")).toBeNull();
    const body = text(q('[data-placed="job-states"]'));
    expect(body).not.toContain("Not in these state bars");
    expect(body).not.toContain("cancelled");
    const first = q('[data-placed-row="row-a00000000001"]') as HTMLElement;
    expect(text(first.querySelector('[data-chart-value="jobs"]'))).toBe("10");
    // one sentence says the bars are the queue's own counts and need not add up to the total
    expect(text(first.querySelector("[data-chart-states-note]"))).toContain("need not add up");
  });
});

// ----------------------------------------------------------------------------- 3 and 4. no series, said on screen

describe("finding 3: the candidate page does not draw an empty dev-metric frame", () => {
  it("says a candidate record carries no dev metric and links to where the trials are", async () => {
    await openScreen(`/models/${DIGEST_A}`, richWorld());
    expect(q('[data-placed="candidate-dev-metrics"]')).toBeNull();
    expect(all("figure.chart").some((f) => text(f).includes("Dev metrics against the baseline"))).toBe(false);
    const note = q('[data-not-charted="CandidateDetail"]') as HTMLElement;
    expect(text(note)).toContain("no dev metric");
    const link = note.querySelector("a");
    expect(link?.getAttribute("href")).toBe("/search?project=anomaly_demo");
    expect(note.textContent).toContain("optimistic");
  });
});

/** The screen each entry of the two records is on, and what to serve so that it renders. */
const WHERE: Readonly<Record<string, string>> = {
  Candidates: "/models",
  Operations: "/operations",
  PermitDetail: `/permits/${PERMIT_A}`,
  JobDetail: `/jobs/${JOB_A}`,
  Cases: "/cases",
  Overview: "/",
  Development: "/development",
  CandidateDetail: `/models/${DIGEST_A}`,
  Quick: "/quick",
  QuickDetail: `/quick/${QUICK_RUN_A}`,
  Tracking: "/tracking",
  TrackingExperiment: "/tracking/1",
  TrackingRun: `/tracking/runs/${TRACKING_RUN_A}`,
  Evaluations: "/evaluations",
  EvaluationDetail: `/evaluations/${REPORT_A}`,
  LoopDetail: "/development/exploop-req-forecast-1",
  DataReports: "/data",
  Activity: "/activity",
  Inference: "/inference",
};

describe("finding 4: a screen or a part with no series says so, in the words of the one record", () => {
  it("has a screen for every entry of NOT_CHARTED and NO_CHART_FOR (a new entry without a screen fails here)", () => {
    expect(Object.keys({ ...NOT_CHARTED, ...NO_CHART_FOR }).sort()).toEqual(Object.keys(WHERE).sort());
  });

  for (const [key, why] of Object.entries({ ...NOT_CHARTED, ...NO_CHART_FOR })) {
    it(`${key}: the words of the record are on the screen`, async () => {
      await openScreen(WHERE[key] ?? "/", richWorld());
      const notes = all(`[data-not-charted="${key}"]`);
      expect(notes).toHaveLength(1);
      expect(text(notes[0])).toContain(t(why));
    });
  }

  it("names what Development charts (the trials and the fixes of loops), not task status", async () => {
    await openScreen("/development", richWorld());
    const note = text(q('[data-not-charted="Development"]'));
    expect(note).toContain("trial");
    expect(note).toContain("fix");
    expect(note).toContain("task status");
  });
});

// ----------------------------------------------------------------------------- 5. a digest in a title

describe("finding 5: a digest in a chart title has the short form of the table", () => {
  const FULL = `sha256:${"ab12cd34".repeat(8)}`;
  const SHORT = `sha256:${"ab12cd34".repeat(8).slice(0, 12)}…`;

  it("drift: the title names the digest as the table does and keeps the full value", () => {
    const rows = [
      row("row-d9", {
        section: "drift",
        family: "quality",
        dimensions: { case: "anomaly_demo", target: FULL },
        values: [measured("verdict", "drift", "verdict", { n: 240 }), measured("input_signal", "no_drift", "verdict", { n: 240 })],
      }),
    ];
    renderUi(<DriftEvidence rows={rows} total={1} />);
    const heading = text(q("figure.chart h4, figure.chart h3"));
    expect(heading).toContain(SHORT);
    expect(heading).not.toContain(FULL);
    expect(q('[data-placed-row="row-d9"]')?.getAttribute("data-raw-label")).toContain(FULL);
    expect(q('[data-placed-row="row-d9"]')?.getAttribute("title")).toContain(FULL);
  });

  it("inference: the same", () => {
    const rows = [
      row("row-e9", {
        section: "latency",
        family: "operational",
        dimensions: { case: "anomaly_demo", candidate: FULL },
        values: [measured("inference_latency_p50", 4.2, "ms", { n: 10 }), measured("inference_latency_p95", 12.5, "ms", { n: 10 })],
      }),
    ];
    renderUi(<InferenceLatency rows={rows} total={1} />);
    const heading = text(q("figure.chart h4, figure.chart h3"));
    expect(heading).toContain(SHORT);
    expect(heading).not.toContain(FULL);
  });

  it("a name that is not a digest is not changed", () => {
    const rows = [row("row-e8", { section: "latency", family: "operational", dimensions: { case: "anomaly_demo" }, values: [measured("inference_latency_p50", 4.2, "ms", { n: 10 }), measured("inference_latency_p95", 12.5, "ms", { n: 10 })] })];
    renderUi(<InferenceLatency rows={rows} total={1} />);
    expect(text(q("figure.chart h4, figure.chart h3"))).toContain("case anomaly_demo");
    expect(q('[data-placed-row="row-e8"]')?.hasAttribute("data-raw-label")).toBe(false);
  });
});

// ----------------------------------------------------------------------------- 6. the empty stage chart of a case

describe("finding 6: the case page with no workflow", () => {
  it("places the empty stage chart under the same marker as the full one and says the absence in the chart and in the list", async () => {
    await openScreen("/cases/anomaly_demo", richWorld({ "GET /api/cases/anomaly_demo": () => json(200, caseDetail("anomaly_demo", { workflows: [] })) }));
    const marked = q('[data-placed="case-stages"]');
    expect(marked).not.toBeNull();
    expect(marked?.querySelector("figure.chart[data-chart='stage-flow']")?.getAttribute("data-empty")).toBe("true");
    // the absence is said twice, on purpose and in different places: by the chart's own frame and by the list of workflows below it
    expect(text(marked?.querySelector("[data-chart-empty]"))).toContain("No pipeline workflow of this case is on record, so no stage is drawn");
    expect(text(q('[data-panel="case-workflows"] [data-empty="true"]'))).toBe("No pipeline workflow of this case is on record.");
    expect(all('[data-chart-empty]')).toHaveLength(1);
  });
});

// keep the unused helpers honest: a candidate with lineage still draws (the finding 3 change must not touch it)
describe("the lineage of a candidate is unchanged", () => {
  it("is still drawn", () => {
    renderUi(<CandidateLineage data={candidate(candidateItem(), { releases: [], permits: [] })} />);
    expect(q('[data-placed="candidate-lineage"]')).not.toBeNull();
    expect(REL_A).toContain("rel-");
  });
});
