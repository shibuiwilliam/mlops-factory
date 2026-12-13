/**
 * Y17: the placed charts, one by one, on the fixtures of `placedFixtures.ts`: what each one draws, what it refuses to
 * draw (a value that was not measured, a trend of one point, a dev metric nobody recorded), what it says when there is no
 * series, that it follows polling and the selection, and that it fits a narrow screen.
 */
import { readFileSync } from "node:fs";
import { cleanup, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { CaseItem, Row } from "../../api/client";
import { ME, createApiClient, json, renderApp, renderUi, scriptedFetch, settle, type Handler } from "../../testing";
import {
  DIGEST_A,
  REL_A,
  PERMIT_A,
  candidate,
  candidateItem,
  caseDetail,
  cases,
  loopItem,
  measured,
  notMeasured,
  releaseRow,
  permitRow,
  row,
  search,
  stage,
  workflow,
  type Routes,
} from "../../testFixtures";
import { slotOfUpstream, SLOT_PORTS } from "../adapters";
import { BudgetMeter } from "./Budget";
import { CasesChart } from "./CasesChart";
import { DriftEvidence } from "./Drift";
import { InferenceLatency } from "./Inference";
import { AsyncStatusBars, JobStateBars } from "./JobStates";
import { CandidateLineage } from "./Lineage";
import { LoopCounters } from "./Loops";
import { ReleaseTimeline, RouteDiagrams } from "./Routes";
import { LoopsTimeline, TrialsTrend } from "./Search";
import { StageFlowOf } from "./Stages";
import { MAX_CHARTS, MAX_METERS } from "./common";
import { budgetRows, driftRows, inferenceRows, operationRows, queueRows, richWorld, routeRows } from "./placedFixtures";

const text = (el: Element | null | undefined) => (el?.textContent ?? "").replace(/\s+/g, " ").trim();
const q = (sel: string) => document.querySelector(sel);
const all = (sel: string) => [...document.querySelectorAll(sel)];

describe("the budget meter", () => {
  it("draws each row with a committed value against its limit, by the words and the shapes of its condition", () => {
    renderUi(<BudgetMeter rows={budgetRows()} where="ledger" />);
    const condition = (id: string) => q(`[data-meter="${id}"]`)?.getAttribute("data-condition");
    expect(condition("row-b00000000001")).toBe("within");
    expect(condition("row-b00000000002")).toBe("near");
    expect(condition("row-b00000000003")).toBe("over");
    // 3 committed and 7 held of 10 is 100%, not 30%: what is held counts against the limit as the ledger's check counts it
    expect(text(q('[data-chart-value="row-b00000000002:share"]'))).toBe("100");
    expect(text(q('[data-chart-value="row-b00000000001:used"]'))).toBe("0.4");
  });

  it("counts what is held against the limit: 3 committed and 7 held of 10 leaves nothing, and is not drawn as 30% within the limit", () => {
    renderUi(<BudgetMeter rows={budgetRows()} where="ledger" />);
    const id = "row-b00000000002";
    expect(q(`[data-meter="${id}"]`)?.getAttribute("data-condition")).not.toBe("within");
    expect(text(q(`[data-condition-word="${id}"]`))).toBe("near the limit");
    expect(text(q(`[data-meter-numbers="${id}"]`))).toContain("used 3 + held 7 of 10");
    // the committed part and the held part are two marks: the held one starts where the committed one ends
    const fill = q(`[data-meter-fill="${id}"]`);
    const held = q(`[data-meter-held="${id}"]`);
    expect(Number(fill?.getAttribute("width"))).toBeCloseTo(0.3 * Number(q(`[data-meter-track="${id}"]`)?.getAttribute("width")), 5);
    expect(Number(held?.getAttribute("x"))).toBeCloseTo(Number(fill?.getAttribute("x")) + Number(fill?.getAttribute("width")), 5);
    expect(Number(held?.getAttribute("width"))).toBeCloseTo(0.7 * Number(q(`[data-meter-track="${id}"]`)?.getAttribute("width")), 5);
    // the semantics are in words under the chart, and the table twin has the held amount and the sum's share
    expect(text(q("[data-chart-semantics]"))).toContain("remaining = limit - committed - held");
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(text(q(`[data-table-value="${id}:held"]`))).toBe("7");
    expect(all("thead th").map((th) => text(th))).toContain("Held");
    expect(all("thead th").map((th) => text(th))).toContain("Share of the limit, used + held (%)");
    // a row with nothing held has no held mark
    expect(q('[data-meter-held="row-b00000000001"]')).toBeNull();
  });

  it("an amount held beyond the limit with the committed part inside it is over the limit as a whole, and the held part is clipped to the track", () => {
    const rows = [
      row("row-bover", { section: "budget", family: "budget", dimensions: { scope: "claude", dimension: "trials" }, values: [measured("limit", 10, "trials"), measured("committed", 6, "trials", { n: 1 }), measured("held", 6, "trials", { n: 1 })] }),
    ];
    renderUi(<BudgetMeter rows={rows} where="ledger" />);
    expect(q('[data-meter="row-bover"]')?.getAttribute("data-condition")).toBe("over");
    expect(text(q('[data-chart-value="row-bover:share"]'))).toBe("120");
    const track = Number(q('[data-meter-track="row-bover"]')?.getAttribute("width"));
    expect(Number(q('[data-meter-held="row-bover"]')?.getAttribute("width"))).toBeCloseTo(0.4 * track, 5);
  });

  it("a held amount that was not recorded gives no condition (the ledger's remaining cannot be told), never a clean within-the-limit", () => {
    const rows = [row("row-bgap", { section: "budget", family: "budget", dimensions: { scope: "claude", dimension: "trials" }, values: [measured("limit", 10, "trials"), measured("committed", 1, "trials", { n: 1 })] })];
    renderUi(<BudgetMeter rows={rows} where="ledger" />);
    expect(q('[data-meter="row-bgap"]')?.getAttribute("data-condition")).toBe("unknown");
    expect(q('[data-meter-fill="row-bgap"]')).toBeNull();
  });

  it("draws a row whose limit is not recorded as a hatched gap with its reason, never as a full or an empty meter", () => {
    renderUi(<BudgetMeter rows={budgetRows()} where="ledger" />);
    const meter = q('[data-meter="row-b00000000004"]');
    expect(meter?.getAttribute("data-condition")).toBe("unknown");
    expect(q('[data-meter-fill="row-b00000000004"]')).toBeNull();
    expect(meter?.querySelector("[data-gap-mark]")).not.toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(text(q('[data-table-gap="row-b00000000004:limit"]'))).toContain("not measured: not recorded");
  });

  it("names the rows that are not meters (no committed value) instead of drawing them as zero", () => {
    renderUi(<BudgetMeter rows={budgetRows()} where="ledger" />);
    expect(q('[data-meter="row-b00000000005"]')).toBeNull();
    // the Claude cost row (and the kill switch row) are not limits: they are not called budget rows with no value
    expect(text(q("[data-chart-skipped]"))).toContain("1 other row of the budget answer has no committed amount (the Claude cost, the kill switch)");
  });

  it("draws at most a handful of meters, says so (and where the rest is), and the rest is not drawn", () => {
    const many = Array.from({ length: MAX_METERS + 3 }, (_, i) =>
      row(`row-bm${String(i).padStart(4, "0")}`, { section: "budget", family: "budget", dimensions: { scope: "claude", dimension: "trials" }, values: [measured("limit", 10, "trials"), measured("committed", i, "trials", { n: 1 }), measured("held", 0, "trials", { n: 1 })] }),
    );
    const { unmount } = renderUi(<BudgetMeter rows={many} where="overview" />);
    expect(all("[data-meter]")).toHaveLength(MAX_METERS);
    expect(text(q("[data-chart-cap]"))).toContain(`the first ${String(MAX_METERS)} of ${String(MAX_METERS + 3)} limits are drawn; the Ledger screen lists all of them`);
    expect(q(`[data-meter="row-bm${String(MAX_METERS).padStart(4, "0")}"]`)).toBeNull();
    unmount();
    renderUi(<BudgetMeter rows={many} where="ledger" />);
    expect(text(q("[data-chart-cap]"))).toContain("the table above lists all of them");
  });

  it("marks a cost that is an estimate as estimated, in the label", () => {
    renderUi(<BudgetMeter rows={budgetRows()} where="ledger" />);
    expect(text(q('[data-label-id="row-b00000000001"]'))).toContain("(estimated)");
  });

  it("says there is nothing to draw when the ledger holds no budget row with a committed value", () => {
    renderUi(<BudgetMeter rows={[]} where="ledger" />);
    expect(text(q("[data-chart-empty]"))).toContain("The ledger holds no limit with a committed amount");
    expect(q(".chart-meter-track")).toBeNull();
  });
});

describe("the job states", () => {
  it("draws one chart per queue row with that row's own counts, and a gap where the row has no value", () => {
    renderUi(<JobStateBars rows={queueRows()} />);
    expect(all("figure.chart")).toHaveLength(2);
    const second = q('[data-placed-row="row-a00000000002"]') as HTMLElement;
    fireEvent.click(within(second).getByRole("button", { name: "Show as table" }));
    expect(text(second.querySelector('[data-table-value="succeeded"]'))).toBe("3");
    // 0 running is a measured zero; `failed` was not measured and `lost` is not in the row: gaps, never zeros
    expect(text(second.querySelector('[data-table-value="running"]'))).toBe("0");
    expect(text(second.querySelector('[data-table-gap="failed"]'))).toContain("not measured");
    expect(text(second.querySelector('[data-table-gap="lost"]'))).toContain("not recorded");
  });

  it("sums nothing across rows and says when it draws only the first few", () => {
    const many: Row[] = Array.from({ length: MAX_CHARTS + 3 }, (_, i) => row(`row-a0000000${String(i).padStart(4, "0")}`, { dimensions: { operation: "train" }, values: [measured("waiting", i)] }));
    renderUi(<JobStateBars rows={many} />);
    expect(all("figure.chart")).toHaveLength(MAX_CHARTS);
    expect(text(q("[data-chart-cap]"))).toContain(`the first ${String(MAX_CHARTS)} of the ${String(MAX_CHARTS + 3)} queue rows`);
  });

  it("the five states are not a partition: the total is a bar of its own, drawn as the API gives it, and nothing is derived from it (10 jobs, the states 6)", () => {
    renderUi(<JobStateBars rows={queueRows()} />);
    const first = q('[data-placed-row="row-a00000000001"]') as HTMLElement;
    fireEvent.click(within(first).getByRole("button", { name: "Show as table" }));
    expect(text(first.querySelector('[data-table-value="jobs"]'))).toBe("10");
    const sum = ["waiting", "running", "succeeded", "failed", "lost"].reduce((n, s) => n + Number(text(first.querySelector(`[data-table-value="${s}"]`))), 0);
    expect(sum).toBe(6);
    // the screen says the states need not add up to the total, and names no number of its own (no "left out", no cause)
    const note = first.querySelector("[data-chart-states-note]");
    expect(text(note)).toContain("need not add up");
    expect(text(note)).toContain("waiting at the dashboard's time");
    expect(note?.textContent).not.toMatch(/\d/);
    expect(first.querySelector("[data-not-in-bars]")).toBeNull();
  });

  it("draws a missing state as a gap and counts that exceed the total as they are: the chart is the API's numbers, nothing is worked out from them", () => {
    renderUi(<JobStateBars rows={queueRows()} />);
    const second = q('[data-placed-row="row-a00000000002"]') as HTMLElement;
    fireEvent.click(within(second).getByRole("button", { name: "Show as table" }));
    expect(text(second.querySelector('[data-table-gap="failed"]'))).toContain("not measured");
    cleanup();
    const over = row("row-aover", { section: "queues", family: "operational", dimensions: { operation: "train" }, values: [measured("jobs", 3), measured("waiting", 2), measured("running", 2), measured("succeeded", 0), measured("failed", 0), measured("lost", 0)] });
    renderUi(<JobStateBars rows={[over]} />);
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(text(q('[data-table-value="jobs"]'))).toBe("3");
    expect(text(q('[data-table-value="waiting"]'))).toBe("2");
    expect(text(q('[data-table-value="running"]'))).toBe("2");
    expect(q("[data-not-in-bars]")).toBeNull();
    expect(text(q("[data-chart-states-note]"))).toContain("need not add up");
  });

  it("the inference jobs by status name the case filter in the title: the counts are of that case", () => {
    const counts = [{ status: "queued" as const, count: measured("job_count", 2) }];
    const { unmount } = renderUi(<AsyncStatusBars counts={counts} store="present" caseFilter="fraud_demo" />);
    expect(text(q("figure.chart h3"))).toContain("Inference jobs by status (case fraud_demo)");
    unmount();
    renderUi(<AsyncStatusBars counts={counts} store="present" />);
    expect(text(q("figure.chart h3"))).toContain("Inference jobs by status (all cases)");
  });

  it("the inference jobs by status say when there is no store, and draw nothing then", () => {
    renderUi(<AsyncStatusBars counts={null} store="absent" />);
    expect(text(q("[data-chart-empty]"))).toContain("the job API was not used here");
    expect(q("[data-bar]")).toBeNull();
  });
});

describe("the candidates of the cases", () => {
  it("draws a count that was not measured as a gap and a measured zero as a zero", () => {
    const items: CaseItem[] = cases().items.map((item, i) => (i === 1 ? { ...item, candidate_count: notMeasured("candidate_count", "unavailable") } : item));
    renderUi(<CasesChart items={items} />);
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(text(q('[data-table-value="fraud_demo"]'))).toBe("");
    expect(text(q('[data-table-gap="fraud_demo"]'))).toContain("not measured");
    expect(text(q('[data-table-value="forecast_demo"]'))).toBe("0");
    expect(text(q('[data-table-value="anomaly_demo"]'))).toBe("3");
  });
});

describe("the stages of a run", () => {
  it("draws the stages in the API's order with their status and their time, and a cache hit has no time", () => {
    const flow = workflow({ stages: [stage("validate", "hit"), stage("train", "ran"), stage("predict_dev", "failed")] });
    renderUi(<StageFlowOf workflow={flow} />);
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(all("tbody tr").map((tr) => text(tr.querySelector("th")))).toEqual(["validate", "train", "predict dev"]);
    expect(text(q('[data-table-value="train:seconds"]'))).toBe("12.5");
    expect(text(q('[data-table-gap="validate:seconds"]'))).toContain("not applicable");
    expect(q('[data-stage-status="cache_hit"]')).not.toBeNull();
  });

  it("says when the workflow recorded no stage", () => {
    renderUi(<StageFlowOf workflow={workflow({ stages: [] })} />);
    expect(text(q("[data-chart-empty]"))).toContain("The workflow recorded no stage");
  });
});

describe("the trend of the trials", () => {
  it("is marked optimistic in the picture, in words and in the glossary chip, and breaks the line at a failed trial", () => {
    renderUi(<TrialsTrend search={search()} />);
    expect(q("[data-optimistic-tag]")).not.toBeNull();
    expect(text(q('[data-optimistic="true"]'))).toContain("Optimistic");
    expect(q('[data-optimistic="true"] [data-info-chip="concept.optimistic_dev_value"]')).not.toBeNull();
    // trials 0 and 2 have a value, trial 1 failed: two separate points, so no line passes through the failed one
    expect(all("[data-mark]").map((el) => el.getAttribute("data-mark"))).toEqual(["trial-0", "trial-2"]);
    expect(all("[data-line-run]")).toHaveLength(0);
    expect(q("[data-gap-mark]")).not.toBeNull();
  });

  it("draws a line through trials that have values, in the order they ran, and marks the adopted ones", () => {
    const base = search();
    const trials = [0, 1, 2].map((n) => ({ ...(base.trials[0] as (typeof base.trials)[number]), study_trial: n, loop_trial: n + 1, proposal: n + 1, dev_value: measured("dev_objective_value", 0.5 + n / 10, "dev_metric"), decision: n === 2 ? ("adopted" as const) : null }));
    renderUi(<TrialsTrend search={search({ trials })} />);
    expect(all("[data-line-run]")).toHaveLength(1);
    expect(all("[data-mark]")).toHaveLength(3);
    expect(text(q("[data-chart-kept]"))).toContain("adopted or kept");
  });

  it("does not draw one point as a trend: nothing is connected and the frame says why", () => {
    const only = search().trials.slice(0, 1);
    renderUi(<TrialsTrend search={search({ trials: only })} />);
    expect(text(q("[data-chart-not-drawn]"))).toContain("one point is not a trend");
    expect(q("[data-line-run]")).toBeNull();
    expect(q("[data-mark]")).toBeNull();
    // the optimistic note stays beside the words, so the one value cannot be read alone
    expect(q('[data-optimistic="true"]')).not.toBeNull();
  });

  it("does not draw a trend when no trial has a value, and says it has no series when no trial was recorded", () => {
    const failed = search().trials.slice(1, 2);
    const { unmount } = renderUi(<TrialsTrend search={search({ trials: failed })} />);
    expect(text(q("[data-chart-not-drawn]"))).toContain("No trial has a dev value");
    unmount();
    renderUi(<TrialsTrend search={search({ trials: [] })} />);
    expect(text(q("[data-chart-empty]"))).toContain("No trial was recorded, so there is no series");
  });

  it("says when only the listed trials are drawn", () => {
    renderUi(<TrialsTrend search={search({ trials_truncated: true })} />);
    expect(text(q("[data-chart-cap]"))).toContain("Only the trials listed are drawn");
  });

  it("does not draw trials whose dev values are in different units on one axis", () => {
    const base = search();
    const [a, b] = base.trials;
    if (a === undefined || b === undefined) throw new Error("fixture");
    renderUi(<TrialsTrend search={search({ trials: [a, { ...b, status: "complete", dev_value: measured("dev_objective_value", 3, "seconds") }] })} />);
    expect(text(q("[data-chart-not-drawn]"))).toContain("different units");
  });
});

describe("the lineage of a candidate", () => {
  it("holds the case, the model, the candidate, the permits and the releases, each node a link to its screen when it can be", () => {
    const data = candidate(candidateItem({ model_id: "iforest" }), { releases: [releaseRow(REL_A)], permits: [permitRow(PERMIT_A)] });
    renderUi(<CandidateLineage data={data} />, { path: "/models/x?project=anomaly_demo" });
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    const refs = all("tbody tr").map((tr) => text(tr));
    expect(refs.some((r) => r.includes("case") && r.includes("anomaly_demo"))).toBe(true);
    expect(refs.some((r) => r.includes("iforest"))).toBe(true);
    expect(refs.some((r) => r.includes(DIGEST_A))).toBe(true);
    expect(refs.some((r) => r.includes(PERMIT_A))).toBe(true);
    expect(refs.some((r) => r.includes(REL_A))).toBe(true);
    const hrefs = all("a.chart-link").map((a) => a.getAttribute("href"));
    expect(hrefs).toContain("/cases/anomaly_demo?project=anomaly_demo");
    expect(hrefs).toContain(`/permits/${PERMIT_A}?project=anomaly_demo`);
    expect(hrefs).toContain(`/releases/${REL_A}?project=anomaly_demo`);
    expect(hrefs.some((h) => (h ?? "").startsWith("/models?project=anomaly_demo&model=iforest"))).toBe(true);
  });

  it("draws only the candidate when nothing else is recorded, and says unreadable lists are unreadable (not none)", () => {
    const data = candidate(candidateItem({ case: null, model_id: null }), { releases: null, permits: null });
    renderUi(<CandidateLineage data={data} />);
    expect(text(q('[data-unreadable="true"]'))).toContain("could not be read");
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(all("tbody tr").map((tr) => text(tr)).some((r) => r.includes(DIGEST_A))).toBe(true);
    expect(all("tbody tr")).toHaveLength(1);
    expect(q("a.chart-link")).toBeNull();
  });

  it("each node says the status the records give it: a revoked permit is not drawn as a live one, and a status not recorded says so", () => {
    const revoked = { ...permitRow(PERMIT_A), dimensions: { ...permitRow(PERMIT_A).dimensions, status: "revoked" } };
    const unknown = { ...permitRow("permit-fedcba9876543210"), dimensions: { permit_id: "permit-fedcba9876543210", case: "anomaly_demo" } };
    const notCurrent = releaseRow(REL_A, { current: "no" });
    const data = candidate(candidateItem({ model_id: "iforest", integrity: "verified" }), { releases: [notCurrent], permits: [revoked, unknown] });
    renderUi(<CandidateLineage data={data} />);
    expect(text(q(`[data-node-status="permit:${PERMIT_A}"]`))).toBe("revoked");
    expect(text(q(`[data-node-status="permit:permit-fedcba9876543210"]`))).toContain("status not recorded");
    expect(text(q(`[data-node-status="release:${REL_A}"]`))).toBe("record: not current");
    expect(text(q('[data-node-status="candidate"]'))).toBe("integrity verified");
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(all("thead th").map((th) => text(th))).toContain("Status");
    expect(all("tbody tr").some((tr) => text(tr).includes("revoked"))).toBe(true);
    expect(all("tbody tr").some((tr) => text(tr).includes("status not recorded"))).toBe(true);
    // a case or a model has no status of its own: the table says so instead of inventing one
    expect(all("tbody tr").some((tr) => text(tr).includes("no status for this kind"))).toBe(true);
  });

  it("names every list that could not be read, not only the first", () => {
    const both = candidate(candidateItem(), { releases: null, permits: null });
    const { unmount } = renderUi(<CandidateLineage data={both} />);
    expect(text(q('[data-unreadable="true"]'))).toContain("the permits and the release records could not be read");
    unmount();
    renderUi(<CandidateLineage data={candidate(candidateItem(), { releases: null, permits: [] })} />);
    expect(text(q('[data-unreadable="true"]'))).toContain("the release records could not be read");
    expect(text(q('[data-unreadable="true"]'))).not.toContain("permits");
  });

  it("draws at most a handful of releases and permits and says the rest is in the lists below", () => {
    const releasesMany = Array.from({ length: 8 }, (_, i) => releaseRow(`rel-${String(i).repeat(64)}`));
    renderUi(<CandidateLineage data={candidate(candidateItem(), { releases: releasesMany, permits: [] })} />);
    expect(text(q("[data-chart-cap]"))).toContain("at most 5");
  });
});

describe("the route diagram", () => {
  it("places the releases of a route on Blue and Green by the default ports, with the generation and no invented weight", () => {
    renderUi(<RouteDiagrams rows={routeRows()} />);
    const anomaly = q('[data-route-case="anomaly_demo"]') as HTMLElement;
    fireEvent.click(within(anomaly).getByRole("button", { name: "Show as table" }));
    expect(text(anomaly.querySelector('[data-table-value="route-generation"]'))).toBe("2");
    const slots = Object.fromEntries([...anomaly.querySelectorAll("tbody tr")].map((tr) => [text(tr.querySelector("th")), text(tr)]));
    expect(slots["Blue slot"]).toContain("current");
    expect(slots["Green slot"]).toContain("retained");
    expect(anomaly.querySelector('[data-table-value$=":weight"]')).toBeNull();
    // the weight column says it is not recorded (the route document has none), and the diagram is not told it receives traffic
    expect(slots["Blue slot"]).toContain("not recorded");
    expect(text(anomaly)).toContain("Route weight (%)");
    // the A/B experiment is a separate element, and its allocation is not read: it says not recorded
    expect(anomaly.querySelector('[data-ab="none"]')).not.toBeNull();
  });

  it("does not place a release on a port that is not Blue or Green, counts it, and names the cases with no route", () => {
    renderUi(<RouteDiagrams rows={routeRows()} />);
    const fraud = q('[data-route-case="fraud_demo"]') as HTMLElement;
    expect(fraud.querySelector("figure")?.getAttribute("data-empty")).toBe("true");
    expect(text(fraud.querySelector('[data-chart-unplaced="other-port"]'))).toContain("1 release of this route is not placed");
    expect(fraud.querySelector('[data-chart-unplaced="shared-port"]')).toBeNull();
    expect(q('[data-route-case="forecast_demo"]')).toBeNull();
    expect(text(q('[data-route-problem="absent"]'))).toContain("No route is published for forecast_demo");
  });

  it("an unreadable route document is said to be unreadable, not 'no route is published'", () => {
    renderUi(<RouteDiagrams rows={routeRows()} />);
    expect(q('[data-route-case="vision_demo"]')).toBeNull();
    const unreadable = text(q('[data-route-problem="unreadable"]'));
    expect(unreadable).toContain("The route document of vision_demo could not be read: no diagram can be drawn");
    expect(text(q('[data-route-problem="absent"]'))).not.toContain("vision_demo");
    expect(unreadable).not.toContain("forecast_demo");
  });

  it("two releases on one port are not placed in one slot: the page says they share it and the document records no slot", () => {
    renderUi(<RouteDiagrams rows={routeRows()} />);
    const nlp = q('[data-route-case="nlp_demo"]') as HTMLElement;
    expect(text(nlp.querySelector('[data-chart-unplaced="shared-port"]'))).toContain("1 release of this route shares its port with the release already placed");
    expect(nlp.querySelector('[data-chart-unplaced="other-port"]')).toBeNull();
    fireEvent.click(within(nlp).getByRole("button", { name: "Show as table" }));
    const slots = Object.fromEntries([...nlp.querySelectorAll("tbody tr")].map((tr) => [text(tr.querySelector("th")), text(tr)]));
    expect(slots["Blue slot"]).toContain("current");
    expect(slots["Blue slot"]).not.toContain("retained");
    expect(slots["Green slot"]).toContain("not recorded");
  });

  it("is the no-data frame when no case has a route", () => {
    renderUi(<RouteDiagrams rows={[row("r", { section: "routes", dimensions: { case: "forecast_demo", role: "current" }, values: [notMeasured("route_generation", "not_recorded", "generation")] })]} />);
    expect(text(q("[data-chart-empty]"))).toContain("No case has a published route");
  });

  it("tells the slot only from the default ports", () => {
    expect(slotOfUpstream("http://127.0.0.1:8101")).toBe("blue");
    expect(slotOfUpstream("http://127.0.0.1:8102")).toBe("green");
    for (const other of ["http://127.0.0.1:8103", "http://127.0.0.1:81010", "http://localhost:8101", "https://127.0.0.1:8101", null, undefined, "", "http://127.0.0.1:8101/x"]) {
      expect(slotOfUpstream(other), String(other)).toBeNull();
    }
    expect(Object.entries(SLOT_PORTS).sort()).toEqual([["8101", "blue"], ["8102", "green"]]);
  });
});

describe("the operations of a release", () => {
  it("keeps the API's order (newest first) and says when an operation has no time", () => {
    renderUi(<ReleaseTimeline operations={operationRows()} />);
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(all("tbody tr").map((tr) => text(tr.querySelectorAll("td")[0]))).toEqual(["rolled_back", "completed", "aborted"]);
    expect(text(q('[data-table-time="row-o00000000001"]'))).toBe("time not recorded");
  });

  it("says unreadable operations are unreadable, and a release with none names none", () => {
    const { unmount } = renderUi(<ReleaseTimeline operations={null} />);
    expect(text(q("[data-chart-empty]"))).toContain("could not be read");
    unmount();
    renderUi(<ReleaseTimeline operations={[]} />);
    expect(text(q("[data-chart-empty]"))).toContain("No operation names this release");
  });
});

describe("the drift signals", () => {
  it("draws the rows of the window each signal rests on, with the signal's word in its name, and a real 0 as a 0", () => {
    renderUi(<DriftEvidence rows={driftRows()} total={null} />);
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(text(q('[data-table-value="input_signal"]'))).toBe("240");
    expect(text(q('[data-table-value="prediction_signal"]'))).toBe("0");
    // the quality signal has no `n` (the backend gives none): it is not a bar and not a gap column, it is listed with its word
    expect(q('[data-table-gap="quality_signal"]')).toBeNull();
    expect(q('[data-table-value="quality_signal"]')).toBeNull();
    expect(text(q("[data-chart-no-n]"))).toContain("quality signal: ok");
    expect(text(q("[data-chart-no-n]"))).toContain("records no window size");
    expect(all("tbody tr").map((tr) => text(tr.querySelector("th")))).toContain("input signal: no_drift");
  });

  it("says it covers this page only, with the page's rows and the ANSWER's total, never the page's own count as the total", () => {
    renderUi(<DriftEvidence rows={driftRows()} total={137} />);
    const note = text(q("[data-chart-page]"));
    expect(note).toContain("2 rows of 137 in all");
    expect(note).toContain("The other pages are not drawn");
    cleanup();
    renderUi(<DriftEvidence rows={driftRows()} total={null} />);
    expect(text(q("[data-chart-page]"))).toContain("2 rows of an unmeasured total in all");
  });

  it("counts the row with no report instead of drawing it, and is the no-data frame when no report has a judgement", () => {
    renderUi(<DriftEvidence rows={driftRows()} total={null} />);
    expect(all("figure.chart")).toHaveLength(1);
    expect(text(q("[data-chart-skipped]"))).toContain("1 row has no drift report");
    cleanup();
    renderUi(<DriftEvidence rows={driftRows().slice(1)} total={null} />);
    expect(text(q("[data-chart-empty]"))).toContain("No drift report on this page records the rows of a window");
  });
});

describe("the loop counters", () => {
  it("draws the trials of experiment loops and the fixes of development loops, and nothing for a counter that does not apply", () => {
    const rows = [loopItem(), loopItem({ loop_id: "devloop-1", kind: "development", trials: notMeasured("trials", "not_applicable"), fixes: measured("fixes", 2) })];
    renderUi(<LoopCounters loops={rows} total={null} />);
    const [trials, fixes] = all("figure.chart") as HTMLElement[];
    expect(trials?.querySelector('[data-bar-row="exploop-req-forecast-1"]')).not.toBeNull();
    expect(trials?.querySelector('[data-bar-row="devloop-1"]')).toBeNull();
    expect(fixes?.querySelector('[data-bar-row="devloop-1"]')).not.toBeNull();
    expect(fixes?.querySelector('[data-bar-row="exploop-req-forecast-1"]')).toBeNull();
    fireEvent.click(within(fixes as HTMLElement).getByRole("button", { name: "Show as table" }));
    expect(text(fixes?.querySelector('[data-table-value="devloop-1"]'))).toBe("2");
  });

  it("says when a kind has no loop on the page", () => {
    renderUi(<LoopCounters loops={[loopItem()]} total={null} />);
    expect(all("[data-chart-empty]").map((el) => text(el))).toEqual(["No data: No development loop is on this page."]);
  });

  it("draws a trial counter that was not measured as a gap", () => {
    renderUi(<LoopCounters loops={[loopItem({ trials: notMeasured("trials", "unavailable") })]} total={null} />);
    expect(q("[data-gap-word]")).not.toBeNull();
    expect(q("[data-bar]")).toBeNull();
  });
});

describe("the inference latency", () => {
  it("draws p50 and p95 of a row in milliseconds with lower-is-better in words, and a gap for a latency not measured", () => {
    renderUi(<InferenceLatency rows={inferenceRows()} total={null} />);
    expect(all("figure.chart")).toHaveLength(2);
    expect(text(q(".chart-direction"))).toBe("Lower is better.");
    const second = q('[data-placed-row="row-e00000000002"]') as HTMLElement;
    fireEvent.click(within(second).getByRole("button", { name: "Show as table" }));
    expect(text(second.querySelector('[data-table-gap="inference_latency_p50"]'))).toContain("not measured");
    // 9.87654321 is shown by the console's own rounding
    expect(text(second.querySelector('[data-table-value="inference_latency_p95"]'))).toBe("9.877");
  });

  it("says the latency is of answered requests only (errors, timeouts and rejections are not in it) and names the n behind each bar", () => {
    renderUi(<InferenceLatency rows={inferenceRows()} total={null} />);
    expect(text(q("[data-chart-latency-scope]"))).toContain("answered (status ok) only");
    expect(text(q("[data-chart-latency-scope]"))).toContain("errors, timeouts and rejections are not timed here");
    expect(text(q("figure.chart h3"))).toContain("Latency of answered requests");
    const first = q('[data-placed-row="row-e00000000001"]') as HTMLElement;
    fireEvent.click(within(first).getByRole("button", { name: "Show as table" }));
    expect(all('[data-placed-row="row-e00000000001"] tbody th').map((th) => text(th))).toEqual(["p50 (n=10)", "p95 (n=10)"]);
    const second = q('[data-placed-row="row-e00000000002"]') as HTMLElement;
    fireEvent.click(within(second).getByRole("button", { name: "Show as table" }));
    expect(text(second.querySelector("tbody tr:last-child th"))).toBe("p95 (n=3)");
  });

  it("says it covers this page only, with the answer's total (not the page's) as the total", () => {
    renderUi(<InferenceLatency rows={inferenceRows()} total={9000} />);
    expect(text(q("[data-chart-page]"))).toContain("3 rows of 9000 in all");
  });

  it("does not draw a row with no latency, and is the no-data frame when no row has one", () => {
    renderUi(<InferenceLatency rows={inferenceRows().slice(2)} total={null} />);
    expect(text(q("[data-chart-empty]"))).toContain("No row of this page carries a latency");
  });
});

describe("the loops of a request", () => {
  it("keeps the order and the last state each loop recorded", () => {
    renderUi(<LoopsTimeline loops={[loopItem({ status: "stopped", stop_reason: "budget" }), loopItem({ loop_id: "exploop-req-forecast-2", status: "kept" })]} />);
    fireEvent.click(screen.getByRole("button", { name: "Show as table" }));
    expect(all("tbody tr").map((tr) => text(tr.querySelectorAll("td")[0]))).toEqual(["stopped", "kept"]);
    expect(text(q("tbody tr"))).toContain("stopped: budget");
  });
});

// ----------------------------------------------------------------------------- on the screens

async function openScreen(url: string, routes: Routes, polling?: { defaultMs: number; killSwitchMs: number }) {
  const { fetch, calls } = scriptedFetch({ ...routes, "GET /api/me": () => json(200, ME) });
  const rendered = renderApp(createApiClient(fetch), url, polling);
  await screen.findByRole("main", { name: "View" });
  await waitFor(
    () => {
      expect(document.body.textContent).not.toMatch(/Loading|Reading the|reading…/);
    },
    { timeout: 30_000 },
  );
  await settle(40);
  return { ...rendered, calls };
}

describe("on the screens", () => {
  it("a poll redraws the chart with the new numbers and keeps the table the reader switched to", async () => {
    let committed = 2;
    const routes = richWorld({
      "GET /api/ledger/budget": () =>
        json(200, {
          schema_version: "factory.console.read/v1",
          generated_at: "2026-11-21T07:30:00Z",
          sources: [],
          scope: { project: null, model: null, applied: "global", unfiltered_sections: [] },
          as_of: "2026-11-21T07:30:00Z",
          ledger: { present: true, taken_at: "2026-11-21T07:30:00Z", problem_code: null, size_bytes: 1, profile: "lite" },
          replay_project: false,
          problems: [],
          items: [row("row-b00000000001", { section: "budget", family: "budget", dimensions: { scope: "claude", dimension: "trials" }, values: [measured("limit", 10, "trials"), measured("committed", committed, "trials")] })],
        }),
    });
    await openScreen("/ledger", routes, { defaultMs: 60, killSwitchMs: 3_600_000 });
    const figure = () => q('[data-placed="budget-meter"] figure.chart') as HTMLElement;
    expect(text(figure().querySelector('[data-chart-value="row-b00000000001:used"]'))).toBe("2");
    fireEvent.click(within(figure()).getByRole("button", { name: "Show as table" }));
    expect(figure().getAttribute("data-view")).toBe("table");
    committed = 7;
    await waitFor(() => {
      expect(text(figure().querySelector('[data-table-value="row-b00000000001:used"]'))).toBe("7");
    });
    // the reader's choice survived the redraw (no flicker back to the picture)
    expect(figure().getAttribute("data-view")).toBe("table");
  });

  it("the Project of the address is sent with the read and the chart is of the answer to it", async () => {
    const seen: string[] = [];
    const routes = richWorld({
      "GET /api/cases": (call) => {
        seen.push(call.url);
        const project = new URLSearchParams(call.url.split("?")[1]).get("project");
        const own = cases();
        const items = project === null ? own.items : own.items.filter((i) => i.case === project);
        return json(200, { ...own, items, scope: { project, model: null, applied: project === null ? "none" : "filtered", unfiltered_sections: [] } });
      },
    });
    await openScreen("/cases?project=fraud_demo", routes);
    expect(seen.some((u) => u.includes("project=fraud_demo"))).toBe(true);
    expect(all('[data-placed="cases-candidates"] [data-bar-row]').map((el) => el.getAttribute("data-bar-row"))).toEqual(["fraud_demo"]);
    expect(text(q(".scope-filtered"))).toContain("Filtered to fraud_demo");
  });

  it("the budget on the overview says it is the whole factory's when a Project is selected", async () => {
    await openScreen("/?project=anomaly_demo", richWorld());
    expect(q('[data-placed="budget-meter"]')).not.toBeNull();
    expect(all('[data-scope="global"]').length).toBeGreaterThan(0);
  });

  it("a read that fails leaves the chart's panel honest: the failure is named and no chart is drawn from nothing", async () => {
    const routes = richWorld({ "GET /api/ledger/budget": () => json(503, { error: "unavailable", reasons: ["the ledger is busy"] }) });
    await openScreen("/", routes);
    expect(q('[data-placed="budget-meter"]')).toBeNull();
    expect(all("[role='alert']").some((el) => text(el).includes("503") || text(el).toLowerCase().includes("unavailable"))).toBe(true);
  });

  it("no chart says there is no data while its read is still loading (monitoring and inference)", async () => {
    const never: Routes = {
      "GET /api/drift": () => new Promise<Response>(() => undefined),
      "GET /api/inference": () => new Promise<Response>(() => undefined),
    };
    for (const [url, marker] of [["/monitoring", "drift-evidence"], ["/inference", "inference-latency"]] as const) {
      cleanup();
      const { fetch } = scriptedFetch({ ...richWorld(never), "GET /api/me": () => json(200, ME) });
      renderApp(createApiClient(fetch), url);
      await screen.findByRole("main", { name: "View" });
      await settle(60);
      expect(document.body.textContent, url).toMatch(/Loading/);
      expect(q(`[data-placed="${marker}"]`), url).toBeNull();
      expect(q("[data-chart-empty]"), url).toBeNull();
    }
  });

  it("no chart is drawn from a read that failed, and the screen names the failure", async () => {
    await openScreen("/monitoring", richWorld({ "GET /api/drift": () => json(503, { error: "unavailable", reasons: ["busy"] }) }));
    expect(q('[data-placed="drift-evidence"]')).toBeNull();
    expect(all("[role='alert']").length).toBeGreaterThan(0);
  });

  it("when a refresh fails the chart that was drawn stays, marked STALE with the failure, never as current", async () => {
    let fail = false;
    const budget = richWorld()["GET /api/ledger/budget"] as Handler;
    await openScreen("/", richWorld({ "GET /api/ledger/budget": (call) => (fail ? json(503, { error: "unavailable", reasons: ["busy"] }) : budget(call)) }), {
      defaultMs: 60,
      killSwitchMs: 3_600_000,
    });
    expect(q('[data-placed="budget-meter"]')).not.toBeNull();
    fail = true;
    await waitFor(() => {
      expect(all('[data-stale="true"]').length).toBeGreaterThan(0);
    });
    expect(q('[data-placed="budget-meter"]')).not.toBeNull();
    expect(text(q(".notice-stale"))).toContain("STALE");
  });

  it("hostile text in a row's dimensions is a title as text, never markup", () => {
    const hostile = row("row-a0000000h0st", { section: "queues", family: "operational", dimensions: { operation: "text-sha256:0123456789abcdef", case: "<img src=x onerror=window.pwned=1>" }, values: [measured("waiting", 1)] });
    renderUi(<JobStateBars rows={[hostile]} />);
    expect(q("img")).toBeNull();
    expect(text(q("figure.chart h4"))).toContain("<img src=x onerror=window.pwned=1>");
  });
});

describe("a narrow screen", () => {
  const css = readFileSync("src/styles.css", "utf-8");
  const rule = (selector: string) => new RegExp(`(?:^|\\n)${selector.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\s*\\{([^}]*)\\}`).exec(css)?.[1] ?? "";

  it("a chart is as wide as its box and scrolls inside it, so the page gets no horizontal scroll", () => {
    expect(rule(".chart-svg")).toMatch(/width:\s*100%/);
    expect(rule(".chart-svg")).toMatch(/height:\s*auto/);
    expect(rule(".chart-view")).toMatch(/max-width:\s*100%/);
    expect(rule(".chart-view")).toMatch(/overflow-x:\s*auto/);
    expect(rule(".chart-table-wrap")).toMatch(/overflow-x:\s*auto/);
  });

  it("every drawing is a viewBox (it scales), has no fixed pixel width and no inline style", async () => {
    await openScreen("/ledger", richWorld());
    const svgs = all("svg.chart-svg");
    expect(svgs.length).toBeGreaterThan(0);
    for (const svg of svgs) {
      expect(svg.getAttribute("viewBox")).toMatch(/^0 0 \d+ \d+$/);
      expect(svg.hasAttribute("width")).toBe(false);
      expect(svg.hasAttribute("height")).toBe(false);
      expect(svg.hasAttribute("style")).toBe(false);
    }
    expect(all("figure.chart [style]")).toHaveLength(0);
  });
});

describe("a screen where the API has no series", () => {
  it("the case page says no workflow is on record and draws no stage", async () => {
    await openScreen("/cases/anomaly_demo", richWorld({ "GET /api/cases/anomaly_demo": () => json(200, caseDetail("anomaly_demo", { workflows: [] })) }));
    const frame = q("figure.chart[data-chart='stage-flow']");
    expect(frame?.getAttribute("data-empty")).toBe("true");
    expect(text(frame)).toContain("No pipeline workflow of this case is on record, so no stage is drawn");
    expect(q(".chart-stage")).toBeNull();
  });

  it("the case page says an unreadable list of workflows is unreadable, not none, and draws no stage", async () => {
    await openScreen("/cases/anomaly_demo", richWorld({ "GET /api/cases/anomaly_demo": () => json(200, caseDetail("anomaly_demo", { workflows: null })) }));
    expect(q("figure.chart[data-chart='stage-flow']")).toBeNull();
    expect(all('[data-unreadable="true"]').some((el) => text(el).includes("no stage is drawn"))).toBe(true);
  });

  it("the search page says a search with no trial has no series and draws no line", async () => {
    await openScreen("/search", richWorld());
    const none = q('[data-placed="trial-trend"][data-search="exploop-req-none-1"]');
    expect(text(none)).toContain("No trial was recorded, so there is no series");
    expect(none?.querySelector("[data-line-run], [data-mark]")).toBeNull();
    // and the one with a single value is not a trend either
    const single = q('[data-placed="trial-trend"][data-search="exploop-req-single-1"]');
    expect(text(single)).toContain("one point is not a trend");
    expect(single?.querySelector("[data-line-run], [data-mark]")).toBeNull();
  });

  it("the candidate page has the lineage, draws no dev metric, and says in words that a candidate record carries none", async () => {
    await openScreen(`/models/${DIGEST_A}`, richWorld());
    expect(q('[data-placed="candidate-lineage"]')).not.toBeNull();
    expect(q('[data-placed="candidate-dev-metrics"]')).toBeNull();
    expect(q("[data-bar]")).toBeNull();
    expect(text(q('[data-not-charted="CandidateDetail"]'))).toContain("no dev metric");
  });
});
