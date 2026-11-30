/**
 * WHERE each chart is placed and WHAT it draws (Y17, ADR-0073 decision 3). This file is the inventory that was made
 * before any chart was placed: for every screen, the values the console API REALLY carries (checked against the
 * answers of the real backend, `tests/integration/test_y17_chart_placement.py`), the chart that draws them, and what
 * the chart shows when the value is missing. A chart draws only what the API has: where a series is not in the API,
 * the chart is the explicit "no data" frame (or there is no chart), never an invented trend.
 *
 * INVENTORY (screen -> chart -> API fields -> when the field is missing)
 *
 *  Overview      Meter (budget)        /api/ledger/budget items[].values committed, held, limit (unit as the row's): the ledger counts
 *                                      held (reserved, not settled) against the limit, so the meter does too; at most 8 meters
 *                                      -> a row with no committed value is not a meter (counted in a note); a missing limit is a
 *                                         hatched gap with its reason; no row: "No data" frame.
 *                BarCompare (jobs)     /api/overview jobs[].values jobs (the total), waiting, running, succeeded, failed, lost (count), each
 *                                      bar the API's own number (the total is a bar of its own; nothing is subtracted or summed, so the
 *                                      chart names no "jobs left out"); a sentence says the bars need not add up to the total
 *                                      -> a state the row lacks is a gap (not_recorded); no row: the screen's own sentence.
 *                (kill switch)         /api/kill-switch is ONE FLAG, not a quantity: no chart; the screen says so (NO_CHART_FOR.Overview).
 *  Cases         BarCompare            /api/cases items[].candidate_count (count) -> a count that was not measured is a gap.
 *                (comparison models)   items[].comparison_models are NAMES, with no value per model: no bar by model; the screen says so
 *                                      (NO_CHART_FOR.Cases).
 *  Case detail   StageFlow             /api/cases/{case} workflows[0].stages[] status, wall_seconds
 *                                      -> no workflow: "No data" frame; unreadable list: a notice, no chart.
 *  Models        (list)                no numeric series: counting the page's rows would be a second aggregation. No chart.
 *  Candidate     LineageGraph          /api/candidates/{digest} item.case, item.model_id, item.candidate, permits[], releases[]
 *                                      -> unreadable permits or releases: a notice and no node for them; data, split and
 *                                         evaluation are NOT in the read model: not drawn.
 *                (dev metrics)         the candidate record (its read model) carries NO dev metric and NO confidence interval. Since Y33
 *                                      the screen lists the dev metrics that the MLflow store records for the run the document names
 *                                      (/api/devmetrics/{digest}), as a table, each marked optimistic: NOT charted (different units, no
 *                                      series, no interval for most). The screen says so in words and links to the Search screen, where
 *                                      the trials (with their optimistic dev values) are (NO_CHART_FOR.CandidateDetail). Nothing is
 *                                      estimated, and no empty frame stands in for the chart.
 *  Release       BlueGreenDiagram      /api/releases routes[] role, release_id, candidate, upstream, route_generation
 *                                      -> a case with no published route has no diagram and is named; a route document that cannot be read
 *                                         is said to be unreadable (the generation is refused), never "no route is published"; under a Model
 *                                         selection the answer's rows are filtered by candidate, so a case whose current row is out but whose
 *                                         retained release is in is drawn (with the current one said to be not in the response), and an
 *                                         answer with no route row at all says "no route for the selected model in this response" (read from
 *                                         the answer's own scope), never that no route is published; two releases on
 *                                         one port are not placed in one slot (the document records no slot); a release on a port that is
 *                                         not Blue 8101 or Green 8102 is not placed (counted); route weights and the A/B
 *                                         allocation are NOT recorded: the diagram says "not recorded", it does not draw a split.
 *  Release       BlueGreenDiagram      /api/releases/{release} routes[]   (as above)
 *  detail        StateTimeline         /api/releases/{release} operations[] state, started_at, kind
 *                                      -> unreadable: the frame says so; none: "No data".
 *  Pipelines     StageFlow             /api/pipelines items[].stages[] status, wall_seconds (seconds)
 *  Workflow      StageFlow             /api/pipelines/{workflow} item.stages[]  (the same card as the list)
 *                                      -> a time that was not measured is a hatched gap (a cache hit has none); no stage: "No data".
 *  Search        TrendLine (optimistic) /api/tuning items[].trials[] study_trial, dev_value, decision, status
 *  Experiment                          /api/experiments/{request} searches[].trials[]  (the same card as the list)
 *  detail                              -> a trial with no value breaks the line (hatched); fewer than 2 trials with a value:
 *                                         NOT a trend, the frame says so and draws nothing; no trial: "No data".
 *                StateTimeline         /api/experiments/{request} loops[] status, updated_at, stop_reason
 *  Monitoring    BarCompare (drift)    /api/drift items[].values verdict and *_signal: the word, and `n` (rows in the window); THIS PAGE only
 *                                      (the chart says so, with the answer's total); a signal with no `n` (quality) is listed, not drawn
 *                                      -> the bar is `n`, never the size of a drift; a row with no report is counted, not drawn.
 *                (feedback, review)    counts and ratios of a table with no series: no chart.
 *  Ledger        Meter (budget)        /api/ledger/budget items[]            (as on Overview)
 *                BarCompare (jobs)     /api/ledger/jobs aggregates[].values  (as on Overview)
 *  Development   BarCompare            /api/development items[] trials (experiment loops), fixes (development loops)
 *                                      -> a counter that does not apply to a kind is not drawn for it (the table says not measured).
 *  Loop detail   BarCompare            /api/development/{loop} summary.trials -> not measured: a gap with its reason. Fixes are a
 *  (Y34)                               development loop's counter: none here. The dev values of the proposals are a table, NOT a
 *                                      trend (different parameters, no series of one quantity): the screen says so
 *                                      (NO_CHART_FOR.LoopDetail).
 *                TrendLine (optimistic) /api/development/{loop} search.trials (the same card as the Search screen); fewer than
 *                                      2 trials with a value: not a trend. A loop without a search, or whose record is
 *                                      incomplete or unreadable, has no search card and says why.
 *  Inference jobs BarCompare           /api/async-jobs status_counts[] status, count
 *                                      -> an absent or unreadable store: the frame says so (it is not an empty list).
 *  Inference     BarCompare            /api/inference items[].values inference_latency_p50, inference_latency_p95 (ms), with the n of ok attempts:
 *                                      the latency covers answered (status ok) requests only, and this page only; both are said
 *                BarCompare (Y36)      /api/inference/by-candidate, /by-release, /by-backend items[] latency_p50, latency_p95 (ms),
 *                                      each with the n of successful responses, and ok_responses beside the chart; this page only
 *                                      -> a group with no measured latency has no chart; none at all: the "No data" frame; a store
 *                                         that is not read: no frame at all, it is said to be not read.
 *                (job results,         /api/inference/job-summary and /explanations are counts and state words with no series: no
 *                 explanations)        chart; the screen says so (NO_CHART_FOR.Inference).
 *  Operations, Permit detail, Job detail: no chart (operations and single values; nothing to compare).
 *  Quick, Quick run (Y31): no chart. A list of runs with single values, and one run with single numbers and counts: no series is
 *                                      in /api/quick or /api/quick/{run}. The report's own figures are PNG files the console does not
 *                                      read; the screens say so (NOT_CHARTED.Quick, NOT_CHARTED.QuickDetail).
 *  Tracking, MLflow experiment, MLflow run (Y32): no chart. Lists of experiments, runs and registry versions, and one run's
 *                                      latest metric values; the recorded points of a metric with two or more are a table in step
 *                                      order (most metrics hold one point); the screens say so (NOT_CHARTED.Tracking,
 *                                      NOT_CHARTED.TrackingExperiment, NOT_CHARTED.TrackingRun).
 *  Evaluations, Evaluation detail (Y33): no chart. Published reports and intake rows, and one report's recorded values with their
 *                                      intervals: different cases, metrics and units, and no series; the screens list them in tables and say
 *                                      so (NOT_CHARTED.Evaluations, NOT_CHARTED.EvaluationDetail). The candidate screen lists the dev
 *                                      metrics recorded for its tracking run as a table too (not a chart; NO_CHART_FOR.CandidateDetail).
 *  Data & Reports (Y35): no chart. Manifests, cards and the steps of case runs: recorded words, counts of different datasets and
 *                                      one value per step (/api/data/manifests, /api/data/cards, /api/data/runs); the screen says so
 *                                      (NOT_CHARTED.DataReports).
 *  Activity (Y37): no chart. A time series of single runs of different kinds (/api/activity) and counts of different stores,
 *                                      with no measured quantity to draw over time; the screen says so (NOT_CHARTED.Activity).
 *
 * A screen, or a part of a screen, that has no chart SAYS so on the screen (S3), in the words of `NOT_CHARTED` and `NO_CHART_FOR`
 * below (`NotChartedNote` reads them: one source, so what the screen says cannot drift from this inventory).
 *
 * Every chart has its table twin (the toggle of `ChartFrame`), the numbers of the SAME answer the screen's table
 * shows, one chip beside its title, and its caps are said in words. `PLACEMENT` below is the machine form: a Python test
 * compares it with the views, and a Vitest file renders every placed screen from fixtures and from answers recorded
 * from the real backend.
 */

import type { MessageKey } from "../i18n";

/** The chart components of `charts/` a screen can use. */
export type ChartKind = "BarCompare" | "BlueGreenDiagram" | "LineageGraph" | "Meter" | "StageFlow" | "StateTimeline" | "TrendLine";

export interface Placement {
  /** the screens this chart is drawn on, by the name of their view component (`routes.tsx` says where each is) */
  readonly screens: readonly string[];
  /** the file of `console/src` that renders the placed component */
  readonly view: string;
  /** the component of `charts/placed/` (or the chart itself) that the view renders */
  readonly component: string;
  readonly chart: ChartKind;
  /** the value of `data-placed` that marks the chart's wrapper in the page */
  readonly marker: string;
  /** the API fields the chart draws */
  readonly fields: readonly string[];
  /** what the chart shows when the field is missing (never a made-up value) */
  readonly missing: string;
}

function p(
  screens: readonly string[],
  view: string,
  component: string,
  chart: ChartKind,
  marker: string,
  fields: readonly string[],
  missing: string,
): Placement {
  return { screens, view, component, chart, marker, fields, missing };
}

export const PLACEMENT: readonly Placement[] = [
  p(["Overview"], "views/Overview.tsx", "BudgetMeter", "Meter", "budget-meter", ["/api/ledger/budget items[].values committed,limit"], "a row without a committed value is counted and not drawn; a missing limit is a hatched gap; no row: No data frame"),
  p(["Overview"], "views/Overview.tsx", "JobStateBars", "BarCompare", "job-states", ["/api/overview jobs[].values waiting,running,succeeded,failed,lost"], "a state the row lacks is a gap not_recorded; no row: the screen sentence"),
  p(["Cases"], "views/Cases.tsx", "CasesChart", "BarCompare", "cases-candidates", ["/api/cases items[].candidate_count"], "a count not measured is a gap with its reason"),
  p(["CaseDetail"], "views/CaseDetail.tsx", "StageFlowOf", "StageFlow", "case-stages", ["/api/cases/{case} workflows[0].stages[].status,wall_seconds"], "no workflow: No data frame; unreadable list: a notice and no chart"),
  p(["CandidateDetail"], "views/CandidateDetail.tsx", "CandidateLineage", "LineageGraph", "candidate-lineage", ["/api/candidates/{digest} item.case,item.model_id,item.candidate,permits[],releases[]"], "unreadable permits or releases: a notice and no node for them"),
  p(["Releases"], "views/Releases.tsx", "RouteDiagrams", "BlueGreenDiagram", "route-diagrams", ["/api/releases routes[] role,release_id,candidate,upstream,route_generation"], "a case with no route is named and not drawn; weights and the A/B allocation say not recorded"),
  p(["ReleaseDetail"], "views/ReleaseDetail.tsx", "RouteDiagrams", "BlueGreenDiagram", "route-diagrams", ["/api/releases/{release} routes[]"], "as on Release"),
  p(["ReleaseDetail"], "views/ReleaseDetail.tsx", "ReleaseTimeline", "StateTimeline", "release-timeline", ["/api/releases/{release} operations[] state,started_at,kind"], "unreadable or none: the frame says so"),
  p(["Pipelines", "WorkflowDetail"], "views/Pipelines.tsx", "StageFlowOf", "StageFlow", "stage-flow", ["/api/pipelines items[].stages[].status,wall_seconds"], "a time not measured is a hatched gap; no stage: No data frame"),
  p(["Search", "ExperimentDetail", "LoopDetail"], "views/Search.tsx", "TrialsTrend", "TrendLine", "trial-trend", ["/api/tuning items[].trials[].study_trial,dev_value,decision,status"], "a trial without a value breaks the line; fewer than 2 values: not a trend, nothing connected; no trial: No data frame"),
  p(["ExperimentDetail"], "views/ExperimentDetail.tsx", "LoopsTimeline", "StateTimeline", "loops-timeline", ["/api/experiments/{request} loops[].status,updated_at,stop_reason"], "no loop: the screen sentence replaces it"),
  p(["Monitoring"], "views/Monitoring.tsx", "DriftEvidence", "BarCompare", "drift-evidence", ["/api/drift items[].values verdict,*_signal (word and n)"], "a row with no report is counted and not drawn; no report: No data frame"),
  p(["Ledger"], "views/Ledger.tsx", "BudgetMeter", "Meter", "budget-meter", ["/api/ledger/budget items[].values committed,limit"], "as on Overview"),
  p(["Ledger"], "views/Ledger.tsx", "JobStateBars", "BarCompare", "job-states", ["/api/ledger/jobs aggregates[].values waiting,running,succeeded,failed,lost"], "as on Overview"),
  p(["Development"], "views/Development.tsx", "LoopCounters", "BarCompare", "loop-counters", ["/api/development items[].trials,fixes"], "a counter that does not apply to a kind is not drawn for it; none of a kind: No data frame"),
  p(["LoopDetail"], "views/LoopDetail.tsx", "LoopTrials", "BarCompare", "loop-trials", ["/api/development/{loop} summary.trials"], "a number of trials that was not measured is a gap with its reason"),
  p(["AsyncJobs"], "views/AsyncJobs.tsx", "AsyncStatusBars", "BarCompare", "async-status", ["/api/async-jobs status_counts[].status,count"], "an absent or unreadable store: No data frame that says which"),
  p(["Inference"], "views/Inference.tsx", "InferenceLatency", "BarCompare", "inference-latency", ["/api/inference items[].values inference_latency_p50,inference_latency_p95"], "a latency not measured is a gap; no row with a latency: No data frame"),
  p(["Inference"], "views/Inference.tsx", "InferenceGroupLatency", "BarCompare", "inference-group-latency", ["/api/inference/by-candidate items[].latency_p50,latency_p95,ok_responses", "/api/inference/by-release items[].latency_p50,latency_p95,ok_responses", "/api/inference/by-backend items[].latency_p50,latency_p95,ok_responses"], "a group with no measured latency has no chart; none: No data frame; a store that is not read: no frame, said to be not read"),
];

/**
 * Parts of a screen that has charts elsewhere, where there is no series to chart, and why (the screen says it in these words).
 * The key is the view component of the screen; a test renders each screen and finds the words. The value is the message of the
 * catalog that holds the sentence (`charts.no_chart_for.*`): the screen translates it, so the words follow the language.
 */
export const NO_CHART_FOR: Readonly<Record<string, MessageKey>> = {
  Cases: "charts.no_chart_for.cases",
  Overview: "charts.no_chart_for.overview",
  Development: "charts.no_chart_for.development",
  CandidateDetail: "charts.no_chart_for.candidate_detail",
  LoopDetail: "charts.no_chart_for.loop_detail",
  Inference: "charts.no_chart_for.inference",
};

/** Screens (by the name of their view component) that have no chart, and why (a test checks that none of their views draws one). The value is the message of the sentence (`charts.not_charted.*`). */
export const NOT_CHARTED: Readonly<Record<string, MessageKey>> = {
  Candidates: "charts.not_charted.candidates",
  Operations: "charts.not_charted.operations",
  PermitDetail: "charts.not_charted.permit_detail",
  JobDetail: "charts.not_charted.job_detail",
  Quick: "charts.not_charted.quick",
  QuickDetail: "charts.not_charted.quick_detail",
  Tracking: "charts.not_charted.tracking",
  TrackingExperiment: "charts.not_charted.tracking_experiment",
  TrackingRun: "charts.not_charted.tracking_run",
  Evaluations: "charts.not_charted.evaluations",
  EvaluationDetail: "charts.not_charted.evaluation_detail",
  DataReports: "charts.not_charted.data_reports",
  Activity: "charts.not_charted.activity",
};
