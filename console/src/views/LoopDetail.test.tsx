import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import * as fx from "../testFixtures";
import type { ScreenState } from "../testFixtures";
import type { loopDetail as english } from "../i18n/messages/en/views/LoopDetail";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import {
  LOOP_A,
  LOOP_B,
  REQUEST_A,
  WORKFLOW_ID,
  damagedLoopDetail,
  damagedSearches,
  linkWorld,
  loopDetail,
  loopHypothesis,
  loopIteration,
  measured,
  notMeasured,
  readRoutes,
  search,
} from "../testFixtures";

type Over = Parameters<typeof loopDetail>[1];
const world = (over: Over = {}) => ({
  ...readRoutes(),
  ...linkWorld(),
  [`GET /api/development/${LOOP_A}`]: () => json(200, loopDetail(LOOP_A, over)),
});

function open(path = `/development/${LOOP_A}`, over = {}) {
  const { fetch, calls } = scriptedFetch({ ...readRoutes(), ...linkWorld(), ...over });
  renderApp(createApiClient(fetch), path);
  return calls;
}
const ready = () => screen.findByRole("heading", { name: "Proposals and results" });
const main = () => screen.getByLabelText("View");
const proposal = (n: number) => main().querySelector(`article[data-proposal='${String(n)}']`) as HTMLElement;
const fact = (inside: Element, metric: string) => inside.querySelector(`[data-metric='${metric}']`);

describe("LoopDetail", () => {
  it("shows per proposal what became of it, its dev values (optimistic) and why the loop stopped", async () => {
    const calls = open();
    await ready();
    expect(calls.map((c) => c.url)).toContain(`/api/development/${LOOP_A}`);
    expect(main().querySelector("[data-testid='optimism-notice']")?.textContent).toContain("optimistic");
    const facts = main().querySelector("[data-loop-facts]") as HTMLElement;
    expect(facts.querySelector("[data-stop-reason]")?.textContent).toBe("trial cap");
    expect(facts.querySelector("[data-outcome='candidate_frozen']")?.textContent).toContain("dev evidence only");
    expect(facts.querySelector(`a[data-resource-kind='experiment'][data-resource-id='${REQUEST_A}']`)).not.toBeNull();
    expect(facts.querySelector("a[data-resource-kind='case']")?.getAttribute("href")).toBe("/cases/forecast_demo");
    expect([...main().querySelectorAll("article[data-proposal]")].map((a) => a.getAttribute("data-progress"))).toEqual([
      "refused",
      "range_admitted",
      "kept",
      "proposer_stop",
    ]);
    expect(proposal(0).querySelector("[data-refusals]")?.textContent).toContain("out_of_range");
    expect(proposal(0).querySelector("[data-claim-differs]")).not.toBeNull();
    // a proposal with no trial has no value at all: never a 0
    expect(proposal(0).querySelector("[data-loop-values]")).toBeNull();
    expect(proposal(0).querySelector("[data-no-values='no_trial']")?.textContent).toContain("No trial is recorded");
    const values = proposal(2).querySelector("[data-loop-values]") as HTMLElement;
    expect(fact(values, "loop_dev_value")?.querySelector(".measure-value")?.textContent).toBe("40.123 dev metric");
    expect(values.textContent).toContain("optimistic");
    expect(proposal(2).querySelector("[data-verdict='refuted']")?.textContent).toContain("refuted");
    expect(proposal(2).querySelector(`a[data-resource-kind='workflow'][data-resource-id='${WORKFLOW_ID}']`)).not.toBeNull();
  });

  it("never shows the words of a hypothesis: markers and lengths, and a withheld value without the value", async () => {
    // words the answer must not carry are not rendered even if an answer carried them in a field the screen does not know
    const planted = { ...loopHypothesis(), observation: "CANARY-OBSERVATION", change: "CANARY-CHANGE" };
    open(`/development/${LOOP_A}`, {
      [`GET /api/development/${LOOP_A}`]: () => json(200, loopDetail(LOOP_A, { iterations: [loopIteration({ hypothesis: planted })] })),
    });
    await ready();
    expect(document.body.textContent).not.toContain("CANARY");
    const attributes = [...document.body.querySelectorAll("*")].flatMap((el) => [...el.attributes].map((a) => a.value));
    expect(attributes.join(" ")).not.toContain("CANARY");
    const rows = [...proposal(0).querySelectorAll("table[data-loop-sentences] tbody tr")];
    expect(rows.map((r) => r.getAttribute("data-sentence"))).toEqual(["observation", "change", "mechanism", "refute_if"]);
    expect(rows[0]?.textContent).toContain("text-sha256:aaaaaaaaaaaaaaaa");
    expect(rows[0]?.textContent).toContain("42");
    const params = [...proposal(0).querySelectorAll("table[data-loop-params] tbody tr")];
    expect(params[0]?.textContent).toContain("train.hgb.max_iter");
    expect(params[0]?.textContent).toContain("250");
    expect(params[1]?.querySelector("[data-withheld='not_tunable']")?.textContent).toBe("withheld: not a tunable parameter of this case");
    expect(main().querySelector("[data-sentences-note]")?.textContent).toContain("not shown");
  });

  it("shows the search with the rules of the Search screen: the trials, their trend, marked optimistic", async () => {
    open();
    await ready();
    const card = main().querySelector(`article[data-search='${LOOP_A}']`) as HTMLElement;
    expect(card.querySelector("table[data-trials]")).not.toBeNull();
    const trend = card.querySelector("[data-placed='trial-trend'] figure.chart") as HTMLElement;
    expect(trend.querySelector("[data-optimistic-tag]")).not.toBeNull();
    expect(card.textContent).toContain("best dev value (optimistic)");
    expect(main().querySelector("[data-withheld-values]")?.textContent).toContain("0");
  });

  it("fewer than two trials with a value is not a trend: nothing is connected", async () => {
    const s = search({ loop_id: LOOP_A });
    const one = search({ loop_id: LOOP_A, trials: s.trials.slice(0, 2) });
    open(`/development/${LOOP_A}`, { [`GET /api/development/${LOOP_A}`]: () => json(200, loopDetail(LOOP_A, { search: one })) });
    await ready();
    const trend = main().querySelector("[data-placed='trial-trend']") as HTMLElement;
    expect(trend.querySelector("[data-line-run]")).toBeNull();
    expect(trend.textContent).toContain("not a trend");
  });

  it("a partly unreadable loop says what is not read, refused or unknown, and shows no 0 for it", async () => {
    open(`/development/${LOOP_B}`);
    await ready();
    expect(main().querySelector("[data-events-truncated]")).not.toBeNull();
    expect(main().querySelector("[data-time-refused]")).not.toBeNull();
    expect(main().querySelector("[data-stop-state='unreadable']")?.textContent).toContain("cannot be read");
    expect(main().textContent).not.toContain("not stopped in the record");
    const counts = main().querySelector("[data-loop-counts]") as HTMLElement;
    expect(fact(counts, "trials")?.getAttribute("data-state")).toBe("refused");
    expect(fact(counts, "iteration_count")?.getAttribute("data-state")).toBe("not_measured");
    expect(fact(counts, "iteration_count")?.querySelector(".measure-value")).toBeNull();
    expect(main().querySelector("[data-not-listed='150']")?.textContent).toContain("150 earlier proposals");
    expect(main().querySelector("[data-outcome='unreadable']")?.textContent).toContain("cannot be read");
    // what could not be read is said to be unknown, never "no difference", "0 points" or "open"
    expect(proposal(151).querySelector("[data-claim-differs='unknown']")).not.toBeNull();
    expect(proposal(154).querySelector("[data-range-points='unknown']")?.textContent).toContain("not known");
    expect(proposal(151).querySelector("[data-no-values='unknown']")?.textContent).toContain("cannot be read");
    expect(proposal(153).querySelector("[data-progress-text]")?.textContent).toContain("no outcome is recorded");
    // a workflow the ledger does not hold is text with the reason, never a link
    expect(proposal(153).querySelector("a[data-resource-kind='workflow']")).toBeNull();
    expect(proposal(153).textContent).toContain("the ledger holds no events of this workflow");
    expect(main().querySelector("[data-search-state='incomplete']")?.textContent).toContain("not summarised");
    expect(main().querySelector("table[data-trials]")).toBeNull();
    // what cannot be read is said so: the settings of the first event, the best trial, a time, a part of a hypothesis
    const facts = main().querySelector("[data-loop-facts]") as HTMLElement;
    expect(facts.querySelectorAll("[data-cannot-read]").length).toBeGreaterThanOrEqual(5);
    expect(facts.textContent).not.toContain("not recorded");
    const dropped = proposal(150).querySelector("tr[data-sentence='observation']") as HTMLElement;
    expect(dropped.querySelectorAll("[data-cannot-read]")).toHaveLength(2);
    expect(proposal(150).querySelector("tr[data-sentence='change']")?.textContent).toContain("not recorded");
  });

  it("an empty list of proposals is said only when the count was read", async () => {
    const empty = { iterations: [], search: null, search_state: "not_a_search" as const };
    open(`/development/${LOOP_A}`, {
      [`GET /api/development/${LOOP_A}`]: () => json(200, loopDetail(LOOP_A, { ...empty, iteration_count: measured("iteration_count", 0) })),
    });
    await ready();
    expect(screen.getByText("The loop has recorded no proposal.")).toBeTruthy();
    expect(screen.getByText("This loop does not search parameters.")).toBeTruthy();
  });

  it("with a count that is not measured an empty list is not said to be none", async () => {
    open(`/development/${LOOP_A}`, {
      [`GET /api/development/${LOOP_A}`]: () =>
        json(200, loopDetail(LOOP_A, { iterations: [], iteration_count: notMeasured("iteration_count", "unavailable") })),
    });
    await ready();
    expect(screen.getByText("No proposal could be read; this does not mean the loop has none.")).toBeTruthy();
    expect(screen.queryByText("The loop has recorded no proposal.")).toBeNull();
  });

  it.each([
    ["while loading", () => new Promise<Response>(() => undefined)],
    ["when the console answers 503", () => json(503, { error: "loop_unavailable", reasons: [] })],
    ["when there is no such loop", () => json(404, { error: "not_found", reasons: ["no such loop"] })],
  ])("always shows the optimism notice: %s", async (_name, handler) => {
    open(`/development/${LOOP_A}`, { [`GET /api/development/${LOOP_A}`]: handler });
    await screen.findByRole("heading", { name: "Experiment loop" });
    expect(main().querySelector("[data-testid='optimism-notice']")?.textContent).toContain("optimistic");
  });

  it("a 503 is named as unavailable, and a 404 as not found, with the way back", async () => {
    open(`/development/${LOOP_A}`, { [`GET /api/development/${LOOP_A}`]: () => json(503, { error: "loop_unavailable", reasons: [] }) });
    await waitFor(() => {
      expect(document.querySelector("[role='alert'][data-kind='unavailable']")).not.toBeNull();
    });
    expect(document.querySelector("article[data-proposal]")).toBeNull();
  });

  it("an id that is not an experiment loop is refused before any request", async () => {
    const calls = open("/development/devloop-Y05-1");
    expect((await screen.findByRole("alert")).textContent).toContain("not the shape");
    expect(calls.filter((c) => c.url.startsWith("/api/development/"))).toHaveLength(0);
  });

  it("an answer that does not say its dev values are optimistic, or of another shape, is refused", async () => {
    const answer = loopDetail(LOOP_A) as unknown as Record<string, unknown>;
    open(`/development/${LOOP_A}`, { [`GET /api/development/${LOOP_A}`]: () => json(200, { ...answer, iterations: [{ proposal: 0 }] }) });
    await waitFor(() => {
      expect(document.querySelector("[role='alert']")).not.toBeNull();
    });
    expect(document.querySelector("article[data-proposal]")).toBeNull();
  });
});

// ---- the texts of the view are messages of the catalog, in English and in Japanese ----------------------------
const path = `/development/${LOOP_A}`;
const key = (names: readonly string[]) => names.map((n) => `views.loop_detail.${n}` as keyof typeof english);
const states: readonly ScreenState[] = [
  {
    name: "a loop with its proposals and search",
    routes: world(),
    ready: ["article[data-proposal='3']", "table[data-trials]"],
    expected: [
      ...key([
        "title",
        "trail_development",
        "loop",
        "request",
        "case",
        "model",
        "proposer",
        "primary_metric",
        "state",
        "stop_reason",
        "outcome_label",
        "outcome.candidate_frozen",
        "best_trial",
        "created",
        "updated",
        "unreadable_events",
        "counts.title",
        "counts.proposals",
        "counts.trials",
        "counts.attempts",
        "counts.stagnation",
        "counts.resumes",
        "counts.fixes",
        "start.title",
        "values.hint",
        "values.metric",
        "values.dev_value",
        "values.dev_lower",
        "values.dev_upper",
        "values.row_count",
        "values.incumbent",
        "values.delta",
        "values.delta_lower",
        "values.delta_upper",
        "values.threshold",
        "proposals.title",
        "proposals.sentences_note",
        "proposal.progress",
        "proposal.proposer",
        "proposal.refusals",
        "proposal.claim",
        "proposal.claim_differs",
        "proposal.trial",
        "proposal.attempts",
        "proposal.verdict",
        "proposal.range_points",
        "proposal.range_closed",
        "proposal.range",
        "proposal.study_trial",
        "proposal.study_status",
        "proposal.workflow",
        "proposal.no_trial",
        "progress.refused",
        "progress.range_admitted",
        "progress.kept",
        "progress.proposer_stop",
        "verdict.refuted",
        "hypothesis.model",
        "hypothesis.expected",
        "hypothesis.min_effect",
        "hypothesis.scope_paths",
        "params.col_parameter",
        "params.col_setting",
        "ranges.col_bounds",
        "ranges.to",
        "ranges.owner_bound",
        "withheld.not_tunable",
        "sentences.col_part",
        "sentences.col_marker",
        "sentences.col_length",
        "part.observation",
        "part.change",
        "part.mechanism",
        "part.refute_if",
        "part.proposer_note",
        "search.title",
        "search.withheld",
        "search.not_listed",
        "related.request",
      ]),
      ["views.loop_detail.proposal.title", { n: "0" }],
      ["views.loop_detail.proposal.range_of", { n: "1" }],
      ["views.loop_detail.params.caption", { n: "0" }],
      ["views.loop_detail.ranges.caption", { n: "1" }],
      ["views.loop_detail.sentences.caption", { n: "0" }],
      ["views.loop_detail.values.incumbent_trial", { n: "0" }],
    ],
  },
  {
    name: "a loop whose record is partly unreadable",
    path: `/development/${LOOP_B}`,
    routes: { ...world(), [`GET /api/development/${LOOP_B}`]: () => json(200, damagedLoopDetail()) },
    ready: ["article[data-proposal='154']"],
    expected: [
      ...key([
        "stop.unreadable",
        "notice.created_unreadable",
        "notice.truncated",
        "notice.time",
        "start.unreadable",
        "proposal.unreadable",
        "proposal.failure",
        "proposal.workflow_missing",
        "proposal.values_unknown",
        "proposal.claim_unknown",
        "proposal.range_unknown",
        "proposal.range_openness_unknown",
        "outcome.unreadable",
        "proposal.range_closed",
        "progress.failed",
        "progress.unknown",
        "progress.not_checked",
        "progress.open",
        "hypothesis.not_recorded",
        "hypothesis.unreadable",
        "ranges.choice_sep",
        "withheld.outside_range",
        "withheld.wrong_type",
        "withheld.seed_not_admitted",
        "withheld.case_unknown",
        "withheld.unreadable",
        "cannot_read",
        "search.incomplete",
        "withheld.too_long",
        "values.incumbent_unreadable",
        "params.unreadable",
        "ranges.unreadable",
        "proposal.action_unreadable",
        "invalid",
        "hypothesis.invalid",
        "hypothesis.min_effect_withheld",
      ]).filter((k) => k !== "views.loop_detail.proposal.range_closed"),
      ["views.loop_detail.ranges.choices_count", { count: "18000" }],
      ["views.loop_detail.proposals.not_listed", { count: "150" }],
      ["views.loop_detail.params.more", { count: "3" }],
      ["views.loop_detail.ranges.more", { count: "2" }],
    ],
  },
  {
    name: "the other verdicts, outcomes and an open range",
    routes: world({
      outcome: "incumbent_kept",
      stop_state: "not_stopped",
      iterations: [
        loopIteration({ proposal: 0, verdict: "supported" }),
        loopIteration({ proposal: 2, progress: "range_admitted", range_points: 1, range_closed: false }, false),
        loopIteration({ proposal: 1, progress: "adopted", verdict: "inconclusive" }),
      ],
      start: { ...loopDetail().start, availability: "not_recorded" },
      search: null,
      search_state: "unreadable",
    }),
    ready: ["article[data-proposal='1']"],
    expected: key([
      "stop.not_stopped",
      "outcome.incumbent_kept",
      "start.not_recorded",
      "proposal.range_open",
      "progress.adopted",
      "verdict.supported",
      "verdict.inconclusive",
      "search.unreadable",
    ]),
  },
  {
    name: "no proposal, no search, an outcome for a full acceptance cap",
    routes: world({ iterations: [], iteration_count: measured("iteration_count", 0), outcome: "acceptance_cap", search: null, search_state: "not_a_search" }),
    ready: ["[data-search-state='not_a_search']"],
    expected: key(["proposals.empty", "outcome.acceptance_cap", "search.not_a_search"]),
  },
  {
    name: "nothing read, a test hook, an unknown search",
    routes: world({ iterations: [], iteration_count: notMeasured("iteration_count", "unavailable"), outcome: "test_hook_not_frozen", search: null, search_state: "unknown" }),
    ready: ["[data-search-state='unknown']"],
    expected: key(["proposals.none_read", "outcome.test_hook_not_frozen", "search.unknown"]),
  },
  {
    name: "another outcome",
    routes: world({ outcome: "other" }),
    ready: ["[data-outcome='other']"],
    expected: key(["outcome.other"]),
  },
  {
    name: "a search with damaged, withheld and cut parts",
    routes: world({ search: damagedSearches().items?.[0] ?? null }),
    ready: ["[data-ranges-not-listed]"],
    expected: [
      ...key(["search.withheld_word"]),
      ["views.loop_detail.search.ranges_more", { count: "4" }],
      ["views.loop_detail.search.dimensions_more", { n: "0", count: "3" }],
    ],
  },
  {
    name: "an address that is not a loop",
    path: "/development/abc",
    routes: readRoutes(),
    ready: ["[data-kind='invalid']"],
    expected: key(["not_a_loop"]),
  },
];

fx.describeScreenTexts({
  notRendered: { "views.loop_detail.search.count_unknown": "shown on the Search screen when the number of searches cannot be told; Search.test asserts it" },
  view: "LoopDetail",
  sources: ["src/views/LoopDetail.tsx"],
  prefix: "views.loop_detail.",
  path,
  states,
});

// ---- review findings: a stored fact that cannot be read is said where it would be shown -----------------------

describe("LoopDetail names every stored fact that cannot be read (Y34)", () => {
  const damaged = async () => {
    const { fetch } = scriptedFetch(readRoutes({ [`GET /api/development/${LOOP_B}`]: () => json(200, damagedLoopDetail()) }));
    const view = renderApp(createApiClient(fetch), `/development/${LOOP_B}`);
    await waitFor(() => {
      expect(view.container.querySelector("article[data-proposal='157']")).not.toBeNull();
    });
    return view.container;
  };
  const facts = (root: Element) => {
    const out: Record<string, string> = {};
    for (const term of Array.from(root.querySelectorAll("dt"))) out[term.textContent.trim()] = term.nextElementSibling?.textContent.trim() ?? "";
    return out;
  };

  it("the facts of the loop", async () => {
    const root = await damaged();
    const shown = facts(root.querySelector("[data-loop-facts]") as Element);
    for (const label of ["Case", "Model of the loop", "Proposer", "Outcome", "Best trial"]) {
      const text = Object.entries(shown).find(([name]) => name.startsWith(label))?.[1] ?? "";
      expect(text, label).toContain("cannot be read");
      expect(text, label).not.toContain("not recorded");
    }
  });

  it("the facts of a proposal whose stored fields cannot be read", async () => {
    const root = await damaged();
    const article = root.querySelector("article[data-proposal='155']") as HTMLElement;
    const list = article.querySelector("dl.facts") as Element;
    const shown = facts(list);
    for (const label of ["What became of it", "Proposed by", "Refusal codes", "Hypothesis against the dev interval", "Failure class", "Point of a search range", "Study trial", "Study trial status", "Workflow"]) {
      const text = Object.entries(shown).find(([name]) => name.startsWith(label))?.[1] ?? "";
      expect(text, label).toContain("cannot be read");
    }
    expect(article.querySelector("[data-field='incumbent_trial']")?.textContent).toContain("cannot be read");
    expect(article.querySelector("[data-field='params']")?.textContent).toContain("cannot be read");
    expect(article.querySelector("[data-field='ranges']")?.textContent).toContain("cannot be read");
    const hypothesis = article.querySelector("[data-hypothesis='unreadable'] dl") as Element;
    for (const text of Object.values(facts(hypothesis))) expect(text).not.toContain("not recorded");
  });

  it("a value a hypothesis may not hold is not valid, never unreadable or not recorded", async () => {
    const root = await damaged();
    const article = root.querySelector("article[data-proposal='156']") as HTMLElement;
    const hypothesis = article.querySelector("[data-hypothesis='invalid']") as HTMLElement;
    const shown = facts(hypothesis.querySelector("dl") as Element);
    expect(Object.keys(shown)).toHaveLength(4);
    for (const text of Object.values(shown)) expect(text).toContain("not a valid value; not shown");
    for (const field of ["params", "ranges"]) expect(article.querySelector(`[data-field='${field}']`)?.textContent).toContain("not a valid value");
    expect(article.querySelector("[data-sentence='observation']")?.textContent).toContain("not a valid value");
    expect(article.querySelector("[data-cannot-read]")).toBeNull();
    expect(article.textContent).not.toContain("not recorded");
    const large = root.querySelector("article[data-proposal='157'] [data-withheld='min_effect']");
    expect(large?.textContent).toBe("withheld: beyond what is shown");
  });

  it("how many values are withheld and how many are not listed are two measures", async () => {
    const { fetch } = scriptedFetch(world({ withheld_values: measured("withheld_values", 3), not_listed_values: measured("not_listed_values", 24) }));
    renderApp(createApiClient(fetch), `/development/${LOOP_A}`);
    await ready();
    const root = main();
    expect(root.querySelector("[data-withheld-values] .measure-value")?.textContent).toBe("3");
    expect(root.querySelector("[data-not-listed-values] .measure-value")?.textContent).toBe("24");
  });
});
