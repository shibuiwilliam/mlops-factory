import { fireEvent, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createApiClient, json, QUIET_POLLING, renderApp, scriptedFetch } from "../testing";
import { describeFindings, scanFiles } from "../i18n/scan";
import { englishSentences, japaneseTexts } from "../i18n/mixed";
import { CATALOG_OF, placeholdersOf } from "../i18n/translate";
import { damagedSearches, loops, measured, notMeasured, readRoutes, search, searches } from "../testFixtures";

/** The sentence as the screen shows it in English (written out here, so a change of the message is seen). */
const OPTIMISM_NOTICE =
  "The value chosen by the search is optimistic: it is the best of many dev tries, so it overstates what the " +
  "model will do. It is a dev result, never an acceptance result, and no acceptance (holdout) value is shown here.";

function open(over = {}, path = "/search") {
  const { fetch, calls } = scriptedFetch(readRoutes(over));
  renderApp(createApiClient(fetch), path);
  return calls;
}
const notice = () => screen.getByTestId("optimism-notice");
const card = (id = "exploop-req-forecast-1") => document.querySelector(`[data-search='${id}']`) as HTMLElement;

describe("Search", () => {
  it("always shows the optimism notice: while loading", async () => {
    const { fetch } = scriptedFetch(readRoutes({ "GET /api/tuning": () => new Promise<Response>(() => undefined) }));
    renderApp(createApiClient(fetch), "/search");
    await screen.findByText("Loading the searches…");
    expect(notice().textContent).toBe(OPTIMISM_NOTICE);
    expect(notice().textContent).toContain("optimistic");
  });

  it("always shows the optimism notice: when the console answers 503", async () => {
    open({ "GET /api/tuning": () => json(503, { error: "workflow_view_unavailable", reasons: ["x"] }) });
    await waitFor(() => {
      expect(document.querySelector("[role='alert'][data-kind='unavailable']")).not.toBeNull();
    });
    expect(notice().textContent).toBe(OPTIMISM_NOTICE);
  });

  it("always shows the optimism notice: when no search exists, and with the number of searches", async () => {
    open({ "GET /api/tuning": () => json(200, searches([])) });
    await screen.findByText("No parameter search has been recorded.");
    expect(notice().textContent).toBe(OPTIMISM_NOTICE);
    expect(document.querySelector("[data-search-count] .measure-value")?.textContent).toBe("0");
  });

  it("always shows the optimism notice: when the list cannot be read, the number of searches is not 0", async () => {
    open({ "GET /api/tuning": () => json(200, searches(null)) });
    await screen.findByText("Unreadable: Searches");
    expect(notice().textContent).toBe(OPTIMISM_NOTICE);
    const count = document.querySelector("[data-search-count] [data-metric='search_count']");
    expect(count?.getAttribute("data-state")).toBe("not_measured");
    expect(count?.querySelector(".measure-value")).toBeNull();
    expect(screen.queryByText("No parameter search has been recorded.")).toBeNull();
  });

  it("always shows the optimism notice: with the searches, their number and the trials", async () => {
    open();
    await screen.findByRole("table", { name: /Trials of exploop-req-forecast-1/ });
    expect(notice().textContent).toBe(OPTIMISM_NOTICE);
    expect(document.querySelector("[data-search-count] .measure-value")?.textContent).toBe("1");
    expect(card().querySelector("[data-trial-count] .measure-value")?.textContent).toBe("3");
    expect(screen.getByText("Dev value (optimistic)")).toBeTruthy();
  });

  it("shows the study, the ranges, the trials, the best and adopted trials and the stop reason", async () => {
    open();
    const trials = await screen.findByRole("table", { name: /Trials of exploop-req-forecast-1/ });
    expect(card().querySelector("[data-stop-reason]")?.textContent).toBe("trial cap");
    expect(card().querySelector("[data-study-db]")?.textContent).toContain("present");
    expect(card().querySelector("[data-study-db]")?.textContent).toContain("studies: measured 1");
    const rows = [...trials.querySelectorAll("tbody tr")] as HTMLElement[];
    expect(rows.map((r) => r.getAttribute("data-trial"))).toEqual(["0", "1", "2"]);
    expect(rows[2]?.getAttribute("data-best")).toBe("true");
    expect(rows[2]?.textContent).toContain("best dev value (optimistic)");
    expect(rows[2]?.textContent).toContain("adopted");
    expect(rows[2]?.textContent).toContain("train.hgb.max_iter = 102; train.hgb.loss = poisson");
    expect(rows[2]?.querySelector("[data-metric='dev_objective_value']")?.textContent).toContain("0.64");
    expect(rows[2]?.querySelector("[data-metric='dev_objective_value']")?.textContent).toContain("optimistic after selection");
    expect(card().querySelector("[data-best-value]")?.textContent).toContain("0.64");
    expect(card().querySelector("[data-best-value]")?.textContent).toContain("(trial 2)");
    expect(card().querySelector("[data-adopted-chain]")?.textContent).toContain("trial 3");
    expect(card().querySelector("[data-adopted-chain]")?.textContent).toContain("the incumbent is trial 3");
    const ranges = screen.getByRole("table", { name: /Searched ranges of exploop-req-forecast-1/ });
    expect(ranges.textContent).toContain("50 to 400");
    expect(ranges.textContent).toContain("squared_error, poisson");
    expect(ranges.textContent).toContain("3 of 3");
  });

  it("a trial with no value says why: not measured, never 0", async () => {
    open();
    const trials = await screen.findByRole("table", { name: /Trials of exploop-req-forecast-1/ });
    const failed = trials.querySelector("tr[data-trial='1']") as HTMLElement;
    const value = failed.querySelector("[data-metric='dev_objective_value']");
    expect(value?.getAttribute("data-state")).toBe("not_measured");
    expect(value?.textContent).toContain("not applicable");
    expect(value?.querySelector(".measure-value")).toBeNull();
    expect(failed.textContent).toContain("tell refused");
  });

  it("no acceptance or holdout value is shown, whatever else the answer carries", async () => {
    const sneaky = { ...search(), holdout_value: 0.987654, acceptance_metric: 0.912345 };
    const answer = searches([sneaky]);
    open({ "GET /api/tuning": () => json(200, answer) });
    await screen.findByRole("table", { name: /Trials of exploop-req-forecast-1/ });
    const text = document.body.textContent;
    expect(text).not.toContain("0.987654");
    expect(text).not.toContain("0.912345");
    // the only mention of the word is the sentence that says none is shown
    expect(text.match(/holdout/g)?.length).toBe(1);
    expect(card().textContent).not.toMatch(/holdout/i);
  });

  it("the best trial may be one that is not listed, and a trial with no number is never marked best", async () => {
    const [first, second] = search().trials;
    if (first === undefined || second === undefined) throw new Error("fixture has no trial");
    const nameless = { ...first, study_trial: null, proposal: 7 };
    const many = search({
      trials: [nameless, second],
      trials_truncated: true,
      trial_count: measured("trial_count", 130),
      best_trial: 120,
      best_dev_value: measured("best_dev_value", 0.99, "dev_metric", { n: 120, note: "dev value of a search trial: optimistic after selection, not an acceptance result" }),
    });
    open({ "GET /api/tuning": () => json(200, searches([many])) });
    const trials = await screen.findByRole("table", { name: /Trials of exploop-req-forecast-1/ });
    expect(card().querySelector("[data-best-value]")?.textContent).toContain("(trial 120)");
    expect(card().querySelector("[data-trial-count] .measure-value")?.textContent).toBe("130");
    expect(trials.querySelectorAll("tr[data-best='true']")).toHaveLength(0);
    expect(trials.querySelector("tr[data-trial='not recorded']")?.textContent).toContain("number not recorded");
  });

  it("a nameless trial is not marked best even when the answer has no best trial", async () => {
    const [first] = search().trials;
    if (first === undefined) throw new Error("fixture has no trial");
    const unknown = search({
      trials: [{ ...first, study_trial: null }],
      best_trial: null,
      best_dev_value: notMeasured("best_dev_value", "unknown", "dev_metric"),
    });
    open({ "GET /api/tuning": () => json(200, searches([unknown])) });
    const trials = await screen.findByRole("table", { name: /Trials of exploop-req-forecast-1/ });
    expect(trials.querySelectorAll("tr[data-best='true']")).toHaveLength(0);
    expect(card().querySelector("[data-best-value] [data-metric='best_dev_value']")?.getAttribute("data-state")).toBe("not_measured");
  });

  it("a study database that is too large is said to be not scanned", async () => {
    const big = search({ study: { db: "too_large", refusal: null, studies: notMeasured("studies", "unavailable"), db_trials: notMeasured("db_trials", "unavailable") } });
    open({ "GET /api/tuning": () => json(200, searches([big])) });
    await screen.findByRole("table", { name: /Trials of exploop-req-forecast-1/ });
    expect(card().querySelector("[data-study-db]")?.textContent).toContain("not scanned: larger than the scan limit");
  });

  it("a search with no best trial says it is not recorded, not 0", async () => {
    const none = search({
      trials: [],
      trial_count: measured("trial_count", 0),
      best_trial: null,
      best_dev_value: notMeasured("best_dev_value", "not_recorded", "dev_metric"),
      adopted_chain: [],
      incumbent_trial: null,
      stop_reason: null,
      status: "running",
    });
    open({ "GET /api/tuning": () => json(200, searches([none])) });
    await screen.findByText("No trial was recorded.");
    const best = card().querySelector("[data-best-value] [data-metric='best_dev_value']");
    expect(best?.getAttribute("data-state")).toBe("not_measured");
    expect(card().querySelector("[data-adopted-chain]")?.textContent).toContain("no trial was adopted");
    expect(card().querySelector("[data-stop-reason]")?.textContent).toBe("not stopped");
  });

  it("a refused or missing study database is named", async () => {
    const refusedDb = search({
      study: { db: "refused", refusal: "pickle_in_db", studies: notMeasured("studies", "unreadable"), db_trials: notMeasured("db_trials", "unreadable") },
    });
    open({ "GET /api/tuning": () => json(200, searches([refusedDb])) });
    await screen.findByRole("table", { name: /Trials of exploop-req-forecast-1/ });
    expect(card().querySelector("[data-study-db]")?.textContent).toContain("refused: pickle in db");
    expect(card().querySelector("[data-study-db]")?.getAttribute("data-study-db")).toBe("refused");
  });

  it("a search that cannot be read is marked unreadable and the others are shown", async () => {
    const bad = search({ loop_id: "exploop-bad-1", integrity: "unreadable", status: "unreadable", trials: [], ranges: [] });
    open({ "GET /api/tuning": () => json(200, searches([bad, search()], { refused: measured("refused", 1) })) });
    await screen.findByRole("table", { name: /Trials of exploop-req-forecast-1/ });
    expect(card("exploop-bad-1").textContent).toContain("Unreadable");
    expect(card("exploop-bad-1").querySelector("table")).toBeNull();
    expect(document.querySelector("[data-refused-count]")?.textContent).toContain("1");
  });

  it("says when only the first trials are listed", async () => {
    open({ "GET /api/tuning": () => json(200, searches([search({ trials_truncated: true })])) });
    await screen.findByRole("table", { name: /Trials of exploop-req-forecast-1/ });
    expect(card().textContent).toContain("only the first trials are listed");
  });

  it("pager: the next page is asked for and the case filter is in the request", async () => {
    const calls = open({ "GET /api/tuning": () => json(200, { ...searches([search()]), total: measured("total", 120), limit: 50 }) });
    await screen.findByRole("table", { name: /Trials of exploop-req-forecast-1/ });
    fireEvent.click(screen.getByRole("navigation", { name: "Searches pages" }).querySelectorAll("button")[1] as HTMLButtonElement);
    await waitFor(() => {
      expect(calls.map((c) => c.url)).toContain("/api/tuning?limit=50&offset=50");
    });
    fireEvent.change(screen.getByLabelText("Case"), { target: { value: "forecast_demo" } });
    await waitFor(() => {
      expect(calls.map((c) => c.url)).toContain("/api/tuning?limit=50&offset=0&case=forecast_demo");
    });
  });

  it("hostile strings in a trial are text", async () => {
    const evil = "<script>alert(1)</script>";
    const [first] = search().trials;
    if (first === undefined) throw new Error("fixture has no trial");
    const hostile = search({ trials: [{ ...first, params: [{ path: evil, setting: evil }] }] });
    open({ "GET /api/tuning": () => json(200, searches([hostile])) });
    await screen.findByRole("table", { name: /Trials of exploop-req-forecast-1/ });
    expect(screen.getByLabelText("View").querySelector("script")).toBeNull();
    expect(screen.getByLabelText("View").textContent).toContain(`${evil} = ${evil}`);
  });

  it("an answer that says its dev values are not optimistic is refused", async () => {
    const lie = { ...search(), dev_values_optimistic: false };
    open({ "GET /api/tuning": () => json(200, searches([lie as never])) });
    await waitFor(() => {
      expect(document.querySelector("[role='alert'][data-kind='unexpected']")).not.toBeNull();
    });
    expect(notice().textContent).toBe(OPTIMISM_NOTICE);
    expect(document.querySelector("[data-search]")).toBeNull();
    expect(loops()).toBeTruthy();
  });
});

// ---------------------------------------------------------------------------------------------- Y29: both languages

type Language = "en" | "ja";

/** A full search (ranges, trials, a failed trial with a reason, a stopped study that is too large), a bare one (nothing stopped, nothing adopted) and an unreadable one. */
function answer() {
  const full = search({
    trials_truncated: true,
    adopted_chain: [1, 3],
    study: { db: "too_large", refusal: "corrupt_db", studies: measured("studies", 1), db_trials: measured("db_trials", 3) },
  });
  const bare = search({
    loop_id: "exploop-req-forecast-2",
    stop_reason: null,
    best_trial: null,
    incumbent_trial: null,
    adopted_chain: [],
    ranges: [],
    trials: [],
    sampler: null,
    seed: null,
  });
  const unreadable = search({ loop_id: "exploop-req-forecast-3", integrity: "unreadable", status: "unreadable" });
  return searches([full, bare, unreadable]);
}

function render(locale: Language, over = {}, path = "/search") {
  const { fetch } = scriptedFetch(readRoutes({ "GET /api/tuning": () => json(200, answer()), ...over }));
  return renderApp(createApiClient(fetch), path, QUIET_POLLING, { locale });
}
const message = (language: Language, key: string): string => CATALOG_OF[language][key] ?? `MISSING ${key}`;
/** The answer is on the screen: the trials of the first search are listed. */
const ready = (container: Element) =>
  waitFor(() => {
    expect(container.querySelector("table[data-trials]")).not.toBeNull();
  });
const englishOnlyTexts = () =>
  Object.keys(CATALOG_OF.en)
    .filter((k) => k.startsWith("views.search."))
    .filter((k) => placeholdersOf(message("en", k)).length === 0 && message("en", k).split(" ").length >= 3 && message("ja", k) !== message("en", k))
    .map((k) => message("en", k));

/** What the screen itself writes in this state (the keys of this view that it shows). */
const SHOWN = [
  "views.search.optimistic_notice",
  "views.search.case",
  "views.search.all_cases",
  "views.search.count",
  "views.search.refused",
  "views.search.ranges.none",
  "views.search.ranges.col_points",
  "views.search.trials.none",
  "views.search.trials.col_dev_value",
  "views.search.trials.col_marks",
  "views.search.trials.flag_best",
  "views.search.trials.flag_adopted",
  "views.search.card.unreadable",
  "views.search.card.status_basis_value",
  "views.search.card.stopped_because",
  "views.search.card.not_stopped",
  "views.search.card.trials_truncated",
  "views.search.card.best_value",
  "views.search.card.adopted_chain",
  "views.search.card.none_adopted",
  "views.search.card.study_not_scanned",
  "views.search.card.study_refused",
  "views.search.card.study_studies",
  "views.search.card.study_trials",
];

describe("Search in both languages (Y29)", () => {
  it("English: the existing texts, and no Japanese in the view", async () => {
    const { container } = render("en");
    await ready(container);
    for (const key of SHOWN) expect(container.textContent).toContain(message("en", key));
    expect(screen.getByRole("heading", { name: "Parameter search" })).toBeTruthy();
    expect(container.textContent).toContain("Searched ranges of exploop-req-forecast-1");
    expect(container.textContent).toContain("; the incumbent is trial 3");
    expect(container.textContent).toContain("trial 1 then trial 3");
    expect(container.textContent).toContain("proposal 0 (closed)");
    expect(container.textContent).toContain("(loop trial 1)");
    expect(japaneseTexts(container.querySelector("main") as HTMLElement)).toEqual([]);
  });

  it("Japanese: the view's own texts are Japanese and none of its English texts is left", async () => {
    const { container } = render("ja");
    await ready(container);
    for (const key of SHOWN) expect(container.textContent).toContain(message("ja", key));
    expect(screen.getByRole("heading", { name: "パラメータ探索" })).toBeTruthy();
    expect(container.textContent).toContain("exploop-req-forecast-1 の探索範囲");
    expect(container.textContent).toContain("。現時点の最良は試行 3 です");
    expect(container.textContent).toContain("試行 1 → 試行 3");
    expect(container.textContent).toContain("提案 0（終了）");
    for (const english of englishOnlyTexts()) expect(container.textContent).not.toContain(english);
  });

  it("the notice about optimistic values is in Japanese too, whatever the answer is (loading, failed, empty)", async () => {
    const notice = message("ja", "views.search.optimistic_notice");
    const loading = render("ja", { "GET /api/tuning": () => new Promise<Response>(() => undefined) });
    expect(loading.container.querySelector("[data-testid='optimism-notice']")?.textContent).toBe(notice);
    expect(loading.container.textContent).toContain(message("ja", "views.search.loading"));
    loading.unmount();
    const empty = render("ja", { "GET /api/tuning": () => json(200, searches([])) });
    await waitFor(() => {
      expect(empty.container.querySelector("[data-empty]")?.textContent).toBe(message("ja", "views.search.empty"));
    });
    expect(empty.container.querySelector("[data-testid='optimism-notice']")?.textContent).toBe(notice);
    empty.unmount();
    const failed = render("ja", { "GET /api/tuning": () => json(503, { error: "searches_unavailable", reasons: [] }) });
    await waitFor(() => {
      expect(failed.container.querySelector("[role='alert']")).not.toBeNull();
    });
    expect(failed.container.querySelector("[data-testid='optimism-notice']")?.textContent).toBe(notice);
  });

  it("the values are the same in both languages: loop ids, trial numbers, parameter paths, settings, decisions", async () => {
    const values = async (locale: Language) => {
      const { container, unmount } = render(locale);
      await ready(container);
      const seen = {
        cards: Array.from(container.querySelectorAll("article[data-search]")).map((c) => c.getAttribute("data-search")),
        trials: Array.from(container.querySelectorAll("tr[data-trial]")).map((r) => `${r.getAttribute("data-trial")}:${r.getAttribute("data-best")}:${r.getAttribute("data-decision")}`),
        params: Array.from(container.querySelectorAll("[data-param]")).map((p) => p.getAttribute("data-param")),
        paramTexts: Array.from(container.querySelectorAll("[data-param]")).map((p) => p.textContent),
        ranges: Array.from(container.querySelectorAll("table[data-ranges] tbody tr")).map((r) => Array.from(r.querySelectorAll("td")).slice(0, 2).map((c) => c.textContent)),
        links: Array.from(container.querySelectorAll("a[data-resource-kind]")).map((a) => (a.getAttribute("href") ?? "").replace(/[?&]lang=ja/, "")),
        stopReason: container.querySelector("[data-stop-reason]")?.textContent,
        trialCount: container.querySelector("[data-trial-count]")?.getAttribute("data-trial-count"),
      };
      unmount();
      return seen;
    };
    const en = await values("en");
    const ja = await values("ja");
    expect(en.cards).toHaveLength(3);
    expect(en.trials).toEqual(["0:false:kept", "1:false:none", "2:true:adopted"]);
    expect(en.paramTexts[0]).toBe("train.hgb.max_iter = 100");
    expect(en.stopReason).toBe("trial cap");
    expect(ja).toEqual(en);
  });

  // EXPECTED TO HOLD ONLY AFTER Y25 (components), Y26 (the other views) and Y30 (charts) are done: this view puts shared
  // components (the column heads, facts, status badges, the pager, the sources, the trials chart) on the screen, so an
  // English sentence from one of them shows here until those tasks have moved their texts. It is the whole-screen check
  // of ADR-0074 decision 2 (c); the orchestrator runs it at verify time, after all of them finished. Not skipped.
  it("Japanese: the whole screen has no English sentence outside an identifier", async () => {
    const { container } = render("ja");
    await ready(container);
    expect(englishSentences(container)).toEqual([]);
  });
});

describe("Search texts are in the catalog (Y29)", () => {
  it("no text is written into the source", () => {
    expect(describeFindings(scanFiles(["src/views/Search.tsx"]))).toBe("");
  });

  it("English and Japanese have the same keys and the same placeholders", () => {
    const keys = (language: Language) => Object.keys(CATALOG_OF[language]).filter((k) => k.startsWith("views.search.")).sort();
    expect(keys("en").length).toBeGreaterThan(50);
    expect(keys("ja")).toEqual(keys("en"));
    for (const key of keys("en")) expect([...placeholdersOf(message("ja", key))].sort()).toEqual([...placeholdersOf(message("en", key))].sort());
  });
});

// ---- Y34: what a search card cannot read, withholds or leaves out is said, never shown as absent --------------

const Y34_MESSAGES: readonly (readonly [string, Record<string, string>?])[] = [
  ["views.loop_detail.cannot_read"],
  ["views.loop_detail.search.withheld_word"],
  ["views.loop_detail.withheld.not_tunable"],
  ["views.loop_detail.withheld.outside_range"],
  ["views.loop_detail.withheld.wrong_type"],
  ["views.loop_detail.withheld.seed_not_admitted"],
  ["views.loop_detail.withheld.unreadable"],
  ["views.loop_detail.withheld.case_unknown"],
  ["views.loop_detail.withheld.too_long"],
  ["views.loop_detail.params.more", { count: "2" }],
  ["views.loop_detail.ranges.choices_count", { count: "18000" }],
  ["views.loop_detail.search.ranges_more", { count: "4" }],
  ["views.loop_detail.search.dimensions_more", { n: "0", count: "3" }],
  ["views.search.not_recorded"],
];

describe("Search says what it cannot read, withholds or leaves out (Y34)", () => {
  const filled = (language: Language, key: string, values: Record<string, string> = {}) =>
    Object.entries(values).reduce((text, [name, value]) => text.replaceAll(`{${name}}`, value), message(language, key));

  for (const language of ["en", "ja"] as const) {
    it(`${language}: every damaged, withheld and cut part is said`, async () => {
      const { container } = render(language, { "GET /api/tuning": () => json(200, damagedSearches()) });
      await ready(container);
      for (const [key, values] of Y34_MESSAGES) expect(container.textContent, key).toContain(filled(language, key, values));
    });
  }

  it("a case and a direction that cannot be read are said, not shown as not recorded", async () => {
    const damaged = search({ case: null, direction: null, unreadable_fields: ["case", "direction"] });
    const { container } = render("en", { "GET /api/tuning": () => json(200, searches([damaged])) });
    await ready(container);
    const shown = card("exploop-req-forecast-1");
    const term = Array.from(shown.querySelectorAll("dt")).find((d) => d.textContent.startsWith("Case"));
    expect(term?.nextElementSibling?.textContent).toBe("cannot be read");
    expect(shown.querySelector("[data-sampler]")?.textContent).toBe("tpe, seed 0, cannot be read");
  });

  it("an unreadable decision leaves the adopted trials and the incumbent unknown, never none", async () => {
    const { container } = render("en", { "GET /api/tuning": () => json(200, damagedSearches()) });
    await ready(container);
    const damaged = card("exploop-req-forecast-1");
    expect(damaged.querySelector("[data-adopted-chain]")?.textContent).toBe("cannot be read");
    expect(damaged.querySelector("tr[data-trial='2'] td:nth-of-type(4)")?.textContent).toBe("cannot be read");
  });

  it("a loop of which it cannot be told whether it searches is said so", async () => {
    const { container } = render("en", { "GET /api/tuning": () => json(200, damagedSearches()) });
    await ready(container);
    const unsure = card("exploop-req-forecast-3");
    expect(unsure.querySelector("[data-searched='unknown']")?.textContent).toBe("Whether this loop searches parameters cannot be read.");
  });

  it("with a number of searches that cannot be told, an empty list is not said to hold none", async () => {
    const answer = searches([], { search_count: notMeasured("search_count", "unreadable") });
    const { container } = render("en", { "GET /api/tuning": () => json(200, answer) });
    await waitFor(() => {
      expect(container.querySelector("[data-count-unknown]")?.textContent).toBe("Whether there is a parameter search cannot be read.");
    });
    expect(container.textContent).not.toContain("No parameter search has been recorded.");
  });

  it("a stop that cannot be read, or is not recorded, is never shown as not stopped", async () => {
    const { container } = render("en", { "GET /api/tuning": () => json(200, damagedSearches()) });
    await ready(container);
    const stop = (id: string) => card(id).querySelector("[data-stop-state]")?.textContent;
    expect(stop("exploop-req-forecast-1")).toBe("cannot be read");
    expect(stop("exploop-req-forecast-2")).toBe("not recorded");
    expect(container.textContent).not.toContain(message("en", "views.search.card.not_stopped"));
  });

  it("an unreadable trial, seed, sampler and range limit are said where the value would be", async () => {
    const { container } = render("en", { "GET /api/tuning": () => json(200, damagedSearches()) });
    await ready(container);
    const damaged = card("exploop-req-forecast-1");
    expect(damaged.querySelector("[data-sampler]")?.textContent).toBe("cannot be read, seed withheld, maximize");
    expect(card("exploop-req-forecast-2").querySelector("[data-sampler]")?.textContent).toContain("seed cannot be read");
    const cells = (trial: string) => Array.from(damaged.querySelectorAll(`tr[data-trial='${trial}'] td`)).map((c) => c.textContent);
    expect(cells("1")[0]).toBe("cannot be read");
    expect(cells("1")[1]).toBe("cannot be read");
    expect(cells("1")[3]).toBe("cannot be read");
    expect(cells("2")[1]).toBe("not recorded");
    expect(cells("0")[1]).toContain("2 more parameters are not listed.");
    const rows = Array.from(damaged.querySelectorAll("table[data-ranges] tbody tr")).map((r) => Array.from(r.querySelectorAll("td")).map((c) => c.textContent));
    expect(rows).toEqual([
      ["train.hgb.loss", "cannot be read", "withheld: it cannot be read", "3 cannot be read"],
      ["train.hgb.class_weight", "choice", "withheld: a list longer than what is listed (18000 choices)", "3 cannot be read"],
    ]);
    expect(damaged.querySelector("[data-dimensions-not-listed]")?.getAttribute("data-dimensions-not-listed")).toBe("3");
    expect(damaged.querySelector("[data-ranges-not-listed]")?.getAttribute("data-ranges-not-listed")).toBe("4");
  });
});
