import { fireEvent, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { OPTIMISM_NOTICE } from "./Search";
import { loops, measured, notMeasured, readRoutes, search, searches } from "../testFixtures";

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
    fireEvent.change(screen.getByLabelText("Case"), { target: { value: "forecast" } });
    await waitFor(() => {
      expect(calls.map((c) => c.url)).toContain("/api/tuning?limit=50&offset=0&case=forecast");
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
