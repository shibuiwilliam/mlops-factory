import { fireEvent, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createApiClient, json, QUIET_POLLING, renderApp, scriptedFetch } from "../testing";
import { describeFindings, scanFiles } from "../i18n/scan";
import { englishSentences, japaneseTexts } from "../i18n/mixed";
import { CATALOG_OF, placeholdersOf } from "../i18n/translate";
import { asyncJob, asyncJobs, batchJob, batchJobs, measured, notMeasured, readRoutes } from "../testFixtures";

function open(over = {}, path = "/async-jobs") {
  const { fetch, calls } = scriptedFetch(readRoutes(over));
  renderApp(createApiClient(fetch), path);
  return calls;
}
const panel = (name: string) => document.querySelector(`[data-panel='${name}']`) as HTMLElement;

describe("AsyncJobs", () => {
  it("lists asynchronous jobs with state, counts and never the idempotency key or anything derived from it", async () => {
    const running = asyncJob({
      job_id: "ij-0000000002-0000000002-000000002",
      status: "running",
      reason: null,
      result_available: false,
      result_bytes: notMeasured("result_bytes", "not_recorded", "bytes"),
      finished_at: null,
      deduplicated_by_client: false,
    });
    const calls = open({ "GET /api/async-jobs": () => json(200, asyncJobs([asyncJob(), running])) });
    const table = await screen.findByRole("table", { name: "Asynchronous inference jobs, newest first" });
    expect(calls.map((c) => c.url)).toContain("/api/async-jobs?limit=50&offset=0");
    const done = table.querySelector("tr[data-job='ij-0000000001-0000000001-000000001']") as HTMLElement;
    expect(done.getAttribute("data-job-status")).toBe("succeeded");
    expect(done.querySelector("[data-metric='record_count'] .measure-value")?.textContent).toBe("3");
    expect(done.textContent).toContain("a result is stored");
    expect(done.querySelector("[data-metric='result_bytes']")?.textContent).toContain("512 bytes");
    expect(done.querySelector("td:nth-child(4)")?.textContent).toBe("yes (the key is not shown)");
    expect(done.textContent).toContain("model version 2");
    const live = table.querySelector("tr[data-job='ij-0000000002-0000000002-000000002']") as HTMLElement;
    expect(live.getAttribute("data-job-status")).toBe("running");
    expect(live.textContent).toContain("no result is stored");
    expect(live.textContent).toContain("finished not recorded");
    expect(live.querySelector("[data-metric='result_bytes']")?.getAttribute("data-state")).toBe("not_measured");
    expect(panel("async-jobs").textContent).toContain("nor anything derived from the key: only whether the client chose one");
    expect(live.querySelector("td:nth-child(4)")?.textContent).toBe("no, the console made one");
    const counts = panel("async-jobs").querySelector("[data-status-counts]") as HTMLElement;
    expect(counts.textContent).toContain("succeeded: measured 1");
    expect(counts.textContent).toContain("expired: measured 0");
  });

  it("the status counts say what they cover: the case in the address, every status", async () => {
    open({}, "/async-jobs?case=fraud_demo");
    await screen.findByRole("table", { name: "Asynchronous inference jobs, newest first" });
    const counts = panel("async-jobs").querySelector("[data-status-counts]") as HTMLElement;
    expect(counts.textContent).toContain("Counts cover every status of case fraud_demo");
    expect(counts.textContent).toContain("the status filter does not change them");
  });

  it("without a case the counts cover all cases", async () => {
    open();
    await screen.findByRole("table", { name: "Asynchronous inference jobs, newest first" });
    expect(panel("async-jobs").querySelector("[data-status-counts]")?.textContent).toContain("every status of all cases");
  });

  it("a job store that does not exist is said so and is not an empty list", async () => {
    open({
      "GET /api/async-jobs": () => json(200, asyncJobs(null)),
    });
    await screen.findByText("Unreadable: Asynchronous jobs");
    const store = panel("async-jobs").querySelector("[data-job-store]") as HTMLElement;
    expect(store.getAttribute("data-job-store")).toBe("absent");
    expect(store.textContent).toContain("the job API was not used here (this is not an empty list)");
    expect(panel("async-jobs").querySelector("table.rows")).toBeNull();
    expect(panel("async-jobs").querySelector("[data-status-counts]")).toBeNull();
    expect(screen.queryByText("No job on this page.")).toBeNull();
  });

  it("a job store that cannot be read is named", async () => {
    open({ "GET /api/async-jobs": () => json(200, asyncJobs(null, { store: "unreadable" })) });
    await screen.findByText("Unreadable: Asynchronous jobs");
    expect(panel("async-jobs").querySelector("[data-job-store]")?.textContent).toContain("the job store cannot be read");
  });

  it("an empty job store says there is no job on the page", async () => {
    open({ "GET /api/async-jobs": () => json(200, asyncJobs([])) });
    await screen.findByText("No job on this page.");
  });

  it("filters by status and case; the filter is in the request", async () => {
    const calls = open();
    await screen.findByRole("table", { name: "Asynchronous inference jobs, newest first" });
    fireEvent.change(screen.getByLabelText("Status", { selector: "[data-panel='async-jobs'] .filters select" }), { target: { value: "failed" } });
    await waitFor(() => {
      expect(calls.map((c) => c.url)).toContain("/api/async-jobs?limit=50&offset=0&status=failed");
    });
  });

  it("a failed job shows its closed reason and the HTTP status", async () => {
    const failed = asyncJob({ status: "failed", reason: "upstream_unavailable", http_status: 503, result_available: false });
    open({ "GET /api/async-jobs": () => json(200, asyncJobs([failed])) });
    const table = await screen.findByRole("table", { name: "Asynchronous inference jobs, newest first" });
    expect(table.textContent).toContain("upstream unavailable");
    expect(table.textContent).toContain("HTTP 503");
  });

  it("lists batch jobs with row and chunk counts; a failed-row count that is not there is not 0", async () => {
    open();
    const table = await screen.findByRole("table", { name: "Batch jobs, newest first" });
    const row = table.querySelector(`tr[data-job='bj-${"a".repeat(16)}']`) as HTMLElement;
    expect(row.querySelector("[data-metric='row_count'] .measure-value")?.textContent).toBe("1000");
    expect(row.querySelector("[data-metric='committed_chunk_count'] .measure-value")?.textContent).toBe("2");
    const failed = row.querySelector("[data-metric='failed_row_count']");
    expect(failed?.getAttribute("data-state")).toBe("not_measured");
    expect(failed?.querySelector(".measure-value")).toBeNull();
    expect(panel("batch-jobs").textContent).toContain("never a row, a score or an error text");
  });

  it("batch jobs have their own page state and an unreadable list is not empty", async () => {
    const calls = open({
      "GET /api/batch-jobs": () => json(200, { ...batchJobs([batchJob()]), total: measured("total", 300), limit: 50 }),
    });
    await screen.findByRole("table", { name: "Batch jobs, newest first" });
    fireEvent.click(screen.getByRole("navigation", { name: "Batch jobs pages" }).querySelectorAll("button")[1] as HTMLButtonElement);
    await waitFor(() => {
      expect(calls.map((c) => c.url)).toContain("/api/batch-jobs?limit=50&offset=50");
    });
    expect(screen.getByTestId("location").textContent).toContain("batchoffset=50");
    expect(calls.some((c) => c.url.startsWith("/api/async-jobs?limit=50&offset=50"))).toBe(false);
  });

  it("an unreadable batch list is not an empty list", async () => {
    open({ "GET /api/batch-jobs": () => json(200, batchJobs(null)) });
    await screen.findByText("Unreadable: Batch jobs");
    expect(panel("batch-jobs").querySelector("table.rows")).toBeNull();
  });

  it("a 503 of the jobs is named and the batch jobs are still shown", async () => {
    open({ "GET /api/async-jobs": () => json(503, { error: "workflow_view_unavailable", reasons: ["x"] }) });
    await waitFor(() => {
      expect(panel("async-jobs").querySelector("[role='alert'][data-kind='unavailable']")).not.toBeNull();
    });
    expect(panel("async-jobs").querySelector("table.rows")).toBeNull();
    expect(await screen.findByRole("table", { name: "Batch jobs, newest first" })).toBeTruthy();
  });

  it("a job that cannot be read is marked and counted", async () => {
    const bad = asyncJob({ integrity: "unreadable", status: null, record_count: notMeasured("record_count", "unreadable") });
    open({ "GET /api/async-jobs": () => json(200, asyncJobs([bad], { refused: measured("refused", 1) })) });
    const table = await screen.findByRole("table", { name: "Asynchronous inference jobs, newest first" });
    expect(table.querySelector("tr[data-integrity='unreadable']")).not.toBeNull();
    expect(panel("async-jobs").querySelector("[data-refused-count]")?.textContent).toContain("1");
  });

  it("hostile strings are text", async () => {
    const evil = "<img src=x onerror=alert(1)>";
    open({ "GET /api/async-jobs": () => json(200, asyncJobs([asyncJob({ release_id: evil, reason: evil as never })])) });
    await screen.findByRole("table", { name: "Asynchronous inference jobs, newest first" });
    expect(screen.getByLabelText("View").querySelector("img")).toBeNull();
    expect(screen.getByLabelText("View").textContent).toContain(evil);
  });
});

// ---------------------------------------------------------------------------------------------- Y29: both languages

type Language = "en" | "ja";

/** A finished job (the client chose the key, a result, a reason and an HTTP status), a running one (no result, no release), and a batch job with a cancel requested. */
function routes() {
  const done = asyncJob({ http_status: 200 });
  const running = asyncJob({
    job_id: "ij-0000000002-0000000002-000000002",
    status: "running",
    reason: null,
    case: null,
    attempt: null,
    release_id: null,
    candidate: null,
    model_version: null,
    result_available: false,
    result_bytes: notMeasured("result_bytes", "not_recorded", "bytes"),
    finished_at: null,
    deduplicated_by_client: false,
  });
  return {
    "GET /api/async-jobs": () => json(200, asyncJobs([done, running])),
    "GET /api/batch-jobs": () => json(200, batchJobs([batchJob({ cancel_requested: true, candidate: null })])),
  };
}

function render(locale: Language, over = {}, path = "/async-jobs") {
  const { fetch } = scriptedFetch(readRoutes({ ...routes(), ...over }));
  return renderApp(createApiClient(fetch), path, QUIET_POLLING, { locale });
}
const message = (language: Language, key: string): string => CATALOG_OF[language][key] ?? `MISSING ${key}`;
/** Both tables are on the screen. */
const ready = (container: Element) =>
  waitFor(() => {
    expect(container.querySelector("table[data-async-jobs]")).not.toBeNull();
    expect(container.querySelector("table[data-batch-jobs]")).not.toBeNull();
  });
const englishOnlyTexts = () =>
  Object.keys(CATALOG_OF.en)
    .filter((k) => k.startsWith("views.asyncJobs."))
    .filter((k) => placeholdersOf(message("en", k)).length === 0 && message("en", k).split(" ").length >= 3 && message("ja", k) !== message("en", k))
    .map((k) => message("en", k));

/** What the screen itself writes in this state (the keys of this view that it shows). */
const SHOWN = [
  "views.asyncJobs.store.present",
  "views.asyncJobs.async.heading",
  "views.asyncJobs.async.hint",
  "views.asyncJobs.async.case",
  "views.asyncJobs.async.all_cases",
  "views.asyncJobs.async.status",
  "views.asyncJobs.async.all_statuses",
  "views.asyncJobs.async.job_store",
  "views.asyncJobs.async.counts_all",
  "views.asyncJobs.async.refused",
  "views.asyncJobs.batch.heading",
  "views.asyncJobs.batch.hint",
  "views.asyncJobs.batch.refused",
  "views.asyncJobs.table.caption",
  "views.asyncJobs.table.col_client_key",
  "views.asyncJobs.table.col_release_candidate",
  "views.asyncJobs.table.key_chosen",
  "views.asyncJobs.table.key_not_chosen",
  "views.asyncJobs.table.release",
  "views.asyncJobs.table.release_not_recorded",
  "views.asyncJobs.table.candidate_not_recorded",
  "views.asyncJobs.table.result_stored",
  "views.asyncJobs.table.result_not_stored",
  "views.asyncJobs.job.case",
  "views.asyncJobs.job.attempt",
  "views.asyncJobs.job.created",
  "views.asyncJobs.job.started",
  "views.asyncJobs.job.finished",
  "views.asyncJobs.job.deadline",
  "views.asyncJobs.job.ended",
  "views.asyncJobs.batch_table.caption",
  "views.asyncJobs.batch_table.col_committed_chunks",
  "views.asyncJobs.batch_table.col_failed_rows",
  "views.asyncJobs.batch_table.cancel_requested",
];

describe("AsyncJobs in both languages (Y29)", () => {
  it("English: the existing texts, and no Japanese in the view", async () => {
    const { container } = render("en");
    await ready(container);
    for (const key of SHOWN) expect(container.textContent).toContain(message("en", key));
    expect(container.textContent).toContain("model version 2");
    expect(container.textContent).toContain("HTTP 200");
    expect(container.textContent).toContain("case not recorded · attempt not recorded");
    expect(japaneseTexts(container.querySelector("main") as HTMLElement)).toEqual([]);
  });

  it("Japanese: the view's own texts are Japanese and none of its English texts is left", async () => {
    const { container } = render("ja");
    await ready(container);
    for (const key of SHOWN) expect(container.textContent).toContain(message("ja", key));
    expect(container.textContent).toContain("モデルの版 2");
    expect(container.textContent).toContain("HTTP 200");
    expect(container.textContent).toContain("ケース 記録なし · 試み 記録なし");
    for (const english of englishOnlyTexts()) expect(container.textContent).not.toContain(english);
    expect(screen.getByRole("heading", { name: "推論ジョブ", level: 2 })).toBeTruthy();
  });

  it("the values are the same in both languages: job ids, states, ids of the release and of the candidate", async () => {
    const values = async (locale: Language) => {
      const { container, unmount } = render(locale);
      await ready(container);
      const seen = {
        jobs: Array.from(container.querySelectorAll("tr[data-job]")).map((r) => `${r.getAttribute("data-job")}:${r.getAttribute("data-job-status")}:${r.getAttribute("data-integrity")}`),
        links: Array.from(container.querySelectorAll("a[data-resource-kind]")).map((a) => (a.getAttribute("href") ?? "").replace(/[?&]lang=ja/, "")),
        counts: Array.from(container.querySelectorAll("[data-status-counts] li:not(.hint)")).map((li) => li.textContent.replace(/\s+/g, " ").split(":")[0]),
        reason: container.querySelector("tr[data-job='ij-0000000001-0000000001-000000001'] .hint[data-i18n-skip]")?.textContent.trim(),
      };
      unmount();
      return seen;
    };
    const en = await values("en");
    const ja = await values("ja");
    expect(en.jobs).toEqual([
      "ij-0000000001-0000000001-000000001:succeeded:ok",
      "ij-0000000002-0000000002-000000002:running:ok",
      `bj-${"a".repeat(16)}:running:ok`,
    ]);
    expect(en.reason).toBe("completed");
    expect(ja).toEqual(en);
  });

  it("Japanese: the case filter and the counts line name the case, and the store that does not exist is explained", async () => {
    const withCase = render("ja", {}, "/async-jobs?case=fraud_demo");
    await ready(withCase.container);
    expect(withCase.container.querySelector("[data-status-counts] .hint")?.textContent).toBe(
      "件数はケース fraud_demo の全状態を対象とします。状態の絞り込みでは変わりません。",
    );
    withCase.unmount();
    const absent = render("ja", { "GET /api/async-jobs": () => json(200, asyncJobs(null)) });
    await waitFor(() => {
      expect(absent.container.querySelector("[data-job-store='absent']")?.textContent).toContain(message("ja", "views.asyncJobs.store.absent"));
    });
    expect(absent.container.querySelector("[data-unreadable]")?.textContent).toContain(message("ja", "views.asyncJobs.async.unreadable_what"));
  });

  it("Japanese: an empty page says so in Japanese, and the loading line is Japanese", async () => {
    const empty = render("ja", { "GET /api/async-jobs": () => json(200, asyncJobs([])), "GET /api/batch-jobs": () => json(200, batchJobs([])) });
    await waitFor(() => {
      expect(Array.from(empty.container.querySelectorAll("[data-empty]")).map((e) => e.textContent)).toEqual([
        message("ja", "views.asyncJobs.async.empty"),
        message("ja", "views.asyncJobs.batch.empty"),
      ]);
    });
    empty.unmount();
    const loading = render("ja", { "GET /api/async-jobs": () => new Promise<Response>(() => undefined) });
    expect(loading.container.textContent).toContain(message("ja", "views.asyncJobs.async.loading"));
  });

  // EXPECTED TO HOLD ONLY AFTER Y25 (components), Y26 (the other views) and Y30 (charts) are done: this view puts shared
  // components (the column heads, status badges, measure values, times, the pager, the sources, the status bars chart) on
  // the screen, so an English sentence from one of them shows here until those tasks have moved their texts. It is the
  // whole-screen check of ADR-0074 decision 2 (c); the orchestrator runs it at verify time, after all of them finished.
  // Not skipped.
  it("Japanese: the whole screen has no English sentence outside an identifier", async () => {
    const { container } = render("ja");
    await ready(container);
    expect(englishSentences(container)).toEqual([]);
  });
});

describe("AsyncJobs texts are in the catalog (Y29)", () => {
  it("no text is written into the source", () => {
    expect(describeFindings(scanFiles(["src/views/AsyncJobs.tsx"]))).toBe("");
  });

  it("English and Japanese have the same keys and the same placeholders", () => {
    const keys = (language: Language) => Object.keys(CATALOG_OF[language]).filter((k) => k.startsWith("views.asyncJobs.")).sort();
    expect(keys("en").length).toBeGreaterThan(50);
    expect(keys("ja")).toEqual(keys("en"));
    for (const key of keys("en")) expect([...placeholdersOf(message("ja", key))].sort()).toEqual([...placeholdersOf(message("en", key))].sort());
  });
});
