import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import * as fx from "../testFixtures";
import type { ScreenState } from "../testFixtures";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { ASYNC_JOB_A, BATCH_JOB_A, DIGEST_A, JOB_A, REL_A, WORKFLOW_ID, jobDetail, linkWorld, readRoutes, row } from "../testFixtures";

function open(path: string, over = {}) {
  const { fetch, calls } = scriptedFetch({ ...readRoutes(), ...linkWorld(), ...over });
  renderApp(createApiClient(fetch), path);
  return calls;
}

describe("JobDetail", () => {
  it("shows a ledger job (state and counts, no payload) and the workflows whose stage ran it", async () => {
    const calls = open(`/jobs/${JOB_A}`);
    await screen.findByRole("heading", { name: "Job" });
    await screen.findByRole("table", { name: "Ledger job" });
    expect(calls.map((c) => c.url)).toContain(`/api/jobs/${JOB_A}`);
    const main = screen.getByLabelText("View");
    expect(main.querySelector("[data-job-id]")?.textContent).toBe(JOB_A);
    expect(main.textContent).toContain("a ledger job");
    expect(main.textContent).toContain("a job's input and result are never shown");
    // the job's own id is the page (no link back to itself); the case and the workflow are links
    const table = screen.getByRole("table", { name: "Ledger job" });
    expect(table.querySelector(`a[data-resource-id='${JOB_A}']`)).toBeNull();
    expect(table.querySelector("a[data-resource-kind='case']")?.getAttribute("href")).toBe("/cases/anomaly_demo");
    expect(main.querySelector(`a[data-resource-kind='workflow'][data-resource-id='${WORKFLOW_ID}']`)).not.toBeNull();
  });

  it("shows an asynchronous inference job with its release and candidate as links", async () => {
    open(`/jobs/${ASYNC_JOB_A}`);
    const table = await screen.findByRole("table", { name: "Asynchronous inference jobs, newest first" });
    expect(table.querySelector(`a[data-resource-id='${REL_A}']`)?.getAttribute("href")).toBe(`/releases/${REL_A}`);
    expect(table.querySelector(`a[data-resource-id='${DIGEST_A}']`)).not.toBeNull();
    expect(table.querySelector(`a[data-resource-id='${ASYNC_JOB_A}']`)).toBeNull(); // the page itself
    expect(screen.getByLabelText("View").textContent).toContain("an asynchronous inference job");
  });

  it("shows a batch job with counts, and a count that is not recorded says so", async () => {
    open(`/jobs/${BATCH_JOB_A}`);
    const table = await screen.findByRole("table", { name: "Batch jobs, newest first" });
    expect(table.querySelector("[data-metric='failed_row_count']")?.getAttribute("data-state")).toBe("not_measured");
    expect(screen.getByLabelText("View").textContent).toContain("a batch inference job");
  });

  it("a ledger job row that is refused is shown as refused", async () => {
    const refused = row("row-0000000000j9", {
      dimensions: { job_id: JOB_A },
      values: [{ metric: "row", state: "refused", reason: "unreadable", unit: "row", simulated: false, estimated: false, source_ids: ["src-000000000001"] }],
    });
    open(`/jobs/${JOB_A}`, { [`GET /api/jobs/${JOB_A}`]: () => json(200, jobDetail("ledger", { ledger_job: refused })) });
    const table = await screen.findByRole("table", { name: "Ledger job" });
    expect(table.querySelector("tbody tr[data-refused='true']")).not.toBeNull();
    expect(table.textContent).toContain("refused row");
  });

  it("says when no workflow stage names the job", async () => {
    open(`/jobs/${JOB_A}`, { [`GET /api/jobs/${JOB_A}`]: () => json(200, jobDetail("ledger", { workflows: [] })) });
    await screen.findByText("none: no workflow stage names this job");
  });

  it("an id that is not a job id is refused before any request", async () => {
    const calls = open("/jobs/job-xyz");
    expect((await screen.findByRole("alert")).textContent).toContain("not the shape of a job id");
    expect(calls.filter((c) => c.url.startsWith("/api/jobs/"))).toHaveLength(0);
  });

  it("a 404 is a clear not-found panel with the way back to the jobs", async () => {
    open(`/jobs/${JOB_A}`, { [`GET /api/jobs/${JOB_A}`]: () => json(404, { error: "not_found", reasons: ["no such job"] }) });
    const alert = await screen.findByRole("alert");
    expect(alert.getAttribute("data-kind")).toBe("not_found");
    expect(screen.getByRole("navigation", { name: "Breadcrumb" }).textContent).toContain("Ledger");
  });

  it("a 503 is named", async () => {
    open(`/jobs/${JOB_A}`, { [`GET /api/jobs/${JOB_A}`]: () => json(503, { error: "job_unavailable", reasons: [] }) });
    await waitFor(() => {
      expect(document.querySelector("[role='alert'][data-kind='unavailable']")).not.toBeNull();
    });
  });

  it.each([
    [JOB_A, "Ledger", "/ledger"],
    [ASYNC_JOB_A, "Inference jobs", "/async-jobs"],
    [BATCH_JOB_A, "Inference jobs", "/async-jobs"],
  ])("the path back of %s is the list it is on: %s", async (id, label, path) => {
    open(`/jobs/${id}?project=anomaly_demo`);
    await screen.findByRole("heading", { name: "Job" });
    await screen.findByText(/Kind of job/);
    const crumbs = screen.getByRole("navigation", { name: "Breadcrumb" });
    const back = within(crumbs).getByRole("link", { name: label });
    expect(back.getAttribute("href")).toBe(`${path}?project=anomaly_demo`);
    expect(within(crumbs).queryAllByRole("link")).toHaveLength(1);
  });

  it("a workflow list that could not be read is unreadable, not none", async () => {
    open(`/jobs/${JOB_A}`, { [`GET /api/jobs/${JOB_A}`]: () => json(200, jobDetail("ledger", { workflows: null })) });
    await screen.findByText(/Unreadable: the workflow events could not be read/);
    expect(document.querySelector("[data-empty]")).toBeNull();
  });
});

// ---- Y26: the texts of the view are messages of the catalog, in English and in Japanese -------------------------
const world = (id: string, kind: "ledger" | "async" | "batch", over: Parameters<typeof fx.jobDetail>[1] = {}) => ({
  ...fx.readRoutes(),
  ...fx.linkWorld(),
  [`GET /api/jobs/${id}`]: () => json(200, fx.jobDetail(kind, over)),
});
const noCase = fx.row("row-0000000000j2", {
  dimensions: { job_id: fx.JOB_A, operation: "train", state: "succeeded" },
  values: [fx.measured("attempt", 1, "count")],
});
const states: readonly ScreenState[] = [
  {
    name: "a ledger job",
    routes: world(fx.JOB_A, "ledger"),
    ready: ["[data-panel='job-ledger']", "[data-panel='job-related']", "a[data-resource-kind='workflow']"],
    expected: [
      "views.job_detail.title",
      "views.job_detail.trail_ledger",
      "views.job_detail.job_id",
      "views.job_detail.kind_of_job",
      "views.job_detail.kind_ledger",
      "views.job_detail.ledger_title",
      "views.job_detail.ledger_hint",
      "views.job_detail.ledger_caption",
      "views.job_detail.case",
      "views.job_detail.workflows_label",
    ],
  },
  {
    name: "an asynchronous inference job that no workflow names",
    path: `/jobs/${fx.ASYNC_JOB_A}`,
    routes: world(fx.ASYNC_JOB_A, "async"),
    ready: ["[data-panel='job-async']", "[data-empty='true']"],
    expected: [
      "views.job_detail.trail_async_jobs",
      "views.job_detail.kind_async",
      "views.job_detail.async_title",
      "views.job_detail.workflows_none",
    ],
  },
  {
    name: "a batch job",
    path: `/jobs/${fx.BATCH_JOB_A}`,
    routes: world(fx.BATCH_JOB_A, "batch"),
    ready: ["[data-panel='job-batch']"],
    expected: ["views.job_detail.kind_batch", "views.job_detail.batch_title"],
  },
  {
    name: "a ledger job with no case and workflows that could not be read",
    routes: world(fx.JOB_A, "ledger", { ledger_job: noCase, workflows: null }),
    ready: ["[data-unreadable='true']"],
    expected: ["views.job_detail.not_recorded", "views.job_detail.workflows_unreadable"],
  },
  {
    name: "an id that is not a job",
    path: "/jobs/nowhere",
    routes: world(fx.JOB_A, "ledger"),
    ready: ["[data-kind='invalid']"],
    expected: ["views.job_detail.title", "views.job_detail.trail_async_jobs", "views.job_detail.not_a_job"],
  },
];

fx.describeScreenTexts({
  view: "JobDetail",
  sources: ["src/views/JobDetail.tsx"],
  prefix: "views.job_detail.",
  path: `/jobs/${fx.JOB_A}`,
  states,
});
