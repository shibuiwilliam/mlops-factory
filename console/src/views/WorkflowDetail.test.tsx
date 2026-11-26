import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { JOB_A, REQUEST_A, WORKFLOW_ID, linkWorld, readRoutes, stage, workflow, workflowDetail } from "../testFixtures";

function open(path: string, over = {}) {
  const { fetch, calls } = scriptedFetch({ ...readRoutes(), ...linkWorld(), ...over });
  renderApp(createApiClient(fetch), path);
  return calls;
}

describe("WorkflowDetail", () => {
  it("shows the stages like the Pipelines screen, and what is connected: the case, the requests and the jobs", async () => {
    const calls = open(`/pipelines/${WORKFLOW_ID}`);
    await screen.findByRole("heading", { name: "Pipeline workflow" });
    await screen.findByRole("table", { name: `Stages of ${WORKFLOW_ID}` });
    expect(calls.map((c) => c.url)).toContain(`/api/pipelines/${WORKFLOW_ID}`);
    const related = screen.getByRole("heading", { name: "Related resources" }).closest("section") as HTMLElement;
    expect(related.querySelector("a[data-resource-kind='case']")?.getAttribute("href")).toBe("/cases/fraud");
    expect(related.querySelector("a[data-resource-kind='experiment']")?.getAttribute("href")).toBe(`/experiments/${REQUEST_A}`);
    expect(related.querySelector("a[data-resource-kind='job']")?.getAttribute("href")).toBe(`/jobs/${JOB_A}`);
    // a cache hit is not a new training (the card of the list screen says it, and so does this one)
    expect(screen.getByLabelText("View").textContent).toContain("cache hit");
    expect(screen.getByLabelText("View").textContent).toContain("Temporal server:");
  });

  it("the stage's job is a link only where the ledger job is known to exist", async () => {
    // the workflow's stages name a job that the ledger does not hold: it is text with the reason, not a link
    open(`/pipelines/${WORKFLOW_ID}`, {
      [`GET /api/pipelines/${WORKFLOW_ID}`]: () => json(200, workflowDetail(workflow(), { stage_jobs: [], experiment_loops: [] })),
    });
    const table = await screen.findByRole("table", { name: `Stages of ${WORKFLOW_ID}` });
    expect(table.querySelector("a[data-resource-kind='job']")).toBeNull();
    expect(table.querySelector("[data-resource-kind='job'][data-resource-link='no']")?.textContent).toContain("not known to exist");
    expect(screen.getAllByText(/none: no search trial of an improvement request names this workflow/).length).toBe(1);
    expect(screen.getAllByText(/none that exist in the ledger/).length).toBe(1);
  });

  it("an unreadable workflow says so and shows no stage", async () => {
    open(`/pipelines/${WORKFLOW_ID}`, {
      [`GET /api/pipelines/${WORKFLOW_ID}`]: () => json(200, workflowDetail(workflow({ integrity: "unreadable", status: "unreadable", stages: [] }), { stage_jobs: [], experiment_loops: [] })),
    });
    await screen.findByText(/Unreadable: the recorded facts of this workflow cannot be read/);
    expect(document.querySelector("table[data-workflow]")).toBeNull();
  });

  it("a stage that is not measured says not measured with the reason (never 0)", async () => {
    open(`/pipelines/${WORKFLOW_ID}`, {
      [`GET /api/pipelines/${WORKFLOW_ID}`]: () => json(200, workflowDetail(workflow({ stages: [stage("validate", "pending"), stage("train", "ran")] }))),
    });
    const table = await screen.findByRole("table", { name: `Stages of ${WORKFLOW_ID}` });
    const pending = table.querySelector("tr[data-stage='validate'] [data-metric='wall_seconds']");
    expect(pending?.getAttribute("data-state")).toBe("not_measured");
  });

  it("has the path back: Pipelines > the workflow, keeping the Project", async () => {
    open(`/pipelines/${WORKFLOW_ID}?project=fraud`);
    await screen.findByRole("table", { name: `Stages of ${WORKFLOW_ID}` });
    const path = screen.getByRole("navigation", { name: "Breadcrumb" });
    expect(within(path).getByRole("link", { name: "Pipelines" }).getAttribute("href")).toBe("/pipelines?project=fraud");
  });

  it("an id that is not a workflow id is refused before any request, and a markup id is not echoed", async () => {
    const calls = open("/pipelines/%3Cimg%20src=x%20onerror=alert(1)%3E");
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("not the shape of a pipeline workflow id");
    expect(alert.textContent).not.toContain("onerror");
    expect(calls.filter((c) => c.url.startsWith("/api/pipelines/"))).toHaveLength(0);
  });

  it("a 404 is a clear not-found panel", async () => {
    open(`/pipelines/${WORKFLOW_ID}`, { [`GET /api/pipelines/${WORKFLOW_ID}`]: () => json(404, { error: "not_found", reasons: ["no such workflow"] }) });
    const alert = await screen.findByRole("alert");
    expect(alert.getAttribute("data-kind")).toBe("not_found");
    expect(alert.textContent).toContain("no such workflow");
  });

  it("a 503 is named", async () => {
    open(`/pipelines/${WORKFLOW_ID}`, { [`GET /api/pipelines/${WORKFLOW_ID}`]: () => json(503, { error: "workflow_unavailable", reasons: [] }) });
    await waitFor(() => {
      expect(document.querySelector("[role='alert'][data-kind='unavailable']")).not.toBeNull();
    });
  });

  it("jobs and loops that could not be read are unreadable, not none, and no job is linked", async () => {
    open(`/pipelines/${WORKFLOW_ID}`, {
      [`GET /api/pipelines/${WORKFLOW_ID}`]: () => json(200, workflowDetail(workflow(), { stage_jobs: null, experiment_loops: null })),
    });
    await screen.findByRole("table", { name: `Stages of ${WORKFLOW_ID}` });
    expect(document.querySelectorAll("[data-unreadable]")).toHaveLength(2);
    expect(document.querySelector("a[data-resource-kind='job']")).toBeNull();
    expect(document.body.textContent).not.toContain("none that exist in the ledger");
  });
});
