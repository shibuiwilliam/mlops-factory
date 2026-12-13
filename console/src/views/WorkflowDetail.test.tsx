import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { QUIET_POLLING } from "../testing";
import { describeFindings, scanFiles } from "../i18n/scan";
import { englishSentences, japaneseTexts } from "../i18n/mixed";
import { CATALOG_OF, placeholdersOf } from "../i18n/translate";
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
    expect(related.querySelector("a[data-resource-kind='case']")?.getAttribute("href")).toBe("/cases/fraud_demo");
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
    open(`/pipelines/${WORKFLOW_ID}?project=fraud_demo`);
    await screen.findByRole("table", { name: `Stages of ${WORKFLOW_ID}` });
    const path = screen.getByRole("navigation", { name: "Breadcrumb" });
    expect(within(path).getByRole("link", { name: "Pipelines" }).getAttribute("href")).toBe("/pipelines?project=fraud_demo");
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

// ---------------------------------------------------------------------------------------------- Y29: both languages

type Language = "en" | "ja";

function render(locale: Language, over = {}) {
  const { fetch } = scriptedFetch({ ...readRoutes(), ...linkWorld(), ...over });
  return renderApp(createApiClient(fetch), `/pipelines/${WORKFLOW_ID}`, QUIET_POLLING, { locale });
}
const message = (language: Language, key: string): string => CATALOG_OF[language][key] ?? `MISSING ${key}`;
/** The messages of this view that are fixed sentences (no value inside, three words or more) and differ between the languages. */
const englishOnlyTexts = () =>
  Object.keys(CATALOG_OF.en)
    .filter((k) => k.startsWith("views.workflowDetail."))
    .filter((k) => placeholdersOf(message("en", k)).length === 0 && message("en", k).split(" ").length >= 3 && message("ja", k) !== message("en", k))
    .map((k) => message("en", k));

/** What the screen itself writes in this state (the keys of this view that it shows). */
const SHOWN = [
  "views.workflowDetail.temporal_server",
  "views.workflowDetail.related.requests_none",
  "views.workflowDetail.related.jobs_none",
];

describe("WorkflowDetail in both languages (Y29)", () => {
  const none = { [`GET /api/pipelines/${WORKFLOW_ID}`]: () => json(200, workflowDetail(workflow(), { stage_jobs: [], experiment_loops: [] })) };

  it("English: the existing texts, and no Japanese anywhere on the screen", async () => {
    const { container } = render("en", none);
    await screen.findByRole("table", { name: `Stages of ${WORKFLOW_ID}` });
    for (const key of SHOWN) expect(container.textContent).toContain(message("en", key));
    expect(screen.getByRole("heading", { name: "Pipeline workflow" })).toBeTruthy();
    // the language select of the header names both languages in both (its label and the Japanese language's own name): the view is the main region
    expect(japaneseTexts(container.querySelector("main") as HTMLElement)).toEqual([]);
  });

  it("Japanese: the screen's own texts are Japanese and none of its English texts is left", async () => {
    const { container } = render("ja", none);
    await screen.findByRole("table", { name: new RegExp(WORKFLOW_ID) });
    for (const key of SHOWN) expect(container.textContent).toContain(message("ja", key));
    expect(screen.getByRole("heading", { name: "パイプラインの workflow" })).toBeTruthy();
    for (const english of englishOnlyTexts()) expect(container.textContent).not.toContain(english);
    // the breadcrumb is the shell's word for Pipelines, and the workflow's id is the value, unchanged
    expect(container.querySelector("main a[href^='/pipelines']")?.textContent).toBe("パイプライン");
  });

  it("the values are the same in both languages: the ids, the digests, the status and the links", async () => {
    const values = async (locale: Language) => {
      const { container, unmount } = render(locale, none);
      await screen.findByRole("table", { name: new RegExp(WORKFLOW_ID) });
      const seen = {
        card: container.querySelector("[data-workflow-card]")?.getAttribute("data-workflow-card"),
        status: container.querySelector("[data-workflow-card]")?.getAttribute("data-workflow-status"),
        stages: Array.from(container.querySelectorAll("tr[data-stage]")).map((r) => `${r.getAttribute("data-stage")}:${r.getAttribute("data-stage-status")}`),
        links: Array.from(container.querySelectorAll("a[data-resource-kind]")).map((a) => (a.getAttribute("href") ?? "").replace(/[?&]lang=ja/, "")),
        code: Array.from(container.querySelectorAll("code")).map((c) => c.textContent),
      };
      unmount();
      return seen;
    };
    const en = await values("en");
    const ja = await values("ja");
    expect(en.card).toBe(WORKFLOW_ID);
    expect(en.stages.length).toBeGreaterThan(3);
    expect(ja).toEqual(en);
  });

  it("Japanese: the unreadable notices are Japanese too (not 'none')", async () => {
    const { container } = render("ja", {
      [`GET /api/pipelines/${WORKFLOW_ID}`]: () => json(200, workflowDetail(workflow(), { stage_jobs: null, experiment_loops: null })),
    });
    await screen.findByRole("table", { name: new RegExp(WORKFLOW_ID) });
    expect(document.querySelectorAll("[data-unreadable]")).toHaveLength(2);
    expect(container.textContent).toContain(message("ja", "views.workflowDetail.related.requests_unreadable"));
    expect(container.textContent).toContain(message("ja", "views.workflowDetail.related.jobs_unreadable"));
    expect(container.textContent).not.toContain(message("en", "views.workflowDetail.related.jobs_unreadable"));
  });

  // EXPECTED TO HOLD ONLY AFTER Y25 (components), Y26 (the other views) and Y30 (charts) are done: this view puts the
  // Pipelines card (a shared component of the first part) and the shared Fact/Related/Heading parts on the screen, so
  // an English sentence from any of them shows here until those tasks have moved their texts. It is the whole-screen
  // check of ADR-0074 decision 2 (c); the orchestrator runs it at verify time, after all of them finished. Not skipped.
  it("Japanese: the whole screen has no English sentence outside an identifier", async () => {
    const { container } = render("ja", none);
    await screen.findByRole("table", { name: new RegExp(WORKFLOW_ID) });
    expect(englishSentences(container)).toEqual([]);
  });
});

describe("WorkflowDetail texts are in the catalog (Y29)", () => {
  it("no text is written into the source", () => {
    expect(describeFindings(scanFiles(["src/views/WorkflowDetail.tsx"]))).toBe("");
  });

  it("English and Japanese have the same keys and the same placeholders", () => {
    const keys = (language: Language) => Object.keys(CATALOG_OF[language]).filter((k) => k.startsWith("views.workflowDetail.")).sort();
    expect(keys("en").length).toBeGreaterThan(8);
    expect(keys("ja")).toEqual(keys("en"));
    for (const key of keys("en")) expect([...placeholdersOf(message("ja", key))].sort()).toEqual([...placeholdersOf(message("en", key))].sort());
  });
});
