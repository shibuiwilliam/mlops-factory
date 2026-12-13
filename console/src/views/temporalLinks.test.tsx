import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import {
  ASYNC_JOB_A,
  BATCH_JOB_A,
  DIGEST_A,
  LOOP_A,
  QUICK_RUN_A,
  REPORT_A,
  TEMPORAL_BASE,
  WORKFLOW_ID,
  asyncJob,
  asyncJobs,
  batchJob,
  batchJobs,
  jobDetail,
  linkWorld,
  loopDetail,
  loopIteration,
  readRoutes,
  temporalServer,
  workflow,
  workflowDetail,
} from "../testFixtures";
import type { Routes } from "../testFixtures";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";

/**
 * Y42: the Pipelines, workflow, Async jobs, job and development-loop screens link to the Temporal UI's page of a workflow
 * through the one external-link component, from the loopback base the backend read from the server's record and the workflow id
 * (and run id) a record holds. A server that is not running is a sentence, never a link. Kinds of run that record no workflow
 * id (quick, case runs, acceptance, a batch job) have no link at all.
 */
const WORKFLOW_ASYNC = `inference-${ASYNC_JOB_A}`;
const RUN = "0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0";
const view = () => screen.getByLabelText("View");
const anchors = () => [...view().querySelectorAll("a[data-external-link]")] as HTMLAnchorElement[];
const hrefs = () => anchors().map((a) => a.getAttribute("href"));
const page = (id: string, run?: string) => `${TEMPORAL_BASE}/namespaces/default/workflows/${id}${run === undefined ? "" : `/${run}`}`;

function renderIn(path: string, over: Routes = {}) {
  const { fetch, calls } = scriptedFetch({ ...readRoutes(), ...linkWorld(), ...over });
  const rendered = renderApp(createApiClient(fetch), path);
  return { calls, ...rendered };
}
const serverRoute = (over: Parameters<typeof temporalServer>[0]): Routes => ({ "GET /api/temporal/server": () => json(200, temporalServer(over)) });

const asyncWithWorkflow = (workflowId: string | null = WORKFLOW_ASYNC) => asyncJob({ job_id: ASYNC_JOB_A, case: "anomaly_demo", workflow_id: workflowId });
const loopWith = (items: Parameters<typeof loopIteration>[0][]) =>
  ({ [`GET /api/development/${LOOP_A}`]: () => json(200, loopDetail(LOOP_A, { iterations: items.map((over, i) => loopIteration({ proposal: i, ...over })) })) }) satisfies Routes;

/** Why the link is not offered, per state of the record (the text of the catalog, in English). */
const WHY = {
  stopped: /Temporal server is not running/,
  stale: /record is stale/,
  unreadable: /record cannot be read/,
  unverified: /could not be shown to be this project/,
} as const;

describe("the Temporal links of the screens (Y42)", () => {
  it("an asynchronous job links to its workflow when the job store recorded the id; one with none has no link", async () => {
    renderIn("/async-jobs", {
      "GET /api/async-jobs": () =>
        json(200, asyncJobs([asyncWithWorkflow(), asyncJob({ job_id: "ij-0000000002-0000000002-000000002", case: "fraud_demo", workflow_id: null })])),
    });
    await screen.findByRole("table", { name: /asynchronous/i });
    await waitFor(() => {
      expect(hrefs()).toEqual([page(WORKFLOW_ASYNC)]);
    });
    const [only] = anchors();
    expect(only?.getAttribute("rel")).toBe("noopener noreferrer");
    expect(only?.getAttribute("target")).toBe("_blank");
    expect(only?.getAttribute("data-external-tool")).toBe("temporal");
    // the link is in the row of the job that has the id
    expect(only?.closest("tr")?.getAttribute("data-job")).toBe(ASYNC_JOB_A);
    expect(view().querySelector("[data-temporal-write-note]")?.textContent).toContain("can terminate or delete workflows");
    expect(view().querySelector("iframe, embed, object")).toBeNull();
  });

  it("an asynchronous job screen links to the same workflow", async () => {
    renderIn(`/jobs/${ASYNC_JOB_A}`, { [`GET /api/jobs/${ASYNC_JOB_A}`]: () => json(200, jobDetail("async", { async_job: asyncWithWorkflow() })) });
    await waitFor(() => {
      expect(hrefs()).toEqual([page(WORKFLOW_ASYNC)]);
    });
  });

  it("a batch job has no Temporal link, in the list or on its screen: nothing records that it ran there", async () => {
    renderIn("/async-jobs", { "GET /api/async-jobs": () => json(200, asyncJobs([])), "GET /api/batch-jobs": () => json(200, batchJobs([batchJob({ job_id: BATCH_JOB_A })])) });
    await screen.findByRole("table", { name: /batch/i });
    expect(view().querySelector("[data-external-tool='temporal'], [data-temporal-links], [data-temporal-write-note]")).toBeNull();
  });

  it("a batch job screen has no Temporal link either", async () => {
    renderIn(`/jobs/${BATCH_JOB_A}`);
    await screen.findByRole("table", { name: /batch/i });
    expect(view().querySelector("a[data-external-link], [data-temporal-write-note]")).toBeNull();
  });

  it("a development loop links a trial's workflow with its run, only when the workflow has events in the ledger", async () => {
    renderIn(
      `/development/${LOOP_A}`,
      loopWith([
        { workflow_id: WORKFLOW_ID, workflow_recorded: true, workflow_run_id: RUN },
        { workflow_id: "pipeline-fraud_demo-0000000008-0000000008-000000008", workflow_recorded: true },
        { workflow_id: "pipeline-fraud_demo-0000000009-0000000009-000000009", workflow_recorded: false },
        { workflow_id: null },
      ]),
    );
    await waitFor(() => {
      expect(hrefs()).toEqual([page(WORKFLOW_ID, RUN), page("pipeline-fraud_demo-0000000008-0000000008-000000008")]);
    });
    expect(view().querySelector("[data-temporal-write-note]")).not.toBeNull();
  });

  it("the pipeline screens link a workflow, and its own screen says the Temporal UI can end workflows", async () => {
    renderIn(`/pipelines/${WORKFLOW_ID}`, { [`GET /api/pipelines/${WORKFLOW_ID}`]: () => json(200, workflowDetail(workflow({ run_id: RUN }))) });
    await waitFor(() => {
      expect(hrefs()).toEqual([page(WORKFLOW_ID, RUN)]);
    });
    expect(view().querySelector("[data-temporal-write-note]")?.textContent).toContain("separate tool");
  });

  it.each([
    ["/quick", {}],
    [`/quick/${QUICK_RUN_A}`, {}],
    [`/evaluations/${REPORT_A}`, {}],
    ["/evaluations", {}],
    ["/data", {}],
    [`/models/${DIGEST_A}`, {}],
    ["/cases", {}],
    ["/inference", {}],
    ["/", {}],
  ] as const)("%s has no Temporal link: a quick run, a case run and an acceptance record hold no workflow id", async (path, over) => {
    renderIn(path, over);
    await waitFor(() => {
      expect(view().querySelector("h2")).not.toBeNull();
    });
    await screen.findAllByRole("heading");
    expect(view().querySelector("[data-external-tool='temporal'], [data-temporal-links], [data-temporal-write-note]")).toBeNull();
  });

  it.each(["stopped", "stale", "unreadable", "unverified"] as const)("a server that is %s gives a reason and no link on any screen", async (state) => {
    const down = serverRoute({ server: state, base_url: null, note: "the Temporal server is not running: no link is offered" });
    const world: [string, Routes][] = [
      ["/async-jobs", { ...down, "GET /api/async-jobs": () => json(200, asyncJobs([asyncWithWorkflow()])) }],
      [`/development/${LOOP_A}`, { ...down, ...loopWith([{ workflow_id: WORKFLOW_ID, workflow_recorded: true }]) }],
      ["/pipelines", down],
    ];
    for (const [path, routes] of world) {
      const { unmount } = renderIn(path, routes);
      await waitFor(() => {
        expect(view().querySelector("[data-external-link='none']")?.textContent).toMatch(WHY[state]);
      });
      expect(view().querySelector("a[data-external-link]")).toBeNull();
      expect(view().querySelector(`[href*='${TEMPORAL_BASE}']`)).toBeNull();
      unmount();
    }
  });

  it("a read that fails after a good one takes the link away", async () => {
    let calls = 0;
    const { fetch } = scriptedFetch({
      ...readRoutes(),
      ...linkWorld(),
      "GET /api/async-jobs": () => json(200, asyncJobs([asyncWithWorkflow()])),
      "GET /api/temporal/server": () => {
        calls += 1;
        return calls === 1 ? json(200, temporalServer()) : json(503, { error: "temporal_unavailable", reasons: ["the Temporal server record could not be read"] });
      },
    });
    renderApp(createApiClient(fetch), "/async-jobs", { defaultMs: 25, killSwitchMs: 25 });
    await waitFor(() => {
      expect(hrefs()).toEqual([page(WORKFLOW_ASYNC)]);
    });
    await waitFor(
      () => {
        expect(view().querySelector("a[data-external-link]")).toBeNull();
        expect(view().querySelector("[data-external-link='none']")?.textContent).toMatch(/could not be read/);
      },
      { timeout: 4000 },
    );
    expect(calls).toBeGreaterThan(1);
  });

  it.each([
    "http://127.0.0.1@evil.example:17234",
    "http://127.0.0.1.evil.example:17234",
    "http://evil.example:17234",
    "http://2130706433:17234",
    "http://[::ffff:127.0.0.1]:17234",
    "javascript:alert(1)",
    "data:text/html,x",
    "http://127.0.0.1:17234/path",
    "http://127.0.0.1:17234/#/x",
  ])("a base the backend should never send (%s) is refused by the component: no anchor is made", async (base) => {
    renderIn("/async-jobs", { ...serverRoute({ base_url: base }), "GET /api/async-jobs": () => json(200, asyncJobs([asyncWithWorkflow()])) });
    await waitFor(() => {
      expect(view().querySelector("[data-external-link='refused']")).not.toBeNull();
    });
    expect(view().querySelector("a[data-external-link]")).toBeNull();
    expect(view().querySelector("a[href*='evil'], a[href^='javascript'], a[href^='data']")).toBeNull();
  });

  it.each([
    "inference-../../x",
    `${WORKFLOW_ASYNC}?x=1`,
    `${WORKFLOW_ASYNC}#frag`,
    `${WORKFLOW_ASYNC}%2F..`,
    `${WORKFLOW_ASYNC}/`,
    `/${WORKFLOW_ASYNC}`,
    `${WORKFLOW_ASYNC} `,
    WORKFLOW_ASYNC.toUpperCase(),
    "inference-ij-1-1-1",
    "pipeline-unknown-0000000007-0000000007-000000007",
    "text-sha256:0123456789abcdef",
    "javascript:alert(1)",
    "",
  ])("a workflow id of another shape (%j) is no link", async (id) => {
    renderIn("/async-jobs", { "GET /api/async-jobs": () => json(200, asyncJobs([asyncWithWorkflow(id)])) });
    await screen.findByRole("table", { name: /asynchronous/i });
    await waitFor(() => {
      expect(view().querySelector("[data-job]")).not.toBeNull();
    });
    expect(view().querySelector("a[data-external-link], [data-temporal-write-note]")).toBeNull();
  });

  it.each(["../x", "0F1E2D3C-4B5A-6978-8796-A5B4C3D2E1F0", `${RUN}/..`, `${RUN}?x`, "not-a-run", ""])(
    "a run id of another shape (%j) is no link at all, not a link without it",
    async (run) => {
      renderIn(`/development/${LOOP_A}`, loopWith([{ workflow_id: WORKFLOW_ID, workflow_recorded: true, workflow_run_id: run }]));
      await waitFor(() => {
        expect(view().querySelector("[data-sentences-note]")).not.toBeNull();
      });
      expect(view().querySelector("a[data-external-link]")).toBeNull();
    },
  );

  it("no browser storage is used for any of it", async () => {
    const set = vi.spyOn(Storage.prototype, "setItem");
    renderIn("/async-jobs", { "GET /api/async-jobs": () => json(200, asyncJobs([asyncWithWorkflow()])) });
    await waitFor(() => {
      expect(anchors().length).toBeGreaterThan(0);
    });
    expect(set.mock.calls.filter(([key]) => key.includes("temporal"))).toEqual([]);
    set.mockRestore();
  });
});
