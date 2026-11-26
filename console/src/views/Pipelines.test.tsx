import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { DIGEST_B, WORKFLOW_ID, WORKFLOW_ID_B, measured, notMeasured, pipelines, readRoutes, stage, workflow } from "../testFixtures";

function open(over = {}, path = "/pipelines") {
  const { fetch, calls } = scriptedFetch(readRoutes(over));
  renderApp(createApiClient(fetch), path);
  return calls;
}
const card = (id: string) => document.querySelector<HTMLElement>(`[data-workflow-card='${id}']`);
const row = (id: string, name: string) => card(id)?.querySelector(`tr[data-stage='${name}']`) as HTMLTableRowElement;

const cardOf = (id: string): HTMLElement => {
  const found = card(id);
  if (found === null) throw new Error(`no card for ${id}`);
  return found;
};

describe("Pipelines", () => {
  it("shows a running workflow, its stages and which stage is running", async () => {
    const running = workflow({
      status: "running",
      reason: null,
      ended_at: null,
      stages: [
        stage("validate", "hit"),
        stage("split", "hit"),
        stage("features", "running"),
        stage("train", "pending"),
        stage("predict_dev", "pending"),
      ],
    });
    const calls = open({ "GET /api/pipelines": () => json(200, pipelines([running])) });
    await screen.findByRole("table", { name: `Stages of ${WORKFLOW_ID}` });
    expect(calls.map((c) => c.url)).toContain("/api/pipelines?limit=50&offset=0");
    expect(cardOf(WORKFLOW_ID).getAttribute("data-workflow-status")).toBe("running");
    expect(cardOf(WORKFLOW_ID).querySelector("h4")?.textContent).toContain("running");
    expect(["validate", "split", "features", "train", "predict_dev"].map((s) => row(WORKFLOW_ID, s).getAttribute("data-stage-status"))).toEqual([
      "hit",
      "hit",
      "running",
      "pending",
      "pending",
    ]);
    expect(row(WORKFLOW_ID, "features").textContent).toContain("running per the ledger (liveness not checked)");
    expect(row(WORKFLOW_ID, "train").textContent).toContain("not started");
    // a stage that has not ended has no time or memory: not measured with the reason, not 0
    const wall = row(WORKFLOW_ID, "features").querySelector("[data-metric='wall_seconds']");
    expect(wall?.getAttribute("data-state")).toBe("not_measured");
    expect(wall?.querySelector(".measure-value")).toBeNull();
    expect(cardOf(WORKFLOW_ID).textContent).toContain("Ended");
    expect(cardOf(WORKFLOW_ID).textContent).toContain("not recorded");
  });

  it("says a running workflow is the ledger's word and that liveness is not checked; an unknown stage status is not a failure", async () => {
    const running = workflow({
      status: "running",
      reason: null,
      stages: [stage("validate", "hit"), stage("split", "unknown"), stage("features", "pending"), stage("train", "pending"), stage("predict_dev", "pending")],
    });
    open({
      "GET /api/pipelines": () =>
        json(200, pipelines([running], { temporal: { server: "running", ui_url: "http://127.0.0.1:17234", note: "recorded process alive; gRPC not probed" } })),
    });
    await screen.findByRole("table", { name: `Stages of ${WORKFLOW_ID}` });
    expect(cardOf(WORKFLOW_ID).textContent).toContain("liveness not checked: a dead worker would still show running");
    expect(row(WORKFLOW_ID, "split").getAttribute("data-stage-status")).toBe("unknown");
    expect(row(WORKFLOW_ID, "split").textContent).toContain("status not recognised (not shown as a failure)");
    expect(row(WORKFLOW_ID, "split").textContent).not.toContain("failed");
    const server = document.querySelector("[data-temporal-server]") as HTMLElement;
    expect(server.textContent).toContain("recorded process alive; gRPC not probed");
    expect(server.textContent).not.toContain("is not running");
  });

  it("follows the workflow as the answer changes (polling)", async () => {
    let answer = pipelines([workflow({ status: "running", reason: null, stages: [stage("validate", "hit"), stage("split", "running"), stage("features", "pending"), stage("train", "pending"), stage("predict_dev", "pending")] })]);
    const { fetch } = scriptedFetch(readRoutes({ "GET /api/pipelines": () => json(200, answer) }));
    renderApp(createApiClient(fetch), "/pipelines", { defaultMs: 30, killSwitchMs: 3_600_000 });
    await waitFor(() => {
      expect(card(WORKFLOW_ID)?.getAttribute("data-workflow-status")).toBe("running");
    });
    answer = pipelines([workflow()]);
    await waitFor(() => {
      expect(cardOf(WORKFLOW_ID).getAttribute("data-workflow-status")).toBe("succeeded");
    });
    expect(row(WORKFLOW_ID, "train").getAttribute("data-stage-status")).toBe("ran");
  });

  it("a cache hit is not shown as a new training", async () => {
    const allHits = workflow({
      workflow_id: WORKFLOW_ID_B,
      case: "anomaly",
      stages: [stage("validate", "hit"), stage("split", "hit"), stage("features", "hit"), stage("train", "hit"), stage("predict_dev", "hit")],
    });
    open({ "GET /api/pipelines": () => json(200, pipelines([allHits])) });
    await screen.findByRole("table", { name: `Stages of ${WORKFLOW_ID_B}` });
    const trainings = cardOf(WORKFLOW_ID_B).querySelector("[data-training-runs] .measure-value");
    expect(trainings?.textContent).toBe("0");
    expect(cardOf(WORKFLOW_ID_B).querySelector("[data-cache-hits] .measure-value")?.textContent).toBe("5");
    const train = row(WORKFLOW_ID_B, "train");
    expect(train.getAttribute("data-stage-status")).toBe("hit");
    expect(train.textContent).toContain("cache hit: reused from the stage cache, not a new training");
    expect(train.cells[2]?.textContent).toBe("no");
    expect(train.textContent).not.toContain("a new training ran");
    for (const m of train.querySelectorAll("[data-metric]")) {
      expect(m.getAttribute("data-state")).toBe("not_measured");
      expect(m.textContent).toContain("not applicable");
      expect(m.querySelector(".measure-value")).toBeNull();
    }
  });

  it("a finished workflow shows time and memory only for the stages that ran", async () => {
    open();
    await screen.findByRole("table", { name: `Stages of ${WORKFLOW_ID}` });
    const train = row(WORKFLOW_ID, "train");
    expect(train.cells[2]?.textContent).toContain("yes: a new training ran");
    expect(train.querySelector("[data-metric='wall_seconds']")?.textContent).toContain("12.5 seconds");
    expect(train.querySelector("[data-metric='peak_rss_mib']")?.textContent).toContain("301.2 mib");
    expect(train.querySelector("code")?.getAttribute("title")).toBe(DIGEST_B);
    expect(cardOf(WORKFLOW_ID).querySelector("[data-training-runs] .measure-value")?.textContent).toBe("1");
    const hit = row(WORKFLOW_ID, "validate");
    expect(hit.querySelector("[data-metric='wall_seconds']")?.getAttribute("data-state")).toBe("not_measured");
  });

  it("the Temporal UI address is text, not a link", async () => {
    const url = `http://127.0.0.1:17234/namespaces/default/workflows/${WORKFLOW_ID}`;
    open({
      "GET /api/pipelines": () =>
        json(200, pipelines([workflow({ temporal_ui: url })], { temporal: { server: "running", ui_url: "http://127.0.0.1:17234", note: null } })),
    });
    await screen.findByRole("table", { name: `Stages of ${WORKFLOW_ID}` });
    const main = screen.getByLabelText("View");
    expect(main.querySelector("[data-temporal-ui]")?.textContent).toBe(url);
    expect(main.querySelector("[data-temporal-ui-base]")?.textContent).toBe("http://127.0.0.1:17234");
    // the only links are the console's own (a workflow, a case, a job): none leads to the Temporal address, nothing is embedded
    const links = within(main).queryAllByRole("link");
    expect(links.length).toBeGreaterThan(0);
    expect(links.every((link) => link.hasAttribute("data-resource-kind") && !(link.getAttribute("href") ?? "").includes("127.0.0.1"))).toBe(true);
    expect(main.querySelector("a[href^='http'], iframe, [src]")).toBeNull();
    expect(main.textContent).toContain("does not embed it and does not link to it");
  });

  it("a server that is not running is said so", async () => {
    open();
    await screen.findByRole("table", { name: `Stages of ${WORKFLOW_ID}` });
    const server = document.querySelector("[data-temporal-server]") as HTMLElement;
    expect(server.getAttribute("data-temporal-server")).toBe("stopped");
    expect(server.textContent).toContain("the Temporal server is not running: workflow history is not live");
    expect(cardOf(WORKFLOW_ID).textContent).toContain("not available (see the Temporal server note above)");
    expect(document.querySelector("[data-temporal-ui-base]")).toBeNull();
  });

  it("an unreadable list is not an empty list", async () => {
    open({ "GET /api/pipelines": () => json(200, pipelines(null)) });
    await screen.findByText("Unreadable: Workflows");
    expect(document.querySelector("[data-panel='workflows'] [data-unreadable]")).not.toBeNull();
    expect(screen.queryByText("No workflow has been recorded.")).toBeNull();
    expect(document.querySelector("[data-panel='workflows']")?.textContent).toContain("not measured");
  });

  it("an empty list says nothing has been recorded", async () => {
    open({ "GET /api/pipelines": () => json(200, pipelines([])) });
    await screen.findByText("No workflow has been recorded.");
    expect(document.querySelector("[data-panel='workflows'] .measure-value")?.textContent).toBe("0");
  });

  it("a workflow whose record cannot be read is marked unreadable and counted", async () => {
    const bad = workflow({
      workflow_id: WORKFLOW_ID_B,
      integrity: "unreadable",
      status: "unreadable",
      stages: [],
      training_runs: notMeasured("training_runs", "unreadable"),
      cache_hits: notMeasured("cache_hits", "unreadable"),
    });
    open({ "GET /api/pipelines": () => json(200, pipelines([bad, workflow()], { refused: measured("refused", 1) })) });
    await screen.findByRole("table", { name: `Stages of ${WORKFLOW_ID}` });
    expect(cardOf(WORKFLOW_ID_B).getAttribute("data-integrity")).toBe("unreadable");
    expect(cardOf(WORKFLOW_ID_B).textContent).toContain("Unreadable");
    expect(cardOf(WORKFLOW_ID_B).querySelector("table")).toBeNull();
    expect(document.querySelector("[data-refused-count]")?.textContent).toContain("1");
  });

  it("shows the latest runner record of each case", async () => {
    open({
      "GET /api/pipelines": () =>
        json(
          200,
          pipelines([workflow()], {
            last_runs: [
              {
                case: "anomaly",
                integrity: "ok",
                workflow_id: WORKFLOW_ID_B,
                status: "succeeded",
                started_at: null,
                exit_code: measured("exit_code", 0, "code"),
                training_runs: measured("training_runs", 0),
                wall_seconds: measured("wall_seconds", 4.5, "seconds"),
                ran_stages: ["features"],
                cache_hit_stages: ["validate", "split", "train", "predict_dev"],
                source_ids: ["src-000000000001"],
              },
              {
                case: "fraud",
                integrity: "unreadable",
                workflow_id: null,
                status: null,
                started_at: null,
                exit_code: notMeasured("exit_code", "unreadable", "code"),
                training_runs: notMeasured("training_runs", "unreadable"),
                wall_seconds: notMeasured("wall_seconds", "unreadable", "seconds"),
                ran_stages: [],
                cache_hit_stages: [],
                source_ids: ["src-000000000001"],
              },
            ],
          }),
        ),
    });
    const table = await screen.findByRole("table", { name: "Latest pipeline run record of each case" });
    const anomaly = table.querySelector("tbody tr:nth-child(1)") as HTMLElement;
    expect(anomaly.textContent).toContain("features");
    expect(anomaly.textContent).toContain("validate, split, train, predict_dev");
    expect(anomaly.querySelector("[data-metric='training_runs'] .measure-value")?.textContent).toBe("0");
    const fraud = table.querySelector("tbody tr:nth-child(2)") as HTMLElement;
    expect(fraud.getAttribute("data-integrity")).toBe("unreadable");
    expect(fraud.textContent).toContain("unreadable");
  });

  it("pager: the next page is asked for, and a case filter is in the request and the address", async () => {
    const calls = open({
      "GET /api/pipelines": () => json(200, { ...pipelines([workflow()]), total: measured("total", 120), limit: 50 }),
    });
    await screen.findByRole("table", { name: `Stages of ${WORKFLOW_ID}` });
    fireEvent.click(screen.getByRole("navigation", { name: "Workflows pages" }).querySelectorAll("button")[1] as HTMLButtonElement);
    await waitFor(() => {
      expect(calls.map((c) => c.url)).toContain("/api/pipelines?limit=50&offset=50");
    });
    fireEvent.change(screen.getByLabelText("Case"), { target: { value: "fraud" } });
    await waitFor(() => {
      expect(calls.map((c) => c.url)).toContain("/api/pipelines?limit=50&offset=0&case=fraud");
    });
    expect(screen.getByTestId("location").textContent).toContain("case=fraud");
  });

  it("limit=500 in the address is not sent to the console", async () => {
    const calls = open({}, "/pipelines?limit=500");
    await screen.findByRole("table", { name: `Stages of ${WORKFLOW_ID}` });
    expect(document.querySelector("[data-invalid-page]")?.textContent).toMatch(/limit must be/);
    expect(calls.some((c) => /limit=500/.test(c.url))).toBe(false);
  });

  it("a 503 is named, with the reason, and no workflow is shown", async () => {
    open({ "GET /api/pipelines": () => json(503, { error: "workflow_view_unavailable", reasons: ["the view could not be built"] }) });
    await waitFor(() => {
      expect(document.querySelector("[role='alert'][data-kind='unavailable']")).not.toBeNull();
    });
    expect(screen.getByLabelText("View").textContent).toContain("workflow_view_unavailable");
    expect(document.querySelector("[data-workflow-card]")).toBeNull();
  });

  it("hostile strings are text where they were put", async () => {
    const evil = "<img src=x onerror=alert(1)>";
    const hostile = workflow({
      reason: evil as never,
      stages: [stage("train", "failed", { reason: evil as never, job_id: "javascript:alert(1)" })],
    });
    open({ "GET /api/pipelines": () => json(200, pipelines([hostile])) });
    await screen.findByRole("table", { name: `Stages of ${WORKFLOW_ID}` });
    const main = screen.getByLabelText("View");
    expect(main.querySelector("img")).toBeNull();
    expect(main.textContent).toContain(evil);
    expect(main.textContent).toContain("javascript:alert(1)");
    expect(main.querySelector("a:not([data-resource-kind]), a[href*='javascript'], [onerror]")).toBeNull();
    // the hostile job id has no shape of an id: it is text with the reason, not a link
    expect(main.querySelector("[data-resource-kind='job'][data-resource-link='no']")?.textContent).toContain("javascript:alert(1)");
  });
});
