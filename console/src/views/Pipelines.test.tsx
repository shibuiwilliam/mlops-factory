import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createApiClient, json, QUIET_POLLING, renderApp, scriptedFetch } from "../testing";
import { describeFindings, scanFiles } from "../i18n/scan";
import { englishSentences, japaneseTexts } from "../i18n/mixed";
import { CATALOG_OF, placeholdersOf } from "../i18n/translate";
import { DIGEST_B, WORKFLOW_ID, WORKFLOW_ID_B, measured, notMeasured, pipelines, readRoutes, stage, temporalServer, workflow } from "../testFixtures";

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
      case: "anomaly_demo",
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
    // the server's own address, and the record's `temporal_ui` text (a hostile one included), are shown as text and are no anchor:
    // a link to a workflow is made only by the dedicated component (next test)
    open({
      "GET /api/pipelines": () =>
        json(
          200,
          pipelines([workflow({ temporal_ui: "http://evil.example/x" })], {
            temporal: { server: "running", ui_url: "http://127.0.0.1:17234", note: null },
          }),
        ),
    });
    await screen.findByRole("table", { name: `Stages of ${WORKFLOW_ID}` });
    await waitFor(() => {
      expect(document.querySelector("[data-temporal-ui-base]")).not.toBeNull();
    });
    const main = screen.getByLabelText("View");
    expect(main.querySelector("[data-temporal-ui]")).toBeNull();
    expect(main.querySelector("[data-temporal-ui-base]")?.textContent).toBe("http://127.0.0.1:17234");
    expect(main.querySelector("[data-temporal-ui-base]")?.closest("a")).toBeNull();
    expect(main.textContent).not.toContain("evil.example");
    expect(main.querySelector("a[href*='evil'], iframe, [src]")).toBeNull();
    expect(main.textContent).toContain("does not embed it");
  });

  it("the workflow's Temporal link is made by the dedicated component from the server's loopback base and the recorded ids", async () => {
    const run = "0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0";
    open({
      "GET /api/pipelines": () =>
        json(
          200,
          // the record's own `temporal_ui` text is not what the link is made from (a hostile one changes nothing)
          pipelines([workflow({ run_id: run, temporal_ui: "http://evil.example/x" })], {
            temporal: { server: "running", ui_url: "http://127.0.0.1:17234", note: null },
          }),
        ),
    });
    await screen.findByRole("table", { name: `Stages of ${WORKFLOW_ID}` });
    await waitFor(() => {
      expect(document.querySelector("[data-temporal-ui-base]")).not.toBeNull();
    });
    const main = screen.getByLabelText("View");
    expect(main.querySelector("[data-temporal-ui]")).toBeNull();
    // the server's address stays text; the one external anchor is the card's link, to this machine, with the run
    expect(main.querySelector("[data-temporal-ui-base]")?.textContent).toBe("http://127.0.0.1:17234");
    const external = await waitFor(() => {
      const found = main.querySelectorAll("a[data-external-link]");
      expect(found.length).toBe(1);
      return found[0] as HTMLAnchorElement;
    });
    expect(external.getAttribute("href")).toBe(`http://127.0.0.1:17234/namespaces/default/workflows/${WORKFLOW_ID}/${run}`);
    expect(external.getAttribute("data-external-link")).toBe("open");
    expect(external.getAttribute("data-external-tool")).toBe("temporal");
    expect(external.getAttribute("rel")).toBe("noopener noreferrer");
    expect(external.getAttribute("target")).toBe("_blank");
    expect(cardOf(WORKFLOW_ID).contains(external)).toBe(true);
    // every other link is the console's own and nothing is embedded
    const others = within(main).queryAllByRole("link").filter((link) => link !== external);
    expect(others.length).toBeGreaterThan(0);
    expect(others.every((link) => link.hasAttribute("data-resource-kind") && !(link.getAttribute("href") ?? "").includes("127.0.0.1"))).toBe(true);
    expect(main.querySelector("iframe, [src]")).toBeNull();
    // the tool has no login and can end or delete workflows: said on the screen
    expect(main.querySelector("[data-temporal-write-note]")?.textContent).toContain("can terminate or delete workflows");
  });

  it("the address in the Temporal panel is the one the links use, not this answer's weaker ui_url", async () => {
    open({
      "GET /api/pipelines": () =>
        json(200, pipelines([workflow()], { temporal: { server: "running", ui_url: "http://127.0.0.1:9999", note: null } })),
    });
    await screen.findByRole("table", { name: `Stages of ${WORKFLOW_ID}` });
    await waitFor(() => {
      expect(document.querySelector("[data-temporal-ui-base]")?.textContent).toBe("http://127.0.0.1:17234");
    });
    expect(document.body.textContent).not.toContain("9999");
  });

  it("the panel shows no address, but the reason, when the stronger reading cannot show the process to be this project's", async () => {
    open({
      "GET /api/pipelines": () =>
        json(200, pipelines([workflow()], { temporal: { server: "running", ui_url: "http://127.0.0.1:17234", note: "recorded process alive; gRPC not probed" } })),
      "GET /api/temporal/server": () => json(200, temporalServer({ server: "unverified", base_url: null, note: "the recorded process could not be shown to be this project's Temporal server: no link is offered" })),
    });
    await screen.findByRole("table", { name: `Stages of ${WORKFLOW_ID}` });
    const panel = document.querySelector("[data-panel='temporal']") as HTMLElement;
    await waitFor(() => {
      expect(panel.querySelector("[data-temporal-link-server]")?.textContent).toMatch(/could not be shown to be this project/);
    });
    expect(panel.querySelector("[data-temporal-ui-base]")).toBeNull();
    expect(document.querySelector("a[data-external-link]")).toBeNull();
  });

  it("a workflow with no recorded run is linked to the workflow's page", async () => {
    open({ "GET /api/pipelines": () => json(200, pipelines([workflow({ run_id: null })])) });
    await screen.findByRole("table", { name: `Stages of ${WORKFLOW_ID}` });
    const external = await waitFor(() => {
      const found = cardOf(WORKFLOW_ID).querySelector("a[data-external-link='open']");
      expect(found).not.toBeNull();
      return found as HTMLAnchorElement;
    });
    expect(external.getAttribute("href")).toBe(`http://127.0.0.1:17234/namespaces/default/workflows/${WORKFLOW_ID}`);
  });

  it("a server that is not running is said so, and the workflow has no link but a reason", async () => {
    open({ "GET /api/temporal/server": () => json(200, temporalServer({ server: "stopped", base_url: null, note: "the Temporal server is not running: no link is offered" })) });
    await screen.findByRole("table", { name: `Stages of ${WORKFLOW_ID}` });
    const server = document.querySelector("[data-temporal-server]") as HTMLElement;
    expect(server.getAttribute("data-temporal-server")).toBe("stopped");
    expect(server.textContent).toContain("the Temporal server is not running: workflow history is not live");
    await waitFor(() => {
      expect(cardOf(WORKFLOW_ID).textContent).toContain("The Temporal server is not running: no link is offered.");
    });
    expect(cardOf(WORKFLOW_ID).querySelector("a[data-external-link]")).toBeNull();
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
                case: "anomaly_demo",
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
                case: "fraud_demo",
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
    fireEvent.change(screen.getByLabelText("Case"), { target: { value: "fraud_demo" } });
    await waitFor(() => {
      expect(calls.map((c) => c.url)).toContain("/api/pipelines?limit=50&offset=0&case=fraud_demo");
    });
    expect(screen.getByTestId("location").textContent).toContain("case=fraud_demo");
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

// ---------------------------------------------------------------------------------------------- Y29: both languages

type Language = "en" | "ja";

/** A running workflow (its ledger job is unknown), a failed one with a quarantined output, an unreadable one, and a record of the latest run. */
function answer() {
  const running = workflow({
    status: "running",
    reason: null,
    ended_at: null,
    temporal_ui: "http://127.0.0.1:17234/namespaces/default/workflows/x",
    stages: [stage("validate", "hit"), stage("split", "hit"), stage("features", "running"), stage("train", "pending"), stage("predict_dev", "pending")],
  });
  const failed = workflow({
    workflow_id: WORKFLOW_ID_B,
    status: "failed",
    reason: "stage_failed",
    stages: [stage("validate", "ran", { reason: "executed", quarantined: true }), stage("train", "failed", { reason: "stage_failed", job_id: "job-fedcba9876543210" })],
  });
  const unreadable = workflow({ workflow_id: "pipeline-anomaly_demo-0000000009-0000000009-000000009", integrity: "unreadable", status: "unreadable", stages: [] });
  return pipelines([running, failed, unreadable], {
    temporal: { server: "running", ui_url: "http://127.0.0.1:17234", note: "recorded process alive; gRPC not probed" },
    last_runs: [
      {
        case: "anomaly_demo",
        integrity: "ok",
        workflow_id: WORKFLOW_ID_B,
        status: "failed",
        started_at: null,
        exit_code: measured("exit_code", 1, "code"),
        training_runs: measured("training_runs", 0),
        wall_seconds: measured("wall_seconds", 4.5, "seconds"),
        ran_stages: [],
        cache_hit_stages: ["validate"],
        source_ids: ["src-000000000001"],
      },
    ],
  });
}

function render(locale: Language, over = {}, path = "/pipelines") {
  const { fetch } = scriptedFetch(readRoutes({ "GET /api/pipelines": () => json(200, answer()), ...over }));
  return renderApp(createApiClient(fetch), path, QUIET_POLLING, { locale });
}
const message = (language: Language, key: string): string => CATALOG_OF[language][key] ?? `MISSING ${key}`;
const englishOnlyTexts = () =>
  Object.keys(CATALOG_OF.en)
    .filter((k) => k.startsWith("views.pipelines."))
    .filter((k) => placeholdersOf(message("en", k)).length === 0 && message("en", k).split(" ").length >= 3 && message("ja", k) !== message("en", k))
    .map((k) => message("en", k));

/** What the screen itself writes in this state (the keys of this view that it shows). */
const SHOWN = [
  "views.pipelines.hint",
  "views.pipelines.case",
  "views.pipelines.all_cases",
  "views.pipelines.refused",
  "views.pipelines.workflows.heading",
  "views.pipelines.stage_note.running",
  "views.pipelines.stage_note.pending",
  "views.pipelines.stage_note.hit",
  "views.pipelines.stage_note.failed",
  "views.pipelines.stages.col_peak_memory",
  "views.pipelines.stages.trained_no",
  "views.pipelines.stages.quarantined",
  "views.pipelines.stages.job_unknown",
  "views.pipelines.card.unreadable",
  "views.pipelines.card.status_basis",
  "views.pipelines.card.basis_running",
  "views.pipelines.card.basis_recorded",
  "views.pipelines.card.new_trainings",
  "views.pipelines.card.temporal_ui",
  "views.pipelines.temporal.heading",
  "views.pipelines.temporal.server",
  "views.pipelines.temporal.ui",
  "views.pipelines.temporal.ui_hint",
  "views.pipelines.temporal.states_hint",
  "views.pipelines.last.heading",
  "views.pipelines.last.col_stages_ran",
];

describe("Pipelines in both languages (Y29)", () => {
  it("English: the existing texts, and no Japanese in the view", async () => {
    const { container } = render("en");
    await screen.findByRole("table", { name: `Stages of ${WORKFLOW_ID}` });
    await waitFor(() => {
      expect(document.querySelector("[data-temporal-ui-base]")).not.toBeNull();
    });
    for (const key of SHOWN) expect(container.textContent).toContain(message("en", key));
    expect(screen.getByRole("heading", { name: "Pipelines" })).toBeTruthy();
    expect(japaneseTexts(container.querySelector("main") as HTMLElement)).toEqual([]);
  });

  it("Japanese: the view's own texts are Japanese and none of its English texts is left", async () => {
    const { container } = render("ja");
    await screen.findByRole("table", { name: new RegExp(WORKFLOW_ID) });
    await waitFor(() => {
      expect(document.querySelector("[data-temporal-ui-base]")).not.toBeNull();
    });
    for (const key of SHOWN) expect(container.textContent).toContain(message("ja", key));
    expect(screen.getByRole("heading", { name: "パイプライン", level: 2 })).toBeTruthy();
    for (const english of englishOnlyTexts()) expect(container.textContent).not.toContain(english);
    // the stage names, the ids and the Temporal address are values: the same words
    expect(document.querySelector(`tr[data-stage='features']`)).not.toBeNull();
    expect(container.querySelector("[data-temporal-ui-base]")?.textContent).toBe("http://127.0.0.1:17234");
    // the Temporal server's own note comes from the backend as it is (the one text that is not translated)
    expect(container.querySelector("[data-temporal-server] .hint[data-i18n-skip]")?.textContent.trim()).toBe("recorded process alive; gRPC not probed");
  });

  it("the values are the same in both languages: ids, statuses, stages, links", async () => {
    const values = async (locale: Language) => {
      const { container, unmount } = render(locale);
      await screen.findByRole("table", { name: new RegExp(WORKFLOW_ID) });
      await waitFor(() => {
        expect(container.querySelector("[data-temporal-ui-base]")).not.toBeNull();
      });
      const seen = {
        cards: Array.from(container.querySelectorAll("[data-workflow-card]")).map((c) => `${c.getAttribute("data-workflow-card")}:${c.getAttribute("data-workflow-status") ?? c.getAttribute("data-integrity")}`),
        stages: Array.from(container.querySelectorAll("tr[data-stage]")).map((r) => `${r.getAttribute("data-stage")}:${r.getAttribute("data-stage-status")}`),
        links: Array.from(container.querySelectorAll("a[data-resource-kind]")).map((a) => (a.getAttribute("href") ?? "").replace(/[?&]lang=ja/, "")),
        cacheStages: container.querySelector("[data-panel='last-runs'] tbody tr td:nth-child(8)")?.textContent,
        ui: container.querySelector("[data-temporal-ui-base]")?.textContent,
      };
      unmount();
      return seen;
    };
    const en = await values("en");
    const ja = await values("ja");
    expect(en.cards).toHaveLength(3);
    expect(en.links.length).toBeGreaterThan(2);
    expect(ja).toEqual(en);
    // the list of stage names is a value, the same in both; "none" for an empty list is console text
    expect(en.cacheStages).toBe("validate");
  });

  it("an empty list of stages is 'none' in English and 'なし' in Japanese", async () => {
    for (const [locale, word] of [["en", "none"], ["ja", "なし"]] as const) {
      const { container, unmount } = render(locale);
      await screen.findByRole("table", { name: new RegExp(WORKFLOW_ID) });
      expect(container.querySelector("[data-panel='last-runs'] tbody tr td:nth-child(7)")?.textContent).toBe(word);
      unmount();
    }
  });

  it("Japanese: an empty list and a list that cannot be read say so in Japanese", async () => {
    const empty = render("ja", { "GET /api/pipelines": () => json(200, pipelines([])) });
    await waitFor(() => {
      expect(empty.container.querySelector("[data-empty]")?.textContent).toBe(message("ja", "views.pipelines.workflows.empty"));
    });
    empty.unmount();
    const unreadable = render("ja", { "GET /api/pipelines": () => json(200, pipelines(null)) });
    await waitFor(() => {
      expect(unreadable.container.querySelector("[data-unreadable]")?.textContent).toContain(message("ja", "views.pipelines.workflows.unreadable_what"));
    });
  });

  // EXPECTED TO HOLD ONLY AFTER Y25 (components), Y26 (the other views) and Y30 (charts) are done: this view puts shared
  // components (the column heads, facts, status badges, the pager, the sources, the stage-flow chart) on the screen, so an
  // English sentence from one of them shows here until those tasks have moved their texts. It is the whole-screen check of
  // ADR-0074 decision 2 (c); the orchestrator runs it at verify time, after all of them finished. Not skipped.
  it("Japanese: the whole screen has no English sentence outside an identifier", async () => {
    const { container } = render("ja");
    await screen.findByRole("table", { name: new RegExp(WORKFLOW_ID) });
    expect(englishSentences(container)).toEqual([]);
  });
});

describe("Pipelines texts are in the catalog (Y29)", () => {
  it("no text is written into the source", () => {
    expect(describeFindings(scanFiles(["src/views/Pipelines.tsx"]))).toBe("");
  });

  it("English and Japanese have the same keys and the same placeholders", () => {
    const keys = (language: Language) => Object.keys(CATALOG_OF[language]).filter((k) => k.startsWith("views.pipelines.")).sort();
    expect(keys("en").length).toBeGreaterThan(50);
    expect(keys("ja")).toEqual(keys("en"));
    for (const key of keys("en")) expect([...placeholdersOf(message("ja", key))].sort()).toEqual([...placeholdersOf(message("en", key))].sort());
  });
});
