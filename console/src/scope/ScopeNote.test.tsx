import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { Scope, ScopeQuery, ScopeSection } from "../api/client";
import { GLOSSARY } from "../glossary";
import { createApiClient, json, renderApp, renderUi, scriptedFetch } from "../testing";
import { candidateItem, candidates, dashboardRows, measured, readRoutes, row, scopedReads, withScope } from "../testFixtures";
import { ScopeNote, SCOPE_SECTIONS, sectionWords } from "./ScopeNote";

const GLOBAL_WORDS = "Global: not filtered by Project";

const SCREENS: readonly (readonly [string, string, string])[] = [
  ["Overview", "/", "overview"],
  ["Cases", "/cases", "cases"],
  ["Models", "/models", "candidates"],
  ["Releases", "/release", "releases"],
  ["Inference", "/inference", "inference"],
  ["Ledger", "/ledger", "ledger"],
  ["Pipelines", "/pipelines", "pipelines"],
  ["Monitoring and review", "/monitoring", "drift"],
];

function open(path: string, scope: Parameters<typeof withScope>[1]) {
  const { fetch, calls } = scriptedFetch(readRoutes(scopedReads(scope)));
  renderApp(createApiClient(fetch), path);
  return calls;
}
const main = () => screen.getByRole("main", { name: "View" });
/** The text of the view without the Overview's kill switch read, which really is global whatever else the fixtures say. */
const textOutsideKillSwitch = () => {
  const copy = main().cloneNode(true) as HTMLElement;
  copy.querySelector("[aria-labelledby='overview-kill']")?.remove();
  return copy.textContent;
};
const notes = (kind: string) => [...main().querySelectorAll(`[data-scope='${kind}']`)] as HTMLElement[];
/** Wait until the screen has read something (a freshness line is shown for an answer). */
const loaded = () => screen.findAllByText(/^as of/, { exact: false }, { timeout: 3000 });

describe.each(SCREENS)("%s: what the Project did to the answer", (_name, path) => {
  it("filtered: says Filtered to <project> / <model>, once per answer, and never the global words", async () => {
    open(`${path}?project=fraud_demo&model=xgboost`, { applied: "filtered", project: "fraud_demo", model: "xgboost" });
    await waitFor(() => {
      expect(notes("filtered").length).toBeGreaterThan(0);
    });
    for (const note of notes("filtered")) {
      expect(note.textContent).toContain("Filtered to fraud_demo / xgboost");
      expect(note.querySelector("[data-info-chip='concept.scope_filtered']")).not.toBeNull();
    }
    expect(textOutsideKillSwitch()).not.toContain("Global: not filtered");
    expect(textOutsideKillSwitch()).not.toContain("全体の情報");
  });

  it("filtered by a project only: names the project and no model", async () => {
    open(`${path}?project=nlp_demo`, { applied: "filtered", project: "nlp_demo" });
    await waitFor(() => {
      expect(notes("filtered").length).toBeGreaterThan(0);
    });
    for (const note of notes("filtered")) expect(note.textContent.startsWith("Filtered to nlp_demo")).toBe(true);
    expect(main().textContent).not.toContain("nlp_demo /");
  });

  it("partial: says Filtered to ... and lists, in words with a chip each, what could not be filtered", async () => {
    open(`${path}?project=fraud_demo&model=lightgbm`, {
      applied: "partial",
      project: "fraud_demo",
      model: "lightgbm",
      unfiltered_sections: ["candidate_scan", "unattributed_candidates", "records"],
    });
    await waitFor(() => {
      expect(notes("partial").length).toBeGreaterThan(0);
    });
    for (const note of notes("partial")) {
      expect(note.textContent).toContain("Filtered to fraud_demo / lightgbm");
      const words = [...note.querySelectorAll("[data-section]")].map((el) => [el.getAttribute("data-section"), el.textContent.trim()]);
      expect(words).toEqual([
        ["candidate_scan", "candidate scan"],
        ["unattributed_candidates", "unattributed candidates"],
        ["records", "records"],
      ]);
      for (const el of note.querySelectorAll("[data-section]")) expect(el.querySelector("[data-info-chip]")).not.toBeNull();
    }
    expect(textOutsideKillSwitch()).not.toContain("Global: not filtered");
  });

  it("global with a project selected: says it is not filtered by Project, prominently, and never Filtered to", async () => {
    open(`${path}?project=anomaly_demo`, { applied: "global", project: "anomaly_demo" });
    await waitFor(() => {
      expect(notes("global").length).toBeGreaterThan(0);
    });
    for (const note of notes("global")) {
      expect(note.textContent).toContain(GLOBAL_WORDS);
      expect(note.classList.contains("notice")).toBe(true); // a bordered notice, not quiet text
      expect(note.querySelector("[data-info-chip='concept.scope_global']")).not.toBeNull();
    }
    expect(main().textContent).not.toContain("Filtered to");
    expect(notes("filtered")).toEqual([]);
  });

  it("global with nothing selected, and none with nothing selected: no note at all", async () => {
    for (const applied of ["global", "none"] as const) {
      const { unmount } = renderApp(createApiClient(scriptedFetch(readRoutes(scopedReads({ applied }))).fetch), path);
      await loaded();
      expect(main().querySelector("[data-scope]"), `${applied} on ${path}`).toBeNull();
      unmount();
    }
  });

  it("none while a project is selected: warns that the selection did not reach the answer (it is not shown as filtered)", async () => {
    open(`${path}?project=vision_demo`, { applied: "none" });
    await waitFor(() => {
      expect(notes("none").length).toBeGreaterThan(0);
    });
    expect(notes("none")[0]?.textContent).toContain("Not filtered: this answer says no Project was applied, although vision_demo is selected.");
    expect(notes("filtered")).toEqual([]);
  });
});

describe("a screen with a global part and a filtered part", () => {
  it("Ledger: the budget is global, the jobs are filtered, the queue aggregates say they are not", async () => {
    const jobs = (key: string) => key === "GET /api/ledger/jobs";
    const budget = (key: string) => key === "GET /api/ledger/budget";
    renderApp(
      createApiClient(
        scriptedFetch(
          readRoutes({
            ...scopedReads({ applied: "global", project: "fraud_demo" }, budget),
            ...scopedReads({ applied: "partial", project: "fraud_demo", unfiltered_sections: ["aggregates"] }, jobs),
          }),
        ).fetch,
      ),
      "/ledger?project=fraud_demo",
    );
    const panel = (name: string) => screen.getByRole("heading", { name }).closest("section") as HTMLElement;
    await screen.findByRole("heading", { name: "Queue aggregates" });
    await waitFor(() => {
      expect(panel("Budget").querySelector("[data-scope='global']")).not.toBeNull();
    });
    expect(panel("Budget").querySelector("[data-scope='filtered'], [data-scope='partial']")).toBeNull();
    const aggregates = panel("Queue aggregates").querySelector("[data-scope='partial']") as HTMLElement;
    expect(aggregates.textContent).toContain("Filtered to fraud_demo, except:");
    expect(aggregates.textContent).toContain("aggregates");
    const jobsPanel = await screen.findByRole("heading", { name: "Jobs" });
    expect((jobsPanel.closest("section") as HTMLElement).querySelector("[data-scope='partial']")).not.toBeNull();
  });

  it("Overview: the kill switch read is shown as global when a project is selected, whatever else the page shows", async () => {
    renderApp(createApiClient(scriptedFetch(readRoutes()).fetch), "/?project=fraud_demo");
    const section = (await screen.findByRole("heading", { name: "Kill switch, read now" })).closest("section") as HTMLElement;
    await waitFor(() => {
      expect(within(section).getByText(GLOBAL_WORDS)).toBeTruthy();
    });
  });
});

describe("the words of a partial answer", () => {
  it("has a glossary entry for every section the backend can leave unfiltered, and shows each in words with its chip", () => {
    for (const section of SCOPE_SECTIONS) {
      const { unmount } = renderUi(<ScopeNote scope={{ applied: "partial", project: "fraud_demo", model: null, unfiltered_sections: [section as ScopeSection] }} />, {
        path: "/?project=fraud_demo",
      });
      const word = document.querySelector(`[data-section='${section}']`) as HTMLElement;
      expect(word.textContent.trim(), section).toBe(sectionWords(section));
      const chip = word.querySelector("[data-info-chip]") as HTMLElement;
      expect(GLOSSARY[chip.getAttribute("data-info-chip") ?? ""], section).toBeDefined();
      expect(chip.getAttribute("data-info-missing"), section).toBe("false");
      unmount();
    }
  });
});

describe("an answer whose scope contradicts what was sent", () => {
  const SENT: ScopeQuery = { project: "anomaly_demo", model: "iforest" };
  const warning = () => document.querySelector<HTMLElement>("[data-scope='mismatch']");
  const draw = (scope: Scope, sent: ScopeQuery | undefined = SENT, path = "/?project=anomaly_demo&model=iforest") =>
    renderUi(<ScopeNote scope={scope} sent={sent} />, { path });
  const scope = (applied: Scope["applied"], project: NonNullable<Scope["project"]> | null, model: NonNullable<Scope["model"]> | null, sections: ScopeSection[] = []): Scope => ({
    applied,
    project,
    model,
    unfiltered_sections: sections,
  });

  it.each([
    ["filtered", scope("filtered", "fraud_demo", "xgboost"), "another project and model"],
    ["filtered", scope("filtered", "fraud_demo", null), "another project, no model"],
    ["filtered", scope("filtered", "anomaly_demo", null), "the project right, the model dropped"],
    ["filtered", scope("filtered", "anomaly_demo", "robust-distance"), "the project right, another model"],
    ["filtered", scope("filtered", null, null), "no project at all"],
    ["partial", scope("partial", "fraud_demo", "xgboost", ["model"]), "another project and model"],
    ["partial", scope("partial", "anomaly_demo", null, ["records"]), "the model dropped"],
    ["global", scope("global", "fraud_demo", null), "a global answer that echoes another project"],
    ["global", scope("global", "anomaly_demo", null), "a global answer that dropped the model"],
    ["global", scope("global", null, null), "a global answer that echoes nothing"],
    ["none", scope("none", "fraud_demo", null), "an answer of no filter that echoes a project (nothing asked: see below)"],
  ])("%s, %s: a strong warning with asked and answered, no claim of filtering", (applied, answered) => {
    const sent = applied === "none" ? {} : SENT;
    draw(answered, sent, applied === "none" ? "/" : "/?project=anomaly_demo&model=iforest");
    const box = warning();
    expect(box, "a warning").not.toBeNull();
    expect(box?.getAttribute("role")).toBe("alert");
    expect(box?.classList.contains("notice-error")).toBe(true);
    expect(box?.textContent).toContain("The answer does not match your selection");
    expect(box?.textContent).toContain("do not trust it");
    expect(box?.textContent).toContain(`[${applied}]`);
    expect(box?.textContent).toContain(applied === "none" ? "asked: all projects" : "asked: anomaly_demo / iforest");
    expect(box?.querySelector("[data-info-chip='concept.scope_mismatch']")).not.toBeNull();
    expect(document.body.textContent).not.toContain("Filtered to");
    expect(document.body.textContent).not.toContain("Global: not filtered");
    expect(document.querySelector("[data-scope='filtered'], [data-scope='partial'], [data-scope='global']")).toBeNull();
  });

  it("none after a Project was sent is the 'not applied' warning, not a mismatch", () => {
    draw(scope("none", null, null));
    expect(document.querySelector("[data-scope='none']")).not.toBeNull();
    expect(warning()).toBeNull();
  });

  it.each([
    ["filtered", scope("filtered", "anomaly_demo", "iforest")],
    ["partial", scope("partial", "anomaly_demo", "iforest", ["model"])],
    ["global", scope("global", "anomaly_demo", "iforest")],
  ])("a %s answer that echoes the selection is not a mismatch", (kind, answered) => {
    draw(answered);
    expect(warning()).toBeNull();
    expect(document.querySelector(`[data-scope='${kind}']`)).not.toBeNull();
  });

  it("compares with what was SENT, not with the address now (the address may have moved while the answer was on its way)", () => {
    // sent: fraud. the address now says anomaly/iforest. the answer is fraud_demo's, and says so: no alarm
    draw(scope("filtered", "fraud_demo", null), { project: "fraud_demo" });
    expect(warning()).toBeNull();
    expect(document.body.textContent).toContain("Filtered to fraud_demo");
    // sent: anomaly. the answer is fraud_demo's: alarm, whatever the address says
  });

  it("warns when the selection is none and the answer says it filtered", () => {
    draw(scope("filtered", "fraud_demo", null), {}, "/");
    expect(warning()?.textContent).toContain("asked: all projects, answered: fraud_demo (all models) [filtered]");
  });

  it.each(SCREENS)("%s: a contradicting answer is a warning on the screen too, and the screen claims no filtering", async (_name, path) => {
    open(`${path}?project=anomaly_demo&model=iforest`, { applied: "filtered", project: "fraud_demo", model: "xgboost" });
    await waitFor(() => {
      expect(main().querySelector("[data-scope='mismatch']")).not.toBeNull();
    });
    expect(main().textContent).not.toContain("Filtered to");
    expect(main().querySelector("[data-scope='filtered'], [data-scope='partial']")).toBeNull();
  });

  it("Models: asked anomaly_demo / iforest, answered fraud_demo: the table is still the answer's, marked as not trusted", async () => {
    const routes = readRoutes({
      "GET /api/candidates": () =>
        json(200, withScope(candidates([candidateItem({ case: "fraud_demo", model_id: "xgboost" })]), { applied: "filtered", project: "fraud_demo" })),
    });
    renderApp(createApiClient(scriptedFetch(routes).fetch), "/models?project=anomaly_demo&model=iforest");
    const box = await screen.findByRole("alert");
    expect(box.textContent).toContain("asked: anomaly_demo / iforest, answered: fraud_demo (all models) [filtered]");
  });
});

describe("the header of a dashboard answer under a Project", () => {
  const rows = () => dashboardRows([row("row-0000000000e1", { section: "latency", family: "operational", dimensions: { case: "fraud_demo" }, values: [measured("latency_p95", 12.5, "ms")] })]);
  const openInference = (path: string) =>
    renderApp(
      createApiClient(
        scriptedFetch(
          readRoutes({
            "GET /api/inference": () =>
              json(200, withScope({ ...rows(), problems: ["ledger_busy"], ledger: { present: false } }, { applied: "filtered", project: "fraud_demo" })),
          }),
        ).fetch,
      ),
      path,
    );

  it("says the ledger and problem lines describe the whole read, not the Project, with a chip", async () => {
    openInference("/inference?project=fraud_demo");
    await screen.findByText(/ledger: not present/);
    const labels = [...main().querySelectorAll("[data-whole-read]")];
    expect(labels).toHaveLength(2); // the freshness line, and the problems notice
    expect(labels[0]?.textContent).toContain("whole read, not filtered by Project");
    expect(labels[0]?.querySelector("[data-info-chip='concept.scope_whole_read']")).not.toBeNull();
    expect(labels[1]?.textContent).toContain("Whole read, not filtered by Project.");
    const notice = labels[1]?.closest(".notice") as HTMLElement;
    expect(notice.textContent).toContain("The read model could not read: ledger busy");
    // and next to the filtered note, in the same block
    expect(main().querySelector(".freshness [data-scope='filtered']")).not.toBeNull();
  });

  it("says nothing of the kind with no Project selected", async () => {
    openInference("/inference");
    await screen.findByText(/ledger: not present/);
    expect(main().querySelector("[data-whole-read]")).toBeNull();
  });

  it("a list that is not a dashboard answer (the candidates) has no such label", async () => {
    open("/models?project=fraud_demo", { applied: "filtered", project: "fraud_demo" });
    await screen.findByRole("table", { name: "Candidates" });
    expect(main().querySelector("[data-whole-read]")).toBeNull();
  });

  it("the label goes with the Project: selecting one adds it", async () => {
    openInference("/inference");
    await screen.findByText(/ledger: not present/);
    fireEvent.change(screen.getByLabelText("Project"), { target: { value: "fraud_demo" } });
    await waitFor(() => {
      expect(main().querySelectorAll("[data-whole-read]").length).toBe(2);
    });
  });
});
