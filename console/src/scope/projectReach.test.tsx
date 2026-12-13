import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { killSwitch, readRoutes } from "../testFixtures";

const GLOBAL_WORDS = "Global: not filtered by Project";
const panelOf = (heading: string) => screen.getByRole("heading", { name: heading }).closest("section") as HTMLElement;
const reach = (root: ParentNode) => [...root.querySelectorAll<HTMLElement>("[data-scope-reach]")];

async function open(path: string, state: "clear" | "set" = "clear") {
  const { fetch, calls } = scriptedFetch(readRoutes({ "GET /api/kill-switch": () => json(200, killSwitch(state)) }));
  renderApp(createApiClient(fetch), path);
  await waitFor(() => {
    expect(screen.getByTestId("operations-bar").getAttribute("data-operations")).toBe("open");
  });
  return calls;
}

/** Fill the fields of an operation panel and open its confirmation step. */
function confirmStep(panel: HTMLElement, fields: Record<string, string>): HTMLElement {
  for (const [label, value] of Object.entries(fields)) fireEvent.change(within(panel).getByLabelText(label), { target: { value } });
  fireEvent.click(within(panel).getByRole("button", { name: "Review and confirm" }));
  expect(panel.getAttribute("data-phase")).toBe("confirm");
  return panel;
}

describe("what is not limited by the selected Project, on the Operations screen and in the banner", () => {
  it("the kill switch panel says it is factory-wide, with the Overview's words and a chip", async () => {
    await open("/operations?project=fraud_demo");
    const panel = panelOf("Kill switch");
    const notes = reach(panel).filter((n) => n.closest(".action-panel") === null);
    expect(notes).toHaveLength(1);
    expect(notes[0]?.textContent).toContain(GLOBAL_WORDS);
    expect(notes[0]?.textContent).toContain("not limited to fraud_demo: Stop and Resume apply to every project");
    expect(notes[0]?.querySelector("[data-info-chip='concept.scope_global']")).not.toBeNull();
  });

  it("the banner on every page carries a compact note while a Project is selected, and none otherwise", async () => {
    for (const path of ["/operations", "/models", "/"]) {
      const { unmount } = renderApp(createApiClient(scriptedFetch(readRoutes()).fetch), `${path}?project=vision_demo`);
      const banner = await screen.findByRole("status", { name: "Kill switch" });
      const note = banner.closest(".killswitch-row")?.querySelector("[data-scope-reach='kill-switch']");
      expect(note?.textContent, path).toContain("Global: the kill switch is not filtered by Project (vision_demo is selected");
      expect(note?.querySelector("[data-info-chip='concept.scope_global']"), path).not.toBeNull();
      // the note is outside the live region: a change of the switch is announced without it
      expect(banner.contains(note ?? null)).toBe(false);
      unmount();
    }
    renderApp(createApiClient(scriptedFetch(readRoutes()).fetch), "/models");
    await screen.findByRole("status", { name: "Kill switch" });
    expect(document.querySelector("[data-scope-reach]")).toBeNull();
  });

  it("Stop and Resume say, in the confirmation, that they are factory-wide", async () => {
    await open("/operations?project=fraud_demo");
    const stop = confirmStep(document.querySelector("[data-panel='ops-stop']") as HTMLElement, { Reason: "maintenance window" });
    const inStop = reach(stop.querySelector(".impact") ?? stop);
    expect(inStop.map((n) => n.textContent).join(" ")).toContain("Stop is factory-wide, not limited to fraud_demo");
    expect(inStop[0]?.querySelector("[data-info-chip]")).not.toBeNull();
  });

  it("Resume says it too", async () => {
    await open("/operations?project=nlp_demo", "set");
    await screen.findByText("The kill switch is set.");
    const resume = confirmStep(document.querySelector("[data-panel='ops-resume']") as HTMLElement, { Reason: "maintenance window" });
    expect(reach(resume).map((n) => n.textContent).join(" ")).toContain("Resume is factory-wide, not limited to nlp_demo");
  });

  it.each([
    ["ops-cancel-job", { "Job id": "job-0123456789abcdef", Reason: "stuck" }, "This job is named by its id; it is not limited to anomaly_demo."],
    [
      "ops-cancel-workflow",
      { "Workflow id": "pipeline-anomaly_demo-0123456789-0123456789-012345678", Reason: "stuck" },
      "This workflow is named by its id; it is not limited to anomaly_demo.",
    ],
    [
      "ops-review-decide",
      { "Item id": `ri-${"0".repeat(24)}`, "Revision you saw": "0", "Reason code": "unsure" },
      "This item is named by its id; it is not limited to anomaly_demo.",
    ],
  ])("%s: the confirmation says its target is not limited to the Project", async (selector, fields, sentence) => {
    await open("/operations?project=anomaly_demo");
    const panel = confirmStep(document.querySelector(`[data-panel='${selector}']`) as HTMLElement, fields);
    const notes = reach(panel);
    expect(notes).toHaveLength(1);
    expect(notes[0]?.textContent).toContain(sentence);
    expect(notes[0]?.textContent).toContain(GLOBAL_WORDS);
  });

  it("the cancel and review groups carry their own note before any confirmation", async () => {
    await open("/operations?project=anomaly_demo");
    expect(reach(panelOf("Cancel"))[0]?.textContent).toContain("A job id or a workflow id names one job or workflow of any project; it is not limited to anomaly_demo.");
    expect(reach(panelOf("Review queue"))[0]?.textContent).toContain("An item id names one review item of any project; it is not limited to anomaly_demo.");
  });

  it("nothing of the kind is shown on the screen with no Project selected, and nothing was written", async () => {
    const calls = await open("/operations");
    const confirm = confirmStep(document.querySelector("[data-panel='ops-stop']") as HTMLElement, { Reason: "maintenance window" });
    expect(reach(document.body)).toEqual([]);
    expect(confirm.textContent).not.toContain("not limited to");
    // opening the screen and a confirmation sent no write
    expect(calls.every((c) => c.method === "GET")).toBe(true);
  });

  it("the writes of an operation carry no project: the selection is words only", async () => {
    const { fetch, calls } = scriptedFetch(readRoutes());
    renderApp(createApiClient(fetch), "/operations?project=fraud_demo&model=xgboost");
    await waitFor(() => {
      expect(screen.getByTestId("operations-bar").getAttribute("data-operations")).toBe("open");
    });
    const panel = confirmStep(document.querySelector("[data-panel='ops-stop']") as HTMLElement, { Reason: "maintenance window" });
    expect(calls.filter((c) => c.method !== "GET")).toEqual([]);
    expect(panel.querySelector("button.danger")).not.toBeNull();
  });
});
