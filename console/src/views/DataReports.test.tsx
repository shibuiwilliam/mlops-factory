import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { ScreenState } from "../testFixtures";
import * as fx from "../testFixtures";
import { describeFindings, scanFiles } from "../i18n/scan";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import {
  DIGEST_A,
  DIGEST_B,
  DIGEST_C,
  cardItem,
  caseRun,
  caseRuns,
  caseStep,
  dataCards,
  dataManifests,
  doneStep,
  localCardStore,
  manifestItem,
  missingCard,
  readRoutes,
  refusedManifest,
} from "../testFixtures";

function open(over = {}, path = "/data") {
  const { fetch, calls } = scriptedFetch(readRoutes(over));
  renderApp(createApiClient(fetch), path);
  return calls;
}
const view = () => screen.getByLabelText("View");
const ready = async () => {
  await screen.findByRole("table", { name: "Data manifests, in the order of their file names" });
  await screen.findByRole("table", { name: "Cards at their fixed places, per case" });
  await screen.findByRole("table", { name: "Recorded steps of the case runs" });
};
const one = (selector: string) => view().querySelector(selector) as HTMLElement;
const line = (row: HTMLElement, name: string) => row.querySelector(`[data-line='${name}']`) as HTMLElement;

describe("DataReports", () => {
  it("reads the three lists and shows a manifest's source, license, SHA-256 and counts", async () => {
    const calls = open();
    await ready();
    const urls = calls.map((c) => c.url);
    expect(urls).toContain("/api/data/manifests?limit=50&offset=0");
    expect(urls).toContain("/api/data/cards");
    expect(urls).toContain("/api/data/runs");
    const row = one("tr[data-manifest='ai4i2020']");
    expect(row.textContent).toContain("UCI Machine Learning Repository");
    expect(row.textContent).toContain("CC BY 4.0");
    expect(row.textContent).toContain("https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip");
    expect(line(row, "rows").textContent).toBe("rows 10000");
    expect(line(row, "excluded-rows").textContent).toBe("excluded rows 203");
    expect(line(row, "file-count").textContent).toBe("files 2");
    expect(row.querySelector("[data-split='<NA>']")?.textContent).toBe("no split: 0");
    expect(row.querySelector(`[data-digest='${DIGEST_C}']`)).not.toBeNull();
    expect(row.querySelector(`[data-digest='${DIGEST_A}']`)).not.toBeNull();
    // a file of the operator area is counted and nothing of it is shown
    expect(row.querySelector("[data-file-state='operator_area']")?.textContent).toBe("operator area: not shown");
    expect(line(row, "operator-files").textContent).toBe("files in the operator area 1");
    // no manifest or digest is a link to a screen that does not exist; the case is a link
    expect(row.querySelector("a[data-resource-kind='case']")?.getAttribute("href")).toBe("/cases/anomaly_demo");
  });

  it("tells a count that is not recorded, one that is invalid and a recorded 0 apart", async () => {
    const item = manifestItem({ row_count: null, exclusion_count: 0, excluded_row_count: 0, parent_count: null, note_count: null, split_counts: null, invalid_fields: ["parents", "split_counts"] });
    open({ "GET /api/data/manifests": () => json(200, dataManifests([item])) });
    await ready();
    const row = one("tr[data-manifest='ai4i2020']");
    expect(line(row, "rows").textContent).toBe("rows not recorded");
    expect(line(row, "exclusions").textContent).toBe("exclusion entries 0");
    expect(line(row, "parents").textContent).toBe("parent manifests invalid (stored, not shown)");
    expect(line(row, "splits").textContent).toBe("rows by split invalid (stored, not shown)");
    expect(line(row, "notes").textContent).toBe("notes (text not shown) not recorded");
    expect(row.querySelector("[data-invalid-fields]")?.textContent).toContain("parents, split_counts");
  });

  it("keeps a count that is there beside an entry that is not valid, and says an empty split record in words", async () => {
    const item = manifestItem({ invalid_fields: ["files", "exclusions", "split_counts"], excluded_row_count: null, split_counts: [{ split_name: "train", split_name_length: null, row_count: null }] });
    const none = manifestItem({ file_asset_id: "sms-spam", split_counts: [] });
    open({ "GET /api/data/manifests": () => json(200, dataManifests([item, none])) });
    await ready();
    const row = one("tr[data-manifest='ai4i2020']");
    expect(line(row, "file-count").textContent).toBe("files 2");
    expect(line(row, "exclusions").textContent).toBe("exclusion entries 1");
    expect(line(row, "excluded-rows").textContent).toBe("excluded rows invalid (stored, not shown)");
    expect(row.querySelector("[data-split='train']")?.textContent).toBe("train: invalid (stored, not shown)");
    expect(line(one("tr[data-manifest='sms-spam']"), "splits").textContent).toBe("rows by split the manifest records no split");
  });

  it("shows a refused manifest with why, nothing of its content, and does not hide the others", async () => {
    open({ "GET /api/data/manifests": () => json(200, dataManifests([manifestItem(), refusedManifest()])) });
    await ready();
    const bad = one("tr[data-manifest='text-sha256:1111111111111111']");
    expect(bad.getAttribute("data-manifest-state")).toBe("refused");
    expect(bad.textContent).toContain("refused: a symbolic link is on the way to it");
    expect(bad.textContent).toContain("(21 characters, not shown)");
    expect(bad.querySelectorAll("td .none")).toHaveLength(7);
    expect(bad.textContent).not.toMatch(/rows 0|files 0|not recorded/);
    expect(one("tr[data-manifest='ai4i2020']")).not.toBeNull();
    expect(one("[data-panel='data-manifests'] [data-refused-count] [data-metric='refused']").textContent).toContain("1");
  });

  it("says a manifest that breaks the contract or names another id", async () => {
    const item = manifestItem({ contract_check: "invalid", manifest_digest: null, name_matches: false, asset_id: "bike-sharing", publisher: "text-sha256:2222222222222222", publisher_length: 7 });
    open({ "GET /api/data/manifests": () => json(200, dataManifests([item])) });
    await ready();
    const row = one("tr[data-manifest='ai4i2020']");
    expect(row.querySelector("[data-contract-invalid]")).not.toBeNull();
    expect(row.querySelector("[data-name-differs]")).not.toBeNull();
    expect(row.querySelector("[data-recorded-id]")?.textContent).toBe("bike-sharing");
    expect(line(row, "manifest-digest").textContent).toContain("none: the contract is not satisfied");
    expect(line(row, "publisher").textContent).toContain("(7 characters, not shown)");
  });

  it("a missing manifest directory is said as missing, not as unreadable and not as an empty list", async () => {
    open({ "GET /api/data/manifests": () => json(200, dataManifests(null, { store: "missing", problem: null })) });
    await screen.findByText(/no manifest is recorded in this project/);
    const panel = one("[data-panel='data-manifests']");
    expect(panel.querySelector("[data-unreadable]")).toBeNull();
    expect(panel.querySelector("[data-empty]")).toBeNull();
    expect(panel.querySelector("table[data-manifests]")).toBeNull();
    expect(panel.querySelector("[data-metric='total']")?.getAttribute("data-state") ?? "not_measured").toBe("not_measured");
  });

  it.each([
    ["refused", "symlink_in_path", "The console does not read the manifest directory: a symbolic link is on the way to it."],
    ["unreadable", "unreadable", "the manifest directory cannot be read: it cannot be read."],
  ] as const)("a %s manifest directory is an unreadable panel, never an empty list", async (store, problem, sentence) => {
    open({ "GET /api/data/manifests": () => json(200, dataManifests(null, { store, problem })) });
    await screen.findByText("Unreadable: the data manifests");
    const panel = one("[data-panel='data-manifests']");
    expect(panel.querySelector("[data-store]")?.textContent).toBe(sentence);
    expect(panel.querySelector("[data-empty]")).toBeNull();
    expect(panel.querySelector("table[data-manifests]")).toBeNull();
  });

  it("an empty directory, a cut list and a page beyond the window are three different sentences", async () => {
    open({ "GET /api/data/manifests": () => json(200, dataManifests([])) });
    expect((await screen.findByText("The manifest directory holds no manifest file.")).closest("[data-empty]")).not.toBeNull();
  });

  it("a page after the last file says so, and is not said to be an empty directory", async () => {
    open({ "GET /api/data/manifests": () => json(200, dataManifests([], { total: fx.measured("total", 3), offset: 50 })) }, "/data?offset=50");
    expect((await screen.findByText("This page starts after the last manifest file.")).closest("[data-past-end]")).not.toBeNull();
    expect(one("[data-panel='data-manifests'] [data-empty]")).toBeNull();
  });

  it("shows the number of operator files as 0 when it is 0, and as not known when it is not given", async () => {
    const zero = manifestItem({ file_asset_id: "sms-spam", operator_file_count: 0 });
    const unknown = manifestItem({ operator_file_count: null });
    open({ "GET /api/data/manifests": () => json(200, dataManifests([unknown, zero])) });
    await ready();
    expect(line(one("tr[data-manifest='sms-spam']"), "operator-files").textContent).toBe("files in the operator area 0");
    expect(line(one("tr[data-manifest='ai4i2020']"), "operator-files").textContent).toBe("files in the operator area number not known");
  });

  it("says the exact number of manifests that are not listed, and that a page beyond the list says nothing about existence", async () => {
    open({ "GET /api/data/manifests": () => json(200, dataManifests([], { total: fx.measured("total", 507), not_listed: 7, beyond_window: true })) }, "/data?offset=500");
    await screen.findByText(/does not mean that no manifest exists/);
    expect(one("[data-truncated]").textContent).toMatch(/not listed: ?7$/);
    expect(one("[data-panel='data-manifests'] [data-empty]")).toBeNull();
  });

  it("shows the cards of the fixed places, a card with no file as not generated, and the headings only", async () => {
    open();
    await ready();
    const model = one("table[data-cards] tr[data-card='model_card'][data-card-case='anomaly_demo']");
    expect(model.textContent).toContain("docs/dev/report/cards/anomaly_demo/model-card.md");
    expect([...model.querySelectorAll("[data-section]")].map((s) => s.textContent)).toEqual(["Identity", "Data", "Data limits"]);
    expect(model.querySelector("a[data-resource-kind='candidate']")?.getAttribute("href")).toBe(`/models/${DIGEST_A}`);
    expect(model.querySelector(`[data-digest='${DIGEST_B}']`)).not.toBeNull();
    const split = one("table[data-cards] tr[data-place='split_card']");
    expect(split.textContent).toContain("a Data Card names no model");
    expect(split.textContent).toContain("no candidate line in the form the generators write");
    expect(split.querySelector("[data-other-headings]")?.textContent).toBe("Other headings (not shown): 2");
    const gone = one("table[data-cards] tr[data-card-case='fraud_demo']");
    expect(gone.getAttribute("data-card-state")).toBe("not_generated");
    expect(gone.textContent).toContain("not generated");
    expect([...gone.querySelectorAll("td .none")].map((n) => n.textContent)).toEqual(["no file", "no file", "no file", "no file", "no file"]);
    expect(gone.textContent).not.toMatch(/\b0\b/);
  });

  it("a candidate is a link only when its document verifies, and an unreadable one is not said to be absent", async () => {
    const slots = [
      cardItem({ candidate_state: "unreadable" }),
      cardItem({ case: "fraud_demo", candidate_state: "not_found", candidate: DIGEST_B }),
      cardItem({ case: "vision_demo", candidate_line: "several", candidate: null, candidate_state: null }),
      cardItem({ case: "nlp_demo", card_state: "refused", problem: "linked_file", title_state: null, section_ids: null, candidate_line: null, candidate: null, file_digest: null, size_bytes: null, model_id: null }),
      cardItem({ case: "forecast_demo", card_state: "unreadable", problem: "unreadable", title_state: null, section_ids: null, candidate_line: null, candidate: null, file_digest: null, size_bytes: null, model_id: null }),
      cardItem({ case: "recommendation_demo", title_state: "not_utf8", section_ids: null, other_heading_count: null, candidate_line: null, candidate: null, model_id: null }),
    ];
    open({ "GET /api/data/cards": () => json(200, dataCards({ slots, local_cards: [] })) });
    await ready();
    const row = (name: string) => one(`table[data-cards] tr[data-card-case='${name}']`);
    expect(row("anomaly_demo").querySelector("a[data-resource-kind='candidate']")).toBeNull();
    expect(row("anomaly_demo").textContent).toContain("its document cannot be read");
    expect(row("anomaly_demo").textContent).not.toContain("no document of it was found");
    expect(row("fraud_demo").querySelector("a[data-resource-kind='candidate']")).toBeNull();
    expect(row("fraud_demo").textContent).toContain("no document of it was found");
    expect(row("vision_demo").textContent).toContain("several candidate lines: none is shown");
    expect(row("nlp_demo").textContent).toContain("refused: the file has a second name (a hard link)");
    expect(row("nlp_demo").textContent).not.toContain("not generated");
    expect(row("forecast_demo").textContent).toContain("cannot be read");
    expect(row("forecast_demo").textContent).not.toMatch(/not generated|no file/);
    expect(row("recommendation_demo").textContent).toContain("not readable as UTF-8 text");
    expect(row("recommendation_demo").textContent).not.toContain("no recognised heading");
    expect(row("recommendation_demo").textContent).not.toContain("no candidate line");
  });

  it("a change time of a file that the console does not show is not shown, never said to be not recorded", async () => {
    open({ "GET /api/data/cards": () => json(200, dataCards({ slots: [cardItem({ modified_at: null })] })) });
    await ready();
    expect(line(one("table[data-cards] tr[data-card-case='anomaly_demo']"), "modified").textContent).toBe("file changed not shown");
  });

  it("says when the candidate of a local card differs from the one in its file name", async () => {
    open({ "GET /api/data/cards": () => json(200, dataCards({ local_cards: [cardItem({ place: "local_card", name_digest_prefix: "b".repeat(16), name_matches_candidate: false })] })) });
    await ready();
    expect(one("table[data-cards] tr[data-place='local_card'] [data-name-differs]").textContent).toContain("differs from the one in its file name");
  });

  it("an empty local list is said to be empty only when every directory could be looked at", async () => {
    const stores = [localCardStore("anomaly_demo", { store: "unreadable", problem: "unreadable", card_count: null, not_listed: null, unrecognised_count: null }), localCardStore("fraud_demo", { card_count: 0 })];
    open({ "GET /api/data/cards": () => json(200, dataCards({ local_stores: stores, local_cards: [] })) });
    await ready();
    expect(one("[data-panel='data-cards'] [data-empty-unknown]")).not.toBeNull();
    expect(one("[data-panel='data-cards'] [data-empty]")).toBeNull();
    const bad = one("tr[data-card-store='anomaly_demo']");
    expect(bad.textContent).toContain("cannot be read: it cannot be read");
    expect(bad.querySelectorAll(".none")).toHaveLength(3);
    expect(bad.textContent).not.toMatch(/\b0\b/);
    expect(one("tr[data-card-store='fraud_demo']").textContent).toMatch(/listed000/);
  });

  it("a card directory that does not exist is said to be none, not 0 and not withheld", async () => {
    open();
    await ready();
    const missing = one("tr[data-card-store='fraud_demo']");
    expect([...missing.querySelectorAll("td .none")].map((n) => n.textContent)).toEqual(["no directory", "no directory", "no directory"]);
    expect(missing.textContent).not.toMatch(/\b0\b|not shown/);
  });

  it("shows each step's state, and no value for a step that was not run or is unknown", async () => {
    const steps = [
      doneStep("setup"),
      caseStep("doctor", { step_state: "unfinished", attempt_count: 1 }),
      caseStep("fetch", { step_state: "waiting_human", attempt_count: 1, exit_code: 75 }),
      caseStep("check", { step_state: "unknown", attempt_count: null }),
      caseStep("demo"),
      caseStep("acceptance", { step_state: "failed", attempt_count: 3, exit_code: null, invalid_fields: ["exit_code", "duration_seconds"] }),
    ];
    open({ "GET /api/data/runs": () => json(200, caseRuns([caseRun({ steps, run_state: "unknown", done_count: null })])) });
    await ready();
    const row = one("table[data-case-runs='case_run'] tr[data-run-case='anomaly_demo']");
    const cell = (step: string) => row.querySelector(`td[data-step='${step}']`) as HTMLElement;
    expect(line(cell("setup"), "exit-code").textContent).toBe("exit code 0");
    expect(line(cell("setup"), "duration").querySelector(".num")?.textContent).toBe("12.346");
    expect(line(cell("setup"), "duration").querySelector(".num")?.getAttribute("data-raw")).toBe("12.3456");
    expect(cell("doctor").textContent).toContain("attempt recorded, not finished (whether it still runs is not checked)");
    expect(line(cell("doctor"), "exit-code").textContent).toBe("exit code not recorded");
    expect(cell("fetch").textContent).toContain("waiting for a person");
    expect(cell("check").textContent).toBe("unknown");
    expect(cell("demo").textContent).toBe("not run");
    expect(line(cell("acceptance"), "exit-code").textContent).toBe("exit code invalid (stored, not shown)");
    expect(line(cell("acceptance"), "duration").textContent).toBe("seconds invalid (stored, not shown)");
    expect(line(cell("acceptance"), "rss").textContent).toBe("peak memory (MiB) not recorded");
    expect(row.querySelector("[data-done]")?.textContent).toBe("number not known");
    expect(row.textContent).not.toMatch(/0 of 6/);
  });

  it("shows a case with no record as not run, with no profile", async () => {
    open();
    await ready();
    const row = one("table[data-case-runs='offline_replay'] tr[data-run-case='fraud_demo']");
    expect(row.getAttribute("data-run-profile")).toBe("none");
    expect(row.querySelector("[data-profile-basis='none']")?.textContent).toBe("no record of this case for this kind of run");
    expect(row.querySelector("[data-done]")?.textContent).toBe("0 of 2");
    expect([...row.querySelectorAll("td[data-step]")].map((c) => c.textContent)).toEqual(["not run", "not run"]);
  });

  it.each([
    ["unreadable", "unreadable", "the control ledger cannot be read: it cannot be read."],
    ["refused", "not_a_file", "The console does not read the control ledger: it is not a regular file."],
  ] as const)("a %s ledger is an unreadable panel: no step is said to be not run and no count is 0", async (store, problem, sentence) => {
    open({ "GET /api/data/runs": () => json(200, caseRuns(null, { store, problem })) });
    await screen.findByText("Unreadable: the case runs");
    const panel = one("[data-panel='data-runs']");
    expect(panel.querySelector("[data-store]")?.textContent).toBe(sentence);
    expect(panel.querySelector("table[data-case-runs]")).toBeNull();
    expect(panel.textContent).not.toContain("not run");
    expect(panel.querySelector("[data-unattributed]")?.textContent).toContain("not measured");
    expect(panel.querySelector("[data-unattributed]")?.textContent).not.toMatch(/\b0\b/);
  });

  it("a missing ledger says nothing was recorded, with no table and no unreadable panel", async () => {
    open({ "GET /api/data/runs": () => json(200, caseRuns(null, { store: "missing", problem: null })) });
    await screen.findByText(/no case run is recorded in this project/);
    expect(one("[data-panel='data-runs'] [data-unreadable]")).toBeNull();
    expect(one("[data-panel='data-runs'] table[data-case-runs]")).toBeNull();
  });

  it("says when the ledger read was cut", async () => {
    open({ "GET /api/data/runs": () => json(200, caseRuns(undefined, { truncated: true, unattributed: fx.notMeasured("unattributed_records", "unavailable") })) });
    await ready();
    expect(one("[data-panel='data-runs'] [data-truncated]").textContent).toContain("shown as unknown");
    expect(one("[data-unattributed]").textContent).toContain("not measured");
  });

  it.each([
    ["a section id the console does not know", "GET /api/data/cards", () => dataCards({ slots: [cardItem({ section_ids: ["identity", "x"] as never })] }), "data-cards"],
    ["a manifest field the console does not know", "GET /api/data/manifests", () => dataManifests([manifestItem({ invalid_fields: ["x"] as never })]), "data-manifests"],
  ] as const)("%s is an unexpected answer of that list, not a crash", async (_what, route, body, panel) => {
    open({ [route]: () => json(200, body()) });
    await waitFor(() => {
      expect(document.querySelector(`[data-panel='${panel}'] [role='alert']`)).not.toBeNull();
    });
    expect(one(`[data-panel='${panel}'] [role='alert']`).textContent).toContain("bad_response_shape");
    expect(document.querySelector(`[data-panel='${panel}'] table`)).toBeNull();
    // the rest of the screen is there
    expect(await screen.findByRole("table", { name: "Recorded steps of the case runs" })).not.toBeNull();
  });

  it("says of each profile cell what was read: a record, none, only unlisted ones, or nothing that can be told", async () => {
    const empty = [caseStep("smoke", { step_state: "unknown", attempt_count: null }), caseStep("demo", { step_state: "unknown", attempt_count: null })];
    const rows = [
      caseRun({ run_kind: "offline_replay", case: "anomaly_demo", profile: null, profile_basis: "none", run_state: "not_run", done_count: 0, step_total: 2, steps: [caseStep("smoke"), caseStep("demo")] }),
      caseRun({ run_kind: "offline_replay", case: "fraud_demo", profile: null, profile_basis: "only_unlisted", run_state: "unknown", done_count: null, step_total: 2, steps: empty }),
      caseRun({ run_kind: "offline_replay", case: "nlp_demo", profile: "standard", profile_basis: "not_established", run_state: "unknown", done_count: null, step_total: 2, steps: empty }),
    ];
    open({ "GET /api/data/runs": () => json(200, caseRuns(rows, { complete: false })) });
    await screen.findByRole("table", { name: "Recorded steps of the offline replays" });
    const row = (name: string) => one(`table[data-case-runs='offline_replay'] tr[data-run-case='${name}']`);
    expect(row("anomaly_demo").querySelector("[data-profile-basis]")?.textContent).toBe("no record of this case for this kind of run");
    expect(row("fraud_demo").querySelector("[data-profile-basis]")?.textContent).toBe("the records of this case name only profiles or steps that are not listed");
    expect(row("nlp_demo").querySelector("[data-profile-basis]")?.textContent).toBe("standard: no record of it was read; one may exist");
    expect(row("nlp_demo").textContent).not.toMatch(/no record of this case|not run/);
  });

  it.each([
    ["a cut read", { truncated: true, complete: false }, "[data-truncated]", "Not every record was read"],
    ["unassigned records", { truncated: false, complete: false }, "[data-unassigned]", "Some records cannot be assigned"],
  ] as const)("%s: the note says that rows beyond what is shown may be missing altogether", async (_what, over, selector, start) => {
    open({ "GET /api/data/runs": () => json(200, caseRuns(undefined, over)) });
    await ready();
    const note = one(`[data-panel='data-runs'] ${selector}`).textContent;
    expect(note).toContain(start);
    expect(note).toContain("runs of other profiles or steps may be missing altogether");
  });

  it("a complete read carries neither note", async () => {
    open();
    await ready();
    expect(one("[data-panel='data-runs']").querySelector("[data-truncated], [data-unassigned]")).toBeNull();
  });

  it.each([
    ["refused or unreadable: not read", "not read: refused or unreadable"],
    ["data manifest files (read only)", "no: looked for and not found"],
  ])("a source that is not present with the note %s says: %s", async (note, shown) => {
    const body = dataManifests(null);
    const sources = body.sources.map((s) => ({ ...s, kind: "directory" as const, present: false, note }));
    open({ "GET /api/data/manifests": () => json(200, { ...body, sources }) });
    await screen.findByText("Unreadable: the data manifests");
    const cells = [...one("[data-panel='data-manifests'] .sources").querySelectorAll("tbody td:last-child")].map((c) => c.textContent);
    expect(cells).toEqual([shown]);
  });

  it("says read-only, shows the commands as text and offers no operation", async () => {
    open();
    await ready();
    expect(one("[data-view-only]").textContent).toContain("Read-only");
    expect(one("[data-run-note]").textContent).toContain("factory smoke and factory demo run directly leave no step record");
    // a done step is a command that succeeded, never a verdict (the acceptance step above all)
    expect(one("[data-done-meaning]").textContent).toContain("It is not an evaluation verdict");
    expect(one("[data-manifest-note]").textContent).toContain("is not checked against them");
    const commands = [...view().querySelectorAll("[data-commands] code")].map((c) => c.textContent);
    expect(commands).toContain("uv run factory report replay --case <case> --demo");
    expect(one("[data-commands]").querySelector("a, button")).toBeNull();
    for (const button of within(view()).queryAllByRole("button")) {
      expect(button.className, button.textContent).not.toContain("danger");
      expect(button.textContent).not.toMatch(/fetch|split|start|run|replay|generate/i);
    }
    expect(view().querySelector("form, input")).toBeNull();
    expect(view().textContent).not.toMatch(/合格|配備可|因果|\bpass(ed)?\b|deployable|causal/i);
  });

  it("one list that fails does not hide the other two", async () => {
    open({ "GET /api/data/cards": () => json(503, { error: "data_unavailable", reasons: ["the data and reports could not be read"] }) });
    await waitFor(() => {
      expect(document.querySelector("[data-panel='data-cards'] [role='alert']")).not.toBeNull();
    });
    expect(await screen.findByRole("table", { name: "Data manifests, in the order of their file names" })).not.toBeNull();
    expect(await screen.findByRole("table", { name: "Recorded steps of the case runs" })).not.toBeNull();
    expect(one("[data-panel='data-cards'] table[data-cards]")).toBeNull();
  });

  it("is global: a selected Project is echoed and the screen says it does not filter", async () => {
    const global = (body: object) => () => json(200, fx.withScope(body, { applied: "global", project: "anomaly_demo" }));
    const calls = open(
      { "GET /api/data/manifests": global(dataManifests()), "GET /api/data/cards": global(dataCards()), "GET /api/data/runs": global(caseRuns()) },
      "/data?project=anomaly_demo",
    );
    await ready();
    const urls = calls.map((c) => c.url);
    expect(urls).toContain("/api/data/manifests?limit=50&offset=0&project=anomaly_demo");
    expect(urls).toContain("/api/data/cards?project=anomaly_demo");
    expect(urls).toContain("/api/data/runs?project=anomaly_demo");
    expect(view().querySelectorAll("[data-scope='global']").length).toBeGreaterThanOrEqual(3);
  });

  it("says there is no chart and why", async () => {
    open();
    await ready();
    expect(one("[data-not-charted='DataReports']").textContent).toContain("No chart here");
  });
});

// ---- Y35: the texts of the view are messages of the catalog, in English and in Japanese -------------------------
const everyProblem = (["symlink_in_path", "not_a_file", "linked_file", "too_large", "unreadable", "invalid_json", "not_a_manifest"] as const).map((problem, i) =>
  refusedManifest({ file_asset_id: `text-sha256:${String(i).repeat(16)}`, problem }),
);
const noSplits = manifestItem({ file_asset_id: "sms-spam", split_counts: [] });
const oddManifest = manifestItem({
  asset_id: "bike-sharing", contract_check: "invalid", manifest_digest: null, name_matches: false, row_count: null,
  invalid_fields: ["notes"], note_count: null, split_counts_not_listed: 3, files_not_listed: 2,
  files: [{ file_state: "invalid", file_digest: null, size_bytes: 5 }, { file_state: "operator_area", file_digest: null, size_bytes: null }],
});
const allSections = [
  "identity", "intended_use", "outside_scope", "data", "data_limits", "development_metrics", "search_not_tied", "search_optimistic",
  "acceptance_evaluation", "explanations", "explanation_report", "thresholds", "monitoring", "recovery", "owners", "evidence", "decision",
  "report_limits", "sources_rights", "split", "forbidden_columns", "time_labels", "eda_report", "data_known_limits", "facts", "known_limits",
  "eda_split",
] as const;
const noContent = { title_state: null, section_ids: null, candidate_line: null, candidate: null, candidate_state: null, model_id: null, file_digest: null, size_bytes: null, modified_at: null, other_heading_count: null } as const;
const manyCards = dataCards({
  slots: [
    cardItem({ section_ids: [...allSections], other_heading_count: 1 }),
    cardItem({ case: "fraud_demo", title_state: "other", candidate_state: "digest_mismatch", model_id: null, modified_at: null }),
    cardItem({ case: "forecast_demo", card_kind: "data_card", place: "split_card", model_id: null, section_ids: [], candidate_state: "unreadable" }),
    cardItem({ case: "vision_demo", candidate_state: "not_found" }),
    cardItem({ case: "nlp_demo", candidate_state: "not_read" }),
    cardItem({ case: "recommendation_demo", candidate_line: "several", candidate: null, candidate_state: null }),
    cardItem({ case: "anomaly_demo", card_kind: "data_card", model_id: null, candidate_line: "none", candidate: null, candidate_state: null }),
    cardItem({ case: "fraud_demo", card_kind: "data_card", title_state: "not_utf8", section_ids: null, candidate_line: null, candidate: null, model_id: null }),
    missingCard({ case: "forecast_demo", card_kind: "data_card" }),
    cardItem({ case: "vision_demo", card_kind: "data_card", card_state: "unreadable", problem: "unreadable", ...noContent }),
    ...(["symlink_in_path", "not_a_directory", "not_a_file", "linked_file", "too_large"] as const).map((problem) => cardItem({ case: "nlp_demo", card_kind: "data_card", card_state: "refused", problem, ...noContent })),
  ],
  local_stores: [
    localCardStore("anomaly_demo", { not_listed: 2, unrecognised_count: 1 }),
    localCardStore("fraud_demo", { store: "missing", card_count: null, not_listed: null, unrecognised_count: null }),
    localCardStore("forecast_demo", { store: "refused", problem: "symlink_in_path", card_count: null, not_listed: null, unrecognised_count: null }),
    localCardStore("nlp_demo", { store: "unreadable", problem: "unreadable", card_count: null, not_listed: null, unrecognised_count: null }),
  ],
  local_cards: [cardItem({ place: "local_card", name_digest_prefix: "b".repeat(16), name_matches_candidate: false })],
});
const everyStep = caseRuns(
  [
    caseRun({ run_state: "unknown", done_count: null, steps: [
      doneStep("setup"), caseStep("doctor", { step_state: "unfinished", attempt_count: null }), caseStep("fetch", { step_state: "waiting_human", attempt_count: 1, invalid_fields: ["updated_at"] }),
      caseStep("check", { step_state: "approved_not_rerun", attempt_count: 1 }), caseStep("demo", { step_state: "interrupted", attempt_count: 1 }), caseStep("acceptance", { step_state: "unknown" }),
    ] }),
    caseRun({ case: "fraud_demo", run_state: "partial" }),
    caseRun({ case: "forecast_demo", profile: null, profile_basis: "none", run_state: "not_run", done_count: 0 }),
    caseRun({ case: "vision_demo", profile: null, profile_basis: "only_unlisted", run_state: "unknown", done_count: null }),
    caseRun({ case: "nlp_demo", profile: "standard", profile_basis: "not_established", run_state: "unknown", done_count: null }),
    caseRun({ run_kind: "offline_replay", run_state: "all_done", done_count: 2, step_total: 2, steps: [doneStep("smoke"), doneStep("demo")] }),
  ],
  { truncated: true, complete: false },
);

const states: readonly ScreenState[] = [
  {
    name: "manifests, cards and runs of every kind",
    routes: {
      ...readRoutes(),
      "GET /api/data/manifests": () => json(200, dataManifests([manifestItem(), oddManifest, noSplits, ...everyProblem], { not_listed: 4 })),
      "GET /api/data/cards": () => json(200, manyCards),
      "GET /api/data/runs": () => json(200, everyStep),
    },
    ready: ["table[data-manifests]", "table[data-cards]", "table[data-case-runs='offline_replay']"],
    expected: [
      "views.dataReports.title", "views.dataReports.hint", "views.dataReports.notice.view_only", "views.dataReports.notice.manifests",
      "views.dataReports.notice.cards", "views.dataReports.notice.runs", "views.dataReports.commands", "views.dataReports.not_recorded",
      "views.dataReports.invalid", "views.dataReports.not_shown", ["views.dataReports.marker_length", { n: "21" }],
      "views.dataReports.problem.symlink_in_path", "views.dataReports.problem.not_a_directory", "views.dataReports.problem.not_a_file",
      "views.dataReports.problem.linked_file", "views.dataReports.problem.too_large", "views.dataReports.problem.unreadable",
      "views.dataReports.problem.invalid_json", "views.dataReports.problem.not_a_manifest",
      "views.dataReports.manifests.title", "views.dataReports.manifests.caption", "views.dataReports.manifests.refused",
      "views.dataReports.manifests.not_listed", "views.dataReports.manifests.pager_title",
      "views.dataReports.col.asset", "views.dataReports.col.state", "views.dataReports.col.origin", "views.dataReports.col.source",
      "views.dataReports.col.license", "views.dataReports.col.counts", "views.dataReports.col.files", "views.dataReports.col.digests",
      "views.dataReports.col.times", "views.dataReports.state.read", ["views.dataReports.state.refused", { why: "" }],
      "views.dataReports.state.contract_invalid", "views.dataReports.state.name_differs", "views.dataReports.state.invalid_fields",
      "views.dataReports.origin.kind", "views.dataReports.origin.case", "views.dataReports.source.publisher",
      "views.dataReports.source.address", "views.dataReports.source.scheme", "views.dataReports.counts.rows",
      "views.dataReports.counts.splits", "views.dataReports.counts.unassigned", "views.dataReports.counts.no_splits", "views.dataReports.counts.splits_more",
      "views.dataReports.counts.exclusions", "views.dataReports.counts.excluded_rows", "views.dataReports.counts.parents",
      "views.dataReports.counts.notes", "views.dataReports.files.total", "views.dataReports.files.operator",
      "views.dataReports.files.operator_item", "views.dataReports.files.invalid_item", "views.dataReports.files.size",
      "views.dataReports.files.not_listed", "views.dataReports.digests.manifest", "views.dataReports.digests.file",
      "views.dataReports.digests.none", "views.dataReports.times.created", "views.dataReports.times.retrieved",
      "views.dataReports.cards.title", "views.dataReports.cards.caption", "views.dataReports.cards.local_title",
      "views.dataReports.cards.local_caption", "views.dataReports.cards.stores_caption",
      "views.dataReports.card_col.card", "views.dataReports.card_col.case", "views.dataReports.card_col.state",
      "views.dataReports.card_col.title", "views.dataReports.card_col.model", "views.dataReports.card_col.sections",
      "views.dataReports.card_col.candidate", "views.dataReports.card_col.file", "views.dataReports.store_col.case",
      "views.dataReports.store_col.state", "views.dataReports.store_col.count", "views.dataReports.store_col.not_listed",
      "views.dataReports.store_col.unrecognised", "views.dataReports.dir.present", "views.dataReports.dir.missing", "views.dataReports.dir.no_count",
      ["views.dataReports.dir.refused", { why: "" }], ["views.dataReports.dir.unreadable", { why: "" }],
      "views.dataReports.card_kind.data_card", "views.dataReports.card_kind.model_card", "views.dataReports.place.split_card",
      "views.dataReports.place.report_card", "views.dataReports.place.local_card", "views.dataReports.card_state.present",
      "views.dataReports.card_state.not_generated", ["views.dataReports.card_state.refused", { why: "" }],
      "views.dataReports.card_state.unreadable", "views.dataReports.card.none", "views.dataReports.card.name_prefix",
      "views.dataReports.card.title_as_generated", "views.dataReports.card.title_other", "views.dataReports.card.title_not_utf8",
      "views.dataReports.card.no_model", "views.dataReports.card.model_not_applicable", "views.dataReports.card.no_sections",
      "views.dataReports.card.other_headings", "views.dataReports.card.modified", "views.dataReports.card.size",
      "views.dataReports.candidate.none", "views.dataReports.candidate.several", "views.dataReports.candidate.verified",
      "views.dataReports.candidate.digest_mismatch", "views.dataReports.candidate.unreadable",
      "views.dataReports.candidate.not_found", "views.dataReports.candidate.not_read", "views.dataReports.candidate.name_differs",
      ...allSections.map((id) => `views.dataReports.section.${id}` as const),
      "views.dataReports.runs.title", "views.dataReports.runs.done_meaning", "views.dataReports.runs.records", "views.dataReports.runs.unattributed",
      "views.dataReports.runs.unlisted", "views.dataReports.runs.recorded_by", "views.dataReports.runs.truncated", "views.dataReports.runs.case_run_title",
      "views.dataReports.runs.offline_replay_title", "views.dataReports.runs.case_run_caption",
      "views.dataReports.runs.offline_replay_caption", "views.dataReports.run_col.case", "views.dataReports.run_col.profile",
      "views.dataReports.run_col.summary", "views.dataReports.run.profile_none", "views.dataReports.run.profile_only_unlisted",
      "views.dataReports.run.profile_not_established", "views.dataReports.run.all_done",
      "views.dataReports.run.not_run", "views.dataReports.run.partial", "views.dataReports.run.unknown",
      ["views.dataReports.run.of", { done: "2", total: "6" }], "views.dataReports.run.done_unknown", "views.dataReports.step.done",
      "views.dataReports.step.not_run", "views.dataReports.step.failed", "views.dataReports.step.interrupted",
      "views.dataReports.step.unfinished", "views.dataReports.step.waiting_human", "views.dataReports.step.approved_not_rerun",
      "views.dataReports.step.unknown", "views.dataReports.step.attempts", "views.dataReports.step.exit_code",
      "views.dataReports.step.duration", "views.dataReports.step.rss", "views.dataReports.step.output",
      "views.dataReports.step.updated",
    ],
  },
  {
    name: "runs of which a record cannot be assigned",
    routes: { ...readRoutes(), "GET /api/data/runs": () => json(200, caseRuns(undefined, { complete: false })) },
    ready: ["[data-unassigned]"],
    expected: ["views.dataReports.runs.unassigned"],
  },
  {
    name: "nothing written yet",
    routes: {
      ...readRoutes(),
      "GET /api/data/manifests": () => json(200, dataManifests(null, { store: "missing", problem: null })),
      "GET /api/data/cards": () => json(200, dataCards({ local_cards: [] })),
      "GET /api/data/runs": () => json(200, caseRuns(null, { store: "missing", problem: null })),
    },
    ready: ["[data-store-of='manifests']", "[data-store-of='ledger']", "[data-panel='data-cards'] [data-empty]"],
    expected: ["views.dataReports.store.missing_manifests", "views.dataReports.store.missing_ledger", "views.dataReports.cards.local_empty"],
  },
  {
    name: "an empty manifest directory and unlistable card directories",
    routes: {
      ...readRoutes(),
      "GET /api/data/manifests": () => json(200, dataManifests([])),
      "GET /api/data/cards": () => json(200, dataCards({ local_stores: [localCardStore("nlp_demo", { store: "unreadable", problem: "unreadable", card_count: null, not_listed: null, unrecognised_count: null })], local_cards: [] })),
    },
    ready: ["[data-panel='data-manifests'] [data-empty]", "[data-empty-unknown]"],
    expected: ["views.dataReports.manifests.empty", "views.dataReports.cards.local_unknown"],
  },
  {
    name: "refused directory and ledger",
    routes: {
      ...readRoutes(),
      "GET /api/data/manifests": () => json(200, dataManifests(null)),
      "GET /api/data/runs": () => json(200, caseRuns(null, { store: "refused", problem: "symlink_in_path" })),
    },
    ready: ["[data-panel='data-manifests'] [data-unreadable]", "[data-panel='data-runs'] [data-unreadable]"],
    expected: [
      "views.dataReports.store.what_manifests", "views.dataReports.store.what_ledger", "views.dataReports.manifests.unreadable_what", "views.dataReports.runs.unreadable_what",
    ],
  },
  {
    name: "unreadable directory",
    routes: { ...readRoutes(), "GET /api/data/manifests": () => json(200, dataManifests(null, { store: "unreadable", problem: "unreadable" })) },
    ready: ["[data-panel='data-manifests'] [data-unreadable]"],
    expected: ["views.dataReports.manifests.unreadable_what"],
  },
  {
    name: "a page after the last manifest",
    routes: { ...readRoutes(), "GET /api/data/manifests": () => json(200, dataManifests([], { total: fx.measured("total", 3) })) },
    ready: ["[data-past-end]"],
    expected: ["views.dataReports.manifests.past_end"],
  },
  {
    name: "a page beyond the listed manifests",
    routes: { ...readRoutes(), "GET /api/data/manifests": () => json(200, dataManifests([], { total: fx.measured("total", 507), not_listed: 7, beyond_window: true })) },
    ready: ["[data-beyond-window]"],
    expected: ["views.dataReports.manifests.beyond_window"],
  },
];

fx.describeScreenTexts({
  view: "DataReports",
  sources: ["src/views/DataReports.tsx"],
  prefix: "views.dataReports.",
  path: "/data",
  states,
  notRendered: {
    "views.dataReports.manifests.loading": "shown only while the read is pending, which no settled state keeps on the page",
    "views.dataReports.cards.loading": "shown only while the read is pending, which no settled state keeps on the page",
    "views.dataReports.runs.loading": "shown only while the read is pending, which no settled state keeps on the page",
    "views.dataReports.store.refused": "filled with the what and why messages, whose own text differs by language; the English sentence is checked by name",
    "views.dataReports.store.unreadable": "filled with the what and why messages, whose own text differs by language; the English sentence is checked by name",
  },
});

describe("DataReports texts are in the catalog (Y35)", () => {
  it("the source holds no written text", () => {
    expect(describeFindings(scanFiles(["src/views/DataReports.tsx"]))).toBe("");
  });
});
