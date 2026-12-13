import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { useState } from "react";
import type { ActionResult } from "../api/operations";
import { ActionPanel } from "../components/ActionPanel";
import { createApiClient, json, pressAction, QUIET_POLLING, renderApp, renderUi, scriptedFetch, settle, ME, ME_AUTO, NO_ACTOR, type Call } from "../testing";
import { describeFindings, scanFiles } from "../i18n/scan";
import { englishSentences, japaneseTexts } from "../i18n/mixed";
import { CATALOG_OF, placeholdersOf } from "../i18n/translate";
import { killSwitch, readRoutes, rowsPage, type Routes } from "../testFixtures";

const JOB = "job-0123456789abcdef";
const WORKFLOW = "pipeline-anomaly_demo-0123456789-0123456789-012345678";
const ITEM = `ri-${"0".repeat(24)}`;

const action = (over: Record<string, unknown> = {}) => ({
  operation: "stop",
  outcome: "done",
  at: "2026-11-21T09:00:00Z",
  target: null,
  result: null,
  jobs_handled: null,
  ...over,
});

function open(over: Routes = {}, who: object = ME) {
  const { fetch, calls } = scriptedFetch(readRoutes(over, who));
  const rendered = renderApp(createApiClient(fetch), "/operations");
  return { calls, ...rendered };
}
/** The panel of an operation, once the console has said who the operations run as (before that they are locked). */
async function panelOf(name: string): Promise<HTMLElement> {
  await waitFor(() => {
    expect(screen.getByTestId("operations-bar").getAttribute("data-operations")).toBe("open");
  });
  const heading = await screen.findByRole("heading", { name });
  return heading.closest("section") as HTMLElement;
}
const typeIn = (scope: HTMLElement, label: RegExp | string, value: string) => {
  fireEvent.change(within(scope).getByLabelText(label), { target: { value } });
};
const press = (scope: HTMLElement, name: RegExp | string) => {
  fireEvent.click(within(scope).getByRole("button", { name }));
};
const posts = (calls: Call[]) => calls.filter((c) => c.method === "POST");
const bodyOf = (call: Call | undefined) => JSON.parse(call?.body ?? "{}") as Record<string, unknown>;

async function confirmAndRun(scope: HTMLElement, label: string) {
  press(scope, "Review and confirm");
  await pressAction(scope, label);
}

describe("Operations", () => {
  it("is a screen of the console with a panel for every operation, and no permit control", async () => {
    open();
    await screen.findByRole("heading", { name: "Operations" });
    for (const name of ["Stop", "Cancel a job", "Cancel a workflow", "Hold or reject an item"]) {
      expect(await screen.findByRole("heading", { name })).toBeTruthy();
    }
    expect(screen.queryByRole("heading", { name: "Resume" })).toBeNull(); // the switch is clear
    expect(await screen.findByRole("table", { name: "Permits" })).toBeTruthy();
    expect(screen.getByRole("link", { name: "Operations" })).toBeTruthy();
    for (const name of [/Issue a permit/, /Revoke a permit/, /Read the review packet/, /Issue the permit/, /Revoke the permit/]) {
      expect(screen.queryByRole("heading", { name })).toBeNull();
      expect(screen.queryByRole("button", { name })).toBeNull();
    }
  });

  it("sends nothing on its own: opening the screen only reads", async () => {
    const { calls } = open();
    await panelOf("Stop");
    expect(posts(calls)).toHaveLength(0);
  });

  it("enables every operation when the console can operate: nothing is locked and no token is asked for", async () => {
    open();
    for (const name of ["Stop", "Cancel a job", "Cancel a workflow", "Hold or reject an item"]) {
      const panel = await panelOf(name);
      expect(panel.getAttribute("data-locked")).toBeNull();
      expect(panel.querySelector("[data-locked-reason]")).toBeNull();
      expect(panel.querySelectorAll("input:disabled, select:disabled")).toHaveLength(0);
    }
    expect(document.querySelector("input[type='password']")).toBeNull();
    expect(screen.queryByLabelText(/token/i)).toBeNull();
  });

  it("offers Resume (not Stop) while the kill switch is set, and says it is set", async () => {
    open({ "GET /api/kill-switch": () => json(200, killSwitch("set")) });
    await screen.findByRole("heading", { name: "Resume" });
    expect(screen.getByText("The kill switch is set.")).toBeTruthy();
    expect(screen.queryByRole("heading", { name: "Stop" })).toBeNull();
  });

  it("offers Stop and says the state is unknown (not clear) when the switch is not measured", async () => {
    open({ "GET /api/kill-switch": () => json(200, killSwitch("unmeasured")) });
    await screen.findByRole("heading", { name: "Stop" });
    expect(screen.getByText(/state is unknown/)).toBeTruthy();
    expect(screen.queryByText("The kill switch is clear.")).toBeNull();
  });

  it("says in the screen's own words that operations are open, never that they are safe or secured", async () => {
    open();
    await panelOf("Stop");
    const text = document.body.textContent;
    expect(text).toContain("Operations are open");
    expect(text).not.toMatch(/\b(safe|safely|secure|secured|protected|authenticated|trusted)\b/i);
    expect(text).not.toMatch(/sign in|signed in|log in|login|actor token/i);
  });
});

describe("Operations: nobody could be resolved (read-only)", () => {
  it("shows every control disabled with the console's reason and the commands that fix it, and sends nothing", async () => {
    const { calls } = open({}, NO_ACTOR);
    await waitFor(() => {
      expect(screen.getByTestId("operations-bar").getAttribute("data-operations")).toBe("disabled");
    });
    const stop = (await screen.findByRole("heading", { name: "Stop" })).closest("section") as HTMLElement;
    for (const name of ["Stop", "Cancel a job", "Cancel a workflow", "Hold or reject an item"]) {
      const panel = (await screen.findByRole("heading", { name })).closest("section") as HTMLElement;
      expect(panel.getAttribute("data-locked")).toBe("true");
      const reason = panel.querySelector("[data-locked-reason]");
      expect(reason?.textContent).toContain("no actor is registered");
      expect(reason?.textContent).toContain("factory permit actor-add");
      expect(reason?.textContent).toContain("factory console serve --as <actor-id>");
      expect(within(panel).getByRole<HTMLButtonElement>("button", { name: "Review and confirm" }).disabled).toBe(true);
      expect(panel.querySelectorAll("input:not(:disabled), select:not(:disabled)")).toHaveLength(0);
    }
    fireEvent.click(within(stop).getByRole("button", { name: "Review and confirm" }));
    expect(stop.getAttribute("data-phase")).toBe("edit");
    expect(posts(calls)).toHaveLength(0);
    // and once, for the whole screen, so the reason is not only inside a disabled panel
    expect(document.querySelector("[data-read-only='true']")?.textContent).toContain("Operations are disabled");
    // the screen's own introduction must not say the operations are open when the console resolved nobody
    // (Y23 found "Operations are open: anyone who can reach this port can run them" above disabled controls)
    expect(document.body.textContent).not.toContain("Operations are open");
    expect(document.body.textContent).not.toContain("anyone who can reach this port can run them");
    expect(document.body.textContent).toContain("it has no operating actor, so every control is disabled");
  });

  it.each([
    ["no_human_actor", /agent or service actors/],
    ["several_human_actors", /several human actors/],
    ["subject_changed", /no longer registered/],
    ["registry_unavailable", /registry could not be read/],
  ] as const)("says why for %s", async (reason, words) => {
    open({}, { ...NO_ACTOR, reason });
    await waitFor(() => {
      expect(document.querySelector("[data-read-only='true']")?.textContent).toMatch(words);
    });
  });

  it("is locked while who operations run as is not yet known, and when it cannot be read", async () => {
    open({ "GET /api/me": () => json(503, { error: "registry_unavailable", reasons: ["down"] }) });
    const stop = (await screen.findByRole("heading", { name: "Stop" })).closest("section") as HTMLElement;
    await waitFor(() => {
      expect(stop.querySelector("[data-locked-reason]")?.textContent).toContain("could not be read");
    });
    expect(within(stop).getByRole<HTMLButtonElement>("button", { name: "Review and confirm" }).disabled).toBe(true);
    expect(screen.getAllByRole("alert").some((a) => a.getAttribute("data-kind") === "unavailable")).toBe(true);
  });

  it("an actor that goes away while a confirmation is open locks the panel and sends nothing", async () => {
    let gone = false;
    const { calls, queryClient } = open({ "GET /api/me": () => json(200, gone ? { ...NO_ACTOR, reason: "subject_changed" } : ME) });
    const stop = await panelOf("Stop");
    typeIn(stop, "Reason", "maintenance window");
    press(stop, "Review and confirm");
    expect(stop.getAttribute("data-phase")).toBe("confirm");
    gone = true;
    await queryClient.invalidateQueries({ queryKey: ["me"] }); // the poll of the application, asked now
    await waitFor(() => {
      expect(stop.getAttribute("data-locked")).toBe("true");
    });
    expect(stop.getAttribute("data-phase")).toBe("edit");
    expect(within(stop).queryByRole("button", { name: "Stop everything" })).toBeNull();
    expect(within(stop).getByRole<HTMLButtonElement>("button", { name: "Review and confirm" }).disabled).toBe(true);
    expect(stop.querySelector("[data-locked-reason]")?.textContent).toContain("no longer registered");
    expect(posts(calls)).toHaveLength(0);
  });
});

describe("Operations: stop", () => {
  it("confirms, posts once with the CSRF header and no token, shows the result and reads the switch again", async () => {
    let switchReads = 0;
    const { calls } = open({
      "GET /api/kill-switch": () => {
        switchReads += 1;
        return json(200, killSwitch("clear"));
      },
      "POST /api/operations/kill-switch/stop": () => json(200, action({ target: "kill-switch", result: "set", jobs_handled: 3 })),
    });
    const stop = await panelOf("Stop");
    typeIn(stop, "Reason", "disk almost full");
    press(stop, "Review and confirm");
    expect(within(stop).getByText(/Sets the kill switch now/)).toBeTruthy();
    expect(within(stop).getByText("disk almost full")).toBeTruthy();
    expect(within(stop).getByText(/It runs as alice \(reviewer\)/)).toBeTruthy();
    await settle();
    expect(posts(calls)).toHaveLength(0); // the impact is shown; nothing is sent yet
    const before = switchReads;
    await pressAction(stop, "Stop everything");
    await within(stop).findByText("Done.");
    const sent = posts(calls);
    expect(sent).toHaveLength(1);
    expect(sent[0]?.url).toBe("/api/operations/kill-switch/stop");
    expect(sent[0]?.headers["X-CSRF-Token"]).toBe("c".repeat(43));
    expect(sent[0]?.credentials).toBe("same-origin");
    const body = bodyOf(sent[0]);
    expect(Object.keys(body).sort()).toEqual(["reason", "request_id"]);
    expect(body.reason).toBe("disk almost full");
    expect(String(body.request_id)).toMatch(/^stop-[0-9a-f-]+$/);
    expect(within(stop).getByText("3")).toBeTruthy(); // jobs handled
    await waitFor(() => {
      expect(switchReads).toBeGreaterThan(before); // what changed is read again
    });
    expect(window.localStorage.length + window.sessionStorage.length).toBe(0);
  });

  it("is not sent without the confirmation: 'Review and confirm' only opens it, and Back sends nothing", async () => {
    const { calls } = open({ "POST /api/operations/kill-switch/stop": () => json(200, action()) });
    const stop = await panelOf("Stop");
    typeIn(stop, "Reason", "maintenance window");
    expect(within(stop).queryByRole("button", { name: "Stop everything" })).toBeNull(); // no way to act yet
    press(stop, "Review and confirm");
    expect(stop.getAttribute("data-phase")).toBe("confirm");
    await settle();
    expect(posts(calls)).toHaveLength(0);
    press(stop, "Back");
    expect(stop.getAttribute("data-phase")).toBe("edit");
    expect(within(stop).getByLabelText<HTMLInputElement>("Reason").value).toBe("maintenance window");
    await settle();
    expect(posts(calls)).toHaveLength(0);
  });

  it("states what will happen and who it runs as before it is sent, and says it is audited", async () => {
    open();
    const stop = await panelOf("Stop");
    typeIn(stop, "Reason", "maintenance window");
    press(stop, "Review and confirm");
    const impact = stop.querySelector("[data-impact]") as HTMLElement;
    expect(impact.textContent).toContain("Every active job is stopped");
    expect(impact.textContent).toContain("maintenance window");
    expect(stop.querySelector("[data-runs-as]")?.textContent).toContain("It runs as alice (reviewer)");
    expect(stop.querySelector("[data-runs-as]")?.textContent).toContain("audit log");
  });

  it("a double press sends one call while it is in flight", async () => {
    let release: (() => void) | null = null;
    const { calls } = open({
      "POST /api/operations/kill-switch/stop": () =>
        new Promise<Response>((resolve) => {
          release = () => {
            resolve(json(200, action({ target: "kill-switch", result: "set" })));
          };
        }),
    });
    const stop = await panelOf("Stop");
    typeIn(stop, "Reason", "maintenance window");
    press(stop, "Review and confirm");
    const go = await within(stop).findByRole<HTMLButtonElement>("button", { name: "Stop everything" });
    fireEvent.click(go);
    fireEvent.click(go);
    await waitFor(() => {
      expect(posts(calls)).toHaveLength(1);
    });
    expect(within(stop).getByRole<HTMLButtonElement>("button", { name: "Working…" }).disabled).toBe(true);
    (release as (() => void) | null)?.();
    await within(stop).findByText("Done.");
    expect(posts(calls)).toHaveLength(1);
  });

  it("a reason that is too short or secret-shaped cannot be confirmed", async () => {
    open();
    const stop = await panelOf("Stop");
    const next = within(stop).getByRole<HTMLButtonElement>("button", { name: "Review and confirm" });
    typeIn(stop, "Reason", "ab");
    expect(next.disabled).toBe(true);
    typeIn(stop, "Reason", "see fct_AbCdEfGhIjKlMnOpQrStUvWxYz012345");
    expect(next.disabled).toBe(true);
    expect(within(stop).getByText(/looks like a secret/)).toBeTruthy();
    typeIn(stop, "Reason", "maintenance window");
    expect(next.disabled).toBe(false);
  });

  it("shows a policy refusal, the lack of an operating actor and an audit failure as what they are", async () => {
    const answers = [
      [403, "policy_denied", "role business_owner may not stop: it is not allowed"],
      [403, "no_operating_subject", "the console resolved no operating actor"],
      [503, "audit_failed", "the operation was carried out, but the console's audit row could not be written"],
    ] as const;
    let n = 0;
    open({
      "POST /api/operations/kill-switch/stop": () => {
        const [status, code, reason] = answers[n++] ?? answers[0];
        return json(status, { error: code, reasons: [reason] });
      },
    });
    const stop = await panelOf("Stop");
    typeIn(stop, "Reason", "maintenance window");
    press(stop, "Review and confirm");
    for (const [status, code, reason] of answers) {
      await pressAction(stop, "Stop everything");
      await waitFor(() => {
        expect(within(stop).getByRole("alert").textContent).toContain(code);
      });
      const alert = within(stop).getByRole("alert");
      expect(alert.textContent).toContain(`HTTP ${String(status)}`);
      expect(alert.textContent).toContain(reason);
      expect(within(stop).queryByText("Done.")).toBeNull();
    }
  });

  it("a failure is named, nothing is retried for the person, and the retry keeps the request id", async () => {
    let n = 0;
    const { calls } = open({
      "POST /api/operations/kill-switch/stop": () =>
        ++n === 1 ? json(503, { error: "audit_failed", reasons: ["the audit row could not be written"] }) : json(200, action({ outcome: "replayed", result: "set" })),
    });
    const stop = await panelOf("Stop");
    typeIn(stop, "Reason", "maintenance window");
    press(stop, "Review and confirm");
    await pressAction(stop, "Stop everything");
    await within(stop).findByRole("alert");
    expect(stop.querySelector("[data-retry-note]")?.textContent).toContain("Nothing is retried for you");
    expect(posts(calls)).toHaveLength(1);
    await pressAction(stop, "Stop everything");
    await within(stop).findByText(/already carried out/);
    expect(bodyOf(posts(calls)[0]).request_id).toBe(bodyOf(posts(calls)[1]).request_id);
  });

  it("changing a detail after a failure makes a different request (a new id)", async () => {
    let n = 0;
    const { calls } = open({
      "POST /api/operations/kill-switch/stop": () => (++n === 1 ? json(503, { error: "audit_failed", reasons: [] }) : json(200, action({ result: "set" }))),
    });
    const stop = await panelOf("Stop");
    typeIn(stop, "Reason", "maintenance window");
    press(stop, "Review and confirm");
    await pressAction(stop, "Stop everything");
    await within(stop).findByRole("alert");
    press(stop, "Back");
    typeIn(stop, "Reason", "a different reason");
    press(stop, "Review and confirm");
    await pressAction(stop, "Stop everything");
    await within(stop).findByText("Done.");
    expect(bodyOf(posts(calls)[0]).request_id).not.toBe(bodyOf(posts(calls)[1]).request_id);
  });

  it("a wrong CSRF value is fetched again once and the same request is sent again", async () => {
    let csrfCalls = 0;
    const { calls } = open({
      "GET /api/csrf": () => {
        csrfCalls += 1;
        return json(200, { csrf: String(csrfCalls).repeat(43), header: "X-CSRF-Token" });
      },
      "POST /api/operations/kill-switch/stop": (call) =>
        call.headers["X-CSRF-Token"] === "2".repeat(43)
          ? json(200, action({ target: "kill-switch", result: "set" }))
          : json(403, { error: "csrf_invalid", reasons: ["a missing or wrong CSRF value"] }),
    });
    const stop = await panelOf("Stop");
    typeIn(stop, "Reason", "maintenance window");
    await confirmAndRun(stop, "Stop everything");
    await within(stop).findByText("Done.");
    expect(csrfCalls).toBe(2);
    const sent = posts(calls);
    expect(sent).toHaveLength(2);
    expect(sent[0]?.body).toBe(sent[1]?.body);
  });
});

describe("Operations: the outcome of the last operation outlives its panel", () => {
  const STOP = "POST /api/operations/kill-switch/stop";
  const RESUME = "POST /api/operations/kill-switch/resume";
  const lastOperation = () => document.querySelector<HTMLElement>("[data-last-operation]");

  /** A console whose kill switch really changes when an operation is carried out (a stateful mock). */
  function stateful(over: Routes = {}) {
    let state: "clear" | "set" = "clear";
    const handlers: Routes = {
      "GET /api/kill-switch": () => json(200, killSwitch(state)),
      [STOP]: () => {
        state = "set";
        return json(200, action({ target: "kill-switch", result: "set", jobs_handled: 3 }));
      },
      [RESUME]: () => {
        state = "clear";
        return json(200, action({ operation: "resume", target: "kill-switch", result: "clear" }));
      },
      ...over,
    };
    return open(handlers);
  }

  it("a successful Stop leaves its result on screen after the screen offers Resume instead", async () => {
    stateful();
    const stop = await panelOf("Stop");
    typeIn(stop, "Reason", "disk almost full");
    await confirmAndRun(stop, "Stop everything");
    // the switch is now set: the Stop panel (with its own summary) is gone and Resume took its place ...
    await screen.findByRole("heading", { name: "Resume" });
    expect(screen.queryByRole("heading", { name: "Stop" })).toBeNull();
    // ... and what the Stop did is still there, whole
    const last = lastOperation();
    expect(last).not.toBeNull();
    expect(last?.getAttribute("data-last-operation")).toBe("done");
    expect(within(last as HTMLElement).getByRole("heading", { name: "Last operation: Stop" })).toBeTruthy();
    expect(last?.textContent).toContain("Done.");
    expect(last?.textContent).toContain("Active jobs handled");
    expect(last?.textContent).toContain("3");
    expect(last?.textContent).toContain("kill-switch");
    expect(last?.textContent).toContain("Recorded in the audit log");
    expect(last?.textContent).toContain("2026-11-21 09:00:00"); // the time, formatted, not the raw text
    expect(last?.textContent).not.toContain("2026-11-21T09:00:00Z");
  });

  it("an 'already done' answer is kept in its own words", async () => {
    stateful({
      [STOP]: () => json(200, action({ outcome: "already_done", target: "kill-switch", result: "set" })),
    });
    const stop = await panelOf("Stop");
    typeIn(stop, "Reason", "disk almost full");
    await confirmAndRun(stop, "Stop everything");
    await waitFor(() => {
      expect(lastOperation()?.textContent).toContain("Already in that state: nothing was changed.");
    });
  });

  it("a Stop that timed out but was applied shows the failure and says the state may have changed", async () => {
    let applied = false;
    stateful({
      "GET /api/kill-switch": () => json(200, killSwitch(applied ? "set" : "clear")),
      [STOP]: () => {
        applied = true; // the console carried it out ...
        throw new TypeError("Failed to fetch"); // ... and the answer never arrived
      },
    });
    const stop = await panelOf("Stop");
    typeIn(stop, "Reason", "disk almost full");
    await confirmAndRun(stop, "Stop everything");
    await screen.findByRole("heading", { name: "Resume" }); // the screen read the switch again and it is set
    const last = lastOperation();
    expect(last?.getAttribute("data-last-operation")).toBe("failed");
    expect(last?.querySelector("[role='alert'][data-kind='network']")).not.toBeNull();
    const note = last?.querySelector("[data-may-have-applied]");
    expect(note?.textContent).toContain("may nevertheless have been carried out");
    expect(note?.textContent).toContain("The state may have changed");
  });

  it("a refusal that cannot have been applied (a policy denial) does not say the state may have changed", async () => {
    stateful({ [STOP]: () => json(403, { error: "policy_denied", reasons: ["role x may not stop"] }) });
    const stop = await panelOf("Stop");
    typeIn(stop, "Reason", "disk almost full");
    await confirmAndRun(stop, "Stop everything");
    await waitFor(() => {
      expect(lastOperation()?.getAttribute("data-last-operation")).toBe("failed");
    });
    expect(lastOperation()?.querySelector("[data-may-have-applied]")).toBeNull();
    expect(lastOperation()?.textContent).toContain("policy_denied");
  });

  it("stays until the person dismisses it, and the next operation replaces it", async () => {
    stateful();
    const stop = await panelOf("Stop");
    typeIn(stop, "Reason", "disk almost full");
    await confirmAndRun(stop, "Stop everything");
    const resume = await panelOf("Resume");
    expect(lastOperation()?.textContent).toContain("Last operation: Stop");
    await settle();
    expect(lastOperation()).not.toBeNull(); // nothing removes it by itself
    typeIn(resume, "Reason", "the disk was cleaned");
    await confirmAndRun(resume, "Resume");
    await screen.findByRole("heading", { name: "Stop" });
    await waitFor(() => {
      expect(lastOperation()?.textContent).toContain("Last operation: Resume");
    });
    expect(document.querySelectorAll("[data-last-operation]")).toHaveLength(1);
    fireEvent.click(within(lastOperation() as HTMLElement).getByRole("button", { name: "Dismiss" }));
    expect(lastOperation()).toBeNull();
  });

  it("is not shown before any operation was sent", async () => {
    stateful();
    await panelOf("Stop");
    expect(lastOperation()).toBeNull();
  });
});

describe("Operations: resume", () => {
  it("posts to the resume route with the reason and says what was done", async () => {
    const { calls } = open({
      "GET /api/kill-switch": () => json(200, killSwitch("set")),
      "POST /api/operations/kill-switch/resume": () => json(200, action({ operation: "resume", target: "kill-switch", result: "clear" })),
    });
    const resume = await panelOf("Resume");
    typeIn(resume, "Reason", "the disk was cleaned");
    await confirmAndRun(resume, "Resume");
    await within(resume).findByText("Done.");
    expect(posts(calls)[0]?.url).toBe("/api/operations/kill-switch/resume");
    expect(bodyOf(posts(calls)[0])).toMatchObject({ reason: "the disk was cleaned" });
    expect(within(resume).getByText("clear")).toBeTruthy();
  });

  it("is enabled for the actor the console chose itself, and the bar says so", async () => {
    open({ "GET /api/kill-switch": () => json(200, killSwitch("set")) }, ME_AUTO);
    const resume = await panelOf("Resume");
    expect(resume.getAttribute("data-locked")).toBeNull();
    expect(screen.getByTestId("operations-bar").textContent).toContain("chose this actor itself");
  });
});

describe("Operations: cancel", () => {
  it("cancels a job by id, and a missing job is a 404 shown as such", async () => {
    let missing = false;
    const { calls } = open({
      "POST /api/operations/jobs/cancel": () =>
        missing ? json(404, { error: "unknown_job", reasons: ["no job has this id"] }) : json(200, action({ operation: "cancel_job", target: JOB, result: "cancelled" })),
    });
    const cancel = await panelOf("Cancel a job");
    expect(within(cancel).getByRole<HTMLButtonElement>("button", { name: "Review and confirm" }).disabled).toBe(true);
    typeIn(cancel, "Job id", "job-123");
    expect(within(cancel).getByText(/Job id: not in the expected form/)).toBeTruthy();
    typeIn(cancel, "Job id", JOB);
    typeIn(cancel, "Reason", "no longer needed");
    await confirmAndRun(cancel, "Cancel the job");
    await within(cancel).findByText("Done.");
    expect(bodyOf(posts(calls)[0])).toMatchObject({ job_id: JOB, reason: "no longer needed" });
    expect(within(cancel).getByText("cancelled")).toBeTruthy();
    // a second one, for a job that is not there
    missing = true;
    fireEvent.click(within(cancel).getByRole("button", { name: "Start another" }));
    typeIn(cancel, "Job id", "job-ffffffffffffffff");
    typeIn(cancel, "Reason", "a stale job id");
    await confirmAndRun(cancel, "Cancel the job");
    const alert = await within(cancel).findByRole("alert");
    expect(alert.textContent).toContain("unknown_job");
    expect(alert.textContent).toContain("HTTP 404");
  });

  it("names a workflow that Temporal cannot be asked about (503) and one that is not running", async () => {
    const answers = [
      () => json(503, { error: "temporal_unavailable", reasons: ["the workflow could not be reached: no supervised Temporal server"] }),
      () => json(200, action({ operation: "cancel_workflow", outcome: "already_done", target: WORKFLOW, result: "already_finished" })),
    ];
    let n = 0;
    open({ "POST /api/operations/workflows/cancel": () => (answers[n++] ?? answers[1] ?? (() => json(500, {})))() });
    const wf = await panelOf("Cancel a workflow");
    typeIn(wf, "Workflow id", WORKFLOW);
    typeIn(wf, "Reason", "the stage is stuck");
    press(wf, "Review and confirm");
    await pressAction(wf, "Cancel the workflow");
    const alert = await within(wf).findByRole("alert");
    expect(alert.textContent).toContain("HTTP 503");
    expect(alert.textContent).toContain("temporal_unavailable");
    await pressAction(wf, "Cancel the workflow");
    await within(wf).findByText("Already in that state: nothing was changed.");
    expect(within(wf).getByText("already finished")).toBeTruthy();
  });
});

describe("Operations: permits are view-only", () => {
  it("has no control to issue, preview or revoke a permit, and says where that is done", async () => {
    const { calls } = open();
    await panelOf("Stop");
    const group = document.querySelector("[data-group='permits']") as HTMLElement;
    // nothing to type into, and no button but the pager's (Previous, Next, page size)
    expect(group.querySelectorAll("input, textarea")).toHaveLength(0);
    const names = Array.from(group.querySelectorAll("button:not([data-info-chip])")).map((b) => b.textContent);
    for (const name of names) expect(name).toMatch(/previous|next|first|last|page|rows|refresh|try again/i);
    const note = group.querySelector("[data-permit-note]") as HTMLElement;
    expect(note.textContent).toContain("view-only");
    expect(note.textContent).toContain("factory permit");
    expect(note.textContent).toContain(":8200");
    expect(posts(calls)).toHaveLength(0);
  });

  it("still lists the permits (the screen reads them)", async () => {
    const { calls } = open();
    expect(await screen.findByRole("table", { name: "Permits" })).toBeTruthy();
    expect(calls.some((c) => c.url.startsWith("/api/releases/permits"))).toBe(true);
  });

  it("the permit list is unreadable (not empty) when the API cannot read it, and the operations are still there", async () => {
    open({ "GET /api/releases/permits": () => json(200, rowsPage(null)) });
    await screen.findByText("Unreadable: Permits");
    expect(screen.queryByRole("table", { name: "Permits" })).toBeNull();
    expect(screen.getByRole("heading", { name: "Stop" })).toBeTruthy();
  });

  it("names a 503 of the permit list and keeps the operations", async () => {
    open({ "GET /api/releases/permits": () => json(503, { error: "dashboard_unavailable", reasons: [] }) });
    await screen.findByText(/dashboard_unavailable/);
    expect(screen.getByRole("heading", { name: "Cancel a job" })).toBeTruthy();
  });
});

describe("Operations: review queue", () => {
  it("holds an item with a hold reason; the console says the label actions stay on the review screen", async () => {
    const { calls } = open({
      "POST /api/operations/review/decide": () => json(200, action({ operation: "review_decide", target: ITEM, result: "held" })),
    });
    const review = await panelOf("Hold or reject an item");
    expect(review.textContent).toContain("labelling, correcting and second reviews stay there");
    typeIn(review, "Item id", ITEM);
    typeIn(review, "Revision you saw", "2");
    fireEvent.change(within(review).getByLabelText("Reason code"), { target: { value: "unsure" } });
    press(review, "Review and confirm");
    expect(within(review).getByText(/The item stays in the queue/)).toBeTruthy();
    expect(posts(calls)).toHaveLength(0);
    await pressAction(review, "Record the decision");
    await within(review).findByText("Done.");
    expect(String(bodyOf(posts(calls)[0]).request_id)).toMatch(/^review-/);
    expect({ ...bodyOf(posts(calls)[0]), request_id: "-" }).toEqual({
      request_id: "-",
      item_id: ITEM,
      expected_revision: 2,
      action: "hold",
      reason: "unsure",
    });
    expect(within(review).getByText("held")).toBeTruthy();
  });

  it("a reason code that does not fit the decision cannot be confirmed", async () => {
    open();
    const review = await panelOf("Hold or reject an item");
    typeIn(review, "Item id", ITEM);
    typeIn(review, "Revision you saw", "0");
    fireEvent.change(within(review).getByLabelText("Reason code"), { target: { value: "duplicate" } });
    expect(within(review).getByText(/a hold takes one of/)).toBeTruthy();
    expect(within(review).getByRole<HTMLButtonElement>("button", { name: "Review and confirm" }).disabled).toBe(true);
    fireEvent.change(within(review).getByLabelText("Decision"), { target: { value: "reject" } });
    expect(within(review).getByRole<HTMLButtonElement>("button", { name: "Review and confirm" }).disabled).toBe(false);
  });

  it("the stale-revision and not-presented refusals of the desk are shown", async () => {
    open({
      "POST /api/operations/review/decide": () =>
        json(409, { error: "not_presented", reasons: ["open the item before deciding on it"] }),
    });
    const review = await panelOf("Hold or reject an item");
    typeIn(review, "Item id", ITEM);
    typeIn(review, "Revision you saw", "0");
    press(review, "Review and confirm");
    await pressAction(review, "Record the decision");
    const alert = await within(review).findByRole("alert");
    expect(alert.textContent).toContain("not_presented");
    expect(alert.textContent).toContain("open the item before deciding on it");
  });
});

describe("Operations: a confirmation belongs to one operation", () => {
  it("a Stop confirmation does not turn into a Resume when the polled switch flips (nothing is sent)", async () => {
    let state: "clear" | "set" = "clear";
    const { calls, queryClient } = open({
      "GET /api/kill-switch": () => json(200, killSwitch(state)),
      "POST /api/operations/kill-switch/resume": () => json(200, action({ operation: "resume", result: "clear" })),
      "POST /api/operations/kill-switch/stop": () => json(200, action({ result: "set" })),
    });
    const stop = await panelOf("Stop");
    typeIn(stop, "Reason", "disk almost full");
    press(stop, "Review and confirm");
    expect(stop.getAttribute("data-phase")).toBe("confirm");
    // something else sets the switch; the screen reads it again
    state = "set";
    await queryClient.invalidateQueries({ queryKey: ["read"] });
    const resume = await screen.findByRole("heading", { name: "Resume" }).then((h) => h.closest("section") as HTMLElement);
    expect(screen.queryByRole("heading", { name: "Stop" })).toBeNull();
    // the Resume panel is a new one: details, not a confirmation; nothing it could send
    expect(resume.getAttribute("data-phase")).toBe("edit");
    expect(within(resume).queryByRole("button", { name: "Resume" })).toBeNull();
    expect(within(resume).getByLabelText<HTMLInputElement>("Reason").value).toBe("");
    expect(posts(calls)).toHaveLength(0);
    // and back: a Resume confirmation does not turn into a Stop either
    typeIn(resume, "Reason", "the disk was cleaned");
    press(resume, "Review and confirm");
    state = "clear";
    await queryClient.invalidateQueries({ queryKey: ["read"] });
    const again = await screen.findByRole("heading", { name: "Stop" }).then((h) => h.closest("section") as HTMLElement);
    expect(again.getAttribute("data-phase")).toBe("edit");
    expect(within(again).queryByRole("button", { name: "Stop everything" })).toBeNull();
    expect(posts(calls)).toHaveLength(0);
  });

  it("an ActionPanel whose id changes starts again (phase, request id)", () => {
    const seen: string[] = [];
    const result: ActionResult = { operation: "stop", outcome: "done", at: "2026-11-21T09:00:00Z", target: null, result: null, jobs_handled: null };
    function Host() {
      const [id, setId] = useState("one");
      return (
        <>
          <button
            type="button"
            onClick={() => {
              setId("two");
            }}
          >
            switch
          </button>
          <ActionPanel
            id={id}
            title={`Panel ${id}`}
            term="operation.stop"
            tag="probe"
            intro="x"
            fields={[{ name: "why", label: "Why", term: "field.reason_text", kind: "text", optional: true }]}
            impact={() => <p>impact</p>}
            actionLabel="Go"
            execute={(_v, requestId) => {
              seen.push(`${id}:${requestId}`);
              return Promise.resolve(result);
            }}
          />
        </>
      );
    }
    renderUi(<Host />);
    fireEvent.click(screen.getByRole("button", { name: "Review and confirm" }));
    expect(screen.getByRole("group", { name: "Panel one: confirm" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "switch" }));
    expect(screen.queryByRole("group", { name: /confirm$/ })).toBeNull();
    expect(screen.queryByRole("button", { name: /Go|ready in a moment/ })).toBeNull();
    expect(screen.getByRole("heading", { name: "Panel two" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Review and confirm" })).toBeTruthy();
    expect(seen).toEqual([]);
  });
});

describe("Operations: refusals that change what must be done next", () => {
  it("names a 409 by what it means (the policy cannot decide, a stale revision, a reused request id)", async () => {
    const answers = [
      ["policy_inconclusive", "blocked by unknown contract values", /cannot decide with the evidence it has/],
      ["stale_revision", "the item changed since it was shown", /open it again on the review screen/],
      ["idempotency_conflict", "this request id was used for a different request", /start the operation again/],
    ] as const;
    let n = 0;
    open({
      "POST /api/operations/kill-switch/stop": () => {
        const [code, reason] = answers[n++] ?? answers[0];
        return json(409, { error: code, reasons: [reason] });
      },
    });
    const stop = await panelOf("Stop");
    typeIn(stop, "Reason", "maintenance window");
    press(stop, "Review and confirm");
    for (const [code, reason, hint] of answers) {
      await pressAction(stop, "Stop everything");
      await waitFor(() => {
        expect(within(stop).getByRole("alert").textContent).toContain(code);
      });
      const alert = within(stop).getByRole("alert");
      expect(alert.getAttribute("data-kind")).toBe("conflict");
      expect(alert.textContent).toContain("HTTP 409");
      expect(alert.textContent).toContain(reason);
      expect(alert.textContent).toMatch(hint);
    }
  });

  it("nothing a refused or successful operation leaves in the query cache holds a credential (there is none to hold)", async () => {
    const { queryClient } = open({
      "POST /api/operations/kill-switch/stop": () => json(200, action({ target: "kill-switch", result: "set" })),
    });
    const stop = await panelOf("Stop");
    typeIn(stop, "Reason", "maintenance window");
    await confirmAndRun(stop, "Stop everything");
    await within(stop).findByText("Done.");
    const cached = queryClient.getMutationCache().getAll();
    expect(cached.length).toBeGreaterThan(0);
    for (const mutation of cached) {
      expect(Object.keys(mutation.state.variables as object).sort()).toEqual(["rid", "v"]);
      expect(JSON.stringify(mutation.state.variables ?? null)).not.toMatch(/token|password|secret/i);
    }
  });
});

// ---------------------------------------------------------------------------------------------- Y29: both languages

type Language = "en" | "ja";

function render(locale: Language, over: Routes = {}, who: object = ME, path = "/operations") {
  const { fetch, calls } = scriptedFetch(readRoutes(over, who));
  const rendered = renderApp(createApiClient(fetch), path, QUIET_POLLING, { locale });
  return { calls, ...rendered };
}
const message = (language: Language, key: string, params: Record<string, string> = {}): string =>
  (CATALOG_OF[language][key] ?? `MISSING ${key}`).replace(/\{(\w+)\}/g, (_w, name: string) => params[name] ?? `{${name}}`);
/** The panel of an operation by its id (its title is in the language of the screen). */
const panelById = (container: Element, id: string): HTMLElement => {
  const found = container.querySelector<HTMLElement>(`[data-panel='${id}']`);
  if (found === null) throw new Error(`no panel ${id}`);
  return found;
};
const field = (panel: HTMLElement, id: string) => panel.querySelector<HTMLInputElement | HTMLSelectElement>(`#${panel.getAttribute("data-panel") ?? ""}-${id}`) as HTMLInputElement;
const reviewButton = (panel: HTMLElement) => Array.from(panel.querySelectorAll<HTMLButtonElement>("button:not([data-info-chip])")).at(-1) as HTMLButtonElement;
/** The operations are open and the controls are on the screen. */
const ready = (container: Element) =>
  waitFor(() => {
    expect(screen.getByTestId("operations-bar").getAttribute("data-operations")).toBe("open");
    expect(container.querySelector("[data-panel='ops-stop']")).not.toBeNull();
    expect(container.querySelector("[data-group='permits'] table")).not.toBeNull();
  });
const englishOnlyTexts = () =>
  Object.keys(CATALOG_OF.en)
    .filter((k) => k.startsWith("views.operations."))
    .filter((k) => placeholdersOf(message("en", k)).length === 0 && message("en", k).split(" ").length >= 3 && message("ja", k) !== message("en", k))
    .map((k) => message("en", k));

/** What the screen itself writes while the operations are open and the switch is clear (the keys of this view that it shows). */
const OPEN = [
  "views.operations.open",
  "views.operations.each_one",
  "views.operations.kill.heading",
  "views.operations.kill.clear",
  "views.operations.stop.intro",
  "views.operations.cancel.heading",
  "views.operations.cancel_job.title",
  "views.operations.cancel_job.intro",
  "views.operations.cancel_job.id_label",
  "views.operations.cancel_job.id_hint",
  "views.operations.cancel_workflow.title",
  "views.operations.cancel_workflow.intro",
  "views.operations.cancel_workflow.id_label",
  "views.operations.permits.heading",
  "views.operations.permits.list_note",
  "views.operations.review.heading",
  "views.operations.review.title",
  "views.operations.review.intro",
  "views.operations.review.item_label",
  "views.operations.review.item_hint",
  "views.operations.review.revision_label",
  "views.operations.review.revision_hint",
  "views.operations.review.decision_label",
  "views.operations.review.code_label",
  "views.operations.reason.label",
  "views.operations.reason.hint",
];

describe("Operations in both languages (Y29)", () => {
  it("English: the existing texts, and no Japanese in the view", async () => {
    const { container } = render("en");
    await ready(container);
    for (const key of OPEN) expect(container.textContent).toContain(message("en", key));
    expect(container.textContent).toContain("Operations are open: anyone who can reach this port can run them.");
    expect(japaneseTexts(container.querySelector("main") as HTMLElement)).toEqual([]);
  });

  it("Japanese: the view's own texts are Japanese and none of its English texts is left", async () => {
    const { container } = render("ja");
    await ready(container);
    for (const key of OPEN) expect(container.textContent).toContain(message("ja", key));
    for (const english of englishOnlyTexts()) expect(container.textContent).not.toContain(english);
    // the notice that anyone who can reach the port can operate is kept in meaning (ADR-0073 decision 9)
    expect(container.querySelector("main .hint")?.textContent).toContain("このポートに到達できる人は誰でも実行できます");
    expect(screen.getByRole("heading", { name: "操作", level: 2 })).toBeTruthy();
  });

  it("Japanese: with nobody resolved the introduction says the operations are not available and does not say they are open", async () => {
    const { container } = render("ja", {}, NO_ACTOR);
    await waitFor(() => {
      expect(screen.getByTestId("operations-bar").getAttribute("data-operations")).toBe("disabled");
    });
    const text = container.querySelector("main")?.textContent ?? "";
    expect(text).toContain(message("ja", "views.operations.not_available"));
    expect(text).not.toContain(message("ja", "views.operations.open"));
    expect(text).not.toContain("operating actor");
    // every panel is locked, with the commands that fix it kept as typed
    for (const id of ["ops-stop", "ops-cancel-job", "ops-cancel-workflow", "ops-review-decide"]) {
      const panel = panelById(container, id);
      expect(panel.getAttribute("data-locked")).toBe("true");
      expect(panel.querySelector("[data-locked-reason]")?.textContent).toContain("factory permit actor-add");
    }
  });

  it("Japanese: while who operations run as is unknown, and when it cannot be read, the panels say so in Japanese", async () => {
    const pending = render("ja", { "GET /api/me": () => new Promise<Response>(() => undefined) });
    await waitFor(() => {
      expect(panelById(pending.container, "ops-stop").querySelector("[data-locked-reason]")?.textContent).toContain(message("ja", "views.operations.locked.pending"));
    });
    expect(pending.container.textContent).toContain(message("ja", "views.operations.checking"));
    pending.unmount();
    const failed = render("ja", { "GET /api/me": () => json(503, { error: "registry_unavailable", reasons: ["down"] }) });
    await waitFor(() => {
      expect(panelById(failed.container, "ops-stop").querySelector("[data-locked-reason]")?.textContent).toContain(message("ja", "views.operations.locked.read_failed"));
    });
  });

  it.each(["en", "ja"] as const)("%s: the kill switch states and the resume panel", async (language) => {
    const set = render(language, { "GET /api/kill-switch": () => json(200, killSwitch("set")) });
    await waitFor(() => {
      expect(set.container.querySelector("[data-kill-state='set']")?.textContent).toBe(message(language, "views.operations.kill.set"));
    });
    expect(panelById(set.container, "ops-resume").textContent).toContain(message(language, "views.operations.resume.intro"));
    expect(set.container.querySelector("[data-panel='ops-stop']")).toBeNull();
    set.unmount();
    const unknown = render(language, { "GET /api/kill-switch": () => json(200, killSwitch("unmeasured")) });
    await waitFor(() => {
      expect(unknown.container.querySelector("[data-kill-state='unknown']")?.textContent).toBe(message(language, "views.operations.kill.unknown"));
    });
  });

  it.each(["en", "ja"] as const)("%s: a Project says what an operation is not limited by", async (language) => {
    const { container } = render(language, {}, ME, "/operations?project=fraud_demo");
    await ready(container);
    const notes = Array.from(container.querySelectorAll("[data-scope-reach='true']")).map((n) => n.textContent);
    const expected = [
      message(language, "views.operations.kill.scope", { project: "fraud_demo" }),
      message(language, "views.operations.cancel.scope", { project: "fraud_demo" }),
      message(language, "views.operations.review.scope", { project: "fraud_demo" }),
    ];
    for (const sentence of expected) expect(notes.filter((n) => n.includes(sentence))).toHaveLength(1);
  });

  it.each(["en", "ja"] as const)("%s: the confirmation of Stop and of Cancel a job say they are not limited to the Project", async (language) => {
    const { container } = render(language, {}, ME, "/operations?project=fraud_demo");
    await ready(container);
    const stop = panelById(container, "ops-stop");
    fireEvent.change(field(stop, "reason"), { target: { value: "maintenance window" } });
    fireEvent.click(reviewButton(stop));
    const stopImpact = stop.querySelector("[data-impact]") as HTMLElement;
    expect(stopImpact.textContent).toContain(message(language, "views.operations.stop.scope", { project: "fraud_demo" }));
    expect(stopImpact.textContent).toContain(message(language, "views.operations.stop.impact"));
    const job = panelById(container, "ops-cancel-job");
    fireEvent.change(field(job, "job_id"), { target: { value: JOB } });
    fireEvent.change(field(job, "reason"), { target: { value: "maintenance window" } });
    fireEvent.click(reviewButton(job));
    expect(job.querySelector("[data-impact]")?.textContent).toContain(message(language, "views.operations.cancel_job.scope", { project: "fraud_demo" }));
  });

  it.each(["en", "ja"] as const)("%s: the permit note keeps the command and the review screen address as typed", async (language) => {
    const { container } = render(language);
    await ready(container);
    const note = container.querySelector("[data-permit-note]") as HTMLElement;
    expect(note.querySelector("code")?.textContent).toBe("factory permit ...");
    expect(note.textContent).toContain(":8200");
    expect(note.textContent).toBe(message(language, "views.operations.permits.note", { command: "factory permit ..." }));
  });

  it("Japanese: the confirmation of Cancel a job says what will happen, with the id as typed and the reason as quoted", async () => {
    const { container, calls } = render("ja");
    await ready(container);
    const panel = panelById(container, "ops-cancel-job");
    fireEvent.change(field(panel, "job_id"), { target: { value: JOB } });
    fireEvent.change(field(panel, "reason"), { target: { value: "maintenance window" } });
    fireEvent.click(reviewButton(panel));
    const impact = panel.querySelector("[data-impact]") as HTMLElement;
    expect(impact.textContent).toContain(message("ja", "views.operations.cancel_job.impact", { job: JOB }));
    expect(impact.querySelector("code")?.textContent).toBe(JOB);
    expect(impact.querySelector("q.quoted")?.textContent).toBe("maintenance window");
    expect(impact.textContent).toContain(message("ja", "views.operations.reason.is"));
    expect(calls.filter((c) => c.method === "POST")).toHaveLength(0);
  });

  it("Japanese: the confirmation of Cancel a workflow names the workflow in its own element", async () => {
    const { container } = render("ja");
    await ready(container);
    const panel = panelById(container, "ops-cancel-workflow");
    fireEvent.change(field(panel, "workflow_id"), { target: { value: WORKFLOW } });
    fireEvent.change(field(panel, "reason"), { target: { value: "wrong data" } });
    fireEvent.click(reviewButton(panel));
    const impact = panel.querySelector("[data-impact]") as HTMLElement;
    expect(impact.textContent).toContain(message("ja", "views.operations.cancel_workflow.impact", { workflow: WORKFLOW }));
    expect(impact.querySelector("code")?.textContent).toBe(WORKFLOW);
  });

  it.each(["en", "ja"] as const)("%s: the confirmation of the review decision keeps the values and says what happens to the item", async (language) => {
    const { container } = render(language);
    await ready(container);
    const panel = panelById(container, "ops-review-decide");
    fireEvent.change(field(panel, "item_id"), { target: { value: ITEM } });
    fireEvent.change(field(panel, "expected_revision"), { target: { value: "2" } });
    fireEvent.change(field(panel, "reason"), { target: { value: "unsure" } });
    fireEvent.click(reviewButton(panel));
    const impact = panel.querySelector("[data-impact]") as HTMLElement;
    const sentence = message(language, "views.operations.review.impact", { action: "hold", item: ITEM, revision: "2", reason: "unsure" });
    expect(impact.textContent).toContain(sentence);
    expect(impact.textContent).toContain(message(language, "views.operations.review.hold_effect"));
    expect(Array.from(impact.querySelectorAll("strong")).map((e) => e.textContent)).toEqual(["hold", "unsure"]);
    expect(impact.querySelector("code")?.textContent).toBe(ITEM);
  });

  it.each(["en", "ja"] as const)("%s: a reason code that does not fit the decision says so, with the allowed codes as values", async (language) => {
    const { container } = render(language);
    await ready(container);
    const panel = panelById(container, "ops-review-decide");
    fireEvent.change(field(panel, "item_id"), { target: { value: ITEM } });
    fireEvent.change(field(panel, "expected_revision"), { target: { value: "0" } });
    fireEvent.change(field(panel, "reason"), { target: { value: "duplicate" } });
    const problem = panel.querySelector(".field-problem")?.textContent ?? "";
    expect(problem).toContain(message(language, "views.operations.reason_code.problem", { action: "hold", allowed: "needs context, unsure, escalate" }));
    expect(reviewButton(panel).disabled).toBe(true);
  });

  it.each([
    ["en", "ab", "Reason: at least 3 characters"],
    ["ja", "ab", "理由: 3文字以上で入力してください"],
    ["en", `fct_${"a".repeat(20)}`, "Reason: looks like a secret: never type one here"],
    ["ja", `fct_${"a".repeat(20)}`, "理由: 秘密情報のように見えます: ここには入力しないでください"],
    ["en", "x".repeat(201), "Reason: at most 200 characters"],
    ["ja", "x".repeat(201), "理由: 200文字以内で入力してください"],
  ] as const)("%s: the problem of the reason %#, said in the language of the screen", async (language, typed, said) => {
    const { container } = render(language);
    await ready(container);
    const stop = panelById(container, "ops-stop");
    fireEvent.change(field(stop, "reason"), { target: { value: typed } });
    const problem = stop.querySelector(".field-problem") as HTMLElement;
    expect(problem.textContent).toBe(said);
    expect(reviewButton(stop).disabled).toBe(true);
    if (language === "ja") expect(englishSentences(problem)).toEqual([]);
    else expect(japaneseTexts(problem)).toEqual([]);
  });

  // EXPECTED TO HOLD ONLY AFTER Y25 (components), Y26 (the other views) and Y30 (charts) are done: this view puts shared
  // components (the operation panels, the bar, the permits list, the pager, the sources) on the screen, so an English
  // sentence from one of them shows here until those tasks have moved their texts. It is the whole-screen check of
  // ADR-0074 decision 2 (c); the orchestrator runs it at verify time, after all of them finished. Not skipped.
  it("Japanese: the whole screen has no English sentence outside an identifier", async () => {
    const { container } = render("ja");
    await ready(container);
    expect(englishSentences(container)).toEqual([]);
  });
});

describe("Operations texts are in the catalog (Y29)", () => {
  it("no text is written into the source", () => {
    expect(describeFindings(scanFiles(["src/views/Operations.tsx"]))).toBe("");
  });

  it("English and Japanese have the same keys and the same placeholders", () => {
    const keys = (language: Language) => Object.keys(CATALOG_OF[language]).filter((k) => k.startsWith("views.operations.")).sort();
    expect(keys("en").length).toBeGreaterThan(60);
    expect(keys("ja")).toEqual(keys("en"));
    for (const key of keys("en")) expect([...placeholdersOf(message("ja", key))].sort()).toEqual([...placeholdersOf(message("en", key))].sort());
  });
});
