/// <reference types="node" />
/**
 * The operations of the console against the REAL backend's answers (Y22-S2).
 * `tests/integration/test_y22_console_open_ui.py` serves a fixture project with `create_app(operate_as="operator")`,
 * records the real answers (`/api/me` of a console with an operating actor and of one that resolved nobody, the CSRF
 * value, every read, the answers of a carried-out stop and resume) into a JSON file, and runs this file with
 * `Y22_LIVE_FIXTURES` set to it and `Y22_REQUESTS_OUT` to a path. Without those variables these tests are skipped here
 * (vitest reports them as skipped, not passed); the integration test fails unless every one of them ran and passed.
 *
 * What is checked: the typed client and the operation guard accept the real answers, and the UI, driven the way a person
 * drives it (type, "Review and confirm", press the action button), sends each of the five operations. The requests it
 * sent are written to `Y22_REQUESTS_OUT`, and the integration test REPLAYS them against the real backend: what the UI
 * sends is what the backend accepts, with no token anywhere.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { isActionResult } from "./api/operations";
import { createApiClient, json, pressAction, renderApp, scriptedFetch, settle, type Call } from "./testing";

interface Recorded {
  readonly routes: Record<string, { status: number; body: unknown }>;
  readonly read_only_me: unknown;
  readonly csrf: { csrf: string; header: string };
  readonly kill_switch_set: unknown;
  readonly stop_answer: unknown;
  readonly resume_answer: unknown;
  readonly canaries: readonly string[];
}

const file = process.env.Y22_LIVE_FIXTURES;
const out = process.env.Y22_REQUESTS_OUT;
const recorded: Recorded | null = file === undefined || file === "" ? null : (JSON.parse(readFileSync(file, "utf-8")) as Recorded);

const JOB = "job-0123456789abcdef";
const WORKFLOW = "pipeline-anomaly_demo-0123456789-0123456789-012345678";
const ITEM = `ri-${"0".repeat(24)}`;

function routesOf(r: Recorded, over: Record<string, unknown> = {}) {
  const base = Object.fromEntries(Object.entries(r.routes).map(([key, v]) => [key, () => json(v.status, v.body)]));
  return { ...base, "GET /api/csrf": () => json(200, r.csrf), ...Object.fromEntries(Object.entries(over).map(([k, v]) => [k, () => json(200, v)])) };
}

const writes = (calls: Call[]) => calls.filter((c) => c.method !== "GET");

describe.skipIf(recorded === null)("the operations on the real backend's answers", () => {
  it("the client accepts the real /api/me of a console with an operating actor", async () => {
    if (recorded === null) throw new Error("no recorded answers");
    const { fetch } = scriptedFetch(routesOf(recorded));
    const me = await createApiClient(fetch).me();
    expect(me).toMatchObject({ can_operate: true, read_only: false, actor_id: "operator", reason: null, auto_selected: false });
    expect(me.role).not.toBeNull();
    expect(me.remedies).toEqual([]);
  });

  it("the client accepts the real /api/me of a console that resolved nobody, with the reason and the remedies", async () => {
    if (recorded === null) throw new Error("no recorded answers");
    const { fetch } = scriptedFetch(routesOf(recorded, { "GET /api/me": recorded.read_only_me }));
    const me = await createApiClient(fetch).me();
    expect(me).toMatchObject({ can_operate: false, read_only: true, actor_id: null, role: null, reason: "several_human_actors" });
    expect(me.remedies.length).toBeGreaterThan(0);
    expect(me.remedies).toContain("factory console serve --as <actor-id>");
  });

  it("the real CSRF answer and the real answers of a carried-out stop and resume pass the guards", () => {
    if (recorded === null) throw new Error("no recorded answers");
    expect(recorded.csrf.header).toBe("X-CSRF-Token");
    expect(isActionResult(recorded.stop_answer)).toBe(true);
    expect(isActionResult(recorded.resume_answer)).toBe(true);
    expect(recorded.stop_answer).toMatchObject({ operation: "stop", result: "set" });
    expect(recorded.resume_answer).toMatchObject({ operation: "resume", result: "clear" });
  });

  it("the UI sends all five operations after their confirmations, and writes the requests for the backend to replay", async () => {
    if (recorded === null) throw new Error("no recorded answers");
    const sent: { operation: string; method: string; url: string; headers: Record<string, string>; body: string | null }[] = [];
    const record = (operation: string, call: Call) => {
      sent.push({ operation, method: call.method, url: call.url, headers: call.headers, body: call.body });
    };
    const answer = (operation: string, over: Record<string, unknown> = {}) => ({
      operation,
      outcome: "done",
      at: "2026-11-24T09:00:00Z",
      target: null,
      result: null,
      jobs_handled: null,
      ...over,
    });
    const typeIn = (scope: HTMLElement, label: string, value: string) => {
      fireEvent.change(within(scope).getByLabelText(label), { target: { value } });
    };
    const panelOf = async (name: string): Promise<HTMLElement> => {
      const panel = (await screen.findByRole("heading", { name })).closest("section") as HTMLElement;
      await waitFor(() => {
        expect(panel.getAttribute("data-locked")).toBeNull();
      });
      return panel;
    };
    const confirmThenPress = async (panel: HTMLElement, action: string, calls: Call[], expectedWrites: number) => {
      fireEvent.click(within(panel).getByRole("button", { name: "Review and confirm" }));
      await settle();
      expect(writes(calls)).toHaveLength(expectedWrites - 1); // nothing is sent by the confirmation step itself
      await pressAction(panel, action);
      await waitFor(() => {
        expect(writes(calls)).toHaveLength(expectedWrites);
      });
    };

    // Stop (the switch is clear), then Resume (it is set): two renderings, as the screen offers one or the other
    for (const [state, name, action, operation, reply, path] of [
      ["clear", "Stop", "Stop everything", "stop", recorded.stop_answer, "/api/operations/kill-switch/stop"],
      ["set", "Resume", "Resume", "resume", recorded.resume_answer, "/api/operations/kill-switch/resume"],
    ] as const) {
      const { fetch, calls } = scriptedFetch({
        ...routesOf(recorded, state === "set" ? { "GET /api/kill-switch": recorded.kill_switch_set } : {}),
        [`POST ${path}`]: (call) => {
          record(operation, call);
          return json(200, reply);
        },
      });
      const { unmount } = renderApp(createApiClient(fetch), "/operations");
      const panel = await panelOf(name);
      typeIn(panel, "Reason", `live ${operation} of the open console`);
      await confirmThenPress(panel, action, calls, 1);
      await within(panel).findByText("Done.");
      unmount();
    }

    // the other three, on the clear console
    const { fetch, calls } = scriptedFetch({
      ...routesOf(recorded),
      "POST /api/operations/jobs/cancel": (call) => {
        record("cancel_job", call);
        return json(200, answer("cancel_job", { target: JOB, result: "cancelled" }));
      },
      "POST /api/operations/workflows/cancel": (call) => {
        record("cancel_workflow", call);
        return json(200, answer("cancel_workflow", { target: WORKFLOW, result: "cancel_requested" }));
      },
      "POST /api/operations/review/decide": (call) => {
        record("review_decide", call);
        return json(200, answer("review_decide", { target: ITEM, result: "held" }));
      },
    });
    renderApp(createApiClient(fetch), "/operations");
    const job = await panelOf("Cancel a job");
    typeIn(job, "Job id", JOB);
    typeIn(job, "Reason", "live cancel of a job");
    await confirmThenPress(job, "Cancel the job", calls, 1);
    const wf = await panelOf("Cancel a workflow");
    typeIn(wf, "Workflow id", WORKFLOW);
    typeIn(wf, "Reason", "live cancel of a workflow");
    await confirmThenPress(wf, "Cancel the workflow", calls, 2);
    const review = await panelOf("Hold or reject an item");
    typeIn(review, "Item id", ITEM);
    typeIn(review, "Revision you saw", "0");
    fireEvent.change(within(review).getByLabelText("Reason code"), { target: { value: "unsure" } });
    await confirmThenPress(review, "Record the decision", calls, 3);

    expect(sent.map((s) => s.operation)).toEqual(["stop", "resume", "cancel_job", "cancel_workflow", "review_decide"]);
    for (const s of sent) {
      expect(s.method).toBe("POST");
      expect(s.headers["X-CSRF-Token"], s.operation).toBe(recorded.csrf.csrf);
      expect(Object.keys(JSON.parse(s.body ?? "{}") as object), s.operation).not.toContain("token");
      expect(s.body, s.operation).not.toMatch(/fct_/);
    }
    if (out === undefined || out === "") throw new Error("Y22_REQUESTS_OUT is not set");
    writeFileSync(out, JSON.stringify(sent));
  });

  it("every screen of the real project is shown with the bar and no canary", async () => {
    if (recorded === null) throw new Error("no recorded answers");
    const { fetch } = scriptedFetch(routesOf(recorded));
    renderApp(createApiClient(fetch), "/");
    await waitFor(() => {
      expect(screen.getByTestId("operations-bar").textContent).toContain("Operations are open: they run as operator");
    });
    const text = document.body.textContent;
    for (const canary of recorded.canaries) expect(text, canary).not.toContain(canary);
  });
});
