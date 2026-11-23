import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { useState } from "react";
import type { ActionResult } from "../api/operations";
import { ActionPanel } from "../components/ActionPanel";
import { createApiClient, json, renderApp, renderUi, scriptedFetch, AGENT, ANONYMOUS, ME, type Call } from "../testing";
import { killSwitch, readRoutes, rowsPage, type Routes } from "../testFixtures";

const TOKEN = "fct_operator-token-0123456789abcdef";
const DIGEST_C = `sha256:${"c1".repeat(32)}`;
const DIGEST_R = `sha256:${"e2".repeat(32)}`;
const DIGEST_P = `sha256:${"d3".repeat(32)}`;
const PERMIT = "permit-0123456789abcdef";
const JOB = "job-0123456789abcdef";
const WORKFLOW = "pipeline-anomaly-0123456789-0123456789-012345678";
const ITEM = `ri-${"0".repeat(24)}`;

const action = (over: Record<string, unknown> = {}) => ({
  operation: "stop",
  outcome: "done",
  at: "2026-11-21T09:00:00Z",
  target: null,
  result: null,
  permit_id: null,
  permit_digest: null,
  expires_at: null,
  candidate: null,
  evaluation_report: null,
  jobs_handled: null,
  ...over,
});
const packet = (over: Record<string, unknown> = {}) => ({
  review: DIGEST_P,
  candidate: DIGEST_C,
  evaluation_report: DIGEST_R,
  case: "anomaly",
  verdict: "pass",
  current_release: null,
  issuable: true,
  problem_count: 0,
  problems: null,
  settings_set: true,
  default_expiry_hours: 24,
  max_expiry_hours: 72,
  at: "2026-11-21T09:00:00Z",
  ...over,
});

function open(over: Routes = {}, who?: typeof AGENT | typeof ANONYMOUS) {
  const { fetch, calls } = scriptedFetch(readRoutes(over, who));
  const rendered = renderApp(createApiClient(fetch), "/operations");
  return { calls, ...rendered };
}
const typeIn = (scope: HTMLElement, label: RegExp | string, value: string) => {
  fireEvent.change(within(scope).getByLabelText(label), { target: { value } });
};
const press = (scope: HTMLElement, name: RegExp | string) => {
  fireEvent.click(within(scope).getByRole("button", { name }));
};
const posts = (calls: Call[]) => calls.filter((c) => c.method === "POST");
const bodyOf = (call: Call | undefined) => JSON.parse(call?.body ?? "{}") as Record<string, unknown>;

function confirmAndRun(scope: HTMLElement, label: string) {
  press(scope, "Review and confirm");
  typeIn(scope, /Your actor token/, TOKEN);
  press(scope, label);
}

describe("Operations", () => {
  it("is a screen of the console with a panel for every operation", async () => {
    open();
    await screen.findByRole("heading", { name: "Operations" });
    for (const name of ["Stop", "Cancel a job", "Cancel a workflow", "Issue a permit", "Revoke a permit", "Hold or reject an item"]) {
      expect(await screen.findByRole("heading", { name })).toBeTruthy();
    }
    expect(screen.queryByRole("heading", { name: "Resume" })).toBeNull(); // the switch is clear
    expect(await screen.findByRole("table", { name: "Permits" })).toBeTruthy();
    expect(screen.getByRole("link", { name: "Operations" })).toBeTruthy();
  });

  it("sends nothing on its own: opening the screen only reads", async () => {
    const { calls } = open();
    await screen.findByRole("heading", { name: "Stop" });
    expect(posts(calls)).toHaveLength(0);
  });

  it("a read-only role (the agent) is offered no operation and sends nothing", async () => {
    const { calls } = open({}, AGENT);
    await screen.findByText(/role is read-only in the console/);
    expect(screen.getByText(/The agent role is read-only/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Review and confirm" })).toBeNull();
    expect(screen.queryByRole("heading", { name: "Stop" })).toBeNull();
    expect(posts(calls)).toHaveLength(0);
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
});

describe("Operations: stop", () => {
  it("confirms, asks for the token, posts it once, shows the result and reads the switch again", async () => {
    let switchReads = 0;
    const { calls } = open({
      "GET /api/kill-switch": () => {
        switchReads += 1;
        return json(200, killSwitch("clear"));
      },
      "POST /api/operations/kill-switch/stop": () => json(200, action({ target: "kill-switch", result: "set", jobs_handled: 3 })),
    });
    const stop = await screen.findByRole("heading", { name: "Stop" }).then((h) => h.closest("section") as HTMLElement);
    typeIn(stop, "Reason", "disk almost full");
    press(stop, "Review and confirm");
    expect(within(stop).getByText(/Sets the kill switch now/)).toBeTruthy();
    expect(within(stop).getByText("disk almost full")).toBeTruthy();
    expect(posts(calls)).toHaveLength(0); // the impact is shown; nothing is sent yet
    typeIn(stop, /Your actor token/, TOKEN);
    const before = switchReads;
    press(stop, "Stop everything");
    await within(stop).findByText("Done.");
    const sent = posts(calls);
    expect(sent).toHaveLength(1);
    expect(sent[0]?.url).toBe("/api/operations/kill-switch/stop");
    expect(sent[0]?.headers["X-CSRF-Token"]).toBe("c".repeat(43));
    const body = bodyOf(sent[0]);
    expect(body).toMatchObject({ token: TOKEN, reason: "disk almost full" });
    expect(String(body.request_id)).toMatch(/^stop-[0-9a-f-]+$/);
    expect(within(stop).getByText("3")).toBeTruthy(); // jobs handled
    await waitFor(() => {
      expect(switchReads).toBeGreaterThan(before); // what changed is read again
    });
    expect(document.body.textContent).not.toContain(TOKEN);
    expect(Array.from(document.querySelectorAll("input")).every((i) => !i.value.includes(TOKEN))).toBe(true);
  });

  it("a reason that is too short or token-shaped cannot be confirmed", async () => {
    open();
    const stop = await screen.findByRole("heading", { name: "Stop" }).then((h) => h.closest("section") as HTMLElement);
    const next = within(stop).getByRole<HTMLButtonElement>("button", { name: "Review and confirm" });
    typeIn(stop, "Reason", "ab");
    expect(next.disabled).toBe(true);
    typeIn(stop, "Reason", "see fct_AbCdEfGhIjKlMnOpQrStUvWxYz012345");
    expect(next.disabled).toBe(true);
    expect(within(stop).getByText(/looks like a token/)).toBeTruthy();
    typeIn(stop, "Reason", "maintenance window");
    expect(next.disabled).toBe(false);
  });

  it("shows a policy refusal, a wrong token and an audit failure as what they are", async () => {
    const answers = [
      [403, "policy_denied", "role business_owner may not stop: it is not allowed"],
      [403, "reauthentication_failed", "the token is not the signed-in actor's registered token"],
      [503, "audit_failed", "the operation was carried out, but the console's audit row could not be written"],
    ] as const;
    let n = 0;
    open({
      "POST /api/operations/kill-switch/stop": () => {
        const [status, code, reason] = answers[n++] ?? answers[0];
        return json(status, { error: code, reasons: [reason] });
      },
    });
    const stop = await screen.findByRole("heading", { name: "Stop" }).then((h) => h.closest("section") as HTMLElement);
    typeIn(stop, "Reason", "maintenance window");
    press(stop, "Review and confirm");
    for (const [status, code, reason] of answers) {
      typeIn(stop, /Your actor token/, TOKEN);
      press(stop, "Stop everything");
      await waitFor(() => {
        expect(within(stop).getByRole("alert").textContent).toContain(code);
      });
      const alert = within(stop).getByRole("alert");
      expect(alert.textContent).toContain(`HTTP ${String(status)}`);
      expect(alert.textContent).toContain(reason);
      expect(within(stop).queryByText("Done.")).toBeNull();
    }
  });

  it("a 401 of an operation asks the session check again (the viewer is anonymous: the operations are locked)", async () => {
    let meCalls = 0;
    open({
      "GET /api/me": () => {
        meCalls += 1;
        return json(200, meCalls === 1 ? ME : ANONYMOUS);
      },
      "POST /api/operations/kill-switch/stop": () => json(401, { error: "not_authenticated", reasons: ["sign in first (no live session)"] }),
    });
    const stop = await screen.findByRole("heading", { name: "Stop" }).then((h) => h.closest("section") as HTMLElement);
    typeIn(stop, "Reason", "maintenance window");
    confirmAndRun(stop, "Stop everything");
    await screen.findByRole("button", { name: "Sign in" });
    expect(meCalls).toBeGreaterThan(1);
    // the session is gone: the same panel is locked, with the reason, and nothing more can be sent
    await waitFor(() => {
      expect(within(stop).getByRole("button", { name: "Review and confirm" }).hasAttribute("disabled")).toBe(true);
    });
    expect(stop.getAttribute("data-locked")).toBe("true");
  });
});

describe("Operations: resume", () => {
  it("posts to the resume route with the reason and says what was done", async () => {
    const { calls } = open({
      "GET /api/kill-switch": () => json(200, killSwitch("set")),
      "POST /api/operations/kill-switch/resume": () => json(200, action({ operation: "resume", target: "kill-switch", result: "clear" })),
    });
    const resume = await screen.findByRole("heading", { name: "Resume" }).then((h) => h.closest("section") as HTMLElement);
    typeIn(resume, "Reason", "the disk was cleaned");
    confirmAndRun(resume, "Resume");
    await within(resume).findByText("Done.");
    expect(posts(calls)[0]?.url).toBe("/api/operations/kill-switch/resume");
    expect(bodyOf(posts(calls)[0])).toMatchObject({ reason: "the disk was cleaned", token: TOKEN });
    expect(within(resume).getByText("clear")).toBeTruthy();
  });
});

describe("Operations: cancel", () => {
  it("cancels a job by id, and a missing job is a 404 shown as such", async () => {
    let missing = false;
    const { calls } = open({
      "POST /api/operations/jobs/cancel": () =>
        missing ? json(404, { error: "unknown_job", reasons: ["no job has this id"] }) : json(200, action({ operation: "cancel_job", target: JOB, result: "cancelled" })),
    });
    const cancel = await screen.findByRole("heading", { name: "Cancel a job" }).then((h) => h.closest("section") as HTMLElement);
    expect(within(cancel).getByRole<HTMLButtonElement>("button", { name: "Review and confirm" }).disabled).toBe(true);
    typeIn(cancel, "Job id", "job-123");
    expect(within(cancel).getByText(/Job id: not in the expected form/)).toBeTruthy();
    typeIn(cancel, "Job id", JOB);
    typeIn(cancel, "Reason", "no longer needed");
    confirmAndRun(cancel, "Cancel the job");
    await within(cancel).findByText("Done.");
    expect(bodyOf(posts(calls)[0])).toMatchObject({ job_id: JOB, reason: "no longer needed", token: TOKEN });
    expect(within(cancel).getByText("cancelled")).toBeTruthy();
    // a second one, for a job that is not there
    missing = true;
    fireEvent.click(within(cancel).getByRole("button", { name: "Start another" }));
    typeIn(cancel, "Job id", "job-ffffffffffffffff");
    typeIn(cancel, "Reason", "a stale job id");
    confirmAndRun(cancel, "Cancel the job");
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
    const wf = await screen.findByRole("heading", { name: "Cancel a workflow" }).then((h) => h.closest("section") as HTMLElement);
    typeIn(wf, "Workflow id", WORKFLOW);
    typeIn(wf, "Reason", "the stage is stuck");
    press(wf, "Review and confirm");
    typeIn(wf, /Your actor token/, TOKEN);
    press(wf, "Cancel the workflow");
    const alert = await within(wf).findByRole("alert");
    expect(alert.textContent).toContain("HTTP 503");
    expect(alert.textContent).toContain("temporal_unavailable");
    typeIn(wf, /Your actor token/, TOKEN);
    press(wf, "Cancel the workflow");
    await within(wf).findByText("Already in that state: nothing was changed.");
    expect(within(wf).getByText("already finished")).toBeTruthy();
  });
});

describe("Operations: permits", () => {
  const issued = action({
    operation: "permit_issue",
    target: PERMIT,
    permit_id: PERMIT,
    permit_digest: DIGEST_P,
    candidate: DIGEST_C,
    evaluation_report: DIGEST_R,
    expires_at: "2026-11-22T09:00:00Z",
  });

  async function fill() {
    const issue = await screen.findByRole("heading", { name: "Issue a permit" }).then((h) => h.closest("section") as HTMLElement);
    typeIn(issue, "Candidate digest", DIGEST_C);
    typeIn(issue, "Evaluation report digest", DIGEST_R);
    return issue;
  }

  it("reads the review packet first, shows what the permit is bound to, then issues with both digests", async () => {
    const { calls } = open({
      "POST /api/operations/permits/preview": () => json(200, packet()),
      "POST /api/operations/permits/issue": () => json(200, issued),
    });
    const issue = await fill();
    expect(within(issue).getByRole<HTMLButtonElement>("button", { name: "Review and confirm" }).disabled).toBe(true);
    press(issue, "Read the review packet");
    await within(issue).findByText("This packet can be approved.");
    expect(within(issue).getByText(DIGEST_P)).toBeTruthy();
    // the preview decides nothing: no token is sent with it
    const preview = bodyOf(posts(calls)[0]);
    expect(posts(calls)[0]?.url).toBe("/api/operations/permits/preview");
    expect(String(preview.request_id)).toMatch(/^permit-preview-/);
    expect({ ...preview, request_id: "-" }).toEqual({ request_id: "-", candidate: DIGEST_C, evaluation_report: DIGEST_R });
    press(issue, "Review and confirm");
    const impact = within(issue).getByText(/Issues a release permit/).closest("div") as HTMLElement;
    expect(impact.textContent).toContain(DIGEST_C);
    expect(impact.textContent).toContain(DIGEST_R);
    expect(impact.textContent).toContain("no release (the first release)");
    expect(impact.textContent).toContain("24 hours");
    expect(posts(calls)).toHaveLength(1);
    typeIn(issue, /Your actor token/, TOKEN);
    press(issue, "Issue the permit");
    await within(issue).findByText("Done.");
    const body = bodyOf(posts(calls)[1]);
    expect(posts(calls)[1]?.url).toBe("/api/operations/permits/issue");
    expect(body).toMatchObject({
      token: TOKEN,
      candidate: DIGEST_C,
      evaluation_report: DIGEST_R,
      case: "anomaly",
      review: DIGEST_P,
      expected_current_release: null,
      expiry_hours: null,
    });
    expect(within(issue).getAllByText(PERMIT).length).toBeGreaterThan(0);
    expect(within(issue).getAllByText(DIGEST_R).length).toBeGreaterThan(0);
    expect(within(issue).getAllByText(DIGEST_C).length).toBeGreaterThan(0);
  });

  it("an expiry typed by the person is sent as a number, and a bad one is refused in the browser", async () => {
    const { calls } = open({
      "POST /api/operations/permits/preview": () => json(200, packet({ current_release: `rel-${"1".repeat(64)}` })),
      "POST /api/operations/permits/issue": () => json(200, issued),
    });
    const issue = await fill();
    typeIn(issue, "Expiry (hours)", "500");
    expect(within(issue).getByText(/at most 168 hours/)).toBeTruthy();
    typeIn(issue, "Expiry (hours)", "0");
    expect(within(issue).getByText(/above 0/)).toBeTruthy();
    typeIn(issue, "Expiry (hours)", "6");
    press(issue, "Read the review packet");
    await within(issue).findByText("This packet can be approved.");
    press(issue, "Review and confirm");
    expect(within(issue).getByText(/6 hours/)).toBeTruthy();
    expect(within(issue).getByText(new RegExp(`rel-${"1".repeat(64)}`))).toBeTruthy();
    typeIn(issue, /Your actor token/, TOKEN);
    press(issue, "Issue the permit");
    await within(issue).findByText("Done.");
    expect(bodyOf(posts(calls)[1])).toMatchObject({ expiry_hours: 6, expected_current_release: `rel-${"1".repeat(64)}` });
  });

  it("an inconclusive or blocked packet is shown with its problems and cannot be confirmed", async () => {
    const hostile = "<img src=x onerror=alert(1)> blocked by unknown contract values";
    const { calls } = open({
      "POST /api/operations/permits/preview": () =>
        json(200, packet({ verdict: "inconclusive", issuable: false, problem_count: 1, problems: { error: "review_blocked", reasons: [hostile] } })),
    });
    const issue = await fill();
    press(issue, "Read the review packet");
    await within(issue).findByText(/A permit cannot be issued for this packet/);
    expect(within(issue).getByText("inconclusive")).toBeTruthy();
    expect(within(issue).getByText(hostile)).toBeTruthy(); // text, not markup
    expect(issue.querySelector("img")).toBeNull();
    expect(within(issue).getByRole<HTMLButtonElement>("button", { name: "Review and confirm" }).disabled).toBe(true);
    expect(posts(calls)).toHaveLength(1); // only the read
  });

  it("without the standing release settings the packet cannot be approved here", async () => {
    open({ "POST /api/operations/permits/preview": () => json(200, packet({ settings_set: false, default_expiry_hours: null, max_expiry_hours: null })) });
    const issue = await fill();
    press(issue, "Read the review packet");
    await within(issue).findByText(/standing release settings are not set/);
    expect(within(issue).getByRole<HTMLButtonElement>("button", { name: "Review and confirm" }).disabled).toBe(true);
  });

  it("the desk's refusal of an issue is shown with its reasons (nothing is shown as issued)", async () => {
    open({
      "POST /api/operations/permits/preview": () => json(200, packet()),
      "POST /api/operations/permits/issue": () =>
        json(422, { error: "permit_refused", reasons: ["evaluation verdict is inconclusive, not pass", "the evidence changed since it was reviewed"] }),
    });
    const issue = await fill();
    press(issue, "Read the review packet");
    await within(issue).findByText("This packet can be approved.");
    press(issue, "Review and confirm");
    typeIn(issue, /Your actor token/, TOKEN);
    press(issue, "Issue the permit");
    const alert = await within(issue).findByRole("alert");
    expect(alert.textContent).toContain("permit_refused");
    expect(alert.textContent).toContain("evaluation verdict is inconclusive, not pass");
    expect(within(issue).queryByText("Done.")).toBeNull();
  });

  it("revokes a permit by id and says it is final", async () => {
    const { calls } = open({
      "POST /api/operations/permits/revoke": () => json(200, action({ operation: "permit_revoke", target: PERMIT, permit_id: PERMIT, result: "revoked" })),
    });
    const revoke = await screen.findByRole("heading", { name: "Revoke a permit" }).then((h) => h.closest("section") as HTMLElement);
    typeIn(revoke, "Permit id", PERMIT);
    typeIn(revoke, "Reason", "candidate withdrawn");
    press(revoke, "Review and confirm");
    expect(within(revoke).getByText(/This cannot be undone/)).toBeTruthy();
    typeIn(revoke, /Your actor token/, TOKEN);
    press(revoke, "Revoke the permit");
    await within(revoke).findByText("Done.");
    expect(bodyOf(posts(calls)[0])).toMatchObject({ permit_id: PERMIT, reason: "candidate withdrawn", token: TOKEN });
    expect(within(revoke).getByText("revoked")).toBeTruthy();
  });

  it("the permit list is unreadable (not empty) when the API cannot read it, and a 503 is named", async () => {
    open({ "GET /api/releases/permits": () => json(200, rowsPage(null)) });
    await screen.findByText("Unreadable: Permits");
    expect(screen.queryByRole("table", { name: "Permits" })).toBeNull();
    expect(screen.getByRole("heading", { name: "Issue a permit" })).toBeTruthy(); // the operations are still there
  });

  it("names a 503 of the permit list and keeps the operations", async () => {
    open({ "GET /api/releases/permits": () => json(503, { error: "dashboard_unavailable", reasons: [] }) });
    await screen.findByText(/dashboard_unavailable/);
    expect(screen.getByRole("heading", { name: "Revoke a permit" })).toBeTruthy();
  });
});

describe("Operations: review queue", () => {
  it("holds an item with a hold reason; the console says the label actions stay on the review screen", async () => {
    const { calls } = open({
      "POST /api/operations/review/decide": () => json(200, action({ operation: "review_decide", target: ITEM, result: "held" })),
    });
    const review = await screen.findByRole("heading", { name: "Hold or reject an item" }).then((h) => h.closest("section") as HTMLElement);
    expect(review.textContent).toContain("labelling, correcting and second reviews stay there");
    typeIn(review, "Item id", ITEM);
    typeIn(review, "Revision you saw", "2");
    fireEvent.change(within(review).getByLabelText("Reason code"), { target: { value: "unsure" } });
    press(review, "Review and confirm");
    expect(within(review).getByText(/The item stays in the queue/)).toBeTruthy();
    typeIn(review, /Your actor token/, TOKEN);
    press(review, "Record the decision");
    await within(review).findByText("Done.");
    expect(String(bodyOf(posts(calls)[0]).request_id)).toMatch(/^review-/);
    expect({ ...bodyOf(posts(calls)[0]), request_id: "-" }).toEqual({
      token: TOKEN,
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
    const review = await screen.findByRole("heading", { name: "Hold or reject an item" }).then((h) => h.closest("section") as HTMLElement);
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
    const review = await screen.findByRole("heading", { name: "Hold or reject an item" }).then((h) => h.closest("section") as HTMLElement);
    typeIn(review, "Item id", ITEM);
    typeIn(review, "Revision you saw", "0");
    press(review, "Review and confirm");
    typeIn(review, /Your actor token/, TOKEN);
    press(review, "Record the decision");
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
    const stop = await screen.findByRole("heading", { name: "Stop" }).then((h) => h.closest("section") as HTMLElement);
    typeIn(stop, "Reason", "disk almost full");
    press(stop, "Review and confirm");
    typeIn(stop, /Your actor token/, TOKEN);
    expect(stop.getAttribute("data-phase")).toBe("confirm");
    // something else sets the switch; the screen reads it again
    state = "set";
    await queryClient.invalidateQueries({ queryKey: ["read"] });
    const resume = await screen.findByRole("heading", { name: "Resume" }).then((h) => h.closest("section") as HTMLElement);
    expect(screen.queryByRole("heading", { name: "Stop" })).toBeNull();
    // the Resume panel is a new one: details, not a confirmation; no token; nothing it could send
    expect(resume.getAttribute("data-phase")).toBe("edit");
    expect(within(resume).queryByLabelText(/Your actor token/)).toBeNull();
    expect(within(resume).queryByRole("button", { name: "Resume" })).toBeNull();
    expect(within(resume).getByLabelText<HTMLInputElement>("Reason").value).toBe("");
    expect(posts(calls)).toHaveLength(0);
    expect(document.body.textContent).not.toContain(TOKEN);
    // and back: a Resume confirmation does not turn into a Stop either
    typeIn(resume, "Reason", "the disk was cleaned");
    press(resume, "Review and confirm");
    typeIn(resume, /Your actor token/, TOKEN);
    state = "clear";
    await queryClient.invalidateQueries({ queryKey: ["read"] });
    const again = await screen.findByRole("heading", { name: "Stop" }).then((h) => h.closest("section") as HTMLElement);
    expect(again.getAttribute("data-phase")).toBe("edit");
    expect(within(again).queryByLabelText(/Your actor token/)).toBeNull();
    expect(posts(calls)).toHaveLength(0);
  });

  it("an ActionPanel whose id changes starts again (phase, token, request id)", () => {
    const seen: string[] = [];
    const result: ActionResult = {
      operation: "stop",
      outcome: "done",
      at: "2026-11-21T09:00:00Z",
      target: null,
      result: null,
      permit_id: null,
      permit_digest: null,
      expires_at: null,
      candidate: null,
      evaluation_report: null,
      jobs_handled: null,
    };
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
            tag="probe"
            intro="x"
            fields={[{ name: "why", label: "Why", kind: "text", optional: true }]}
            impact={() => <p>impact</p>}
            actionLabel="Go"
            execute={(_v, _p, token, requestId) => {
              seen.push(`${id}:${token}:${requestId}`);
              return Promise.resolve(result);
            }}
          />
        </>
      );
    }
    renderUi(<Host />);
    fireEvent.click(screen.getByRole("button", { name: "Review and confirm" }));
    fireEvent.change(screen.getByLabelText(/Your actor token/), { target: { value: TOKEN } });
    fireEvent.click(screen.getByRole("button", { name: "switch" }));
    expect(screen.queryByLabelText(/Your actor token/)).toBeNull();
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
    const stop = await screen.findByRole("heading", { name: "Stop" }).then((h) => h.closest("section") as HTMLElement);
    typeIn(stop, "Reason", "maintenance window");
    press(stop, "Review and confirm");
    for (const [code, reason, hint] of answers) {
      typeIn(stop, /Your actor token/, TOKEN);
      press(stop, "Stop everything");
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

  it("after 'the evidence changed' the packet is dropped: it must be read again, with a new request id", async () => {
    const reviews = [DIGEST_P, `sha256:${"f4".repeat(32)}`];
    let previews = 0;
    let issues = 0;
    const { calls } = open({
      "POST /api/operations/permits/preview": () => json(200, packet({ review: reviews[Math.min(previews++, 1)] })),
      "POST /api/operations/permits/issue": () => {
        issues += 1;
        return issues === 1
          ? json(422, { error: "permit_refused", reasons: ["the evidence changed since it was reviewed (review digest differs); review again"] })
          : json(200, action({ operation: "permit_issue", target: PERMIT, permit_id: PERMIT, permit_digest: DIGEST_P, candidate: DIGEST_C, evaluation_report: DIGEST_R }));
      },
    });
    const issue = await screen.findByRole("heading", { name: "Issue a permit" }).then((h) => h.closest("section") as HTMLElement);
    typeIn(issue, "Candidate digest", DIGEST_C);
    typeIn(issue, "Evaluation report digest", DIGEST_R);
    press(issue, "Read the review packet");
    await within(issue).findByText("This packet can be approved.");
    press(issue, "Review and confirm");
    typeIn(issue, /Your actor token/, TOKEN);
    press(issue, "Issue the permit");
    await within(issue).findByText(/What you read is out of date/);
    expect(issue.getAttribute("data-phase")).toBe("edit");
    expect(within(issue).getByRole("alert").textContent).toContain("review digest differs");
    expect(within(issue).queryByText("This packet can be approved.")).toBeNull(); // the stale packet is gone
    expect(within(issue).getByRole<HTMLButtonElement>("button", { name: "Review and confirm" }).disabled).toBe(true);
    const first = bodyOf(posts(calls)[1]);
    // read again, confirm again: the new review digest and a new request id are what is sent
    press(issue, "Read the review packet");
    await within(issue).findByText("This packet can be approved.");
    press(issue, "Review and confirm");
    typeIn(issue, /Your actor token/, TOKEN);
    press(issue, "Issue the permit");
    await within(issue).findByText("Done.");
    const second = bodyOf(posts(calls)[3]);
    expect(first.review).toBe(DIGEST_P);
    expect(second.review).toBe(reviews[1]);
    expect(second.request_id).not.toBe(first.request_id);
  });

  it("a transient failure keeps the packet and the request id (the retry is the same request)", async () => {
    let issues = 0;
    const { calls } = open({
      "POST /api/operations/permits/preview": () => json(200, packet()),
      "POST /api/operations/permits/issue": () => {
        issues += 1;
        return issues === 1
          ? json(503, { error: "permits_unavailable", reasons: ["the permit desk cannot be opened"] })
          : json(200, action({ operation: "permit_issue", outcome: "replayed", target: PERMIT, permit_id: PERMIT, permit_digest: DIGEST_P, candidate: DIGEST_C, evaluation_report: DIGEST_R }));
      },
    });
    const issue = await screen.findByRole("heading", { name: "Issue a permit" }).then((h) => h.closest("section") as HTMLElement);
    typeIn(issue, "Candidate digest", DIGEST_C);
    typeIn(issue, "Evaluation report digest", DIGEST_R);
    press(issue, "Read the review packet");
    await within(issue).findByText("This packet can be approved.");
    press(issue, "Review and confirm");
    typeIn(issue, /Your actor token/, TOKEN);
    press(issue, "Issue the permit");
    await within(issue).findByRole("alert");
    expect(issue.getAttribute("data-phase")).toBe("confirm");
    typeIn(issue, /Your actor token/, TOKEN);
    press(issue, "Issue the permit");
    await within(issue).findByText(/already carried out/);
    expect(bodyOf(posts(calls)[1]).request_id).toBe(bodyOf(posts(calls)[2]).request_id);
  });

  it("the token is not left in the mutation cache after a submit (what is and is not guaranteed is in the code)", async () => {
    const { queryClient } = open({
      "POST /api/operations/kill-switch/stop": () => json(200, action({ target: "kill-switch", result: "set" })),
    });
    const stop = await screen.findByRole("heading", { name: "Stop" }).then((h) => h.closest("section") as HTMLElement);
    typeIn(stop, "Reason", "maintenance window");
    press(stop, "Review and confirm");
    typeIn(stop, /Your actor token/, TOKEN);
    press(stop, "Stop everything");
    await within(stop).findByText("Done.");
    const cached = queryClient.getMutationCache().getAll();
    expect(cached.length).toBeGreaterThan(0);
    for (const mutation of cached) {
      expect(JSON.stringify(mutation.state.variables ?? null)).not.toContain(TOKEN);
      expect(JSON.stringify(mutation.state.data ?? null)).not.toContain(TOKEN);
    }
  });
});
