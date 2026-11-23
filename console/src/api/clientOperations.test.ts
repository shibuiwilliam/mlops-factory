import { describe, expect, it } from "vitest";
import { createApiClient } from "./client";
import { ApiError } from "./errors";
import {
  OPERATION_NAMES,
  OPERATION_RESPONSE_FIELDS,
  PATTERNS,
  isActionResult,
  isPermitPreview,
  newRequestId,
  reasonProblem,
} from "./operations";
import { CSRF, json, scriptedFetch, type Handler } from "../testing";

const TOKEN = "fct_correct-horse-battery-staple-0123456789";
const RID = "stop-0123456789abcdef";
const DIGEST = `sha256:${"ab".repeat(32)}`;

const action = (over: Record<string, unknown> = {}) => ({
  operation: "stop",
  outcome: "done",
  at: "2026-11-21T09:00:00Z",
  target: "kill-switch",
  result: "set",
  permit_id: null,
  permit_digest: null,
  expires_at: null,
  candidate: null,
  evaluation_report: null,
  jobs_handled: 0,
  ...over,
});
const preview = (over: Record<string, unknown> = {}) => ({
  review: DIGEST,
  candidate: DIGEST,
  evaluation_report: DIGEST,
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

async function failure(promise: Promise<unknown>): Promise<ApiError> {
  try {
    await promise;
  } catch (error) {
    if (error instanceof ApiError) return error;
    throw error;
  }
  throw new Error("the call was expected to fail");
}

function api(post: Handler, extra: Record<string, Handler> = {}) {
  const { fetch, calls } = scriptedFetch({ "GET /api/csrf": () => json(200, CSRF), "POST /api/operations/kill-switch/stop": post, ...extra });
  return { client: createApiClient(fetch), calls };
}

describe("operations: the request", () => {
  it("posts JSON, same-origin, with the CSRF header, to the documented route", async () => {
    const { client, calls } = api(() => json(200, action()));
    const answer = await client.stopKillSwitch({ token: TOKEN, request_id: RID, reason: "maintenance window" });
    expect(answer.outcome).toBe("done");
    expect(calls.map((c) => `${c.method} ${c.url}`)).toEqual(["GET /api/csrf", "POST /api/operations/kill-switch/stop"]);
    const post = calls[1];
    expect(post?.headers["X-CSRF-Token"]).toBe(CSRF.csrf);
    expect(post?.headers["Content-Type"]).toBe("application/json");
    expect(post?.credentials).toBe("same-origin");
    expect(JSON.parse(post?.body ?? "{}")).toEqual({ token: TOKEN, request_id: RID, reason: "maintenance window" });
  });

  it("puts the token only in the body: never in the URL, a header or a later call", async () => {
    const { client, calls } = api(() => json(200, action()), { "GET /api/me": () => json(200, { actor_id: "a", role: "reviewer", read_only: false, expires_in_s: 1, authenticated: true }) });
    await client.stopKillSwitch({ token: TOKEN, request_id: RID, reason: "maintenance window" });
    await client.me();
    for (const call of calls) {
      expect(call.url).not.toContain(TOKEN);
      expect(JSON.stringify(call.headers)).not.toContain(TOKEN);
    }
    expect(calls[calls.length - 1]?.body).toBeNull();
    expect(window.localStorage.length + window.sessionStorage.length).toBe(0);
  });

  it("sends each operation to its own route with exactly the fields it was given", async () => {
    const routes = {
      "POST /api/operations/kill-switch/resume": () => json(200, action({ operation: "resume", result: "clear" })),
      "POST /api/operations/jobs/cancel": () => json(200, action({ operation: "cancel_job", result: "cancelled", target: "job-0123456789abcdef", jobs_handled: null })),
      "POST /api/operations/workflows/cancel": () => json(200, action({ operation: "cancel_workflow", result: "cancel_requested", jobs_handled: null })),
      "POST /api/operations/permits/preview": () => json(200, preview()),
      "POST /api/operations/permits/issue": () => json(200, action({ operation: "permit_issue", result: null, target: "permit-0123456789abcdef", permit_id: "permit-0123456789abcdef", permit_digest: DIGEST, candidate: DIGEST, evaluation_report: DIGEST, expires_at: "2026-11-22T09:00:00Z", jobs_handled: null })),
      "POST /api/operations/permits/revoke": () => json(200, action({ operation: "permit_revoke", result: "revoked", permit_id: "permit-0123456789abcdef", jobs_handled: null })),
      "POST /api/operations/review/decide": () => json(200, action({ operation: "review_decide", result: "held", target: `ri-${"0".repeat(24)}`, jobs_handled: null })),
    };
    const { fetch, calls } = scriptedFetch({ "GET /api/csrf": () => json(200, CSRF), ...routes });
    const c = createApiClient(fetch);
    const base = { token: TOKEN, request_id: RID };
    await c.resumeKillSwitch({ ...base, reason: "all clear now" });
    await c.cancelJob({ ...base, reason: "not needed", job_id: "job-0123456789abcdef" });
    await c.cancelWorkflow({ ...base, reason: "stuck stage", workflow_id: "pipeline-anomaly-0123456789-0123456789-012345678" });
    await c.previewPermit({ request_id: RID, candidate: DIGEST, evaluation_report: DIGEST });
    await c.issuePermit({ ...base, candidate: DIGEST, evaluation_report: DIGEST, case: "anomaly", review: DIGEST, expected_current_release: null, expiry_hours: 12 });
    await c.revokePermit({ ...base, reason: "withdrawn", permit_id: "permit-0123456789abcdef" });
    await c.decideReview({ ...base, item_id: `ri-${"0".repeat(24)}`, expected_revision: 0, action: "hold", reason: "unsure" });
    const posts = calls.filter((x) => x.method === "POST");
    expect(posts.map((p) => p.url)).toEqual([
      "/api/operations/kill-switch/resume",
      "/api/operations/jobs/cancel",
      "/api/operations/workflows/cancel",
      "/api/operations/permits/preview",
      "/api/operations/permits/issue",
      "/api/operations/permits/revoke",
      "/api/operations/review/decide",
    ]);
    expect(posts.every((p) => p.headers["X-CSRF-Token"] === CSRF.csrf)).toBe(true);
    // the preview decides nothing: it carries no token
    const parse = (text: string | null | undefined) => JSON.parse(text ?? "{}") as Record<string, unknown>;
    expect(parse(posts[3]?.body)).toEqual({ request_id: RID, candidate: DIGEST, evaluation_report: DIGEST });
    expect(Object.keys(parse(posts[4]?.body)).sort()).toEqual(
      ["candidate", "case", "evaluation_report", "expected_current_release", "expiry_hours", "request_id", "review", "token"],
    );
  });
});

describe("operations: the answer", () => {
  it("refuses an answer that does not have the documented shape", async () => {
    for (const bad of [{ status: "ok" }, action({ outcome: "maybe" }), action({ extra: 1 }), { ...action(), at: undefined }, action({ permit_id: "permit-1" }), []]) {
      const { client } = api(() => json(200, bad));
      const error = await failure(client.stopKillSwitch({ token: TOKEN, request_id: RID, reason: "maintenance window" }));
      expect(error.kind).toBe("unexpected");
      expect(error.code).toBe("bad_response_shape");
    }
  });

  it("checks the preview too (an unknown verdict or a missing field is refused)", async () => {
    const run = (body: unknown) => {
      const { fetch } = scriptedFetch({ "GET /api/csrf": () => json(200, CSRF), "POST /api/operations/permits/preview": () => json(200, body) });
      return createApiClient(fetch).previewPermit({ request_id: RID, candidate: DIGEST, evaluation_report: DIGEST });
    };
    expect((await run(preview())).issuable).toBe(true);
    expect((await failure(run(preview({ verdict: "approved" })))).code).toBe("bad_response_shape");
    expect((await failure(run({ ...preview(), review: undefined }))).code).toBe("bad_response_shape");
  });

  it("maps every refusal to an ApiError with the console's code and reasons (nothing is retried)", async () => {
    const table: [number, string, string, string][] = [
      [403, "forbidden", "reauthentication_failed", "the token is not the signed-in actor's registered token"],
      [403, "forbidden", "policy_denied", "role business_owner may not stop"],
      [403, "forbidden", "read_only_role", "the agent role is read-only in the console"],
      [404, "not_found", "unknown_job", "no job has this id"],
      [409, "conflict", "idempotency_conflict", "this request id was used for a different request"],
      [422, "invalid", "invalid_request", "token: missing"],
      [503, "unavailable", "audit_failed", "the operation was carried out, but the console's audit row could not be written"],
      [503, "unavailable", "temporal_unavailable", "the workflow could not be reached"],
    ];
    for (const [status, kind, code, reason] of table) {
      let calls = 0;
      const { client } = api(() => {
        calls += 1;
        return json(status, { error: code, reasons: [reason] });
      });
      const error = await failure(client.stopKillSwitch({ token: TOKEN, request_id: RID, reason: "maintenance window" }));
      expect([error.status, error.kind, error.code, error.reasons]).toEqual([status, kind, code, [reason]]);
      expect(calls).toBe(1);
    }
  });

  it("a 401 is an unauthenticated error and a wrong CSRF value is fetched again for the next call", async () => {
    let csrfCalls = 0;
    let answer = 403;
    const { fetch } = scriptedFetch({
      "GET /api/csrf": () => {
        csrfCalls += 1;
        return json(200, CSRF);
      },
      "POST /api/operations/kill-switch/stop": () =>
        answer === 403 ? json(403, { error: "csrf_invalid", reasons: ["a missing or wrong CSRF token"] }) : json(401, { error: "not_authenticated", reasons: [] }),
    });
    const client = createApiClient(fetch);
    const call = () => client.stopKillSwitch({ token: TOKEN, request_id: RID, reason: "maintenance window" });
    expect((await failure(call())).code).toBe("csrf_invalid");
    answer = 401;
    expect((await failure(call())).kind).toBe("unauthenticated");
    expect(csrfCalls).toBe(2); // the wrong value was forgotten; the 401 forgot it as well
  });

  it("no answer at all is a network error that says so", async () => {
    const { fetch } = scriptedFetch({
      "GET /api/csrf": () => json(200, CSRF),
      "POST /api/operations/kill-switch/stop": () => {
        throw new TypeError("failed to fetch");
      },
    });
    const error = await failure(createApiClient(fetch).stopKillSwitch({ token: TOKEN, request_id: RID, reason: "maintenance window" }));
    expect([error.kind, error.status, error.code]).toEqual(["network", null, "network_error"]);
  });
});

describe("operations: the shapes", () => {
  it("names every operation of the backend and the fields of both answers", () => {
    expect([...OPERATION_NAMES].sort()).toEqual(
      ["cancel_job", "cancel_workflow", "permit_issue", "permit_preview", "permit_revoke", "resume", "review_decide", "stop"],
    );
    expect(Object.keys(action()).sort()).toEqual([...OPERATION_RESPONSE_FIELDS.ActionResponse].sort());
    expect(Object.keys(preview()).sort()).toEqual([...OPERATION_RESPONSE_FIELDS.PermitPreviewResponse].sort());
    expect(isActionResult(action())).toBe(true);
    expect(isPermitPreview(preview())).toBe(true);
  });

  it("a request id is lowercase, matches the backend's pattern and is new every time", () => {
    const ids = new Set(Array.from({ length: 20 }, () => newRequestId("permit")));
    expect(ids.size).toBe(20);
    for (const id of ids) expect(PATTERNS.requestId.test(id)).toBe(true);
    expect(PATTERNS.requestId.test("short")).toBe(false);
  });

  it("a reason is one plain bounded line and never token-shaped", () => {
    expect(reasonProblem("maintenance window")).toBeNull();
    expect(reasonProblem("ab")).toContain("at least");
    expect(reasonProblem("x".repeat(201))).toContain("at most");
    expect(reasonProblem("two\nlines")).toContain("one line");
    expect(reasonProblem("my token fct_AbCdEfGhIjKlMnOpQrStUvWx is this")).toContain("token");
  });

  it("the id patterns accept what the backend makes and refuse the rest", () => {
    expect(PATTERNS.jobId.test("job-0123456789abcdef")).toBe(true);
    expect(PATTERNS.jobId.test("job-0123456789ABCDEF")).toBe(false);
    expect(PATTERNS.workflowId.test("pipeline-anomaly-0123456789-0123456789-012345678")).toBe(true);
    expect(PATTERNS.workflowId.test("../../x")).toBe(false);
    expect(PATTERNS.digest.test(DIGEST)).toBe(true);
    expect(PATTERNS.itemId.test(`ri-${"0".repeat(24)}`)).toBe(true);
    expect(PATTERNS.releaseId.test(`rel-${"1".repeat(64)}`)).toBe(true);
  });
});
