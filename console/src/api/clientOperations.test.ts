import { describe, expect, it } from "vitest";
import { createApiClient } from "./client";
import { translate } from "../i18n/translate";
import { ApiError } from "./errors";
import {
  OPERATION_NAMES,
  OPERATION_RESPONSE_FIELDS,
  PATTERNS,
  isActionResult,
  newRequestId,
  reasonProblem,
} from "./operations";
import { CSRF, json, scriptedFetch, type Handler } from "../testing";

const RID = "stop-0123456789abcdef";

const action = (over: Record<string, unknown> = {}) => ({
  operation: "stop",
  outcome: "done",
  at: "2026-11-21T09:00:00Z",
  target: "kill-switch",
  result: "set",
  jobs_handled: 0,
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
  it("posts JSON, same-origin, with the CSRF header, to the documented route, with no credential in the body", async () => {
    const { client, calls } = api(() => json(200, action()));
    const answer = await client.stopKillSwitch({ request_id: RID, reason: "maintenance window" });
    expect(answer.outcome).toBe("done");
    expect(calls.map((c) => `${c.method} ${c.url}`)).toEqual(["GET /api/csrf", "POST /api/operations/kill-switch/stop"]);
    const post = calls[1];
    expect(post?.headers["X-CSRF-Token"]).toBe(CSRF.csrf);
    expect(post?.headers["Content-Type"]).toBe("application/json");
    expect(post?.credentials).toBe("same-origin");
    expect(JSON.parse(post?.body ?? "{}")).toEqual({ request_id: RID, reason: "maintenance window" });
  });

  it("keeps nothing in the browser's storage", async () => {
    const { client } = api(() => json(200, action()));
    await client.stopKillSwitch({ request_id: RID, reason: "maintenance window" });
    expect(window.localStorage.length + window.sessionStorage.length).toBe(0);
    expect(document.cookie).toBe("");
  });

  it("sends each operation to its own route with exactly the fields it was given", async () => {
    const routes = {
      "POST /api/operations/kill-switch/resume": () => json(200, action({ operation: "resume", result: "clear" })),
      "POST /api/operations/jobs/cancel": () => json(200, action({ operation: "cancel_job", result: "cancelled", target: "job-0123456789abcdef", jobs_handled: null })),
      "POST /api/operations/workflows/cancel": () => json(200, action({ operation: "cancel_workflow", result: "cancel_requested", jobs_handled: null })),
      "POST /api/operations/review/decide": () => json(200, action({ operation: "review_decide", result: "held", target: `ri-${"0".repeat(24)}`, jobs_handled: null })),
    };
    const { fetch, calls } = scriptedFetch({ "GET /api/csrf": () => json(200, CSRF), ...routes });
    const c = createApiClient(fetch);
    const base = { request_id: RID };
    await c.resumeKillSwitch({ ...base, reason: "all clear now" });
    await c.cancelJob({ ...base, reason: "not needed", job_id: "job-0123456789abcdef" });
    await c.cancelWorkflow({ ...base, reason: "stuck stage", workflow_id: "pipeline-anomaly_demo-0123456789-0123456789-012345678" });
    await c.decideReview({ ...base, item_id: `ri-${"0".repeat(24)}`, expected_revision: 0, action: "hold", reason: "unsure" });
    const posts = calls.filter((x) => x.method === "POST");
    expect(posts.map((p) => p.url)).toEqual([
      "/api/operations/kill-switch/resume",
      "/api/operations/jobs/cancel",
      "/api/operations/workflows/cancel",
      "/api/operations/review/decide",
    ]);
    expect(posts.every((p) => p.headers["X-CSRF-Token"] === CSRF.csrf)).toBe(true);
    const parse = (text: string | null | undefined) => JSON.parse(text ?? "{}") as Record<string, unknown>;
    expect(Object.keys(parse(posts[3]?.body)).sort()).toEqual(["action", "expected_revision", "item_id", "reason", "request_id"]);
  });

  it("has no route for a permit: none of the operations goes to /api/operations/permits", async () => {
    const { fetch, calls } = scriptedFetch({
      "GET /api/csrf": () => json(200, CSRF),
      "POST /api/operations/kill-switch/stop": () => json(200, action()),
    });
    const client = createApiClient(fetch);
    await client.stopKillSwitch({ request_id: RID, reason: "maintenance window" });
    expect(calls.map((c) => c.url).join(" ")).not.toContain("permits");
  });
});

describe("operations: the answer", () => {
  it("refuses an answer that does not have the documented shape", async () => {
    for (const bad of [
      { status: "ok" },
      action({ outcome: "maybe" }),
      action({ extra: 1 }),
      { ...action(), at: undefined },
      action({ permit_id: null }), // a field of the removed permit operations
      action({ operation: "permit_issue" }),
      action({ result: "revoked" }),
      [],
    ]) {
      const { client } = api(() => json(200, bad));
      const error = await failure(client.stopKillSwitch({ request_id: RID, reason: "maintenance window" }));
      expect(error.kind).toBe("unexpected");
      expect(error.code).toBe("bad_response_shape");
    }
  });

  it("maps every refusal to an ApiError with the console's code and reasons (nothing else is retried)", async () => {
    const table: [number, string, string, string][] = [
      [403, "forbidden", "no_operating_subject", "the console resolved no operating actor"],
      [403, "forbidden", "subject_changed", "the registry changed since the console started"],
      [403, "forbidden", "policy_denied", "role business_owner may not stop"],
      [404, "not_found", "unknown_job", "no job has this id"],
      [409, "conflict", "idempotency_conflict", "this request id was used for a different request"],
      [422, "invalid", "invalid_request", "reason: missing"],
      [503, "unavailable", "audit_failed", "the operation was carried out, but the console's audit row could not be written"],
      [503, "unavailable", "temporal_unavailable", "the workflow could not be reached"],
    ];
    for (const [status, kind, code, reason] of table) {
      let calls = 0;
      const { client } = api(() => {
        calls += 1;
        return json(status, { error: code, reasons: [reason] });
      });
      const error = await failure(client.stopKillSwitch({ request_id: RID, reason: "maintenance window" }));
      expect([error.status, error.kind, error.code, error.reasons]).toEqual([status, kind, code, [reason]]);
      expect(calls).toBe(1);
    }
  });

  it("no answer at all is a network error that says so", async () => {
    const { fetch } = scriptedFetch({
      "GET /api/csrf": () => json(200, CSRF),
      "POST /api/operations/kill-switch/stop": () => {
        throw new TypeError("failed to fetch");
      },
    });
    const error = await failure(createApiClient(fetch).stopKillSwitch({ request_id: RID, reason: "maintenance window" }));
    expect([error.kind, error.status, error.code]).toEqual(["network", null, "network_error"]);
  });
});

describe("operations: the shapes", () => {
  it("names every operation of the backend (no permit operation) and the fields of the answer", () => {
    expect([...OPERATION_NAMES].sort()).toEqual(["cancel_job", "cancel_workflow", "resume", "review_decide", "stop"]);
    expect(Object.keys(action()).sort()).toEqual([...OPERATION_RESPONSE_FIELDS.ActionResponse].sort());
    expect(Object.keys(OPERATION_RESPONSE_FIELDS)).toEqual(["ActionResponse"]);
    expect(isActionResult(action())).toBe(true);
  });

  it("a request id is lowercase, matches the backend's pattern and is new every time", () => {
    const ids = new Set(Array.from({ length: 20 }, () => newRequestId("stop")));
    expect(ids.size).toBe(20);
    for (const id of ids) expect(PATTERNS.requestId.test(id)).toBe(true);
    expect(PATTERNS.requestId.test("short")).toBe(false);
  });

  it("a reason is one plain bounded line and never secret-shaped", () => {
    expect(reasonProblem("maintenance window")).toBeNull();
    // what is wrong is a catalog message: the English words are unchanged, and the Japanese ones say the same
    const say = (problem: ReturnType<typeof reasonProblem>, locale: "en" | "ja") =>
      problem === null ? null : translate(locale, problem.key, problem.params as Record<string, string | number> | undefined);
    expect(reasonProblem("ab")).toEqual({ key: "components.reason.problem_min", params: { min: "3" } });
    expect(say(reasonProblem("ab"), "en")).toBe("at least 3 characters");
    expect(say(reasonProblem("x".repeat(201)), "en")).toBe("at most 200 characters");
    expect(say(reasonProblem("two\nlines"), "en")).toBe("plain text on one line");
    expect(say(reasonProblem("my key fct_AbCdEfGhIjKlMnOpQrStUvWx is this"), "en")).toBe("looks like a secret: never type one here");
    expect(say(reasonProblem("ab"), "ja")).toBe("3文字以上で入力してください");
    expect(say(reasonProblem("x".repeat(201)), "ja")).toBe("200文字以内で入力してください");
    expect(say(reasonProblem("two\nlines"), "ja")).toMatch(/1行/);
    expect(say(reasonProblem("my key fct_AbCdEfGhIjKlMnOpQrStUvWx is this"), "ja")).toMatch(/秘密/);
  });

  it("the id patterns accept what the backend makes and refuse the rest", () => {
    expect(PATTERNS.jobId.test("job-0123456789abcdef")).toBe(true);
    expect(PATTERNS.jobId.test("job-0123456789ABCDEF")).toBe(false);
    expect(PATTERNS.workflowId.test("pipeline-anomaly_demo-0123456789-0123456789-012345678")).toBe(true);
    expect(PATTERNS.workflowId.test("../../x")).toBe(false);
    expect(PATTERNS.itemId.test(`ri-${"0".repeat(24)}`)).toBe(true);
    expect(Object.keys(PATTERNS).sort()).toEqual(["itemId", "jobId", "requestId", "workflowId"]);
  });
});
