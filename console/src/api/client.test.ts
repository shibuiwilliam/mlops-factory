import { describe, expect, it } from "vitest";
import { createApiClient } from "./client";
import { ApiError } from "./errors";
import { CSRF, HEALTH, ME, ME_AUTO, NO_ACTOR, json, scriptedFetch } from "../testing";

async function failure(promise: Promise<unknown>): Promise<ApiError> {
  try {
    await promise;
  } catch (error) {
    if (error instanceof ApiError) return error;
    throw error;
  }
  throw new Error("the call was expected to fail");
}

describe("the client has no login", () => {
  it("offers no sign-in, no sign-out and no permit operation", () => {
    const api = createApiClient(scriptedFetch({}).fetch) as unknown as Record<string, unknown>;
    for (const name of ["login", "logout", "previewPermit", "issuePermit", "revokePermit"]) {
      expect(api[name], name).toBeUndefined();
    }
  });

  it("sends nothing to a session route, ever", async () => {
    const { fetch, calls } = scriptedFetch({ "GET /api/me": () => json(200, ME) });
    await createApiClient(fetch).me();
    expect(calls.map((c) => c.url).join(" ")).not.toContain("/api/session");
  });
});

describe("who the operations run as (GET /api/me)", () => {
  it("reads an operating actor", async () => {
    const { fetch, calls } = scriptedFetch({ "GET /api/me": () => json(200, ME) });
    const me = await createApiClient(fetch).me();
    expect(me).toMatchObject({ can_operate: true, actor_id: "alice", role: "reviewer", reason: null, remedies: [] });
    expect(calls[0]?.credentials).toBe("same-origin");
    expect(calls[0]?.headers["X-CSRF-Token"]).toBeUndefined();
  });

  it("reads an actor the console chose itself", async () => {
    const { fetch } = scriptedFetch({ "GET /api/me": () => json(200, ME_AUTO) });
    expect((await createApiClient(fetch).me()).auto_selected).toBe(true);
  });

  it("reads a console that resolved nobody: the reason and the commands that fix it", async () => {
    const { fetch } = scriptedFetch({ "GET /api/me": () => json(200, NO_ACTOR) });
    const me = await createApiClient(fetch).me();
    expect(me).toMatchObject({ can_operate: false, read_only: true, actor_id: null, role: null, reason: "no_actor_registered" });
    expect(me.remedies).toContain("factory permit actor-add");
  });

  const contradictory: [string, object][] = [
    ["can operate without a role", { ...ME, role: null }],
    ["can operate and is read-only", { ...ME, read_only: true }],
    ["can operate and gives a reason", { ...ME, reason: "no_human_actor" }],
    ["cannot operate and names an actor", { ...NO_ACTOR, actor_id: "alice" }],
    ["cannot operate and is not read-only", { ...NO_ACTOR, read_only: false }],
    ["cannot operate and gives no reason", { ...NO_ACTOR, reason: null }],
    ["gives a reason this client does not know", { ...NO_ACTOR, reason: "because" }],
    ["still has the pre-M9 fields only", { actor_id: "alice", role: "reviewer", read_only: false, expires_in_s: 900, authenticated: true }],
  ];
  it.each(contradictory)("refuses an answer that %s (it would show controls the console refuses)", async (_name, body) => {
    const { fetch } = scriptedFetch({ "GET /api/me": () => json(200, body) });
    const error = await failure(createApiClient(fetch).me());
    expect(error.kind).toBe("unexpected");
    expect(error.code).toBe("bad_response_shape");
  });
});

describe("CSRF", () => {
  const JOB = { request_id: "job-0123456789abcdef", reason: "maintenance window", job_id: "job-0123456789abcdef" };
  const done = () =>
    json(200, { operation: "cancel_job", outcome: "done", at: "2026-11-23T09:00:00Z", target: null, result: null, jobs_handled: null });

  it("fetches the CSRF value once and sends it, with the cookie, on a write", async () => {
    const { fetch, calls } = scriptedFetch({
      "GET /api/csrf": () => json(200, CSRF),
      "POST /api/operations/jobs/cancel": done,
    });
    const api = createApiClient(fetch);
    await api.cancelJob(JOB);
    await api.cancelJob(JOB);
    expect(calls.map((c) => `${c.method} ${c.url}`)).toEqual([
      "GET /api/csrf",
      "POST /api/operations/jobs/cancel",
      "POST /api/operations/jobs/cancel",
    ]);
    expect(calls[1]?.headers["X-CSRF-Token"]).toBe(CSRF.csrf);
    expect(calls[1]?.credentials).toBe("same-origin");
  });

  it("sends nothing but the documented fields in a write body: no credential", async () => {
    const { fetch, calls } = scriptedFetch({
      "GET /api/csrf": () => json(200, CSRF),
      "POST /api/operations/jobs/cancel": done,
    });
    await createApiClient(fetch).cancelJob(JOB);
    expect(JSON.parse(calls[1]?.body ?? "{}")).toEqual(JOB);
  });

  it("sends no CSRF header on a safe call", async () => {
    const { fetch, calls } = scriptedFetch({ "GET /api/me": () => json(200, ME) });
    await createApiClient(fetch).me();
    expect(calls).toHaveLength(1);
    expect(calls[0]?.headers["X-CSRF-Token"]).toBeUndefined();
  });

  it("fetches the value again after csrf_invalid and sends the write once more with the same request id", async () => {
    let csrfCalls = 0;
    let writes = 0;
    const { fetch, calls } = scriptedFetch({
      "GET /api/csrf": () => {
        csrfCalls += 1;
        return json(200, { csrf: String(csrfCalls).repeat(43), header: "X-CSRF-Token" });
      },
      "POST /api/operations/jobs/cancel": (call) => {
        writes += 1;
        return call.headers["X-CSRF-Token"] === "2".repeat(43)
          ? done()
          : json(403, { error: "csrf_invalid", reasons: ["a missing or wrong CSRF value"] });
      },
    });
    const result = await createApiClient(fetch).cancelJob(JOB);
    expect(result.outcome).toBe("done");
    expect(csrfCalls).toBe(2);
    expect(writes).toBe(2);
    const bodies = calls.filter((c) => c.method === "POST").map((c) => c.body);
    expect(bodies[0]).toBe(bodies[1]); // the same request id and content: a replay can never act twice
  });

  it("retries a csrf_invalid once, not forever: the second refusal is shown", async () => {
    let writes = 0;
    const { fetch } = scriptedFetch({
      "GET /api/csrf": () => json(200, CSRF),
      "POST /api/operations/jobs/cancel": () => {
        writes += 1;
        return json(403, { error: "csrf_invalid", reasons: ["a missing or wrong CSRF value"] });
      },
    });
    const error = await failure(createApiClient(fetch).cancelJob(JOB));
    expect(error.kind).toBe("forbidden");
    expect(error.code).toBe("csrf_invalid");
    expect(writes).toBe(2);
  });

  it("does not retry any other refusal (a 403 of the policy, a 409, a 503)", async () => {
    for (const [status, code] of [
      [403, "policy_denied"],
      [403, "no_operating_subject"],
      [409, "idempotency_conflict"],
      [503, "audit_unavailable"],
    ] as const) {
      let writes = 0;
      const { fetch } = scriptedFetch({
        "GET /api/csrf": () => json(200, CSRF),
        "POST /api/operations/jobs/cancel": () => {
          writes += 1;
          return json(status, { error: code, reasons: ["why"] });
        },
      });
      const error = await failure(createApiClient(fetch).cancelJob(JOB));
      expect(error.status).toBe(status);
      expect(error.code).toBe(code);
      expect(writes, code).toBe(1);
    }
  });
});

describe("error states are explicit", () => {
  const cases: [number, string][] = [
    [403, "forbidden"],
    [408, "timeout"],
    [429, "rate_limited"],
    [503, "unavailable"],
    [500, "server"],
  ];
  it.each(cases)("HTTP %i is the kind %s", async (status, kind) => {
    const { fetch } = scriptedFetch({ "GET /api/me": () => json(status, { error: "x_y", reasons: ["why"] }) });
    const error = await failure(createApiClient(fetch).me());
    expect(error.kind).toBe(kind);
    expect(error.status).toBe(status);
    expect(error.reasons).toEqual(["why"]);
  });

  it("has no kind for a missing login: a 401 is an answer this client does not understand", async () => {
    const { fetch } = scriptedFetch({ "GET /api/me": () => json(401, { error: "unauthenticated", reasons: [] }) });
    const error = await failure(createApiClient(fetch).me());
    expect(error.kind).toBe("unexpected");
    expect(error.status).toBe(401);
  });

  it("a connection failure is a network error, not a success", async () => {
    const { fetch } = scriptedFetch({
      "GET /api/me": () => {
        throw new TypeError("Failed to fetch");
      },
    });
    const error = await failure(createApiClient(fetch).me());
    expect(error.kind).toBe("network");
    expect(error.status).toBeNull();
  });

  it("an answer that does not match the schema is refused", async () => {
    const { fetch } = scriptedFetch({ "GET /api/me": () => json(200, { actor_id: 7 }) });
    const error = await failure(createApiClient(fetch).me());
    expect(error.kind).toBe("unexpected");
    expect(error.code).toBe("bad_response_shape");
  });

  it("a non-JSON error body gives a generic code and no reasons", async () => {
    const { fetch } = scriptedFetch({
      "GET /api/health": () => new Response("<html>boom</html>", { status: 502 }),
    });
    const error = await failure(createApiClient(fetch).health());
    expect(error.kind).toBe("server");
    expect(error.code).toBe("http_error");
    expect(error.reasons).toEqual([]);
  });

  it("reads the health answer", async () => {
    const { fetch } = scriptedFetch({ "GET /api/health": () => json(200, HEALTH) });
    expect((await createApiClient(fetch).health()).status).toBe("ok");
  });
});
