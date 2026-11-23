import { describe, expect, it } from "vitest";
import { createApiClient } from "./client";
import { ApiError } from "./errors";
import { ANONYMOUS, CSRF, HEALTH, ME, json, scriptedFetch } from "../testing";

async function failure(promise: Promise<unknown>): Promise<ApiError> {
  try {
    await promise;
  } catch (error) {
    if (error instanceof ApiError) return error;
    throw error;
  }
  throw new Error("the call was expected to fail");
}

describe("login", () => {
  it("posts the token once as JSON, same-origin, without a CSRF header", async () => {
    const { fetch, calls } = scriptedFetch({ "POST /api/session": () => json(200, ME) });
    const me = await createApiClient(fetch).login("tok-123");
    expect(me.actor_id).toBe("alice");
    expect(calls).toHaveLength(1);
    expect(calls[0]?.body).toBe(JSON.stringify({ token: "tok-123" }));
    expect(calls[0]?.credentials).toBe("same-origin");
    expect(calls[0]?.headers["Content-Type"]).toBe("application/json");
    expect(Object.keys(calls[0]?.headers ?? {}).map((k) => k.toLowerCase())).not.toContain("x-csrf-token");
  });

  it("never puts the token in the URL or in a later call", async () => {
    const { fetch, calls } = scriptedFetch({
      "POST /api/session": () => json(200, ME),
      "GET /api/me": () => json(200, ME),
    });
    const api = createApiClient(fetch);
    await api.login("tok-secret");
    await api.me();
    expect(calls.map((c) => c.url).join(" ")).not.toContain("tok-secret");
    expect(JSON.stringify(calls[1])).not.toContain("tok-secret");
  });

  it("maps a refused token to an unauthenticated error with the console's code", async () => {
    const { fetch } = scriptedFetch({
      "POST /api/session": () =>
        json(401, { error: "invalid_credentials", reasons: ["the token is not a registered actor's"] }),
    });
    const error = await failure(createApiClient(fetch).login("bad"));
    expect(error.kind).toBe("unauthenticated");
    expect(error.status).toBe(401);
    expect(error.code).toBe("invalid_credentials");
  });
});

describe("CSRF", () => {
  it("fetches the CSRF value once and sends it on an unsafe call", async () => {
    const { fetch, calls } = scriptedFetch({
      "GET /api/csrf": () => json(200, CSRF),
      "DELETE /api/session": () => json(200, { status: "ok" }),
    });
    await createApiClient(fetch).logout();
    expect(calls.map((c) => `${c.method} ${c.url}`)).toEqual(["GET /api/csrf", "DELETE /api/session"]);
    expect(calls[1]?.headers["X-CSRF-Token"]).toBe(CSRF.csrf);
    expect(calls[1]?.credentials).toBe("same-origin");
  });

  it("sends no CSRF header on a safe call", async () => {
    const { fetch, calls } = scriptedFetch({ "GET /api/me": () => json(200, ME) });
    await createApiClient(fetch).me();
    expect(calls).toHaveLength(1);
    expect(calls[0]?.headers["X-CSRF-Token"]).toBeUndefined();
  });

  it("forgets the CSRF value after a refusal, so the next call asks again", async () => {
    let csrfCalls = 0;
    const { fetch } = scriptedFetch({
      "GET /api/csrf": () => {
        csrfCalls += 1;
        return json(200, CSRF);
      },
      "DELETE /api/session": () => json(403, { error: "csrf_invalid", reasons: ["wrong CSRF token"] }),
    });
    const api = createApiClient(fetch);
    const error = await failure(api.logout());
    expect(error.kind).toBe("forbidden");
    expect(error.code).toBe("csrf_invalid");
    await failure(api.logout());
    expect(csrfCalls).toBe(2);
  });
});

describe("an answer of login that is not a sign-in", () => {
  it("is refused when the console answers with the anonymous viewer", async () => {
    const { fetch } = scriptedFetch({ "POST /api/session": () => json(200, ANONYMOUS) });
    const error = await failure(createApiClient(fetch).login("tok"));
    expect(error.kind).toBe("unexpected");
    expect(error.code).toBe("bad_response_shape");
  });
});

describe("the CSRF value belongs to one session", () => {
  const JOB = { token: "tok", request_id: "job-0123456789abcdef", reason: "maintenance window", job_id: "job-0123456789abcdef" };
  const done = () =>
    json(200, {
      operation: "cancel_job", outcome: "done", at: "2026-11-23T09:00:00Z", target: null, result: null, permit_id: null,
      permit_digest: null, expires_at: null, candidate: null, evaluation_report: null, jobs_handled: null,
    });
  function scripted() {
    let csrfCalls = 0;
    const script = scriptedFetch({
      "GET /api/csrf": () => {
        csrfCalls += 1;
        return json(200, { csrf: String(csrfCalls).repeat(43), header: "X-CSRF-Token" });
      },
      "POST /api/operations/jobs/cancel": done,
      "POST /api/session": () => json(200, ME),
      "DELETE /api/session": () => json(200, { status: "ok" }),
    });
    return { ...script, csrfCalls: () => csrfCalls };
  }

  it("is not reused after sign out: the next write asks for a new one", async () => {
    const { fetch, calls, csrfCalls } = scripted();
    const api = createApiClient(fetch);
    await api.cancelJob(JOB);
    expect(csrfCalls()).toBe(1);
    await api.logout();
    expect(csrfCalls()).toBe(1); // sign out used the held value
    await api.cancelJob(JOB);
    expect(csrfCalls()).toBe(2);
    const writes = calls.filter((c) => c.url === "/api/operations/jobs/cancel");
    expect(writes[0]?.headers["X-CSRF-Token"]).toBe("1".repeat(43));
    expect(writes[1]?.headers["X-CSRF-Token"]).toBe("2".repeat(43));
  });

  it("is not reused after a sign-in as another session: the first write asks for a new one", async () => {
    const { fetch, calls, csrfCalls } = scripted();
    const api = createApiClient(fetch);
    await api.cancelJob(JOB);
    await api.login("another-token");
    await api.cancelJob(JOB);
    expect(csrfCalls()).toBe(2);
    const writes = calls.filter((c) => c.url === "/api/operations/jobs/cancel");
    expect(writes[1]?.headers["X-CSRF-Token"]).toBe("2".repeat(43));
  });
});

describe("error states are explicit", () => {
  const cases: [number, string][] = [
    [401, "unauthenticated"],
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
