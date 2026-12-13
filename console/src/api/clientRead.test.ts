import { describe, expect, it } from "vitest";
import { createApiClient } from "./client";
import { ApiError } from "./errors";
import { json, scriptedFetch } from "../testing";
import { DIGEST_A, candidate, candidates, jobs, killSwitch, overview, readRoutes, rowsPage } from "../testFixtures";

async function failure(promise: Promise<unknown>): Promise<ApiError> {
  try {
    await promise;
  } catch (error) {
    if (error instanceof ApiError) return error;
    throw error;
  }
  throw new Error("the call was expected to fail");
}

describe("read calls", () => {
  it("are GETs of the documented paths, same-origin, with no CSRF header and no conditional header", async () => {
    const { fetch, calls } = scriptedFetch(readRoutes());
    const api = createApiClient(fetch);
    await api.overview();
    await api.cases();
    await api.killSwitch();
    await api.ledgerBudget();
    expect(calls.map((c) => `${c.method} ${c.url}`)).toEqual([
      "GET /api/overview",
      "GET /api/cases",
      "GET /api/kill-switch",
      "GET /api/ledger/budget",
    ]);
    for (const call of calls) {
      expect(call.credentials).toBe("same-origin");
      const names = Object.keys(call.headers).map((h) => h.toLowerCase());
      expect(names).not.toContain("x-csrf-token");
      // the console sends no ETag, so no If-None-Match is invented
      expect(names).not.toContain("if-none-match");
    }
  });

  it("build the query string from limit, offset and the filters only", async () => {
    const { fetch, calls } = scriptedFetch(readRoutes());
    const api = createApiClient(fetch);
    await api.candidates({ limit: 25, offset: 50, case: "fraud_demo" });
    await api.candidates({ limit: 100, offset: 0 });
    await api.ledgerJobs({ limit: 10, offset: 0, state: "failed", case: "nlp_demo" });
    await api.permits({ limit: 50, offset: 100 });
    expect(calls.map((c) => c.url)).toEqual([
      "/api/candidates?limit=25&offset=50&case=fraud_demo",
      "/api/candidates?limit=100&offset=0",
      "/api/ledger/jobs?limit=10&offset=0&case=nlp_demo&state=failed",
      "/api/releases/permits?limit=50&offset=100",
    ]);
  });

  it.each([0, 101, 500, -1, 1.5, Number.NaN])("refuse limit %s before any request (422)", async (limit) => {
    const { fetch, calls } = scriptedFetch(readRoutes());
    const error = await failure(createApiClient(fetch).drift({ limit, offset: 0 }));
    expect(error.kind).toBe("invalid");
    expect(error.status).toBe(422);
    expect(calls).toHaveLength(0);
  });

  it.each([-1, 1.5])("refuse offset %s before any request", async (offset) => {
    const { fetch, calls } = scriptedFetch(readRoutes());
    expect((await failure(createApiClient(fetch).feedback({ limit: 10, offset }))).kind).toBe("invalid");
    expect(calls).toHaveLength(0);
  });

  it("look up a candidate only by a sha256 digest", async () => {
    const { fetch, calls } = scriptedFetch(readRoutes());
    const api = createApiClient(fetch);
    expect((await api.candidate(DIGEST_A)).item.candidate).toBe(DIGEST_A);
    for (const bad of ["x", "sha256:abc", `${DIGEST_A}/../x`, `${DIGEST_A}?a=1`, DIGEST_A.toUpperCase()]) {
      expect((await failure(api.candidate(bad))).code).toBe("invalid_digest");
    }
    expect(calls).toHaveLength(1);
  });

  it("map the console's refusals to named kinds", async () => {
    for (const [status, kind] of [
      [401, "unexpected"], // there is no login: a 401 is not an answer this client knows
      [403, "forbidden"],
      [404, "not_found"],
      [408, "timeout"],
      [422, "invalid"],
      [503, "unavailable"],
      [500, "server"],
    ] as const) {
      const { fetch } = scriptedFetch({ "GET /api/overview": () => json(status, { error: "some_code", reasons: ["r"] }) });
      const error = await failure(createApiClient(fetch).overview());
      expect(error.kind).toBe(kind);
      expect(error.status).toBe(status);
      expect(error.code).toBe("some_code");
    }
  });

  it("no answer is a network error", async () => {
    const { fetch } = scriptedFetch({
      "GET /api/overview": () => {
        throw new TypeError("Failed to fetch");
      },
    });
    const error = await failure(createApiClient(fetch).overview());
    expect(error.kind).toBe("network");
    expect(error.status).toBeNull();
  });

  it("an answer that does not match the schema is 'unexpected', never passed on", async () => {
    const { fetch } = scriptedFetch({
      "GET /api/overview": () => json(200, { ...overview(), running_total: { metric: "x" } }),
      "GET /api/ledger/jobs": () => json(200, { ...jobs([]), items: undefined }),
      "GET /api/kill-switch": () => json(200, "ok"),
    });
    const api = createApiClient(fetch);
    for (const call of [() => api.overview(), () => api.ledgerJobs({ limit: 1, offset: 0 }), () => api.killSwitch()]) {
      const error = await failure(call());
      expect(error.kind).toBe("unexpected");
      expect(error.code).toBe("bad_response_shape");
    }
  });

  it("accept the real shapes, including null items", async () => {
    const { fetch } = scriptedFetch({
      "GET /api/releases/operations": () => json(200, rowsPage(null)),
      "GET /api/candidates": () => json(200, candidates()),
      [`GET /api/candidates/${DIGEST_A}`]: () => json(200, candidate()),
      "GET /api/kill-switch": () => json(200, killSwitch("unmeasured")),
    });
    const api = createApiClient(fetch);
    expect((await api.operations({ limit: 50, offset: 0 })).items).toBeNull();
    expect((await api.candidates({ limit: 50, offset: 0 })).items).toHaveLength(1);
    expect((await api.killSwitch()).kill_switch.state).toBe("not_measured");
  });
});
