import { describe, expect, it } from "vitest";
import { createApiClient } from "./client";
import { ApiError } from "./errors";
import { json, scriptedFetch } from "../testing";
import { ASYNC_JOB_A, DIGEST_A, JOB_A, PERMIT_A, REL_A, REQUEST_A, WORKFLOW_ID, linkWorld } from "../testFixtures";

describe("the reads by id (Y18)", () => {
  it("send nothing but the path: no project, no model, no case, no page, whatever was selected", async () => {
    const { fetch, calls } = scriptedFetch(linkWorld());
    const api = createApiClient(fetch);
    await api.candidate(DIGEST_A);
    await api.caseDetail("anomaly");
    await api.releaseDetail(REL_A);
    await api.permitDetail(PERMIT_A);
    await api.workflowDetail(WORKFLOW_ID);
    await api.experimentDetail(REQUEST_A);
    await api.jobDetail(JOB_A);
    await api.jobDetail(ASYNC_JOB_A);
    expect(calls).toHaveLength(8);
    for (const call of calls) {
      expect(call.method).toBe("GET");
      expect(call.url, call.url).not.toContain("?");
    }
  });

  it("refuse an id of the wrong shape without a request", async () => {
    const { fetch, calls } = scriptedFetch(linkWorld());
    const api = createApiClient(fetch);
    for (const call of [() => api.releaseDetail("rel-1"), () => api.jobDetail("x"), () => api.caseDetail("nowhere"), () => api.permitDetail("../x")]) {
      await expect(call()).rejects.toBeInstanceOf(ApiError);
    }
    expect(calls).toHaveLength(0);
  });

  it("show a console that answers 422 to a stray parameter as an invalid request", async () => {
    const { fetch } = scriptedFetch({ [`GET /api/cases/anomaly`]: () => json(422, { error: "invalid_request", reasons: ["query.project: not accepted"] }) });
    await expect(createApiClient(fetch).caseDetail("anomaly")).rejects.toMatchObject({ kind: "invalid", status: 422 });
  });
});
