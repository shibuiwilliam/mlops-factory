import { describe, expect, it } from "vitest";
import { createApiClient } from "./client";
import { ApiError } from "./errors";
import { json, scriptedFetch } from "../testing";
import { ASYNC_JOB_A, DIGEST_A, JOB_A, PERMIT_A, QUICK_RUN_A, REL_A, REQUEST_A, TRACKING_RUN_A, WORKFLOW_ID, linkWorld } from "../testFixtures";

describe("the reads by id (Y18)", () => {
  it("send nothing but the path: no project, no model, no case, no page, whatever was selected", async () => {
    const { fetch, calls } = scriptedFetch(linkWorld());
    const api = createApiClient(fetch);
    await api.candidate(DIGEST_A);
    await api.caseDetail("anomaly_demo");
    await api.releaseDetail(REL_A);
    await api.permitDetail(PERMIT_A);
    await api.workflowDetail(WORKFLOW_ID);
    await api.experimentDetail(REQUEST_A);
    await api.jobDetail(JOB_A);
    await api.jobDetail(ASYNC_JOB_A);
    await api.quickDetail(QUICK_RUN_A);
    await api.trackingExperimentDetail("1");
    await api.trackingRunDetail(TRACKING_RUN_A);
    expect(calls).toHaveLength(11);
    for (const call of calls) {
      expect(call.method).toBe("GET");
      expect(call.url, call.url).not.toContain("?");
    }
  });

  it("refuse an id of the wrong shape without a request", async () => {
    const { fetch, calls } = scriptedFetch(linkWorld());
    const api = createApiClient(fetch);
    for (const call of [() => api.releaseDetail("rel-1"), () => api.jobDetail("x"), () => api.caseDetail("nowhere"), () => api.permitDetail("../x"), () => api.quickDetail("20261120-xyz"), () => api.trackingExperimentDetail("x"), () => api.trackingRunDetail("abc"), () => api.trackingRuns({ limit: 10, offset: 0, experiment: "1 or 2" })]) {
      await expect(call()).rejects.toBeInstanceOf(ApiError);
    }
    expect(calls).toHaveLength(0);
  });

  it("show a console that answers 422 to a stray parameter as an invalid request", async () => {
    const { fetch } = scriptedFetch({ [`GET /api/cases/anomaly_demo`]: () => json(422, { error: "invalid_request", reasons: ["query.project: not accepted"] }) });
    await expect(createApiClient(fetch).caseDetail("anomaly_demo")).rejects.toMatchObject({ kind: "invalid", status: 422 });
  });
});
