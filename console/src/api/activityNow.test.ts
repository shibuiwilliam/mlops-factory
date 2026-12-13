import { describe, expect, it } from "vitest";
import type { ActivityNow } from "./client";
import { createApiClient } from "./client";
import { json, scriptedFetch } from "../testing";
import { activityRecent, measured, notMeasured } from "../testFixtures";

const { schema_version, generated_at, sources, scope } = activityRecent();
const RELEASE = `rel-${"7".repeat(64)}`;

function answer(over: Partial<ActivityNow> = {}): ActivityNow {
  return {
    schema_version,
    generated_at,
    sources,
    scope,
    activity: "running",
    running: [
      {
        kind: "release_operation",
        phase: "running",
        run_state: "switching",
        started_at: "2027-01-01T01:00:00Z",
        ended_at: null,
        case: "fraud_demo",
        resource_kind: "release",
        resource_id: RELEASE,
        source_ids: ["src-000000000001"],
      },
    ],
    running_count: measured("running_count", 1),
    stale: [],
    latest_failure: null,
    latest_completion: null,
    results_complete: true,
    stores: [
      { origin: "release_operation", store: "present", problem: null, read_bound: 20, cut: false, final_cut: false, unreadable_count: 0 },
    ],
    ...over,
  };
}

describe("the light read of what is running (Y39)", () => {
  it("is one GET of /api/activity/now with no Project, Model or CSRF header, and the answer is checked", async () => {
    const { fetch, calls } = scriptedFetch({ "GET /api/activity/now": () => json(200, answer()) });
    const got = await createApiClient(fetch).activityNow();
    expect(calls.map((c) => `${c.method} ${c.url}`)).toEqual(["GET /api/activity/now"]);
    expect(Object.keys(calls[0]?.headers ?? {}).map((h) => h.toLowerCase())).not.toContain("x-csrf-token");
    expect(got.running[0]?.resource_id).toBe(RELEASE);
  });

  it("accepts an unread source and a count that is not measured, and refuses an item whose phase is outside the vocabulary", async () => {
    const unread = answer({
      activity: "unknown",
      running: [],
      running_count: notMeasured("running_count", "unavailable"),
      stores: [{ origin: "async_job", store: "unreadable", problem: "not_a_database", read_bound: 20, cut: null, final_cut: null, unreadable_count: null }],
    });
    const ok = scriptedFetch({ "GET /api/activity/now": () => json(200, unread) });
    expect((await createApiClient(ok.fetch).activityNow()).activity).toBe("unknown");
    const odd = { ...answer(), running: [{ ...answer().running[0], phase: "paused" }] };
    const bad = scriptedFetch({ "GET /api/activity/now": () => json(200, odd) });
    await expect(createApiClient(bad.fetch).activityNow()).rejects.toMatchObject({ code: "bad_response_shape" });
  });
});
