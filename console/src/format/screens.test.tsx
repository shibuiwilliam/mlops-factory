import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createApiClient, json, renderApp, scriptedFetch, type Handler } from "../testing";
import {
  DIGEST_A,
  TIME_DIMENSION_VALUES,
  asyncJob,
  asyncJobs,
  batchJob,
  batchJobs,
  candidateItem,
  candidates,
  killSwitch,
  loopItem,
  loops,
  measured,
  readRoutes,
  search,
  searches,
  workflow,
  pipelines,
  stage,
  type Routes,
} from "../testFixtures";
import { NAV } from "../nav";

/**
 * Y12-S3: no screen prints a raw long decimal or a raw ISO time. Every screen of the console is rendered with
 * fixtures whose numbers have many fraction digits and whose times are ISO texts (with microseconds and an
 * offset), and the text of the whole page is scanned.
 */

/** What the scan refuses to find in a page: four or more fraction digits, an ISO `T` time, an epoch of ten digits. */
export const RAW_LONG_DECIMAL = /\d\.\d{4,}(?![\de])/; // (an exact scientific form such as 1.2345e-4 is not a raw decimal)
export const RAW_ISO_TIME = /\d{4}-\d{2}-\d{2}T\d{2}:\d{2}/;
export const RAW_PROBLEMS = [RAW_LONG_DECIMAL, RAW_ISO_TIME];

function rawProblems(text: string): string[] {
  return RAW_PROBLEMS.flatMap((pattern) => {
    const found = pattern.exec(text);
    return found === null ? [] : [`${pattern.source}: ...${text.slice(Math.max(0, found.index - 30), found.index + 40)}...`];
  });
}

function isRow(record: Record<string, unknown>): record is Record<string, unknown> & { dimensions: Record<string, unknown> } {
  const dimensions = record["dimensions"];
  return Array.isArray(record["values"]) && typeof dimensions === "object" && dimensions !== null && !Array.isArray(dimensions);
}

/** Every measured number gets a long fraction; every ISO time gets microseconds and an offset. */
function stretch(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(stretch);
  if (typeof value === "string") {
    return /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$/.test(value) ? `${value.slice(0, 19)}.123456+00:00` : value;
  }
  if (value !== null && typeof value === "object") {
    const record = value as Record<string, unknown>;
    const out: Record<string, unknown> = {};
    for (const [key, inner] of Object.entries(record)) out[key] = stretch(inner);
    // every Row of every screen also carries all the time-valued dimensions of the backend
    if (isRow(record)) out["dimensions"] = { ...record["dimensions"], ...TIME_DIMENSION_VALUES };
    const number = record["value"];
    // a value that already has a long fraction is left as the test wrote it
    if (record["state"] === "measured" && typeof number === "number" && (String(number).split(".")[1] ?? "").length < 4) {
      out["value"] = number + 0.123456;
    }
    return out;
  }
  return value;
}

function stretched(routes: Routes): Routes {
  const out: Routes = {};
  for (const [key, handler] of Object.entries(routes)) {
    const wrapped: Handler = async (call) => {
      const response = await handler(call);
      if (key === "GET /api/me" || key === "GET /api/csrf" || !response.ok) return response;
      return json(response.status, stretch(await response.json()));
    };
    out[key] = wrapped;
  }
  return out;
}

const FRACTIONAL_SEARCH = search({
  trials: search().trials.map((t, i) => ({
    ...t,
    params: [
      { path: "train.hgb.learning_rate", setting: 0.0123456 + i },
      { path: "train.hgb.l2", setting: 0.0004 },
      { path: "train.hgb.max_iter", setting: 100 + i },
      { path: "train.hgb.loss", setting: "poisson" },
    ],
  })),
  ranges: [
    {
      proposal: 0,
      space_digest: DIGEST_A,
      dimensions: [
        { path: "train.hgb.learning_rate", kind: "float", low: 0.00012345, high: 0.98765432, choices: [], log: true, withheld: null, choices_not_listed: 0 },
        { path: "train.hgb.l2", kind: "choice", low: null, high: null, choices: [0.123456789, 1, "x", 0.0001, 0.0004], log: false, withheld: null, choices_not_listed: 0 },
      ],
      points: 3,
      closed: true,
      trials_per_range: 3,
      dimensions_not_listed: 0,
      limit_unreadable: false,
    },
  ],
});

const WORKFLOW_LONG = workflow({
  stages: [stage("train", "ran", { wall_seconds: measured("wall_seconds", 12.3456789, "seconds"), peak_rss_mib: measured("peak_rss_mib", 301.23456, "mib") })],
});

function open(path: string) {
  const routes = stretched(
    readRoutes({
      "GET /api/kill-switch": () => json(200, killSwitch("set")),
      "GET /api/tuning": () => json(200, searches([FRACTIONAL_SEARCH])),
      "GET /api/pipelines": () => json(200, pipelines([WORKFLOW_LONG])),
      "GET /api/async-jobs": () => json(200, asyncJobs([asyncJob()])),
      "GET /api/batch-jobs": () => json(200, batchJobs([batchJob({ updated_at: "2026-11-21T07:30:00Z" })])),
      "GET /api/development": () => json(200, loops([loopItem()])),
      "GET /api/candidates": () => json(200, candidates([candidateItem()])),
    }),
  );
  // the search ranges and params above are not Measures: stretch() leaves their numbers, which already are long
  const { fetch } = scriptedFetch(routes);
  return renderApp(createApiClient(fetch), path);
}

async function settled(): Promise<string> {
  await screen.findByRole("navigation", { name: "Views" });
  await waitFor(() => {
    const text = document.body.textContent;
    expect(text).not.toMatch(/Loading|Reading the|reading…/);
  });
  // one more turn so a second query that started after the first answer is also in
  await new Promise((resolve) => setTimeout(resolve, 30));
  await waitFor(() => {
    expect(document.body.textContent).not.toMatch(/Loading|Reading the|reading…/);
  });
  return document.body.textContent;
}

const SCREENS: readonly (readonly [string, string])[] = [
  ...NAV.map((n) => [n.label, n.path] as const),
  ["Candidate detail", `/models/${DIGEST_A}`],
];

describe("the scan itself (so a clean page cannot be a blind scan)", () => {
  it("flags a raw long decimal and a raw ISO time, and passes what the display produces", () => {
    expect(rawProblems("loss 0.16569 at 2026-11-21T07:30:00Z")).toHaveLength(2);
    expect(rawProblems("0.1234567")).toHaveLength(1);
    expect(rawProblems("2026-11-21T07:30:00.123456+00:00").length).toBeGreaterThanOrEqual(1);
    expect(rawProblems("loss 0.166 at 2026-11-21 07:30:00 (UTC), n=1234567, v1.2")).toEqual([]);
  });
});

describe("Y12: no screen shows a raw long decimal or a raw ISO time", () => {
  it.each(SCREENS)("%s (%s)", async (_label, path) => {
    open(path);
    const text = await settled();
    expect(rawProblems(text)).toEqual([]);
  });

  it("the fixtures do reach the screens: the rounded numbers and the formatted times are there", async () => {
    // a scan of pages that never rendered the long values would pass for nothing
    const seen: string[] = [];
    for (const path of ["/", "/pipelines", "/search", "/async-jobs", "/development", "/ledger"]) {
      const { unmount } = open(path);
      seen.push(await settled());
      unmount();
    }
    const all = seen.join("\n");
    expect(all).toMatch(/\b\d+\.123\b/); // a measured value 0.123456 above its integer, shown to three decimals
    expect(all).toContain("2026-11-21 07:30:00 (UTC)");
    expect(all).toContain("12.346 seconds");
    expect(all).toContain("301.235 mib");
    expect(all).toContain("learning_rate = 0.012");
    // the range 0.00012345 .. 0.98765432: the tiny bound is exact (1.2345e-4), not "<0.001"
    expect(all).toContain("1.2345e-4 to 0.988");
    // two tiny choices stay apart, and so do two tiny settings of different trials
    expect(all).toContain("0.123, 1, x, 1e-4, 4e-4");
    expect(all).toContain("train.hgb.l2 = 4e-4");
    expect(all).not.toContain("<0.001");
    // the time-valued dimensions of the rows are times
    expect(all).toContain("window end2026-11-21 07:30:00 (UTC)");
    expect(all).toContain("watermark2026-11-21 07:30:00 (UTC)");
  });
});
