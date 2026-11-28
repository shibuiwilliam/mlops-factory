import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import * as fx from "../testFixtures";
import type { ScreenState } from "../testFixtures";
import { createApiClient, json, renderApp, scriptedFetch } from "../testing";
import { DIGEST_A, DIGEST_B, candidate, candidateItem, notMeasured, readRoutes } from "../testFixtures";

function open(path: string, over = {}) {
  const { fetch, calls } = scriptedFetch(readRoutes(over));
  renderApp(createApiClient(fetch), path);
  return calls;
}

describe("CandidateDetail", () => {
  it("shows digest, registry version, Model Card, explanation and backend of the candidate", async () => {
    const calls = open(`/models/${DIGEST_A}`);
    await screen.findByText(/verified: the stored bytes match the digest/);
    expect(calls.map((c) => c.url)).toContain(`/api/candidates/${DIGEST_A}`);
    const text = document.body.textContent;
    expect(text).toContain("Registry version");
    expect(document.querySelector("[data-metric='registry_version']")?.textContent).toContain("3");
    expect(document.querySelector("[data-metric='model_card'] code")?.getAttribute("title")).toBe(DIGEST_B);
    expect(document.querySelector("[data-metric='explanation_status']")?.textContent).toContain("faithful");
    expect(document.querySelector("[data-metric='inference_backend']")?.textContent).toContain("legacy");
  });

  it("a digest that is not a sha256 digest is refused before any request", async () => {
    const calls = open("/models/not-a-digest");
    expect((await screen.findByRole("alert")).textContent).toContain("not a sha256 digest");
    expect(calls.filter((c) => c.url.startsWith("/api/candidates/"))).toHaveLength(0);
  });

  it("markup in the address is not echoed and not requested", async () => {
    const calls = open("/models/%3Cimg%20src=x%20onerror=alert(1)%3E");
    expect((await screen.findByRole("alert")).textContent).not.toContain("onerror");
    expect(document.querySelector("img")).toBeNull();
    expect(calls.filter((c) => c.url.startsWith("/api/candidates/"))).toHaveLength(0);
  });

  it("a 404 is shown as not found", async () => {
    open(`/models/${DIGEST_A}`, {
      [`GET /api/candidates/${DIGEST_A}`]: () => json(404, { error: "not_found", reasons: ["no such candidate"] }),
    });
    await waitFor(() => {
      expect(document.querySelector("[role='alert'][data-kind='not_found']")).not.toBeNull();
    });
    expect(screen.getByRole("alert").textContent).toContain("no such candidate");
  });

  it("shows a refused candidate and its unmeasured values with their reasons", async () => {
    open(`/models/${DIGEST_A}`, {
      [`GET /api/candidates/${DIGEST_A}`]: () =>
        json(
          200,
          candidate(candidateItem({ integrity: "unreadable", explanation: notMeasured("explanation_status", "unavailable", "status") })),
        ),
    });
    await screen.findByText(/refused: the document cannot be read/);
    const explanation = document.querySelector("[data-metric='explanation_status']");
    expect(explanation?.getAttribute("data-state")).toBe("not_measured");
    expect(explanation?.textContent).toContain("unavailable");
  });

  it("a 503 is named", async () => {
    open(`/models/${DIGEST_A}`, {
      [`GET /api/candidates/${DIGEST_A}`]: () => json(503, { error: "dashboard_unavailable", reasons: [] }),
    });
    await waitFor(() => {
      expect(document.querySelector("[role='alert'][data-kind='unavailable']")).not.toBeNull();
    });
  });
});

// ---- Y26: the texts of the view are messages of the catalog, in English and in Japanese -------------------------
const path = `/models/${fx.DIGEST_A}`;
const answer = (over: Parameters<typeof fx.candidate>[1]) => ({
  [`GET /api/candidates/${fx.DIGEST_A}`]: () => json(200, fx.candidate(fx.candidateItem(), over)),
});
const states: readonly ScreenState[] = [
  {
    name: "the candidate with its release records and permits",
    routes: fx.readRoutes(
      answer({ releases: [fx.releaseRow()], releases_more: true, permits: [fx.permitRow()], permits_more: true }),
    ),
    ready: ["[data-not-charted='CandidateDetail']", "[data-more='true']"],
    expected: [
      "views.candidate_detail.title",
      "views.candidate_detail.trail_models",
      "views.candidate_detail.trials_link",
      "views.candidate_detail.releases_title",
      "views.candidate_detail.releases_caption",
      "views.candidate_detail.releases_more",
      "views.candidate_detail.permits_title",
      "views.candidate_detail.permits_caption",
      "views.candidate_detail.permits_more",
    ],
  },
  {
    name: "no release record and no permit",
    routes: fx.readRoutes(answer({})),
    ready: ["[data-empty='true']"],
    expected: ["views.candidate_detail.releases_none", "views.candidate_detail.permits_none"],
  },
  {
    name: "the release records and permits could not be read",
    routes: fx.readRoutes(answer({ releases: null, permits: null })),
    ready: ["[data-unreadable='true']"],
    expected: ["views.candidate_detail.releases_unreadable", "views.candidate_detail.permits_unreadable"],
  },
  {
    name: "an identifier that is not a digest",
    path: "/models/not-a-digest",
    routes: fx.readRoutes(),
    ready: ["[data-kind='invalid']"],
    expected: [
      "views.candidate_detail.title",
      "views.candidate_detail.trail_models",
      "views.candidate_detail.not_a_digest",
      "views.candidate_detail.invalid",
    ],
  },
];

fx.describeScreenTexts({
  view: "CandidateDetail",
  sources: ["src/views/CandidateDetail.tsx"],
  prefix: "views.candidate_detail.",
  path,
  states,
});
