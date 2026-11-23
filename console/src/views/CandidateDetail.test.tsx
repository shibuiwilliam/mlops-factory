import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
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
