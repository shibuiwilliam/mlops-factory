/// <reference types="node" />
/**
 * The console opened WITHOUT a token, on recorded answers of the REAL backend (Y09-S2/S3).
 * `tests/integration/test_y09_open_read_ui.py` serves a fixture project with `create_app` (reads open, ADR-0072),
 * records every read answer WITHOUT a session into a JSON file, and runs this file with `Y09_LIVE_FIXTURES` set to
 * it. Without that variable these tests are skipped here (vitest reports them as skipped, not passed); the
 * integration test fails unless every one of them ran and passed.
 *
 * What is checked: the typed client's runtime validation (`validate.ts`, the guard of `/api/me`) accepts every
 * real anonymous answer; `/api/me` is the anonymous viewer; every screen is shown from those answers with the
 * read-only notice and no login wall, sends only GET, and shows none of the canary strings the project was
 * seeded with (raw SMS, labels, tokens ...).
 */
import { readFileSync } from "node:fs";
import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { NAV } from "./nav";
import { createApiClient, json, renderApp, scriptedFetch } from "./testing";

interface Recorded {
  readonly routes: Record<string, { status: number; body: unknown }>;
  readonly canaries: readonly string[];
  readonly candidate: string;
}

const file = process.env.Y09_LIVE_FIXTURES;
const recorded: Recorded | null = file === undefined || file === "" ? null : (JSON.parse(readFileSync(file, "utf-8")) as Recorded);

function client() {
  if (recorded === null) throw new Error("no recorded answers");
  const routes = Object.fromEntries(Object.entries(recorded.routes).map(([key, v]) => [key, () => json(v.status, v.body)]));
  const { fetch, calls } = scriptedFetch(routes);
  return { api: createApiClient(fetch), fetch, calls };
}

const PAGE = { limit: 50, offset: 0 };

describe.skipIf(recorded === null)("the console opened without a token, on the real backend's answers", () => {
  it("GET /api/me is the anonymous viewer: not authenticated, no role, read-only", async () => {
    const me = await client().api.me();
    expect(me.authenticated).toBe(false);
    expect(me.role).toBeNull();
    expect(me.read_only).toBe(true);
    expect(me.expires_in_s).toBe(0);
    expect(me.actor_id).toBe("(anonymous)");
  });

  it("every read of the typed client validates the real anonymous answer", async () => {
    const { api } = client();
    const answers = await Promise.all([
      api.overview(),
      api.cases(),
      api.candidates(PAGE),
      api.candidate(recorded?.candidate ?? ""),
      api.releases(PAGE),
      api.operations(PAGE),
      api.permits(PAGE),
      api.experiments(PAGE),
      api.inference(PAGE),
      api.drift(PAGE),
      api.feedback(PAGE),
      api.reviewQueue(PAGE),
      api.ledgerJobs(PAGE),
      api.ledgerBudget(),
      api.pipelines(PAGE),
      api.tuning(PAGE),
      api.development(PAGE),
      api.asyncJobs(PAGE),
      api.batchJobs(PAGE),
      api.killSwitch(),
    ]);
    expect(answers).toHaveLength(20);
    for (const answer of answers) expect(answer).toBeTruthy();
  });

  it.each(NAV.map((n) => [n.label, n.path] as const))("%s (%s) is shown read-only with no login and no canary", async (label, path) => {
    const { api, calls } = client();
    renderApp(api, path);
    await screen.findByTestId("anonymous-notice");
    expect(screen.queryByLabelText("Actor token")).toBeNull();
    const main = screen.getByRole("main", { name: "View" });
    await waitFor(() => {
      expect(main.querySelector("h2")).not.toBeNull();
    });
    await waitFor(() => {
      expect(screen.queryByText(/^Loading/)).toBeNull();
    });
    expect(screen.getByRole("link", { name: label })).toBeTruthy();
    expect(document.querySelector("[role='alert']"), `${path}: a failure is shown`).toBeNull();
    expect(calls.every((c) => c.method === "GET"), `${path}: a write call`).toBe(true);
    const text = document.body.textContent;
    const attrs = [...document.body.querySelectorAll("*")].flatMap((el) => el.getAttributeNames().map((n) => el.getAttribute(n) ?? ""));
    for (const canary of recorded?.canaries ?? []) {
      expect(text, `${path}: ${canary}`).not.toContain(canary);
      expect(attrs.join("\n"), `${path}: ${canary} in an attribute`).not.toContain(canary);
    }
  });

  it("the operations are locked on the real answers (the kill switch is set in this project)", async () => {
    const { api, calls } = client();
    renderApp(api, "/operations");
    const panels = await screen.findAllByRole("heading", { level: 3 });
    expect(panels.length).toBeGreaterThan(0);
    await waitFor(() => {
      expect(document.querySelectorAll("section.action-panel[data-locked='true']").length).toBeGreaterThanOrEqual(6);
    });
    for (const panel of document.querySelectorAll("section.action-panel")) {
      expect(panel.getAttribute("data-locked")).toBe("true");
      for (const control of panel.querySelectorAll("button, input, select")) expect(control.hasAttribute("disabled")).toBe(true);
    }
    expect(calls.every((c) => c.method === "GET")).toBe(true);
  });
});
