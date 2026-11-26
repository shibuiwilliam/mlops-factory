/// <reference types="node" />
/**
 * The console opened with no login, on recorded answers of the REAL backend (Y09-S2/S3, Y22).
 * `tests/integration/test_y09_open_read_ui.py` serves a fixture project with `create_app(operate_as=...)` (reads
 * open, operations as the resolved actor, ADR-0073), records every read answer into a JSON file, and runs this
 * file with `Y09_LIVE_FIXTURES` set to it. Without that variable these tests are skipped here (vitest reports them as
 * skipped, not passed); the integration test fails unless every one of them ran and passed.
 *
 * What is checked: the typed client's runtime validation (`validate.ts`, the guard of `/api/me`) accepts every
 * real answer; `/api/me` names the operating actor; every screen is shown from those answers with the bar that
 * says the operations are open, no login wall and no token field, sends only GET, and shows none of the canary
 * strings the project was seeded with (raw SMS, labels, tokens ...).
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

describe.skipIf(recorded === null)("the console opened with no login, on the real backend's answers", () => {
  it("GET /api/me names the operating actor: can operate, a human role, no reason", async () => {
    const me = await client().api.me();
    expect(me.can_operate).toBe(true);
    expect(me.read_only).toBe(false);
    expect(me.actor_id).toBe("operator");
    expect(me.role).not.toBeNull();
    expect(me.reason).toBeNull();
    expect(me.remedies).toEqual([]);
    expect(Object.keys(me).sort()).toEqual(["actor_id", "auto_selected", "can_operate", "read_only", "reason", "remedies", "role"]);
  });

  it("every read of the typed client validates the real answer", async () => {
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

  it.each(NAV.map((n) => [n.label, n.path] as const))("%s (%s) is shown with no login, the open-operations bar and no canary", async (label, path) => {
    const { api, calls } = client();
    renderApp(api, path);
    await waitFor(() => {
      expect(screen.getByTestId("operations-bar").textContent).toContain("Operations are open: they run as operator");
    });
    expect(screen.queryByLabelText(/token/i)).toBeNull();
    expect(screen.queryByRole("button", { name: /sign (in|out)/i })).toBeNull();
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

  it("the operations are enabled on the real answers (the kill switch is set in this project: Resume is offered)", async () => {
    const { api, calls } = client();
    renderApp(api, "/operations");
    await waitFor(() => {
      expect(screen.getByTestId("operations-bar").getAttribute("data-operations")).toBe("open");
    });
    await waitFor(() => {
      expect(document.querySelectorAll("section.action-panel").length).toBeGreaterThanOrEqual(4);
    });
    for (const panel of document.querySelectorAll("section.action-panel")) {
      expect(panel.getAttribute("data-locked")).toBeNull();
      for (const control of panel.querySelectorAll("input, select")) expect(control.hasAttribute("disabled")).toBe(false);
    }
    expect(document.querySelector("[data-group='permits'] input")).toBeNull();
    expect(calls.every((c) => c.method === "GET")).toBe(true); // opening the screen sends no write
  });
});
