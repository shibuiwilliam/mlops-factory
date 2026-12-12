/// <reference types="node" />
/**
 * The Project and Model selector against the REAL backend's answers (Y15).
 * `tests/integration/test_y15_project_selector.py` builds the fixture project of the real-browser check, serves it with
 * the real console, records the answer of every read route the client calls under several selections (none, a project,
 * a project and a model, a project without candidates) into a JSON file, and runs this file with `Y15_LIVE_FIXTURES`
 * set to it and `Y15_REQUESTS_OUT` to a path. Without those variables these tests are skipped here (vitest reports them
 * as skipped, not passed); the integration test fails unless every one of them ran and passed.
 *
 * What is checked: the typed client accepts the real answers under every selection and each one's `scope` is what was
 * asked; every screen, opened on an address with the selection, shows what the real answers say (the filtered, partial
 * and global notes match the recorded `scope`, the Models table has exactly the recorded rows); a selection made in the
 * page is read under the new selection. Every request the screens made is written to `Y15_REQUESTS_OUT`, and the
 * integration test REPLAYS them against the real backend (never a 422, and the answer's scope echoes the request).
 */
import { readFileSync, writeFileSync } from "node:fs";
import { fireEvent, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { NAV } from "./nav";
import { createApiClient, json, renderApp, scriptedFetch, settle, type Call } from "./testing";

interface Selection {
  readonly project: string | null;
  readonly model: string | null;
}
interface Recorded {
  readonly selections: readonly Selection[];
  readonly answers: Record<string, { status: number; body: unknown }>;
  readonly canaries: readonly string[];
}

const file = process.env.Y15_LIVE_FIXTURES;
const out = process.env.Y15_REQUESTS_OUT;
const recorded: Recorded | null = file === undefined || file === "" ? null : (JSON.parse(readFileSync(file, "utf-8")) as Recorded);

const keyOf = (path: string, project: string | null, model: string | null) => `GET ${path}|${project ?? ""}|${model ?? ""}`;
// Y42: `/api/temporal/server` is the helper read of the Temporal links (where the server's UI is): the selection is sent like every global read and
// only echoed, and the answer is no part of what a screen shows as its notes (as the kill switch's is not), so it is not counted among them
const NO_SELECTION_SENT = /^\/api\/(kill-switch|me|csrf|health|activity\/now|temporal\/server)$|^\/api\/candidates\/sha256:/;

/** The recorded answer to a request, found by the path and the project and model it carries; an unrecorded request fails. */
function answerOf(r: Recorded, call: Call) {
  const [path = "", query = ""] = call.url.split("?");
  const params = new URLSearchParams(query);
  const key = keyOf(path, params.get("project"), params.get("model"));
  const found = r.answers[key];
  if (found === undefined) throw new Error(`a request the recording does not have: ${call.url} (${key})`);
  return json(found.status, found.body);
}

const sent = new Set<string>();
function liveApp(r: Recorded) {
  const { fetch, calls } = scriptedFetch(
    new Proxy({}, {
      get: () => (call: Call) => {
        if (call.method === "GET" && call.url.startsWith("/api/")) sent.add(call.url);
        const path = call.url.split("?")[0] ?? "";
        const key = `GET ${path}`;
        if (key === "GET /api/csrf" || path === "/api/me") return json(200, r.answers[keyOf(path, null, null)]?.body ?? {});
        return answerOf(r, call);
      },
      has: () => true,
    }),
  );
  return { fetch, calls };
}

const label = (s: Selection) => `${s.project ?? "none"}${s.model === null ? "" : `/${s.model}`}`;
const query = (s: Selection) => (s.project === null ? "" : `?project=${s.project}${s.model === null ? "" : `&model=${s.model}`}`);

describe.skipIf(recorded === null)("the Project and Model selector on the real backend's answers", () => {
  it("the client accepts every real answer under every selection, and each scope echoes what was asked", async () => {
    if (recorded === null) throw new Error("no recorded answers");
    const r = recorded;
    expect(r.selections.length).toBeGreaterThanOrEqual(4);
    for (const s of r.selections) {
      const { fetch } = liveApp(r);
      const api = createApiClient(fetch);
      const scope = { project: (s.project ?? undefined) as never, model: (s.model ?? undefined) as never };
      const page = { limit: 50, offset: 0, ...scope };
      const answers = await Promise.all([
        api.overview(scope),
        api.cases(scope),
        api.candidates(page),
        api.releases(page),
        api.operations(page),
        api.permits(page),
        api.experiments(page),
        api.inference(page),
        api.drift(page),
        api.feedback(page),
        api.reviewQueue(page),
        api.ledgerJobs(page),
        api.ledgerBudget(scope),
        api.pipelines(page),
        api.tuning(page),
        api.development(page),
        api.asyncJobs(page),
        api.batchJobs(page),
      ]);
      expect(answers).toHaveLength(18);
      for (const answer of answers) {
        const applied = (answer as { scope: { applied: string; project: string | null; model: string | null } }).scope;
        if (s.project === null) expect(["none", "global"], label(s)).toContain(applied.applied);
        else {
          expect(["filtered", "partial", "global"], label(s)).toContain(applied.applied);
          expect(applied.project, label(s)).toBe(s.project);
          expect(applied.model, label(s)).toBe(s.model);
        }
      }
      // the kill switch is read without a selection on every page
      expect((await api.killSwitch()).kill_switch.state).toBe("measured");
    }
  });

  const screens = NAV.flatMap((item) => recorded?.selections.map((s) => [item.label, item.path, s] as const) ?? []);
  it.each(screens)("%s, opened with the selection %#: the notes are the recorded scopes, nothing else is invented", async (_name, path, s) => {
    if (recorded === null) throw new Error("no recorded answers");
    const r = recorded;
    const { fetch, calls } = liveApp(r);
    renderApp(createApiClient(fetch), `${path}${query(s)}`);
    const main = screen.getByRole("main", { name: "View" });
    await waitFor(() => {
      expect(main.querySelector("h2")).not.toBeNull();
    });
    await settle(150);
    await waitFor(() => {
      expect(screen.queryByText(/^Loading/)).toBeNull();
    });
    expect(document.querySelector("[role='alert']:not([data-kill-switch])"), `${path} ${label(s)}: a failure is shown`).toBeNull();
    expect(screen.getByLabelText<HTMLSelectElement>("Project").value).toBe(s.project ?? "");
    expect(document.querySelector("[data-scope-ignored]")).toBeNull();
    const reads = calls.filter((c) => c.url.startsWith("/api/") && !NO_SELECTION_SENT.test(c.url.split("?")[0] ?? ""));
    // a scoped read always carries exactly the selection of the address
    for (const call of reads) {
      const params = new URLSearchParams(call.url.split("?")[1] ?? "");
      expect(params.get("project") ?? "", call.url).toBe(s.project ?? "");
      expect(params.get("model") ?? "", call.url).toBe(s.model ?? "");
    }
    // each recorded `scope.applied` of what this screen read is shown as its note; with nothing selected there is no note
    const shown = [...new Set([...main.querySelectorAll("[data-scope]")].map((el) => el.getAttribute("data-scope")))].sort();
    if (s.project === null) expect(shown, `${path}: no note without a selection`).toEqual([]);
    else {
      // (the Overview also shows the kill switch read, which is global)
      const expected = new Set([...reads.map((c) => appliedKind(r, c)), ...(path === "/" ? ["global"] : [])]);
      expect(shown, `${path} ${label(s)}: the notes are the answers' scopes`).toEqual([...expected].sort());
    }
  });

  it("the Models table shows exactly the candidates of the recorded answer, under every selection", async () => {
    if (recorded === null) throw new Error("no recorded answers");
    const r = recorded;
    for (const s of r.selections) {
      const body = r.answers[keyOf("/api/candidates", s.project, s.model)]?.body as { items: { candidate: string }[] };
      const { fetch } = liveApp(r);
      const { unmount } = renderApp(createApiClient(fetch), `/models${query(s)}`);
      await screen.findByRole("heading", { name: "Models and candidates" });
      await waitFor(() => {
        expect(screen.queryByText(/^Loading the candidates/)).toBeNull();
      });
      const rows = [...document.querySelectorAll("table.rows tbody tr")].map((tr) => tr.querySelector("th code")?.getAttribute("title"));
      expect(rows, label(s)).toEqual(body.items.map((i) => i.candidate));
      unmount();
    }
  });

  it("a selection made in the page is read under the new selection, and All projects reads without one", async () => {
    if (recorded === null) throw new Error("no recorded answers");
    const r = recorded;
    const withProject = r.selections.find((s) => s.project !== null && s.model === null);
    if (withProject === undefined) throw new Error("the recording has no project selection");
    const { fetch, calls } = liveApp(r);
    renderApp(createApiClient(fetch), "/inference");
    await screen.findByRole("heading", { name: "Inference" });
    fireEvent.change(screen.getByLabelText("Project"), { target: { value: withProject.project } });
    await waitFor(() => {
      expect(calls.some((c) => c.url === `/api/inference?limit=50&offset=0&project=${withProject.project}`)).toBe(true);
    });
    expect(screen.getByTestId("location").textContent).toBe(`/inference?project=${withProject.project}`);
    fireEvent.change(screen.getByLabelText("Project"), { target: { value: "" } });
    expect(screen.getByTestId("location").textContent).toBe("/inference");
  });

  it("writes the requests of the screens for the backend to replay", () => {
    if (out !== undefined && out !== "") writeFileSync(out, JSON.stringify([...sent].sort()), "utf-8");
    expect(sent.size).toBeGreaterThan(20);
  });
});

/** What the recorded answer to a read says it did (`scope.applied`). */
function appliedKind(r: Recorded, call: Call): string {
  const [path = "", text = ""] = call.url.split("?");
  const params = new URLSearchParams(text);
  const body = r.answers[keyOf(path, params.get("project"), params.get("model"))]?.body as { scope?: { applied: string } } | undefined;
  return body?.scope?.applied ?? "none";
}
