import { readFileSync } from "node:fs";
import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { OPERATION_NAMES } from "../api/operations";
import { translate, type Locale } from "../i18n";
import { createApiClient, json, renderApp, scriptedFetch, ME, NO_ACTOR } from "../testing";
import { readRoutes } from "../testFixtures";

/**
 * Y19-S2 against the REAL backend (tests/integration/test_y19_getting_started.py): the file named by
 * `Y19_BACKEND_FACTS` holds what the running console says (the operations it serves, its own remedy commands, the
 * answers of `GET /api/me` for a console that resolved an actor and for one that resolved nobody, and the write
 * routes it has). The page is rendered from those answers and compared with them. When the variable is not set (an
 * ordinary run) the facts are `RECORDED` below, so nothing is skipped; the Python test asserts that the run on the
 * real answers ran and passed, and that it fails on facts that differ.
 */
interface Facts {
  readonly operations: readonly string[];
  readonly remedies: { readonly serve_as: string; readonly actor_add: string };
  readonly me_operating: object;
  readonly me_read_only: object;
  readonly write_paths: readonly string[];
  /** the sub-commands of `factory permit` that act, and the default port of the review screen, as the CLI declares them */
  readonly permit_commands: readonly string[];
  readonly review_port: string;
}
const FILE = process.env["Y19_BACKEND_FACTS"];
/**
 * What an ordinary run checks the page against: the facts as the backend's tests recorded them, written by hand (the
 * backend's five operations, its two remedy commands, the shapes of its `GET /api/me`, and its five write routes).
 * It is NOT read from the page's own sources, so a page that drifts from them fails here too; the run on the real
 * backend replaces them with what the running console says.
 */
const RECORDED: Facts = {
  operations: ["cancel_job", "cancel_workflow", "resume", "review_decide", "stop"],
  remedies: { serve_as: "factory console serve --as <actor-id>", actor_add: "factory permit actor-add" },
  me_operating: ME,
  me_read_only: NO_ACTOR,
  write_paths: [
    "/api/operations/kill-switch/stop",
    "/api/operations/kill-switch/resume",
    "/api/operations/jobs/cancel",
    "/api/operations/workflows/cancel",
    "/api/operations/review/decide",
  ],
  permit_commands: ["factory permit issue", "factory permit revoke", "factory permit serve", "factory permit actor-add"],
  review_port: "8200",
};
const facts = (): Facts => (FILE === undefined ? RECORDED : (JSON.parse(readFileSync(FILE, "utf-8")) as Facts));
const OPERATION_ROUTES = "/api/operations/";

async function pageWith(who: object, locale: Locale = "en") {
  const { fetch, calls } = scriptedFetch(readRoutes({ "GET /api/me": () => json(200, who) }));
  const rendered = renderApp(createApiClient(fetch), "/getting-started", undefined, { locale });
  await screen.findByRole("heading", { name: translate(locale, "shell.nav.getting_started"), level: 2 });
  return { calls, ...rendered };
}
const listed = () =>
  [...screen.getByTestId("operation-list").querySelectorAll("li[data-operation]")].map((li) => li.getAttribute("data-operation") ?? "");

describe("Getting Started against the real backend", () => {
  it("live: lists the operations the backend serves, no more and no fewer", async () => {
    await pageWith(facts().me_operating);
    expect([...listed()].sort()).toEqual([...facts().operations].sort());
    expect([...OPERATION_NAMES].sort()).toEqual([...facts().operations].sort());
  });

  it("live: names the commands that the backend itself gives as the way to operate", async () => {
    await pageWith(facts().me_read_only);
    const operating = screen.getByTestId("getting-started").querySelector("[data-section='operating']")?.textContent ?? "";
    expect(operating).toContain(facts().remedies.serve_as);
    expect(operating).toContain(facts().remedies.actor_add);
  });

  it("live: names the permit sub-commands that exist and the review screen's default port", async () => {
    await pageWith(facts().me_read_only);
    const root = screen.getByTestId("getting-started");
    const where = `${root.querySelector("[data-section='operating']")?.textContent ?? ""} ${screen.getByTestId("cannot-do").textContent}`;
    for (const command of facts().permit_commands) expect(where, command).toContain(command);
    expect(screen.getByTestId("permit-note").textContent).toContain(`:${facts().review_port}`);
    // no command the CLI lacks is named: every `factory permit <word>` of the page is one of its sub-commands
    const known = new Set(facts().permit_commands.map((c) => c.split(" ")[2]));
    for (const [, word] of root.textContent.matchAll(/factory permit ([a-z-]+)/g)) expect(known.has(word ?? ""), word).toBe(true);
  });

  it("live: reads the same for a console that resolved an actor", async () => {
    await pageWith(facts().me_operating);
    await waitFor(() => {
      expect(screen.getByTestId("operations-bar").getAttribute("data-operations")).toBe("open");
    });
    expect(listed()).toHaveLength(facts().operations.length);
  });

  it("live: the backend has no login, session or permit write route, and the page claims none", async () => {
    expect(facts().write_paths.filter((path) => /session|login|permit|token/i.test(path))).toEqual([]);
    expect(facts().write_paths.filter((path) => path.startsWith(OPERATION_ROUTES))).toHaveLength(facts().operations.length);
    // the claim is the same in both languages
    for (const [locale, claims] of [
      ["ja", ["ログインはありません", "発行も失効もできません"]],
      ["en", ["Nothing asks you to identify yourself", "can be neither issued nor revoked"]],
    ] as const) {
      const { unmount } = await pageWith(facts().me_read_only, locale);
      await waitFor(() => {
        expect(screen.getByTestId("operations-bar").getAttribute("data-operations")).toBe("disabled");
      });
      const all = screen.getByTestId("getting-started").textContent;
      for (const claim of claims) expect(all, `${locale}: ${claim}`).toContain(claim);
      unmount();
    }
  });
});
