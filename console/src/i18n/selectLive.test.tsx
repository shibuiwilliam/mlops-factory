/// <reference types="node" />
/**
 * The language select on the REAL backend's answers (Y24-S2).
 * `tests/integration/test_y24_i18n_select.py` serves the fixture project with the real console, records the answers of
 * every read route under two selections (none; a Project) into a JSON file, and runs this file with `Y24_LIVE_FIXTURES`
 * set to it and `Y24_REQUESTS_OUT` to a path. Without those variables these tests are skipped here (vitest reports
 * them as skipped, not passed); the integration test fails unless every one of them ran and passed.
 *
 * What is checked, on every one of the 13 screens with real data: the page opened on `?lang=ja` has <html lang="ja">,
 * and every internal link on it (the navigation, the breadcrumbs, the links of the tables) carries `lang=ja` (and the
 * Project when one is selected); the pulldown changes the `lang` of the address, <html lang> and the navigation text;
 * no request carries the language; no browser storage is written. The requests of the screens are written to
 * `Y24_REQUESTS_OUT` and the integration test REPLAYS them against the real backend.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { NAV } from "../nav";
import { createApiClient, json, renderApp, scriptedFetch, settle, type Call } from "../testing";
import { LANGUAGE_LABEL } from "./LanguageSelect";
import { ja } from "./messages/ja";

interface Recorded {
  readonly project: string;
  readonly answers: Record<string, { status: number; body: unknown }>;
}

const file = process.env.Y24_LIVE_FIXTURES;
const out = process.env.Y24_REQUESTS_OUT;
const recorded: Recorded | null = file === undefined || file === "" ? null : (JSON.parse(readFileSync(file, "utf-8")) as Recorded);

const keyOf = (path: string, project: string | null) => `GET ${path}|${project ?? ""}|`;

const sent = new Set<string>();
function liveApp(r: Recorded) {
  return scriptedFetch(
    new Proxy(
      {},
      {
        get: () => (call: Call) => {
          if (call.method === "GET" && call.url.startsWith("/api/")) sent.add(call.url);
          const [path = "", query = ""] = call.url.split("?");
          const params = new URLSearchParams(query);
          const noScope = /^\/api\/(kill-switch|me|csrf|health)$/.test(path);
          const found = r.answers[keyOf(path, noScope ? null : params.get("project"))];
          if (found === undefined) throw new Error(`a request the recording does not have: ${call.url}`);
          return json(found.status, found.body);
        },
        has: () => true,
      },
    ),
  );
}

async function loaded(path: string) {
  const main = screen.getByRole("main");
  await waitFor(() => {
    expect(main.querySelector("h2")).not.toBeNull();
  });
  await settle(150);
  await waitFor(() => {
    expect(screen.queryByText(/^Loading/)).toBeNull();
  });
  expect(document.querySelector("[role='alert']:not([data-kill-switch])"), `${path}: a failure is shown`).toBeNull();
}

const internalLinks = () =>
  [...document.querySelectorAll<HTMLAnchorElement>("a[href]")].map((a) => ({ text: a.textContent, href: a.getAttribute("href") ?? "" }));

describe.skipIf(recorded === null)("the language select on the real backend's answers", () => {
  const pages = NAV.flatMap((item) => [
    [item.label, item.path, ""] as const,
    [item.label, item.path, "project"] as const,
  ]);

  it.each(pages)("%s (%s) opened in Japanese with %j: html lang, and every internal link carries lang", async (_name, path, selection) => {
    if (recorded === null) throw new Error("no recorded answers");
    const query = selection === "" ? "?lang=ja" : `?project=${recorded.project}&lang=ja`;
    const { fetch, calls } = liveApp(recorded);
    renderApp(createApiClient(fetch), `${path}${query}`);
    await loaded(path);
    expect(document.documentElement.lang).toBe("ja");
    expect(screen.getByLabelText<HTMLSelectElement>(LANGUAGE_LABEL).value).toBe("ja");
    const links = internalLinks();
    expect(links.length, `${path}: no links at all`).toBeGreaterThanOrEqual(NAV.length);
    for (const link of links) {
      expect(link.href.startsWith("/"), `${path}: ${link.href} is not an internal address`).toBe(true);
      const params = new URLSearchParams(link.href.split("?")[1] ?? "");
      expect(params.get("lang"), `${path}: the link "${link.text}" (${link.href}) lost the language`).toBe("ja");
      if (selection !== "") expect(params.get("project"), `${path}: ${link.href} lost the Project`).toBe(recorded.project);
    }
    // the Japanese navigation names every view
    const nav = screen.getByRole("navigation", { name: ja["shell.nav.aria"] });
    expect(within(nav).getAllByRole("link")).toHaveLength(NAV.length);
    // the language never went to the backend
    for (const call of calls) expect(call.url, call.url).not.toMatch(/lang/);
  });

  it("the select changes the address, <html lang> and the navigation text, on a page with real data, and nothing is stored", async () => {
    if (recorded === null) throw new Error("no recorded answers");
    const setItem = vi.spyOn(Storage.prototype, "setItem");
    const { fetch, calls } = liveApp(recorded);
    renderApp(createApiClient(fetch), `/inference?project=${recorded.project}`);
    await loaded("/inference");
    const before = calls.length;
    expect(document.documentElement.lang).toBe("en");
    fireEvent.change(screen.getByLabelText(LANGUAGE_LABEL), { target: { value: "ja" } });
    await waitFor(() => {
      expect(document.documentElement.lang).toBe("ja");
    });
    expect(screen.getByTestId("location").textContent).toBe(`/inference?project=${recorded.project}&lang=ja`);
    expect(within(screen.getByRole("navigation", { name: "画面の一覧" })).getByRole("link", { name: "推論" })).toBeTruthy();
    expect(within(screen.getByRole("navigation", { name: "画面の一覧" })).queryByRole("link", { name: "Inference" })).toBeNull();
    fireEvent.change(screen.getByLabelText(LANGUAGE_LABEL), { target: { value: "en" } });
    await waitFor(() => {
      expect(document.documentElement.lang).toBe("en");
    });
    expect(within(screen.getByRole("navigation", { name: "Views" })).getByRole("link", { name: "Inference" })).toBeTruthy();
    await settle(100);
    // the Project is still selected, and the reads are the ones the Project selects (the language did not change them)
    expect(screen.getByLabelText<HTMLSelectElement>("Project").value).toBe(recorded.project);
    for (const call of calls.slice(before)) expect(call.url, call.url).toContain(`project=${recorded.project}`);
    for (const call of calls) expect(call.url, call.url).not.toMatch(/lang/);
    expect(setItem).not.toHaveBeenCalled();
    expect(window.localStorage.length).toBe(0);
    expect(window.sessionStorage.length).toBe(0);
    expect(document.cookie).toBe("");
  });

  it("writes the requests of the screens for the backend to replay", () => {
    if (out !== undefined && out !== "") writeFileSync(out, JSON.stringify([...sent].sort()), "utf-8");
    expect(sent.size).toBeGreaterThan(10);
  });
});
