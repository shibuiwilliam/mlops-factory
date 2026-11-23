import { act, fireEvent, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ME, createApiClient, json, renderApp, scriptedFetch } from "./testing";
import { DIGEST_B, candidateItem, candidates, readRoutes } from "./testFixtures";

const SECRET = "alice-secret-model";
const unauthenticated = () => json(401, { error: "not_authenticated", reasons: [] });

function signIn(token: string) {
  fireEvent.change(screen.getByLabelText("Actor token"), { target: { value: token } });
  fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
}

/** Records every moment `needle` is in the page, from now on (a snapshot at the end would miss a flash). */
function watchFor(needle: string) {
  const seen: string[] = [];
  const observer = new MutationObserver(() => {
    if (document.body.textContent.includes(needle)) seen.push(document.body.textContent.slice(0, 80));
  });
  observer.observe(document.body, { subtree: true, childList: true, characterData: true });
  return { seen, stop: () => {
      observer.disconnect();
    } };
}

describe("one actor's answers are never shown to the next", () => {
  it("alice's session ends (401), bob signs in while the refetch is slow: alice's rows never appear", async () => {
    let actor: "alice" | "bob" | null = "alice";
    let bobSignedIn = false;
    const { fetch } = scriptedFetch(
      readRoutes({
        "GET /api/me": () => (actor ? json(200, { ...ME, actor_id: actor }) : unauthenticated()),
        "POST /api/session": () => {
          actor = "bob";
          bobSignedIn = true;
          return json(200, { ...ME, actor_id: "bob" });
        },
        // bob's request never answers: whatever is on the screen comes from the cache
        "GET /api/candidates": () =>
          bobSignedIn
            ? new Promise<Response>(() => undefined)
            : json(200, candidates([candidateItem({ candidate: DIGEST_B, model_id: SECRET })])),
      }),
    );
    const { queryClient } = renderApp(createApiClient(fetch), "/models");
    await screen.findByText(new RegExp(SECRET));
    actor = null; // alice's session ends
    await act(async () => {
      await queryClient.invalidateQueries({ queryKey: ["me"] });
    });
    await screen.findByLabelText("Actor token");
    expect(screen.queryByText(new RegExp(SECRET))).toBeNull();
    const watch = watchFor(SECRET);
    signIn("bob-token");
    await screen.findByTestId("who");
    expect(screen.getByTestId("who").textContent).toContain("bob");
    await waitFor(() => {
      expect(screen.getByText(/Loading the candidates/)).toBeTruthy();
    });
    watch.stop();
    expect(screen.queryByText(new RegExp(SECRET))).toBeNull();
    expect(watch.seen, "alice's rows flashed on the screen").toEqual([]);
    expect(
      queryClient
        .getQueryCache()
        .findAll({ queryKey: ["read"] })
        .filter((q) => q.state.data !== undefined && JSON.stringify(q.state.data).includes(SECRET)),
    ).toEqual([]);
  });

  it("a 401 on any read drops the cached answers of the other reads", async () => {
    let live = true;
    const { fetch } = scriptedFetch(
      readRoutes({
        "GET /api/me": () => (live ? json(200, ME) : unauthenticated()),
        "GET /api/kill-switch": (call) => (live ? readRoutes()["GET /api/kill-switch"]?.(call) ?? unauthenticated() : unauthenticated()),
      }),
    );
    const { queryClient } = renderApp(createApiClient(fetch), "/cases", { defaultMs: 3_600_000, killSwitchMs: 30 });
    await screen.findByRole("heading", { name: "anomaly" });
    expect(queryClient.getQueryData(["read", "cases"])).toBeDefined();
    live = false; // the next kill-switch poll is a 401
    await screen.findByLabelText("Actor token");
    expect(queryClient.getQueryData(["read", "cases"])).toBeUndefined();
  });

  it("login success drops every cached read answer before the new session renders", async () => {
    let signedIn = true;
    const { fetch } = scriptedFetch(
      readRoutes({
        "GET /api/me": () => (signedIn ? json(200, ME) : unauthenticated()),
        "POST /api/session": () => {
          signedIn = true;
          return json(200, { ...ME, actor_id: "bob" });
        },
      }),
    );
    const { queryClient } = renderApp(createApiClient(fetch), "/cases");
    await screen.findByRole("heading", { name: "anomaly" });
    expect(queryClient.getQueryCache().findAll({ queryKey: ["read"] }).some((q) => q.state.data !== undefined)).toBe(true);
    signedIn = false;
    await act(async () => {
      await queryClient.invalidateQueries({ queryKey: ["me"] });
    });
    await screen.findByLabelText("Actor token");
    // plant an answer of the ended session, as a request that was in flight would
    queryClient.setQueryData(["read", "planted"], { owner: "alice" });
    signIn("bob-token");
    await screen.findByTestId("who");
    expect(queryClient.getQueryData(["read", "planted"])).toBeUndefined();
  });
});
