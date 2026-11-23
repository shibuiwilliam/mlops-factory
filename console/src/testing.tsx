/** Test helpers: a scripted fetch (no network) and a render of the app inside a memory router. */
import { render } from "@testing-library/react";
import type { ReactNode } from "react";
import { MemoryRouter, useLocation } from "react-router";
import { App } from "./App";
import { createApiClient, type ApiClient, type FetchLike } from "./api/client";
import type { PollingConfig } from "./api/polling";
import { createQueryClient } from "./queryClient";
import { Root } from "./Root";

export interface Call {
  readonly url: string;
  readonly method: string;
  readonly headers: Record<string, string>;
  readonly body: string | null;
  readonly credentials: RequestCredentials | undefined;
}

export type Handler = (call: Call) => Response | Promise<Response>;

export function json(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

export const ME = { actor_id: "alice", role: "reviewer", read_only: false, expires_in_s: 900, authenticated: true } as const;
export const AGENT = { actor_id: "claude", role: "agent", read_only: true, expires_in_s: 900, authenticated: true } as const;
/** What `GET /api/me` answers without a session (ADR-0072): the anonymous viewer, read-only, no role. */
export const ANONYMOUS = {
  actor_id: "(anonymous)",
  role: null,
  read_only: true,
  expires_in_s: 0,
  authenticated: false,
} as const;
export const HEALTH = {
  service: "mlops-factory-console",
  status: "ok",
  schema_version: "factory.console.health/v1",
} as const;
export const CSRF = { csrf: "c".repeat(43), header: "X-CSRF-Token" } as const;

/** A fetch that routes by `METHOD /path` and records every call; an unscripted call is a test failure. */
export function scriptedFetch(routes: Record<string, Handler>): { fetch: FetchLike; calls: Call[] } {
  const calls: Call[] = [];
  const fetchLike: FetchLike = async (input, init) => {
    const headers = (init?.headers ?? {}) as Record<string, string>;
    const call: Call = {
      url: input,
      method: init?.method ?? "GET",
      headers,
      body: typeof init?.body === "string" ? init.body : null,
      credentials: init?.credentials,
    };
    calls.push(call);
    // an exact `METHOD url?query` entry wins; otherwise the entry for the path without its query string
    const handler = routes[`${call.method} ${call.url}`] ?? routes[`${call.method} ${call.url.split("?")[0] ?? ""}`];
    if (handler === undefined) throw new Error(`unscripted call: ${call.method} ${call.url}`);
    return handler(call);
  };
  return { fetch: fetchLike, calls };
}

/** An hour: tests that do not test polling must never see a refresh happen by itself. */
export const QUIET_POLLING: PollingConfig = { defaultMs: 3_600_000, killSwitchMs: 3_600_000 };

export function renderApp(api: ApiClient, path = "/", polling: PollingConfig = QUIET_POLLING) {
  const queryClient = createQueryClient();
  const rendered = render(
    <Root
      api={api}
      polling={polling}
      queryClient={queryClient}
      router={
        <MemoryRouter initialEntries={[path]}>
          <App />
          <LocationProbe />
        </MemoryRouter>
      }
    />,
  );
  return { queryClient, ...rendered };
}

/** Shows the address (path and query) the router is at, so a test can read what a control changed. */
export function LocationProbe() {
  const location = useLocation();
  return <span data-testid="location">{`${location.pathname}${location.search}`}</span>;
}

/** Render one component or view inside the providers (API client, query client, memory router, polling). */
export function renderUi(
  ui: ReactNode,
  options: { api?: ApiClient; path?: string; polling?: PollingConfig } = {},
) {
  const queryClient = createQueryClient();
  const api = options.api ?? createApiClient(scriptedFetch({}).fetch);
  const rendered = render(
    <Root
      api={api}
      polling={options.polling ?? QUIET_POLLING}
      queryClient={queryClient}
      router={
        <MemoryRouter initialEntries={[options.path ?? "/"]}>
          {ui}
          <LocationProbe />
        </MemoryRouter>
      }
    />,
  );
  return { queryClient, ...rendered };
}

export { createApiClient };
