/** Test helpers: a scripted fetch (no network) and a render of the app inside a memory router. */
import { act, fireEvent, render, within } from "@testing-library/react";
import type { ReactNode } from "react";
import { MemoryRouter, useLocation } from "react-router";
import { App } from "./App";
import { createApiClient, type ApiClient, type FetchLike } from "./api/client";
import { I18nProvider } from "./i18n/I18nProvider";
import type { Locale } from "./i18n/locale";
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

/** `GET /api/me` when the console resolved an operating actor with `--as alice` (ADR-0073). */
export const ME = {
  actor_id: "alice",
  role: "reviewer",
  read_only: false,
  can_operate: true,
  auto_selected: false,
  reason: null,
  remedies: [],
} as const;
/** The same, when the console chose the actor itself (the one registered human actor). */
export const ME_AUTO = { ...ME, auto_selected: true } as const;
/** `GET /api/me` when the console resolved nobody: read-only, with the reason and the commands that fix it. */
export const NO_ACTOR = {
  actor_id: null,
  role: null,
  read_only: true,
  can_operate: false,
  auto_selected: false,
  reason: "no_actor_registered",
  remedies: ["factory permit actor-add", "factory console serve --as <actor-id>"],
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

/**
 * Let what is already scheduled run. A mutation starts its call in a microtask, so "nothing was sent" is only a fact
 * after this: asserting it right after a click would pass for a button that does send.
 */
export async function settle(ms = 30): Promise<void> {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, ms));
  });
}

/**
 * Press the action button of a confirmation step. The button is disabled for a moment after the step opens
 * (`CONFIRM_DELAY_MS`, so a double-click cannot pass through it): this waits until it is armed, then presses it.
 */
export async function pressAction(scope: HTMLElement, name: string): Promise<void> {
  fireEvent.click(await within(scope).findByRole("button", { name }));
}

/** An hour: tests that do not test polling must never see a refresh happen by itself. */
export const QUIET_POLLING: PollingConfig = { defaultMs: 3_600_000, killSwitchMs: 3_600_000 };

/** The browser's language list in tests: English, whatever machine runs them (a test of the default sets its own). */
export const TEST_LANGUAGES: readonly string[] = ["en-US"];

/**
 * The language of a render: `locale` is the language when the address has no `lang`, and a `?lang=` in the path wins
 * over it (as it does in the application). English unless a test asks for another.
 */
function Language({ locale, children }: { locale?: Locale | undefined; children: ReactNode }) {
  return (
    <I18nProvider fallback={locale} languages={TEST_LANGUAGES}>
      {children}
    </I18nProvider>
  );
}

export function renderApp(
  api: ApiClient,
  path = "/",
  polling: PollingConfig = QUIET_POLLING,
  options: { locale?: Locale } = {},
) {
  const queryClient = createQueryClient();
  const rendered = render(
    <Root
      api={api}
      polling={polling}
      queryClient={queryClient}
      router={
        <MemoryRouter initialEntries={[path]}>
          <Language locale={options.locale}>
            <App />
            <LocationProbe />
          </Language>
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
  options: { api?: ApiClient; path?: string; polling?: PollingConfig; locale?: Locale } = {},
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
          <Language locale={options.locale}>
            {ui}
            <LocationProbe />
          </Language>
        </MemoryRouter>
      }
    />,
  );
  return { queryClient, ...rendered };
}

export { createApiClient };
