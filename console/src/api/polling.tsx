/**
 * Polling (design 17 section 2: "a fixed polling interval; no WebSocket"). The backend sends no ETag
 * (checked in Y04: no `ETag` header and no `If-None-Match` handling exists in `mlops_factory.console`),
 * and the client sends `cache: "no-store"`, so no conditional request is made and none is invented here.
 *
 * Every polled query refetches on a TanStack Query `refetchInterval`: 5 s by default, 2 s for the kill
 * switch, slowing down after consecutive failures (`backoffMs`) and back to the base after a success. `refetchIntervalInBackground` is false, so a hidden tab (Page Visibility API) polls nothing;
 * the query refetches as soon as the tab is visible again.
 */
import { useQuery, type UseQueryResult } from "@tanstack/react-query";
import { createContext, useContext } from "react";
import { ApiError } from "./errors";

export const DEFAULT_POLL_MS = 5_000;
export const KILL_SWITCH_POLL_MS = 2_000;

export interface PollingConfig {
  readonly defaultMs: number;
  readonly killSwitchMs: number;
}

const PollingContext = createContext<PollingConfig>({
  defaultMs: DEFAULT_POLL_MS,
  killSwitchMs: KILL_SWITCH_POLL_MS,
});

/** Tests give short intervals; the application uses the defaults above. */
export const PollingProvider = PollingContext.Provider;

export function usePollingConfig(): PollingConfig {
  return useContext(PollingContext);
}

/** The kill switch is never polled slower than this, however often it fails. */
export const KILL_SWITCH_MAX_MS = 5_000;
/** Other reads slow down to at most this after repeated failures. */
export const BACKOFF_CAP_MS = 30_000;
const BACKOFF_FACTORS = [1, 2, 6] as const; // 5 s -> 10 s -> 30 s

/**
 * The interval after `failures` failures in a row (it is 0 after a success). The default reads go
 * 5 s, 10 s, then 30 s (cap); the kill switch goes 2 s, 4 s, then 5 s (cap).
 */
export function backoffMs(baseMs: number, failures: number, speed: "default" | "killSwitch"): number {
  const factor = BACKOFF_FACTORS[Math.min(Math.max(failures, 0), BACKOFF_FACTORS.length - 1)] ?? 1;
  const cap = speed === "killSwitch" ? Math.max(baseMs, KILL_SWITCH_MAX_MS) : Math.max(baseMs, BACKOFF_CAP_MS);
  return Math.min(baseMs * factor, cap);
}

/** The `errorUpdateCount` a query had at its last success (TanStack resets `fetchFailureCount` on every fetch). */
export interface PolledQuery {
  readonly state: { readonly status: string; readonly errorUpdateCount: number };
}

const errorsAtSuccess = new WeakMap<PolledQuery, number>();

/**
 * How many fetches of this query failed in a row since its last success (0 after a success). It is read
 * after every update of the query, so the baseline is recorded when the query is in the success state.
 */
export function consecutiveFailures(query: PolledQuery): number {
  if (query.state.status === "success") errorsAtSuccess.set(query, query.state.errorUpdateCount);
  return Math.max(0, query.state.errorUpdateCount - (errorsAtSuccess.get(query) ?? 0));
}

/** A read query that is refreshed on an interval and while the tab is visible. */
export function usePolled<T>(
  key: readonly unknown[],
  fetcher: () => Promise<T>,
  speed: "default" | "killSwitch" = "default",
): UseQueryResult<T, ApiError | Error> {
  const config = usePollingConfig();
  return useQuery<T, ApiError | Error>({
    queryKey: ["read", ...key],
    queryFn: fetcher,
    // the interval is re-read after every fetch: it grows while the reads fail and returns to the base on success
    refetchInterval: (query) =>
      backoffMs(
        speed === "killSwitch" ? config.killSwitchMs : config.defaultMs,
        consecutiveFailures(query),
        speed,
      ),
    refetchIntervalInBackground: false,
    refetchOnWindowFocus: "always",
    staleTime: 0,
  });
}
