import { QueryClient } from "@tanstack/react-query";

export const ME_KEY = ["me"] as const;
export const READ_KEY = ["read"] as const;

/**
 * One query client for the console. No hidden retry (a failure is shown, with a button to try again), no refetch
 * on focus. There is no session to end (ADR-0073), so no failure empties the cache: every read answer is shown with
 * its age (`FreshnessBar`), and a failed refresh keeps the last answer marked stale.
 */
export function createQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: { retry: false, refetchOnWindowFocus: false, staleTime: 5_000, gcTime: 60_000 },
      mutations: { retry: false },
    },
  });
}
