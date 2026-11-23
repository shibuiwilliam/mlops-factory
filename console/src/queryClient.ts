import { QueryCache, QueryClient } from "@tanstack/react-query";
import { isApiError } from "./api/errors";

export const ME_KEY = ["me"] as const;
export const READ_KEY = ["read"] as const;

/**
 * Forget every cached read answer and stop the ones in flight. What was read for one session (an actor's
 * rows) is never shown to the next: this runs when a session ends (any 401) and when a login succeeds,
 * before anything is rendered for the new session.
 */
export function dropReadQueries(client: QueryClient, keep?: object): void {
  const others = (q: object) => q !== keep;
  void client.cancelQueries({ queryKey: READ_KEY, predicate: others });
  client.removeQueries({ queryKey: READ_KEY, predicate: others });
}

/**
 * One query client for the console. No hidden retry (a failure is shown, with a button to try again),
 * no refetch on focus; a 401 from any query ends the screen's belief that a session is live: the read
 * answers are dropped (only while some answer is held, so a screen that still polls cannot loop) and the session
 * check asks again.
 */
export function createQueryClient(): QueryClient {
  const client: QueryClient = new QueryClient({
    queryCache: new QueryCache({
      onError: (error, query) => {
        if (!isApiError(error) || error.kind !== "unauthenticated") return;
        // only while some read answer is still held: after the drop a screen that still polls gets a
        // fresh, empty query and cannot make this run in a loop
        // (the query that failed stays, so its screen shows the 401 rather than going blank)
        const held = client.getQueryCache().findAll({ queryKey: READ_KEY });
        if (held.some((q) => q !== query && q.state.data !== undefined)) dropReadQueries(client, query);
        if (query.queryKey[0] !== ME_KEY[0]) void client.invalidateQueries({ queryKey: ME_KEY });
      },
    }),
    defaultOptions: {
      queries: { retry: false, refetchOnWindowFocus: false, staleTime: 5_000, gcTime: 60_000 },
      mutations: { retry: false },
    },
  });
  return client;
}
