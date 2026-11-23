import type { UseQueryResult } from "@tanstack/react-query";
import type { Row } from "../api/client";
import { ErrorPanel } from "./ErrorPanel";

export interface Stamped {
  readonly generated_at: string;
  readonly as_of?: string;
  readonly problems?: readonly string[];
  readonly ledger?: { readonly present: boolean };
  readonly replay_project?: boolean;
}

export function fetchedAt(query: { dataUpdatedAt: number }): string {
  return query.dataUpdatedAt === 0 ? "never" : new Date(query.dataUpdatedAt).toISOString();
}

/**
 * When the shown answer is from: the API's `as_of` (the read model's own time, when it has one) and
 * `generated_at`, and when this browser fetched it. If the last refresh failed, the answer is marked
 * STALE next to the failure: a success is never shown as current after a failure. What the dashboard
 * could not read (`problems`, a missing ledger) is listed, not hidden.
 */
export function FreshnessBar({
  query,
  data,
}: {
  query: Pick<UseQueryResult, "dataUpdatedAt" | "isError" | "error" | "isFetching" | "refetch">;
  data: Stamped;
}) {
  const problems = data.problems ?? [];
  return (
    <div className="freshness" data-stale={query.isError ? "true" : "false"}>
      <p>
        <span>as of {data.as_of ?? data.generated_at}</span> · <span>generated {data.generated_at}</span> ·{" "}
        <span>fetched {fetchedAt(query)}</span>
        {query.isFetching ? <span> · refreshing…</span> : null}
        {data.ledger !== undefined && !data.ledger.present ? <span> · ledger: not present</span> : null}
        {data.replay_project === true ? <span> · replay project (simulated data)</span> : null}
      </p>
      {problems.length > 0 ? (
        <p className="notice notice-warn" role="note">
          The read model could not read: {problems.map((p) => p.replaceAll("_", " ")).join(", ")}.
        </p>
      ) : null}
      {query.isError ? (
        <div role="alert" className="notice notice-stale">
          <strong>STALE: the last refresh failed.</strong> The values below are from {fetchedAt(query)}; they may
          have changed.
          <ErrorPanel
            error={query.error}
            onRetry={() => {
              void query.refetch();
            }}
          />
        </div>
      ) : null}
    </div>
  );
}

export type { Row };
