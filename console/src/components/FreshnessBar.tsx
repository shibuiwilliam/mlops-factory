import type { UseQueryResult } from "@tanstack/react-query";
import type { Row, Scope } from "../api/client";
import { ScopeNote } from "../scope/ScopeNote";
import { sentOf } from "../scope/sent";
import { useSelection } from "../scope/useScope";
import { Time } from "../format";
import { ErrorPanel } from "./ErrorPanel";
import { InfoChip } from "./InfoChip";

export interface Stamped {
  readonly generated_at: string;
  readonly as_of?: string;
  readonly problems?: readonly string[];
  readonly ledger?: { readonly present: boolean };
  readonly replay_project?: boolean;
  /** What the Project and Model did to this answer (Y15): shown next to the answer, from what the backend applied. */
  readonly scope?: Scope;
}

/** When this browser fetched the answer, in epoch seconds (the unit `Time` reads), or null before the first fetch. */
export function fetchedAtSeconds(query: { dataUpdatedAt: number }): number | null {
  return query.dataUpdatedAt === 0 ? null : query.dataUpdatedAt / 1000;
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
  const selection = useSelection();
  const sent = sentOf(data);
  // the header of a dashboard answer (ledger, problems, replay) describes the one read of the whole project, never a Project
  const wholeRead = data.ledger !== undefined && (sent ?? selection).project !== undefined;
  return (
    <div className="freshness" data-stale={query.isError ? "true" : "false"}>
      <p>
        <InfoChip term="concept.freshness" />{" "}
        <span>
          as of <Time value={data.as_of ?? data.generated_at} />
        </span>{" "}
        ·{" "}
        <span>
          generated <Time value={data.generated_at} />
        </span>{" "}
        ·{" "}
        <span>
          fetched <Time value={fetchedAtSeconds(query)} missing="never" />
        </span>
        {query.isFetching ? <span> · refreshing…</span> : null}
        {wholeRead ? (
          <span data-whole-read="true">
            {" "}
            · whole read, not filtered by Project
            <InfoChip term="concept.scope_whole_read" />
          </span>
        ) : null}
        {data.ledger !== undefined && !data.ledger.present ? <span> · ledger: not present</span> : null}
        {data.replay_project === true ? <span> · replay project (simulated data)</span> : null}
      </p>
      {data.scope === undefined ? null : <ScopeNote scope={data.scope} sent={sent} />}
      {problems.length > 0 ? (
        <p className="notice notice-warn" role="note">
          {wholeRead ? <strong data-whole-read="true">Whole read, not filtered by Project. </strong> : null}
          The read model could not read: {problems.map((p) => p.replaceAll("_", " ")).join(", ")}.
        </p>
      ) : null}
      {query.isError ? (
        <div role="alert" className="notice notice-stale">
          <strong>STALE: the last refresh failed.</strong> The values below are from <Time value={fetchedAtSeconds(query)} missing="never" />; they may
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
