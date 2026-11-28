import type { UseQueryResult } from "@tanstack/react-query";
import type { Row, Scope } from "../api/client";
import { ScopeNote } from "../scope/ScopeNote";
import { sentOf } from "../scope/sent";
import { useSelection } from "../scope/useScope";
import { Time } from "../format";
import { useT } from "../i18n/I18nProvider";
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
  const t = useT();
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
          {t("components.freshness.as_of")} <Time value={data.as_of ?? data.generated_at} />
        </span>{" "}
        ·{" "}
        <span>
          {t("components.freshness.generated")} <Time value={data.generated_at} />
        </span>{" "}
        ·{" "}
        <span>
          {t("components.freshness.fetched")} <Time value={fetchedAtSeconds(query)} missing={t("components.freshness.never")} />
        </span>
        {query.isFetching ? <span> · {t("components.freshness.refreshing")}</span> : null}
        {wholeRead ? (
          <span data-whole-read="true">
            {" "}
            · {t("components.freshness.whole_read")}
            <InfoChip term="concept.scope_whole_read" />
          </span>
        ) : null}
        {data.ledger !== undefined && !data.ledger.present ? <span> · {t("components.freshness.ledger_missing")}</span> : null}
        {data.replay_project === true ? <span> · {t("components.freshness.replay")}</span> : null}
      </p>
      {data.scope === undefined ? null : <ScopeNote scope={data.scope} sent={sent} />}
      {problems.length > 0 ? (
        <p className="notice notice-warn" role="note">
          {wholeRead ? <strong data-whole-read="true">{t("components.freshness.whole_read_strong")} </strong> : null}
          {t("components.freshness.problems", { problems: problems.map((p) => p.replaceAll("_", " ")).join(", ") })}
        </p>
      ) : null}
      {query.isError ? (
        <div role="alert" className="notice notice-stale">
          <strong>{t("components.freshness.stale")}</strong> {t("components.freshness.stale_lead")}{" "}
          <Time value={fetchedAtSeconds(query)} missing={t("components.freshness.never")} />
          {t("components.freshness.stale_tail")}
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
