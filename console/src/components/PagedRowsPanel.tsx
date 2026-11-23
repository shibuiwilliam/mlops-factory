import type { UseQueryResult } from "@tanstack/react-query";
import type { Measure, Row, SourceItem } from "../api/client";
import { ErrorPanel } from "./ErrorPanel";
import { FreshnessBar, type Stamped } from "./FreshnessBar";
import { MeasureValue } from "./MeasureValue";
import { Pager } from "./Pager";
import { RowsTable } from "./RowsTable";
import { SourcesPanel } from "./SourcesPanel";
import { UnreadablePanel } from "./UnreadablePanel";
import { measuredNumber } from "./measure";
import type { PageState } from "./usePage";

/** What every paged answer of the read API has (some also have `refused`, some a nullable `items`). */
export interface PageLike extends Stamped {
  readonly items: readonly Row[] | null;
  readonly total: Measure;
  readonly offset: number;
  readonly limit: number;
  readonly max_limit: number;
  readonly refused?: Measure;
  readonly sources: readonly SourceItem[];
}

/**
 * One paged list of rows with every state the API can give it: loading, a failure (named, with retry), an
 * unreadable list (not an empty table), refused rows (counted and listed), an empty page (said in words),
 * the pager, and when the answer is from (marked STALE after a failed refresh).
 */
export function PagedRowsPanel<T extends PageLike>({
  id,
  title,
  query,
  page,
  note,
  showFreshness = true,
}: {
  id: string;
  title: string;
  query: UseQueryResult<T>;
  page: PageState;
  note?: string;
  /** false when the screen already shows the freshness of this same query above */
  showFreshness?: boolean;
}) {
  const data = query.data;
  return (
    <section aria-labelledby={`${id}-title`} className="panel" data-panel={id}>
      <h3 id={`${id}-title`}>{title}</h3>
      {note === undefined ? null : <p className="hint">{note}</p>}
      {page.invalid === null ? null : (
        <p className="notice notice-warn" role="note" data-invalid-page="true">
          {page.invalid}
        </p>
      )}
      {query.isPending ? <p role="status">Loading {title}…</p> : null}
      {query.isError && data === undefined ? (
        <ErrorPanel
          error={query.error}
          onRetry={() => {
            void query.refetch();
          }}
        />
      ) : null}
      {data === undefined ? null : (
        <>
          {showFreshness ? <FreshnessBar query={query} data={data} /> : null}
          {data.refused === undefined ? null : (
            <p
              className={(measuredNumber(data.refused) ?? 0) > 0 ? "notice notice-warn" : undefined}
              data-refused-count="true"
            >
              Refused rows on this page: <MeasureValue measure={data.refused} />
              {(measuredNumber(data.refused) ?? 0) > 0
                ? " (stored rows that cannot be verified or read; they are listed as refused rows)"
                : null}
            </p>
          )}
          {data.items === null ? (
            <UnreadablePanel what={title} reason={data.total} />
          ) : data.items.length === 0 ? (
            <p className="none" data-empty="true">
              No rows on this page.
            </p>
          ) : (
            <RowsTable caption={title} rows={data.items} />
          )}
          <Pager
            title={title}
            total={data.total}
            page={page}
            maxLimit={data.max_limit}
            count={data.items === null ? null : data.items.length}
          />
          <SourcesPanel sources={data.sources} />
        </>
      )}
    </section>
  );
}
