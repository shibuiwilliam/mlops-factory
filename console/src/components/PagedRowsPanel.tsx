import type { ReactNode } from "react";
import type { UseQueryResult } from "@tanstack/react-query";
import type { Measure, Row, Scope, SourceItem } from "../api/client";
import type { TermId } from "../glossary";
import { useT } from "../i18n/I18nProvider";
import { ErrorPanel } from "./ErrorPanel";
import { Heading } from "./Heading";
import { InfoChip } from "./InfoChip";
import { FreshnessBar, type Stamped } from "./FreshnessBar";
import { MeasureValue } from "./MeasureValue";
import { Pager } from "./Pager";
import { RowsTable } from "./RowsTable";
import { EmptyUnknown, selectionCut } from "./SelectionUnknown";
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
  readonly scope?: Scope;
}

/**
 * One paged list of rows with every state the API can give it: loading, a failure (named, with retry), an
 * unreadable list (not an empty table), refused rows (counted and listed), an empty page (said in words),
 * the pager, and when the answer is from (marked STALE after a failed refresh).
 */
export function PagedRowsPanel<T extends PageLike>({
  id,
  title,
  term,
  query,
  page,
  note,
  showFreshness = true,
  chart,
}: {
  id: string;
  title: string;
  /** The glossary entry of what the list is (the chip next to its heading). */
  term: TermId;
  query: UseQueryResult<T>;
  page: PageState;
  note?: string;
  /** false when the screen already shows the freshness of this same query above */
  showFreshness?: boolean;
  /** A chart of the rows of THIS page, drawn from the answer the list shows, inside the panel: under its freshness (and STALE) marker. */
  chart?: (data: T) => ReactNode;
}) {
  const t = useT();
  const data = query.data;
  return (
    <section aria-labelledby={`${id}-title`} className="panel" data-panel={id}>
      <Heading level={3} id={`${id}-title`} term={term}>
        {title}
      </Heading>
      {note === undefined ? null : <p className="hint">{note}</p>}
      {page.invalid === null ? null : (
        <p className="notice notice-warn" role="note" data-invalid-page="true">
          {page.invalid}
        </p>
      )}
      {query.isPending ? <p role="status">{t("components.paged.loading", { title })}</p> : null}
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
              {t("components.paged.refused")}
              <InfoChip term="metric.refused" /> <MeasureValue measure={data.refused} />
              {(measuredNumber(data.refused) ?? 0) > 0
                ? t("components.paged.refused_note")
                : null}
            </p>
          )}
          {chart === undefined || data.items === null ? null : chart(data)}
          {data.items === null ? (
            <UnreadablePanel what={title} reason={data.total} />
          ) : data.items.length > 0 ? (
            <RowsTable caption={title} rows={data.items} />
          ) : selectionCut(data.scope) && measuredNumber(data.total) === null ? (
            <EmptyUnknown total={data.total} />
          ) : (
            <p className="none" data-empty="true">
              {t("components.paged.no_rows")}
            </p>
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
