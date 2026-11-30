import { useExperiments, useOperations, usePermits, useReleases } from "../api/queries";
import { useT } from "../i18n/I18nProvider";
import { ErrorPanel } from "../components/ErrorPanel";
import { FreshnessBar } from "../components/FreshnessBar";
import { PagedRowsPanel } from "../components/PagedRowsPanel";
import { RowsTable } from "../components/RowsTable";
import { EmptyUnknown, selectionCut } from "../components/SelectionUnknown";
import { SourcesPanel } from "../components/SourcesPanel";
import { UnreadablePanel } from "../components/UnreadablePanel";
import { measuredNumber } from "../components/measure";
import { usePageState } from "../components/usePage";
import { Heading } from "../components/Heading";
import { RouteDiagrams } from "../charts/placed/Routes";

/**
 * Release and deployment: the route of each case (Blue/Green slots, route generation), operations in
 * progress, release records, deploy/rollback operations, permits (with their status, `unknown` included)
 * and A/B experiments. Each list has its own page (`rel_`, `op_`, `pm_`, `ex_` in the address).
 */
export function Releases() {
  const t = useT();
  const relPage = usePageState("rel_");
  const opPage = usePageState("op_");
  const pmPage = usePageState("pm_");
  const exPage = usePageState("ex_");
  const releases = useReleases({ limit: relPage.limit, offset: relPage.offset });
  const operations = useOperations({ limit: opPage.limit, offset: opPage.offset });
  const permits = usePermits({ limit: pmPage.limit, offset: pmPage.offset });
  const experiments = useExperiments({ limit: exPage.limit, offset: exPage.offset });
  const data = releases.data;
  return (
    <section aria-labelledby="release-title">
      <Heading level={2} id="release-title" term="screen.release">
        {t("views.releases.title")}
      </Heading>
      {releases.isPending ? <p role="status">{t("views.releases.loading")}</p> : null}
      {releases.isError && data === undefined ? (
        <ErrorPanel
          error={releases.error}
          onRetry={() => {
            void releases.refetch();
          }}
        />
      ) : null}
      {data === undefined ? null : (
        <>
          <FreshnessBar query={releases} data={data} />
          <section aria-labelledby="release-routes" className="panel">
            <Heading level={3} id="release-routes" term="concept.routes">
              {t("views.releases.routes_title")}
            </Heading>
            {data.routes.length === 0 ? (
              selectionCut(data.scope) ? (
                <EmptyUnknown />
              ) : (
                <p className="none" data-empty="true">
                  {t("views.releases.routes_none")}
                </p>
              )
            ) : (
              <RowsTable caption={t("views.releases.routes_caption")} rows={data.routes} />
            )}
            <RouteDiagrams rows={data.routes} scope={data.scope} />
          </section>
          <section aria-labelledby="release-active" className="panel">
            <Heading level={3} id="release-active" term="concept.release_operations_in_progress">
              {t("views.releases.active_title")}
            </Heading>
            {data.operations_active === null ? (
              <UnreadablePanel what={t("views.releases.active_unreadable_what")} reason={data.operations_active_total} />
            ) : data.operations_active.length > 0 ? (
              <RowsTable caption={t("views.releases.active_caption")} rows={data.operations_active} />
            ) : measuredNumber(data.operations_active_total) !== null ? (
              <p className="none" data-empty="true">
                {t("views.releases.active_none")}
              </p>
            ) : (
              <EmptyUnknown total={data.operations_active_total} />
            )}
          </section>
          <PagedRowsPanel
            id="release-records"
            term="concept.release_record"
            title={t("views.releases.records")}
            query={releases}
            page={relPage}
            showFreshness={false}
          />
        </>
      )}
      <PagedRowsPanel
        id="release-operations"
        term="concept.deploy_rollback"
        title={t("views.releases.operations")}
        query={operations}
        page={opPage}
      />
      <PagedRowsPanel
        id="release-permits"
        term="concept.permit"
        title={t("views.releases.permits")}
        query={permits}
        page={pmPage}
        note={t("views.releases.permits_note")}
      />
      <PagedRowsPanel
        id="release-experiments"
        term="concept.ab_experiment"
        title={t("views.releases.experiments")}
        query={experiments}
        page={exPage}
      />
      {data === undefined ? null : <SourcesPanel sources={data.sources} />}
    </section>
  );
}
