import { useExperiments, useOperations, usePermits, useReleases } from "../api/queries";
import { ErrorPanel } from "../components/ErrorPanel";
import { FreshnessBar } from "../components/FreshnessBar";
import { PagedRowsPanel } from "../components/PagedRowsPanel";
import { RowsTable } from "../components/RowsTable";
import { SourcesPanel } from "../components/SourcesPanel";
import { UnreadablePanel } from "../components/UnreadablePanel";
import { usePageState } from "../components/usePage";

/**
 * Release and deployment: the route of each case (Blue/Green slots, route generation), operations in
 * progress, release records, deploy/rollback operations, permits (with their status, `unknown` included)
 * and A/B experiments. Each list has its own page (`rel_`, `op_`, `pm_`, `ex_` in the address).
 */
export function Releases() {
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
      <h2 id="release-title">Release and deployment</h2>
      {releases.isPending ? <p role="status">Loading the releases…</p> : null}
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
            <h3 id="release-routes">Routes: Blue/Green slots and route generation</h3>
            {data.routes.length === 0 ? (
              <p className="none" data-empty="true">
                The API listed no route.
              </p>
            ) : (
              <RowsTable caption="Routes of each case" rows={data.routes} />
            )}
          </section>
          <section aria-labelledby="release-active" className="panel">
            <h3 id="release-active">Operations in progress</h3>
            {data.operations_active === null ? (
              <UnreadablePanel what="active operations" reason={data.operations_active_total} />
            ) : data.operations_active.length === 0 ? (
              <p className="none" data-empty="true">
                No release operation is in progress.
              </p>
            ) : (
              <RowsTable caption="Operations in progress" rows={data.operations_active} />
            )}
          </section>
          <PagedRowsPanel
            id="release-records"
            title="Release records"
            query={releases}
            page={relPage}
            showFreshness={false}
          />
        </>
      )}
      <PagedRowsPanel id="release-operations" title="Deploy and rollback operations" query={operations} page={opPage} />
      <PagedRowsPanel
        id="release-permits"
        title="Permits"
        query={permits}
        page={pmPage}
        note="A permit whose status cannot be told is shown as unknown, not as valid."
      />
      <PagedRowsPanel id="release-experiments" title="A/B experiments" query={experiments} page={exPage} />
      {data === undefined ? null : <SourcesPanel sources={data.sources} />}
    </section>
  );
}
