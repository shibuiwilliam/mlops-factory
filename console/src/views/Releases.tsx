import { useExperiments, useOperations, usePermits, useReleases } from "../api/queries";
import { ErrorPanel } from "../components/ErrorPanel";
import { FreshnessBar } from "../components/FreshnessBar";
import { PagedRowsPanel } from "../components/PagedRowsPanel";
import { RowsTable } from "../components/RowsTable";
import { SourcesPanel } from "../components/SourcesPanel";
import { UnreadablePanel } from "../components/UnreadablePanel";
import { usePageState } from "../components/usePage";
import { Heading } from "../components/Heading";
import { RouteDiagrams } from "../charts/placed/Routes";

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
      <Heading level={2} id="release-title" term="screen.release">
        Release and deployment
      </Heading>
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
            <Heading level={3} id="release-routes" term="concept.routes">
              Routes: Blue/Green slots and route generation
            </Heading>
            {data.routes.length === 0 ? (
              <p className="none" data-empty="true">
                The API listed no route.
              </p>
            ) : (
              <RowsTable caption="Routes of each case" rows={data.routes} />
            )}
            <RouteDiagrams rows={data.routes} scope={data.scope} />
          </section>
          <section aria-labelledby="release-active" className="panel">
            <Heading level={3} id="release-active" term="concept.release_operations_in_progress">
              Operations in progress
            </Heading>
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
            term="concept.release_record"
            title="Release records"
            query={releases}
            page={relPage}
            showFreshness={false}
          />
        </>
      )}
      <PagedRowsPanel id="release-operations" term="concept.deploy_rollback" title="Deploy and rollback operations" query={operations} page={opPage} />
      <PagedRowsPanel
        id="release-permits"
        term="concept.permit"
        title="Permits"
        query={permits}
        page={pmPage}
        note="A permit whose status cannot be told is shown as unknown, not as valid."
      />
      <PagedRowsPanel id="release-experiments" term="concept.ab_experiment" title="A/B experiments" query={experiments} page={exPage} />
      {data === undefined ? null : <SourcesPanel sources={data.sources} />}
    </section>
  );
}
