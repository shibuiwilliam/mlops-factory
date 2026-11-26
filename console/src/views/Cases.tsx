import { useCases } from "../api/queries";
import { ErrorPanel } from "../components/ErrorPanel";
import { CaseFacts, ContractsTable } from "../components/CaseParts";
import { FreshnessBar } from "../components/FreshnessBar";
import { MeasureValue } from "../components/MeasureValue";
import { SourcesPanel } from "../components/SourcesPanel";
import { Heading } from "../components/Heading";
import { InfoChip } from "../components/InfoChip";
import { ResourceLink } from "../links/ResourceLink";
import { CasesChart } from "../charts/placed/CasesChart";
import { NotChartedNote } from "../charts/placed/common";

/** The cases: contract versions, baseline and comparison models, and the current candidate of each. */
export function Cases() {
  const query = useCases();
  const data = query.data;
  return (
    <section aria-labelledby="cases-title">
      <Heading level={2} id="cases-title" term="screen.cases">
        Cases
      </Heading>
      {query.isPending ? <p role="status">Loading the cases…</p> : null}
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
          <FreshnessBar query={query} data={data} />
          <p>
            Candidate files scanned:
            <InfoChip term="metric.scanned" /> <MeasureValue measure={data.scanned} />
          </p>
          {data.truncated ? (
            <p className="notice notice-warn" role="note" data-truncated="true">
              Truncated: not every candidate file was read, so counts and newest candidates may be incomplete.
              {data.truncation_note === null || data.truncation_note === undefined
                ? null
                : ` ${data.truncation_note}`}
            </p>
          ) : null}
          {data.items.length === 0 ? (
            <p className="none" data-empty="true">
              The API listed no case.
            </p>
          ) : null}
          <CasesChart items={data.items} />
          <NotChartedNote of="Cases" />
          {data.items.map((item) => (
            <article key={item.case} aria-labelledby={`case-${item.case}`} className="panel" data-case={item.case}>
              <Heading level={3} id={`case-${item.case}`} term="concept.case">
                <ResourceLink kind="case" id={item.case} />
              </Heading>
              <CaseFacts item={item} />
              <ContractsTable item={item} />
            </article>
          ))}
          <SourcesPanel sources={data.sources} />
        </>
      )}
    </section>
  );
}
