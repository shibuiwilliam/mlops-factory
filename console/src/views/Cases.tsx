import { useCases } from "../api/queries";
import { useT } from "../i18n/I18nProvider";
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

/** The name of this screen in the inventory of charts (`NOT_CHARTED`): a lookup key, not text. */
const SCREEN = "Cases";

/** The cases: contract versions, baseline and comparison models, and the current candidate of each. */
export function Cases() {
  const t = useT();
  const query = useCases();
  const data = query.data;
  return (
    <section aria-labelledby="cases-title">
      <Heading level={2} id="cases-title" term="screen.cases">
        {t("views.cases.title")}
      </Heading>
      {query.isPending ? <p role="status">{t("views.cases.loading")}</p> : null}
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
            {t("views.cases.scanned")}
            <InfoChip term="metric.scanned" /> <MeasureValue measure={data.scanned} />
          </p>
          {data.truncated ? (
            <p className="notice notice-warn" role="note" data-truncated="true">
              {t("views.cases.truncated")}
              {data.truncation_note === null || data.truncation_note === undefined ? null : (
                <span data-i18n-skip="true"> {data.truncation_note}</span>
              )}
            </p>
          ) : null}
          {data.items.length === 0 ? (
            <p className="none" data-empty="true">
              {t("views.cases.none")}
            </p>
          ) : null}
          <CasesChart items={data.items} />
          <NotChartedNote of={SCREEN} />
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
