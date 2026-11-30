import { useCandidates } from "../api/queries";
import { useT } from "../i18n/I18nProvider";
import { BackendValue, CaseAndModel, IntegrityText } from "../components/CandidateFacts";
import { CASE_NAMES } from "../components/CaseList";
import { ErrorPanel } from "../components/ErrorPanel";
import { FreshnessBar } from "../components/FreshnessBar";
import { MeasureValue } from "../components/MeasureValue";
import { measuredNumber, providedText } from "../components/measure";
import { EmptyUnknown } from "../components/SelectionUnknown";
import { Pager } from "../components/Pager";
import { SourcesPanel } from "../components/SourcesPanel";
import { usePageState } from "../components/usePage";
import { Heading } from "../components/Heading";
import { useCaseFilter } from "../scope/useScope";
import { ResourceLink } from "../links/ResourceLink";
import { Col } from "../components/Col";
import { InfoChip, LegendScope } from "../components/InfoChip";
import { NotChartedNote } from "../charts/placed/common";

/** The name of this screen in the inventory of charts (`NOT_CHARTED`): a lookup key, not text. */
const SCREEN = "Candidates";

/** Frozen candidates, newest first as the API orders them: a page, with a case filter. */
export function Candidates() {
  const t = useT();
  const page = usePageState();
  const { value: caseFilter, set: setCaseFilter, locked: caseLocked, forQuery: caseForQuery } = useCaseFilter();
  const query = useCandidates({ limit: page.limit, offset: page.offset, case: caseForQuery });
  const data = query.data;
  return (
    <section aria-labelledby="models-title">
      <Heading level={2} id="models-title" term="screen.models">
        {t("views.candidates.title")}
      </Heading>
      <label>
        {t("views.candidates.case")}{" "}
        <select
          value={caseFilter ?? ""}
          disabled={caseLocked}
          onChange={(event) => {
            const picked = CASE_NAMES.find((c) => c === event.target.value);
            setCaseFilter(picked);
          }}
        >
          <option value="">{t("views.candidates.all_cases")}</option>
          {CASE_NAMES.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
      </label>
      <InfoChip term="control.case_filter" />
      {page.invalid === null ? null : (
        <p className="notice notice-warn" role="note" data-invalid-page="true">
          {page.invalid}
        </p>
      )}
      {query.isPending ? <p role="status">{t("views.candidates.loading")}</p> : null}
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
            {t("views.candidates.scanned")}
            <InfoChip term="metric.scanned" /> <MeasureValue measure={data.scanned} />
          </p>
          {data.truncated ? (
            <p className="notice notice-warn" role="note" data-truncated="true">
              {t("views.candidates.truncated")}
              {data.truncation_note === null || data.truncation_note === undefined ? null : (
                <span data-i18n-skip="true"> {data.truncation_note}</span>
              )}
            </p>
          ) : null}
          {data.items.length === 0 ? (
            // none: a measured size, or no candidate store at all (`not_recorded`); any other unmeasured size is not "none"
            measuredNumber(data.total) !== null || data.total.reason === "not_recorded" ? (
              <p className="none" data-empty="true">
                {t("views.candidates.none")}
              </p>
            ) : (
              <EmptyUnknown total={data.total} />
            )
          ) : (
            <LegendScope>
              <table className="rows">
                <caption>{t("views.candidates.caption")}</caption>
                <thead>
                  <tr>
                    <Col term="concept.candidate">{t("views.candidates.col_candidate")}</Col>
                    <Col term="field.case_and_model">{t("views.candidates.col_case_and_model")}</Col>
                    <Col term="field.registry">{t("views.candidates.col_registry")}</Col>
                    <Col term="metric.inference_backend">{t("views.candidates.col_backend")}</Col>
                    <Col term="metric.model_card">{t("views.candidates.col_model_card")}</Col>
                    <Col term="metric.explanation_status">{t("views.candidates.col_explanation")}</Col>
                    <Col term="field.integrity">{t("views.candidates.col_integrity")}</Col>
                  </tr>
                </thead>
                <tbody>
                  {data.items.map((item) => (
                    <tr key={item.candidate} data-integrity={item.integrity}>
                      <th scope="row">
                        <ResourceLink kind="candidate" id={item.candidate} />
                      </th>
                      <td>
                        {t("views.candidates.cell_case")} <CaseAndModel item={item} part="case" />{" "}
                        {t("views.candidates.cell_model")} <CaseAndModel item={item} part="model" />{" "}
                        {t("views.candidates.cell_schema")} {providedText(item.schema_version, t)}
                      </td>
                      <td>
                        <MeasureValue measure={item.registry_model} showMetric />
                        <br />
                        <MeasureValue measure={item.registry_version} showMetric />
                      </td>
                      <td>
                        <BackendValue item={item} />
                      </td>
                      <td>
                        <MeasureValue measure={item.model_card} />
                      </td>
                      <td>
                        <MeasureValue measure={item.explanation} />
                        <br />
                        <MeasureValue measure={item.explanation_reports} showMetric />
                      </td>
                      <td>
                        <IntegrityText item={item} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </LegendScope>
          )}
          <NotChartedNote of={SCREEN} />
          <Pager
            title={t("views.candidates.pager")}
            total={data.total}
            page={page}
            maxLimit={data.max_limit}
            count={data.items.length}
          />
          <SourcesPanel sources={data.sources} />
        </>
      )}
    </section>
  );
}
