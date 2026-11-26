import { useCandidates } from "../api/queries";
import { BackendValue, CaseAndModel, IntegrityText } from "../components/CandidateFacts";
import { CASE_NAMES } from "../components/CaseList";
import { ErrorPanel } from "../components/ErrorPanel";
import { FreshnessBar } from "../components/FreshnessBar";
import { MeasureValue } from "../components/MeasureValue";
import { providedText } from "../components/measure";
import { Pager } from "../components/Pager";
import { SourcesPanel } from "../components/SourcesPanel";
import { usePageState } from "../components/usePage";
import { Heading } from "../components/Heading";
import { useCaseFilter } from "../scope/useScope";
import { ResourceLink } from "../links/ResourceLink";
import { Col } from "../components/Col";
import { InfoChip, LegendScope } from "../components/InfoChip";
import { NotChartedNote } from "../charts/placed/common";

/** Frozen candidates, newest first as the API orders them: a page, with a case filter. */
export function Candidates() {
  const page = usePageState();
  const { value: caseFilter, set: setCaseFilter, locked: caseLocked, forQuery: caseForQuery } = useCaseFilter();
  const query = useCandidates({ limit: page.limit, offset: page.offset, case: caseForQuery });
  const data = query.data;
  return (
    <section aria-labelledby="models-title">
      <Heading level={2} id="models-title" term="screen.models">
        Models and candidates
      </Heading>
      <label>
        Case{" "}
        <select
          value={caseFilter ?? ""}
          disabled={caseLocked}
          onChange={(event) => {
            const picked = CASE_NAMES.find((c) => c === event.target.value);
            setCaseFilter(picked);
          }}
        >
          <option value="">all cases</option>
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
      {query.isPending ? <p role="status">Loading the candidates…</p> : null}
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
              Truncated: not every candidate file was read, so this list may be incomplete.
              {data.truncation_note === null || data.truncation_note === undefined
                ? null
                : ` ${data.truncation_note}`}
            </p>
          ) : null}
          {data.items.length === 0 ? (
            <p className="none" data-empty="true">
              No candidates on this page.
            </p>
          ) : (
            <LegendScope>
              <table className="rows">
                <caption>Candidates</caption>
                <thead>
                  <tr>
                    <Col term="concept.candidate">Candidate</Col>
                    <Col term="field.case_and_model">Case and model</Col>
                    <Col term="field.registry">Registry</Col>
                    <Col term="metric.inference_backend">Inference backend</Col>
                    <Col term="metric.model_card">Model Card</Col>
                    <Col term="metric.explanation_status">Explanation</Col>
                    <Col term="field.integrity">Integrity</Col>
                  </tr>
                </thead>
                <tbody>
                  {data.items.map((item) => (
                    <tr key={item.candidate} data-integrity={item.integrity}>
                      <th scope="row">
                        <ResourceLink kind="candidate" id={item.candidate} />
                      </th>
                      <td>
                        case: <CaseAndModel item={item} part="case" /> · model: <CaseAndModel item={item} part="model" /> · schema:{" "}
                        {providedText(item.schema_version)}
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
          <NotChartedNote of="Candidates" />
          <Pager
            title="Candidates"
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
