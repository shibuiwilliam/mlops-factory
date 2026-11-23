import { useNavigate } from "react-router";
import { DIGEST } from "../api/client";
import { useCandidates } from "../api/queries";
import { BackendValue, IntegrityText } from "../components/CandidateFacts";
import { CASE_NAMES } from "../components/CaseList";
import { DigestText } from "../components/DigestText";
import { ErrorPanel } from "../components/ErrorPanel";
import { FreshnessBar } from "../components/FreshnessBar";
import { MeasureValue } from "../components/MeasureValue";
import { providedText } from "../components/measure";
import { Pager } from "../components/Pager";
import { SourcesPanel } from "../components/SourcesPanel";
import { useFilter, usePageState } from "../components/usePage";

/** Frozen candidates, newest first as the API orders them: a page, with a case filter. */
export function Candidates() {
  const page = usePageState();
  const [caseFilter, setCaseFilter] = useFilter("case", CASE_NAMES);
  const query = useCandidates({ limit: page.limit, offset: page.offset, case: caseFilter });
  const navigate = useNavigate();
  const data = query.data;
  return (
    <section aria-labelledby="models-title">
      <h2 id="models-title">Models and candidates</h2>
      <label>
        Case{" "}
        <select
          value={caseFilter ?? ""}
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
            Candidate files scanned: <MeasureValue measure={data.scanned} />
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
            <table className="rows">
              <caption>Candidates</caption>
              <thead>
                <tr>
                  <th scope="col">Candidate</th>
                  <th scope="col">Case and model</th>
                  <th scope="col">Registry</th>
                  <th scope="col">Inference backend</th>
                  <th scope="col">Model Card</th>
                  <th scope="col">Explanation</th>
                  <th scope="col">Integrity</th>
                </tr>
              </thead>
              <tbody>
                {data.items.map((item) => (
                  <tr key={item.candidate} data-integrity={item.integrity}>
                    <th scope="row">
                      <DigestText digest={item.candidate} />
                      {DIGEST.test(item.candidate) ? (
                        <button
                          type="button"
                          onClick={() => {
                            void navigate(`/models/${item.candidate}`);
                          }}
                        >
                          Details
                        </button>
                      ) : null}
                    </th>
                    <td>
                      case: {providedText(item.case)} · model: {providedText(item.model_id)} · schema:{" "}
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
          )}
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
