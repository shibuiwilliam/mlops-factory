import { useNavigate } from "react-router";
import { DIGEST } from "../api/client";
import { useCases } from "../api/queries";
import { ErrorPanel } from "../components/ErrorPanel";
import { Fact } from "../components/Fact";
import { FreshnessBar } from "../components/FreshnessBar";
import { MeasureList, MeasureValue } from "../components/MeasureValue";
import { SourcesPanel } from "../components/SourcesPanel";
import { measuredWord } from "../components/measure";

/** The cases: contract versions, baseline and comparison models, and the current candidate of each. */
export function Cases() {
  const query = useCases();
  const navigate = useNavigate();
  const data = query.data;
  return (
    <section aria-labelledby="cases-title">
      <h2 id="cases-title">Cases</h2>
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
            Candidate files scanned: <MeasureValue measure={data.scanned} />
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
          {data.items.map((item) => {
            const current = measuredWord(item.current_candidate);
            return (
              <article key={item.case} aria-labelledby={`case-${item.case}`} className="panel" data-case={item.case}>
                <h3 id={`case-${item.case}`}>{item.case}</h3>
                <dl className="facts">
                  <Fact label="Baseline model">
                    <MeasureValue measure={item.baseline_model} />
                  </Fact>
                  <Fact label="Comparison models">
                    <MeasureList measures={item.comparison_models} empty="The API listed no comparison model." />
                  </Fact>
                  <Fact label="Current candidate">
                    <MeasureValue measure={item.current_candidate} />
                    {current !== null && DIGEST.test(current) ? (
                      <button
                        type="button"
                        onClick={() => {
                          void navigate(`/models/${current}`);
                        }}
                      >
                        Candidate details
                      </button>
                    ) : null}
                  </Fact>
                  <Fact label="Newest candidate">
                    <MeasureValue measure={item.newest_candidate} />
                  </Fact>
                  <Fact label="Candidates">
                    <MeasureValue measure={item.candidate_count} />
                  </Fact>
                  <Fact label="Route generation">
                    <MeasureValue measure={item.route_generation} />
                  </Fact>
                </dl>
                <table>
                  <caption>Contracts of {item.case}</caption>
                  <thead>
                    <tr>
                      <th scope="col">Contract</th>
                      <th scope="col">Version</th>
                      <th scope="col">Digest</th>
                    </tr>
                  </thead>
                  <tbody>
                    {item.contracts.length === 0 ? (
                      <tr>
                        <th scope="row">none</th>
                        <td colSpan={2}>The API listed no contract for this case.</td>
                      </tr>
                    ) : (
                      item.contracts.map((contract) => (
                        <tr key={contract.name}>
                          <th scope="row">{contract.name}</th>
                          <td>
                            <MeasureValue measure={contract.version} />
                          </td>
                          <td>
                            <MeasureValue measure={contract.digest} />
                          </td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </article>
            );
          })}
          <SourcesPanel sources={data.sources} />
        </>
      )}
    </section>
  );
}
