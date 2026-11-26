import { useSearches } from "../api/queries";
import type { SearchItem } from "../api/client";
import { CASE_NAMES } from "../components/CaseList";
import { ErrorPanel } from "../components/ErrorPanel";
import { FreshnessBar } from "../components/FreshnessBar";
import { MeasureValue } from "../components/MeasureValue";
import { Num, formatNumber } from "../format";
import { Pager } from "../components/Pager";
import { SourcesPanel } from "../components/SourcesPanel";
import { StatusBadge } from "../components/StatusBadge";
import { UnreadablePanel } from "../components/UnreadablePanel";
import { usePageState } from "../components/usePage";
import { Heading } from "../components/Heading";
import { useCaseFilter } from "../scope/useScope";
import { InfoChip, LegendScope } from "../components/InfoChip";
import { Col } from "../components/Col";
import { Fact } from "../components/Fact";
import { LoopLink } from "../links/DetailParts";
import { ResourceLink } from "../links/ResourceLink";
import { TrialsTrend } from "../charts/placed/Search";

/**
 * What every dev value on this screen is. It is shown whatever the answer is (loading, failed, empty or full):
 * a value a search picked from many tries is optimistic, and it is not an acceptance result.
 */
export const OPTIMISM_NOTICE =
  "The value chosen by the search is optimistic: it is the best of many dev tries, so it overstates what the " +
  "model will do. It is a dev result, never an acceptance result, and no acceptance (holdout) value is shown here.";

const text = (v: string | number | null | undefined): string => (v === null || v === undefined ? "not recorded" : formatNumber(v));
/**
 * A tuning parameter value (a setting, a range bound, a choice). A number goes through `Num` with `parameter`:
 * rounded to three decimals like every number, except that a non-zero value below 0.001 is shown exactly in
 * scientific form (`4e-4`), so 0.0001 and 0.0004 are never both "<0.001"; the exact value is in the title.
 */
function Setting({ value }: { value: number | boolean | string }) {
  return typeof value === "number" ? <Num value={value} parameter /> : <>{String(value)}</>;
}

const words = (v: string | null | undefined): string => (v === null || v === undefined ? "none" : v.replaceAll("_", " "));

function Ranges({ search }: { search: SearchItem }) {
  if (search.ranges.length === 0) return <p className="none">No search range was admitted.</p>;
  return (
    <table className="rows" data-ranges="true">
      <caption>Searched ranges of {search.loop_id}</caption>
      <thead>
        <tr>
          <Col term="field.proposal_range">Range</Col>
          <Col term="field.parameter">Parameter</Col>
          <Col term="field.range_kind">Kind</Col>
          <Col term="field.range_bounds">Range</Col>
          <Col term="field.points_drawn">Points drawn</Col>
        </tr>
      </thead>
      <tbody>
        {search.ranges.flatMap((range) =>
          range.dimensions.map((d) => (
            <tr key={`${String(range.proposal)}-${d.path}`}>
              <th scope="row">
                proposal {String(range.proposal)}
                {range.closed ? " (closed)" : " (open)"}
              </th>
              <td>{d.path}</td>
              <td>{d.kind}</td>
              <td>
                {d.kind === "choice" ? (
                  d.choices.map((c, i) => (
                    <span key={`${String(c)}-${String(i)}`}>
                      {i === 0 ? "" : ", "}
                      <Setting value={c} />
                    </span>
                  ))
                ) : (
                  <>
                    {d.low === null || d.low === undefined ? "not recorded" : <Setting value={d.low} />} to{" "}
                    {d.high === null || d.high === undefined ? "not recorded" : <Setting value={d.high} />}
                    {d.log ? " (log scale)" : ""}
                  </>
                )}
              </td>
              <td>
                {String(range.points)}
                {range.trials_per_range === null || range.trials_per_range === undefined
                  ? ""
                  : ` of ${String(range.trials_per_range)}`}
              </td>
            </tr>
          )),
        )}
      </tbody>
    </table>
  );
}

function Trials({ search }: { search: SearchItem }) {
  if (search.trials.length === 0) return <p className="none" data-empty="true">No trial was recorded.</p>;
  return (
    <LegendScope>
      <table className="rows" data-trials="true">
        <caption>Trials of {search.loop_id}, in the order they ran</caption>
        <thead>
          <tr>
            <Col term="field.trial">Trial</Col>
            <Col term="field.status">Status</Col>
            <Col term="field.parameters">Parameters</Col>
            <Col term="metric.dev_objective_value">Dev value (optimistic)</Col>
            <Col term="field.decision">Decision</Col>
            <Col term="field.marks">Marks</Col>
          </tr>
        </thead>
        <tbody>
          {search.trials.map((t) => {
            const best = search.best_trial !== null && search.best_trial !== undefined && t.study_trial === search.best_trial;
            const adopted = t.decision === "adopted";
            return (
              <tr key={t.proposal} data-trial={text(t.study_trial)} data-best={best ? "true" : "false"} data-decision={t.decision ?? "none"}>
                <th scope="row">
                  {t.study_trial === null || t.study_trial === undefined ? "number not recorded" : String(t.study_trial)}
                  {t.loop_trial === null || t.loop_trial === undefined ? "" : ` (loop trial ${String(t.loop_trial)})`}
                </th>
                <td>
                  <StatusBadge status={t.status} />
                  {t.reason === null || t.reason === undefined ? null : <span className="hint"> {words(t.reason)}</span>}
                </td>
                <td>
                  {t.params.length === 0
                    ? "none"
                    : t.params.map((p, i) => (
                        <span key={p.path} data-param={p.path}>
                          {i === 0 ? "" : "; "}
                          {p.path} = <Setting value={p.setting} />
                        </span>
                      ))}
                </td>
                <td>
                  <MeasureValue measure={t.dev_value} />
                </td>
                <td>{t.decision === null || t.decision === undefined ? "none" : t.decision}</td>
                <td>
                  {best ? <span className="flag"> best dev value (optimistic)</span> : null}
                  {adopted ? <span className="flag"> adopted</span> : null}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </LegendScope>
  );
}

/**
 * One parameter search: facts, ranges and trials. In the list its loop id is a link to the screen of the improvement
 * request it belongs to; on that screen (`self`) it is the page itself. The dev values are optimistic wherever it is shown.
 */
export function SearchCard({ search, self = false }: { search: SearchItem; self?: boolean }) {
  const name = self ? <code>{search.loop_id}</code> : <LoopLink loopId={search.loop_id} kind="experiment" />;
  if (search.integrity === "unreadable") {
    return (
      <article className="panel" data-search={search.loop_id} data-integrity="unreadable">
        <Heading level={4} term="concept.search">
          {self ? search.loop_id : name}
        </Heading>
        <p className="notice notice-unreadable" role="note">
          Unreadable: the recorded facts of this search cannot be read, so nothing is shown for it.
        </p>
      </article>
    );
  }
  return (
    <article className="panel" data-search={search.loop_id}>
      <Heading level={4} term="concept.search">
        {name} <StatusBadge status={search.status} />
      </Heading>
      <dl className="facts">
        <Fact label="Status basis" term="field.status_basis">
          last state the ledger recorded (liveness not checked)
        </Fact>
        <Fact label="Case" term="field.case">
          {search.case === null || search.case === undefined ? "not recorded" : <ResourceLink kind="case" id={search.case} />}
        </Fact>
        <Fact label="Stopped because" term="field.stop_reason">
          <span data-stop-reason={search.stop_reason ?? "none"}>
            {search.stop_reason === null || search.stop_reason === undefined ? "not stopped" : words(search.stop_reason)}
          </span>
        </Fact>
        <Fact label="Sampler" term="field.sampler">
          {text(search.sampler)}, seed {text(search.seed)}, {text(search.direction)}
        </Fact>
        <Fact label="Trials" term="metric.trial_count">
          <span data-trial-count="true">
            <MeasureValue measure={search.trial_count} />
            {search.trials_truncated ? <span className="flag"> only the first trials are listed</span> : null}
          </span>
        </Fact>
        <Fact label="Best dev value of all trials" term="metric.best_dev_value">
          <span data-best-value="true">
            <MeasureValue measure={search.best_dev_value} />
            {search.best_trial === null || search.best_trial === undefined ? null : ` (trial ${String(search.best_trial)})`}
          </span>
        </Fact>
        <Fact label="Adopted chain" term="field.adopted_chain">
          <span data-adopted-chain="true">
            {search.adopted_chain.length === 0
              ? "no trial was adopted"
              : search.adopted_chain.map((n) => `trial ${String(n)}`).join(" then ")}
            {search.incumbent_trial === null || search.incumbent_trial === undefined
              ? ""
              : `; the incumbent is trial ${String(search.incumbent_trial)}`}
          </span>
        </Fact>
        <Fact label="Study database" term="field.study_database">
          <span data-study-db={search.study.db}>
            <StatusBadge status={search.study.db} />
            {search.study.db === "too_large" ? <span className="hint"> not scanned: larger than the scan limit</span> : null}
            {search.study.refusal === null || search.study.refusal === undefined ? null : (
              <span className="hint"> refused: {words(search.study.refusal)}</span>
            )}{" "}
            studies: <MeasureValue measure={search.study.studies} />; trials in it:{" "}
            <MeasureValue measure={search.study.db_trials} />
          </span>
        </Fact>
      </dl>
      <Ranges search={search} />
      <TrialsTrend search={search} />
      <Trials search={search} />
    </article>
  );
}

/** Search: Optuna studies of the experiment loops (ranges, trials, best and adopted trials, stop reason). */
export function Search() {
  const page = usePageState();
  const { value: caseFilter, set: setCaseFilter, locked: caseLocked, forQuery: caseForQuery } = useCaseFilter();
  const query = useSearches({ limit: page.limit, offset: page.offset, case: caseForQuery });
  const data = query.data;
  return (
    <section aria-labelledby="search-title">
      <Heading level={2} id="search-title" term="screen.search">
        Parameter search
      </Heading>
      <p className="notice notice-warn" role="note" data-testid="optimism-notice">
        {OPTIMISM_NOTICE}
        <InfoChip term="concept.optimistic_dev_value" />
      </p>
      <label>
        Case{" "}
        <select
          value={caseFilter ?? ""}
          disabled={caseLocked}
          onChange={(event) => {
            setCaseFilter(CASE_NAMES.find((c) => c === event.target.value));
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
      {query.isPending ? <p role="status">Loading the searches…</p> : null}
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
          <p data-search-count="true">
            Searches:
            <InfoChip term="metric.search_count" /> <MeasureValue measure={data.search_count} />
          </p>
          <p data-refused-count="true">
            Searches that could not be read:
            <InfoChip term="metric.refused" /> <MeasureValue measure={data.refused} />
          </p>
          {data.items === null ? (
            <UnreadablePanel what="Searches" reason={data.total} />
          ) : data.items.length === 0 ? (
            <p className="none" data-empty="true">
              No parameter search has been recorded.
            </p>
          ) : (
            data.items.map((search) => <SearchCard key={search.loop_id} search={search} />)
          )}
          <Pager
            title="Searches"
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

