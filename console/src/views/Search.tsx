import { useSearches } from "../api/queries";
import type { SearchItem } from "../api/client";
import { CASE_NAMES } from "../components/CaseList";
import { ErrorPanel } from "../components/ErrorPanel";
import { FreshnessBar } from "../components/FreshnessBar";
import { MeasureValue } from "../components/MeasureValue";
import { Pager } from "../components/Pager";
import { SourcesPanel } from "../components/SourcesPanel";
import { StatusBadge } from "../components/StatusBadge";
import { UnreadablePanel } from "../components/UnreadablePanel";
import { useFilter, usePageState } from "../components/usePage";

/**
 * What every dev value on this screen is. It is shown whatever the answer is (loading, failed, empty or full):
 * a value a search picked from many tries is optimistic, and it is not an acceptance result.
 */
export const OPTIMISM_NOTICE =
  "The value chosen by the search is optimistic: it is the best of many dev tries, so it overstates what the " +
  "model will do. It is a dev result, never an acceptance result, and no acceptance (holdout) value is shown here.";

const text = (v: string | number | null | undefined): string => (v === null || v === undefined ? "not recorded" : String(v));
const words = (v: string | null | undefined): string => (v === null || v === undefined ? "none" : v.replaceAll("_", " "));

function Ranges({ search }: { search: SearchItem }) {
  if (search.ranges.length === 0) return <p className="none">No search range was admitted.</p>;
  return (
    <table className="rows" data-ranges="true">
      <caption>Searched ranges of {search.loop_id}</caption>
      <thead>
        <tr>
          <th scope="col">Range</th>
          <th scope="col">Parameter</th>
          <th scope="col">Kind</th>
          <th scope="col">Range</th>
          <th scope="col">Points drawn</th>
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
                {d.kind === "choice"
                  ? d.choices.map(String).join(", ")
                  : `${text(d.low)} to ${text(d.high)}${d.log ? " (log scale)" : ""}`}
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
    <table className="rows" data-trials="true">
      <caption>Trials of {search.loop_id}, in the order they ran</caption>
      <thead>
        <tr>
          <th scope="col">Trial</th>
          <th scope="col">Status</th>
          <th scope="col">Parameters</th>
          <th scope="col">Dev value (optimistic)</th>
          <th scope="col">Decision</th>
          <th scope="col">Marks</th>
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
                  : t.params.map((p) => `${p.path} = ${String(p.setting)}`).join("; ")}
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
  );
}

function SearchCard({ search }: { search: SearchItem }) {
  if (search.integrity === "unreadable") {
    return (
      <article className="panel" data-search={search.loop_id} data-integrity="unreadable">
        <h4>{search.loop_id}</h4>
        <p className="notice notice-unreadable" role="note">
          Unreadable: the recorded facts of this search cannot be read, so nothing is shown for it.
        </p>
      </article>
    );
  }
  return (
    <article className="panel" data-search={search.loop_id}>
      <h4>
        <code>{search.loop_id}</code> <StatusBadge status={search.status} />
      </h4>
      <dl className="facts">
        <dt>Status basis</dt>
        <dd>last state the ledger recorded (liveness not checked)</dd>
        <dt>Case</dt>
        <dd>{text(search.case)}</dd>
        <dt>Stopped because</dt>
        <dd data-stop-reason={search.stop_reason ?? "none"}>{search.stop_reason === null || search.stop_reason === undefined ? "not stopped" : words(search.stop_reason)}</dd>
        <dt>Sampler</dt>
        <dd>
          {text(search.sampler)}, seed {text(search.seed)}, {text(search.direction)}
        </dd>
        <dt>Trials</dt>
        <dd data-trial-count="true">
          <MeasureValue measure={search.trial_count} />
          {search.trials_truncated ? <span className="flag"> only the first trials are listed</span> : null}
        </dd>
        <dt>Best dev value of all trials</dt>
        <dd data-best-value="true">
          <MeasureValue measure={search.best_dev_value} />
          {search.best_trial === null || search.best_trial === undefined ? null : ` (trial ${String(search.best_trial)})`}
        </dd>
        <dt>Adopted chain</dt>
        <dd data-adopted-chain="true">
          {search.adopted_chain.length === 0
            ? "no trial was adopted"
            : search.adopted_chain.map((n) => `trial ${String(n)}`).join(" then ")}
          {search.incumbent_trial === null || search.incumbent_trial === undefined
            ? ""
            : `; the incumbent is trial ${String(search.incumbent_trial)}`}
        </dd>
        <dt>Study database</dt>
        <dd data-study-db={search.study.db}>
          <StatusBadge status={search.study.db} />
          {search.study.db === "too_large" ? <span className="hint"> not scanned: larger than the scan limit</span> : null}
          {search.study.refusal === null || search.study.refusal === undefined ? null : (
            <span className="hint"> refused: {words(search.study.refusal)}</span>
          )}{" "}
          studies: <MeasureValue measure={search.study.studies} />; trials in it:{" "}
          <MeasureValue measure={search.study.db_trials} />
        </dd>
      </dl>
      <Ranges search={search} />
      <Trials search={search} />
    </article>
  );
}

/** Search: Optuna studies of the experiment loops (ranges, trials, best and adopted trials, stop reason). */
export function Search() {
  const page = usePageState();
  const [caseFilter, setCaseFilter] = useFilter("case", CASE_NAMES);
  const query = useSearches({ limit: page.limit, offset: page.offset, case: caseFilter });
  const data = query.data;
  return (
    <section aria-labelledby="search-title">
      <h2 id="search-title">Parameter search</h2>
      <p className="notice notice-warn" role="note" data-testid="optimism-notice">
        {OPTIMISM_NOTICE}
      </p>
      <label>
        Case{" "}
        <select
          value={caseFilter ?? ""}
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
            Searches: <MeasureValue measure={data.search_count} />
          </p>
          <p data-refused-count="true">
            Searches that could not be read: <MeasureValue measure={data.refused} />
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

