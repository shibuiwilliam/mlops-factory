import { useSearches } from "../api/queries";
import { useT, type Translate } from "../i18n";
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
export const OPTIMISM_NOTICE_KEY = "views.search.optimistic_notice" as const;

const text = (t: Translate, v: string | number | null | undefined): string =>
  v === null || v === undefined ? t("views.search.not_recorded") : formatNumber(v);
/**
 * A tuning parameter value (a setting, a range bound, a choice). A number goes through `Num` with `parameter`:
 * rounded to three decimals like every number, except that a non-zero value below 0.001 is shown exactly in
 * scientific form (`4e-4`), so 0.0001 and 0.0004 are never both "<0.001"; the exact value is in the title.
 */
function Setting({ value }: { value: number | boolean | string }) {
  return typeof value === "number" ? <Num value={value} parameter /> : <>{String(value)}</>;
}

const words = (t: Translate, v: string | null | undefined): string =>
  v === null || v === undefined ? t("views.search.none") : v.replaceAll("_", " ");

function Ranges({ search }: { search: SearchItem }) {
  const t = useT();
  if (search.ranges.length === 0) return <p className="none">{t("views.search.ranges.none")}</p>;
  return (
    <table className="rows" data-ranges="true">
      <caption>{t("views.search.ranges.caption", { loop: search.loop_id })}</caption>
      <thead>
        <tr>
          <Col term="field.proposal_range">{t("views.search.ranges.col_range")}</Col>
          <Col term="field.parameter">{t("views.search.ranges.col_parameter")}</Col>
          <Col term="field.range_kind">{t("views.search.ranges.col_kind")}</Col>
          <Col term="field.range_bounds">{t("views.search.ranges.col_bounds")}</Col>
          <Col term="field.points_drawn">{t("views.search.ranges.col_points")}</Col>
        </tr>
      </thead>
      <tbody>
        {search.ranges.flatMap((range) =>
          range.dimensions.map((d) => (
            <tr key={`${String(range.proposal)}-${d.path}`}>
              <th scope="row">
                {range.closed
                  ? t("views.search.ranges.proposal_closed", { n: String(range.proposal) })
                  : t("views.search.ranges.proposal_open", { n: String(range.proposal) })}
              </th>
              <td>{d.path}</td>
              <td>{d.kind}</td>
              <td>
                {d.kind === "choice" ? (
                  d.choices.map((c, i) => (
                    <span key={`${String(c)}-${String(i)}`}>
                      {i === 0 ? "" : t("views.search.ranges.choice_sep")}
                      <Setting value={c} />
                    </span>
                  ))
                ) : (
                  <>
                    {d.low === null || d.low === undefined ? t("views.search.not_recorded") : <Setting value={d.low} />}{" "}
                    {t("views.search.ranges.to")}{" "}
                    {d.high === null || d.high === undefined ? t("views.search.not_recorded") : <Setting value={d.high} />}
                    {d.log ? ` ${t("views.search.ranges.log_scale")}` : ""}
                  </>
                )}
              </td>
              <td>
                {String(range.points)}
                {range.trials_per_range === null || range.trials_per_range === undefined
                  ? ""
                  : ` ${t("views.search.ranges.points_of", { total: String(range.trials_per_range) })}`}
              </td>
            </tr>
          )),
        )}
      </tbody>
    </table>
  );
}

function Trials({ search }: { search: SearchItem }) {
  const t = useT();
  if (search.trials.length === 0)
    return (
      <p className="none" data-empty="true">
        {t("views.search.trials.none")}
      </p>
    );
  return (
    <LegendScope>
      <table className="rows" data-trials="true">
        <caption>{t("views.search.trials.caption", { loop: search.loop_id })}</caption>
        <thead>
          <tr>
            <Col term="field.trial">{t("views.search.trials.col_trial")}</Col>
            <Col term="field.status">{t("views.search.trials.col_status")}</Col>
            <Col term="field.parameters">{t("views.search.trials.col_parameters")}</Col>
            <Col term="metric.dev_objective_value">{t("views.search.trials.col_dev_value")}</Col>
            <Col term="field.decision">{t("views.search.trials.col_decision")}</Col>
            <Col term="field.marks">{t("views.search.trials.col_marks")}</Col>
          </tr>
        </thead>
        <tbody>
          {search.trials.map((trial) => {
            const best = search.best_trial !== null && search.best_trial !== undefined && trial.study_trial === search.best_trial;
            const adopted = trial.decision === "adopted";
            return (
              <tr
                key={trial.proposal}
                data-trial={text(t, trial.study_trial)}
                data-best={best ? "true" : "false"}
                data-decision={trial.decision ?? "none"}
              >
                <th scope="row">
                  {trial.study_trial === null || trial.study_trial === undefined
                    ? t("views.search.trials.number_not_recorded")
                    : String(trial.study_trial)}
                  {trial.loop_trial === null || trial.loop_trial === undefined
                    ? ""
                    : ` ${t("views.search.trials.loop_trial", { n: String(trial.loop_trial) })}`}
                </th>
                <td>
                  <StatusBadge status={trial.status} />
                  {trial.reason === null || trial.reason === undefined ? null : (
                    <span className="hint" data-i18n-skip>
                      {" "}
                      {words(t, trial.reason)}
                    </span>
                  )}
                </td>
                <td>
                  {trial.params.length === 0
                    ? t("views.search.none")
                    : trial.params.map((p, i) => (
                        <span key={p.path} data-param={p.path}>
                          {i === 0 ? "" : t("views.search.trials.param_sep")}
                          {p.path} = <Setting value={p.setting} />
                        </span>
                      ))}
                </td>
                <td>
                  <MeasureValue measure={trial.dev_value} />
                </td>
                <td>{trial.decision === null || trial.decision === undefined ? t("views.search.none") : trial.decision}</td>
                <td>
                  {best ? <span className="flag"> {t("views.search.trials.flag_best")}</span> : null}
                  {adopted ? <span className="flag"> {t("views.search.trials.flag_adopted")}</span> : null}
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
  const t = useT();
  const name = self ? <code>{search.loop_id}</code> : <LoopLink loopId={search.loop_id} kind="experiment" />;
  if (search.integrity === "unreadable") {
    return (
      <article className="panel" data-search={search.loop_id} data-integrity="unreadable">
        <Heading level={4} term="concept.search">
          {self ? search.loop_id : name}
        </Heading>
        <p className="notice notice-unreadable" role="note">
          {t("views.search.card.unreadable")}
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
        <Fact label={t("views.search.card.status_basis")} term="field.status_basis">
          {t("views.search.card.status_basis_value")}
        </Fact>
        <Fact label={t("views.search.card.case")} term="field.case">
          {search.case === null || search.case === undefined ? t("views.search.not_recorded") : <ResourceLink kind="case" id={search.case} />}
        </Fact>
        <Fact label={t("views.search.card.stopped_because")} term="field.stop_reason">
          <span data-stop-reason={search.stop_reason ?? "none"}>
            {search.stop_reason === null || search.stop_reason === undefined ? (
              t("views.search.card.not_stopped")
            ) : (
              <span data-i18n-skip>{words(t, search.stop_reason)}</span>
            )}
          </span>
        </Fact>
        <Fact label={t("views.search.card.sampler")} term="field.sampler">
          {t("views.search.card.sampler_value", {
            sampler: text(t, search.sampler),
            seed: text(t, search.seed),
            direction: text(t, search.direction),
          })}
        </Fact>
        <Fact label={t("views.search.card.trials")} term="metric.trial_count">
          <span data-trial-count="true">
            <MeasureValue measure={search.trial_count} />
            {search.trials_truncated ? <span className="flag"> {t("views.search.card.trials_truncated")}</span> : null}
          </span>
        </Fact>
        <Fact label={t("views.search.card.best_value")} term="metric.best_dev_value">
          <span data-best-value="true">
            <MeasureValue measure={search.best_dev_value} />
            {search.best_trial === null || search.best_trial === undefined
              ? null
              : ` ${t("views.search.card.best_trial", { n: String(search.best_trial) })}`}
          </span>
        </Fact>
        <Fact label={t("views.search.card.adopted_chain")} term="field.adopted_chain">
          <span data-adopted-chain="true">
            {search.adopted_chain.length === 0
              ? t("views.search.card.none_adopted")
              : search.adopted_chain
                  .map((n) => t("views.search.card.adopted_trial", { n: String(n) }))
                  .join(t("views.search.card.adopted_then"))}
            {search.incumbent_trial === null || search.incumbent_trial === undefined
              ? ""
              : t("views.search.card.incumbent", { n: String(search.incumbent_trial) })}
          </span>
        </Fact>
        <Fact label={t("views.search.card.study_db")} term="field.study_database">
          <span data-study-db={search.study.db}>
            <StatusBadge status={search.study.db} />
            {search.study.db === "too_large" ? <span className="hint"> {t("views.search.card.study_not_scanned")}</span> : null}
            {search.study.refusal === null || search.study.refusal === undefined ? null : (
              <span className="hint">
                {" "}
                {t("views.search.card.study_refused")} <span data-i18n-skip>{words(t, search.study.refusal)}</span>
              </span>
            )}{" "}
            {t("views.search.card.study_studies")} <MeasureValue measure={search.study.studies} />
            {t("views.search.card.study_sep")}
            {t("views.search.card.study_trials")}{" "}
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
  const t = useT();
  const page = usePageState();
  const { value: caseFilter, set: setCaseFilter, locked: caseLocked, forQuery: caseForQuery } = useCaseFilter();
  const query = useSearches({ limit: page.limit, offset: page.offset, case: caseForQuery });
  const data = query.data;
  return (
    <section aria-labelledby="search-title">
      <Heading level={2} id="search-title" term="screen.search">
        {t("views.search.title")}
      </Heading>
      <p className="notice notice-warn" role="note" data-testid="optimism-notice">
        {t(OPTIMISM_NOTICE_KEY)}
        <InfoChip term="concept.optimistic_dev_value" />
      </p>
      <label>
        {t("views.search.case")}{" "}
        <select
          value={caseFilter ?? ""}
          disabled={caseLocked}
          onChange={(event) => {
            setCaseFilter(CASE_NAMES.find((c) => c === event.target.value));
          }}
        >
          <option value="">{t("views.search.all_cases")}</option>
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
      {query.isPending ? <p role="status">{t("views.search.loading")}</p> : null}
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
            {t("views.search.count")}
            <InfoChip term="metric.search_count" /> <MeasureValue measure={data.search_count} />
          </p>
          <p data-refused-count="true">
            {t("views.search.refused")}
            <InfoChip term="metric.refused" /> <MeasureValue measure={data.refused} />
          </p>
          {data.items === null ? (
            <UnreadablePanel what={t("views.search.unreadable_what")} reason={data.total} />
          ) : data.items.length === 0 ? (
            <p className="none" data-empty="true">
              {t("views.search.empty")}
            </p>
          ) : (
            data.items.map((search) => <SearchCard key={search.loop_id} search={search} />)
          )}
          <Pager
            title={t("views.search.pager_title")}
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

