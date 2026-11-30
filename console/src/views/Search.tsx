import { useSearches } from "../api/queries";
import { useT, type MessageKey, type Translate } from "../i18n";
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

/** The name of a stored setting in `unreadable_fields`: a lookup key, not text. */
const CASE_FIELD = "case";

type Param = SearchItem["trials"][number]["params"][number];
type Dimension = SearchItem["ranges"][number]["dimensions"][number];
type Withheld = NonNullable<Param["withheld"]>;

// The words for what cannot be read, is withheld or is left out are the loop screen's: one wording for both
// (the Search view's own messages are the English the screen had before the catalogs).
const WITHHELD: Readonly<Record<Withheld, MessageKey>> = {
  not_tunable: "views.loop_detail.withheld.not_tunable",
  outside_range: "views.loop_detail.withheld.outside_range",
  wrong_type: "views.loop_detail.withheld.wrong_type",
  seed_not_admitted: "views.loop_detail.withheld.seed_not_admitted",
  unreadable: "views.loop_detail.withheld.unreadable",
  case_unknown: "views.loop_detail.withheld.case_unknown",
  too_long: "views.loop_detail.withheld.too_long",
};

/** A value that is stored and cannot be read: said so, never "not recorded" or "none". */
function CannotRead() {
  const t = useT();
  return (
    <span className="notice notice-unreadable" data-cannot-read="true">
      {t("views.loop_detail.cannot_read")}
    </span>
  );
}

function WithheldText({ why }: { why: Withheld }) {
  const t = useT();
  return <span data-withheld={why}>{t(WITHHELD[why])}</span>;
}

function ParamSetting({ param }: { param: Param }) {
  const t = useT();
  if (param.withheld !== null && param.withheld !== undefined) return <WithheldText why={param.withheld} />;
  if (param.setting === null || param.setting === undefined) return <>{t("views.search.not_recorded")}</>;
  return <Setting value={param.setting} />;
}

function Params({ trial }: { trial: SearchItem["trials"][number] }) {
  const t = useT();
  if (trial.params_state === "unreadable") return <CannotRead />;
  if (trial.params_state === "not_recorded") return <>{t("views.search.not_recorded")}</>;
  return (
    <>
      {trial.params.length === 0
        ? t("views.search.none")
        : trial.params.map((p, i) => (
            <span key={`${p.path}-${String(i)}`} data-param={p.path}>
              {i === 0 ? "" : t("views.search.trials.param_sep")}
              {p.path} = <ParamSetting param={p} />
            </span>
          ))}
      {trial.params_not_listed === 0 ? null : (
        <span className="flag" data-params-more={String(trial.params_not_listed)}>
          {" "}
          {t("views.loop_detail.params.more", { count: String(trial.params_not_listed) })}
        </span>
      )}
    </>
  );
}

function Bounds({ dimension: d }: { dimension: Dimension }) {
  const t = useT();
  if (d.withheld !== null && d.withheld !== undefined) {
    return (
      <>
        <WithheldText why={d.withheld} />
        {d.choices_not_listed === 0 ? null : (
          <span data-choices-not-listed={String(d.choices_not_listed)}> {t("views.loop_detail.ranges.choices_count", { count: String(d.choices_not_listed) })}</span>
        )}
      </>
    );
  }
  if (d.kind === "choice") {
    return (
      <>
        {d.choices.map((c, i) => (
          <span key={`${String(c)}-${String(i)}`}>
            {i === 0 ? "" : t("views.search.ranges.choice_sep")}
            <Setting value={c} />
          </span>
        ))}
      </>
    );
  }
  return (
    <>
      {d.low === null || d.low === undefined ? t("views.search.not_recorded") : <Setting value={d.low} />}{" "}
      {t("views.search.ranges.to")}{" "}
      {d.high === null || d.high === undefined ? t("views.search.not_recorded") : <Setting value={d.high} />}
      {d.log ? ` ${t("views.search.ranges.log_scale")}` : ""}
    </>
  );
}

/** What the lists of a search's ranges leave out, said under the table: earlier ranges, and parameters of a range. */
function RangesCut({ search }: { search: SearchItem }) {
  const t = useT();
  return (
    <>
      {search.ranges_not_listed === 0 ? null : (
        <p className="hint" data-ranges-not-listed={String(search.ranges_not_listed)}>
          {t("views.loop_detail.search.ranges_more", { count: String(search.ranges_not_listed) })}
        </p>
      )}
      {search.ranges
        .filter((r) => r.dimensions_not_listed > 0)
        .map((r) => (
          <p className="hint" key={r.proposal} data-dimensions-not-listed={String(r.dimensions_not_listed)}>
            {t("views.loop_detail.search.dimensions_more", { n: String(r.proposal), count: String(r.dimensions_not_listed) })}
          </p>
        ))}
    </>
  );
}

function Ranges({ search }: { search: SearchItem }) {
  const t = useT();
  if (search.ranges.length === 0) return <p className="none">{t("views.search.ranges.none")}</p>;
  return (
    <>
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
            range.dimensions.map((d, index) => (
              <tr key={`${String(range.proposal)}-${d.path}-${String(index)}`}>
                <th scope="row">
                  {range.closed
                    ? t("views.search.ranges.proposal_closed", { n: String(range.proposal) })
                    : t("views.search.ranges.proposal_open", { n: String(range.proposal) })}
                </th>
                <td>{d.path}</td>
                <td>{d.kind === null || d.kind === undefined ? <CannotRead /> : d.kind}</td>
                <td>
                  <Bounds dimension={d} />
                </td>
                <td>
                  {String(range.points)}
                  {range.limit_unreadable ? (
                    <>
                      {" "}
                      <CannotRead />
                    </>
                  ) : range.trials_per_range === null || range.trials_per_range === undefined ? (
                    ""
                  ) : (
                    ` ${t("views.search.ranges.points_of", { total: String(range.trials_per_range) })}`
                  )}
                </td>
              </tr>
            )),
          )}
        </tbody>
      </table>
      <RangesCut search={search} />
    </>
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
                  {trial.integrity === "unreadable" ? <CannotRead /> : <StatusBadge status={trial.status} />}
                  {trial.reason === null || trial.reason === undefined ? null : (
                    <span className="hint" data-i18n-skip>
                      {" "}
                      {words(t, trial.reason)}
                    </span>
                  )}
                </td>
                <td>
                  <Params trial={trial} />
                </td>
                <td>
                  <MeasureValue measure={trial.dev_value} />
                </td>
                <td>
                  {trial.integrity === "unreadable" || trial.decision_unreadable ? <CannotRead /> : trial.decision === null || trial.decision === undefined ? t("views.search.none") : trial.decision}
                </td>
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
        {search.searched === null ? (
          <p className="notice notice-unreadable" role="note" data-searched="unknown">
            {t("views.loop_detail.search.unknown")}
          </p>
        ) : (
          <p className="notice notice-unreadable" role="note">
            {t("views.search.card.unreadable")}
          </p>
        )}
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
          {search.unreadable_fields.includes(CASE_FIELD) ? (
            <CannotRead />
          ) : search.case === null || search.case === undefined ? (
            t("views.search.not_recorded")
          ) : (
            <ResourceLink kind="case" id={search.case} />
          )}
        </Fact>
        <Fact label={t("views.search.card.stopped_because")} term="field.stop_reason">
          <span data-stop-reason={search.stop_reason ?? "none"} data-stop-state={search.stop_state ?? "none"}>
            {search.stop_state === "unreadable" ? (
              <CannotRead />
            ) : search.stop_state === "not_recorded" ? (
              t("views.search.not_recorded")
            ) : search.stop_reason === null || search.stop_reason === undefined ? (
              t("views.search.card.not_stopped")
            ) : (
              <span data-i18n-skip>{words(t, search.stop_reason)}</span>
            )}
          </span>
        </Fact>
        <Fact label={t("views.search.card.sampler")} term="field.sampler">
          <span data-sampler="true">
            {t("views.search.card.sampler_value", {
              sampler: search.unreadable_fields.includes("sampler") ? t("views.loop_detail.cannot_read") : text(t, search.sampler),
              seed: search.seed_withheld ? t("views.loop_detail.search.withheld_word") : search.unreadable_fields.includes("seed") ? t("views.loop_detail.cannot_read") : text(t, search.seed),
              direction: search.unreadable_fields.includes("direction") ? t("views.loop_detail.cannot_read") : text(t, search.direction),
            })}
          </span>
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
            {search.decisions_unreadable ? (
              <CannotRead />
            ) : (
              <>
                {search.adopted_chain.length === 0
                  ? t("views.search.card.none_adopted")
                  : search.adopted_chain
                      .map((n) => t("views.search.card.adopted_trial", { n: String(n) }))
                      .join(t("views.search.card.adopted_then"))}
                {search.incumbent_trial === null || search.incumbent_trial === undefined
                  ? ""
                  : t("views.search.card.incumbent", { n: String(search.incumbent_trial) })}
              </>
            )}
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
          ) : data.items.length === 0 && data.search_count.reason !== null && data.search_count.reason !== undefined ? (
            // a number of searches that cannot be told is never said as "none recorded"
            <p className="notice notice-unreadable" data-count-unknown="true">
              {t("views.loop_detail.search.count_unknown")}
            </p>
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

