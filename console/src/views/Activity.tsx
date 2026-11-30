import type { Activity as ActivityData, ActivityItem, ActivityStoreItem } from "../api/client";
import { useActivity } from "../api/queries";
import { NotChartedNote } from "../charts/placed/common";
import { Col } from "../components/Col";
import { ErrorPanel } from "../components/ErrorPanel";
import { FreshnessBar } from "../components/FreshnessBar";
import { Heading } from "../components/Heading";
import { InfoChip, LegendScope } from "../components/InfoChip";
import { measuredNumber } from "../components/measure";
import { MeasureValue } from "../components/MeasureValue";
import { Pager } from "../components/Pager";
import { EmptyUnknown } from "../components/SelectionUnknown";
import { SourcesPanel } from "../components/SourcesPanel";
import { UnreadablePanel } from "../components/UnreadablePanel";
import { usePageState } from "../components/usePage";
import { Num, Time } from "../format";
import { useT, type MessageKey } from "../i18n";
import { ResourceLink } from "../links/ResourceLink";

/** The name of this screen in the inventory of charts (`NOT_CHARTED`): a lookup key, not text. */
const SCREEN = "Activity";

type Kind = ActivityItem["kind"];
type State = ActivityItem["run_state"];
type Origin = ActivityStoreItem["origin"];
type StoreState = ActivityStoreItem["store"];
type Problem = NonNullable<ActivityStoreItem["problem"]>;
type LinkKind = NonNullable<ActivityItem["link"]>;

const KINDS: Readonly<Record<Kind, MessageKey>> = {
  quick: "views.activity.kind.quick",
  pipeline: "views.activity.kind.pipeline",
  tuning: "views.activity.kind.tuning",
  experiment_loop: "views.activity.kind.experiment_loop",
  batch: "views.activity.kind.batch",
  async_job: "views.activity.kind.async_job",
  case_run: "views.activity.kind.case_run",
  acceptance: "views.activity.kind.acceptance",
};
const STATES: Readonly<Record<State, MessageKey>> = {
  planned: "views.activity.state.planned",
  reserved: "views.activity.state.reserved",
  queued: "views.activity.state.queued",
  admitted: "views.activity.state.admitted",
  running: "views.activity.state.running",
  observing: "views.activity.state.observing",
  proposing: "views.activity.state.proposing",
  checking: "views.activity.state.checking",
  comparing: "views.activity.state.comparing",
  waiting_human: "views.activity.state.waiting_human",
  unfinished: "views.activity.state.unfinished",
  succeeded: "views.activity.state.succeeded",
  completed: "views.activity.state.completed",
  frozen: "views.activity.state.frozen",
  kept: "views.activity.state.kept",
  failed: "views.activity.state.failed",
  tolerance_exceeded: "views.activity.state.tolerance_exceeded",
  refused: "views.activity.state.refused",
  stopped: "views.activity.state.stopped",
  halted: "views.activity.state.halted",
  cancelled: "views.activity.state.cancelled",
  lost: "views.activity.state.lost",
  expired: "views.activity.state.expired",
  deleted: "views.activity.state.deleted",
  unknown: "views.activity.state.unknown",
  unreadable: "views.activity.state.unreadable",
};
const ORIGINS: Readonly<Record<Origin, MessageKey>> = {
  quick: "views.activity.origin.quick",
  pipeline: "views.activity.origin.pipeline",
  experiment_loops: "views.activity.origin.experiment_loops",
  batch: "views.activity.origin.batch",
  async_job: "views.activity.origin.async_job",
  case_run: "views.activity.origin.case_run",
  acceptance: "views.activity.origin.acceptance",
};
const STORES: Readonly<Record<StoreState, MessageKey>> = {
  present: "views.activity.store.present",
  missing: "views.activity.store.missing",
  refused: "views.activity.store.refused",
  unreadable: "views.activity.store.unreadable",
};
const PROBLEMS: Readonly<Record<Problem, MessageKey>> = {
  symlink_in_path: "views.activity.problem.symlink_in_path",
  not_a_directory: "views.activity.problem.not_a_directory",
  not_a_file: "views.activity.problem.not_a_file",
  linked_file: "views.activity.problem.linked_file",
  unreadable: "views.activity.problem.unreadable",
  not_a_database: "views.activity.problem.not_a_database",
  missing_column: "views.activity.problem.missing_column",
  missing_table: "views.activity.problem.missing_table",
  locked: "views.activity.problem.locked",
  needs_recovery: "views.activity.problem.needs_recovery",
  changed_during_read: "views.activity.problem.changed_during_read",
};
const LINKS: Readonly<Record<LinkKind, "quick" | "workflow" | "loop" | "job" | "evaluation">> = {
  quick: "quick",
  workflow: "workflow",
  loop: "loop",
  job: "job",
  evaluation: "evaluation",
};

/** A count of a source: the number, or the words why there is none: never 0 for a source that was not read. */
function Count({ value, why = "views.activity.not_read" }: { value: number | null | undefined; why?: MessageKey }) {
  const t = useT();
  return value === null || value === undefined ? <span className="none">{t(why)}</span> : <Num value={value} />;
}

function Stores({ items }: { items: readonly ActivityStoreItem[] }) {
  const t = useT();
  return (
    <LegendScope>
      <table className="rows" data-activity-stores="true">
        <caption>{t("views.activity.stores.caption")}</caption>
        <thead>
          <tr>
            <Col term="field.activity_source">{t("views.activity.col.source")}</Col>
            <Col term="field.activity_source_state">{t("views.activity.col.source_state")}</Col>
            <Col term="field.activity_listed">{t("views.activity.col.listed")}</Col>
            <Col term="field.activity_cut">{t("views.activity.col.cut")}</Col>
            <Col term="field.activity_unreadable_rows">{t("views.activity.col.unreadable_rows")}</Col>
            <Col term="metric.recorded_run_count">{t("views.activity.col.recorded")}</Col>
          </tr>
        </thead>
        <tbody>
          {items.map((item) => (
            <tr key={item.origin} data-origin={item.origin} data-store={item.store} data-problem={item.problem ?? "none"}>
              <th scope="row">{t(ORIGINS[item.origin])}</th>
              <td>
                {t(STORES[item.store])}
                {item.problem === null || item.problem === undefined ? null : <div className="hint">{t(PROBLEMS[item.problem])}</div>}
              </td>
              <td data-cell="listed">
                <Count value={item.listed_count} />
              </td>
              <td data-cell="cut">
                {/* a source that was read and whose runs cannot be counted: what is not listed is not known */}
                <Count value={item.cut_count} why={item.store === "present" ? "views.activity.not_counted" : "views.activity.not_read"} />
                {(item.cut_count ?? 0) > 0 ? (
                  <div className="hint">
                    {t("views.activity.bound")}
                    <Num value={item.bound} />
                  </div>
                ) : null}
              </td>
              <td data-cell="unreadable">
                <Count value={item.unreadable_count} />
              </td>
              <td data-cell="recorded">
                <MeasureValue measure={item.run_count} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </LegendScope>
  );
}

function Kinds({ data }: { data: ActivityData }) {
  const t = useT();
  return (
    <LegendScope>
      <table className="rows" data-activity-kinds="true">
        <caption>{t("views.activity.kinds.caption")}</caption>
        <thead>
          <tr>
            <Col term="field.activity_kind">{t("views.activity.col.kind")}</Col>
            <Col term="metric.recorded_run_count">{t("views.activity.col.recorded")}</Col>
          </tr>
        </thead>
        <tbody>
          {data.kinds.map((item) => (
            <tr key={item.kind} data-kind={item.kind}>
              <th scope="row">{t(KINDS[item.kind])}</th>
              <td>
                <MeasureValue measure={item.run_count} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </LegendScope>
  );
}

function Target({ item }: { item: ActivityItem }) {
  const t = useT();
  if (item.link !== null && item.link !== undefined) return <ResourceLink kind={LINKS[item.link]} id={item.ref} />;
  return (
    <span data-no-detail="true">
      <code data-i18n-skip="true">{item.ref}</code>
      <span className="hint">
        {" "}
        {t(item.kind === "acceptance" && item.integrity === "ok" ? "views.activity.no_report" : "views.activity.no_detail")}
      </span>
    </span>
  );
}

function Series({ items }: { items: readonly ActivityItem[] }) {
  const t = useT();
  return (
    <LegendScope>
      <table className="rows" data-activity="true">
        <caption>{t("views.activity.series.caption")}</caption>
        <thead>
          <tr>
            <Col term="field.activity_time">{t("views.activity.col.time")}</Col>
            <Col term="field.activity_kind">{t("views.activity.col.kind")}</Col>
            <Col term="field.activity_state">{t("views.activity.col.state")}</Col>
            <Col term="dimension.case">{t("views.activity.col.case")}</Col>
            <Col term="field.activity_run">{t("views.activity.col.run")}</Col>
          </tr>
        </thead>
        <tbody>
          {items.map((item, index) => (
            <tr key={`${item.kind}-${item.ref}-${String(index)}`} data-run={item.ref} data-kind={item.kind} data-state={item.run_state} data-integrity={item.integrity}>
              <td>
                <Time value={item.time} missing={t("views.activity.no_time")} />
              </td>
              <th scope="row">
                {t(KINDS[item.kind])}
                {item.search_established ? null : (
                  <div className="hint" data-search-unknown="true">
                    {t("views.activity.search_unknown")}
                  </div>
                )}
              </th>
              <td>{t(STATES[item.run_state])}</td>
              <td>
                {item.case === null || item.case === undefined ? (
                  <span className="none">{t(item.kind === "quick" && item.integrity === "ok" ? "views.activity.no_case" : "views.activity.case_unknown")}</span>
                ) : (
                  <ResourceLink kind="case" id={item.case} />
                )}
              </td>
              <td>
                <Target item={item} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </LegendScope>
  );
}

/** Every recorded run of the factory as one time series (Y37). View only: nothing here starts or changes a run. */
export function Activity() {
  const t = useT();
  const page = usePageState();
  const query = useActivity({ limit: page.limit, offset: page.offset });
  const data = query.data;
  return (
    <section aria-labelledby="activity-title">
      <Heading level={2} id="activity-title" term="screen.activity">
        {t("views.activity.title")}
      </Heading>
      <p className="hint">{t("views.activity.hint")}</p>
      <p className="notice notice-info" role="note" data-notice="view-only">
        {t("views.activity.notice.view_only")}
      </p>
      <p className="hint" data-notice="rows">
        {t("views.activity.notice.rows")}
      </p>
      <p className="hint" data-notice="not-listed">
        {t("views.activity.notice.not_listed")}
      </p>
      {page.invalid === null ? null : (
        <p className="notice notice-warn" role="note" data-invalid-page="true">
          {page.invalid}
        </p>
      )}
      {query.isPending ? <p role="status">{t("views.activity.loading")}</p> : null}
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
          {data.complete ? null : (
            <p className="notice notice-warn" role="note" data-incomplete="true">
              {t("views.activity.incomplete")}
            </p>
          )}
          <section aria-labelledby="activity-sources" className="panel" data-panel="activity-sources">
            <Heading level={3} id="activity-sources" term="concept.activity_sources">
              {t("views.activity.stores.title")}
            </Heading>
            <Stores items={data.stores} />
            <Kinds data={data} />
          </section>
          <section aria-labelledby="activity-series" className="panel" data-panel="activity-series">
            <Heading level={3} id="activity-series" term="concept.activity_series">
              {t("views.activity.series.title")}
            </Heading>
            <p data-listed-count="true">
              {t("views.activity.listed")}
              <InfoChip term="field.activity_listed" /> <Num value={data.listed_count} />
            </p>
            {data.untimed_count > 0 ? (
              <p className="notice notice-warn" role="note" data-untimed="true">
                {t("views.activity.untimed")}
                <Num value={data.untimed_count} />
              </p>
            ) : null}
            {data.items === null ? (
              <UnreadablePanel what={t("views.activity.unreadable_what")} reason={data.total} />
            ) : data.items.length > 0 ? (
              <Series items={data.items} />
            ) : data.listed_count > 0 ? (
              <p className="none" data-past-end="true">
                {t("views.activity.past_end")}
              </p>
            ) : data.complete && measuredNumber(data.total) === 0 ? (
              <p className="none" data-empty="true">
                {t("views.activity.empty")}
              </p>
            ) : (
              <EmptyUnknown total={data.total} />
            )}
            <Pager title={t("views.activity.series.title")} total={data.total} page={page} maxLimit={data.max_limit} count={data.items === null ? null : data.items.length} />
          </section>
          <NotChartedNote of={SCREEN} />
          <SourcesPanel sources={data.sources} />
        </>
      )}
    </section>
  );
}
