import type { UseQueryResult } from "@tanstack/react-query";
import { useTrackingExperiments, useTrackingModels } from "../api/queries";
import { useT, type MessageKey } from "../i18n";
import type { Measure, TrackingExperimentItem, TrackingModelItem, TrackingRunItem, TrackingVersionItem } from "../api/client";
import { Col } from "../components/Col";
import { DigestText, isDigestLike } from "../components/DigestText";
import { ErrorPanel } from "../components/ErrorPanel";
import { FreshnessBar } from "../components/FreshnessBar";
import { Heading } from "../components/Heading";
import { InfoChip, LegendScope } from "../components/InfoChip";
import { MeasureValue } from "../components/MeasureValue";
import { Pager } from "../components/Pager";
import { SourcesPanel } from "../components/SourcesPanel";
import { StatusBadge } from "../components/StatusBadge";
import { UnreadablePanel } from "../components/UnreadablePanel";
import { usePageState } from "../components/usePage";
import { Num, Time } from "../format";
import { MlflowLink, MlflowLinks } from "../links/MlflowLink";
import { ResourceLink } from "../links/ResourceLink";
import { NotChartedNote } from "../charts/placed/common";

/** The name of this screen in the inventory of charts (`NOT_CHARTED`): a lookup key, not text. */
const SCREEN = "Tracking";

type StoreState = "present" | "missing" | "refused" | "unreadable";
type Problem = "symlink_in_path" | "not_a_file" | "not_a_database" | "unexpected_schema" | "locked" | "needs_recovery" | "corrupt_db" | "unreadable";

const PROBLEMS: Readonly<Record<Problem, MessageKey>> = {
  symlink_in_path: "views.tracking.problem.symlink_in_path",
  not_a_file: "views.tracking.problem.not_a_file",
  not_a_database: "views.tracking.problem.not_a_database",
  unexpected_schema: "views.tracking.problem.unexpected_schema",
  locked: "views.tracking.problem.locked",
  needs_recovery: "views.tracking.problem.needs_recovery",
  corrupt_db: "views.tracking.problem.corrupt_db",
  unreadable: "views.tracking.problem.unreadable",
};

/** What the read of the MLflow database found, when it is not `present`: said in words with the reason. */
export function StoreNotice({ store, problem }: { store: StoreState; problem: Problem | null | undefined }) {
  const t = useT();
  if (store === "present") return null;
  const why = problem === null || problem === undefined ? t("views.tracking.problem.unreadable") : t(PROBLEMS[problem]);
  return (
    <p className={store === "missing" ? "notice notice-info" : "notice notice-unreadable"} role="note" data-store={store} data-problem={problem ?? "none"}>
      {store === "missing"
        ? t("views.tracking.store.missing")
        : store === "refused"
          ? t("views.tracking.store.refused", { why })
          : t("views.tracking.store.unreadable", { why })}
      <InfoChip term="concept.tracking_store" />
    </p>
  );
}

/** The notice every Tracking screen carries: read-only, and a value recorded on dev or valid data is optimistic. */
export function TrackingNotices() {
  const t = useT();
  return (
    <div className="notice notice-info" role="note" data-tracking-notices="true">
      <p data-read-only="true">{t("views.tracking.notice.read_only")}</p>
      <p data-optimistic-note="true">
        {t("views.tracking.notice.optimistic")}
        <InfoChip term="concept.optimistic_dev_value" />
      </p>
    </div>
  );
}

/** A time of the store, or "not recorded" (an absent or implausible stored time is never 1970). */
export function Stored({ value }: { value: string | null | undefined }) {
  const t = useT();
  return <Time value={value} missing={t("components.status.not_recorded")} />;
}

/** A value of the API (a name, a word) shown as it is, or "not recorded". */
export function Word({ text }: { text: string | null | undefined }) {
  const t = useT();
  return text === null || text === undefined ? (
    <span className="none">{t("components.status.not_recorded")}</span>
  ) : (
    <code data-i18n-skip="true">{text}</code>
  );
}

/** The link to the quick run a `quick/<run id>` experiment records. */
export function QuickLink({ run }: { run: string | null | undefined }) {
  const t = useT();
  if (run === null || run === undefined) return null;
  return (
    <>
      {" "}
      <ResourceLink kind="quick" id={run}>
        {t("views.tracking.quick_link")}
      </ResourceLink>
    </>
  );
}

function ExperimentRow({ item }: { item: TrackingExperimentItem }) {
  return (
    <tr data-experiment-id={item.experiment_id} data-integrity={item.integrity} data-kind={item.kind}>
      <th scope="row">
        <ResourceLink kind="tracking_experiment" id={item.experiment_id} />
        <br />
        <MlflowLink compact link={{ kind: "experiment", experiment: item.experiment_id }} />
      </th>
      <td>
        <Word text={item.experiment_name} />
        <QuickLink run={item.quick_run} />
        {item.case === null || item.case === undefined ? null : (
          <>
            {" "}
            <ResourceLink kind="case" id={item.case} />
          </>
        )}
      </td>
      <td>
        <Word text={item.kind} />
      </td>
      <td>
        <Word text={item.lifecycle} />
      </td>
      <td>
        <MeasureValue measure={item.run_count} />{" "}
      </td>
      <td>
        <MeasureValue measure={item.deleted_run_count} />{" "}
      </td>
      <td>
        <Stored value={item.created_at} />
      </td>
      <td>
        <Stored value={item.updated_at} />
      </td>
    </tr>
  );
}

function ExperimentsTable({ items }: { items: readonly TrackingExperimentItem[] }) {
  const t = useT();
  return (
    <LegendScope>
      <table className="rows" data-tracking-experiments="true">
        <caption>{t("views.tracking.experiments.caption")}</caption>
        <thead>
          <tr>
            <Col term="field.tracking_experiment">{t("views.tracking.experiments.col_id")}</Col>
            <Col term="field.tracking_experiment_name">{t("views.tracking.experiments.col_name")}</Col>
            <Col term="field.tracking_kind">{t("views.tracking.experiments.col_kind")}</Col>
            <Col term="field.tracking_lifecycle">{t("views.tracking.experiments.col_lifecycle")}</Col>
            <Col term="field.tracking_run_count">{t("views.tracking.experiments.col_runs")}</Col>
            <Col term="field.tracking_run_count">{t("views.tracking.experiments.col_deleted")}</Col>
            <Col term="dimension.created_at">{t("views.tracking.experiments.col_created")}</Col>
            <Col term="dimension.updated_at">{t("views.tracking.experiments.col_updated")}</Col>
          </tr>
        </thead>
        <tbody>
          {items.map((item, index) => (
            <ExperimentRow key={`${item.experiment_id}-${String(index)}`} item={item} />
          ))}
        </tbody>
      </table>
    </LegendScope>
  );
}

/** Runs as a table: each run id is a link to the run's own screen. */
export function TrackingRunsTable({ items }: { items: readonly TrackingRunItem[] }) {
  const t = useT();
  return (
    <LegendScope>
      <table className="rows" data-tracking-runs="true">
        <caption>{t("views.tracking.runs.caption")}</caption>
        <thead>
          <tr>
            <Col term="field.tracking_run">{t("views.tracking.runs.col_run")}</Col>
            <Col term="field.tracking_run_name">{t("views.tracking.runs.col_name")}</Col>
            <Col term="field.tracking_run_state">{t("views.tracking.runs.col_state")}</Col>
            <Col term="field.tracking_lifecycle">{t("views.tracking.runs.col_lifecycle")}</Col>
            <Col term="dimension.started_at">{t("views.tracking.runs.col_started")}</Col>
            <Col term="dimension.ended_at">{t("views.tracking.runs.col_ended")}</Col>
          </tr>
        </thead>
        <tbody>
          {items.map((item, index) => (
            <tr key={`${item.run_id}-${String(index)}`} data-run={item.run_id} data-run-state={item.run_state ?? "none"} data-integrity={item.integrity}>
              <th scope="row">
                <ResourceLink kind="tracking_run" id={item.run_id} />
                <br />
                <MlflowLink compact link={{ kind: "run", run: item.run_id, experiment: item.experiment_id }} />
              </th>
              <td>
                <Word text={item.run_name} />
              </td>
              <td>
                <StatusBadge status={item.run_state} />
              </td>
              <td>
                <Word text={item.lifecycle} />
              </td>
              <td>
                <Stored value={item.started_at} />
              </td>
              <td>
                <Stored value={item.ended_at} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </LegendScope>
  );
}

/** A value of a tag: a digest is cut with a copy control, a word or marker is shown as text. */
export function Setting({ text }: { text: string | number | null | undefined }) {
  const t = useT();
  if (text === null || text === undefined) return <span className="none">{t("views.tracking.value_unreadable")}</span>;
  if (typeof text === "number") return <Num value={text} parameter />;
  return isDigestLike(text) ? <DigestText digest={text} /> : <code data-i18n-skip="true">{text}</code>;
}

/** The versions of registered models: stage, state, aliases, the run each came from and its tags. */
export function VersionsTable({ versions, caption }: { versions: readonly TrackingVersionItem[]; caption: string }) {
  const t = useT();
  return (
    <LegendScope>
      <table className="rows" data-tracking-versions="true">
        <caption>{caption}</caption>
        <thead>
          <tr>
            <Col term="field.tracking_model">{t("views.tracking.versions.col_model")}</Col>
            <Col term="field.tracking_version">{t("views.tracking.versions.col_version")}</Col>
            <Col term="field.tracking_stage">{t("views.tracking.versions.col_stage")}</Col>
            <Col term="field.tracking_version_state">{t("views.tracking.versions.col_state")}</Col>
            <Col term="field.tracking_alias">{t("views.tracking.versions.col_aliases")}</Col>
            <Col term="field.tracking_run">{t("views.tracking.versions.col_run")}</Col>
            <Col term="concept.tracking_tags">{t("views.tracking.versions.col_tags")}</Col>
            <Col term="dimension.created_at">{t("views.tracking.versions.col_created")}</Col>
          </tr>
        </thead>
        <tbody>
          {versions.map((v, index) => (
            <tr key={`${v.model_name}-${String(v.version ?? index)}`} data-version={v.version ?? "none"} data-integrity={v.integrity}>
              <th scope="row">
                <code data-i18n-skip="true">{v.model_name}</code>
                {v.version === null || v.version === undefined ? null : (
                  <>
                    <br />
                    <MlflowLink compact link={{ kind: "model_version", model: v.model_name, version: v.version }} />
                  </>
                )}
              </th>
              <td>{v.version === null || v.version === undefined ? <span className="none">{t("components.status.not_recorded")}</span> : <Num value={v.version} />}</td>
              <td>
                <Word text={v.stage} />
              </td>
              <td>
                <Word text={v.version_state} />
              </td>
              <td>
                {v.aliases === null ? (
                  <span className="none">{t("views.tracking.value_unreadable")}</span>
                ) : v.aliases.length === 0 ? (
                  <span className="none">{t("views.tracking.versions.no_alias")}</span>
                ) : (
                  v.aliases.map((alias, position) => (
                    <code key={`${alias}-${String(position)}`} data-i18n-skip="true" data-alias={alias}>
                      {alias}{" "}
                    </code>
                  ))
                )}
                {v.aliases_more ? (
                  <p className="hint" data-aliases-more="true">
                    {t("views.tracking.versions.more_aliases")}
                  </p>
                ) : null}
              </td>
              <td>{v.run_id === null || v.run_id === undefined ? <span className="none">{t("components.status.not_recorded")}</span> : <ResourceLink kind="tracking_run" id={v.run_id} />}</td>
              <td>
                {v.tags === null ? (
                  <span className="none">{t("views.tracking.value_unreadable")}</span>
                ) : (
                  <>
                    {v.tags.map((tag) => (
                      <div key={tag.tag_name} data-version-tag={tag.tag_name}>
                        <code data-i18n-skip="true">{tag.tag_name}</code> <Setting text={tag.setting} />
                      </div>
                    ))}
                    {v.hidden_tag_count === null || v.hidden_tag_count === undefined || v.hidden_tag_count === 0 ? null : (
                      <p className="hint" data-hidden-tags="true">
                        {t("views.tracking.versions.hidden_tags")} <Num value={v.hidden_tag_count} />
                      </p>
                    )}
                  </>
                )}
              </td>
              <td>
                <Stored value={v.created_at} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </LegendScope>
  );
}

function Model({ item }: { item: TrackingModelItem }) {
  const t = useT();
  return (
    <section className="panel" data-model={item.model_name} data-integrity={item.integrity} aria-label={item.model_name}>
      <p>
        <code data-i18n-skip="true">{item.model_name}</code>
        {item.case === null || item.case === undefined ? null : (
          <>
            {" "}
            <ResourceLink kind="case" id={item.case} />
          </>
        )}{" "}
        {t("views.tracking.models.versions")} <MeasureValue measure={item.version_count} />
      </p>
      <p className="hint">
        {t("views.tracking.models.created")} <Stored value={item.created_at} /> · {t("views.tracking.models.updated")} <Stored value={item.updated_at} />
      </p>
      {item.versions === null ? (
        <p className="notice notice-unreadable" role="note" data-unreadable="true">
          {t("views.tracking.models.versions_unreadable")}
        </p>
      ) : item.versions.length === 0 ? (
        <p className="none" data-empty="true">
          {t("views.tracking.models.no_version")}
        </p>
      ) : (
        <VersionsTable versions={item.versions} caption={t("views.tracking.versions.caption")} />
      )}
      {item.versions_more ? (
        <p className="hint" data-more="true">
          {t("views.tracking.models.versions_more")}
        </p>
      ) : null}
    </section>
  );
}

/** The state of one read: loading, or a named failure with retry. */
export function Reading({ text, query }: { text: string; query: UseQueryResult }) {
  return (
    <>
      {query.isPending ? <p role="status">{text}</p> : null}
      {query.isError && query.data === undefined ? (
        <ErrorPanel
          error={query.error}
          onRetry={() => {
            void query.refetch();
          }}
        />
      ) : null}
    </>
  );
}

/** How many stored rows of this page could not be read. */
export function Refused({ measure }: { measure: Measure }) {
  const t = useT();
  return (
    <p data-refused-count="true">
      {t("views.tracking.refused")}
      <InfoChip term="metric.refused" /> <MeasureValue measure={measure} />
    </p>
  );
}

function Experiments() {
  const t = useT();
  const page = usePageState();
  const query = useTrackingExperiments({ limit: page.limit, offset: page.offset });
  const data = query.data;
  return (
    <section aria-labelledby="tracking-experiments-title" data-panel="tracking-experiments">
      <Heading level={3} id="tracking-experiments-title" term="concept.tracking_experiments">
        {t("views.tracking.experiments.title")}
      </Heading>
      {page.invalid === null ? null : (
        <p className="notice notice-warn" role="note" data-invalid-page="true">
          {page.invalid}
        </p>
      )}
      <Reading text={t("views.tracking.experiments.loading")} query={query} />
      {data === undefined ? null : (
        <>
          <FreshnessBar query={query} data={data} />
          <StoreNotice store={data.store} problem={data.problem} />
          <Refused measure={data.refused} />
          {data.items === null ? (
            <UnreadablePanel what={t("views.tracking.experiments.unreadable_what")} reason={data.total} />
          ) : data.items.length === 0 ? (
            <p className="none" data-empty="true">
              {t("views.tracking.experiments.empty")}
            </p>
          ) : (
            <ExperimentsTable items={data.items} />
          )}
          <Pager title={t("views.tracking.experiments.pager_title")} total={data.total} page={page} maxLimit={data.max_limit} count={data.items === null ? null : data.items.length} />
          <SourcesPanel sources={data.sources} />
        </>
      )}
    </section>
  );
}

function Registry() {
  const t = useT();
  const page = usePageState("models_");
  const query = useTrackingModels({ limit: page.limit, offset: page.offset });
  const data = query.data;
  return (
    <section aria-labelledby="tracking-registry-title" data-panel="tracking-registry">
      <Heading level={3} id="tracking-registry-title" term="concept.tracking_registry">
        {t("views.tracking.models.title")}
      </Heading>
      <p className="hint" data-registry-read-only="true">
        {t("views.tracking.models.hint")}
      </p>
      {page.invalid === null ? null : (
        <p className="notice notice-warn" role="note" data-invalid-page="true">
          {page.invalid}
        </p>
      )}
      <Reading text={t("views.tracking.models.loading")} query={query} />
      {data === undefined ? null : (
        <>
          <FreshnessBar query={query} data={data} />
          <StoreNotice store={data.store} problem={data.problem} />
          <Refused measure={data.refused} />
          {data.items === null ? (
            <UnreadablePanel what={t("views.tracking.models.unreadable_what")} reason={data.total} />
          ) : data.items.length === 0 ? (
            <p className="none" data-empty="true">
              {t("views.tracking.models.empty")}
            </p>
          ) : (
            data.items.map((item, index) => <Model key={`${item.model_name}-${String(index)}`} item={item} />)
          )}
          <Pager title={t("views.tracking.models.pager_title")} total={data.total} page={page} maxLimit={data.max_limit} count={data.items === null ? null : data.items.length} />
          <SourcesPanel sources={data.sources} />
        </>
      )}
    </section>
  );
}

/** Tracking: the experiments and the Model Registry of the factory's MLflow store. Read-only. */
export function Tracking() {
  const t = useT();
  return (
    <section aria-labelledby="tracking-title">
      <Heading level={2} id="tracking-title" term="screen.tracking">
        {t("views.tracking.title")}
      </Heading>
      <p className="hint">{t("views.tracking.hint")}</p>
      <MlflowLinks links={[{ kind: "home" }]} />
      <TrackingNotices />
      <NotChartedNote of={SCREEN} />
      <Experiments />
      <Registry />
    </section>
  );
}
