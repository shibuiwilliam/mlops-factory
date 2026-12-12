import { usePipelines } from "../api/queries";
import { useT, type MessageKey, type Translate } from "../i18n";
import type { Pipelines as PipelinesAnswer, StageItem, WorkflowItem } from "../api/client";
import { CASE_NAMES } from "../components/CaseList";
import { DigestText } from "../components/DigestText";
import { ErrorPanel } from "../components/ErrorPanel";
import { FreshnessBar } from "../components/FreshnessBar";
import { MeasureValue } from "../components/MeasureValue";
import { Pager } from "../components/Pager";
import { SourcesPanel } from "../components/SourcesPanel";
import { StatusBadge } from "../components/StatusBadge";
import { Time } from "../format";
import { UnreadablePanel } from "../components/UnreadablePanel";
import { usePageState } from "../components/usePage";
import { Heading } from "../components/Heading";
import { useCaseFilter } from "../scope/useScope";
import { InfoChip, LegendScope } from "../components/InfoChip";
import { Col } from "../components/Col";
import { Fact } from "../components/Fact";
import { ResourceLink } from "../links/ResourceLink";
import { TemporalLink, TemporalWriteNote, linkable, reasonOf, useTemporalUi } from "../links/TemporalLink";
import { measuredNumber } from "../components/measure";
import { StageFlowOf } from "../charts/placed/Stages";

/** The state shown for a record that cannot be read (a ledger state name, not text). */
const UNREADABLE = "unreadable";

const STAGE_NOTE: Record<StageItem["status"], MessageKey> = {
  pending: "views.pipelines.stage_note.pending",
  running: "views.pipelines.stage_note.running",
  ran: "views.pipelines.stage_note.ran",
  hit: "views.pipelines.stage_note.hit",
  failed: "views.pipelines.stage_note.failed",
  cancelled: "views.pipelines.stage_note.cancelled",
  unknown: "views.pipelines.stage_note.unknown",
};

/** The ledger jobs a workflow's stages ran that the screen KNOWS exist: a stage that has a measured wall time read its job's record. */
function jobsKnownFromStages(workflow: WorkflowItem): ReadonlySet<string> {
  const known = new Set<string>();
  for (const stage of workflow.stages) {
    if (stage.job_id !== null && stage.job_id !== undefined && measuredNumber(stage.wall_seconds) !== null) known.add(stage.job_id);
  }
  return known;
}

function StageTable({ workflow, knownJobs }: { workflow: WorkflowItem; knownJobs: ReadonlySet<string> }) {
  const t = useT();
  return (
    <LegendScope>
      <table className="rows" data-workflow={workflow.workflow_id}>
        <caption>{t("views.pipelines.stages.caption", { workflow: workflow.workflow_id })}</caption>
        <thead>
          <tr>
            <Col term="field.stage">{t("views.pipelines.stages.col_stage")}</Col>
            <Col term="field.status">{t("views.pipelines.stages.col_status")}</Col>
            <Col term="field.trained">{t("views.pipelines.stages.col_trained")}</Col>
            <Col term="field.cache_key">{t("views.pipelines.stages.col_cache_key")}</Col>
            <Col term="metric.wall_seconds">{t("views.pipelines.stages.col_time")}</Col>
            <Col term="metric.peak_rss_mib">{t("views.pipelines.stages.col_peak_memory")}</Col>
            <Col term="field.reason">{t("views.pipelines.stages.col_reason")}</Col>
          </tr>
        </thead>
        <tbody>
          {workflow.stages.map((stage) => (
            <tr key={stage.stage} data-stage={stage.stage} data-stage-status={stage.status}>
              <th scope="row">{stage.stage}</th>
              <td>
                <StatusBadge status={stage.status} /> <span className="hint">{t(STAGE_NOTE[stage.status])}</span>
              </td>
              <td>{stage.trained ? t("views.pipelines.stages.trained_yes") : t("views.pipelines.stages.trained_no")}</td>
              <td>
                {stage.cache_key_digest === null || stage.cache_key_digest === undefined ? (
                  <span className="none">{t("views.pipelines.not_recorded")}</span>
                ) : (
                  <DigestText digest={stage.cache_key_digest} />
                )}
              </td>
              <td>
                <MeasureValue measure={stage.wall_seconds} />
              </td>
              <td>
                <MeasureValue measure={stage.peak_rss_mib} />
              </td>
              <td>
                {stage.reason === null || stage.reason === undefined ? t("views.pipelines.none") : stage.reason.replaceAll("_", " ")}
                {stage.quarantined ? <span className="flag flag-refused"> {t("views.pipelines.stages.quarantined")}</span> : null}
                {stage.job_id === null || stage.job_id === undefined ? null : (
                  <span className="hint">
                    {" "}
                    {t("views.pipelines.stages.job")}{" "}
                    <ResourceLink
                      kind="job"
                      id={stage.job_id}
                      unreadable={knownJobs.has(stage.job_id) ? undefined : t("views.pipelines.stages.job_unknown")}
                    />
                  </span>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </LegendScope>
  );
}

/**
 * One workflow: its facts and its stages. In the list its id is a link to the workflow's own screen (`self` false); on
 * that screen it is the page itself. `knownJobs` are the ledger jobs of its stages that are known to exist (a link to a
 * job that may not exist would be a dead link, so the others are text with the reason).
 */
export function WorkflowCard({
  workflow,
  self = false,
  knownJobs,
}: {
  workflow: WorkflowItem;
  self?: boolean;
  knownJobs?: ReadonlySet<string>;
}) {
  const t = useT();
  const jobs = knownJobs ?? jobsKnownFromStages(workflow);
  const name = self ? <code>{workflow.workflow_id}</code> : <ResourceLink kind="workflow" id={workflow.workflow_id} />;
  if (workflow.integrity === "unreadable") {
    return (
      <article className="panel" data-workflow-card={workflow.workflow_id} data-integrity="unreadable">
        <Heading level={4} term="concept.workflow">
          {self ? workflow.workflow_id : name}
        </Heading>
        <p className="notice notice-unreadable" role="note">
          {t("views.pipelines.card.unreadable")}
        </p>
      </article>
    );
  }
  return (
    <article className="panel" data-workflow-card={workflow.workflow_id} data-workflow-status={workflow.status}>
      <Heading level={4} term="concept.workflow">
        {name} <StatusBadge status={workflow.status} />
      </Heading>
      <dl className="facts">
        <Fact label={t("views.pipelines.card.status_basis")} term="field.status_basis">
          {workflow.status === "running" ? t("views.pipelines.card.basis_running") : t("views.pipelines.card.basis_recorded")}
        </Fact>
        <Fact label={t("views.pipelines.card.case")} term="field.case">
          {workflow.case === null || workflow.case === undefined ? t("views.pipelines.not_recorded") : <ResourceLink kind="case" id={workflow.case} />}
        </Fact>
        <Fact label={t("views.pipelines.card.reason")} term="field.reason">
          {workflow.reason === null || workflow.reason === undefined ? (
            t("views.pipelines.none")
          ) : (
            <span data-i18n-skip>{workflow.reason.replaceAll("_", " ")}</span>
          )}
        </Fact>
        <Fact label={t("views.pipelines.card.attempt")} term="metric.attempt">
          {workflow.attempt === null || workflow.attempt === undefined ? t("views.pipelines.not_recorded") : String(workflow.attempt)}
        </Fact>
        <Fact label={t("views.pipelines.card.started")} term="dimension.started_at">
          <Time value={workflow.started_at} />
        </Fact>
        <Fact label={t("views.pipelines.card.ended")} term="dimension.ended_at">
          <Time value={workflow.ended_at} />
        </Fact>
        <Fact label={t("views.pipelines.card.request")} term="field.request_digest">
          {workflow.request_digest === null || workflow.request_digest === undefined ? (
            <span className="none">{t("views.pipelines.not_recorded")}</span>
          ) : (
            <DigestText digest={workflow.request_digest} />
          )}
        </Fact>
        <Fact label={t("views.pipelines.card.new_trainings")} term="metric.training_runs">
          <span data-training-runs="true">
            <MeasureValue measure={workflow.training_runs} />
          </span>
        </Fact>
        <Fact label={t("views.pipelines.card.cache_hits")} term="metric.cache_hits">
          <span data-cache-hits="true">
            <MeasureValue measure={workflow.cache_hits} />
          </span>
        </Fact>
        <Fact label={t("views.pipelines.card.temporal_ui")} term="field.temporal_ui">
          {linkable({ workflow: workflow.workflow_id, run: workflow.run_id }) ? (
            <TemporalLink ids={{ workflow: workflow.workflow_id, run: workflow.run_id }} />
          ) : (
            <span className="none">{t("views.pipelines.card.temporal_ui_none")}</span>
          )}
        </Fact>
      </dl>
      <StageFlowOf workflow={workflow} />
      <StageTable workflow={workflow} knownJobs={jobs} />
    </article>
  );
}

function TemporalPanel({ data }: { data: PipelinesAnswer }) {
  const t = useT();
  const temporal = data.temporal;
  const ui = useTemporalUi();
  return (
    <section aria-labelledby="pipelines-temporal" className="panel" data-panel="temporal">
      <Heading level={3} id="pipelines-temporal" term="concept.temporal_server">
        {t("views.pipelines.temporal.heading")}
      </Heading>
      <p data-temporal-server={temporal.server}>
        {t("views.pipelines.temporal.server")}
        <InfoChip term="concept.temporal_server" /> <StatusBadge status={temporal.server} />
        {temporal.note === null || temporal.note === undefined ? null : (
          <span className="hint" data-i18n-skip>
            {" "}
            {temporal.note}
          </span>
        )}
      </p>
      {/* the address shown is the one the links use: the stronger reading of the server's record and process (`/api/temporal/server`), not this answer's own `ui_url` */}
      {ui.status === "up" ? (
        <p>
          {t("views.pipelines.temporal.ui")} <code data-temporal-ui-base="true">{ui.base}</code>{" "}
          <span className="hint">{t("views.pipelines.temporal.ui_hint")}</span>
        </p>
      ) : (
        <p className="hint" data-external-link="none" data-temporal-link-server={ui.status}>
          {t(reasonOf(ui))}
        </p>
      )}
      <TemporalWriteNote />
      <p className="hint">{t("views.pipelines.temporal.states_hint")}</p>
    </section>
  );
}

/** The runner record names a workflow that may be on another page of the list: it is a link only when the list holds it. */
function knownWorkflow(t: Translate, data: PipelinesAnswer, id: string): string | undefined {
  const listed = data.items?.some((w) => w.workflow_id === id && w.integrity === "ok") === true;
  return listed ? undefined : t("views.pipelines.known_workflow");
}

function RunnerRecords({ data }: { data: PipelinesAnswer }) {
  const t = useT();
  if (data.last_runs.length === 0) return null;
  return (
    <section aria-labelledby="pipelines-last" className="panel" data-panel="last-runs">
      <Heading level={3} id="pipelines-last" term="concept.latest_runs">
        {t("views.pipelines.last.heading")}
      </Heading>
      <LegendScope>
        <table className="rows">
          <caption>{t("views.pipelines.last.caption")}</caption>
          <thead>
            <tr>
              <Col term="field.case">{t("views.pipelines.last.col_case")}</Col>
              <Col term="concept.workflow">{t("views.pipelines.last.col_workflow")}</Col>
              <Col term="field.status">{t("views.pipelines.last.col_status")}</Col>
              <Col term="metric.exit_code">{t("views.pipelines.last.col_exit_code")}</Col>
              <Col term="metric.training_runs">{t("views.pipelines.last.col_new_trainings")}</Col>
              <Col term="metric.wall_seconds">{t("views.pipelines.last.col_time")}</Col>
              <Col term="field.stages_ran">{t("views.pipelines.last.col_stages_ran")}</Col>
              <Col term="metric.cache_hits">{t("views.pipelines.last.col_cache_hits")}</Col>
            </tr>
          </thead>
          <tbody>
            {data.last_runs.map((r) => (
              <tr key={r.case} data-integrity={r.integrity}>
                <th scope="row">
                  <ResourceLink kind="case" id={r.case} />
                </th>
                <td>
                  {r.workflow_id === null || r.workflow_id === undefined ? (
                    t("views.pipelines.not_recorded")
                  ) : (
                    <ResourceLink kind="workflow" id={r.workflow_id} unreadable={knownWorkflow(t, data, r.workflow_id)} />
                  )}
                </td>
                <td>
                  <StatusBadge status={r.integrity === "unreadable" ? UNREADABLE : r.status} />
                </td>
                <td>
                  <MeasureValue measure={r.exit_code} />
                </td>
                <td>
                  <MeasureValue measure={r.training_runs} />
                </td>
                <td>
                  <MeasureValue measure={r.wall_seconds} />
                </td>
                <td>{r.ran_stages.length === 0 ? t("views.pipelines.none") : r.ran_stages.join(", ")}</td>
                <td>{r.cache_hit_stages.length === 0 ? t("views.pipelines.none") : r.cache_hit_stages.join(", ")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </LegendScope>
    </section>
  );
}

/** Pipelines: the Temporal server, the workflows (state, stages, cache hits, time, memory) and the latest runs. */
export function Pipelines() {
  const t = useT();
  const page = usePageState();
  const { value: caseFilter, set: setCaseFilter, locked: caseLocked, forQuery: caseForQuery } = useCaseFilter();
  const query = usePipelines({ limit: page.limit, offset: page.offset, case: caseForQuery });
  const data = query.data;
  return (
    <section aria-labelledby="pipelines-title">
      <Heading level={2} id="pipelines-title" term="screen.pipelines">
        {t("views.pipelines.title")}
      </Heading>
      <p className="hint">{t("views.pipelines.hint")}</p>
      <label>
        {t("views.pipelines.case")}{" "}
        <select
          value={caseFilter ?? ""}
          disabled={caseLocked}
          onChange={(event) => {
            setCaseFilter(CASE_NAMES.find((c) => c === event.target.value));
          }}
        >
          <option value="">{t("views.pipelines.all_cases")}</option>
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
      {query.isPending ? <p role="status">{t("views.pipelines.loading")}</p> : null}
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
          <TemporalPanel data={data} />
          <p data-refused-count="true">
            {t("views.pipelines.refused")}
            <InfoChip term="metric.refused" /> <MeasureValue measure={data.refused} />
          </p>
          <section aria-labelledby="pipelines-workflows" className="panel" data-panel="workflows">
            <Heading level={3} id="pipelines-workflows" term="concept.workflow">
              {t("views.pipelines.workflows.heading")}
            </Heading>
            {data.items === null ? (
              <UnreadablePanel what={t("views.pipelines.workflows.unreadable_what")} reason={data.total} />
            ) : data.items.length === 0 ? (
              <p className="none" data-empty="true">
                {t("views.pipelines.workflows.empty")}
              </p>
            ) : (
              data.items.map((workflow) => <WorkflowCard key={workflow.workflow_id} workflow={workflow} />)
            )}
            <Pager
              title={t("views.pipelines.workflows.pager_title")}
              total={data.total}
              page={page}
              maxLimit={data.max_limit}
              count={data.items === null ? null : data.items.length}
            />
          </section>
          <RunnerRecords data={data} />
          <SourcesPanel sources={data.sources} />
        </>
      )}
    </section>
  );
}
