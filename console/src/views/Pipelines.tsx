import { usePipelines } from "../api/queries";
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
import { measuredNumber } from "../components/measure";
import { StageFlowOf } from "../charts/placed/Stages";

const STAGE_NOTE: Record<StageItem["status"], string> = {
  pending: "not started",
  running: "running per the ledger (liveness not checked)",
  ran: "ran (a new run of the stage)",
  hit: "cache hit: reused from the stage cache, not a new training",
  failed: "failed",
  cancelled: "cancelled",
  unknown: "status not recognised (not shown as a failure)",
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
  return (
    <LegendScope>
      <table className="rows" data-workflow={workflow.workflow_id}>
        <caption>Stages of {workflow.workflow_id}</caption>
        <thead>
          <tr>
            <Col term="field.stage">Stage</Col>
            <Col term="field.status">Status</Col>
            <Col term="field.trained">Trained</Col>
            <Col term="field.cache_key">Cache key</Col>
            <Col term="metric.wall_seconds">Time</Col>
            <Col term="metric.peak_rss_mib">Peak memory</Col>
            <Col term="field.reason">Reason</Col>
          </tr>
        </thead>
        <tbody>
          {workflow.stages.map((stage) => (
            <tr key={stage.stage} data-stage={stage.stage} data-stage-status={stage.status}>
              <th scope="row">{stage.stage}</th>
              <td>
                <StatusBadge status={stage.status} /> <span className="hint">{STAGE_NOTE[stage.status]}</span>
              </td>
              <td>{stage.trained ? "yes: a new training ran" : "no"}</td>
              <td>
                {stage.cache_key_digest === null || stage.cache_key_digest === undefined ? (
                  <span className="none">not recorded</span>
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
                {stage.reason === null || stage.reason === undefined ? "none" : stage.reason.replaceAll("_", " ")}
                {stage.quarantined ? <span className="flag flag-refused"> outputs quarantined</span> : null}
                {stage.job_id === null || stage.job_id === undefined ? null : (
                  <span className="hint">
                    {" "}
                    job{" "}
                    <ResourceLink
                      kind="job"
                      id={stage.job_id}
                      unreadable={knownJobs.has(stage.job_id) ? undefined : "this job's record was not read, so its page is not known to exist"}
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
  const jobs = knownJobs ?? jobsKnownFromStages(workflow);
  const name = self ? <code>{workflow.workflow_id}</code> : <ResourceLink kind="workflow" id={workflow.workflow_id} />;
  if (workflow.integrity === "unreadable") {
    return (
      <article className="panel" data-workflow-card={workflow.workflow_id} data-integrity="unreadable">
        <Heading level={4} term="concept.workflow">
          {self ? workflow.workflow_id : name}
        </Heading>
        <p className="notice notice-unreadable" role="note">
          Unreadable: the recorded facts of this workflow cannot be read, so nothing is shown for it.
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
        <Fact label="Status basis" term="field.status_basis">
          {workflow.status === "running"
            ? "ledger: a stage job is active (liveness not checked: a dead worker would still show running)"
            : "last state the ledger recorded"}
        </Fact>
        <Fact label="Case" term="field.case">
          {workflow.case === null || workflow.case === undefined ? "not recorded" : <ResourceLink kind="case" id={workflow.case} />}
        </Fact>
        <Fact label="Reason" term="field.reason">
          {workflow.reason === null || workflow.reason === undefined ? "none" : workflow.reason.replaceAll("_", " ")}
        </Fact>
        <Fact label="Attempt" term="metric.attempt">
          {workflow.attempt === null || workflow.attempt === undefined ? "not recorded" : String(workflow.attempt)}
        </Fact>
        <Fact label="Started" term="dimension.started_at">
          <Time value={workflow.started_at} />
        </Fact>
        <Fact label="Ended" term="dimension.ended_at">
          <Time value={workflow.ended_at} />
        </Fact>
        <Fact label="Request" term="field.request_digest">
          {workflow.request_digest === null || workflow.request_digest === undefined ? (
            <span className="none">not recorded</span>
          ) : (
            <DigestText digest={workflow.request_digest} />
          )}
        </Fact>
        <Fact label="New trainings" term="metric.training_runs">
          <span data-training-runs="true">
            <MeasureValue measure={workflow.training_runs} />
          </span>
        </Fact>
        <Fact label="Cache hits" term="metric.cache_hits">
          <span data-cache-hits="true">
            <MeasureValue measure={workflow.cache_hits} />
          </span>
        </Fact>
        <Fact label="Temporal UI" term="field.temporal_ui">
          {workflow.temporal_ui === null || workflow.temporal_ui === undefined ? (
            <span className="none">not available (see the Temporal server note above)</span>
          ) : (
            <code data-temporal-ui="true">{workflow.temporal_ui}</code>
          )}
        </Fact>
      </dl>
      <StageFlowOf workflow={workflow} />
      <StageTable workflow={workflow} knownJobs={jobs} />
    </article>
  );
}

function TemporalPanel({ data }: { data: PipelinesAnswer }) {
  const t = data.temporal;
  return (
    <section aria-labelledby="pipelines-temporal" className="panel" data-panel="temporal">
      <Heading level={3} id="pipelines-temporal" term="concept.temporal_server">
        Temporal server
      </Heading>
      <p data-temporal-server={t.server}>
        Server:
        <InfoChip term="concept.temporal_server" /> <StatusBadge status={t.server} />
        {t.note === null || t.note === undefined ? null : <span className="hint"> {t.note}</span>}
      </p>
      {t.ui_url === null || t.ui_url === undefined ? null : (
        <p>
          Temporal UI (this machine only): <code data-temporal-ui-base="true">{t.ui_url}</code>{" "}
          <span className="hint">
            Open it in your browser yourself: the console does not embed it and does not link to it.
          </span>
        </p>
      )}
      <p className="hint">
        Workflow states below come from the ledger&apos;s record of each workflow, not from Temporal&apos;s own history.
      </p>
    </section>
  );
}

/** The runner record names a workflow that may be on another page of the list: it is a link only when the list holds it. */
function knownWorkflow(data: PipelinesAnswer, id: string): string | undefined {
  const listed = data.items?.some((w) => w.workflow_id === id && w.integrity === "ok") === true;
  return listed ? undefined : "this workflow is not on this page of the list, so its page is not known to exist";
}

function RunnerRecords({ data }: { data: PipelinesAnswer }) {
  if (data.last_runs.length === 0) return null;
  return (
    <section aria-labelledby="pipelines-last" className="panel" data-panel="last-runs">
      <Heading level={3} id="pipelines-last" term="concept.latest_runs">
        Latest run of each case
      </Heading>
      <LegendScope>
        <table className="rows">
          <caption>Latest pipeline run record of each case</caption>
          <thead>
            <tr>
              <Col term="field.case">Case</Col>
              <Col term="concept.workflow">Workflow</Col>
              <Col term="field.status">Status</Col>
              <Col term="metric.exit_code">Exit code</Col>
              <Col term="metric.training_runs">New trainings</Col>
              <Col term="metric.wall_seconds">Time</Col>
              <Col term="field.stages_ran">Stages that ran</Col>
              <Col term="metric.cache_hits">Cache hits</Col>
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
                    "not recorded"
                  ) : (
                    <ResourceLink kind="workflow" id={r.workflow_id} unreadable={knownWorkflow(data, r.workflow_id)} />
                  )}
                </td>
                <td>
                  <StatusBadge status={r.integrity === "unreadable" ? "unreadable" : r.status} />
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
                <td>{r.ran_stages.length === 0 ? "none" : r.ran_stages.join(", ")}</td>
                <td>{r.cache_hit_stages.length === 0 ? "none" : r.cache_hit_stages.join(", ")}</td>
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
  const page = usePageState();
  const { value: caseFilter, set: setCaseFilter, locked: caseLocked, forQuery: caseForQuery } = useCaseFilter();
  const query = usePipelines({ limit: page.limit, offset: page.offset, case: caseForQuery });
  const data = query.data;
  return (
    <section aria-labelledby="pipelines-title">
      <Heading level={2} id="pipelines-title" term="screen.pipelines">
        Pipelines
      </Heading>
      <p className="hint">
        A cache hit reused an earlier result: it is not a new training and it spent no time or memory.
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
      {query.isPending ? <p role="status">Loading the pipelines…</p> : null}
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
            Workflows that could not be read:
            <InfoChip term="metric.refused" /> <MeasureValue measure={data.refused} />
          </p>
          <section aria-labelledby="pipelines-workflows" className="panel" data-panel="workflows">
            <Heading level={3} id="pipelines-workflows" term="concept.workflow">
              Workflows
            </Heading>
            {data.items === null ? (
              <UnreadablePanel what="Workflows" reason={data.total} />
            ) : data.items.length === 0 ? (
              <p className="none" data-empty="true">
                No workflow has been recorded.
              </p>
            ) : (
              data.items.map((workflow) => <WorkflowCard key={workflow.workflow_id} workflow={workflow} />)
            )}
            <Pager
              title="Workflows"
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
