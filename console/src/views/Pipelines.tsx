import { usePipelines } from "../api/queries";
import type { Pipelines as PipelinesAnswer, StageItem, WorkflowItem } from "../api/client";
import { CASE_NAMES } from "../components/CaseList";
import { DigestText } from "../components/DigestText";
import { ErrorPanel } from "../components/ErrorPanel";
import { FreshnessBar } from "../components/FreshnessBar";
import { MeasureValue } from "../components/MeasureValue";
import { Pager } from "../components/Pager";
import { SourcesPanel } from "../components/SourcesPanel";
import { StatusBadge, timeText } from "../components/StatusBadge";
import { UnreadablePanel } from "../components/UnreadablePanel";
import { useFilter, usePageState } from "../components/usePage";

const STAGE_NOTE: Record<StageItem["status"], string> = {
  pending: "not started",
  running: "running per the ledger (liveness not checked)",
  ran: "ran (a new run of the stage)",
  hit: "cache hit: reused from the stage cache, not a new training",
  failed: "failed",
  cancelled: "cancelled",
  unknown: "status not recognised (not shown as a failure)",
};

function StageTable({ workflow }: { workflow: WorkflowItem }) {
  return (
    <table className="rows" data-workflow={workflow.workflow_id}>
      <caption>Stages of {workflow.workflow_id}</caption>
      <thead>
        <tr>
          <th scope="col">Stage</th>
          <th scope="col">Status</th>
          <th scope="col">Trained</th>
          <th scope="col">Cache key</th>
          <th scope="col">Time</th>
          <th scope="col">Peak memory</th>
          <th scope="col">Reason</th>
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
              {stage.job_id === null || stage.job_id === undefined ? null : <span className="hint"> job {stage.job_id}</span>}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Workflow({ workflow }: { workflow: WorkflowItem }) {
  if (workflow.integrity === "unreadable") {
    return (
      <article className="panel" data-workflow-card={workflow.workflow_id} data-integrity="unreadable">
        <h4>{workflow.workflow_id}</h4>
        <p className="notice notice-unreadable" role="note">
          Unreadable: the recorded facts of this workflow cannot be read, so nothing is shown for it.
        </p>
      </article>
    );
  }
  return (
    <article className="panel" data-workflow-card={workflow.workflow_id} data-workflow-status={workflow.status}>
      <h4>
        <code>{workflow.workflow_id}</code> <StatusBadge status={workflow.status} />
      </h4>
      <dl className="facts">
        <dt>Status basis</dt>
        <dd>
          {workflow.status === "running"
            ? "ledger: a stage job is active (liveness not checked: a dead worker would still show running)"
            : "last state the ledger recorded"}
        </dd>
        <dt>Case</dt>
        <dd>{workflow.case ?? "not recorded"}</dd>
        <dt>Reason</dt>
        <dd>{workflow.reason === null || workflow.reason === undefined ? "none" : workflow.reason.replaceAll("_", " ")}</dd>
        <dt>Attempt</dt>
        <dd>{workflow.attempt === null || workflow.attempt === undefined ? "not recorded" : String(workflow.attempt)}</dd>
        <dt>Started</dt>
        <dd>{timeText(workflow.started_at)}</dd>
        <dt>Ended</dt>
        <dd>{timeText(workflow.ended_at)}</dd>
        <dt>Request</dt>
        <dd>
          {workflow.request_digest === null || workflow.request_digest === undefined ? (
            <span className="none">not recorded</span>
          ) : (
            <DigestText digest={workflow.request_digest} />
          )}
        </dd>
        <dt>New trainings</dt>
        <dd data-training-runs="true">
          <MeasureValue measure={workflow.training_runs} />
        </dd>
        <dt>Cache hits</dt>
        <dd data-cache-hits="true">
          <MeasureValue measure={workflow.cache_hits} />
        </dd>
        <dt>Temporal UI</dt>
        <dd>
          {workflow.temporal_ui === null || workflow.temporal_ui === undefined ? (
            <span className="none">not available (see the Temporal server note above)</span>
          ) : (
            <code data-temporal-ui="true">{workflow.temporal_ui}</code>
          )}
        </dd>
      </dl>
      <StageTable workflow={workflow} />
    </article>
  );
}

function TemporalPanel({ data }: { data: PipelinesAnswer }) {
  const t = data.temporal;
  return (
    <section aria-labelledby="pipelines-temporal" className="panel" data-panel="temporal">
      <h3 id="pipelines-temporal">Temporal server</h3>
      <p data-temporal-server={t.server}>
        Server: <StatusBadge status={t.server} />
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

function RunnerRecords({ data }: { data: PipelinesAnswer }) {
  if (data.last_runs.length === 0) return null;
  return (
    <section aria-labelledby="pipelines-last" className="panel" data-panel="last-runs">
      <h3 id="pipelines-last">Latest run of each case</h3>
      <table className="rows">
        <caption>Latest pipeline run record of each case</caption>
        <thead>
          <tr>
            <th scope="col">Case</th>
            <th scope="col">Workflow</th>
            <th scope="col">Status</th>
            <th scope="col">Exit code</th>
            <th scope="col">New trainings</th>
            <th scope="col">Time</th>
            <th scope="col">Stages that ran</th>
            <th scope="col">Cache hits</th>
          </tr>
        </thead>
        <tbody>
          {data.last_runs.map((r) => (
            <tr key={r.case} data-integrity={r.integrity}>
              <th scope="row">{r.case}</th>
              <td>{r.workflow_id === null || r.workflow_id === undefined ? "not recorded" : <code>{r.workflow_id}</code>}</td>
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
    </section>
  );
}

/** Pipelines: the Temporal server, the workflows (state, stages, cache hits, time, memory) and the latest runs. */
export function Pipelines() {
  const page = usePageState();
  const [caseFilter, setCaseFilter] = useFilter("case", CASE_NAMES);
  const query = usePipelines({ limit: page.limit, offset: page.offset, case: caseFilter });
  const data = query.data;
  return (
    <section aria-labelledby="pipelines-title">
      <h2 id="pipelines-title">Pipelines</h2>
      <p className="hint">
        A cache hit reused an earlier result: it is not a new training and it spent no time or memory.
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
            Workflows that could not be read: <MeasureValue measure={data.refused} />
          </p>
          <section aria-labelledby="pipelines-workflows" className="panel" data-panel="workflows">
            <h3 id="pipelines-workflows">Workflows</h3>
            {data.items === null ? (
              <UnreadablePanel what="Workflows" reason={data.total} />
            ) : data.items.length === 0 ? (
              <p className="none" data-empty="true">
                No workflow has been recorded.
              </p>
            ) : (
              data.items.map((workflow) => <Workflow key={workflow.workflow_id} workflow={workflow} />)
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
