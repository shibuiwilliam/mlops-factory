import type { UseQueryResult } from "@tanstack/react-query";
import { useAsyncJobs, useBatchJobs } from "../api/queries";
import type { AsyncJobItem, AsyncJobStatus, AsyncJobs as AsyncJobsAnswer, BatchJobItem, BatchJobStatus } from "../api/client";
import { CASE_NAMES } from "../components/CaseList";
import { ResourceLink } from "../links/ResourceLink";
import { LegendScope } from "../components/InfoChip";
import { ErrorPanel } from "../components/ErrorPanel";
import { FreshnessBar } from "../components/FreshnessBar";
import { MeasureValue } from "../components/MeasureValue";
import { Pager } from "../components/Pager";
import { SourcesPanel } from "../components/SourcesPanel";
import { StatusBadge } from "../components/StatusBadge";
import { Time } from "../format";
import { UnreadablePanel } from "../components/UnreadablePanel";
import { useFilter, usePageState } from "../components/usePage";
import { Heading } from "../components/Heading";
import { useCaseFilter } from "../scope/useScope";
import { InfoChip, NameChip } from "../components/InfoChip";
import { Col } from "../components/Col";
import { AsyncStatusBars } from "../charts/placed/JobStates";

const JOB_STATUSES: readonly AsyncJobStatus[] = ["queued", "running", "succeeded", "failed", "cancelled", "expired", "deleted"];
const BATCH_STATUSES: readonly BatchJobStatus[] = ["running", "failed", "completed", "tolerance_exceeded", "cancelled"];

const STORE_TEXT: Record<AsyncJobsAnswer["store"], string> = {
  present: "the job store exists",
  absent: "the job store does not exist: the job API was not used here (this is not an empty list)",
  unreadable: "the job store cannot be read",
};

function optional(text: string | number | null | undefined): string {
  return text === null || text === undefined ? "not recorded" : String(text);
}

function Loading({ what, query }: { what: string; query: UseQueryResult }) {
  return (
    <>
      {query.isPending ? <p role="status">Loading {what}…</p> : null}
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

/** Asynchronous jobs as a table: each job id is a link to the job's own screen (`self`: on that screen it is the page). */
export function AsyncJobsTable({ items, self = false }: { items: readonly AsyncJobItem[]; self?: boolean }) {
  return (
    <LegendScope>
      <table className="rows" data-async-jobs="true">
        <caption>Asynchronous inference jobs, newest first</caption>
        <thead>
          <tr>
            <Col term="concept.job">Job</Col>
            <Col term="field.status">Status</Col>
            <Col term="metric.record_count">Records</Col>
            <Col term="field.client_chosen_key">Client-chosen key</Col>
            <Col term="field.release_and_candidate">Release and candidate</Col>
            <Col term="field.result_stored">Result</Col>
            <Col term="field.times">Times</Col>
          </tr>
        </thead>
        <tbody>
          {items.map((j) => (
            <tr key={j.job_id} data-job={j.job_id} data-job-status={j.status ?? "none"} data-integrity={j.integrity}>
              <th scope="row">
                {self ? <code>{j.job_id}</code> : <ResourceLink kind="job" id={j.job_id} />}
                <br />
                case {j.case === null || j.case === undefined ? "not recorded" : <ResourceLink kind="case" id={j.case} />} · attempt{" "}
                {optional(j.attempt)}
              </th>
              <td>
                <StatusBadge status={j.status} />
                {j.reason === null || j.reason === undefined ? null : (
                  <span className="hint"> {j.reason.replaceAll("_", " ")}</span>
                )}
                {j.http_status === null || j.http_status === undefined ? null : (
                  <span className="hint"> HTTP {String(j.http_status)}</span>
                )}
              </td>
              <td>
                <MeasureValue measure={j.record_count} />
              </td>
              <td>
                {j.deduplicated_by_client ? "yes (the key is not shown)" : "no, the console made one"}
              </td>
              <td>
                {j.release_id === null || j.release_id === undefined ? (
                    "release: not recorded"
                  ) : (
                    <>
                      release <ResourceLink kind="release" id={j.release_id} />
                    </>
                  )}
                <br />
                {j.candidate === null || j.candidate === undefined ? (
                  "candidate: not recorded"
                ) : (
                  <ResourceLink kind="candidate" id={j.candidate} />
                )}
                {j.model_version === null || j.model_version === undefined ? null : ` · model version ${String(j.model_version)}`}
              </td>
              <td>
                {j.result_available ? "a result is stored" : "no result is stored"}
                <br />
                <MeasureValue measure={j.result_bytes} />
              </td>
              <td>
                created <Time value={j.created_at} />
                <br />
                started <Time value={j.started_at} />
                <br />
                finished <Time value={j.finished_at} />
                <br />
                deadline <Time value={j.deadline_at} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </LegendScope>
  );
}

/** Batch jobs as a table: each job reference is a link to the job's own screen (`self`: on that screen it is the page). */
export function BatchJobsTable({ items, self = false }: { items: readonly BatchJobItem[]; self?: boolean }) {
  return (
    <LegendScope>
      <table className="rows" data-batch-jobs="true">
        <caption>Batch jobs, newest first</caption>
        <thead>
          <tr>
            <Col term="concept.job">Job</Col>
            <Col term="field.status">Status</Col>
            <Col term="metric.row_count">Rows</Col>
            <Col term="metric.chunk_count">Chunks</Col>
            <Col term="metric.committed_chunk_count">Committed chunks</Col>
            <Col term="metric.failed_row_count">Failed rows</Col>
            <Col term="concept.candidate">Candidate</Col>
            <Col term="field.times">Times</Col>
          </tr>
        </thead>
        <tbody>
          {items.map((j) => (
            <tr key={j.job_id} data-job={j.job_id} data-job-status={j.status ?? "none"} data-integrity={j.integrity}>
              <th scope="row">
                {self ? <code>{j.job_id}</code> : <ResourceLink kind="job" id={j.job_id} />}
                <br />
                case {j.case === null || j.case === undefined ? "not recorded" : <ResourceLink kind="case" id={j.case} />} · attempt{" "}
                {optional(j.attempt)}
              </th>
              <td>
                <StatusBadge status={j.status} />
                {j.cancel_requested ? <span className="flag"> cancel requested</span> : null}
              </td>
              <td>
                <MeasureValue measure={j.row_count} />
              </td>
              <td>
                <MeasureValue measure={j.chunk_count} />
              </td>
              <td>
                <MeasureValue measure={j.committed_chunk_count} />
              </td>
              <td>
                <MeasureValue measure={j.failed_row_count} />
              </td>
              <td>
                {j.candidate === null || j.candidate === undefined ? "not recorded" : <ResourceLink kind="candidate" id={j.candidate} />}
              </td>
              <td>
                created <Time value={j.created_at} />
                <br />
                ended <Time value={j.ended_at} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </LegendScope>
  );
}

function AsyncPanel() {
  const page = usePageState();
  const { value: caseFilter, set: setCaseFilter, locked: caseLocked, forQuery: caseForQuery } = useCaseFilter();
  const [statusFilter, setStatusFilter] = useFilter("status", JOB_STATUSES);
  const query = useAsyncJobs({ limit: page.limit, offset: page.offset, case: caseForQuery, status: statusFilter });
  const data = query.data;
  return (
    <section aria-labelledby="jobs-async" className="panel" data-panel="async-jobs">
      <Heading level={3} id="jobs-async" term="concept.async_job">
        Asynchronous inference jobs
      </Heading>
      <p className="hint">
        State and counts only. A job&apos;s records, its result, its owner and its idempotency key are never shown,
        nor anything derived from the key: only whether the client chose one.
      </p>
      <div className="filters">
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
        <InfoChip term="control.case_filter" />{" "}
        <label>
          Status{" "}
          <select
            value={statusFilter ?? ""}
            onChange={(event) => {
              setStatusFilter(JOB_STATUSES.find((s) => s === event.target.value));
            }}
          >
            <option value="">all statuses</option>
            {JOB_STATUSES.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
        </label>
        <InfoChip term="control.status_filter" />
      </div>
      {page.invalid === null ? null : (
        <p className="notice notice-warn" role="note" data-invalid-page="true">
          {page.invalid}
        </p>
      )}
      <Loading what="the jobs" query={query} />
      {data === undefined ? null : (
        <>
          <FreshnessBar query={query} data={data} />
          <p data-job-store={data.store}>
            Job store:
            <InfoChip term="concept.job_store" /> <StatusBadge status={data.store} /> <span className="hint">{STORE_TEXT[data.store]}</span>
          </p>
          {data.status_counts === null ? null : (
            <ul className="plain" data-status-counts="true">
              <li className="hint">
                Counts cover every status of {caseFilter === undefined ? "all cases" : `case ${caseFilter}`}; the status
                filter does not change them.
              </li>
              {data.status_counts.map((c) => (
                <li key={c.status}>
                  {c.status}
                  <NameChip kind="word" name={c.status} />: <MeasureValue measure={c.count} />
                </li>
              ))}
            </ul>
          )}
          <AsyncStatusBars counts={data.status_counts} store={data.store} caseFilter={caseFilter} level={4} />
          <p data-refused-count="true">
            Jobs that could not be read:
            <InfoChip term="metric.refused" /> <MeasureValue measure={data.refused} />
          </p>
          {data.items === null ? (
            <UnreadablePanel what="Asynchronous jobs" reason={data.total} />
          ) : data.items.length === 0 ? (
            <p className="none" data-empty="true">
              No job on this page.
            </p>
          ) : (
            <AsyncJobsTable items={data.items} />
          )}
          <Pager
            title="Asynchronous jobs"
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

function BatchPanel() {
  const page = usePageState("batch");
  const [statusFilter, setStatusFilter] = useFilter("batchstatus", BATCH_STATUSES);
  const query = useBatchJobs({ limit: page.limit, offset: page.offset, status: statusFilter });
  const data = query.data;
  return (
    <section aria-labelledby="jobs-batch" className="panel" data-panel="batch-jobs">
      <Heading level={3} id="jobs-batch" term="concept.batch_job">
        Batch jobs
      </Heading>
      <p className="hint">State and counts of rows and chunks only: never a row, a score or an error text.</p>
      <label>
        Status{" "}
        <select
          value={statusFilter ?? ""}
          onChange={(event) => {
            setStatusFilter(BATCH_STATUSES.find((s) => s === event.target.value));
          }}
        >
          <option value="">all statuses</option>
          {BATCH_STATUSES.map((s) => (
            <option key={s} value={s}>
              {s.replaceAll("_", " ")}
            </option>
          ))}
        </select>
      </label>
      <InfoChip term="control.status_filter" />
      <Loading what="the batch jobs" query={query} />
      {data === undefined ? null : (
        <>
          <FreshnessBar query={query} data={data} />
          <p data-refused-count="true">
            Batch jobs that could not be read:
            <InfoChip term="metric.refused" /> <MeasureValue measure={data.refused} />
          </p>
          {data.items === null ? (
            <UnreadablePanel what="Batch jobs" reason={data.total} />
          ) : data.items.length === 0 ? (
            <p className="none" data-empty="true">
              No batch job on this page.
            </p>
          ) : (
            <BatchJobsTable items={data.items} />
          )}
          <Pager
            title="Batch jobs"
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

/** Inference jobs: the asynchronous job API's jobs and the batch jobs. Read-only. */
export function AsyncJobs() {
  return (
    <section aria-labelledby="jobs-title">
      <Heading level={2} id="jobs-title" term="screen.jobs">
        Inference jobs
      </Heading>
      <AsyncPanel />
      <BatchPanel />
    </section>
  );
}
