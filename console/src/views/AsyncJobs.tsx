import type { UseQueryResult } from "@tanstack/react-query";
import { useAsyncJobs, useBatchJobs } from "../api/queries";
import type { AsyncJobStatus, AsyncJobs as AsyncJobsAnswer, BatchJobStatus } from "../api/client";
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

function AsyncPanel() {
  const page = usePageState();
  const [caseFilter, setCaseFilter] = useFilter("case", CASE_NAMES);
  const [statusFilter, setStatusFilter] = useFilter("status", JOB_STATUSES);
  const query = useAsyncJobs({ limit: page.limit, offset: page.offset, case: caseFilter, status: statusFilter });
  const data = query.data;
  return (
    <section aria-labelledby="jobs-async" className="panel" data-panel="async-jobs">
      <h3 id="jobs-async">Asynchronous inference jobs</h3>
      <p className="hint">
        State and counts only. A job&apos;s records, its result, its owner and its idempotency key are never shown,
        nor anything derived from the key: only whether the client chose one.
      </p>
      <div className="filters">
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
        </label>{" "}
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
            Job store: <StatusBadge status={data.store} /> <span className="hint">{STORE_TEXT[data.store]}</span>
          </p>
          {data.status_counts === null ? null : (
            <ul className="plain" data-status-counts="true">
              <li className="hint">
                Counts cover every status of {caseFilter === undefined ? "all cases" : `case ${caseFilter}`}; the status
                filter does not change them.
              </li>
              {data.status_counts.map((c) => (
                <li key={c.status}>
                  {c.status}: <MeasureValue measure={c.count} />
                </li>
              ))}
            </ul>
          )}
          <p data-refused-count="true">
            Jobs that could not be read: <MeasureValue measure={data.refused} />
          </p>
          {data.items === null ? (
            <UnreadablePanel what="Asynchronous jobs" reason={data.total} />
          ) : data.items.length === 0 ? (
            <p className="none" data-empty="true">
              No job on this page.
            </p>
          ) : (
            <table className="rows" data-async-jobs="true">
              <caption>Asynchronous inference jobs, newest first</caption>
              <thead>
                <tr>
                  <th scope="col">Job</th>
                  <th scope="col">Status</th>
                  <th scope="col">Records</th>
                  <th scope="col">Client-chosen key</th>
                  <th scope="col">Release and candidate</th>
                  <th scope="col">Result</th>
                  <th scope="col">Times</th>
                </tr>
              </thead>
              <tbody>
                {data.items.map((j) => (
                  <tr key={j.job_id} data-job={j.job_id} data-job-status={j.status ?? "none"} data-integrity={j.integrity}>
                    <th scope="row">
                      <code>{j.job_id}</code>
                      <br />
                      case {optional(j.case)} · attempt {optional(j.attempt)}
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
                      {j.release_id === null || j.release_id === undefined ? "release: not recorded" : `release ${j.release_id}`}
                      <br />
                      {j.candidate === null || j.candidate === undefined ? (
                        "candidate: not recorded"
                      ) : (
                        <DigestText digest={j.candidate} />
                      )}
                      {j.model_version === null || j.model_version === undefined ? null : ` · model version ${String(j.model_version)}`}
                    </td>
                    <td>
                      {j.result_available ? "a result is stored" : "no result is stored"}
                      <br />
                      <MeasureValue measure={j.result_bytes} />
                    </td>
                    <td>
                      created {timeText(j.created_at)}
                      <br />
                      started {timeText(j.started_at)}
                      <br />
                      finished {timeText(j.finished_at)}
                      <br />
                      deadline {timeText(j.deadline_at)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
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
      <h3 id="jobs-batch">Batch jobs</h3>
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
      <Loading what="the batch jobs" query={query} />
      {data === undefined ? null : (
        <>
          <FreshnessBar query={query} data={data} />
          <p data-refused-count="true">
            Batch jobs that could not be read: <MeasureValue measure={data.refused} />
          </p>
          {data.items === null ? (
            <UnreadablePanel what="Batch jobs" reason={data.total} />
          ) : data.items.length === 0 ? (
            <p className="none" data-empty="true">
              No batch job on this page.
            </p>
          ) : (
            <table className="rows" data-batch-jobs="true">
              <caption>Batch jobs, newest first</caption>
              <thead>
                <tr>
                  <th scope="col">Job</th>
                  <th scope="col">Status</th>
                  <th scope="col">Rows</th>
                  <th scope="col">Chunks</th>
                  <th scope="col">Committed chunks</th>
                  <th scope="col">Failed rows</th>
                  <th scope="col">Candidate</th>
                  <th scope="col">Times</th>
                </tr>
              </thead>
              <tbody>
                {data.items.map((j) => (
                  <tr key={j.job_id} data-job={j.job_id} data-job-status={j.status ?? "none"} data-integrity={j.integrity}>
                    <th scope="row">
                      <code>{j.job_id}</code>
                      <br />
                      case {optional(j.case)} · attempt {optional(j.attempt)}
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
                      {j.candidate === null || j.candidate === undefined ? "not recorded" : <DigestText digest={j.candidate} />}
                    </td>
                    <td>
                      created {timeText(j.created_at)}
                      <br />
                      ended {timeText(j.ended_at)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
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
      <h2 id="jobs-title">Inference jobs</h2>
      <AsyncPanel />
      <BatchPanel />
    </section>
  );
}
