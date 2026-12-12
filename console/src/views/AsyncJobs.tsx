import type { UseQueryResult } from "@tanstack/react-query";
import { useAsyncJobs, useBatchJobs } from "../api/queries";
import { useT, type MessageKey, type Translate } from "../i18n";
import type { AsyncJobItem, AsyncJobStatus, AsyncJobs as AsyncJobsAnswer, BatchJobItem, BatchJobStatus } from "../api/client";
import { CASE_NAMES } from "../components/CaseList";
import { ResourceLink } from "../links/ResourceLink";
import { TemporalLink, TemporalNotes, linkable } from "../links/TemporalLink";
import { LegendScope } from "../components/InfoChip";
import { ErrorPanel } from "../components/ErrorPanel";
import { FreshnessBar } from "../components/FreshnessBar";
import { MeasureValue } from "../components/MeasureValue";
import { measuredNumber } from "../components/measure";
import { EmptyUnknown, selectionCut } from "../components/SelectionUnknown";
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

const STORE_TEXT: Record<AsyncJobsAnswer["store"], MessageKey> = {
  present: "views.asyncJobs.store.present",
  absent: "views.asyncJobs.store.absent",
  unreadable: "views.asyncJobs.store.unreadable",
};

function optional(t: Translate, text: string | number | null | undefined): string {
  return text === null || text === undefined ? t("views.asyncJobs.not_recorded") : String(text);
}

/** The one line shown while a read is pending (`text` is the whole translated sentence) and the panel of its failure. */
function Loading({ text, query }: { text: string; query: UseQueryResult }) {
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

/** The Temporal workflow of an asynchronous job, only when the job store recorded its id (a batch job has none: nothing records that it ran in Temporal). */
function workflowOf(job: AsyncJobItem): string | null {
  return job.workflow_id !== null && job.workflow_id !== undefined && linkable({ workflow: job.workflow_id }) ? job.workflow_id : null;
}

/** Asynchronous jobs as a table: each job id is a link to the job's own screen (`self`: on that screen it is the page). */
export function AsyncJobsTable({ items, self = false }: { items: readonly AsyncJobItem[]; self?: boolean }) {
  const t = useT();
  return (
    <LegendScope>
      <table className="rows" data-async-jobs="true">
        <caption>{t("views.asyncJobs.table.caption")}</caption>
        <thead>
          <tr>
            <Col term="concept.job">{t("views.asyncJobs.table.col_job")}</Col>
            <Col term="field.status">{t("views.asyncJobs.table.col_status")}</Col>
            <Col term="metric.record_count">{t("views.asyncJobs.table.col_records")}</Col>
            <Col term="field.client_chosen_key">{t("views.asyncJobs.table.col_client_key")}</Col>
            <Col term="field.release_and_candidate">{t("views.asyncJobs.table.col_release_candidate")}</Col>
            <Col term="field.result_stored">{t("views.asyncJobs.table.col_result")}</Col>
            <Col term="field.times">{t("views.asyncJobs.table.col_times")}</Col>
          </tr>
        </thead>
        <tbody>
          {items.map((j) => (
            <tr key={j.job_id} data-job={j.job_id} data-job-status={j.status ?? "none"} data-integrity={j.integrity}>
              <th scope="row">
                {self ? <code>{j.job_id}</code> : <ResourceLink kind="job" id={j.job_id} />}
                <br />
                {t("views.asyncJobs.job.case")}{" "}
                {j.case === null || j.case === undefined ? t("views.asyncJobs.not_recorded") : <ResourceLink kind="case" id={j.case} />} ·{" "}
                {t("views.asyncJobs.job.attempt")} {optional(t, j.attempt)}
                {workflowOf(j) === null ? null : (
                  <>
                    <br />
                    <TemporalLink compact ids={{ workflow: workflowOf(j) as string }} />
                  </>
                )}
              </th>
              <td>
                <StatusBadge status={j.status} />
                {j.reason === null || j.reason === undefined ? null : (
                  <span className="hint" data-i18n-skip>
                    {" "}
                    {j.reason.replaceAll("_", " ")}
                  </span>
                )}
                {j.http_status === null || j.http_status === undefined ? null : (
                  <span className="hint"> {t("views.asyncJobs.table.http", { status: String(j.http_status) })}</span>
                )}
              </td>
              <td>
                <MeasureValue measure={j.record_count} />
              </td>
              <td>
                {j.deduplicated_by_client ? t("views.asyncJobs.table.key_chosen") : t("views.asyncJobs.table.key_not_chosen")}
              </td>
              <td>
                {j.release_id === null || j.release_id === undefined ? (
                    t("views.asyncJobs.table.release_not_recorded")
                  ) : (
                    <>
                      {t("views.asyncJobs.table.release")} <ResourceLink kind="release" id={j.release_id} />
                    </>
                  )}
                <br />
                {j.candidate === null || j.candidate === undefined ? (
                  t("views.asyncJobs.table.candidate_not_recorded")
                ) : (
                  <ResourceLink kind="candidate" id={j.candidate} />
                )}
                {j.model_version === null || j.model_version === undefined
                  ? null
                  : ` · ${t("views.asyncJobs.table.model_version", { version: String(j.model_version) })}`}
              </td>
              <td>
                {j.result_available ? t("views.asyncJobs.table.result_stored") : t("views.asyncJobs.table.result_not_stored")}
                <br />
                <MeasureValue measure={j.result_bytes} />
              </td>
              <td>
                {t("views.asyncJobs.job.created")} <Time value={j.created_at} />
                <br />
                {t("views.asyncJobs.job.started")} <Time value={j.started_at} />
                <br />
                {t("views.asyncJobs.job.finished")} <Time value={j.finished_at} />
                <br />
                {t("views.asyncJobs.job.deadline")} <Time value={j.deadline_at} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {items.some((j) => workflowOf(j) !== null) ? <TemporalNotes /> : null}
    </LegendScope>
  );
}

/** Batch jobs as a table: each job reference is a link to the job's own screen (`self`: on that screen it is the page). */
export function BatchJobsTable({ items, self = false }: { items: readonly BatchJobItem[]; self?: boolean }) {
  const t = useT();
  return (
    <LegendScope>
      <table className="rows" data-batch-jobs="true">
        <caption>{t("views.asyncJobs.batch_table.caption")}</caption>
        <thead>
          <tr>
            <Col term="concept.job">{t("views.asyncJobs.batch_table.col_job")}</Col>
            <Col term="field.status">{t("views.asyncJobs.batch_table.col_status")}</Col>
            <Col term="metric.row_count">{t("views.asyncJobs.batch_table.col_rows")}</Col>
            <Col term="metric.chunk_count">{t("views.asyncJobs.batch_table.col_chunks")}</Col>
            <Col term="metric.committed_chunk_count">{t("views.asyncJobs.batch_table.col_committed_chunks")}</Col>
            <Col term="metric.failed_row_count">{t("views.asyncJobs.batch_table.col_failed_rows")}</Col>
            <Col term="concept.candidate">{t("views.asyncJobs.batch_table.col_candidate")}</Col>
            <Col term="field.times">{t("views.asyncJobs.batch_table.col_times")}</Col>
          </tr>
        </thead>
        <tbody>
          {items.map((j) => (
            <tr key={j.job_id} data-job={j.job_id} data-job-status={j.status ?? "none"} data-integrity={j.integrity}>
              <th scope="row">
                {self ? <code>{j.job_id}</code> : <ResourceLink kind="job" id={j.job_id} />}
                <br />
                {t("views.asyncJobs.job.case")}{" "}
                {j.case === null || j.case === undefined ? t("views.asyncJobs.not_recorded") : <ResourceLink kind="case" id={j.case} />} ·{" "}
                {t("views.asyncJobs.job.attempt")} {optional(t, j.attempt)}
              </th>
              <td>
                <StatusBadge status={j.status} />
                {j.cancel_requested ? <span className="flag"> {t("views.asyncJobs.batch_table.cancel_requested")}</span> : null}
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
                {j.candidate === null || j.candidate === undefined ? (
                  t("views.asyncJobs.not_recorded")
                ) : (
                  <ResourceLink kind="candidate" id={j.candidate} />
                )}
              </td>
              <td>
                {t("views.asyncJobs.job.created")} <Time value={j.created_at} />
                <br />
                {t("views.asyncJobs.job.ended")} <Time value={j.ended_at} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </LegendScope>
  );
}

function AsyncPanel() {
  const t = useT();
  const page = usePageState();
  const { value: caseFilter, set: setCaseFilter, locked: caseLocked, forQuery: caseForQuery } = useCaseFilter();
  const [statusFilter, setStatusFilter] = useFilter("status", JOB_STATUSES);
  const query = useAsyncJobs({ limit: page.limit, offset: page.offset, case: caseForQuery, status: statusFilter });
  const data = query.data;
  return (
    <section aria-labelledby="jobs-async" className="panel" data-panel="async-jobs">
      <Heading level={3} id="jobs-async" term="concept.async_job">
        {t("views.asyncJobs.async.heading")}
      </Heading>
      <p className="hint">{t("views.asyncJobs.async.hint")}</p>
      <div className="filters">
        <label>
          {t("views.asyncJobs.async.case")}{" "}
          <select
            value={caseFilter ?? ""}
            disabled={caseLocked}
            onChange={(event) => {
              setCaseFilter(CASE_NAMES.find((c) => c === event.target.value));
            }}
          >
            <option value="">{t("views.asyncJobs.async.all_cases")}</option>
            {CASE_NAMES.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </label>
        <InfoChip term="control.case_filter" />{" "}
        <label>
          {t("views.asyncJobs.async.status")}{" "}
          <select
            value={statusFilter ?? ""}
            onChange={(event) => {
              setStatusFilter(JOB_STATUSES.find((s) => s === event.target.value));
            }}
          >
            <option value="">{t("views.asyncJobs.async.all_statuses")}</option>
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
      <Loading text={t("views.asyncJobs.async.loading")} query={query} />
      {data === undefined ? null : (
        <>
          <FreshnessBar query={query} data={data} />
          <p data-job-store={data.store}>
            {t("views.asyncJobs.async.job_store")}
            <InfoChip term="concept.job_store" /> <StatusBadge status={data.store} />{" "}
            <span className="hint">{t(STORE_TEXT[data.store])}</span>
          </p>
          {data.status_counts === null ? null : (
            <ul className="plain" data-status-counts="true">
              <li className="hint">
                {caseFilter === undefined
                  ? t("views.asyncJobs.async.counts_all")
                  : t("views.asyncJobs.async.counts_case", { case: caseFilter })}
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
            {t("views.asyncJobs.async.refused")}
            <InfoChip term="metric.refused" /> <MeasureValue measure={data.refused} />
          </p>
          {data.items === null ? (
            <UnreadablePanel what={t("views.asyncJobs.async.unreadable_what")} reason={data.total} />
          ) : data.items.length > 0 ? (
            <AsyncJobsTable items={data.items} />
          ) : selectionCut(data.scope) && measuredNumber(data.total) === null ? (
            <EmptyUnknown total={data.total} />
          ) : (
            <p className="none" data-empty="true">
              {t("views.asyncJobs.async.empty")}
            </p>
          )}
          <Pager
            title={t("views.asyncJobs.async.pager_title")}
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
  const t = useT();
  const page = usePageState("batch");
  const [statusFilter, setStatusFilter] = useFilter("batchstatus", BATCH_STATUSES);
  const query = useBatchJobs({ limit: page.limit, offset: page.offset, status: statusFilter });
  const data = query.data;
  return (
    <section aria-labelledby="jobs-batch" className="panel" data-panel="batch-jobs">
      <Heading level={3} id="jobs-batch" term="concept.batch_job">
        {t("views.asyncJobs.batch.heading")}
      </Heading>
      <p className="hint">{t("views.asyncJobs.batch.hint")}</p>
      <label>
        {t("views.asyncJobs.batch.status")}{" "}
        <select
          value={statusFilter ?? ""}
          onChange={(event) => {
            setStatusFilter(BATCH_STATUSES.find((s) => s === event.target.value));
          }}
        >
          <option value="">{t("views.asyncJobs.batch.all_statuses")}</option>
          {BATCH_STATUSES.map((s) => (
            <option key={s} value={s}>
              {s.replaceAll("_", " ")}
            </option>
          ))}
        </select>
      </label>
      <InfoChip term="control.status_filter" />
      <Loading text={t("views.asyncJobs.batch.loading")} query={query} />
      {data === undefined ? null : (
        <>
          <FreshnessBar query={query} data={data} />
          <p data-refused-count="true">
            {t("views.asyncJobs.batch.refused")}
            <InfoChip term="metric.refused" /> <MeasureValue measure={data.refused} />
          </p>
          {data.items === null ? (
            <UnreadablePanel what={t("views.asyncJobs.batch.unreadable_what")} reason={data.total} />
          ) : data.items.length > 0 ? (
            <BatchJobsTable items={data.items} />
          ) : selectionCut(data.scope) && measuredNumber(data.total) === null ? (
            <EmptyUnknown total={data.total} />
          ) : (
            <p className="none" data-empty="true">
              {t("views.asyncJobs.batch.empty")}
            </p>
          )}
          <Pager
            title={t("views.asyncJobs.batch.pager_title")}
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
  const t = useT();
  return (
    <section aria-labelledby="jobs-title">
      <Heading level={2} id="jobs-title" term="screen.jobs">
        {t("views.asyncJobs.title")}
      </Heading>
      <AsyncPanel />
      <BatchPanel />
    </section>
  );
}
