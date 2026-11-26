import { useParams } from "react-router";
import type { JobDetail as JobDetailAnswer } from "../api/client";
import { useJobDetail } from "../api/detailQueries";
import { Fact } from "../components/Fact";
import { RowsTable } from "../components/RowsTable";
import { DetailScreen, shortId } from "../links/DetailScreen";
import { Part, Related } from "../links/DetailParts";
import { ResourceLink } from "../links/ResourceLink";
import { NotChartedNote } from "../charts/placed/common";
import { AsyncJobsTable, BatchJobsTable } from "./AsyncJobs";

const KIND_WORDS = {
  ledger: "a ledger job (a stage, a training, a cancel: the ledger's own record of work)",
  async: "an asynchronous inference job (the job API's record: state and counts only)",
  batch: "a batch inference job (state and counts of rows and chunks only)",
} as const;

function Body({ data, id }: { data: JobDetailAnswer; id: string }) {
  return (
    <>
      <NotChartedNote of="JobDetail" />
      <dl className="facts">
        <Fact label="Job id" term="field.job_id">
          <code data-job-id="true">{id}</code>
        </Fact>
        <Fact label="Kind of job" term="field.job_kind">
          {KIND_WORDS[data.kind]}
        </Fact>
      </dl>
      {data.ledger_job === null ? null : (
        <Part id="job-ledger" term="concept.ledger_jobs" title="Ledger job" empty={null}>
          <p className="hint">Id, operation and state only: a job&apos;s input and result are never shown.</p>
          <RowsTable caption="Ledger job" rows={[data.ledger_job]} selfId={id} />
        </Part>
      )}
      {data.async_job === null ? null : (
        <Part id="job-async" term="concept.async_job" title="Asynchronous inference job" empty={null}>
          <AsyncJobsTable items={[data.async_job]} self />
        </Part>
      )}
      {data.batch_job === null ? null : (
        <Part id="job-batch" term="concept.batch_job" title="Batch job" empty={null}>
          <BatchJobsTable items={[data.batch_job]} self />
        </Part>
      )}
      <Related id="job-related">
        <dl className="facts">
          <Fact label="Case" term="field.case">
            {caseOf(data) === null ? "not recorded" : <ResourceLink kind="case" id={caseOf(data) ?? ""} />}
          </Fact>
          <Fact label="Pipeline workflows whose stage ran this job" term="concept.workflow">
            {data.workflows === null ? (
              <span className="notice notice-unreadable" data-unreadable="true">
                Unreadable: the workflow events could not be read, so nothing is said about them (this is not &quot;none&quot;).
              </span>
            ) : data.workflows.length === 0 ? (
              <span className="none" data-empty="true">
                none: no workflow stage names this job
              </span>
            ) : (
              <ul className="plain">
                {data.workflows.map((workflow) => (
                  <li key={workflow}>
                    <ResourceLink kind="workflow" id={workflow} />
                  </li>
                ))}
              </ul>
            )}
          </Fact>
        </dl>
      </Related>
    </>
  );
}

/** The case a job names, when it names one (a ledger job's row says it in a dimension; the other kinds have a field). */
function caseOf(data: JobDetailAnswer): string | null {
  if (data.async_job !== null) return data.async_job.case ?? null;
  if (data.batch_job !== null) return data.batch_job.case ?? null;
  return data.ledger_job?.dimensions.case ?? null;
}

/**
 * The list a job is on: a ledger job (`job-...`) is on the Ledger screen; an asynchronous (`ij-...`) and a batch (`bj-...`)
 * inference job are on the Inference jobs screen. An id that is none of them goes to neither list's own: Inference jobs.
 */
function parentOfJob(id: string): { label: string; path: string } {
  return id.startsWith("job-") ? { label: "Ledger", path: "/ledger" } : { label: "Inference jobs", path: "/async-jobs" };
}

/** One job by its id (a ledger job, an asynchronous inference job or a batch job): state and counts, never a payload. */
export function JobDetail() {
  const { job } = useParams();
  return (
    <DetailScreen
      kind="job"
      id={job}
      titleId="job-detail-title"
      title="Job"
      term="screen.job_detail"
      trail={(id) => [parentOfJob(id), { label: id === "" ? "(not a job id)" : shortId(id) }]}
      useRead={useJobDetail}
    >
      {(data) => <Body data={data} id={job ?? ""} />}
    </DetailScreen>
  );
}
