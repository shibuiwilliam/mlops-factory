import { useParams } from "react-router";
import type { JobDetail as JobDetailAnswer } from "../api/client";
import { useJobDetail } from "../api/detailQueries";
import { useT } from "../i18n/I18nProvider";
import type { Translate } from "../i18n/translate";
import { Fact } from "../components/Fact";
import { RowsTable } from "../components/RowsTable";
import { DetailScreen, shortId } from "../links/DetailScreen";
import { Part, Related } from "../links/DetailParts";
import { ResourceLink } from "../links/ResourceLink";
import { NotChartedNote } from "../charts/placed/common";
import { AsyncJobsTable, BatchJobsTable } from "./AsyncJobs";

const KIND_WORDS = {
  ledger: "views.job_detail.kind_ledger",
  async: "views.job_detail.kind_async",
  batch: "views.job_detail.kind_batch",
} as const;

function Body({ data, id }: { data: JobDetailAnswer; id: string }) {
  const t = useT();
  return (
    <>
      <NotChartedNote of="JobDetail" />
      <dl className="facts">
        <Fact label={t("views.job_detail.job_id")} term="field.job_id">
          <code data-job-id="true">{id}</code>
        </Fact>
        <Fact label={t("views.job_detail.kind_of_job")} term="field.job_kind">
          {t(KIND_WORDS[data.kind])}
        </Fact>
      </dl>
      {data.ledger_job === null ? null : (
        <Part id="job-ledger" term="concept.ledger_jobs" title={t("views.job_detail.ledger_title")} empty={null}>
          <p className="hint">{t("views.job_detail.ledger_hint")}</p>
          <RowsTable caption={t("views.job_detail.ledger_caption")} rows={[data.ledger_job]} selfId={id} />
        </Part>
      )}
      {data.async_job === null ? null : (
        <Part id="job-async" term="concept.async_job" title={t("views.job_detail.async_title")} empty={null}>
          <AsyncJobsTable items={[data.async_job]} self />
        </Part>
      )}
      {data.batch_job === null ? null : (
        <Part id="job-batch" term="concept.batch_job" title={t("views.job_detail.batch_title")} empty={null}>
          <BatchJobsTable items={[data.batch_job]} self />
        </Part>
      )}
      <Related id="job-related">
        <dl className="facts">
          <Fact label={t("views.job_detail.case")} term="field.case">
            {caseOf(data) === null ? t("views.job_detail.not_recorded") : <ResourceLink kind="case" id={caseOf(data) ?? ""} />}
          </Fact>
          <Fact label={t("views.job_detail.workflows_label")} term="concept.workflow">
            {data.workflows === null ? (
              <span className="notice notice-unreadable" data-unreadable="true">
                {t("views.job_detail.workflows_unreadable")}
              </span>
            ) : data.workflows.length === 0 ? (
              <span className="none" data-empty="true">
                {t("views.job_detail.workflows_none")}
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
function parentOfJob(id: string, t: Translate): { label: string; path: string } {
  return id.startsWith("job-")
    ? { label: t("views.job_detail.trail_ledger"), path: "/ledger" }
    : { label: t("views.job_detail.trail_async_jobs"), path: "/async-jobs" };
}

/** One job by its id (a ledger job, an asynchronous inference job or a batch job): state and counts, never a payload. */
export function JobDetail() {
  const t = useT();
  const { job } = useParams();
  return (
    <DetailScreen
      kind="job"
      id={job}
      titleId="job-detail-title"
      title={t("views.job_detail.title")}
      term="screen.job_detail"
      trail={(id) => [
        parentOfJob(id, t),
        { label: id === "" ? t("views.job_detail.not_a_job") : shortId(id) },
      ]}
      useRead={useJobDetail}
    >
      {(data) => <Body data={data} id={job ?? ""} />}
    </DetailScreen>
  );
}
