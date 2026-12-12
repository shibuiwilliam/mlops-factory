import { useParams } from "react-router";
import { useT } from "../i18n";
import type { WorkflowDetail as WorkflowDetailAnswer } from "../api/client";
import { useWorkflowDetail } from "../api/detailQueries";
import { Fact } from "../components/Fact";
import { StatusBadge } from "../components/StatusBadge";
import { DetailScreen, shortId } from "../links/DetailScreen";
import { Related } from "../links/DetailParts";
import { ResourceLink } from "../links/ResourceLink";
import { TemporalWriteNote } from "../links/TemporalLink";
import { requestOfLoop } from "../links/resources";
import { WorkflowCard } from "./Pipelines";

function Body({ data }: { data: WorkflowDetailAnswer }) {
  const t = useT();
  const item = data.item;
  // the loops name their requests (a loop id is `exploop-<request>-<generation>`); one link for each request
  const requests = [...new Set((data.experiment_loops ?? []).map(requestOfLoop).filter((r): r is string => r !== null))];
  return (
    <>
      <p data-temporal-server={data.temporal.server}>
        {t("views.workflowDetail.temporal_server")} <StatusBadge status={data.temporal.server} />
        {data.temporal.note === null || data.temporal.note === undefined ? null : (
          <span className="hint" data-i18n-skip>
            {" "}
            {data.temporal.note}
          </span>
        )}
      </p>
      <TemporalWriteNote />
      <WorkflowCard workflow={item} self knownJobs={new Set(data.stage_jobs ?? [])} />
      <Related id="workflow-related">
        <dl className="facts">
          <Fact label={t("views.workflowDetail.related.case")} term="field.case">
            {item.case === null || item.case === undefined ? t("views.workflowDetail.related.not_recorded") : <ResourceLink kind="case" id={item.case} />}
          </Fact>
          <Fact label={t("views.workflowDetail.related.requests")} term="field.workflow_experiments">
            {data.experiment_loops === null ? (
              <span className="notice notice-unreadable" data-unreadable="true">
                {t("views.workflowDetail.related.requests_unreadable")}
              </span>
            ) : requests.length === 0 ? (
              <span className="none" data-empty="true">
                {t("views.workflowDetail.related.requests_none")}
              </span>
            ) : (
              <ul className="plain">
                {requests.map((request) => (
                  <li key={request}>
                    <ResourceLink kind="experiment" id={request} />
                  </li>
                ))}
              </ul>
            )}
          </Fact>
          <Fact label={t("views.workflowDetail.related.jobs")} term="field.stage_jobs">
            {data.stage_jobs === null ? (
              <span className="notice notice-unreadable" data-unreadable="true">
                {t("views.workflowDetail.related.jobs_unreadable")}
              </span>
            ) : data.stage_jobs.length === 0 ? (
              <span className="none" data-empty="true">
                {t("views.workflowDetail.related.jobs_none")}
              </span>
            ) : (
              <ul className="plain">
                {data.stage_jobs.map((job) => (
                  <li key={job}>
                    <ResourceLink kind="job" id={job} />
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

/** One pipeline workflow by its id (its latest run): the facts and stages of the Pipelines screen, and what is connected to it. */
export function WorkflowDetail() {
  const { workflow } = useParams();
  const t = useT();
  return (
    <DetailScreen
      kind="workflow"
      id={workflow}
      titleId="workflow-detail-title"
      title={t("views.workflowDetail.title")}
      term="screen.workflow_detail"
      trail={(id) => [
        { label: t("shell.nav.pipelines"), path: "/pipelines" },
        { label: id === "" ? t("views.workflowDetail.not_a_workflow_id") : shortId(id) },
      ]}
      useRead={useWorkflowDetail}
    >
      {(data) => <Body data={data} />}
    </DetailScreen>
  );
}
