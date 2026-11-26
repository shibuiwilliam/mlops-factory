import { useParams } from "react-router";
import type { WorkflowDetail as WorkflowDetailAnswer } from "../api/client";
import { useWorkflowDetail } from "../api/detailQueries";
import { Fact } from "../components/Fact";
import { StatusBadge } from "../components/StatusBadge";
import { DetailScreen, shortId } from "../links/DetailScreen";
import { Related } from "../links/DetailParts";
import { ResourceLink } from "../links/ResourceLink";
import { requestOfLoop } from "../links/resources";
import { WorkflowCard } from "./Pipelines";

function Body({ data }: { data: WorkflowDetailAnswer }) {
  const item = data.item;
  // the loops name their requests (a loop id is `exploop-<request>-<generation>`); one link for each request
  const requests = [...new Set((data.experiment_loops ?? []).map(requestOfLoop).filter((r): r is string => r !== null))];
  return (
    <>
      <p data-temporal-server={data.temporal.server}>
        Temporal server: <StatusBadge status={data.temporal.server} />
        {data.temporal.note === null || data.temporal.note === undefined ? null : <span className="hint"> {data.temporal.note}</span>}
      </p>
      <WorkflowCard workflow={item} self knownJobs={new Set(data.stage_jobs ?? [])} />
      <Related id="workflow-related">
        <dl className="facts">
          <Fact label="Case" term="field.case">
            {item.case === null || item.case === undefined ? "not recorded" : <ResourceLink kind="case" id={item.case} />}
          </Fact>
          <Fact label="Improvement requests whose trials ran here" term="field.workflow_experiments">
            {data.experiment_loops === null ? (
              <span className="notice notice-unreadable" data-unreadable="true">
                Unreadable: the search trials could not be read, so nothing is said about them (this is not &quot;none&quot;).
              </span>
            ) : requests.length === 0 ? (
              <span className="none" data-empty="true">
                none: no search trial of an improvement request names this workflow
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
          <Fact label="Ledger jobs of its stages" term="field.stage_jobs">
            {data.stage_jobs === null ? (
              <span className="notice notice-unreadable" data-unreadable="true">
                Unreadable: the ledger&apos;s jobs could not be read, so no job of its stages is linked (this is not &quot;none&quot;).
              </span>
            ) : data.stage_jobs.length === 0 ? (
              <span className="none" data-empty="true">
                none that exist in the ledger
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
  return (
    <DetailScreen
      kind="workflow"
      id={workflow}
      titleId="workflow-detail-title"
      title="Pipeline workflow"
      term="screen.workflow_detail"
      trail={(id) => [{ label: "Pipelines", path: "/pipelines" }, { label: id === "" ? "(not a workflow id)" : shortId(id) }]}
      useRead={useWorkflowDetail}
    >
      {(data) => <Body data={data} />}
    </DetailScreen>
  );
}
