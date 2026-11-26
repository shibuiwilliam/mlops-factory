import { useParams } from "react-router";
import type { CaseDetail as CaseDetailAnswer } from "../api/client";
import { useCaseDetail } from "../api/detailQueries";
import { CaseFacts, ContractsTable } from "../components/CaseParts";
import { RowsTable } from "../components/RowsTable";
import { DetailScreen } from "../links/DetailScreen";
import { CandidatesTable, ListLink, LoopsTable, More, Part, Related, WorkflowsTable } from "../links/DetailParts";
import { StageFlow } from "../charts/StageFlow";
import { StageFlowOf } from "../charts/placed/Stages";
import { ResourceLink } from "../links/ResourceLink";

/** The stages of the newest pipeline workflow of the case (the first of the list the case lists, newest first). */
function NewestStages({ workflows }: { workflows: CaseDetailAnswer["workflows"] }) {
  const newest = workflows?.[0];
  if (workflows === null) {
    return (
      <p className="notice notice-unreadable" role="note" data-unreadable="true">
        Unreadable: the pipeline workflows could not be read, so no stage is drawn (this is not &quot;none&quot;).
      </p>
    );
  }
  if (newest === undefined) {
    return (
      <div data-placed="case-stages">
        <StageFlow
          title="Stages of the newest pipeline workflow"
          term="concept.chart_stage_flow"
          level={3}
          stages={[]}
          emptyText="No pipeline workflow of this case is on record, so no stage is drawn."
        />
      </div>
    );
  }
  if (newest.integrity === "unreadable") {
    return (
      <p className="notice notice-unreadable" role="note" data-unreadable="true">
        Unreadable: the newest workflow&apos;s recorded facts cannot be read, so no stage is drawn.
      </p>
    );
  }
  return (
    <div data-placed="case-stages">
      <p className="hint">
        The newest workflow: <ResourceLink kind="workflow" id={newest.workflow_id} />
      </p>
      <StageFlowOf workflow={newest} title="Stages of the newest pipeline workflow" level={3} />
    </div>
  );
}

function Body({ data }: { data: CaseDetailAnswer }) {
  const project = data.item.case;
  return (
    <>
      <CaseFacts item={data.item} />
      <ContractsTable item={data.item} />
      <Part id="case-routes" term="concept.routes" title="Route of this case" empty={data.routes.length === 0 ? "The API listed no route for this case." : null}>
        <RowsTable caption={`Route of ${project}`} rows={data.routes} />
      </Part>
      <NewestStages workflows={data.workflows} />
      <Related id="case-related">
        <Part
          id="case-candidates"
          term="concept.candidate"
          title="Newest candidates"
          unreadable={data.candidates === null}
          empty={data.candidates?.length === 0 ? "No candidate of this case is on record." : null}
        >
          <CandidatesTable items={data.candidates ?? []} caption={`Newest candidates of ${project}`} />
          <More shown={data.candidates_more}>
            Only the newest are listed. <ListLink path="/models" project={project}>All candidates of {project}</ListLink>
          </More>
        </Part>
        <Part
          id="case-releases"
          term="concept.release_record"
          title="Newest release records, newest first"
          empty={data.releases.length === 0 ? "No release record of this case is on record." : null}
        >
          <RowsTable caption={`Newest release records of ${project}`} rows={data.releases} />
          <More shown={data.releases_more}>
            Only the newest are listed. <ListLink path="/release" project={project}>All release records of {project}</ListLink>
          </More>
        </Part>
        <Part
          id="case-workflows"
          term="concept.workflow"
          title="Newest pipeline workflows"
          unreadable={data.workflows === null}
          empty={data.workflows?.length === 0 ? "No pipeline workflow of this case is on record." : null}
        >
          <WorkflowsTable items={data.workflows ?? []} caption={`Newest pipeline workflows of ${project}`} />
          <More shown={data.workflows_more}>
            Only the newest are listed. <ListLink path="/pipelines" project={project}>All workflows of {project}</ListLink>
          </More>
        </Part>
        <Part
          id="case-loops"
          term="concept.loop"
          title="Newest experiment loops"
          unreadable={data.loops === null}
          empty={data.loops?.length === 0 ? "No experiment loop of this case is on record." : null}
        >
          <LoopsTable items={data.loops ?? []} caption={`Newest experiment loops of ${project}`} />
          <More shown={data.loops_more}>
            Only the newest are listed. <ListLink path="/development" project={project}>All loops of {project}</ListLink>
          </More>
        </Part>
      </Related>
    </>
  );
}

/** One case by name: what the Cases screen shows of it, its route, and what belongs to it, each as a link. */
export function CaseDetail() {
  const { case: name } = useParams();
  return (
    <DetailScreen
      kind="case"
      id={name}
      titleId="case-detail-title"
      title="Case"
      term="screen.case_detail"
      trail={(id) => [{ label: "Cases", path: "/cases" }, { label: id === "" ? "(not a case)" : id }]}
      useRead={useCaseDetail}
    >
      {(data) => <Body data={data} />}
    </DetailScreen>
  );
}
