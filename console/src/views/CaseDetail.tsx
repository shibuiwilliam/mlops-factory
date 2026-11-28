import { useParams } from "react-router";
import type { CaseDetail as CaseDetailAnswer } from "../api/client";
import { useCaseDetail } from "../api/detailQueries";
import { useT } from "../i18n/I18nProvider";
import { CaseFacts, ContractsTable } from "../components/CaseParts";
import { RowsTable } from "../components/RowsTable";
import { DetailScreen } from "../links/DetailScreen";
import { CandidatesTable, ListLink, LoopsTable, More, Part, Related, WorkflowsTable } from "../links/DetailParts";
import { StageFlow } from "../charts/StageFlow";
import { StageFlowOf } from "../charts/placed/Stages";
import { ResourceLink } from "../links/ResourceLink";

/** The stages of the newest pipeline workflow of the case (the first of the list the case lists, newest first). */
function NewestStages({ workflows }: { workflows: CaseDetailAnswer["workflows"] }) {
  const t = useT();
  const newest = workflows?.[0];
  if (workflows === null) {
    return (
      <p className="notice notice-unreadable" role="note" data-unreadable="true">
        {t("views.case_detail.stages_unreadable")}
      </p>
    );
  }
  if (newest === undefined) {
    return (
      <div data-placed="case-stages">
        <StageFlow
          title={t("views.case_detail.stages_title")}
          term="concept.chart_stage_flow"
          level={3}
          stages={[]}
          emptyText={t("views.case_detail.stages_empty")}
        />
      </div>
    );
  }
  if (newest.integrity === "unreadable") {
    return (
      <p className="notice notice-unreadable" role="note" data-unreadable="true">
        {t("views.case_detail.stages_newest_unreadable")}
      </p>
    );
  }
  return (
    <div data-placed="case-stages">
      <p className="hint">
        {t("views.case_detail.newest_workflow")} <ResourceLink kind="workflow" id={newest.workflow_id} />
      </p>
      <StageFlowOf workflow={newest} title={t("views.case_detail.stages_title")} level={3} />
    </div>
  );
}

function Body({ data }: { data: CaseDetailAnswer }) {
  const t = useT();
  const project = data.item.case;
  return (
    <>
      <CaseFacts item={data.item} />
      <ContractsTable item={data.item} />
      <Part
        id="case-routes"
        term="concept.routes"
        title={t("views.case_detail.routes_title")}
        empty={data.routes.length === 0 ? t("views.case_detail.routes_empty") : null}
      >
        <RowsTable caption={t("views.case_detail.routes_caption", { case: project })} rows={data.routes} />
      </Part>
      <NewestStages workflows={data.workflows} />
      <Related id="case-related">
        <Part
          id="case-candidates"
          term="concept.candidate"
          title={t("views.case_detail.candidates_title")}
          unreadable={data.candidates === null}
          empty={data.candidates?.length === 0 ? t("views.case_detail.candidates_empty") : null}
        >
          <CandidatesTable items={data.candidates ?? []} caption={t("views.case_detail.candidates_caption", { case: project })} />
          <More shown={data.candidates_more}>
            {t("views.case_detail.only_newest")}{" "}
            <ListLink path="/models" project={project}>
              {t("views.case_detail.candidates_all", { case: project })}
            </ListLink>
          </More>
        </Part>
        <Part
          id="case-releases"
          term="concept.release_record"
          title={t("views.case_detail.releases_title")}
          empty={data.releases.length === 0 ? t("views.case_detail.releases_empty") : null}
        >
          <RowsTable caption={t("views.case_detail.releases_caption", { case: project })} rows={data.releases} />
          <More shown={data.releases_more}>
            {t("views.case_detail.only_newest")}{" "}
            <ListLink path="/release" project={project}>
              {t("views.case_detail.releases_all", { case: project })}
            </ListLink>
          </More>
        </Part>
        <Part
          id="case-workflows"
          term="concept.workflow"
          title={t("views.case_detail.workflows_title")}
          unreadable={data.workflows === null}
          empty={data.workflows?.length === 0 ? t("views.case_detail.workflows_empty") : null}
        >
          <WorkflowsTable items={data.workflows ?? []} caption={t("views.case_detail.workflows_caption", { case: project })} />
          <More shown={data.workflows_more}>
            {t("views.case_detail.only_newest")}{" "}
            <ListLink path="/pipelines" project={project}>
              {t("views.case_detail.workflows_all", { case: project })}
            </ListLink>
          </More>
        </Part>
        <Part
          id="case-loops"
          term="concept.loop"
          title={t("views.case_detail.loops_title")}
          unreadable={data.loops === null}
          empty={data.loops?.length === 0 ? t("views.case_detail.loops_empty") : null}
        >
          <LoopsTable items={data.loops ?? []} caption={t("views.case_detail.loops_caption", { case: project })} />
          <More shown={data.loops_more}>
            {t("views.case_detail.only_newest")}{" "}
            <ListLink path="/development" project={project}>
              {t("views.case_detail.loops_all", { case: project })}
            </ListLink>
          </More>
        </Part>
      </Related>
    </>
  );
}

/** One case by name: what the Cases screen shows of it, its route, and what belongs to it, each as a link. */
export function CaseDetail() {
  const t = useT();
  const { case: name } = useParams();
  return (
    <DetailScreen
      kind="case"
      id={name}
      titleId="case-detail-title"
      title={t("views.case_detail.title")}
      term="screen.case_detail"
      trail={(id) => [
        { label: t("views.case_detail.trail_cases"), path: "/cases" },
        { label: id === "" ? t("views.case_detail.not_a_case") : id },
      ]}
      useRead={useCaseDetail}
    >
      {(data) => <Body data={data} />}
    </DetailScreen>
  );
}
