import { useParams } from "react-router";
import type { ExperimentDetail as ExperimentDetailAnswer } from "../api/client";
import { useExperimentDetail } from "../api/detailQueries";
import { useT } from "../i18n/I18nProvider";
import { Fact } from "../components/Fact";
import { InfoChip } from "../components/InfoChip";
import { RowsTable } from "../components/RowsTable";
import { StatusBadge } from "../components/StatusBadge";
import { Time } from "../format";
import { DetailScreen } from "../links/DetailScreen";
import { LoopsTable, Part, Related } from "../links/DetailParts";
import { ResourceLink } from "../links/ResourceLink";
import { OPTIMISM_NOTICE_KEY, SearchCard } from "./Search";
import { LoopsTimeline } from "../charts/placed/Search";

function Body({ data, request }: { data: ExperimentDetailAnswer; request: string }) {
  const t = useT();
  return (
    <>
      <dl className="facts">
        <Fact label={t("views.experiment_detail.request")} term="field.request_id">
          <code data-request-id="true">{request}</code>
        </Fact>
        <Fact label={t("views.experiment_detail.case")} term="field.case">
          {data.case === null ? t("views.experiment_detail.not_recorded") : <ResourceLink kind="case" id={data.case} />}
        </Fact>
        <Fact label={t("views.experiment_detail.request_state")} term="field.request_state">
          {data.request_state === null ? (
            <span className="none">{t("views.experiment_detail.not_recorded")}</span>
          ) : (
            <StatusBadge status={data.request_state} />
          )}
        </Fact>
        <Fact label={t("views.experiment_detail.created")} term="dimension.created_at">
          <Time value={data.created_at} />
        </Fact>
        <Fact label={t("views.experiment_detail.updated")} term="dimension.updated_at">
          <Time value={data.updated_at} />
        </Fact>
      </dl>
      <p className="notice notice-warn" role="note" data-testid="optimism-notice">
        {t(OPTIMISM_NOTICE_KEY)}
        <InfoChip term="concept.optimistic_dev_value" />
      </p>
      <Part
        id="experiment-loops"
        term="concept.loop"
        title={t("views.experiment_detail.loops_title")}
        empty={data.loops.length === 0 ? t("views.experiment_detail.loops_empty") : null}
      >
        <LoopsTable items={data.loops} caption={t("views.experiment_detail.loops_caption")} linkLoops={false} />
        <LoopsTimeline loops={data.loops} />
      </Part>
      <Part
        id="experiment-searches"
        term="concept.search"
        title={t("views.experiment_detail.searches_title")}
        empty={data.searches.length === 0 ? t("views.experiment_detail.searches_empty") : null}
      >
        {data.searches.map((search) => (
          <SearchCard key={search.loop_id} search={search} self />
        ))}
      </Part>
      <Part
        id="experiment-budget"
        term="concept.request_budget"
        title={t("views.experiment_detail.budget_title")}
        unreadable={data.budget === null}
        empty={data.budget?.length === 0 ? t("views.experiment_detail.budget_empty") : null}
      >
        <RowsTable caption={t("views.experiment_detail.budget_caption")} rows={data.budget ?? []} />
      </Part>
      <Related id="experiment-related">
        <dl className="facts">
          <Fact label={t("views.experiment_detail.workflows_label")} term="concept.workflow">
            {data.workflows === null ? (
              <span className="notice notice-unreadable" data-unreadable="true">
                {t("views.experiment_detail.workflows_unreadable")}
              </span>
            ) : data.workflows.length === 0 ? (
              <span className="none" data-empty="true">
                {t("views.experiment_detail.workflows_none")}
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

/** One improvement request by its name: its loops (generations), parameter searches, budget and the workflows its trials ran in. */
export function ExperimentDetail() {
  const t = useT();
  const { request } = useParams();
  return (
    <DetailScreen
      kind="experiment"
      id={request}
      titleId="experiment-detail-title"
      title={t("views.experiment_detail.title")}
      term="screen.experiment_detail"
      trail={(id) => [
        { label: t("views.experiment_detail.trail_development"), path: "/development" },
        { label: id === "" ? t("views.experiment_detail.not_a_request") : id },
      ]}
      useRead={useExperimentDetail}
    >
      {(data) => <Body data={data} request={request ?? ""} />}
    </DetailScreen>
  );
}
