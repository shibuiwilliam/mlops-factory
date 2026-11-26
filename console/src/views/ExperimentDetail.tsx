import { useParams } from "react-router";
import type { ExperimentDetail as ExperimentDetailAnswer } from "../api/client";
import { useExperimentDetail } from "../api/detailQueries";
import { Fact } from "../components/Fact";
import { InfoChip } from "../components/InfoChip";
import { RowsTable } from "../components/RowsTable";
import { StatusBadge } from "../components/StatusBadge";
import { Time } from "../format";
import { DetailScreen } from "../links/DetailScreen";
import { LoopsTable, Part, Related } from "../links/DetailParts";
import { ResourceLink } from "../links/ResourceLink";
import { OPTIMISM_NOTICE, SearchCard } from "./Search";
import { LoopsTimeline } from "../charts/placed/Search";

function Body({ data, request }: { data: ExperimentDetailAnswer; request: string }) {
  return (
    <>
      <dl className="facts">
        <Fact label="Improvement request" term="field.request_id">
          <code data-request-id="true">{request}</code>
        </Fact>
        <Fact label="Case" term="field.case">
          {data.case === null ? "not recorded" : <ResourceLink kind="case" id={data.case} />}
        </Fact>
        <Fact label="Request state" term="field.request_state">
          {data.request_state === null ? (
            <span className="none">not recorded</span>
          ) : (
            <StatusBadge status={data.request_state} />
          )}
        </Fact>
        <Fact label="Created" term="dimension.created_at">
          <Time value={data.created_at} />
        </Fact>
        <Fact label="Updated" term="dimension.updated_at">
          <Time value={data.updated_at} />
        </Fact>
      </dl>
      <p className="notice notice-warn" role="note" data-testid="optimism-notice">
        {OPTIMISM_NOTICE}
        <InfoChip term="concept.optimistic_dev_value" />
      </p>
      <Part
        id="experiment-loops"
        term="concept.loop"
        title="Experiment loops of this request"
        empty={data.loops.length === 0 ? "No experiment loop is on record for this request." : null}
      >
        <LoopsTable items={data.loops} caption="Experiment loops of this request, oldest first" linkLoops={false} />
        <LoopsTimeline loops={data.loops} />
      </Part>
      <Part
        id="experiment-searches"
        term="concept.search"
        title="Parameter searches and their trials"
        empty={data.searches.length === 0 ? "No loop of this request ran a parameter search." : null}
      >
        {data.searches.map((search) => (
          <SearchCard key={search.loop_id} search={search} self />
        ))}
      </Part>
      <Part
        id="experiment-budget"
        term="concept.request_budget"
        title="Budget of this request"
        unreadable={data.budget === null}
        empty={data.budget?.length === 0 ? "The dashboard has no budget row for the scope of this request." : null}
      >
        <RowsTable caption="Budget of this request" rows={data.budget ?? []} />
      </Part>
      <Related id="experiment-related">
        <dl className="facts">
          <Fact label="Pipeline workflows its trials ran in" term="concept.workflow">
            {data.workflows === null ? (
              <span className="notice notice-unreadable" data-unreadable="true">
                Unreadable: the ledger&apos;s workflow events could not be read, so no workflow is linked (this is not &quot;none&quot;).
              </span>
            ) : data.workflows.length === 0 ? (
              <span className="none" data-empty="true">
                none that exist in the ledger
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
  const { request } = useParams();
  return (
    <DetailScreen
      kind="experiment"
      id={request}
      titleId="experiment-detail-title"
      title="Improvement request and its experiments"
      term="screen.experiment_detail"
      trail={(id) => [{ label: "Development", path: "/development" }, { label: id === "" ? "(not a request id)" : id }]}
      useRead={useExperimentDetail}
    >
      {(data) => <Body data={data} request={request ?? ""} />}
    </DetailScreen>
  );
}
