import { useParams } from "react-router";
import type { PermitDetail as PermitDetailAnswer } from "../api/client";
import { usePermitDetail } from "../api/detailQueries";
import { Fact } from "../components/Fact";
import { RowsTable } from "../components/RowsTable";
import { DetailScreen, shortId } from "../links/DetailScreen";
import { More, Part, Related } from "../links/DetailParts";
import { ResourceLink } from "../links/ResourceLink";
import { NotChartedNote } from "../charts/placed/common";

function Body({ data }: { data: PermitDetailAnswer }) {
  return (
    <>
      <p className="notice notice-info" role="note" data-permit-note="true">
        Release permits are view-only here. A permit is issued and revoked with the CLI (<code>factory permit ...</code>) or on
        the review screen (:8200), each with its own authentication; the console has no control for either.
      </p>
      <NotChartedNote of="PermitDetail" />
      <dl className="facts">
        <Fact label="Permit id" term="field.permit_id">
          <code data-permit-id="true">{data.permit}</code>
        </Fact>
        <Fact label="Case" term="field.case">
          {data.case === null ? "not recorded" : <ResourceLink kind="case" id={data.case} />}
        </Fact>
        <Fact label="Candidate" term="concept.candidate">
          {data.candidate === null ? (
            "not recorded"
          ) : (
            <ResourceLink kind="candidate" id={data.candidate} />
          )}
        </Fact>
      </dl>
      <Part id="permit-entry" term="concept.permit" title="Permit and its status" empty={null}>
        <RowsTable caption="Permit" rows={[data.entry]} />
      </Part>
      <Related id="permit-related">
        <Part
          id="permit-operations"
          term="concept.release_timeline"
          title="Operations that used this permit"
          level={4}
          unreadable={data.operations === null}
          empty={data.operations?.length === 0 ? "No deploy or rollback operation names this permit." : null}
        >
          <RowsTable caption="Operations that used this permit, newest first" rows={data.operations ?? []} />
          <More shown={data.operations_more}>Only the newest operations are listed, newest first.</More>
        </Part>
        <Part
          id="permit-releases"
          term="concept.release_record"
          title="Release records that name this permit"
          level={4}
          unreadable={data.releases === null}
          empty={data.releases?.length === 0 ? "No release record names this permit." : null}
        >
          <RowsTable caption="Release records that name this permit, newest first" rows={data.releases ?? []} />
          <More shown={data.releases_more}>Only the newest release records are listed, newest first.</More>
        </Part>
      </Related>
    </>
  );
}

/** One release permit by its id (view only): its status by the approval store's rules, and what used it. */
export function PermitDetail() {
  const { permit } = useParams();
  return (
    <DetailScreen
      kind="permit"
      id={permit}
      titleId="permit-detail-title"
      title="Permit"
      term="screen.permit_detail"
      trail={(id) => [{ label: "Release", path: "/release" }, { label: id === "" ? "(not a permit id)" : shortId(id) }]}
      useRead={usePermitDetail}
    >
      {(data) => <Body data={data} />}
    </DetailScreen>
  );
}
