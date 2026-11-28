import { useParams } from "react-router";
import type { PermitDetail as PermitDetailAnswer } from "../api/client";
import { usePermitDetail } from "../api/detailQueries";
import { useT } from "../i18n/I18nProvider";
import { Fact } from "../components/Fact";
import { RowsTable } from "../components/RowsTable";
import { DetailScreen, shortId } from "../links/DetailScreen";
import { More, Part, Related } from "../links/DetailParts";
import { ResourceLink } from "../links/ResourceLink";
import { NotChartedNote } from "../charts/placed/common";

function Body({ data }: { data: PermitDetailAnswer }) {
  const t = useT();
  return (
    <>
      <p className="notice notice-info" role="note" data-permit-note="true">
        {t("views.permit_detail.note_before")}
        <code>factory permit ...</code>
        {t("views.permit_detail.note_after")}
      </p>
      <NotChartedNote of="PermitDetail" />
      <dl className="facts">
        <Fact label={t("views.permit_detail.permit_id")} term="field.permit_id">
          <code data-permit-id="true">{data.permit}</code>
        </Fact>
        <Fact label={t("views.permit_detail.case")} term="field.case">
          {data.case === null ? t("views.permit_detail.not_recorded") : <ResourceLink kind="case" id={data.case} />}
        </Fact>
        <Fact label={t("views.permit_detail.candidate")} term="concept.candidate">
          {data.candidate === null ? (
            t("views.permit_detail.not_recorded")
          ) : (
            <ResourceLink kind="candidate" id={data.candidate} />
          )}
        </Fact>
      </dl>
      <Part id="permit-entry" term="concept.permit" title={t("views.permit_detail.entry_title")} empty={null}>
        <RowsTable caption={t("views.permit_detail.entry_caption")} rows={[data.entry]} />
      </Part>
      <Related id="permit-related">
        <Part
          id="permit-operations"
          term="concept.release_timeline"
          title={t("views.permit_detail.operations_title")}
          level={4}
          unreadable={data.operations === null}
          empty={data.operations?.length === 0 ? t("views.permit_detail.operations_empty") : null}
        >
          <RowsTable caption={t("views.permit_detail.operations_caption")} rows={data.operations ?? []} />
          <More shown={data.operations_more}>{t("views.permit_detail.operations_more")}</More>
        </Part>
        <Part
          id="permit-releases"
          term="concept.release_record"
          title={t("views.permit_detail.releases_title")}
          level={4}
          unreadable={data.releases === null}
          empty={data.releases?.length === 0 ? t("views.permit_detail.releases_empty") : null}
        >
          <RowsTable caption={t("views.permit_detail.releases_caption")} rows={data.releases ?? []} />
          <More shown={data.releases_more}>{t("views.permit_detail.releases_more")}</More>
        </Part>
      </Related>
    </>
  );
}

/** One release permit by its id (view only): its status by the approval store's rules, and what used it. */
export function PermitDetail() {
  const t = useT();
  const { permit } = useParams();
  return (
    <DetailScreen
      kind="permit"
      id={permit}
      titleId="permit-detail-title"
      title={t("views.permit_detail.title")}
      term="screen.permit_detail"
      trail={(id) => [
        { label: t("views.permit_detail.trail_release"), path: "/release" },
        { label: id === "" ? t("views.permit_detail.not_a_permit") : shortId(id) },
      ]}
      useRead={usePermitDetail}
    >
      {(data) => <Body data={data} />}
    </DetailScreen>
  );
}
