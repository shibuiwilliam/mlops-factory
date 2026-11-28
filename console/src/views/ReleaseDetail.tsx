import { useParams } from "react-router";
import type { ReleaseDetail as ReleaseDetailAnswer } from "../api/client";
import { useReleaseDetail } from "../api/detailQueries";
import { useT } from "../i18n/I18nProvider";
import type { MessageKey } from "../i18n/translate";
import { Fact } from "../components/Fact";
import { RowsTable } from "../components/RowsTable";
import { InfoChip } from "../components/InfoChip";
import type { TermId } from "../glossary";
import { DetailScreen, shortId } from "../links/DetailScreen";
import { More, Part, Related } from "../links/DetailParts";
import { ResourceLink } from "../links/ResourceLink";
import { ReleaseTimeline, RouteDiagrams } from "../charts/placed/Routes";

/** What each route slot says (the key of its words), and the glossary entry of its word (the chip that follows the word). */
const SLOT: Readonly<Record<ReleaseDetailAnswer["slot"], { readonly term: TermId; readonly words: MessageKey }>> = {
  current: { term: "word.current", words: "views.release_detail.slot_current" },
  retained: { term: "word.retained", words: "views.release_detail.slot_retained" },
  not_routed: { term: "word.not_routed", words: "views.release_detail.slot_not_routed" },
  unknown: {
    term: "word.unknown",
    words: "views.release_detail.slot_unknown",
  },
};

function Body({ data }: { data: ReleaseDetailAnswer }) {
  const t = useT();
  return (
    <>
      <dl className="facts">
        <Fact label={t("views.release_detail.release_id")} term="field.release_id">
          <code data-release-id="true">{data.release}</code>
        </Fact>
        <Fact label={t("views.release_detail.case")} term="field.case">
          {data.case === null ? t("views.release_detail.not_recorded") : <ResourceLink kind="case" id={data.case} />}
        </Fact>
        <Fact label={t("views.release_detail.candidate")} term="concept.candidate">
          {data.candidate === null ? (
            t("views.release_detail.not_recorded")
          ) : (
            <ResourceLink kind="candidate" id={data.candidate} />
          )}
        </Fact>
        <Fact label={t("views.release_detail.permit")} term="concept.permit">
          {data.permit === null ? t("views.release_detail.not_recorded") : <ResourceLink kind="permit" id={data.permit} />}
        </Fact>
        <Fact label={t("views.release_detail.route_slot")} term="field.route_slot">
          <span className="badge" data-status={data.slot}>
            {data.slot.replaceAll("_", " ")}
          </span>
          <InfoChip term={SLOT[data.slot].term} /> <span className="hint">{t(SLOT[data.slot].words)}</span>
        </Fact>
      </dl>
      <Part
        id="release-entry"
        term="concept.release_record"
        title={t("views.release_detail.entry_title")}
        empty={
          data.entry === null
            ? t("views.release_detail.entry_empty")
            : null
        }
      >
        {data.entry === null ? null : <RowsTable caption={t("views.release_detail.entry_caption")} rows={[data.entry]} />}
      </Part>
      <Part
        id="release-operations"
        term="concept.release_timeline"
        title={t("views.release_detail.operations_title")}
        unreadable={data.operations === null}
        empty={data.operations?.length === 0 ? t("views.release_detail.operations_empty") : null}
      >
        <RowsTable caption={t("views.release_detail.operations_caption")} rows={data.operations ?? []} />
        <More shown={data.operations_more}>
          {t("views.release_detail.operations_more")}
        </More>
      </Part>
      <ReleaseTimeline operations={data.operations} />
      <Part
        id="release-routes"
        term="concept.routes"
        title={t("views.release_detail.routes_title")}
        empty={data.routes.length === 0 ? t("views.release_detail.routes_empty") : null}
      >
        <RowsTable caption={t("views.release_detail.routes_caption")} rows={data.routes} />
      </Part>
      <RouteDiagrams rows={data.routes} level={3} />
      <Related id="release-related">
        <Part
          id="release-jobs"
          term="concept.job"
          title={t("views.release_detail.jobs_title")}
          level={4}
          unreadable={data.async_jobs === null && data.batch_jobs === null}
          empty={
            data.async_jobs?.length === 0 && data.batch_jobs?.length === 0
              ? t("views.release_detail.jobs_empty")
              : null
          }
        >
          <ul className="plain">
            {[...(data.async_jobs ?? []), ...(data.batch_jobs ?? [])].map((job) => (
              <li key={job}>
                <ResourceLink kind="job" id={job} />
              </li>
            ))}
          </ul>
          {data.async_jobs === null || data.batch_jobs === null ? (
            <p className="notice notice-unreadable" role="note" data-unreadable="true">
              {data.async_jobs === null
                ? t("views.release_detail.jobs_unreadable_async")
                : t("views.release_detail.jobs_unreadable_batch")}
            </p>
          ) : null}
          <More shown={data.jobs_more}>{t("views.release_detail.jobs_more")}</More>
        </Part>
        <Part
          id="release-permit"
          term="concept.permit"
          title={t("views.release_detail.permit_title")}
          level={4}
          unreadable={data.permit_read === "unreadable"}
          empty={
            data.permit_read === "not_named"
              ? t("views.release_detail.permit_not_named")
              : data.permit_read === "absent"
                ? t("views.release_detail.permit_absent")
                : null
          }
        >
          {data.permit_entry === null ? null : <RowsTable caption={t("views.release_detail.permit_caption")} rows={[data.permit_entry]} />}
        </Part>
      </Related>
    </>
  );
}

/** One release by its id: its record, the case, candidate and permit it names, its slot in the route, and the operations that name it. */
export function ReleaseDetail() {
  const t = useT();
  const { release } = useParams();
  return (
    <DetailScreen
      kind="release"
      id={release}
      titleId="release-detail-title"
      title={t("views.release_detail.title")}
      term="screen.release_detail"
      trail={(id) => [
        { label: t("views.release_detail.trail_release"), path: "/release" },
        { label: id === "" ? t("views.release_detail.not_a_release") : shortId(id) },
      ]}
      useRead={useReleaseDetail}
    >
      {(data) => <Body data={data} />}
    </DetailScreen>
  );
}
