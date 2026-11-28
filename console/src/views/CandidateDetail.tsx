import { useParams } from "react-router";
import type { Candidate } from "../api/client";
import { useCandidate } from "../api/queries";
import { useT } from "../i18n/I18nProvider";
import { CandidateFacts } from "../components/CandidateFacts";
import { RowsTable } from "../components/RowsTable";
import { Heading } from "../components/Heading";
import { DetailScreen, shortId } from "../links/DetailScreen";
import { ListLink, More, Related } from "../links/DetailParts";
import { CandidateLineage } from "../charts/placed/Lineage";
import { NotChartedNote } from "../charts/placed/common";

/**
 * One candidate by digest (Y18 adds the way back and what names it): the facts of the candidate, its case and model
 * as links, the release records that serve it and the permits issued for it. The identifier in the address is checked
 * before any request is made.
 */
function Body({ data }: { data: Candidate }) {
  const t = useT();
  return (
    <>
      <CandidateFacts item={data.item} />
      <CandidateLineage data={data} />
      <NotChartedNote of="CandidateDetail">
        <ListLink path="/search" project={data.item.case ?? undefined}>
          {t("views.candidate_detail.trials_link")}
        </ListLink>
      </NotChartedNote>
      <Related id="candidate-related">
        <section aria-labelledby="candidate-releases" className="panel">
          <Heading level={4} id="candidate-releases" term="concept.release_record">
            {t("views.candidate_detail.releases_title")}
          </Heading>
          {data.releases === null ? (
            <p className="notice notice-unreadable" role="note" data-unreadable="true">
              {t("views.candidate_detail.releases_unreadable")}
            </p>
          ) : data.releases.length === 0 ? (
            <p className="none" data-empty="true">
              {t("views.candidate_detail.releases_none")}
            </p>
          ) : (
            <RowsTable caption={t("views.candidate_detail.releases_caption")} rows={data.releases} />
          )}
          <More shown={data.releases_more}>{t("views.candidate_detail.releases_more")}</More>
        </section>
        <section aria-labelledby="candidate-permits" className="panel">
          <Heading level={4} id="candidate-permits" term="concept.permit">
            {t("views.candidate_detail.permits_title")}
          </Heading>
          {data.permits === null ? (
            <p className="notice notice-unreadable" role="note" data-unreadable="true">
              {t("views.candidate_detail.permits_unreadable")}
            </p>
          ) : data.permits.length === 0 ? (
            <p className="none" data-empty="true">
              {t("views.candidate_detail.permits_none")}
            </p>
          ) : (
            <RowsTable caption={t("views.candidate_detail.permits_caption")} rows={data.permits} />
          )}
          <More shown={data.permits_more}>{t("views.candidate_detail.permits_more")}</More>
        </section>
      </Related>
    </>
  );
}

export function CandidateDetail() {
  const t = useT();
  const { digest } = useParams();
  return (
    <DetailScreen
      kind="candidate"
      id={digest}
      titleId="candidate-title"
      title={t("views.candidate_detail.title")}
      term="screen.candidate"
      trail={(id) => [
        { label: t("views.candidate_detail.trail_models"), path: "/models" },
        { label: id === "" ? t("views.candidate_detail.not_a_digest") : shortId(id) },
      ]}
      useRead={useCandidate}
      invalid={t("views.candidate_detail.invalid")}
    >
      {(data) => <Body data={data} />}
    </DetailScreen>
  );
}
