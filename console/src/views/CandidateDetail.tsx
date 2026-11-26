import { useParams } from "react-router";
import type { Candidate } from "../api/client";
import { useCandidate } from "../api/queries";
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
  return (
    <>
      <CandidateFacts item={data.item} />
      <CandidateLineage data={data} />
      <NotChartedNote of="CandidateDetail">
        <ListLink path="/search" project={data.item.case ?? undefined}>
          Trials and their dev values: the Search screen
        </ListLink>
      </NotChartedNote>
      <Related id="candidate-related">
        <section aria-labelledby="candidate-releases" className="panel">
          <Heading level={4} id="candidate-releases" term="concept.release_record">
            Release records that serve this candidate
          </Heading>
          {data.releases === null ? (
            <p className="notice notice-unreadable" role="note" data-unreadable="true">
              Unreadable: the release records could not be read, so nothing is said about them (this is not "none").
            </p>
          ) : data.releases.length === 0 ? (
            <p className="none" data-empty="true">
              No release record names this candidate.
            </p>
          ) : (
            <RowsTable caption="Release records that serve this candidate, newest first" rows={data.releases} />
          )}
          <More shown={data.releases_more}>Only the newest 20 release records are listed, newest first.</More>
        </section>
        <section aria-labelledby="candidate-permits" className="panel">
          <Heading level={4} id="candidate-permits" term="concept.permit">
            Permits issued for this candidate
          </Heading>
          {data.permits === null ? (
            <p className="notice notice-unreadable" role="note" data-unreadable="true">
              Unreadable: the permits could not be read, so nothing is said about them (this is not "none").
            </p>
          ) : data.permits.length === 0 ? (
            <p className="none" data-empty="true">
              No permit was issued for this candidate.
            </p>
          ) : (
            <RowsTable caption="Permits issued for this candidate, newest first" rows={data.permits} />
          )}
          <More shown={data.permits_more}>Only the newest 20 permits are listed, newest first.</More>
        </section>
      </Related>
    </>
  );
}

export function CandidateDetail() {
  const { digest } = useParams();
  return (
    <DetailScreen
      kind="candidate"
      id={digest}
      titleId="candidate-title"
      title="Candidate"
      term="screen.candidate"
      trail={(id) => [{ label: "Models", path: "/models" }, { label: id === "" ? "(not a digest)" : shortId(id) }]}
      useRead={useCandidate}
      invalid="The identifier in the address is not a sha256 digest, so nothing was requested."
    >
      {(data) => <Body data={data} />}
    </DetailScreen>
  );
}
