import { useParams } from "react-router";
import type { ReleaseDetail as ReleaseDetailAnswer } from "../api/client";
import { useReleaseDetail } from "../api/detailQueries";
import { Fact } from "../components/Fact";
import { RowsTable } from "../components/RowsTable";
import { InfoChip } from "../components/InfoChip";
import type { TermId } from "../glossary";
import { DetailScreen, shortId } from "../links/DetailScreen";
import { More, Part, Related } from "../links/DetailParts";
import { ResourceLink } from "../links/ResourceLink";
import { ReleaseTimeline, RouteDiagrams } from "../charts/placed/Routes";

/** What each route slot says, and the glossary entry of its word (the chip that follows the word). */
const SLOT: Readonly<Record<ReleaseDetailAnswer["slot"], { readonly term: TermId; readonly words: string }>> = {
  current: { term: "word.current", words: "the route serves this release now" },
  retained: {
    term: "word.retained",
    words: "the route keeps this release for the keys that are not finished (the other slot of Blue/Green)",
  },
  not_routed: { term: "word.not_routed", words: "the route of its case, which was read, does not name this release" },
  unknown: {
    term: "word.unknown",
    words: "the route document could not be read, or the case has no current route: nothing is known of its slot",
  },
};

function Body({ data }: { data: ReleaseDetailAnswer }) {
  return (
    <>
      <dl className="facts">
        <Fact label="Release id" term="field.release_id">
          <code data-release-id="true">{data.release}</code>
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
        <Fact label="Permit" term="concept.permit">
          {data.permit === null ? "not recorded" : <ResourceLink kind="permit" id={data.permit} />}
        </Fact>
        <Fact label="Route slot" term="field.route_slot">
          <span className="badge" data-status={data.slot}>
            {data.slot.replaceAll("_", " ")}
          </span>
          <InfoChip term={SLOT[data.slot].term} /> <span className="hint">{SLOT[data.slot].words}</span>
        </Fact>
      </dl>
      <Part
        id="release-entry"
        term="concept.release_record"
        title="Release record"
        empty={
          data.entry === null
            ? "No release record was written for this id: it is named only by the operations and the route below."
            : null
        }
      >
        {data.entry === null ? null : <RowsTable caption="Release record" rows={[data.entry]} />}
      </Part>
      <Part
        id="release-operations"
        term="concept.release_timeline"
        title="Deploy and rollback operations that name this release"
        unreadable={data.operations === null}
        empty={data.operations?.length === 0 ? "No operation names this release." : null}
      >
        <RowsTable caption="Operations that name this release, newest first" rows={data.operations ?? []} />
        <More shown={data.operations_more}>
          Only the newest 50 operations are listed, newest first (a rollback is the newest); older ones are left out.
        </More>
      </Part>
      <ReleaseTimeline operations={data.operations} />
      <Part
        id="release-routes"
        term="concept.routes"
        title="Route of the case: Blue/Green slots"
        empty={data.routes.length === 0 ? "No route is published for the case of this release." : null}
      >
        <RowsTable caption="Route of the case of this release" rows={data.routes} />
      </Part>
      <RouteDiagrams rows={data.routes} level={3} />
      <Related id="release-related">
        <Part
          id="release-jobs"
          term="concept.job"
          title="Inference jobs that ran on this release"
          level={4}
          unreadable={data.async_jobs === null && data.batch_jobs === null}
          empty={
            data.async_jobs?.length === 0 && data.batch_jobs?.length === 0
              ? "No asynchronous or batch job names this release."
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
              Unreadable: the {data.async_jobs === null ? "asynchronous job store" : "batch job tables"} could not be read, so the
              jobs listed are only those of the other store.
            </p>
          ) : null}
          <More shown={data.jobs_more}>Only the newest jobs are listed.</More>
        </Part>
        <Part
          id="release-permit"
          term="concept.permit"
          title="Permit named by this release"
          level={4}
          unreadable={data.permit_read === "unreadable"}
          empty={
            data.permit_read === "not_named"
              ? "This release names no permit."
              : data.permit_read === "absent"
                ? "The release names a permit, but no permit row was found for it."
                : null
          }
        >
          {data.permit_entry === null ? null : <RowsTable caption="Permit named by this release" rows={[data.permit_entry]} />}
        </Part>
      </Related>
    </>
  );
}

/** One release by its id: its record, the case, candidate and permit it names, its slot in the route, and the operations that name it. */
export function ReleaseDetail() {
  const { release } = useParams();
  return (
    <DetailScreen
      kind="release"
      id={release}
      titleId="release-detail-title"
      title="Release"
      term="screen.release_detail"
      trail={(id) => [{ label: "Release", path: "/release" }, { label: id === "" ? "(not a release id)" : shortId(id) }]}
      useRead={useReleaseDetail}
    >
      {(data) => <Body data={data} />}
    </DetailScreen>
  );
}
