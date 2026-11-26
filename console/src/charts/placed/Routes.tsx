import type { Row, Scope } from "../../api/client";
import { CASE_NAMES } from "../../components/CaseList";
import { operationEventsOf, routeProblemOf, routeSlotsOf } from "../adapters";
import { BlueGreenDiagram } from "../BlueGreenDiagram";
import { StateTimeline } from "../StateTimeline";
import { CapNote } from "./common";

/** At most this many operations are drawn on a release's timeline (the newest); the table lists the rest. */
export const MAX_TIMELINE = 10;

/** A case has a route to draw when one of its rows names a release: the current one or a retained one (a retained release is a route too). */
const hasRoute = (rows: readonly Row[]) => rows.some((row) => (row.dimensions.release_id ?? "") !== "");
const hasCurrent = (rows: readonly Row[]) => rows.some((row) => row.dimensions.role === "current" && (row.dimensions.release_id ?? "") !== "");

/** Whether the answer says it was narrowed to a Model: its rows are filtered by candidate, so a row that is not there is not thereby a route that is not published. */
const narrowedToModel = (scope: Scope | undefined): boolean =>
  scope !== undefined && scope.model !== null && scope.model !== undefined && (scope.applied === "filtered" || scope.applied === "partial");

/**
 * The route of each case that has one, as the Blue and Green slots under the router (the A/B experiment is a separate
 * element and says it is not recorded: no allocation is read). A case with no published route has no diagram and is
 * named. The slot of a release is told by the factory's default ports (the route document records none), and a release
 * on another port is not placed: it is counted.
 */
export function RouteDiagrams({ rows, level = 4, scope }: { rows: readonly Row[]; level?: 3 | 4; scope?: Scope | undefined }) {
  const byModel = narrowedToModel(scope);
  const cases = CASE_NAMES.map((name) => ({ name, rows: rows.filter((row) => row.dimensions.case === name) })).filter((entry) => entry.rows.length > 0);
  const routed = cases.filter((entry) => hasRoute(entry.rows));
  const unrouted = cases.filter((entry) => !hasRoute(entry.rows)).map((entry) => ({ name: entry.name, why: routeProblemOf(entry.rows) }));
  const unreadable = unrouted.filter((entry) => entry.why === "unreadable").map((entry) => entry.name);
  const absent = unrouted.filter((entry) => entry.why === "absent").map((entry) => entry.name);
  const notInResponse = unrouted.filter((entry) => entry.why === "not_in_response").map((entry) => entry.name);
  return (
    <div data-placed="route-diagrams">
      {routed.length === 0 ? (
        <BlueGreenDiagram
          title="Route: Blue and Green slots"
          term="concept.chart_route"
          level={level}
          slots={[]}
          ab={null}
          emptyText={
            unreadable.length > 0
              ? "No route could be drawn: a route document could not be read (see below), and no other case has a published route."
              : byModel
                ? `No route for the selected model is in this response (${scope?.project ?? "the project"} / ${scope?.model ?? "the model"}), so there is no slot to draw.`
                : "No case has a published route, so there is no slot to draw."
          }
        />
      ) : (
        routed.map((entry) => {
          const placed = routeSlotsOf(entry.rows);
          return (
            <div key={entry.name} data-route-case={entry.name}>
              <BlueGreenDiagram
                title={`Route of ${entry.name}`}
                term="concept.chart_route"
                level={level}
                slots={placed.slots}
                routeGeneration={placed.routeGeneration}
                ab={null}
                emptyText="The route's upstream is not a default Blue or Green port, so the slot cannot be told."
              />
              {hasCurrent(entry.rows) ? null : (
                <p className="hint" data-route-current-missing={entry.name}>
                  The current release of this route is not in this response{byModel ? ": it is not for the selected model, so only the retained release" : ", so only the retained release"}
                  {placed.slots.length === 1 ? " is" : "s are"} drawn (the route generation is not recorded here).
                </p>
              )}
              {placed.otherPort > 0 ? (
                <p className="hint" data-chart-unplaced="other-port">
                  {placed.otherPort} release{placed.otherPort === 1 ? "" : "s"} of this route {placed.otherPort === 1 ? "is" : "are"} not placed: the slot is told by the default ports (Blue 8101, Green 8102) and the route names another port.
                </p>
              ) : null}
              {placed.sharedPort > 0 ? (
                <p className="hint" data-chart-unplaced="shared-port">
                  {placed.sharedPort} release{placed.sharedPort === 1 ? "" : "s"} of this route {placed.sharedPort === 1 ? "shares its" : "share their"} port with the release already placed, and the route document records no slot to tell them apart: {placed.sharedPort === 1 ? "it is" : "they are"} not placed (see the table).
                </p>
              ) : null}
            </div>
          );
        })
      )}
      {unreadable.length > 0 ? (
        <p className="notice notice-unreadable" role="note" data-route-problem="unreadable" data-chart-unrouted="unreadable">
          The route document of {unreadable.join(", ")} could not be read: no diagram can be drawn for {unreadable.length === 1 ? "it" : "them"} (this is not &quot;no route is published&quot;).
        </p>
      ) : null}
      {notInResponse.length > 0 ? (
        <p className="hint" data-route-problem="not_in_response" data-chart-unrouted="not_in_response">
          This response has no current route row for {notInResponse.join(", ")}{byModel ? " under the selected model" : ""}: no diagram is drawn for {notInResponse.length === 1 ? "it" : "them"}, and this does not say that no route is published.
        </p>
      ) : null}
      {absent.length > 0 ? (
        <p className="hint" data-route-problem="absent" data-chart-unrouted="absent">
          No route is published for {absent.join(", ")}: no diagram is drawn for {absent.length === 1 ? "it" : "them"}.
        </p>
      ) : null}
    </div>
  );
}

/** The operations that name a release, newest first (the order the API gives), as a timeline of the last state each recorded. */
export function ReleaseTimeline({ operations }: { operations: readonly Row[] | null }) {
  const rows = operations ?? [];
  const shown = rows.slice(0, MAX_TIMELINE);
  return (
    <div data-placed="release-timeline">
      <StateTimeline
        title="Operations that name this release"
        term="concept.chart_release_timeline"
        level={4}
        events={operationEventsOf(shown)}
        emptyText={operations === null ? "The operations could not be read, so nothing is said about them." : "No operation names this release."}
      />
      <CapNote shown={shown.length} total={rows.length} what="operations (newest first)" />
    </div>
  );
}
