import type { Row, Scope } from "../../api/client";
import { CASE_NAMES } from "../../components/CaseList";
import { selectionCut } from "../../components/SelectionUnknown";
import { useT } from "../../i18n";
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
  const t = useT();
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
          title={t("charts.routes.title")}
          term="concept.chart_route"
          level={level}
          slots={[]}
          ab={null}
          emptyText={
            unreadable.length > 0
              ? t("charts.routes.empty_unreadable")
              : byModel
                ? t(selectionCut(scope) ? "charts.routes.empty_incomplete" : "charts.routes.empty_model", {
                    project: scope?.project ?? t("charts.routes.the_project"),
                    model: scope?.model ?? t("charts.routes.the_model"),
                  })
                : t("charts.routes.empty_none")
          }
        />
      ) : (
        routed.map((entry) => {
          const placed = routeSlotsOf(entry.rows);
          return (
            <div key={entry.name} data-route-case={entry.name}>
              <BlueGreenDiagram
                title={t("charts.routes.title_case", { case: entry.name })}
                term="concept.chart_route"
                level={level}
                slots={placed.slots}
                routeGeneration={placed.routeGeneration}
                ab={null}
                emptyText={t("charts.routes.empty_port")}
              />
              {hasCurrent(entry.rows) ? null : (
                <p className="hint" data-route-current-missing={entry.name}>
                  {t(
                    // (under an incomplete selection the current release may well be the model's: nothing is claimed)
                    selectionCut(scope)
                      ? placed.slots.length === 1
                        ? "charts.routes.current_missing.incomplete.one"
                        : "charts.routes.current_missing.incomplete.other"
                      : byModel
                        ? placed.slots.length === 1
                          ? "charts.routes.current_missing.model.one"
                          : "charts.routes.current_missing.model.other"
                        : placed.slots.length === 1
                          ? "charts.routes.current_missing.plain.one"
                          : "charts.routes.current_missing.plain.other",
                  )}
                </p>
              )}
              {placed.otherPort > 0 ? (
                <p className="hint" data-chart-unplaced="other-port">
                  {t(placed.otherPort === 1 ? "charts.routes.other_port.one" : "charts.routes.other_port.other", { n: placed.otherPort })}
                </p>
              ) : null}
              {placed.sharedPort > 0 ? (
                <p className="hint" data-chart-unplaced="shared-port">
                  {t(placed.sharedPort === 1 ? "charts.routes.shared_port.one" : "charts.routes.shared_port.other", { n: placed.sharedPort })}
                </p>
              ) : null}
            </div>
          );
        })
      )}
      {unreadable.length > 0 ? (
        <p className="notice notice-unreadable" role="note" data-route-problem="unreadable" data-chart-unrouted="unreadable">
          {t(unreadable.length === 1 ? "charts.routes.unreadable.one" : "charts.routes.unreadable.other", { names: unreadable.join(", ") })}
        </p>
      ) : null}
      {notInResponse.length > 0 ? (
        <p className="hint" data-route-problem="not_in_response" data-chart-unrouted="not_in_response">
          {t(
            byModel
              ? notInResponse.length === 1
                ? "charts.routes.not_in_response.model.one"
                : "charts.routes.not_in_response.model.other"
              : notInResponse.length === 1
                ? "charts.routes.not_in_response.plain.one"
                : "charts.routes.not_in_response.plain.other",
            { names: notInResponse.join(", ") },
          )}
        </p>
      ) : null}
      {absent.length > 0 ? (
        <p className="hint" data-route-problem="absent" data-chart-unrouted="absent">
          {t(absent.length === 1 ? "charts.routes.absent.one" : "charts.routes.absent.other", { names: absent.join(", ") })}
        </p>
      ) : null}
    </div>
  );
}

/** The operations that name a release, newest first (the order the API gives), as a timeline of the last state each recorded. */
export function ReleaseTimeline({ operations }: { operations: readonly Row[] | null }) {
  const t = useT();
  const rows = operations ?? [];
  const shown = rows.slice(0, MAX_TIMELINE);
  return (
    <div data-placed="release-timeline">
      <StateTimeline
        title={t("charts.routes.timeline_title")}
        term="concept.chart_release_timeline"
        level={4}
        events={operationEventsOf(t, shown)}
        emptyText={operations === null ? t("charts.routes.timeline_unreadable") : t("charts.routes.timeline_empty")}
      />
      <CapNote shown={shown.length} total={rows.length} what={t("charts.cap.what.operations")} />
    </div>
  );
}
