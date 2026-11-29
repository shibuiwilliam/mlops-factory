import type { ReactNode } from "react";
import { Link, useLocation } from "react-router";
import type { CandidateItem, LoopItem, ScopeQuery, WorkflowItem } from "../api/client";
import { Col } from "../components/Col";
import { Heading } from "../components/Heading";
import type { TermId } from "../glossary";
import { LegendScope } from "../components/InfoChip";
import { IntegrityText } from "../components/CandidateFacts";
import { MeasureValue } from "../components/MeasureValue";
import { StatusBadge } from "../components/StatusBadge";
import { Time } from "../format";
import { useT } from "../i18n/I18nProvider";
import { parseLang } from "../i18n/locale";
import { selectionSearch } from "../scope/scope";
import { ResourceLink } from "./ResourceLink";
import { requestOfLoop } from "./resources";

/** The state shown when a record cannot be read: a code of the API, not text. */
const UNREADABLE = "unreadable";

/** The "Related resources" section of a detail screen: what this resource is connected to, each as a typed link. */
export function Related({ id, children }: { id: string; children: ReactNode }) {
  const t = useT();
  return (
    <section aria-labelledby={`${id}-title`} className="panel detail-related" data-panel={id}>
      <Heading level={3} id={`${id}-title`} term="concept.related_resources">
        {t("links.related.title")}
      </Heading>
      {children}
    </section>
  );
}

/**
 * One section of a detail screen: its heading with the chip of what it lists, and either `empty` (said in words, never
 * an empty table) or the content.
 */
export function Part({
  id,
  term,
  title,
  empty,
  unreadable = false,
  level = 3,
  children,
}: {
  id: string;
  term: TermId;
  title: string;
  /** Said instead of the content when there is nothing to list; null when there is content. */
  empty: string | null;
  /** The list could not be read (the answer has `null`, not `[]`): said as such, never as "none". */
  unreadable?: boolean;
  level?: 3 | 4;
  children: ReactNode;
}) {
  const t = useT();
  return (
    <section aria-labelledby={id} className="panel" data-panel={id}>
      <Heading level={level} id={id} term={term}>
        {title}
      </Heading>
      {unreadable ? (
        <p className="notice notice-unreadable" role="note" data-unreadable="true">
          {t("links.part.unreadable", { title: title.toLowerCase() })}
        </p>
      ) : empty === null ? (
        children
      ) : (
        <p className="none" data-empty="true">
          {empty}
        </p>
      )}
    </section>
  );
}

/**
 * A link to a list screen filtered to a Project (`/models?project=anomaly`): where "more" of a short list is. It is a
 * list, not a resource, so it SETS the Project (the detail it is on is not filtered by one).
 */
export function ListLink({ path, project, children }: { path: string; project: ScopeQuery["project"]; children: ReactNode }) {
  const { search } = useLocation();
  return (
    <Link to={{ pathname: path, search: selectionSearch({ project }, parseLang(search)) }} className="resource-link" data-list-link={path}>
      {children}
    </Link>
  );
}

/** A short list says it is short, and where the rest is. */
export function More({ shown, children }: { shown: boolean; children: ReactNode }) {
  if (!shown) return null;
  return (
    <p className="hint detail-more" data-more="true">
      {children}
    </p>
  );
}

/** The candidates of a case: digest, model, schema, when it was frozen, integrity. */
export function CandidatesTable({ items, caption }: { items: readonly CandidateItem[]; caption: string }) {
  const t = useT();
  return (
    <LegendScope>
      <table className="rows">
        <caption>{caption}</caption>
        <thead>
          <tr>
            <Col term="concept.candidate">{t("links.candidates.col_candidate")}</Col>
            <Col term="field.model_id">{t("links.candidates.col_model")}</Col>
            <Col term="dimension.created_at">{t("links.candidates.col_frozen_at")}</Col>
            <Col term="field.integrity">{t("links.candidates.col_integrity")}</Col>
          </tr>
        </thead>
        <tbody>
          {items.map((item) => (
            <tr key={item.candidate} data-integrity={item.integrity}>
              <th scope="row">
                <ResourceLink kind="candidate" id={item.candidate} />
              </th>
              <td>
                {item.model_id === null || item.model_id === undefined ? (
                  t("links.not_provided")
                ) : (
                  <ResourceLink kind="model" id={item.model_id} owner={item.case} />
                )}
              </td>
              <td>
                <Time value={item.created_at} missing={t("components.status.not_recorded")} />
              </td>
              <td>
                <IntegrityText item={item} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </LegendScope>
  );
}

/** The pipeline workflows of a case: id (a link), state, new trainings, cache hits, when it started. */
export function WorkflowsTable({ items, caption }: { items: readonly WorkflowItem[]; caption: string }) {
  const t = useT();
  return (
    <LegendScope>
      <table className="rows">
        <caption>{caption}</caption>
        <thead>
          <tr>
            <Col term="concept.workflow">{t("links.workflows.col_workflow")}</Col>
            <Col term="field.status">{t("links.workflows.col_status")}</Col>
            <Col term="metric.training_runs">{t("links.workflows.col_trainings")}</Col>
            <Col term="metric.cache_hits">{t("links.workflows.col_cache_hits")}</Col>
            <Col term="dimension.started_at">{t("links.workflows.col_started")}</Col>
          </tr>
        </thead>
        <tbody>
          {items.map((item) => (
            <tr key={item.workflow_id} data-integrity={item.integrity}>
              <th scope="row">
                <ResourceLink kind="workflow" id={item.workflow_id} />
              </th>
              <td>
                <StatusBadge status={item.status} />
              </td>
              <td>
                <MeasureValue measure={item.training_runs} />
              </td>
              <td>
                <MeasureValue measure={item.cache_hits} />
              </td>
              <td>
                <Time value={item.started_at} missing={t("components.status.not_recorded")} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </LegendScope>
  );
}

/**
 * The loops of a case. An experiment loop belongs to an improvement request (its id says which): the loop is a link to
 * that request's screen. A development loop belongs to a task, not to a request or a case, and has no screen.
 */
export function LoopsTable({
  items,
  caption,
  linkLoops = true,
}: {
  items: readonly LoopItem[];
  caption: string;
  /**
   * false on the request's own screen, where a link to the request would only lead back to it: the id then opens the
   * loop's own screen
   */
  linkLoops?: boolean;
}) {
  const t = useT();
  return (
    <LegendScope>
      <table className="rows">
        <caption>{caption}</caption>
        <thead>
          <tr>
            <Col term="concept.loop">{t("links.loops.col_loop")}</Col>
            <Col term="field.last_recorded_state">{t("links.loops.col_state")}</Col>
            <Col term="field.stop_reason">{t("links.loops.col_stopped")}</Col>
            <Col term="metric.trials">{t("links.loops.col_trials")}</Col>
          </tr>
        </thead>
        <tbody>
          {items.map((item) => (
            <tr key={`${item.kind}-${item.loop_id}`} data-loop-kind={item.kind} data-integrity={item.integrity}>
              <th scope="row">
                {linkLoops ? <LoopLink loopId={item.loop_id} kind={item.kind} /> : <OwnLoopLink loopId={item.loop_id} kind={item.kind} />}
              </th>
              <td>
                <StatusBadge status={item.status} />
              </td>
              <td data-stop-state={item.stop_state ?? "none"}>
                {item.status === "unreadable" || item.stop_state === "unreadable" ? (
                  <StatusBadge status={UNREADABLE} />
                ) : item.stop_state === "not_recorded" ? (
                  t("components.status.not_recorded")
                ) : item.stop_reason === null || item.stop_reason === undefined ? (
                  t("links.not_stopped")
                ) : (
                  item.stop_reason.replaceAll("_", " ")
                )}
              </td>
              <td>
                <MeasureValue measure={item.trials} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </LegendScope>
  );
}

/** An experiment loop's id as a link to the loop's own screen; a development loop has none, so its id is text. */
export function OwnLoopLink({ loopId, kind }: { loopId: string; kind: "experiment" | "development" }) {
  if (kind !== "experiment") return <code>{loopId}</code>;
  return (
    <ResourceLink kind="loop" id={loopId}>
      <code>{loopId}</code>
    </ResourceLink>
  );
}

/** A loop's id: for an experiment loop a link to its improvement request, else (a development loop, a marker) the id as text. */
export function LoopLink({ loopId, kind }: { loopId: string; kind: "experiment" | "development" }) {
  const request = kind === "experiment" ? requestOfLoop(loopId) : null;
  if (request === null) return <code>{loopId}</code>;
  return (
    <ResourceLink kind="experiment" id={request}>
      <code>{loopId}</code>
    </ResourceLink>
  );
}
