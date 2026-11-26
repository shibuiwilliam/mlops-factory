import type { ReactNode } from "react";
import { Link } from "react-router";
import type { CandidateItem, LoopItem, ScopeQuery, WorkflowItem } from "../api/client";
import { Col } from "../components/Col";
import { Heading } from "../components/Heading";
import type { TermId } from "../glossary";
import { LegendScope } from "../components/InfoChip";
import { IntegrityText } from "../components/CandidateFacts";
import { MeasureValue } from "../components/MeasureValue";
import { StatusBadge } from "../components/StatusBadge";
import { Time } from "../format";
import { selectionSearch } from "../scope/scope";
import { ResourceLink } from "./ResourceLink";
import { requestOfLoop } from "./resources";

/** The "Related resources" section of a detail screen: what this resource is connected to, each as a typed link. */
export function Related({ id, children }: { id: string; children: ReactNode }) {
  return (
    <section aria-labelledby={`${id}-title`} className="panel detail-related" data-panel={id}>
      <Heading level={3} id={`${id}-title`} term="concept.related_resources">
        Related resources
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
  return (
    <section aria-labelledby={id} className="panel" data-panel={id}>
      <Heading level={level} id={id} term={term}>
        {title}
      </Heading>
      {unreadable ? (
        <p className="notice notice-unreadable" role="note" data-unreadable="true">
          Unreadable: {title.toLowerCase()} could not be read, so nothing is said about them (this is not &quot;none&quot;).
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
  return (
    <Link to={{ pathname: path, search: selectionSearch({ project }) }} className="resource-link" data-list-link={path}>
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
  return (
    <LegendScope>
      <table className="rows">
        <caption>{caption}</caption>
        <thead>
          <tr>
            <Col term="concept.candidate">Candidate</Col>
            <Col term="field.model_id">Model</Col>
            <Col term="dimension.created_at">Frozen at</Col>
            <Col term="field.integrity">Integrity</Col>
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
                  "not provided"
                ) : (
                  <ResourceLink kind="model" id={item.model_id} owner={item.case} />
                )}
              </td>
              <td>
                <Time value={item.created_at} />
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
  return (
    <LegendScope>
      <table className="rows">
        <caption>{caption}</caption>
        <thead>
          <tr>
            <Col term="concept.workflow">Workflow</Col>
            <Col term="field.status">Status</Col>
            <Col term="metric.training_runs">New trainings</Col>
            <Col term="metric.cache_hits">Cache hits</Col>
            <Col term="dimension.started_at">Started</Col>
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
                <Time value={item.started_at} />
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
  /** false on the request's own screen, where the loops are the page and a link would only lead back to it */
  linkLoops?: boolean;
}) {
  return (
    <LegendScope>
      <table className="rows">
        <caption>{caption}</caption>
        <thead>
          <tr>
            <Col term="concept.loop">Loop</Col>
            <Col term="field.last_recorded_state">Last recorded state</Col>
            <Col term="field.stop_reason">Stopped because</Col>
            <Col term="metric.trials">Trials</Col>
          </tr>
        </thead>
        <tbody>
          {items.map((item) => (
            <tr key={`${item.kind}-${item.loop_id}`} data-loop-kind={item.kind} data-integrity={item.integrity}>
              <th scope="row">
                {linkLoops ? <LoopLink loopId={item.loop_id} kind={item.kind} /> : <code>{item.loop_id}</code>}
              </th>
              <td>
                <StatusBadge status={item.status} />
              </td>
              <td>{item.stop_reason === null || item.stop_reason === undefined ? "not stopped" : item.stop_reason.replaceAll("_", " ")}</td>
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
