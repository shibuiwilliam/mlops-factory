import type { Scope, ScopeQuery, ScopeSection } from "../api/client";
import { InfoChip } from "../components/InfoChip";
import { useT } from "../i18n/I18nProvider";
import type { Translate } from "../i18n/translate";
import type { TermId } from "../glossary";
import { useSelection } from "./useScope";

/**
 * The glossary entry of each word of `Scope["unfiltered_sections"]` (a `Record` over the generated type: a section
 * the backend adds is a type error here until it has a word). The first 17 are the dashboard's sections; the rest
 * are what the project and model filter itself cannot split.
 */
const SECTION_TERMS: Readonly<Record<ScopeSection, { readonly term: TermId }>> = {
  errors: { term: "section.errors" },
  latency: { term: "section.latency" },
  records: { term: "section.records" },
  releases: { term: "section.releases" },
  labels: { term: "section.labels" },
  quality: { term: "section.quality" },
  drift: { term: "section.drift" },
  experiments: { term: "section.experiments" },
  review: { term: "section.review" },
  operations: { term: "section.operations" },
  queues: { term: "section.queues" },
  budget: { term: "section.budget" },
  requests: { term: "section.requests" },
  processes: { term: "section.processes" },
  jobs: { term: "section.jobs" },
  routes: { term: "section.routes" },
  permits: { term: "section.permits" },
  model: { term: "concept.unfiltered_model" },
  contracts: { term: "concept.unfiltered_contracts" },
  baseline_model: { term: "concept.unfiltered_baseline_model" },
  aggregates: { term: "concept.unfiltered_aggregates" },
  temporal: { term: "concept.unfiltered_temporal" },
  candidate_scan: { term: "concept.unfiltered_candidate_scan" },
  unattributed_candidates: { term: "concept.unfiltered_unattributed_candidates" },
};

export const SCOPE_SECTIONS = Object.keys(SECTION_TERMS);

/** What a section is called on the screen: its name, in words. */
export function sectionWords(section: string): string {
  return section.replaceAll("_", " ");
}

function label(project: string, model: string | null | undefined): string {
  return model === null || model === undefined ? project : `${project} / ${model}`;
}

/** A selection (or an answer's echo of one) in words: all projects, a project, a project and a model. */
function asWords(project: string | null | undefined, model: string | null | undefined, t: Translate): string {
  if (project === null || project === undefined) {
    return model === null || model === undefined ? t("scope.words.all_projects") : t("scope.words.all_projects_model", { model });
  }
  return model === null || model === undefined ? t("scope.words.project_all_models", { project }) : label(project, model);
}

/**
 * What the Project and Model did to an answer (ADR-0073 decision 2), said next to the answer, from the answer's own
 * `scope` (what the backend actually applied), never from what was asked, and compared with what WAS asked (`sent`:
 * the selection the read was sent with, recorded by the query; the address when it is not given):
 *  - an answer whose `project` or `model` is not what was sent is a strong warning and makes NO claim of filtering;
 *  - `filtered`: "Filtered to anomaly / iforest";
 *  - `partial`: the same, and the sections that could not be filtered, each with its chip;
 *  - `global`: when a Project is selected, a prominent "not filtered by Project": a global item never looks filtered;
 *  - `none`: nothing, unless a Project was sent, which means the selection did not reach the answer (a warning).
 */
export function ScopeNote({ scope, sent }: { scope: Scope; sent?: ScopeQuery | undefined }) {
  const t = useT();
  const selection = useSelection();
  const asked = sent ?? selection;
  const askedProject = asked.project ?? null;
  const askedModel = asked.model ?? null;
  const mismatch = (scope.project ?? null) !== askedProject || (scope.model ?? null) !== askedModel;
  if (scope.applied === "none") {
    if (askedProject !== null) {
      return (
        <p className="notice notice-warn scope-note" role="note" data-scope="none" data-project={askedProject}>
          {t("scope.note.none", { selected: label(askedProject, askedModel) })}
          <InfoChip term="concept.scope_unapplied" />
        </p>
      );
    }
    if (!mismatch) return null;
  }
  if (mismatch) {
    return (
      <p className="notice notice-error scope-note scope-mismatch" role="alert" data-scope="mismatch" data-applied={scope.applied}>
        <strong>
          {t("scope.note.mismatch", {
            asked: asWords(askedProject, askedModel, t),
            answered: asWords(scope.project, scope.model, t),
            applied: scope.applied,
          })}
        </strong>
        <InfoChip term="concept.scope_mismatch" />
      </p>
    );
  }
  if (scope.applied === "global") {
    if (selection.project === undefined && askedProject === null) return null;
    return (
      <p className="notice notice-info scope-note scope-global" role="note" data-scope="global" data-project={askedProject ?? selection.project ?? ""}>
        <strong>{t("scope.global")}</strong>
        <InfoChip term="concept.scope_global" />
      </p>
    );
  }
  const project = scope.project ?? "";
  const named = label(project, scope.model);
  if (scope.applied === "filtered") {
    return (
      <p className="scope-note scope-filtered" role="note" data-scope="filtered" data-project={project}>
        {t("scope.note.filtered", { named })}
        <InfoChip term="concept.scope_filtered" />
      </p>
    );
  }
  return (
    <p className="scope-note scope-partial" role="note" data-scope="partial" data-project={project}>
      {t("scope.note.partial", { named })}{" "}
      {scope.unfiltered_sections.map((section) => (
        <span key={section} className="scope-section" data-section={section}>
          {sectionWords(section)}
          <InfoChip term={SECTION_TERMS[section].term} />
        </span>
      ))}
      <InfoChip term="concept.scope_partial" />
    </p>
  );
}
