import { useId } from "react";
import { matchPath, useLocation } from "react-router";
import { CASE_NAMES } from "../components/CaseList";
import { InfoChip } from "../components/InfoChip";
import { DETAIL_PATTERNS } from "../links/resources";
import { isModelOf, isProject, modelsOf } from "./scope";
import { useSelection, useSetSelection } from "./useScope";

/**
 * The Project and Model of the console, at the top of every page (ADR-0073 decision 2). A Project is a case; a Model
 * is one of that case's models (shown after a Project is chosen). The choice is written to the address (so it
 * survives a reload, a back step and a shared link) and read from it: this component keeps no state of its own.
 * What the address asked for that cannot be used is said here, in words, in a status region (so it is announced) and
 * for as long as the address holds it; the selection then falls back to All projects / All models, and the unusable
 * value is never sent to the backend.
 */
export function ScopeBar() {
  const selection = useSelection();
  const set = useSetSelection();
  const location = useLocation();
  const projectId = useId();
  const modelId = useId();
  const detail = DETAIL_PATTERNS.some((pattern) => matchPath(pattern, location.pathname) !== null);
  const { project, model, problems } = selection;
  return (
    <section className="scope-bar" aria-label="Project and model" data-testid="scope-bar">
      <div className="scope-controls">
        <label htmlFor={projectId}>Project</label>
        <InfoChip term="control.project" />
        <select
          id={projectId}
          value={project ?? ""}
          onChange={(event) => {
            const picked = event.target.value;
            if (!isProject(picked)) set({});
            else set({ project: picked, model: model !== undefined && isModelOf(picked, model) ? model : undefined });
          }}
        >
          <option value="">All projects</option>
          {CASE_NAMES.map((name) => (
            <option key={name} value={name}>
              {name}
            </option>
          ))}
        </select>
        {project === undefined ? null : (
          <>
            <label htmlFor={modelId}>Model</label>
            <InfoChip term="control.model" />
            <select
              id={modelId}
              value={model ?? ""}
              onChange={(event) => {
                const picked = event.target.value;
                set({ project, model: isModelOf(project, picked) ? picked : undefined });
              }}
            >
              <option value="">All models of {project}</option>
              {modelsOf(project).map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </>
        )}
      </div>
      {/* a status region that is always there: what appears in it is announced, and it stays until the address is corrected */}
      <div role="status" className="scope-announce" data-testid="scope-announce">
        {problems.length === 0 ? null : (
          <div className="notice notice-warn scope-ignored" data-scope-ignored="true">
            <p>
              Part of the address was ignored; {project === undefined ? "All projects" : `${project}, ${model === undefined ? `All models of ${project}` : model}`} is
              shown instead.
              <InfoChip term="concept.scope_ignored" />
            </p>
            <ul>
              {problems.map((problem) => (
                <li key={`${problem.param}-${problem.code}`} data-problem={problem.code}>
                  {problem.message}
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
      {detail && project !== undefined ? (
        <p className="scope-detail" role="note" data-scope-detail="true">
          This detail is addressed by its id and is not filtered by Project.
          <InfoChip term="concept.scope_detail" />
        </p>
      ) : null}
    </section>
  );
}
