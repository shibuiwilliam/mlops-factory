/**
 * The `scope` area of the catalog (Y25): the Project and Model of the console (a Project is a case, ADR-0073 decision 2) and the notes
 * that say what they did to an answer. English is the type of record. Keys are `scope.<name>`.
 */
export const scope = {
  // ScopeBar
  "scope.bar.aria": "Project and model",
  "scope.bar.project": "Project",
  "scope.bar.model": "Model",
  "scope.bar.all_projects": "All projects",
  "scope.bar.all_models": "All models of {project}",
  "scope.bar.ignored": "Part of the address was ignored; {shown} is shown instead.",
  "scope.bar.detail": "This detail is addressed by its id and is not filtered by Project.",

  // the words of a selection, and what the Project did to an answer (ScopeNote)
  "scope.words.all_projects": "all projects",
  "scope.words.all_projects_model": "all projects / {model}",
  "scope.words.project_all_models": "{project} (all models)",
  "scope.note.none": "Not filtered: this answer says no Project was applied, although {selected} is selected.",
  "scope.note.mismatch": "The answer does not match your selection (asked: {asked}, answered: {answered} [{applied}]); do not trust it.",
  "scope.note.filtered": "Filtered to {named}",
  "scope.note.partial": "Filtered to {named}, except:",

  // what is not limited by the Project (ScopeNote, NotProjectScoped)
  "scope.global": "Global: not filtered by Project",
  "scope.global_period": "Global: not filtered by Project.",
  "scope.kill_switch": "Global: the kill switch is not filtered by Project ({project} is selected; it applies to every project).",

  // what the address asked for that could not be used (scope.ts)
  "scope.problem.more": "{head} and {count} more",
  "scope.problem.project_repeated": "project was given {count} times ({values}), so none of them was used.",
  "scope.problem.project_unknown": "project {value} is not one of {choices}, so it was ignored.",
  "scope.problem.model_repeated": "model was given {count} times ({values}), so none of them was used.",
  "scope.problem.model_needs_project": "model {value} needs a valid project, and none is selected, so it was ignored.",
  "scope.problem.model_not_of_project": "model {value} is not a model of {project} ({choices}), so it was ignored.",
  "scope.problem.case_ignored": "case {values} is ignored while the Project {project} is selected (the Case filter follows the Project).",
} as const;
