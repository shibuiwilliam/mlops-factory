/** The `links` area of the catalog (Y25): the words of resource links, breadcrumbs and detail screens. English is the type of record. Keys are `links.<name>`. */
export const links = {
  // what each kind of resource is called in a sentence (an experiment is addressed by its improvement request)
  "links.kind.case": "case",
  "links.kind.model": "model",
  "links.kind.candidate": "candidate",
  "links.kind.release": "release",
  "links.kind.workflow": "pipeline workflow",
  "links.kind.experiment": "request",
  "links.kind.permit": "permit",
  "links.kind.job": "job",
  "links.kind.quick": "quick modeling run",
  "links.kind.tracking_experiment": "MLflow experiment",
  "links.kind.tracking_run": "MLflow run",
  "links.kind.evaluation": "evaluation report",
  "links.kind.loop": "experiment loop",

  // why a value is not a link
  "links.why.no_id": "no {kind} id was recorded",
  "links.why.marker": "the console shows only a marker here: the value is not shaped like a {kind} id",
  "links.why.no_case": "no case names this model, so there is nothing to open",
  "links.why.not_of_case": "{id} is not a model of {case}",
  "links.why.not_shaped": "not shaped like a {kind} id, so there is nothing to open",
  "links.resource.plain": "(no detail screen opens: {reason})",
  "links.resource.open": "Open the {kind} {id}",

  // Breadcrumbs, DetailScreen
  "links.breadcrumb.aria": "Breadcrumb",
  "links.detail.not_found_title": "Not found",
  "links.detail.not_found_body":
    "The console has no {kind} with this id. It may never have existed, or the record it came from is gone. Nothing is shown in its place: use the path above to go back to the list.",
  "links.detail.loading": "Loading the {kind}…",
  "links.detail.invalid_id": "The identifier in the address is not the shape of a {kind} id, so nothing was requested.",

  // DetailParts
  "links.related.title": "Related resources",
  "links.part.unreadable": "Unreadable: {title} could not be read, so nothing is said about them (this is not \"none\").",
  "links.not_provided": "not provided",
  "links.not_stopped": "not stopped",
  "links.candidates.col_candidate": "Candidate",
  "links.candidates.col_model": "Model",
  "links.candidates.col_frozen_at": "Frozen at",
  "links.candidates.col_integrity": "Integrity",
  "links.workflows.col_workflow": "Workflow",
  "links.workflows.col_status": "Status",
  "links.workflows.col_trainings": "New trainings",
  "links.workflows.col_cache_hits": "Cache hits",
  "links.workflows.col_started": "Started",
  "links.loops.col_loop": "Loop",
  "links.loops.col_state": "Last recorded state",
  "links.loops.col_stopped": "Stopped because",
  "links.loops.col_trials": "Trials",
} as const;
