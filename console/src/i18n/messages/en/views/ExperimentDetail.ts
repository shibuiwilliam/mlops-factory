/** The `ExperimentDetail` view's messages (keys `views.experiment_detail.<name>`). English is the type of record. */
export const experimentDetail = {
  "views.experiment_detail.title": "Improvement request and its experiments",
  "views.experiment_detail.trail_development": "Development",
  "views.experiment_detail.not_a_request": "(not a request id)",
  "views.experiment_detail.request": "Improvement request",
  "views.experiment_detail.case": "Case",
  "views.experiment_detail.not_recorded": "not recorded",
  "views.experiment_detail.request_state": "Request state",
  "views.experiment_detail.created": "Created",
  "views.experiment_detail.updated": "Updated",
  "views.experiment_detail.loops_title": "Experiment loops of this request",
  "views.experiment_detail.loops_empty": "No experiment loop is on record for this request.",
  "views.experiment_detail.loops_caption": "Experiment loops of this request, oldest first",
  "views.experiment_detail.searches_title": "Parameter searches and their trials",
  "views.experiment_detail.searches_empty": "No loop of this request ran a parameter search.",
  "views.experiment_detail.budget_title": "Budget of this request",
  "views.experiment_detail.budget_empty": "The dashboard has no budget row for the scope of this request.",
  "views.experiment_detail.budget_caption": "Budget of this request",
  "views.experiment_detail.workflows_label": "Pipeline workflows its trials ran in",
  "views.experiment_detail.workflows_unreadable":
    'Unreadable: the ledger\'s workflow events could not be read, so no workflow is linked (this is not "none").',
  "views.experiment_detail.workflows_none": "none that exist in the ledger",
} as const;
