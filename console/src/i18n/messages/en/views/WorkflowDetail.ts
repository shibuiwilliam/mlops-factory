/** The `WorkflowDetail` view's messages (keys `views.workflowDetail.<name>`). English is the type of record. */
export const workflowDetail = {
  "views.workflowDetail.title": "Pipeline workflow",
  "views.workflowDetail.not_a_workflow_id": "(not a workflow id)",
  "views.workflowDetail.temporal_server": "Temporal server:",
  "views.workflowDetail.related.case": "Case",
  "views.workflowDetail.related.not_recorded": "not recorded",
  "views.workflowDetail.related.requests": "Improvement requests whose trials ran here",
  "views.workflowDetail.related.requests_unreadable":
    'Unreadable: the search trials could not be read, so nothing is said about them (this is not "none").',
  "views.workflowDetail.related.requests_none": "none: no search trial of an improvement request names this workflow",
  "views.workflowDetail.related.jobs": "Ledger jobs of its stages",
  "views.workflowDetail.related.jobs_unreadable":
    'Unreadable: the ledger\'s jobs could not be read, so no job of its stages is linked (this is not "none").',
  "views.workflowDetail.related.jobs_none": "none that exist in the ledger",
} as const;
