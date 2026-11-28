/** The `JobDetail` view's messages (keys `views.job_detail.<name>`). English is the type of record. */
export const jobDetail = {
  "views.job_detail.title": "Job",
  "views.job_detail.trail_ledger": "Ledger",
  "views.job_detail.trail_async_jobs": "Inference jobs",
  "views.job_detail.not_a_job": "(not a job id)",
  "views.job_detail.kind_ledger": "a ledger job (a stage, a training, a cancel: the ledger's own record of work)",
  "views.job_detail.kind_async": "an asynchronous inference job (the job API's record: state and counts only)",
  "views.job_detail.kind_batch": "a batch inference job (state and counts of rows and chunks only)",
  "views.job_detail.job_id": "Job id",
  "views.job_detail.kind_of_job": "Kind of job",
  "views.job_detail.ledger_title": "Ledger job",
  "views.job_detail.ledger_hint": "Id, operation and state only: a job's input and result are never shown.",
  "views.job_detail.ledger_caption": "Ledger job",
  "views.job_detail.async_title": "Asynchronous inference job",
  "views.job_detail.batch_title": "Batch job",
  "views.job_detail.case": "Case",
  "views.job_detail.not_recorded": "not recorded",
  "views.job_detail.workflows_label": "Pipeline workflows whose stage ran this job",
  "views.job_detail.workflows_unreadable":
    'Unreadable: the workflow events could not be read, so nothing is said about them (this is not "none").',
  "views.job_detail.workflows_none": "none: no workflow stage names this job",
} as const;
