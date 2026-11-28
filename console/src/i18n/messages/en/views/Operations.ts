/** The `Operations` view's messages (keys `views.operations.<name>`). English is the type of record. */
export const operations = {
  "views.operations.title": "Operations",
  "views.operations.open": "Operations are open: anyone who can reach this port can run them.",
  "views.operations.not_available":
    "Operations are not available on this console: it has no operating actor, so every control is disabled.",
  "views.operations.each_one":
    "Each one shows what it will do, asks you to confirm, runs as the console's operating actor, is decided by " +
    "the operation policy and is written to the audit log. Contracts, evaluation criteria, approval policy and " +
    "budget caps cannot be changed here.",
  "views.operations.checking": "Checking who operations run as…",
  "views.operations.locked.read_failed": "Operations are disabled: who they would run as could not be read.",
  "views.operations.locked.pending": "Operations are disabled until the console says who they run as.",
  "views.operations.reason.label": "Reason",
  "views.operations.reason.hint": "One plain line (3 to 200 characters). It is written to the audit log.",
  "views.operations.reason.is": "Reason:",
  "views.operations.reason_code.problem": "a {action} takes one of: {allowed}",
  "views.operations.kill.heading": "Kill switch",
  "views.operations.kill.scope":
    "The kill switch is one flag for the whole factory, not limited to {project}: Stop and Resume apply to every project.",
  "views.operations.kill.set": "The kill switch is set.",
  "views.operations.kill.clear": "The kill switch is clear.",
  "views.operations.kill.unknown": "The kill switch state is unknown (it could not be read or is not measured).",
  "views.operations.resume.title": "Resume",
  "views.operations.resume.intro": "Clears the kill switch. Work that the stop cancelled is not restarted.",
  "views.operations.resume.scope":
    "Resume is factory-wide, not limited to {project}: new work is accepted again for every project.",
  "views.operations.resume.impact": "Clears the kill switch: new work is accepted again.",
  "views.operations.resume.action": "Resume",
  "views.operations.stop.title": "Stop",
  "views.operations.stop.intro": "Sets the kill switch and stops the active jobs. Resuming is a separate operation.",
  "views.operations.stop.scope":
    "Stop is factory-wide, not limited to {project}: the active jobs of every project are stopped and new work is refused for every project.",
  "views.operations.stop.impact":
    "Sets the kill switch now. Every active job is stopped (only processes the ledger proves to be ours; " +
    "anything else is marked lost and left running) and new work is refused until someone resumes.",
  "views.operations.stop.action": "Stop everything",
  "views.operations.cancel.heading": "Cancel",
  "views.operations.cancel.scope":
    "A job id or a workflow id names one job or workflow of any project; it is not limited to {project}.",
  "views.operations.cancel_job.title": "Cancel a job",
  "views.operations.cancel_job.intro":
    "Cancels one ledger job. A running job is stopped only when the ledger proves the process is ours.",
  "views.operations.cancel_job.id_label": "Job id",
  "views.operations.cancel_job.id_hint": "job- and 16 hex characters",
  "views.operations.cancel_job.scope": "This job is named by its id; it is not limited to {project}.",
  "views.operations.cancel_job.impact": "Cancels job {job}. A job that has already ended is left as it is.",
  "views.operations.cancel_job.action": "Cancel the job",
  "views.operations.cancel_workflow.title": "Cancel a workflow",
  "views.operations.cancel_workflow.intro":
    "Asks Temporal to cancel one pipeline workflow: its running stage gets SIGTERM, a grace period, then SIGKILL, and the outputs are quarantined.",
  "views.operations.cancel_workflow.id_label": "Workflow id",
  "views.operations.cancel_workflow.id_hint": "pipeline-<case>-<digits>",
  "views.operations.cancel_workflow.scope": "This workflow is named by its id; it is not limited to {project}.",
  "views.operations.cancel_workflow.impact":
    "Requests cancellation of workflow {workflow}. A workflow that is not running is left as it is.",
  "views.operations.cancel_workflow.action": "Cancel the workflow",
  "views.operations.permits.heading": "Release permits",
  "views.operations.permits.note":
    "Release permits are view-only here. A permit is issued and revoked with the CLI ({command}) or on the review screen (:8200), each with its own authentication; the console has no control for either.",
  "views.operations.permits.title": "Permits",
  "views.operations.permits.list_note": "Permit ids and their status are read from the same source as the Release view.",
  "views.operations.review.heading": "Review queue",
  "views.operations.review.scope": "An item id names one review item of any project; it is not limited to {project}.",
  "views.operations.review.title": "Hold or reject an item",
  "views.operations.review.intro":
    "Open the item on the review screen (:8200) first: the console shows no input and takes no label, so labelling, correcting and second reviews stay there. The review role is checked for the operating actor.",
  "views.operations.review.item_label": "Item id",
  "views.operations.review.item_hint": "ri- and 24 hex characters",
  "views.operations.review.revision_label": "Revision you saw",
  "views.operations.review.revision_hint": "the item's revision on the review screen (0 for a new item)",
  "views.operations.review.decision_label": "Decision",
  "views.operations.review.code_label": "Reason code",
  "views.operations.review.item_scope": "This item is named by its id; it is not limited to {project}.",
  "views.operations.review.impact":
    "Records the decision {action} for item {item} (revision {revision}) with the reason code {reason}.",
  "views.operations.review.hold_effect": "The item stays in the queue.",
  "views.operations.review.reject_effect": "The item leaves the labelling queue.",
  "views.operations.review.action": "Record the decision",
  "views.operations.review.bad_code": "the reason code is not one of the choices",
} as const;
