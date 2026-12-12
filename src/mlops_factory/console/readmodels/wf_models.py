"""Response models of the workflow views (Y05, ADR-0071): pipeline runs, the parameter search, the
development loops, the asynchronous inference jobs and the batch jobs. All of them are read-only.

What a string in these responses can be: a word of a closed vocabulary (a `Literal`), a shaped
identifier (a workflow id, a job id, a loop id, a digest: an anchored pattern that no free text matches)
or the marker `text-sha256:<16 hex>` of what could not be shown. A value that could carry a message, a
payload, an input record, a label or a prediction has no field at all, so none can be returned:

* a workflow's input and output payloads, an activity's exception message, a stage's log tail, a job's
  records and results are not fields of any model here;
* the dev value of a search trial is a `Measure` named `dev_objective_value`; no acceptance (holdout)
  value, and nothing that could hold one, is a field;
* an idempotency key is never shown, nor anything derived from it: only whether the client chose one.

Names follow `schemas.forbidden_field_reason` (an aggregate-qualified name such as `record_count` or
`cache_key_digest` is allowed with a type that cannot hold text).
"""

from __future__ import annotations

import datetime as dt
from typing import Annotated, Literal

from pydantic import Field

from mlops_factory.caseids import ACTIVE_CASES as CASES

from ..schemas import ConsoleResponse, RequestModel
from .models import (
    MAX_PAGE_SIZE,
    CaseName,
    Digest,
    Header,
    Measure,
    Note,
    Paged,
    PageQuery,
    Refusals,
    SourceId,
)

_CASES = "|".join(CASES)
_MARK = r"text-sha256:[0-9a-f]{16}"


def _either(*alternatives: str) -> str:
    return "^(?:" + "|".join(alternatives) + ")$"


# -- shaped identifiers (a marker stands for an identifier that has the wrong shape)
WorkflowRef = Annotated[
    str,
    Field(pattern=_either(rf"pipeline-(?:{_CASES})-[0-9]{{10}}-[0-9]{{10}}-[0-9]{{9}}", _MARK)),
]
StageJobRef = Annotated[str, Field(pattern=_either(r"job-[0-9a-f]{16}", _MARK))]
AsyncJobRef = Annotated[str, Field(pattern=_either(r"ij-[0-9]{10}-[0-9]{10}-[0-9]{9}", _MARK))]
BatchJobRef = Annotated[str, Field(pattern=_either(r"bj-[0-9a-f]{16}", _MARK))]
ReleaseRef = Annotated[str, Field(pattern=_either(r"rel-[0-9a-f]{64}", _MARK))]
MarkerRef = Annotated[str, Field(pattern=r"^text-sha256:[0-9a-f]{16}$")]
ExperimentLoopRef = Annotated[
    str, Field(pattern=_either(r"exploop-[a-z0-9]+(?:-[a-z0-9]+){0,7}-[0-9]{1,4}", _MARK))
]
DevLoopRef = Annotated[str, Field(pattern=_either(r"devloop-[A-Z][0-9]{2}-[0-9]{1,4}", _MARK))]
LoopRef = Annotated[
    str,
    Field(
        pattern=_either(
            r"exploop-[a-z0-9]+(?:-[a-z0-9]+){0,7}-[0-9]{1,4}", r"devloop-[A-Z][0-9]{2}-[0-9]{1,4}", _MARK
        )
    ),
]
# the Temporal UI of this machine only (loopback; the console never embeds it and shows no other address)
UiBase = Annotated[str, Field(pattern=r"^http://127\.0\.0\.1:[0-9]{2,5}$")]
UiLink = Annotated[
    str,
    Field(
        pattern=rf"^http://127\.0\.0\.1:[0-9]{{2,5}}/namespaces/default/workflows/pipeline-(?:{_CASES})-[0-9]{{10}}-[0-9]{{10}}-[0-9]{{9}}$"
    ),
]
# a Temporal run id (a UUID) as the ledger's workflow events and the experiment loop's trial links record it
# (Y42)
_UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
TemporalRunRef = Annotated[str, Field(pattern=f"^{_UUID}$")]
# the workflow of an asynchronous inference job: `inference-` and the job id
# (`orchestration.inference.workflow_id_for`)
InferenceWorkflowRef = Annotated[str, Field(pattern=r"^inference-ij-[0-9]{10}-[0-9]{10}-[0-9]{9}$")]
# a tunable parameter's dotted path (`train.hgb.max_iter`) or a marker
ParamPath = Annotated[str, Field(pattern=_either(r"train(?:\.[A-Za-z0-9_]{1,32}){1,3}", _MARK))]
# the choices a tunable parameter may take (TUNABLES' `choices`; a test lists them from the source)
PARAM_CHOICES: tuple[str, ...] = (
    "balanced",
    "squared_error",
    "absolute_error",
    "poisson",
    "log1p_invoices",
)
ParamChoice = Annotated[str, Field(pattern=_either("|".join(PARAM_CHOICES), _MARK))]
ParamValue = int | float | bool | ParamChoice

# -- closed vocabularies (copied from their owners; a test checks that nothing the owners can write is lost)
StageName = Literal["validate", "split", "features", "train", "predict_dev"]
StageStatus = Literal["pending", "running", "ran", "hit", "failed", "cancelled", "unknown"]
StageReason = Literal[
    "executed",
    "cache_hit",
    "unknown_stage",
    "spec_invalid",
    "params_missing",
    "input_missing",
    "pipeline_busy",
    "previous_attempt_unresolved",
    "already_attempted",
    "budget_denied",
    "kill_switch",
    "start_failed",
    "cancelled",
    "cancelled_before_start",
    "timeout",
    "resource_limit",
    "device_error",
    "not_implemented",
    "stage_failed",
    "output_missing",
    "owner_dead",
    "failed_unrecorded",
    "cache_record_failed",
    "inputs_changed",
    "internal_error",
    "payload_refused",
    "other",
]
CacheStateName = Literal["hit", "recorded", "inputs_changed_during_run", "not_recorded"]
StageBudget = Literal["none", "settled", "released", "denied"]
WorkflowStatus = Literal["running", "unfinished", "succeeded", "failed", "stopped", "cancelled", "unreadable"]
WorkflowReason = Literal[
    "completed",
    "kill_switch",
    "cancelled",
    "stage_failed",
    "stage_cancelled",
    "plan_failed",
    "request_stale",
    "activity_failed",
    "inputs_changed",
    "worker_lost",
    "kill_switch_unreadable",
    "other",
]
TemporalServerState = Literal["running", "stale", "stopped", "unknown", "unreadable"]

LoopStatus = Literal[
    "observing",
    "proposing",
    "checking",
    "running",
    "comparing",
    "stopped",
    "frozen",
    "kept",
    "halted",
    "selected",
    "implementing",
    "fast_checks",
    "scenarios",
    "diff_checks",
    "fixing",
    "waiting_human",
    "done",
    "abandoned",
    "unreadable",
]
LoopReason = Literal[
    # experiment loop (controller `_finish`/`_halt`/`_pause`)
    "acceptance_access",
    "acceptance_cap",
    "budget",
    "checkpoint_tampered",
    "claude_unavailable",
    "code_isolation_failed",
    "kill_switch",
    "proposals_refused",
    "proposer_done",
    "protected_changed",
    "spec_unclear",
    "stagnation",
    "step_error",
    "storage_cap",
    "study_cap",
    "study_refused",
    "training_failed",
    "trial_cap",
    # development loop (`loops.dev`)
    "completion_refused",
    "cost_budget",
    "cost_unknown",
    "evidence_tampered",
    "harness_error",
    "max_fixes",
    "new_acceptance_tests",
    "same_failure_twice",
    "step_cap",
    "stray_processes",
    "time_budget",
    "isolation_refused",  # G10: the isolated tree's changes were refused; nothing imported
    "agent_unguarded",  # G14: another agent's call ran without its guard; nothing imported
    "other",
]
TrialStatus = Literal["complete", "failed", "cancelled", "pruned", "running", "not_recorded"]
TrialReason = Literal[
    # the study's refusals and the controller's outcomes (`tuning.objective`, `loops.experiment.controller`)
    "acceptance_access",
    "tell_refused",
    "bad_ref",
    "evidence_insufficient",
    "objective_mismatch",
    "tuning_contract",
    "contract_changed",
    "proposal_refused",  # `refused_<scope code>`: the proposal was refused before it ran
    # failure classes of a stage job
    "not_run",
    "abandoned",
    "cancelled",
    "timeout",
    "policy_denied",
    "implementation_bug",
    "lost",
    "infrastructure_transient",
    "compute_resource",
    "interrupted",
    "runner_error",
    "waiting_human",
    "nonzero_exit",
    "data_error",
    "device_error",
    "unknown",
    "other",
]
TrialDecision = Literal["adopted", "kept"]
Direction = Literal["maximize", "minimize"]
Optimism = Literal[
    "The dev value of a trial a search selected from is optimistic: it is a search result, "
    "never an acceptance result."
]
StudyDb = Literal["present", "missing", "refused", "too_large", "unreadable"]
StudyRefusal = Literal["corrupt_db", "not_a_study_db", "pickle_in_db", "binary_in_db", "symlink_in_path"]
DimensionKind = Literal["int", "float", "choice"]
LoopKind = Literal["experiment", "development"]
# whether a loop stopped and why: `not_recorded` (it stopped and records no reason) and `unreadable` are apart
LoopStopState = Literal["not_stopped", "recorded", "not_recorded", "unreadable"]
# why a stored value of a hypothesis or a search is not shown (`too_long`: a list longer than what is listed)
SearchWithheld = Literal[
    "not_tunable",
    "outside_range",
    "wrong_type",
    "seed_not_admitted",
    "unreadable",
    "case_unknown",
    "too_long",
]
SearchUnreadableField = Literal["case", "sampler", "seed", "trials_per_range", "direction"]
ParamsState = Literal["read", "not_recorded", "unreadable"]  # the parameters of a trial as a whole
AsyncJobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled", "expired", "deleted"]
AsyncJobReason = Literal[
    "completed",
    "cancelled_by_owner",
    "deleted_by_owner",
    "record_missing",
    "workflow_cancelled",
    "deadline",
    "retention",
    "record_unavailable",
    "invalid_input",
    "too_large",
    "release_mismatch",
    "upstream_refused",
    "upstream_unavailable",
    "predict_failed",
    "bad_answer",
    "candidate_unverified",
    "kill_switch",
    "training_active",
    "input_lost",
    "result_lost",
    "worker_lost",
    "workflow_lost",
    "workflow_ended",
    "workflow_unavailable",
    "activity_failed",
    "timeout",
    "already_final",
    "other",
]
BatchJobStatus = Literal["running", "failed", "completed", "tolerance_exceeded", "cancelled"]
StoreState = Literal["present", "absent", "unreadable"]

SourceIds = Annotated[list[SourceId], Field(min_length=1, max_length=16)]
Integrity = Literal["ok", "unreadable"]


# ----------------------------------------------------------------------------- pipelines


class StageItem(ConsoleResponse):
    """One stage of a run. A `hit` was reused from the stage cache: nothing ran, `trained` is false and no
    time or memory was spent (`wall_seconds` and `peak_rss_mib` are `not_applicable`, not 0)."""

    stage: StageName
    status: StageStatus
    reason: StageReason | None = None
    cache: CacheStateName | None = None
    cache_key_digest: Digest | None = None
    trained: bool
    budget: StageBudget | None = None
    quarantined: bool = False
    job_id: StageJobRef | None = None
    wall_seconds: Measure
    peak_rss_mib: Measure


class WorkflowItem(ConsoleResponse):
    """A pipeline workflow (its latest run), from the ledger's mirror of its facts. `running` means the ledger
    records a stage job of its case as active: liveness is not checked (no heartbeat threshold is read), so a
    worker that died leaves it `running` until the job is settled. Execution history
    (Temporal's own events, payloads and errors) is never read: `temporal_ui` is a loopback link to it."""

    workflow_id: WorkflowRef
    integrity: Integrity = "ok"
    case: CaseName | None = None
    status: WorkflowStatus
    reason: WorkflowReason | None = None
    attempt: int | None = None
    started_at: dt.datetime | None = None
    ended_at: dt.datetime | None = None
    request_digest: Digest | None = None
    training_runs: Measure
    cache_hits: Measure
    stages: list[StageItem]
    # a text of the owner's weaker reading (see `TemporalInfo`); no link is made from it
    temporal_ui: UiLink | None = None
    # the Temporal run the ledger's events of this (latest) run name; null when none is recorded (Y42)
    run_id: TemporalRunRef | None = None
    source_ids: SourceIds


class RunnerRecordItem(ConsoleResponse):
    """The latest `factory pipeline run` record of a case (`.factory/work/<case>/pipeline-run.json`): the
    stages that ran and the cache hits, as the runner reported them. Its log tail is never read."""

    case: CaseName
    integrity: Integrity = "ok"
    workflow_id: WorkflowRef | None = None
    status: Literal["succeeded", "failed", "stopped", "cancelled"] | None = None
    started_at: dt.datetime | None = None
    exit_code: Measure
    training_runs: Measure
    wall_seconds: Measure
    ran_stages: list[StageName]
    cache_hit_stages: list[StageName]
    source_ids: SourceIds


class TemporalInfo(ConsoleResponse):
    """The supervised Temporal dev server as its record and process say (no network call is made).
    `ui_url` is the loopback UI of that record, judged by the owner's own ownership check only (pid, start
    time, marker, HOME): a text, not a proof that the UI is served. The console's links and the address it
    shows come from `GET /api/temporal/server` (Y42), which also checks the command line and the listening
    socket."""

    server: TemporalServerState
    ui_url: UiBase | None = None
    note: Note | None = None


TemporalLinkState = Literal["running", "stale", "stopped", "unreadable", "unverified"]


class TemporalServerResponse(Header):
    """Where the factory's Temporal UI is, for the links to a workflow's own page (Y42, ADR-0085 decision 5).
    `base_url` is the loopback UI address of the server's record and is set only when the recorded process is
    shown to be this project's Temporal dev server; otherwise it is null and `server` and `note` say why. The
    server is never called and the record's ownership marker is never read into an answer."""

    server: TemporalLinkState
    base_url: UiBase | None = None
    note: Note


class PipelineQuery(PageQuery):
    case: CaseName | None = None
    workflow: (
        Annotated[
            str,
            Field(pattern=rf"^pipeline-(?:{_CASES})-[0-9]{{10}}-[0-9]{{10}}-[0-9]{{9}}$", max_length=80),
        ]
        | None
    ) = None


class PipelinesResponse(Header, Paged, Refusals):
    """Pipeline workflows (newest first). `items` is null when the ledger cannot be read."""

    temporal: TemporalInfo
    items: list[WorkflowItem] | None
    last_runs: list[RunnerRecordItem]


# ----------------------------------------------------------------------------- the parameter search


class DimensionItem(ConsoleResponse):
    """One searched parameter and the range the search was admitted to draw from. When `withheld` is set,
    nothing of its range is shown (`kind` is null when the record of it cannot be read)."""

    path: ParamPath
    kind: DimensionKind | None = None
    low: int | float | None = None
    high: int | float | None = None
    choices: list[ParamValue] = []
    log: bool = False
    withheld: SearchWithheld | None = None
    choices_not_listed: int = 0


class RangeItem(ConsoleResponse):
    proposal: int
    space_digest: Digest | None = None
    dimensions: list[DimensionItem]
    dimensions_not_listed: int = 0
    points: int
    closed: bool
    trials_per_range: int | None = None
    limit_unreadable: bool = False  # the stored points per range cannot be read


class ParamItem(ConsoleResponse):
    """A parameter of a trial. `setting` is null exactly when it is `withheld`."""

    path: ParamPath
    setting: ParamValue | None = None
    withheld: SearchWithheld | None = None


class TrialItem(ConsoleResponse):
    """One study trial. `dev_value` is the dev primary metric the evaluator recomputed from stored
    predictions: optimistic once a best trial is picked, never an acceptance result. A trial whose record
    cannot be read (`integrity`) shows no value of it, and the search then names no best trial."""

    study_trial: int | None = None
    loop_trial: int | None = None
    proposal: int
    integrity: Integrity = "ok"
    status: TrialStatus
    reason: TrialReason | None = None
    params: list[ParamItem]
    params_state: ParamsState = "read"
    params_not_listed: int = 0
    decision_unreadable: bool = False  # a decision is recorded for the trial and cannot be read
    dev_value: Measure
    decision: TrialDecision | None = None
    workflow_id: WorkflowRef | None = None


class StudyInfo(ConsoleResponse):
    """The study database (`.factory/tuning/<case>.db`), opened read-only after the same checks the
    search itself makes (an SQLite file, intact, an Optuna study, no binary value, no pickle header)."""

    db: StudyDb
    refusal: StudyRefusal | None = None
    studies: Measure
    db_trials: Measure


class SearchItem(ConsoleResponse):
    """A search loop. `status` is the last state the ledger recorded, not a check that it is still alive."""

    loop_id: ExperimentLoopRef
    integrity: Integrity = "ok"
    case: CaseName | None = None
    status: LoopStatus
    stop_reason: LoopReason | None = None
    stop_state: LoopStopState | None = None
    searched: bool | None = True  # null: whether this loop searches parameters cannot be read
    # a recorded decision cannot be read: the adopted trials and the incumbent are not known
    decisions_unreadable: bool = False
    sampler: Literal["tpe"] | None = None
    seed: int | None = None
    seed_withheld: bool = False
    unreadable_fields: list[SearchUnreadableField] = []
    direction: Direction | None = None
    trials_per_range: int | None = None
    trial_count: Measure
    trials_truncated: bool = False
    dev_values_optimistic: Literal[True] = True
    study: StudyInfo
    ranges: list[RangeItem]
    ranges_not_listed: int = 0
    trials: list[TrialItem]
    best_trial: int | None = None
    best_dev_value: Measure
    incumbent_trial: int | None = None
    adopted_chain: list[int]
    source_ids: SourceIds


class SearchQuery(PageQuery):
    case: CaseName | None = None
    loop: (
        Annotated[str, Field(pattern=r"^exploop-[a-z0-9]+(?:-[a-z0-9]+){0,7}-[0-9]{1,4}$", max_length=96)]
        | None
    ) = None


class SearchesResponse(Header, Paged, Refusals):
    """Parameter searches (experiment loops with a search), newest first. `search_count` is how many
    there are; `optimism_notice` says what every dev value in the answer is."""

    optimism_notice: Optimism
    search_count: Measure
    items: list[SearchItem] | None


# ----------------------------------------------------------------------------- loops


class LoopItem(ConsoleResponse):
    """A loop. `status` is the last state the ledger recorded for it, not a check that it is still alive."""

    loop_id: LoopRef
    kind: LoopKind
    integrity: Integrity = "ok"
    case: CaseName | None = None
    status: LoopStatus
    stop_reason: LoopReason | None = None
    # of an experiment loop: whether the missing reason means "not stopped", "not recorded" or "unreadable"
    stop_state: LoopStopState | None = None
    created_at: dt.datetime | None = None
    updated_at: dt.datetime | None = None
    trials: Measure
    hypotheses: Measure
    attempts: Measure
    fixes: Measure
    stagnation: Measure
    resumes: Measure
    incumbent_trial: int | None = None
    incumbent_unreadable: bool = (
        False  # the incumbent cannot be told: an event that decides it cannot be read
    )
    searched: bool | None = False  # null: whether the loop searches parameters cannot be read
    source_ids: SourceIds


class LoopQuery(PageQuery):
    kind: LoopKind | None = None
    case: CaseName | None = None


class LoopsResponse(Header, Paged, Refusals):
    """Experiment loops and development loops (newest first): state, counts and the stop reason."""

    items: list[LoopItem] | None


# ----------------------------------------------------------------------------- inference jobs


class AsyncJobItem(ConsoleResponse):
    """An asynchronous inference job (`/v1/jobs`): its state and counts. The owner, the records, the result
    and the idempotency key are not shown, nor anything derived from the key; `deduplicated_by_client` says
    only whether the client supplied a key."""

    job_id: AsyncJobRef
    integrity: Integrity = "ok"
    case: CaseName | None = None
    # the id of the job's Temporal workflow as the job store recorded it when the workflow was started; null
    # when none is recorded or it is not `inference-` and this job's id (Y42)
    workflow_id: InferenceWorkflowRef | None = None
    status: AsyncJobStatus | None = None
    reason: AsyncJobReason | None = None
    record_count: Measure
    attempt: int | None = None
    deduplicated_by_client: bool = False
    release_id: ReleaseRef | None = None
    candidate: Digest | None = None
    model_version: int | None = None
    http_status: int | None = None
    result_available: bool = False
    result_bytes: Measure
    created_at: dt.datetime | None = None
    started_at: dt.datetime | None = None
    finished_at: dt.datetime | None = None
    deadline_at: dt.datetime | None = None
    expires_at: dt.datetime | None = None
    source_ids: SourceIds


class StatusCount(ConsoleResponse):
    status: AsyncJobStatus
    count: Measure


class AsyncJobQuery(PageQuery):
    status: AsyncJobStatus | None = None
    case: CaseName | None = None


class AsyncJobsResponse(Header, Paged, Refusals):
    """Asynchronous inference jobs, newest first. `store` says whether the job database exists: absent
    means the job API was never used here (not an empty list), unreadable means it could not be read.
    `status_counts` cover the jobs of the selected case in every status (a status filter leaves them)."""

    store: StoreState
    status_counts: list[StatusCount] | None
    items: list[AsyncJobItem] | None


class BatchJobItem(ConsoleResponse):
    job_id: BatchJobRef
    integrity: Integrity = "ok"
    case: CaseName | None = None
    status: BatchJobStatus | None = None
    candidate: Digest | None = None
    release_id: ReleaseRef | None = None
    attempt: int | None = None
    cancel_requested: bool = False
    row_count: Measure
    chunk_count: Measure
    committed_chunk_count: Measure
    failed_row_count: Measure
    created_at: dt.datetime | None = None
    updated_at: dt.datetime | None = None
    ended_at: dt.datetime | None = None
    source_ids: SourceIds


class BatchJobQuery(PageQuery):
    status: BatchJobStatus | None = None
    case: CaseName | None = None


class BatchJobsResponse(Header, Paged, Refusals):
    """Batch inference jobs of the ledger (newest first): state and counts, never a row or a score."""

    items: list[BatchJobItem] | None


__all__ = [
    "MAX_PAGE_SIZE",
    "AsyncJobItem",
    "AsyncJobQuery",
    "AsyncJobsResponse",
    "BatchJobItem",
    "BatchJobQuery",
    "BatchJobsResponse",
    "DimensionItem",
    "InferenceWorkflowRef",
    "LoopItem",
    "LoopQuery",
    "LoopsResponse",
    "ParamItem",
    "PipelineQuery",
    "PipelinesResponse",
    "RangeItem",
    "RequestModel",
    "RunnerRecordItem",
    "SearchItem",
    "SearchQuery",
    "SearchesResponse",
    "StageItem",
    "StatusCount",
    "StudyInfo",
    "TemporalInfo",
    "TemporalLinkState",
    "TemporalRunRef",
    "TemporalServerResponse",
    "TrialItem",
    "WorkflowItem",
]
