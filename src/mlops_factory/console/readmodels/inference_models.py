"""Response models of the Inference supplement (Y36, ADR-0077, design 17 section 8.6).

Aggregates only: a group of attempts, a group of jobs, the explanation state of a candidate. **No model has a
field for one request**: no prediction, request or job id, no idempotency key, no input or its digest, no
output, no time of an attempt. What names a thing here is a case, a candidate digest, a release id, a closed
word or a count (a test walks the published schemas for it).
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from ..schemas import ConsoleResponse
from .models import CaseName, Digest, Header, Measure, Paged, RowId

ReleaseName = Annotated[str, Field(pattern=r"^(?:rel-[0-9a-f]{64}|text-sha256:[0-9a-f]{16})$", max_length=80)]
GroupBy = Literal["candidate", "release", "backend"]
GroupProvenance = Literal["live", "simulated"]
# what the console can say of a candidate's document (`not_found`: no store holds it; every store was read)
CandidateDocument = Literal["verified", "digest_mismatch", "unreadable", "not_found"]
# whether a release record names the release (only then it has a detail screen)
ReleasePage = Literal["recorded", "not_recorded"]
# a store: read; not there (nothing was recorded); refused; unreadable; holding more than is aggregated
InferenceStore = Literal["present", "missing", "refused", "unreadable", "over_bound"]
InferenceProblem = Literal[
    "symlink_in_path",
    "not_a_directory",
    "not_a_file",
    "linked_file",
    "unreadable",
    "not_a_database",
    "missing_column",
    "missing_table",
    "locked",
    "needs_recovery",
    "changed_during_read",
    "replay_marker",
    "too_many_records",
    "too_many_keys",
    "too_large",
]
BatchStatus = Literal["running", "failed", "completed", "tolerance_exceeded", "cancelled"]
AsyncStatus = Literal["queued", "running", "succeeded", "failed", "cancelled", "expired", "deleted"]
JobKind = Literal["batch", "async"]
# how a group of jobs relates to a selected model: no model selected; the jobs name a candidate of the model;
# the jobs name no candidate yet, so they cannot be attributed to a model
JobAttribution = Literal["not_applied", "of_model", "no_candidate_yet"]


class InferenceGroupItem(ConsoleResponse):
    """The answered attempts of one group (of one case and one provenance): by candidate, by release or by the
    backend the candidate documents record. `complete` is false when a record that cannot be assigned or read
    may belong to the group: its counts are then lower bounds, and a count of 0, a rate and a latency are not
    shown as measured."""

    id: RowId
    case: CaseName
    provenance: GroupProvenance
    candidate: Digest | None  # the group's candidate (by candidate; by release when it serves exactly one)
    candidate_document: CandidateDocument | None
    release_id: ReleaseName | None  # the group's release (by release only)
    release_page: ReleasePage | None
    backend: Measure  # recorded by the candidate document, never by the record of an attempt
    served_candidates: Measure
    served_releases: Measure
    attempts: Measure
    ok_responses: Measure  # successful responses (status ok): what the latency is of
    inference_errors: Measure
    timeouts: Measure
    rejected: Measure
    error_rate: Measure  # (errors + timeouts) / attempts
    latency_p50: Measure
    latency_p95: Measure
    complete: bool


class InferenceGroupsResponse(Header, Paged):
    """A page of the groups of one breakdown. `items` is null when the records are not aggregated (`store`
    says why). `grouped_attempts` are the attempts of the selection that the groups hold,
    `unassigned_attempts` the ones that cannot be assigned and may belong to it. `recorded_attempts` is the
    number of attempts in the whole ledger, given only when it is more than is aggregated."""

    by: GroupBy
    store: InferenceStore
    problem: InferenceProblem | None
    attempt_bound: int
    recorded_attempts: Measure
    grouped_attempts: Measure
    unassigned_attempts: Measure
    complete: bool
    items: list[InferenceGroupItem] | None


class JobSummaryItem(ConsoleResponse):
    """The jobs of one store, case and state: counts only. `status` is null when the stored state cannot be
    read. `item_count` is the input rows of batch jobs, the input records of asynchronous ones."""

    id: RowId
    kind: JobKind
    case: CaseName
    status: BatchStatus | AsyncStatus | None
    attribution: JobAttribution
    jobs: Measure
    item_count: Measure
    failed_count: Measure  # failed rows of batch jobs; not applicable to asynchronous ones
    complete: bool


class JobSummaryResponse(Header, Paged):
    """A page of the job groups of both stores. A store that is not read gives no group and is said to be so
    (`batch_store`, `async_store`); `items` is null when neither is read."""

    job_bound: int
    batch_store: InferenceStore
    batch_problem: InferenceProblem | None
    batch_recorded: Measure  # given only when the store holds more jobs than are counted
    batch_unassigned: Measure
    async_store: InferenceStore
    async_problem: InferenceProblem | None
    async_recorded: Measure
    async_unassigned: Measure
    items: list[JobSummaryItem] | None


class ExplanationItem(ConsoleResponse):
    """The explanation state of one candidate: the state of the explanation reports attached to it (the worst
    one; a diagnostic) and how many explanation requests the online log holds for it."""

    id: RowId
    candidate: Digest
    case: CaseName | None
    candidate_document: CandidateDocument
    explanation: Measure  # faithful, inconclusive or unfaithful
    explanation_reports: Measure
    online_requests: Measure
    online_explanations: Measure
    online_truncated: Measure


class ExplanationStateResponse(Header, Paged):
    """A page of candidates with their explanation state. `candidate_store` says whether the candidate
    documents were all read, `online_store` the same of the online explanation log."""

    candidate_store: Literal["present", "missing", "unreadable"]
    online_store: Literal["present", "missing", "refused", "unreadable"]
    online_problem: InferenceProblem | None
    online_files: Measure  # files of the log that were read
    online_files_unread: Measure  # files of the log that were not read (refused, or beyond what is read)
    online_unreadable_lines: Measure
    items: list[ExplanationItem] | None


__all__ = [
    "AsyncStatus",
    "BatchStatus",
    "CandidateDocument",
    "ExplanationItem",
    "ExplanationStateResponse",
    "GroupBy",
    "InferenceGroupItem",
    "InferenceGroupsResponse",
    "InferenceProblem",
    "InferenceStore",
    "JobSummaryItem",
    "JobSummaryResponse",
]
