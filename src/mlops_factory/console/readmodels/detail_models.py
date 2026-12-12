"""Response models of the detail screens (Y18, ADR-0073 decision 7): one case, one release, one permit, one
pipeline workflow, one improvement request and one job, each addressed by its id.

A detail is built only from what the list screens already read: the ledger, the dashboard's rows, the route
documents, the job stores and the lineage store. It adds no raw data and no new kind of value: every list in
it is a list of the same typed rows and items the list screens return, and every id in it is a shaped
identifier (an anchored pattern, or a word of a closed vocabulary). None of these answers carries a `scope`:
they are addressed by id and are not filtered by the Project (the `by_id` class of `scope.ROUTE_CLASSES`).

A list that holds only part of what exists keeps the NEWEST entries, lists them newest first and says so
(`..._more`): the screen then points at the full list. A list (or a section) that could not be read is `null`:
nothing is known about it, which is not "none" (an empty list is a store that was read and names nothing).
"""

from __future__ import annotations

import datetime as dt
from typing import Annotated, Literal

from pydantic import Field, model_validator

from mlops_factory.caseids import ACTIVE_CASES as CASES

from ..schemas import ConsoleResponse
from . import vocab
from .models import BareHeader, CandidateItem, CaseItem, CaseName, Digest, Row
from .wf_models import (
    AsyncJobItem,
    BatchJobItem,
    LoopItem,
    Optimism,
    SearchItem,
    TemporalInfo,
    WorkflowItem,
)

_CASES = "|".join(CASES)

# -- the ids a detail is addressed by (the same shapes the console shows; the frontend checks the same ones)
ReleaseId = Annotated[str, Field(pattern=r"^rel-[0-9a-f]{64}$")]
PermitId = Annotated[str, Field(pattern=r"^permit-[0-9a-f]{16}$")]
AsyncJobId = Annotated[str, Field(pattern=r"^ij-[0-9]{10}-[0-9]{10}-[0-9]{9}$")]
BatchJobId = Annotated[str, Field(pattern=r"^bj-[0-9a-f]{16}$")]
LedgerJobId = Annotated[str, Field(pattern=r"^job-[0-9a-f]{16}$")]
WorkflowId = Annotated[str, Field(pattern=rf"^pipeline-(?:{_CASES})-[0-9]{{10}}-[0-9]{{10}}-[0-9]{{9}}$")]
# an experiment loop: `exploop-<request>-<generation>` (the prefix makes it a shaped id, never a free word)
LoopId = Annotated[str, Field(pattern=r"^exploop-[a-z0-9]+(?:-[a-z0-9]+){0,7}-[0-9]{1,4}$", max_length=96)]
# an improvement request is addressed by its name (the path of its screen): a strict name, checked at the
# route. It is not a field of any answer (a bare name is a free word to the response guard); a loop id has it.
RequestId = Annotated[str, Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+){0,7}$", max_length=64)]

RequestState = Literal[vocab.REQUEST_STATES]  # type: ignore[valid-type]  # ty: ignore[invalid-type-form]
Slot = Literal["current", "retained", "not_routed", "unknown"]
PermitRead = Literal["found", "not_named", "absent", "unreadable"]
JobKind = Literal["ledger", "async", "batch"]


class CaseDetailResponse(BareHeader):
    """One case: its contracts, baseline and comparison models, the current candidate and route generation
    (the case item of the Cases screen), the route of the case, and the NEWEST release records, candidates,
    pipeline workflows and experiment loops of the case, each newest first and at most `DETAIL_CAP` (the
    newest release record is the current one, so it is always listed first; `..._more` says older ones were
    left out). `candidates`, `workflows` and `loops` are null when their store could not be read."""

    item: CaseItem
    routes: list[Row]
    releases: list[Row]
    releases_more: bool
    candidates: list[CandidateItem] | None
    candidates_more: bool
    workflows: list[WorkflowItem] | None
    workflows_more: bool
    loops: list[LoopItem] | None
    loops_more: bool


class ReleaseDetailResponse(BareHeader):
    """One release id: its release record (when one was written: an operation can name a release that was
    never recorded), the case, the candidate and the permit it names, whether the route serves it now
    (`current`), keeps it for the unfinished keys (`retained`) or does not route it, the deploy and
    rollback operations that name it (the NEWEST 50, newest first: a rollback is the newest), the
    route of the case, and the inference jobs that ran on it (an id the job stores name is a release
    the console can show, recorded or not). `slot` is `unknown` when the route document could not be
    read or the case names none: that is not "the route does not name this release". `operations` and
    the job lists are null when their store could not be read; `permit_read` says what became of the
    permit lookup."""

    release: ReleaseId
    entry: Row | None
    case: CaseName | None
    candidate: Digest | None
    permit: PermitId | None
    slot: Slot
    operations: list[Row] | None
    operations_more: bool
    routes: list[Row]
    permit_entry: Row | None
    permit_read: PermitRead
    async_jobs: list[AsyncJobId] | None
    batch_jobs: list[BatchJobId] | None
    jobs_more: bool


class PermitDetailResponse(BareHeader):
    """One release permit: its row (status by the approval store's rules, `unknown` when it cannot be told),
    the release operations that used it and the release records that name it (newest first, capped; null when
    they could not be read). Read-only: a permit is issued
    and revoked with the CLI or on the review screen, never here."""

    permit: PermitId
    entry: Row
    operations: list[Row] | None
    operations_more: bool
    releases: list[Row] | None
    releases_more: bool
    candidate: Digest | None
    case: CaseName | None


class WorkflowDetailResponse(BareHeader):
    """One pipeline workflow (its latest run) with the Temporal server's state, the ledger jobs its stages ran
    (only those that exist in the ledger) and the experiment loops whose search trials ran in it (the loop id
    names its improvement request)."""

    item: WorkflowItem
    temporal: TemporalInfo
    stage_jobs: list[LedgerJobId] | None
    experiment_loops: list[LoopId] | None


class ExperimentDetailResponse(BareHeader):
    """One improvement request (addressed by its name): its state, its experiment loops (generations), the
    parameter searches among them with their trials (dev values are optimistic), the budget of the request
    scope, and the pipeline workflows its trials ran in (only those that exist in the ledger)."""

    case: CaseName | None
    request_state: RequestState | None
    created_at: dt.datetime | None
    updated_at: dt.datetime | None
    loops: list[LoopItem]
    searches: list[SearchItem]
    budget: list[Row] | None
    workflows: list[WorkflowId] | None
    optimism_notice: Optimism


class JobDetailResponse(BareHeader):
    """One job by its id: a ledger job (`job-...`: a stage, a training, a cancel), an asynchronous inference
    job (`ij-...`) or a batch job (`bj-...`). Exactly one of the three items is set, the one `kind` names."""

    kind: JobKind
    ledger_job: Row | None
    async_job: AsyncJobItem | None
    batch_job: BatchJobItem | None
    workflows: list[WorkflowId] | None

    @model_validator(mode="after")
    def _one_item(self) -> JobDetailResponse:
        held = {"ledger": self.ledger_job, "async": self.async_job, "batch": self.batch_job}
        if [k for k, v in held.items() if v is not None] != [self.kind]:
            raise ValueError("exactly the item of `kind` is set")
        return self


__all__ = [
    "AsyncJobId",
    "BatchJobId",
    "CaseDetailResponse",
    "ConsoleResponse",
    "ExperimentDetailResponse",
    "JobDetailResponse",
    "LedgerJobId",
    "LoopId",
    "PermitDetailResponse",
    "PermitId",
    "PermitRead",
    "ReleaseDetailResponse",
    "ReleaseId",
    "RequestId",
    "WorkflowDetailResponse",
    "WorkflowId",
]
