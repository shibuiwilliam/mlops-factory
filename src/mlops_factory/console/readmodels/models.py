"""Response models of the read API (Y02, ADR-0071).

Every value the console shows is a `Measure`: a metric with a state and the sources it came from.

| state | meaning |
|---|---|
| `measured` | computed from the named sources; `value` is set |
| `not_measured` | nothing to measure (yet); `reason` says why and `value` is null, never 0 or empty |
| `refused` | the console will not show it: its evidence does not verify (a stored document whose bytes do
  not match its digest) or cannot be read; `reason` says which |

The dashboard (O01) has seven states; its five reasons other than `measured` keep their names as the
`reason` of a `not_measured` value (`not_arrived`, `immature`, `insufficient`, `unknown`,
`unavailable`), so nothing of what the dashboard says is lost.

What a string in a response can be (`vocab`): a digest, a text-digest marker, a time, a structured id
(`job-<16 hex>`), or a word of a closed vocabulary. A note is one of a fixed registry of phrases; a
dimension name is a `Literal`; a dimension value is a vocabulary word or a shaped identifier; the
string value of a metric is a word of that metric's vocabulary, a digest, a time, or (for the metrics
that name a model) a strict name that is not secret-shaped. Anything else becomes the marker of its
bytes. The few open code names (metric, unit, table, error code, model name) are listed in
`schemas.REVIEWED_CODE_FIELDS`. No model has a field for a message, an input, a label value or a
secret, so none can be returned.

Lists: a list that cannot be read has `items` null and a `not_measured` total (never an empty list with
a total of 0); a stored row that cannot be read is listed as a refused row and counted in `refused`; a
list longer than what was read says so (`truncated`, with `scanned` and the true `total`).

Row ids: a row id is derived from the row's section, provenance and dimensions with the dashboard's
time-valued labels (the `labels` row's `watermark`) left out, so an id (and an ETag built from it) does
not change when the dashboard is rebuilt. (The dashboard's own `Row.id` embeds that time.)
"""

from __future__ import annotations

import datetime as dt
from typing import Annotated, Literal

from pydantic import Field, model_validator

from mlops_factory.caseids import ACTIVE_CASES as CASES

from ..schemas import ConsoleResponse, RequestModel
from . import vocab

SCHEMA_VERSION = "factory.console.read/v1"
MAX_PAGE_SIZE = 100
DEFAULT_PAGE_SIZE = 50
MAX_OFFSET = 1_000_000
RUNNING_LIST_CAP = 20  # the overview lists at most this many running processes

# -- scalar types (a string type has an anchored, bounded pattern that rejects free text)

Digest = Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]
DigestOrMarker = Annotated[str, Field(pattern=r"^(?:sha256:[0-9a-f]{64}|text-sha256:[0-9a-f]{16})$")]
# a closed vocabulary: shapes (digest, time, structured id), words of the project's enumerations
DimValue = Annotated[str, Field(pattern=vocab.vocabulary_pattern())]
# the string value of a metric: reviewed name (metric by metric rules in `build.value_text`)
ValueText = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:/\-]{0,79}$", max_length=80)]
MetricName = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,63}$", max_length=64)]
UnitName = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,63}$", max_length=64)]
TableName = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,63}$", max_length=64)]
ModelName = Annotated[str, Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+){0,7}$", max_length=64)]
SourceId = Annotated[str, Field(pattern=r"^src-[0-9a-f]{12}$")]
RowId = Annotated[str, Field(pattern=r"^row-[0-9a-f]{12}$")]
SchemaName = Annotated[str, Field(pattern=r"^factory\.[a-z0-9_.]{1,60}/v[0-9]{1,3}$")]
# a relative path below the project root: a closed set of directories, then a digest-named file, a
# contract or a Model Card (`vocab.path_pattern`); any other path is not shown
SourcePath = Annotated[str, Field(pattern=vocab.path_pattern())]
# a note is one of the fixed phrases of the registry (`vocab.NOTE_PHRASES`) or a text-digest marker
Note = Annotated[str, Field(pattern=vocab.note_pattern())]

CaseName = Literal[
    "anomaly_demo", "fraud_demo", "forecast_demo", "recommendation_demo", "vision_demo", "nlp_demo"
]
assert tuple(CaseName.__args__) == tuple(CASES), "CaseName must list the factory's cases"  # type: ignore[attr-defined]
DimName = Literal[vocab.DIM_NAMES]  # type: ignore[valid-type]  # ty: ignore[invalid-type-form]
ProblemCode = Literal[
    "ledger_missing",
    "ledger_too_large",
    "ledger_busy",
    "ledger_unreadable",
    "section_failed",
    "other",
]
ContractName = Literal[
    "autonomy", "business", "data", "deployment", "evaluation", "experiment", "experiment.v2", "other"
]
ProfileName = Literal["lite", "standard", "extended"]

MeasureState = Literal["measured", "not_measured", "refused"]
Reason = Literal[
    "not_measured",  # the source exists but holds nothing to measure yet
    "not_arrived",  # predictions exist, their labels have not arrived
    "immature",  # labels are not due yet
    "insufficient",  # due, but below the coverage policy
    "unknown",  # recorded as unknown
    "unavailable",  # the source is missing or unreadable
    "not_recorded",  # the record names none (e.g. no release recorded)
    "not_applicable",  # this kind of record has no such value
    "integrity_mismatch",  # refused: stored bytes do not match their digest
    "unreadable",  # refused: the document cannot be read or parsed
]
REFUSED_REASONS: frozenset[str] = frozenset({"integrity_mismatch", "unreadable"})
Section = Literal[
    "errors",
    "latency",
    "records",
    "releases",
    "labels",
    "quality",
    "drift",
    "experiments",
    "review",
    "operations",
    "queues",
    "budget",
    # rows the console reads itself (not from the dashboard)
    "requests",
    "processes",
    "jobs",
    "routes",
    "permits",
]
Family = Literal["operational", "release", "quality", "experiment", "human", "budget", "ledger"]
Provenance = Literal["live", "simulated", "mixed"]
SourceKindName = Literal["ledger_rows", "ledger_event", "ledger_table", "file", "document", "directory"]
LedgerProblem = Literal[
    "ledger_missing", "ledger_too_large", "ledger_busy", "ledger_unreadable", "section_failed", "other"
]
JobState = Literal["planned", "reserved", "running", "succeeded", "failed", "cancelled", "lost"]
BackendKind = Literal["legacy", "sklearn", "xgboost", "lightgbm", "onnxruntime", "torch", "numpy"]
ExplanationStatus = Literal["faithful", "inconclusive", "unfaithful"]

# -- the project filter (Y14, ADR-0073 decision 2): a project is a case, a model is a model of that case
ModelId = Literal[vocab.ALL_MODELS]  # type: ignore[valid-type]  # ty: ignore[invalid-type-form]
ScopeApplied = Literal["none", "filtered", "partial", "global"]
# what a `partial` answer left unfiltered: a section of the response, the rows of a dashboard section that
# name no case, or `model` (the rows cannot be attributed to a model, only to the project)
ScopeSection = Literal[
    # the dashboard's sections (a test compares them with `Section`)
    "errors",
    "latency",
    "records",
    "releases",
    "labels",
    "quality",
    "drift",
    "experiments",
    "review",
    "operations",
    "queues",
    "budget",
    "requests",
    "processes",
    "jobs",
    "routes",
    "permits",
    # a part of a response, and the model
    "model",
    "contracts",
    "baseline_model",
    "aggregates",
    "temporal",
    # the candidate documents the filter rests on: the scan was cut (rows of the model may be missing, no
    # count is measured), or a document names no case or model and so cannot be attributed
    "candidate_scan",
    "unattributed_candidates",
]


class Measure(ConsoleResponse):
    """One shown value: its state, the reason when it is not measured, and where it comes from."""

    metric: MetricName
    state: MeasureState
    reason: Reason | None = None
    value: float | int | ValueText | None = None
    unit: UnitName
    n: int | None = None
    simulated: bool = False
    estimated: bool = False
    note: Note | None = None
    source_ids: Annotated[list[SourceId], Field(min_length=1, max_length=64)]

    @model_validator(mode="after")
    def _state_is_honest(self) -> Measure:
        if (self.state == "measured") != (self.value is not None):
            raise ValueError("a value is given exactly when it is measured")
        if (self.state == "measured") != (self.reason is None):
            raise ValueError("a reason is given exactly when the value is not measured")
        if self.state == "refused" and self.reason not in REFUSED_REASONS:
            raise ValueError("a refused value names an integrity or readability reason")
        if self.state == "not_measured" and self.reason in REFUSED_REASONS:
            raise ValueError("an integrity or readability failure is refused, not just unmeasured")
        return self


class SourceItem(ConsoleResponse):
    """Where a value comes from: a ledger table with its filter and sequence range, an event, a
    stored document or file with its digest. A source that was looked for and not found is listed
    with `present` false."""

    id: SourceId
    kind: SourceKindName
    table: TableName | None = None
    where: dict[DimName, DimValue | int | float | bool | None] = {}
    seq_first: int | None = None
    seq_last: int | None = None
    row_count: int | None = None
    path: SourcePath | None = None
    digest: DigestOrMarker | None = None
    present: bool
    note: Note | None = None


class Row(ConsoleResponse):
    """A group of measures with the dimensions that identify it (case, release, candidate ...)."""

    id: RowId
    section: Section
    family: Family
    provenance: Provenance
    dimensions: dict[DimName, DimValue | None]
    values: Annotated[list[Measure], Field(max_length=64)]


class LedgerInfo(ConsoleResponse):
    """What the read of the control ledger found (the dashboard's snapshot)."""

    present: bool
    taken_at: dt.datetime | None = None
    problem_code: LedgerProblem | None = None
    size_bytes: int | None = None
    profile: ProfileName | None = None


class Scope(ConsoleResponse):
    """What the `project` and `model` of the request did to this answer (never silent).

    * `none`: no project was asked for; nothing was filtered;
    * `filtered`: every list and section of the answer holds only what belongs to the project (and the
      model, when one was asked for);
    * `partial`: the rest is filtered, but the sections in `unfiltered_sections` cannot be attributed to a
      project (or `model` to a model) and are shown as they are;
    * `global`: the answer is about the whole factory (the kill switch, the budget, the Temporal server ...)
      and nothing was filtered, whatever was asked: `project` and `model` only echo the request.
    """

    project: CaseName | None = None
    model: ModelId | None = None
    applied: ScopeApplied
    unfiltered_sections: list[ScopeSection] = []

    @model_validator(mode="after")
    def _says_what_it_did(self) -> Scope:
        if self.model is not None:
            if self.project is None:
                raise ValueError("a model is a model of a project")
            if self.model not in vocab.CASE_MODELS[self.project]:
                raise ValueError("the model is not a model of the project")
        if self.applied == "none" and (self.project is not None or self.model is not None):
            raise ValueError("nothing was filtered, so no project is named")
        if self.applied in ("filtered", "partial") and self.project is None:
            raise ValueError("a filtered answer names its project")
        if (self.applied == "partial") != bool(self.unfiltered_sections):
            raise ValueError("a partial answer lists what it left unfiltered, and only a partial one does")
        return self


class BareHeader(ConsoleResponse):
    schema_version: Literal["factory.console.read/v1"] = SCHEMA_VERSION  # type: ignore[assignment]
    generated_at: dt.datetime
    sources: list[SourceItem]


class Header(BareHeader):
    """The header of an answer that carries a `scope`: every list and aggregate of the read API."""

    scope: Scope


class DashboardHeader(Header):
    """A response computed from the dashboard (O01) read model: `as_of` is its time."""

    as_of: dt.datetime
    ledger: LedgerInfo
    replay_project: bool
    problems: list[ProblemCode]  # the codes of what the dashboard could not read (never a detail)


class Paged(ConsoleResponse):
    """List bookkeeping: `total` is a measure (an unreadable list has no total, not a total of 0);
    `limit` never exceeds `max_limit`."""

    total: Measure
    offset: Annotated[int, Field(ge=0)]
    limit: Annotated[int, Field(ge=1, le=MAX_PAGE_SIZE)]
    max_limit: Literal[100] = 100


class Refusals(ConsoleResponse):
    """Stored rows of this page that could not be read: each is listed as a refused row and counted."""

    refused: Measure


class Scanned(ConsoleResponse):
    """A list that is read from many files: `total` (in `Paged`) is the true number of files, `scanned`
    the number read; when fewer were read than exist, `truncated` is true and says why."""

    scanned: Measure
    truncated: bool
    truncation_note: Note | None = None


# ----------------------------------------------------------------------------- queries


class ScopeQuery(RequestModel):
    """`project` (a case) and `model` (a model of that case): a closed vocabulary, else 422. A model needs its
    project. A query that has the older `case` filter too must not name another case."""

    project: CaseName | None = None
    model: ModelId | None = None

    @model_validator(mode="after")
    def _is_closed(self) -> ScopeQuery:
        case = getattr(self, "case", None)
        if self.project is not None and case is not None and case != self.project:
            raise ValueError("project and case name different cases")
        chosen = self.project or case
        if self.model is not None:
            if chosen is None:
                raise ValueError("model needs project")
            if self.model not in vocab.CASE_MODELS[chosen]:
                raise ValueError("model is not a model of the project")
        return self

    def selected_project(self) -> str | None:
        """The case the answer is limited to: `project`, or the older `case` filter."""
        case: str | None = getattr(self, "case", None)
        return self.project or case


class ScopeOnlyQuery(ScopeQuery):
    """The query of the routes that have no list (the cases, the overview, the budget, the kill switch): the
    project and the model, and nothing else: an unknown parameter is refused (422) as on the lists, so a
    misspelled `projet` is never a silent "all projects". `limit` and `offset` are accepted and ignored (their
    answer is not a list), for a client that pages every route alike; they are held to the lists' bounds."""

    limit: int | None = Field(None, ge=1, le=MAX_PAGE_SIZE, description="accepted and ignored: not a list")
    offset: int | None = Field(None, ge=0, le=MAX_OFFSET, description="accepted and ignored: not a list")


class PageQuery(ScopeQuery):
    """`limit` is at most `MAX_PAGE_SIZE`: a larger one is refused (422), never silently clamped."""

    limit: int = Field(DEFAULT_PAGE_SIZE, ge=1, le=MAX_PAGE_SIZE)
    offset: int = Field(0, ge=0, le=MAX_OFFSET)


class CaseFilterQuery(PageQuery):
    case: CaseName | None = None


class JobQuery(CaseFilterQuery):
    state: JobState | None = None


# ----------------------------------------------------------------------------- responses


class OverviewResponse(DashboardHeader):
    """State, budget, kill switch and the processes running now. The kill switch, the running jobs and
    the budget are read now (not from the cached dashboard)."""

    profile: Measure
    kill_switch: Measure
    claude_cost: list[Measure]
    jobs: list[Row]
    requests: list[Row]
    running: list[Row] | None
    running_total: Measure
    release_operations_active: list[Row] | None
    release_operations_active_total: Measure


class ContractEntry(ConsoleResponse):
    name: ContractName
    version: Measure
    digest: Measure


class CaseItem(ConsoleResponse):
    case: CaseName
    contracts: list[ContractEntry]
    baseline_model: Measure
    comparison_models: list[Measure]
    current_candidate: Measure
    route_generation: Measure
    newest_candidate: Measure
    candidate_count: Measure


class CasesResponse(DashboardHeader, Scanned):
    items: list[CaseItem]


class CandidateItem(ConsoleResponse):
    """A frozen candidate: `candidate` is its digest and nothing else identifies it. A document whose
    bytes do not match the digest is listed with `integrity` `digest_mismatch` and refused values."""

    candidate: Digest
    integrity: Literal["verified", "digest_mismatch", "unreadable"]
    case: CaseName | None = None
    model_id: ModelName | None = None
    schema_version: SchemaName | None = None
    created_at: dt.datetime | None = None
    registry_model: Measure
    registry_version: Measure
    inference_backend: Measure
    backend_format: Measure
    model_card: Measure
    explanation: Measure
    explanation_reports: Measure
    source_ids: Annotated[list[SourceId], Field(min_length=1, max_length=16)]


class CandidatesResponse(Header, Paged, Scanned):
    items: list[CandidateItem]


class CandidateResponse(BareHeader):
    """One candidate by its digest, and what names it (Y18): the release records that serve it and the permits
    issued for it, as the lists of the Release screen show them (rows of the same sources), NEWEST first and
    at most 20 each (`..._more` says older ones were left out). A list that could not be read is `null`,
    never an empty list: nothing is known about it."""

    item: CandidateItem
    releases: list[Row] | None
    releases_more: bool
    permits: list[Row] | None
    permits_more: bool


class ReleasesResponse(DashboardHeader, Paged):
    """Release records (a page), the route of every case, and the operations running now."""

    items: list[Row]
    routes: list[Row]
    operations_active: list[Row] | None
    operations_active_total: Measure


class RowsResponse(Header, Paged, Refusals):
    """A page of rows read from the ledger. `items` is null when the list cannot be read."""

    items: list[Row] | None


class DashboardRowsResponse(DashboardHeader, Paged):
    """A page of the dashboard's rows of some sections, unchanged."""

    items: list[Row]


class JobsResponse(DashboardHeader, Paged, Refusals):
    """The queue aggregates of the dashboard, and a page of jobs (id, operation, state: no payload)."""

    aggregates: list[Row]
    items: list[Row] | None


class BudgetResponse(DashboardHeader):
    items: list[Row]


class KillSwitchResponse(Header):
    """The stop flag, read from the ledger now. `set_by` and `since` exist only while the switch is set;
    `last_changed_by` and `last_changed_at` say who last changed it (set or cleared) and when."""

    kill_switch: Measure
    set_by: Measure
    since: Measure
    last_changed_by: Measure
    last_changed_at: Measure
