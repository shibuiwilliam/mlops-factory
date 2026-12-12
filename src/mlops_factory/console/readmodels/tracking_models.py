"""Response models of the Tracking screens (Y32, ADR-0077 decision 2, design 17 section 8.2): the experiments,
runs and registered models of the factory's MLflow store, read-only.

What a string in these responses can be: a word of a closed vocabulary (a `Literal`), a shaped identifier (a
numeric experiment id, a 32-hex run id, a case, a quick run id), an allowlisted name of a parameter, tag or
metric, a value of the factory's vocabularies, or the marker `text-sha256:<16 hex>` of what could not be
shown (`tracking_vocab`). An artifact URI, an artifact location, a source path, a user id, a description and
a status message are not fields of any model here, and their columns are not on the reader's allowlist. No
field is a free string, so none needs a reviewed entry in `schemas`.

A value that is not there is null or a `Measure` that says why, never 0 or an empty string; a list that
cannot be read is null; a stored row that cannot be read is a refused item (`integrity` `unreadable`) that
hides no other.
"""

from __future__ import annotations

import datetime as dt
from typing import Annotated, Literal

from pydantic import Field

from ..schemas import ConsoleResponse
from .models import BareHeader, CaseName, Header, Measure, Note, Paged, PageQuery, Refusals, SourceId
from .quick_models import QuickRunRef
from .tracking_vocab import (
    ALIAS_PATTERN,
    EXPERIMENT_NAME_PATTERN,
    MARK,
    MAX_PARAM_SETTING,
    METRIC_NAME_PATTERN,
    MODEL_NAME_PATTERN,
    PARAM_NAME_PATTERN,
    PARAM_VALUE_PATTERN,
    RUN_HEX,
    RUN_NAME_PATTERN,
    TAG_NAME_PATTERN,
    TAG_VALUE_PATTERN,
    VERSION_TAG_NAME_PATTERN,
)
from .wf_models import Integrity, UiBase

EXPERIMENT_ID_PATTERN = r"^[0-9]{1,19}$"
RUN_ID_PATTERN = rf"^{RUN_HEX}$"

# an experiment id or a run id as it is shown: the id, or the marker of a stored id of another shape
ExperimentRef = Annotated[str, Field(pattern=rf"^(?:[0-9]{{1,19}}|{MARK})$")]
RunRef = Annotated[str, Field(pattern=rf"^(?:{RUN_HEX}|{MARK})$")]
ExperimentName = Annotated[str, Field(pattern=EXPERIMENT_NAME_PATTERN, max_length=60)]
RunName = Annotated[str, Field(pattern=RUN_NAME_PATTERN, max_length=100)]
ModelShown = Annotated[str, Field(pattern=MODEL_NAME_PATTERN, max_length=64)]
AliasShown = Annotated[str, Field(pattern=ALIAS_PATTERN, max_length=40)]
ParamName = Annotated[str, Field(pattern=PARAM_NAME_PATTERN, max_length=80)]
ParamSetting = Annotated[str, Field(pattern=PARAM_VALUE_PATTERN, max_length=MAX_PARAM_SETTING)]
TagName = Annotated[str, Field(pattern=TAG_NAME_PATTERN, max_length=90)]
VersionTagName = Annotated[str, Field(pattern=VERSION_TAG_NAME_PATTERN, max_length=40)]
TagSetting = Annotated[str, Field(pattern=TAG_VALUE_PATTERN, max_length=100)]
MetricShown = Annotated[str, Field(pattern=METRIC_NAME_PATTERN, max_length=90)]

TrackingStore = Literal["present", "missing", "refused", "unreadable"]
TrackingProblem = Literal[
    "symlink_in_path",
    "not_a_file",
    "not_a_database",
    "unexpected_schema",
    "locked",
    "needs_recovery",
    "corrupt_db",
    "unreadable",
]
ExperimentKind = Literal["default", "case", "quick", "other", "unreadable"]
Lifecycle = Literal["active", "deleted", "other"]
RunState = Literal["running", "scheduled", "finished", "failed", "killed", "other"]
ValueKind = Literal["number", "boolean", "digest", "word", "withheld", "unreadable"]
# how a metric value is recorded: a finite number, or why it cannot be shown as one
MetricRecorded = Literal["finite", "nan", "positive_infinity", "negative_infinity", "unreadable"]
# what became of the recorded points of a metric: listed, fewer than two, left out for the answer's budget of
# points, or not readable
PointsState = Literal["listed", "too_few", "over_budget", "unreadable"]
ModelStage = Literal["none", "staging", "production", "archived", "other"]
VersionState = Literal["ready", "pending_registration", "failed_registration", "other"]

SourceIdList = Annotated[list[SourceId], Field(min_length=1, max_length=16)]


# ----------------------------------------------------------------------------- experiments


class TrackingExperimentItem(ConsoleResponse):
    """One experiment. `experiment_name` is `Default`, a case, `quick/<run id>` or a marker; `quick_run` names
    the quick modeling run a `quick/` experiment records (its screen is the Quick detail). The counts are of
    the runs of each lifecycle."""

    experiment_id: ExperimentRef
    integrity: Integrity = "ok"
    experiment_name: ExperimentName | None = None
    kind: ExperimentKind
    case: CaseName | None = None
    quick_run: QuickRunRef | None = None
    lifecycle: Lifecycle | None = None
    run_count: Measure
    deleted_run_count: Measure
    created_at: dt.datetime | None = None
    updated_at: dt.datetime | None = None
    source_ids: SourceIdList


class TrackingExperimentsResponse(Header, Paged, Refusals):
    """The experiments (newest id first). `store` says what the read of the MLflow database found: `missing`
    (nothing was ever recorded), `refused` (it is not read: a link in the path, not a database, another
    schema) or `unreadable` (locked, in need of recovery, corrupt); `items` is null unless it is `present`."""

    store: TrackingStore
    problem: TrackingProblem | None = None
    items: list[TrackingExperimentItem] | None


class TrackingQuery(PageQuery):
    """A page: `limit`, `offset` and the (echoed) `project` and `model`; nothing else."""


class TrackingExperimentDetailResponse(BareHeader):
    """One experiment by its numeric id. Addressed by id: no `scope`."""

    item: TrackingExperimentItem


# ----------------------------------------------------------------------------- runs


class TrackingRunItem(ConsoleResponse):
    """One MLflow run. A run id that is not 32 hex digits is a marker and the row is `unreadable`."""

    run_id: RunRef
    integrity: Integrity = "ok"
    experiment_id: ExperimentRef | None = None
    experiment_name: ExperimentName | None = None
    quick_run: QuickRunRef | None = None
    run_name: RunName | None = None
    run_state: RunState | None = None
    lifecycle: Lifecycle | None = None
    started_at: dt.datetime | None = None
    ended_at: dt.datetime | None = None
    source_ids: SourceIdList


class TrackingRunsResponse(Header, Paged, Refusals):
    """The runs, newest start first, of every experiment or of the one asked for (`experiment`, echoed)."""

    store: TrackingStore
    problem: TrackingProblem | None = None
    experiment: ExperimentRef | None = None
    items: list[TrackingRunItem] | None


class TrackingRunsQuery(PageQuery):
    experiment: Annotated[str, Field(pattern=EXPERIMENT_ID_PATTERN)] | None = None


class TrackingParamItem(ConsoleResponse):
    """A listed parameter. `setting` is the value as shown (a number, or a word or digest of the vocabulary,
    or the marker of a value that is withheld); null when the stored value cannot be read."""

    param_name: ParamName
    setting: int | float | ParamSetting | None = None
    value_kind: ValueKind


class TrackingTagItem(ConsoleResponse):
    tag_name: TagName
    setting: TagSetting | None = None
    value_kind: ValueKind


class TrackingPointItem(ConsoleResponse):
    """One recorded point of a metric. A value that is not a finite number is not measured (never 0)."""

    step: int | None = None
    at: dt.datetime | None = None
    recorded: MetricRecorded
    reading: Measure


class TrackingMetricItem(ConsoleResponse):
    """A listed metric: its latest value (MLflow's own latest), how many points were recorded, and the points
    in step order when there are two or more of them (one point is a value, not a trend). `points_state` says
    why `points` is empty when it is; `points_more` says recorded points are left out. `optimistic` marks a
    value recorded on dev or valid data."""

    metric_name: MetricShown
    optimistic: bool
    recorded: MetricRecorded
    latest: Measure
    point_count: Measure
    points: list[TrackingPointItem]
    points_state: PointsState
    points_more: bool


class TrackingVersionTagItem(ConsoleResponse):
    tag_name: VersionTagName
    setting: TagSetting | None = None
    value_kind: ValueKind


class TrackingVersionItem(ConsoleResponse):
    """One version of a registered model: its stage, state, aliases (at most 20, the factory's own first;
    `aliases_more` says others were left out), its listed tags and the run it was registered from. Where the
    model files are (the source path and the artifact location) is never read."""

    model_name: ModelShown
    version: int | None = None
    integrity: Integrity = "ok"
    stage: ModelStage | None = None
    version_state: VersionState | None = None
    run_id: RunRef | None = None
    aliases: list[AliasShown] | None
    aliases_more: bool
    tags: list[TrackingVersionTagItem] | None
    hidden_tag_count: int | None = None
    created_at: dt.datetime | None = None
    updated_at: dt.datetime | None = None


class TrackingModelItem(ConsoleResponse):
    """One registered model and its versions, newest first (at most 20; `versions_more` says older ones were
    left out; null when they cannot be read)."""

    model_name: ModelShown
    integrity: Integrity = "ok"
    case: CaseName | None = None
    version_count: Measure
    versions: list[TrackingVersionItem] | None
    versions_more: bool
    created_at: dt.datetime | None = None
    updated_at: dt.datetime | None = None
    source_ids: SourceIdList


class TrackingModelsResponse(Header, Paged, Refusals):
    """The registered models of the Model Registry (by name), read-only."""

    store: TrackingStore
    problem: TrackingProblem | None = None
    items: list[TrackingModelItem] | None


class TrackingRunDetailResponse(BareHeader):
    """One run by its id. Addressed by id: no `scope`. A list is null when it cannot be read; `hidden_*` count
    the stored names that are not on the allowlist (not listed); `*_more` says the list was cut."""

    item: TrackingRunItem
    experiment: TrackingExperimentItem | None = None
    params: list[TrackingParamItem] | None
    params_more: bool
    hidden_params: Measure
    tags: list[TrackingTagItem] | None
    tags_more: bool
    hidden_tags: Measure
    metrics: list[TrackingMetricItem] | None
    metrics_more: bool
    hidden_metrics: Measure
    versions: list[TrackingVersionItem] | None
    versions_more: bool


# ----------------------------------------------------------------------------- the server (Y41)

TrackingServerState = Literal["running", "stale", "stopped", "unreadable", "unverified"]


class TrackingServerResponse(Header):
    """Where the factory's MLflow UI is, for the links of the Tracking, candidate, evaluation and quick
    screens (Y41, ADR-0085 decision 3). `base_url` is the loopback address of the server's record and is set
    only when the recorded process is alive; otherwise it is null and `server` and `note` say why. The server
    is never called and the record's ownership marker is never read into an answer."""

    server: TrackingServerState
    base_url: UiBase | None = None
    note: Note


__all__ = [
    "EXPERIMENT_ID_PATTERN",
    "RUN_ID_PATTERN",
    "TrackingExperimentDetailResponse",
    "TrackingExperimentItem",
    "TrackingExperimentsResponse",
    "TrackingMetricItem",
    "TrackingModelItem",
    "TrackingModelsResponse",
    "TrackingParamItem",
    "TrackingPointItem",
    "TrackingQuery",
    "TrackingRunDetailResponse",
    "TrackingRunItem",
    "TrackingRunsQuery",
    "TrackingRunsResponse",
    "TrackingServerResponse",
    "TrackingServerState",
    "TrackingTagItem",
    "TrackingVersionItem",
    "TrackingVersionTagItem",
]
