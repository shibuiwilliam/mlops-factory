"""Response models of the Quick screens (Y31, ADR-0077 decision 3, design 17 section 8.1): the runs of
`factory quick run` (ADR-0076), listed and shown one by one. Read-only.

What a string in these responses can be: a word of a closed vocabulary (a `Literal`: the states, the ten step
names, the four verdict words, the metrics, the reason and warning codes, the audit kinds), a shaped
identifier (a run id, a digest, the experiment name `quick/<run id>`, a model family's word (V05: families are
declared by descriptors, so the shape is checked, not a list), a path of the closed source set, one of three
command lines) or the marker `text-sha256:<16 hex>` of what could not be shown. The only names
that come from a person's data are a column's name and a target class's label. Both are shown only when they
have the shape of the report's own safe names (and are not secret-shaped); anything else is its marker, and
the class names only under the design 18 section 5.4.2 condition (at most 20 classes, 40 characters). They
are the only two fields held to a reviewed pattern (`schemas.REVIEWED_CODE_FIELDS`). A value of the data (a
cell, a category, an id, a row), the request (it holds the data path), a step result and the saved models are
not fields of any model here, and the files that hold them are never opened.

The vocabularies are copied from their owners (`quick.errors`, `quick.results`, `quick.request`,
`quick.steps`, `quick.guard`); a test compares each with the owner, so a word an owner adds is not lost.
"""

from __future__ import annotations

import datetime as dt
from typing import Annotated, Literal

from pydantic import Field

from mlops_factory.quick.families import FAMILY_NAME_MAX, FAMILY_NAME_PATTERN

from ..schemas import ConsoleResponse
from .models import (
    BareHeader,
    Digest,
    Header,
    Measure,
    Paged,
    PageQuery,
    Refusals,
    Scanned,
    SourceId,
    SourcePath,
)
from .wf_models import Direction, Integrity

_RUN = r"[0-9]{8}-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_MARK = r"text-sha256:[0-9a-f]{16}"
# the shape of the report's own safe names (quick.errors.SAFE_NAME_RE / SAFE_LABEL_RE), or a marker
_SAFE_NAME = r"[A-Za-z0-9_.\- ]{1,80}"
_SAFE_CLASS = r"[A-Za-z0-9_.\- ]{1,40}"


def _either(*alternatives: str) -> str:
    return "^(?:" + "|".join(alternatives) + ")$"


RUN_ID_PATTERN = rf"^{_RUN}$"
QuickRunRef = Annotated[str, Field(pattern=RUN_ID_PATTERN)]
QuickExperiment = Annotated[str, Field(pattern=rf"^quick/{_RUN}$")]
# the numeric id of an experiment of the MLflow store, and what looking it up by name found
TrackingExperimentId = Annotated[str, Field(pattern=r"^[0-9]{1,19}$")]
QuickTrackingState = Literal["found", "not_found", "store_missing", "store_refused", "store_unreadable"]
ColumnShown = Annotated[str, Field(pattern=_either(_SAFE_NAME, _MARK), max_length=80)]
ClassShown = Annotated[str, Field(pattern=_either(_SAFE_CLASS, _MARK), max_length=40)]
# the three commands the screen shows as text (never run): a new run, a resume, a report rebuild
QuickCommandText = Annotated[
    str,
    Field(
        pattern=_either(
            r"uv run factory quick run --data <path-to-csv-or-parquet> --target <column>",
            rf"uv run factory quick run --resume {_RUN}",
            rf"uv run factory quick report {_RUN}",
        ),
        max_length=160,
    ),
]

# -- closed vocabularies (copied from their owners; a test compares them)
QuickState = Literal["running", "succeeded", "failed", "stopped", "unreadable"]
QuickStepName = Literal[
    "intake", "profile", "split", "screen", "features", "baseline", "tune", "final", "record", "report"
]
QuickStepState = Literal["pending", "done", "failed", "unknown"]
QuickTask = Literal["binary", "multiclass", "regression"]
QuickMetric = Literal[
    "average_precision", "roc_auc", "f1", "log_loss", "accuracy", "macro_f1", "mae", "rmse", "r2"
]
QuickVerdict = Literal["better", "worse", "no_detectable_difference", "inconclusive"]
# the families of M11 and the linear baseline (a vocabulary the Tracking reader compares with) ...
QuickFamily = Literal["logistic", "ridge", "hgb", "lightgbm", "xgboost", "linear_baseline"]
# ... and what a field accepts (V05): a family is declared by a descriptor of quick modeling, so a family
# added later is shown by its shape, not refused: an M11 word, or a QUALIFIED word (two to four lower-case
# parts joined by `_`, at most 32 characters; `linear_baseline` is one). The shape has ONE definition, the
# owner's (`quick.families`, a module without machine-learning imports); it matches no plain word or free
# text. The Tracking screens use the same one (`tracking_vocab`).
QUICK_FAMILY_PATTERN = FAMILY_NAME_PATTERN
QUICK_FAMILY_MAX = FAMILY_NAME_MAX
QuickFamilyName = Annotated[str, Field(pattern=QUICK_FAMILY_PATTERN, max_length=QUICK_FAMILY_MAX)]
QuickBaseline = Literal["dummy", "linear"]
QuickStrategy = Literal["time", "group", "stratified", "random"]
QuickIntervalMethod = Literal["paired_bootstrap", "cluster_bootstrap", "block_bootstrap"]
QuickImportanceModel = Literal["search_stage_train_only"]
QuickSummaryState = Literal["present", "absent", "unreadable"]
QuickAuditKind = Literal["started", "step_done", "finished", "failed", "stopped"]
QuickWarningCode = Literal[
    "leak_suspect",
    "class_imbalance",
    "small_data",
    "duplicate_rows",
    "numeric_as_class",
    "many_missing",
    "screen_time_cut",
    "booster_unavailable",
    "family_unavailable",
    "family_skipped_budget",
    "trial_failed",
    "family_failed",
    "no_trials_completed",
    "other",
]
QuickReason = Literal[
    "path_refused",
    "header_missing",
    "too_few_rows",
    "too_large_for_profile",
    "storage_cap_reached",
    "encoding_unreadable",
    "unreadable_file",
    "datetime_unparsed",
    "too_many_classes",
    "single_class",
    "split_too_small",
    "class_too_small",
    "group_split_unbalanced",
    "split_invariant_violated",
    "no_model",
    "test_already_used",
    "run_corrupt",
    "code_changed",
    "not_resumable",
    "kill_switch_unknown",
    "internal_error",
    "column_not_found",
    "metric_not_allowed",
    "time_group_conflict",
    "resume_with_args",
    "run_not_found",
    "invalid_argument",
    "lease_busy",
    "kill_switch_set",
    "other",
]
# the integer counts an audit event of a step carries (`quick.steps.result_counts`: the top-level integers of
# a step result); a count of another name is left out
QuickCountName = Literal[
    "file_bytes",
    "n_columns_file",
    "n_columns_used",
    "n_rows",
    "n_rows_in",
    "target_missing_dropped",
    "seed",
    "columns_checked",
    "n_features",
    "expanded_matrix_bytes",
    "trials_requested",
    "trials_completed",
    "trials_failed",
    "stale_failed",
    "n_test",
    "n_valid",
    "minority_count",
    "importance_repeats",
    "test_evaluations",
    "n_runs",
    "ledger_events",
    "n_groups",
]
ProfileWord = Literal["lite", "standard", "extended"]

SourceIdList = Annotated[list[SourceId], Field(min_length=1, max_length=16)]


# ----------------------------------------------------------------------------- one run (a list row)


class QuickRunItem(ConsoleResponse):
    """One run, as the manifest and the report summary say. `run_state` is the manifest's (`unreadable`: the
    manifest could not be read or does not verify, and then nothing else is shown for the run). A value the
    summary holds is a `Measure`: while a run is `running` (or ended before its report) the summary does not
    exist, and the values are `not_measured` with the reason, never 0. `verdict_vs_dummy` and
    `verdict_vs_linear` are null when there is no summary to say them."""

    run_id: QuickRunRef
    integrity: Integrity = "ok"
    run_state: QuickState
    reason: QuickReason | None = None
    summary_state: QuickSummaryState
    task: QuickTask | None = None
    primary_metric: QuickMetric | None = None
    direction: Direction | None = None
    test_value: Measure
    verdict_vs_dummy: QuickVerdict | None = None
    verdict_vs_linear: QuickVerdict | None = None
    created_at: dt.datetime | None = None
    updated_at: dt.datetime | None = None
    source_ids: SourceIdList


class QuickRunsResponse(Header, Paged, Refusals, Scanned):
    """The quick runs (newest first), read from `.factory/quick/<run id>/manifest.json` and
    `.factory/reports/quick/<run id>/summary.json`. `total` is the number of run directories; one that cannot
    be read is a refused item and is counted in `refused`; it never hides the others. `items` is null when
    the directories cannot be listed. The list is about the whole factory: a project or model asked for is
    echoed and filters nothing (`scope` says `global`)."""

    items: list[QuickRunItem] | None


class QuickRunsQuery(PageQuery):
    """A page of runs: `limit`, `offset` and the (echoed) `project` and `model`; nothing else."""


# ----------------------------------------------------------------------------- one run (the detail)


class QuickStepItem(ConsoleResponse):
    step: QuickStepName
    step_state: QuickStepState
    attempt: int | None = None
    reason: QuickReason | None = None


class QuickFamilyItem(ConsoleResponse):
    """One model family of the search. `best_value` is the valid value of the family's best trial: the search
    chose by it, so it is optimistic. A count or a flag the summary does not record (absent, or not a number
    or a boolean) is null: not recorded, never 0 or false."""

    family: QuickFamilyName
    allocated_trials: int | None = None
    completed_trials: int | None = None
    failed_trials: int | None = None
    skipped_budget: bool | None = None
    dropped: bool | None = None
    time_cut: bool | None = None
    best_value: Measure


class QuickComparison(ConsoleResponse):
    """The tuned final model against one baseline: the paired difference (final minus baseline, on the same
    resamples), its interval and the verdict that the interval alone gives. For `linear` the difference holds
    the tuning as well as the model."""

    baseline: QuickBaseline
    verdict: QuickVerdict
    difference: Measure
    interval_low: Measure
    interval_high: Measure


class QuickIntervalItem(ConsoleResponse):
    """The interval of the final model's test value, with the method that made it."""

    method: QuickIntervalMethod
    bootstrap_count: int | None = None
    low: Measure
    high: Measure


class QuickWarningItem(ConsoleResponse):
    code: QuickWarningCode
    step: QuickStepName | None = None
    count: int | None = None


class QuickImportanceItem(ConsoleResponse):
    """A source column's importance (permutation on valid) for the search-stage model, which was fitted on the
    train rows only: a diagnostic of that model, not of the final one, and never a cause."""

    position: int
    column_name: ColumnShown
    importance: Measure


class QuickClassItem(ConsoleResponse):
    """A target class of a classification test, with counts (precision is true_positive over predicted and
    recall true_positive over support). The name is shown under the design 18 section 5.4.2 condition only."""

    index: int
    class_name: ClassShown
    support: int
    predicted: int
    true_positive: int


class QuickEventCount(ConsoleResponse):
    name: QuickCountName
    amount: int


class QuickEventItem(ConsoleResponse):
    """An audit event of the control ledger (entity `quick_run`): the kind, the time and what the run wrote
    into it (a digest, counts, a metric, a reason code). The events are at-least-once: one may appear
    twice."""

    seq: int
    at: dt.datetime | None = None
    kind: QuickAuditKind
    attempt: int | None = None
    step: QuickStepName | None = None
    result_digest: Digest | None = None
    reason: QuickReason | None = None
    counts: list[QuickEventCount]
    catch_up: bool = False
    primary_metric: QuickMetric | None = None
    test_value: Measure | None = None
    verdict_vs_dummy: QuickVerdict | None = None
    verdict_vs_linear: QuickVerdict | None = None


class QuickCommand(ConsoleResponse):
    """A command line to run in a terminal. The console shows it as text and never runs it."""

    kind: Literal["run", "resume", "report"]
    command: QuickCommandText


class QuickRunDetailResponse(BareHeader):
    """One quick run by its id. Addressed by id: no `scope`. Everything but `item` and `commands` is empty
    (null, or an empty list) for a run that is `unreadable`, and the measures say why for a run that has no
    summary (yet). A list read from a store that could not be read is null: nothing is known about it."""

    item: QuickRunItem
    profile: ProfileWord | None = None
    attempt: int | None = None
    steps: list[QuickStepItem]
    split_strategy: QuickStrategy | None = None
    train_count: Measure
    valid_count: Measure
    test_count: Measure
    feature_count: Measure
    test_split_used_once: bool | None = None
    small_sample_caution: bool | None = None
    small_sample_threshold: int | None = None
    time_cut: bool | None = None
    trials_requested: Measure
    trials_completed: Measure
    trials_failed: Measure
    families: list[QuickFamilyItem]
    best_family: QuickFamilyName | None = None
    best_search_value: Measure
    valid_value: Measure
    dummy_value: Measure
    linear_value: Measure
    interval: QuickIntervalItem | None = None
    comparisons: list[QuickComparison]
    warnings: list[QuickWarningItem]
    importance_model: QuickImportanceModel | None = None
    importances: list[QuickImportanceItem]
    classes: list[QuickClassItem]
    model_family: QuickFamilyName | None = None
    model_digest: Digest | None = None
    run_path: SourcePath | None = None
    report_path: SourcePath | None = None
    report_present: bool
    experiment: QuickExperiment
    # the experiment of that name in the MLflow store (the Tracking reader): its id when it was found
    tracking_state: QuickTrackingState
    tracking_experiment_id: TrackingExperimentId | None = None
    events: list[QuickEventItem] | None
    events_more: bool
    commands: list[QuickCommand]


__all__ = [
    "QUICK_FAMILY_MAX",
    "QUICK_FAMILY_PATTERN",
    "RUN_ID_PATTERN",
    "ProfileWord",
    "QuickAuditKind",
    "QuickBaseline",
    "QuickClassItem",
    "QuickCommand",
    "QuickComparison",
    "QuickCountName",
    "QuickEventCount",
    "QuickEventItem",
    "QuickFamily",
    "QuickFamilyItem",
    "QuickFamilyName",
    "QuickImportanceItem",
    "QuickIntervalItem",
    "QuickIntervalMethod",
    "QuickMetric",
    "QuickReason",
    "QuickRunDetailResponse",
    "QuickRunItem",
    "QuickRunRef",
    "QuickRunsQuery",
    "QuickRunsResponse",
    "QuickState",
    "QuickStepItem",
    "QuickStepName",
    "QuickStepState",
    "QuickSummaryState",
    "QuickTask",
    "QuickVerdict",
    "QuickWarningCode",
    "QuickWarningItem",
]
