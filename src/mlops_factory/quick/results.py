"""The result types of the ten steps (design 18 sections 5.2, 5.4 to 5.10).

Every result is a frozen pydantic model that forbids unknown fields, is JSON-serialisable, and has a
canonical digest (`StepResult.digest()`), which the manifest keeps as the step's `result_digest`. A
result holds aggregates only: counts, rates, reason codes, metrics, digests and safe names. It never
holds a cell, a row, a category value, an id or a raw column name:

- A column is identified by `position` (zero-based index in the stored frame `data/frame.parquet`, whose
  column order is the order of the file) and carries `name`, the safe name (`errors.safe_column_name`:
  the real name if it matches `^[A-Za-z0-9_.\\- ]{1,80}$`, else `col_<position>`). The real name is read
  from the frame, never from a result.
- Feature names are numbers (`f0001`...), the transformation state lives in `models/`, never here.
- A class label appears only through `ClassCount.label`, produced by `errors.safe_class_labels`.

Floats must be finite (a metric that is undefined is `None`, never NaN).
"""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)
from pydantic_core import InitErrorDetails

from mlops_factory.canonical import digest_json
from mlops_factory.quick.errors import (
    MAX_LABEL_CHARS,
    SAFE_LABEL_RE,
    SAFE_NAME_RE,
    ExclusionReason,
    WarningCode,
)
from mlops_factory.quick.families import FAMILY_NAME_MAX, FAMILY_NAME_PATTERN, RESERVED_NAMES

STEP_NAMES: tuple[str, ...] = (
    "intake",
    "profile",
    "split",
    "screen",
    "features",
    "baseline",
    "tune",
    "final",
    "record",
    "report",
)

TaskKind = Literal["binary", "multiclass", "regression"]
SplitStrategy = Literal["time", "group", "stratified", "random"]
ColumnRole = Literal["target", "feature", "time", "group", "excluded"]
Treatment = Literal[
    "none",
    "numeric",
    "categorical_onehot",
    "categorical_ordinal",
    "datetime",
    "boolean",
]
DtypeKind = Literal["numeric", "bool", "datetime", "object"]
# design 18 section 6.3: verdicts describe a difference, never a pass or a fail
Verdict = Literal["better", "worse", "no_detectable_difference", "inconclusive"]
# the families of M11 (a vocabulary the console compares with). A record's field accepts any family by its
# shape (`FamilyName`, V05: an M11 word or a qualified word, `families.FAMILY_NAME_PATTERN`); the families
# themselves are declared once, by `models.BUILTIN_FAMILIES`
Family = Literal["logistic", "ridge", "hgb", "lightgbm", "xgboost"]


def _not_reserved(value: str) -> str:
    if value in RESERVED_NAMES:
        raise ValueError("a reserved word is not a searched family")
    return value


FamilyName = Annotated[
    str,
    StringConstraints(pattern=FAMILY_NAME_PATTERN, max_length=FAMILY_NAME_MAX),
    AfterValidator(_not_reserved),
]
IntervalMethod = Literal["paired_bootstrap", "cluster_bootstrap", "block_bootstrap"]


def redacted(exc: ValidationError) -> ValidationError:
    """The same validation error without any input: pydantic's text echoes the offending value, which can be
    a cell, a name or a label. Keeps the error types and the field paths (the name of an unexpected input key
    is replaced)."""
    lines: list[InitErrorDetails] = []
    for e in exc.errors(include_url=False):
        loc = [
            part if isinstance(part, int) else (part if part.isidentifier() and len(part) <= 40 else "<key>")
            for part in e["loc"]
        ]
        if e["type"] == "extra_forbidden" and loc:
            loc[-1] = "<key>"  # the name of an input key the model does not know is input, not schema
        lines.append(
            InitErrorDetails(type=e["type"], loc=tuple(loc), input="<redacted>", ctx=e.get("ctx") or {})
        )
    return ValidationError.from_exception_data(exc.title, lines)


class Part(BaseModel):
    """Base of every nested record: frozen, no unknown fields, finite floats, no echoed input in errors."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    @model_validator(mode="wrap")
    @classmethod
    def _no_input_in_errors(cls, data: Any, handler: Any) -> Any:
        try:
            return handler(data)
        except ValidationError as exc:
            raise redacted(exc) from None


def _safe_name(value: str) -> str:
    if not SAFE_NAME_RE.fullmatch(value):
        raise ValueError("not a safe column name (errors.safe_column_name)")
    return value


def _safe_label(value: str) -> str:
    if len(value) > MAX_LABEL_CHARS or not SAFE_LABEL_RE.fullmatch(value):
        raise ValueError("not a safe class label (errors.safe_class_labels)")
    return value


# a name or a label as it may be shown: the output form of safe_column_name / safe_class_labels
SafeName = Annotated[str, AfterValidator(_safe_name)]
SafeLabel = Annotated[str, AfterValidator(_safe_label)]


class StepResult(Part):
    """Base of the ten step results: JSON-serialisable and digestable."""

    def digest(self) -> str:
        return digest_json(self.model_dump(mode="json"))


class StepWarning(Part):
    """A warning code, with a count where the code counts something (`trial_failed`, `many_missing`)."""

    code: WarningCode
    count: int | None = Field(default=None, ge=0)
    detail: str | None = Field(default=None, max_length=80, pattern=r"^[A-Za-z0-9_.\- ]*$")


class ColumnRef(Part):
    position: int = Field(ge=0)
    name: SafeName  # the safe name


class ExcludedColumn(Part):
    position: int = Field(ge=0)
    name: SafeName
    reason: ExclusionReason


class ColumnDecision(Part):
    """What the profile decided about one column (aggregates only)."""

    position: int = Field(ge=0)
    name: SafeName
    role: ColumnRole
    treatment: Treatment = "none"
    excluded_reason: ExclusionReason | None = None
    dtype_kind: DtypeKind = "object"
    missing_rate: float = Field(default=0.0, ge=0, le=1)
    n_unique: int = Field(default=0, ge=0)


class ColumnRoles(Part):
    """The columns by role. `features` are the positions kept as features (before screen)."""

    target: ColumnRef
    time_column: ColumnRef | None = None
    group_column: ColumnRef | None = None
    features: tuple[ColumnRef, ...] = ()
    excluded: tuple[ExcludedColumn, ...] = ()


class IntakeResult(StepResult):
    """Step 1. Counts and the digest of the original bytes (not the data)."""

    input_format: Literal["csv", "tsv", "parquet"]
    file_bytes: int = Field(ge=0)
    n_rows: int = Field(ge=0)
    n_columns_file: int = Field(ge=0)
    n_columns_used: int = Field(ge=0)
    dtype_counts: dict[str, int]
    data_sha256: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    frame_digest: str | None = Field(default=None, pattern=r"^sha256:[0-9a-f]{64}$")  # of data/frame.parquet
    warnings: tuple[StepWarning, ...] = ()


class ClassCount(Part):
    label: SafeLabel  # errors.safe_class_labels
    count: int = Field(ge=0)


class ProfileResult(StepResult):
    """Step 2 (label independent apart from the target rows and the task)."""

    n_rows_in: int = Field(ge=0)
    n_rows: int = Field(ge=0)  # after dropping rows whose target is missing
    target_missing_dropped: int = Field(ge=0)
    task: TaskKind
    positive_label: SafeLabel | None = None  # safe label (design 18 section 5.4.3)
    class_counts: tuple[ClassCount, ...] = ()
    roles: ColumnRoles
    columns: tuple[ColumnDecision, ...] = ()
    duplicate_row_rate: float = Field(default=0.0, ge=0, le=1)
    warnings: tuple[StepWarning, ...] = ()


class SplitCounts(Part):
    n_train: int = Field(ge=0)
    n_valid: int = Field(ge=0)
    n_test: int = Field(ge=0)


class SplitResult(StepResult):
    """Step 3. Counts, ratios and the digest of the assignment (the rows are recomputable from seed)."""

    strategy: SplitStrategy
    seed: int = Field(ge=0)
    counts: SplitCounts
    target_ratios: tuple[float, float, float] = (0.70, 0.15, 0.15)
    realised_ratios: tuple[float, float, float]
    minority_counts: tuple[int | None, int | None, int | None] = (None, None, None)  # train, valid, test
    n_groups: int | None = Field(default=None, ge=0)
    assignment_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class ScreenResult(StepResult):
    """Step 4 (train only)."""

    columns_checked: int = Field(ge=0)
    target_reproduction: tuple[ExcludedColumn, ...] = ()
    leak_suspects: tuple[ColumnRef, ...] = ()
    time_cut: bool = False
    warnings: tuple[StepWarning, ...] = ()


class FeatureMapEntry(Part):
    """One source column: which treatment made how many features (no value-bearing name)."""

    source: ColumnRef
    treatment: Treatment
    n_features: int = Field(ge=0)


class FeatureResult(StepResult):
    """Step 5. The mapping from source columns to features `f0001`..; the fitted state is in models/."""

    mapping: tuple[FeatureMapEntry, ...]
    n_features: int = Field(ge=0)
    expanded_matrix_bytes: int = Field(ge=0)
    transformer_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class BaselineScore(Part):
    name: Literal["dummy", "linear"]
    valid_value: float | None = None
    model_digest: str | None = Field(default=None, pattern=r"^sha256:[0-9a-f]{64}$")
    wall_seconds: float | None = Field(default=None, ge=0)


class BaselineResult(StepResult):
    """Step 6. Both baselines are scored on valid (and refitted on train+valid in `final`)."""

    primary_metric: str
    dummy: BaselineScore
    linear: BaselineScore
    warnings: tuple[StepWarning, ...] = ()


class FamilyTune(Part):
    family: FamilyName
    allocated_trials: int = Field(ge=0)
    completed: int = Field(ge=0)
    failed: int = Field(ge=0)
    best_value: float | None = None  # valid primary metric: optimistic (selected on valid)
    # A04 (all optional, so earlier results still load): why a family searched fewer trials than allocated
    skipped_budget: bool = False  # trials < the number of families: this family got none (allocated 0)
    dropped: bool = False  # every allocated trial failed (warning family_failed)
    time_cut: bool = False  # the time share, the run's time or the soft per-trial limit ended it early


class TrialPoint(Part):
    family: FamilyName
    number: int = Field(ge=0)
    value: float | None = None
    state: Literal["complete", "fail", "pruned"] = "complete"
    params_digest: str | None = Field(default=None, pattern=r"^sha256:[0-9a-f]{64}$")  # of the sampled values


_CLASS_NAME_RE = r"^[A-Za-z_][A-Za-z0-9_]{0,80}$"


class TuneResult(StepResult):
    """Step 7. Values come from valid and are optimistic (they select the model)."""

    direction: Literal["minimize", "maximize"]
    trials_requested: int = Field(ge=1)
    families: tuple[FamilyTune, ...]
    best_family: FamilyName | Literal["linear_baseline"] | None = None
    best_value: float | None = None
    best_params: dict[str, float | int | str | bool] = Field(default_factory=dict)
    history: tuple[TrialPoint, ...] = ()
    time_cut: bool = False
    optimistic: bool = True
    wall_seconds: float | None = Field(default=None, ge=0)
    warnings: tuple[StepWarning, ...] = ()
    # A04 (optional): counts over every family, and the class names (never the texts) of the exceptions
    trials_completed: int = Field(default=0, ge=0)
    trials_failed: int = Field(default=0, ge=0)
    stale_failed: int = Field(default=0, ge=0)  # trials a crash left RUNNING, set to FAIL on resume
    failure_types: dict[str, int] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _failure_type_names(self) -> TuneResult:
        if any(not re.fullmatch(_CLASS_NAME_RE, k) or v < 0 for k, v in self.failure_types.items()):
            raise ValueError("failure_types holds class names and counts")
        return self


class MetricInterval(Part):
    metric: str
    value: float | None = None
    lo: float | None = None
    hi: float | None = None
    method: IntervalMethod
    n_boot: int = Field(default=1000, ge=0)
    undefined: bool = False


class PairedDifference(Part):
    """final minus baseline on the same resamples (sign follows the metric's direction in `verdict`)."""

    baseline: Literal["dummy", "linear"]
    diff: float | None = None
    lo: float | None = None
    hi: float | None = None
    verdict: Verdict  # from the interval alone (`metrics.verdict`, design 18 section 6.3)


class ImportanceEntry(Part):
    source: ColumnRef
    importance: float | None = None  # diagnostic, permutation on valid, search-stage model (train only)


class ClassReport(Part):
    """One class of a classification test: counts only (precision = true_positive / predicted, recall =
    true_positive / support). `label` is a safe label (`errors.safe_class_labels`)."""

    index: int = Field(ge=0)
    label: SafeLabel
    support: int = Field(ge=0)
    predicted: int = Field(ge=0)
    true_positive: int = Field(ge=0)


class FinalResult(StepResult):
    """Step 8. Test values (one use). Metrics are of the model refitted on train+valid."""

    primary_metric: str
    direction: Literal["minimize", "maximize"]
    best_family: FamilyName | Literal["linear_baseline"]
    n_test: int = Field(ge=0)
    test_value: float | None = None
    dummy_value: float | None = None
    linear_value: float | None = None
    valid_value: float | None = None
    auxiliary: dict[str, float | None] = Field(default_factory=dict)
    interval: MetricInterval
    differences: tuple[PairedDifference, ...] = ()
    verdict_vs_dummy: Verdict
    verdict_vs_linear: Verdict
    importances: tuple[ImportanceEntry, ...] = ()
    model_digests: dict[str, str]
    predictions_digest: str | None = Field(default=None, pattern=r"^sha256:[0-9a-f]{64}$")
    test_evaluations: int = Field(default=1, ge=0, le=1)
    warnings: tuple[StepWarning, ...] = ()
    # A04 (all optional): what the report needs besides the headline numbers (counts and aggregates only)
    strategy: SplitStrategy | None = None
    n_valid: int | None = Field(default=None, ge=0)
    minority_count: int | None = Field(default=None, ge=0)  # the test's smaller class (None: regression)
    baseline_auxiliary: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    class_report: tuple[ClassReport, ...] = ()
    confusion: tuple[tuple[int, ...], ...] = ()  # rows: true class, columns: predicted class (counts)
    residual_quantiles: dict[str, float] = Field(default_factory=dict)  # regression: y - prediction
    time_cut: bool = False  # the search was cut by time: the numbers are not claimed to reproduce
    valid_value_optimistic: bool = True  # `valid_value` is of the search-stage model that valid selected
    importance_model: Literal["search_stage_train_only"] | None = None
    importance_repeats: int = Field(default=0, ge=0)


class RecordResult(StepResult):
    """Step 9. Where the record is (an experiment name and counts, no values)."""

    mlflow_experiment: str
    n_runs: int = Field(ge=0)
    ledger_events: int = Field(default=0, ge=0)


class ReportResult(StepResult):
    """Step 10. The report files (relative names) and the digest of `summary.json`."""

    files: tuple[str, ...]
    summary_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


STEP_RESULT_TYPES: dict[str, type[StepResult]] = {
    "intake": IntakeResult,
    "profile": ProfileResult,
    "split": SplitResult,
    "screen": ScreenResult,
    "features": FeatureResult,
    "baseline": BaselineResult,
    "tune": TuneResult,
    "final": FinalResult,
    "record": RecordResult,
    "report": ReportResult,
}
