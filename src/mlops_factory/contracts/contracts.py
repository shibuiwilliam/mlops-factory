"""The six contracts: business, data, experiment, evaluation, deployment, autonomy (C01)."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, StringConstraints, model_validator

from mlops_factory.contracts.base import (
    CaseId,
    FactoryModel,
    Identifier,
    MetricSpec,
    NonEmptyStr,
    NonNegFloat,
    NonNegInt,
    Operation,
    Owner,
    PosFloat,
    PosInt,
    Probability,
    RelPath,
    Role,
    Unknown,
    UtcDateTime,
)

# ---------------------------------------------------------------- business


class LossAssumption(FactoryModel):
    name: Identifier
    value: NonNegFloat | Unknown
    unit: NonEmptyStr
    assumption: NonEmptyStr


class BusinessContract(FactoryModel):
    schema_version: Literal["factory.contract.business/v1"]
    case: CaseId
    owner: Owner
    decision: NonEmptyStr
    objective: NonEmptyStr
    target_population: NonEmptyStr
    current_method: NonEmptyStr
    primary_metric: MetricSpec
    secondary_metrics: list[MetricSpec] = []
    loss_assumptions: list[LossAssumption] = []
    non_applicable_uses: Annotated[list[NonEmptyStr], Field(min_length=1)]
    prohibited_uses: Annotated[list[NonEmptyStr], Field(min_length=1)]


# ---------------------------------------------------------------- data

ColumnRole = Literal["feature", "target", "id", "time", "group", "forbidden", "metadata", "label_meta"]


class ColumnSpec(FactoryModel):
    name: NonEmptyStr
    dtype: Literal["int", "float", "str", "bool", "datetime", "category", "image", "text"]
    role: ColumnRole
    nullable: bool = False
    unit: NonEmptyStr | None = None
    reason: NonEmptyStr | None = None
    # machine-readable availability lag, e.g. "1h": the value of an interval is known only
    # this long after the interval starts, so it may be used only as a lagged input
    available_after: Annotated[str, StringConstraints(pattern=r"^[0-9]+(min|h|D)$")] | None = None

    @model_validator(mode="after")
    def _forbidden_has_reason(self) -> ColumnSpec:
        if self.role == "forbidden" and not self.reason:
            raise ValueError(f"forbidden column {self.name!r} needs a reason")
        return self


class TimeSemantics(FactoryModel):
    event_at: NonEmptyStr | None = None
    available_at_rule: NonEmptyStr
    source_timezone: NonEmptyStr  # IANA name, "UTC", or "unprovided"
    assumption: NonEmptyStr | None = None

    @model_validator(mode="after")
    def _unprovided_needs_assumption(self) -> TimeSemantics:
        if self.source_timezone == "unprovided" and not self.assumption:
            raise ValueError("source_timezone 'unprovided' requires an explicit replay assumption")
        return self


class LabelSpec(FactoryModel):
    column: NonEmptyStr
    positive_value: int | str | None = None
    source: Literal["original", "synthetic_truth", "review"]
    delay: NonEmptyStr | Unknown
    unarrived_is_negative: Literal[False] = False


class SplitSpec(FactoryModel):
    method: Literal["stratified_random", "time_ordered", "group_stratified", "official_plus_stratified"]
    fractions: dict[Literal["train", "dev", "acceptance"], Probability] | None = None
    cutoffs: dict[NonEmptyStr, NonEmptyStr] | None = None
    group_key: NonEmptyStr | None = None
    seed: NonNegInt | None = None
    notes: NonEmptyStr | None = None

    @model_validator(mode="after")
    def _fractions_sum(self) -> SplitSpec:
        if self.fractions is not None and abs(sum(self.fractions.values()) - 1.0) > 1e-9:
            raise ValueError("split fractions must sum to 1")
        if self.method == "group_stratified" and not self.group_key:
            raise ValueError("group_stratified split requires group_key")
        return self


class RightsSpec(FactoryModel):
    license: NonEmptyStr
    source_url: NonEmptyStr
    redistribution: NonEmptyStr
    personal_data: Literal["none", "pseudonymous", "possible"]


class DataContract(FactoryModel):
    schema_version: Literal["factory.contract.data/v1"]
    case: CaseId
    owner: Owner
    assets: Annotated[list[Identifier], Field(min_length=1)]
    rights: RightsSpec
    row_id: NonEmptyStr
    columns: Annotated[list[ColumnSpec], Field(min_length=1)]
    label: LabelSpec
    time: TimeSemantics
    split: SplitSpec | Unknown
    retention_days: PosInt | None = None
    known_limits: list[NonEmptyStr] = []

    @model_validator(mode="after")
    def _label_column_declared(self) -> DataContract:
        names = {c.name for c in self.columns}
        if self.label.column not in names:
            raise ValueError(f"label column {self.label.column!r} not declared in columns")
        if len(names) != len(self.columns):
            raise ValueError("duplicate column names")
        return self

    @property
    def lag_only(self) -> dict[str, str]:
        """Columns usable only after their availability lag (never as same-interval features)."""
        return {c.name: c.available_after for c in self.columns if c.available_after}

    @property
    def forbidden_features(self) -> list[str]:
        return [c.name for c in self.columns if c.role in ("forbidden", "target", "label_meta", "id")]


# ---------------------------------------------------------------- experiment


class ExperimentBudget(FactoryModel):
    max_trials_per_request: PosInt
    max_trial_minutes: PosFloat
    max_request_minutes: PosFloat
    max_cpu_hours: NonNegFloat
    max_llm_usd_estimated: NonNegFloat
    stagnation_limit: PosInt = 3


class ModelSpec(FactoryModel):
    id: Identifier
    family: NonEmptyStr
    role: Literal["baseline", "comparison"]
    loader: Literal["skops", "safetensors", "npz", "json"]


class ExperimentContract(FactoryModel):
    schema_version: Literal["factory.contract.experiment/v1"]
    case: CaseId
    owner: Owner
    models: Annotated[list[ModelSpec], Field(min_length=2)]
    allowed_changes: Annotated[list[NonEmptyStr], Field(min_length=1)]
    forbidden_changes: list[NonEmptyStr] = []
    allowed_operations: Annotated[list[Operation], Field(min_length=1)]
    budgets: dict[Literal["lite", "standard", "extended"], ExperimentBudget]
    seeds: Annotated[list[NonNegInt], Field(min_length=1)]
    device: Literal["cpu", "cpu_or_mps_separate_trial"] = "cpu"

    @model_validator(mode="after")
    def _has_baseline(self) -> ExperimentContract:
        if not any(m.role == "baseline" for m in self.models):
            raise ValueError("experiment contract needs a baseline model")
        return self


BOOSTER_LOADERS: tuple[str, ...] = ("xgboost_ubj", "lightgbm_text")


class ModelSpecV2(FactoryModel):
    """ModelSpec plus the native booster loaders (XGBoost UBJSON, LightGBM text; never pickle).
    A booster is a comparison model: it cannot be the baseline."""

    id: Identifier
    family: NonEmptyStr
    role: Literal["baseline", "comparison"]
    loader: Literal["skops", "safetensors", "npz", "json", "xgboost_ubj", "lightgbm_text"]

    @model_validator(mode="after")
    def _booster_is_comparison(self) -> ModelSpecV2:
        if self.loader in BOOSTER_LOADERS and self.role != "comparison":
            raise ValueError(f"model {self.id!r}: a {self.loader} model must have role comparison")
        return self


class TuningObjective(FactoryModel):
    """What a parameter search optimizes: the primary metric of the evaluation contract, computed on
    the dev validation split. The acceptance split is not a choice: there is no field for it."""

    split: Literal["dev_validation"]
    metric: Identifier  # must equal the evaluation contract's primary metric (checked by the tests)
    direction: Literal["maximize", "minimize"]


class TuningSpec(FactoryModel):
    """The `tuning` section of experiment.v2 (ADR-0069). It names no number of its own: the seeds are
    the contract's `seeds`, and the trial limit is the profile's `max_trials_per_request`."""

    sampler: Literal["tpe"]
    seed_policy: Literal["contract_seeds"]
    trial_limit: Literal["budgets.max_trials_per_request"]
    objective: TuningObjective
    # a pruner needs intermediate values, so only an iterative model (epochs) may use one
    pruner: Literal["none", "median"]
    parallelism: Literal[1] = 1  # one training at a time (docs/design/02-mac-runtime.md)


ITERATIVE_CASES: frozenset[str] = frozenset({"vision"})
"""Cases whose models report intermediate values per epoch; the only ones that may set a pruner."""


class ExperimentContractV2(FactoryModel):
    """experiment.v1 plus a `tuning` section, appended allowed changes and, for fraud and forecast,
    appended comparison models (boosters). Everything else of v1 (budgets, forbidden changes, owner,
    seeds, existing models) is carried over unchanged; `experiment_diff.diff_experiment` makes that
    checkable.
    Not a subclass of ExperimentContract, so a v1 reader never accepts a v2 document."""

    schema_version: Literal["factory.contract.experiment/v2"]
    case: CaseId
    owner: Owner
    models: Annotated[list[ModelSpecV2], Field(min_length=2)]
    allowed_changes: Annotated[list[NonEmptyStr], Field(min_length=1)]
    forbidden_changes: list[NonEmptyStr] = []
    allowed_operations: Annotated[list[Operation], Field(min_length=1)]
    budgets: dict[Literal["lite", "standard", "extended"], ExperimentBudget]
    seeds: Annotated[list[NonNegInt], Field(min_length=1)]
    device: Literal["cpu", "cpu_or_mps_separate_trial"] = "cpu"
    tuning: TuningSpec

    @model_validator(mode="after")
    def _consistent(self) -> ExperimentContractV2:
        if not any(m.role == "baseline" for m in self.models):
            raise ValueError("experiment contract needs a baseline model")
        if len(set(self.allowed_changes)) != len(self.allowed_changes):
            raise ValueError("allowed_changes has duplicate entries")
        if self.tuning.pruner != "none" and self.case not in ITERATIVE_CASES:
            raise ValueError(
                f"case {self.case!r} has no iterative model: "
                f"a pruner is allowed only for {sorted(ITERATIVE_CASES)}"
            )
        return self


# ---------------------------------------------------------------- evaluation


class MinSamples(FactoryModel):
    positives: NonNegInt | None = None
    negatives: NonNegInt | None = None
    subjects: NonNegInt | None = None
    time_blocks: NonNegInt | None = None


class SliceSpec(FactoryModel):
    name: Identifier
    definition: NonEmptyStr
    required: bool = True
    # None only for a report-only slice (required: false): its estimate is reported but no margin is
    # applied, so nothing is pending and nothing is blocked (ADR-0026).
    non_inferiority_margin: NonNegFloat | Unknown | None = None
    # G01 integration (ADR-0022): per-slice minimum; None = use the contract-wide min_samples.
    min_samples: MinSamples | None = None

    @model_validator(mode="after")
    def _margin_for_required(self) -> SliceSpec:
        if self.required and self.non_inferiority_margin is None:
            raise ValueError(
                f"required slice {self.name!r} needs a non_inferiority_margin (a value or unknown)"
            )
        return self


class CISpec(FactoryModel):
    method: Literal["paired_bootstrap", "cluster_bootstrap", "block_bootstrap"]
    level: Annotated[float, Field(gt=0.5, lt=1.0)] = 0.95
    resamples: Annotated[int, Field(ge=200, le=100_000)] = 2000
    cluster_key: NonEmptyStr | None = None
    block: NonEmptyStr | None = None
    # G01 integration (ADR-0022): widest acceptable CI of the primary metric (or of the delta for an
    # update); None = no width limit, Unknown = pending the evaluation_owner (the gate is inconclusive).
    max_width: PosFloat | Unknown | None = None


class EvaluationContract(FactoryModel):
    schema_version: Literal["factory.contract.evaluation/v1"]
    case: CaseId
    owner: Owner
    version: PosInt
    acceptance_split: Literal["acceptance"] = "acceptance"
    primary_metric: MetricSpec
    secondary_metrics: list[MetricSpec] = []
    min_improvement: NonNegFloat | Unknown
    non_inferiority_margin: NonNegFloat | Unknown
    absolute_floor: float | Unknown
    slices: list[SliceSpec] = []
    min_samples: MinSamples
    ci: CISpec
    max_candidates_per_request: Literal[1, 2] = 2
    max_candidates_per_holdout: Annotated[int, Field(ge=1, le=10)] = 10
    missing_evidence: Literal["inconclusive"] = "inconclusive"


# ---------------------------------------------------------------- deployment


class SLOSpec(FactoryModel):
    p95_latency_ms: PosFloat
    max_error_rate: Probability
    rollback_seconds: PosFloat
    load_rps: PosFloat
    load_seconds: PosInt


class DeploymentContract(FactoryModel):
    schema_version: Literal["factory.contract.deployment/v1"]
    case: CaseId
    owner: Owner
    slo: SLOSpec
    strategy: Literal["blue_green"] = "blue_green"
    keep_previous_release_hours: PosFloat = 24
    compatibility_checks: Annotated[list[NonEmptyStr], Field(min_length=1)]
    batch_max_failed_row_rate: Probability
    fallback: NonEmptyStr
    recording_unavailable: Literal["fail_503"] = "fail_503"


# ---------------------------------------------------------------- autonomy


class Scope(FactoryModel):
    paths: list[NonEmptyStr] = []
    domains: list[NonEmptyStr] = []
    cases: list[CaseId] = []


class Grant(FactoryModel):
    id: Identifier
    actor_role: Role
    operations: Annotated[list[Operation], Field(min_length=1)]
    scope: Scope = Scope()
    granted_by: Role
    granted_at: UtcDateTime
    expires_at: UtcDateTime | None = None
    requires_budget: bool = True

    @model_validator(mode="after")
    def _no_self_grant(self) -> Grant:
        if self.granted_by == Role.agent:
            raise ValueError("an agent cannot grant permissions")
        if self.expires_at is not None and self.expires_at <= self.granted_at:
            raise ValueError("grant expires before it is granted")
        return self


class HumanDecision(FactoryModel):
    item: Identifier
    description: NonEmptyStr
    owner_role: Role
    status: Literal["pending", "decided"]
    decided_by: NonEmptyStr | None = None
    decided_at: UtcDateTime | None = None
    value_ref: NonEmptyStr | None = None

    @model_validator(mode="after")
    def _decided_has_actor(self) -> HumanDecision:
        if self.status == "decided" and not (self.decided_by and self.decided_at):
            raise ValueError("decided items need decided_by and decided_at")
        if self.owner_role == Role.agent:
            raise ValueError("human decisions cannot be owned by the agent")
        return self


class AutonomyContract(FactoryModel):
    schema_version: Literal["factory.contract.autonomy/v1"]
    case: CaseId
    owner: Owner
    standing_grants: list[Grant]
    human_decisions: list[HumanDecision]
    pre_authorized: list[Literal["stop", "rollback"]] = ["stop", "rollback"]
    allowed_egress_domains: list[NonEmptyStr] = []
    protected_paths: list[RelPath] = []
    stop_conditions: Annotated[list[NonEmptyStr], Field(min_length=1)]


CONTRACT_MODELS: dict[str, type[FactoryModel]] = {
    "business": BusinessContract,
    "data": DataContract,
    "experiment": ExperimentContract,
    "evaluation": EvaluationContract,
    "deployment": DeploymentContract,
    "autonomy": AutonomyContract,
}

CONTRACT_V2_MODELS: dict[str, type[FactoryModel]] = {"experiment_v2": ExperimentContractV2}
"""Versions added in M7 (C03). Kept apart from CONTRACT_MODELS, which is the v1 set of six."""
