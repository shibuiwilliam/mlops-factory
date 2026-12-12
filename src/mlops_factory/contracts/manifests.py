"""Manifests and events (C01). docs/design/05-contracts-evidence.md.

Reference direction is fixed so digests cannot be circular:
DataManifest <- TrialSpec/RunRecord <- CandidateManifest <- EvaluationReport
<- ReleasePermit <- ReleaseManifest <- PredictionEvent <- FeedbackEvent.
No document stores its own digest.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field, StringConstraints, field_validator, model_validator

from mlops_factory.contracts.base import (
    Digest,
    FactoryModel,
    Identifier,
    NonEmptyStr,
    NonNegFloat,
    NonNegInt,
    OpenCaseId,
    PosInt,
    RecordCaseId,
    RelPath,
    Role,
    UtcDateTime,
)
from mlops_factory.contracts.contracts import ColumnSpec, TimeSemantics

Scalar = int | float | str | bool | None


class FileEntry(FactoryModel):
    path: RelPath
    digest: Digest
    bytes: NonNegInt


class SourceRef(FactoryModel):
    url: NonEmptyStr
    license: NonEmptyStr
    publisher: NonEmptyStr
    retrieved_at: UtcDateTime | None = None
    generator: NonEmptyStr | None = None


class Exclusion(FactoryModel):
    reason: Identifier
    count: NonNegInt
    detail: NonEmptyStr | None = None


class TransformRef(FactoryModel):
    name: Identifier
    version: NonEmptyStr
    code_digest: Digest
    params_digest: Digest


class DataManifest(FactoryModel):
    schema_version: Literal["factory.manifest.data/v1"]
    asset_id: Identifier
    kind: Literal["raw", "derived", "split", "labels_original", "labels_review", "fixture", "synthetic"]
    case: RecordCaseId | None = None
    source: SourceRef
    files: Annotated[list[FileEntry], Field(min_length=1)]
    columns: list[ColumnSpec] | None = None
    row_id: NonEmptyStr | None = None
    row_count: NonNegInt | None = None
    split_counts: dict[str, NonNegInt] | None = None
    time_semantics: TimeSemantics | None = None
    transforms: list[TransformRef] = []
    exclusions: list[Exclusion] = []
    parents: list[Digest] = []
    created_at: UtcDateTime
    notes: list[NonEmptyStr] = []


class Hypothesis(FactoryModel):
    claim: NonEmptyStr
    mechanism: NonEmptyStr
    falsify_if: NonEmptyStr
    expected_failure: NonEmptyStr | None = None


class TrialInputs(FactoryModel):
    contract_digests: dict[Literal["business", "data", "experiment"], Digest]
    source_digest: Digest
    data_manifest: Digest
    split_manifest: Digest


class TrialSpec(FactoryModel):
    schema_version: Literal["factory.trial/v1"]
    trial_key: Identifier
    request_id: Identifier
    case: RecordCaseId
    hypothesis: Hypothesis
    baseline_ref: NonEmptyStr
    change: NonEmptyStr
    model_id: Identifier
    config: dict[Identifier, Scalar]
    seed: NonNegInt
    device: Literal["cpu", "mps"]
    profile: Literal["lite", "standard", "extended"]
    inputs: TrialInputs
    budget_reservation_id: Identifier


class TrialTuning(FactoryModel):
    """Where a trial sits in a parameter search (trial.v2, ADR-0069).

    The sampler seed is the study's; the training seed stays the trial's `seed`. `parallelism` is
    recorded so that a non-sequential study never claims a reproducible trial sequence.
    """

    study_id: Identifier
    trial_number: NonNegInt
    sampler: Literal["tpe"]
    seed: NonNegInt
    direction: Literal["maximize", "minimize"]
    parallelism: PosInt


class TrialSpecV2(FactoryModel):
    """trial.v1 plus `tuning`. A separate class (not a subclass) so a v1 reader never accepts it."""

    schema_version: Literal["factory.trial/v2"]
    trial_key: Identifier
    request_id: Identifier
    case: RecordCaseId
    hypothesis: Hypothesis
    baseline_ref: NonEmptyStr
    change: NonEmptyStr
    model_id: Identifier
    config: dict[Identifier, Scalar]
    seed: NonNegInt
    device: Literal["cpu", "mps"]
    profile: Literal["lite", "standard", "extended"]
    inputs: TrialInputs
    budget_reservation_id: Identifier
    tuning: TrialTuning


class Resources(FactoryModel):
    wall_seconds: NonNegFloat
    cpu_seconds: NonNegFloat | None = None
    peak_rss_mib: NonNegFloat | None = None
    disk_bytes: NonNegInt | None = None


FailureClass = Literal[
    "spec_unclear",
    "data_violation",
    "implementation_bug",
    "dependency_environment",
    "compute_resource",
    "device_error",
    "no_statistical_improvement",
    "policy_denied",
    "timeout",
    "cancelled",
    "infrastructure_transient",
    "lost",
]


class RunRecord(FactoryModel):
    schema_version: Literal["factory.run/v1"]
    trial_key: Identifier
    job_id: Identifier
    attempt: PosInt
    state: Literal["succeeded", "failed", "cancelled", "lost"]
    device: Literal["cpu", "mps"]
    started_at: UtcDateTime
    ended_at: UtcDateTime
    resources: Resources
    llm_usd_estimated: NonNegFloat | None = None
    failure_class: FailureClass | None = None
    mlflow_run_id: NonEmptyStr | None = None
    cache_hit: bool = False
    outputs: list[FileEntry] = []

    @model_validator(mode="after")
    def _failure_consistency(self) -> RunRecord:
        if self.state == "succeeded" and self.failure_class is not None:
            raise ValueError("succeeded run cannot carry a failure class")
        if self.state != "succeeded" and self.failure_class is None:
            raise ValueError("non-successful run needs a failure class")
        if self.ended_at < self.started_at:
            raise ValueError("run ends before it starts")
        return self


class ModelArtifact(FactoryModel):
    path: RelPath
    digest: Digest
    loader: Literal["skops", "safetensors", "npz", "json"]
    trusted_types: list[NonEmptyStr] = []


class ModelArtifactV2(FactoryModel):
    """A bundled file of candidate.v2: `ModelArtifact` plus the native booster loaders (M02).

    `xgboost_ubj` is an XGBoost UBJSON file (`.ubj`) and `lightgbm_text` a LightGBM text model (`.txt`),
    both checked by `mlops_factory.tabular` (native formats only, never pickle). A separate class, not a
    widened `ModelArtifact`: the v1 schema and every v1 digest stay byte-identical."""

    path: RelPath
    digest: Digest
    loader: Literal["skops", "safetensors", "npz", "json", "xgboost_ubj", "lightgbm_text"]
    trusted_types: list[NonEmptyStr] = []


class RunRef(FactoryModel):
    job_id: Identifier
    trial_key: Identifier
    mlflow_run_id: NonEmptyStr
    mlflow_model_name: NonEmptyStr | None = None
    mlflow_model_version: PosInt | None = None


class EnvironmentRef(FactoryModel):
    python: NonEmptyStr
    platform: NonEmptyStr
    machine: NonEmptyStr
    device: Literal["cpu", "mps"]
    packages: dict[NonEmptyStr, NonEmptyStr] = {}


class CandidateManifest(FactoryModel):
    schema_version: Literal["factory.candidate/v1"]
    case: RecordCaseId
    model_id: Identifier
    source_snapshot: Digest
    git_head: NonEmptyStr | None
    uv_lock: Digest
    dvc_lock: Digest | None
    contracts: dict[Literal["business", "data", "experiment"], Digest]
    data_manifest: Digest
    split_manifest: Digest
    transforms: list[TransformRef]
    artifacts: Annotated[list[ModelArtifact], Field(min_length=1)]
    input_schema: Digest
    output_schema: Digest
    run: RunRef
    environment: EnvironmentRef
    inference_config: dict[Identifier, Scalar]
    seed: NonNegInt
    created_at: UtcDateTime


# --- candidate.v2 (C03, ADR-0067/0068/0070). A new version next to v1: v1 is unchanged and keeps
# verifying (M5's 12 candidates). v2 drops `dvc_lock` (the pipeline is no longer DVC) and records
# the inference backend and the pipeline provenance.

BackendKind = Literal["legacy", "sklearn", "xgboost", "lightgbm", "onnxruntime", "torch", "numpy"]
BackendFormat = Literal["legacy", "skops", "ubjson", "json", "lightgbm_text", "onnx", "safetensors", "npz"]
BACKEND_FORMATS: dict[str, frozenset[str]] = {
    # `legacy` is the load path of the M5 candidates (per-case predictor, skops/safetensors/npz/json)
    "legacy": frozenset({"legacy"}),
    "sklearn": frozenset({"skops"}),
    "xgboost": frozenset({"ubjson", "json"}),  # native Booster files, never pickle
    "lightgbm": frozenset({"lightgbm_text"}),
    "onnxruntime": frozenset({"onnx"}),
    "torch": frozenset({"safetensors"}),
    "numpy": frozenset({"npz"}),
}


class InferenceBackend(FactoryModel):
    """The library and file format that serve a candidate. A closed set: an unlisted backend (or a
    module path) is refused at parse time, and the loader compares this record with what it loads."""

    kind: BackendKind
    library: NonEmptyStr
    version: NonEmptyStr
    format: BackendFormat

    @model_validator(mode="after")
    def _format_matches_kind(self) -> InferenceBackend:
        if self.format not in BACKEND_FORMATS[self.kind]:
            raise ValueError(f"backend {self.kind!r} does not serve format {self.format!r}")
        return self


class PipelineProvenance(FactoryModel):
    """Where the candidate was produced: one Temporal workflow, its stage cache keys, and the code."""

    engine: Literal["temporal"]
    workflow_id: Identifier
    stage_cache_keys: Annotated[dict[Identifier, Digest], Field(min_length=1)]
    code_digest: Digest


class CandidateTuningRef(FactoryModel):
    """The study (a document identified by its digest) and trial the candidate was chosen from."""

    study_digest: Digest
    trial_number: NonNegInt


class CandidateManifestV2(FactoryModel):
    schema_version: Literal["factory.candidate/v2"]
    case: RecordCaseId
    model_id: Identifier
    source_snapshot: Digest
    git_head: NonEmptyStr | None
    uv_lock: Digest
    contracts: dict[Literal["business", "data", "experiment"], Digest]
    data_manifest: Digest
    split_manifest: Digest
    transforms: list[TransformRef]
    artifacts: Annotated[list[ModelArtifactV2], Field(min_length=1)]
    input_schema: Digest
    output_schema: Digest
    run: RunRef
    environment: EnvironmentRef
    inference_config: dict[Identifier, Scalar]
    inference_backend: InferenceBackend
    pipeline: PipelineProvenance
    tuning: CandidateTuningRef | None = None
    seed: NonNegInt
    created_at: UtcDateTime

    @model_validator(mode="before")
    @classmethod
    def _no_dvc_lock(cls, data: Any) -> Any:
        # an explicit reason beats "extra inputs are not permitted": a v2 candidate comes from a
        # Temporal workflow, so a DVC lock digest would contradict `pipeline.engine`
        if isinstance(data, dict) and "dvc_lock" in data:
            raise ValueError("dvc_lock contradicts pipeline.engine 'temporal': candidate.v2 has no dvc_lock")
        return data


# --- candidate.v3 (V08, M17, ADR-0079, design 19 §4 and §7). A new version next to v1 and v2, which are
# unchanged. v3 is candidate.v2 with:
# - `case` an open id (`OpenCaseId`) instead of the closed six-case enumeration, so a case added later
#   (V10) is expressible without editing an enumeration;
# - `environment.device` widened to `cpu | mps | cuda` (`EnvironmentRefV3`);
# - `execution`: where the candidate was produced (`local | container | remote`, os, arch, the container
#   image pinned by its digest, the remote endpoint by id), checked against the recorded environment;
# - `plugins`: the id, kind and distribution digest of every plugin the candidate depends on (the source
#   snapshot does not cover site-packages, design 19 §4). Required, so "no plugin" is stated, not implied.
# The types live in this module, not in a new one: the case packages pin the contracts modules their
# predictors import (a new module would change the pinned import closure).

DeviceKind = Literal["cpu", "mps", "cuda"]
ExecutionKind = Literal["local", "container", "remote"]
TargetOS = Literal["darwin", "linux"]
TargetArch = Literal["arm64", "x86_64"]
# `platform.machine()` spellings of each architecture (macOS says arm64, Linux aarch64; amd64 is x86_64)
MACHINE_ARCH: dict[str, str] = {"arm64": "arm64", "aarch64": "arm64", "x86_64": "x86_64", "amd64": "x86_64"}
# A plugin id and kind, mirrored from `mlops_factory.plugins.manifest` (`PluginId`, `PluginKind`): the
# contracts package is the kernel layer and may not import plugins. A test compares the two.
PLUGIN_ID_PATTERN = r"^[a-z][a-z0-9-]{1,62}[a-z0-9]$"
PluginIdRef = Annotated[str, StringConstraints(pattern=PLUGIN_ID_PATTERN)]
PluginKindRef = Literal["backend", "case", "storage", "compute", "agent"]
# An OCI image name with an optional registry host[:port] and tag, without a digest: the digest is the
# separate `ContainerImage.digest`, so the two can never disagree inside one string.
IMAGE_REF_PATTERN = (
    r"^[a-z0-9][a-z0-9._-]*(?::[0-9]{1,5})?(?:/[a-z0-9][a-z0-9._-]*)*(?::[A-Za-z0-9_][A-Za-z0-9_.-]{0,127})?$"
)
ImageRef = Annotated[str, StringConstraints(pattern=IMAGE_REF_PATTERN, max_length=255)]
# A remote endpoint is a name the operator configures, never an address or a credential: no ':', '.', '/',
# '@' (so `host:port`, `user:secret`, an IP address or a URL cannot be written into a digested candidate).
ENDPOINT_ID_PATTERN = r"^[a-z][a-z0-9-]{1,62}[a-z0-9]$"
EndpointId = Annotated[str, StringConstraints(pattern=ENDPOINT_ID_PATTERN)]


class ContainerImage(FactoryModel):
    """A container image, pinned by its content digest (the tag in `ref` is informative only)."""

    ref: ImageRef
    digest: Digest


class ExecutionTarget(FactoryModel):
    """Where the run that produced the candidate executed (V09 container, V12 remote).

    - `local`: this machine's interpreter; no image, no endpoint.
    - `container`: a Linux container; the image is required and pinned by digest; no endpoint.
    - `remote`: a remote compute endpoint, named by an id (`ENDPOINT_ID_PATTERN`: never an address, a URL
      or a credential); the image is optional.
    """

    kind: ExecutionKind
    os: TargetOS
    arch: TargetArch
    image: ContainerImage | None = None
    endpoint_id: EndpointId | None = None

    @model_validator(mode="after")
    def _kind_fields(self) -> ExecutionTarget:
        if self.kind == "local" and (self.image is not None or self.endpoint_id is not None):
            raise ValueError("a local execution target has no image and no endpoint_id")
        if self.kind == "container":
            if self.image is None:
                raise ValueError("a container execution target needs image (ref and digest)")
            if self.endpoint_id is not None:
                raise ValueError("a container execution target has no endpoint_id")
            if self.os != "linux":
                raise ValueError("a container execution target runs linux")
        if self.kind == "remote" and self.endpoint_id is None:
            raise ValueError("a remote execution target needs endpoint_id")
        return self


class EnvironmentRefV3(FactoryModel):
    """`EnvironmentRef` with the device widened to cuda. A separate class: v1's schema bytes are pinned."""

    python: NonEmptyStr
    platform: NonEmptyStr
    machine: NonEmptyStr
    device: DeviceKind
    packages: dict[NonEmptyStr, NonEmptyStr] = {}


class PluginRef(FactoryModel):
    """A plugin the candidate uses: id, kind and distribution digest (`factory.plugin-distribution/v1`)."""

    id: PluginIdRef
    kind: PluginKindRef
    distribution_digest: Digest


def platform_os(platform: str) -> str | None:
    """The OS family of a `platform.platform()` string (`macOS-…`/`Darwin-…` or `Linux-…`), else None."""
    head = platform.strip().casefold()
    if head.startswith(("macos", "darwin")):
        return "darwin"
    if head.startswith("linux"):
        return "linux"
    return None


class CandidateManifestV3(FactoryModel):
    """candidate.v3 (V08). The model is the validator; the exported JSON Schema is documentation and is
    weaker: it carries the field types and patterns but not the cross-field rules (a container without an
    image, `mps` on linux, an environment that contradicts the execution target, duplicate plugin ids, a
    reserved case id are refused by the model only)."""

    schema_version: Literal["factory.candidate/v3"]
    case: OpenCaseId
    model_id: Identifier
    source_snapshot: Digest
    git_head: NonEmptyStr | None
    uv_lock: Digest
    contracts: dict[Literal["business", "data", "experiment"], Digest]
    data_manifest: Digest
    split_manifest: Digest
    transforms: list[TransformRef]
    artifacts: Annotated[list[ModelArtifactV2], Field(min_length=1)]
    input_schema: Digest
    output_schema: Digest
    run: RunRef
    environment: EnvironmentRefV3
    execution: ExecutionTarget
    plugins: list[PluginRef]
    inference_config: dict[Identifier, Scalar]
    inference_backend: InferenceBackend
    pipeline: PipelineProvenance
    tuning: CandidateTuningRef | None = None
    seed: NonNegInt
    created_at: UtcDateTime

    @model_validator(mode="before")
    @classmethod
    def _no_dvc_lock(cls, data: Any) -> Any:
        if isinstance(data, dict) and "dvc_lock" in data:
            raise ValueError("dvc_lock contradicts pipeline.engine 'temporal': candidate.v3 has no dvc_lock")
        return data

    @field_validator("plugins")
    @classmethod
    def _plugins_unique_sorted(cls, plugins: list[PluginRef]) -> list[PluginRef]:
        # one entry per id (an id with two digests is a contradiction), kept in id order so the digest of
        # the document does not depend on the order the writer listed them in
        ids = [p.id for p in plugins]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"plugin ids must be unique: {dupes}")
        return sorted(plugins, key=lambda p: p.id)

    @model_validator(mode="after")
    def _environment_matches_execution(self) -> CandidateManifestV3:
        env, target = self.environment, self.execution
        arch = MACHINE_ARCH.get(env.machine.casefold())
        if arch is None:
            raise ValueError(f"environment.machine {env.machine!r} is not a known architecture")
        if arch != target.arch:
            raise ValueError(
                f"environment.machine {env.machine!r} contradicts execution.arch {target.arch!r}"
            )
        os_family = platform_os(env.platform)
        if os_family != target.os:
            raise ValueError(f"environment.platform {env.platform!r} contradicts execution.os {target.os!r}")
        if env.device == "mps" and target.os != "darwin":
            raise ValueError("device 'mps' needs execution.os 'darwin'")
        if env.device == "cuda" and target.os != "linux":
            raise ValueError("device 'cuda' needs execution.os 'linux'")
        return self


class MetricResult(FactoryModel):
    name: Identifier
    value: float | None
    ci_low: float | None = None
    ci_high: float | None = None
    n: NonNegInt


class SliceResult(FactoryModel):
    name: Identifier
    metrics: list[MetricResult]
    verdict: Literal["pass", "fail", "inconclusive"]


class EvaluationReport(FactoryModel):
    schema_version: Literal["factory.evaluation/v1"]
    candidate: Digest
    evaluation_contract: Digest
    evaluator: Digest
    data_manifest: Digest
    predictions: Digest
    baseline_candidate: Digest | None
    metrics: list[MetricResult]
    slices: list[SliceResult] = []
    verdict: Literal["pass", "fail", "inconclusive"]
    reasons: Annotated[list[NonEmptyStr], Field(min_length=1)]
    isolation: Literal["native_logical", "isolated_vm"]
    created_at: UtcDateTime


class Approver(FactoryModel):
    actor_id: Identifier
    role: Role

    @model_validator(mode="after")
    def _human(self) -> Approver:
        if self.role in (Role.agent, Role.service):
            raise ValueError("release permits must be approved by a human role")
        return self


class ReleaseTarget(FactoryModel):
    case: RecordCaseId
    environment: Literal["local"] = "local"


class ReleasePermit(FactoryModel):
    schema_version: Literal["factory.permit/v1"]
    permit_id: Identifier
    candidate: Digest
    evaluation_report: Digest
    target: ReleaseTarget
    expected_current_release: Identifier | None
    approved_by: Approver
    issued_at: UtcDateTime
    expires_at: UtcDateTime

    @model_validator(mode="after")
    def _window(self) -> ReleasePermit:
        if self.expires_at <= self.issued_at:
            raise ValueError("permit expires before issue")
        return self


class ModelRef(FactoryModel):
    name: NonEmptyStr
    version: PosInt
    artifact_digest: Digest


class ReleaseManifest(FactoryModel):
    schema_version: Literal["factory.release/v1"]
    release_id: Identifier
    case: RecordCaseId
    model: ModelRef
    candidate: Digest
    permit: Digest
    preprocess: Digest
    config: Digest
    slot: Literal["blue", "green"]
    route_generation: NonNegInt
    recovery_release: Identifier | None
    created_at: UtcDateTime


class Assignment(FactoryModel):
    experiment_id: Identifier | None = None
    subject_id: NonEmptyStr | None = None
    arm: Identifier | None = None
    probability: float | None = None


class InputRef(FactoryModel):
    uri: NonEmptyStr
    digest: Digest


class PredictionEvent(FactoryModel):
    schema_version: Literal["factory.prediction/v1"]
    prediction_id: Identifier
    request_id: Identifier
    idempotency_key: NonEmptyStr
    case: RecordCaseId
    release_id: Identifier
    candidate: Digest
    model: ModelRef
    route_generation: NonNegInt
    assignment: Assignment = Assignment()
    input_ref: InputRef
    feature_summary: dict[Identifier, Scalar] = {}
    output: dict[Identifier, Any]
    latency_ms: NonNegFloat
    status: Literal["ok", "error", "rejected"]
    event_at: UtcDateTime
    recorded_at: UtcDateTime


class FeedbackEvent(FactoryModel):
    schema_version: Literal["factory.feedback/v1"]
    feedback_id: Identifier
    prediction_id: Identifier
    label: Scalar
    source: Literal["original", "synthetic_truth", "review", "human"]
    observed_at: UtcDateTime
    recorded_at: UtcDateTime
    reviewer: Identifier | None = None
    reviewer_role: Role | None = None
    version: PosInt
    corrects: Identifier | None = None
    maturity: Literal["immature", "mature"]

    @model_validator(mode="after")
    def _consistency(self) -> FeedbackEvent:
        if self.recorded_at < self.observed_at:
            raise ValueError("feedback recorded before it was observed")
        if self.source in ("review", "human") and not self.reviewer:
            raise ValueError("review feedback needs a reviewer")
        if self.version > 1 and self.corrects is None:
            raise ValueError("a corrected label (version>1) must reference what it corrects")
        return self


MANIFEST_MODELS: dict[str, type[FactoryModel]] = {
    "data_manifest": DataManifest,
    "trial_spec": TrialSpec,
    "run_record": RunRecord,
    "candidate_manifest": CandidateManifest,
    "evaluation_report": EvaluationReport,
    "release_permit": ReleasePermit,
    "release_manifest": ReleaseManifest,
    "prediction_event": PredictionEvent,
    "feedback_event": FeedbackEvent,
}

MANIFEST_V2_MODELS: dict[str, type[FactoryModel]] = {
    "trial_spec_v2": TrialSpecV2,
    "candidate_manifest_v2": CandidateManifestV2,
}
"""Versions added in M7 (C03). Kept apart from MANIFEST_MODELS, which is the v1 set."""

MANIFEST_V3_MODELS: dict[str, type[FactoryModel]] = {
    "candidate_manifest_v3": CandidateManifestV3,
}
"""Versions added in M17 (V08). Kept apart from the v1 and the M7 sets."""
