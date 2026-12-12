"""Freeze one succeeded run into an immutable candidate bundle (R02).

A candidate binds the model and fitted-transformer files of one run to everything needed to
reproduce or audit it: source snapshot, uv.lock and dvc.lock digests, contract digests, the
data and split manifests, transforms, input/output schemas, the run (with the numeric model
registry version, never an alias), the environment, the seed and the inference config.

Bundle layout in the object store (`.factory/objects/sha256/...`, ADR-0013):

    candidate.json        canonical JSON of the CandidateManifest  sha256 == candidate digest
    schema/input.json     canonical JSON of the input schema       == manifest.input_schema
    schema/output.json    canonical JSON of the output schema      == manifest.output_schema
    source/snapshot.json  {"schema_version", "files"} of the source == manifest.source_snapshot
    artifacts/<path>      model and fitted-transformer files       == artifact.digest

Every member digest is determined by the manifest, and so is the object digest
(`bundle_object_digest`): the bundle is found from the candidate digest alone, and nothing in
the manifest refers to the bundle (no circular digest). Evaluation reports and release
permits are later, separate documents that reference the candidate digest
(`attach_evidence`). The candidate's `created_at` is the end of the producing run, so
freezing identical content again yields the same digest; existing objects and documents are
verified, never overwritten.

Refusals (`FreezeRefused.reason`): a run that is not succeeded/FINISHED or not tracked, a
missing or unrecorded artifact, any digest mismatch (artifact, recorded output, source,
data files, existing object), a loader outside skops|safetensors|npz|json, a file type that
does not match its loader or could carry pickle, an skops type outside the approved
allowlist, or tracking that cannot be reached to check the run.

`pipeline_provenance(root, case)` (J04) reads the v2 provenance from facts (stage-cache records and the
ledger's workflow events); the Temporal runner (`pipelines/runner.py`) is what produced them.

candidate.v2 (M02, ADR-0067/0070). `FreezeInputs.v2` (a `V2Inputs`) selects it; without it the code
path is the v1 one and its bytes are unchanged. A v2 candidate records the inference backend exactly as
the backend's own `BackendInfo` reports it (kind, library, version, format) and the pipeline provenance
(`PipelineProvenance`: workflow id, stage cache keys, code digest, written by the J04 workflow; this
module never invents them: a v2 freeze without a provenance object is refused, `provenance_missing`).
Booster files (`xgboost_ubj` `.ubj`, `lightgbm_text` `.txt`) are accepted only for v2, only after the
M01 native-format validation (`tabular/formats.py` `read_verified`, loaded on its own so that verifying
never imports a booster), and only when the artifact loader agrees with the backend record. v2 has no
`dvc_lock`. Verification of a v2 candidate (`verify_candidate_any`, `require_intact_any`) re-checks the
same things; `verify_candidate`, `require_intact` and `load_candidate` stay v1-only and unchanged (a v1
reader refuses v2, ADR-0067).
"""

from __future__ import annotations

import platform
import shutil
import uuid
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path, PurePosixPath
from typing import Any, cast

from pydantic import ValidationError

from mlops_factory.backends.registry import BackendInfo
from mlops_factory.canonical import (
    CanonicalError,
    canonical_bytes,
    digest_bytes,
    digest_file,
    digest_json,
    loads_strict,
)
from mlops_factory.contracts.base import FactoryModel
from mlops_factory.contracts.manifests import (
    BACKEND_FORMATS,
    CandidateManifest,
    CandidateManifestV2,
    CandidateTuningRef,
    DataManifest,
    EnvironmentRef,
    EvaluationReport,
    FeedbackEvent,
    FileEntry,
    InferenceBackend,
    ModelArtifact,
    ModelArtifactV2,
    PipelineProvenance,
    PredictionEvent,
    ReleaseManifest,
    ReleasePermit,
    RunRecord,
    RunRef,
    Scalar,
    TransformRef,
    TrialSpec,
)
from mlops_factory.interfaces.tracking import TrackingStore, TrackingUnavailable
from mlops_factory.lineage.docs import (
    DataCheck,
    DocStore,
    LineageError,
    ManifestIndex,
    data_ancestry,
    doc_bytes,
    verify_data_manifest,
)
from mlops_factory.objects import ObjectError, object_dir, put, verify
from mlops_factory.paths import FactoryPaths
from mlops_factory.snapshot import SCHEMA_VERSION as SNAPSHOT_SCHEMA

BUNDLE_META: dict[str, object] = {"kind": "candidate_bundle", "layout": "factory.candidate-bundle/v1"}
LOADER_SUFFIX = {"skops": ".skops", "safetensors": ".safetensors", "npz": ".npz", "json": ".json"}
# loaders only a candidate.v2 may carry: native booster files (M01 formats), never pickle
BOOSTER_LOADER_SUFFIX = {"xgboost_ubj": ".ubj", "lightgbm_text": ".txt"}
# booster loader -> the backend kind and the backend formats that serve it
BOOSTER_LOADER_BACKEND = {
    "xgboost_ubj": ("xgboost", "ubjson"),
    "lightgbm_text": ("lightgbm", "lightgbm_text"),
}
Candidate = CandidateManifest | CandidateManifestV2
# Never accepted inside a bundle, whatever loader is claimed (pickle-capable or executable).
FORBIDDEN_SUFFIXES = (
    ".pkl",
    ".pickle",
    ".joblib",
    ".dill",
    ".pt",
    ".pth",
    ".bin",
    ".ckpt",
    ".h5",
    ".msgpack",
    ".onnx",
    ".ot",
    ".py",
    ".pyc",
    ".so",
    ".dylib",
)
# skops types refused even if a caller allowlists them (code execution / IO / reflection).
DENIED_TYPE_PREFIXES = (
    "builtins.eval",
    "builtins.exec",
    "builtins.compile",
    "builtins.open",
    "builtins.getattr",
    "builtins.setattr",
    "builtins.__import__",
    "os.",
    "posix.",
    "nt.",
    "sys.",
    "subprocess.",
    "importlib.",
    "pickle.",
    "_pickle.",
    "marshal.",
    "shutil.",
    "socket.",
    "runpy.",
    "code.",
    "ctypes.",
    "functools.partial",
    "operator.attrgetter",
    "operator.methodcaller",
    "joblib.",
    "cloudpickle.",
    "dill.",
)
TRIAL_TAG = "factory.trial_key"
KEY_PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "skops", "safetensors", "torch")
KEY_PACKAGES_V2 = (*KEY_PACKAGES, "xgboost", "lightgbm")  # v1 environments keep their exact old content
SPLIT_KINDS = ("split", "derived")


class FreezeRefused(LineageError):
    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"freeze refused ({reason}): {detail}")
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class ArtifactInput:
    """One file of the run to bundle.

    `output` is the path of a RunRecord.outputs entry (relative to `.factory`); `name` is the
    path inside the bundle's `artifacts/` directory. For skops, `trusted_types` is the
    allowlist approved for this model family; freeze records the types actually present.
    """

    output: str
    name: str
    loader: str
    trusted_types: tuple[str, ...] = ()


@dataclass(frozen=True)
class V2Inputs:
    """What a candidate.v2 adds to a freeze (M02). Giving it to `FreezeInputs.v2` selects candidate.v2.

    `backend` is the `BackendInfo` of the inference backend itself (its own `.info`), never a hand-written
    record. `pipeline` is the provenance of the workflow that produced the run (workflow id, stage cache
    keys, code digest: the J04 workflow fills it). `None` is refused (`provenance_missing`): this module
    does not invent workflow ids. `tuning` is the study/trial the candidate was chosen from, if any."""

    backend: BackendInfo
    pipeline: PipelineProvenance | None
    tuning: CandidateTuningRef | None = None


@dataclass(frozen=True)
class FreezeInputs:
    trial: TrialSpec
    run: RunRecord
    artifacts: tuple[ArtifactInput, ...]
    input_schema: Mapping[str, Any]
    output_schema: Mapping[str, Any]
    inference_config: Mapping[str, Scalar]
    source: Mapping[str, Any]  # a source snapshot document (snapshot.take_snapshot(root).as_dict())
    transforms: tuple[TransformRef, ...] = ()
    model_name: str | None = None
    model_version: int | None = None  # numeric registry version; aliases are resolved before freeze
    environment: EnvironmentRef | None = None
    v2: V2Inputs | None = None  # None: a candidate.v1 (the M5 path, unchanged)


@dataclass(frozen=True)
class FrozenCandidate:
    digest: str
    object_digest: str
    manifest: Candidate
    created: bool  # False when identical content had already been frozen
    data_checks: tuple[DataCheck, ...]
    lineage_events: int  # OpenLineage events appended by this call


@dataclass(frozen=True)
class CandidateCheck:
    digest: str
    object_digest: str | None
    problems: tuple[str, ...]
    data_checks: tuple[DataCheck, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.problems


# ----------------------------------------------------------------------------- bundle layout


def bundle_members(man: Candidate) -> dict[str, str]:
    members = {
        "candidate.json": man.content_digest(),
        "schema/input.json": man.input_schema,
        "schema/output.json": man.output_schema,
        "source/snapshot.json": man.source_snapshot,
    }
    for a in man.artifacts:
        members[f"artifacts/{a.path}"] = a.digest
    return members


def bundle_object_digest(man: Candidate) -> str:
    """The object-store digest of a candidate's bundle, computed from the manifest alone."""
    return digest_json({"files": bundle_members(man), "meta": BUNDLE_META})


def current_environment(device: str, key_packages: Sequence[str] = KEY_PACKAGES) -> EnvironmentRef:
    packages = {}
    for name in key_packages:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return EnvironmentRef(
        python=platform.python_version(),
        platform=platform.platform(),
        machine=platform.machine(),
        device=device,  # ty: ignore[invalid-argument-type]
        packages=packages,
    )


# ----------------------------------------------------------------------------- file checks


def _is_pickle(head: bytes) -> bool:
    return len(head) >= 2 and head[0] == 0x80 and 2 <= head[1] <= 5


def check_artifact_file(path: Path, loader: str, allowlist: Sequence[str] = ()) -> list[str]:
    """Validate a model/transformer file for its loader without unpickling anything.

    Returns the skops types present (recorded as `trusted_types`; empty for other loaders).
    Raises FreezeRefused("disallowed_file" | "untrusted_type").
    """
    name = path.name
    with path.open("rb") as fh:
        head = fh.read(16)
    if _is_pickle(head):
        raise FreezeRefused("disallowed_file", f"{name}: pickle stream")
    if loader == "json":
        try:
            loads_strict(path.read_text(encoding="utf-8"))
        except (CanonicalError, ValueError) as exc:
            raise FreezeRefused("disallowed_file", f"{name}: not strict JSON ({exc})") from exc
        return []
    if loader in BOOSTER_LOADER_SUFFIX:
        return _check_booster_file(path, loader)
    if loader == "npz":
        import numpy as np

        if not zipfile.is_zipfile(path):
            raise FreezeRefused("disallowed_file", f"{name}: not an npz archive")
        try:
            with np.load(path, allow_pickle=False) as z:
                for key in z.files:
                    if z[key].dtype.hasobject:
                        raise FreezeRefused("disallowed_file", f"{name}: object array {key!r}")
        except (ValueError, OSError, zipfile.BadZipFile) as exc:
            raise FreezeRefused("disallowed_file", f"{name}: needs pickle or is corrupt ({exc})") from exc
        return []
    if loader == "safetensors":
        from safetensors import SafetensorError, safe_open

        try:
            with safe_open(str(path), framework="numpy") as f:
                for key in f.keys():  # noqa: SIM118 - safe_open is not a mapping
                    f.get_tensor(key)
        except (SafetensorError, ValueError, OSError) as exc:
            raise FreezeRefused("disallowed_file", f"{name}: invalid safetensors ({exc})") from exc
        return []
    if loader == "skops":
        from mlops_factory.skops_io import skops_io

        sio = skops_io()

        if not zipfile.is_zipfile(path):
            raise FreezeRefused("disallowed_file", f"{name}: not a skops archive")
        try:
            present: list[str] = sorted(set(sio.get_untrusted_types(file=path)))
        except (ValueError, KeyError, OSError, zipfile.BadZipFile) as exc:
            raise FreezeRefused("disallowed_file", f"{name}: unreadable skops archive ({exc})") from exc
        denied = [t for t in present if t.startswith(DENIED_TYPE_PREFIXES)]
        if denied:
            raise FreezeRefused("untrusted_type", f"{name}: denied types {denied}")
        outside = [t for t in present if t not in set(allowlist)]
        if outside:
            raise FreezeRefused("untrusted_type", f"{name}: types outside the approved allowlist {outside}")
        try:
            sio.load(path, trusted=present)
        except (ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
            raise FreezeRefused("disallowed_file", f"{name}: skops load failed ({exc})") from exc
        return present
    raise FreezeRefused("disallowed_loader", f"{name}: loader {loader!r}")


_NATIVE_FORMATS: Any = None
_NATIVE_FORMATS_NAME = "mlops_factory._native_formats"


def _native_formats() -> Any:
    """`tabular/formats.py` loaded on its own, by file path.

    Verifying a candidate must not import xgboost or lightgbm, nor install the guard that refuses torch
    afterwards (importing anything under `mlops_factory.tabular` runs the package `__init__`, which does
    both). `formats.py` is pure Python (numpy, canonical JSON, `PredictorLoadError`) and has no relative
    imports, so it is loaded as a stand-alone module; the boosters and the guard come only with an actual
    model load or fit (`tabular`, `backends`)."""
    global _NATIVE_FORMATS
    if _NATIVE_FORMATS is None:
        import importlib.util
        import sys

        import mlops_factory

        path = Path(mlops_factory.__file__).resolve().parent / "tabular" / "formats.py"
        spec = importlib.util.spec_from_file_location(_NATIVE_FORMATS_NAME, path)
        if spec is None or spec.loader is None:  # pragma: no cover - the file is part of the package
            raise FreezeRefused("disallowed_file", "the native model format checks are not available")
        module = importlib.util.module_from_spec(spec)
        sys.modules[_NATIVE_FORMATS_NAME] = module  # dataclasses look their module up here
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(_NATIVE_FORMATS_NAME, None)
            raise
        _NATIVE_FORMATS = module
    return _NATIVE_FORMATS


def _check_booster_file(path: Path, loader: str) -> list[str]:
    """A native booster file (M01 formats only: extension, magic bytes, size and structure are checked
    without handing anything to a native parser). No pickle, joblib, zip or legacy binary is accepted."""
    formats = _native_formats()

    name = path.name
    if path.suffix.lower() != BOOSTER_LOADER_SUFFIX[loader]:
        raise FreezeRefused(
            "disallowed_file",
            f"{name}: loader {loader} needs {BOOSTER_LOADER_SUFFIX[loader]} (native format)",
        )
    try:
        verified = formats.read_verified(path)
    except formats.ModelFormatError as exc:
        raise FreezeRefused("disallowed_file", f"{name}: not a native model file [{exc.reason}]") from exc
    # the suffix chose the library (`.ubj` is XGBoost, `.txt` LightGBM), and the loader fixed the suffix above
    assert verified.library == BOOSTER_LOADER_BACKEND[loader][0]
    return []


def _check_names(a: ArtifactInput, *, v2: bool = False) -> str:
    if a.loader in BOOSTER_LOADER_SUFFIX and not v2:
        raise FreezeRefused(
            "disallowed_loader",
            f"{a.name}: loader {a.loader!r} exists only in candidate.v2 (needs `v2` inputs)",
        )
    suffixes = {**LOADER_SUFFIX, **BOOSTER_LOADER_SUFFIX} if v2 else LOADER_SUFFIX
    if a.loader not in suffixes:
        raise FreezeRefused(
            "disallowed_loader", f"{a.name}: loader {a.loader!r} is not one of {sorted(suffixes)}"
        )
    want = suffixes[a.loader]
    for label, value in (("name", a.name), ("output", a.output)):
        p = PurePosixPath(value)
        if not value or p.is_absolute() or ".." in p.parts or "\\" in value:
            raise FreezeRefused("inconsistent_inputs", f"artifact {label} {value!r} is not a relative path")
        suffix = p.suffix.lower()
        if suffix in FORBIDDEN_SUFFIXES:
            raise FreezeRefused("disallowed_file", f"{value}: file type {suffix} is never bundled")
        if suffix != want:
            raise FreezeRefused(
                "disallowed_file", f"{value}: loader {a.loader} needs {want}, got {suffix or 'none'}"
            )
    return want


# ----------------------------------------------------------------------------- checks


def _check_run(trial: TrialSpec, run: RunRecord) -> str:
    if run.state != "succeeded":
        raise FreezeRefused("run_not_succeeded", f"run {run.job_id} is {run.state}")
    if run.trial_key != trial.trial_key:
        raise FreezeRefused("inconsistent_inputs", f"run {run.job_id} belongs to trial {run.trial_key}")
    if run.device != trial.device:
        raise FreezeRefused(
            "inconsistent_inputs",
            f"run device {run.device} != trial device {trial.device} (a new trial is required)",
        )
    if not run.mlflow_run_id:
        raise FreezeRefused("run_not_tracked", f"run {run.job_id} has no MLflow run id")
    return run.mlflow_run_id


def _check_tracking(tracking: TrackingStore, inputs: FreezeInputs, mlflow_run_id: str) -> None:
    try:
        info = tracking.get_run(mlflow_run_id)
    except TrackingUnavailable as exc:
        raise FreezeRefused("tracking_unavailable", f"cannot check run {mlflow_run_id}: {exc}") from exc
    except KeyError as exc:
        raise FreezeRefused("run_not_tracked", f"tracking has no run {mlflow_run_id}") from exc
    if info.status != "FINISHED":
        raise FreezeRefused("run_not_finished", f"tracking run {mlflow_run_id} is {info.status}")
    tag = info.tags.get(TRIAL_TAG)
    if tag is not None and tag != inputs.trial.trial_key:
        raise FreezeRefused("inconsistent_inputs", f"tracking run is tagged with trial {tag}")
    if (inputs.model_name is None) != (inputs.model_version is None):
        raise FreezeRefused("model_version", "model name and numeric version must be given together")
    if inputs.model_name is None:
        return
    version = inputs.model_version
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise FreezeRefused("model_version", f"registry version must be a positive integer, got {version!r}")
    try:
        mv = tracking.get_model_version(inputs.model_name, version)
    except TrackingUnavailable as exc:
        raise FreezeRefused("tracking_unavailable", f"cannot check model version: {exc}") from exc
    except KeyError as exc:
        raise FreezeRefused("model_version", f"{inputs.model_name} version {version} does not exist") from exc
    if mv.run_id != mlflow_run_id:
        raise FreezeRefused(
            "model_version", f"{inputs.model_name} v{version} was produced by run {mv.run_id}"
        )


@dataclass(frozen=True)
class _Source:
    digest: str
    git_head: str | None
    uv_lock: str
    dvc_lock: str | None
    document: dict[str, Any]


def _check_source(trial: TrialSpec, source: Mapping[str, Any]) -> _Source:
    if source.get("schema_version") != SNAPSHOT_SCHEMA or not isinstance(source.get("files"), list):
        raise FreezeRefused("source_mismatch", "source is not a factory source snapshot document")
    document = {"schema_version": SNAPSHOT_SCHEMA, "files": source["files"]}
    digest = digest_json(document)
    if digest != trial.inputs.source_digest:
        raise FreezeRefused(
            "source_mismatch",
            f"source snapshot {digest} differs from the trial's {trial.inputs.source_digest}",
        )
    by_path = {f.get("path"): f.get("sha256") for f in source["files"] if isinstance(f, Mapping)}
    uv_lock = by_path.get("uv.lock")
    if not isinstance(uv_lock, str):
        raise FreezeRefused("source_mismatch", "uv.lock is not part of the source snapshot")
    dvc_lock = by_path.get(f"pipelines/{trial.case}/dvc.lock")
    head = source.get("git_head")
    return _Source(
        digest=digest,
        git_head=head if isinstance(head, str) and head else None,
        uv_lock=uv_lock,
        dvc_lock=dvc_lock if isinstance(dvc_lock, str) else None,
        document=document,
    )


def _check_data(
    paths: FactoryPaths, trial: TrialSpec, index: ManifestIndex, store: DocStore
) -> tuple[list[DataCheck], list[DataManifest]]:
    split = index.get(trial.inputs.split_manifest)
    if split is None:
        raise FreezeRefused("data_integrity", f"split manifest {trial.inputs.split_manifest} not found")
    if split.kind not in SPLIT_KINDS:
        raise FreezeRefused(
            "inconsistent_inputs", f"{split.asset_id} is a {split.kind} manifest, not a split"
        )
    if split.case is not None and split.case != trial.case:
        raise FreezeRefused("inconsistent_inputs", f"split is for case {split.case}, trial for {trial.case}")
    manifests, _other, missing = data_ancestry(trial.inputs.split_manifest, index, store)
    if missing:
        raise FreezeRefused("data_integrity", f"unresolved data lineage {sorted(missing)}")
    if trial.inputs.data_manifest not in {m.content_digest() for m in manifests}:
        raise FreezeRefused(
            "inconsistent_inputs", "the trial's data manifest is not an ancestor of its split"
        )
    checks = [verify_data_manifest(paths, m) for m in manifests]
    problems = [p for c in checks for p in c.problems]
    if problems:
        raise FreezeRefused("data_integrity", "; ".join(problems))
    return checks, manifests


def _check_all_outputs(paths: FactoryPaths, outputs: Mapping[str, FileEntry]) -> None:
    for rel, entry in sorted(outputs.items()):
        p = paths.factory / rel
        if not p.is_file():
            raise FreezeRefused("missing_artifact", f"recorded run output {rel} is missing")
        if digest_file(p) != entry.digest:
            raise FreezeRefused("digest_mismatch", f"recorded run output {rel} changed after the run")


def _backend_problems(kind: str, fmt: str, loaders: Sequence[str]) -> list[str]:
    """How the model artifacts' loaders disagree with a recorded backend (empty: they agree).

    A booster backend (xgboost, lightgbm) needs exactly one artifact with its native loader; a native
    booster artifact needs the backend of its library and format."""
    out: list[str] = []
    boosters = [ld for ld in loaders if ld in BOOSTER_LOADER_SUFFIX]
    for ld in boosters:
        want_kind, want_format = BOOSTER_LOADER_BACKEND[ld]
        if (kind, fmt) != (want_kind, want_format):
            out.append(f"artifact loader {ld} needs backend {want_kind}/{want_format}, recorded {kind}/{fmt}")
    if kind in ("xgboost", "lightgbm") and len(boosters) != 1:
        out.append(f"backend {kind} needs exactly one native booster artifact, found {len(boosters)}")
    return out


def _inference_record(v2: V2Inputs, loaders: Sequence[str]) -> InferenceBackend:
    if not isinstance(v2.backend, BackendInfo):
        raise FreezeRefused(
            "inconsistent_inputs", "the inference backend is the backend's own BackendInfo (its .info)"
        )
    info = v2.backend
    if info.format not in BACKEND_FORMATS.get(info.kind, frozenset()):
        raise FreezeRefused("backend_mismatch", f"backend {info.kind} does not serve format {info.format}")
    problems = _backend_problems(info.kind, info.format, loaders)
    if problems:
        raise FreezeRefused("backend_mismatch", "; ".join(problems))
    try:
        return InferenceBackend(
            kind=info.kind,  # ty: ignore[invalid-argument-type]
            library=info.library,
            version=info.version,
            format=info.format,  # ty: ignore[invalid-argument-type]
        )
    except ValidationError as exc:
        raise FreezeRefused("backend_mismatch", f"inference backend record invalid: {exc}") from exc


def check_v2_inputs(v2: V2Inputs, artifact_loaders: Sequence[str]) -> InferenceBackend:
    """Everything a candidate.v2 freeze refuses before it writes anything: no provenance object, a backend
    that is not the backend's own `BackendInfo`, or a backend record that disagrees with the artifacts'
    loaders, or a tuning reference (`tuning_not_available_until_n02`). Callers that have side effects before
    `freeze` (a model registry entry) call this first. The pipeline provenance is checked against the project
    by the case (`cases/fraud_demo/candidate.check_provenance`); `verify_candidate_any` checks the document
    and bundle only, because the code of a project legitimately moves on after a candidate is frozen.
    Returns the backend record that will be stored."""
    _check_provenance(v2)
    if v2.tuning is not None:
        # A tuning reference is a claim about a study and a trial. The study store that could confirm it
        # (digest and trial number) is wired in by N02, so until then an unverified claim is refused.
        raise FreezeRefused(
            "tuning_not_available_until_n02",
            "a candidate.v2 cannot reference a study and trial yet: the reference cannot be verified",
        )
    return _inference_record(v2, artifact_loaders)


def _check_provenance(v2: V2Inputs) -> PipelineProvenance:
    if not isinstance(v2.pipeline, PipelineProvenance):
        raise FreezeRefused(
            "provenance_missing",
            "a candidate.v2 records the pipeline provenance (workflow id, stage cache keys, code digest) "
            "of the workflow that produced the run; none was given and none is invented here",
        )
    return v2.pipeline


def pipeline_provenance(root: Path, case: str) -> PipelineProvenance:
    """The provenance of the pipeline run that produced the outputs now in `.factory/work/<case>` (J04).

    It is read from facts, never written by hand. Each stage's current stage-cache key is recomputed from
    the project tree, and must equal the key of the stage-cache record the run left (so the outputs are
    intact and nothing they were computed from has changed); the ledger's mirrored `pipeline_workflow`
    events must show a succeeded run of one workflow whose stages recorded exactly those keys. The result
    carries that workflow id, the C03 stage cache keys of the stages and the digest of the pipeline's
    code, the same values `cases/fraud_demo/candidate.check_provenance` recomputes. Refused when any of it
    cannot be shown: `provenance_missing` (no run, no ledger, no matching workflow) or
    `provenance_mismatch` (the project moved on since the run)."""
    import sqlite3

    from mlops_factory.contracts.pipeline_spec import (
        PipelineSpecError,
        digest_path,
        pipeline_code_digest,
        stage_cache_key_from_files,
    )
    from mlops_factory.orchestration.ledger import LedgerNotMigrated, open_readonly, workflow_events
    from mlops_factory.orchestration.spec import load_params_doc, load_spec, normalise_params
    from mlops_factory.orchestration.stagecache import StageCache, StageCacheError
    from mlops_factory.profiles import PROFILES

    paths = FactoryPaths(root)
    try:
        spec = load_spec(root, case)
        params_doc = load_params_doc(root, case)
        cache = StageCache(root, case)
        records = {st.name: cache.read(st.name) for st in spec.stages}
    except (PipelineSpecError, StageCacheError, OSError, ValueError) as exc:
        raise FreezeRefused("provenance_missing", f"cannot read the pipeline of {case}: {exc}") from exc
    absent = sorted(n for n, r in records.items() if r is None)
    if absent:
        raise FreezeRefused(
            "provenance_missing", f"stages {absent} left no stage-cache record: run the pipeline"
        )
    # which profile's thread caps the run had is part of the cache key: find the one the records match
    keys: dict[str, str] | None = None
    for prof in PROFILES.values():
        try:
            cand = {
                st.name: cache.key(spec, st.name, params_doc, threads=dict(prof.thread_env))
                for st in spec.stages
            }
        except PipelineSpecError as exc:
            raise FreezeRefused("provenance_mismatch", f"cannot recompute the stage keys: {exc}") from exc
        if all(records[n] is not None and records[n].key == k for n, k in cand.items()):  # type: ignore[union-attr]  # ty: ignore[missing-union-attribute]
            keys = cand
            break
    if keys is None:
        raise FreezeRefused(
            "provenance_mismatch",
            "the project's code, params or inputs differ from what the last pipeline run used (its stage "
            "cache keys no longer match): run the pipeline again before freezing",
        )
    for st in spec.stages:
        looked = cache.lookup(st.name, keys[st.name], st.outputs)
        if not looked.hit:
            raise FreezeRefused(
                "provenance_mismatch",
                f"stage {st.name}: outputs are not those the run recorded ({looked.reason})",
            )
    try:
        with open_readonly(paths.control_db) as ledger:
            events = workflow_events(cast("Any", ledger))  # a read-only view has the `conn` it uses
    except (sqlite3.Error, LedgerNotMigrated) as exc:
        raise FreezeRefused("provenance_missing", "the ledger has no pipeline workflow events") from exc
    runs: dict[tuple[str, str], dict[str, Any]] = {}
    for ev in events:
        d = ev["detail"]
        if d.get("case") != case:
            continue
        run = runs.setdefault(
            (ev["entity_id"], str(d.get("run_id", ""))), {"stages": {}, "state": None, "seq": 0}
        )
        run["seq"] = ev["seq"]
        if ev["kind"] == "stage_recorded" and d.get("status") in ("ran", "hit"):
            run["stages"][str(d.get("stage"))] = d.get("cache_key")
        if ev["kind"] == "workflow_finished":
            run["state"] = d.get("state")
    matching = [
        (r["seq"], wid)
        for (wid, _run), r in runs.items()
        if r["state"] == "succeeded" and r["stages"] == keys
    ]
    if not matching:
        raise FreezeRefused(
            "provenance_missing",
            "no succeeded pipeline workflow in the ledger recorded these stage cache keys",
        )
    workflow_id = max(matching)[1]
    try:
        code = pipeline_code_digest(
            spec,
            {
                p: digest_path(root, p)
                for p in sorted({p for st in spec.stages for p in spec.code_paths(st.name)})
            },
        )
        base = {
            st.name: stage_cache_key_from_files(
                spec, st.name, root, normalise_params(spec, st.name, params_doc)
            )
            for st in spec.stages
        }
        return PipelineProvenance(
            engine="temporal", workflow_id=workflow_id, stage_cache_keys=base, code_digest=code
        )
    except (PipelineSpecError, ValidationError, OSError) as exc:
        raise FreezeRefused("provenance_mismatch", f"cannot build the provenance: {exc}") from exc


# ----------------------------------------------------------------------------- freeze


def freeze(
    paths: FactoryPaths,
    inputs: FreezeInputs,
    tracking: TrackingStore,
    *,
    emit_lineage: bool = True,
) -> FrozenCandidate:
    trial, run = inputs.trial, inputs.run
    mlflow_run_id = _check_run(trial, run)
    if not inputs.artifacts:
        raise FreezeRefused("missing_artifact", "a candidate needs at least one artifact")
    names = [a.name for a in inputs.artifacts]
    if len(set(names)) != len(names):
        raise FreezeRefused("inconsistent_inputs", "duplicate artifact names")
    v2 = inputs.v2
    provenance = _check_provenance(v2) if v2 is not None else None
    backend_record = _inference_record(v2, [a.loader for a in inputs.artifacts]) if v2 is not None else None
    for a in inputs.artifacts:
        _check_names(a, v2=v2 is not None)
    _check_tracking(tracking, inputs, mlflow_run_id)
    source = _check_source(trial, inputs.source)
    store = DocStore.for_paths(paths)
    index = ManifestIndex.load(paths, store)
    data_checks, chain = _check_data(paths, trial, index, store)
    outputs = {f.path: f for f in run.outputs}  # paths relative to `.factory`

    staging = paths.runtime / "freeze-staging" / uuid.uuid4().hex
    staging.mkdir(parents=True)
    try:
        files: dict[str, Path] = {}
        artifacts: list[ModelArtifact] = []
        artifacts_v2: list[ModelArtifactV2] = []
        for a in inputs.artifacts:
            entry = outputs.get(a.output)
            if entry is None:
                raise FreezeRefused(
                    "missing_artifact", f"{a.output} is not a recorded output of run {run.job_id}"
                )
            src = paths.factory / a.output
            if not src.is_file():
                raise FreezeRefused("missing_artifact", f"{a.output} does not exist")
            staged = staging / "artifacts" / a.name
            staged.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, staged)
            got = digest_file(staged)
            if got != entry.digest:
                raise FreezeRefused("digest_mismatch", f"{a.output}: {got} != recorded {entry.digest}")
            present = check_artifact_file(staged, a.loader, a.trusted_types)
            if v2 is None:
                artifacts.append(
                    ModelArtifact(path=a.name, digest=got, loader=a.loader, trusted_types=present)  # ty: ignore[invalid-argument-type]
                )
            else:
                artifacts_v2.append(
                    ModelArtifactV2(path=a.name, digest=got, loader=a.loader, trusted_types=present)  # ty: ignore[invalid-argument-type]
                )
            files[f"artifacts/{a.name}"] = staged
        _check_all_outputs(paths, outputs)

        manifest: Candidate
        try:
            if v2 is not None:
                assert provenance is not None and backend_record is not None
                manifest = CandidateManifestV2(
                    schema_version="factory.candidate/v2",
                    case=trial.case,
                    model_id=trial.model_id,
                    source_snapshot=source.digest,
                    git_head=source.git_head,
                    uv_lock=source.uv_lock,
                    contracts=dict(trial.inputs.contract_digests),
                    data_manifest=trial.inputs.data_manifest,
                    split_manifest=trial.inputs.split_manifest,
                    transforms=list(inputs.transforms),
                    artifacts=artifacts_v2,
                    input_schema=digest_json(inputs.input_schema),
                    output_schema=digest_json(inputs.output_schema),
                    run=RunRef(
                        job_id=run.job_id,
                        trial_key=run.trial_key,
                        mlflow_run_id=mlflow_run_id,
                        mlflow_model_name=inputs.model_name,
                        mlflow_model_version=inputs.model_version,
                    ),
                    environment=inputs.environment or current_environment(run.device, KEY_PACKAGES_V2),
                    inference_config=dict(inputs.inference_config),
                    inference_backend=backend_record,
                    pipeline=provenance,
                    tuning=v2.tuning,
                    seed=trial.seed,
                    created_at=run.ended_at,
                )
            else:
                manifest = CandidateManifest(
                    schema_version="factory.candidate/v1",
                    case=trial.case,
                    model_id=trial.model_id,
                    source_snapshot=source.digest,
                    git_head=source.git_head,
                    uv_lock=source.uv_lock,
                    dvc_lock=source.dvc_lock,
                    contracts=dict(trial.inputs.contract_digests),
                    data_manifest=trial.inputs.data_manifest,
                    split_manifest=trial.inputs.split_manifest,
                    transforms=list(inputs.transforms),
                    artifacts=artifacts,
                    input_schema=digest_json(inputs.input_schema),
                    output_schema=digest_json(inputs.output_schema),
                    run=RunRef(
                        job_id=run.job_id,
                        trial_key=run.trial_key,
                        mlflow_run_id=mlflow_run_id,
                        mlflow_model_name=inputs.model_name,
                        mlflow_model_version=inputs.model_version,
                    ),
                    environment=inputs.environment or current_environment(run.device),
                    inference_config=dict(inputs.inference_config),
                    seed=trial.seed,
                    created_at=run.ended_at,
                )
        except (ValidationError, CanonicalError) as exc:
            raise FreezeRefused("inconsistent_inputs", f"candidate manifest invalid: {exc}") from exc

        for rel, data in (
            ("candidate.json", doc_bytes(manifest)),
            ("schema/input.json", canonical_bytes(inputs.input_schema)),
            ("schema/output.json", canonical_bytes(inputs.output_schema)),
            ("source/snapshot.json", canonical_bytes(source.document)),
        ):
            p = staging / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            files[rel] = p

        expected = bundle_object_digest(manifest)
        existed = object_dir(paths.objects, expected).exists()
        try:
            got_object = put(paths.objects, files, meta=BUNDLE_META)
        except ObjectError as exc:
            raise FreezeRefused(
                "object_integrity", f"existing bundle {expected} failed verification: {exc}"
            ) from exc
        if got_object != expected:
            raise FreezeRefused("object_integrity", f"bundle digest {got_object} != expected {expected}")
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    try:
        verify(paths.objects, expected)
    except ObjectError as exc:
        raise FreezeRefused("object_integrity", str(exc)) from exc
    for doc in (trial, run, *chain, manifest):
        store.put(doc)
    digest = manifest.content_digest()
    events = 0
    if emit_lineage:
        from mlops_factory.lineage.openlineage import record_freeze

        events = record_freeze(paths, manifest, trial=trial, run=run, chain=chain, index=index)
    return FrozenCandidate(
        digest=digest,
        object_digest=expected,
        manifest=manifest,
        created=not existed,
        data_checks=tuple(data_checks),
        lineage_events=events,
    )


# ----------------------------------------------------------------------------- verification


def load_candidate(paths: FactoryPaths, digest: str) -> CandidateManifest:
    """A candidate.v1 (the M5 documents). A v2 digest is refused: a v1 reader never reads v2."""
    return DocStore.for_paths(paths).get(digest, CandidateManifest)


def load_candidate_any(paths: FactoryPaths, digest: str) -> Candidate:
    """A candidate document of either version (v1 or v2)."""
    doc = DocStore.for_paths(paths).find(digest)
    if doc is None:
        raise LineageError(f"{digest} is not in the lineage store")
    if not isinstance(doc, CandidateManifest | CandidateManifestV2):
        raise LineageError(f"{digest} is a {type(doc).__name__}, expected a candidate")
    return doc


def _v2_problems(man: CandidateManifestV2) -> list[str]:
    """The backend record against the model artifacts' loaders (a v2 document is otherwise schema-valid)."""
    rec = man.inference_backend
    return [
        f"backend: {p}" for p in _backend_problems(rec.kind, rec.format, [a.loader for a in man.artifacts])
    ]


def _verify(paths: FactoryPaths, man: Candidate, digest: str, *, data: bool) -> CandidateCheck:
    problems: list[str] = []
    if isinstance(man, CandidateManifestV2):
        problems.extend(_v2_problems(man))
    obj = bundle_object_digest(man)
    try:
        members = verify(paths.objects, obj)
    except ObjectError as exc:
        problems.append(f"bundle: {exc}")
        members = {}
    if members and members != bundle_members(man):
        problems.append("bundle: members differ from the candidate manifest")
    if members:
        base = object_dir(paths.objects, obj)
        if digest_bytes((base / "candidate.json").read_bytes()) != digest:
            problems.append("bundle: candidate.json does not match the candidate digest")
        for a in man.artifacts:
            try:
                check_artifact_file(base / "artifacts" / a.path, a.loader, a.trusted_types)
            except FreezeRefused as exc:
                problems.append(f"bundle: {exc.detail}")
    checks: list[DataCheck] = []
    if data:
        store = DocStore.for_paths(paths)
        index = ManifestIndex.load(paths, store)
        manifests, _other, missing = data_ancestry(man.split_manifest, index, store)
        problems.extend(f"data: unresolved {d}" for d in missing)
        checks = [verify_data_manifest(paths, m) for m in manifests]
        problems.extend(f"data: {p}" for c in checks for p in c.problems)
    return CandidateCheck(
        digest=digest, object_digest=obj, problems=tuple(problems), data_checks=tuple(checks)
    )


def verify_candidate(paths: FactoryPaths, digest: str, *, data: bool = False) -> CandidateCheck:
    """Re-hash a frozen candidate.v1's bundle (and, with `data=True`, its data lineage). A v2 candidate is
    reported as a problem: its reader is `verify_candidate_any` (ADR-0067: a v1 reader refuses v2)."""
    try:
        man = load_candidate(paths, digest)
    except LineageError as exc:
        return CandidateCheck(digest=digest, object_digest=None, problems=(str(exc),))
    return _verify(paths, man, digest, data=data)


def verify_candidate_any(paths: FactoryPaths, digest: str, *, data: bool = False) -> CandidateCheck:
    """`verify_candidate` for either version. A v2 also gets its backend record checked against the model
    artifacts' loaders; its booster files are re-checked in the native formats (never pickle)."""
    try:
        man = load_candidate_any(paths, digest)
    except LineageError as exc:
        return CandidateCheck(digest=digest, object_digest=None, problems=(str(exc),))
    return _verify(paths, man, digest, data=data)


def require_intact_any(paths: FactoryPaths, digest: str, *, data: bool = False) -> Candidate:
    """The candidate (v1 or v2) after `verify_candidate_any`; any problem is a `LineageError`."""
    check = verify_candidate_any(paths, digest, data=data)
    if not check.ok:
        raise LineageError(f"candidate {digest} failed verification: {'; '.join(check.problems)}")
    return load_candidate_any(paths, digest)


def require_intact(paths: FactoryPaths, digest: str, *, data: bool = False) -> CandidateManifest:
    """A verified candidate.v1 (v1 readers: evaluation, release, explanation). A v2 digest is refused."""
    check = verify_candidate(paths, digest, data=data)
    if not check.ok:
        raise LineageError(f"candidate {digest} failed verification: {'; '.join(check.problems)}")
    return load_candidate(paths, digest)


# ----------------------------------------------------------------------------- later evidence


def attach_evidence(paths: FactoryPaths, doc: FactoryModel) -> str:
    """Store a later document that references frozen candidates, after checking its references.

    EvaluationReport / ExplanationReport / ReleasePermit / ReleaseManifest must reference an intact
    candidate (and the permit/report they depend on); PredictionEvent needs its release,
    FeedbackEvent its prediction. The candidate itself is never modified.
    """
    from mlops_factory.explain.contracts import ExplanationReport  # not loaded by freeze itself

    store = DocStore.for_paths(paths)
    docs = list(store.iter())

    def need(digest: str, model: type[FactoryModel]) -> FactoryModel:
        return store.get(digest, model)

    if isinstance(doc, EvaluationReport):
        require_intact(paths, doc.candidate)
        if doc.baseline_candidate is not None:
            require_intact(paths, doc.baseline_candidate)
    elif isinstance(doc, ReleasePermit):
        require_intact(paths, doc.candidate)
        report = need(doc.evaluation_report, EvaluationReport)
        assert isinstance(report, EvaluationReport)
        if report.candidate != doc.candidate:
            raise LineageError("permit and evaluation report name different candidates")
    elif isinstance(doc, ReleaseManifest):
        man = require_intact(paths, doc.candidate)
        permit = need(doc.permit, ReleasePermit)
        assert isinstance(permit, ReleasePermit)
        if permit.candidate != doc.candidate:
            raise LineageError("release and permit name different candidates")
        if man.case != doc.case:
            raise LineageError("release case differs from the candidate's case")
    elif isinstance(doc, ExplanationReport):  # a diagnostic of an intact candidate (E01, ADR-0043)
        # every reference (split, contracts, explainer, dev file, units, sample) is recomputed, so a
        # direct attach cannot store a report that does not describe this candidate (review of E01)
        from mlops_factory.explain.store import ReportStoreError, verify_references

        try:
            verify_references(paths, doc)
        except ReportStoreError as exc:
            raise LineageError(str(exc)) from exc
    elif isinstance(doc, PredictionEvent):
        if not any(isinstance(d, ReleaseManifest) and d.release_id == doc.release_id for _, d in docs):
            raise LineageError(f"prediction {doc.prediction_id}: release {doc.release_id} is not recorded")
    elif isinstance(doc, FeedbackEvent) and not any(
        isinstance(d, PredictionEvent) and d.prediction_id == doc.prediction_id for _, d in docs
    ):
        raise LineageError(f"feedback {doc.feedback_id}: prediction {doc.prediction_id} is not recorded")
    return store.put(doc)
