"""The helpers all V02 backends share (bundle reading, thread limit, model shape, `open_backend`).

NOTE (location): V02's first `allowed_paths` named four files under `backends/`, so these helpers
live in `matrix_backend.py`; the numpy backend itself is in `numpy_backend.py` (it is pinned by the
recommendation code digest, this module is plumbing and is not). They can move to `_common.py` unchanged.

What a V02 backend reads
------------------------
A backend loads from the verified bundle directory (R02 layout). It reads `candidate.json` for the
model artifact's digest (and the allowed skops types) and then reads exactly one model file,
`artifacts/model/model.<ext>`, ONCE: digest, format check and parse use the same bytes. Pickle/joblib are
never read.

Thread limit: `load(bundle_dir, threads=...)` refuses anything outside 1..the ACTIVE profile's
`cpu_threads` (a request above is refused, never clamped). The active profile is `FACTORY_PROFILE` (set
for serving slots) or, failing that, the profile of the live runtime supervisor of the project; when none
can be determined the limit is 1. A serving process learns its thread count from `OMP_NUM_THREADS`
(`Profile.thread_env`); `serving_threads` reads it strictly (no padding, no signs).

Model shape: the case states what it needs (`ModelExpectation`: probability / regression / outlier score,
and the feature width). `open_backend` compares it with what the loaded model is (`ModelShape`) and refuses
with a reason code (`output_kind_mismatch`, `feature_count_mismatch`) before the first request.
"""

from __future__ import annotations

import contextlib
import importlib
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from mlops_factory.backends.registry import (
    BackendError,
    BackendInfo,
    GuardedBackend,
    InferenceBackend,
    RecordedBackend,
    create_backend,
    verify_loaded,
)
from mlops_factory.canonical import CanonicalError, digest_bytes, loads_strict
from mlops_factory.interfaces.predictor import PredictorLoadError
from mlops_factory.profiles import PROFILES, Profile

MAX_MODEL_BYTES: Final = 256 * 1024 * 1024
MAX_PROFILE_THREADS: Final = max(p.cpu_threads for p in PROFILES.values())
MODEL_DIR: Final = "model"
PROFILE_ENV: Final = "FACTORY_PROFILE"

# `legacy` is the load path of the M5 candidates. A candidate.v2 that records `legacy` must record
# exactly this identity (the legacy path has no library of its own to version).
LEGACY_INFO: Final = BackendInfo(kind="legacy", library="mlops-factory", version="m5-legacy", format="legacy")

# kind -> module that installs its factory. A closed table: a candidate never names a module.
_MODULES: Final[Mapping[str, str]] = {
    "sklearn": "mlops_factory.backends.sklearn_backend",
    "xgboost": "mlops_factory.backends.xgboost_backend",
    "lightgbm": "mlops_factory.backends.lightgbm_backend",
    "numpy": "mlops_factory.backends.numpy_backend",
}

# ---------------------------------------------------------------------------------------------------
# thread limit


def active_profile(environ: Mapping[str, str] | None = None) -> Profile | None:
    """The profile this process serves under, or None when it cannot be determined.

    `FACTORY_PROFILE` (exact name) wins. Without a mapping argument the live runtime supervisor of the
    project is consulted (the source the serving slots use for their thread caps); any failure there is
    "undetermined", never a guess."""
    env = os.environ if environ is None else environ
    name = env.get(PROFILE_ENV)
    if name is not None:
        return PROFILES.get(name)
    if environ is not None:
        return None
    with contextlib.suppress(Exception):
        from mlops_factory.paths import FactoryPaths, find_project_root
        from mlops_factory.runtime.manifest import read_manifest, supervisor_alive

        paths = FactoryPaths(find_project_root())
        manifest = read_manifest(paths)
        if manifest is not None and supervisor_alive(paths, manifest):
            return PROFILES.get(manifest.profile)
    return None


def thread_limit(environ: Mapping[str, str] | None = None) -> int:
    """The most threads one model may use: the active profile's `cpu_threads`, or 1 when undetermined."""
    profile = active_profile(environ)
    return 1 if profile is None else profile.cpu_threads


def check_threads(threads: object, environ: Mapping[str, str] | None = None) -> int:
    if isinstance(threads, bool) or not isinstance(threads, int):
        raise PredictorLoadError("threads must be an integer")
    limit = thread_limit(environ)
    if not 1 <= threads <= limit:
        raise PredictorLoadError(
            f"threads={threads} must be between 1 and {limit}, the limit of the active profile "
            f"(set {PROFILE_ENV} to the serving profile if it is not determined)"
        )
    return threads


_DIGITS = re.compile(r"[0-9]{1,3}")


def serving_threads(environ: Mapping[str, str] | None = None) -> int:
    """The thread count of this process: `OMP_NUM_THREADS` (set from the profile), 1 when unset. The
    value is read strictly (no padding, no sign) and must be within the active profile's limit."""
    env = os.environ if environ is None else environ
    raw = env.get("OMP_NUM_THREADS")
    if raw is None:
        return 1
    if _DIGITS.fullmatch(raw) is None:
        raise PredictorLoadError("OMP_NUM_THREADS must be a plain positive integer")
    return check_threads(int(raw), environ)


# ---------------------------------------------------------------------------------------------------
# bundle reading


@dataclass(frozen=True)
class BundleModel:
    """The one model file of a bundle: relative artifact path, verified bytes, digest, trusted types."""

    path: str
    file: Path
    data: bytes
    digest: str
    trusted_types: tuple[str, ...]
    model_id: str


def _read_regular(path: Path, max_bytes: int) -> bytes:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        raise PredictorLoadError(f"{path.name} is missing, a symlink or cannot be opened") from None
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise PredictorLoadError(f"{path.name} is not a regular file")
        if info.st_size > max_bytes:
            raise PredictorLoadError(f"{path.name} is larger than {max_bytes} bytes")
        data = handle.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise PredictorLoadError(f"{path.name} is larger than {max_bytes} bytes")
    return data


def read_bundle_model(
    bundle_dir: Path, suffixes: tuple[str, ...], *, max_bytes: int = MAX_MODEL_BYTES
) -> BundleModel:
    """Find the single `model/model<suffix>` artifact of the bundle's candidate.json and read it once.

    Refuses: an unreadable candidate.json, no such artifact, more than one (ambiguous), a file whose
    digest differs from the candidate's record."""
    try:
        doc = loads_strict((Path(bundle_dir) / "candidate.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, CanonicalError):
        raise PredictorLoadError("the bundle's candidate.json cannot be read") from None
    artifacts = doc.get("artifacts") if isinstance(doc, dict) else None
    if not isinstance(artifacts, list):
        raise PredictorLoadError("the bundle's candidate.json has no artifacts")
    wanted = {f"{MODEL_DIR}/model{s}" for s in suffixes}
    found = [a for a in artifacts if isinstance(a, dict) and a.get("path") in wanted]
    if len(found) != 1:
        raise PredictorLoadError(
            f"the candidate must list exactly one of {sorted(wanted)}, found {len(found)}"
        )
    entry = found[0]
    rel, want = entry.get("path"), entry.get("digest")
    trusted = entry.get("trusted_types", [])
    if not isinstance(rel, str) or not isinstance(want, str) or not isinstance(trusted, list):
        raise PredictorLoadError("the candidate's model artifact record is malformed")
    file = Path(bundle_dir) / "artifacts" / rel
    data = _read_regular(file, max_bytes)
    digest = digest_bytes(data)
    if digest != want:
        raise PredictorLoadError(f"{rel} does not match its digest in the candidate")
    model_id = doc.get("model_id") if isinstance(doc, dict) else None
    return BundleModel(
        rel,
        file,
        data,
        digest,
        tuple(str(t) for t in trusted),
        model_id if isinstance(model_id, str) else "",
    )


# ---------------------------------------------------------------------------------------------------
# model shape: what the model IS against what the case NEEDS

PROBABILITY, REGRESSION, OUTLIER_SCORE, MATRIX_SCORES = (
    "probability",
    "regression",
    "outlier_score",
    "matrix_scores",
)
OUTPUT_KINDS: Final = frozenset({PROBABILITY, REGRESSION, OUTLIER_SCORE, MATRIX_SCORES})


class ModelShapeMismatch(BackendError):
    """The loaded model's output kind or feature width is not what the case serves. `reason` is
    `output_kind_mismatch`, `feature_count_mismatch` or `feature_names_mismatch`."""

    def __init__(self, reason: str, detail: str) -> None:
        self.reason = reason
        super().__init__(f"{reason}: {detail}")


@dataclass(frozen=True)
class ModelShape:
    """What a loaded model is. `output` is one of `OUTPUT_KINDS` or `"other:<name>"`."""

    output: str
    n_features: int | None = None
    feature_names: tuple[str, ...] | None = None  # known for scikit-learn models, not for boosters


@dataclass(frozen=True)
class ModelExpectation:
    """What a case needs: the output kind (e.g. fraud = probability) and, where the case has a
    fixed feature matrix, its width."""

    output: str
    n_features: int | None = None
    feature_names: tuple[str, ...] | None = None


def check_shape(shape: ModelShape, expect: ModelExpectation) -> None:
    if shape.output != expect.output:
        raise ModelShapeMismatch(
            "output_kind_mismatch", f"the case needs a {expect.output} model, the file is {shape.output!r}"
        )
    if expect.n_features is not None and shape.n_features != expect.n_features:
        raise ModelShapeMismatch(
            "feature_count_mismatch",
            f"the case feeds {expect.n_features} features, the model expects {shape.n_features}",
        )
    if (
        expect.feature_names is not None
        and shape.feature_names is not None
        and tuple(shape.feature_names) != tuple(expect.feature_names)
    ):
        raise ModelShapeMismatch(
            "feature_names_mismatch", "the model was fitted on other feature columns (names or order)"
        )


def unwrap(backend: InferenceBackend) -> Any:
    """The implementation behind the registry's guard wrapper (for `shape` and the matrix model)."""
    return backend._inner if isinstance(backend, GuardedBackend) else backend


# ---------------------------------------------------------------------------------------------------
# the loader the case predictors use


def open_backend(
    family: str,
    recorded: RecordedBackend,
    bundle_dir: Path,
    *,
    threads: int | None = None,
    model: str | None = None,
    allowed_kinds: frozenset[str] | None = None,
    expect: ModelExpectation | None = None,
) -> InferenceBackend:
    """Resolve, create, load and re-check the backend a candidate.v2 records.

    Order: the case's allowed kinds, the implementation module for the kind (a fixed table), the registry
    (`create_backend`: closed families and kinds, host, torch-free process), `load`, `verify_loaded` (the
    recorded kind/library/version/format must equal what was loaded), the model shape against the case's
    expectation, then `warmup`. Any failure is a `PredictorLoadError`; there is never a fallback to
    another library or to `legacy`."""
    if allowed_kinds is not None and recorded.kind not in allowed_kinds:
        raise PredictorLoadError(f"this case does not serve the {recorded.kind!r} backend")
    module = _MODULES.get(recorded.kind)
    if module is not None:
        importlib.import_module(module)  # installs the factory of the kind
    backend = create_backend(family, recorded, model=model)
    backend.load(Path(bundle_dir), threads=serving_threads() if threads is None else threads)
    verify_loaded(family, recorded, backend.info, model=model)
    if expect is not None:
        check_shape(unwrap(backend).shape, expect)
    backend.warmup()  # one inference now: the first real request is not slow, and the guard ran on all three
    return backend


def check_legacy_record(recorded: RecordedBackend | None) -> bool:
    """True when the legacy loader serves the candidate: no record, or the exact `LEGACY_INFO`."""
    from mlops_factory.backends.registry import check_matches

    if recorded is None:
        return True
    if recorded.kind != "legacy":
        return False
    check_matches(recorded, LEGACY_INFO)
    return True
