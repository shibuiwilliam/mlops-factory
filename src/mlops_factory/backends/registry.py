"""The inference-backend contract and the closed model-family registry (V01, ADR-0070).

NOTE (location): this module holds both the contract (`BackendInfo`, `InferenceBackend`, the errors,
`check_matches`, `assert_parity`) and the registry. The task V01 only allowed this file under
`backends/`; the contract section can move to `backends/contract.py` unchanged when the task's
`allowed_paths` are widened.

What a backend is
-----------------
A backend sits *below* the case `Predictor` (`interfaces/predictor.py`). The Predictor keeps its types:
`validate(records)` normalizes and rejects, `predict(records)` validates and then infers, and online,
batch and async paths call the same `predict`. The backend only turns one numeric batch into one
numeric batch (`NDArray -> NDArray`): featurization before it and post-processing after it (thresholds,
output schema) stay in the Predictor, so swapping the backend changes neither type.

What is checked, and where
--------------------------
* `candidate.v2` records `inference_backend` (kind, library, version, format; the closed sets of
  `contracts.manifests`). `check_matches` compares that record with what was actually loaded; any
  difference is a refusal. A candidate without a record (the M5 `candidate.v1` documents) is `legacy`.
* The registry is closed: family -> allowed kinds is a constant. Unknown families, unknown kinds and
  module-path strings are refused; factories can only be installed by code inside
  `mlops_factory/backends/` (checked by where the function's code lives), never from candidate data.
* Measured constraints (docs/dev/report/m7-spike.md): fitting a booster after torch was imported crashed
  the process (S2-33, S2-34, S2-47..S2-52). Loading/predicting after torch was NOT measured, so the rule
  is conservative: native boosters run in a process that never imported torch. `guard_process` is that
  rule; `create_backend` wraps every backend so load, warmup and predict each call it. onnxruntime has
  no x86_64 macOS wheel after 1.23.2, so the `onnxruntime` kind is arm64-only (S2-02, S2-05, S5-02);
  HistGradientBoosting did not convert (S4-05), so onnxruntime in the sklearn families needs a measured
  model name (`model_required`).

No torch import here: this module must be importable in a process that is going to fit a booster.
"""

from __future__ import annotations

import inspect
import math
import platform
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import FunctionType, MappingProxyType
from typing import Any, Protocol, get_args, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from mlops_factory.contracts.manifests import BACKEND_FORMATS, BackendFormat, BackendKind
from mlops_factory.interfaces.predictor import PredictorLoadError

Batch = NDArray[Any]

# ---------------------------------------------------------------------------------------------------
# errors


class BackendError(PredictorLoadError):
    """Base of every backend refusal; a `PredictorLoadError`, so the loader refuses uniformly."""


class UnknownBackend(BackendError):
    """A backend kind (or format, or module-path string) outside the closed set."""


class UnknownFamily(UnknownBackend):
    """A model family outside the closed registry."""


class BackendMismatch(BackendError):
    """The backend recorded by the candidate differs from the backend that was loaded."""


class BackendUnavailable(BackendError):
    """A registered kind cannot run here (host architecture, torch in the process, no factory yet)."""


class ParityError(AssertionError):
    """Two inference paths disagree beyond the tolerance, or differ in shape/dtype."""


# ---------------------------------------------------------------------------------------------------
# contract

BACKEND_KINDS: frozenset[str] = frozenset(get_args(BackendKind))
BACKEND_FORMAT_NAMES: frozenset[str] = frozenset(get_args(BackendFormat))
_IDENTITY_FIELDS = ("kind", "library", "version", "format")


@dataclass(frozen=True)
class BackendInfo:
    """What a loaded backend is. `kind`, `library`, `version` and `format` are its identity and are
    compared with the candidate's record; `threads` is the runtime limit applied at load (None until
    loaded) and is not part of the identity: the same candidate may run with another thread limit."""

    kind: str
    library: str
    version: str
    format: str
    threads: int | None = None

    def __post_init__(self) -> None:
        if not _is_kind(self.kind):
            raise UnknownBackend(f"backend kind {_shown(self.kind)} is not registered")
        if not _format_ok(self.kind, self.format):
            raise UnknownBackend(f"backend {self.kind!r} does not serve format {_shown(self.format)}")
        for name in ("library", "version"):
            value = getattr(self, name)
            # raw strings are the identity: no blank values and no padding that a comparison could hide
            if not isinstance(value, str) or not value.strip() or value != value.strip():
                raise UnknownBackend(f"a backend needs a non-blank, unpadded {name}: {_shown(value)}")
        if self.threads is not None and (isinstance(self.threads, bool) or self.threads < 1):
            raise ValueError("threads must be a positive integer or None")


@runtime_checkable
class RecordedBackend(Protocol):
    """The candidate's record (`contracts.manifests.InferenceBackend` satisfies it)."""

    @property
    def kind(self) -> str: ...
    @property
    def library(self) -> str: ...
    @property
    def version(self) -> str: ...
    @property
    def format(self) -> str: ...


@runtime_checkable
class InferenceBackend(Protocol):
    """One library serving one model file format, below the Predictor."""

    @property
    def info(self) -> BackendInfo: ...

    def load(self, bundle_dir: Path, *, threads: int) -> None:
        """Load the model from the verified bundle directory with at most `threads` threads
        (`info.threads` is then set). Refuse (`PredictorLoadError`) on a wrong or damaged file; never
        read pickle/joblib and never fall back to another library."""
        ...

    def warmup(self) -> None:
        """One representative inference so the first real request is not slow."""
        ...

    def predict(self, batch: Batch) -> Batch:
        """`batch` (n, ...) -> one output row per input row, same order, deterministic, without
        mutating `batch`. Input validation is the Predictor's job and has already happened."""
        ...


def _is_kind(value: object) -> bool:
    return isinstance(value, str) and value in BACKEND_KINDS


def _format_ok(kind: str, fmt: object) -> bool:
    return isinstance(fmt, str) and fmt in BACKEND_FORMATS[kind]


def _shown(value: object) -> str:
    """A bounded repr for error messages (a candidate value is data, not an instruction)."""
    text = repr(value)
    return text if len(text) <= 80 else text[:80] + "..."


def check_matches(recorded: RecordedBackend | None, actual: BackendInfo) -> None:
    """Refuse unless the loaded backend is exactly the recorded one.

    `recorded is None` is a candidate without a backend record (M5's `candidate.v1`): only the
    `legacy` backend may serve it. Otherwise kind, library, version and format must all be equal
    (raw strings, compared as they are: no stripping, no version normalization, no "compatible"
    versions. The candidate.v2 schema strips whitespace when it parses; this check does not). All
    differing fields are named in the message.
    """
    if recorded is None:
        if actual.kind != "legacy":
            raise BackendMismatch(
                f"the candidate records no backend (legacy) but {actual.kind!r}/{actual.library} was loaded"
            )
        return
    kind = recorded.kind
    if not _is_kind(kind):
        raise UnknownBackend(f"recorded backend kind {_shown(kind)} is not registered")
    if not _format_ok(kind, recorded.format):
        raise UnknownBackend(f"recorded backend {kind!r} does not serve format {_shown(recorded.format)}")
    different = [
        f"{name}: recorded {_shown(getattr(recorded, name))}, loaded {_shown(getattr(actual, name))}"
        for name in _IDENTITY_FIELDS
        if getattr(recorded, name) != getattr(actual, name)
    ]
    if different:
        raise BackendMismatch(
            "loaded backend differs from the candidate's record (" + "; ".join(different) + ")"
        )


EXACT_KINDS = "iubUS"  # numpy dtype kinds that must be equal, not close


def max_abs_diff(x: Batch, y: Batch) -> float:
    """Largest absolute difference after the shape/dtype/finite checks; raises `ParityError`."""
    xa, ya = np.asarray(x), np.asarray(y)
    if xa.shape != ya.shape:
        raise ParityError(f"shape mismatch: {xa.shape} vs {ya.shape}")
    if xa.dtype.kind != ya.dtype.kind:
        raise ParityError(f"dtype mismatch: {xa.dtype} vs {ya.dtype}")
    if xa.dtype.kind in EXACT_KINDS:
        # ids, labels, flags, strings: compared exactly, never through float (2**53 and 2**53 + 1 differ)
        if bool(np.array_equal(xa, ya)):
            return 0.0
        if xa.dtype.kind in "iub":
            return float(
                max(
                    abs(int(p) - int(q))
                    for p, q in zip(xa.ravel().tolist(), ya.ravel().tolist(), strict=True)
                )
            )
        return float("inf")
    if xa.dtype.kind != "f":
        raise ParityError(f"unsupported dtype for parity: {xa.dtype}")
    if not (bool(np.isfinite(xa).all()) and bool(np.isfinite(ya).all())):
        raise ParityError("non-finite values in a prediction")
    if xa.size == 0:
        return 0.0
    return float(np.max(np.abs(xa.astype(np.float64) - ya.astype(np.float64))))


def assert_arrays_close(x: Batch, y: Batch, *, atol: float) -> float:
    """The shared agreement check for two results (online/batch/async/backend vs backend). Floats must
    agree within `atol`; integer/bool results (ids, labels) must be equal. Returns the max difference."""
    _check_atol(atol)
    diff = max_abs_diff(x, y)
    integral = np.asarray(x).dtype.kind in EXACT_KINDS
    if (integral and diff != 0.0) or diff > atol:
        raise ParityError(f"max abs difference {diff:.3g} exceeds atol {atol:.3g}")
    return diff


def _check_atol(atol: float) -> None:
    if isinstance(atol, bool) or not math.isfinite(atol) or atol < 0:
        raise ValueError("atol must be a finite number >= 0")


def _runner(side: InferenceBackend | Callable[[Batch], Batch]) -> Callable[[Batch], Batch]:
    predict = getattr(side, "predict", None)
    if callable(predict):
        return predict  # type: ignore[no-any-return]
    if callable(side):
        return side  # ty: ignore[invalid-explicit-return]  # a callable side is a batch function
    raise TypeError("a parity side is an InferenceBackend or a callable batch -> batch")


def assert_parity(
    a: InferenceBackend | Callable[[Batch], Batch],
    b: InferenceBackend | Callable[[Batch], Batch],
    batch: Batch,
    *,
    atol: float,
) -> float:
    """Run both sides on the same batch and require agreement within `atol` (see `assert_arrays_close`).

    Each side gets its own copy, and a side that mutates its input is a `ParityError` (the Predictor
    contract: the input is not mutated). Returns the max abs difference."""
    _check_atol(atol)
    inputs = np.asarray(batch)
    first, second = inputs.copy(), inputs.copy()
    out_a = _runner(a)(first)
    out_b = _runner(b)(second)
    if not (
        np.array_equal(first, inputs, equal_nan=inputs.dtype.kind == "f")
        and np.array_equal(second, inputs, equal_nan=inputs.dtype.kind == "f")
    ):
        raise ParityError("a backend mutated its input batch")
    return assert_arrays_close(out_a, out_b, atol=atol)


# ---------------------------------------------------------------------------------------------------
# registry (closed)

# model family -> allowed backend kinds. `legacy` is the current per-case `load()` path of the M5
# candidates. `onnxruntime` is listed only for families with a measured agreement row (spike S4);
# for the two sklearn families it is further narrowed to the measured models (ONNX_MODELS).
ALLOWED_KINDS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "sklearn_tree": ("legacy", "sklearn", "onnxruntime"),
        "sklearn_linear": ("legacy", "sklearn", "onnxruntime"),
        "xgboost": ("xgboost", "onnxruntime"),
        "lightgbm": ("lightgbm", "onnxruntime"),
        "recommendation_matrix": ("legacy", "numpy", "onnxruntime"),
        "cnn": ("legacy", "torch", "onnxruntime"),
        "minilm_embedding": ("legacy", "torch", "onnxruntime"),
        "tfidf_linear": ("legacy",),  # nothing was measured for TF-IDF + LogReg (S4-19): V03 widens this
    }
)
FAMILIES: tuple[str, ...] = tuple(ALLOWED_KINDS)

# The backend a *new* candidate of the family uses unless a human decides otherwise. Decided in
# docs/dev/report/m7-serving-selection.md (a test keeps the two in step).
DEFAULT_KIND: Mapping[str, str] = MappingProxyType(
    {
        "sklearn_tree": "sklearn",
        "sklearn_linear": "sklearn",
        "xgboost": "xgboost",
        "lightgbm": "lightgbm",
        "recommendation_matrix": "numpy",
        "cnn": "torch",
        "minilm_embedding": "torch",
        "tfidf_linear": "legacy",
    }
)

# family -> the models for which `onnxruntime` was measured (S4-03 LogisticRegression, S4-07
# IsolationForest). In these families an onnxruntime request must name its model (`model_required`).
ONNX_MODELS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "sklearn_tree": frozenset({"isolation_forest"}),
        "sklearn_linear": frozenset({"logistic_regression"}),
    }
)

# (family, kind, model) combinations refused with the measured reason, before the narrowing above.
REFUSED_MODELS: frozenset[tuple[str, str, str]] = frozenset(
    {("sklearn_tree", "onnxruntime", "hist_gradient_boosting")}  # skl2onnx conversion failed (S4-05, S2-41)
)

ARM64_ONLY_KINDS: frozenset[str] = frozenset({"onnxruntime"})  # no x86_64 wheel after 1.23.2 (S2-05)
# Fit after torch crashed (S2-33, S2-34, S2-47..S2-52); load/predict after torch were not measured, so the
# rule is deliberately wider than the measurement.
TORCH_FREE_KINDS: frozenset[str] = frozenset({"xgboost", "lightgbm"})

BackendFactory = Callable[[], InferenceBackend]
# Private on purpose: it is filled only by `install_factory` / `backend_factory`, which verify where
# the factory's code lives. `installed_kinds()` is the read-only view.
_FACTORIES: dict[str, BackendFactory] = {}
_PACKAGE_DIR = Path(__file__).resolve().parent

__all__ = [
    "ALLOWED_KINDS",
    "ARM64_ONLY_KINDS",
    "BACKEND_KINDS",
    "DEFAULT_KIND",
    "FAMILIES",
    "ONNX_MODELS",
    "REFUSED_MODELS",
    "TORCH_FREE_KINDS",
    "BackendError",
    "BackendInfo",
    "BackendMismatch",
    "BackendUnavailable",
    "GuardedBackend",
    "InferenceBackend",
    "ModelRequired",
    "ParityError",
    "RecordedBackend",
    "UnknownBackend",
    "UnknownFamily",
    "assert_arrays_close",
    "assert_parity",
    "backend_factory",
    "check_host",
    "check_matches",
    "create_backend",
    "guard_process",
    "install_factory",
    "installed_kinds",
    "max_abs_diff",
    "resolve_kind",
    "verify_loaded",
]


class ModelRequired(UnknownBackend):
    """An onnxruntime request in a family where only some models were measured, without (or with an
    unmeasured) model name. Reason code `model_required`."""

    reason = "model_required"


def family_kinds(family: str) -> tuple[str, ...]:
    if not isinstance(family, str) or family not in ALLOWED_KINDS:
        raise UnknownFamily(f"model family {_shown(family)} is not registered")
    return ALLOWED_KINDS[family]


def resolve_kind(family: str, recorded: RecordedBackend | None, *, model: str | None = None) -> str:
    """The backend kind a candidate of `family` uses: `legacy` without a record, otherwise the
    recorded kind if the registry allows it for the family and the model."""
    allowed = family_kinds(family)
    kind = "legacy" if recorded is None else recorded.kind
    if not _is_kind(kind):
        raise UnknownBackend(f"backend {_shown(kind)} is not registered (names only, never module paths)")
    if kind not in allowed:
        raise UnknownBackend(f"backend {kind!r} is not allowed for model family {family!r}")
    if recorded is not None and not _format_ok(kind, recorded.format):
        raise UnknownBackend(f"backend {kind!r} does not serve format {_shown(recorded.format)}")
    if model is not None and (not isinstance(model, str) or (family, kind, model) in REFUSED_MODELS):
        raise UnknownBackend(
            f"backend {kind!r} is refused for {family!r}/{_shown(model)} (conversion failed)"
        )
    if kind == "onnxruntime" and family in ONNX_MODELS and model not in ONNX_MODELS[family]:
        raise ModelRequired(
            f"model_required: onnxruntime for {family!r} only for {sorted(ONNX_MODELS[family])}, "
            f"got model {_shown(model)}"
        )
    return kind


def check_host(kind: str, *, machine: str | None = None) -> None:
    """`onnxruntime` runs on arm64 only; x86_64 stays on the native backend."""
    host = (machine if machine is not None else platform.machine()).lower()
    if kind in ARM64_ONLY_KINDS and host != "arm64":
        raise BackendUnavailable(f"backend {kind!r} is arm64-only here; this host is {host!r}")


def guard_process(kind: str, *, modules: Mapping[str, object] | None = None) -> None:
    """Native boosters run only in a process that never imported torch. Implementations (V02) must call
    this at load, warmup and predict, because torch can be imported after the backend was created;
    `create_backend` returns a `GuardedBackend` that does it for them. Conservative: only the fit after
    torch was measured to crash (S2-33, S2-34)."""
    loaded = sys.modules if modules is None else modules
    if kind in TORCH_FREE_KINDS and "torch" in loaded:
        raise BackendUnavailable(f"backend {kind!r} must run in a process that never imported torch")


class GuardedBackend:
    """Wraps a backend so that `guard_process` runs before every load, warmup and predict."""

    def __init__(
        self, inner: InferenceBackend, kind: str, *, modules: Mapping[str, object] | None = None
    ) -> None:
        self._inner, self._kind, self._modules = inner, kind, modules

    @property
    def info(self) -> BackendInfo:
        return self._inner.info

    def load(self, bundle_dir: Path, *, threads: int) -> None:
        guard_process(self._kind, modules=self._modules)
        self._inner.load(bundle_dir, threads=threads)

    def warmup(self) -> None:
        guard_process(self._kind, modules=self._modules)
        self._inner.warmup()

    def predict(self, batch: Batch) -> Batch:
        guard_process(self._kind, modules=self._modules)
        return self._inner.predict(batch)


def installed_kinds() -> frozenset[str]:
    return frozenset(_FACTORIES)


def _defined_in_package(factory: FunctionType) -> bool:
    """The function's code object lives in a file under this package directory. `__module__` is not
    consulted (it can be forged). This closes registration against data and against code written
    elsewhere; it is not a defence against hostile code running in the same process."""
    filename = inspect.getsourcefile(factory) or factory.__code__.co_filename
    try:
        path = Path(filename).resolve()
    except (OSError, ValueError):
        return False
    return path.is_file() and path.is_relative_to(_PACKAGE_DIR) and path != Path(__file__).resolve()


def install_factory(kind: str, factory: BackendFactory) -> None:
    """Bind the factory of a registered kind. The factory must be a plain function whose code is in a
    file of `mlops_factory/backends/` (other than this one); strings, module paths, classes, lambdas
    defined elsewhere, forged `__module__`s and a second, different factory for the same kind are
    refused. V02/V03 call this (or use `@backend_factory(kind)`); candidate data never reaches here."""
    if not _is_kind(kind) or kind == "legacy":
        raise UnknownBackend(f"cannot install a factory for {_shown(kind)}")
    if not isinstance(factory, FunctionType):
        raise UnknownBackend("a factory is a function defined in backends/, never a module path or class")
    if not _defined_in_package(factory):
        raise UnknownBackend("a factory must be defined in a file under mlops_factory/backends/")
    if kind in _FACTORIES and _FACTORIES[kind] is not factory:
        raise UnknownBackend(f"a factory for {kind!r} is already installed")
    _FACTORIES[kind] = factory


def backend_factory(kind: str) -> Callable[[BackendFactory], BackendFactory]:
    """Decorator form of `install_factory`."""

    def decorate(factory: BackendFactory) -> BackendFactory:
        install_factory(kind, factory)
        return factory

    return decorate


def create_backend(
    family: str,
    recorded: RecordedBackend | None,
    *,
    model: str | None = None,
    machine: str | None = None,
    modules: Mapping[str, object] | None = None,
) -> InferenceBackend:
    """A not-yet-loaded backend for the candidate: registry check, host check, process check, factory.
    The result is guarded: torch imported later still refuses load, warmup and predict.
    `legacy` has no factory: the case's own `load()` is the legacy path."""
    kind = resolve_kind(family, recorded, model=model)
    if kind == "legacy":
        raise BackendUnavailable("the legacy backend is the case's own load(); it has no factory")
    check_host(kind, machine=machine)
    guard_process(kind, modules=modules)
    factory = _FACTORIES.get(kind)
    if factory is None:
        raise BackendUnavailable(f"no implementation of backend {kind!r} is installed")
    return GuardedBackend(factory(), kind, modules=modules)


def verify_loaded(
    family: str, recorded: RecordedBackend | None, actual: BackendInfo, *, model: str | None = None
) -> str:
    """The load-time re-check: the record is allowed for the family and equals what was loaded.
    Returns the kind."""
    kind = resolve_kind(family, recorded, model=model)
    check_matches(recorded, actual)
    return kind
