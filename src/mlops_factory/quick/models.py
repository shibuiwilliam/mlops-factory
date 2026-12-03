"""The models of Quick modeling: two baselines and the candidate families (design 18 sections 5.8, 7).

Baselines, never tuned:

- `dummy`: classification gives the class priors of the training rows as probabilities (the hard class is
  the most frequent one, which makes the multiclass `log_loss` computable); regression gives the training
  median.
- `linear`: `LogisticRegression(C=1, max_iter=2000)` or `Ridge(alpha=1)` (family `logistic` / `ridge`).

Candidate families by task: binary `logistic`, `hgb`, `lightgbm`, `xgboost`; multiclass `logistic`, `hgb`
(the boosters' objectives are binary and regression only); regression `ridge`, `hgb`, `lightgbm`,
`xgboost`. LightGBM and XGBoost are used only when `boosters.available_boosters()` says so, and only
through the repository's `mlops_factory.tabular` package (native API, bounded parameters, native files, no
pickle). `hgb` always has an explicit `random_state` derived from the seed and `early_stopping=False`.

Label contract. Labels are integers and the CALLER (the pipeline) encodes them: binary positive class -> 1,
every other value -> 0; multiclass 0..K-1 in class order (the profile step decided both). `n_classes` is
REQUIRED for multiclass (`make_model`, `make_baseline`) and is 2 for binary: it is never inferred from the
training labels (a training set may lack the top class). A label outside 0..n_classes-1 is a
`QuickError(internal_error)`. `n_classes` is stored on the model, saved with it and restored by `load_model`.
`predict_scores` returns what `metrics` consumes: the positive-class probability (binary), the (n, K)
probability matrix (multiclass; the width is always `n_classes`, a class absent from training has
probability 0) or the values (regression).

`n_jobs` is cut to the profile's `cpu_threads` for EVERY family; `thread_limits` uses the cut value.

The model digest contract: a `test_claim` must declare digests of BOTH the estimator file (`save_model`)
and the feature transformer file (`features.save_features`); `metrics.model_bundle_digest(model_digest,
features_digest)` is the one digest of the pair.

Models are saved with skops through `mlops_factory.skops_io` (never a plain `import skops.io`, which pulls
torch) or, for the boosters, with `tabular.save_model`; both return the SHA-256 digest of the file.
"""

from __future__ import annotations

import warnings
import zlib
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge

from mlops_factory.canonical import digest_bytes
from mlops_factory.quick.errors import QuickError, Reason
from mlops_factory.quick.manifest import atomic_write_bytes
from mlops_factory.quick.results import TaskKind
from mlops_factory.skops_io import skops_io

FamilyName = Literal["dummy", "logistic", "ridge", "hgb", "lightgbm", "xgboost"]

# design 18 section 7.2: the order trials are allocated in (`linear` stands for logistic / ridge)
FAMILY_PRIORITY: tuple[str, ...] = ("hgb", "linear", "lightgbm", "xgboost")
# design 18 section 7.4: the simpler family wins a tie on the validation metric
TIE_BREAK_ORDER: tuple[str, ...] = ("linear", "hgb", "lightgbm", "xgboost")
BOOSTER_FAMILIES: tuple[str, ...] = ("lightgbm", "xgboost")
SKLEARN_SUFFIX = ".skops"
BOOSTER_SUFFIX = {"xgboost": ".ubj", "lightgbm": ".txt"}
LOGISTIC_MAX_ITER = 2000  # >= 1000 (design 18 decision 48)
_TRUSTED_PREFIXES = ("sklearn.", "numpy.")
_MAX_SEED = 2**31 - 1


@dataclass(frozen=True)
class ParamSpec:
    """One searched parameter: the argument name, its concept (design 18 section 7.3) and its range."""

    name: str
    concept: str
    low: float
    high: float
    log: bool = False
    integer: bool = False


SEARCH_SPACES: dict[str, tuple[ParamSpec, ...]] = {
    "hgb": (
        ParamSpec("learning_rate", "learning_rate", 0.01, 0.3, log=True),
        ParamSpec("max_iter", "iterations", 50, 400, integer=True),
        ParamSpec("max_leaf_nodes", "max_leaves", 8, 64, integer=True),
        ParamSpec("min_samples_leaf", "min_leaf_samples", 5, 50, integer=True),
        ParamSpec("l2_regularization", "l2", 1e-3, 10.0, log=True),
    ),
    "lightgbm": (
        ParamSpec("n_estimators", "trees", 50, 500, integer=True),
        ParamSpec("learning_rate", "learning_rate", 0.01, 0.3, log=True),
        ParamSpec("num_leaves", "leaves", 8, 64, integer=True),
        ParamSpec("min_data_in_leaf", "min_leaf_data", 5, 50, integer=True),
        ParamSpec("bagging_fraction", "row_fraction", 0.6, 1.0),
        ParamSpec("feature_fraction", "column_fraction", 0.6, 1.0),
        ParamSpec("lambda_l2", "l2", 1e-3, 10.0, log=True),
    ),
    "xgboost": (
        ParamSpec("n_estimators", "trees", 50, 500, integer=True),
        ParamSpec("learning_rate", "learning_rate", 0.01, 0.3, log=True),
        ParamSpec("max_depth", "depth", 2, 8, integer=True),
        ParamSpec("min_child_weight", "min_child_weight", 1, 10),
        ParamSpec("subsample", "row_fraction", 0.6, 1.0),
        ParamSpec("colsample_bytree", "column_fraction", 0.6, 1.0),
        ParamSpec("reg_lambda", "l2", 1e-3, 10.0, log=True),
    ),
    "logistic": (ParamSpec("C", "inverse_regularisation", 1e-3, 100.0, log=True),),
    "ridge": (ParamSpec("alpha", "alpha", 1e-3, 1000.0, log=True),),
}


# --------------------------------------------------------------------------------------- the registry


def linear_family(task: TaskKind) -> Literal["logistic", "ridge"]:
    return "ridge" if task == "regression" else "logistic"


def candidate_families(task: TaskKind) -> tuple[str, ...]:
    """Every candidate family of the task (the boosters included, whether or not they are available)."""
    if task == "multiclass":
        return ("logistic", "hgb")
    return (linear_family(task), "hgb", "lightgbm", "xgboost")


def available_families(task: TaskKind, boosters_ok: bool) -> tuple[str, ...]:
    """The families that can be searched, in allocation order (hgb, linear, lightgbm, xgboost).

    The boosters are left out (and not counted in F) when `boosters_ok` is False and for multiclass.
    """
    linear = linear_family(task)
    out: list[str] = []
    for slot in FAMILY_PRIORITY:
        family = linear if slot == "linear" else slot
        if family not in candidate_families(task):
            continue
        if family in BOOSTER_FAMILIES and not boosters_ok:
            continue
        out.append(family)
    return tuple(out)


def tie_break_rank(family: str) -> int:
    """0 for the simplest family (logistic, ridge), then hgb, lightgbm, xgboost; lower wins a tie."""
    slot = "linear" if family in ("logistic", "ridge") else family
    return TIE_BREAK_ORDER.index(slot)


def derive_seed(seed: int, family: str) -> int:
    """A seed for a family, derived from the run seed (stable across processes and versions of Python)."""
    mixed = np.random.SeedSequence([int(seed), zlib.crc32(family.encode("utf-8"))]).generate_state(1)
    return int(mixed[0]) & _MAX_SEED


# ------------------------------------------------------------------------------------------ the model


@contextmanager
def thread_limits(n_jobs: int) -> Generator[None]:
    """Bound the BLAS and OpenMP threads of scikit-learn with `threadpoolctl` when it is importable."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        yield
        return
    with threadpool_limits(limits=max(1, int(n_jobs))):
        yield


@dataclass
class QuickModel:
    """A model of one family, unfitted until `fit`. `n_classes` is 2 (binary), the given K (multiclass) or
    None (regression); it is never inferred from the training labels."""

    family: str
    task: TaskKind
    seed: int
    n_jobs: int
    profile: str
    params: dict[str, float | int] = field(default_factory=dict)
    n_classes: int | None = None
    estimator: Any = None
    booster: Any = None
    booster_params: Any = None
    converged: bool | None = None

    @property
    def is_booster(self) -> bool:
        return self.family in BOOSTER_FAMILIES

    @property
    def fitted(self) -> bool:
        return self.estimator is not None or self.booster is not None

    def fit(self, X: np.ndarray, y: np.ndarray) -> QuickModel:
        """Fit on the training rows (float matrix, integer labels or float targets). Returns self."""
        x = np.asarray(X, dtype=np.float64)
        target = np.asarray(y)
        _check_labels(self, target)
        if self.is_booster:
            from mlops_factory import tabular

            self.booster = tabular.fit(self.booster_params, x, target, profile=self.profile)
            return self
        estimator = _estimator(self)
        with thread_limits(self.n_jobs), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            estimator.fit(x, target)
        self.converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        self.estimator = estimator
        return self

    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        return predict_scores(self, X, self.task)


def _bad(why: str) -> QuickError:
    return QuickError(Reason.internal_error, step="models", why=why)


def _check_n_classes(task: TaskKind, n_classes: int | None) -> int | None:
    """2 for binary (a given value must be 2), K >= 2 for multiclass (required), None for regression."""
    if task == "regression":
        if n_classes is not None:
            raise _bad("n_classes_for_regression")
        return None
    if task == "binary":
        if n_classes not in (None, 2):
            raise _bad("n_classes_not_two")
        return 2
    if n_classes is None or int(n_classes) < 2:
        raise _bad("n_classes_required")
    return int(n_classes)


def _check_labels(model: QuickModel, target: np.ndarray) -> None:
    """Classification labels must be integers in 0..n_classes-1 (the caller encodes them)."""
    if model.task == "regression":
        return
    if model.n_classes is None or target.size == 0 or target.ndim != 1:
        raise _bad("labels_invalid")
    if target.dtype.kind not in "iub" and (
        target.dtype.kind != "f" or not np.array_equal(target, np.floor(target))
    ):
        raise _bad("labels_not_integer")
    if bool(np.isnan(target.astype(np.float64)).any()):
        raise _bad("labels_not_integer")
    if int(target.min()) < 0 or int(target.max()) >= model.n_classes:
        raise _bad("label_outside_n_classes")


def _cpu_cap(profile: str) -> int:
    """The profile's `cpu_threads` (an unknown profile is `QuickError(invalid_argument)`)."""
    from mlops_factory.quick.limits import limits_for

    return limits_for(profile).cpu_threads


def _estimator(model: QuickModel) -> Any:
    family, task, p = model.family, model.task, model.params
    state = derive_seed(model.seed, family)
    if family == "dummy":
        return (
            DummyRegressor(strategy="median") if task == "regression" else DummyClassifier(strategy="prior")
        )
    if family == "logistic":
        return LogisticRegression(C=float(p.get("C", 1.0)), max_iter=LOGISTIC_MAX_ITER)
    if family == "ridge":
        return Ridge(alpha=float(p.get("alpha", 1.0)))
    if family == "hgb":
        kwargs: dict[str, Any] = {
            "learning_rate": float(p.get("learning_rate", 0.1)),
            "max_iter": int(p.get("max_iter", 100)),
            "max_leaf_nodes": int(p.get("max_leaf_nodes", 31)),
            "min_samples_leaf": int(p.get("min_samples_leaf", 20)),
            "l2_regularization": float(p.get("l2_regularization", 0.0)),
            "early_stopping": False,
            "random_state": state,
        }
        if task == "regression":
            return HistGradientBoostingRegressor(**kwargs)
        return HistGradientBoostingClassifier(**kwargs)
    raise ValueError("unknown family")


def _check_params(family: str, params: Mapping[str, float | int]) -> dict[str, float | int]:
    allowed = {spec.name for spec in SEARCH_SPACES.get(family, ())}
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise ValueError(f"unknown parameters for {family}: {unknown}")  # names only, never values
    return dict(params)


def _booster_params(
    family: str, task: TaskKind, params: Mapping[str, float | int], seed: int, n_jobs: int, profile: str
) -> Any:
    from mlops_factory.tabular import LightGBMParams, XGBoostParams, clamp_n_jobs

    cls = LightGBMParams if family == "lightgbm" else XGBoostParams
    try:
        return cls.model_validate(
            {
                **params,
                "objective": "binary" if task == "binary" else "regression",
                "seed": derive_seed(seed, family),
                "n_jobs": clamp_n_jobs(n_jobs, profile),
            }
        )
    except Exception as exc:  # noqa: BLE001 - only the field names of the refusal are kept
        fields = sorted({str(e["loc"][0]) for e in getattr(exc, "errors", lambda: [])() if e.get("loc")})
        raise ValueError(f"parameters refused for {family}: {fields}") from None


def make_model(
    family: str,
    task: TaskKind,
    params: Mapping[str, float | int] | None,
    seed: int,
    n_jobs: int,
    *,
    n_classes: int | None = None,
    profile: str = "lite",
) -> QuickModel:
    """An unfitted model of a family. `params` use the argument names of `SEARCH_SPACES`.

    `n_jobs` is cut to the profile's `cpu_threads` for every family. `n_classes` is required for multiclass
    (`QuickError(internal_error)` without it). A booster for multiclass, or a family the task does not have,
    is a `ValueError`; so is an unknown parameter name.
    """
    if family == "dummy":
        values: dict[str, float | int] = _check_params("dummy", params or {})
    else:
        if family not in candidate_families(task):
            raise ValueError(f"family {family} is not a candidate for task {task}")
        values = _check_params(family, params or {})
    k = _check_n_classes(task, n_classes)
    model = QuickModel(
        family=family,
        task=task,
        seed=int(seed),
        n_jobs=max(1, min(int(n_jobs), _cpu_cap(profile))),
        profile=profile,
        params=values,
        n_classes=k,
    )
    if model.is_booster:
        model.booster_params = _booster_params(family, task, values, seed, model.n_jobs, profile)
        model.n_jobs = int(model.booster_params.n_jobs)
    return model


def make_baseline(
    name: Literal["dummy", "linear"],
    task: TaskKind,
    seed: int,
    n_jobs: int = 1,
    *,
    n_classes: int | None = None,
    profile: str = "lite",
) -> QuickModel:
    """`dummy` (priors or median) or `linear` (LogisticRegression C=1 / Ridge alpha=1): untuned.
    `n_classes` is required for multiclass."""
    family = "dummy" if name == "dummy" else linear_family(task)
    return make_model(family, task, {}, seed, n_jobs, n_classes=n_classes, profile=profile)


def needs_scaling(family: str) -> bool:
    """Linear models read standardised numbers (`features.build_feature_plan(for_linear=True)`)."""
    return family in ("logistic", "ridge")


# ------------------------------------------------------------------------------------------ predicting


def _class_columns(proba: np.ndarray, classes: np.ndarray, n_classes: int) -> np.ndarray:
    """The probability matrix with one column per class 0..K-1 (a class the fit never saw gets 0)."""
    out = np.zeros((proba.shape[0], n_classes), dtype=np.float64)
    for column, label in enumerate(np.asarray(classes).astype(np.int64)):
        if 0 <= label < n_classes:
            out[:, label] = proba[:, column]
    return out


def predict_scores(model: QuickModel, X: np.ndarray, task: TaskKind) -> np.ndarray:
    """Binary: P(class 1), shape (n,). Multiclass: probabilities, shape (n, K), column k = class k.
    Regression: values, shape (n,). All float64."""
    if task != model.task:
        raise ValueError("the task is not the model's task")
    if not model.fitted:
        raise ValueError("the model is not fitted")
    x = np.asarray(X, dtype=np.float64)
    if model.is_booster:
        from mlops_factory import tabular

        return np.asarray(
            tabular.predict(model.booster, x, profile=model.profile, n_jobs=model.n_jobs), dtype=np.float64
        )
    estimator = model.estimator
    with thread_limits(model.n_jobs):
        if task == "regression":
            return np.asarray(estimator.predict(x), dtype=np.float64)
        proba = np.asarray(estimator.predict_proba(x), dtype=np.float64)
    k = int(model.n_classes or 0)
    if k < 2:
        raise _bad("n_classes_missing")
    matrix = _class_columns(proba, np.asarray(estimator.classes_), k)
    return matrix[:, 1].copy() if task == "binary" else matrix


# ------------------------------------------------------------------------------------------ persistence


def model_path(directory: str | Path, stem: str, family: str) -> Path:
    suffix = BOOSTER_SUFFIX.get(family, SKLEARN_SUFFIX)
    return Path(directory) / f"{stem}{suffix}"


def save_model(model: QuickModel, directory: str | Path, stem: str) -> tuple[Path, str]:
    """Save a fitted model below `directory` and return (path, digest). No pickle, no joblib.

    scikit-learn models use skops (through `mlops_factory.skops_io`); a booster is written by
    `tabular.save_model` in its native format (`.ubj` XGBoost, `.txt` LightGBM).
    """
    if not model.fitted:
        raise ValueError("the model is not fitted")
    path = model_path(directory, stem, model.family)
    if model.is_booster:
        from mlops_factory import tabular

        return path, tabular.save_model(model.booster, path)
    data = skops_io().dumps({"estimator": model.estimator, "n_classes": model.n_classes})
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(path, data)
    return path, digest_bytes(data)


def load_model(
    path: str | Path,
    *,
    family: str,
    task: TaskKind,
    seed: int = 0,
    n_jobs: int = 1,
    profile: str = "lite",
    n_classes: int | None = None,
    expected_digest: str | None = None,
) -> QuickModel:
    """Load a model saved by `save_model`; the file's digest must equal `expected_digest` when it is given.

    `n_classes` is restored from the file (a scikit-learn file stores it; a booster is binary or regression,
    so it is implied by the task). A caller's `n_classes` that disagrees is `QuickError(run_corrupt)`.
    A scikit-learn file may contain only scikit-learn and numpy types. A booster file is parsed by
    `tabular.load_model` (format allowlist; a file without `expected_digest` is probed in a child process).
    """
    if n_classes is not None:
        _check_n_classes(task, n_classes)  # a caller's value must at least fit the task
    model = QuickModel(
        family=family,
        task=task,
        seed=int(seed),
        n_jobs=max(1, min(int(n_jobs), _cpu_cap(profile))),
        profile=profile,
    )
    if model.is_booster:
        from mlops_factory import tabular

        model.n_classes = 2 if task == "binary" else None
        model.booster = tabular.load_model(path, expected_digest=expected_digest)
        return model
    data = Path(path).read_bytes()
    if expected_digest is not None and digest_bytes(data) != expected_digest:
        raise QuickError(Reason.run_corrupt, why="model_digest_mismatch")
    sio = skops_io()
    try:
        present = sorted(set(sio.get_untrusted_types(data=data)))
        if any(not t.startswith(_TRUSTED_PREFIXES) for t in present):
            raise QuickError(Reason.run_corrupt, why="model_untrusted_type")
        loaded = sio.loads(data, trusted=present)
        estimator = loaded["estimator"]
        stored = loaded["n_classes"]
    except QuickError:
        raise
    except Exception:  # noqa: BLE001 - the library text may echo content
        raise QuickError(Reason.run_corrupt, why="model_unreadable") from None
    stored_k = None if stored is None else int(stored)
    consistent = (
        stored_k is None
        if task == "regression"
        else stored_k == 2
        if task == "binary"
        else stored_k is not None and stored_k >= 2
    )
    if not consistent:
        raise QuickError(Reason.run_corrupt, why="model_n_classes_mismatch")
    if n_classes is not None and stored_k != n_classes:
        raise QuickError(Reason.run_corrupt, why="model_n_classes_mismatch")
    model.n_classes = stored_k
    model.estimator = estimator
    return model
