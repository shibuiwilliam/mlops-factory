"""The fraud models of contracts/cases/fraud_demo/experiment.yaml (+ v2) and one scoring interface (U02, M02).

- `amount-rule` (baseline, `amount_threshold_rule`, json): the current method of the business
  contract — the larger the amount, the more suspicious. score = the (saturated) amount; nothing is
  fitted, so the rule is the same for every train set.
- `logreg-weighted` (`class_weighted_logistic_regression`, skops): StandardScaler +
  LogisticRegression(class_weight="balanced"), fitted on the as-of features of the train rows whose
  label was observed by the training cutoff. score = P(fraud), computed from the fitted coefficients
  feature by feature (element-wise only, so a row gets the same value in any batch size).
- `hgb-weighted` (`class_weighted_hist_gradient_boosting`, skops): HistGradientBoostingClassifier
  (class_weight="balanced", no early stopping — every labelled train row is used, none is held out
  at random), score = `predict_proba[:, 1]` (trees are evaluated per row).

- `xgboost` / `lightgbm` (M02, comparison models of experiment.v2: `xgboost_classifier_native_booster`,
  `lightgbm_classifier_native_booster`; loaders `xgboost_ubj` / `lightgbm_text`): native boosters fitted
  with M01's guarded API (`mlops_factory.tabular`: bounded deterministic params, one thread, native
  files only, never pickle) on the SAME feature matrix as the models above, so the forbidden columns,
  the time-consistent split and the as-of history are the pipeline's, unchanged. The class imbalance is
  handled like the other weighted models: `class_weight: balanced` is `scale_pos_weight = n_neg / n_pos`
  of the fitted rows (the ratio sklearn's "balanced" gives the positive class), refused above M01's bound
  rather than clamped. The boosters run only in a process that never imported torch before them (M01's
  guard raises `TabularProcessError` otherwise); the train stage process is such a process.

Every score is larger = more likely fraud (`FRAUD_SCORE_DIRECTION`). Models are fitted on frames
with `FEATURE_NAMES` columns, so `feature_names_in_` documents and enforces the inputs. Saved with
skops (never pickle/joblib); `TRUSTED_TYPES` is the approved allowlist per model, loading refuses any
other type an archive asks for. The written archive is re-loaded and must score a probe identically.
"""

from __future__ import annotations

import tempfile
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import ThreadpoolController

from mlops_factory.cases.fraud_demo import features as ft
from mlops_factory.cases.fraud_demo.artifacts import ArtifactError, canonical_skops, json_bytes, read_json
from mlops_factory.skops_io import skops_io

if TYPE_CHECKING:
    from mlops_factory.tabular import TabularParams

sio = skops_io()  # without importing torch (mlops_factory/skops_io.py)

AMOUNT_RULE, LOGREG, HGB = "amount-rule", "logreg-weighted", "hgb-weighted"
XGBOOST, LIGHTGBM = "xgboost", "lightgbm"
BOOSTERS: tuple[str, ...] = (XGBOOST, LIGHTGBM)  # native boosters (M02): candidate.v2 only
FAMILIES: dict[str, str] = {
    AMOUNT_RULE: "amount_threshold_rule",
    LOGREG: "class_weighted_logistic_regression",
    HGB: "class_weighted_hist_gradient_boosting",
    XGBOOST: "xgboost_classifier_native_booster",
    LIGHTGBM: "lightgbm_classifier_native_booster",
}
# experiment-contract model id -> (file name, loader); loaders match the case's experiment.yaml
MODEL_FILES: dict[str, tuple[str, str]] = {
    AMOUNT_RULE: ("model.json", "json"),
    LOGREG: ("model.skops", "skops"),
    HGB: ("model.skops", "skops"),
    XGBOOST: ("model.ubj", "xgboost_ubj"),
    LIGHTGBM: ("model.txt", "lightgbm_text"),
}
TRUSTED_TYPES: dict[str, tuple[str, ...]] = {
    AMOUNT_RULE: (),
    LOGREG: (),  # Pipeline, StandardScaler and LogisticRegression are trusted by skops itself
    HGB: ("sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",),
    XGBOOST: (),  # native files: no skops types
    LIGHTGBM: (),
}
DEFAULTS: dict[str, dict[str, Any]] = {
    AMOUNT_RULE: {},
    LOGREG: {"C": 1.0, "class_weight": "balanced", "max_iter": 2000},
    HGB: {
        "class_weight": "balanced",
        "learning_rate": 0.05,
        "max_iter": 100,
        "max_leaf_nodes": 8,
        "min_samples_leaf": 40,
        "l2_regularization": 1.0,
    },
    # comparable capacity to hgb-weighted (8 leaves, 100 rounds, rate 0.05, leaf size 40, L2 1);
    # names and ranges are M01's bounded `XGBoostParams` / `LightGBMParams` (experiment.v2 `tuning`)
    XGBOOST: {
        "class_weight": "balanced",
        "n_estimators": 100,
        "learning_rate": 0.05,
        "max_depth": 3,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "reg_lambda": 1.0,
        "min_child_weight": 1.0,
    },
    LIGHTGBM: {
        "class_weight": "balanced",
        "n_estimators": 100,
        "learning_rate": 0.05,
        "num_leaves": 8,
        "min_data_in_leaf": 40,
        "feature_fraction": 1.0,
        "bagging_fraction": 1.0,
        "lambda_l2": 1.0,
    },
}
# Boosters train on one thread (like `OneThread` for the sklearn models: the resource rule is one training
# at a time, and M01 shows the same predictions for 1 and 4 threads) and are checked against this profile.
BOOSTER_THREADS = 1
BOOSTER_PROFILE = "lite"
STAGE_OWNED = frozenset({"objective", "seed", "n_jobs", "scale_pos_weight"})  # not settable by params
RULE_DOC: dict[str, Any] = {
    "family": FAMILIES[AMOUNT_RULE],
    "score": "amount (saturated at features.AMOUNT_CAP)",
    "feature": "amount",
    "version": 1,
}
AMOUNT_INDEX = ft.FEATURE_NAMES.index("amount")


def _tabular() -> Any:
    """M01's `mlops_factory.tabular`, imported on the first booster use only. Importing it imports xgboost and
    lightgbm, which cannot share a process with torch (M01 guard, measured 2026-11-21), so the fraud package,
    the v1 models and the pytest process never import it."""
    import mlops_factory.tabular as tabular

    return tabular


def _model_library(model: Any) -> str:
    from mlops_factory.tabular.io import model_library

    return str(model_library(model))


def _n_features(model: Any) -> int:
    from mlops_factory.tabular.train import n_features

    return int(n_features(model))


class Scorer(Protocol):
    def score(self, x: np.ndarray) -> np.ndarray: ...


_STATE = threading.local()  # per thread: active users and the limiter that restores the thread's value


class OneThread:
    """Limit OpenMP to one thread while at least one user of the *calling thread* is inside.

    scikit-learn's HistGradientBoosting parallelizes with OpenMP; on a busy Mac the spinning threads
    made a 0.4 s fit take minutes. Results do not depend on the thread count; one training at a time
    is the resource rule (CLAUDE.md §3). OpenMP's thread count is a per-thread setting (libomp: a
    limit set in one Python thread is not seen by another, checked 2026-11-15), so the state is kept
    per thread with a reference count: the first user applies the limit, the last one to leave restores
    the thread's original value, whatever order overlapping users leave in (serving runs inference in
    threads). A reviewer's interleaving of two independent limiters left OpenMP at 1 thread for good.

    The controller is built anew by each first user (a scan costs ~0.3 ms): one cached at the first use
    does not know an OpenMP runtime loaded later (LightGBM, XGBoost) and would leave it unlimited."""

    def __enter__(self) -> OneThread:
        users = getattr(_STATE, "users", 0)
        if users == 0:
            _STATE.limiter = ThreadpoolController().limit(limits=1, user_api="openmp")
        _STATE.users = users + 1
        return self

    def __exit__(self, *exc: object) -> None:
        users = getattr(_STATE, "users", 0)
        if users <= 0:  # pragma: no cover - an exit without an enter
            raise RuntimeError("OneThread exited more often than entered")
        _STATE.users = users - 1
        if users == 1:
            limiter, _STATE.limiter = _STATE.limiter, None
            limiter.restore_original_limits()


def one_thread() -> OneThread:
    return OneThread()


def _frame(x: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(np.asarray(x, dtype=np.float64), columns=list(ft.FEATURE_NAMES))


def _check_matrix(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(ft.FEATURE_NAMES):
        raise ValueError(f"need an (n, {len(ft.FEATURE_NAMES)}) feature matrix, got {arr.shape}")
    return arr


@dataclass(frozen=True)
class AmountRule:
    def score(self, x: np.ndarray) -> np.ndarray:
        return np.array(_check_matrix(x)[:, AMOUNT_INDEX], dtype=np.float64)


@dataclass(frozen=True)
class LogRegScorer:
    model: Pipeline

    def score(self, x: np.ndarray) -> np.ndarray:
        arr = _check_matrix(x)
        scaler: StandardScaler = self.model.named_steps["scale"]
        lr: LogisticRegression = self.model.named_steps["model"]
        xs = (arr - scaler.mean_) / scaler.scale_
        z = np.full(arr.shape[0], float(lr.intercept_[0]), dtype=np.float64)
        for j, c in enumerate(lr.coef_[0].tolist()):  # element-wise, in a fixed order
            z = z + xs[:, j] * c
        return np.asarray(expit(z), dtype=np.float64)


@dataclass(frozen=True)
class HGBScorer:
    model: HistGradientBoostingClassifier

    def score(self, x: np.ndarray) -> np.ndarray:
        arr = _check_matrix(x)
        if arr.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)
        with one_thread():
            return np.asarray(self.model.predict_proba(_frame(arr))[:, 1], dtype=np.float64)


def model_params(model_id: str, given: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {**DEFAULTS[model_id], **dict(given or {})}


def balanced_weight(y: np.ndarray) -> float:
    """`scale_pos_weight` that equals sklearn's `class_weight="balanced"` for the positive class:
    (n / (2 n_pos)) / (n / (2 n_neg)) = n_neg / n_pos."""
    labels = np.asarray(y, dtype=np.int64)
    pos = int((labels == 1).sum())
    neg = int((labels == 0).sum())
    if pos == 0 or neg == 0:
        raise ValueError("class weights need both classes")
    return neg / pos


def booster_params(model_id: str, given: Mapping[str, Any], *, seed: int, y: np.ndarray) -> TabularParams:
    """M01's validated, bounded parameters of a fraud booster. Raises `ValueError` for an unknown name,
    an out-of-range value, an unknown `class_weight`, or an imbalance above the `scale_pos_weight` bound
    (nothing is clamped: a silently weaker weight would not be the model the params describe)."""
    p = dict(given)
    owned = sorted(set(p) & STAGE_OWNED)
    if (
        owned
    ):  # the stage decides these: a params file cannot (a seed is the contract's, the weight is derived)
        raise ValueError(f"{model_id}: {owned} are set by the stage, not by params")
    class_weight = p.pop("class_weight", None)
    if class_weight == "balanced":
        p["scale_pos_weight"] = balanced_weight(y)
    elif class_weight not in (None, "none"):
        raise ValueError(f"{model_id}: class_weight must be 'balanced' or 'none', got {class_weight!r}")
    p.update({"objective": "binary", "seed": int(seed), "n_jobs": BOOSTER_THREADS})
    cls = _tabular().XGBoostParams if model_id == XGBOOST else _tabular().LightGBMParams
    try:
        params: TabularParams = cls.model_validate(p)
    except ValueError as exc:  # pydantic's ValidationError is a ValueError: names and bounds, no data
        raise ValueError(f"{model_id}: parameters refused: {exc}") from exc
    _tabular().validate_within_profile(params, BOOSTER_PROFILE)
    return params


def fit(model_id: str, x: np.ndarray, y: np.ndarray, *, seed: int, params: Mapping[str, Any]) -> Any:
    """Fit one model on the labelled train rows (`y` in {0, 1}). The amount rule fits nothing."""
    arr = _check_matrix(x)
    yy = np.asarray(y, dtype=np.int64)
    if model_id == AMOUNT_RULE:
        return AmountRule()
    if arr.shape[0] != yy.size or yy.size < 2 or not np.isin(yy, [0, 1]).all() or np.unique(yy).size < 2:
        raise ValueError("need at least two labelled rows of both classes to fit")
    p = model_params(model_id, params)
    if model_id == LOGREG:
        model = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=float(p["C"]), class_weight=p["class_weight"], max_iter=int(p["max_iter"])
                    ),
                ),
            ]
        )
        with one_thread():
            return model.fit(_frame(arr), yy)
    if model_id in BOOSTERS:
        return _tabular().fit(booster_params(model_id, p, seed=seed, y=yy), arr, yy, profile=BOOSTER_PROFILE)
    if model_id == HGB:
        hgb = HistGradientBoostingClassifier(
            class_weight=p["class_weight"],
            learning_rate=float(p["learning_rate"]),
            max_iter=int(p["max_iter"]),
            max_leaf_nodes=int(p["max_leaf_nodes"]),
            min_samples_leaf=int(p["min_samples_leaf"]),
            l2_regularization=float(p["l2_regularization"]),
            early_stopping=False,
            random_state=int(seed),
        )
        with one_thread():
            return hgb.fit(_frame(arr), yy)
    raise ValueError(f"unknown fraud model {model_id!r}")


@dataclass(frozen=True)
class BoosterScorer:
    """P(fraud) of a native booster through M01's `tabular.predict` (one thread, profile-checked)."""

    model: Any

    def score(self, x: np.ndarray) -> np.ndarray:
        arr = _check_matrix(x)
        if arr.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)
        scores: np.ndarray = _tabular().predict(
            self.model, arr, profile=BOOSTER_PROFILE, n_jobs=BOOSTER_THREADS
        )
        return scores


def scorer(model_id: str, model: Any) -> Scorer:
    if model_id == AMOUNT_RULE:
        return AmountRule()
    if model_id in BOOSTERS:
        return BoosterScorer(model)
    if model_id == LOGREG:
        return LogRegScorer(model)
    if model_id == HGB:
        return HGBScorer(model)
    raise ValueError(f"unknown fraud model {model_id!r}")


def fit_info(model_id: str, model: Any, y: np.ndarray | None = None) -> dict[str, Any]:
    if model_id in BOOSTERS:
        info: dict[str, Any] = {
            "n_iter": int(model.num_boosted_rounds() if model_id == XGBOOST else model.num_trees()),
            "n_features": _n_features(model),
            "library": model_id,
            "library_version": _tabular().booster_versions()[model_id],
        }
        if y is not None:
            info["balanced_scale_pos_weight"] = balanced_weight(y)
        return info
    if model_id == LOGREG:
        lr = model.named_steps["model"]
        n_iter = int(np.max(lr.n_iter_))
        return {"n_iter": n_iter, "converged": n_iter < int(lr.max_iter)}
    if model_id == HGB:
        return {"n_iter": int(model.n_iter_)}
    return {}


def _probe() -> np.ndarray:
    k = len(ft.FEATURE_NAMES)
    return np.vstack([np.zeros(k), np.linspace(0.0, 30.0, k), np.full(k, 1.0e6), np.arange(k, dtype=float)])


def to_bytes(model_id: str, model: Any) -> bytes:
    if model_id == AMOUNT_RULE:
        return json_bytes(RULE_DOC)
    if model_id in BOOSTERS:
        return _booster_bytes(model_id, model)
    data = canonical_skops(sio.dumps(model))
    check = loads(model_id, data)  # the renumbered archive must score exactly like the fitted model
    if not np.array_equal(scorer(model_id, check).score(_probe()), scorer(model_id, model).score(_probe())):
        raise ArtifactError("canonical skops archive does not reproduce the model's scores")
    return data


def _booster_bytes(model_id: str, model: Any) -> bytes:
    """The native file of `model` (M01 `save_model`: format-verified, UBJSON / LightGBM text). The file
    is read back through `load_model` pinned to the digest `save_model` returned (these are the bytes
    this package just wrote) and must score a probe exactly like the fitted model."""
    name = MODEL_FILES[model_id][0]
    with tempfile.TemporaryDirectory(prefix="fraud-booster-") as tmp:
        path = Path(tmp) / name
        digest = _tabular().save_model(model, path)
        data = path.read_bytes()
        reloaded = _tabular().load_model(path, expected_digest=digest)
    probe = _probe()
    if not np.array_equal(BoosterScorer(reloaded).score(probe), BoosterScorer(model).score(probe)):
        raise ArtifactError("the native model file does not reproduce the model's scores")
    return data


def loads(model_id: str, data: bytes, trusted: tuple[str, ...] | None = None) -> Any:
    if model_id in BOOSTERS:
        raise ArtifactError(
            f"{model_id} is a native booster file: it loads from a path with a pinned digest "
            "(`load_scorer(..., digest=...)`), never from unverified bytes"
        )
    allowed = set(TRUSTED_TYPES[model_id]) if trusted is None else set(trusted) & set(TRUSTED_TYPES[model_id])
    present = sorted(set(sio.get_untrusted_types(data=data)))
    outside = [t for t in present if t not in allowed]
    if outside:
        raise ArtifactError(f"skops archive needs types outside the approved allowlist: {outside}")
    model = sio.loads(data, trusted=present)
    want = Pipeline if model_id == LOGREG else HistGradientBoostingClassifier
    if not isinstance(model, want):
        raise ArtifactError(f"skops archive holds {type(model).__name__}, not {want.__name__}")
    if model_id == LOGREG:
        steps = [(name, type(step).__name__) for name, step in model.steps]
        if steps != [("scale", "StandardScaler"), ("model", "LogisticRegression")]:
            raise ArtifactError(f"unexpected pipeline steps {steps}")
    names = [str(n) for n in getattr(model, "feature_names_in_", [])]
    if names != list(ft.FEATURE_NAMES):
        raise ArtifactError(f"model was fitted on {names}, expected {list(ft.FEATURE_NAMES)}")
    return model


def load_scorer(
    model_id: str, path: Path, trusted: tuple[str, ...] | None = None, *, digest: str | None = None
) -> Scorer:
    """A scorer from a saved model file. For a booster, `digest` pins the file's bytes (the digest the
    train stage recorded: M01 `load_model(expected_digest=...)`); without it the file is untrusted and a
    sacrificial child process probes it first (slow, safe). A format or digest problem is a
    `PredictorLoadError` (`ModelFormatError`)."""
    if model_id == AMOUNT_RULE:
        doc = read_json(path)
        if doc != RULE_DOC:
            raise ArtifactError(f"{path.name} is not the amount rule {RULE_DOC['version']}")
        return AmountRule()
    if model_id not in MODEL_FILES:
        raise ValueError(f"unknown fraud model {model_id!r}")
    if model_id in BOOSTERS:
        booster = _tabular().load_model(path, expected_digest=digest)
        if _model_library(booster) != model_id:
            raise ArtifactError(f"{path.name} holds a {_model_library(booster)} model, not {model_id}")
        width = _n_features(booster)
        if width != len(ft.FEATURE_NAMES):
            raise ArtifactError(
                f"{path.name} expects {width} features, the fraud rows have {len(ft.FEATURE_NAMES)}"
            )
        return BoosterScorer(booster)
    return scorer(model_id, loads(model_id, path.read_bytes(), trusted))
