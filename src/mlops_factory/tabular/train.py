"""Fit and predict with the native Booster API (M01). Preprocessing stays outside (skops Pipeline).

`xgboost.train` / `lightgbm.train` return a native Booster that is saved only through `io.save_model`;
the scikit-learn wrappers (whose persistence is pickle) are not used. Every call first runs
`ensure_safe_process()` (torch-before-booster guard) and takes the profile explicitly: the thread
count is never above the profile's CPU limit, and a request above it is refused, not clamped.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any

import numpy as np

from mlops_factory.profiles import Profile
from mlops_factory.tabular.io import model_library
from mlops_factory.tabular.params import (
    LightGBMParams,
    TabularParams,
    TabularParamsError,
    thread_limit,
    validate_within_profile,
)
from mlops_factory.tabular.process import ensure_safe_process, lightgbm_module, xgboost_module


def _features(X: Any) -> np.ndarray:
    array = np.asarray(X, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"X must be a non-empty 2-D array, got shape {array.shape}")
    if np.isinf(array).any():
        raise ValueError("X contains an infinite value (NaN is allowed as a missing value)")
    return array


def _labels(params: TabularParams, y: Any, rows: int) -> np.ndarray:
    labels = np.asarray(y, dtype=np.float64)
    if labels.shape != (rows,):
        raise ValueError(f"y must have shape ({rows},), got {labels.shape}")
    if not np.isfinite(labels).all():
        raise ValueError("y contains a non-finite value")
    if params.objective == "binary" and not np.isin(labels, (0.0, 1.0)).all():
        raise ValueError("binary objective needs labels 0 and 1")
    return labels


def fit(params: TabularParams, X: Any, y: Any, *, profile: Profile | str) -> Any:
    """Train a native Booster. Raises `TabularParamsError` if n_jobs is above the profile limit."""
    ensure_safe_process()
    validate_within_profile(params, profile)
    features = _features(X)
    labels = _labels(params, y, features.shape[0])
    if isinstance(params, LightGBMParams):
        lgb = lightgbm_module()
        dataset = lgb.Dataset(features, label=labels, params={"verbosity": -1})
        return lgb.train(params.booster_params(), dataset, num_boost_round=params.n_estimators)
    xgb = xgboost_module()
    matrix = xgb.DMatrix(features, label=labels, nthread=params.n_jobs)
    return xgb.train(params.booster_params(), matrix, num_boost_round=params.n_estimators)


def n_features(model: Any) -> int:
    library = model_library(model)
    return int(model.num_features() if library == "xgboost" else model.num_feature())


def predict(model: Any, X: Any, *, profile: Profile | str, n_jobs: int = 1) -> np.ndarray:
    """Predictions as float64: probabilities (binary) or values (regression)."""
    ensure_safe_process()
    limit = thread_limit(profile)
    if not 1 <= n_jobs <= limit:
        raise TabularParamsError(f"n_jobs={n_jobs} must be between 1 and the profile limit {limit}")
    features = _features(X)
    expected = n_features(model)
    if features.shape[1] != expected:
        raise ValueError(f"X has {features.shape[1]} columns, the model expects {expected}")
    if model_library(model) == "lightgbm":
        raw = model.predict(features, num_threads=n_jobs)
    else:
        xgb = xgboost_module()
        model.set_param({"nthread": n_jobs})
        raw = model.predict(xgb.DMatrix(features, nthread=n_jobs))
    return np.asarray(raw, dtype=np.float64)


def prediction_digest(predictions: Sequence[float] | np.ndarray) -> str:
    """sha256 over the float64 little-endian bytes: equal digests mean bit-identical predictions."""
    data = np.ascontiguousarray(np.asarray(predictions, dtype="<f8")).tobytes()
    return "sha256:" + hashlib.sha256(data).hexdigest()
