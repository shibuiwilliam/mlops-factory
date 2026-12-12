"""Comparison model: HistGradientBoostingRegressor on window features (U03, model `hgb-lag`).

- Inputs: `features.FEATURE_NAMES` (target-hour calendar, count lags 1–336h, rolling means of the
  observed hours, observed-hour count, weather of the hour before the origin), as a DataFrame so
  that `feature_names_in_` documents and enforces the columns.
- Fitted on the observed train hours whose required lags (`features.REQUIRED_LAGS`) were observed:
  exactly the hours where the model, not the fallback, would answer. Other inputs may be NaN; the
  estimator's native missing-value handling routes them (no imputation, no interpolation).
- Hyperparameters: `resolve_params` accepts exactly the tunable keys of `DEFAULTS` (an unknown key,
  e.g. `max_depth`, or a fixed one such as `early_stopping` is refused, never silently ignored), checks
  and normalizes their types, and adds the fixed settings (`FIXED`). Every resolved key is passed to the
  estimator and checked against `get_params()` after construction, so the logged configuration (MLflow
  `hp.*`, trial key, candidate config) is exactly the applied one.
- `early_stopping=False` and a fixed `random_state` (no validation split is drawn), so the fit is
  deterministic. Fit and predict run on `N_THREADS` OpenMP thread(s) (threadpoolctl): one CPU training
  at a time (CLAUDE.md §3), and no OpenMP oversubscription on a busy Mac. Predictions are clipped to >= 0.
- Saved with skops (never pickle/joblib). `TRUSTED_TYPES` is the approved allowlist for this family:
  loading refuses any other type the archive asks for.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import ThreadpoolController

from mlops_factory.cases.forecast_demo import features as ft
from mlops_factory.cases.forecast_demo.artifacts import ArtifactError, canonical_skops, write_atomic
from mlops_factory.skops_io import skops_io

sio = skops_io()  # without importing torch (mlops_factory/skops_io.py)

FAMILY = "hist_gradient_boosting_regressor_lags"
TRUSTED_TYPES: tuple[str, ...] = ("sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",)
DEFAULTS: dict[str, Any] = {
    "loss": "squared_error",
    "max_iter": 300,
    "learning_rate": 0.05,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 20,
    "l2_regularization": 0.0,
}
LOSSES = ("squared_error", "absolute_error", "poisson")
# fixed settings of this family (logged with the tunable ones; not configurable)
FIXED: dict[str, Any] = {"early_stopping": False}
_INT_MIN = {"max_iter": 1, "max_leaf_nodes": 2, "min_samples_leaf": 1}
_FLOAT_MIN = {"learning_rate": (0.0, False), "l2_regularization": (0.0, True)}  # (bound, inclusive)
N_THREADS = 1


def _limited() -> Any:
    """Context manager limiting OpenMP to `N_THREADS`. The controller is built anew on each call: one cached
    at the first use does not know an OpenMP runtime loaded later (LightGBM, XGBoost)."""
    return ThreadpoolController().limit(limits=N_THREADS, user_api="openmp")


def _frame(x: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(x, columns=list(ft.FEATURE_NAMES))


class HyperparameterError(ValueError):
    """A configured hyperparameter would not be applied as logged (unknown, fixed or ill-typed)."""


def resolve_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    """The complete configuration that `fit` applies: `DEFAULTS` overridden by `params` (only tunable
    keys, validated and normalized), plus `FIXED`. Raises `HyperparameterError`."""
    given = dict(params or {})
    unknown = sorted(set(given) - set(DEFAULTS))
    if unknown:
        raise HyperparameterError(
            f"train.hgb keys {unknown} are not applied by this family; tunable keys: {sorted(DEFAULTS)}"
        )
    p = {**DEFAULTS, **given}
    out: dict[str, Any] = {}
    if p["loss"] not in LOSSES:
        raise HyperparameterError(f"train.hgb.loss must be one of {list(LOSSES)}")
    out["loss"] = str(p["loss"])
    for key, low in _INT_MIN.items():
        iv = p[key]
        if isinstance(iv, bool) or not isinstance(iv, int) or iv < low:
            raise HyperparameterError(f"train.hgb.{key} must be an integer >= {low}")
        out[key] = int(iv)
    for key, (bound, inclusive) in _FLOAT_MIN.items():
        fv = p[key]
        if isinstance(fv, bool) or not isinstance(fv, int | float) or not math.isfinite(float(fv)):
            raise HyperparameterError(f"train.hgb.{key} must be a finite number")
        if float(fv) < bound or (not inclusive and float(fv) == bound):
            raise HyperparameterError(f"train.hgb.{key} must be {'>=' if inclusive else '>'} {bound}")
        out[key] = float(fv)
    return {**out, **FIXED}


def fit(
    x: np.ndarray, y: np.ndarray, *, seed: int, params: Mapping[str, Any] | None = None
) -> HistGradientBoostingRegressor:
    if x.ndim != 2 or x.shape[1] != len(ft.FEATURE_NAMES) or x.shape[0] < 2 or len(y) != x.shape[0]:
        raise ValueError(
            f"need an (n>=2, {len(ft.FEATURE_NAMES)}) feature matrix and n targets, got {x.shape}"
        )
    p = resolve_params({k: v for k, v in (params or {}).items() if k not in FIXED or v != FIXED[k]})
    model = HistGradientBoostingRegressor(**p, random_state=int(seed))
    applied = model.get_params()
    differ = sorted(k for k, v in p.items() if applied[k] != v or type(applied[k]) is not type(v))
    if differ or applied["random_state"] != int(seed):  # pragma: no cover - guarded by construction
        raise HyperparameterError(f"estimator does not apply {differ or ['random_state']} as configured")
    with _limited():
        model.fit(_frame(x), np.asarray(y, dtype=np.float64))
    return model


def predict(model: HistGradientBoostingRegressor, x: np.ndarray) -> np.ndarray:
    if x.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    with _limited():
        raw = model.predict(_frame(x))
    return np.maximum(np.asarray(raw, dtype=np.float64), 0.0) + 0.0


def _probe() -> np.ndarray:
    rng = np.random.default_rng(0)
    x = rng.uniform(0.0, 500.0, size=(16, len(ft.FEATURE_NAMES)))
    x[::3, len(ft.CALENDAR) + 2] = np.nan  # some missing lags
    return x


def to_bytes(model: HistGradientBoostingRegressor) -> bytes:
    data = canonical_skops(sio.dumps(model))
    check = loads(data)  # the renumbered archive must load to a model that predicts identically
    if not np.array_equal(predict(check, _probe()), predict(model, _probe())):
        raise ArtifactError("canonical skops archive does not reproduce the model's predictions")
    return data


def save(model: HistGradientBoostingRegressor, path: Path) -> None:
    write_atomic(path, to_bytes(model))


def loads(data: bytes, trusted: tuple[str, ...] = TRUSTED_TYPES) -> HistGradientBoostingRegressor:
    present = sorted(set(sio.get_untrusted_types(data=data)))
    outside = [t for t in present if t not in set(TRUSTED_TYPES) or t not in set(trusted)]
    if outside:
        raise ArtifactError(f"skops archive needs types outside the approved allowlist: {outside}")
    model = sio.loads(data, trusted=present)
    if not isinstance(model, HistGradientBoostingRegressor):
        raise ArtifactError(f"skops archive holds {type(model).__name__}, not HistGradientBoostingRegressor")
    names = [str(n) for n in getattr(model, "feature_names_in_", [])]
    if names != list(ft.FEATURE_NAMES):
        raise ArtifactError(f"model was fitted on {names}, expected {list(ft.FEATURE_NAMES)}")
    return model


def load(path: Path, trusted: tuple[str, ...] = TRUSTED_TYPES) -> HistGradientBoostingRegressor:
    return loads(path.read_bytes(), trusted)
