"""The XGBoost and LightGBM forecast models (M03, experiment.v2 models `xgboost` and `lightgbm`).

Both are regressors fitted with M01's guarded native API (`mlops_factory.tabular`: bounded deterministic
params, one thread, native files only, never pickle) on the SAME window features and the SAME observed train
hours as `hgb-lag` (the hours whose required lags were observed). Nothing here changes how features are made:
the data contract, the rolling-origin split, the future-leak checks, the seasonal-naive baseline and the
fallback for hours with missing lags are the pipeline's and `models.py`'s, shared with `hgb-lag`.

- Objective: squared error (`regression`), the same loss as the default `hgb-lag`; the dev metric is MAE.
- Parameters: `DEFAULTS` overridden by `train.<model>`; every name and range is M01's `XGBoostParams` /
  `LightGBMParams` (an unknown name, an out-of-range or ill-typed value is refused, never ignored). What the
  stage owns (`STAGE_OWNED`: objective, seed, thread count, class weight) cannot be set by params.
- Native files: `model.ubj` (XGBoost UBJSON) and `model.txt` (LightGBM text). A file is loaded only through
  `tabular.load_model` pinned to the digest the train stage recorded (without a digest a sacrificial child
  process probes it first). Predictions are clipped to >= 0 like the other forecast models.

The boosters run only in a process that never imported torch before them (M01's guard raises
`TabularProcessError` otherwise). Importing this module imports neither the boosters nor torch: the tabular
package is imported on the first booster use.
"""

from __future__ import annotations

import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from mlops_factory.cases.forecast_demo import features as ft
from mlops_factory.cases.forecast_demo.artifacts import ArtifactError

if TYPE_CHECKING:
    from mlops_factory.tabular import TabularParams

XGBOOST, LIGHTGBM = "xgboost", "lightgbm"
BOOSTERS: tuple[str, ...] = (XGBOOST, LIGHTGBM)
FAMILIES: dict[str, str] = {
    XGBOOST: "xgboost_regressor_native_booster",
    LIGHTGBM: "lightgbm_regressor_native_booster",
}
# experiment-contract model id -> (file name, loader); loaders match experiment.v2.yaml of this case
MODEL_FILES: dict[str, tuple[str, str]] = {
    XGBOOST: ("model.ubj", "xgboost_ubj"),
    LIGHTGBM: ("model.txt", "lightgbm_text"),
}
DEFAULTS: dict[str, dict[str, Any]] = {
    XGBOOST: {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "reg_lambda": 1.0,
        "min_child_weight": 1.0,
    },
    LIGHTGBM: {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 20,
        "feature_fraction": 1.0,
        "bagging_fraction": 1.0,
        "lambda_l2": 0.0,
    },
}
# One thread, like `hgb.N_THREADS`: one training at a time is the resource rule (CLAUDE.md §3), and M01 shows
# the same predictions for 1 and 4 threads. The thread count is checked against this profile's limit.
BOOSTER_THREADS = 1
BOOSTER_PROFILE = "lite"
STAGE_OWNED = frozenset({"objective", "seed", "n_jobs", "scale_pos_weight"})  # not settable by params
OBJECTIVE = "regression"


def _tabular() -> Any:
    """M01's `mlops_factory.tabular`, imported on the first booster use only (it imports xgboost and lightgbm,
    which cannot share a process with torch; see the module docstring)."""
    import mlops_factory.tabular as tabular

    return tabular


def booster_params(model_id: str, given: Mapping[str, Any], *, seed: int) -> TabularParams:
    """M01's validated, bounded parameters of a forecast booster (a regression on one thread). Raises
    `ValueError` for an unknown model, an unknown name, a name the stage owns, or an out-of-range or
    ill-typed value (nothing is clamped or dropped)."""
    if model_id not in BOOSTERS:
        raise ValueError(f"unknown forecast booster {model_id!r}")
    p = dict(given)
    owned = sorted(set(p) & STAGE_OWNED)
    if owned:  # the stage decides these: a params file cannot (the seed is the contract's)
        raise ValueError(f"{model_id}: {owned} are set by the stage, not by params")
    p.update({"objective": OBJECTIVE, "seed": int(seed), "n_jobs": BOOSTER_THREADS})
    tabular = _tabular()
    cls = tabular.XGBoostParams if model_id == XGBOOST else tabular.LightGBMParams
    try:
        params: TabularParams = cls.model_validate(p)
    except ValueError as exc:  # pydantic's ValidationError is a ValueError: names and bounds, no data
        raise ValueError(f"{model_id}: parameters refused: {exc}") from exc
    tabular.validate_within_profile(params, BOOSTER_PROFILE)
    return params


def resolve_params(model_id: str, given: Mapping[str, Any] | None, *, seed: int = 0) -> dict[str, Any]:
    """The complete tunable configuration that `fit` applies: `DEFAULTS` overridden by `given`, validated
    against M01's bounded model (`booster_params`). This is what is logged (`hp.*`) and frozen."""
    if model_id not in BOOSTERS:
        raise ValueError(f"unknown forecast booster {model_id!r}")
    merged = {**DEFAULTS[model_id], **dict(given or {})}
    validated = booster_params(model_id, merged, seed=seed)
    return {k: getattr(validated, k) for k in merged}


def fit(model_id: str, x: np.ndarray, y: np.ndarray, *, seed: int, params: Mapping[str, Any] | None) -> Any:
    """Fit one booster on the window features `x` (NaN = missing, handled natively) and the counts `y`."""
    if model_id not in BOOSTERS:
        raise ValueError(f"unknown forecast booster {model_id!r}")
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(ft.FEATURE_NAMES) or arr.shape[0] < 2 or len(y) != arr.shape[0]:
        raise ValueError(
            f"need an (n>=2, {len(ft.FEATURE_NAMES)}) feature matrix and n targets, got {arr.shape}"
        )
    p = booster_params(model_id, {**DEFAULTS[model_id], **dict(params or {})}, seed=seed)
    return _tabular().fit(p, arr, np.asarray(y, dtype=np.float64), profile=BOOSTER_PROFILE)


def predict(model: Any, x: np.ndarray) -> np.ndarray:
    """Counts of the rows of `x`, clipped to >= 0 (one thread, profile-checked)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(ft.FEATURE_NAMES):
        raise ValueError(f"need an (n, {len(ft.FEATURE_NAMES)}) feature matrix, got {arr.shape}")
    if arr.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    raw = _tabular().predict(model, arr, profile=BOOSTER_PROFILE, n_jobs=BOOSTER_THREADS)
    return np.maximum(np.asarray(raw, dtype=np.float64), 0.0) + 0.0


def fit_info(model_id: str, model: Any) -> dict[str, Any]:
    from mlops_factory.tabular.train import n_features

    return {
        "n_iter": int(model.num_boosted_rounds() if model_id == XGBOOST else model.num_trees()),
        "n_features": int(n_features(model)),
        "library": model_id,
        "library_version": _tabular().booster_versions()[model_id],
    }


def _probe() -> np.ndarray:
    rng = np.random.default_rng(0)
    x = rng.uniform(0.0, 500.0, size=(16, len(ft.FEATURE_NAMES)))
    x[::3, len(ft.CALENDAR) + 2] = np.nan  # some missing lags
    return x


def to_bytes(model_id: str, model: Any) -> bytes:
    """The native file of `model` (M01 `save_model`: format-verified). The file is read back through
    `load_model` pinned to the digest `save_model` returned (these are the bytes this package just wrote) and
    must predict a probe exactly like the fitted model."""
    name = MODEL_FILES[model_id][0]
    tabular = _tabular()
    with tempfile.TemporaryDirectory(prefix="forecast-booster-") as tmp:
        path = Path(tmp) / name
        digest = tabular.save_model(model, path)
        data = path.read_bytes()
        reloaded = tabular.load_model(path, expected_digest=digest)
    if not np.array_equal(predict(reloaded, _probe()), predict(model, _probe())):
        raise ArtifactError("the native model file does not reproduce the model's predictions")
    return data


def load(model_id: str, path: Path, *, digest: str | None = None) -> Any:
    """A booster from a saved file. `digest` pins the file's bytes (the digest the train stage recorded);
    without it the file is untrusted and a sacrificial child process probes it first (slow, safe). A format
    or digest problem is a `ModelFormatError` (a `PredictorLoadError`)."""
    from mlops_factory.tabular.io import model_library
    from mlops_factory.tabular.train import n_features

    model = _tabular().load_model(path, expected_digest=digest)
    if model_library(model) != model_id:
        raise ArtifactError(f"{path.name} holds a {model_library(model)} model, not {model_id}")
    width = int(n_features(model))
    if width != len(ft.FEATURE_NAMES):
        raise ArtifactError(
            f"{path.name} expects {width} features, the forecast rows have {len(ft.FEATURE_NAMES)}"
        )
    return model
