"""Forecast case adapter (U03): UCI Bike Sharing hourly demand, horizon 1h (ADR-0037).

Modules
- `features`: the data-contract check (forbidden columns, lag-only weather and target), the time-axis
  check run before training (`check_time_axis`), the hourly grid and the window features computed
  from the 336 hours known at the origin (shared by the pipeline and the Predictor);
- `naive`: the seasonal-naive 168h baseline and the fixed fallback rule used when lags are missing
  (saved as canonical JSON);
- `hgb`: scikit-learn HistGradientBoostingRegressor on lags, rolling means, the target-hour calendar
  and the weather of the hour before the origin (skops, trusted types only);
- `boosters` (M03): the XGBoost and LightGBM native boosters (comparisons of experiment.v2, dev evaluation
  only) fitted on the SAME window features and rows as `hgb`, through M01's guarded API (native files, never
  pickle); frozen as candidate.v2 with a recorded inference backend;
- `models`: one predict interface over all models (prediction >= 0, fallback flag);
- `report`: the rolling-origin dev report (MAE primary, RMSE, day-block CI, weekday/hour errors,
  contract slices, coverage of non-evaluable missing targets);
- `pipeline`: the `train` / `predict_dev` stages and their MLflow runs;
- `builder`: the agent-side request builder (rules F1–F3 of `interfaces/cases.py`) used for dev
  parity, batch inputs and tests;
- `candidate`: freezing one trained model (R02); `predictor`: the `Predictor` of a frozen bundle;
- `evaldata`: dev evaluation inputs (predictions joined with dev targets, slices, day blocks).

Importing this package never imports xgboost, lightgbm or torch: the booster code (`mlops_factory.tabular`)
is imported on the first booster use, because boosters and torch cannot share a process (M01 guard).
See docs/dev/adr/0037-forecast-adapter.md, 0067, 0070.
"""

from __future__ import annotations

from typing import Any

from mlops_factory.interfaces.cases import FORECAST_CALENDAR, FORECAST_WEATHER

CASE = "forecast_demo"
# directory name under .factory/work/forecast_demo/{model,predictions}/ -> experiment-contract model id
MODELS: dict[str, str] = {"baseline": "seasonal-naive", "hgb": "hgb-lag"}
MODEL_DIRS: dict[str, str] = {v: k for k, v in MODELS.items()}
# M03: the native boosters (experiment.v2 comparison models). The same stages train and dev-evaluate them, but
# they are kept apart from `MODELS` (the M5 models, candidate.v1): a booster is frozen only as candidate.v2.
BOOSTER_MODELS: dict[str, str] = {"xgboost": "xgboost", "lightgbm": "lightgbm"}
STAGE_MODELS: dict[str, str] = {**MODELS, **BOOSTER_MODELS}  # what `train` / `predict_dev` produce
STAGE_MODEL_DIRS: dict[str, str] = {v: k for k, v in STAGE_MODELS.items()}
DEFAULT_MODEL = "hgb"
EXPERIMENT = "forecast_demo"

PARAMS: dict[str, Any] = {
    "assets": ["bike-sharing", "forecast_demo-split"],
    # `ts` and `target_missing` carry the time axis; the calendar is the known calendar of the target hour
    "features": ["ts", *FORECAST_CALENDAR, "target_missing"],
    # known only after the hour ends (data contract `available_after: 1h`): the generic features stage
    # renames them `lagged_input__<c>` and the model reads them only from hours before the origin
    "lagged_inputs": list(FORECAST_WEATHER),
    "train": {
        "seed": 0,  # experiment contract seeds[0]
        "hgb": {
            "loss": "squared_error",
            "max_iter": 300,
            "learning_rate": 0.05,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
            "l2_regularization": 0.0,
        },
        # M03: native boosters, comparison models of experiment.v2 (regression on the same window features).
        # Names and ranges are M01's bounded params (tabular/params.py); capacity is comparable to `hgb`
        # (300 rounds, rate 0.05, 31 leaves / depth 6, leaf size 20).
        "xgboost": {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "reg_lambda": 1.0,
            "min_child_weight": 1.0,
        },
        "lightgbm": {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_data_in_leaf": 20,
            "feature_fraction": 1.0,
            "bagging_fraction": 1.0,
            "lambda_l2": 0.0,
        },
    },
}
PARAM_NOTES: tuple[str, ...] = (
    "U03 forecast adapter (docs/dev/adr/0037-forecast-adapter.md). Weather and cnt are used only from hours",
    "before the origin (lag >= 1h); the target-hour calendar is a known future value. train.hgb,",
    "train.xgboost and train.lightgbm are dev-exploration settings; the evaluation thresholds are still",
    "pending (evaluation_owner, G01).",
)

_PKG = "src/mlops_factory/cases/forecast_demo"
_SRC = "src/mlops_factory"
# Project files each pipeline stage of this case imports or reads that compute or define a value the stage
# writes or logs (features, model files, digests, the dev report and its metrics/CIs), beyond the
# generic stage code. pipelines/runner.py renders them into pipeline.yaml (a change re-runs that
# stage) and `pipeline.code_digest` hashes the train list (a change gives a new trial key).
_SCORING = ("__init__", "artifacts", "boosters", "features", "hgb", "models", "naive", "pipeline")
# M03: the boosters' fit and save run M01's `mlops_factory.tabular` (the params and their bounds, the
# native-format checks) and its profile limit; their content changes fitted models, so they are deps.
# (`tabular/_probe.py` runs only in the sacrificial child that probes an untrusted file: unused here.)
_TABULAR = ("__init__", "formats", "io", "params", "process", "train")
_SHARED_SCORING = (
    f"{_SRC}/canonical.py",  # canonical JSON of the model files, digests
    f"{_SRC}/skops_io.py",  # loads the saved comparison model
    f"{_SRC}/interfaces/cases.py",  # calendar/weather fields, history window, horizon
    f"{_SRC}/profiles.py",  # the thread limit a booster is checked against
    *(f"{_SRC}/tabular/{m}.py" for m in _TABULAR),
    f"{_SRC}/contracts/base.py",  # contract parsing (types, validators)
    f"{_SRC}/contracts/contracts.py",  # contract models and their defaults (e.g. ci.resamples, ci.level)
    f"{_SRC}/contracts/registry.py",  # contract loading
)
_SHARED_REPORT = (
    f"{_SRC}/evaluation/__init__.py",
    f"{_SRC}/evaluation/metrics.py",  # MAE / RMSE of the dev report and the MLflow metrics
    f"{_SRC}/evaluation/bootstrap.py",  # day-block bootstrap CIs
    f"{_SRC}/interfaces/evaluation.py",  # imported by the bootstrap
)
STAGE_DEPS: dict[str, tuple[str, ...]] = {
    "train": (
        *(f"{_PKG}/{m}.py" for m in sorted({*_SCORING, "report"})),
        *_SHARED_SCORING,
        *_SHARED_REPORT,
        "contracts/cases/forecast_demo/data.yaml",
        "contracts/cases/forecast_demo/evaluation.yaml",
    ),
    "predict_dev": (
        *(f"{_PKG}/{m}.py" for m in sorted(_SCORING)),
        *_SHARED_SCORING,
        "contracts/cases/forecast_demo/data.yaml",
    ),
}
# Project modules the stages import that compute no written or logged value: package markers, case
# lookup, paths, the MLflow recording path and its ledger, and manifest/task models that the contract
# registry imports for other document kinds. tests/integration/test_forecast.py checks that every
# module a stage process loads is a stage dependency, generic stage code, or listed here.
NOT_VALUE_CODE: tuple[str, ...] = (
    f"{_SRC}/__init__.py",
    f"{_SRC}/_psutil_compat.py",  # psutil SystemError as AccessDenied in process scans (H02-R2)
    f"{_SRC}/cases/__init__.py",
    # V16: the contract versions of the `<case>_demo` ids restate the case id of the old models and inherit
    # every rule and value from `contracts/contracts.py` (a stage dependency); `caseids.py` is their table
    f"{_SRC}/contracts/demo_contracts.py",
    f"{_SRC}/caseids.py",
    f"{_SRC}/paths.py",
    f"{_SRC}/pipelines/__init__.py",
    f"{_SRC}/data/__init__.py",
    f"{_SRC}/interfaces/__init__.py",
    f"{_SRC}/interfaces/tracking.py",
    # M03: imported by `tabular/formats.py` only for the `PredictorLoadError` base class of its format errors
    # (the module also holds the Predictor protocol and a toy predictor; no stage calls them)
    f"{_SRC}/interfaces/predictor.py",
    f"{_SRC}/contracts/__init__.py",
    f"{_SRC}/contracts/manifests.py",
    f"{_SRC}/contracts/tasks.py",
    f"{_SRC}/contracts/experiment_diff.py",  # C03 v1->v2 diff, tuning checks: no values
    f"{_SRC}/contracts/pipeline_spec.py",  # C03 pipeline.spec models and cache key: validation, no values
    f"{_SRC}/control/__init__.py",
    f"{_SRC}/control/db.py",
    f"{_SRC}/control/ledger.py",
    f"{_SRC}/tracking/__init__.py",
    f"{_SRC}/tracking/env.py",
    f"{_SRC}/tracking/mlflow_adapter.py",
    f"{_SRC}/tracking/server.py",
)
