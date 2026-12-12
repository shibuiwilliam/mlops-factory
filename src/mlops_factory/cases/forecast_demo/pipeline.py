"""The forecast `train` and `predict_dev` pipeline stages (U03), called from `pipelines/stage.py`.

train (reads `.factory/work/forecast_demo/features/{train,dev}.parquet`, params `train`):
1. checks the configuration against the data contract (forbidden columns, lag-only weather and
   target) and that `features.json` received the weather as lagged inputs;
2. checks the time axis of both splits *before anything is fitted* (`features.check_time_axis`:
   UTC, on the hour, strictly increasing, equally spaced by 1h, missing hours present as rows,
   calendar consistent with the time) and records the facts;
3. builds the hourly grid (train then dev) and, for every observed target hour, the window of the
   336 hours before it (nothing at or after the origin) and the target-hour calendar;
4. fits the seasonal-naive baseline (its fallback profile on the observed train hours) and the
   HistGradientBoosting comparison on the observed train hours whose required lags were observed;
   (M03) the XGBoost and LightGBM native boosters are fitted on the SAME rows and features, but only when
   `params["train"]` has their sections (`stage_models`): M01's guarded API runs in the stage process, which
   never imports torch, and a run without the sections never imports a booster;
5. writes each model to `.factory/work/forecast_demo/model/<baseline|hgb|xgboost|lightgbm>/` as
   byte-deterministic files (`model.json` | `model.skops` | `model.ubj` | `model.txt`, + `fallback.json`,
   `preprocess.json`), the rolling-origin dev report
   (`dev_report.json`, aggregates only) and `train.json` (trial key, fit rows, time axis, metrics,
   artifact digests, timing);
6. records one MLflow run per model (params, dev metrics, dataset digests, signature, artifacts); the
   trial key is derived from the inputs, code, contracts and params, so a re-run of identical inputs
   finds the existing run instead of creating a second one; a cache hit runs nothing at all.

predict_dev writes `.factory/work/forecast_demo/predictions/<model>/dev.parquet` (`row_id`, `prediction`,
`fallback`; no target column) for every dev hour with an observed target, from the saved model files,
and checks that the values are the ones the report was computed on.

Targets are used for fitting and for aggregate dev metrics only; nothing row-level is printed or logged.
"""

from __future__ import annotations

import json
import resource
import sys
import time
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.canonical import digest_bytes, digest_file, digest_json
from mlops_factory.cases.forecast_demo import (
    BOOSTER_MODELS,
    CASE,
    EXPERIMENT,
    MODELS,
    STAGE_DEPS,
    STAGE_MODELS,
    boosters,
    hgb,
    naive,
)
from mlops_factory.cases.forecast_demo import features as ft
from mlops_factory.cases.forecast_demo.artifacts import json_bytes, write_atomic
from mlops_factory.cases.forecast_demo.models import (
    FALLBACK_FILE,
    FAMILIES,
    MODEL_FILES,
    Forecaster,
    load_dir,
    model_artifacts,
)
from mlops_factory.contracts.contracts import EvaluationContract
from mlops_factory.contracts.registry import load_document
from mlops_factory.paths import FactoryPaths

TRAIN_SCHEMA = "factory.forecast.train/v1"
GENERIC_CODE = ("src/mlops_factory/pipelines/stage.py", "src/mlops_factory/data/validate.py", "uv.lock")
PREPROCESS = "preprocess.json"
REPORT = "dev_report.json"


class TrainError(RuntimeError):
    pass


def code_digest(root: Path) -> str:
    """Digest of the code the train stage runs (absent files are recorded as absent)."""
    rels = sorted({*GENERIC_CODE, *STAGE_DEPS["train"]})
    return digest_json({rel: digest_file(root / rel) if (root / rel).is_file() else None for rel in rels})


def open_tracking(root: Path) -> Any:
    """The factory MLflow server when it is running (ADR-0015), else its SQLite file directly."""
    from mlops_factory.tracking.mlflow_adapter import MlflowTracking
    from mlops_factory.tracking.server import health, is_owned, read_state

    paths = FactoryPaths(root)
    handle = read_state(paths.mlflow)
    if handle is not None and is_owned(handle) and health(handle.host, handle.port):
        return MlflowTracking.for_server(handle.url, lock_dir=paths.locks / "tracking")
    return MlflowTracking.local(paths.mlflow)


def load_evaluation_contract(root: Path) -> EvaluationContract:
    doc = load_document(root / "contracts" / "cases" / CASE / "evaluation.yaml", expect=EvaluationContract)
    assert isinstance(doc, EvaluationContract)
    return doc


def _peak_rss_mib() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (2**20 if sys.platform == "darwin" else 2**10), 3)


def _rel(paths: FactoryPaths, p: Path) -> str:
    return p.resolve().relative_to(paths.factory.resolve()).as_posix()


# ----------------------------------------------------------------------------- inputs


@dataclass(frozen=True)
class Origins:
    """Evaluable origins of one split with their windows (aligned by row)."""

    frame: pd.DataFrame  # the split rows with an observed target
    cnt_win: np.ndarray
    wx_last: np.ndarray
    calendar: np.ndarray

    @property
    def y(self) -> np.ndarray:
        y: np.ndarray = self.frame[ft.TARGET].to_numpy(dtype=np.float64)
        return y

    @property
    def row_ids(self) -> np.ndarray:
        ids: np.ndarray = self.frame[ft.ROW_ID].astype(str).to_numpy()
        return ids


@dataclass(frozen=True)
class Prepared:
    meta: dict[str, Any]
    axis: dict[str, Any]
    grid: ft.Grid
    train: Origins
    dev: Origins
    coverage: dict[str, Any]


def _origins(grid: ft.Grid, frame: pd.DataFrame) -> Origins:
    rows = ft.origins(frame)
    pos = grid.positions(rows[ft.TS])
    cnt_win, wx_last = grid.windows(pos)
    return Origins(rows, cnt_win, wx_last, grid.calendar[pos])


def dev_coverage(dev_df: pd.DataFrame) -> dict[str, Any]:
    missing = dev_df[ft.TARGET_MISSING].astype(bool)
    days = dev_df[ft.TS].dt.strftime("%Y-%m-%d")
    return {
        "dev_grid_hours": len(dev_df),
        "evaluable_hours": int((~missing).sum()),
        "missing_target_hours": int(missing.sum()),
        "missing_target_days": int(days[missing].nunique()),
        "coverage": float((~missing).sum() / len(dev_df)) if len(dev_df) else 0.0,
        "rule": "a dev hour without an observed target is not evaluable: not predicted, counted here",
    }


def prepare(root: Path, work: Path, params: Mapping[str, Any]) -> Prepared:
    """Contract and time-axis checks, then the grid and the windows (nothing is fitted here)."""
    contract = ft.load_contract(root)
    ft.check_contract(contract, list(params["features"]), list(params.get("lagged_inputs", [])))
    meta: dict[str, Any] = json.loads((work / "features.json").read_text())
    if meta.get("target") != ft.TARGET:
        raise TrainError(f"features.json target {meta.get('target')!r} is not {ft.TARGET!r}")
    ft.check_lagged_meta(meta, contract)
    train_df = pd.read_parquet(work / "features" / "train.parquet")
    dev_df = pd.read_parquet(work / "features" / "dev.parquet")
    axis = ft.check_time_axis(train_df, dev_df)  # before anything is fitted
    grid = ft.Grid.from_frames([train_df, dev_df], weather_prefix=ft.LAG_PREFIX)
    return Prepared(meta, axis, grid, _origins(grid, train_df), _origins(grid, dev_df), dev_coverage(dev_df))


# ----------------------------------------------------------------------------- identity


TRAIN_KEYS = ("seed", "hgb", *BOOSTER_MODELS)


def stage_models(params: Mapping[str, Any]) -> dict[str, str]:
    """The models the stages produce for `params`: the M5 models always, a booster only when
    `params["train"]` has its section. A run without the booster sections never imports a booster: xgboost
    and lightgbm cannot share a process with torch, and in-process callers (tests) may have it. (A section
    that is no model's name is refused by `check_train_params`.)"""
    train = params.get("train", {})
    return {**MODELS, **{d: i for d, i in BOOSTER_MODELS.items() if d in train}}


def check_train_params(tp: Mapping[str, Any]) -> int:
    """The `train` params block: only `seed` (a non-negative integer), `hgb` (resolved strictly by
    `hgb.resolve_params`) and, for the M03 boosters, `xgboost` / `lightgbm` (resolved strictly against M01's
    bounded params by `boosters.resolve_params`). Anything else would be logged or ignored without being
    applied, so it is refused (`hgb.HyperparameterError`). Returns the seed."""
    unknown = sorted(set(tp) - set(TRAIN_KEYS))
    if unknown:
        raise hgb.HyperparameterError(
            f"train keys {unknown} are not used by this case; known: {list(TRAIN_KEYS)}"
        )
    seed = tp.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise hgb.HyperparameterError("train.seed must be a non-negative integer")
    hgb.resolve_params(tp.get("hgb"))
    for model_dir in BOOSTER_MODELS:
        if model_dir in tp:
            section = tp[model_dir]
            if not isinstance(section, Mapping):
                raise hgb.HyperparameterError(f"train.{model_dir} must be a mapping of parameters")
            try:
                boosters.resolve_params(model_dir, section, seed=int(seed))
            except ValueError as exc:
                raise hgb.HyperparameterError(f"train.{model_dir}: {exc}") from exc
    return int(seed)


def _model_params(model_id: str, tp: Mapping[str, Any]) -> dict[str, Any]:
    """The applied configuration of one model (what is logged as `hp.*` and frozen as config)."""
    if model_id == "hgb-lag":
        return hgb.resolve_params(tp.get("hgb"))
    if model_id in boosters.BOOSTERS:
        return boosters.resolve_params(model_id, tp.get(model_id), seed=int(tp["seed"]))
    return {"season_hours": naive.SEASON_HOURS}


def trial_key(
    model_dir: str, meta: Mapping[str, Any], tp: Mapping[str, Any], code: str, contracts: Mapping[str, str]
) -> str:
    """Deterministic identity of one logical trial: same inputs + code + contracts + params -> same key.
    The evaluation contract is part of it because the logged dev metrics depend on its CI and slices."""
    model_id = STAGE_MODELS[model_dir]
    ident = {
        "case": CASE,
        "model": model_id,
        "inputs": dict(meta.get("files", {})),
        "features": list(meta.get("features", [])),
        "lagged_inputs": dict(meta.get("lagged_inputs", {})),
        "params": {"seed": int(tp["seed"]), **_model_params(model_id, tp)},
        "preprocess": ft.spec_digest(),
        "fallback_rule": naive.FALLBACK_RULE,
        "contracts": dict(contracts),
        "code": code,
    }
    return f"{CASE}-{model_dir}-{digest_json(ident).removeprefix('sha256:')[:20]}"


def predictions_digest(pred: np.ndarray, fallback: np.ndarray, row_ids: np.ndarray) -> str:
    return digest_json(
        {
            "row_ids": [str(r) for r in row_ids],
            "prediction": digest_bytes(np.ascontiguousarray(pred, dtype="<f8").tobytes()),
            "fallback": digest_bytes(np.ascontiguousarray(fallback, dtype=bool).tobytes()),
        }
    )


# ----------------------------------------------------------------------------- train


def train(
    root: Path, work: Path, params: Mapping[str, Any], *, tracking: Any | None = None
) -> dict[str, dict[str, Any]]:
    paths = FactoryPaths(root)
    tp = dict(params["train"])
    seed = check_train_params(tp)  # before anything is read, fitted or recorded
    prep = prepare(root, work, params)
    evaluation = load_evaluation_contract(root)
    contracts = {
        "data": ft.load_contract(root).content_digest(),
        "evaluation": evaluation.content_digest(),
    }
    code = code_digest(root)
    split_meta = json.loads((work / "split.json").read_text()) if (work / "split.json").exists() else {}
    store = tracking if tracking is not None else open_tracking(root)
    out: dict[str, dict[str, Any]] = {}
    baseline_pred: np.ndarray | None = None
    for model_dir, model_id in stage_models(params).items():
        out[model_dir] = _train_one(
            paths,
            work,
            model_dir,
            model_id,
            tp,
            seed=seed,
            prep=prep,
            evaluation=evaluation,
            baseline=None if baseline_pred is None else (MODELS["baseline"], baseline_pred),
            split_manifest=split_meta.get("split_manifest"),
            code=code,
            contracts=contracts,
            store=store,
        )
        if model_dir == "baseline":
            baseline_pred = out[model_dir].pop("_dev_prediction")
        else:
            out[model_dir].pop("_dev_prediction")
        m = out[model_dir]["dev_metrics"]
        print(
            f"train: {model_dir} fitted on {out[model_dir]['fit']['rows']} train hours; dev "
            + ", ".join(f"{k}={v['status']}" for k, v in sorted(m.items())),
            file=sys.stderr,
        )
    return out


def _fit(
    model_id: str, prep: Prepared, seed: int, hyper: Mapping[str, Any]
) -> tuple[dict[str, bytes], dict[str, Any]]:
    tr = prep.train
    fallback = naive.SeasonalNaive.fit(tr.calendar, tr.y)
    observed = {
        "train_grid_hours": int(prep.axis["train"]["grid_hours"]),
        "train_missing_target_hours": int(prep.axis["train"]["missing_target_hours"]),
        "profile_empty_cells": fallback.empty_cells,
    }
    if model_id == "seasonal-naive":
        info = {"rows": len(tr.y), "rows_digest": ft.rows_digest(tr.row_ids), **observed}
        return {"model.json": fallback.to_bytes()}, info
    use = ft.required_lags_observed(tr.cnt_win)
    x = ft.window_features(tr.cnt_win[use], tr.wx_last[use], tr.calendar[use])
    if model_id in boosters.BOOSTERS:
        booster = boosters.fit(model_id, x, tr.y[use], seed=seed, params=hyper)
        info = {
            "rows": int(use.sum()),
            "rows_digest": ft.rows_digest(tr.row_ids[use]),
            "excluded_missing_required_lags": int((~use).sum()),
            "profile_rows": len(tr.y),
            "feature_names": list(ft.FEATURE_NAMES),
            **boosters.fit_info(model_id, booster),
            **observed,
        }
        return {
            MODEL_FILES[model_id][0]: boosters.to_bytes(model_id, booster),
            FALLBACK_FILE: fallback.to_bytes(),
        }, info
    model = hgb.fit(x, tr.y[use], seed=seed, params=hyper)
    info = {
        "rows": int(use.sum()),
        "rows_digest": ft.rows_digest(tr.row_ids[use]),
        "excluded_missing_required_lags": int((~use).sum()),
        "profile_rows": len(tr.y),
        "feature_names": [str(n) for n in model.feature_names_in_],
        "n_iter": int(model.n_iter_),
        **observed,
    }
    return {"model.skops": hgb.to_bytes(model), FALLBACK_FILE: fallback.to_bytes()}, info


def predict_origins(forecaster: Forecaster, o: Origins) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return forecaster.predict(o.cnt_win, o.wx_last, o.calendar)


def _train_one(
    paths: FactoryPaths,
    work: Path,
    model_dir: str,
    model_id: str,
    tp: Mapping[str, Any],
    *,
    seed: int,
    prep: Prepared,
    evaluation: EvaluationContract,
    baseline: tuple[str, np.ndarray] | None,
    split_manifest: str | None,
    code: str,
    contracts: Mapping[str, str],
    store: Any,
) -> dict[str, Any]:
    from mlops_factory.cases.forecast_demo.report import rolling_origin_report

    started_at = datetime.now(UTC)
    t0, c0 = time.monotonic(), time.process_time()
    hyper = _model_params(model_id, tp)
    files, fit = _fit(model_id, prep, seed, hyper)
    out = work / "model" / model_dir
    for name, data in files.items():
        write_atomic(out / name, data)
    write_atomic(out / PREPROCESS, json_bytes(ft.spec()))
    # dev values come from the saved files (a booster file is pinned to the digest of the bytes just written)
    pinned = digest_bytes(files[MODEL_FILES[model_id][0]]) if model_id in boosters.BOOSTERS else None
    forecaster = load_dir(model_id, out, digest=pinned)
    pred, fallback, source = predict_origins(forecaster, prep.dev)
    report = rolling_origin_report(
        model_id=model_id,
        model_dir=model_dir,
        y_true=prep.dev.y,
        prediction=pred,
        fallback=fallback,
        source=source,
        origin_ts=prep.dev.frame[ft.TS],
        calendar=prep.dev.calendar,
        coverage=prep.coverage,
        contract=evaluation,
        seed=seed,
        baseline=baseline,
    )
    write_atomic(out / REPORT, json_bytes(report))
    artifacts = {name: digest_file(out / name) for name in (*model_artifacts(model_id), PREPROCESS)}
    key = trial_key(model_dir, prep.meta, tp, code, contracts)
    resources = {
        "wall_seconds": round(time.monotonic() - t0, 3),
        "cpu_seconds": round(time.process_time() - c0, 3),
        "peak_rss_mib": _peak_rss_mib(),
    }
    run_id, reused = _record(
        store,
        out,
        key,
        model_dir,
        model_id,
        seed=seed,
        hyper=hyper,
        fit=fit,
        report=report,
        artifacts=artifacts,
        meta=prep.meta,
        code=code,
        resources=resources,
    )
    doc = {
        "schema_version": TRAIN_SCHEMA,
        "case": CASE,
        "model_dir": model_dir,
        "model_id": model_id,
        "family": FAMILIES[model_id],
        "loader": MODEL_FILES[model_id][1],
        "trial_key": key,
        "experiment": EXPERIMENT,
        "mlflow_run_id": run_id,
        "mlflow_run_reused": reused,
        "seed": seed,
        "params": hyper,
        "fallback_rule": naive.FALLBACK_RULE,
        "required_lags_hours": list(ft.REQUIRED_LAGS),
        "fit": fit,
        "time_axis": prep.axis,
        "dev_metrics": {
            k: {"value": v["value"], "status": v["status"]} for k, v in report["metrics"].items()
        },
        "dev_report": {"file": REPORT, "digest": digest_file(out / REPORT)},
        "dev_predictions_digest": predictions_digest(pred, fallback, prep.dev.row_ids),
        "coverage": prep.coverage,
        "artifacts": artifacts,
        "inputs": {**dict(prep.meta.get("files", {})), "split_manifest": split_manifest},
        "contracts": dict(contracts),
        "code_digest": code,
        "preprocess_digest": ft.spec_digest(),
        "started_at": started_at.isoformat(),
        "ended_at": datetime.now(UTC).isoformat(),
        "resources": resources,
    }
    write_atomic(out / "train.json", json.dumps(doc, indent=1, sort_keys=True).encode())
    return {**doc, "_dev_prediction": pred}


def _metric_values(report: Mapping[str, Any]) -> tuple[dict[str, float], dict[str, str]]:
    values: dict[str, float] = {
        "dev.rows": float(report["coverage"]["evaluable_hours"]),
        "dev.coverage": float(report["coverage"]["coverage"]),
        "dev.day_blocks": float(report["day_blocks"]),
        "dev.fallback_rows": float(report["fallback"]["rows"]),
    }
    tags: dict[str, str] = {}
    for name, m in report["metrics"].items():
        tags[f"dev.{name}.status"] = str(m["status"])
        for key, field in (("", "value"), (".ci_low", "ci_low"), (".ci_high", "ci_high")):
            if m[field] is not None:
                values[f"dev.{name}{key}"] = float(m[field])
    comp = report.get("comparison")
    if comp is not None:
        tags["dev.delta_mae.status"] = str(comp["status"])
        for key, field in (("", "value"), (".ci_low", "ci_low"), (".ci_high", "ci_high")):
            if comp["delta"][field] is not None:
                values[f"dev.delta_mae{key}"] = float(comp["delta"][field])
    return values, tags


EXAMPLE_REQUEST: dict[str, Any] = {
    "origin": "2012-06-04T08:00:00.000000Z",
    "horizon_hours": 1,
    "calendar": {"season": 2, "yr": 1, "mnth": 6, "hr": 8, "holiday": 0, "weekday": 1, "workingday": 1},
    "history": [
        {
            "ts": "2012-06-04T07:00:00.000000Z",
            "cnt": 100.0,
            "weathersit": 1,
            "temp": 0.5,
            "atemp": 0.5,
            "hum": 0.5,
            "windspeed": 0.1,
        }
    ],
}  # a made-up request (not a data row): the MLflow signature example


def _record(
    store: Any,
    out: Path,
    key: str,
    model_dir: str,
    model_id: str,
    *,
    seed: int,
    hyper: Mapping[str, Any],
    fit: Mapping[str, Any],
    report: Mapping[str, Any],
    artifacts: Mapping[str, str],
    meta: Mapping[str, Any],
    code: str,
    resources: Mapping[str, float],
) -> tuple[str, bool]:
    """One MLflow run per (model, trial key). Returns (run id, whether an existing run was reused)."""
    from mlops_factory.contracts.manifests import Resources
    from mlops_factory.tracking.mlflow_adapter import (
        TAG_TRIAL,
        DatasetRef,
        TrialRecord,
        signature_from_examples,
    )

    params: dict[str, str | int | float | bool] = {
        "model_id": model_id,
        "model_dir": model_dir,
        "family": FAMILIES[model_id],
        "seed": seed,
        "preprocess_version": ft.PREPROCESS_VERSION,
        "horizon_hours": ft.HORIZON_HOURS,
        "history_hours": ft.HISTORY_HOURS,
        "min_lag_hours": ft.MIN_LAG_HOURS,
        "fallback_rule": naive.FALLBACK_RULE,
        "required_lags_hours": ",".join(str(h) for h in ft.REQUIRED_LAGS),
        "fit_rows": int(fit["rows"]),
        "fit_rows_digest": str(fit["rows_digest"]),
        "train_grid_hours": int(fit["train_grid_hours"]),
        "train_missing_target_hours": int(fit["train_missing_target_hours"]),
        "code_digest": code,
        **{f"hp.{k}": v for k, v in sorted(hyper.items())},
        **{f"artifact.{name}": d for name, d in sorted(artifacts.items())},
    }
    if "excluded_missing_required_lags" in fit:
        params["excluded_missing_required_lags"] = int(fit["excluded_missing_required_lags"])
    values, tags = _metric_values(report)
    datasets = [
        DatasetRef(
            name=f"forecast-features.{split}",
            digest=str(meta["files"][split]),
            context=split,
            source=f"work/{CASE}/features/{split}.parquet",
        )
        for split in ("train", "dev")
        if split in meta.get("files", {})
    ]
    with warnings.catch_warnings():  # mlflow hints about integer columns; the example has no nulls
        warnings.simplefilter("ignore", UserWarning)
        signature = signature_from_examples(
            EXAMPLE_REQUEST,
            pd.DataFrame([{"target_time": EXAMPLE_REQUEST["origin"], "prediction": 1.0, "fallback": False}]),
        )
    base: dict[str, Any] = {
        "trial_key": key,
        "experiment": EXPERIMENT,
        "case_id": CASE,
        "baseline": model_dir == "baseline",
        "params": params,
        "datasets": datasets,
        "signature": signature,
        "tags": tags,
    }
    existing = [r for r in store.find_runs(TAG_TRIAL, key) if r.status == "FINISHED"]
    if existing:  # identical inputs were trained and recorded before: the same record is a no-op
        run = store.record(TrialRecord(**base, status="FINISHED", metrics=values))
        return str(run.run_id), True
    run = store.record(TrialRecord(**base, status="RUNNING"))
    for name in artifacts:
        store.client.log_artifact(run.run_id, str(out / name), artifact_path="model")
    store.client.log_artifact(run.run_id, str(out / REPORT), artifact_path="report")
    run = store.record(
        TrialRecord(**base, status="FINISHED", metrics=values, resources=Resources(**resources))
    )
    return str(run.run_id), False


# ----------------------------------------------------------------------------- predict_dev


def predict_dev(root: Path, work: Path, params: Mapping[str, Any]) -> dict[str, str]:
    paths = FactoryPaths(root)
    prep = prepare(root, work, params)
    written: dict[str, str] = {}
    for model_dir, model_id in stage_models(params).items():
        mdir = work / "model" / model_dir
        doc = json.loads((mdir / "train.json").read_text())
        for name, d in doc["artifacts"].items():
            if digest_file(mdir / name) != d:
                raise TrainError(f"{model_dir}/{name} changed after training")
        main_file = MODEL_FILES[model_id][0]
        pinned = doc["artifacts"][main_file] if model_id in boosters.BOOSTERS else None
        pred, fallback, _source = predict_origins(load_dir(model_id, mdir, digest=pinned), prep.dev)
        if predictions_digest(pred, fallback, prep.dev.row_ids) != doc["dev_predictions_digest"]:
            raise TrainError(f"{model_dir}: dev predictions differ from the ones the report was computed on")
        frame = pd.DataFrame(
            {
                "row_id": prep.dev.row_ids,
                "prediction": pred.astype(np.float64),
                "fallback": fallback.astype(bool),
            }
        )
        dst = work / "predictions" / model_dir / "dev.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".partial")
        frame.to_parquet(tmp, index=False)
        tmp.replace(dst)
        written[model_dir] = _rel(paths, dst)
        print(f"predict_dev: {model_dir} predicted {len(frame)} dev hours", file=sys.stderr)
    return written
