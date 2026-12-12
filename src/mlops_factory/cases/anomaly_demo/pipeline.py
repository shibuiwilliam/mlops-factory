"""The anomaly `train` and `predict_dev` DVC stages (U01), called from `pipelines/stage.py`.

train (reads `.factory/work/anomaly_demo/features/{train,dev}.parquet`, params `train`):
1. checks the configured features against the data contract (forbidden columns never reach a model);
2. selects the *normal* train rows (`Machine failure == 0`); train failures are counted, never fitted;
3. fits the robust-distance baseline and the IsolationForest comparison on those rows only;
4. writes each model to `.factory/work/anomaly_demo/model/<baseline|iforest>/` as byte-deterministic
   files (`model.npz` / `model.skops`, `preprocess.json`, `threshold.json`) plus `train.json`
   (what was fitted, the dev threshold and metrics, artifact digests, timing);
5. records one MLflow run per model (params, dev metrics, dataset digests, signature, artifacts).
   The trial key is derived from the inputs, code and params, so a re-run of identical inputs finds
   the existing run instead of creating a second one; a cache hit runs nothing at all.

predict_dev writes `.factory/work/anomaly_demo/predictions/<model>/dev.parquet` (`row_id`, `score`;
no label column) from the saved model files.

Labels are used only to select the normal train rows and for aggregate dev metrics. Nothing
row-level about labels is printed or logged.
"""

from __future__ import annotations

import json
import resource
import sys
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.canonical import digest_file, digest_json
from mlops_factory.cases.anomaly_demo import (
    ALERT_RULE,
    CASE,
    EXPERIMENT,
    MODELS,
    SCORE_DIRECTION,
    STAGE_DEPS,
    baseline,
    devmetrics,
    iforest,
)
from mlops_factory.cases.anomaly_demo import features as ft
from mlops_factory.cases.anomaly_demo.artifacts import json_bytes, write_atomic
from mlops_factory.cases.anomaly_demo.models import FAMILIES, MODEL_FILES, load_scorer
from mlops_factory.cases.anomaly_demo.threshold import ThresholdChoice, select_threshold
from mlops_factory.paths import FactoryPaths

TRAIN_SCHEMA = "factory.anomaly.train/v1"
GENERIC_CODE = ("src/mlops_factory/pipelines/stage.py", "src/mlops_factory/data/validate.py", "uv.lock")
ARTIFACTS = ("preprocess.json", "threshold.json")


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


def _peak_rss_mib() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (2**20 if sys.platform == "darwin" else 2**10), 3)


def _rel(paths: FactoryPaths, p: Path) -> str:
    return p.resolve().relative_to(paths.factory.resolve()).as_posix()


def _load_inputs(work: Path) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    meta: dict[str, Any] = json.loads((work / "features.json").read_text())
    if meta.get("target") != ft.TARGET:
        raise TrainError(f"features.json target {meta.get('target')!r} is not {ft.TARGET!r}")
    train = pd.read_parquet(work / "features" / "train.parquet")
    dev = pd.read_parquet(work / "features" / "dev.parquet")
    return meta, train, dev


def _model_params(model_id: str, tp: Mapping[str, Any]) -> dict[str, Any]:
    if model_id == "iforest":
        return {**iforest.DEFAULTS, **dict(tp.get("iforest") or {})}
    return {"mad_to_sigma": baseline.MAD_TO_SIGMA, "z_cap": baseline.Z_CAP}


def trial_key(model_dir: str, meta: Mapping[str, Any], tp: Mapping[str, Any], code: str) -> str:
    """Deterministic identity of one logical trial: same inputs + code + params -> same key."""
    model_id = MODELS[model_dir]
    ident = {
        "case": CASE,
        "model": model_id,
        "inputs": dict(meta.get("files", {})),
        "features": list(meta.get("features", [])),
        "params": {
            "seed": int(tp["seed"]),
            "alert_rate_cap": float(tp["alert_rate_cap"]),
            # logged as a run param, so it must be part of the identity: otherwise the business_owner's
            # approval would reuse the old run and conflict with its immutable params (U01 integration)
            "alert_rate_cap_status": str(tp.get("alert_rate_cap_status", "proposal_pending_business_owner")),
            **_model_params(model_id, tp),
        },
        "preprocess": ft.spec_digest(),
        "code": code,
    }
    return f"{CASE}-{model_dir}-{digest_json(ident).removeprefix('sha256:')[:20]}"


def train(
    root: Path, work: Path, params: Mapping[str, Any], *, tracking: Any | None = None
) -> dict[str, dict[str, Any]]:
    paths = FactoryPaths(root)
    contract = ft.load_contract(root)
    ft.check_contract(contract, list(params["features"]))
    tp = dict(params["train"])
    cap = float(tp["alert_rate_cap"])
    seed = int(tp["seed"])
    meta, train_df, dev_df = _load_inputs(work)
    normal = ft.normal_rows(train_df)
    fit_df = train_df.loc[normal]
    x_fit = ft.encode(ft.select(fit_df))
    x_dev = ft.encode(ft.select(dev_df))
    y_dev = (~ft.normal_rows(dev_df)).to_numpy(dtype=np.int64)  # 1 = failure; aggregates only
    fit = {
        "rows": len(fit_df),
        "rows_digest": ft.rows_digest(fit_df[ft.ROW_ID]),
        "train_rows": len(train_df),
        "excluded_train_failures": int((~normal).sum()),
        "encoded_names": list(ft.ENCODED_NAMES),
    }
    code = code_digest(root)
    split_meta = json.loads((work / "split.json").read_text()) if (work / "split.json").exists() else {}
    store = tracking if tracking is not None else open_tracking(root)
    out: dict[str, dict[str, Any]] = {}
    for model_dir, model_id in MODELS.items():
        out[model_dir] = _train_one(
            paths,
            work,
            model_dir,
            model_id,
            tp,
            seed=seed,
            cap=cap,
            x_fit=x_fit,
            x_dev=x_dev,
            y_dev=y_dev,
            fit=fit,
            meta=meta,
            split_manifest=split_meta.get("split_manifest"),
            code=code,
            store=store,
        )
        m = out[model_dir]["dev_metrics"]
        print(
            f"train: {model_dir} fitted on {fit['rows']} normal rows; dev "
            + ", ".join(f"{k}={v['status']}" for k, v in sorted(m.items())),
            file=sys.stderr,
        )
    return out


def _train_one(
    paths: FactoryPaths,
    work: Path,
    model_dir: str,
    model_id: str,
    tp: Mapping[str, Any],
    *,
    seed: int,
    cap: float,
    x_fit: np.ndarray,
    x_dev: np.ndarray,
    y_dev: np.ndarray,
    fit: Mapping[str, Any],
    meta: Mapping[str, Any],
    split_manifest: str | None,
    code: str,
    store: Any,
) -> dict[str, Any]:
    started_at = datetime.now(UTC)
    t0, c0 = time.monotonic(), time.process_time()
    hyper = _model_params(model_id, tp)
    model_file, loader = MODEL_FILES[model_id]
    if model_id == "robust-distance":
        bm = baseline.RobustDistance.fit(x_fit)
        data = bm.to_bytes()
        model_info: dict[str, Any] = {
            "feature_names": list(bm.feature_names),
            "scale_fallbacks": bm.scale_fallbacks,
        }
    else:
        im = iforest.fit(x_fit, seed=seed, params=hyper)
        data = iforest.to_bytes(im)
        model_info = {
            "feature_names": [str(n) for n in im.feature_names_in_],
            "max_samples": int(im.max_samples_),
        }
    out = work / "model" / model_dir
    write_atomic(out / model_file, data)
    write_atomic(out / "preprocess.json", json_bytes(ft.spec()))
    scorer = load_scorer(model_id, out / model_file)  # dev scores come from the saved file
    dev_scores = scorer.score(x_dev)
    choice = select_threshold(dev_scores, cap)
    write_atomic(out / "threshold.json", json_bytes(_threshold_doc(choice, tp)))
    metrics = devmetrics.dev_metrics(y_dev, dev_scores, choice.threshold, choice.alert_rate_cap)
    artifacts = {name: digest_file(out / name) for name in (model_file, *ARTIFACTS)}
    key = trial_key(model_dir, meta, tp, code)
    resources = {
        "wall_seconds": round(time.monotonic() - t0, 3),
        "cpu_seconds": round(time.process_time() - c0, 3),
        "peak_rss_mib": _peak_rss_mib(),
    }
    run_id, reused = _record(
        store,
        paths,
        out,
        key,
        model_dir,
        model_id,
        seed=seed,
        cap=cap,
        tp=tp,
        hyper=hyper,
        fit=fit,
        choice=choice,
        metrics=metrics,
        artifacts=artifacts,
        meta=meta,
        code=code,
        resources=resources,
    )
    doc = {
        "schema_version": TRAIN_SCHEMA,
        "case": CASE,
        "model_dir": model_dir,
        "model_id": model_id,
        "family": FAMILIES[model_id],
        "loader": loader,
        "trial_key": key,
        "experiment": EXPERIMENT,
        "mlflow_run_id": run_id,
        "mlflow_run_reused": reused,
        "seed": seed,
        "params": hyper,
        "fit": {**fit, **model_info},
        "threshold": _threshold_doc(choice, tp),
        "dev_metrics": {k: v.as_dict() for k, v in metrics.items()},
        "artifacts": artifacts,
        "inputs": {**dict(meta.get("files", {})), "split_manifest": split_manifest},
        "code_digest": code,
        "preprocess_digest": ft.spec_digest(),
        "started_at": started_at.isoformat(),
        "ended_at": datetime.now(UTC).isoformat(),
        "resources": resources,
    }
    write_atomic(out / "train.json", json.dumps(doc, indent=1, sort_keys=True).encode())
    return doc


def _threshold_doc(choice: ThresholdChoice, tp: Mapping[str, Any]) -> dict[str, Any]:
    return {
        **choice.as_dict(),
        "rule": ALERT_RULE,
        "score_direction": SCORE_DIRECTION,
        "alert_rate_cap_status": str(tp.get("alert_rate_cap_status", "proposal_pending_business_owner")),
    }


def _record(
    store: Any,
    paths: FactoryPaths,
    out: Path,
    key: str,
    model_dir: str,
    model_id: str,
    *,
    seed: int,
    cap: float,
    tp: Mapping[str, Any],
    hyper: Mapping[str, Any],
    fit: Mapping[str, Any],
    choice: ThresholdChoice,
    metrics: Mapping[str, devmetrics.DevMetric],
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
        "alert_rate_cap": cap,
        "alert_rate_cap_status": str(tp.get("alert_rate_cap_status", "proposal_pending_business_owner")),
        "preprocess_version": ft.PREPROCESS_VERSION,
        "score_direction": SCORE_DIRECTION,
        "fit_rows": int(fit["rows"]),
        "fit_rows_digest": str(fit["rows_digest"]),
        "train_rows": int(fit["train_rows"]),
        "excluded_train_failures": int(fit["excluded_train_failures"]),
        "code_digest": code,
        **{f"hp.{k}": v for k, v in sorted(hyper.items())},
        **{f"artifact.{name}": d for name, d in sorted(artifacts.items())},
    }
    values: dict[str, float] = {
        "dev.threshold": choice.threshold,
        "dev.alert_rate": choice.alert_rate,
        "dev.rows": float(choice.n),
    }
    tags: dict[str, str] = {}
    for name, m in metrics.items():
        tags[f"dev.{name}.status"] = m.status
        if m.value is not None:
            values[f"dev.{name}"] = m.value
    datasets = [
        DatasetRef(
            name=f"anomaly-features.{split}",
            digest=str(meta["files"][split]),
            context=split,
            source=f"work/{CASE}/features/{split}.parquet",
        )
        for split in ("train", "dev")
        if split in meta.get("files", {})
    ]
    example = pd.DataFrame([ft.EXAMPLE_RECORD])
    signature = signature_from_examples(
        example, pd.DataFrame([{"anomaly_score": 0.5, "threshold": 0.5, "review_recommended": False}])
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
    run = store.record(
        TrialRecord(**base, status="FINISHED", metrics=values, resources=Resources(**resources))
    )
    return str(run.run_id), False


def predict_dev(root: Path, work: Path, params: Mapping[str, Any]) -> dict[str, str]:
    paths = FactoryPaths(root)
    dev_df = pd.read_parquet(work / "features" / "dev.parquet")
    x_dev = ft.encode(ft.select(dev_df))
    row_ids = dev_df[ft.ROW_ID].astype(str).to_numpy()
    written: dict[str, str] = {}
    for model_dir, model_id in MODELS.items():
        mdir = work / "model" / model_dir
        doc = json.loads((mdir / "train.json").read_text())
        for name, d in doc["artifacts"].items():
            if digest_file(mdir / name) != d:
                raise TrainError(f"{model_dir}/{name} changed after training")
        scores = load_scorer(model_id, mdir / MODEL_FILES[model_id][0]).score(x_dev)
        alerts = int((scores >= float(doc["threshold"]["threshold"])).sum())
        if alerts != int(doc["threshold"]["dev_alerts"]):
            raise TrainError(f"{model_dir}: dev scores differ from the ones the threshold was chosen on")
        frame = pd.DataFrame({"row_id": row_ids, "score": scores.astype(np.float64)})
        dst = work / "predictions" / model_dir / "dev.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".partial")
        frame.to_parquet(tmp, index=False)
        tmp.replace(dst)
        written[model_dir] = _rel(paths, dst)
        print(f"predict_dev: {model_dir} scored {len(frame)} dev rows", file=sys.stderr)
    return written
