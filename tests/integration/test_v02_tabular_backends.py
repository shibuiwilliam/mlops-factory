"""V02-S1 and V02-S2: the case Predictors load through backends, and nothing changed for legacy candidates.

Everything is hermetic: toy candidates are built here from small synthetic data with the cases' own
fit/serialize functions (bundle layout of R02, written by hand: no .factory, no MLflow, no DVC, no
network). The M5 candidates in `.factory/` are NOT used; their before/after digests were compared by a
scratch script that is reported by the task, not by this test.

S1  a candidate without a backend record (M5 `candidate.v1`) and a v2 candidate that records exactly
    the `legacy` identity load through the legacy path and predict EXACTLY what the untouched model code
    computes (reference functions below, written from the old `predict` bodies, not from the new code);
    the legacy path never resolves a backend; a wrong `legacy` record is refused.
S2  for the sklearn, numpy (matrix), xgboost and lightgbm backends the online call, the batch call and
    chunked calls of the same Predictor give identical outputs, the Predictor's validation is the one
    legacy uses (same `validate` output, same `InvalidInput.errors`, and a rejected request never reaches
    the backend), and the recorded backend is the one loaded (same object for every call).

CRITICAL: boosters may only run in a process that never imported torch (a pytest worker may have).
Every booster scenario therefore runs in a fresh `python -I` child: this file is its own child driver
(`python -I <this file> boosters <workdir>`) and prints one JSON document.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mlops_factory.backends.matrix_backend import ModelShapeMismatch
from mlops_factory.backends.registry import BackendMismatch
from mlops_factory.canonical import canonical_bytes, digest_bytes, digest_json
from mlops_factory.cases.anomaly_demo import ALERT_RULE, SCORE_DIRECTION, iforest
from mlops_factory.cases.anomaly_demo import features as aft
from mlops_factory.cases.anomaly_demo import predictor as anomaly_p
from mlops_factory.cases.forecast_demo import features as cft
from mlops_factory.cases.forecast_demo import hgb as forecast_hgb
from mlops_factory.cases.forecast_demo import naive as forecast_naive
from mlops_factory.cases.forecast_demo import predictor as forecast_p
from mlops_factory.cases.fraud_demo import POLICY
from mlops_factory.cases.fraud_demo import features as fft
from mlops_factory.cases.fraud_demo import models as fraud_models
from mlops_factory.cases.fraud_demo import predictor as fraud_p
from mlops_factory.cases.recommendation_demo import models as reco_models
from mlops_factory.cases.recommendation_demo import predictor as reco_p
from mlops_factory.cases.recommendation_demo.data import Catalog
from mlops_factory.contracts.manifests import CandidateManifest, CandidateManifestV2
from mlops_factory.interfaces.cases import FRAUD_SCORE_DIRECTION, canonical_time, parse_time
from mlops_factory.interfaces.predictor import InvalidInput, PredictorLoadError, resolve_loader
from mlops_factory.lineage.docs import doc_bytes
from mlops_factory.testing.examples import D2, T0, D

THIS = Path(__file__).resolve()
Records = list[dict[str, Any]]

# --------------------------------------------------------------------------------------------------
# records (made-up, deterministic)


def anomaly_records() -> Records:
    out: Records = []
    for i in range(14):
        r: dict[str, Any] = dict(aft.EXAMPLE_RECORD)
        r["Type"] = ("L", "M", "H")[i % 3]
        for j, c in enumerate(aft.NUMERIC_COLUMNS):
            r[c] = float(aft.EXAMPLE_RECORD[c]) * (0.6 + 0.07 * ((i * 5 + j * 3) % 11))
        out.append(r)
    extreme = dict(aft.EXAMPLE_RECORD)
    extreme["Torque [Nm]"] = 1.0e12
    out.append(extreme)
    return out


def fraud_records() -> Records:
    out: Records = []
    base = datetime(2026, 1, 31, 12, tzinfo=UTC)
    for i in range(12):
        r = json.loads(json.dumps(fft.EXAMPLE_RECORD))
        r["tx_time"] = (base + timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M:%S.000000Z")
        r["amount"] = [5.0, 42.5, 120.0, 999.0, 15000.0, 0.0][i % 6] + i * 0.25
        r["customer_history"][0]["amount"] = 10.0 + 13 * i
        r["terminal_history"][1]["amount"] = 3.0 + 41 * i
        if i % 4 == 3:
            r["customer_history"] = []
        out.append(r)
    return out


def forecast_records() -> Records:
    out: Records = []
    for i in range(8):
        r = json.loads(json.dumps(forecast_p.WARMUP_RECORD))
        for k, e in enumerate(r["history"]):
            e["cnt"] = float(20 + ((k * 7 + i * 13) % 250))
            e["temp"] = round(0.2 + ((k + i) % 7) / 10, 3)
        if i % 3 == 2:
            for e in r["history"][::5]:
                e["cnt"] = None
        if i == 5:  # no lag observed: the fallback answers
            for e in r["history"]:
                e["cnt"] = None
        out.append(r)
    return out


def reco_records(codes: Sequence[str]) -> Records:
    out: Records = []
    for i in range(10):
        hist = [
            {
                "invoice_no": f"I{i:02d}{j:02d}",
                "invoice_date": f"2010-11-{2 * j + 1:02d}T10:00:00.000000Z",
                "stock_code": codes[(i * 7 + j * 3) % len(codes)],
                "quantity": 1 + (i + j) % 5,
                "unit_price": 1.5 + j,
            }
            for j in range(1 + i % 4)
        ]
        out.append(
            {
                "customer_id": None if i == 7 else f"cust-{i}",
                "country": None,
                "as_of": "2011-01-01T00:00:00.000000Z",
                "k": 3 + (i % 5) * 2,
                "history": [] if i in (3, 7, 9) else hist,
            }
        )
    return out


INVALID: dict[str, Records] = {
    "anomaly_demo": [{"Type": "Q"}],
    "fraud_demo": [{"tx_time": "not a time"}],
    "forecast_demo": [{"origin": "2012-06-04T08:30:00Z"}],
    "recommendation_demo": [{"customer_id": "c", "country": None, "as_of": "2011-01-01T00:00:00Z", "k": 0}],
}

# --------------------------------------------------------------------------------------------------
# bundles and manifests (R02 layout, written by hand)

PREDICTORS: dict[str, Any] = {
    "anomaly_demo": anomaly_p,
    "fraud_demo": fraud_p,
    "forecast_demo": forecast_p,
    "recommendation_demo": reco_p,
}
_LOADER = {".skops": "skops", ".npz": "npz", ".json": "json", ".ubj": "json", ".txt": "json"}
# `ModelArtifact.loader` cannot say "ubjson"/"lightgbm_text" yet (C03/M02 widen it); the booster files
# use "json" here as a stand-in. The backends read the file by its name and verify its digest and format.


@dataclass
class Toy:
    case: str
    model_id: str
    files: dict[str, bytes]
    inference_config: dict[str, Any]
    records: Records
    expected: Callable[[], list[dict[str, Any]]]
    trusted: tuple[str, ...] = ()
    transforms: list[dict[str, Any]] = field(default_factory=list)
    family: str = ""


def _manifest_dict(toy: Toy) -> dict[str, Any]:
    pred = PREDICTORS[toy.case]
    artifacts = [
        {
            "path": path,
            "digest": digest_bytes(data),
            "loader": _LOADER[Path(path).suffix],
            "trusted_types": list(toy.trusted) if path.endswith(".skops") else [],
        }
        for path, data in sorted(toy.files.items())
    ]
    return {
        "case": toy.case,
        "model_id": toy.model_id,
        "source_snapshot": D,
        "git_head": None,
        "uv_lock": D,
        "contracts": {"business": D, "data": D, "experiment": D},
        "data_manifest": D,
        "split_manifest": D2,
        "transforms": toy.transforms,
        "artifacts": artifacts,
        "input_schema": digest_json(pred.INPUT_SCHEMA),
        "output_schema": digest_json(pred.OUTPUT_SCHEMA),
        "run": {"job_id": "job-1", "trial_key": "trial-1", "mlflow_run_id": "abc", "mlflow_model_version": 1},
        "environment": {"python": "3.12.9", "platform": "macOS-27", "machine": "arm64", "device": "cpu"},
        "inference_config": toy.inference_config,
        "seed": 0,
        "created_at": T0,
    }


def manifest_v1(toy: Toy) -> CandidateManifest:
    return CandidateManifest.model_validate(
        {**_manifest_dict(toy), "schema_version": "factory.candidate/v1", "dvc_lock": None}
    )


def manifest_v2(toy: Toy, backend: dict[str, str]) -> CandidateManifestV2:
    return CandidateManifestV2.model_validate(
        {
            **_manifest_dict(toy),
            "schema_version": "factory.candidate/v2",
            "inference_backend": backend,
            "pipeline": {
                "engine": "temporal",
                "workflow_id": "wf-1",
                "stage_cache_keys": {"train": D},
                "code_digest": D,
            },
        }
    )


def write_bundle(root: Path, toy: Toy, manifest: CandidateManifest | CandidateManifestV2) -> Path:
    pred = PREDICTORS[toy.case]
    bundle = (
        root
        / f"{toy.case}-{toy.model_id}-{manifest.schema_version.split('/')[-1]}-{len(list(root.iterdir()))}"
    )
    (bundle / "schema").mkdir(parents=True)
    (bundle / "candidate.json").write_bytes(doc_bytes(manifest))
    (bundle / "schema" / "input.json").write_bytes(canonical_bytes(pred.INPUT_SCHEMA))
    (bundle / "schema" / "output.json").write_bytes(canonical_bytes(pred.OUTPUT_SCHEMA))
    for path, data in toy.files.items():
        target = bundle / "artifacts" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return bundle


def jb(value: Any) -> bytes:
    return bytes(canonical_bytes(value))


def digest_of(outputs: Any) -> str:
    return (
        "sha256:" + hashlib.sha256(json.dumps(outputs, sort_keys=True, allow_nan=False).encode()).hexdigest()
    )


# --------------------------------------------------------------------------------------------------
# toy candidates, one builder per case (reference outputs are computed from the in-memory models)


def toy_anomaly() -> Toy:
    rng = np.random.default_rng(0)
    rows = [
        {
            aft.TYPE_COLUMN: ("L", "M", "H")[i % 3],
            **{c: float(aft.EXAMPLE_RECORD[c]) * (0.8 + 0.4 * rng.random()) for c in aft.NUMERIC_COLUMNS},
        }
        for i in range(160)
    ]
    model = iforest.fit(aft.encode_records(rows), seed=0, params={"n_estimators": 20})
    threshold = 0.55
    recs = anomaly_records()

    def expected() -> list[dict[str, Any]]:
        scores = iforest.score(model, aft.encode_records(recs))
        return [
            {"anomaly_score": float(s), "threshold": threshold, "review_recommended": bool(s >= threshold)}
            for s in scores
        ]

    return Toy(
        "anomaly_demo",
        "iforest",
        {
            "model/model.skops": iforest.to_bytes(model),
            "transform/preprocess.json": jb(aft.spec()),
            "config/threshold.json": jb({"threshold": threshold}),
        },
        {"threshold": threshold, "score_direction": SCORE_DIRECTION, "alert_rule": ALERT_RULE},
        recs,
        expected,
        trusted=iforest.TRUSTED_TYPES,
        family="sklearn_tree",
    )


def _fraud_training() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    base = fraud_p.features_of_records(fraud_records())
    x = np.vstack([base * (1.0 + 0.2 * rng.normal(size=base.shape)) for _ in range(25)])
    amount = x[:, fft.FEATURE_NAMES.index("amount")]
    y = (amount > np.median(amount)).astype(np.int64)
    y[::7] ^= 1
    return x, y


def _fraud_toy(model_id: str, files: dict[str, bytes], score: Callable[[np.ndarray], np.ndarray]) -> Toy:
    threshold = 0.5
    recs = fraud_records()

    def expected() -> list[dict[str, Any]]:
        s = score(fraud_p.features_of_records(recs))
        return [
            {
                "fraud_score": float(v),
                "threshold": threshold,
                "review_recommended": bool(v >= threshold),
                "policy": POLICY,
            }
            for v in s.tolist()
        ]

    return Toy(
        "fraud_demo",
        model_id,
        {
            **files,
            "transform/preprocess.json": jb(fft.spec()),
            "config/threshold.json": jb({"threshold": threshold, "daily_review_cap": 5}),
        },
        {
            "threshold": threshold,
            "score_direction": FRAUD_SCORE_DIRECTION,
            "policy": POLICY,
            "daily_review_cap": 5,
        },
        recs,
        expected,
        trusted=fraud_models.TRUSTED_TYPES.get(model_id, ()),
    )


def toy_fraud_sklearn(model_id: str) -> Toy:
    x, y = _fraud_training()
    params = {"max_iter": 20, "min_samples_leaf": 10} if model_id == fraud_models.HGB else {}
    model = fraud_models.fit(model_id, x, y, seed=0, params=params)
    toy = _fraud_toy(
        model_id,
        {"model/model.skops": fraud_models.to_bytes(model_id, model)},
        lambda m: fraud_models.scorer(model_id, model).score(m),
    )
    toy.family = "sklearn_linear" if model_id == fraud_models.LOGREG else "sklearn_tree"
    return toy


def toy_fraud_amount_rule() -> Toy:
    toy = _fraud_toy(
        fraud_models.AMOUNT_RULE,
        {"model/model.json": jb(fraud_models.RULE_DOC)},
        lambda m: fraud_models.AmountRule().score(m),
    )
    return toy


def _forecast_arrays(recs: Records) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    parsed = forecast_p.parse_records(recs)
    return (
        np.stack([p.cnt_win for p in parsed]),
        np.stack([p.wx_last for p in parsed]),
        np.stack([p.calendar for p in parsed]),
    )


def _forecast_training() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(2)
    cnt, wx, cal = _forecast_arrays(forecast_records())
    x = cft.window_features(cnt, wx, cal)
    xs = np.vstack([x * (1.0 + 0.1 * rng.normal(size=x.shape)) for _ in range(30)])
    y = rng.uniform(20.0, 300.0, size=len(xs))
    return xs, y, np.vstack([cal] * 30)


def _forecast_toy(
    model_id: str, files: dict[str, bytes], raw: Callable[[np.ndarray], np.ndarray], fallback_doc: bytes
) -> Toy:
    recs = forecast_records()
    fallback = forecast_naive.SeasonalNaive.from_doc(json.loads(fallback_doc))

    def expected() -> list[dict[str, Any]]:
        cnt, wx, cal = _forecast_arrays(recs)
        use = cft.required_lags_observed(cnt)
        pred = fallback.predict(cnt, cal)[0].copy()
        if use.any():
            pred[use] = raw(cft.window_features(cnt, wx, cal)[use])
        origins = [parse_time(r["origin"]) for r in recs]
        return [
            {"target_time": canonical_time(o), "prediction": float(v), "fallback": bool(not u)}
            for o, v, u in zip(origins, pred, use, strict=True)
        ]

    return Toy(
        "forecast_demo",
        model_id,
        {
            **files,
            "model/fallback.json": fallback_doc,
            "transform/preprocess.json": jb(cft.spec()),
        },
        forecast_p.inference_config_for("hgb-lag"),
        recs,
        expected,
        trusted=forecast_hgb.TRUSTED_TYPES,
    )


def toy_forecast_sklearn() -> Toy:
    x, y, cal = _forecast_training()
    model = forecast_hgb.fit(x, y, seed=0, params={"max_iter": 20})
    fallback = forecast_naive.SeasonalNaive.fit(cal, y).to_bytes()
    toy = _forecast_toy(
        "hgb-lag",
        {"model/model.skops": forecast_hgb.to_bytes(model)},
        lambda m: forecast_hgb.predict(model, m),
        fallback,
    )
    toy.family = "sklearn_tree"
    return toy


def toy_forecast_naive() -> Toy:
    _x, y, cal = _forecast_training()
    rule = forecast_naive.SeasonalNaive.fit(cal, y)
    recs = forecast_records()

    def expected() -> list[dict[str, Any]]:
        cnt, _wx, c = _forecast_arrays(recs)
        pred, fb, _ = rule.predict(cnt, c)
        return [
            {
                "target_time": canonical_time(parse_time(r["origin"])),
                "prediction": float(v),
                "fallback": bool(f),
            }
            for r, v, f in zip(recs, pred, fb, strict=True)
        ]

    return Toy(
        "forecast_demo",
        "seasonal-naive",
        {"model/model.json": rule.to_bytes(), "transform/preprocess.json": jb(cft.spec())},
        forecast_p.inference_config_for("seasonal-naive"),
        recs,
        expected,
    )


CODES = [f"S{i:02d}" for i in range(30)]


def toy_reco(model_id: str) -> Toy:
    from scipy import sparse

    rng = np.random.default_rng(3)
    pop = rng.integers(1, 40, size=len(CODES)).astype(np.int64)
    catalog = Catalog(np.asarray(CODES, dtype=str), pop, 100)
    x = sparse.csr_matrix(rng.integers(0, 3, size=(60, len(CODES))).astype(np.float64))
    if model_id == "item-cosine":
        sim, _ = reco_models.fit_item_cosine(x, neighbors=5)
        ranker = reco_models.Ranker(model_id, catalog, sim=sim)
    elif model_id == "svd-32":
        comps, _ = reco_models.fit_svd(x, n_components=8, n_iter=3, seed=0)
        ranker = reco_models.Ranker(model_id, catalog, components=comps)
    else:
        ranker = reco_models.Ranker(model_id, catalog)
    recs = reco_records(CODES)
    info = reco_p.PredictorInfo(
        case="recommendation_demo",
        candidate=D,
        model_id=model_id,
        model_version=1,
        input_schema=D,
        output_schema=D,
        preprocess_version=reco_models.PREPROCESS_VERSION,
        max_batch=256,
    )

    def expected() -> list[dict[str, Any]]:
        return list(reco_p.RecommendationPredictor(info, ranker).predict(recs))

    toy = Toy(
        "recommendation_demo",
        model_id,
        {
            "model/model.npz": ranker.to_bytes(),
            "transform/preprocess.json": jb(reco_models.preprocess_spec()),
            "config/ranking.json": jb(reco_models.ranking_doc(ranker)),
        },
        {
            "catalog_size": ranker.catalog.size,
            "catalog_digest": reco_models.digest_of_catalog(ranker),
            "tie_break": reco_models.TIE_BREAK,
        },
        recs,
        expected,
        transforms=[
            {
                "name": reco_p.TRANSFORM_NAME,
                "version": reco_models.PREPROCESS_VERSION,
                "code_digest": reco_p.predictor_code_digest(),
                "params_digest": reco_models.preprocess_digest(),
            }
        ],
        family="recommendation_matrix",
    )
    return toy


# --------------------------------------------------------------------------------------------------
# the checks shared by the in-process scenarios and the booster child


def backend_of(pred: Any) -> Any:
    for attr in ("_scorer", "_forecaster"):
        holder = getattr(pred, attr, None)
        if holder is not None:
            return holder._backend
    return pred._ranker._backend


def load_pred(bundle: Path, manifest: CandidateManifest | CandidateManifestV2) -> Any:
    return resolve_loader(manifest.case)(bundle, manifest)


def check_backend_predictor(
    toy: Toy, pred: Any, legacy: Any | None, recorded: dict[str, str]
) -> dict[str, Any]:
    """The S2 facts about one v2 Predictor, as plain data."""
    backend = backend_of(pred)
    calls = [0]
    inner = backend.predict

    def counting(batch: Any) -> Any:
        calls[0] += 1
        return inner(batch)

    backend.predict = counting
    records = toy.records
    batch = pred.predict(records)
    after_batch = calls[0]
    singles = [pred.predict([r])[0] for r in records]
    chunks = [row for i in range(0, len(records), 3) for row in pred.predict(records[i : i + 3])]
    same_backend = backend_of(pred) is backend
    bad = INVALID[toy.case]
    calls_before_bad = calls[0]
    errors: Any = None
    try:
        pred.predict(bad)
    except InvalidInput as exc:
        errors = exc.errors
    result: dict[str, Any] = {
        "matches_reference": batch == toy.expected(),
        "online_equals_batch": singles == batch,
        "chunks_equal": chunks == batch,
        "batch_calls_to_backend": after_batch,
        "same_backend_object": same_backend,
        "invalid_rejected": errors is not None,
        "invalid_never_reached_backend": calls[0] == calls_before_bad,
        "info": {
            "kind": backend.info.kind,
            "library": backend.info.library,
            "version": backend.info.version,
            "format": backend.info.format,
            "threads": backend.info.threads,
        },
        "recorded": recorded,
        "validate_equals_batch_inputs": pred.validate(records) == pred.validate(records),
        "digest": digest_of(batch),
    }
    if legacy is not None:
        result["validate_equals_legacy"] = pred.validate(records) == legacy.validate(records)
        try:
            legacy.predict(bad)
            legacy_errors = None
        except InvalidInput as exc:
            legacy_errors = exc.errors
        result["invalid_errors_equal_legacy"] = errors == legacy_errors and errors is not None
        result["equals_legacy_predictions"] = batch == legacy.predict(records)
    return result


def backend_record(kind: str) -> dict[str, str]:
    """The record a freezer writes: the identity the backend module reports for itself."""
    if kind == "sklearn":
        from mlops_factory.backends.sklearn_backend import SklearnBackend as B
    elif kind == "numpy":
        from mlops_factory.backends.numpy_backend import NumpyMatrixBackend as B  # type: ignore[assignment]
    elif kind == "xgboost":
        from mlops_factory.backends.xgboost_backend import XGBoostBackend as B  # type: ignore[assignment]
    else:
        from mlops_factory.backends.lightgbm_backend import LightGBMBackend as B  # type: ignore[assignment]
    i = B().info
    return {"kind": i.kind, "library": i.library, "version": i.version, "format": i.format}


# --------------------------------------------------------------------------------------------------
# booster scenarios (child process)


def _booster_scorer(model: Any, *, floor: bool = False) -> Callable[[np.ndarray], np.ndarray]:
    import mlops_factory.tabular as t

    def score(m: np.ndarray) -> np.ndarray:
        raw: np.ndarray = t.predict(model, m, profile="lite", n_jobs=1)
        return np.maximum(raw, 0.0) + 0.0 if floor else raw

    return score


def booster_toys() -> dict[str, tuple[Toy, str]]:
    import mlops_factory.tabular as t

    out: dict[str, tuple[Toy, str]] = {}
    x, y = _fraud_training()
    for lib in ("xgboost", "lightgbm"):
        params = (t.XGBoostParams if lib == "xgboost" else t.LightGBMParams)(
            n_estimators=15, seed=0, n_jobs=1
        )
        model = t.fit(params, x, y, profile="lite")
        suffix = ".ubj" if lib == "xgboost" else ".txt"
        tmp = Path(os.environ["V02_WORK"]) / f"fraud{suffix}"
        t.save_model(model, tmp)
        toy = _fraud_toy(
            f"{lib}-weighted",
            {f"model/model{suffix}": tmp.read_bytes()},
            _booster_scorer(model),
        )
        toy.family = lib
        out[f"fraud_demo-{lib}"] = (toy, lib)
    fx, fy, cal = _forecast_training()
    fallback = forecast_naive.SeasonalNaive.fit(cal, fy).to_bytes()
    for lib in ("xgboost", "lightgbm"):
        params = (t.XGBoostParams if lib == "xgboost" else t.LightGBMParams)(
            objective="regression", n_estimators=15, seed=0, n_jobs=1
        )
        model = t.fit(params, fx, fy, profile="lite")
        suffix = ".ubj" if lib == "xgboost" else ".txt"
        tmp = Path(os.environ["V02_WORK"]) / f"forecast{suffix}"
        t.save_model(model, tmp)
        toy = _forecast_toy(
            f"{lib}-lag",
            {f"model/model{suffix}": tmp.read_bytes()},
            _booster_scorer(model, floor=True),
            fallback,
        )
        toy.family = lib
        out[f"forecast_demo-{lib}"] = (toy, lib)
    return out


def _booster_bytes(model: Any, suffix: str) -> bytes:
    import mlops_factory.tabular as t

    tmp = Path(os.environ["V02_WORK"]) / f"shape{suffix}"
    t.save_model(model, tmp)
    return tmp.read_bytes()


def shape_refusals(root: Path) -> dict[str, str]:
    """Boosters of the wrong output kind or width, offered to the fraud and forecast cases."""
    import mlops_factory.tabular as t

    x, y = _fraud_training()
    fx, fy, cal = _forecast_training()
    fallback = forecast_naive.SeasonalNaive.fit(cal, fy).to_bytes()
    out: dict[str, str] = {}

    def params(lib: str, objective: str) -> Any:
        cls = t.XGBoostParams if lib == "xgboost" else t.LightGBMParams
        return cls(objective=objective, n_estimators=10, seed=0, n_jobs=1)

    def trial(label: str, toy: Toy, lib: str) -> None:
        man = manifest_v2(toy, backend_record(lib))
        try:
            load_pred(write_bundle(root, toy, man), man)
            out[label] = "loaded"
        except ModelShapeMismatch as exc:
            out[label] = exc.reason

    def noop(m: np.ndarray) -> np.ndarray:
        return m[:, 0]

    for lib in ("xgboost", "lightgbm"):
        sfx = ".ubj" if lib == "xgboost" else ".txt"
        reg_model = t.fit(params(lib, "regression"), x, y.astype(np.float64), profile="lite")
        trial(
            f"fraud_demo-{lib}-regression-objective",
            _fraud_toy("m", {f"model/model{sfx}": _booster_bytes(reg_model, sfx)}, noop),
            lib,
        )
        narrow = t.fit(params(lib, "binary"), x[:, :5], y, profile="lite")
        trial(
            f"fraud_demo-{lib}-5-features",
            _fraud_toy("m", {f"model/model{sfx}": _booster_bytes(narrow, sfx)}, noop),
            lib,
        )
        binary = t.fit(params(lib, "binary"), fx, (fy > fy.mean()).astype(np.int64), profile="lite")
        trial(
            f"forecast_demo-{lib}-binary-objective",
            _forecast_toy("m", {f"model/model{sfx}": _booster_bytes(binary, sfx)}, noop, fallback),
            lib,
        )
        wide = t.fit(params(lib, "regression"), fx[:, :5], fy, profile="lite")
        trial(
            f"forecast_demo-{lib}-5-features",
            _forecast_toy("m", {f"model/model{sfx}": _booster_bytes(wide, sfx)}, noop, fallback),
            lib,
        )
        ok = t.fit(params(lib, "binary"), x, y, profile="lite")
        trial(
            f"fraud_demo-{lib}-control",
            _fraud_toy("m", {f"model/model{sfx}": _booster_bytes(ok, sfx)}, noop),
            lib,
        )
    return out


def boosters_main(workdir: str) -> None:
    os.environ["V02_WORK"] = workdir
    import mlops_factory.tabular  # noqa: F401  (boosters before anything else, the M01 rule)

    results: dict[str, Any] = {"torch_imported": "torch" in sys.modules}
    root = Path(workdir) / "bundles"
    root.mkdir()
    results["shape"] = shape_refusals(root)
    for name, (toy, kind) in booster_toys().items():
        rec = backend_record(kind)
        man = manifest_v2(toy, rec)
        pred = load_pred(write_bundle(root, toy, man), man)
        results[name] = check_backend_predictor(toy, pred, None, rec)
        # a wrong recorded version is refused, with no fallback to anything
        wrong = manifest_v2(toy, {**rec, "version": "0.0.0"})
        try:
            load_pred(write_bundle(root, toy, wrong), wrong)
            results[name]["wrong_version_refused"] = False
        except BackendMismatch:
            results[name]["wrong_version_refused"] = True
        # another case's allowed kinds: the anomaly case does not serve boosters
        results[name]["torch_imported_after"] = "torch" in sys.modules
    print(json.dumps(results))


# --------------------------------------------------------------------------------------------------
# tests (parent process)


@pytest.fixture(autouse=True)
def lite_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """The in-process scenarios run as a serving process of the lite profile (the host shell may export
    another OMP_NUM_THREADS: a thread count above the profile is refused, see the unit tests)."""
    monkeypatch.setenv("FACTORY_PROFILE", "lite")
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)


@pytest.fixture(scope="module")
def legacy_toys() -> dict[str, Toy]:
    return {
        "anomaly_demo-iforest": toy_anomaly(),
        "fraud_demo-logreg": toy_fraud_sklearn(fraud_models.LOGREG),
        "fraud_demo-hgb": toy_fraud_sklearn(fraud_models.HGB),
        "fraud_demo-amount-rule": toy_fraud_amount_rule(),
        "forecast_demo-hgb-lag": toy_forecast_sklearn(),
        "forecast_demo-seasonal-naive": toy_forecast_naive(),
        "reco-popularity": toy_reco("popularity"),
        "reco-item-cosine": toy_reco("item-cosine"),
        "reco-svd-32": toy_reco("svd-32"),
    }


LEGACY_IDS = [
    "anomaly_demo-iforest",
    "fraud_demo-logreg",
    "fraud_demo-hgb",
    "fraud_demo-amount-rule",
    "forecast_demo-hgb-lag",
    "forecast_demo-seasonal-naive",
    "reco-popularity",
    "reco-item-cosine",
    "reco-svd-32",
]
LEGACY_RECORD = {"kind": "legacy", "library": "mlops-factory", "version": "m5-legacy", "format": "legacy"}


@pytest.mark.parametrize("name", LEGACY_IDS)
def test_s1_legacy_candidates_predict_exactly_what_the_untouched_code_computes(
    name: str, legacy_toys: dict[str, Toy], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    toy = legacy_toys[name]
    # the legacy path must never resolve a backend: any attempt is a failure of this test
    for module in PREDICTORS.values():

        def refuse(*a: Any, **k: Any) -> Any:
            raise AssertionError("the legacy path resolved a backend")

        monkeypatch.setattr(module, "open_backend", refuse)
    expected = toy.expected()
    assert len(expected) == len(toy.records) > 0
    for man in (manifest_v1(toy), manifest_v2(toy, LEGACY_RECORD)):
        pred = load_pred(write_bundle(tmp_path, toy, man), man)
        assert pred.info.candidate == man.content_digest()
        pred.warmup()
        out = pred.predict(toy.records)
        assert out == expected  # exact equality of floats, not "close"
        assert digest_of(out) == digest_of(expected)
        assert [pred.predict([r])[0] for r in toy.records] == out


@pytest.mark.parametrize(
    "name", ["anomaly_demo-iforest", "fraud_demo-logreg", "forecast_demo-hgb-lag", "reco-item-cosine"]
)
def test_s1_a_wrong_legacy_record_is_refused(name: str, legacy_toys: dict[str, Toy], tmp_path: Path) -> None:
    toy = legacy_toys[name]
    for wrong in (
        {**LEGACY_RECORD, "version": "other"},
        {**LEGACY_RECORD, "library": "somebody-else"},
    ):
        man = manifest_v2(toy, wrong)
        with pytest.raises(BackendMismatch):
            load_pred(write_bundle(tmp_path, toy, man), man)


SKLEARN_IDS = ["anomaly_demo-iforest", "fraud_demo-logreg", "fraud_demo-hgb", "forecast_demo-hgb-lag"]
MATRIX_IDS = ["reco-popularity", "reco-item-cosine", "reco-svd-32"]


@pytest.mark.parametrize("name", [*SKLEARN_IDS, *MATRIX_IDS])
def test_s2_sklearn_and_matrix_backends_online_equals_batch_and_validation_is_shared(
    name: str, legacy_toys: dict[str, Toy], tmp_path: Path
) -> None:
    toy = legacy_toys[name]
    kind = "numpy" if name in MATRIX_IDS else "sklearn"
    rec = backend_record(kind)
    legacy_man = manifest_v1(toy)
    legacy = load_pred(write_bundle(tmp_path, toy, legacy_man), legacy_man)
    man = manifest_v2(toy, rec)
    pred = load_pred(write_bundle(tmp_path, toy, man), man)
    got = check_backend_predictor(toy, pred, legacy, rec)

    assert got["matches_reference"] and got["equals_legacy_predictions"]
    assert got["online_equals_batch"] and got["chunks_equal"]
    if name != "reco-popularity":  # the popularity model ranks by popularity alone: no matrix product
        assert got["batch_calls_to_backend"] >= 1  # the backend really served the batch
    assert got["same_backend_object"]
    assert got["validate_equals_legacy"]
    assert got["invalid_rejected"] and got["invalid_errors_equal_legacy"]
    assert got["invalid_never_reached_backend"]  # validation is the Predictor's, before the backend
    info = got["info"]
    assert {k: info[k] for k in rec} == rec  # the loaded backend is the recorded one
    assert info["threads"] is not None and 1 <= info["threads"] <= 4


def test_s2_the_v2_predictor_really_goes_through_the_backend(
    legacy_toys: dict[str, Toy], tmp_path: Path
) -> None:
    """Mutation guard: if the v2 branch silently fell back to the legacy scorer, the backend would see
    no call. Poisoning the backend's output must change the Predictor's output."""
    toy = legacy_toys["fraud_demo-logreg"]
    man = manifest_v2(toy, backend_record("sklearn"))
    pred = load_pred(write_bundle(tmp_path, toy, man), man)
    backend = backend_of(pred)
    real = backend.predict
    backend.predict = lambda batch: np.full(len(batch), 0.123456789)
    assert {r["fraud_score"] for r in pred.predict(toy.records)} == {0.123456789}
    backend.predict = real
    assert pred.predict(toy.records) == toy.expected()


@pytest.mark.parametrize(
    ("name", "change", "message"),
    [
        ("fraud_demo-logreg", {"version": "0.0.1"}, "version"),
        ("fraud_demo-logreg", {"library": "sklearn"}, "library"),
        ("anomaly_demo-iforest", {"version": "9.9"}, "version"),
        ("reco-item-cosine", {"version": "0.0.1"}, "version"),
    ],
)
def test_s2_a_backend_record_that_differs_from_the_loaded_one_is_refused(
    name: str, change: dict[str, str], message: str, legacy_toys: dict[str, Toy], tmp_path: Path
) -> None:
    toy = legacy_toys[name]
    kind = "numpy" if name.startswith("reco") else "sklearn"
    man = manifest_v2(toy, {**backend_record(kind), **change})
    with pytest.raises(BackendMismatch, match=message):
        load_pred(write_bundle(tmp_path, toy, man), man)


def test_s2_kinds_a_case_does_not_serve_and_unavailable_kinds_are_refused(
    legacy_toys: dict[str, Toy], tmp_path: Path
) -> None:
    xgb = {"kind": "xgboost", "library": "xgboost", "version": "3.0.0", "format": "ubjson"}
    onnx = {"kind": "onnxruntime", "library": "onnxruntime", "version": "1.23.2", "format": "onnx"}
    cases = [
        ("anomaly_demo-iforest", xgb),  # the anomaly case serves no booster
        ("reco-item-cosine", backend_record("sklearn")),  # recommendation serves numpy only
        ("fraud_demo-logreg", onnx),  # onnxruntime has no implementation in V02
        ("forecast_demo-hgb-lag", onnx),
    ]
    for name, rec in cases:
        toy = legacy_toys[name]
        man = manifest_v2(toy, rec)
        with pytest.raises(PredictorLoadError):
            load_pred(write_bundle(tmp_path, toy, man), man)
    # the sklearn backend refuses a model it does not serve (the amount rule is JSON, not skops)
    toy = legacy_toys["fraud_demo-amount-rule"]
    man = manifest_v2(toy, backend_record("sklearn"))
    with pytest.raises(PredictorLoadError):
        load_pred(write_bundle(tmp_path, toy, man), man)


def test_s2_a_modified_model_file_is_refused_by_the_backend(
    legacy_toys: dict[str, Toy], tmp_path: Path
) -> None:
    toy = legacy_toys["forecast_demo-hgb-lag"]
    man = manifest_v2(toy, backend_record("sklearn"))
    bundle = write_bundle(tmp_path, toy, man)
    target = bundle / "artifacts" / "model" / "model.skops"
    data = bytearray(target.read_bytes())
    data[len(data) // 2] ^= 0x01
    target.write_bytes(bytes(data))
    with pytest.raises(PredictorLoadError):
        load_pred(bundle, man)


def _sk_model(kind: str, names: Sequence[str]) -> tuple[bytes, tuple[str, ...]]:
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    from mlops_factory.skops_io import skops_io

    rng = np.random.default_rng(4)
    frame = pd.DataFrame(rng.normal(size=(300, len(names))), columns=list(names))
    if kind == "classifier":
        model: Any = HistGradientBoostingClassifier(max_iter=10, random_state=0).fit(
            frame, (frame.iloc[:, 0] > 0).astype(int)
        )
    else:
        model = HistGradientBoostingRegressor(max_iter=10, random_state=0).fit(frame, frame.iloc[:, 0])
    sio = skops_io()
    data = sio.dumps(model)
    return data, tuple(sorted(set(sio.get_untrusted_types(data=data))))


def _swap_model(toy: Toy, data: bytes, trusted: Sequence[str]) -> Toy:
    return replace(toy, files={**toy.files, "model/model.skops": data}, trusted=tuple(trusted))


def test_a_model_of_another_output_kind_is_refused_by_every_case(
    legacy_toys: dict[str, Toy], tmp_path: Path
) -> None:
    iso = (legacy_toys["anomaly_demo-iforest"].files["model/model.skops"], iforest.TRUSTED_TYPES)
    clf = (
        legacy_toys["fraud_demo-hgb"].files["model/model.skops"],
        fraud_models.TRUSTED_TYPES[fraud_models.HGB],
    )
    reg = (legacy_toys["forecast_demo-hgb-lag"].files["model/model.skops"], forecast_hgb.TRUSTED_TYPES)
    cases = [
        ("fraud_demo-logreg", iso),  # an isolation forest would return negative "probabilities"
        ("fraud_demo-hgb", reg),  # a regressor is not a probability
        ("forecast_demo-hgb-lag", clf),  # a classifier is not a count regressor
        ("forecast_demo-hgb-lag", iso),
        ("anomaly_demo-iforest", clf),  # a classifier is not an isolation-forest score
        ("anomaly_demo-iforest", reg),
    ]
    for name, (data, trusted) in cases:
        toy = _swap_model(legacy_toys[name], data, trusted)
        man = manifest_v2(toy, backend_record("sklearn"))
        with pytest.raises(ModelShapeMismatch) as err:
            load_pred(write_bundle(tmp_path, toy, man), man)
        assert err.value.reason == "output_kind_mismatch", name
    # controls: each case's own model kind loads
    for name in ("fraud_demo-logreg", "forecast_demo-hgb-lag", "anomaly_demo-iforest"):
        toy = legacy_toys[name]
        man = manifest_v2(toy, backend_record("sklearn"))
        load_pred(write_bundle(tmp_path, toy, man), man)


def test_a_model_fitted_on_other_columns_is_refused_by_every_case(
    legacy_toys: dict[str, Toy], tmp_path: Path
) -> None:
    cases = [
        ("fraud_demo-hgb", "classifier", list(fft.FEATURE_NAMES)),
        ("forecast_demo-hgb-lag", "regressor", list(cft.FEATURE_NAMES)),
    ]
    for name, kind, names in cases:
        # same kind, one column too few: the width is wrong
        data, trusted = _sk_model(kind, names[:-1])
        toy = _swap_model(legacy_toys[name], data, trusted)
        man = manifest_v2(toy, backend_record("sklearn"))
        with pytest.raises(ModelShapeMismatch) as err:
            load_pred(write_bundle(tmp_path, toy, man), man)
        assert err.value.reason == "feature_count_mismatch", name
        # same kind and width, columns in another order: scored wrongly if it loaded
        data, trusted = _sk_model(kind, list(reversed(names)))
        toy = _swap_model(legacy_toys[name], data, trusted)
        man = manifest_v2(toy, backend_record("sklearn"))
        with pytest.raises(ModelShapeMismatch) as err:
            load_pred(write_bundle(tmp_path, toy, man), man)
        assert err.value.reason == "feature_names_mismatch", name


def test_the_recommendation_v2_path_reads_the_model_once_and_never_by_the_legacy_loader(
    legacy_toys: dict[str, Toy], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlops_factory.backends import matrix_backend as mb

    toy = legacy_toys["reco-item-cosine"]
    other = legacy_toys["reco-svd-32"].files["model/model.npz"]
    man = manifest_v2(toy, backend_record("numpy"))
    bundle = write_bundle(tmp_path, toy, man)
    target = bundle / "artifacts" / "model" / "model.npz"
    reads: list[str] = []
    real = mb._read_regular

    def read_then_swap(path: Path, max_bytes: int) -> bytes:
        data = real(path, max_bytes)
        reads.append(path.name)
        target.write_bytes(other)  # a same-UID swap between the verified read and any second read
        return data

    def legacy_read(*a: Any, **k: Any) -> Any:
        raise AssertionError("the v2 path read the model through the legacy loader")

    monkeypatch.setattr(mb, "_read_regular", read_then_swap)
    monkeypatch.setattr(reco_p, "load_ranker", legacy_read)
    pred = load_pred(bundle, man)
    assert reads == ["model.npz"]  # one read of the model file for catalog, popularity, fallbacks and scores
    assert pred.predict(toy.records) == toy.expected()  # still the original model, not the swapped one


RECO_PIN_REASONS = {
    "mlops_factory.backends.numpy_backend": "computes the model scores of a candidate.v2 (matrix product)",
    "mlops_factory.canonical": "digests and canonical JSON: what the frozen documents mean",
    "mlops_factory.cases.recommendation_demo": "case constants (catalog rules, k limits)",
    "mlops_factory.cases.recommendation_demo.artifacts": "reads the npz arrays the scores come from",
    "mlops_factory.cases.recommendation_demo.cleaning": "which history lines count",
    "mlops_factory.cases.recommendation_demo.data": "history weights (log1p) and the catalog",
    "mlops_factory.cases.recommendation_demo.models": "the Ranker: scores, fallbacks, the total tie-break",
    "mlops_factory.cases.recommendation_demo.predictor": "validation and the request-to-ranking flow",
    "mlops_factory.interfaces.cases": "the declared input/output schemas and time parsing",
}


def test_the_recommendation_digest_pins_only_code_that_changes_a_prediction() -> None:
    """Each pinned module has a reason; the plumbing around the backends (registry, bundle reader and
    thread limit in matrix_backend, profiles, the sklearn/booster backends) is not pinned, so editing it
    (V03 edits registry.py) cannot invalidate a frozen recommendation candidate."""
    files = reco_p.predictor_code_files()
    assert set(reco_p.PREDICTOR_MODULES) == set(RECO_PIN_REASONS) == set(files)
    plumbing = {
        "mlops_factory.backends.registry",
        "mlops_factory.backends.matrix_backend",
        "mlops_factory.backends.sklearn_backend",
        "mlops_factory.backends.xgboost_backend",
        "mlops_factory.backends.lightgbm_backend",
        "mlops_factory.profiles",
    }
    assert not plumbing & set(files)
    assert plumbing >= {m for m in reco_p.TYPE_ONLY_MODULES if m.startswith("mlops_factory.backends")}
    # the digest is a function of the pinned files only
    assert reco_p.predictor_code_digest() == reco_p.code_digest_of({m: files[m] for m in RECO_PIN_REASONS})
    scoring = files["mlops_factory.backends.numpy_backend"]
    assert scoring.name == "numpy_backend.py" and scoring.read_text().count("personal_scores") >= 1


def test_editing_the_scoring_module_changes_the_digest_but_plumbing_does_not(tmp_path: Path) -> None:
    files = reco_p.predictor_code_files()
    base = reco_p.code_digest_of(files)
    pinned = tmp_path / "numpy_backend.py"
    pinned.write_text(files["mlops_factory.backends.numpy_backend"].read_text() + "\n# edit\n")
    assert reco_p.code_digest_of({**files, "mlops_factory.backends.numpy_backend": pinned}) != base
    # a plumbing file is not an input of the digest at all: extra files given to it change nothing
    registry = Path(sys.modules["mlops_factory.backends.registry"].__file__ or "")
    assert reco_p.code_digest_of({m: p for m, p in files.items() if p != registry}) == base


EVIDENCE = THIS.parents[2] / "docs" / "dev" / "report" / "m7-v02"
LEGACY_REFUSAL = "recommendation predictor code changed since this candidate was frozen"


def test_the_real_candidate_evidence_is_in_the_repo_and_consistent() -> None:
    """The before/after digests of the 8 real M5 candidates (read-only script `baseline.py`) and the
    README agree: 8 of 8 match, and the 2 recommendation candidates are refused before and after."""
    before = json.loads((EVIDENCE / "before.json").read_text())
    after = json.loads((EVIDENCE / "after.json").read_text())
    readme = (EVIDENCE / "README.md").read_text()
    assert (EVIDENCE / "baseline.py").is_file()
    expected = {
        "anomaly/iforest",
        "anomaly/robust-distance",
        "fraud/hgb-weighted",
        "fraud/amount-rule",
        "forecast/hgb-lag",
        "forecast/seasonal-naive",
        "recommendation/popularity",
        "recommendation/item-cosine",
    }
    assert set(before) == set(after) == expected
    matched = [k for k in expected if before[k] == after[k]]
    assert len(matched) == len(expected) == 8  # the README states exactly this
    assert "8/8" in readme and "不一致 0" in readme and "2026-11-20" in readme and "2026-11-21" in readme
    for name, doc in after.items():
        assert doc["online_equals_batch"] is True and doc["n"] > 0
        assert doc["batch_digest"].startswith("sha256:") and doc["batch_digest"] == doc["single_digest"]
        assert doc["candidate"] == before[name]["candidate"]
        assert set(doc) == {
            "candidate",
            "load_status",
            "n",
            "batch_digest",
            "single_digest",
            "online_equals_batch",
        }
    refused = sorted(k for k, d in after.items() if d["load_status"].startswith("refused"))
    assert refused == ["recommendation/item-cosine", "recommendation/popularity"]
    assert [k for k, d in before.items() if d["load_status"].startswith("refused")] == refused
    assert all(after[k]["load_status"] == before[k]["load_status"] for k in expected)
    assert all(after[k]["load_status"] == "loaded" for k in expected if k not in refused)
    assert LEGACY_REFUSAL in readme and "| direct" in after["recommendation/popularity"]["load_status"]
    # digests only: the evidence carries no input records and no predictions
    text = (EVIDENCE / "after.json").read_text()
    assert "anomaly_score" not in text and "fraud_score" not in text and "stock_code" not in text


@pytest.fixture(scope="module")
def booster_results(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    work = tmp_path_factory.mktemp("v02-boosters")
    env = {**os.environ, "OMP_NUM_THREADS": "2", "FACTORY_PROFILE": "lite", "FACTORY_NO_NETWORK": "1"}
    proc = subprocess.run(
        [sys.executable, "-I", str(THIS), "boosters", str(work)],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"rc={proc.returncode}\n{proc.stderr[-3000:]}"
    result: dict[str, Any] = json.loads(proc.stdout.strip().splitlines()[-1])
    return result


BOOSTER_IDS = ["fraud_demo-xgboost", "fraud_demo-lightgbm", "forecast_demo-xgboost", "forecast_demo-lightgbm"]


def test_s2_booster_child_never_imported_torch(booster_results: dict[str, Any]) -> None:
    assert booster_results["torch_imported"] is False
    assert all(booster_results[n]["torch_imported_after"] is False for n in BOOSTER_IDS)


def test_booster_of_another_output_kind_or_width_is_refused_by_the_case(
    booster_results: dict[str, Any],
) -> None:
    got = booster_results["shape"]
    for lib in ("xgboost", "lightgbm"):
        assert got[f"fraud_demo-{lib}-control"] == "loaded"
        assert got[f"fraud_demo-{lib}-regression-objective"] == "output_kind_mismatch"
        assert got[f"fraud_demo-{lib}-5-features"] == "feature_count_mismatch"
        assert got[f"forecast_demo-{lib}-binary-objective"] == "output_kind_mismatch"
        assert got[f"forecast_demo-{lib}-5-features"] == "feature_count_mismatch"


@pytest.mark.parametrize("name", BOOSTER_IDS)
def test_s2_booster_backends_online_equals_batch_and_validation_is_shared(
    name: str, booster_results: dict[str, Any]
) -> None:
    got = booster_results[name]
    assert got["matches_reference"]  # equals tabular.predict on the same features (bit for bit)
    assert got["online_equals_batch"] and got["chunks_equal"]
    assert got["batch_calls_to_backend"] >= 1 and got["same_backend_object"]
    assert got["invalid_rejected"] and got["invalid_never_reached_backend"]
    info, rec = got["info"], got["recorded"]
    assert {k: info[k] for k in rec} == rec
    assert info["kind"] in ("xgboost", "lightgbm") and info["threads"] == 2  # OMP_NUM_THREADS=2 (lite)
    assert got["wrong_version_refused"] is True


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "boosters":
        boosters_main(sys.argv[2])
    else:  # pragma: no cover
        raise SystemExit("usage: test_v02_tabular_backends.py boosters <workdir>")
