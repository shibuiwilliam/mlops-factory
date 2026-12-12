"""The recommendation `train` and `predict_dev` DVC stages (U04), called from `pipelines/stage.py`.

train (reads `.factory/work/recommendation_demo/features/{train,dev}.parquet`, params `train`):
1. checks the configured features against the data contract and refuses free-text columns;
2. checks that no invoice is in both train and dev (a basket is never split);
3. applies the cleaning policy to the train lines (counts and ratios per reason, and the D02
   split's own exclusions from its manifest, after checking the copied split files against it),
   builds the full train catalog and its basket popularity, and the lite customer subset (hash
   of seed and CustomerID, train only);
4. fits `popularity` (baseline), `item-cosine` and `svd-32`, writes each to
   `.factory/work/recommendation_demo/model/<dir>/` as byte-deterministic files (`model.npz`,
   `preprocess.json`, `ranking.json`) plus `train.json` (what was fitted, cleaning report, dev
   metrics with customer-block CIs and slices, artifact digests, timing);
5. ranks each dev subject (each customer's first dev basket) from the *saved* model file and its
   history before the basket, computes Recall@10 / NDCG@10 / catalog coverage, and records one
   MLflow run per model. The trial key derives from everything the stage reads or logs: the
   features files, the split manifest, the code (this adapter, the G01 metric and bootstrap
   modules, the case interface, canonical digests, the contracts), the validated params and the
   effective evaluation settings. Each of these files is also a DVC dependency of the stage. A
   re-run of identical inputs reuses the run; a DVC cache hit runs nothing; a changed input is a
   new trial, never a re-send of an old key with other values.

predict_dev writes `.factory/work/recommendation_demo/predictions/<dir>/dev.parquet` (`row_id` = subject
id `<CustomerID>:<InvoiceNo>`, `items` list<string> best first, `scores` list<double>, `fallback`;
no truth column) from the saved model files and checks it against the rankings `train` evaluated.

Nothing row-level is printed or logged: no stock codes of a customer, no Description text.
"""

from __future__ import annotations

import json
import resource
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from mlops_factory.canonical import digest_file, digest_json
from mlops_factory.cases.recommendation_demo import CASE, CODE_DEPS, EXPERIMENT, MODELS, cleaning, devmetrics
from mlops_factory.cases.recommendation_demo import data as dt
from mlops_factory.cases.recommendation_demo.artifacts import json_bytes, write_atomic
from mlops_factory.cases.recommendation_demo.models import (
    FAMILIES,
    LOADER,
    MODEL_FILE,
    NO_USABLE_HISTORY,
    NONE,
    PREPROCESS_VERSION,
    REPEAT_WEIGHT,
    TIE_BREAK,
    Ranker,
    fit_item_cosine,
    fit_svd,
    load_ranker,
    preprocess_digest,
    preprocess_spec,
    ranking_doc,
)
from mlops_factory.contracts.contracts import DataContract, EvaluationContract
from mlops_factory.contracts.registry import load_document
from mlops_factory.data import validate as va
from mlops_factory.interfaces.cases import RECO_MAX_K
from mlops_factory.paths import FactoryPaths

TRAIN_SCHEMA = "factory.recommendation.train/v1"
SUBSET_METHOD = "sha256_seed_customer"
GENERIC_CODE = ("src/mlops_factory/pipelines/stage.py", "src/mlops_factory/data/validate.py", "uv.lock")
ARTIFACTS = ("preprocess.json", "ranking.json")
TARGET = "StockCode"
FEATURES: tuple[str, ...] = ("CustomerID", "InvoiceNo", "Quantity", "InvoiceDate", "UnitPrice", "Country")
PREDICTION_SCHEMA = pa.schema(
    [
        pa.field("row_id", pa.string(), nullable=False),
        pa.field("items", pa.list_(pa.string())),
        pa.field("scores", pa.list_(pa.float64())),
        pa.field("fallback", pa.string()),
    ]
)


class TrainError(RuntimeError):
    pass


def code_digest(root: Path) -> str:
    """Digest of the code (and contracts) the train stage runs: the generic stage code, this
    adapter's modules and the shared modules whose code changes logged values (absent files are
    recorded as absent). Data inputs are identified separately in the trial key."""
    rels = sorted({*GENERIC_CODE, *CODE_DEPS["train"]})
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


def load_contract(root: Path) -> DataContract:
    doc = load_document(root / "contracts" / "cases" / CASE / "data.yaml", expect=DataContract)
    assert isinstance(doc, DataContract)
    return doc


def load_evaluation_contract(root: Path) -> EvaluationContract:
    doc = load_document(root / "contracts" / "cases" / CASE / "evaluation.yaml", expect=EvaluationContract)
    assert isinstance(doc, EvaluationContract)
    return doc


def check_features(contract: DataContract, features: list[str]) -> None:
    """The configured features must be exactly the line inputs this adapter reads, none of them
    forbidden, and never the free-text Description."""
    va.check_feature_columns(features, contract)
    if contract.label.column != TARGET:
        raise va.LeakageError(f"the data contract's label is {contract.label.column!r}, not {TARGET!r}")
    text = [c.name for c in contract.columns if c.dtype == "text"]
    if set(features) & set(text) or set(features) & set(dt.TEXT_COLUMNS):
        raise va.LeakageError("free-text columns are never recommendation inputs")
    if sorted(features) != sorted(FEATURES):
        raise TrainError(f"features {features} differ from the recommendation inputs {list(FEATURES)}")


# ----------------------------------------------------------------------------- shared preparation


@dataclass(frozen=True)
class Prepared:
    meta: dict[str, Any]
    train: pd.DataFrame
    dev: pd.DataFrame
    kept: pd.DataFrame
    report: cleaning.CleaningReport
    catalog: dt.Catalog
    subjects: dt.Subjects
    histories: dt.Histories


def prepare(work: Path) -> Prepared:
    meta: dict[str, Any] = json.loads((work / "features.json").read_text())
    if meta.get("target") != TARGET:
        raise TrainError(f"features.json target {meta.get('target')!r} is not {TARGET!r}")
    train = dt.load_lines(work, "train")
    dev = dt.load_lines(work, "dev")
    overlap = dt.basket_overlap(train, dev)
    if overlap:
        raise TrainError(f"{overlap} invoices are in both train and dev: a basket must not be split")
    kept, report = dt.clean(train)
    catalog = dt.build_catalog(kept)
    subjects = dt.dev_subjects(dev, set(kept["CustomerID"].astype(str)))
    histories = dt.subject_histories(train, dev, subjects, catalog)
    if histories.subject_basket_in_history:
        raise TrainError("a dev subject's own basket appeared in its history")
    return Prepared(meta, train, dev, kept, report, catalog, subjects, histories)


def rank_subjects(ranker: Ranker, prep: Prepared, k: int) -> list[dict[str, Any]]:
    """Each dev subject ranked like a request: a dev customer always has an id, so the fallback is
    `no_usable_history` exactly when no history line is usable."""
    out = []
    empty = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64))
    for sid in prep.subjects.ids:
        hist = prep.histories.usable.get(sid)
        if hist is None:
            out.append(ranker.recommend(empty[0], empty[1], k, NO_USABLE_HISTORY))
        else:
            out.append(ranker.recommend(hist[0], hist[1], k, NONE))
    return out


def predictions_digest(ids: list[str], ranked: list[dict[str, Any]]) -> str:
    return digest_json(
        [[s, r["items"], r["scores"], r["fallback"]] for s, r in zip(ids, ranked, strict=True)]
    )


# ----------------------------------------------------------------------------- train


def _int(name: str, value: Any, lo: int, hi: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TrainError(f"params train.{name} must be an integer")
    if value < lo or (hi is not None and value > hi):
        raise TrainError(f"params train.{name} must be in {lo}..{hi if hi is not None else 'inf'}")
    return int(value)


def check_params(tp: Mapping[str, Any]) -> dict[str, Any]:
    """The validated, complete `train` params (defaults filled in). Raises TrainError."""
    sub = dict(tp.get("customer_subset") or {})
    cos = dict(tp.get("item_cosine") or {})
    svd = dict(tp.get("svd") or {})
    out: dict[str, Any] = {
        "seed": _int("seed", tp.get("seed"), 0),
        "k": _int("k", tp.get("k", 10), 1, RECO_MAX_K),
        "repeat_weight": tp.get("repeat_weight", REPEAT_WEIGHT),
        "dev_ci_seed": _int("dev_ci_seed", tp.get("dev_ci_seed", 0), 0),
        "customer_subset": {
            "profile": sub.get("profile", "lite"),
            "max_customers": _int("customer_subset.max_customers", sub.get("max_customers", 500), 1),
            "method": sub.get("method", SUBSET_METHOD),
        },
        "item_cosine": {"neighbors": _int("item_cosine.neighbors", cos.get("neighbors", 50), 1)},
        "svd": {
            "n_components": _int("svd.n_components", svd.get("n_components", 32), 1),
            "n_iter": _int("svd.n_iter", svd.get("n_iter", 7), 1),
        },
    }
    if out["repeat_weight"] != REPEAT_WEIGHT:
        raise TrainError(f"params train.repeat_weight: only {REPEAT_WEIGHT!r} is implemented")
    if out["customer_subset"]["method"] != SUBSET_METHOD:
        raise TrainError(f"params train.customer_subset.method: only {SUBSET_METHOD!r} is implemented")
    if not isinstance(out["customer_subset"]["profile"], str):
        raise TrainError("params train.customer_subset.profile must be a string")
    return out


def _model_params(model_id: str, tp: Mapping[str, Any]) -> dict[str, Any]:
    if model_id == "item-cosine":
        return dict(tp["item_cosine"])
    if model_id == "svd-32":
        return dict(tp["svd"])
    return {}


def evaluation_settings(ev: EvaluationContract) -> dict[str, Any]:
    """The effective dev-evaluation settings (contract values and code defaults alike)."""
    return {
        "ci_method": ev.ci.method,
        "cluster_key": ev.ci.cluster_key,
        "level": ev.ci.level,
        "resamples": ev.ci.resamples,
        "min_subjects": ev.min_samples.subjects,
        "slices": sorted(s.name for s in ev.slices),
    }


def trial_key(
    model_dir: str,
    meta: Mapping[str, Any],
    tp: Mapping[str, Any],
    code: str,
    *,
    split_manifest: str | None,
    evaluation: Mapping[str, Any],
) -> str:
    """Deterministic identity of one logical trial: everything the train stage reads or logs
    (inputs, split manifest, code, validated params, evaluation settings) -> the same key."""
    model_id = MODELS[model_dir]
    ident = {
        "case": CASE,
        "model": model_id,
        "inputs": dict(meta.get("files", {})),
        "features": list(meta.get("features", [])),
        "split_manifest": split_manifest,
        "params": {
            "seed": tp["seed"],
            "k": tp["k"],
            "repeat_weight": tp["repeat_weight"],
            "dev_ci_seed": tp["dev_ci_seed"],
            "customer_subset": dict(tp["customer_subset"]),
            **_model_params(model_id, tp),
        },
        "evaluation": dict(evaluation),
        "preprocess": preprocess_digest(),
        "code": code,
    }
    return f"{CASE}-{model_dir}-{digest_json(ident).removeprefix('sha256:')[:20]}"


def _split_upstream(paths: FactoryPaths, work: Path) -> tuple[str | None, dict[str, Any] | None]:
    """(digest, D02 exclusion report) of the split manifest, after checking that every split file
    the pipeline copied (`split.json`) has the digest the manifest records for it. The manifest
    and `split.json` are train dependencies and the digest is part of the trial key, so a new
    manifest (e.g. other exclusion counts over the same files) is a new trial."""
    p = paths.data / "manifests" / f"{CASE}-split.manifest.json"
    if not p.is_file():
        return None, None
    raw = json.loads(p.read_text())
    split_meta = json.loads((work / "split.json").read_text()) if (work / "split.json").exists() else {}
    listed = {Path(str(f.get("path", ""))).name: f.get("digest") for f in raw.get("files", [])}
    bad = sorted(n for n, d in dict(split_meta.get("files", {})).items() if listed.get(n) != d)
    if bad:
        raise TrainError(f"the copied split files {bad} do not match the split manifest")
    return digest_json(raw), cleaning.upstream_report(raw)


def train(
    root: Path, work: Path, params: Mapping[str, Any], *, tracking: Any | None = None
) -> dict[str, dict[str, Any]]:
    paths = FactoryPaths(root)
    check_features(load_contract(root), list(params["features"]))
    ev = load_evaluation_contract(root)
    tp = check_params(dict(params["train"]))
    seed = tp["seed"]
    k = tp["k"]
    split_manifest, upstream = _split_upstream(paths, work)
    t_prep = time.monotonic()
    prep = prepare(work)
    sub = tp["customer_subset"]
    subset = dt.customer_subset(
        prep.kept["CustomerID"].astype(str), seed=seed, max_customers=sub["max_customers"]
    )
    matrix = dt.interaction_matrix(prep.kept, prep.catalog, subset)
    fit = {
        "train_lines": len(prep.train),
        "catalog_size": prep.catalog.size,
        "catalog_digest": prep.catalog.digest(),
        "train_baskets": prep.catalog.n_baskets,
        "train_customers": int(prep.kept["CustomerID"].nunique()),
        "subset": {
            **sub,
            "customers": len(subset),
            "customers_digest": digest_json(subset),
            "interactions": int(matrix.nnz),
            "items_with_interactions": int((matrix.getnnz(axis=0) > 0).sum()),
        },
        "observed_purchases_only": True,
    }
    dev_info = {
        "subjects": len(prep.subjects.ids),
        "known_customers": int(prep.subjects.frame["known"].sum()),
        "cold_start": int((~prep.subjects.frame["known"]).sum()),
        "history_lines": prep.histories.lines,
        "history_excluded": dict(prep.histories.excluded),
        "truncated_histories": prep.histories.truncated_subjects,
        "no_usable_history": len(prep.subjects.ids) - len(prep.histories.usable),
        "basket_overlap_train_dev": 0,
        "subject_basket_in_history": prep.histories.subject_basket_in_history,
        **dt.out_of_catalog(prep.subjects.relevant, prep.catalog),
    }
    cleaning_doc = {
        "policy": cleaning.spec(),
        "train": prep.report.as_dict(),
        "upstream_d02": upstream,
        "dev_truth": "not cleaned by the model: the D02 dev lines of the subject basket, as they are",
    }
    prep_seconds = time.monotonic() - t_prep
    code = code_digest(root)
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
            k=k,
            prep=prep,
            matrix=matrix,
            fit=fit,
            dev_info=dev_info,
            cleaning_doc=cleaning_doc,
            ev=ev,
            split_manifest=split_manifest,
            code=code,
            store=store,
            prep_seconds=prep_seconds,
        )
        m = out[model_dir]["dev_metrics"]
        print(
            f"train: {model_dir} on {fit['catalog_size']} catalog items; dev {m['subjects']} subjects "
            + ", ".join(f"{n}={_fmt(m[n])}" for n in devmetrics.METRICS),
            file=sys.stderr,
        )
    return out


def _fmt(entry: Any) -> str:
    return "n/a" if not isinstance(entry, dict) or entry.get("value") is None else f"{entry['value']:.4f}"


def _train_one(
    paths: FactoryPaths,
    work: Path,
    model_dir: str,
    model_id: str,
    tp: Mapping[str, Any],
    *,
    seed: int,
    k: int,
    prep: Prepared,
    matrix: Any,
    fit: Mapping[str, Any],
    dev_info: Mapping[str, Any],
    cleaning_doc: Mapping[str, Any],
    ev: EvaluationContract,
    split_manifest: str | None,
    code: str,
    store: Any,
    prep_seconds: float,
) -> dict[str, Any]:
    started_at = datetime.now(UTC)
    t0, c0 = time.monotonic(), time.process_time()
    hyper = _model_params(model_id, tp)
    model_info: dict[str, Any] = {}
    if model_id == "item-cosine":
        sim, model_info = fit_item_cosine(matrix, neighbors=hyper["neighbors"])
        ranker = Ranker(model_id, prep.catalog, sim=sim)
    elif model_id == "svd-32":
        comps, model_info = fit_svd(
            matrix, n_components=hyper["n_components"], n_iter=hyper["n_iter"], seed=seed
        )
        ranker = Ranker(model_id, prep.catalog, components=comps)
    else:
        ranker = Ranker(model_id, prep.catalog)
    out = work / "model" / model_dir
    write_atomic(out / MODEL_FILE, ranker.to_bytes())
    write_atomic(out / "preprocess.json", json_bytes(preprocess_spec()))
    write_atomic(out / "ranking.json", json_bytes(ranking_doc(ranker)))
    saved = load_ranker(model_id, out / MODEL_FILE)  # dev rankings come from the saved file
    ranked = rank_subjects(saved, prep, k)
    ids = prep.subjects.ids
    metrics = devmetrics.evaluate(
        prep.subjects.relevant,
        [r["items"] for r in ranked],
        prep.subjects.frame["customer"].tolist(),
        prep.subjects.frame["known"].tolist(),
        catalog_size=prep.catalog.size,
        resamples=ev.ci.resamples,
        level=ev.ci.level,
        seed=int(tp["dev_ci_seed"]),
        min_subjects=ev.min_samples.subjects,
    )
    metrics["ci_contract"] = {"method": ev.ci.method, "cluster_key": ev.ci.cluster_key}
    metrics["fallbacks"] = {
        f: sum(1 for r in ranked if r["fallback"] == f) for f in (NONE, NO_USABLE_HISTORY, "unknown_customer")
    }
    metrics["zero_signal_rankings"] = sum(
        1 for r in ranked if r["fallback"] == NONE and model_id != "popularity" and not any(r["scores"])
    )
    artifacts = {name: digest_file(out / name) for name in (MODEL_FILE, *ARTIFACTS)}
    key = trial_key(
        model_dir, prep.meta, tp, code, split_manifest=split_manifest, evaluation=evaluation_settings(ev)
    )
    resources = {
        "wall_seconds": round(time.monotonic() - t0 + prep_seconds, 3),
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
        k=k,
        tp=tp,
        hyper=hyper,
        fit=fit,
        dev_info=dev_info,
        cleaning_doc=cleaning_doc,
        metrics=metrics,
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
        "loader": LOADER,
        "trial_key": key,
        "experiment": EXPERIMENT,
        "mlflow_run_id": run_id,
        "mlflow_run_reused": reused,
        "seed": seed,
        "k": k,
        "params": {**hyper, "repeat_weight": REPEAT_WEIGHT},
        "fit": {**fit, **model_info},
        "cleaning": dict(cleaning_doc),
        "dev": dict(dev_info),
        "dev_metrics": metrics,
        "dev_predictions_digest": predictions_digest(ids, ranked),
        "artifacts": artifacts,
        "inputs": {**dict(prep.meta.get("files", {})), "split_manifest": split_manifest},
        "code_digest": code,
        "preprocess_version": PREPROCESS_VERSION,
        "preprocess_digest": preprocess_digest(),
        "tie_break": TIE_BREAK,
        "started_at": started_at.isoformat(),
        "ended_at": datetime.now(UTC).isoformat(),
        "resources": resources,
    }
    write_atomic(out / "train.json", json.dumps(doc, indent=1, sort_keys=True).encode())
    return doc


def _record(
    store: Any,
    out: Path,
    key: str,
    model_dir: str,
    model_id: str,
    *,
    seed: int,
    k: int,
    tp: Mapping[str, Any],
    hyper: Mapping[str, Any],
    fit: Mapping[str, Any],
    dev_info: Mapping[str, Any],
    cleaning_doc: Mapping[str, Any],
    metrics: Mapping[str, Any],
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

    sub = fit["subset"]
    params: dict[str, str | int | float | bool] = {
        "model_id": model_id,
        "model_dir": model_dir,
        "family": FAMILIES[model_id],
        "seed": seed,
        "k": k,
        "repeat_weight": REPEAT_WEIGHT,
        "tie_break": TIE_BREAK,
        "preprocess_version": PREPROCESS_VERSION,
        "catalog_size": int(fit["catalog_size"]),
        "catalog_digest": str(fit["catalog_digest"]),
        "train_lines": int(fit["train_lines"]),
        "train_baskets": int(fit["train_baskets"]),
        "subset_profile": str(sub["profile"]),
        "subset_max_customers": int(sub["max_customers"]),
        "subset_customers": int(sub["customers"]),
        "subset_customers_digest": str(sub["customers_digest"]),
        "code_digest": code,
        **{f"hp.{n}": v for n, v in sorted(hyper.items())},
        **{f"artifact.{n}": d for n, d in sorted(artifacts.items())},
    }
    train_clean = cleaning_doc["train"]
    for reason, entry in train_clean["excluded"].items():
        params[f"cleaning.train.{reason}"] = int(entry["count"])
    upstream = cleaning_doc.get("upstream_d02") or {}
    for reason, entry in (upstream.get("exclusions") or {}).items():
        params[f"cleaning.d02.{reason}"] = int(entry["count"])
    values: dict[str, float] = {
        "dev.subjects": float(metrics["subjects"]),
        "dev.known_customers": float(dev_info["known_customers"]),
        "dev.cold_start": float(dev_info["cold_start"]),
        "dev.outside_catalog_items": float(dev_info["outside_catalog_items"]),
    }
    if dev_info.get("outside_catalog_rate") is not None:
        values["dev.outside_catalog_rate"] = float(dev_info["outside_catalog_rate"])
    tags: dict[str, str] = {}
    for name in devmetrics.METRICS:
        entry = metrics.get(name)
        if isinstance(entry, dict) and entry.get("value") is not None:
            values[f"dev.{name}"] = float(entry["value"])
            for bound in ("ci_low", "ci_high"):
                if entry.get(bound) is not None:
                    values[f"dev.{name}.{bound}"] = float(entry[bound])
            tags[f"dev.{name}.status"] = "ok"
            has_ci = entry.get("ci_low") is not None and entry.get("ci_high") is not None
            tags[f"dev.{name}.ci"] = str(entry.get("method")) if has_ci else "none"
        else:
            tags[f"dev.{name}.status"] = "inconclusive"
    for sname, entry in metrics.get("slices", {}).items():
        values[f"dev.slice.{sname}.subjects"] = float(entry["subjects"])
        for name in ("recall_at_10", "ndcg_at_10"):
            m = entry.get(name)
            if isinstance(m, dict) and m.get("value") is not None:
                values[f"dev.slice.{sname}.{name}"] = float(m["value"])
    datasets = [
        DatasetRef(
            name=f"recommendation-features.{split}",
            digest=str(meta["files"][split]),
            context=split,
            source=f"work/{CASE}/features/{split}.parquet",
        )
        for split in ("train", "dev")
        if split in meta.get("files", {})
    ]
    example_in = pd.DataFrame(
        [
            {
                "customer_id": "c-example",
                "country": "Example",
                "as_of": "2011-01-01T00:00:00.000000Z",
                "k": 10,
                "history": [
                    {
                        "invoice_no": "i-example",
                        "invoice_date": "2010-12-31T00:00:00.000000Z",
                        "stock_code": "s-example",
                        "quantity": 1,
                        "unit_price": 1.0,
                    }
                ],
            }
        ]
    )
    example_out = pd.DataFrame([{"items": ["a", "b"], "scores": [1.0, 0.5], "fallback": "none"}])
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        signature = signature_from_examples(example_in, example_out)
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


# ----------------------------------------------------------------------------- predict_dev


def write_predictions(dst: Path, ids: list[str], ranked: list[dict[str, Any]]) -> None:
    table = pa.Table.from_pylist(
        [{"row_id": s, **r} for s, r in zip(ids, ranked, strict=True)], schema=PREDICTION_SCHEMA
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".partial")
    pq.write_table(table, tmp)
    tmp.replace(dst)


def predict_dev(root: Path, work: Path, params: Mapping[str, Any]) -> dict[str, str]:
    paths = FactoryPaths(root)
    prep = prepare(work)
    written: dict[str, str] = {}
    for model_dir, model_id in MODELS.items():
        mdir = work / "model" / model_dir
        doc = json.loads((mdir / "train.json").read_text())
        for name, d in doc["artifacts"].items():
            if digest_file(mdir / name) != d:
                raise TrainError(f"{model_dir}/{name} changed after training")
        ranker = load_ranker(model_id, mdir / MODEL_FILE)
        if ranker.catalog.digest() != prep.catalog.digest():
            raise TrainError(f"{model_dir}: the saved catalog is not the catalog of the train lines")
        ranked = rank_subjects(ranker, prep, int(doc["k"]))
        ids = prep.subjects.ids
        if predictions_digest(ids, ranked) != doc["dev_predictions_digest"]:
            raise TrainError(f"{model_dir}: dev rankings differ from the ones train evaluated")
        dst = work / "predictions" / model_dir / "dev.parquet"
        write_predictions(dst, ids, ranked)
        written[model_dir] = _rel(paths, dst)
        print(f"predict_dev: {model_dir} ranked {len(ids)} dev subjects", file=sys.stderr)
    return written
