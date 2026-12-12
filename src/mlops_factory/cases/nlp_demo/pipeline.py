"""The NLP `train` and `predict_dev` DVC stages (U06), called from `pipelines/stage.py`.

train (reads `.factory/work/nlp_demo/features/{train,dev}.parquet`, params `train`):
1. checks the configured features against the data contract, the texts against N1 and the labels;
2. recomputes the near-duplicate groups and stops if a group crosses train/dev (before any fit);
3. takes the lite group-preserving subset of train (`max_train_rows`, whole groups only);
4. fits the hashed TF-IDF + LogisticRegression baseline (buckets from the train subset only) and the
   LogisticRegression head on frozen MiniLM embeddings (encoder verified against its manifest and
   copied into the model directory), on the same subset;
5. scores dev from the saved files, picks the threshold under the ham false-positive cap and computes
   dev AP / ham FPR / F1 overall and per length slice;
6. writes `.factory/work/nlp_demo/model/<tfidf|minilm>/` (byte-deterministic `model.skops`,
   `preprocess.json`, `threshold.json`, and for MiniLM `encoder.json` + `encoder/`) and `train.json`;
7. records one MLflow run per model (params, dev metrics, dataset digests, signature, artifacts). The
   trial key is derived from inputs, code, params and the encoder identity, so re-running identical
   inputs finds the existing run; a DVC cache hit runs nothing at all.

predict_dev writes `.factory/work/nlp_demo/predictions/<model>/dev.parquet` (`row_id`, `score`; no label,
no text) from the saved model files.

Texts and labels never leave as rows: stderr gets counts and statuses, MLflow gets aggregates,
digests and the model files, which hold no string derived from the texts (the TF-IDF model is hashed
and every skops schema is checked against a reference model). The encoder weights are not logged to
MLflow (a pinned public asset, recorded by revision and digest); the candidate bundle carries them.
"""

from __future__ import annotations

import json
import resource
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.canonical import digest_file, digest_json
from mlops_factory.cases.nlp_demo import (
    BASELINE_DIR,
    CASE,
    ENCODER_ASSET,
    EXPERIMENT,
    LABEL_RULE,
    MODELS,
    SCORE_DIRECTION,
    STAGE_DEPS,
    devmetrics,
    minilm,
    tfidf,
)
from mlops_factory.cases.nlp_demo import text as tx
from mlops_factory.cases.nlp_demo.artifacts import json_bytes, read_json, write_atomic
from mlops_factory.cases.nlp_demo.encoder import Encoder, identity_digest, locate, truncation_facts
from mlops_factory.cases.nlp_demo.models import (
    FAMILIES,
    MODEL_FILE,
    MinilmScorer,
    Scorer,
    TfidfScorer,
    load_scorer,
)
from mlops_factory.cases.nlp_demo.threshold import (
    ThresholdChoice,
    cap_status,
    check_claimed_status,
    select_threshold,
)
from mlops_factory.paths import FactoryPaths

TRAIN_SCHEMA = "factory.nlp.train/v1"
GENERIC_CODE = ("src/mlops_factory/pipelines/stage.py", "src/mlops_factory/data/validate.py", "uv.lock")
COMMON_ARTIFACTS = (MODEL_FILE, "preprocess.json", "threshold.json")
ENCODER_DOC = "encoder.json"
ENCODER_DIR = "encoder"
SUBSET_RULE = "whole dup_group groups in seeded-hash order up to max_train_rows (no labels used)"


class TrainError(RuntimeError):
    pass


def code_digest(root: Path) -> str:
    """Digest of the code the train stage runs: the generic stage code, uv.lock and every `.py` file of
    `STAGE_DEPS["train"]` (absent files are recorded as absent). Contracts and manifests enter the
    trial key through what is derived from them (status, encoder identity), not by their bytes."""
    rels = sorted({*GENERIC_CODE, *(d for d in STAGE_DEPS["train"] if d.endswith(".py"))})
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


def model_artifacts(model_dir: str, encoder_files: Sequence[str] = ()) -> tuple[str, ...]:
    """Files of one model directory (relative), `train.json` excluded."""
    if model_dir == "minilm":
        return (*COMMON_ARTIFACTS, ENCODER_DOC, *(f"{ENCODER_DIR}/{r}" for r in sorted(encoder_files)))
    return COMMON_ARTIFACTS


def _load_inputs(work: Path) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    meta: dict[str, Any] = json.loads((work / "features.json").read_text())
    if meta.get("target") != tx.TARGET:
        raise TrainError(f"features.json target {meta.get('target')!r} is not {tx.TARGET!r}")
    cols = [tx.ROW_ID, tx.TEXT, tx.GROUP, tx.TARGET]
    train = pd.read_parquet(work / "features" / "train.parquet", columns=cols)
    dev = pd.read_parquet(work / "features" / "dev.parquet", columns=cols)
    for frame in (train, dev):
        frame[tx.ROW_ID] = frame[tx.ROW_ID].astype(str)
        frame[tx.GROUP] = frame[tx.GROUP].astype(str)
    return meta, train, dev


def _cap_status(tp: Mapping[str, Any]) -> str:
    """The status `train` derived from the autonomy contract (`threshold.cap_status`)."""
    return str(tp["ham_fpr_cap_status"])


def _model_params(model_dir: str, tp: Mapping[str, Any]) -> dict[str, Any]:
    if model_dir == "tfidf":
        return tfidf.hyper(tp.get("tfidf"))
    mp = dict(tp.get("minilm") or {})
    return {
        **minilm.hyper(mp),
        "encoder_asset": str(mp.get("encoder_asset", ENCODER_ASSET)),
        "max_seq_length": int(mp.get("max_seq_length", 256)),
    }


def trial_key(
    model_dir: str, meta: Mapping[str, Any], tp: Mapping[str, Any], code: str, encoder: str | None = None
) -> str:
    """Deterministic identity of one logical trial: same inputs + code + params (+ encoder) -> same key."""
    ident = {
        "case": CASE,
        "model": MODELS[model_dir],
        "inputs": dict(meta.get("files", {})),
        "features": list(meta.get("features", [])),
        "params": {
            "seed": int(tp["seed"]),
            "max_train_rows": int(tp["max_train_rows"]),
            "ham_fpr_cap": float(tp["ham_fpr_cap"]),
            "ham_fpr_cap_status": _cap_status(tp),  # logged as a run param: part of the identity
            **_model_params(model_dir, tp),
        },
        "preprocess": tx.spec_digest(MODELS[model_dir]),
        "slices": [list(s) for s in tx.LENGTH_SLICES],
        "encoder": encoder,
        "code": code,
    }
    return f"{CASE}-{model_dir}-{digest_json(ident).removeprefix('sha256:')[:20]}"


def train(
    root: Path,
    work: Path,
    params: Mapping[str, Any],
    *,
    tracking: Any | None = None,
    models: Sequence[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Train the models of `models` (directory names; default: both)."""
    paths = FactoryPaths(root)
    contract = tx.load_contract(root)
    tx.check_contract(contract, list(params["features"]))
    device = str(params.get("device", "cpu"))
    if device != "cpu":  # no silent CPU fallback for another device (CLAUDE.md §3)
        raise TrainError(f"the nlp adapter trains and scores on CPU only; device {device!r} is not supported")
    tp = dict(params["train"])
    seed = int(tp["seed"])
    cap = float(tp["ham_fpr_cap"])
    # the cap's status comes from the protected contract; params may only repeat it (review fix)
    status = cap_status(root, cap)
    check_claimed_status(tp.get("ham_fpr_cap_status"), status)
    tp["ham_fpr_cap_status"] = status
    meta, train_df, dev_df = _load_inputs(work)
    tx.check_texts(train_df, "train")
    tx.check_texts(dev_df, "dev")
    tx.labels(train_df[tx.TARGET])
    y_dev = tx.labels(dev_df[tx.TARGET])
    groups = tx.check_groups(train_df, dev_df)  # stops before anything is fitted
    subset = tx.lite_subset(train_df, int(tp["max_train_rows"]), seed)
    fit_df = train_df.loc[subset].reset_index(drop=True)
    y_fit = tx.labels(fit_df[tx.TARGET])
    if int(y_fit.sum()) in (0, len(y_fit)):
        raise TrainError("the train subset holds a single class; nothing can be fitted")
    fit = {
        "rows": len(fit_df),
        "rows_digest": tx.rows_digest(fit_df[tx.ROW_ID]),
        "groups": int(fit_df[tx.GROUP].nunique()),
        "spam": int(y_fit.sum()),
        "ham": int(len(y_fit) - y_fit.sum()),
        "train_rows": len(train_df),
        "train_groups": groups["train_groups"],
        "dev_groups": groups["dev_groups"],
        "crossing_groups": groups["crossing_groups"],
        "max_train_rows": int(tp["max_train_rows"]),
        "subset_rule": SUBSET_RULE,
    }
    dev_texts = dev_df[tx.TEXT].tolist()
    masks = tx.slice_masks(tx.char_lengths(dev_texts))
    code = code_digest(root)
    split_meta = json.loads((work / "split.json").read_text()) if (work / "split.json").exists() else {}
    store = tracking if tracking is not None else open_tracking(root)
    chosen = list(MODELS) if models is None else [m for m in MODELS if m in set(models)]
    out: dict[str, dict[str, Any]] = {}
    for model_dir in chosen:
        out[model_dir] = _train_one(
            paths,
            work,
            model_dir,
            tp,
            seed=seed,
            cap=cap,
            fit_df=fit_df,
            y_fit=y_fit,
            dev_texts=dev_texts,
            y_dev=y_dev,
            masks=masks,
            fit=fit,
            meta=meta,
            split_manifest=split_meta.get("split_manifest"),
            code=code,
            store=store,
        )
        m = out[model_dir]["dev_metrics"]
        print(
            f"train: {model_dir} fitted on {fit['rows']} train rows ({fit['groups']} groups); dev "
            + ", ".join(f"{k}={v['status']}" for k, v in sorted(m.items())),
            file=sys.stderr,
        )
    return out


def _fit_model(
    model_dir: str,
    out: Path,
    hyper: Mapping[str, Any],
    *,
    seed: int,
    paths: FactoryPaths,
    fit_df: pd.DataFrame,
    y_fit: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any] | None, Scorer]:
    """Fit and save one model; returns (model facts, encoder record or None, scorer of the saved files)."""
    texts = fit_df[tx.TEXT].tolist()
    if model_dir == "tfidf":
        pipe = tfidf.fit(texts, y_fit, fit_df[tx.GROUP].tolist(), seed=seed, params=hyper)
        write_atomic(out / MODEL_FILE, tfidf.to_bytes(pipe))
        kept = tfidf.kept_buckets(pipe).tolist()
        facts = {
            "n_features": int(hyper["n_features"]),
            "kept_buckets": len(kept),
            "kept_buckets_digest": digest_json(kept),
        }
        return facts, None, TfidfScorer(tfidf.load(out / MODEL_FILE))
    source = locate(paths, str(hyper["encoder_asset"]))
    # the encoder is loaded from its verified copy inside the model directory
    encoder, doc = Encoder.from_source(source, out / ENCODER_DIR, int(hyper["max_seq_length"]))
    write_atomic(out / ENCODER_DOC, json_bytes(doc))
    head = minilm.fit(encoder.encode(texts), y_fit, seed=seed, params=hyper)
    write_atomic(out / MODEL_FILE, minilm.to_bytes(head))
    record = {
        "identity": doc,
        "identity_digest": identity_digest(doc),
        "train": truncation_facts(encoder, texts),
    }
    return {"dim": encoder.dim}, record, MinilmScorer(minilm.load(out / MODEL_FILE, dim=encoder.dim), encoder)


def _train_one(
    paths: FactoryPaths,
    work: Path,
    model_dir: str,
    tp: Mapping[str, Any],
    *,
    seed: int,
    cap: float,
    fit_df: pd.DataFrame,
    y_fit: np.ndarray,
    dev_texts: list[str],
    y_dev: np.ndarray,
    masks: Mapping[str, np.ndarray],
    fit: Mapping[str, Any],
    meta: Mapping[str, Any],
    split_manifest: str | None,
    code: str,
    store: Any,
) -> dict[str, Any]:
    started_at = datetime.now(UTC)
    t0, c0 = time.monotonic(), time.process_time()
    model_id = MODELS[model_dir]
    hyper = _model_params(model_dir, tp)
    out = work / "model" / model_dir
    model_info, enc, scorer = _fit_model(
        model_dir, out, hyper, seed=seed, paths=paths, fit_df=fit_df, y_fit=y_fit
    )
    write_atomic(out / "preprocess.json", json_bytes(tx.spec(model_id)))
    dev_scores = scorer.score(dev_texts)  # from the saved files
    choice = select_threshold(dev_scores, y_dev, cap)
    write_atomic(out / "threshold.json", json_bytes(_threshold_doc(choice, tp)))
    metrics = devmetrics.dev_metrics(y_dev, dev_scores, choice.threshold)
    slices = devmetrics.slice_metrics(y_dev, dev_scores, choice.threshold, masks)
    if isinstance(scorer, MinilmScorer) and enc is not None:
        enc["dev"] = truncation_facts(scorer.encoder, dev_texts)
    names = model_artifacts(model_dir, enc["identity"]["files"] if enc is not None else ())
    artifacts = {name: digest_file(out / name) for name in names}
    key = trial_key(model_dir, meta, tp, code, enc["identity_digest"] if enc is not None else None)
    resources = {
        "wall_seconds": round(time.monotonic() - t0, 3),
        "cpu_seconds": round(time.process_time() - c0, 3),
        "peak_rss_mib": _peak_rss_mib(),
    }
    threshold_doc = _threshold_doc(choice, tp)
    run_id, reused = _record(
        store,
        out,
        key,
        model_dir,
        model_id,
        seed=seed,
        tp=tp,
        hyper=hyper,
        fit=fit,
        choice=choice,
        metrics=metrics,
        slices=slices,
        encoder=enc,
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
        "loader": "skops",
        "trial_key": key,
        "experiment": EXPERIMENT,
        "mlflow_run_id": run_id,
        "mlflow_run_reused": reused,
        "seed": seed,
        "params": hyper,
        "fit": {**fit, **model_info},
        "encoder": enc,
        "threshold": threshold_doc,
        "dev_metrics": {k: v.as_dict() for k, v in metrics.items()},
        "dev_slices": {s: {k: v.as_dict() for k, v in ms.items()} for s, ms in slices.items()},
        "artifacts": artifacts,
        "inputs": {**dict(meta.get("files", {})), "split_manifest": split_manifest},
        "code_digest": code,
        "preprocess_digest": tx.spec_digest(model_id),
        "started_at": started_at.isoformat(),
        "ended_at": datetime.now(UTC).isoformat(),
        "resources": resources,
    }
    write_atomic(out / "train.json", json.dumps(doc, indent=1, sort_keys=True).encode())
    return doc


def _threshold_doc(choice: ThresholdChoice, tp: Mapping[str, Any]) -> dict[str, Any]:
    return {
        **choice.as_dict(),
        "rule": LABEL_RULE,
        "score_direction": SCORE_DIRECTION,
        "ham_fpr_cap_status": _cap_status(tp),
    }


def _record(
    store: Any,
    out: Path,
    key: str,
    model_dir: str,
    model_id: str,
    *,
    seed: int,
    tp: Mapping[str, Any],
    hyper: Mapping[str, Any],
    fit: Mapping[str, Any],
    choice: ThresholdChoice,
    metrics: Mapping[str, devmetrics.DevMetric],
    slices: Mapping[str, Mapping[str, devmetrics.DevMetric]],
    encoder: Mapping[str, Any] | None,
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
        "ham_fpr_cap": float(tp["ham_fpr_cap"]),
        "ham_fpr_cap_status": _cap_status(tp),
        "preprocess_version": tx.TEXT_VERSION,
        "score_direction": SCORE_DIRECTION,
        "label_rule": LABEL_RULE,
        "fit_rows": int(fit["rows"]),
        "fit_rows_digest": str(fit["rows_digest"]),
        "fit_groups": int(fit["groups"]),
        "train_rows": int(fit["train_rows"]),
        "max_train_rows": int(fit["max_train_rows"]),
        "crossing_groups": int(fit["crossing_groups"]),
        "code_digest": code,
        **{f"hp.{k}": v for k, v in sorted(hyper.items())},
        **{f"artifact.{name}": d for name, d in sorted(artifacts.items()) if "/" not in name},
    }
    values: dict[str, float] = {
        "dev.threshold": choice.threshold,
        "dev.rows": float(choice.n),
        "dev.ham_rows": float(choice.n_ham),
        "dev.spam_labelled": float(choice.alerts),
    }
    tags: dict[str, str] = {}
    for name, m in metrics.items():
        tags[f"dev.{name}.status"] = m.status
        if m.value is not None:
            values[f"dev.{name}"] = m.value
    for slice_name, ms in slices.items():
        for name, m in ms.items():
            tags[f"dev.slice.{slice_name}.{name}.status"] = m.status
            values[f"dev.slice.{slice_name}.rows"] = float(m.n)
            if m.value is not None:
                values[f"dev.slice.{slice_name}.{name}"] = m.value
    if encoder is not None:
        ident = encoder["identity"]
        params.update(
            {
                "encoder.asset_id": str(ident["asset_id"]),
                "encoder.source_url": str(ident["source_url"]),
                "encoder.revision": str(ident["revision"]),
                "encoder.weights_digest": str(ident["weights_digest"]),
                "encoder.identity_digest": str(encoder["identity_digest"]),
                "encoder.manifest_digest": str(ident["manifest_digest"]),
                "encoder.max_seq_length": int(ident["max_seq_length"]),
                "encoder.dim": int(ident["dim"]),
                "encoder.pooling": str(ident["pooling"]),
                "encoder.frozen": True,
            }
        )
        for split in ("train", "dev"):
            facts = encoder[split]
            values[f"{split}.truncated"] = float(facts["truncated"])
            if facts["truncation_rate"] is not None:
                values[f"{split}.truncation_rate"] = float(facts["truncation_rate"])
    datasets = [
        DatasetRef(
            name=f"nlp-features.{split}",
            digest=str(meta["files"][split]),
            context=split,
            source=f"work/{CASE}/features/{split}.parquet",
        )
        for split in ("train", "dev")
        if split in meta.get("files", {})
    ]
    signature = signature_from_examples(
        pd.DataFrame([{tx.TEXT: tx.EXAMPLE_TEXT}]),
        pd.DataFrame([{"spam_score": 0.5, "threshold": 0.5, "label": tx.NEGATIVE}]),
    )
    base: dict[str, Any] = {
        "trial_key": key,
        "experiment": EXPERIMENT,
        "case_id": CASE,
        "baseline": model_dir == BASELINE_DIR,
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
        if "/" not in name:  # the encoder weights are a pinned public asset, recorded by digest
            store.client.log_artifact(run.run_id, str(out / name), artifact_path="model")
    run = store.record(
        TrialRecord(**base, status="FINISHED", metrics=values, resources=Resources(**resources))
    )
    return str(run.run_id), False


def score_model_dir(model_dir: str, mdir: Path, texts: Sequence[str]) -> np.ndarray:
    """Score texts with the saved files of one work model directory (digests checked first)."""
    doc = json.loads((mdir / "train.json").read_text())
    for name, d in doc["artifacts"].items():
        if digest_file(mdir / name) != d:
            raise TrainError(f"{model_dir}/{name} changed after training")
    encoder_doc = read_json(mdir / ENCODER_DOC) if model_dir == "minilm" else None
    scorer = load_scorer(
        MODELS[model_dir], mdir / MODEL_FILE, encoder_dir=mdir / ENCODER_DIR, encoder_doc=encoder_doc
    )
    return scorer.score(list(texts))


def predict_dev(root: Path, work: Path, params: Mapping[str, Any]) -> dict[str, str]:
    paths = FactoryPaths(root)
    dev_df = pd.read_parquet(work / "features" / "dev.parquet", columns=[tx.ROW_ID, tx.TEXT])
    texts = dev_df[tx.TEXT].tolist()
    row_ids = dev_df[tx.ROW_ID].astype(str).to_numpy()
    written: dict[str, str] = {}
    for model_dir in MODELS:
        mdir = work / "model" / model_dir
        if not (mdir / "train.json").is_file():
            raise TrainError(f"{model_dir}: no trained model (run the train stage)")
        doc = json.loads((mdir / "train.json").read_text())
        scores = score_model_dir(model_dir, mdir, texts)
        labelled = int((scores >= float(doc["threshold"]["threshold"])).sum())
        if labelled != int(doc["threshold"]["dev_spam_labelled"]):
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
