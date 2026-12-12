"""The vision `train` and `predict_dev` DVC stages (U05), called from `pipelines/stage.py`.

train (reads `.factory/work/vision_demo/features/{train,dev}.npz`, params `train`, `device`):
1. checks the inputs (shapes, dtypes, labels 0..9, unique row ids, train and dev disjoint, no row of
   the official test set) and the contracts (device `cpu`, the seed is one of the experiment seeds,
   the three model ids, families and loaders are the experiment contract's);
2. selects the class-stratified lite subset of train (`data.stratified_subset`) and records the
   class balance of train and of the subset; a class without images stops the stage;
3. fits, on that same subset, the linear baseline, the small CNN and the MobileNetV3 transfer head
   (backbone from the fetched asset, digests checked against its manifest);
4. writes each model to `.factory/work/vision_demo/model/<baseline|cnn|mobilenet>/` as byte-
   deterministic files (model weights, `preprocess.json`, `model.json`, `dev_report.json`) plus
   `train.json` (subset, fit, dev metrics, the digest of the dev probabilities, artifact digests,
   backbone lineage, timing). Dev probabilities are computed from the saved files;
5. records one MLflow run per model; the trial key is derived from the inputs, code and params, so a
   re-run of identical inputs finds the existing run instead of creating a second one.

predict_dev loads the saved files again (a separate process under DVC), recomputes the dev
probabilities and refuses to write them unless they have exactly the digest computed at training
(save/load is byte-deterministic), then writes `.factory/work/vision_demo/predictions/<model>/dev.parquet`
(`row_id`, `label`, `score_0`..`score_9`; no true label).

Nothing reads `.factory/operator/` (the official test set is acceptance data, G02). Pixels and
row-level labels are never printed or logged; only counts, metrics and digests.
"""

from __future__ import annotations

import contextlib
import json
import resource
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.canonical import digest_bytes, digest_file, digest_json
from mlops_factory.cases.vision_demo import (
    CASE,
    CODE_DEPS,
    EXPERIMENT,
    MODELS,
    N_CLASSES,
    cnn,
    devmetrics,
    linear,
    transfer,
)
from mlops_factory.cases.vision_demo import data as vd
from mlops_factory.cases.vision_demo import preprocess as pp
from mlops_factory.cases.vision_demo.artifacts import array_digest, json_bytes, read_json, write_atomic
from mlops_factory.cases.vision_demo.models import FAMILIES, MODEL_FILES, labels_of, load_scorer, model_doc
from mlops_factory.cases.vision_demo.runtime import CHUNK, torch_threads
from mlops_factory.paths import FactoryPaths

TRAIN_SCHEMA = "factory.vision.train/v1"
GENERIC_CODE = ("src/mlops_factory/pipelines/stage.py", "src/mlops_factory/data/validate.py", "uv.lock")
# (the shared modules the stages import that shape logged values are in CODE_DEPS, __init__.py)
COMMON_ARTIFACTS = ("preprocess.json", "model.json")
REPORT = "dev_report.json"
HP_KEYS: dict[str, str] = {"linear-pixels": "linear", "small-cnn": "cnn", "mobilenetv3-transfer": "mobilenet"}
HP_DEFAULTS: dict[str, Mapping[str, Any]] = {
    "linear-pixels": linear.DEFAULTS,
    "small-cnn": cnn.DEFAULTS,
    "mobilenetv3-transfer": transfer.DEFAULTS,
}


class TrainError(RuntimeError):
    pass


def code_digest(root: Path) -> str:
    """Digest of the code the train stage runs (absent files are recorded as absent)."""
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


@contextlib.contextmanager
def _deterministic(enabled: bool) -> Iterator[None]:
    """Deterministic torch algorithms while training (restored afterwards)."""
    if not enabled:
        yield
        return
    import torch

    before = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(before)


# ----------------------------------------------------------------------------- inputs and checks


def _settings(params: Mapping[str, Any]) -> dict[str, Any]:
    if str(params.get("device", "cpu")) != "cpu":
        raise TrainError("the vision adapter trains on cpu only; an MPS run is a separate experiment")
    tp = dict(params["train"])
    threads = tp.get("torch_threads")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise TrainError("train.torch_threads must be a positive integer")
    sub = dict(tp.get("subset") or {})
    for key in ("size", "seed"):
        if isinstance(sub.get(key), bool) or not isinstance(sub.get(key), int) or sub[key] < 0:
            raise TrainError(f"train.subset.{key} must be a non-negative integer")
    return {
        "seed": int(tp["seed"]),
        "torch_threads": int(threads),
        "subset": {
            "size": int(sub["size"]),
            "seed": int(sub["seed"]),
            "imbalance_ratio_limit": float(sub.get("imbalance_ratio_limit", 1.5)),
        },
        "hp": {m: {**HP_DEFAULTS[m], **dict(tp.get(HP_KEYS[m]) or {})} for m in MODELS.values()},
    }


def _check_contracts(root: Path, settings: Mapping[str, Any]) -> None:
    from mlops_factory.contracts.contracts import DataContract, ExperimentContract
    from mlops_factory.contracts.registry import load_document

    exp = load_document(root / "contracts" / "cases" / CASE / "experiment.yaml", expect=ExperimentContract)
    assert isinstance(exp, ExperimentContract)
    if settings["seed"] not in exp.seeds:
        raise TrainError(f"seed {settings['seed']} is not one of the experiment contract's seeds")
    specs = {m.id: m for m in exp.models}
    for model_id, files in MODEL_FILES.items():
        spec = specs.get(model_id)
        if spec is None or spec.family != FAMILIES[model_id] or spec.loader not in set(files.values()):
            raise TrainError(f"{model_id} does not match the experiment contract")
    data = load_document(root / "contracts" / "cases" / CASE / "data.yaml", expect=DataContract)
    assert isinstance(data, DataContract)
    if data.label.column != "label":
        raise TrainError(f"data contract label {data.label.column!r} is not 'label'")


def _load_inputs(work: Path) -> tuple[dict[str, Any], vd.ImageSplit, vd.ImageSplit]:
    meta: dict[str, Any] = json.loads((work / "features.json").read_text())
    if meta.get("target") != "label" or meta.get("features") != ["images"]:
        raise TrainError("features.json does not describe the vision image arrays")
    try:
        train = vd.load_split(work / "features" / "train.npz")
        dev = vd.load_split(work / "features" / "dev.npz")
    except vd.DataError as exc:
        raise TrainError(str(exc)) from exc
    if set(train.row_ids.tolist()) & set(dev.row_ids.tolist()):
        raise TrainError("train and dev share row ids")
    for name, split in (("train", train), ("dev", dev)):
        if any(str(r).startswith(vd.OFFICIAL_TEST_PREFIX) for r in split.row_ids):
            raise TrainError(f"{name} contains rows of the official test set (acceptance)")
    return meta, train, dev


def _scalar_hp(hp: Mapping[str, Any]) -> dict[str, str | int | float | bool]:
    out: dict[str, str | int | float | bool] = {}
    for k, v in sorted(hp.items()):
        if isinstance(v, list | tuple):
            out[k] = ",".join(str(x) for x in v)
        elif isinstance(v, str | int | float | bool):
            out[k] = v
    return out


def trial_key(
    model_dir: str,
    meta: Mapping[str, Any],
    settings: Mapping[str, Any],
    code: str,
    backbone: Mapping[str, str] | None = None,
) -> str:
    """Deterministic identity of one logical trial: same inputs + code + params -> same key."""
    model_id = MODELS[model_dir]
    ident = {
        "case": CASE,
        "model": model_id,
        "inputs": dict(meta.get("files", {})),
        "params": {
            "seed": settings["seed"],
            "torch_threads": settings["torch_threads"],
            "subset": dict(settings["subset"]),
            **dict(settings["hp"][model_id]),
        },
        "preprocess": pp.PIXELS_VERSION if model_id != "mobilenetv3-transfer" else pp.MOBILENET_VERSION,
        "chunk": CHUNK,
        "backbone": dict(backbone or {}),
        "code": code,
    }
    return f"{CASE}-{model_dir}-{digest_json(ident).removeprefix('sha256:')[:20]}"


# ----------------------------------------------------------------------------- train


def train(
    root: Path,
    work: Path,
    params: Mapping[str, Any],
    *,
    tracking: Any | None = None,
    only: Sequence[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Train every model (or the model directories in `only`) on the same lite subset."""
    paths = FactoryPaths(root)
    settings = _settings(params)
    _check_contracts(root, settings)
    chosen = [m for m in MODELS if only is None or m in only]
    unknown = sorted(set(only or ()) - set(MODELS))
    if unknown or not chosen:
        raise TrainError(f"unknown vision models {unknown}")
    meta, train_split, dev = _load_inputs(work)
    sub_cfg = settings["subset"]
    idx = vd.stratified_subset(train_split.row_ids, train_split.labels, sub_cfg["size"], sub_cfg["seed"])
    sub = train_split.take(idx)
    subset = vd.subset_record(
        train_split, idx, sub_cfg["size"], sub_cfg["seed"], sub_cfg["imbalance_ratio_limit"]
    )
    if subset["subset_balance"]["missing_classes"]:
        raise TrainError(f"classes without train images: {subset['subset_balance']['missing_classes']}")
    tb, sb = subset["train_balance"], subset["subset_balance"]
    print(
        f"train: lite subset {subset['rows']} of {subset['train_rows']} train images, per class "
        f"{sb['per_class']}; train max/min ratio {tb['max_min_ratio']} "
        f"({'imbalanced' if tb['imbalanced'] else 'balanced'} at limit {tb['ratio_limit']})",
        file=sys.stderr,
    )
    backbone = None
    if "mobilenet" in chosen:
        asset = str(settings["hp"]["mobilenetv3-transfer"].get("backbone_asset", ""))
        try:
            backbone = transfer.resolve_backbone(paths, asset)
        except transfer.BackboneError as exc:
            raise TrainError(str(exc)) from exc
    code = code_digest(root)
    split_meta = json.loads((work / "split.json").read_text()) if (work / "split.json").exists() else {}
    store = tracking if tracking is not None else open_tracking(root)
    out: dict[str, dict[str, Any]] = {}
    with _deterministic(any(m != "baseline" for m in chosen)):
        for model_dir in chosen:
            out[model_dir] = _train_one(
                paths,
                work,
                model_dir,
                settings,
                sub=sub,
                dev=dev,
                subset=subset,
                meta=meta,
                split_manifest=split_meta.get("split_manifest"),
                code=code,
                store=store,
                backbone=backbone if model_dir == "mobilenet" else None,
            )
            m = out[model_dir]["dev_metrics"]
            print(
                f"train: {model_dir} dev macro_f1={_fmt(m['macro_f1'])} accuracy={_fmt(m['accuracy'])} "
                f"({m['macro_f1']['n']} dev images)",
                file=sys.stderr,
            )
    return out


def _fmt(m: Mapping[str, Any]) -> str:
    return f"{m['value']:.4f}" if m.get("value") is not None else str(m.get("status"))


def _fit(
    model_id: str,
    out: Path,
    settings: Mapping[str, Any],
    sub: vd.ImageSplit,
    subset: Mapping[str, Any],
    backbone: transfer.BackboneAsset | None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Fit one model and write its weights. Returns (spec, architecture, fit info)."""
    seed, threads = settings["seed"], settings["torch_threads"]
    hp = settings["hp"][model_id]
    if model_id != "mobilenetv3-transfer":
        mean, std = pp.pixel_stats(sub.images)
        spec = pp.pixels_spec(mean, std, {"rows": subset["rows"], "rows_digest": subset["rows_digest"]})
    else:
        assert backbone is not None
        spec = pp.mobilenet_spec(backbone.config, backbone.architecture)
    pdigest = pp.spec_digest(spec)
    meta = {"model_id": model_id, "preprocess_digest": pdigest}
    if model_id == "linear-pixels":
        model, info = linear.fit(
            pp.pixels_matrix(sub.images, spec), sub.labels, seed=seed, params=hp, threads=threads
        )
        write_atomic(out / "model.skops", linear.to_bytes(model))
        return spec, {"n_features": linear.N_FEATURES}, info
    with torch_threads(threads):
        return _fit_torch(model_id, out, spec, meta, threads, hp, sub, backbone, seed)


def _fit_torch(
    model_id: str,
    out: Path,
    spec: dict[str, Any],
    meta: Mapping[str, Any],
    threads: int,
    hp: Mapping[str, Any],
    sub: vd.ImageSplit,
    backbone: transfer.BackboneAsset | None,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    if model_id == "small-cnn":
        net, info = cnn.fit(sub.images, sub.labels, spec, seed=seed, params=hp)
        write_atomic(out / "model.safetensors", cnn.to_bytes(net, {**meta, "part": "cnn"}))
        return spec, {"channels": [int(c) for c in hp["channels"]]}, info
    assert backbone is not None
    weights = backbone.weights.read_bytes()
    if digest_bytes(weights) != backbone.weights_digest:
        raise TrainError("the backbone weights changed after their manifest was checked")
    bb, bb_info = transfer.build_backbone(weights)
    before = {k: v.clone() for k, v in bb.state_dict().items()}
    feats = transfer.extract_features(bb, sub.images, spec, threads)
    head, info = transfer.fit_head(feats, sub.labels, seed=seed, params=hp)
    after = bb.state_dict()
    if bb_info["trainable_parameters"] != 0 or any(not before[k].equal(after[k]) for k in before):
        raise TrainError("the backbone changed while the head was trained (it must stay frozen)")
    write_atomic(out / "backbone.safetensors", weights)  # bundled unchanged: the asset's digest
    head_meta = {**meta, "part": "head", "backbone_weights_digest": backbone.weights_digest}
    write_atomic(out / "head.safetensors", transfer.head_bytes(head, head_meta))
    info = {**info, **{k: v for k, v in bb_info.items() if k != "architecture"}}
    architecture = {
        "backbone": bb_info["architecture"],
        "num_features": bb_info["num_features"],
        "backbone_weights_digest": backbone.weights_digest,
    }
    return spec, architecture, info


def _train_one(
    paths: FactoryPaths,
    work: Path,
    model_dir: str,
    settings: Mapping[str, Any],
    *,
    sub: vd.ImageSplit,
    dev: vd.ImageSplit,
    subset: Mapping[str, Any],
    meta: Mapping[str, Any],
    split_manifest: str | None,
    code: str,
    store: Any,
    backbone: transfer.BackboneAsset | None,
) -> dict[str, Any]:
    started_at = datetime.now(UTC)
    t0, c0 = time.monotonic(), time.process_time()
    model_id = MODELS[model_dir]
    out = work / "model" / model_dir
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.iterdir():  # a previous trial's files never mix with this one's
        if stale.is_file():
            stale.unlink()
    spec, architecture, fit_info = _fit(model_id, out, settings, sub, subset, backbone)
    write_atomic(out / "preprocess.json", json_bytes(spec))
    doc_model = model_doc(model_id, spec, threads=settings["torch_threads"], architecture=architecture)
    write_atomic(out / "model.json", json_bytes(doc_model))
    files = {name: out / name for name in MODEL_FILES[model_id]}
    scorer = load_scorer(model_id, files, read_json(out / "preprocess.json"), read_json(out / "model.json"))
    probs = scorer.probabilities(dev.images)  # dev comes from the saved files
    report = devmetrics.dev_report(dev.labels, labels_of(probs))
    write_atomic(out / REPORT, json_bytes(report))
    artifacts = {
        name: digest_file(out / name) for name in (*MODEL_FILES[model_id], *COMMON_ARTIFACTS, REPORT)
    }
    lineage = backbone.lineage() if backbone is not None else {}
    key = trial_key(model_dir, meta, settings, code, lineage)
    resources = {
        "wall_seconds": round(time.monotonic() - t0, 3),
        "cpu_seconds": round(time.process_time() - c0, 3),
        "peak_rss_mib": _peak_rss_mib(),
    }
    dev_predictions = {
        "rows": len(dev),
        "rows_digest": vd.rows_digest(dev.row_ids),
        "digest": array_digest(probs),
    }
    run_id, reused = _record(
        store,
        out,
        key,
        model_dir,
        model_id,
        settings=settings,
        subset=subset,
        spec=spec,
        fit_info=fit_info,
        report=report,
        artifacts=artifacts,
        meta=meta,
        code=code,
        lineage=lineage,
        resources=resources,
    )
    doc = {
        "schema_version": TRAIN_SCHEMA,
        "case": CASE,
        "model_dir": model_dir,
        "model_id": model_id,
        "family": FAMILIES[model_id],
        "loaders": dict(MODEL_FILES[model_id]),
        "trial_key": key,
        "experiment": EXPERIMENT,
        "mlflow_run_id": run_id,
        "mlflow_run_reused": reused,
        "seed": settings["seed"],
        "device": "cpu",
        "torch_threads": settings["torch_threads"],
        "chunk_size": CHUNK,
        "params": dict(settings["hp"][model_id]),
        "subset": dict(subset),
        "fit": dict(fit_info),
        "preprocess": {"version": spec["version"], "digest": pp.spec_digest(spec)},
        "augmentation": {"train": fit_info.get("augmentation", "none"), "dev": "none", "inference": "none"},
        "backbone": lineage or None,
        "dev_metrics": report["metrics"],
        "dev_predictions": dev_predictions,
        "artifacts": artifacts,
        "inputs": {**dict(meta.get("files", {})), "split_manifest": split_manifest},
        "code_digest": code,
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
    settings: Mapping[str, Any],
    subset: Mapping[str, Any],
    spec: Mapping[str, Any],
    fit_info: Mapping[str, Any],
    report: Mapping[str, Any],
    artifacts: Mapping[str, str],
    meta: Mapping[str, Any],
    code: str,
    lineage: Mapping[str, str],
    resources: Mapping[str, float],
) -> tuple[str, bool]:
    """One MLflow run per (model, trial key). Returns (run id, whether an existing run was reused)."""
    from mlops_factory.cases.vision_demo.builder import blank_record
    from mlops_factory.contracts.manifests import Resources
    from mlops_factory.tracking.mlflow_adapter import (
        TAG_TRIAL,
        DatasetRef,
        TrialRecord,
        signature_from_examples,
    )

    tb = subset["train_balance"]
    params: dict[str, str | int | float | bool] = {
        "model_id": model_id,
        "model_dir": model_dir,
        "family": FAMILIES[model_id],
        "seed": settings["seed"],
        "device": "cpu",
        "torch_threads": settings["torch_threads"],
        "chunk_size": CHUNK,
        "subset.size": int(subset["size"]),
        "subset.seed": int(subset["seed"]),
        "subset.rows": int(subset["rows"]),
        "subset.rows_digest": str(subset["rows_digest"]),
        "subset.complete": bool(subset["complete"]),
        "subset.train_imbalanced": bool(tb["imbalanced"]),
        "subset.imbalance_ratio_limit": float(tb["ratio_limit"]),
        "train_rows": int(subset["train_rows"]),
        "preprocess_version": str(spec["version"]),
        "preprocess_digest": pp.spec_digest(spec),
        "augmentation.train": str(fit_info.get("augmentation", "none")),
        "code_digest": code,
        **{f"hp.{k}": v for k, v in _scalar_hp(settings["hp"][model_id]).items()},
        **{f"artifact.{name}": d for name, d in sorted(artifacts.items())},
        **{f"backbone.{k.removeprefix('backbone_')}": v for k, v in sorted(lineage.items())},
    }
    values: dict[str, float] = {"dev.rows": float(report["rows"])}
    if tb["max_min_ratio"] is not None:
        values["subset.train_max_min_ratio"] = float(tb["max_min_ratio"])
    if isinstance(fit_info.get("last_batch_loss"), float):
        values["fit.last_batch_loss"] = float(fit_info["last_batch_loss"])
    tags: dict[str, str] = {}
    for name, m in report["metrics"].items():
        tags[f"dev.{name}.status"] = str(m["status"])
        if m["value"] is not None:
            values[f"dev.{name}"] = float(m["value"])
    datasets = [
        DatasetRef(
            name=f"vision-features.{split}",
            digest=str(meta["files"][split]),
            context=split,
            source=f"work/{CASE}/features/{split}.npz",
        )
        for split in ("train", "dev")
        if split in meta.get("files", {})
    ]
    outputs = {"label": 0, **{f"score_{k}": 1.0 / N_CLASSES for k in range(N_CLASSES)}}
    signature = signature_from_examples(pd.DataFrame([blank_record()]), pd.DataFrame([outputs]))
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


def scorer_for(mdir: Path, model_id: str) -> Any:
    files = {name: mdir / name for name in MODEL_FILES[model_id]}
    return load_scorer(model_id, files, read_json(mdir / "preprocess.json"), read_json(mdir / "model.json"))


def predict_dev(
    root: Path, work: Path, params: Mapping[str, Any], *, only: Sequence[str] | None = None
) -> dict[str, str]:
    paths = FactoryPaths(root)
    _settings(params)  # device check
    try:
        dev = vd.load_split(work / "features" / "dev.npz")
    except vd.DataError as exc:
        raise TrainError(str(exc)) from exc
    written: dict[str, str] = {}
    for model_dir, model_id in MODELS.items():
        if only is not None and model_dir not in only:
            continue
        mdir = work / "model" / model_dir
        doc = json.loads((mdir / "train.json").read_text())
        for name, d in doc["artifacts"].items():
            if digest_file(mdir / name) != d:
                raise TrainError(f"{model_dir}/{name} changed after training")
        probs = scorer_for(mdir, model_id).probabilities(dev.images)
        want = doc["dev_predictions"]
        if want["rows_digest"] != vd.rows_digest(dev.row_ids) or array_digest(probs) != want["digest"]:
            raise TrainError(
                f"{model_dir}: dev probabilities differ from those computed at training "
                "(the saved model does not reproduce its predictions)"
            )
        labels = labels_of(probs)
        frame = pd.DataFrame(
            {
                "row_id": [str(r) for r in dev.row_ids],
                "label": labels.astype(np.int64),
                **{f"score_{k}": probs[:, k].astype(np.float64) for k in range(N_CLASSES)},
            }
        )
        dst = work / "predictions" / model_dir / "dev.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".partial")
        frame.to_parquet(tmp, index=False)
        tmp.replace(dst)
        written[model_dir] = _rel(paths, dst)
        print(f"predict_dev: {model_dir} scored {len(frame)} dev images", file=sys.stderr)
    return written
