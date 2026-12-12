"""Freeze one trained vision model into a candidate (U05 -> R02 `freeze`).

Inputs come from the train stage's `train.json` (trial key, subset, artifact digests, backbone
lineage, timing) and the tracking store (the FINISHED run of that trial key). Before anything is
registered: the work files must still have their training digests, the train-stage code and the
split manifest must be unchanged, and (mobilenet) the fetched backbone asset must still match its
manifest and the bundled copy. The model is registered as a numeric MLflow version (candidate
key = trial key), then `freeze` bundles:

    model/model.skops | model/model.safetensors | model/backbone.safetensors + model/head.safetensors
    transform/preprocess.json   the bundled preprocessing (V2)
    config/model.json           architecture, preprocessing digest, threads, chunk size

`inference_config` carries the class rule, the preprocessing version and digest, the thread count
and chunk size and, for the transfer model, the backbone lineage: asset, manifest digest, revision
(from the manifest's source URL), license, publisher, architecture, weights and config digests and
the timm version. The backbone's manifest is also stored in the lineage document store so that its
digest resolves. The schemas are `interfaces.cases.input_schema("vision_demo")` / `output_schema`.
"""

from __future__ import annotations

import json
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from mlops_factory.canonical import digest_file, digest_json
from mlops_factory.cases.vision_demo import CASE, LABEL_RULE, MODEL_DIRS, MODELS, N_CLASSES, linear, transfer
from mlops_factory.cases.vision_demo import preprocess as pp
from mlops_factory.cases.vision_demo.models import MODEL_FILES
from mlops_factory.cases.vision_demo.pipeline import COMMON_ARTIFACTS, code_digest
from mlops_factory.cases.vision_demo.predictor import INPUT_SCHEMA, OUTPUT_SCHEMA, VisionPredictor, load
from mlops_factory.contracts.manifests import (
    DataManifest,
    FileEntry,
    Hypothesis,
    Resources,
    RunRecord,
    TransformRef,
    TrialInputs,
    TrialSpec,
)
from mlops_factory.contracts.registry import load_document
from mlops_factory.lineage.freeze import ArtifactInput, FreezeInputs, FreezeRefused, FrozenCandidate, freeze
from mlops_factory.objects import object_dir
from mlops_factory.paths import FactoryPaths
from mlops_factory.snapshot import take_snapshot

HYPOTHESES: dict[str, Hypothesis] = {
    "linear-pixels": Hypothesis(
        claim="a multinomial logistic regression on normalised pixels separates the ten classes",
        mechanism="garment classes differ in where the bright pixels lie in the 28x28 frame",
        falsify_if="dev macro-F1 is not above the 0.1 of a constant or uniform guess",
    ),
    "small-cnn": Hypothesis(
        claim="a small CNN trained on the same subset has a higher dev macro-F1 than the linear baseline",
        mechanism="local edge and texture filters are shared across positions of the image",
        falsify_if="dev macro-F1 is not above the linear-pixels baseline on the same subset",
    ),
    "mobilenetv3-transfer": Hypothesis(
        claim="a head on frozen ImageNet MobileNetV3 features beats the linear baseline on the same subset",
        mechanism="pretrained features transfer to upscaled grayscale garments",
        falsify_if="dev macro-F1 is not above the linear-pixels baseline on the same subset",
        expected_failure="ImageNet photos differ from 28x28 grayscale items; the transfer may not help",
    ),
}
LOADER_NAMES: dict[str, str] = {
    "model.skops": "model/model.skops",
    "model.safetensors": "model/model.safetensors",
    "backbone.safetensors": "model/backbone.safetensors",
    "head.safetensors": "model/head.safetensors",
    "preprocess.json": "transform/preprocess.json",
    "model.json": "config/model.json",
}


def model_name(model_id: str) -> str:
    return f"{CASE}-{model_id}"


def _source(root: Path, module: str) -> Path:
    p = root / "src" / "mlops_factory" / "cases" / CASE / f"{module}.py"
    return p if p.is_file() else Path(__file__).with_name(f"{module}.py")


def _train_doc(paths: FactoryPaths, model_dir: str) -> dict[str, Any]:
    p = paths.work / CASE / "model" / model_dir / "train.json"
    if not p.is_file():
        raise FreezeRefused("missing_artifact", f"{p.name} of {model_dir} is missing; run the train stage")
    doc: dict[str, Any] = json.loads(p.read_text())
    if doc.get("model_dir") != model_dir or doc.get("model_id") != MODELS[model_dir]:
        raise FreezeRefused("inconsistent_inputs", f"{p} describes {doc.get('model_dir')}")
    return doc


def contract_digests(root: Path) -> dict[str, str]:
    return {
        k: load_document(root / "contracts" / "cases" / CASE / f"{k}.yaml").content_digest()
        for k in ("business", "data", "experiment")
    }


def _split_manifest(paths: FactoryPaths, doc: dict[str, Any]) -> DataManifest:
    p = paths.data / "manifests" / f"{CASE}-split.manifest.json"
    if not p.is_file():
        raise FreezeRefused("data_integrity", f"{p.name} is missing")
    raw = json.loads(p.read_text())
    used = doc.get("inputs", {}).get("split_manifest")
    if used is not None and digest_json(raw) != used:
        raise FreezeRefused("data_integrity", "the split manifest changed after the pipeline copied it")
    man = DataManifest.model_validate(raw)
    if len(man.parents) != 1:
        raise FreezeRefused("data_integrity", f"{man.asset_id} must have exactly one parent asset")
    return man


def _backbone(paths: FactoryPaths, doc: dict[str, Any], mdir: Path) -> transfer.BackboneAsset:
    recorded = doc.get("backbone") or {}
    try:
        asset = transfer.resolve_backbone(paths, str(recorded.get("backbone_asset", "")))
    except transfer.BackboneError as exc:
        raise FreezeRefused("data_integrity", f"backbone asset: {exc}") from exc
    if asset.lineage() != recorded:
        raise FreezeRefused(
            "data_integrity", "the fetched backbone differs from the one the head was trained on"
        )
    if digest_file(mdir / "backbone.safetensors") != asset.weights_digest:
        raise FreezeRefused("digest_mismatch", "the bundled backbone is not the fetched asset's weights")
    return asset


def _records(
    root: Path,
    doc: dict[str, Any],
    model_id: str,
    config: dict[str, Any],
    source_digest: str,
    split: DataManifest,
    run_id: str,
    mdir: Path,
    names: tuple[str, ...],
    work_rel: str,
    *,
    request_id: str,
    budget_reservation_id: str,
    profile: str,
) -> tuple[TrialSpec, RunRecord]:
    trial = TrialSpec(
        schema_version="factory.trial/v1",
        trial_key=doc["trial_key"],
        request_id=request_id,
        case=CASE,
        hypothesis=HYPOTHESES[model_id],
        baseline_ref=MODELS["baseline"],
        change=f"{model_id} fitted on the lite train subset ({doc['subset']['rows']} images)",
        model_id=model_id,
        config=config,
        seed=int(doc["seed"]),
        device="cpu",
        profile=profile,  # type: ignore[arg-type]
        inputs=TrialInputs(
            contract_digests=contract_digests(root),  # type: ignore[arg-type]
            source_digest=source_digest,
            data_manifest=split.parents[0],
            split_manifest=split.content_digest(),
        ),
        budget_reservation_id=budget_reservation_id,
    )
    outputs = [
        FileEntry(
            path=f"{work_rel}/{name}", digest=digest_file(mdir / name), bytes=(mdir / name).stat().st_size
        )
        for name in (*names, "train.json")
    ]
    run = RunRecord(
        schema_version="factory.run/v1",
        trial_key=doc["trial_key"],
        job_id=f"dvc-{doc['trial_key']}",
        attempt=1,
        state="succeeded",
        device="cpu",
        started_at=datetime.fromisoformat(doc["started_at"]),
        ended_at=datetime.fromisoformat(doc["ended_at"]),
        resources=Resources(**doc["resources"]),
        mlflow_run_id=run_id,
        outputs=outputs,
    )
    return trial, run


def _inference_config(doc: dict[str, Any], model_id: str, spec: dict[str, Any]) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "n_classes": N_CLASSES,
        "label_rule": LABEL_RULE,
        "preprocess_version": str(spec["version"]),
        "preprocess_digest": pp.spec_digest(spec),
        "torch_threads": int(doc["torch_threads"]),
        "chunk_size": int(doc["chunk_size"]),
        "family": str(doc["family"]),
        "subset_rows": int(doc["subset"]["rows"]),
        "subset_rows_digest": str(doc["subset"]["rows_digest"]),
        "augmentation_train": str(doc["augmentation"]["train"]),
    }
    if model_id == "mobilenetv3-transfer":
        cfg.update({k: str(v) for k, v in doc["backbone"].items()})
        cfg.update(
            {
                "image_size": int(spec["image_size"]),
                "resize": int(spec["resize"]),
                "crop": str(spec["crop"]),
                "crop_pct": float(spec["crop_pct"]),
                "interpolation": str(spec["interpolation"]),
                "channel_rule": str(spec["channel_rule"]),
                "timm_version": metadata.version("timm"),
                "backbone_frozen": True,
            }
        )
    return cfg


def freeze_candidate(
    root: Path,
    model: str,
    tracking: Any,
    *,
    request_id: str,
    budget_reservation_id: str,
    profile: str = "lite",
    emit_lineage: bool = True,
) -> FrozenCandidate:
    """Freeze `model` ("baseline" | "cnn" | "mobilenet", or the model ids) of the last train run.

    `tracking` is an `MlflowTracking` (registration needs the run's artifact location)."""
    paths = FactoryPaths(root)
    model_dir = MODEL_DIRS.get(model, model)
    if model_dir not in MODELS:
        raise FreezeRefused("inconsistent_inputs", f"unknown vision model {model!r}")
    model_id = MODELS[model_dir]
    doc = _train_doc(paths, model_dir)
    mdir = paths.work / CASE / "model" / model_dir
    names = (*MODEL_FILES[model_id], *COMMON_ARTIFACTS)
    for name in (*names, "train.json"):
        if not (mdir / name).is_file():
            raise FreezeRefused("missing_artifact", f"{model_dir}/{name} is missing")
    for name in names:
        if digest_file(mdir / name) != doc["artifacts"].get(name):
            raise FreezeRefused("digest_mismatch", f"{model_dir}/{name} changed after training")
    if code_digest(root) != doc.get("code_digest"):
        raise FreezeRefused("source_mismatch", "the train-stage code changed after this model was trained")
    split = _split_manifest(paths, doc)
    backbone = _backbone(paths, doc, mdir) if model_id == "mobilenetv3-transfer" else None

    from mlops_factory.tracking.mlflow_adapter import TAG_TRIAL

    runs = [r for r in tracking.find_runs(TAG_TRIAL, doc["trial_key"]) if r.run_id == doc["mlflow_run_id"]]
    if not runs or runs[0].status != "FINISHED":
        raise FreezeRefused(
            "run_not_tracked", f"no FINISHED tracking run {doc['mlflow_run_id']} for the trial"
        )
    run_id = runs[0].run_id

    spec = json.loads((mdir / "preprocess.json").read_text())
    snap = take_snapshot(root)
    config: dict[str, Any] = {
        "seed": int(doc["seed"]),
        "torch_threads": int(doc["torch_threads"]),
        "subset_size": int(doc["subset"]["size"]),
        "subset_seed": int(doc["subset"]["seed"]),
    }
    config.update({f"hp.{k}": v for k, v in doc["params"].items() if isinstance(v, int | float | str | bool)})
    work_rel = f"work/{CASE}/model/{model_dir}"
    try:  # built (and validated) before anything is registered
        trial, run = _records(
            root,
            doc,
            model_id,
            config,
            snap.digest,
            split,
            run_id,
            mdir,
            names,
            work_rel,
            request_id=request_id,
            budget_reservation_id=budget_reservation_id,
            profile=profile,
        )
    except ValidationError as exc:
        raise FreezeRefused("inconsistent_inputs", f"trial/run record invalid: {exc}") from exc
    artifacts = tuple(
        ArtifactInput(
            f"{work_rel}/{name}",
            LOADER_NAMES[name],
            loader,
            linear.TRUSTED_TYPES if loader == "skops" else (),
        )
        for name, loader in (
            *MODEL_FILES[model_id].items(),
            ("preprocess.json", "json"),
            ("model.json", "json"),
        )
    )
    transforms = [
        TransformRef(
            name=str(spec["version"]).split("/")[0],
            version=str(spec["version"]),
            code_digest=digest_file(_source(root, "preprocess")),
            params_digest=pp.spec_digest(spec),
        )
    ]
    if backbone is not None:
        transforms.append(
            TransformRef(
                name=f"backbone.{backbone.architecture}",
                version=backbone.revision,
                code_digest=digest_file(_source(root, "transfer")),
                params_digest=backbone.weights_digest,
            )
        )
    source = f"{str(tracking.client.get_run(run_id).info.artifact_uri).rstrip('/')}/model"
    mv = tracking.ensure_model_version(
        model_name(model_id), run_id, source, doc["trial_key"], tags={"model_dir": model_dir}
    )
    frozen = freeze(
        paths,
        FreezeInputs(
            trial=trial,
            run=run,
            artifacts=artifacts,
            input_schema=INPUT_SCHEMA,
            output_schema=OUTPUT_SCHEMA,
            inference_config=_inference_config(doc, model_id, spec),
            source=snap.as_dict(),
            transforms=tuple(transforms),
            model_name=mv.name,
            model_version=mv.version,
        ),
        tracking,
        emit_lineage=emit_lineage,
    )
    if backbone is not None:
        from mlops_factory.lineage.docs import DocStore

        DocStore.for_paths(paths).put(backbone.manifest)
    return frozen


def load_frozen(paths: FactoryPaths, digest: str) -> VisionPredictor:
    """Verify a frozen candidate's bundle (R02) and load it as a Predictor."""
    from mlops_factory.lineage.freeze import bundle_object_digest, require_intact

    man = require_intact(paths, digest)
    return load(object_dir(paths.objects, bundle_object_digest(man)), man)
