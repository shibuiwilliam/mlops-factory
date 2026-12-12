"""Freeze one trained anomaly model into a candidate (U01 -> R02 `freeze`).

Inputs come from the train stage's `train.json` (trial key, dev threshold, artifact digests,
timing) and the tracking store (the FINISHED run of that trial key). Before anything is written:
- the artifacts in the work area must still have the digests recorded at training time;
- the code the train stage ran (`pipeline.code_digest`) must be unchanged, and so must the split
  manifest the pipeline copied (otherwise the candidate would not describe how it was produced).
The model is registered as a numeric MLflow version (candidate key = trial key, so a re-send
returns the same version), then `freeze` bundles the model, `preprocess.json` and
`threshold.json`, with the threshold, the alert-rate cap (a proposal pending the business owner)
and the score direction in `inference_config`.

The source snapshot is taken at freeze time, after `dvc repro` wrote `dvc.lock`, so the
candidate's `dvc_lock` digest is the lock that pins these outputs.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from mlops_factory.canonical import digest_file, digest_json
from mlops_factory.cases.anomaly_demo import ALERT_RULE, CASE, MODEL_DIRS, MODELS, SCORE_DIRECTION, iforest
from mlops_factory.cases.anomaly_demo import features as ft
from mlops_factory.cases.anomaly_demo.models import MODEL_FILES
from mlops_factory.cases.anomaly_demo.pipeline import ARTIFACTS, code_digest
from mlops_factory.cases.anomaly_demo.predictor import INPUT_SCHEMA, OUTPUT_SCHEMA, AnomalyPredictor, load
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
    "robust-distance": Hypothesis(
        claim="readings far from the train-normal median (robust z distance) include more failures",
        mechanism="failures in AI4I follow extreme torque, tool wear, speed and temperature gaps",
        falsify_if="dev average precision is not above the dev failure rate",
    ),
    "iforest": Hypothesis(
        claim="an isolation forest on train normals ranks dev failures above the robust distance",
        mechanism="axis-parallel random splits isolate rare combinations of readings",
        falsify_if="dev average precision is not above the robust-distance baseline",
    ),
}


def _features_source(root: Path) -> Path:
    p = root / "src" / "mlops_factory" / "cases" / CASE / "features.py"
    return p if p.is_file() else Path(ft.__file__)


def model_name(model_id: str) -> str:
    return f"{CASE}-{model_id}"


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
        change=f"{model_id} fitted on the normal train rows ({ft.PREPROCESS_VERSION})",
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
    """Freeze `model` ("baseline" | "iforest", or the model ids) of the last train stage run.

    `tracking` is an `MlflowTracking` (registration needs the run's artifact location)."""
    paths = FactoryPaths(root)
    model_dir = MODEL_DIRS.get(model, model)
    if model_dir not in MODELS:
        raise FreezeRefused("inconsistent_inputs", f"unknown anomaly model {model!r}")
    model_id = MODELS[model_dir]
    doc = _train_doc(paths, model_dir)
    mdir = paths.work / CASE / "model" / model_dir
    model_file, loader = MODEL_FILES[model_id]
    names = (model_file, *ARTIFACTS)
    for name in (*names, "train.json"):
        if not (mdir / name).is_file():
            raise FreezeRefused("missing_artifact", f"{model_dir}/{name} is missing")
    for name in names:
        if digest_file(mdir / name) != doc["artifacts"].get(name):
            raise FreezeRefused("digest_mismatch", f"{model_dir}/{name} changed after training")
    if code_digest(root) != doc.get("code_digest"):
        raise FreezeRefused("source_mismatch", "the train-stage code changed after this model was trained")
    split = _split_manifest(paths, doc)

    from mlops_factory.tracking.mlflow_adapter import TAG_TRIAL

    runs = [r for r in tracking.find_runs(TAG_TRIAL, doc["trial_key"]) if r.run_id == doc["mlflow_run_id"]]
    if not runs or runs[0].status != "FINISHED":
        raise FreezeRefused(
            "run_not_tracked", f"no FINISHED tracking run {doc['mlflow_run_id']} for the trial"
        )
    run_id = runs[0].run_id

    snap = take_snapshot(root)
    thr = doc["threshold"]
    config: dict[str, Any] = {"seed": int(doc["seed"]), "alert_rate_cap": float(thr["alert_rate_cap"])}
    config.update({k: v for k, v in doc["params"].items() if isinstance(v, int | float | str | bool)})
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
    artifacts = (
        ArtifactInput(
            f"{work_rel}/{model_file}",
            f"model/{model_file}",
            loader,
            iforest.TRUSTED_TYPES if loader == "skops" else (),
        ),
        ArtifactInput(f"{work_rel}/preprocess.json", "transform/preprocess.json", "json"),
        ArtifactInput(f"{work_rel}/threshold.json", "config/threshold.json", "json"),
    )
    inference_config: dict[str, Any] = {
        "threshold": float(thr["threshold"]),
        "alert_rate_cap": float(thr["alert_rate_cap"]),
        "alert_rate_cap_status": str(thr.get("alert_rate_cap_status", "proposal_pending_business_owner")),
        "dev_alert_rate": float(thr["dev_alert_rate"]),
        "score_direction": SCORE_DIRECTION,
        "alert_rule": ALERT_RULE,
        "preprocess_version": ft.PREPROCESS_VERSION,
    }
    transforms = (
        TransformRef(
            name="anomaly-features",
            version=ft.PREPROCESS_VERSION,
            code_digest=digest_file(_features_source(root)),
            params_digest=ft.spec_digest(),
        ),
    )
    source = f"{str(tracking.client.get_run(run_id).info.artifact_uri).rstrip('/')}/model"
    mv = tracking.ensure_model_version(
        model_name(model_id), run_id, source, doc["trial_key"], tags={"model_dir": model_dir}
    )
    return freeze(
        paths,
        FreezeInputs(
            trial=trial,
            run=run,
            artifacts=artifacts,
            input_schema=INPUT_SCHEMA,
            output_schema=OUTPUT_SCHEMA,
            inference_config=inference_config,
            source=snap.as_dict(),
            transforms=transforms,
            model_name=mv.name,
            model_version=mv.version,
        ),
        tracking,
        emit_lineage=emit_lineage,
    )


def load_frozen(paths: FactoryPaths, digest: str) -> AnomalyPredictor:
    """Verify a frozen candidate's bundle (R02) and load it as a Predictor."""
    from mlops_factory.lineage.freeze import bundle_object_digest, require_intact

    man = require_intact(paths, digest)
    return load(object_dir(paths.objects, bundle_object_digest(man)), man)
