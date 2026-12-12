"""Freeze one trained recommendation model into a candidate (U04 -> R02 `freeze`).

Inputs come from the train stage's `train.json` (trial key, catalog, artifact digests, timing)
and the tracking store (the FINISHED run of that trial key). Before anything is written:
- the artifacts in the work area must still have the digests recorded at training time;
- the code the train stage ran (`pipeline.code_digest`) must be unchanged, and so must the split
  manifest the pipeline copied.
The model is registered as a numeric MLflow version (candidate key = trial key), then `freeze`
bundles `model/model.npz`, `transform/preprocess.json` and `config/ranking.json`, with
`catalog_size` (int) and `catalog_digest` (str) in `inference_config` (read by the evaluator). The
`recommendation-history` transform records the digest of every module the Predictor executes
(`predictor.predictor_code_digest`); the Predictor refuses to load under other code.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from mlops_factory.canonical import digest_file, digest_json
from mlops_factory.cases.recommendation_demo import CASE, MODEL_DIRS, MODELS, models
from mlops_factory.cases.recommendation_demo.models import LOADER, MODEL_FILE, PREPROCESS_VERSION, TIE_BREAK
from mlops_factory.cases.recommendation_demo.pipeline import ARTIFACTS, code_digest
from mlops_factory.cases.recommendation_demo.predictor import (
    INPUT_SCHEMA,
    OUTPUT_SCHEMA,
    TRANSFORM_NAME,
    RecommendationPredictor,
    load,
    predictor_code_digest,
)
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
from mlops_factory.interfaces.cases import RECO_DEFAULT_K, RECO_MAX_K
from mlops_factory.lineage.freeze import ArtifactInput, FreezeInputs, FreezeRefused, FrozenCandidate, freeze
from mlops_factory.objects import object_dir
from mlops_factory.paths import FactoryPaths
from mlops_factory.snapshot import take_snapshot

HYPOTHESES: dict[str, Hypothesis] = {
    "popularity": Hypothesis(
        claim="the most frequent train baskets' items are a fair first guess of the next basket",
        mechanism="a few items dominate the purchases of the UCI Online Retail customers",
        falsify_if="dev Recall@10 of popularity is not above zero for known customers",
    ),
    "item-cosine": Hypothesis(
        claim="items bought together with a customer's past items rank the next basket above popularity",
        mechanism="wholesale customers re-order items and their co-purchased items",
        falsify_if="dev Recall@10 is not above the popularity baseline",
    ),
    "svd-32": Hypothesis(
        claim="a 32-dimensional factorisation of customer x item purchases ranks above popularity",
        mechanism="low-rank structure groups items bought by similar customers",
        falsify_if="dev Recall@10 is not above the popularity baseline",
    ),
}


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
    """Freeze `model` ("baseline" | "item-cosine" | "svd-32", or the model ids) of the last train run."""
    paths = FactoryPaths(root)
    model_dir = MODEL_DIRS.get(model, model)
    if model_dir not in MODELS:
        raise FreezeRefused("inconsistent_inputs", f"unknown recommendation model {model!r}")
    model_id = MODELS[model_dir]
    doc = _train_doc(paths, model_dir)
    mdir = paths.work / CASE / "model" / model_dir
    names = (MODEL_FILE, *ARTIFACTS)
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
    fit = doc["fit"]
    config: dict[str, Any] = {"seed": int(doc["seed"]), "k": int(doc["k"])}
    config.update({k: v for k, v in doc["params"].items() if isinstance(v, int | float | str | bool)})
    work_rel = f"work/{CASE}/model/{model_dir}"
    try:  # built (and validated) before anything is registered
        trial = TrialSpec(
            schema_version="factory.trial/v1",
            trial_key=doc["trial_key"],
            request_id=request_id,
            case=CASE,
            hypothesis=HYPOTHESES[model_id],
            baseline_ref=MODELS["baseline"],
            change=f"{model_id} over the full train catalog ({PREPROCESS_VERSION})",
            model_id=model_id,
            config=config,
            seed=int(doc["seed"]),
            device="cpu",
            profile=profile,  # type: ignore[arg-type]
            inputs=TrialInputs(
                contract_digests=contract_digests(root),  # type: ignore[arg-type]
                source_digest=snap.digest,
                data_manifest=split.parents[0],
                split_manifest=split.content_digest(),
            ),
            budget_reservation_id=budget_reservation_id,
        )
        outputs = [
            FileEntry(path=f"{work_rel}/{n}", digest=digest_file(mdir / n), bytes=(mdir / n).stat().st_size)
            for n in (*names, "train.json")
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
    except ValidationError as exc:
        raise FreezeRefused("inconsistent_inputs", f"trial/run record invalid: {exc}") from exc
    artifacts = (
        ArtifactInput(f"{work_rel}/{MODEL_FILE}", f"model/{MODEL_FILE}", LOADER),
        ArtifactInput(f"{work_rel}/preprocess.json", "transform/preprocess.json", "json"),
        ArtifactInput(f"{work_rel}/ranking.json", "config/ranking.json", "json"),
    )
    inference_config: dict[str, Any] = {
        "catalog_size": int(fit["catalog_size"]),
        "catalog_digest": str(fit["catalog_digest"]),
        "default_k": RECO_DEFAULT_K,
        "max_k": RECO_MAX_K,
        "tie_break": TIE_BREAK,
        "repeat_weight": models.REPEAT_WEIGHT,
        "preprocess_version": PREPROCESS_VERSION,
        "subset_profile": str(fit["subset"]["profile"]),
        "subset_customers": int(fit["subset"]["customers"]),
    }
    transforms = (
        TransformRef(
            name=TRANSFORM_NAME,
            version=PREPROCESS_VERSION,
            code_digest=predictor_code_digest(),  # every module the Predictor executes
            params_digest=models.preprocess_digest(),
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


def load_frozen(paths: FactoryPaths, digest: str) -> RecommendationPredictor:
    """Verify a frozen candidate's bundle (R02) and load it as a Predictor."""
    from mlops_factory.lineage.freeze import bundle_object_digest, require_intact

    man = require_intact(paths, digest)
    return load(object_dir(paths.objects, bundle_object_digest(man)), man)
