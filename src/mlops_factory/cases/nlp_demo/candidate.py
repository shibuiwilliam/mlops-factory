"""Freeze one trained NLP model into a candidate (U06 -> R02 `freeze`).

Inputs come from the train stage's `train.json` (trial key, dev threshold, artifact digests,
encoder identity, timing) and the tracking store (the FINISHED run of that trial key). Before
anything is written:
- every file of the model directory (for MiniLM also `encoder.json` and the encoder copy) must still
  have the digest recorded at training time;
- the code the train stage ran (`pipeline.code_digest`) must be unchanged, and so must the split
  manifest the pipeline copied.
The model is registered as a numeric MLflow version (candidate key = trial key), then `freeze`
bundles `model/model.skops`, `transform/preprocess.json`, `config/threshold.json` and, for MiniLM,
`transform/encoder.json` with the encoder files under `model/encoder/` (the bundle is self-contained:
the Predictor needs nothing outside it). `inference_config` holds the frozen threshold, its rule and
score direction, the ham false-positive cap with its status (an unapproved proposal), and for MiniLM
the encoder revision, weight digest, token limit and dev truncation rate.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from mlops_factory.canonical import digest_file, digest_json
from mlops_factory.cases.nlp_demo import CASE, LABEL_RULE, MODEL_DIRS, MODELS, SCORE_DIRECTION
from mlops_factory.cases.nlp_demo import text as tx
from mlops_factory.cases.nlp_demo.encoder import ENCODER_VERSION
from mlops_factory.cases.nlp_demo.models import MODEL_FILE, TRUSTED
from mlops_factory.cases.nlp_demo.pipeline import ENCODER_DIR, ENCODER_DOC, code_digest
from mlops_factory.cases.nlp_demo.predictor import (
    ENCODER_ARTIFACT,
    ENCODER_PREFIX,
    INPUT_SCHEMA,
    MODEL_ARTIFACT,
    OUTPUT_SCHEMA,
    PREPROCESS_ARTIFACT,
    THRESHOLD_ARTIFACT,
    NlpPredictor,
    load,
)
from mlops_factory.cases.nlp_demo.threshold import CapStatusError, cap_status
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
    "tfidf-logreg": Hypothesis(
        claim="word and bigram TF-IDF with a linear classifier ranks dev spam above ham",
        mechanism="spam uses recurring words (prize, claim, call), long digit runs and URLs",
        falsify_if="dev spam average precision is not above the dev spam rate",
    ),
    "minilm-logreg": Hypothesis(
        claim="a linear head on frozen MiniLM sentence embeddings ranks dev spam above the TF-IDF baseline",
        mechanism="pretrained sentence embeddings group paraphrases that share no words",
        falsify_if="dev spam average precision is not above the TF-IDF baseline",
        expected_failure="short, word-driven spam may already be separated by TF-IDF; truncation drops tails",
    ),
}


def model_name(model_id: str) -> str:
    return f"{CASE}-{model_id}"


def _text_source(root: Path) -> Path:
    p = root / "src" / "mlops_factory" / "cases" / CASE / "text.py"
    return p if p.is_file() else Path(tx.__file__)


def _encoder_source(root: Path) -> Path:
    from mlops_factory.cases.nlp_demo import encoder

    p = root / "src" / "mlops_factory" / "cases" / CASE / "encoder.py"
    return p if p.is_file() else Path(encoder.__file__)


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


def _bundle_name(name: str) -> tuple[str, str]:
    """Work file (relative to the model dir) -> (bundle path, loader)."""
    if name == MODEL_FILE:
        return MODEL_ARTIFACT, "skops"
    if name == "preprocess.json":
        return PREPROCESS_ARTIFACT, "json"
    if name == "threshold.json":
        return THRESHOLD_ARTIFACT, "json"
    if name == ENCODER_DOC:
        return ENCODER_ARTIFACT, "json"
    if name.startswith(ENCODER_DIR + "/"):
        rel = name.removeprefix(ENCODER_DIR + "/")
        return ENCODER_PREFIX + rel, "safetensors" if rel.endswith(".safetensors") else "json"
    raise FreezeRefused("inconsistent_inputs", f"unexpected model file {name}")


def _inference_config(doc: dict[str, Any]) -> dict[str, Any]:
    thr = doc["threshold"]
    cfg: dict[str, Any] = {
        "threshold": float(thr["threshold"]),
        "score_direction": SCORE_DIRECTION,
        "label_rule": LABEL_RULE,
        "ham_fpr_cap": float(thr["ham_fpr_cap"]),
        "ham_fpr_cap_status": str(thr["ham_fpr_cap_status"]),
        "dev_ham_false_positive_rate": float(thr["dev_ham_false_positive_rate"]),
        "preprocess_version": tx.TEXT_VERSION,
    }
    enc = doc.get("encoder")
    if enc is not None:
        ident = enc["identity"]
        cfg.update(
            {
                "encoder_version": ENCODER_VERSION,
                "encoder_asset": str(ident["asset_id"]),
                "encoder_revision": ident["revision"],
                "encoder_source_url": str(ident["source_url"]),
                "encoder_weights_digest": str(ident["weights_digest"]),
                "max_seq_length": int(ident["max_seq_length"]),
                "dev_truncation_rate": enc["dev"]["truncation_rate"],
                "train_truncation_rate": enc["train"]["truncation_rate"],
            }
        )
    return cfg


def _records(
    root: Path,
    doc: dict[str, Any],
    model_id: str,
    config: dict[str, Any],
    source_digest: str,
    split: DataManifest,
    run_id: str,
    mdir: Path,
    names: list[str],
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
        baseline_ref=MODELS["tfidf"],
        change=f"{model_id} on the lite group-preserving train subset ({tx.TEXT_VERSION})",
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
    """Freeze `model` ("tfidf" | "minilm", or the model ids) of the last train stage run.

    `tracking` is an `MlflowTracking` (registration needs the run's artifact location)."""
    paths = FactoryPaths(root)
    model_dir = MODEL_DIRS.get(model, model)
    if model_dir not in MODELS:
        raise FreezeRefused("inconsistent_inputs", f"unknown nlp model {model!r}")
    model_id = MODELS[model_dir]
    doc = _train_doc(paths, model_dir)
    mdir = paths.work / CASE / "model" / model_dir
    names = sorted(doc.get("artifacts", {}))
    if MODEL_FILE not in names:
        raise FreezeRefused("inconsistent_inputs", f"{model_dir}/train.json records no {MODEL_FILE}")
    for name in (*names, "train.json"):
        if not (mdir / name).is_file():
            raise FreezeRefused("missing_artifact", f"{model_dir}/{name} is missing")
    for name in names:
        if digest_file(mdir / name) != doc["artifacts"][name]:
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
    # the cap's status is derived again from the protected contract: an edited train.json (the work
    # area is agent-writable) or a decision made or revoked after training is refused (review fix)
    try:
        derived = cap_status(root, float(doc["threshold"]["ham_fpr_cap"]))
    except CapStatusError as exc:
        raise FreezeRefused("inconsistent_inputs", str(exc)) from exc
    recorded = (doc["threshold"].get("ham_fpr_cap_status"), runs[0].params.get("ham_fpr_cap_status"))
    if recorded != (derived, derived):
        raise FreezeRefused(
            "inconsistent_inputs",
            f"the ham_fpr_cap status recorded at training is not the contract's ({derived}); retrain",
        )

    snap = take_snapshot(root)
    inference_config = _inference_config(doc)
    config: dict[str, Any] = {"seed": int(doc["seed"]), "ham_fpr_cap": float(doc["threshold"]["ham_fpr_cap"])}
    config.update({k: v for k, v in doc["params"].items() if isinstance(v, int | float | str | bool)})
    config["max_train_rows"] = int(doc["fit"]["max_train_rows"])
    if doc.get("encoder") is not None:
        config["encoder_identity"] = str(doc["encoder"]["identity_digest"])
    work_rel = f"work/{CASE}/model/{model_dir}"
    try:  # built (and validated) before anything is registered
        trial, run = _records(
            root,
            doc,
            model_id,
            {k.lower(): v for k, v in config.items()},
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
    artifacts = []
    for name in names:
        bundle, loader = _bundle_name(name)
        trusted = TRUSTED[model_id] if loader == "skops" else ()
        artifacts.append(ArtifactInput(f"{work_rel}/{name}", bundle, loader, trusted))
    transforms = [
        TransformRef(
            name="nlp-text",
            version=tx.TEXT_VERSION,
            code_digest=digest_file(_text_source(root)),
            params_digest=tx.spec_digest(model_id),
        )
    ]
    if doc.get("encoder") is not None:
        transforms.append(
            TransformRef(
                name="minilm-encoder",
                version=str(doc["encoder"]["identity"]["revision"] or ENCODER_VERSION),
                code_digest=digest_file(_encoder_source(root)),
                params_digest=str(doc["encoder"]["identity_digest"]),
            )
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
            artifacts=tuple(artifacts),
            input_schema=INPUT_SCHEMA,
            output_schema=OUTPUT_SCHEMA,
            inference_config=inference_config,
            source=snap.as_dict(),
            transforms=tuple(transforms),
            model_name=mv.name,
            model_version=mv.version,
        ),
        tracking,
        emit_lineage=emit_lineage,
    )


def load_frozen(paths: FactoryPaths, digest: str) -> NlpPredictor:
    """Verify a frozen candidate's bundle (R02) and load it as a Predictor."""
    from mlops_factory.lineage.freeze import bundle_object_digest, require_intact

    man = require_intact(paths, digest)
    return load(object_dir(paths.objects, bundle_object_digest(man)), man)
