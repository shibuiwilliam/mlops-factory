"""Freeze one trained fraud model into a candidate (U02 -> R02 `freeze`).

Inputs come from the train stage's `train.json` (trial key, dev threshold and daily review cap,
artifact digests, timing) and the tracking store (the FINISHED run of that trial key). Before
anything is written:
- the artifacts in the work area must still have the digests recorded at training time;
- the code the train stage ran (`pipeline.code_digest`) must be unchanged, and so must the split
  manifest the pipeline copied.
The model is registered as a numeric MLflow version (candidate key = trial key, so a re-send returns
the same version), then `freeze` bundles the model, `preprocess.json` and `threshold.json`. The
`inference_config` read by the evaluator (`interfaces/cases.py`) carries `threshold`,
`daily_review_cap` and `score_direction`, plus the status of every proposed value (the review cap
and the loss assumption are pending the business owner).

M02: the XGBoost / LightGBM boosters are frozen as candidate.v2 only (`freeze_candidate` needs a
`PipelineProvenance`, which the J04 workflow produces; none is invented here). The candidate records the
inference backend exactly as the backend itself reports it after loading the staged model file
(`booster_backend_info`: kind, library, version, format), and no evaluation of any kind: a frozen booster is
unevaluated (no evaluation report, permit or acceptance record refers to it) until a human decides the
thresholds and acceptance runs. The M5 models are still frozen as candidate.v1, unchanged.
"""

from __future__ import annotations

import json
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from mlops_factory.backends.registry import BackendError, BackendInfo
from mlops_factory.canonical import canonical_bytes, digest_file, digest_json
from mlops_factory.cases.fraud_demo import (
    CASE,
    MODELS,
    POLICY,
    REVIEW_RULE,
    STAGE_MODEL_DIRS,
    STAGE_MODELS,
    models,
)
from mlops_factory.cases.fraud_demo import features as ft
from mlops_factory.cases.fraud_demo.pipeline import ARTIFACTS, TrainError, code_digest, human_decisions
from mlops_factory.cases.fraud_demo.predictor import INPUT_SCHEMA, OUTPUT_SCHEMA, FraudPredictor, load
from mlops_factory.contracts.manifests import (
    CandidateTuningRef,
    DataManifest,
    FileEntry,
    Hypothesis,
    InferenceBackend,
    PipelineProvenance,
    Resources,
    RunRecord,
    TransformRef,
    TrialInputs,
    TrialSpec,
)
from mlops_factory.contracts.registry import load_document
from mlops_factory.interfaces.cases import FRAUD_SCORE_DIRECTION
from mlops_factory.interfaces.predictor import PredictorLoadError
from mlops_factory.lineage.freeze import (
    ArtifactInput,
    FreezeInputs,
    FreezeRefused,
    FrozenCandidate,
    V2Inputs,
    check_v2_inputs,
    freeze,
)
from mlops_factory.objects import object_dir
from mlops_factory.paths import FactoryPaths
from mlops_factory.snapshot import take_snapshot

HYPOTHESES: dict[str, Hypothesis] = {
    "amount-rule": Hypothesis(
        claim="reviewing the largest amounts of each day finds part of the fraud (the current method)",
        mechanism="account takeovers inflate amounts 2-5x",
        falsify_if="dev average precision is not above the dev fraud rate",
    ),
    "logreg-weighted": Hypothesis(
        claim="a class-weighted linear model on as-of customer/terminal history ranks fraud above the amount"
        " rule",
        mechanism="compromised terminals and card tests show in observed terminal fraud rates and bursts",
        falsify_if="dev average precision is not above the amount-rule baseline",
    ),
    "hgb-weighted": Hypothesis(
        claim="class-weighted gradient-boosted trees on the same features rank fraud above the amount rule",
        mechanism="trees combine the amount ratio, bursts and terminal history non-linearly",
        falsify_if="dev average precision is not above the amount-rule baseline",
    ),
    "xgboost": Hypothesis(
        claim="class-weighted XGBoost trees on the same as-of features rank fraud above the amount rule",
        mechanism="gradient-boosted trees combine the amount ratio, bursts and terminal history non-linearly",
        falsify_if="dev average precision is not above the amount-rule baseline",
    ),
    "lightgbm": Hypothesis(
        claim="class-weighted LightGBM trees on the same as-of features rank fraud above the amount rule",
        mechanism="gradient-boosted trees combine the amount ratio, bursts and terminal history non-linearly",
        falsify_if="dev average precision is not above the amount-rule baseline",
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
    if doc.get("model_dir") != model_dir or doc.get("model_id") != STAGE_MODELS[model_dir]:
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
        change=f"{model_id} on as-of history features ({ft.PREPROCESS_VERSION}), labels known at the cutoff",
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


def check_decisions(root: Path, doc: dict[str, Any]) -> None:
    """The statuses frozen into the candidate are the ones the protected contracts give *now*
    (`pipeline.human_decisions`), never a status written by the trained run or by params."""
    thr = doc["threshold"]
    try:
        d = human_decisions(
            root, {"review_share": thr["review_share"], "missed_fraud_cost": thr["missed_fraud_cost"]}
        )
    except TrainError as exc:
        raise FreezeRefused("inconsistent_inputs", str(exc)) from exc
    want = {
        "review_cap_status": d.review_cap_status,
        "threshold_status": d.threshold_status,
        "missed_fraud_cost_status": d.missed_fraud_cost_status,
    }
    got = {k: thr.get(k) for k in want}
    if got != want:
        raise FreezeRefused(
            "inconsistent_inputs",
            f"threshold.json statuses {got} differ from the contracts {want}; train again",
        )


def inference_config(doc: dict[str, Any]) -> dict[str, Any]:
    thr = doc["threshold"]
    return {
        "threshold": float(thr["threshold"]),
        "daily_review_cap": int(thr["daily_review_cap"]),
        "score_direction": FRAUD_SCORE_DIRECTION,
        "policy": POLICY,
        "review_rule": REVIEW_RULE,
        "review_share": float(thr["review_share"]),
        "review_cap_status": str(thr["review_cap_status"]),
        "threshold_status": str(thr["threshold_status"]),
        "dev_max_daily_reviews": int(thr["dev_max_daily_reviews"]),
        "missed_fraud_cost": float(thr["missed_fraud_cost"]),
        "missed_fraud_cost_status": str(thr["missed_fraud_cost_status"]),
        "history_days": ft.HISTORY_DAYS,
        "preprocess_version": ft.PREPROCESS_VERSION,
    }


def check_provenance(root: Path, pipeline: PipelineProvenance) -> None:
    """Refuse a provenance object that does not describe this project's pipeline right now.

    `code_digest` is recomputed over the code the pipeline spec declares (`pipeline_code_digest`) and every
    stage cache key over that stage's code, params and inputs (`stage_cache_key_from_files`), with the same
    functions the workflow uses. A forged or stale value, an unknown stage, or a missing `train` key is a
    `FreezeRefused("provenance_mismatch")`. The workflow id and engine are the workflow's own claim and are
    not checkable here (J04)."""
    from mlops_factory.contracts.pipeline_spec import (
        PipelineSpecError,
        digest_path,
        pipeline_code_digest,
        stage_cache_key_from_files,
    )
    from mlops_factory.orchestration.spec import load_params_doc, load_spec, normalise_params

    try:
        spec = load_spec(root, CASE)
        params_doc = load_params_doc(root, CASE)
        paths = sorted({p for st in spec.stages for p in spec.code_paths(st.name)})
        code = pipeline_code_digest(spec, {p: digest_path(root, p) for p in paths})
        names = {st.name for st in spec.stages}
        unknown = sorted(set(pipeline.stage_cache_keys) - names)
        expected = {
            name: stage_cache_key_from_files(spec, name, root, normalise_params(spec, name, params_doc))
            for name in pipeline.stage_cache_keys
            if name in names
        }
    except (PipelineSpecError, OSError, ValueError, KeyError) as exc:
        raise FreezeRefused(
            "provenance_mismatch", f"cannot recompute the pipeline provenance: {exc}"
        ) from exc
    problems: list[str] = []
    if unknown:
        problems.append(f"stages {unknown} are not stages of the {CASE} pipeline")
    if "train" not in pipeline.stage_cache_keys:
        problems.append("the `train` stage (it produced the model) has no cache key")
    if pipeline.code_digest != code:
        problems.append("code_digest is not the digest of the pipeline's code in this project")
    problems.extend(
        f"stage_cache_keys[{name}] is not the cache key of that stage in this project"
        for name, key in pipeline.stage_cache_keys.items()
        if name in expected and key != expected[name]
    )
    if problems:
        raise FreezeRefused("provenance_mismatch", "; ".join(problems))


def booster_backend_info(model_id: str, model_file: Path, digest: str) -> BackendInfo:
    """The `.info` of the backend that serves a booster file: the registry creates it, it loads the file from
    a minimal bundle (the loader the Predictor uses: format check, digest, torch-free process) and its own
    `info` is returned. The candidate records this, never a hand-written version. Raises `FreezeRefused`."""
    import importlib

    from mlops_factory.backends.registry import create_backend

    kind = model_id  # the backend kinds are named after the libraries: xgboost, lightgbm
    file_name = models.MODEL_FILES[model_id][0]
    fmt = "ubjson" if kind == "xgboost" else "lightgbm_text"
    try:
        importlib.import_module(f"mlops_factory.backends.{kind}_backend")  # installs the kind's factory
        with tempfile.TemporaryDirectory(prefix="fraud-backend-") as tmp:
            bundle = Path(tmp)
            (bundle / "artifacts" / "model").mkdir(parents=True)
            (bundle / "artifacts" / "model" / file_name).write_bytes(model_file.read_bytes())
            (bundle / "candidate.json").write_bytes(
                canonical_bytes(
                    {"model_id": model_id, "artifacts": [{"path": f"model/{file_name}", "digest": digest}]}
                )
            )
            # the request names the kind and format; library and version are what the backend reports
            request = InferenceBackend(kind=kind, library=kind, version="0", format=fmt)  # type: ignore[arg-type]
            backend = create_backend(kind, request)
            backend.load(bundle, threads=1)
            info = backend.info
    except (BackendError, PredictorLoadError, OSError) as exc:
        raise FreezeRefused(
            "backend_unavailable", f"the {kind} backend cannot load {file_name}: {exc}"
        ) from exc
    if info.kind != kind or info.format != fmt:
        raise FreezeRefused("backend_mismatch", f"{kind} backend reported {info.kind}/{info.format}")
    return info


def freeze_candidate(
    root: Path,
    model: str,
    tracking: Any,
    *,
    request_id: str,
    budget_reservation_id: str,
    profile: str = "lite",
    emit_lineage: bool = True,
    pipeline: PipelineProvenance | None = None,
    tuning: CandidateTuningRef | None = None,
) -> FrozenCandidate:
    """Freeze `model` ("baseline" | "logreg" | "hgb", or the model ids) of the last train stage run as a
    candidate.v1; "xgboost" | "lightgbm" as a candidate.v2 (M02), which needs `pipeline`, the provenance
    of the workflow that produced the run (refused as `provenance_missing` without it). `pipeline` and
    `tuning` are refused for the v1 models, which have none.

    `tracking` is an `MlflowTracking` (registration needs the run's artifact location)."""
    paths = FactoryPaths(root)
    model_dir = STAGE_MODEL_DIRS.get(model, model)
    if model_dir not in STAGE_MODELS:
        raise FreezeRefused("inconsistent_inputs", f"unknown fraud model {model!r}")
    model_id = STAGE_MODELS[model_dir]
    booster = model_id in models.BOOSTERS
    if booster and pipeline is None:  # before anything is registered or written
        raise FreezeRefused(
            "provenance_missing",
            f"{model_id} is frozen as candidate.v2, which records the producing workflow's pipeline "
            "provenance (workflow id, stage cache keys, code digest); none was given",
        )
    if booster:
        assert pipeline is not None
        if tuning is not None:  # refused before anything is read (see `check_v2_inputs`)
            raise FreezeRefused(
                "tuning_not_available_until_n02",
                "a candidate.v2 cannot reference a study and trial yet: the reference cannot be verified",
            )
        check_provenance(root, pipeline)
    if not booster and (pipeline is not None or tuning is not None):
        raise FreezeRefused(
            "inconsistent_inputs", f"{model_id} is frozen as candidate.v1, which has no pipeline provenance"
        )
    doc = _train_doc(paths, model_dir)
    mdir = paths.work / CASE / "model" / model_dir
    model_file, loader = models.MODEL_FILES[model_id]
    names = (model_file, *ARTIFACTS)
    for name in (*names, "train.json"):
        if not (mdir / name).is_file():
            raise FreezeRefused("missing_artifact", f"{model_dir}/{name} is missing")
    for name in names:
        if digest_file(mdir / name) != doc["artifacts"].get(name):
            raise FreezeRefused("digest_mismatch", f"{model_dir}/{name} changed after training")
    if code_digest(root) != doc.get("code_digest"):
        raise FreezeRefused("source_mismatch", "the train-stage code changed after this model was trained")
    check_decisions(root, doc)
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
    config: dict[str, Any] = {
        "seed": int(doc["seed"]),
        "review_share": float(thr["review_share"]),
        "daily_review_cap": int(thr["daily_review_cap"]),
        "missed_fraud_cost": float(thr["missed_fraud_cost"]),
    }
    # hyperparameters as `hp.<name>` (config keys are lower-case identifiers; LogisticRegression has `C`)
    config.update(
        {f"hp.{k.lower()}": v for k, v in doc["params"].items() if isinstance(v, int | float | str | bool)}
    )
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
            f"{work_rel}/{model_file}", f"model/{model_file}", loader, models.TRUSTED_TYPES[model_id]
        ),
        ArtifactInput(f"{work_rel}/preprocess.json", "transform/preprocess.json", "json"),
        ArtifactInput(f"{work_rel}/threshold.json", "config/threshold.json", "json"),
    )
    transforms = (
        TransformRef(
            name="fraud-features",
            version=ft.PREPROCESS_VERSION,
            code_digest=digest_file(_features_source(root)),
            params_digest=ft.spec_digest(),
        ),
    )
    source = f"{str(tracking.client.get_run(run_id).info.artifact_uri).rstrip('/')}/model"
    v2: V2Inputs | None = None
    if booster:
        backend = booster_backend_info(model_id, mdir / model_file, doc["artifacts"][model_file])
        v2 = V2Inputs(backend=backend, pipeline=pipeline, tuning=tuning)
        # refused here, before the model is registered (a registry entry is a side effect freeze cannot undo)
        check_v2_inputs(v2, [a.loader for a in artifacts])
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
            inference_config=inference_config(doc),
            source=snap.as_dict(),
            transforms=transforms,
            model_name=mv.name,
            model_version=mv.version,
            v2=v2,
        ),
        tracking,
        emit_lineage=emit_lineage,
    )


def load_frozen(paths: FactoryPaths, digest: str) -> FraudPredictor:
    """Verify a frozen candidate's bundle (R02) and load it as a Predictor."""
    from mlops_factory.lineage.freeze import bundle_object_digest, require_intact_any

    man = require_intact_any(paths, digest)
    return load(object_dir(paths.objects, bundle_object_digest(man)), man)
