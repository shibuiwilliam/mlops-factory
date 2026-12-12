"""Freeze one trained forecast model into a candidate (U03 -> R02 `freeze`).

Inputs come from the train stage's `train.json` (trial key, artifact digests, timing) and the tracking
store (the FINISHED run of that trial key). Before anything is written:
- the artifacts in the work area must still have the digests recorded at training time;
- the code the train stage ran (`pipeline.code_digest`) must be unchanged, and so must the split
  manifest the pipeline copied (otherwise the candidate would not describe how it was produced).
The model is registered as a numeric MLflow version (candidate key = trial key, so a re-send returns
the same version), then `freeze` bundles the model files (`model.json`, or `model.skops` and
`fallback.json`) and `preprocess.json`, with the horizon, the history window, the fallback rule and the
dev MAE in `inference_config`. The input/output schemas are `interfaces/cases.py`'s.

M03: the XGBoost / LightGBM boosters are frozen as candidate.v2 only (`freeze_candidate` needs a
`PipelineProvenance`: the one `lineage.freeze.pipeline_provenance(root, "forecast_demo")` reads from the last
succeeded workflow's stage cache records and ledger events; none is invented here). The candidate records the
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
from mlops_factory.cases.forecast_demo import (
    CASE,
    MODELS,
    STAGE_MODEL_DIRS,
    STAGE_MODELS,
    boosters,
    hgb,
    naive,
)
from mlops_factory.cases.forecast_demo import features as ft
from mlops_factory.cases.forecast_demo.models import MODEL_FILES, model_artifacts
from mlops_factory.cases.forecast_demo.pipeline import (
    PREPROCESS,
    REPORT,
    code_digest,
    load_evaluation_contract,
    trial_key,
)
from mlops_factory.cases.forecast_demo.predictor import (
    INPUT_SCHEMA,
    OUTPUT_SCHEMA,
    ForecastPredictor,
    inference_config_for,
    load,
)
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
    "seasonal-naive": Hypothesis(
        claim="the count of the same hour one week earlier is a usable forecast of the next hour's demand",
        mechanism="commuting and leisure demand repeat with the weekly calendar",
        falsify_if="dev MAE is not below the MAE of predicting the train mean of the target hour's cell",
    ),
    "hgb-lag": Hypothesis(
        claim="gradient boosting on past counts, the target-hour calendar and the last observed weather "
        "has a lower dev MAE than the seasonal-naive baseline",
        mechanism="the recent level, the daily profile and the weather move the next hour away from "
        "last week's value",
        falsify_if="the dev MAE is not below the seasonal-naive baseline's on the same origins",
    ),
    "xgboost": Hypothesis(
        claim="XGBoost trees on past counts, the target-hour calendar and the last observed weather have a "
        "lower dev MAE than the seasonal-naive baseline",
        mechanism="the recent level, the daily profile and the weather move the next hour away from "
        "last week's value, and boosted trees combine them non-linearly",
        falsify_if="the dev MAE is not below the seasonal-naive baseline's on the same origins",
    ),
    "lightgbm": Hypothesis(
        claim="LightGBM trees on past counts, the target-hour calendar and the last observed weather have a "
        "lower dev MAE than the seasonal-naive baseline",
        mechanism="the recent level, the daily profile and the weather move the next hour away from "
        "last week's value, and boosted trees combine them non-linearly",
        falsify_if="the dev MAE is not below the seasonal-naive baseline's on the same origins",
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
    """Digests of the business, data and experiment contracts recorded in the candidate (`man.contracts`).

    Fact (same as fraud M02): `experiment` is the digest of `experiment.yaml` (v1) for EVERY candidate,
    including the v2 boosters, whose model ids are listed only in `experiment.v2.yaml`. Acceptance compares
    `man.contracts` with the contracts as they are now, and candidate.v2 has no field that names the
    experiment contract version, so the v1 file is the one that is recorded. Whether a booster candidate
    should record the v2 digest is a decision for a human (it changes what acceptance compares); it is not
    changed here.
    """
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
        change=f"{model_id} on the 336h window before each origin "
        f"({ft.PREPROCESS_VERSION}, {naive.FALLBACK_RULE})",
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
        for name in (*names, REPORT, "train.json")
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


def check_provenance(root: Path, pipeline: PipelineProvenance) -> None:
    """Refuse a provenance object that does not describe this project's pipeline right now.

    `code_digest` is recomputed over the code the pipeline spec declares (`pipeline_code_digest`) and every
    stage cache key over that stage's code, params and inputs (`stage_cache_key_from_files`), with the same
    functions the workflow uses. A forged or stale value, an unknown stage, or a missing `train` key is a
    `FreezeRefused("provenance_mismatch")`. The workflow id and engine are the workflow's own claim and are
    not checkable here."""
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


def check_trial_matches_params(root: Path, paths: FactoryPaths, model_dir: str, doc: dict[str, Any]) -> None:
    """Refuse a trained booster whose recorded trial no longer matches the project's params (candidate.v2).

    `check_provenance` shows that the provenance object describes the pipeline NOW: a provenance recomputed
    after `params.yaml` changed describes the new params, not the ones the model was trained with. The trial
    key of `train.json` is derived from the inputs, code, contracts and the model's params, so it is computed
    again here from the current `params.yaml`, `features.json` and contracts and must equal the recorded one;
    a changed seed, booster section, feature list or lagged input is a `provenance_mismatch` (train again)."""
    from mlops_factory.orchestration.spec import load_params_doc

    try:
        train_params = dict(load_params_doc(root, CASE)["train"])
        meta = json.loads((paths.work / CASE / "features.json").read_text())
        contracts = {
            "data": ft.load_contract(root).content_digest(),
            "evaluation": load_evaluation_contract(root).content_digest(),
        }
        key = trial_key(model_dir, meta, train_params, code_digest(root), contracts)
    except (OSError, ValueError, KeyError, TypeError) as exc:  # incl. refused params and unreadable files
        raise FreezeRefused(
            "provenance_mismatch", f"cannot recompute the trial of {model_dir} from the current params: {exc}"
        ) from exc
    if key != doc.get("trial_key"):
        raise FreezeRefused(
            "provenance_mismatch",
            f"the params, features or contracts of {model_dir} changed since it was trained (its trial key "
            "no longer matches the current params.yaml); run the pipeline again before freezing",
        )


def booster_backend_info(model_id: str, model_file: Path, digest: str) -> BackendInfo:
    """The `.info` of the backend that serves a booster file: the registry creates it, it loads the file from
    a minimal bundle (the loader the Predictor uses: format check, digest, torch-free process) and its own
    `info` is returned. The candidate records this, never a hand-written version. Raises `FreezeRefused`."""
    import importlib

    from mlops_factory.backends.registry import create_backend

    kind = model_id  # the backend kinds are named after the libraries: xgboost, lightgbm
    file_name = MODEL_FILES[model_id][0]
    fmt = "ubjson" if kind == "xgboost" else "lightgbm_text"
    try:
        importlib.import_module(f"mlops_factory.backends.{kind}_backend")  # installs the kind's factory
        with tempfile.TemporaryDirectory(prefix="forecast-backend-") as tmp:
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
    """Freeze `model` ("baseline" | "hgb", or the model ids) of the last train stage run as a candidate.v1;
    "xgboost" | "lightgbm" as a candidate.v2 (M03), which needs `pipeline`, the provenance of the workflow
    that produced the run (refused as `provenance_missing` without it). `pipeline` and `tuning` are refused
    for the v1 models, which have none.

    `tracking` is an `MlflowTracking` (registration needs the run's artifact location)."""
    paths = FactoryPaths(root)
    model_dir = STAGE_MODEL_DIRS.get(model, model)
    if model_dir not in STAGE_MODELS:
        raise FreezeRefused("inconsistent_inputs", f"unknown forecast model {model!r}")
    model_id = STAGE_MODELS[model_dir]
    booster = model_id in boosters.BOOSTERS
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
    names = (*model_artifacts(model_id), PREPROCESS)
    for name in (*names, REPORT, "train.json"):
        if not (mdir / name).is_file():
            raise FreezeRefused("missing_artifact", f"{model_dir}/{name} is missing")
    for name in names:
        if digest_file(mdir / name) != doc["artifacts"].get(name):
            raise FreezeRefused("digest_mismatch", f"{model_dir}/{name} changed after training")
    if digest_file(mdir / REPORT) != doc.get("dev_report", {}).get("digest"):
        raise FreezeRefused("digest_mismatch", f"{model_dir}/{REPORT} changed after training")
    if code_digest(root) != doc.get("code_digest"):
        raise FreezeRefused("source_mismatch", "the train-stage code changed after this model was trained")
    if booster:  # candidate.v1 (the M5 models) is untouched
        check_trial_matches_params(root, paths, model_dir, doc)
    split = _split_manifest(paths, doc)

    from mlops_factory.tracking.mlflow_adapter import TAG_TRIAL

    runs = [r for r in tracking.find_runs(TAG_TRIAL, doc["trial_key"]) if r.run_id == doc["mlflow_run_id"]]
    if not runs or runs[0].status != "FINISHED":
        raise FreezeRefused(
            "run_not_tracked", f"no FINISHED tracking run {doc['mlflow_run_id']} for the trial"
        )
    run_id = runs[0].run_id

    snap = take_snapshot(root)
    config: dict[str, Any] = {"seed": int(doc["seed"]), "fallback_rule": naive.FALLBACK_RULE}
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
    main_file, loader = MODEL_FILES[model_id]
    artifacts: list[ArtifactInput] = [
        ArtifactInput(
            f"{work_rel}/{main_file}",
            f"model/{main_file}",
            loader,
            hgb.TRUSTED_TYPES if loader == "skops" else (),
        )
    ]
    artifacts += [
        ArtifactInput(f"{work_rel}/{name}", f"model/{name}", "json")
        for name in model_artifacts(model_id)
        if name != main_file
    ]
    artifacts.append(ArtifactInput(f"{work_rel}/{PREPROCESS}", "transform/preprocess.json", "json"))
    inference_config: dict[str, Any] = {**inference_config_for(model_id)}
    mae = doc.get("dev_metrics", {}).get("mae", {})
    if isinstance(mae.get("value"), float):
        inference_config["dev_mae"] = float(mae["value"])
        inference_config["dev_mae_status"] = str(mae.get("status"))
    transforms = (
        TransformRef(
            name="forecast-features",
            version=ft.PREPROCESS_VERSION,
            code_digest=digest_file(_features_source(root)),
            params_digest=ft.spec_digest(),
        ),
    )
    source = f"{str(tracking.client.get_run(run_id).info.artifact_uri).rstrip('/')}/model"
    v2: V2Inputs | None = None
    if booster:
        backend = booster_backend_info(model_id, mdir / main_file, doc["artifacts"][main_file])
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
            artifacts=tuple(artifacts),
            input_schema=INPUT_SCHEMA,
            output_schema=OUTPUT_SCHEMA,
            inference_config=inference_config,
            source=snap.as_dict(),
            transforms=transforms,
            model_name=mv.name,
            model_version=mv.version,
            v2=v2,
        ),
        tracking,
        emit_lineage=emit_lineage,
    )


def load_frozen(paths: FactoryPaths, digest: str) -> ForecastPredictor:
    """Verify a frozen candidate's bundle (R02) and load it as a Predictor."""
    from mlops_factory.lineage.freeze import bundle_object_digest, require_intact

    man = require_intact(paths, digest)
    return load(object_dir(paths.objects, bundle_object_digest(man)), man)
