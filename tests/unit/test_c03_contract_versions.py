"""C03: new contract versions (candidate.v2, trial.v2, experiment contract v2, pipeline.spec.v1).

C03-S2: v2 documents round-trip, a v1 reader rejects v2 and a v2 reader rejects v1 (the dispatchers
read either), unknown fields and the `dvc_lock` / `engine: temporal` contradiction are rejected.
C03-S3: experiment contract v2 differs from v1 only by appended allowed changes and the tuning
section; the diff is machine-readable and every other difference is named as a violation.

Tests of the real contract files (`contracts/cases/<case>/experiment.v2.yaml`) read the repository;
the rest build documents in memory.
"""

from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path
from typing import Any

import pytest
import yaml

from mlops_factory.canonical import canonical_bytes, digest_json
from mlops_factory.contracts.base import CASES
from mlops_factory.contracts.contracts import EvaluationContract, ExperimentContract, ExperimentContractV2
from mlops_factory.contracts.experiment_diff import (
    ALLOWED_ADDED_CHANGES,
    diff_experiment,
    diff_values,
    human_owned_mentions,
    normalize,
    tuning_problems,
)
from mlops_factory.contracts.manifests import (
    CandidateManifest,
    CandidateManifestV2,
    TrialSpec,
    TrialSpecV2,
)
from mlops_factory.contracts.pipeline_spec import (
    PipelineSpec,
    PipelineSpecError,
    code_digest,
    digest_path,
    pipeline_code_digest,
    select_params,
    stage_cache_key,
    stage_cache_key_from_files,
)
from mlops_factory.contracts.registry import (
    DocumentError,
    export_schemas,
    load_document,
    parse_candidate,
    parse_document,
    parse_experiment_contract,
    parse_trial,
)
from mlops_factory.testing import examples as ex

ROOT = Path(__file__).resolve().parents[2]
D1, D2, D3, D4 = ("sha256:" + c * 64 for c in "1234")


# ----------------------------------------------------------------------------- builders


def candidate_v1() -> dict[str, Any]:
    return ex.candidate()


def candidate_v2() -> dict[str, Any]:
    doc = copy.deepcopy(ex.candidate())
    doc["schema_version"] = "factory.candidate/v2"
    del doc["dvc_lock"]
    doc["inference_backend"] = {
        "kind": "xgboost",
        "library": "xgboost",
        "version": "3.4.1",
        "format": "ubjson",
    }
    doc["pipeline"] = {
        "engine": "temporal",
        "workflow_id": "wf-anomaly-1",
        "stage_cache_keys": {"train": D1, "predict_dev": D2},
        "code_digest": D3,
    }
    return doc


TRIAL_V1: dict[str, Any] = {
    "schema_version": "factory.trial/v1",
    "trial_key": "trial-1",
    "request_id": "req-1",
    "case": "fraud",
    "hypothesis": {"claim": "c", "mechanism": "m", "falsify_if": "f"},
    "baseline_ref": "hgb-weighted",
    "change": "n_estimators 100 -> 200",
    "model_id": "hgb-weighted",
    "config": {"n_estimators": 200},
    "seed": 0,
    "device": "cpu",
    "profile": "lite",
    "inputs": {
        "contract_digests": {"business": D1, "data": D2, "experiment": D3},
        "source_digest": D1,
        "data_manifest": D2,
        "split_manifest": D3,
    },
    "budget_reservation_id": "res-1",
}


def trial_v2() -> dict[str, Any]:
    doc = copy.deepcopy(TRIAL_V1)
    doc["schema_version"] = "factory.trial/v2"
    doc["tuning"] = {
        "study_id": "study-fraud-1",
        "trial_number": 2,
        "sampler": "tpe",
        "seed": 0,
        "direction": "maximize",
        "parallelism": 1,
    }
    return doc


TUNING_V2: dict[str, Any] = {
    "sampler": "tpe",
    "seed_policy": "contract_seeds",
    "trial_limit": "budgets.max_trials_per_request",
    "objective": {"split": "dev_validation", "metric": "average_precision", "direction": "maximize"},
    "pruner": "none",
    "parallelism": 1,
}


def experiment_v1() -> dict[str, Any]:
    """The example contract, filled out like the real ones (three profiles, several lists)."""
    doc = copy.deepcopy(ex.experiment())
    lite = doc["budgets"]["lite"]
    doc["budgets"] = {
        "lite": lite,
        "standard": {**lite, "max_trials_per_request": 8, "max_cpu_hours": 2},
        "extended": {**lite, "max_trials_per_request": 12, "max_cpu_hours": 4},
    }
    doc["allowed_changes"] = ["feature transforms", "model hyperparameters", "threshold selection on dev"]
    doc["forbidden_changes"] = ["use of the acceptance set", "use of forbidden columns"]
    doc["seeds"] = [0, 1, 2]
    return doc


def experiment_v2(**tuning: Any) -> dict[str, Any]:
    doc = experiment_v1()
    doc["schema_version"] = "factory.contract.experiment/v2"
    doc["tuning"] = {**TUNING_V2, **tuning}
    return doc


def _with(doc: dict[str, Any], dotted: str, value: Any) -> dict[str, Any]:
    out = copy.deepcopy(doc)
    cur: Any = out
    keys = dotted.split(".")
    for k in keys[:-1]:
        cur = cur[int(k)] if k.isdigit() else cur[k]
    if keys[-1].isdigit():
        cur[int(keys[-1])] = value
    else:
        cur[keys[-1]] = value
    return out


def _error(doc: dict[str, Any], expect: type[Any] | None = None) -> str:
    with pytest.raises(DocumentError) as err:
        parse_document(doc, expect=expect)
    return str(err.value)


# ----------------------------------------------------------------------------- C03-S2: candidate


def test_candidate_v2_round_trips_and_is_deterministic() -> None:
    doc = parse_document(candidate_v2(), expect=CandidateManifestV2)
    assert isinstance(doc, CandidateManifestV2)
    assert doc.pipeline.engine == "temporal"
    assert doc.inference_backend.kind == "xgboost"
    # through canonical JSON and back: the same document and the same digest
    again = parse_document(json.loads(canonical_bytes(doc.model_dump(mode="python", by_alias=True))))
    assert again == doc
    assert again.content_digest() == doc.content_digest()
    # key order of the source document does not matter; a changed byte of provenance does
    shuffled = dict(reversed(list(candidate_v2().items())))
    assert parse_document(shuffled).content_digest() == doc.content_digest()
    other = parse_document(_with(candidate_v2(), "pipeline.workflow_id", "wf-anomaly-2"))
    assert other.content_digest() != doc.content_digest()


def test_candidate_v2_has_no_dvc_lock_field() -> None:
    assert "dvc_lock" not in CandidateManifestV2.model_fields
    assert "dvc_lock" in CandidateManifest.model_fields
    assert {"inference_backend", "pipeline", "tuning"} <= set(CandidateManifestV2.model_fields)


def test_v2_models_only_add_to_v1_fields() -> None:
    """Guard against drift: apart from the documented additions, v2 carries exactly v1's fields."""
    v1c, v2c = set(CandidateManifest.model_fields), set(CandidateManifestV2.model_fields)
    assert v1c - v2c == {"dvc_lock"} and v2c - v1c == {"inference_backend", "pipeline", "tuning"}
    v1t, v2t = set(TrialSpec.model_fields), set(TrialSpecV2.model_fields)
    assert v1t <= v2t and v2t - v1t == {"tuning"}
    v1e, v2e = set(ExperimentContract.model_fields), set(ExperimentContractV2.model_fields)
    assert v1e <= v2e and v2e - v1e == {"tuning"}
    # `artifacts` differs on purpose: v2 uses ModelArtifactV2 (native booster loaders, M02); v1's
    # ModelArtifact cannot be widened because its schema bytes are pinned (contracts/schemas/v1)
    for name in v1c & v2c - {"schema_version", "artifacts"}:
        assert (
            CandidateManifest.model_fields[name].annotation
            == CandidateManifestV2.model_fields[name].annotation
        )


def test_dispatcher_reads_v1_and_v2() -> None:
    v1 = parse_candidate(candidate_v1())
    v2 = parse_candidate(candidate_v2())
    assert type(v1) is CandidateManifest and v1.dvc_lock is None
    assert type(v2) is CandidateManifestV2
    # the v1 document keeps its digest when read through the dispatcher
    assert v1.content_digest() == parse_document(candidate_v1()).content_digest()


def test_v1_reader_rejects_v2_and_v2_reader_rejects_v1() -> None:
    assert "expected CandidateManifest, got CandidateManifestV2" in _error(
        candidate_v2(), expect=CandidateManifest
    )
    assert "expected CandidateManifestV2, got CandidateManifest" in _error(
        candidate_v1(), expect=CandidateManifestV2
    )
    # the models themselves, not only the registry, refuse the other version
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        CandidateManifest.model_validate(candidate_v2())
    with pytest.raises(ValidationError):
        CandidateManifestV2.model_validate(candidate_v1())
    # relabelling does not smuggle fields across versions
    relabelled = _with(candidate_v2(), "schema_version", "factory.candidate/v1")
    assert "dvc_lock" in _error(relabelled)  # v1 requires dvc_lock and refuses the v2 fields
    assert "Extra inputs are not permitted" in _error(relabelled)


@pytest.mark.parametrize(
    "path",
    ["bogus", "inference_backend.bogus", "pipeline.bogus"],
)
def test_candidate_v2_rejects_unknown_fields(path: str) -> None:
    doc = candidate_v2()
    target: Any = doc
    parts = path.split(".")
    for part in parts[:-1]:
        target = target[part]
    target[parts[-1]] = 1
    assert "Extra inputs are not permitted" in _error(doc)


def test_candidate_v2_tuning_reference_rejects_unknown_fields_and_bad_digest() -> None:
    ok = {**candidate_v2(), "tuning": {"study_digest": D4, "trial_number": 3}}
    assert parse_candidate(ok).tuning is not None  # type: ignore[union-attr]
    assert "Extra inputs" in _error({**ok, "tuning": {"study_digest": D4, "trial_number": 3, "x": 1}})
    assert "String should match" in _error({**ok, "tuning": {"study_digest": "study-1", "trial_number": 3}})


def test_v1_rejects_v2_only_fields() -> None:
    for extra in ("inference_backend", "pipeline", "tuning"):
        doc = candidate_v1()
        doc[extra] = candidate_v2().get(extra, {"study_digest": D4, "trial_number": 0})
        assert "Extra inputs are not permitted" in _error(doc)


@pytest.mark.parametrize("lock", [None, D1])
def test_dvc_lock_contradicts_temporal_pipeline(lock: str | None) -> None:
    doc = {**candidate_v2(), "dvc_lock": lock}
    msg = _error(doc)
    assert "dvc_lock" in msg and "temporal" in msg and "contradicts" in msg


def test_pipeline_engine_must_be_temporal() -> None:
    assert "temporal" in _error(_with(candidate_v2(), "pipeline.engine", "dvc"))


@pytest.mark.parametrize(
    ("field", "value", "fragment"),
    [
        ("pipeline.stage_cache_keys", {}, "at least 1"),
        ("pipeline.stage_cache_keys", {"train": "abc"}, "String should match"),
        ("pipeline.code_digest", "sha256:xyz", "String should match"),
        ("pipeline.workflow_id", "WF with space", "String should match"),
        ("inference_backend.kind", "pickle", "kind"),
        ("inference_backend.kind", "bentoml", "kind"),
        ("inference_backend.format", "pickle", "format"),
        ("inference_backend.format", "joblib", "format"),
        ("inference_backend.library", "", "at least 1"),
        ("inference_backend.version", "", "at least 1"),
    ],
)
def test_candidate_v2_rejects_bad_values(field: str, value: Any, fragment: str) -> None:
    assert fragment in _error(_with(candidate_v2(), field, value))


@pytest.mark.parametrize(
    ("kind", "fmt", "ok"),
    [
        ("legacy", "legacy", True),
        ("sklearn", "skops", True),
        ("xgboost", "ubjson", True),
        ("xgboost", "json", True),
        ("lightgbm", "lightgbm_text", True),
        ("onnxruntime", "onnx", True),
        ("torch", "safetensors", True),
        ("numpy", "npz", True),
        ("xgboost", "skops", False),
        ("lightgbm", "ubjson", False),
        ("sklearn", "onnx", False),
        ("legacy", "skops", False),
        ("onnxruntime", "safetensors", False),
    ],
)
def test_backend_kind_must_serve_its_format(kind: str, fmt: str, ok: bool) -> None:
    doc = _with(_with(candidate_v2(), "inference_backend.kind", kind), "inference_backend.format", fmt)
    if ok:
        assert parse_candidate(doc).inference_backend.kind == kind  # type: ignore[union-attr]
    else:
        assert "does not serve format" in _error(doc)


def test_dispatcher_rejects_other_documents_and_unknown_versions() -> None:
    assert "expected a candidate document" in _error_via(parse_candidate, ex.experiment())
    assert "expected a trial document" in _error_via(parse_trial, candidate_v2())
    assert "unknown schema_version" in _error_via(
        parse_candidate, {**candidate_v2(), "schema_version": "factory.candidate/v3"}
    )
    assert "unknown schema_version" in _error_via(
        parse_candidate, {**candidate_v2(), "schema_version": "factory.candidate/v0"}
    )


def _error_via(fn: Any, doc: dict[str, Any]) -> str:
    with pytest.raises(DocumentError) as err:
        fn(doc)
    return str(err.value)


# ----------------------------------------------------------------------------- C03-S2: trial


def test_trial_v2_round_trips_and_v1_is_still_v1() -> None:
    t2 = parse_trial(trial_v2())
    assert type(t2) is TrialSpecV2 and t2.tuning.study_id == "study-fraud-1"
    assert parse_document(json.loads(canonical_bytes(t2))) == t2
    t1 = parse_trial(TRIAL_V1)
    assert type(t1) is TrialSpec
    assert t1.content_digest() != t2.content_digest()


def test_trial_versions_reject_each_other() -> None:
    assert "expected TrialSpec, got TrialSpecV2" in _error(trial_v2(), expect=TrialSpec)
    assert "expected TrialSpecV2, got TrialSpec" in _error(TRIAL_V1, expect=TrialSpecV2)
    assert "Extra inputs" in _error({**TRIAL_V1, "tuning": trial_v2()["tuning"]})
    missing = trial_v2()
    del missing["tuning"]
    assert "tuning" in _error(missing)


@pytest.mark.parametrize(
    ("field", "value", "fragment"),
    [
        ("tuning.sampler", "random", "tpe"),
        ("tuning.direction", "up", "maximize"),
        ("tuning.parallelism", 0, "greater than 0"),
        ("tuning.trial_number", -1, "greater than or equal"),
        ("tuning.seed", -3, "greater than or equal"),
        ("tuning.study_id", "Study 1", "String should match"),
        ("tuning.extra", 1, "Extra inputs"),
    ],
)
def test_trial_v2_rejects_bad_tuning(field: str, value: Any, fragment: str) -> None:
    assert fragment in _error(_with(trial_v2(), field, value))


# ------------------------------------------------------------------ C03-S2/S3: experiment v2 model


def test_experiment_v2_reads_and_is_not_v1() -> None:
    v2 = parse_experiment_contract(experiment_v2())
    assert type(v2) is ExperimentContractV2 and v2.tuning.sampler == "tpe"
    assert type(parse_experiment_contract(experiment_v1())) is ExperimentContract
    assert "expected ExperimentContract, got ExperimentContractV2" in _error(
        experiment_v2(), expect=ExperimentContract
    )
    assert "expected ExperimentContractV2, got ExperimentContract" in _error(
        experiment_v1(), expect=ExperimentContractV2
    )
    assert "Extra inputs" in _error({**experiment_v1(), "tuning": TUNING_V2})
    no_tuning = experiment_v2()
    del no_tuning["tuning"]
    assert "tuning" in _error(no_tuning)


@pytest.mark.parametrize(
    ("field", "value", "fragment"),
    [
        ("tuning.sampler", "random", "tpe"),
        ("tuning.sampler", "cmaes", "tpe"),
        ("tuning.seed_policy", 123, "contract_seeds"),  # a number of its own is not accepted
        ("tuning.seed_policy", "free", "contract_seeds"),
        ("tuning.trial_limit", 50, "budgets.max_trials_per_request"),  # no new trial number
        ("tuning.trial_limit", "unbounded", "budgets.max_trials_per_request"),
        ("tuning.objective.split", "acceptance", "dev_validation"),
        ("tuning.objective.split", "holdout", "dev_validation"),
        ("tuning.objective.direction", "up", "maximize"),
        ("tuning.parallelism", 2, "1"),
        ("tuning.extra", 1, "Extra inputs"),
        ("tuning.objective.extra", 1, "Extra inputs"),
    ],
)
def test_experiment_v2_tuning_cannot_hold_a_new_number_or_the_acceptance_split(
    field: str, value: Any, fragment: str
) -> None:
    assert fragment in _error(_with(experiment_v2(), field, value))


def test_pruner_is_for_iterative_models_only() -> None:
    assert "pruner" in _error(experiment_v2(pruner="median"))  # the example is the anomaly case
    vision = experiment_v2(pruner="median")
    vision["case"] = "vision"
    assert parse_experiment_contract(vision).tuning.pruner == "median"  # type: ignore[union-attr]
    for case in ("anomaly", "fraud", "forecast", "recommendation", "nlp"):
        doc = _with(experiment_v2(pruner="median"), "case", case)
        assert "pruner" in _error(doc), case
        assert parse_experiment_contract(_with(experiment_v2(), "case", case)).tuning.pruner == "none"  # type: ignore[union-attr]


def test_experiment_v2_keeps_the_v1_invariants() -> None:
    doc = experiment_v2()
    doc["models"] = [{**m, "role": "comparison"} for m in doc["models"]]
    assert "baseline" in _error(doc)
    assert "budgets" in _error(_with(experiment_v2(), "budgets", {"lite": {"max_trials_per_request": 0}}))


# ----------------------------------------------------------------------------- C03-S3: the diff


def _models(v1: dict[str, Any], v2: dict[str, Any]) -> tuple[Any, Any]:
    return parse_document(v1), parse_document(v2)


def _evaluation(case: str = "anomaly", **primary: Any) -> EvaluationContract:
    doc = ex.evaluation()
    doc["case"] = case
    doc["primary_metric"] = {**doc["primary_metric"], **primary}
    evaluation = parse_document(doc)
    assert isinstance(evaluation, EvaluationContract)
    return evaluation


XGB = {"id": "xgboost", "family": "xgb_native", "role": "comparison", "loader": "xgboost_ubj"}
LGBM = {"id": "lightgbm", "family": "lgbm_native", "role": "comparison", "loader": "lightgbm_text"}
BOOSTER_ENTRIES = ["XGBoostのハイパーパラメータ", "LightGBMのハイパーパラメータ"]


def pair(case: str = "fraud") -> tuple[dict[str, Any], dict[str, Any]]:
    """A v1 contract and its v2 with nothing added yet, for `case` (fraud by default)."""
    v1 = _with(experiment_v1(), "case", case)
    v2 = _with(experiment_v2(), "case", case)
    return v1, v2


def diff_of(v1: dict[str, Any], v2: dict[str, Any]) -> Any:
    return diff_experiment(*_models(v1, v2))


def test_diff_lists_added_allowed_changes_and_tuning_only() -> None:
    v1, v2 = pair("fraud")
    v2["allowed_changes"] = [*v2["allowed_changes"], *BOOSTER_ENTRIES]
    d = diff_of(v1, v2)
    assert d.only_adds, d.violations
    n = len(v1["allowed_changes"])
    assert {c.path: c.op for c in d.changes} == {
        "schema_version": "change",
        "tuning": "add",
        f"allowed_changes[{n}]": "add",
        f"allowed_changes[{n + 1}]": "add",
    }
    assert d.as_dict()["violations"] == [] and d.codes == ()
    json.dumps(d.as_dict())  # machine-readable


def test_diff_of_identical_content_is_only_the_version_and_tuning() -> None:
    d = diff_of(*pair("fraud"))
    assert d.only_adds and sorted(c.path for c in d.changes) == ["schema_version", "tuning"]


MUTATIONS: list[tuple[str, Any]] = [
    ("budget-raised", lambda d: _with(d, "budgets.lite.max_trials_per_request", 99)),
    ("budget-cpu", lambda d: _with(d, "budgets.standard.max_cpu_hours", 100.0)),
    ("llm-budget", lambda d: _with(d, "budgets.extended.max_llm_usd_estimated", 50.0)),
    ("owner-changed", lambda d: _with(d, "owner.name", "someone-else")),
    ("seeds-changed", lambda d: _with(d, "seeds", [0, 1, 2, 3])),
    ("device-changed", lambda d: _with(d, "device", "cpu_or_mps_separate_trial")),
    ("operations-added", lambda d: _with(d, "allowed_operations", [*d["allowed_operations"], "deploy"])),
    ("forbidden-removed", lambda d: _with(d, "forbidden_changes", d["forbidden_changes"][1:])),
    ("forbidden-added", lambda d: _with(d, "forbidden_changes", [*d["forbidden_changes"], "x"])),
    ("allowed-removed", lambda d: _with(d, "allowed_changes", d["allowed_changes"][1:])),
    (
        "allowed-reordered",
        lambda d: _with(d, "allowed_changes", [d["allowed_changes"][1], d["allowed_changes"][0]]),
    ),
    ("allowed-inserted-first", lambda d: _with(d, "allowed_changes", ["新しい変更", *d["allowed_changes"]])),
    ("allowed-edited", lambda d: _with(d, "allowed_changes.0", d["allowed_changes"][0] + "（拡張）")),
    ("model-loader", lambda d: _with(d, "models.0.loader", "json")),
    ("model-id-changed", lambda d: _with(d, "models.1.id", "other")),
    ("model-family-changed", lambda d: _with(d, "models.1.family", "other_family")),
    (
        "baseline-demoted",
        lambda d: _with(_with(d, "models.0.role", "comparison"), "models.1.role", "baseline"),
    ),
    ("model-inserted-before-existing", lambda d: _with(d, "models", [d["models"][0], XGB, *d["models"][1:]])),
    ("case-changed", lambda d: _with(d, "case", "forecast")),
]


@pytest.mark.parametrize(("name", "mutate"), MUTATIONS, ids=[m[0] for m in MUTATIONS])
def test_diff_names_every_change_outside_the_three_allowed_kinds(name: str, mutate: Any) -> None:
    v1, v2 = pair("fraud")
    d = diff_of(v1, mutate(v2))
    assert not d.only_adds, f"{name}: a forbidden difference was not reported"
    assert d.violations


# --- the allowlist of added allowed_changes (exact strings, per case)

EVADING = [
    "alert rate upper limit",
    "Alert-rate cap tuning",
    "ham FPR cap",
    "ａｌｅｒｔ＿ｒａｔｅ",  # full-width
    "誤検知コストの重み",
    "evaluator metric definition",
    "alert_rate_capの探索",
    "損失仮定の調整",
    "受入集合でのhyperparameter選択",
    "Review Share",
    "min improvement threshold",
    "XGBoostのハイパーパラメータ ",  # not the exact string: trailing space is stripped by the model...
    "xgboostのハイパーパラメータ",  # ...but a different spelling is not on the list
    "XGBoostのハイパーパラメータ（alert rate上限を含む）",
    "新しい許可",
]


@pytest.mark.parametrize("text", EVADING)
@pytest.mark.parametrize("case", ["fraud", "anomaly"])
def test_an_added_allowed_change_off_the_allowlist_is_a_violation(case: str, text: str) -> None:
    v1, v2 = pair(case)
    v2["allowed_changes"] = [*v2["allowed_changes"], text]
    d = diff_of(v1, v2)
    if text.strip() == BOOSTER_ENTRIES[0] and case == "fraud":
        assert d.only_adds  # the stripped exact string is the allowed one
        return
    assert not d.only_adds
    assert "allowed_change_not_listed" in d.codes, d.violations


def test_the_allowlist_is_exact_per_case() -> None:
    for case in CASES:
        for entry in BOOSTER_ENTRIES:
            v1, v2 = pair(case)
            v2["allowed_changes"] = [*v2["allowed_changes"], entry]
            d = diff_of(v1, v2)
            if case in ("fraud", "forecast"):
                assert d.only_adds, (case, d.violations)
            else:
                assert d.codes == ("allowed_change_not_listed",), (case, d.violations)
    assert set(ALLOWED_ADDED_CHANGES) == set(CASES)
    assert all(ALLOWED_ADDED_CHANGES[c] == () for c in ("anomaly", "recommendation", "vision", "nlp"))


@pytest.mark.parametrize("text", EVADING[:11])
def test_the_deny_check_alone_catches_the_evading_spellings(text: str) -> None:
    """Extra defence: the text check (NFKC + casefold, separators ignored) flags them without the list."""
    assert human_owned_mentions(text), text


@pytest.mark.parametrize("text", EVADING[:11])
def test_the_diff_reports_the_deny_check_next_to_the_allowlist(text: str) -> None:
    v1, v2 = pair("fraud")
    v2["allowed_changes"] = [*v2["allowed_changes"], text]
    d = diff_of(v1, v2)
    assert "allowed_change_denied" in d.codes and "allowed_change_not_listed" in d.codes, d.violations


def test_the_deny_check_does_not_flag_the_allowed_entries() -> None:
    for entry in BOOSTER_ENTRIES:
        assert human_owned_mentions(entry) == []
    assert normalize("Alert-rate cap") == normalize("ａｌｅｒｔ＿ｒａｔｅ cap") == "alertratecap"


def test_duplicate_allowed_changes_are_rejected_by_the_model() -> None:
    v2 = experiment_v2()
    v2["allowed_changes"] = [*v2["allowed_changes"], v2["allowed_changes"][0]]
    assert "duplicate entries" in _error(v2)
    # also a listed entry added twice
    _, v2 = pair("fraud")
    v2["allowed_changes"] = [*v2["allowed_changes"], BOOSTER_ENTRIES[0], BOOSTER_ENTRIES[0]]
    assert "duplicate entries" in _error(v2)


# --- added models: each rule is tested alone (the case stays fraud, only one thing is wrong)


def _with_added(v1_models: list[dict[str, Any]] | None, added: list[dict[str, Any]]) -> tuple[Any, Any]:
    v1, v2 = pair("fraud")
    if v1_models is not None:
        v1["models"] = [*v1["models"], *v1_models]
        v2["models"] = [*v2["models"], *v1_models]
    v2["models"] = [*v2["models"], *added]
    return _models(v1, v2)


def test_added_boosters_are_permitted_for_fraud_and_forecast() -> None:
    for case in ("fraud", "forecast"):
        v1, v2 = pair(case)
        v2["models"] = [*v2["models"], XGB, LGBM]
        d = diff_of(v1, v2)
        assert d.only_adds, d.violations
        n = len(v1["models"])
        assert {c.path for c in d.changes if c.path.startswith("models")} == {
            f"models[{n}]",
            f"models[{n + 1}]",
        }


def test_an_added_model_must_be_a_comparison_model() -> None:
    d = diff_experiment(*_with_added(None, [{**XGB, "role": "baseline", "loader": "json"}]))
    assert d.codes == ("model_role", "baseline_count"), d.violations
    assert "role comparison" in d.violations[0]


def test_an_added_model_cannot_reuse_an_existing_id() -> None:
    existing = {"id": "xgboost", "family": "old_family", "role": "comparison", "loader": "skops"}
    d = diff_experiment(*_with_added([existing], [{**XGB, "family": "new_family"}]))
    assert d.codes == ("model_id_reused",), d.violations
    # the same id twice among the additions is reported too
    d = diff_experiment(*_with_added(None, [XGB, {**XGB, "family": "other"}]))
    assert d.codes == ("model_id_reused",), d.violations


def test_an_added_model_must_have_an_allowed_id() -> None:
    d = diff_experiment(*_with_added(None, [{**XGB, "id": "catboost"}]))
    assert d.codes == ("model_id_not_allowed",), d.violations
    d = diff_experiment(*_with_added(None, [XGB, LGBM, {**XGB, "id": "xgboost2", "family": "f3"}]))
    assert d.codes == ("model_id_not_allowed",), d.violations  # at most the two ids


def test_an_added_model_cannot_reuse_an_existing_family() -> None:
    v1, _ = pair("fraud")
    family = v1["models"][1]["family"]
    d = diff_experiment(*_with_added(None, [{**XGB, "family": family}]))
    assert d.codes == ("model_family_reused",), d.violations


def test_only_fraud_and_forecast_may_add_models() -> None:
    for case in ("anomaly", "recommendation", "vision", "nlp"):
        v1, v2 = pair(case)
        v2["models"] = [*v2["models"], XGB]
        assert diff_of(v1, v2).codes == ("model_case",), case


def test_adding_a_baseline_is_reported_as_such() -> None:
    d = diff_experiment(*_with_added(None, [{**LGBM, "role": "baseline", "loader": "json"}]))
    assert "baseline_count" in d.codes and "model_role" in d.codes


def test_diff_values_is_a_plain_structural_diff() -> None:
    changes = diff_values({"a": 1, "b": [1, 2], "c": {"d": 1}}, {"a": 2, "b": [1, 2, 3], "c": {}, "e": 1})
    got = {(c.path, c.op): (c.before, c.after) for c in changes}
    assert got == {
        ("a", "change"): (1, 2),
        ("b[2]", "add"): (None, 3),
        ("c.d", "remove"): (1, None),
        ("e", "add"): (None, 1),
    }
    # a type change is a change even when the values compare equal
    assert [c.op for c in diff_values({"x": 1}, {"x": 1.0})] == ["change"]
    assert [c.op for c in diff_values({"x": True}, {"x": 1})] == ["change"]


# --- versions are separate classes


def test_v2_models_are_not_subclasses_of_v1() -> None:
    assert not issubclass(ExperimentContractV2, ExperimentContract)
    assert not issubclass(CandidateManifestV2, CandidateManifest)
    assert not issubclass(TrialSpecV2, TrialSpec)
    assert not issubclass(ExperimentContract, ExperimentContractV2)
    assert not isinstance(parse_document(experiment_v2()), ExperimentContract)
    assert not isinstance(parse_document(candidate_v2()), CandidateManifest)
    assert not isinstance(parse_document(trial_v2()), TrialSpec)


# --- tuning is checked against the evaluation contract


def test_tuning_objective_must_be_the_evaluation_primary_metric() -> None:
    v2 = parse_experiment_contract(experiment_v2(), _evaluation())  # average_precision, maximize
    assert isinstance(v2, ExperimentContractV2)
    assert tuning_problems(v2, _evaluation()) == []
    wrong_metric = tuning_problems(v2, _evaluation(name="mae"))
    assert any("objective.metric" in p and "mae" in p for p in wrong_metric)
    wrong_direction = tuning_problems(v2, _evaluation(direction="minimize"))
    assert any("objective.direction" in p for p in wrong_direction)
    assert any("evaluation contract is for case" in p for p in tuning_problems(v2, _evaluation("fraud")))
    with pytest.raises(DocumentError, match=r"objective\.metric"):
        parse_experiment_contract(experiment_v2(), _evaluation(name="mae"))
    # the diff takes the evaluation contract too, and reports it as a violation
    v1 = parse_document(experiment_v1())
    assert diff_experiment(v1, v2, _evaluation()).only_adds
    d = diff_experiment(v1, v2, _evaluation(direction="minimize"))
    assert not d.only_adds and d.codes == ("tuning",)


def test_tuning_is_checked_even_for_a_model_built_without_validation() -> None:
    good = parse_document(experiment_v2())
    assert isinstance(good, ExperimentContractV2)
    tuning = good.tuning
    bad = good.model_construct(
        **{
            **{k: getattr(good, k) for k in type(good).model_fields},
            "tuning": tuning.model_construct(
                **{
                    **{k: getattr(tuning, k) for k in type(tuning).model_fields},
                    "trial_limit": "50",
                    "seed_policy": "free",
                }
            ),
        }
    )
    problems = tuning_problems(bad, None)
    assert any("trial_limit must be exactly" in p for p in problems)
    assert any("seed_policy" in p for p in problems)
    assert tuning_problems(good, None) == []


def test_markers_cover_the_human_owned_values_of_the_project() -> None:
    for name in ("alert_rate_cap", "ham_fpr_cap", "review_share", "loss_assumptions"):
        assert human_owned_mentions(name), name


# ----------------------------------------------------------------------------- C03-S3: the real contracts

BOOSTER_MODELS = {
    "fraud": [
        {
            "id": "xgboost",
            "family": "xgboost_classifier_native_booster",
            "role": "comparison",
            "loader": "xgboost_ubj",
        },
        {
            "id": "lightgbm",
            "family": "lightgbm_classifier_native_booster",
            "role": "comparison",
            "loader": "lightgbm_text",
        },
    ],
    "forecast": [
        {
            "id": "xgboost",
            "family": "xgboost_regressor_native_booster",
            "role": "comparison",
            "loader": "xgboost_ubj",
        },
        {
            "id": "lightgbm",
            "family": "lightgbm_regressor_native_booster",
            "role": "comparison",
            "loader": "lightgbm_text",
        },
    ],
}

CASE_ADDED_CHANGES = {
    "fraud": ["XGBoostのハイパーパラメータ", "LightGBMのハイパーパラメータ"],
    "forecast": ["XGBoostのハイパーパラメータ", "LightGBMのハイパーパラメータ"],
}


def _raw(case: str, name: str) -> dict[str, Any]:
    path = ROOT / "contracts/cases" / case / name
    assert path.is_file(), f"{path} is missing (copy the C03 draft contract files into contracts/cases/)"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


@pytest.mark.parametrize("case", CASES)
def test_experiment_v2_contract_files_only_add(case: str) -> None:
    raw1, raw2 = _raw(case, "experiment.yaml"), _raw(case, "experiment.v2.yaml")
    v1 = load_document(ROOT / f"contracts/cases/{case}/experiment.yaml", expect=ExperimentContract)
    v2 = load_document(ROOT / f"contracts/cases/{case}/experiment.v2.yaml", expect=ExperimentContractV2)
    assert raw1["schema_version"] == "factory.contract.experiment/v1"
    assert raw2["schema_version"] == "factory.contract.experiment/v2"

    # independent of the diff code: every key but the three that may differ is equal to v1's
    for key in set(raw1) - {"schema_version", "allowed_changes", "models"}:
        assert raw2[key] == raw1[key], f"{case}: {key} differs from v1"
    assert set(raw2) - set(raw1) == {"tuning"}
    n = len(raw1["allowed_changes"])
    assert raw2["allowed_changes"][:n] == raw1["allowed_changes"]  # v1's entries, same order
    assert raw2["allowed_changes"][n:] == CASE_ADDED_CHANGES.get(case, [])
    k = len(raw1["models"])
    assert raw2["models"][:k] == raw1["models"]  # existing models verbatim, baseline included
    assert raw2["models"][k:] == BOOSTER_MODELS.get(case, [])
    assert [m["role"] for m in raw2["models"] if m["role"] == "baseline"] == ["baseline"]

    d = diff_experiment(v1, v2)
    assert d.only_adds, d.violations
    expected = {
        "schema_version",
        "tuning",
        *(f"allowed_changes[{n + i}]" for i in range(len(CASE_ADDED_CHANGES.get(case, [])))),
        *(f"models[{k + i}]" for i in range(len(BOOSTER_MODELS.get(case, [])))),
    }
    assert {c.path for c in d.changes} == expected


@pytest.mark.parametrize("case", CASES)
def test_experiment_v2_tuning_references_existing_values_only(case: str) -> None:
    raw2 = _raw(case, "experiment.v2.yaml")
    tuning = raw2["tuning"]
    evaluation = _raw(case, "evaluation.yaml")
    # the objective is the primary metric of the evaluation contract, on the dev validation split
    assert tuning["objective"] == {
        "split": "dev_validation",
        "metric": evaluation["primary_metric"]["name"],
        "direction": evaluation["primary_metric"]["direction"],
    }
    # no number of its own: the trial limit refers to the profile cap, the seeds to the contract's
    assert tuning["trial_limit"] == "budgets.max_trials_per_request"
    assert tuning["seed_policy"] == "contract_seeds"
    numbers = {k: v for k, v in tuning.items() if isinstance(v, int | float) and not isinstance(v, bool)}
    assert numbers == {"parallelism": 1}
    assert tuning["pruner"] == ("median" if case == "vision" else "none")
    for budget in raw2["budgets"].values():
        assert budget["max_trials_per_request"] >= 1  # the cap the reference resolves to is v1's


@pytest.mark.parametrize("case", CASES)
def test_experiment_v2_names_no_human_owned_value(case: str) -> None:
    raw1, raw2 = _raw(case, "experiment.yaml"), _raw(case, "experiment.v2.yaml")
    new_allowed = raw2["allowed_changes"][len(raw1["allowed_changes"]) :]
    assert tuple(new_allowed) == ALLOWED_ADDED_CHANGES[case]  # exactly the allowlist, nothing else
    leaves: list[str] = []

    def walk(v: Any) -> None:
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        else:
            leaves.append(str(v))

    # the one sanctioned mention is trial_limit: a reference to the profile's existing cap
    walk({k: v for k, v in raw2["tuning"].items() if k != "trial_limit"})
    for text in [*new_allowed, *leaves]:
        assert human_owned_mentions(text) == [], (case, text)


@pytest.mark.parametrize("case", CASES)
def test_experiment_v2_tuning_matches_the_evaluation_contract_file(case: str) -> None:
    evaluation = load_document(ROOT / f"contracts/cases/{case}/evaluation.yaml", expect=EvaluationContract)
    v1 = load_document(ROOT / f"contracts/cases/{case}/experiment.yaml", expect=ExperimentContract)
    v2 = load_document(ROOT / f"contracts/cases/{case}/experiment.v2.yaml", expect=ExperimentContractV2)
    assert isinstance(evaluation, EvaluationContract) and isinstance(v2, ExperimentContractV2)
    assert tuning_problems(v2, evaluation) == []
    assert diff_experiment(v1, v2, evaluation).only_adds
    parsed = parse_experiment_contract(
        yaml.safe_load((ROOT / f"contracts/cases/{case}/experiment.v2.yaml").read_text()), evaluation
    )
    assert parsed == v2


def test_fraud_and_forecast_get_boosted_tree_changes_the_others_do_not() -> None:
    for case in CASES:
        added = _raw(case, "experiment.v2.yaml")["allowed_changes"][
            len(_raw(case, "experiment.yaml")["allowed_changes"]) :
        ]
        assert added == CASE_ADDED_CHANGES.get(case, []), case


# ----------------------------------------------------------------------------- pipeline.spec.v1


def spec_doc() -> dict[str, Any]:
    return {
        "schema_version": "factory.pipeline.spec/v1",
        "case": "anomaly",
        "params_file": "pipelines/anomaly/params.yaml",
        "common_code_deps": ["uv.lock"],
        "stages": [
            {
                "name": "split",
                "code_deps": ["src/split.py"],
                "params": ["split"],
                "inputs": ["raw/data.csv"],
                "outputs": ["work/split"],
            },
            {
                "name": "train",
                "depends_on": ["split"],
                "code_deps": ["src/train.py"],
                "params": ["train.n_estimators", "device"],
                "inputs": ["work/split/train.csv", D4],
                "outputs": ["work/model"],
            },
            {
                "name": "predict",
                "depends_on": ["train"],
                "code_deps": ["src/predict.py"],
                "inputs": ["work/model"],
                "outputs": ["work/predictions"],
            },
        ],
    }


def test_pipeline_spec_round_trips_with_a_stable_digest() -> None:
    spec = parse_document(spec_doc(), expect=PipelineSpec)
    assert isinstance(spec, PipelineSpec)
    assert spec.order() == ["split", "train", "predict"]
    again = parse_document(json.loads(canonical_bytes(spec)))
    assert again == spec and again.spec_digest() == spec.spec_digest()
    changed = parse_document(_with(spec_doc(), "stages.1.params", ["train.n_estimators"]))
    assert changed.content_digest() != spec.spec_digest()


def test_pipeline_spec_order_is_topological_whatever_the_declaration_order() -> None:
    doc = spec_doc()
    doc["stages"] = list(reversed(doc["stages"]))
    spec = parse_document(doc)
    assert isinstance(spec, PipelineSpec)
    order = spec.order()
    assert order.index("split") < order.index("train") < order.index("predict")


def _stage(name: str, deps: list[str], out: str, **kw: Any) -> dict[str, Any]:
    return {"name": name, "depends_on": deps, "code_deps": [f"src/{name}.py"], "outputs": [out], **kw}


def _spec(stages: list[dict[str, Any]]) -> dict[str, Any]:
    return {**spec_doc(), "stages": stages}


@pytest.mark.parametrize(
    ("doc", "fragment"),
    [
        (_spec([_stage("a", ["b"], "o/a"), _stage("b", ["a"], "o/b")]), "cyclic"),
        (_spec([_stage("a", ["c"], "o/a"), _stage("b", ["a"], "o/b"), _stage("c", ["b"], "o/c")]), "cyclic"),
        (_spec([_stage("a", ["a"], "o/a")]), "depends on itself"),
        (_spec([_stage("a", ["ghost"], "o/a")]), "unknown stage"),
        (_spec([_stage("a", [], "o/a"), _stage("a", [], "o/b")]), "duplicate stage names"),
        (_spec([_stage("a", [], "o/x"), _stage("b", [], "o/x")]), "overlaps"),
        (_spec([_stage("a", [], "o/x"), _stage("b", [], "o/x/inner")]), "overlaps"),
        (
            _spec([_stage("a", [], "o/x"), _stage("b", [], "o/y", inputs=["o/x/file"])]),
            "does not depend on it",
        ),
        # a read of a parent (or of the whole tree) overlaps the output, in both directions
        (_spec([_stage("a", [], "o/x/y"), _stage("b", [], "o/z", inputs=["o/x"])]), "does not depend on it"),
        (_spec([_stage("a", [], "o/x"), _stage("b", [], "o/z", inputs=["o"])]), "does not depend on it"),
        (_spec([_stage("a", [], "o/x"), _stage("b", [], "o/z", inputs=["."])]), "does not depend on it"),
        (
            _spec([_stage("a", [], "o/x"), _stage("b", [], "o/z", inputs=["O/X/file"])]),
            "does not depend on it",
        ),
        (_spec([_stage("a", [], "o/x/y"), _stage("b", [], "o/x")]), "overlaps"),  # parent after child
        (_spec([_stage("a", [], "o/x"), _stage("b", [], "o/X/y")]), "overlaps"),  # folded
        # an output may not be (or contain) the stage's own code, its own input, or another stage's code
        (_spec([_stage("a", [], "src/a.py")]), "overlaps the code"),
        (_spec([_stage("a", [], "src")]), "overlaps the code"),
        (
            _spec([_stage("a", [], "o/a", code_deps=["uv.lock"]) | {"outputs": ["uv.lock"]}]),
            "overlaps the code",
        ),
        (_spec([_stage("a", [], "src/b.py"), _stage("b", [], "o/b")]), "overlaps the code"),
        (_spec([_stage("a", [], "pipelines/anomaly/params.yaml")]), "overlaps the code or params"),
        (_spec([_stage("a", [], "data/out", inputs=["data"])]), "its own output"),
        (_spec([_stage("a", [], "data", inputs=["data/in.csv"])]), "its own output"),
        # spellings that are one file on a case-insensitive filesystem
        (_spec([_stage("a", [], "o/Out"), _stage("b", [], "o/out")]), "case-insensitively"),
        (_spec([_stage("a", [], "o/Out"), _stage("b", [], "O/out")]), "case-insensitively"),
        (_spec([_stage("a", [], "o/a", code_deps=["src/A.py", "src/a.py"])]), "case-insensitively"),
        (_spec([_stage("a", [], "o/a", code_deps=["UV.lock"])]), "case-insensitively"),  # vs common
        (_spec([_stage("a", [], "../out")]), "project-relative"),
        (_spec([_stage("a", [], "/abs/out")]), "project-relative"),
        (_spec([_stage("a", [], "o/a", code_deps=["../secret.py"])]), "project-relative"),
        (_spec([_stage("a", [], "o/a", code_deps=["a/../../b.py"])]), "project-relative"),
        (_spec([_stage("a", [], "o/a", inputs=["../data.csv"])]), "project-relative"),
        (_spec([_stage("a", [], "o/a", inputs=["sha256:abc"])]), "malformed digest"),
        (_spec([_stage("a", [], "o/a", params=["not a key"])]), "dotted keys"),
        (_spec([_stage("a", [], "o/a", params=["train..x"])]), "dotted keys"),
        (_spec([_stage("a", [], "o/a", params=["x", "x"])]), "duplicate"),
        (_spec([_stage("a", [], "o/a", code_deps=[])]), "at least 1"),
        (_spec([_stage("a", [], "o/a", outputs=[])]), "at least 1"),
        (_spec([]), "at least 1"),
        ({**spec_doc(), "params_file": "../p.yaml"}, "project-relative"),
        ({**spec_doc(), "common_code_deps": ["/etc/passwd"]}, "project-relative"),
        ({**spec_doc(), "unknown": 1}, "Extra inputs"),
        (_spec([{**_stage("a", [], "o/a"), "cmd": "rm -rf /"}]), "Extra inputs"),
    ],
)
def test_pipeline_spec_rejects_invalid_graphs_and_paths(doc: dict[str, Any], fragment: str) -> None:
    assert fragment in _error(doc)


# --- the stage cache key

CODE = {"uv.lock": D1, "src/split.py": D2, "src/train.py": D3, "src/predict.py": D4}


def _spec_model() -> PipelineSpec:
    spec = parse_document(spec_doc())
    assert isinstance(spec, PipelineSpec)
    return spec


def _train_key(**over: Any) -> str:
    args: dict[str, Any] = {
        "code_digests": {p: CODE[p] for p in ("uv.lock", "src/train.py")},
        "params": {"train.n_estimators": 100, "device": "cpu"},
        "input_digests": {"work/split/train.csv": D1, D4: D4},
    }
    args.update(over)
    return stage_cache_key(_spec_model(), "train", **args)


def test_cache_key_is_deterministic_and_order_independent() -> None:
    key = _train_key()
    assert key == _train_key()
    assert key.startswith("sha256:") and len(key) == 71
    assert key == _train_key(
        code_digests={"src/train.py": D3, "uv.lock": D1},
        params={"device": "cpu", "train.n_estimators": 100},
        input_digests={D4: D4, "work/split/train.csv": D1},
    )


def test_cache_key_changes_with_each_of_code_params_and_inputs() -> None:
    base = _train_key()
    keys = {
        "code": _train_key(code_digests={"uv.lock": D1, "src/train.py": D2}),
        "common code": _train_key(code_digests={"uv.lock": D2, "src/train.py": D3}),
        "param value": _train_key(params={"train.n_estimators": 101, "device": "cpu"}),
        "param type": _train_key(params={"train.n_estimators": 100.0, "device": "cpu"}),
        "input digest": _train_key(input_digests={"work/split/train.csv": D2, D4: D4}),
    }
    assert base not in keys.values()
    assert len(set(keys.values())) == len(keys)


def test_cache_key_depends_on_the_stage_name_and_its_own_declaration_only() -> None:
    spec = _spec_model()
    a = stage_cache_key(
        spec,
        "predict",
        code_digests={"uv.lock": D1, "src/predict.py": D4},
        params={},
        input_digests={"work/model": D1},
    )
    b = stage_cache_key(
        spec,
        "predict",
        code_digests={"uv.lock": D1, "src/predict.py": D4},
        params={},
        input_digests={"work/model": D1},
    )
    assert a == b
    # same pieces under another stage name is another key
    renamed = parse_document(
        _spec(
            [
                _stage("split", [], "work/split"),
                _stage("predict2", ["split"], "work/p", inputs=["work/split"]),
            ]
        )
    )
    assert isinstance(renamed, PipelineSpec)
    k1 = stage_cache_key(
        renamed,
        "predict2",
        code_digests={"uv.lock": D1, "src/predict2.py": D4},
        params={},
        input_digests={"work/split": D1},
    )
    k2 = stage_cache_key(
        renamed, "split", code_digests={"uv.lock": D1, "src/split.py": D4}, params={}, input_digests={}
    )
    assert k1 != k2


@pytest.mark.parametrize(
    ("over", "fragment"),
    [
        ({"code_digests": {"uv.lock": D1}}, "missing"),  # a code dependency left out
        ({"code_digests": {"uv.lock": D1, "src/train.py": D3, "src/extra.py": D2}}, "undeclared"),
        ({"code_digests": {"uv.lock": D1, "src/train.py": "not-a-digest"}}, "sha256 digests"),
        ({"params": {"train.n_estimators": 100}}, "missing"),  # a param left out
        ({"params": {"train.n_estimators": 100, "device": "cpu", "train.seed": 1}}, "undeclared"),
        ({"input_digests": {"work/split/train.csv": D1}}, "missing"),
        ({"input_digests": {"work/split/train.csv": D1, D4: D4, "other": D1}}, "undeclared"),
    ],
)
def test_cache_key_refuses_a_piece_that_does_not_match_the_declaration(
    over: dict[str, Any], fragment: str
) -> None:
    with pytest.raises(PipelineSpecError, match=fragment):
        _train_key(**over)


def test_unknown_stage_is_refused() -> None:
    with pytest.raises(PipelineSpecError, match="unknown stage"):
        stage_cache_key(_spec_model(), "nope", code_digests={}, params={}, input_digests={})


def test_select_params_picks_dotted_keys_and_subtrees() -> None:
    doc = {"train": {"n_estimators": 100, "seed": 1}, "device": "cpu", "other": {"x": 1}}
    assert select_params(doc, ["train.n_estimators", "device"]) == {
        "train.n_estimators": 100,
        "device": "cpu",
    }
    assert select_params(doc, ["train"]) == {"train": {"n_estimators": 100, "seed": 1}}
    with pytest.raises(PipelineSpecError, match=r"train\.missing"):
        select_params(doc, ["train.missing"])
    with pytest.raises(PipelineSpecError, match=r"device\.x"):
        select_params(doc, ["device.x"])


def test_code_digest_is_order_independent_and_covers_every_file() -> None:
    assert code_digest({"a": D1, "b": D2}) == code_digest({"b": D2, "a": D1})
    assert code_digest({"a": D1, "b": D2}) != code_digest({"a": D1, "b": D3})
    assert code_digest({"a": D1}) != code_digest({"a": D1, "b": D2})
    spec = _spec_model()
    whole = pipeline_code_digest(spec, CODE)
    assert whole == pipeline_code_digest(spec, dict(reversed(list(CODE.items()))))
    assert whole != pipeline_code_digest(spec, {**CODE, "src/predict.py": D1})
    with pytest.raises(PipelineSpecError, match="missing"):
        pipeline_code_digest(spec, {k: v for k, v in CODE.items() if k != "src/predict.py"})


def test_only_the_stages_whose_inputs_changed_get_a_new_key(tmp_path: Path) -> None:
    """The point of the cache key: editing one stage's code changes that stage's key and nothing else."""
    spec = parse_document(
        {
            "schema_version": "factory.pipeline.spec/v1",
            "case": "anomaly",
            "params_file": "params.yaml",
            "common_code_deps": ["uv.lock"],
            "stages": [
                {
                    "name": "a",
                    "code_deps": ["src/a.py"],
                    "params": ["a"],
                    "inputs": ["in.txt"],
                    "outputs": ["out/a"],
                },
                {
                    "name": "b",
                    "depends_on": ["a"],
                    "code_deps": ["src/b.py"],
                    "params": ["b"],
                    "inputs": ["out/a"],
                    "outputs": ["out/b"],
                },
                {"name": "c", "code_deps": ["src/c.py"], "outputs": ["out/c"]},
            ],
        }
    )
    assert isinstance(spec, PipelineSpec)
    for rel, text in {
        "uv.lock": "lock",
        "src/a.py": "a",
        "src/b.py": "b",
        "src/c.py": "c",
        "in.txt": "in",
        "out/a/x.txt": "x",
    }.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    params = {"a": {"k": 1}, "b": {"k": 2}}

    def keys(p: dict[str, Any] = params) -> dict[str, str]:
        return {s: stage_cache_key_from_files(spec, s, tmp_path, p) for s in "abc"}

    base = keys()
    assert keys() == base
    (tmp_path / "src/b.py").write_text("b2")  # code of b
    after_b = keys()
    assert after_b["a"] == base["a"] and after_b["c"] == base["c"] and after_b["b"] != base["b"]
    (tmp_path / "out/a/x.txt").write_text("y")  # output of a, input of b
    after_out = keys()
    assert after_out["b"] != after_b["b"] and after_out["a"] == after_b["a"]
    (tmp_path / "uv.lock").write_text("lock2")  # common code: every stage
    after_lock = keys()
    assert all(after_lock[s] != after_out[s] for s in "abc")
    changed_params = keys({"a": {"k": 1}, "b": {"k": 3}})  # param of b
    assert changed_params["b"] != after_lock["b"] and changed_params["a"] == after_lock["a"]
    (tmp_path / "in.txt").unlink()
    with pytest.raises(PipelineSpecError, match="does not exist"):
        keys()


# ----------------------------------------------------------------------------- schema export

NEW_SCHEMAS = {
    "factory.candidate/v2": "candidate.v2.schema.json",
    "factory.trial/v2": "trial.v2.schema.json",
    "factory.contract.experiment/v2": "contract.experiment.v2.schema.json",
    "factory.pipeline.spec/v1": "pipeline.spec.v1.schema.json",
}


def test_export_emits_the_new_schemas_next_to_v1() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        written = export_schemas(Path(tmp))
        for version, name in NEW_SCHEMAS.items():
            assert written[version].name == name
            schema = json.loads(written[version].read_text())
            assert schema["$id"] == f"https://mlops-factory.local/schemas/{version}.json"
            assert schema["properties"]["schema_version"]["const"] == version
            assert schema["additionalProperties"] is False
        cand = json.loads(written["factory.candidate/v2"].read_text())
        assert "dvc_lock" not in cand["properties"]
        assert {"inference_backend", "pipeline"} <= set(cand["required"])
        v1 = json.loads(written["factory.candidate/v1"].read_text())
        assert "dvc_lock" in v1["properties"] and "inference_backend" not in v1["properties"]
        # v1 versions are still exported under their old names
        assert {"factory.candidate/v1", "factory.trial/v1", "factory.contract.experiment/v1"} <= set(written)


def test_digest_json_of_a_v2_document_is_its_content_digest() -> None:
    doc = parse_document(candidate_v2())
    assert doc.content_digest() == digest_json(doc.model_dump(mode="python", by_alias=True))
    assert "digest" not in CandidateManifestV2.model_fields  # a document never stores its own digest


# ----------------------------------------------------------------------------- digest_path


def _tree(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


def test_directory_digest_ignores_caches_and_finder_files(tmp_path: Path) -> None:
    _tree(tmp_path, {"out/a.txt": "a", "out/sub/b.txt": "b"})
    base = digest_path(tmp_path, "out")
    _tree(
        tmp_path,
        {
            "out/__pycache__/x.cpython-312.pyc": "junk",
            "out/sub/__pycache__/y.pyc": "junk",
            "out/sub/mod.pyc": "junk",
            "out/.DS_Store": "finder",
            "out/sub/.DS_Store": "finder",
        },
    )
    assert digest_path(tmp_path, "out") == base
    (tmp_path / "out/__pycache__/x.cpython-312.pyc").write_text("different junk")
    assert digest_path(tmp_path, "out") == base
    # real content still counts, in any directory, and a source file next to a .pyc is not ignored
    (tmp_path / "out/sub/b.txt").write_text("B")
    assert digest_path(tmp_path, "out") != base
    (tmp_path / "out/sub/b.txt").write_text("b")
    assert digest_path(tmp_path, "out") == base
    (tmp_path / "out/sub/mod.py").write_text("x = 1\n")
    assert digest_path(tmp_path, "out") != base


def test_a_file_named_like_an_ignored_one_is_hashed_when_named_directly(tmp_path: Path) -> None:
    _tree(tmp_path, {"x.pyc": "1"})
    first = digest_path(tmp_path, "x.pyc")
    (tmp_path / "x.pyc").write_text("2")
    assert digest_path(tmp_path, "x.pyc") != first


def test_directory_digest_includes_empty_directories(tmp_path: Path) -> None:
    """Chosen behaviour: an empty directory is part of the output, so it changes the digest."""
    _tree(tmp_path, {"out/a.txt": "a"})
    base = digest_path(tmp_path, "out")
    (tmp_path / "out/empty").mkdir()
    with_empty = digest_path(tmp_path, "out")
    assert with_empty != base
    assert digest_path(tmp_path, "out") == with_empty  # deterministic
    (tmp_path / "out/empty/__pycache__").mkdir()  # only ignored content: still just an empty directory
    assert digest_path(tmp_path, "out") == with_empty
    (tmp_path / "out/empty2/deeper").mkdir(parents=True)
    assert digest_path(tmp_path, "out") not in (base, with_empty)
    # a directory with a file is not "empty"; creating the file replaces the empty entry
    (tmp_path / "out/empty/f.txt").write_text("f")
    assert digest_path(tmp_path, "out") != with_empty
    # an empty directory differs from a missing one and from an empty file of the same name
    fresh = tmp_path / "other"
    (fresh / "out").mkdir(parents=True)
    assert digest_path(fresh, "out") != base


def test_directory_digest_is_independent_of_creation_order(tmp_path: Path) -> None:
    one, two = tmp_path / "one", tmp_path / "two"
    for rel in ("o/b.txt", "o/a.txt", "o/z/c.txt"):
        _tree(one, {rel: rel})
    for rel in ("o/z/c.txt", "o/a.txt", "o/b.txt"):
        _tree(two, {rel: rel})
    assert digest_path(one, "o") == digest_path(two, "o")


def test_symlinks_are_refused(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    outside = tmp_path / "outside"
    _tree(root, {"out/a.txt": "a", "real/r.txt": "r"})
    _tree(outside, {"secret.txt": "s", "dir/x.txt": "x"})
    ok = digest_path(root, "out")

    (root / "out/escape.txt").symlink_to(outside / "secret.txt")  # file link out of the tree
    with pytest.raises(PipelineSpecError, match="symlink"):
        digest_path(root, "out")
    (root / "out/escape.txt").unlink()
    (root / "out/dirlink").symlink_to(outside / "dir")  # directory link out of the tree
    with pytest.raises(PipelineSpecError, match="symlink"):
        digest_path(root, "out")
    (root / "out/dirlink").unlink()
    (root / "out/inside.txt").symlink_to(root / "real/r.txt")  # even a link that stays inside is not followed
    with pytest.raises(PipelineSpecError, match="symlink"):
        digest_path(root, "out")
    (root / "out/inside.txt").unlink()
    assert digest_path(root, "out") == ok  # without the links, as before

    (root / "link").symlink_to(outside / "dir")  # the named path itself, or a parent of it
    with pytest.raises(PipelineSpecError, match="symlink"):
        digest_path(root, "link")
    with pytest.raises(PipelineSpecError, match="symlink"):
        digest_path(root, "link/x.txt")
    (root / "filelink").symlink_to(outside / "secret.txt")
    with pytest.raises(PipelineSpecError, match="symlink"):
        digest_path(root, "filelink")
    # a dangling link is refused as well, not reported as "does not exist"
    (root / "dangling").symlink_to(outside / "nothing")
    with pytest.raises(PipelineSpecError, match="symlink"):
        digest_path(root, "dangling")


def test_a_root_reached_through_a_symlink_still_works(tmp_path: Path) -> None:
    """The project root itself may sit behind a link (on macOS /tmp and /var are); only entries count."""
    real = tmp_path / "real"
    _tree(real, {"out/a.txt": "a"})
    alias = tmp_path / "alias"
    alias.symlink_to(real)
    assert digest_path(alias, "out") == digest_path(real, "out")


def test_cache_key_from_files_refuses_a_symlinked_input(tmp_path: Path) -> None:
    spec = parse_document(
        {
            "schema_version": "factory.pipeline.spec/v1",
            "case": "anomaly",
            "params_file": "params.yaml",
            "stages": [
                {"name": "a", "code_deps": ["src/a.py"], "inputs": ["in.txt"], "outputs": ["out/a"]},
            ],
        }
    )
    assert isinstance(spec, PipelineSpec)
    root = tmp_path / "p"
    _tree(root, {"src/a.py": "a"})
    secret = _tree(tmp_path / "x", {"s.txt": "secret"}) / "s.txt"
    (root / "in.txt").symlink_to(secret)
    with pytest.raises(PipelineSpecError, match="symlink"):
        stage_cache_key_from_files(spec, "a", root, {})


@pytest.mark.parametrize("rel", ["../outside/f.txt", "out/../../outside/f.txt", "/etc/hosts"])
def test_a_path_that_leaves_the_project_root_is_refused(tmp_path: Path, rel: str) -> None:
    root = tmp_path / "proj"
    _tree(root, {"out/a.txt": "a"})
    _tree(tmp_path / "outside", {"f.txt": "x"})
    with pytest.raises(PipelineSpecError, match="outside the project root"):
        digest_path(root, rel)
