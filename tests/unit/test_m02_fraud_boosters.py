"""M02-S1: the XGBoost / LightGBM fraud models change none of the fraud constraints.

The forbidden features, the time-consistent as-of features, the dev-only evaluation and the human-owned
review capacity and loss are the pipeline's, and every stage model reaches them through the same objects.
These tests pin that (and the registration, the params bounds, the stage dependencies and the freeze
refusals that are checkable without a model).

Booster rule (M01): xgboost and lightgbm are fitted or loaded only in a process that never imported torch,
and a pytest(-xdist) worker may have imported it. Nothing here fits or loads a booster: every check either
stops before the library is called (shape, params, contract refusals) or never needs one. The tests that
train, freeze, load and serve a booster run in a fresh interpreter in
tests/integration/test_m02_fraud_boosters.py.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from sklearn.utils.class_weight import compute_class_weight

from mlops_factory.cases.fraud_demo import (
    BOOSTER_MODELS,
    MODEL_DIRS,
    MODELS,
    PARAMS,
    STAGE_DEPS,
    STAGE_MODEL_DIRS,
    STAGE_MODELS,
    candidate,
    evaldata,
    models,
)
from mlops_factory.cases.fraud_demo import features as ft
from mlops_factory.cases.fraud_demo import pipeline as fp
from mlops_factory.contracts.contracts import (
    DataContract,
    ExperimentContract,
    ExperimentContractV2,
    TuningObjective,
)
from mlops_factory.contracts.registry import load_document
from mlops_factory.lineage import freeze as fz
from mlops_factory.loops.experiment import scope
from mlops_factory.orchestration.spec import load_pipeline_yaml
from mlops_factory.profiles import PROFILES
from mlops_factory.testing import fraud_demo as fraud_project
from mlops_factory.tuning import space as tuning_space

REPO = Path(__file__).resolve().parents[2]
CONTRACTS = REPO / "contracts" / "cases" / "fraud_demo"
BOOSTER_IDS = ("xgboost", "lightgbm")
LIBRARY_FIELDS = {"xgboost", "lightgbm"}


def _y(pos: int, neg: int) -> np.ndarray:
    return np.array([1] * pos + [0] * neg, dtype=np.int64)


# ----------------------------------------------------------------------------- registration


def test_stage_models_add_exactly_the_two_boosters_and_leave_the_m5_models_alone() -> None:
    # the M5 set (candidate.v1, the 12 frozen candidates) is byte-for-byte the same mapping as before
    assert MODELS == {"baseline": "amount-rule", "logreg": "logreg-weighted", "hgb": "hgb-weighted"}
    assert BOOSTER_MODELS == {"xgboost": "xgboost", "lightgbm": "lightgbm"}
    assert STAGE_MODELS == {**MODELS, **BOOSTER_MODELS}
    assert list(STAGE_MODELS)[:3] == list(MODELS)  # the M5 models keep their place and order
    assert {v: k for k, v in STAGE_MODELS.items()} == STAGE_MODEL_DIRS
    assert {v: k for k, v in MODELS.items()} == MODEL_DIRS  # v1 lookups never resolve a booster
    assert not set(BOOSTER_MODELS) & set(MODELS)
    assert models.BOOSTERS == BOOSTER_IDS


def test_booster_ids_families_and_loaders_are_the_experiment_v2_contract() -> None:
    v2 = load_document(CONTRACTS / "experiment.v2.yaml", expect=ExperimentContractV2)
    assert isinstance(v2, ExperimentContractV2)
    by_id = {m.id: m for m in v2.models}
    assert set(by_id) == set(STAGE_MODELS.values())  # the contract names every stage model, no other
    for model_id in BOOSTER_IDS:
        spec = by_id[model_id]
        assert spec.role == "comparison"  # a booster is never the baseline
        assert spec.family == models.FAMILIES[model_id]
        file_name, loader = models.MODEL_FILES[model_id]
        assert loader == spec.loader
        # the file name's extension is the one the freeze path accepts for that loader (native format only)
        assert Path(file_name).suffix == fz.BOOSTER_LOADER_SUFFIX[loader]
        assert models.TRUSTED_TYPES[model_id] == ()  # no skops types: not a skops archive
    assert models.MODEL_FILES["xgboost"] == ("model.ubj", "xgboost_ubj")
    assert models.MODEL_FILES["lightgbm"] == ("model.txt", "lightgbm_text")
    # the baseline and the sklearn comparisons keep their loaders
    for model_id in ("amount-rule", "logreg-weighted", "hgb-weighted"):
        assert models.MODEL_FILES[model_id][1] == by_id[model_id].loader


def test_the_v1_contract_still_lists_only_the_three_m5_models() -> None:
    v1 = load_document(CONTRACTS / "experiment.yaml", expect=ExperimentContract)
    assert isinstance(v1, ExperimentContract)
    assert [m.id for m in v1.models] == list(MODELS.values())
    assert set(m.id for m in v1.models) | set(BOOSTER_IDS) == set(STAGE_MODELS.values())


# ----------------------------------------------------------------------------- params and bounds


@pytest.mark.parametrize("model_dir", BOOSTER_IDS)
def test_booster_params_in_params_yaml_validate_inside_the_m01_bounds(model_dir: str) -> None:
    given = PARAMS["train"][model_dir]
    assert given == models.DEFAULTS[model_dir]  # the adapter's defaults and the shipped params agree
    assert (
        yaml.safe_load((REPO / "pipelines" / "fraud_demo" / "params.yaml").read_text())["train"][model_dir]
        == given
    )
    y = _y(30, 270)
    params = models.booster_params(model_dir, given, seed=PARAMS["train"]["seed"], y=y)
    assert params.library == model_dir
    assert params.objective == "binary"
    assert params.seed == PARAMS["train"]["seed"] == 0
    # the stage's thread count is one, inside the profile limit; the class weight is the derived imbalance
    assert params.n_jobs == models.BOOSTER_THREADS == 1 <= PROFILES[models.BOOSTER_PROFILE].cpu_threads
    assert params.scale_pos_weight == pytest.approx(270 / 30)
    # every configured name is a field of M01's bounded model (nothing is passed around it)
    fields = set(type(params).model_fields)
    assert set(given) - {"class_weight"} <= fields
    # the library cannot be switched by params: the model id decides
    assert type(params).__name__ == ("XGBoostParams" if model_dir == "xgboost" else "LightGBMParams")


def test_balanced_weight_is_the_weight_sklearn_gives_the_positive_class() -> None:
    for pos, neg in ((30, 270), (7, 993), (500, 500)):
        y = _y(pos, neg)
        w = compute_class_weight("balanced", classes=np.array([0, 1]), y=y)  # an independent source
        assert models.balanced_weight(y) == pytest.approx(w[1] / w[0])
    with pytest.raises(ValueError, match="both classes"):
        models.balanced_weight(_y(0, 10))
    with pytest.raises(ValueError, match="both classes"):
        models.balanced_weight(_y(10, 0))


@pytest.mark.parametrize(
    ("model_dir", "name", "bad"),
    [
        ("xgboost", "max_depth", 0),
        ("xgboost", "max_depth", 13),
        ("xgboost", "learning_rate", 0.0),
        ("xgboost", "learning_rate", 1.5),
        ("xgboost", "n_estimators", 0),
        ("xgboost", "n_estimators", 2001),
        ("xgboost", "subsample", 0.2),
        ("xgboost", "colsample_bytree", 1.1),
        ("xgboost", "reg_lambda", -1.0),
        ("xgboost", "min_child_weight", 101.0),
        ("xgboost", "learning_rate", float("nan")),
        ("xgboost", "n_estimators", True),
        ("xgboost", "max_depth", 3.5),
        ("lightgbm", "num_leaves", 1),
        ("lightgbm", "num_leaves", 257),
        ("lightgbm", "min_data_in_leaf", 0),
        ("lightgbm", "feature_fraction", 0.1),
        ("lightgbm", "bagging_fraction", 1.5),
        ("lightgbm", "lambda_l2", -0.1),
        ("lightgbm", "learning_rate", float("inf")),
        ("lightgbm", "n_estimators", 10_000),
        ("lightgbm", "n_estimators", True),
    ],
)
def test_out_of_range_or_wrong_typed_booster_params_are_refused(model_dir: str, name: str, bad: Any) -> None:
    ok = models.booster_params(model_dir, PARAMS["train"][model_dir], seed=0, y=_y(30, 270))
    assert ok is not None
    with pytest.raises(ValueError, match="refused"):
        models.booster_params(model_dir, {**PARAMS["train"][model_dir], name: bad}, seed=0, y=_y(30, 270))


@pytest.mark.parametrize("model_dir", BOOSTER_IDS)
def test_unknown_stage_owned_and_cross_library_params_are_refused(model_dir: str) -> None:
    base = dict(PARAMS["train"][model_dir])
    other = "lightgbm" if model_dir == "xgboost" else "xgboost"
    foreign = next(k for k in PARAMS["train"][other] if k not in base and k != "class_weight")
    for unknown in ("gamma", "num_threads", "nthread", "device", foreign, "tree_method_x"):
        with pytest.raises(ValueError, match="refused"):
            models.booster_params(model_dir, {**base, unknown: 1}, seed=0, y=_y(30, 270))
    # what the stage owns cannot be set (seed is the contract's, the weight is derived, one thread)
    for owned in ("seed", "n_jobs", "objective", "scale_pos_weight"):
        with pytest.raises(ValueError, match="set by the stage"):
            models.booster_params(model_dir, {**base, owned: 1}, seed=0, y=_y(30, 270))
    with pytest.raises(ValueError, match="class_weight"):
        models.booster_params(model_dir, {**base, "class_weight": "weighted"}, seed=0, y=_y(30, 270))
    # class_weight "none" is a real choice: no weight; "balanced" derives it
    none = models.booster_params(model_dir, {**base, "class_weight": "none"}, seed=0, y=_y(30, 270))
    assert none.scale_pos_weight is None


@pytest.mark.parametrize("model_dir", BOOSTER_IDS)
def test_an_imbalance_above_the_weight_bound_is_refused_not_clamped(model_dir: str) -> None:
    base = PARAMS["train"][model_dir]
    at_bound = models.booster_params(model_dir, base, seed=0, y=_y(1, 1000))
    assert at_bound.scale_pos_weight == 1000.0
    with pytest.raises(ValueError, match="refused"):  # 1001 : 1 would need a weight M01 does not allow
        models.booster_params(model_dir, base, seed=0, y=_y(1, 1001))


def test_the_tuning_section_of_experiment_v2_cannot_name_the_acceptance_split() -> None:
    v2 = load_document(CONTRACTS / "experiment.v2.yaml", expect=ExperimentContractV2)
    assert isinstance(v2, ExperimentContractV2)
    assert v2.tuning.objective.split == "dev_validation"
    assert "受入集合の参照" in v2.forbidden_changes
    for split in ("acceptance", "holdout", "test"):
        with pytest.raises(ValueError):
            TuningObjective.model_validate(
                {"split": split, "metric": "average_precision", "direction": "maximize"}
            )
    # the experiment budget (trials, minutes, cost) is the v1 contract's, not widened for the boosters
    v1 = load_document(CONTRACTS / "experiment.yaml", expect=ExperimentContract)
    assert isinstance(v1, ExperimentContract)
    assert v2.budgets == v1.budgets and v2.seeds == v1.seeds


# ----------------------------------------------------------------------------- human-owned values


def test_human_owned_values_and_statuses_are_the_m5_ones_and_not_tunable() -> None:
    t = PARAMS["train"]
    assert t["review_share"] == 0.02 and t["missed_fraud_cost"] == 20.0
    assert t["review_cap_status"] == "proposal_pending_business_owner"
    assert t["missed_fraud_cost_status"] == "synthetic_assumption_pending_business_owner"
    for model_dir in BOOSTER_IDS:  # a booster section carries no value that people own
        for name in t[model_dir]:
            assert name not in tuning_space.HUMAN_OWNED_NAMES
            assert not name.endswith(tuning_space.HUMAN_OWNED_SUFFIXES)
    paths = {x.path for x in scope.TUNABLES["fraud_demo"]}
    assert {"train.xgboost.class_weight", "train.lightgbm.class_weight"} <= paths
    for path in paths:  # nothing tunable is a human decision, a status or the seed
        leaf = path.rsplit(".", 1)[-1]
        assert leaf not in tuning_space.HUMAN_OWNED_NAMES and path != scope.SEED
    for x in scope.TUNABLES["fraud_demo"]:
        assert x.model in STAGE_MODELS  # a tunable names a stage model directory
    # the booster tunables are allowed by the v1 contract the loop reads today and by the v2 contract
    v1 = load_document(CONTRACTS / "experiment.yaml", expect=ExperimentContract)
    v2 = load_document(CONTRACTS / "experiment.v2.yaml", expect=ExperimentContractV2)
    assert isinstance(v1, ExperimentContract) and isinstance(v2, ExperimentContractV2)
    for x in scope.TUNABLES["fraud_demo"]:
        assert x.allowed_change in v1.allowed_changes and x.allowed_change in v2.allowed_changes


# ----------------------------------------------------------------------------- leak guards reach boosters


@pytest.fixture(scope="module")
def staged(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """A fixture project staged up to the features (no model is trained in this process)."""
    base = tmp_path_factory.mktemp("m02-unit")
    root = fraud_project.make_project(base)
    fraud_project.stage_inputs(root)
    yield root
    shutil.rmtree(base, ignore_errors=True)


def test_the_data_contract_forbids_every_column_the_boosters_could_leak_and_features_exclude_them() -> None:
    data = load_document(CONTRACTS / "data.yaml", expect=DataContract)
    assert isinstance(data, DataContract)
    forbidden = set(data.forbidden_features)
    assert forbidden >= set(ft.FORBIDDEN_COLUMNS) and forbidden  # fraud_scenario, label meta, the target...
    assert not forbidden & set(ft.FEATURE_NAMES)  # the matrix a booster is fitted on has none of them
    assert not forbidden & set(ft.INPUT_COLUMNS)
    assert len(ft.FEATURE_NAMES) == len(set(ft.FEATURE_NAMES)) > 5


@pytest.mark.parametrize("model_id", ["xgboost", "lightgbm"])
def test_a_booster_cannot_be_fitted_on_a_matrix_with_another_column_set(model_id: str) -> None:
    k = len(ft.FEATURE_NAMES)
    y = _y(20, 80)
    rng = np.random.default_rng(0)
    good = rng.normal(size=(100, k))
    for width in (k - 1, k + 1, 2 * k):  # one column fewer, one extra (a leaked column), a doubled matrix
        with pytest.raises(ValueError, match="feature matrix"):
            models.fit(model_id, rng.normal(size=(100, width)), y, seed=0, params=models.DEFAULTS[model_id])
    with pytest.raises(ValueError, match="both classes"):  # a single class cannot be fitted
        models.fit(model_id, good, np.zeros(100, dtype=np.int64), seed=0, params=models.DEFAULTS[model_id])
    with pytest.raises(ValueError, match="both classes"):  # labels other than 0/1 (an unknown -1) are refused
        models.fit(model_id, good, np.where(np.arange(100) < 50, -1, 1), seed=0, params={})
    scorer = models.BoosterScorer(object())
    with pytest.raises(ValueError, match="feature matrix"):  # scoring rejects a wrong width too
        scorer.score(rng.normal(size=(3, k + 1)))


@pytest.mark.parametrize("column", sorted(ft.FORBIDDEN_COLUMNS))
def test_the_train_stage_refuses_a_forbidden_feature_before_any_model_is_fitted(
    staged: Path, tmp_path: Path, column: str
) -> None:
    root = tmp_path / "proj"
    shutil.copytree(staged, root, symlinks=True)
    work = fraud_project.work(root)
    params = fraud_project.params(root)
    params = {**params, "features": [*params["features"], column]}
    before = sorted(p.name for p in (work / "model").glob("*")) if (work / "model").exists() else []
    from mlops_factory.data.validate import LeakageError

    with pytest.raises(LeakageError):
        fp.train(root, work, params, tracking=None)
    after = sorted(p.name for p in (work / "model").glob("*")) if (work / "model").exists() else []
    assert after == before == []  # nothing was written, for the boosters or any other model


def test_every_stage_model_is_trained_on_the_same_prepared_rows_and_features(
    staged: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`train` hands ONE `Prepared` (the as-of features, the rows whose label was known at the cutoff, the
    point-in-time and request-parity checks) to every model of STAGE_MODELS: the boosters get exactly what
    the sklearn models get, so the guards cannot be bypassed by a model. No model is fitted here."""
    root = tmp_path / "proj"
    shutil.copytree(staged, root, symlinks=True)
    seen: list[tuple[str, int, str, str, str]] = []

    def stub(
        paths: Any, work: Path, model_dir: str, model_id: str, tp: Any, prep: fp.Prepared, *a: Any, **k: Any
    ) -> dict[str, Any]:
        import hashlib

        x_fit = np.ascontiguousarray(prep.x[prep.fit_idx])
        seen.append(
            (
                model_dir,
                id(prep),
                hashlib.sha256(x_fit.tobytes()).hexdigest(),
                hashlib.sha256(np.ascontiguousarray(prep.y_fit).tobytes()).hexdigest(),
                model_id,
            )
        )
        metric = {"status": "ok", "value": 0.5}
        return {
            "model_id": model_id,
            "trial_key": f"k-{model_dir}",
            "threshold": {"threshold": 0.5},
            "dev_metrics": {"average_precision": metric, "recall_at_daily_review_cap": metric},
        }

    monkeypatch.setattr(fp, "_train_one", stub)
    params = fraud_project.params(root)
    # the fixture project may be rendered without booster sections (in-process callers): add them here
    params = {**params, "train": {**params["train"], **{b: PARAMS["train"][b] for b in BOOSTER_IDS}}}
    out = fp.train(root, fraud_project.work(root), params, tracking=object())
    assert [s[0] for s in seen] == list(STAGE_MODELS) == list(out)
    assert [s[4] for s in seen] == list(STAGE_MODELS.values())
    assert len({s[1] for s in seen}) == 1  # one Prepared object
    assert len({s[2] for s in seen}) == 1 and len({s[3] for s in seen}) == 1  # same X and y bytes
    cmp = json.loads((fraud_project.work(root) / "model" / "comparison.json").read_text())
    assert set(cmp["models"]) == set(MODELS)  # the M5 table keeps its exact set of rows
    assert set(cmp["boosters"]) == set(BOOSTER_MODELS)  # the boosters are listed apart, same layout
    for row in (*cmp["models"].values(), *cmp["boosters"].values()):
        assert set(row) == {"model_id", "trial_key", "threshold", "metrics", "minus_baseline"}


def test_a_leaking_history_stops_the_stage_before_any_model_whichever_models_follow(
    staged: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The point-in-time check runs in `prepare`, before `_train_one`: when it fails no model (booster or
    not) is fitted. Simulated by making the as-of check report a leak."""
    root = tmp_path / "proj"
    shutil.copytree(staged, root, symlinks=True)
    fitted: list[str] = []

    def fit_one(*_a: Any, **_k: Any) -> dict[str, Any]:
        fitted.append("fit")
        return {}

    monkeypatch.setattr(fp, "_train_one", fit_one)

    def leak(*_a: Any, **_k: Any) -> int:
        raise ft.va.LeakageError("a future label reached a request")  # the guard's own error type

    monkeypatch.setattr(ft, "check_point_in_time", leak)
    with pytest.raises(ft.va.LeakageError, match="future label"):
        fp.train(root, fraud_project.work(root), fraud_project.params(root), tracking=object())
    assert fitted == []


def test_the_stages_train_a_booster_only_when_the_params_have_its_section() -> None:
    """The committed params have both sections; params without them (what in-process callers use) select
    the M5 models alone, so no booster library is imported."""
    full = {"train": dict(PARAMS["train"])}
    assert fp.stage_models(full) == STAGE_MODELS
    for gone in BOOSTER_IDS:
        partial = {"train": {k: v for k, v in PARAMS["train"].items() if k != gone}}
        selected = fp.stage_models(partial)
        assert gone not in selected and set(selected) == set(STAGE_MODELS) - {gone}
    bare = {"train": {k: v for k, v in PARAMS["train"].items() if k not in BOOSTER_IDS}}
    assert fp.stage_models(bare) == MODELS
    assert fp.stage_models({}) == MODELS
    # the shipped params keep both sections
    shipped = yaml.safe_load((REPO / "pipelines" / "fraud_demo" / "params.yaml").read_text())
    assert fp.stage_models(shipped) == STAGE_MODELS


# ----------------------------------------------------------------------------- stage dependencies


def test_stage_deps_name_the_boosters_code_and_the_rendered_pipeline_is_current() -> None:
    needed = [
        "src/mlops_factory/profiles.py",
        *(
            f"src/mlops_factory/tabular/{m}.py"
            for m in ("__init__", "formats", "io", "params", "process", "train")
        ),
    ]
    for stage in ("train", "predict_dev"):
        deps = set(STAGE_DEPS[stage])
        assert set(needed) <= deps, stage
        assert "src/mlops_factory/tabular/_probe.py" not in deps  # the sacrificial child is not run here
        assert "src/mlops_factory/cases/fraud_demo/models.py" in deps
        for rel in deps:
            if not rel.startswith(".factory/"):
                assert (REPO / rel).is_file(), rel
    spec = load_pipeline_yaml(REPO, "fraud_demo")  # the shipped pipeline.yaml renders STAGE_DEPS
    for stage in ("train", "predict_dev"):
        assert set(STAGE_DEPS[stage]) <= {*spec.stage(stage).code_deps, *spec.stage(stage).inputs}, stage
    shipped = yaml.safe_load((REPO / "pipelines" / "fraud_demo" / "params.yaml").read_text())
    assert shipped["train"] == PARAMS["train"]


def test_booster_params_and_model_files_have_the_right_cache_granularity(tmp_path: Path) -> None:
    """A change of `train.xgboost.*` / `train.lightgbm.*` re-runs `train` (the whole `train` params key is a
    param of the stage) and a retrained model file re-runs `predict_dev` (the model directory is its dep);
    the stages before `train` do not depend on the boosters at all."""
    from mlops_factory.pipelines.runner import render

    render(tmp_path, "fraud_demo")
    spec = load_pipeline_yaml(tmp_path, "fraud_demo")
    stages = {st.name: st for st in spec.stages}
    assert {"train", "device"} <= set(stages["train"].params)  # the whole `train` key is a param of the stage
    assert ".factory/work/fraud_demo/model" in stages["predict_dev"].inputs
    assert stages["train"].outputs == [
        ".factory/work/fraud_demo/model"
    ]  # the booster files are in its outputs
    for stage in ("validate", "split", "features"):
        deps = [*stages[stage].code_deps, *stages[stage].inputs]
        assert not any("tabular" in dep or "models.py" in dep for dep in deps)
    rendered = yaml.safe_load((tmp_path / "pipelines" / "fraud_demo" / "params.yaml").read_text())
    assert rendered["train"]["xgboost"] == PARAMS["train"]["xgboost"]
    assert rendered["train"]["lightgbm"] == PARAMS["train"]["lightgbm"]


def test_the_code_digest_of_every_trial_key_changes_with_the_booster_code(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    for rel in {*STAGE_DEPS["train"], *fp.GENERIC_CODE}:
        if rel.startswith(".factory/"):
            continue
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / rel, root / rel)
    first = fp.code_digest(root)
    assert fp.code_digest(root) == first
    for rel in (
        "src/mlops_factory/tabular/params.py",  # the bounds and determinism settings of the boosters
        "src/mlops_factory/tabular/io.py",
        "src/mlops_factory/tabular/train.py",
        "src/mlops_factory/profiles.py",
        "src/mlops_factory/cases/fraud_demo/models.py",
    ):
        target = root / rel
        original = target.read_bytes()
        target.write_bytes(original + b"\n# changed\n")
        assert fp.code_digest(root) != first, rel
        target.write_bytes(original)
    assert fp.code_digest(root) == first


# ----------------------------------------------------------------------------- freeze refusals (no model)


def test_booster_loaders_are_refused_outside_candidate_v2_and_by_name_and_suffix() -> None:
    for loader, suffix in fz.BOOSTER_LOADER_SUFFIX.items():
        art = fz.ArtifactInput(f"work/x/model{suffix}", f"model/model{suffix}", loader)
        with pytest.raises(fz.FreezeRefused) as info:
            fz._check_names(art)  # v1 path: a booster loader does not exist there
        assert info.value.reason == "disallowed_loader"
        assert fz._check_names(art, v2=True) == suffix
        wrong = fz.ArtifactInput("work/x/model.json", "model/model.json", loader)
        with pytest.raises(fz.FreezeRefused, match="needs"):
            fz._check_names(wrong, v2=True)
        pkl = fz.ArtifactInput("work/x/model.pkl", "model/model.pkl", loader)
        with pytest.raises(fz.FreezeRefused, match="never bundled"):
            fz._check_names(pkl, v2=True)
    assert fz.LOADER_SUFFIX == {  # v1's table is untouched
        "skops": ".skops",
        "safetensors": ".safetensors",
        "npz": ".npz",
        "json": ".json",
    }


@pytest.mark.parametrize(
    ("loader", "name", "content", "why"),
    [
        ("xgboost_ubj", "model.ubj", b"\x80\x04\x95\x10\x00\x00\x00", "pickle"),
        ("xgboost_ubj", "model.ubj", b"PK\x03\x04junk", "not a native model file"),
        ("xgboost_ubj", "model.ubj", b"{not ubjson", "not a native model file"),
        ("xgboost_ubj", "model.ubj", b"", "not a native model file"),
        ("xgboost_ubj", "model.json", b'{"learner": {}}', "needs .ubj"),
        ("xgboost_ubj", "model.txt", b"tree\nversion=v4\n", "needs .ubj"),
        ("lightgbm_text", "model.txt", b"tree\nversion=v4\nnum_class=1\n", "not a native model file"),
        ("lightgbm_text", "model.txt", b"\x93NUMPY\x01\x00", "not a native model file"),
        ("lightgbm_text", "model.txt", b"\x80\x03}q\x00.", "pickle"),
        ("lightgbm_text", "model.ubj", b"{", "needs .txt"),
    ],
)
def test_the_booster_file_check_refuses_pickle_foreign_truncated_and_misnamed_files(
    tmp_path: Path, loader: str, name: str, content: bytes, why: str
) -> None:
    p = tmp_path / name
    p.write_bytes(content)
    with pytest.raises(fz.FreezeRefused) as info:
        fz.check_artifact_file(p, loader)
    assert info.value.reason == "disallowed_file" and why in str(info.value)


def test_a_candidate_v2_needs_the_backend_and_the_artifact_loader_to_agree() -> None:
    from mlops_factory.backends.registry import BackendInfo
    from mlops_factory.contracts.manifests import PipelineProvenance

    prov = PipelineProvenance(
        engine="temporal",
        workflow_id="synthetic-workflow",  # clearly synthetic: no real workflow exists yet (J04)
        stage_cache_keys={"train": "sha256:" + "a" * 64},
        code_digest="sha256:" + "b" * 64,
    )
    xgb = BackendInfo("xgboost", "xgboost", "3.4.1", "ubjson")
    lgb = BackendInfo("lightgbm", "lightgbm", "4.7.0", "lightgbm_text")
    rec = fz._inference_record(fz.V2Inputs(backend=xgb, pipeline=prov), ["xgboost_ubj", "json", "json"])
    assert (rec.kind, rec.library, rec.version, rec.format) == ("xgboost", "xgboost", "3.4.1", "ubjson")
    rec = fz._inference_record(fz.V2Inputs(backend=lgb, pipeline=prov), ["lightgbm_text", "json"])
    assert (rec.kind, rec.format) == ("lightgbm", "lightgbm_text")
    for backend, loaders in (
        (xgb, ["lightgbm_text"]),  # the artifact is LightGBM, the record says XGBoost
        (lgb, ["xgboost_ubj"]),
        (xgb, ["json"]),  # a booster backend with no native booster file
        (xgb, ["xgboost_ubj", "xgboost_ubj"]),  # two model files: ambiguous
        (BackendInfo("sklearn", "scikit-learn", "1.7.0", "skops"), ["xgboost_ubj"]),
    ):
        with pytest.raises(fz.FreezeRefused) as info:
            fz._inference_record(fz.V2Inputs(backend=backend, pipeline=prov), loaders)
        assert info.value.reason == "backend_mismatch", (backend, loaders)
    with pytest.raises(fz.FreezeRefused) as info:  # a hand-written dict is not the backend's own info
        fz._inference_record(fz.V2Inputs(backend={"kind": "xgboost"}, pipeline=prov), ["xgboost_ubj"])  # type: ignore[arg-type]
    assert info.value.reason == "inconsistent_inputs"


def test_a_candidate_v2_without_a_provenance_object_is_refused_not_invented() -> None:
    from mlops_factory.backends.registry import BackendInfo

    xgb = BackendInfo("xgboost", "xgboost", "3.4.1", "ubjson")
    for missing in (None, {"engine": "temporal", "workflow_id": "w1"}, "workflow-1"):
        with pytest.raises(fz.FreezeRefused) as info:
            fz._check_provenance(fz.V2Inputs(backend=xgb, pipeline=missing))  # type: ignore[arg-type]
        assert info.value.reason == "provenance_missing"


def test_freeze_candidate_refuses_before_anything_is_registered_or_read(tmp_path: Path) -> None:
    """Refusals that need no model: they come before the tracking store is touched (tracking is None here,
    so any use would raise a different error) and before any file of the project is read."""
    root = tmp_path / "nowhere"
    for model in ("xgboost", "lightgbm"):
        with pytest.raises(fz.FreezeRefused) as info:
            candidate.freeze_candidate(root, model, None, request_id="r", budget_reservation_id="b")
        assert info.value.reason == "provenance_missing"
    from mlops_factory.contracts.manifests import PipelineProvenance

    prov = PipelineProvenance(
        engine="temporal",
        workflow_id="synthetic-workflow",
        stage_cache_keys={"train": "sha256:" + "a" * 64},
        code_digest="sha256:" + "b" * 64,
    )
    for model in ("hgb", "logreg", "baseline"):  # candidate.v1 models have no pipeline provenance
        with pytest.raises(fz.FreezeRefused) as info:
            candidate.freeze_candidate(
                root, model, None, request_id="r", budget_reservation_id="b", pipeline=prov
            )
        assert info.value.reason == "inconsistent_inputs" and "provenance" in str(info.value)
    for name in ("acceptance", "../operator/acceptance/fraud_demo", "holdout", "xgboost-weighted", ""):
        with pytest.raises(fz.FreezeRefused, match="unknown fraud model"):
            candidate.freeze_candidate(root, name, None, request_id="r", budget_reservation_id="b")
    contract = None  # the dev inputs of a model are read from the dev split only, never an acceptance ref
    for name in ("acceptance", "../operator/acceptance/fraud_demo", "holdout"):
        with pytest.raises(evaldata.EvalDataError, match="unknown model"):
            evaldata.dev_inputs(root, name, contract)  # type: ignore[arg-type]


def test_a_booster_is_never_a_v1_candidate_and_v1_never_carries_a_pipeline() -> None:
    """Fields: v1 documents keep `dvc_lock` and have no backend or pipeline; v2 is the reverse."""
    from mlops_factory.contracts.manifests import CandidateManifest, CandidateManifestV2, ModelArtifact

    assert "dvc_lock" in CandidateManifest.model_fields
    assert not {"inference_backend", "pipeline"} & set(CandidateManifest.model_fields)
    assert "dvc_lock" not in CandidateManifestV2.model_fields
    assert {"inference_backend", "pipeline"} <= set(CandidateManifestV2.model_fields)
    v1_loaders = set(ModelArtifact.model_fields["loader"].annotation.__args__)  # type: ignore[union-attr]
    assert v1_loaders == {"skops", "safetensors", "npz", "json"}  # the v1 artifact type is unchanged
    assert not v1_loaders & set(fz.BOOSTER_LOADER_SUFFIX)
    # the v1 environment record keeps its package list (v1 freezes stay byte-identical)
    assert "xgboost" not in fz.KEY_PACKAGES and "lightgbm" not in fz.KEY_PACKAGES
    assert {"xgboost", "lightgbm"} <= set(fz.KEY_PACKAGES_V2)


# ----------------------------------------------------------------------------- v2 documents: verify and graph


def _v2_doc(*, loader: str, kind: str, fmt: str, version: str = "3.4.1") -> dict[str, Any]:
    import copy

    from mlops_factory.testing import examples as ex

    doc: dict[str, Any] = copy.deepcopy(ex.candidate())
    doc["schema_version"] = "factory.candidate/v2"
    del doc["dvc_lock"]
    doc["model_id"] = "xgboost"
    doc["artifacts"] = [{"path": "model/model.ubj", "digest": "sha256:" + "c" * 64, "loader": loader}]
    doc["inference_backend"] = {"kind": kind, "library": kind, "version": version, "format": fmt}
    d = "sha256:" + "5" * 64
    doc["pipeline"] = {
        "engine": "temporal",
        "workflow_id": "synthetic-workflow",
        "stage_cache_keys": {"train": d},
        "code_digest": d,
    }
    return doc


def test_verify_checks_the_backend_record_against_the_artifacts_of_a_stored_v2_document() -> None:
    from mlops_factory.contracts.manifests import CandidateManifestV2

    ok = CandidateManifestV2.model_validate(_v2_doc(loader="xgboost_ubj", kind="xgboost", fmt="ubjson"))
    assert fz._v2_problems(ok) == []
    cases = {
        # (loader of the one model file, recorded kind, recorded format) -> a fragment of the problem
        ("lightgbm_text", "xgboost", "ubjson"): "needs backend lightgbm/lightgbm_text",
        ("xgboost_ubj", "lightgbm", "lightgbm_text"): "needs backend xgboost/ubjson",
        ("xgboost_ubj", "xgboost", "json"): "needs backend xgboost/ubjson",
        ("json", "xgboost", "ubjson"): "exactly one native booster artifact, found 0",
        ("skops", "lightgbm", "lightgbm_text"): "exactly one native booster artifact, found 0",
    }
    for (loader, kind, fmt), why in cases.items():
        doc = CandidateManifestV2.model_validate(_v2_doc(loader=loader, kind=kind, fmt=fmt))
        problems = fz._v2_problems(doc)
        assert problems and why in " ".join(problems), (loader, kind, fmt, problems)
        assert all(p.startswith("backend: ") for p in problems)
    # a non-booster backend (legacy) has no booster-artifact requirement
    legacy = CandidateManifestV2.model_validate(_v2_doc(loader="skops", kind="legacy", fmt="legacy"))
    assert fz._v2_problems(legacy) == []


def test_the_lineage_graph_knows_the_v2_documents() -> None:
    import copy

    from mlops_factory.contracts.manifests import CandidateManifest, CandidateManifestV2, TrialSpecV2
    from mlops_factory.lineage.graph import graph_from_documents
    from mlops_factory.testing import examples as ex

    cand = CandidateManifestV2.model_validate(_v2_doc(loader="xgboost_ubj", kind="xgboost", fmt="ubjson"))
    trial_doc = {
        "schema_version": "factory.trial/v2",
        "trial_key": cand.run.trial_key,
        "request_id": "req-1",
        "case": "fraud_demo",
        "hypothesis": {"claim": "c", "mechanism": "m", "falsify_if": "f"},
        "baseline_ref": "amount-rule",
        "change": "xgboost",
        "model_id": "xgboost",
        "config": {"seed": 0},
        "seed": 0,
        "device": "cpu",
        "profile": "lite",
        "inputs": {
            "contract_digests": copy.deepcopy(cand.contracts),
            "source_digest": cand.source_snapshot,
            "data_manifest": cand.data_manifest,
            "split_manifest": cand.split_manifest,
        },
        "budget_reservation_id": "res-1",
        "tuning": {
            "study_id": "study-1",
            "trial_number": 0,
            "sampler": "tpe",
            "seed": 0,
            "direction": "maximize",
            "parallelism": 1,
        },
    }
    trial = TrialSpecV2.model_validate(trial_doc)
    v1 = copy.deepcopy(ex.candidate())
    old = CandidateManifest.model_validate(v1)
    docs = {d.content_digest(): d for d in (cand, trial, old)}
    g = graph_from_documents(docs)
    node = g.nodes[cand.content_digest()]
    assert node.kind == "candidate" and node.label == f"candidate.v2 {cand.case}/xgboost (xgboost 3.4.1)"
    assert g.nodes[trial.content_digest()].kind == "trial"
    assert g.nodes[old.content_digest()].kind == "candidate" and g.nodes[
        old.content_digest()
    ].label.startswith(f"candidate {old.case}/")  # the v1 label is unchanged
    relations = {e.relation for e in g.out_edges[cand.content_digest()]}
    assert {"frozen_from", "uses_split"} <= relations  # the v2 candidate has the v1 candidate's edges


def test_a_misspelled_model_section_is_refused_not_silently_dropped() -> None:
    from mlops_factory.cases.fraud_demo.pipeline import TrainError

    ok = {"train": {**PARAMS["train"]}}
    assert fp.stage_models(ok) == STAGE_MODELS
    for typo in ("xgboots", "light_gbm", "XGBoost", "logreg_weighted", "baseline"):
        bad = {"train": {**PARAMS["train"], typo: {"n_estimators": 10}}}
        with pytest.raises(TrainError, match=typo):
            fp.stage_models(bad)
    # scalar settings are not model sections
    assert fp.stage_models({"train": {**PARAMS["train"], "burn_in_days": 3, "seed": 1}}) == STAGE_MODELS
