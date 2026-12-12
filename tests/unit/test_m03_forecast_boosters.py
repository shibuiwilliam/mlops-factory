"""M03-S1: the XGBoost / LightGBM forecast models change none of the forecast constraints.

The rolling-origin dev scheme, the future-leak checks, the seasonal-naive baseline (previous week, same hour),
the fallback for hours with missing lags and the comparison against the baseline are the pipeline's, and every
stage model reaches them through the same objects. These tests pin that: they check what the boosters are
FED (the training matrix, the origins' windows), the refusals that stop the stage before a booster is fitted,
the registration against the experiment contract, the params bounds, the stage dependencies and the freeze
refusals that are checkable without a model.

Booster rule (M01): xgboost and lightgbm are fitted or loaded only in a process that never imported torch,
and a pytest(-xdist) worker may have imported it (the tripwire in tests/conftest.py makes an import here an
error). Nothing here fits or loads a booster: every check either stops before the library is called (shape,
params, contract and time-axis refusals), replaces the booster call by a recording stand-in, or never needs
one. The tests that train, freeze, load and serve a booster run in fresh interpreters in
tests/integration/test_m03_forecast_boosters.py.
"""

from __future__ import annotations

import copy
import json
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from mlops_factory.backends.registry import BackendInfo
from mlops_factory.canonical import digest_file
from mlops_factory.cases.forecast_demo import (
    BOOSTER_MODELS,
    MODEL_DIRS,
    MODELS,
    PARAMS,
    STAGE_DEPS,
    STAGE_MODEL_DIRS,
    STAGE_MODELS,
    boosters,
    candidate,
    evaldata,
    hgb,
    models,
    predictor,
)
from mlops_factory.cases.forecast_demo import features as ft
from mlops_factory.cases.forecast_demo import pipeline as fp
from mlops_factory.cases.forecast_demo.naive import SeasonalNaive
from mlops_factory.contracts.contracts import ExperimentContract, ExperimentContractV2
from mlops_factory.contracts.manifests import PipelineProvenance
from mlops_factory.contracts.registry import load_document
from mlops_factory.data import validate as va
from mlops_factory.interfaces.predictor import PredictorLoadError
from mlops_factory.lineage import freeze as fz
from mlops_factory.orchestration.spec import load_pipeline_yaml
from mlops_factory.pipelines.runner import case_params, render
from mlops_factory.profiles import PROFILES
from mlops_factory.testing import forecast_demo as tf
from mlops_factory.tracking.mlflow_adapter import MlflowTracking

REPO = Path(__file__).resolve().parents[2]
CONTRACTS = REPO / "contracts" / "cases" / "forecast_demo"
BOOSTER_IDS = ("xgboost", "lightgbm")
HOUR = pd.Timedelta(hours=1)


# ----------------------------------------------------------------------------- registration


def test_the_m5_models_keep_their_mapping_and_the_boosters_are_added_apart() -> None:
    # the M5 set (candidate.v1, the frozen forecast candidates) is byte-for-byte the same mapping as before
    assert MODELS == {"baseline": "seasonal-naive", "hgb": "hgb-lag"}
    assert BOOSTER_MODELS == {"xgboost": "xgboost", "lightgbm": "lightgbm"}
    assert STAGE_MODELS == {**MODELS, **BOOSTER_MODELS}
    assert list(STAGE_MODELS)[:2] == list(MODELS)  # the M5 models keep their place: the baseline is first
    assert {v: k for k, v in STAGE_MODELS.items()} == STAGE_MODEL_DIRS
    assert {v: k for k, v in MODELS.items()} == MODEL_DIRS  # v1 lookups never resolve a booster
    assert not set(BOOSTER_MODELS) & set(MODELS)
    assert boosters.BOOSTERS == BOOSTER_IDS
    # dev evaluation inputs resolve the boosters, and still refuse an unknown name
    with pytest.raises(evaldata.EvalDataError, match="unknown model"):
        evaldata.dev_inputs(REPO, "catboost", SimpleNamespace())  # type: ignore[arg-type]


def test_booster_ids_families_and_loaders_are_the_experiment_v2_contract() -> None:
    v2 = load_document(CONTRACTS / "experiment.v2.yaml", expect=ExperimentContractV2)
    assert isinstance(v2, ExperimentContractV2)
    by_id = {m.id: m for m in v2.models}
    assert set(by_id) == set(STAGE_MODELS.values())  # the contract names every stage model, no other
    assert [m.id for m in v2.models if m.role == "baseline"] == [
        "seasonal-naive"
    ]  # the baseline is unchanged
    for model_id in BOOSTER_IDS:
        spec = by_id[model_id]
        assert spec.role == "comparison"  # a booster is never the baseline
        assert spec.family == models.FAMILIES[model_id] == boosters.FAMILIES[model_id]
        file_name, loader = models.MODEL_FILES[model_id]
        assert loader == spec.loader
        # the file name's extension is the one the freeze path accepts for that loader (native format only)
        assert Path(file_name).suffix == fz.BOOSTER_LOADER_SUFFIX[loader]
    assert models.MODEL_FILES["xgboost"] == ("model.ubj", "xgboost_ubj")
    assert models.MODEL_FILES["lightgbm"] == ("model.txt", "lightgbm_text")
    for model_id in ("seasonal-naive", "hgb-lag"):  # the M5 models keep their loaders and families
        assert models.MODEL_FILES[model_id][1] == by_id[model_id].loader
        assert models.FAMILIES[model_id] == by_id[model_id].family
    # a booster has the native file plus the frozen fallback rule (like hgb-lag), never a skops archive
    for model_id in BOOSTER_IDS:
        assert models.model_artifacts(model_id) == (models.MODEL_FILES[model_id][0], models.FALLBACK_FILE)
    assert models.model_artifacts("seasonal-naive") == ("model.json",)


def test_the_v1_contract_still_lists_only_the_two_m5_models() -> None:
    v1 = load_document(CONTRACTS / "experiment.yaml", expect=ExperimentContract)
    assert isinstance(v1, ExperimentContract)
    assert [m.id for m in v1.models] == list(MODELS.values())
    assert {m.id for m in v1.models} | set(BOOSTER_IDS) == set(STAGE_MODELS.values())


def test_the_v2_contract_does_not_widen_what_v1_forbids_or_budgets_and_tunes_on_dev_only() -> None:
    v1 = load_document(CONTRACTS / "experiment.yaml", expect=ExperimentContract)
    v2 = load_document(CONTRACTS / "experiment.v2.yaml", expect=ExperimentContractV2)
    assert isinstance(v1, ExperimentContract) and isinstance(v2, ExperimentContractV2)
    assert v2.forbidden_changes == v1.forbidden_changes  # incl. the acceptance-set reference, future values
    assert "受入集合の参照" in v2.forbidden_changes
    assert (
        v2.budgets == v1.budgets and v2.seeds == v1.seeds and v2.allowed_operations == v1.allowed_operations
    )
    assert v2.tuning.objective.split == "dev_validation" and v2.tuning.objective.metric == "mae"
    assert PARAMS["train"]["seed"] == v2.seeds[0]  # the stage seed is the contract's first seed


# ----------------------------------------------------------------------------- params and bounds


@pytest.mark.parametrize("model_dir", BOOSTER_IDS)
def test_booster_params_in_params_yaml_validate_inside_the_m01_bounds(model_dir: str) -> None:
    given = PARAMS["train"][model_dir]
    assert given == boosters.DEFAULTS[model_dir]  # the adapter's defaults and the shipped params agree
    shipped = yaml.safe_load((REPO / "pipelines" / "forecast_demo" / "params.yaml").read_text())
    assert shipped["train"][model_dir] == given
    params = boosters.booster_params(model_dir, given, seed=PARAMS["train"]["seed"])
    assert params.library == model_dir
    assert params.objective == "regression"  # squared error, like the default hgb-lag (dev metric: MAE)
    assert params.seed == PARAMS["train"]["seed"] == 0
    assert params.scale_pos_weight is None  # a regressor has no class weight
    # one thread, inside the profile limit (the same rule as every other stage model)
    assert params.n_jobs == boosters.BOOSTER_THREADS == 1 <= PROFILES[boosters.BOOSTER_PROFILE].cpu_threads
    assert set(given) <= set(type(params).model_fields)  # nothing is passed around M01's bounded model
    assert type(params).__name__ == ("XGBoostParams" if model_dir == "xgboost" else "LightGBMParams")
    assert boosters.resolve_params(model_dir, given) == given  # what is logged is what is applied
    assert boosters.resolve_params(model_dir, None) == given  # the defaults are the shipped params
    # the resolved configuration is complete and normalised (ints stay ints, floats are floats)
    resolved = boosters.resolve_params(model_dir, {"learning_rate": 1})
    assert resolved["learning_rate"] == 1.0 and isinstance(resolved["learning_rate"], float)
    assert isinstance(resolved["n_estimators"], int) and set(resolved) == set(given)


def test_the_native_training_dicts_carry_the_applied_regression_configuration() -> None:
    """What the libraries are given (`booster_params()` of M01's validated model) is the shipped configuration
    with the stage-owned settings: regression, the contract seed, one thread, no class weight."""
    x = boosters.booster_params("xgboost", PARAMS["train"]["xgboost"], seed=0).booster_params()
    assert x["objective"] == "reg:squarederror" and x["tree_method"] == "hist"
    assert (x["eta"], x["max_depth"], x["lambda"], x["min_child_weight"]) == (0.05, 6, 1.0, 1.0)
    assert (x["subsample"], x["colsample_bytree"], x["seed"], x["nthread"]) == (1.0, 1.0, 0, 1)
    assert "scale_pos_weight" not in x
    g = boosters.booster_params("lightgbm", PARAMS["train"]["lightgbm"], seed=0).booster_params()
    assert g["objective"] == "regression" and g["num_threads"] == 1 and g["seed"] == 0
    assert (g["num_leaves"], g["min_data_in_leaf"], g["learning_rate"], g["lambda_l2"]) == (31, 20, 0.05, 0.0)
    assert g["deterministic"] is True and g["force_row_wise"] is True and "scale_pos_weight" not in g
    assert g["bagging_freq"] == 0  # no bagging at the shipped fraction 1.0
    other = boosters.booster_params("lightgbm", {"bagging_fraction": 0.5}, seed=7).booster_params()
    assert other["bagging_freq"] == 1 and other["bagging_fraction"] == 0.5 and other["seed"] == 7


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
    assert boosters.resolve_params(model_dir, PARAMS["train"][model_dir])
    with pytest.raises(ValueError, match="refused"):
        boosters.resolve_params(model_dir, {**PARAMS["train"][model_dir], name: bad})
    # the same refusal stops the stage before anything is read or fitted
    with pytest.raises(hgb.HyperparameterError, match=model_dir):
        fp.check_train_params({"seed": 0, "hgb": {}, model_dir: {name: bad}})


@pytest.mark.parametrize("model_dir", BOOSTER_IDS)
def test_unknown_stage_owned_classification_and_cross_library_params_are_refused(model_dir: str) -> None:
    base = dict(PARAMS["train"][model_dir])
    other = "lightgbm" if model_dir == "xgboost" else "xgboost"
    foreign = next(k for k in PARAMS["train"][other] if k not in base)
    for unknown in (
        "gamma",
        "num_threads",
        "nthread",
        "device",
        foreign,
        "tree_method_x",
        "max_iter",
        "loss",
    ):
        with pytest.raises(ValueError, match="refused"):
            boosters.resolve_params(model_dir, {**base, unknown: 1})
    # what the stage owns cannot be set (the seed is the contract's, one thread, the objective is the
    # regression the dev MAE needs); a classification class weight does not exist for a count regressor
    for owned in ("seed", "n_jobs", "objective", "scale_pos_weight"):
        with pytest.raises(ValueError, match="set by the stage"):
            boosters.resolve_params(model_dir, {**base, owned: 1})
    with pytest.raises(ValueError, match="refused"):
        boosters.resolve_params(model_dir, {**base, "class_weight": "balanced"})
    with pytest.raises(ValueError, match="unknown forecast booster"):
        boosters.resolve_params("hgb-lag", base)


def test_the_train_params_block_refuses_a_misspelled_or_malformed_section() -> None:
    ok = {"seed": 0, "hgb": {}, "xgboost": {}, "lightgbm": {"num_leaves": 15}}
    assert fp.check_train_params(ok) == 0
    for bad, why in (
        ({**ok, "xgboots": {}}, "xgboots"),  # a typo must not silently drop a booster from the run
        ({**ok, "catboost": {}}, "catboost"),
        ({**ok, "xgboost": [1]}, "mapping"),
        ({**ok, "seed": -1}, "seed"),
        ({**ok, "seed": True}, "seed"),
        ({**ok, "lightgbm": {"num_leaves": 1}}, "lightgbm"),
    ):
        with pytest.raises(hgb.HyperparameterError, match=why):
            fp.check_train_params(bad)
    # the M5 hgb block is still strict
    with pytest.raises(hgb.HyperparameterError):
        fp.check_train_params({**ok, "hgb": {"max_depth": 3}})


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
    shipped = yaml.safe_load((REPO / "pipelines" / "forecast_demo" / "params.yaml").read_text())
    assert fp.stage_models(shipped) == STAGE_MODELS  # the shipped params train both boosters


# ----------------------------------------------------------------------------- stage dependencies


def test_stage_deps_name_the_boosters_code_and_the_rendered_pipeline_is_current() -> None:
    needed = [
        "src/mlops_factory/profiles.py",
        "src/mlops_factory/cases/forecast_demo/boosters.py",
        *(
            f"src/mlops_factory/tabular/{m}.py"
            for m in ("__init__", "formats", "io", "params", "process", "train")
        ),
    ]
    for stage in ("train", "predict_dev"):
        deps = set(STAGE_DEPS[stage])
        assert set(needed) <= deps, stage
        assert "src/mlops_factory/tabular/_probe.py" not in deps  # the sacrificial child is not run here
        assert "src/mlops_factory/cases/forecast_demo/models.py" in deps
        for rel in deps:
            assert (REPO / rel).is_file(), rel
    spec = load_pipeline_yaml(REPO, "forecast_demo")  # the shipped pipeline.yaml renders STAGE_DEPS
    for stage in ("train", "predict_dev"):
        assert set(STAGE_DEPS[stage]) <= {*spec.stage(stage).code_deps, *spec.stage(stage).inputs}, stage
    shipped = yaml.safe_load((REPO / "pipelines" / "forecast_demo" / "params.yaml").read_text())
    assert shipped["train"] == PARAMS["train"]
    # freezing, serving, request building and trusted-side evaluation inputs are still not training inputs
    pkg = "src/mlops_factory/cases/forecast_demo"
    for m in ("candidate", "predictor", "evaldata", "builder"):
        assert f"{pkg}/{m}.py" not in STAGE_DEPS["train"]


def test_booster_params_and_model_files_have_the_right_cache_granularity(tmp_path: Path) -> None:
    """A change of `train.xgboost.*` / `train.lightgbm.*` re-runs `train` (the whole `train` params key is a
    param of the stage) and a retrained model file re-runs `predict_dev` (the model directory is its input);
    the stages before `train` do not depend on the boosters at all."""
    render(tmp_path, "forecast_demo")
    spec = load_pipeline_yaml(tmp_path, "forecast_demo")
    stages = {st.name: st for st in spec.stages}
    assert {"train", "device"} <= set(stages["train"].params)
    assert ".factory/work/forecast_demo/model" in stages["predict_dev"].inputs
    assert stages["train"].outputs == [
        ".factory/work/forecast_demo/model"
    ]  # the booster files are in its outputs
    for stage in ("validate", "split", "features"):
        deps = [*stages[stage].code_deps, *stages[stage].inputs]
        assert not any("tabular" in dep or "boosters" in dep or "models.py" in dep for dep in deps)
    rendered = yaml.safe_load((tmp_path / "pipelines" / "forecast_demo" / "params.yaml").read_text())
    assert rendered["train"]["xgboost"] == PARAMS["train"]["xgboost"]
    assert rendered["train"]["lightgbm"] == PARAMS["train"]["lightgbm"]


def test_the_trial_key_of_a_model_depends_on_its_own_params_only() -> None:
    meta = {"files": {"train": "sha256:" + "a" * 64, "dev": "sha256:" + "b" * 64}, "features": ["ts"]}
    contracts = {"data": "sha256:" + "c" * 64, "evaluation": "sha256:" + "d" * 64}
    code = "sha256:" + "e" * 64

    def keys(tp: dict[str, Any], code_digest: str = code) -> dict[str, str]:
        return {d: fp.trial_key(d, meta, tp, code_digest, contracts) for d in STAGE_MODELS}

    base = keys(copy.deepcopy(PARAMS["train"]))
    assert len(set(base.values())) == len(STAGE_MODELS)  # four different trials
    assert base["xgboost"].startswith("forecast_demo-xgboost-") and base["lightgbm"].startswith(
        "forecast_demo-lightgbm-"
    )
    tp = copy.deepcopy(PARAMS["train"])
    tp["xgboost"]["max_depth"] = 4
    moved = keys(tp)
    assert moved["xgboost"] != base["xgboost"]
    assert {d: k for d, k in moved.items() if d != "xgboost"} == {
        d: k for d, k in base.items() if d != "xgboost"
    }
    tp = copy.deepcopy(PARAMS["train"])
    tp["hgb"]["max_iter"] = 120  # the M5 comparison's params move no booster's identity
    moved = keys(tp)
    assert moved["hgb"] != base["hgb"]
    assert (moved["xgboost"], moved["lightgbm"]) == (base["xgboost"], base["lightgbm"])
    tp = copy.deepcopy(PARAMS["train"])
    tp["seed"] = 1
    assert all(keys(tp)[d] != base[d] for d in ("baseline", "hgb", "xgboost", "lightgbm"))
    assert all(keys(copy.deepcopy(PARAMS["train"]), "sha256:" + "f" * 64)[d] != base[d] for d in base)


def test_the_code_digest_of_every_trial_key_changes_with_the_booster_code(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    for rel in {*STAGE_DEPS["train"], *fp.GENERIC_CODE}:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / rel, root / rel)
    first = fp.code_digest(root)
    assert fp.code_digest(root) == first
    for rel in (
        "src/mlops_factory/tabular/params.py",  # the bounds and determinism settings of the boosters
        "src/mlops_factory/tabular/io.py",
        "src/mlops_factory/tabular/train.py",
        "src/mlops_factory/profiles.py",
        "src/mlops_factory/cases/forecast_demo/boosters.py",
        "src/mlops_factory/cases/forecast_demo/models.py",
    ):
        target = root / rel
        original = target.read_bytes()
        target.write_bytes(original + b"\n# changed\n")
        assert fp.code_digest(root) != first, rel
        target.write_bytes(original)
    assert fp.code_digest(root) == first


# ----------------------------------------------------------------------------- the stage model composition


class Recorder:
    """Stands in for the booster call: records the matrix the booster would receive, answers a deterministic
    function of it (so equal inputs give equal outputs and a changed feature changes the answer)."""

    def __init__(self) -> None:
        self.seen: list[np.ndarray] = []

    def __call__(self, model: Any, x: np.ndarray) -> np.ndarray:
        self.seen.append(np.array(x, dtype=np.float64))
        weights = np.arange(1, x.shape[1] + 1, dtype=np.float64)
        return np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0) @ weights / weights.sum()


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A fixture project (synthetic data: structure checks only) whose params have the booster sections, with
    validate/split/features done in-process (nothing here imports a booster)."""
    root = tf.make_project(tmp_path_factory.mktemp("m03-unit"))
    render(
        root, "forecast_demo", case_params("forecast_demo")
    )  # booster sections, whatever make_project defaults to
    tf.stage_inputs(root)
    assert fp.stage_models(tf.params(root)) == STAGE_MODELS
    return root


@pytest.fixture
def fresh(project: Path, tmp_path: Path) -> Iterator[Path]:
    dest = tmp_path / "proj"
    shutil.copytree(project, dest, symlinks=True)
    yield dest


def _windows(root: Path) -> tuple[ft.Grid, pd.DataFrame]:
    work = tf.work(root)
    train = pd.read_parquet(work / "features" / "train.parquet")
    dev = pd.read_parquet(work / "features" / "dev.parquet")
    return ft.Grid.from_frames([train, dev], weather_prefix=ft.LAG_PREFIX), ft.origins(dev)


def test_boosters_answer_exactly_where_hgb_answers_and_the_fallback_is_the_same_rule(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    grid, dev = _windows(project)
    pos = grid.positions(dev[ft.TS])
    cnt_win, wx_last = grid.windows(pos)
    calendar = grid.calendar[pos]
    fallback = SeasonalNaive.fit(
        calendar, dev[ft.TARGET].to_numpy(dtype=np.float64)
    )  # any frozen rule: both composites must use it alike
    rec = Recorder()
    monkeypatch.setattr(boosters, "predict", rec)
    monkeypatch.setattr(hgb, "predict", lambda model, x: rec(model, x))
    booster = models.BoosterForecaster(object(), fallback).predict(cnt_win, wx_last, calendar)
    m5 = models.HgbForecaster(object(), fallback).predict(cnt_win, wx_last, calendar)  # type: ignore[arg-type]
    for got, want in zip(booster, m5, strict=True):  # prediction, fallback flag and source, row for row
        np.testing.assert_array_equal(got, want)
    pred, fell_back, source = booster
    use = ft.required_lags_observed(cnt_win)
    assert use.any() and (~use).any()  # the fixture has hours with missing lags, so both paths are exercised
    np.testing.assert_array_equal(fell_back, ~use)
    assert (source[use] == 0).all() and (source[~use] > 0).all()
    # only the hours whose required lags were observed reach the booster, with the shared feature columns
    x = ft.window_features(cnt_win, wx_last, calendar)
    assert len(rec.seen) == 2 and rec.seen[0].shape == (int(use.sum()), len(ft.FEATURE_NAMES))
    np.testing.assert_array_equal(rec.seen[0], x[use])
    # the missing-lag hours are the seasonal-naive rule's value, untouched by the model
    naive_pred, _, _ = fallback.predict(cnt_win, calendar)
    np.testing.assert_array_equal(pred[~use], naive_pred[~use])


def test_booster_predictions_are_clipped_at_zero_and_an_empty_batch_is_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Stub:
        @staticmethod
        def predict(model: Any, x: Any, *, profile: str, n_jobs: int) -> np.ndarray:
            assert (profile, n_jobs) == (boosters.BOOSTER_PROFILE, boosters.BOOSTER_THREADS) == ("lite", 1)
            return np.linspace(-5.0, 5.0, np.asarray(x).shape[0])

    monkeypatch.setattr(boosters, "_tabular", lambda: Stub)
    x = np.zeros((7, len(ft.FEATURE_NAMES)))
    out = boosters.predict(object(), x)
    assert out.dtype == np.float64 and (out >= 0).all() and out[0] == 0.0 and out[-1] == 5.0
    assert not np.signbit(out).any()  # no negative zero either
    assert boosters.predict(object(), x[:0]).shape == (0,)
    with pytest.raises(ValueError, match="feature matrix"):
        boosters.predict(object(), np.zeros((3, 4)))


def test_a_booster_cannot_be_fitted_on_a_matrix_with_another_column_set() -> None:
    k = len(ft.FEATURE_NAMES)
    for x, y in (
        (np.zeros((10, k - 1)), np.zeros(10)),
        (np.zeros((10, k + 1)), np.zeros(10)),
        (np.zeros((1, k)), np.zeros(1)),  # fewer than two rows
        (np.zeros((10, k)), np.zeros(9)),
        (np.zeros(10), np.zeros(10)),
    ):
        with pytest.raises(ValueError, match="feature matrix"):
            boosters.fit("xgboost", x, y, seed=0, params=None)
    with pytest.raises(ValueError, match="unknown forecast booster"):
        boosters.fit("hgb-lag", np.zeros((10, k)), np.zeros(10), seed=0, params=None)


# ----------------------------------------------------------------------------- the data the boosters see


class StopFit(Exception):
    """Raised by the recording stand-in once the booster's training data has been captured."""


def _captured_fit(root: Path) -> tuple[np.ndarray, np.ndarray]:
    """The matrix and targets `_fit` hands to the booster for `root`'s features (the booster is replaced by a
    recorder that stops there: the pipeline code in front of it is the real one)."""
    captured: dict[str, np.ndarray] = {}

    def record(model_id: str, x: np.ndarray, y: np.ndarray, *, seed: int, params: Any) -> Any:
        captured["x"], captured["y"] = np.array(x), np.array(y)
        raise StopFit

    work = tf.work(root)
    params = tf.params(root)
    prep = fp.prepare(root, work, params)
    original = boosters.fit
    boosters.fit = record  # type: ignore[assignment]
    try:
        with pytest.raises(StopFit):
            fp._fit("xgboost", prep, 0, boosters.resolve_params("xgboost", None))
    finally:
        boosters.fit = original  # type: ignore[assignment]
    return captured["x"], captured["y"]


def _origin_times(root: Path) -> pd.Series:
    """Origin times of the rows the booster is fitted on (train hours whose required lags were observed)."""
    work = tf.work(root)
    prep = fp.prepare(root, work, tf.params(root))
    use = ft.required_lags_observed(prep.train.cnt_win)
    return prep.train.frame[ft.TS][use].reset_index(drop=True)


def test_the_booster_is_fitted_on_the_hgb_rows_and_columns_and_nothing_at_or_after_the_origin(
    project: Path, fresh: Path
) -> None:
    work = tf.work(project)
    prep = fp.prepare(project, work, tf.params(project))
    use = ft.required_lags_observed(prep.train.cnt_win)
    x, y = _captured_fit(project)
    # the same rows and the same columns the HistGradientBoosting comparison is fitted on
    want = ft.window_features(prep.train.cnt_win[use], prep.train.wx_last[use], prep.train.calendar[use])
    assert x.shape == (int(use.sum()), len(ft.FEATURE_NAMES)) == want.shape
    np.testing.assert_array_equal(x, want)
    np.testing.assert_array_equal(y, prep.train.y[use])
    assert not set(ft.FEATURE_NAMES) & {*ft.WEATHER, "cnt", "casual", "registered", "instant"}
    assert all(n.startswith("cal_") or "_lag_" in n or n.startswith("cnt_") for n in ft.FEATURE_NAMES)

    # perturb every count and weather value at and after a cutoff T (train and dev): no feature row whose
    # origin is at or before T moves, so a booster fitted on them cannot have seen values of its future
    times = _origin_times(project)
    cutoff = times.iloc[len(times) // 2]
    for split in ("train", "dev"):
        path = tf.work(fresh) / "features" / f"{split}.parquet"
        frame = pd.read_parquet(path)
        later = (frame[ft.TS] >= cutoff) & ~frame[ft.TARGET_MISSING].astype(bool)  # observed hours only
        rng = np.random.default_rng(31)
        frame.loc[later, ft.TARGET] = rng.integers(0, 900, int(later.sum())).astype(float)
        for c in ft.WEATHER:
            values = rng.uniform(0.0, 1.0, int(later.sum()))
            frame.loc[later, ft.LAG_PREFIX + c] = np.round(values * 2 + 1) if c == "weathersit" else values
        frame.to_parquet(path, index=False)
        meta_path = tf.work(fresh) / "features.json"
        meta = json.loads(meta_path.read_text())
        meta["files"][split] = digest_file(path)
        meta_path.write_text(json.dumps(meta, indent=1, sort_keys=True))
    x2, y2 = _captured_fit(fresh)
    before = (times <= cutoff).to_numpy()
    after = ~before
    assert before.sum() > 100 and after.sum() > 100
    # the lag-feature rows up to the cutoff are bit-identical (NaN positions included) ...
    np.testing.assert_array_equal(x[before], x2[: int(before.sum())])
    # ... the rows after it do move (the perturbation is real: the check is not vacuous)
    assert not np.array_equal(x[after], x2[int(before.sum()) :])
    # the targets of the rows before the cutoff are untouched (the hour AT the cutoff has a perturbed target:
    # its features are unchanged, its label is not); the later ones were perturbed
    strictly_before = int((times < cutoff).sum())
    np.testing.assert_array_equal(y[:strictly_before], y2[:strictly_before])
    assert not np.array_equal(y[strictly_before:], y2[strictly_before:])


def _copy_features(root: Path, split: str, change: Callable[[pd.DataFrame], pd.DataFrame]) -> None:
    work = tf.work(root)
    path = work / "features" / f"{split}.parquet"
    change(pd.read_parquet(path)).reset_index(drop=True).to_parquet(path, index=False)
    meta = json.loads((work / "features.json").read_text())
    meta["files"][split] = digest_file(path)
    (work / "features.json").write_text(json.dumps(meta, indent=1, sort_keys=True))


def test_the_time_axis_and_the_contract_are_checked_before_any_booster_is_fitted(
    fresh: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rolling-origin checks are unchanged and run first: with the booster sections present, a corrupted
    time axis, a leaking feature list or weather that is not lagged stops `train` before anything is fitted,
    recorded or written, for every model."""
    fitted: list[str] = []

    def never(model_id: str, *a: Any, **k: Any) -> Any:
        fitted.append(model_id)
        raise AssertionError("a booster was fitted before the checks")

    monkeypatch.setattr(boosters, "fit", never)
    work = tf.work(fresh)
    store = MlflowTracking.local(tmp_path / "mlflow")
    params = tf.params(fresh)
    assert fp.stage_models(params) == STAGE_MODELS

    def gap(df: pd.DataFrame) -> pd.DataFrame:
        return df.drop(index=500)

    def duplicate(df: pd.DataFrame) -> pd.DataFrame:
        return pd.concat([df.iloc[:401], df.iloc[400:]], ignore_index=True)

    def swapped(df: pd.DataFrame) -> pd.DataFrame:
        idx = list(range(len(df)))
        idx[300], idx[301] = idx[301], idx[300]
        return df.iloc[idx]

    def dev_overlaps_train(df: pd.DataFrame) -> pd.DataFrame:
        return df.assign(ts=df["ts"] - pd.Timedelta(days=7))

    def naive_time(df: pd.DataFrame) -> pd.DataFrame:
        return df.assign(ts=df["ts"].dt.tz_localize(None))

    for split, corrupt, expected in (
        ("train", gap, "not equally spaced by 1h"),
        ("train", duplicate, "duplicate hours"),
        ("train", swapped, "not strictly increasing"),
        ("dev", dev_overlaps_train, "does not start after the end of train"),
        ("dev", naive_time, "aware UTC"),
    ):
        original = pd.read_parquet(work / "features" / f"{split}.parquet")
        _copy_features(fresh, split, corrupt)
        with pytest.raises(ft.TimeAxisError) as info:
            fp.train(fresh, work, params, tracking=store)
        assert expected in str(info.value), (corrupt.__name__, str(info.value))
        _copy_features(fresh, split, lambda _df, o=original: o)
        assert not (work / "model").exists(), corrupt.__name__  # nothing was fitted or written
        assert store.client.get_experiment_by_name("forecast_demo") is None  # nor recorded
    assert fitted == []

    # a leaking feature list and a leaking lagged input are refused (same gate as for every model)
    contract = ft.load_contract(REPO)
    features, lagged = list(PARAMS["features"]), list(PARAMS["lagged_inputs"])
    for leak in (*ft.WEATHER, "cnt", "casual", "registered", "instant"):
        with pytest.raises(va.LeakageError):
            fp.train(fresh, work, {**params, "features": [*features, leak]}, tracking=store)
        with pytest.raises(va.LeakageError):
            ft.check_contract(contract, [*features, leak], lagged)
    for leak in ("casual", "registered", "cnt"):
        with pytest.raises(va.LeakageError):
            fp.train(fresh, work, {**params, "lagged_inputs": [*lagged, leak]}, tracking=store)
    assert not (work / "model").exists() and fitted == []


def test_every_model_is_compared_with_the_same_unchanged_baseline_in_the_same_order(
    fresh: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`train` hands every comparison model (hgb and the boosters alike) the baseline's own dev predictions
    and the baseline's id; the baseline itself gets none. Adding models changes neither."""
    calls: list[tuple[str, Any]] = []
    marker = np.array([7.0, 8.0, 9.0])

    def fake_train_one(paths: Any, work: Path, model_dir: str, model_id: str, tp: Any, **kw: Any) -> Any:
        calls.append((model_dir, kw["baseline"]))
        assert model_id == STAGE_MODELS[model_dir]
        return {"dev_metrics": {}, "fit": {"rows": 1}, "_dev_prediction": marker}

    monkeypatch.setattr(fp, "_train_one", fake_train_one)
    out = fp.train(fresh, tf.work(fresh), tf.params(fresh), tracking=object())
    assert [d for d, _ in calls] == list(STAGE_MODELS) == list(out)  # the baseline is first, then the others
    assert calls[0][1] is None
    for model_dir, baseline in calls[1:]:
        assert baseline is not None and baseline[0] == "seasonal-naive", model_dir
        np.testing.assert_array_equal(baseline[1], marker)
    assert all("_dev_prediction" not in doc for doc in out.values())  # the in-memory array is not a result


def test_bad_booster_params_stop_the_stage_before_the_data_is_read(
    fresh: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(boosters, "fit", lambda *a, **k: pytest.fail("fitted"))
    work = tf.work(fresh)
    params = tf.params(fresh)
    bad = copy.deepcopy(params)
    bad["train"]["lightgbm"]["num_leaves"] = 1
    store = MlflowTracking.local(tmp_path / "mlflow")
    with pytest.raises(hgb.HyperparameterError, match="lightgbm"):
        fp.train(fresh, work, bad, tracking=store)
    assert not (work / "model").exists() and store.client.get_experiment_by_name("forecast_demo") is None


# ----------------------------------------------------------------------------- freeze refusals (no model)


class Untouchable:
    """A tracking store that fails the test if freezing touches it (refusals come before any side effect)."""

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"the tracking store was used ({name})")


def _provenance(root: Path, **override: Any) -> PipelineProvenance:
    """The provenance a workflow would record for `root`'s pipeline (computed with the pipeline-spec code)."""
    from mlops_factory.contracts.pipeline_spec import (
        digest_path,
        pipeline_code_digest,
        stage_cache_key_from_files,
    )
    from mlops_factory.orchestration.spec import load_params_doc, load_spec, normalise_params

    spec = load_spec(root, "forecast_demo")
    doc = load_params_doc(root, "forecast_demo")
    paths = sorted({p for st in spec.stages for p in spec.code_paths(st.name)})
    fields: dict[str, Any] = {
        "engine": "temporal",
        "workflow_id": "synthetic-m03-unit",
        # `train` and `features` only: `predict_dev` reads the model directory a train stage leaves
        "stage_cache_keys": {
            s: stage_cache_key_from_files(spec, s, root, normalise_params(spec, s, doc))
            for s in ("train", "features")
        },
        "code_digest": pipeline_code_digest(spec, {p: digest_path(root, p) for p in paths}),
    }
    return PipelineProvenance(**{**fields, **override})


def _freeze(root: Path, model: str, **kw: Any) -> Any:
    return candidate.freeze_candidate(
        root, model, Untouchable(), request_id="req-m03", budget_reservation_id="res-m03", **kw
    )


def test_a_booster_is_never_a_v1_candidate_and_v1_never_carries_a_pipeline(fresh: Path) -> None:
    for model in ("xgboost", "lightgbm"):
        with pytest.raises(fz.FreezeRefused) as info:
            _freeze(fresh, model)  # no provenance object: refused, none is invented
        assert info.value.reason == "provenance_missing"
    with pytest.raises(fz.FreezeRefused) as info:
        _freeze(fresh, "hgb", pipeline=_provenance(fresh))  # the M5 models are candidate.v1: no provenance
    assert info.value.reason == "inconsistent_inputs"
    with pytest.raises(fz.FreezeRefused) as info:
        _freeze(fresh, "catboost")
    assert info.value.reason == "inconsistent_inputs"
    # a v2 cannot reference a study and trial yet (N02): refused before anything is read
    from mlops_factory.contracts.manifests import CandidateTuningRef

    tuning = CandidateTuningRef(study_digest="sha256:" + "2" * 64, trial_number=0)
    with pytest.raises(fz.FreezeRefused) as info:
        _freeze(fresh, "xgboost", pipeline=_provenance(fresh), tuning=tuning)
    assert info.value.reason == "tuning_not_available_until_n02"


def test_a_forged_or_stale_provenance_is_refused_and_the_genuine_one_is_accepted(fresh: Path) -> None:
    genuine = _provenance(fresh)
    candidate.check_provenance(fresh, genuine)  # accepted: it is what the project's pipeline computes now
    train_key = genuine.stage_cache_keys["train"]
    forged = {
        "code_digest": (_provenance(fresh, code_digest="sha256:" + "1" * 64), "code_digest"),
        "train_key": (
            _provenance(fresh, stage_cache_keys={**genuine.stage_cache_keys, "train": "sha256:" + "2" * 64}),
            "stage_cache_keys[train]",
        ),
        "unknown_stage": (
            _provenance(fresh, stage_cache_keys={**genuine.stage_cache_keys, "bogus": train_key}),
            "bogus",
        ),
        "no_train": (
            _provenance(fresh, stage_cache_keys={"features": genuine.stage_cache_keys["features"]}),
            "`train`",
        ),
    }
    for label, (prov, needle) in forged.items():
        with pytest.raises(fz.FreezeRefused) as info:
            _freeze(fresh, "lightgbm", pipeline=prov)  # Untouchable: refused before the registry is touched
        assert info.value.reason == "provenance_mismatch", label
        assert needle in info.value.detail, (label, info.value.detail)
    # the project moved on since the run: the same provenance object is stale
    target = fresh / "src" / "mlops_factory" / "cases" / "forecast_demo" / "boosters.py"
    target.write_bytes(target.read_bytes() + b"\n# moved on\n")
    with pytest.raises(fz.FreezeRefused) as info:
        _freeze(fresh, "xgboost", pipeline=genuine)
    assert info.value.reason == "provenance_mismatch" and "code_digest" in info.value.detail


def test_a_real_provenance_needs_a_pipeline_run_and_is_not_invented_for_a_project_without_one(
    fresh: Path,
) -> None:
    with pytest.raises(fz.FreezeRefused) as info:
        fz.pipeline_provenance(fresh, "forecast_demo")  # no stage-cache record, no workflow in the ledger
    assert info.value.reason == "provenance_missing"


def test_a_booster_whose_trial_no_longer_matches_the_current_params_is_refused(fresh: Path) -> None:
    """`check_provenance` accepts a provenance recomputed from the current spec, so a params change after
    training is caught by comparing the recorded trial key with the one the current params give."""
    from mlops_factory.canonical import digest_file
    from mlops_factory.paths import FactoryPaths

    paths = FactoryPaths(fresh)
    work = tf.work(fresh)
    meta = json.loads((work / "features.json").read_text())
    contracts = {
        "data": ft.load_contract(fresh).content_digest(),
        "evaluation": fp.load_evaluation_contract(fresh).content_digest(),
    }
    tp = tf.params(fresh)["train"]
    docs = {
        m: {"trial_key": fp.trial_key(m, meta, tp, fp.code_digest(fresh), contracts)} for m in BOOSTER_IDS
    }
    for m in BOOSTER_IDS:
        candidate.check_trial_matches_params(fresh, paths, m, docs[m])  # the project as trained: accepted
    params_file = fresh / "pipelines" / "forecast_demo" / "params.yaml"
    original = params_file.read_text()

    def edited(change: Callable[[dict[str, Any]], None]) -> None:
        doc = yaml.safe_load(original)
        change(doc["train"])
        params_file.write_text(yaml.safe_dump(doc, sort_keys=False))

    def refused(m: str) -> str:
        with pytest.raises(fz.FreezeRefused) as info:
            candidate.check_trial_matches_params(fresh, paths, m, docs[m])
        assert info.value.reason == "provenance_mismatch"
        return info.value.detail

    edited(lambda t: t["xgboost"].update(max_depth=5))
    assert "trial key" in refused("xgboost")
    candidate.check_trial_matches_params(fresh, paths, "lightgbm", docs["lightgbm"])  # not its section
    edited(lambda t: t["lightgbm"].update(num_leaves=15))
    assert "trial key" in refused("lightgbm")
    candidate.check_trial_matches_params(fresh, paths, "xgboost", docs["xgboost"])
    edited(lambda t: t.update(seed=1))
    assert "trial key" in refused("xgboost") and "trial key" in refused("lightgbm")
    edited(
        lambda t: t["xgboost"].update(max_depth=99)
    )  # params the stage itself refuses: no crash, a refusal
    assert "cannot recompute" in refused("xgboost")
    edited(lambda t: t["hgb"].update(max_iter=120))  # another model's section moves no booster
    for m in BOOSTER_IDS:
        candidate.check_trial_matches_params(fresh, paths, m, docs[m])
    # the contracts are part of the trial: a changed data contract is a different trial
    params_file.write_text(original)
    data = fresh / "contracts" / "cases" / "forecast_demo" / "data.yaml"
    before = digest_file(data)
    data.write_text(data.read_text() + "\n# changed\n")
    assert digest_file(data) != before and "trial key" in refused("lightgbm")


def test_a_v2_candidate_needs_the_backend_and_the_artifact_loader_to_agree() -> None:
    loaders = ["xgboost_ubj", "json", "json"]  # the booster file, fallback.json, preprocess.json
    ok = BackendInfo("xgboost", "xgboost", "3.0.0", "ubjson")
    prov = PipelineProvenance(
        engine="temporal",
        workflow_id="synthetic-m03-unit",
        stage_cache_keys={"train": "sha256:" + "3" * 64},
        code_digest="sha256:" + "4" * 64,
    )
    record = fz.check_v2_inputs(fz.V2Inputs(backend=ok, pipeline=prov, tuning=None), loaders)
    assert (record.kind, record.library, record.format) == ("xgboost", "xgboost", "ubjson")
    for lie in (
        BackendInfo("lightgbm", "lightgbm", "4.0.0", "lightgbm_text"),  # the other library
        BackendInfo("sklearn", "scikit-learn", "1.7.0", "skops"),
        BackendInfo("xgboost", "xgboost", "3.0.0", "json"),  # a format the loader does not match
    ):
        with pytest.raises(fz.FreezeRefused) as info:
            fz.check_v2_inputs(fz.V2Inputs(backend=lie, pipeline=prov, tuning=None), loaders)
        assert info.value.reason == "backend_mismatch"
    with pytest.raises(fz.FreezeRefused) as info:  # two native boosters in one candidate
        fz.check_v2_inputs(fz.V2Inputs(backend=ok, pipeline=prov, tuning=None), [*loaders, "lightgbm_text"])
    assert info.value.reason == "backend_mismatch"


# ----------------------------------------------------------------------------- the Predictor's loader


def _manifest(model_id: str, recorded: Any) -> Any:
    return SimpleNamespace(case="forecast_demo", model_id=model_id, inference_backend=recorded, artifacts=[])


def test_a_booster_candidate_without_a_backend_record_is_refused_and_so_is_a_mismatched_backend(
    tmp_path: Path,
) -> None:
    for model_id in BOOSTER_IDS:  # a candidate.v1 (or a v2 recording `legacy`) can never serve a booster
        with pytest.raises(PredictorLoadError, match=r"needs a candidate\.v2 backend record"):
            predictor.load(tmp_path, _manifest(model_id, None))
    # a booster model id served by another library's backend, and the other way round
    for model_id, kind in (("xgboost", "lightgbm"), ("lightgbm", "xgboost"), ("hgb-lag", "xgboost")):
        recorded = SimpleNamespace(kind=kind, library=kind, version="1", format="x")
        with pytest.raises(PredictorLoadError, match="cannot be served"):
            predictor._backend_forecaster(recorded, tmp_path, _manifest(model_id, recorded))
    # an id that is no known forecast model passes this check (the backend then verifies the file itself): the
    # V02 backend tests freeze boosters under other ids
    other = SimpleNamespace(kind="xgboost", library="xgboost", version="1", format="ubjson")
    with pytest.raises(PredictorLoadError) as info:
        predictor._backend_forecaster(other, tmp_path, _manifest("m", other))
    assert "cannot be served" not in str(info.value)
    sklearn = SimpleNamespace(kind="sklearn", library="scikit-learn", version="1", format="skops")
    with pytest.raises(PredictorLoadError, match="does not serve"):
        predictor._backend_forecaster(sklearn, tmp_path, _manifest("xgboost", sklearn))


def test_the_frozen_inference_config_of_a_lag_model_is_the_same_for_hgb_and_the_boosters() -> None:
    cfg = {m: predictor.inference_config_for(m) for m in ("seasonal-naive", "hgb-lag", *BOOSTER_IDS)}
    assert cfg["hgb-lag"] == cfg["xgboost"] == cfg["lightgbm"]
    assert cfg["hgb-lag"]["required_lags_hours"] == ",".join(str(h) for h in ft.REQUIRED_LAGS)
    assert cfg["seasonal-naive"]["required_lags_hours"] == "168"  # the baseline: the same hour a week earlier
    assert cfg["hgb-lag"]["horizon_hours"] == 1 and cfg["hgb-lag"]["prediction_floor"] == 0.0
