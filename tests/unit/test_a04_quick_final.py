"""A04-S2 (M11): the final evaluation of Quick modeling uses the test split once (design 18 section 5.10, B1).

A04-S2  the models are refitted on train + valid and SAVED before the test split is declared; the claim
        (the digests of the saved models) is persisted before the test X or y is touched; the predictions
        are saved atomically (numbers only, with a digest) before any metric is computed, and every metric
        is computed from the saved predictions. After a crash behind the claim, the same models may predict
        again (RECOMPUTE), saved predictions are reused without calling a model (REUSE_PREDICTIONS), and
        another model is `test_already_used` (exit 1). The interval method follows the split (paired /
        cluster / block), the verdicts are better / worse / no_detectable_difference / inconclusive and never
        a pass or a fail, and the importance is the search-stage (train-only) model scored on valid, per
        source column, with no category value anywhere.

The steps run through the real `run_steps` and `StepContext` on a real run directory. The boosters cannot be
imported in the pytest process (tests/conftest.py): the in-process tests use hgb and linear families and one
test runs LightGBM and XGBoost in a `python -I` child process.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from mlops_factory.canonical import digest_file
from mlops_factory.paths import FactoryPaths
from mlops_factory.quick import final, metrics, models
from mlops_factory.quick.errors import QuickError, Reason
from mlops_factory.quick.final import (
    SMALL_SAMPLE_CAUTION_N,
    FinalInputs,
    SplitData,
    TestData,
    encode_target,
    run_final,
)
from mlops_factory.quick.ids import QuickPaths, new_run_id
from mlops_factory.quick.limits import limits_for
from mlops_factory.quick.manifest import RunManifest, RunStore
from mlops_factory.quick.request import QuickRequest
from mlops_factory.quick.results import (
    ColumnRef,
    ColumnRoles,
    FamilyTune,
    FinalResult,
    SplitCounts,
    SplitResult,
    TuneResult,
)
from mlops_factory.quick.steps import RunOutcome, StepContext, StepSpec, run_steps

CANARY = "CANARY_a04_final_5e29"
N_TRAIN, N_VALID, N_TEST = 300, 90, 100
D = "sha256:" + "ab" * 32


class Crash(BaseException):  # a process that dies: nothing handles it
    pass


# ------------------------------------------------------------------------------------------ the data

NAMES = ["target", "sig", "noise", "cat", "grp", "when", "late"]


def make_frame(
    *, task: str = "binary", signal: bool = True, seed: int = 0, late_in_valid: bool = False
) -> pd.DataFrame:
    """Rows 0..299 train, 300..389 valid, 390..489 test. `cat` carries canary category values."""
    n = N_TRAIN + N_VALID + N_TEST
    rng = np.random.default_rng(seed)
    sig = rng.normal(size=n)
    score = 1.6 * sig + 0.3 * rng.normal(size=n)
    if task == "binary":
        y = (rng.random(n) < 1 / (1 + np.exp(-2.0 * score))).astype(np.int64)
        if not signal:
            y = (rng.random(n) < 0.4).astype(np.int64)
    elif task == "multiclass":
        y = np.digitize(score, [-0.6, 0.6]).astype(np.int64)
        if not signal:
            y = rng.integers(0, 3, n)
    else:
        y = score if signal else rng.normal(size=n)
    late = rng.normal(size=n)
    if late_in_valid:  # informative ONLY in the valid rows
        valid = slice(N_TRAIN, N_TRAIN + N_VALID)
        late[valid] = 3.0 * (y[valid] - y[valid].mean()) + 0.2 * rng.normal(size=N_VALID)
    return pd.DataFrame(
        {
            "target": y,
            "sig": sig,
            "noise": rng.normal(size=n),
            "cat": rng.choice([f"{CANARY}_a", f"{CANARY}_b", f"{CANARY}_c"], n),
            "grp": rng.integers(0, 30, n),
            "when": np.arange(n),
            "late": late,
        }
    )


def roles_for(columns: tuple[str, ...] = ("sig", "noise", "cat")) -> ColumnRoles:
    return ColumnRoles(
        target=ColumnRef(position=0, name="target"),
        features=tuple(ColumnRef(position=NAMES.index(c), name=c) for c in columns),
    )


def split_result(strategy: str = "stratified") -> SplitResult:
    return SplitResult(
        strategy=strategy,  # type: ignore[arg-type]
        seed=42,
        counts=SplitCounts(n_train=N_TRAIN, n_valid=N_VALID, n_test=N_TEST),
        realised_ratios=(0.61, 0.18, 0.2),
        assignment_digest=D,
    )


def tune_result(
    family: str = "logistic", params: dict[str, float | int] | None = None, **kw: Any
) -> TuneResult:
    base: dict[str, Any] = {
        "direction": "maximize",
        "trials_requested": 4,
        "families": (FamilyTune(family="hgb", allocated_trials=4, completed=4, failed=0, best_value=0.8),),
        "best_family": family,
        "best_value": 0.8,
        "best_params": params if params is not None else {"C": 1.0},
    }
    base.update(kw)
    return TuneResult(**base)


HGB_PARAMS: dict[str, float | int] = {
    "learning_rate": 0.1,
    "max_iter": 30,
    "max_leaf_nodes": 8,
    "min_samples_leaf": 10,
    "l2_regularization": 0.1,
}
TASK_METRIC = {"binary": "average_precision", "multiclass": "macro_f1", "regression": "mae"}
TASK_CLASSES = {"binary": 2, "multiclass": 3, "regression": None}


def build_inputs(
    frame: pd.DataFrame,
    *,
    task: str = "binary",
    strategy: str = "stratified",
    tune: TuneResult | None = None,
    test_loader: Callable[[], TestData] | None = None,
    test_frame: pd.DataFrame | None = None,
    metric: str | None = None,
    groups: np.ndarray | None = None,
    time_order: np.ndarray | None = None,
    columns: tuple[str, ...] = ("sig", "noise", "cat"),
    n_boot: int = 300,
    **kw: Any,
) -> FinalInputs:
    positive = 1 if task == "binary" else None
    y_all, order = encode_target(frame["target"], task, positive_value=positive)
    train = frame.iloc[:N_TRAIN].reset_index(drop=True)
    valid = frame.iloc[N_TRAIN : N_TRAIN + N_VALID].reset_index(drop=True)
    test_rows = frame.iloc[N_TRAIN + N_VALID :].reset_index(drop=True) if test_frame is None else test_frame
    y_test = (
        y_all[N_TRAIN + N_VALID :]
        if test_frame is None
        else encode_target(test_frame["target"], task, positive_value=positive, class_order=order or None)[0]
    )
    if groups is None and strategy == "group":
        groups = np.asarray(test_rows["grp"])
    if time_order is None and strategy == "time":
        time_order = np.asarray(test_rows["when"])
    data = TestData(frame=test_rows, y=y_test, groups=groups, time_order=time_order)
    default_tune = tune_result(
        "logistic" if task != "regression" else "ridge",
        {"C": 1.0} if task != "regression" else {"alpha": 1.0},
    )
    if task == "regression":
        default_tune = tune_result("ridge", {"alpha": 1.0}, direction="minimize")
    args: dict[str, Any] = {
        "task": task,
        "n_classes": TASK_CLASSES[task],
        "metric": metric or TASK_METRIC[task],
        "seed": 5,
        "limits": limits_for("lite"),
        "roles": roles_for(columns),
        "split": split_result(strategy),
        "class_order": order,
        "train": SplitData(train, y_all[:N_TRAIN]),
        "valid": SplitData(valid, y_all[N_TRAIN : N_TRAIN + N_VALID]),
        "test": test_loader or data,
        "tune": tune or default_tune,
        "n_boot": n_boot,
    }
    args.update(kw)
    return FinalInputs(**args)


# -------------------------------------------------------------------------------------------- the run


@dataclass
class Env:
    store: RunStore

    @property
    def paths(self) -> QuickPaths:
        return self.store.paths

    def claim(self) -> Any:
        return self.store.read_manifest().test_claim


def make_env(tmp_path: Path, name: str = "p") -> Env:
    factory = FactoryPaths(tmp_path / name)
    factory.root.mkdir(parents=True, exist_ok=True)
    paths = QuickPaths(factory, new_run_id())
    paths.create_run_dirs()
    request = QuickRequest(data="unused.csv", target="target")
    store = RunStore(paths)
    store.create(request, RunManifest.new(paths.run_id, request))
    return Env(store)


def run_step(
    env: Env, inputs: FinalInputs, before: Callable[[StepContext], None] | None = None
) -> RunOutcome:
    def body(ctx: StepContext) -> FinalResult:
        if before is not None:
            before(ctx)
        return run_final(ctx, inputs)

    return run_steps(env.store, env.store.read_manifest(), [StepSpec("final", body)])


def comparable(result: FinalResult) -> dict[str, Any]:
    """The result without the model digests: a refit writes the same models but not the same bytes (skops
    stamps its files), so two refits are compared by what they predict and report."""
    return {k: v for k, v in result.model_dump().items() if k != "model_digests"}


def result_of(outcome: RunOutcome) -> FinalResult:
    assert outcome.reason is None and outcome.exception is None, (outcome.reason, outcome.exception)
    value = outcome.results["final"]
    assert isinstance(value, FinalResult)
    return value


def ok(
    tmp_path: Path, frame: pd.DataFrame | None = None, name: str = "p", **kw: Any
) -> tuple[Env, FinalResult]:
    env = make_env(tmp_path, name)
    inputs = build_inputs(frame if frame is not None else make_frame(), **kw)
    return env, result_of(run_step(env, inputs))


# ------------------------------------------------------------------------------------ label contract


def test_binary_labels_positive_is_one_and_everything_else_zero() -> None:
    y, order = encode_target(pd.Series([0, 1, 1, 0, 1]), "binary", positive_value=1)
    assert y.tolist() == [0, 1, 1, 0, 1] and y.dtype == np.int64 and order == (0, 1)
    y, order = encode_target(pd.Series([False, True, True]), "binary", positive_value=True)
    assert y.tolist() == [0, 1, 1] and order == (False, True)
    y, order = encode_target(pd.Series(["no", "yes", "no", "no"]), "binary", positive_value="yes")
    assert y.tolist() == [0, 1, 0, 0] and order == ("no", "yes")
    y, _ = encode_target(np.array(["a", "b"], dtype=object), "binary", positive_value="a")
    assert y.tolist() == [1, 0]
    # the rare class of a text target need not be the "last" one: the caller says which is positive
    y, _ = encode_target(pd.Series(["b", "a", "a", "a"]), "binary", positive_value="b")
    assert y.tolist() == [1, 0, 0, 0]


def test_binary_labels_with_a_class_order_use_its_second_item_as_positive_on_any_subset() -> None:
    order = ("neg", "pos")
    only_positive, got = encode_target(pd.Series(["pos", "pos"]), "binary", class_order=order)
    assert only_positive.tolist() == [1, 1] and got == order
    only_negative, _ = encode_target(pd.Series(["neg"]), "binary", class_order=order)
    assert only_negative.tolist() == [0]
    with pytest.raises(QuickError) as info:
        encode_target(pd.Series(["neg", "other"]), "binary", class_order=order)
    assert info.value.reason is Reason.internal_error


def test_binary_labels_refuse_what_is_not_two_classes() -> None:
    with pytest.raises(QuickError):
        encode_target(pd.Series([0, 1, 2]), "binary", positive_value=1)
    with pytest.raises(QuickError):
        encode_target(pd.Series([0, 1]), "binary")  # positive_value or class_order is required
    with pytest.raises(QuickError):
        encode_target(pd.Series([0, 1, 1]), "binary", class_order=(0, 1, 2))


def test_multiclass_labels_follow_the_class_order_and_default_to_count_order() -> None:
    y = pd.Series(["m", "z", "a", "z", "z", "m"])
    encoded, order = encode_target(y, "multiclass")
    assert order == ("z", "m", "a")  # z: 3, m: 2, a: 1 (by count, not alphabetical)
    assert encoded.tolist() == [1, 0, 2, 0, 0, 1]
    _, tied_order = encode_target(pd.Series(["y", "x", "y", "x", "z"]), "multiclass")
    assert tied_order == ("x", "y", "z")  # equal counts keep the sorted order of the values
    # the same order applies to a slice of the data
    subset, same = encode_target(pd.Series(["a", "a"]), "multiclass", class_order=order)
    assert subset.tolist() == [2, 2] and same == order
    integers, int_order = encode_target(pd.Series([5, 3, 3, 9]), "multiclass")
    assert int_order == (3, 5, 9) and integers.tolist() == [1, 0, 0, 2]


def test_multiclass_refuses_an_unknown_label_without_echoing_it() -> None:
    with pytest.raises(QuickError) as info:
        encode_target(pd.Series([f"{CANARY}_x", "a"]), "multiclass", class_order=("a", "b"))
    err = info.value
    assert err.reason is Reason.internal_error
    assert CANARY not in " ".join([str(err), repr(err), str(err.detail)])
    with pytest.raises(QuickError):
        encode_target(pd.Series(["a", "b"]), "multiclass", class_order=("a",))  # fewer than 2 classes
    with pytest.raises(QuickError):
        encode_target(pd.Series(["a", "b"]), "multiclass", class_order=("a", "a"))


def test_a_missing_label_is_an_error_not_a_class() -> None:
    for task, kw in (("binary", {"positive_value": 1}), ("multiclass", {})):
        with pytest.raises(QuickError):
            encode_target(pd.Series([0, 1, None, 1], dtype=object), task, **kw)  # type: ignore[arg-type]


def test_regression_target_is_float64_and_finite() -> None:
    y, order = encode_target(pd.Series([1, 2, 3]), "regression")
    assert y.dtype == np.float64 and y.tolist() == [1.0, 2.0, 3.0] and order == ()
    with pytest.raises(QuickError):
        encode_target(pd.Series([1.0, float("nan")]), "regression")
    with pytest.raises(QuickError):
        encode_target(pd.Series([1.0, float("inf")]), "regression")


# ------------------------------------------------------------------------------- the B1 order


def test_the_claim_is_persisted_after_the_models_are_saved_and_before_test_is_touched(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    seen: dict[str, Any] = {}
    frame = make_frame()
    base = build_inputs(frame)
    assert isinstance(base.test, TestData)
    data = base.test

    def loader() -> TestData:
        manifest = env.store.read_manifest()
        seen["claim"] = manifest.test_claim
        seen["models"] = sorted(p.name for p in env.paths.models_dir.iterdir())
        seen["predictions_exist"] = env.paths.artifact_path("final_predictions").exists()
        seen["evaluations"] = manifest.test_evaluations
        seen["files"] = {p.name: digest_file(p) for p in env.paths.models_dir.iterdir() if p.is_file()}
        return data

    outcome = run_step(env, replace(base, test=loader))
    result = result_of(outcome)
    claim = seen["claim"]
    assert claim is not None  # declared before the loader (the first read of test) ran
    assert seen["predictions_exist"] is False  # and before any prediction was written
    assert set(claim.model_digests) == {"final", "dummy", "linear"}
    assert claim.predictions_digest is None  # not yet: predictions come after
    assert seen["models"] == [
        "final_dummy.skops",
        "final_features_linear.skops",
        "final_features_tree.skops",
        "final_linear.skops",
        "final_model.skops",
    ]
    # each claimed digest covers BOTH files of the pair, and is the digest of the files saved before the claim
    pairs = {
        "final": ("final_model.skops", "final_features_linear.skops"),
        "dummy": ("final_dummy.skops", "final_features_tree.skops"),
        "linear": ("final_linear.skops", "final_features_linear.skops"),
    }
    for name, (model_file, features_file) in pairs.items():
        assert claim.model_digests[name] == metrics.model_bundle_digest(
            seen["files"][model_file], seen["files"][features_file]
        )
    assert result.model_digests == claim.model_digests
    assert seen["evaluations"] == 1


def test_the_result_names_the_claim_and_the_saved_predictions(tmp_path: Path) -> None:
    env, result = ok(tmp_path)
    path = env.paths.artifact_path("final_predictions")
    claim = env.claim()
    assert result.predictions_digest == digest_file(path) == claim.predictions_digest
    assert env.store.read_manifest().artifacts["final_predictions"] == result.predictions_digest
    assert result.model_digests == claim.model_digests
    assert result.test_evaluations == 1 and env.store.read_manifest().test_evaluations == 1
    # the file holds numbers only, nothing that needs pickle, and one array per claimed model
    with np.load(path, allow_pickle=False) as archive:
        assert sorted(archive.files) == ["dummy", "final", "linear"]
        for name in archive.files:
            assert archive[name].dtype == np.float64 and archive[name].shape == (N_TEST,)
    assert CANARY.encode() not in path.read_bytes()


def test_every_number_is_computed_from_the_saved_predictions_not_from_the_models(tmp_path: Path) -> None:
    """Recompute the test metrics independently from the stored scores file: they must be the step's."""
    env, result = ok(tmp_path)
    frame = make_frame()
    y_test = encode_target(frame["target"], "binary", positive_value=1)[0][N_TRAIN + N_VALID :]
    with np.load(env.paths.artifact_path("final_predictions"), allow_pickle=False) as archive:
        scores = {name: archive[name] for name in archive.files}
    assert result.test_value == pytest.approx(
        metrics.compute("binary", "average_precision", y_test, scores["final"])
    )
    assert result.dummy_value == pytest.approx(
        metrics.compute("binary", "average_precision", y_test, scores["dummy"])
    )
    assert result.linear_value == pytest.approx(
        metrics.compute("binary", "average_precision", y_test, scores["linear"])
    )
    assert result.n_test == N_TEST
    assert set(result.auxiliary) == {
        "roc_auc",
        "f1",
        "log_loss",
        "accuracy",
    }  # the primary one is not repeated
    assert result.auxiliary["roc_auc"] == pytest.approx(
        metrics.compute("binary", "roc_auc", y_test, scores["final"])
    )
    # the dummy is the prior of train + valid: one constant score
    assert len(np.unique(scores["dummy"])) == 1
    prior = float(
        np.mean(
            np.concatenate(
                [encode_target(frame["target"], "binary", positive_value=1)[0][: N_TRAIN + N_VALID]]
            )
        )
    )
    assert scores["dummy"][0] == pytest.approx(prior)


def test_the_models_are_refitted_on_train_plus_valid_and_the_features_too(tmp_path: Path) -> None:
    env, result = ok(tmp_path)
    from mlops_factory.quick import features

    saved = features.load_features(env.paths.models_dir / "final_features_tree.skops")
    assert saved.plan.n_fit_rows == N_TRAIN + N_VALID  # the plan was built and fitted on train + valid
    assert (
        features.load_features(env.paths.models_dir / "final_features_linear.skops").plan.n_fit_rows
        == N_TRAIN + N_VALID
    )
    model = models.load_model(
        env.paths.models_dir / "final_model.skops", family="logistic", task="binary", n_classes=2
    )
    frame = make_frame()
    both = pd.concat([frame.iloc[: N_TRAIN + N_VALID]], ignore_index=True)
    plan = features.build_feature_plan(roles_for(), both, for_linear=True)
    fitted, matrix = features.fit_transform(plan, both)
    y, _ = encode_target(frame["target"], "binary", positive_value=1)
    expected = models.make_model("logistic", "binary", {"C": 1.0}, 5, 1, n_classes=2).fit(
        matrix, y[: N_TRAIN + N_VALID]
    )
    test_rows = frame.iloc[N_TRAIN + N_VALID :]
    assert np.allclose(
        model.predict_scores(features.transform(fitted, test_rows)),
        expected.predict_scores(features.transform(fitted, test_rows)),
    )
    assert result.best_family == "logistic"


def test_hgb_is_refitted_with_the_tuned_parameters(tmp_path: Path) -> None:
    tuned = tune_result("hgb", HGB_PARAMS)
    env, result = ok(tmp_path, tune=tuned)
    model = models.load_model(
        env.paths.models_dir / "final_model.skops", family="hgb", task="binary", n_classes=2
    )
    assert model.estimator.max_iter == 30 and model.estimator.max_leaf_nodes == 8
    assert model.estimator.early_stopping is False
    assert result.best_family == "hgb"


def test_a_search_that_chose_the_baseline_refits_the_linear_baseline(tmp_path: Path) -> None:
    env, result = ok(tmp_path, tune=tune_result("linear_baseline", {}, time_cut=True))
    assert result.best_family == "linear_baseline"
    with np.load(env.paths.artifact_path("final_predictions"), allow_pickle=False) as archive:
        assert np.array_equal(archive["final"], archive["linear"])  # the final model IS the linear baseline
    assert result.test_value == pytest.approx(result.linear_value or 0.0)
    assert result.differences[1].verdict == "no_detectable_difference"  # final - linear is exactly zero
    assert result.time_cut is True


# ---------------------------------------------------------------------- resume: the whole B1 matrix


def test_a_crash_after_the_claim_lets_the_same_models_predict_again(tmp_path: Path) -> None:
    clean_env, clean = ok(tmp_path, name="clean")
    env = make_env(tmp_path, "crash")
    base = build_inputs(make_frame())
    assert isinstance(base.test, TestData)
    data = base.test
    calls = {"n": 0}

    def dying() -> TestData:
        calls["n"] += 1
        raise Crash  # the process dies the moment the test split is first read

    with pytest.raises(Crash):
        run_step(env, replace(base, test=dying))
    claim = env.claim()
    assert claim is not None and claim.predictions_digest is None
    assert not env.paths.artifact_path("final_predictions").exists()
    claimed_before = dict(claim.model_digests)
    # resume: the same models, no predictions yet -> they may predict again
    outcome = run_step(env, replace(base, test=data))
    resumed = result_of(outcome)
    assert env.claim().model_digests == claimed_before  # the claim was not rewritten
    assert comparable(resumed) == comparable(clean)  # identical to an uninterrupted run
    assert digest_file(env.paths.artifact_path("final_predictions")) == digest_file(
        clean_env.paths.artifact_path("final_predictions")
    )
    assert env.store.read_manifest().test_evaluations == 1


def test_a_crash_after_the_predictions_file_before_its_digest_is_recorded_recomputes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, clean = ok(tmp_path, name="clean")
    env = make_env(tmp_path, "crash")
    inputs = build_inputs(make_frame())
    with monkeypatch.context() as patch:
        patch.setattr(
            StepContext, "save_predictions_digest", lambda self, digest: (_ for _ in ()).throw(Crash())
        )
        with pytest.raises(Crash):
            run_step(env, inputs)
    assert env.paths.artifact_path("final_predictions").exists()  # the file was written (atomically)
    assert env.claim().predictions_digest is None  # but not recorded: the same models predict again
    resumed = result_of(run_step(env, inputs))
    assert comparable(resumed) == comparable(clean)


def test_a_crash_after_the_digest_reuses_the_predictions_and_never_calls_a_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, clean = ok(tmp_path, name="clean")
    env = make_env(tmp_path, "crash")
    inputs = build_inputs(make_frame())
    with monkeypatch.context() as patch:
        patch.setattr(final, "_evaluate", lambda *a, **k: (_ for _ in ()).throw(Crash()))
        with pytest.raises(Crash):
            run_step(env, inputs)
    assert env.claim().predictions_digest is not None
    saved = digest_file(env.paths.artifact_path("final_predictions"))
    predicted_rows: list[int] = []
    loaded: list[str] = []
    real_predict = models.QuickModel.predict_scores
    real_load = final.models.load_model

    def spy_predict(self: models.QuickModel, x: np.ndarray) -> np.ndarray:
        predicted_rows.append(len(x))
        return real_predict(self, x)

    def spy_load(*a: Any, **k: Any) -> Any:
        loaded.append("load")
        return real_load(*a, **k)

    with monkeypatch.context() as patch:
        patch.setattr(models.QuickModel, "predict_scores", spy_predict)
        patch.setattr(final.models, "load_model", spy_load)
        resumed = result_of(run_step(env, inputs))
    assert N_TEST not in predicted_rows  # nothing predicted the test rows again (valid has 90 rows)
    assert loaded == []  # the claimed models were not even loaded
    assert digest_file(env.paths.artifact_path("final_predictions")) == saved  # not rewritten
    assert comparable(resumed) == comparable(clean)


def test_after_a_complete_run_the_step_is_skipped_and_a_second_call_reuses_the_predictions(
    tmp_path: Path,
) -> None:
    env, first = ok(tmp_path)
    inputs = build_inputs(make_frame())
    again = run_step(env, inputs)
    assert again.ran == []  # `final` is done: not executed again
    # called directly a second time, the saved predictions are reused (same models, same numbers)
    ctx = StepContext(env.store, "final", {})
    second = run_final(ctx, inputs)
    assert second.model_dump() == first.model_dump()
    assert env.store.read_manifest().test_evaluations == 1


def _replace_final_model(env: Env, C: float) -> None:
    data = make_frame()
    train = data.iloc[: N_TRAIN + N_VALID].reset_index(drop=True)
    plan = final.features.build_feature_plan(roles_for(), train, for_linear=True)
    _, matrix = final.features.fit_transform(plan, train)
    y = encode_target(data["target"], "binary", positive_value=1)[0][: N_TRAIN + N_VALID]
    other = models.make_model("logistic", "binary", {"C": C}, 5, 1, n_classes=2).fit(matrix, y)
    models.save_model(other, env.paths.models_dir, "final_model")


def test_another_model_after_a_claim_is_test_already_used_and_nothing_is_predicted(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    base = build_inputs(make_frame())

    def dying() -> TestData:
        raise Crash

    with pytest.raises(Crash):
        run_step(env, replace(base, test=dying))
    claimed = dict(env.claim().model_digests)
    _replace_final_model(env, C=0.001)  # the model on disk is no longer the claimed one
    touched: list[str] = []

    def spy() -> TestData:
        touched.append("test")
        assert isinstance(base.test, TestData)
        return base.test

    outcome = run_step(env, replace(base, test=spy))
    assert (outcome.state, outcome.reason, outcome.exit_code) == ("failed", "test_already_used", 1)
    assert touched == []  # the test split was not read
    assert not env.paths.artifact_path("final_predictions").exists()
    assert env.claim().model_digests == claimed and env.claim().predictions_digest is None
    assert env.store.read_manifest().test_evaluations == 1
    # and it stays refused: one test split, one set of models
    again = run_step(env, replace(base, test=spy))
    assert again.reason == "test_already_used" and touched == []


def test_a_changed_feature_file_is_another_model_too(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    base = build_inputs(make_frame())
    with pytest.raises(Crash):
        run_step(env, replace(base, test=lambda: (_ for _ in ()).throw(Crash())))
    # refit the features on other rows: the estimator file is unchanged but its transformer is not
    other = make_frame(seed=99).iloc[:200].reset_index(drop=True)
    plan = final.features.build_feature_plan(roles_for(), other, for_linear=True)
    fitted, _ = final.features.fit_transform(plan, other)
    final.features.save_features(fitted, env.paths.models_dir / "final_features_linear.skops")
    outcome = run_step(env, base)
    assert outcome.reason == "test_already_used"


def test_saved_predictions_do_not_save_another_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = make_env(tmp_path)
    inputs = build_inputs(make_frame())
    with monkeypatch.context() as patch:
        patch.setattr(final, "_evaluate", lambda *a, **k: (_ for _ in ()).throw(Crash()))
        with pytest.raises(Crash):
            run_step(env, inputs)
    _replace_final_model(env, C=50.0)
    outcome = run_step(env, inputs)
    assert outcome.reason == "test_already_used"  # the digests are compared before the predictions are reused


def test_a_claim_for_other_models_refuses_before_the_test_is_read(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    inputs = build_inputs(make_frame())
    touched: list[int] = []
    assert isinstance(inputs.test, TestData)
    data = inputs.test

    def spy() -> TestData:
        touched.append(1)
        return data

    foreign = {"final": D, "dummy": "sha256:" + "cd" * 32, "linear": "sha256:" + "ef" * 32}

    def claim_foreign(ctx: StepContext) -> None:
        final._refit_and_save(inputs, env.paths.models_dir)  # the models exist, but another set was claimed
        ctx.claim_test(foreign)

    outcome = run_step(env, replace(inputs, test=spy), before=claim_foreign)
    assert outcome.reason == "test_already_used" and touched == []
    assert env.claim().model_digests == foreign


def test_a_missing_model_file_after_the_claim_is_run_corrupt_not_a_refit(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    base = build_inputs(make_frame())
    with pytest.raises(Crash):
        run_step(env, replace(base, test=lambda: (_ for _ in ()).throw(Crash())))
    (env.paths.models_dir / "final_model.skops").unlink()
    outcome = run_step(env, base)
    assert (outcome.reason, outcome.exit_code) == ("run_corrupt", 1)
    assert not (env.paths.models_dir / "final_model.skops").exists()  # no silent refit behind a claim


def test_saved_predictions_that_changed_are_run_corrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = make_env(tmp_path)
    inputs = build_inputs(make_frame())
    with monkeypatch.context() as patch:
        patch.setattr(final, "_evaluate", lambda *a, **k: (_ for _ in ()).throw(Crash()))
        with pytest.raises(Crash):
            run_step(env, inputs)
    path = env.paths.artifact_path("final_predictions")
    path.write_bytes(path.read_bytes()[:-8] + b"\x00" * 8)
    with pytest.raises(QuickError) as info:  # `verify_run` refuses before the step starts
        run_step(env, inputs)
    assert info.value.reason is Reason.run_corrupt


def test_predictions_that_do_not_fit_the_test_rows_are_run_corrupt(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    inputs = build_inputs(make_frame())
    with pytest.raises(Crash):
        run_step(env, replace(inputs, test=lambda: (_ for _ in ()).throw(Crash())))
    claimed = env.claim().model_digests
    del claimed
    # a predictions file with the wrong number of rows, recorded in the claim (a tampered run)
    bad = {name: np.zeros(7) for name in final.MEMBERS}
    path = env.paths.artifact_path("final_predictions")
    path.write_bytes(final._npz_bytes(bad))
    outcome = run_step(env, inputs, before=lambda ctx: ctx.save_predictions_digest(digest_file(path)))
    assert outcome.reason == "run_corrupt"


def test_the_npz_is_byte_deterministic_and_loads_without_pickle() -> None:
    arrays = {"final": np.array([0.25, 0.5]), "dummy": np.array([0.1, 0.1]), "linear": np.array([0.3, 0.4])}
    assert final._npz_bytes(arrays) == final._npz_bytes(dict(reversed(list(arrays.items()))))
    import io

    with np.load(io.BytesIO(final._npz_bytes(arrays)), allow_pickle=False) as archive:
        assert sorted(archive.files) == ["dummy", "final", "linear"]


# ------------------------------------------------------------- the test split is never used to fit


def test_nothing_before_the_claim_depends_on_the_test_rows(tmp_path: Path) -> None:
    """Two runs that differ ONLY in the test rows (features and labels corrupted) save the same models, give
    the same validation value and the same importance: the test split touched neither the refit nor the
    search-stage model."""
    frame = make_frame()
    scrambled = frame.copy()
    rng = np.random.default_rng(1234)
    test_rows = scrambled.index >= N_TRAIN + N_VALID
    scrambled.loc[test_rows, "sig"] = rng.normal(size=int(test_rows.sum())) * 50
    scrambled.loc[test_rows, "noise"] = 1e9
    scrambled.loc[test_rows, "cat"] = f"{CANARY}_never_seen_in_train"
    scrambled.loc[test_rows, "target"] = 1 - scrambled.loc[test_rows, "target"]
    tune = tune_result("hgb", HGB_PARAMS)
    env_a, a = ok(tmp_path, frame, "a", tune=tune)
    env_b, b = ok(tmp_path, scrambled, "b", tune=tune)
    rows = frame.iloc[N_TRAIN : N_TRAIN + N_VALID]

    def saved_scores(env: Env) -> np.ndarray:
        feats = final.features.load_features(env.paths.models_dir / "final_features_tree.skops")
        model = models.load_model(
            env.paths.models_dir / "final_model.skops", family="hgb", task="binary", n_classes=2
        )
        return model.predict_scores(final.features.transform(feats, rows))

    assert np.array_equal(saved_scores(env_a), saved_scores(env_b))  # the very same fitted models
    assert a.valid_value == b.valid_value
    assert a.importances == b.importances
    assert (
        a.test_value != b.test_value and a.predictions_digest != b.predictions_digest
    )  # test was used for this only


def test_the_search_stage_model_and_the_refit_never_see_the_test_labels(tmp_path: Path) -> None:
    """The order of events: the three refits on train + valid, the search-stage fit (train rows) for the
    importance, and only then the first read of test: nothing is fitted after the test split is read."""
    env = make_env(tmp_path)
    base = build_inputs(make_frame(), tune=tune_result("hgb", HGB_PARAMS))
    order: list[str] = []
    assert isinstance(base.test, TestData)
    data = base.test
    real_fit = models.QuickModel.fit

    def spy_fit(self: models.QuickModel, x: np.ndarray, y: np.ndarray) -> models.QuickModel:
        order.append(f"fit:{len(x)}")
        return real_fit(self, x, y)

    def loader() -> TestData:
        order.append("test")
        return data

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(models.QuickModel, "fit", spy_fit)
        result_of(run_step(env, replace(base, test=loader)))
    assert "test" in order
    before_test = order[: order.index("test")]
    # the three refits on train + valid, then the search-stage (train rows) fit for the importance
    assert before_test == [f"fit:{N_TRAIN + N_VALID}"] * 3 + [f"fit:{N_TRAIN}"]
    assert order[order.index("test") + 1 :] == []  # nothing is fitted behind the claim


# ------------------------------------------------------------------------- the interval method


@pytest.mark.parametrize(
    ("strategy", "method"),
    [
        ("stratified", "paired_bootstrap"),
        ("random", "paired_bootstrap"),
        ("group", "cluster_bootstrap"),
        ("time", "block_bootstrap"),
    ],
)
def test_the_interval_method_follows_the_split(tmp_path: Path, strategy: str, method: str) -> None:
    _, result = ok(tmp_path, strategy=strategy)
    assert result.interval.method == method
    assert result.strategy == strategy
    assert result.interval.n_boot == 300 and result.interval.metric == "average_precision"
    assert (
        result.interval.lo is not None and result.interval.lo <= result.interval.value <= result.interval.hi
    )  # type: ignore[operator]


def test_a_group_split_resamples_the_test_groups(tmp_path: Path) -> None:
    frame = make_frame()
    one = ok(tmp_path, frame, "a", strategy="group", groups=np.arange(N_TEST) // 5)[1]
    other = ok(
        tmp_path, frame, "b", strategy="group", groups=np.zeros(N_TEST, dtype=int) + (np.arange(N_TEST) % 2)
    )[1]
    paired = ok(tmp_path, frame, "c", strategy="stratified")[1]
    assert (one.interval.lo, one.interval.hi) != (paired.interval.lo, paired.interval.hi)
    assert one.interval.value == paired.interval.value == other.interval.value  # the point value is the same
    # two clusters cannot give a defined, narrow interval: the group ids are what is resampled
    assert (other.interval.lo, other.interval.hi) != (one.interval.lo, one.interval.hi)


def test_a_time_split_uses_the_time_order_of_the_test_rows(tmp_path: Path) -> None:
    frame = make_frame()
    ordered = ok(tmp_path, frame, "a", strategy="time", time_order=np.arange(N_TEST))[1]
    reversed_ = ok(tmp_path, frame, "b", strategy="time", time_order=np.arange(N_TEST)[::-1])[1]
    shuffled = ok(
        tmp_path, frame, "c", strategy="time", time_order=np.random.default_rng(1).permutation(N_TEST)
    )[1]
    paired = ok(tmp_path, frame, "d", strategy="stratified")[1]
    bounds = {(r.interval.lo, r.interval.hi) for r in (ordered, shuffled, paired)}
    assert len(bounds) == 3  # the blocks are runs of consecutive rows in time order
    assert ordered.interval.value == shuffled.interval.value == paired.interval.value
    del reversed_


def test_an_in_memory_test_without_its_time_order_is_refused_before_any_claim(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    base = build_inputs(make_frame(), strategy="time")
    assert isinstance(base.test, TestData)
    broken = TestData(frame=base.test.frame, y=base.test.y, groups=None, time_order=None)
    outcome = run_step(env, replace(base, test=broken))
    assert (outcome.reason, outcome.exit_code) == ("internal_error", 1)
    assert env.claim() is None  # the test split was not declared, so it is not used up
    assert not env.paths.artifact_path("final_predictions").exists()
    # the same run is complete once the time order is supplied
    assert result_of(run_step(env, base)).interval.method == "block_bootstrap"
    assert env.claim() is not None


def test_a_callable_test_without_its_time_order_fails_after_the_claim_and_resume_reuses_it(
    tmp_path: Path,
) -> None:
    env = make_env(tmp_path)
    base = build_inputs(make_frame(), strategy="time")
    assert isinstance(base.test, TestData)
    good = base.test
    broken = TestData(frame=good.frame, y=good.y, groups=None, time_order=None)
    outcome = run_step(env, replace(base, test=lambda: broken))
    assert (outcome.reason, outcome.exit_code) == ("internal_error", 1)
    claim = env.claim()
    assert claim is not None and not env.paths.artifact_path("final_predictions").exists()
    claims: list[int] = []
    real_claim = StepContext.claim_test

    def counting(self: StepContext, digests: Any) -> Any:
        claims.append(1)
        return real_claim(self, digests)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(StepContext, "claim_test", counting)
        resumed = run_final(StepContext(env.store, "final", {}), replace(base, test=lambda: good))
    assert claims == []  # RECOMPUTE: the claim of the first attempt is reused, no second claim
    after = env.claim()
    assert (after.model_digests, after.at) == (claim.model_digests, claim.at)  # the claim was not rewritten
    assert after.predictions_digest is not None and env.store.read_manifest().test_evaluations == 1
    assert resumed.interval.method == "block_bootstrap"


@pytest.mark.parametrize(
    ("strategy", "field"),
    [("time", "time_order"), ("group", "groups")],
)
def test_a_missing_split_key_in_an_in_memory_test_is_refused_before_any_claim(
    tmp_path: Path, strategy: str, field: str
) -> None:
    base = build_inputs(make_frame(), strategy=strategy)
    assert isinstance(base.test, TestData)
    key = np.asarray(getattr(base.test, field), dtype=np.float64).copy()
    key[7] = np.nan
    for broken_key in (key, key[:-1]):  # a missing value, and a key that is not one per row
        env = make_env(tmp_path, f"{field}{len(broken_key)}")
        broken = replace(base.test, **{field: broken_key})
        outcome = run_step(env, replace(base, test=broken))
        assert (outcome.reason, outcome.exit_code) == ("internal_error", 1)
        assert env.claim() is None and not any(env.paths.models_dir.iterdir())


def test_a_wrong_class_order_or_metric_is_refused_before_anything_is_fitted(tmp_path: Path) -> None:
    good = build_inputs(make_frame())
    for name, broken in (
        ("order", replace(good, class_order=(0, 1, 2))),
        ("metric", replace(good, metric="mae")),
    ):
        env = make_env(tmp_path, name)
        outcome = run_step(env, broken)
        assert outcome.reason in ("internal_error", "metric_not_allowed")
        assert env.claim() is None and not any(env.paths.models_dir.iterdir())


def test_a_group_split_without_the_group_ids_is_refused(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    base = build_inputs(make_frame(), strategy="group")
    assert isinstance(base.test, TestData)
    broken = TestData(frame=base.test.frame, y=base.test.y)
    assert run_step(env, replace(base, test=broken)).reason == "internal_error"


# ------------------------------------------------------------------------------------- verdicts


def test_a_real_signal_is_better_than_the_dummy_and_is_not_worse_than_linear(tmp_path: Path) -> None:
    _, result = ok(tmp_path, tune=tune_result("hgb", HGB_PARAMS))
    assert result.verdict_vs_dummy == "better"
    assert result.verdict_vs_linear in ("no_detectable_difference", "better", "worse")
    assert result.differences[0].baseline == "dummy" and result.differences[1].baseline == "linear"
    dummy_diff = result.differences[0]
    assert (
        dummy_diff.lo is not None and dummy_diff.lo > 0
    )  # an interval that excludes 0 on the improving side
    assert dummy_diff.diff == pytest.approx((result.test_value or 0) - (result.dummy_value or 0))


def _noise_verdicts(tmp_path: Path, metric: str, seeds: range) -> list[tuple[str, str]]:
    out = []
    for seed in seeds:
        _, result = ok(
            tmp_path / f"s{seed}", make_frame(signal=False, seed=seed), "p", n_boot=200, metric=metric
        )
        out.append((result.verdict_vs_dummy, result.verdict_vs_linear))
    return out


def test_noise_is_better_than_the_dummy_no_more_often_than_chance_allows(tmp_path: Path) -> None:
    """Forty noise datasets with a metric whose dummy value is exact (auc 0.5): 'better' stays near alpha."""
    verdicts = _noise_verdicts(tmp_path, "roc_auc", range(40))
    assert sum(1 for v, _ in verdicts if v == "better") <= 6  # one-sided alpha is 2.5%, so ~1 expected
    assert sum(1 for _, v in verdicts if v == "better") <= 6
    assert {v for pair in verdicts for v in pair} <= {
        "better",
        "worse",
        "no_detectable_difference",
        "inconclusive",
    }
    assert sum(1 for v, _ in verdicts if v == "no_detectable_difference") >= 25


def test_average_precision_against_a_constant_dummy_on_noise_is_a_documented_limitation(
    tmp_path: Path,
) -> None:
    """Design 18 section 6.4: the percentile bootstrap around a biased average precision can say `better` on
    noise at a small n (7 of 40 here at n_test = 100, above the nominal 2.5%). The verdict is the interval's,
    unguarded; what is asserted is that the rate is far from the signal's (most noise runs are no difference)
    and that the size at which this happens is the one the constant warns about."""
    verdicts = _noise_verdicts(tmp_path, "average_precision", range(40))
    assert N_TEST < SMALL_SAMPLE_CAUTION_N == 200
    assert sum(1 for v, _ in verdicts if v == "better") <= 14
    assert sum(1 for v, _ in verdicts if v == "no_detectable_difference") >= 20


def test_signal_is_found_in_most_datasets_where_noise_is_not(tmp_path: Path) -> None:
    found = 0
    for seed in range(12):
        _, result = ok(tmp_path / f"s{seed}", make_frame(signal=True, seed=100 + seed), "p", n_boot=200)
        found += result.verdict_vs_dummy == "better"
    assert found >= 11


def test_regression_better_worse_and_the_direction_of_the_error_metrics(tmp_path: Path) -> None:
    good = tune_result("ridge", {"alpha": 0.01}, direction="minimize")
    env_a, better = ok(tmp_path, make_frame(task="regression"), "a", task="regression", tune=good)
    assert better.direction == "minimize" and better.primary_metric == "mae"
    assert better.verdict_vs_dummy == "better"  # a LOWER mae than the dummy is an improvement
    assert (better.test_value or 0) < (better.dummy_value or 0)
    bad = tune_result("ridge", {"alpha": 1e9}, direction="minimize")  # shrunk to the mean
    _, worse = ok(tmp_path, make_frame(task="regression"), "b", task="regression", tune=bad)
    assert worse.verdict_vs_linear == "worse"  # a HIGHER mae than the linear baseline
    assert (worse.test_value or 0) > (worse.linear_value or 0)
    assert worse.valid_value is not None
    assert set(better.residual_quantiles) == {"q05", "q25", "q50", "q75", "q95"}
    q = better.residual_quantiles
    assert q["q05"] <= q["q25"] <= q["q50"] <= q["q75"] <= q["q95"]
    # the residual is y - prediction (a model that predicts too low has a positive residual)
    y_test = make_frame(task="regression")["target"].to_numpy()[N_TRAIN + N_VALID :]
    with np.load(env_a.paths.artifact_path("final_predictions"), allow_pickle=False) as archive:
        residual = y_test - archive["final"]
    for level, name in ((0.05, "q05"), (0.5, "q50"), (0.95, "q95")):
        assert q[name] == pytest.approx(float(np.quantile(residual, level)))
    assert better.class_report == () and better.confusion == () and better.minority_count is None


def test_r2_as_primary_metric_is_maximised(tmp_path: Path) -> None:
    good = tune_result("ridge", {"alpha": 0.01}, direction="maximize")
    _, result = ok(tmp_path, make_frame(task="regression"), task="regression", tune=good, metric="r2")
    assert result.direction == "maximize" and result.verdict_vs_dummy == "better"


def test_a_small_test_is_inconclusive(tmp_path: Path) -> None:
    frame = make_frame()
    small = frame.iloc[N_TRAIN + N_VALID : N_TRAIN + N_VALID + 20].reset_index(drop=True)
    _, result = ok(tmp_path, frame, test_frame=small)
    assert result.n_test == 20
    assert result.verdict_vs_dummy == "inconclusive" == result.verdict_vs_linear
    assert all(d.verdict == "inconclusive" for d in result.differences)


def test_a_minority_class_below_five_is_inconclusive(tmp_path: Path) -> None:
    frame = make_frame()
    test = frame.iloc[N_TRAIN + N_VALID :].reset_index(drop=True)
    test["target"] = 0
    test.loc[[3, 20, 50], "target"] = 1  # 3 positives in 100 rows
    _, result = ok(tmp_path, frame, test_frame=test)
    assert result.n_test == N_TEST and result.minority_count == 3
    assert result.verdict_vs_dummy == "inconclusive" and result.verdict_vs_linear == "inconclusive"


def test_a_single_class_test_has_undefined_metrics_and_is_inconclusive(tmp_path: Path) -> None:
    frame = make_frame()
    test = frame.iloc[N_TRAIN + N_VALID :].reset_index(drop=True)
    test["target"] = 0
    _, result = ok(tmp_path, frame, test_frame=test)
    assert result.test_value is None and result.dummy_value is None  # undefined, not zero
    assert result.interval.undefined is True and result.interval.lo is None
    assert result.verdict_vs_dummy == "inconclusive"
    assert json.loads(result.model_dump_json())["test_value"] is None


def test_verdict_words_are_descriptions_never_a_pass_or_a_fail(tmp_path: Path) -> None:
    _, result = ok(tmp_path)
    text = result.model_dump_json().lower()
    for word in ("pass", "fail", "accepted", "rejected", "deploy", "approved"):
        assert word not in text
    for verdict in (
        result.verdict_vs_dummy,
        result.verdict_vs_linear,
        *(d.verdict for d in result.differences),
    ):
        assert verdict in ("better", "worse", "no_detectable_difference", "inconclusive")


# ---------------------------------------------------------------------- classification extras


def test_multiclass_report_has_safe_labels_counts_and_a_confusion_matrix(tmp_path: Path) -> None:
    frame = make_frame(task="multiclass")
    raw = frame["target"].map({0: "alpha", 1: "beta", 2: "bad/label!"})
    frame = frame.assign(target=raw)
    _, order = encode_target(frame["target"], "multiclass")
    assert len(order) == 3
    tuned = tune_result("hgb", HGB_PARAMS)
    env, result = ok(tmp_path, frame, task="multiclass", tune=tuned)
    assert result.primary_metric == "macro_f1" and result.minority_count is not None
    assert [c.index for c in result.class_report] == [0, 1, 2]
    labels = [c.label for c in result.class_report]
    expected = [lab if lab != "bad/label!" else f"class_{i}" for i, lab in enumerate(order)]
    assert labels == expected
    assert "bad/label!" not in result.model_dump_json()
    assert sum(c.support for c in result.class_report) == N_TEST
    assert sum(c.predicted for c in result.class_report) == N_TEST
    matrix = np.array(result.confusion)
    assert matrix.shape == (3, 3) and matrix.sum() == N_TEST
    for c in result.class_report:
        assert c.support == matrix[c.index].sum() and c.predicted == matrix[:, c.index].sum()
        assert c.true_positive == matrix[c.index, c.index]
    # the counts are those of the saved scores
    with np.load(env.paths.artifact_path("final_predictions"), allow_pickle=False) as archive:
        assert archive["final"].shape == (N_TEST, 3)
        predicted = np.argmax(archive["final"], axis=1)
    assert [int((predicted == i).sum()) for i in range(3)] == [c.predicted for c in result.class_report]
    assert result.auxiliary.keys() == {"accuracy", "log_loss"}


def test_binary_confusion_uses_the_half_threshold(tmp_path: Path) -> None:
    env, result = ok(tmp_path)
    with np.load(env.paths.artifact_path("final_predictions"), allow_pickle=False) as archive:
        hard = (archive["final"] >= 0.5).astype(int)
    y_test = encode_target(make_frame()["target"], "binary", positive_value=1)[0][N_TRAIN + N_VALID :]
    tn = int(((hard == 0) & (y_test == 0)).sum())
    fp = int(((hard == 1) & (y_test == 0)).sum())
    fn = int(((hard == 0) & (y_test == 1)).sum())
    tp = int(((hard == 1) & (y_test == 1)).sum())
    assert result.confusion == ((tn, fp), (fn, tp))
    assert [(c.label, c.support, c.predicted, c.true_positive) for c in result.class_report] == [
        ("0", tn + fp, tn + fn, tn),
        ("1", fn + tp, fp + tp, tp),
    ]


# ------------------------------------------------------------------------------------ importance


def test_importance_finds_the_planted_column_per_source_column_without_values(tmp_path: Path) -> None:
    _, result = ok(tmp_path, tune=tune_result("hgb", HGB_PARAMS), importance_repeats=5)
    by_name = {e.source.name: e.importance for e in result.importances}
    assert set(by_name) == {"sig", "noise", "cat"}  # one entry per SOURCE column, never per one-hot level
    assert [e.source.position for e in result.importances] == [1, 2, 3]
    assert by_name["sig"] is not None and by_name["sig"] > 0.1
    assert abs(by_name["noise"] or 0.0) < 0.05 and abs(by_name["cat"] or 0.0) < 0.05
    assert by_name["sig"] > 5 * max(abs(by_name["noise"] or 0.0), abs(by_name["cat"] or 0.0))
    assert result.importance_model == "search_stage_train_only" and result.importance_repeats == 5
    text = result.model_dump_json()
    assert CANARY not in text and "cat=" not in text  # no category value, no `col=value` name


def test_importance_is_the_drop_of_a_train_only_model_on_valid_and_never_the_final_model(
    tmp_path: Path,
) -> None:
    """`late` is informative only in the valid rows. A train-only model ignores it (importance ~0); a model
    refitted on train + valid would use it (the contrast case, where train carries it too)."""
    columns = ("sig", "late")
    linear = tune_result("logistic", {"C": 1.0})
    _, result = ok(tmp_path, make_frame(late_in_valid=True), columns=columns, tune=linear)
    by_name = {e.source.name: e.importance or 0.0 for e in result.importances}
    assert by_name["sig"] > 0.2
    assert abs(by_name["late"]) < 0.02
    informative = make_frame(late_in_valid=False)
    informative["late"] = 3.0 * (
        informative["target"] - informative["target"].mean()
    ) + 0.2 * np.random.default_rng(0).normal(size=len(informative))
    _, used = ok(tmp_path / "again", informative, columns=columns, tune=linear)
    assert {e.source.name: e.importance or 0.0 for e in used.importances}["late"] > 0.1


def test_importance_is_deterministic_and_leaves_the_valid_frame_alone(tmp_path: Path) -> None:
    frame = make_frame()
    inputs = build_inputs(frame, tune=tune_result("hgb", HGB_PARAMS))
    before = inputs.valid.frame.copy(deep=True)
    first = final._search_stage(inputs)
    second = final._search_stage(inputs)
    assert first == second
    pd.testing.assert_frame_equal(inputs.valid.frame, before)
    other = final._search_stage(replace(inputs, seed=6))
    assert other[1] != first[1]  # another seed permutes differently


def test_importance_sign_for_a_metric_that_is_minimised(tmp_path: Path) -> None:
    good = tune_result("ridge", {"alpha": 0.1}, direction="minimize")
    _, result = ok(tmp_path, make_frame(task="regression"), task="regression", tune=good)
    by_name = {e.source.name: e.importance or 0.0 for e in result.importances}
    assert by_name["sig"] > 0.2  # a bigger mae after shuffling is a positive importance
    assert result.valid_value is not None


def test_search_stage_valid_value_is_the_model_fitted_on_train_only(tmp_path: Path) -> None:
    frame = make_frame()
    inputs = build_inputs(frame, tune=tune_result("logistic", {"C": 1.0}))
    value, _ = final._search_stage(inputs)
    plan = final.features.build_feature_plan(inputs.roles, inputs.train.frame, for_linear=True)
    fitted, x = final.features.fit_transform(plan, inputs.train.frame)
    model = models.make_model("logistic", "binary", {"C": 1.0}, 5, 1, n_classes=2).fit(x, inputs.train.y)
    expected = metrics.compute(
        "binary",
        "average_precision",
        inputs.valid.y,
        model.predict_scores(final.features.transform(fitted, inputs.valid.frame)),
    )
    assert value == pytest.approx(expected)


# --------------------------------------------------------------------------- privacy and shape


def test_no_category_value_reaches_the_result_the_manifest_or_the_predictions(tmp_path: Path) -> None:
    env, result = ok(tmp_path, tune=tune_result("hgb", HGB_PARAMS))
    manifest_text = env.paths.manifest_path.read_text(encoding="utf-8")
    for text in (result.model_dump_json(), repr(result), manifest_text):
        assert CANARY not in text
    assert CANARY.encode() not in env.paths.artifact_path("final_predictions").read_bytes()
    step_file = env.paths.step_path("final")
    assert step_file.exists() and CANARY not in step_file.read_text(encoding="utf-8")


def test_the_result_round_trips_and_carries_the_flags_the_report_needs(tmp_path: Path) -> None:
    _, result = ok(tmp_path, tune=tune_result("logistic", {"C": 1.0}, time_cut=True))
    assert FinalResult.model_validate(json.loads(result.model_dump_json())).digest() == result.digest()
    assert result.time_cut is True and result.valid_value_optimistic is True
    assert result.n_valid == N_VALID and result.valid_value is not None
    assert set(result.baseline_auxiliary) == {"dummy", "linear"}


def test_a_result_without_the_new_fields_still_loads() -> None:
    old = {
        "primary_metric": "average_precision",
        "direction": "maximize",
        "best_family": "hgb",
        "n_test": 18,
        "interval": {"metric": "average_precision", "method": "paired_bootstrap"},
        "verdict_vs_dummy": "better",
        "verdict_vs_linear": "inconclusive",
        "model_digests": {"final": D},
    }
    loaded = FinalResult.model_validate(old)
    assert loaded.class_report == () and loaded.time_cut is False and loaded.importance_model is None


def test_the_inputs_are_checked_before_anything_is_fitted(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    good = build_inputs(make_frame())
    broken = replace(good, train=SplitData(good.train.frame, good.train.y[:-1]))
    outcome = run_step(env, broken)
    assert outcome.reason == "internal_error"
    assert env.claim() is None and not any(env.paths.models_dir.iterdir())
    no_best = replace(good, tune=tune_result(None))  # type: ignore[arg-type]
    assert run_step(make_env(tmp_path, "q"), no_best).reason == "internal_error"


def test_a_stale_model_file_of_another_family_is_removed_before_the_claim(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    stale = env.paths.models_dir / "final_model.ubj"
    stale.write_bytes(b"left over from an earlier attempt")
    result_of(run_step(env, build_inputs(make_frame())))
    assert not stale.exists()


def test_the_final_module_has_no_pickle_and_no_dev_import() -> None:
    source = Path(final.__file__).read_text(encoding="utf-8")
    for forbidden in (
        "import pickle",
        "joblib",
        "mlops_factory.testing",
        "mlops_factory.harness",
        "data.split",
    ):
        assert forbidden not in source
    assert "allow_pickle=False" in source and "allow_pickle=True" not in source


# ---------------------------------------------------------------------- the boosters, in a child


def test_lightgbm_and_xgboost_finals_run_in_a_child_process_through_the_real_step_runner(
    tmp_path: Path,
) -> None:
    code = f"""
        import json, sys
        from pathlib import Path
        import numpy as np, pandas as pd
        from mlops_factory.paths import FactoryPaths
        from mlops_factory.quick import boosters, final
        from mlops_factory.quick.final import FinalInputs, SplitData, TestData, encode_target, run_final
        from mlops_factory.quick.ids import QuickPaths, new_run_id
        from mlops_factory.quick.limits import limits_for
        from mlops_factory.quick.manifest import RunManifest, RunStore
        from mlops_factory.quick.request import QuickRequest
        from mlops_factory.quick.results import (ColumnRef, ColumnRoles, FamilyTune, SplitCounts,
                                                 SplitResult, TuneResult)
        from mlops_factory.quick.steps import StepContext, StepSpec, run_steps

        assert boosters.available_boosters().available
        rng = np.random.default_rng(0)
        n = 400
        x = rng.normal(size=(n, 3))
        y = (x[:, 0] + 0.3 * rng.normal(size=n) > 0).astype(int)
        frame = pd.DataFrame({{"target": y, "a": x[:, 0], "b": x[:, 1], "c": x[:, 2]}})
        roles = ColumnRoles(target=ColumnRef(position=0, name="target"),
                            features=tuple(ColumnRef(position=i, name=nm)
                                           for i, nm in ((1, "a"), (2, "b"), (3, "c"))))
        split = SplitResult(strategy="stratified", seed=1,
                            counts=SplitCounts(n_train=260, n_valid=60, n_test=80),
                            realised_ratios=(0.65, 0.15, 0.2), assignment_digest="sha256:" + "ab" * 32)
        out = {{}}
        for family in ("lightgbm", "xgboost"):
            tune = TuneResult(direction="maximize", trials_requested=4,
                              families=(FamilyTune(family=family, allocated_trials=4,
                                                   completed=4, failed=0),),
                              best_family=family, best_value=0.9,
                              best_params={{"n_estimators": 60, "learning_rate": 0.1}})
            fp = FactoryPaths(Path({str(tmp_path)!r}) / family)
            fp.root.mkdir(parents=True)
            paths = QuickPaths(fp, new_run_id())
            paths.create_run_dirs()
            request = QuickRequest(data="unused.csv", target="target")
            store = RunStore(paths)
            store.create(request, RunManifest.new(paths.run_id, request))
            yy, order = encode_target(frame["target"], "binary", positive_value=1)
            inputs = FinalInputs(
                task="binary", n_classes=2, metric="average_precision", seed=3, limits=limits_for("lite"),
                roles=roles, split=split, class_order=order,
                train=SplitData(frame.iloc[:260].reset_index(drop=True), yy[:260]),
                valid=SplitData(frame.iloc[260:320].reset_index(drop=True), yy[260:320]),
                test=TestData(frame.iloc[320:].reset_index(drop=True), yy[320:]),
                tune=tune, n_boot=200)
            spec = StepSpec("final", lambda ctx: run_final(ctx, inputs))
            outcome = run_steps(store, store.read_manifest(), [spec])
            assert outcome.reason is None, outcome.reason
            result = outcome.results["final"]
            again = run_final(StepContext(store, "final", {{}}), inputs)  # REUSE_PREDICTIONS
            out[family] = {{
                "verdict": result.verdict_vs_dummy,
                "files": sorted(p.name for p in paths.models_dir.iterdir()),
                "claimed": sorted(store.read_manifest().test_claim.model_digests),
                "same_after_reuse": again.model_dump() == result.model_dump(),
                "test_value": result.test_value,
                "importances": len(result.importances),
            }}
        out["torch"] = "torch" in sys.modules
        print(json.dumps(out))
        """
    out = _child(code)
    assert out["torch"] is False
    for family, suffix in (("lightgbm", ".txt"), ("xgboost", ".ubj")):
        info = out[family]
        assert info["verdict"] == "better" and info["same_after_reuse"] is True
        assert f"final_model{suffix}" in info["files"] and info["claimed"] == ["dummy", "final", "linear"]
        assert info["importances"] == 3 and info["test_value"] > 0.8


def _child(code: str, timeout: int = 500) -> dict[str, Any]:
    env = {k: v for k, v in os.environ.items() if k != "FACTORY_QUICK_DISABLE_BOOSTERS"}
    env["FACTORY_NO_NETWORK"] = "1"
    proc = subprocess.run(
        [sys.executable, "-I", "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
        env=env,
    )
    assert proc.returncode == 0, f"child failed ({proc.returncode}):\n{proc.stderr[-3000:]}"
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    assert lines, f"no JSON line:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
    out: dict[str, Any] = json.loads(lines[-1])
    return out


# ------------------------------------------------------------- the verdict is the interval's (design 18 6.3)

OVERFIT_HGB: dict[str, float | int] = {
    "learning_rate": 0.3,
    "max_iter": 100,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 3,
    "l2_regularization": 0.0,
}
VERDICT_WORDS = {"better", "worse", "no_detectable_difference", "inconclusive"}


@pytest.mark.parametrize("metric", ["mae", "rmse"])
def test_a_noisy_regression_model_clearly_worse_than_the_dummy_is_worse(tmp_path: Path, metric: str) -> None:
    """An overfitted boosted model on a pure-noise target predicts worse than the constant dummy: both error
    metrics (minimised) must say `worse`, and the paired interval of `final - dummy` lies above zero."""
    tune = tune_result("hgb", OVERFIT_HGB, direction="minimize")
    frame = make_frame(task="regression", signal=False, seed=0)
    _, result = ok(tmp_path, frame, task="regression", tune=tune, metric=metric)
    assert result.direction == "minimize"
    assert (result.test_value or 0) > (result.dummy_value or 0)
    assert result.verdict_vs_dummy == "worse" == result.differences[0].verdict
    lo = result.differences[0].lo
    assert lo is not None and lo > 0  # the interval excludes 0 on the worsening side of a minimised metric


@pytest.mark.parametrize("metric", ["mae", "rmse", "r2"])
def test_a_shrunk_well_fitted_model_is_better_than_a_noisier_linear_baseline(metric: str) -> None:
    """Scores on the saved-predictions level: the final model is close to the truth, the linear baseline is
    far noisier, the dummy is the mean. The direction of the metric decides what `better` means."""
    rng = np.random.default_rng(21)
    n = 200
    y = rng.normal(size=n) * 2
    final_scores = y + 0.3 * rng.normal(size=n)
    linear_scores = y + 1.5 * rng.normal(size=n)
    dummy = np.full(n, float(y.mean()))
    diffs = metrics.paired_differences(
        "regression",
        metric,
        y,
        final_scores,
        {"dummy": dummy, "linear": linear_scores},
        strategy="stratified",
        seed=5,
        n_boot=300,
    )
    assert diffs["linear"].verdict == "better" == diffs["dummy"].verdict
    reverse = metrics.paired_differences(
        "regression",
        metric,
        y,
        linear_scores,
        {"dummy": dummy, "linear": final_scores},
        strategy="stratified",
        seed=5,
        n_boot=300,
    )
    assert reverse["linear"].verdict == "worse"  # the noisier model against the better one
    assert metrics.verdict((0.1, 0.2), "maximize", 100, None) == "better"
    assert metrics.verdict((0.1, 0.2), "minimize", 100, None) == "worse"  # a bigger error is worse


def test_the_verdict_is_the_unchanged_interval_verdict_in_the_step(tmp_path: Path) -> None:
    """No second rule: the step's verdict equals `metrics.verdict` of the recorded interval of the difference,
    for a better, a worse and an indistinguishable comparison."""
    cases = [
        ok(tmp_path, tune=tune_result("hgb", HGB_PARAMS))[1],
        ok(
            tmp_path / "w",
            make_frame(task="regression", signal=False),
            task="regression",
            tune=tune_result("hgb", OVERFIT_HGB, direction="minimize"),
        )[1],
        ok(tmp_path / "n", tune=tune_result("linear_baseline", {}))[1],
    ]
    seen: set[str] = set()
    for result in cases:
        for diff in result.differences:
            assert diff.lo is not None and diff.hi is not None
            expected = metrics.verdict(
                (diff.lo, diff.hi), result.direction, result.n_test, result.minority_count
            )
            assert diff.verdict == expected
            seen.add(diff.verdict)
    assert {"better", "worse", "no_detectable_difference"} <= seen  # all three are reachable


def test_the_inconclusive_conditions_of_the_design_still_hold(tmp_path: Path) -> None:
    """Section 6.3 and 11.2: fewer than 30 test rows, a minority class below 5, an undefined metric."""
    frame = make_frame()
    small = frame.iloc[N_TRAIN + N_VALID : N_TRAIN + N_VALID + 29].reset_index(drop=True)
    assert ok(tmp_path / "a", frame, test_frame=small)[1].verdict_vs_dummy == "inconclusive"
    thirty = frame.iloc[N_TRAIN + N_VALID : N_TRAIN + N_VALID + 30].reset_index(drop=True)
    assert ok(tmp_path / "b", frame, test_frame=thirty)[1].n_test == 30
    four = frame.iloc[N_TRAIN + N_VALID :].reset_index(drop=True)
    four["target"] = 0
    four.loc[[1, 2, 3, 4], "target"] = 1
    assert ok(tmp_path / "c", frame, test_frame=four)[1].verdict_vs_dummy == "inconclusive"
    five = four.copy()
    five.loc[5, "target"] = 1
    five_result = ok(tmp_path / "d", frame, test_frame=five)[1]
    assert five_result.minority_count == 5 and five_result.verdict_vs_dummy != "inconclusive"


def test_no_verdict_or_result_uses_a_pass_fail_deploy_or_causal_word(tmp_path: Path) -> None:
    results = [
        ok(tmp_path / "b", tune=tune_result("hgb", HGB_PARAMS))[1],
        ok(
            tmp_path / "w",
            make_frame(task="regression", signal=False),
            task="regression",
            tune=tune_result("hgb", OVERFIT_HGB, direction="minimize"),
        )[1],
    ]
    for result in results:
        for verdict in (
            result.verdict_vs_dummy,
            result.verdict_vs_linear,
            *(d.verdict for d in result.differences),
        ):
            assert verdict in VERDICT_WORDS
        text = result.model_dump_json().lower()
        for word in ("pass", "fail", "accepted", "rejected", "deploy", "approved", "causal", "permutation"):
            assert word not in text, word
    assert {r.verdict_vs_dummy for r in results} == {"better", "worse"}
    assert "permutation_guard" not in FinalResult.model_fields
    from mlops_factory.quick.results import PairedDifference

    assert not [f for f in PairedDifference.model_fields if "permutation" in f or f == "interval_verdict"]
    source = Path(final.__file__).read_text(encoding="utf-8")
    for gone in ("permutation_test", "combine_verdict", "n_permutations", "PERMUTATION"):
        assert gone not in source


# --------------------------------------------- the claim is checked against what the models were claimed as


@pytest.mark.parametrize("how", ["model_swapped", "features_swapped", "model_corrupted"])
def test_a_file_changed_after_the_claim_is_refused_and_nothing_is_predicted(tmp_path: Path, how: str) -> None:
    """The files are swapped AFTER the claim is persisted (in the loader that is called right after it): the
    loader of the models must compare with the CLAIM, so the changed pair is refused and no model predicts."""
    env = make_env(tmp_path)
    base = build_inputs(make_frame())
    assert isinstance(base.test, TestData)
    data = base.test
    predicted: list[int] = []
    real = models.QuickModel.predict_scores

    def spy(self: models.QuickModel, x: np.ndarray) -> np.ndarray:
        predicted.append(len(x))
        return real(self, x)

    def swap_then_load() -> TestData:
        assert env.claim() is not None  # the claim exists: this is behind it
        if how == "model_swapped":
            _replace_final_model(env, C=0.001)
        elif how == "features_swapped":
            other = make_frame(seed=99).iloc[:200].reset_index(drop=True)
            plan = final.features.build_feature_plan(roles_for(), other, for_linear=True)
            fitted, _ = final.features.fit_transform(plan, other)
            final.features.save_features(fitted, env.paths.models_dir / "final_features_linear.skops")
        else:
            path = env.paths.models_dir / "final_model.skops"
            path.write_bytes(path.read_bytes()[:-16] + b"\x00" * 16)
        return data

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(models.QuickModel, "predict_scores", spy)
        outcome = run_step(env, replace(base, test=swap_then_load))
    assert (outcome.state, outcome.reason, outcome.exit_code) == ("failed", "test_already_used", 1)
    assert N_TEST not in predicted  # no prediction was made for the test rows
    assert not env.paths.artifact_path("final_predictions").exists()
    claim = env.claim()
    assert claim is not None and claim.predictions_digest is None
    assert env.store.read_manifest().test_evaluations == 1


def test_the_loader_compares_with_the_claim_not_with_the_files_it_just_hashed(tmp_path: Path) -> None:
    """Unit check of `_load_member`: a claimed digest that is not the bundle of the files on disk is refused
    even though the files themselves are intact (a re-hash of the file would have accepted them)."""
    env, _ = ok(tmp_path)
    inputs = build_inputs(make_frame())
    member = final._members(inputs)[0]
    claimed = env.claim().model_digests[member.name]
    model, feats = final._load_member(inputs, member, env.paths.models_dir, claimed)
    assert model is not None and feats is not None
    with pytest.raises(QuickError) as info:
        final._load_member(inputs, member, env.paths.models_dir, "sha256:" + "00" * 32)
    assert info.value.reason is Reason.test_already_used
    member.model_path(env.paths.models_dir).unlink()
    with pytest.raises(QuickError) as gone:
        final._load_member(inputs, member, env.paths.models_dir, claimed)
    assert gone.value.reason is Reason.run_corrupt


def test_a_model_file_that_disappears_after_the_claim_is_run_corrupt_and_nothing_is_predicted(
    tmp_path: Path,
) -> None:
    env = make_env(tmp_path)
    base = build_inputs(make_frame())
    assert isinstance(base.test, TestData)
    data = base.test

    def remove_then_load() -> TestData:
        (env.paths.models_dir / "final_linear.skops").unlink()
        return data

    outcome = run_step(env, replace(base, test=remove_then_load))
    assert (outcome.reason, outcome.exit_code) == ("run_corrupt", 1)
    assert not env.paths.artifact_path("final_predictions").exists()


# ---------------------------------- a failure behind the claim does not use the test split a second time


def test_the_importance_runs_before_the_claim_and_its_failure_leaves_no_claim(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    base = build_inputs(make_frame())
    assert isinstance(base.test, TestData)
    data = base.test
    seen: dict[str, Any] = {}
    touched: list[int] = []

    def watching(inputs: FinalInputs) -> Any:
        seen["claim_at_call"] = env.claim()
        seen["predictions_at_call"] = env.paths.artifact_path("final_predictions").exists()
        raise QuickError(Reason.internal_error, step="final", why="injected")

    def spy() -> TestData:
        touched.append(1)
        return data

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(final, "_search_stage", watching)
        outcome = run_step(env, replace(base, test=spy))
    assert (outcome.reason, outcome.exit_code) == ("internal_error", 1)
    assert seen["claim_at_call"] is None and seen["predictions_at_call"] is False
    assert env.claim() is None and touched == []  # nothing was declared, the test split was not read
    # the failure was not about the test split: a healthy attempt declares and evaluates it, once
    result = run_final(StepContext(env.store, "final", {}), replace(base, test=spy))
    assert result.test_evaluations == 1 and env.claim() is not None and touched == [1]


def test_a_failure_after_the_claim_is_resumed_without_a_second_claim_or_a_second_use(
    tmp_path: Path,
) -> None:
    _, clean = ok(tmp_path, name="clean")
    env = make_env(tmp_path, "failing")
    inputs = build_inputs(make_frame())
    claims: list[int] = []
    fits: list[int] = []
    real_claim = StepContext.claim_test
    real_fit = models.QuickModel.fit

    def counting_claim(self: StepContext, digests: Any) -> Any:
        claims.append(1)
        return real_claim(self, digests)

    def counting_fit(self: models.QuickModel, x: np.ndarray, y: np.ndarray) -> models.QuickModel:
        fits.append(len(x))
        return real_fit(self, x, y)

    def broken_evaluate(*a: Any, **k: Any) -> Any:
        raise QuickError(Reason.internal_error, step="final", why="injected")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(StepContext, "claim_test", counting_claim)
        patch.setattr(final, "_evaluate", broken_evaluate)
        outcome = run_step(env, inputs)
    assert (outcome.reason, claims) == ("internal_error", [1])
    claim = env.claim()
    assert (
        claim is not None and claim.predictions_digest is not None
    )  # predictions were saved before it failed
    saved = digest_file(env.paths.artifact_path("final_predictions"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(StepContext, "claim_test", counting_claim)
        patch.setattr(models.QuickModel, "fit", counting_fit)
        resumed = run_final(StepContext(env.store, "final", {}), inputs)
    assert claims == [1]  # still one claim: the resume did not declare the test split again
    assert env.claim() == claim and env.store.read_manifest().test_evaluations == 1
    assert fits == [N_TRAIN]  # only the train-only importance model was fitted: the claimed models stayed
    assert digest_file(env.paths.artifact_path("final_predictions")) == saved  # predictions not recomputed
    assert comparable(resumed) == comparable(clean)
