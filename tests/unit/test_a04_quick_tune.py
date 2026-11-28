"""A04-S1 (M11): the hyperparameter search of Quick modeling (design 18 sections 5.9 and 7).

A04-S1  the search is deterministic for a seed; the trials go to the usable families so that the sum is
        exactly `--trials` (with fewer trials than families only the first families search and a warning
        names the others); the objective is the primary metric on VALID only; the search stops at the trial
        count and at the time limits (a family's time share, the run's time, the soft per-trial limit); the
        kill switch stops it between trials and the study resumes without repeating a trial; a trial a crash
        left RUNNING becomes FAIL; failed and undefined trials are counted and warned about, all families
        failed is `no_model`, and no completed trial in time continues with the linear baseline.

The boosters cannot be imported in the pytest process (tests/conftest.py): the in-process tests run the
scikit-learn families (`BoosterStatus(False, ...)`) and one test runs LightGBM and XGBoost in a `python -I`
child process.
"""

from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pytest

from mlops_factory.canonical import digest_json
from mlops_factory.quick import metrics, models, tune
from mlops_factory.quick.boosters import BoosterStatus
from mlops_factory.quick.errors import QuickError, Reason, WarningCode
from mlops_factory.quick.limits import limits_for
from mlops_factory.quick.results import TuneResult
from mlops_factory.tuning.study import pickle_free

CANARY = "CANARY_a04_7d41"
NO_BOOSTERS = BoosterStatus(False, (), "disabled")
LITE = limits_for("lite")


class Crash(BaseException):  # a process that dies: nothing handles it
    pass


# ------------------------------------------------------------------------------------------ the data


@functools.cache
def _arrays(task: str, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(X_train, y_train, X_valid, y_valid): 5 numeric features, signal in the first."""
    rng = np.random.default_rng(seed)
    n_train, n_valid = 220, 70
    x = rng.normal(size=(n_train + n_valid, 5))
    score = x[:, 0] + 0.4 * x[:, 1] + 0.5 * rng.normal(size=len(x))
    if task == "binary":
        y = (score > 0).astype(np.int64)
    elif task == "multiclass":
        y = np.digitize(score, [-0.5, 0.5]).astype(np.int64)
    else:
        y = score
    return x[:n_train], y[:n_train], x[n_train:], y[n_train:]


def _fit_data(task: str, seed: int = 0) -> tune.FitData:
    xt, yt, xv, yv = _arrays(task, seed)
    return tune.FitData(xt, yt, xv, yv)


_METRIC = {"binary": "average_precision", "multiclass": "macro_f1", "regression": "mae"}
_CLASSES = {"binary": None, "multiclass": 3, "regression": None}


def _inputs(tmp_path: Path, *, task: str = "binary", trials: int = 4, **kw: Any) -> tune.TuneInputs:
    data = _fit_data(task)
    args: dict[str, Any] = {
        "task": task,
        "n_classes": _CLASSES[task],
        "metric": _METRIC[task],
        "seed": 7,
        "trials": trials,
        "limits": LITE,
        "boosters": NO_BOOSTERS,
        "tree": data,
        "linear": data,
        "study_path": tmp_path / "study.db",
    }
    args.update(kw)
    return tune.TuneInputs(**args)


def _signature(result: TuneResult) -> list[tuple[Any, ...]]:
    return [(p.family, p.number, p.state, p.value, p.params_digest) for p in result.history]


def _family(result: TuneResult, name: str) -> Any:
    return next(f for f in result.families if f.family == name)


def _codes(result: TuneResult) -> list[str]:
    return [w.code.value for w in result.warnings]


class FakeClock:
    """A clock a test advances (the objective does it through `patch_fit_time`)."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def patch_fit_time(
    monkeypatch: pytest.MonkeyPatch, clock: FakeClock, seconds: Callable[[str], float]
) -> None:
    original = models.QuickModel.fit

    def fit(self: models.QuickModel, x: np.ndarray, y: np.ndarray) -> models.QuickModel:
        clock.now += seconds(self.family)
        return original(self, x, y)

    monkeypatch.setattr(models.QuickModel, "fit", fit)


def patch_fit(monkeypatch: pytest.MonkeyPatch, action: Callable[[models.QuickModel], None]) -> None:
    original = models.QuickModel.fit

    def fit(self: models.QuickModel, x: np.ndarray, y: np.ndarray) -> models.QuickModel:
        action(self)
        return original(self, x, y)

    monkeypatch.setattr(models.QuickModel, "fit", fit)


def _study_trials(path: Path, family: str) -> list[optuna.trial.FrozenTrial]:
    study = optuna.load_study(study_name=f"quick-{family}", storage=tune.storage_url(path))
    return study.get_trials(deepcopy=False)


# --------------------------------------------------------------------------------------- allocation


@pytest.mark.parametrize(
    ("trials", "families", "counts", "skipped"),
    [
        (20, ("hgb", "logistic", "lightgbm", "xgboost"), (5, 5, 5, 5), ()),
        (21, ("hgb", "logistic", "lightgbm", "xgboost"), (6, 5, 5, 5), ()),
        (22, ("hgb", "logistic", "lightgbm", "xgboost"), (6, 6, 5, 5), ()),
        (23, ("hgb", "logistic", "lightgbm", "xgboost"), (6, 6, 6, 5), ()),
        (7, ("hgb", "logistic", "lightgbm"), (3, 2, 2), ()),
        (4, ("hgb", "logistic", "lightgbm", "xgboost"), (1, 1, 1, 1), ()),
        (3, ("hgb", "logistic", "lightgbm", "xgboost"), (1, 1, 1), ("xgboost",)),
        (1, ("hgb", "logistic", "lightgbm", "xgboost"), (1,), ("logistic", "lightgbm", "xgboost")),
        (1, ("hgb", "ridge"), (1,), ("ridge",)),
        (5, ("hgb",), (5,), ()),
        (200, ("hgb", "ridge", "lightgbm"), (67, 67, 66), ()),
    ],
)
def test_allocation_floor_remainder_to_the_first_families_and_skip_when_short(
    trials: int, families: tuple[str, ...], counts: tuple[int, ...], skipped: tuple[str, ...]
) -> None:
    allocation = tune.allocate_trials(trials, families)
    assert list(allocation.counts) == list(families[: len(counts)])  # priority order, the first ones
    assert tuple(allocation.counts.values()) == counts
    assert allocation.skipped == skipped


def test_allocation_sums_exactly_to_trials_for_every_count_and_family_number() -> None:
    names = ("hgb", "linear", "lightgbm", "xgboost")
    for f in (1, 2, 3, 4):
        for trials in range(1, 201):
            allocation = tune.allocate_trials(trials, names[:f])
            assert sum(allocation.counts.values()) == trials
            assert len(allocation.counts) == min(f, trials)
            assert max(allocation.counts.values()) - min(allocation.counts.values()) <= 1
            assert set(allocation.counts) | set(allocation.skipped) == set(names[:f])


def test_allocation_refuses_zero_trials_and_no_family() -> None:
    with pytest.raises(ValueError):
        tune.allocate_trials(0, ("hgb",))
    with pytest.raises(QuickError) as info:
        tune.allocate_trials(3, ())
    assert info.value.reason is Reason.no_model


@pytest.mark.parametrize(
    ("remaining", "mine", "total", "expected"),
    [
        (600.0, 5, 20, 150.0),
        (600.0, 20, 20, 600.0),
        (100.0, 1, 3, 100.0 / 3),
        (-5.0, 3, 6, 0.0),  # past the deadline: nothing
        (100.0, 0, 6, 0.0),
        (100.0, 3, 0, 0.0),
    ],
)
def test_time_slice_is_the_remaining_time_times_the_share_of_the_remaining_trials(
    remaining: float, mine: int, total: int, expected: float
) -> None:
    assert tune.time_slice(remaining, mine, total) == pytest.approx(expected)


def test_the_usable_families_follow_the_task_and_the_boosters(tmp_path: Path) -> None:
    cases = (
        ("binary", ["hgb", "logistic"]),
        ("multiclass", ["hgb", "logistic"]),
        ("regression", ["hgb", "ridge"]),
    )
    for task, expected in cases:
        sub = tmp_path / task
        sub.mkdir()
        result = tune.run_tune(_inputs(sub, task=task, trials=2))
        assert [f.family for f in result.families] == expected
        assert [f.allocated_trials for f in result.families] == [1, 1]


def test_trials_are_allocated_and_every_family_gets_its_share(tmp_path: Path) -> None:
    result = tune.run_tune(_inputs(tmp_path, trials=5))
    assert [(f.family, f.allocated_trials, f.completed, f.failed) for f in result.families] == [
        ("hgb", 3, 3, 0),
        ("logistic", 2, 2, 0),
    ]
    assert len(result.history) == 5 == result.trials_completed
    assert result.trials_requested == 5 and result.trials_failed == 0
    assert not result.time_cut and result.optimistic is True


def test_fewer_trials_than_families_search_the_first_family_and_warn_about_the_rest(tmp_path: Path) -> None:
    result = tune.run_tune(_inputs(tmp_path, trials=1))
    hgb, logistic = _family(result, "hgb"), _family(result, "logistic")
    assert (hgb.allocated_trials, hgb.completed) == (1, 1)
    assert (logistic.allocated_trials, logistic.completed, logistic.skipped_budget) == (0, 0, True)
    skipped = [w for w in result.warnings if w.code is WarningCode.family_skipped_budget]
    assert [w.detail for w in skipped] == ["logistic"]
    assert result.best_family == "hgb"
    # nothing was searched for logistic: it has no study at all
    assert optuna.get_all_study_names(storage=tune.storage_url(tmp_path / "study.db")) == ["quick-hgb"]


def test_booster_unavailable_is_warned_for_the_families_the_task_could_use(tmp_path: Path) -> None:
    (tmp_path / "b").mkdir()
    binary = tune.run_tune(_inputs(tmp_path / "b", trials=2))
    details = sorted(w.detail or "" for w in binary.warnings if w.code is WarningCode.booster_unavailable)
    assert details == ["lightgbm disabled", "xgboost disabled"]
    sub = tmp_path / "m"
    sub.mkdir()
    multiclass = tune.run_tune(_inputs(sub, task="multiclass", trials=2))
    assert WarningCode.booster_unavailable.value not in _codes(
        multiclass
    )  # boosters are not multiclass models


# ------------------------------------------------------------------------------------- determinism


def test_the_same_seed_gives_the_same_trials_params_and_values(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first = tune.run_tune(_inputs(tmp_path / "a", trials=6))
    second = tune.run_tune(_inputs(tmp_path / "b", trials=6))
    assert _signature(first) == _signature(second)
    assert (first.best_family, first.best_value, first.best_params) == (
        second.best_family,
        second.best_value,
        second.best_params,
    )


def test_a_different_seed_changes_the_sampled_params(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    one = tune.run_tune(_inputs(tmp_path / "a", trials=6, seed=1))
    other = tune.run_tune(_inputs(tmp_path / "b", trials=6, seed=2))
    assert [p.params_digest for p in one.history] != [p.params_digest for p in other.history]


def test_the_search_is_sequential_ask_and_tell_never_study_optimize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*a: Any, **k: Any) -> None:
        raise AssertionError("study.optimize must not be used")

    monkeypatch.setattr(optuna.Study, "optimize", refuse)
    result = tune.run_tune(_inputs(tmp_path, trials=3))
    assert result.trials_completed == 3


def test_the_sampler_is_recreated_per_ask_with_the_documented_seed_and_start_trials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlops_factory.tuning.study import derive_sampler_seed, startup_trials

    created: list[tuple[int, int]] = []
    real = tune.TPESampler

    def spy(*, seed: int, n_startup_trials: int) -> Any:
        created.append((seed, n_startup_trials))
        return real(seed=seed, n_startup_trials=n_startup_trials)

    monkeypatch.setattr(tune, "TPESampler", spy)
    tune.run_tune(_inputs(tmp_path, trials=6, seed=11))
    per_ask = created[2:]  # the two studies were created with a placeholder sampler first
    assert len(per_ask) == 6
    # hgb asks (trial numbers 0..2), then logistic (0..2); the cap of both families is 3
    assert per_ask == [(derive_sampler_seed(11, n), startup_trials(3)) for n in (0, 1, 2, 0, 1, 2)]


# -------------------------------------------------------------- the objective and the search space


def test_the_objective_is_the_primary_metric_on_valid_only(tmp_path: Path) -> None:
    """Signal in train, inverted in valid: a train-scored objective would be near 1, valid's is far lower."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=(300, 3))
    y = (x[:, 0] > 0).astype(np.int64)
    flipped = 1 - y[220:]
    data = tune.FitData(x[:220], y[:220], x[220:], flipped)
    result = tune.run_tune(_inputs(tmp_path, trials=4, tree=data, linear=data))
    train_ap = metrics.compute(
        "binary",
        "average_precision",
        y[:220],
        models.make_model("logistic", "binary", {}, 7, 1).fit(x[:220], y[:220]).predict_scores(x[:220]),
    )
    assert train_ap is not None and train_ap > 0.99
    assert result.best_value is not None and result.best_value < train_ap - 0.3  # valid says: much worse
    # and the value is exactly what the best configuration scores on valid
    family = result.best_family
    assert isinstance(family, str)
    model = models.make_model(family, "binary", result.best_params, 7, 1).fit(data.X_train, data.y_train)
    expected = metrics.compute("binary", "average_precision", flipped, model.predict_scores(data.X_valid))
    assert result.best_value == pytest.approx(expected)


def test_the_reported_valid_values_are_recomputable_for_regression(tmp_path: Path) -> None:
    result = tune.run_tune(_inputs(tmp_path, task="regression", trials=4))
    data = _fit_data("regression")
    family = result.best_family
    assert isinstance(family, str)
    model = models.make_model(family, "regression", result.best_params, 7, 1).fit(data.X_train, data.y_train)
    assert result.direction == "minimize"
    assert result.best_value == pytest.approx(
        float(np.mean(np.abs(data.y_valid - model.predict_scores(data.X_valid))))
    )


def test_every_sampled_value_is_a_real_argument_inside_its_range_and_study_db_is_one_clean_file(
    tmp_path: Path,
) -> None:
    result = tune.run_tune(_inputs(tmp_path, trials=8))
    path = tmp_path / "study.db"
    assert sorted(optuna.get_all_study_names(storage=tune.storage_url(path))) == [
        "quick-hgb",
        "quick-logistic",
    ]
    assert pickle_free(path)
    for family in ("hgb", "logistic"):
        specs = {s.name: s for s in models.SEARCH_SPACES[family]}
        for trial in _study_trials(path, family):
            assert set(trial.params) == set(specs)  # the real argument names, nothing else
            for name, value in trial.params.items():
                spec = specs[name]
                assert spec.low <= value <= spec.high
                assert isinstance(value, int) == spec.integer
    allowed = {s.name for family in ("hgb", "logistic") for s in models.SEARCH_SPACES[family]}
    assert set(result.best_params) <= allowed
    for value in result.best_params.values():
        assert isinstance(value, int | float) and not isinstance(value, bool)


def test_the_best_value_is_direction_aware_and_comes_from_the_best_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scripted = {"hgb": [0.4, 0.2, 0.3], "logistic": [0.25, 0.5, 0.45]}
    counters = {"hgb": 0, "logistic": 0}

    def fake(inputs: tune.TuneInputs, family: str, params: dict[str, float | int]) -> float:
        counters[family] += 1
        return scripted[family][counters[family] - 1]

    monkeypatch.setattr(tune, "_evaluate", fake)
    (tmp_path / "x").mkdir()
    maximize = tune.run_tune(_inputs(tmp_path / "x", trials=6))
    assert (maximize.best_family, maximize.best_value) == ("logistic", 0.5)
    counters.update(hgb=0, logistic=0)
    (tmp_path / "y").mkdir()
    minimize = tune.run_tune(_inputs(tmp_path / "y", trials=6, metric="log_loss"))
    assert minimize.direction == "minimize"
    assert (minimize.best_family, minimize.best_value) == ("hgb", 0.2)
    assert _family(minimize, "logistic").best_value == 0.25 and _family(minimize, "hgb").best_value == 0.2


def test_ties_go_to_the_simpler_family_then_to_the_earlier_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tune, "_evaluate", lambda inputs, family, params: 0.5)
    for task, simple in (("binary", "logistic"), ("regression", "ridge")):
        sub = tmp_path / task
        sub.mkdir()
        result = tune.run_tune(_inputs(sub, task=task, trials=6))
        assert result.best_family == simple  # hgb is allocated first, but the simple family wins a tie
        first = next(p for p in result.history if p.family == simple and p.number == 0)
        assert digest_json(result.best_params) == first.params_digest  # the earliest trial of that family


def test_values_closer_than_float_noise_are_a_tie(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    values = {"hgb": 0.5 + 1e-14, "logistic": 0.5}
    monkeypatch.setattr(tune, "_evaluate", lambda inputs, family, params: values[family])
    result = tune.run_tune(_inputs(tmp_path, trials=4))
    assert result.best_family == "logistic"  # not hgb: 1e-14 is noise, so the simpler family wins


# ------------------------------------------------------------------------------------------- failures


def test_a_family_whose_every_trial_fails_is_dropped_and_the_other_family_is_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(model: models.QuickModel) -> None:
        if model.family == "hgb":
            raise RuntimeError(f"{CANARY} the library echoes a cell")

    patch_fit(monkeypatch, boom)
    result = tune.run_tune(_inputs(tmp_path, trials=6))
    hgb = _family(result, "hgb")
    assert (hgb.allocated_trials, hgb.completed, hgb.failed, hgb.dropped) == (3, 0, 3, True)
    assert _family(result, "logistic").completed == 3
    assert result.best_family == "logistic"
    assert result.trials_failed == 3 and result.failure_types == {"RuntimeError": 3}
    counted = [w for w in result.warnings if w.code is WarningCode.trial_failed]
    assert [w.count for w in counted] == [3]
    assert [w.detail for w in result.warnings if w.code is WarningCode.family_failed] == ["hgb"]
    assert [p.state for p in result.history if p.family == "hgb"] == ["fail"] * 3
    assert all(p.value is None for p in result.history if p.state == "fail")
    assert CANARY not in result.model_dump_json()  # the exception text is never kept, only its class


def test_a_partly_failing_family_is_not_dropped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    def sometimes(model: models.QuickModel) -> None:
        calls["n"] += 1
        if model.family == "hgb" and calls["n"] == 1:
            raise ValueError("first one fails")

    patch_fit(monkeypatch, sometimes)
    result = tune.run_tune(_inputs(tmp_path, trials=6))
    hgb = _family(result, "hgb")
    assert (hgb.completed, hgb.failed, hgb.dropped) == (2, 1, False)
    assert WarningCode.family_failed.value not in _codes(result)
    assert result.trials_failed == 1 and result.failure_types == {"ValueError": 1}


def test_an_undefined_metric_is_a_failed_trial_not_a_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = metrics.compute
    calls = {"n": 0}

    def sometimes_undefined(*a: Any, **k: Any) -> float | None:
        calls["n"] += 1
        return None if calls["n"] in (1, 2) else real(*a, **k)

    monkeypatch.setattr(tune.metrics, "compute", sometimes_undefined)
    result = tune.run_tune(_inputs(tmp_path, trials=6))
    assert result.trials_failed == 2 and result.trials_completed == 4
    assert result.failure_types == {"UndefinedMetric": 2}
    assert all(p.value is None for p in result.history if p.state == "fail")
    assert [w.count for w in result.warnings if w.code is WarningCode.trial_failed] == [2]
    assert result.best_value is not None and result.best_value > 0  # no failed trial became a value


def test_nan_is_undefined_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tune.metrics, "compute", lambda *a, **k: float("nan"))
    with pytest.raises(QuickError) as info:
        tune.run_tune(_inputs(tmp_path, trials=2))
    assert info.value.reason is Reason.no_model


def test_every_family_failing_is_no_model_with_exit_1_and_no_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(model: models.QuickModel) -> None:
        raise RuntimeError(f"{CANARY} cell value")

    patch_fit(monkeypatch, boom)
    with pytest.raises(QuickError) as info:
        tune.run_tune(_inputs(tmp_path, trials=4))
    err = info.value
    assert (err.reason, err.exit_code) == (Reason.no_model, 1)
    assert err.__cause__ is None
    assert CANARY not in " ".join([str(err), repr(err), str(err.detail)])


def test_a_quick_error_inside_a_trial_is_a_failed_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(model: models.QuickModel) -> None:
        if model.family == "hgb":
            raise QuickError(Reason.internal_error, why="labels_invalid")

    patch_fit(monkeypatch, refuse)
    result = tune.run_tune(_inputs(tmp_path, trials=4))
    assert result.failure_types == {"QuickError": 2} and result.best_family == "logistic"


# ------------------------------------------------------------------------------------------- time


def test_a_slow_first_family_cannot_use_the_time_of_the_later_family(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    patch_fit_time(monkeypatch, clock, lambda family: 4.0 if family == "hgb" else 0.1)
    result = tune.run_tune(_inputs(tmp_path, trials=10, budget_seconds=10.0, clock=clock))
    hgb, logistic = _family(result, "hgb"), _family(result, "logistic")
    # hgb's share is 10 s x 5/10 = 5 s: it starts trials at t=0 and t=4 and stops at t=8; logistic still gets
    # the 2 s left of its own share and finishes all 5 of its trials
    assert (hgb.completed, hgb.time_cut) == (2, True)
    assert (logistic.completed, logistic.time_cut) == (5, False)
    assert result.time_cut is True and result.best_family in ("hgb", "logistic")


def test_each_family_gets_its_time_share_and_the_unused_time_rolls_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    patch_fit_time(monkeypatch, clock, lambda family: 2.0)
    cut = tune.run_tune(_inputs(tmp_path, trials=10, budget_seconds=10.0, clock=clock))
    # t=0,2,4 for hgb (share 5 s), then 4 s left for logistic: t=6,8
    assert (_family(cut, "hgb").completed, _family(cut, "logistic").completed) == (3, 2)
    assert cut.time_cut is True
    (tmp_path / "fast").mkdir()
    fast_clock = FakeClock()
    patch_fit_time(monkeypatch, fast_clock, lambda family: 0.5)
    full = tune.run_tune(_inputs(tmp_path / "fast", trials=10, budget_seconds=10.0, clock=fast_clock))
    assert (_family(full, "hgb").completed, _family(full, "logistic").completed) == (5, 5)
    assert full.time_cut is False


def test_the_budget_counts_from_the_call_not_from_the_clock_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    clock.now = 5_000_000.0  # a monotonic clock does not start at zero
    patch_fit_time(monkeypatch, clock, lambda family: 1.0)
    result = tune.run_tune(_inputs(tmp_path, trials=6, budget_seconds=100.0, clock=clock))
    assert result.trials_completed == 6 and not result.time_cut


def test_a_time_budget_of_zero_continues_with_the_linear_baseline(tmp_path: Path) -> None:
    clock = FakeClock()
    result = tune.run_tune(
        _inputs(tmp_path, trials=6, budget_seconds=0.0, clock=clock, baseline_valid_value=0.77)
    )
    assert result.best_family == "linear_baseline"
    assert result.best_value == 0.77 and result.best_params == {}
    assert result.time_cut is True and result.trials_completed == 0 and result.history == ()
    assert WarningCode.no_trials_completed.value in _codes(result)
    assert all(f.completed == 0 and not f.dropped for f in result.families)


def test_time_ending_after_only_failures_is_the_baseline_not_no_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()

    def slow_failure(model: models.QuickModel) -> None:
        clock.now += 50.0
        raise RuntimeError("fails")

    patch_fit(monkeypatch, slow_failure)
    result = tune.run_tune(_inputs(tmp_path, trials=6, budget_seconds=10.0, clock=clock))
    assert result.best_family == "linear_baseline" and result.trials_failed >= 1
    assert WarningCode.no_trials_completed.value in _codes(result)


def test_the_per_trial_limit_is_soft_and_checked_between_trials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    assert LITE.max_trial_minutes == 10
    patch_fit_time(monkeypatch, clock, lambda family: 11 * 60.0 if family == "hgb" else 1.0)
    result = tune.run_tune(_inputs(tmp_path, trials=6, clock=clock))  # no overall budget
    hgb, logistic = _family(result, "hgb"), _family(result, "logistic")
    assert (hgb.allocated_trials, hgb.completed, hgb.time_cut) == (3, 1, True)  # the slow trial is kept
    assert (logistic.completed, logistic.time_cut) == (3, False)
    assert result.time_cut is True


def test_a_trial_inside_the_limit_does_not_cut_the_family(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    patch_fit_time(monkeypatch, clock, lambda family: 9 * 60.0)
    result = tune.run_tune(_inputs(tmp_path, trials=4, clock=clock))
    assert result.trials_completed == 4 and not result.time_cut


# ----------------------------------------------------------------------------- kill switch and resume


class Stop:
    """A kill switch that is set from its n-th check on."""

    def __init__(self, n: int | None) -> None:
        self.n = n
        self.calls = 0

    def __call__(self) -> None:
        self.calls += 1
        if self.n is not None and self.calls >= self.n:
            raise QuickError(Reason.kill_switch_set)


def test_the_kill_switch_is_checked_before_every_trial(tmp_path: Path) -> None:
    stop = Stop(None)
    result = tune.run_tune(_inputs(tmp_path, trials=5, before_trial=stop))
    assert stop.calls == 5 == result.trials_completed


def test_the_kill_switch_stops_between_trials_and_leaves_nothing_running(tmp_path: Path) -> None:
    stop = Stop(3)
    with pytest.raises(QuickError) as info:
        tune.run_tune(_inputs(tmp_path, trials=6, before_trial=stop))
    assert (info.value.reason, info.value.exit_code) == (Reason.kill_switch_set, 75)
    assert stop.calls == 3  # no trial was asked after the switch
    trials = _study_trials(tmp_path / "study.db", "hgb")
    assert [t.state.name for t in trials] == ["COMPLETE", "COMPLETE"]
    assert not any(t.state.name == "RUNNING" for t in trials)


def test_a_stopped_search_resumes_to_the_same_trials_as_an_uninterrupted_one(tmp_path: Path) -> None:
    (tmp_path / "whole").mkdir()
    (tmp_path / "cut").mkdir()
    whole = tune.run_tune(_inputs(tmp_path / "whole", trials=6))
    for stop_at in (2, 3, 5):  # inside a family, at the family boundary, inside the second family
        sub = tmp_path / "cut" / str(stop_at)
        sub.mkdir(parents=True)
        with pytest.raises(QuickError):
            tune.run_tune(_inputs(sub, trials=6, before_trial=Stop(stop_at)))
        resumed = tune.run_tune(_inputs(sub, trials=6))
        assert _signature(resumed) == _signature(whole), stop_at
        assert (resumed.best_family, resumed.best_value) == (whole.best_family, whole.best_value)
        assert [f.completed for f in resumed.families] == [3, 3]


def test_a_finished_study_is_not_searched_again(tmp_path: Path) -> None:
    first = tune.run_tune(_inputs(tmp_path, trials=4))
    stop = Stop(None)
    again = tune.run_tune(_inputs(tmp_path, trials=4, before_trial=stop))
    assert stop.calls == 0  # nothing left to ask
    assert _signature(again) == _signature(first)
    assert len(_study_trials(tmp_path / "study.db", "hgb")) == 2


def test_a_trial_a_crash_left_running_becomes_fail_and_is_not_repeated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = models.QuickModel.fit
    calls = {"n": 0}

    def dying_fit(self: models.QuickModel, x: np.ndarray, y: np.ndarray) -> models.QuickModel:
        calls["n"] += 1
        if calls["n"] == 2:
            raise Crash  # the process dies in the middle of the second trial
        return original(self, x, y)

    monkeypatch.setattr(models.QuickModel, "fit", dying_fit)
    with pytest.raises(Crash):
        tune.run_tune(_inputs(tmp_path, trials=6))
    states = [t.state.name for t in _study_trials(tmp_path / "study.db", "hgb")]
    assert states == ["COMPLETE", "RUNNING"]
    monkeypatch.setattr(models.QuickModel, "fit", original)
    result = tune.run_tune(_inputs(tmp_path, trials=6))
    hgb = _family(result, "hgb")
    assert (hgb.allocated_trials, hgb.completed, hgb.failed) == (3, 2, 1)  # the stale one is a failure
    assert result.stale_failed == 1 and result.trials_failed == 1
    assert [w.count for w in result.warnings if w.code is WarningCode.trial_failed] == [1]
    numbers = [t.number for t in _study_trials(tmp_path / "study.db", "hgb")]
    assert numbers == [0, 1, 2]  # no trial number is repeated and the quota is not exceeded
    assert [p.state for p in result.history if p.family == "hgb"] == ["complete", "fail", "complete"]
    assert not any(t.state.name == "RUNNING" for t in _study_trials(tmp_path / "study.db", "logistic"))
    assert _family(result, "logistic").completed == 3


def test_resume_counts_completed_trials_and_continues_to_the_quota(tmp_path: Path) -> None:
    tune.run_tune(_inputs(tmp_path, trials=2))  # 1 + 1
    result = tune.run_tune(
        _inputs(tmp_path, trials=6)
    )  # quota 3 + 3 (the same request would say 6 all along)
    assert [(f.completed, f.failed) for f in result.families] == [(3, 0), (3, 0)]
    for family in ("hgb", "logistic"):
        assert [t.number for t in _study_trials(tmp_path / "study.db", family)] == [0, 1, 2]


def test_the_ask_sequence_after_a_resume_is_the_one_a_fresh_run_would_ask(tmp_path: Path) -> None:
    """Same seed + same finished trials: the next params are a function of the history, not of the process."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    with pytest.raises(QuickError):
        tune.run_tune(_inputs(tmp_path / "a", trials=6, before_trial=Stop(2)))
    resumed = tune.run_tune(_inputs(tmp_path / "a", trials=6))
    fresh = tune.run_tune(_inputs(tmp_path / "b", trials=6))
    assert [p.params_digest for p in resumed.history] == [p.params_digest for p in fresh.history]


# ------------------------------------------------------------------------------------ the study file


@pytest.mark.parametrize("char", ["?", "#", "%"])
def test_a_study_path_that_would_corrupt_the_storage_url_is_refused(tmp_path: Path, char: str) -> None:
    directory = tmp_path / f"a{char}b"
    directory.mkdir()
    with pytest.raises(QuickError) as info:
        tune.run_tune(_inputs(tmp_path, study_path=directory / "study.db"))
    assert info.value.reason is Reason.path_refused
    assert not (directory / "study.db").exists()


def test_a_relative_study_path_is_refused(tmp_path: Path) -> None:
    with pytest.raises(QuickError) as info:
        tune.storage_url(Path("study.db"))
    assert info.value.reason is Reason.path_refused


def test_a_symlinked_study_file_or_directory_is_not_followed(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    (real / "target.db").write_bytes(b"")
    (tmp_path / "linked.db").symlink_to(real / "target.db")
    with pytest.raises(QuickError) as info:
        tune.storage_url(tmp_path / "linked.db")
    assert info.value.reason is Reason.path_refused
    (tmp_path / "linkdir").symlink_to(real)
    with pytest.raises(QuickError) as info2:
        tune.storage_url(tmp_path / "linkdir" / "study.db")
    assert info2.value.reason is Reason.path_refused
    # the symlink may also be an ancestor within the three directories above the file (run, quick, .factory)
    deep = tmp_path / "proj" / "quick" / "run"
    deep.mkdir(parents=True)
    swapped = tmp_path / "proj2"
    swapped.symlink_to(tmp_path / "proj")
    with pytest.raises(QuickError):
        tune.storage_url(swapped / "quick" / "run" / "study.db")


def test_a_file_that_is_not_an_sqlite_database_is_refused_not_repaired(tmp_path: Path) -> None:
    path = tmp_path / "study.db"
    path.write_bytes(b"not a database " * 10)
    before = path.read_bytes()
    with pytest.raises(QuickError) as info:
        tune.run_tune(_inputs(tmp_path))
    assert info.value.reason is Reason.run_corrupt
    assert path.read_bytes() == before


def test_a_directory_in_place_of_the_study_is_refused(tmp_path: Path) -> None:
    (tmp_path / "study.db").mkdir()
    with pytest.raises(QuickError) as info:
        tune.run_tune(_inputs(tmp_path))
    assert info.value.reason is Reason.path_refused


def test_a_study_db_that_holds_other_parameters_is_run_corrupt(tmp_path: Path) -> None:
    tune.run_tune(_inputs(tmp_path, trials=2))
    study = optuna.load_study(study_name="quick-hgb", storage=tune.storage_url(tmp_path / "study.db"))
    trial = study.ask({"foreign_param": optuna.distributions.FloatDistribution(0.0, 1.0)})
    study.tell(trial, 0.123)  # a trial from another space (a tampered or foreign DB)
    with pytest.raises(QuickError) as info:
        tune.run_tune(_inputs(tmp_path, trials=3))
    assert info.value.reason is Reason.run_corrupt


# -------------------------------------------------------------------------------------- the result


def test_the_result_holds_numbers_and_names_only_and_digests(tmp_path: Path) -> None:
    result = tune.run_tune(_inputs(tmp_path, trials=6))
    payload = json.loads(result.model_dump_json())
    assert result.digest() == TuneResult.model_validate(payload).digest()  # round-trips (the step's file)
    for point in payload["history"]:
        assert set(point) == {"family", "number", "value", "state", "params_digest"}
    assert set(payload["best_params"]) <= {
        s.name for fam in ("hgb", "logistic") for s in models.SEARCH_SPACES[fam]
    }


def test_a_result_without_the_new_fields_still_loads() -> None:
    """The A04 fields are optional: an older TuneResult (the A01 shape) keeps validating."""
    old = {
        "direction": "maximize",
        "trials_requested": 20,
        "families": [
            {"family": "hgb", "allocated_trials": 20, "completed": 20, "failed": 0, "best_value": 0.7}
        ],
        "best_family": "hgb",
        "best_value": 0.7,
    }
    result = TuneResult.model_validate(old)
    assert result.trials_completed == 0 and result.failure_types == {} and result.optimistic is True


def test_failure_types_hold_class_names_only() -> None:
    with pytest.raises(Exception):
        TuneResult.model_validate(
            {
                "direction": "maximize",
                "trials_requested": 1,
                "families": [],
                "failure_types": {"has a space and a cell value": 1},
            }
        )


def test_the_tune_module_never_imports_the_test_split_or_a_dev_module() -> None:
    source = Path(tune.__file__).read_text(encoding="utf-8")
    for forbidden in (
        "mlops_factory.testing",
        "mlops_factory.harness",
        "data.split",
        "data.validate",
        "pickle",
        "joblib",
    ):
        assert forbidden not in source
    assert "TuningStudy" not in source and "DevOnlyObjective" not in source


# ---------------------------------------------------------------------- the boosters, in a child process


def _child(code: str, timeout: int = 400) -> dict[str, Any]:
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


def test_lightgbm_and_xgboost_are_searched_in_a_child_process_with_four_families(tmp_path: Path) -> None:
    out = _child(
        f"""
        import json, sys, tempfile
        from pathlib import Path
        import numpy as np
        from mlops_factory.quick import boosters, models, tune
        from mlops_factory.quick.limits import limits_for

        rng = np.random.default_rng(0)
        x = rng.normal(size=(280, 4))
        y = (x[:, 0] + 0.3 * rng.normal(size=280) > 0).astype(np.int64)
        data = tune.FitData(x[:200], y[:200], x[200:], y[200:])
        status = boosters.available_boosters()
        study = Path({str(tmp_path)!r}) / "child-study.db"
        inputs = tune.TuneInputs(task="binary", n_classes=None, metric="average_precision", seed=3,
                                 trials=9, limits=limits_for("lite"), boosters=status,
                                 tree=data, linear=data, study_path=study)
        a = tune.run_tune(inputs)
        again = tune.run_tune(inputs)
        print(json.dumps({{
            "available": status.available,
            "families": [[f.family, f.allocated_trials, f.completed, f.failed] for f in a.families],
            "best": a.best_family,
            "warnings": [w.code.value for w in a.warnings],
            "same_after_resume": [p.params_digest for p in a.history]
            == [p.params_digest for p in again.history],
            "names": sorted({{s.name for fam in models.SEARCH_SPACES for s in models.SEARCH_SPACES[fam]}}),
            "best_params": sorted(a.best_params),
            "torch": "torch" in sys.modules,
        }}))
        """
    )
    assert out["available"] is True
    assert out["families"] == [
        ["hgb", 3, 3, 0],
        ["logistic", 2, 2, 0],
        ["lightgbm", 2, 2, 0],
        ["xgboost", 2, 2, 0],
    ]
    assert "booster_unavailable" not in out["warnings"]
    assert out["same_after_resume"] is True
    assert set(out["best_params"]) <= set(out["names"])
    assert out["torch"] is False
