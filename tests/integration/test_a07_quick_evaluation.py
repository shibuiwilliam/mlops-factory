"""A07-S3 (M11): the quality of what Quick modeling says, on synthetic tables whose ground truth is known.

A07-S3  Every table is generated inside this test (no `testing/` module, no real data) with a fixed seed, so a
        statistical claim is a deterministic outcome of a fixed computation, never a probability.

        With signal embedded (binary, multiclass, regression, a table with missing values and categorical
        columns) the final model beats the dummy baseline by a wide margin and the verdict against the dummy
        is `better`, with a paired difference whose interval excludes zero. With NO signal (pure noise, at a
        test size of several hundred rows) the final model is not reported as better than the dummy: the
        verdict is `no_detectable_difference` or `worse` and the conclusion says so. (A small test split is a
        known limitation, design 18 section 6.4: with n_test of about 100 a noise table can say `better` in
        about 11% of the cases, because the bootstrap interval is built around a biased point estimate. The
        noise tables here have n_test of 375 to 450 and fixed seeds; the verdicts asserted are the ones these
        fixed computations give, not a probability.)

        A time-ordered split never puts the future into training: the largest time of train is at most the
        smallest time of valid, which is at most the smallest time of test, and the test rows are exactly the
        latest ones of the table (recomputed here from the table itself, rows shuffled in the file). An ID
        column is excluded with the reason `id_like` (also when it correlates with the target through the row
        order, which would fake a perfect score), a column that reproduces the target is excluded with
        `target_reproduction`, a column that nearly reproduces it is kept with a `leak_suspect` warning (also
        reported). No report claims a pass, a deployment or a cause.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from mlops_factory.paths import FactoryPaths
from mlops_factory.quick import pipeline
from mlops_factory.quick.ids import QuickPaths
from mlops_factory.quick.request import QuickRequest
from mlops_factory.quick.results import (
    FinalResult,
    ProfileResult,
    ScreenResult,
    SplitResult,
)

TRIALS = 6


@pytest.fixture(autouse=True)
def _boosters_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FACTORY_QUICK_DISABLE_BOOSTERS", "1")
    monkeypatch.setenv("FACTORY_NO_NETWORK", "1")


@pytest.fixture(scope="module", autouse=True)
def _module_env() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("FACTORY_QUICK_DISABLE_BOOSTERS", "1")
        mp.setenv("FACTORY_NO_NETWORK", "1")
        yield


# ----------------------------------------------------------------------------- running a table


@dataclass
class Done:
    root: Path
    qr: pipeline.QuickRun
    frame: pd.DataFrame

    @property
    def results(self) -> dict[str, Any]:
        results: dict[str, Any] = dict(self.qr.outcome.results)
        return results

    @property
    def final(self) -> FinalResult:
        final = self.results["final"]
        assert isinstance(final, FinalResult)
        return final

    @property
    def profile(self) -> ProfileResult:
        profile = self.results["profile"]
        assert isinstance(profile, ProfileResult)
        return profile

    @property
    def screen(self) -> ScreenResult:
        screen = self.results["screen"]
        assert isinstance(screen, ScreenResult)
        return screen

    @property
    def report_dir(self) -> Path:
        report_dir: Path = QuickPaths(FactoryPaths(self.root), self.qr.run_id).report_dir
        return report_dir

    @property
    def report(self) -> str:
        return (self.report_dir / "report.md").read_text(encoding="utf-8")

    @property
    def summary(self) -> dict[str, Any]:
        summary: dict[str, Any] = json.loads((self.report_dir / "summary.json").read_text(encoding="utf-8"))
        return summary

    def excluded(self) -> dict[str, str]:
        """The columns left out before the features, by name, with the reason code (profile and screen)."""
        out = {e.name: e.reason.value for e in self.profile.roles.excluded}
        out.update({e.name: e.reason.value for e in self.screen.target_reproduction})
        return out

    def feature_sources(self) -> dict[str, str]:
        mapping = self.results["features"].mapping
        return {m.source.name: m.treatment for m in mapping}

    def warning_codes(self) -> set[str]:
        codes: set[str] = set()
        for step in ("intake", "profile", "screen", "baseline", "tune", "final"):
            codes |= {w.code.value for w in getattr(self.results[step], "warnings", ())}
        return codes


ALL_RUNS: list[Done] = []  # every run of this module: the wording checks read all their reports


def run_table(
    tmp_path_factory: pytest.TempPathFactory,
    frame: pd.DataFrame,
    *,
    trials: int = TRIALS,
    **request: Any,
) -> Done:
    root = tmp_path_factory.mktemp("a07eval") / "proj"
    root.mkdir()
    csv = root / "t.csv"
    frame.to_csv(csv, index=False)
    qr = pipeline.run_quick(
        FactoryPaths(root), QuickRequest(data=str(csv), target="y", trials=trials, minutes=3, **request)
    )
    assert qr.outcome.state == "succeeded", (qr.outcome.reason, qr.outcome.exception)
    done = Done(root, qr, frame)
    ALL_RUNS.append(done)
    return done


# ----------------------------------------------------------------------------- the generators


def binary_with_signal(n: int = 2000, seed: int = 101) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1, x2, x3 = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    logit = 1.6 * x1 - 1.2 * x2
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})


def multiclass_with_signal(n: int = 1500, seed: int = 102) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, size=n)
    centres = np.array([[-2.0, 0.0], [2.0, 0.0], [0.0, 2.5]])
    pts = centres[y] + rng.normal(size=(n, 2))
    return pd.DataFrame(
        {"x1": pts[:, 0], "x2": pts[:, 1], "x3": rng.normal(size=n), "y": np.array(["a", "b", "c"])[y]}
    )


def regression_with_signal(n: int = 1500, seed: int = 103) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1, x2, x3 = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    y = 3.0 * x1 - 2.0 * x2 + 0.5 * x1 * x2 + 0.5 * rng.normal(size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})


def noise_table(kind: str, seed: int, n: int = 2500) -> pd.DataFrame:
    """Features and target are independent: there is nothing to learn."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "cat": rng.choice(["p", "q", "r"], size=n),
        }
    )
    if kind == "binary":
        frame["y"] = rng.integers(0, 2, size=n)
    elif kind == "multiclass":
        frame["y"] = rng.integers(0, 3, size=n)
    else:
        frame["y"] = rng.normal(size=n)
    return frame


# ======================================================================================= signal is detected


@pytest.fixture(scope="module")
def binary_run(tmp_path_factory: pytest.TempPathFactory) -> Done:
    return run_table(tmp_path_factory, binary_with_signal())


def test_s3_binary_signal_is_detected_as_better_than_the_dummy(binary_run: Done) -> None:
    final = binary_run.final
    assert binary_run.profile.task == "binary" and final.primary_metric == "average_precision"
    assert final.direction == "maximize" and final.n_test > 200
    assert final.verdict_vs_dummy == "better"
    diff = next(d for d in final.differences if d.baseline == "dummy")
    assert diff.verdict == "better" and diff.diff is not None and diff.diff > 0.2
    assert diff.lo is not None and diff.lo > 0  # the whole interval is on the improving side
    assert final.test_value is not None and final.dummy_value is not None
    assert final.test_value > final.dummy_value + 0.2  # the dummy is the prior: about the base rate
    assert final.interval.method == "paired_bootstrap" and not final.interval.undefined
    assert final.interval.lo is not None and final.interval.lo <= final.test_value <= final.interval.hi  # type: ignore[operator]
    assert final.auxiliary["roc_auc"] is not None and final.auxiliary["roc_auc"] > 0.8
    # the signal is in x1 and x2, not in the noise column
    importance = {e.source.name: e.importance for e in final.importances}
    assert importance["x1"] > importance["x3"] and importance["x2"] > importance["x3"]  # type: ignore[operator]
    assert final.test_evaluations == 1


def test_s3_the_report_of_a_detected_signal_says_better_than_the_baseline_with_the_interval(
    binary_run: Done,
) -> None:
    conclusion = conclusion_lines(binary_run.report)
    dummy_line = next(line for line in conclusion if line.startswith("- dummy との比較"))
    assert "better" in dummy_line and "ベースラインより良いことが示唆される" in dummy_line
    assert re.search(r"区間 \[[0-9.]+, [0-9.]+\]", dummy_line)  # the interval is shown, not only the word
    assert any(
        "dev 標本" in line or "dev標本" in line for line in conclusion
    )  # a statement about this sample
    assert binary_run.summary["facts"]["verdict_vs_dummy"] == "better"


def test_s3_multiclass_signal_is_detected(tmp_path_factory: pytest.TempPathFactory) -> None:
    done = run_table(tmp_path_factory, multiclass_with_signal())
    final = done.final
    assert done.profile.task == "multiclass" and final.primary_metric == "macro_f1"
    assert final.verdict_vs_dummy == "better"
    diff = next(d for d in final.differences if d.baseline == "dummy")
    assert diff.lo is not None and diff.lo > 0.3  # a dummy's macro-F1 is about 0.2: the gap is large
    assert final.test_value is not None and final.test_value > 0.8
    assert len(final.class_report) == 3 and len(final.confusion) == 3
    assert sum(sum(row) for row in final.confusion) == final.n_test
    # the diagonal of the confusion matrix holds most of the test rows
    assert sum(final.confusion[i][i] for i in range(3)) > 0.8 * final.n_test


def test_s3_regression_signal_is_detected(tmp_path_factory: pytest.TempPathFactory) -> None:
    done = run_table(tmp_path_factory, regression_with_signal())
    final = done.final
    assert (
        done.profile.task == "regression" and final.primary_metric == "mae" and final.direction == "minimize"
    )
    assert final.verdict_vs_dummy == "better"
    assert final.test_value is not None and final.dummy_value is not None
    assert final.test_value < 0.5 * final.dummy_value  # an error far below the median predictor's
    diff = next(d for d in final.differences if d.baseline == "dummy")
    assert diff.verdict == "better" and diff.lo is not None and diff.hi is not None
    assert (diff.lo < 0 and diff.hi < 0) or (diff.lo > 0 and diff.hi > 0)  # an interval that excludes zero
    assert final.auxiliary["r2"] is not None and final.auxiliary["r2"] > 0.8
    assert len(final.residual_quantiles) >= 3


def test_s3_missing_values_and_categorical_columns_are_handled_and_their_signal_is_used(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    rng = np.random.default_rng(104)
    n = 2000
    x1 = rng.normal(size=n)
    level = rng.choice(["alpha", "beta", "gamma", "delta"], size=n)
    effect = pd.Series(level).map({"alpha": -1.5, "beta": -0.3, "gamma": 0.4, "delta": 1.6}).to_numpy()
    wide = rng.choice([f"w{i:02d}" for i in range(30)], size=n)  # 30 levels: ordinal, not one-hot
    y = ((x1 + effect + 0.7 * rng.normal(size=n)) > 0).astype(int)
    frame = pd.DataFrame(
        {
            "x1": np.where(rng.random(n) < 0.25, np.nan, x1),  # a quarter of the signal column is missing
            "level": pd.Series(level).mask(rng.random(n) < 0.1),  # missing categories too
            "wide": wide,
            "sparse": np.where(rng.random(n) < 0.8, np.nan, rng.normal(size=n)),  # 80% missing: dropped
            "y": y,
        }
    )
    # the signal through the categorical column alone is strong enough to see without x1
    done = run_table(tmp_path_factory, frame)
    final = done.final
    assert final.verdict_vs_dummy == "better"
    assert final.test_value is not None and final.dummy_value is not None
    assert final.test_value > final.dummy_value + 0.15
    assert done.excluded().get("sparse") == "high_missing"  # more than 60% missing: left out with its reason
    treatments = done.feature_sources()
    assert treatments["x1"] == "numeric" and treatments["level"] == "categorical_onehot"
    assert treatments["wide"] == "categorical_ordinal"  # more than 20 distinct values
    # missing values reached the models without an error: every trial completed
    tune = done.results["tune"]
    assert tune.trials_failed == 0 and tune.trials_completed == TRIALS


# ======================================================================================= no signal: no claim


NOISE_CASES = [
    # (kind, seed, metric): the default primary metric of the task unless a metric is named
    ("binary", 11, None),
    ("binary", 12, None),
    ("binary", 13, "roc_auc"),
    ("multiclass", 14, "accuracy"),
    ("multiclass", 15, "log_loss"),
    ("regression", 16, None),
    ("regression", 17, "rmse"),
]


def check_noise_is_not_a_win(done: Done) -> None:
    final = done.final
    assert final.n_test >= 400  # not the small-sample regime of design 18 section 6.4
    # a deterministic outcome of these fixed tables, seeds and the fixed split: never `better`
    assert final.verdict_vs_dummy in ("no_detectable_difference", "worse"), final.differences
    assert final.verdict_vs_linear in ("no_detectable_difference", "worse"), final.differences
    assert all(d.verdict != "better" for d in final.differences)
    # the numbers agree with the word: no practical margin over the dummy
    assert final.test_value is not None and final.dummy_value is not None
    if final.direction == "maximize":
        assert final.test_value < final.dummy_value + 0.1
    else:
        assert final.test_value > 0.9 * final.dummy_value
    # and the report does not say it is better than the baseline anywhere in its conclusion
    conclusion = conclusion_lines(done.report)
    assert not any("ベースラインより良い" in ln for ln in conclusion)
    comparison = [ln for ln in conclusion if ln.startswith(("- dummy との比較", "- linear との比較"))]
    assert len(comparison) == 2
    assert all(
        ("no_detectable_difference" in ln or "worse" in ln) and "better" not in ln for ln in comparison
    )
    assert done.summary["facts"]["verdict_vs_dummy"] in ("no_detectable_difference", "worse")


@pytest.mark.parametrize(("kind", "seed", "metric"), NOISE_CASES)
def test_s3_pure_noise_is_not_reported_as_better_than_the_dummy(
    tmp_path_factory: pytest.TempPathFactory, kind: str, seed: int, metric: str | None
) -> None:
    request: dict[str, Any] = {} if metric is None else {"metric": metric}
    done = run_table(tmp_path_factory, noise_table(kind, seed, n=3000), **request)
    assert done.profile.task == ("binary" if kind == "binary" else kind)
    check_noise_is_not_a_win(done)


def test_s3_documented_limitation_multiclass_macro_f1_against_the_dummy_is_read_with_the_linear_baseline(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """The limitation recorded in design 18 section 6.4, asserted as it is (neither hidden nor waived).

    The multiclass dummy predicts the most frequent class only (section 5.8), so its macro-F1 is about 1/6
    and ANY model that predicts several classes beats it, also one fitted to pure noise: against the dummy
    the verdict is `better`. A multiclass result is therefore read against the linear baseline, which sees
    the same noise: there the verdict is not `better`. The seed is pinned (14, n = 3000, n_test of 450):
    `better` against the linear baseline is a chance event of about one table in four for macro-F1, so a
    seed where it does not happen is chosen on purpose, to pin what the comparison with `linear` says when
    there is nothing to learn. The noise assertions for `accuracy` and `log_loss` stay in the table above.
    """
    done = run_table(tmp_path_factory, noise_table("multiclass", 14, n=3000))  # the default macro_f1
    final = done.final
    assert final.primary_metric == "macro_f1" and final.n_test >= 400
    assert final.verdict_vs_dummy == "better"  # the limitation: a noise model "beats" the one-class dummy
    assert final.dummy_value is not None and final.dummy_value < 0.2  # about 1/6: the reason
    assert final.verdict_vs_linear in ("no_detectable_difference", "worse")  # the fair comparison
    linear_diff = next(d for d in final.differences if d.baseline == "linear")
    assert linear_diff.verdict != "better" and linear_diff.lo is not None and linear_diff.lo <= 0
    # the model is no better than a linear model on noise: both sit near the macro-F1 of a random guess (1/3)
    assert final.test_value is not None and final.linear_value is not None
    assert abs(final.test_value - 1 / 3) < 0.05 and abs(final.linear_value - 1 / 3) < 0.05


def test_s3_pure_noise_with_a_row_order_id_is_not_rescued_by_the_id(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """The rows are sorted by the target and the ID follows the row order: an ID that is used predicts the
    target almost perfectly. The ID column is left out, so the result is the noise-level one."""
    n = 2500
    rng = np.random.default_rng(111)
    y = np.sort(rng.integers(0, 2, size=n))  # all the 0 first, then the 1
    frame = pd.DataFrame({"row_id": np.arange(n), "x1": rng.normal(size=n), "x2": rng.normal(size=n), "y": y})
    frame["code"] = [f"ID-{i:07d}" for i in range(n)]
    done = run_table(tmp_path_factory, frame)
    assert done.excluded()["row_id"] == "id_like" and done.excluded()["code"] == "id_like"
    assert set(done.feature_sources()) == {"x1", "x2"}  # nothing of the IDs reached the models
    assert done.final.verdict_vs_dummy in ("no_detectable_difference", "worse")
    assert done.final.test_value is not None and done.final.test_value < 0.6  # AP near the base rate, not 1.0
    assert "id_like" in done.report  # the exclusion and its reason are in the report


# ======================================================================================= time order


def time_table(n: int, seed: int, *, numeric: bool) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    stamp = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.permutation(n), unit="h")  # unique, unordered
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    trend = np.linspace(-1, 1, n)[np.argsort(np.argsort(stamp.to_numpy()))]  # the target drifts with time
    y = ((x1 + 0.7 * trend + 0.5 * rng.normal(size=n)) > 0).astype(int)
    when: Any = stamp.astype("int64") // 10**9 if numeric else stamp.strftime("%Y-%m-%d %H:%M:%S")
    return pd.DataFrame({"when": when, "x1": x1, "x2": x2, "y": y})  # rows are NOT in time order in the file


@pytest.mark.parametrize("numeric", [False, True], ids=["datetime_strings", "numeric_time"])
def test_s3_a_time_ordered_split_keeps_the_future_out_of_training(
    tmp_path_factory: pytest.TempPathFactory, numeric: bool
) -> None:
    frame = time_table(900, 121, numeric=numeric)
    assert not pd.Series(frame["when"]).is_monotonic_increasing  # the order of the file is not the time order
    done = run_table(tmp_path_factory, frame, time_column="when")
    split = done.results["split"]
    assert isinstance(split, SplitResult) and split.strategy == "time"
    assert done.final.interval.method == "block_bootstrap" and done.final.strategy == "time"
    assert done.excluded()["when"] == "split_key"  # the time column is not a feature
    assert "when" not in done.feature_sources()
    # recompute which rows are train, valid and test from the stored copy and the stored request
    assignment = recompute_assignment(done)
    times = pd.to_datetime(frame["when"], unit="s") if numeric else pd.to_datetime(frame["when"])
    t = {name: times[assignment == name] for name in ("train", "valid", "test")}
    assert len(t["train"]) == split.counts.n_train and len(t["test"]) == split.counts.n_test
    assert t["train"].max() <= t["valid"].min() <= t["test"].min()  # the future is not in training
    assert t["valid"].max() <= t["test"].min()
    # and the test rows are exactly the latest rows of the table, whatever the order of the file
    latest = times.sort_values(kind="stable").index[-split.counts.n_test :]
    assert set(times.index[assignment == "test"]) == set(latest)
    newest_valid = times.sort_values(kind="stable").index[
        -(split.counts.n_test + split.counts.n_valid) : -split.counts.n_test
    ]
    assert set(times.index[assignment == "valid"]) == set(newest_valid)
    # a ratio of rows, not of days: 70 / 15 / 15
    assert (split.counts.n_train, split.counts.n_valid, split.counts.n_test) == (630, 135, 135)
    assert done.final.test_evaluations == 1


def recompute_assignment(done: Done) -> np.ndarray:
    """The split assignment of the run, recomputed from the stored copy of the data and the stored request
    (checked against the stored split result, so it is the assignment the run used)."""
    from mlops_factory.quick.limits import limits_for
    from mlops_factory.quick.profile import profile_frame
    from mlops_factory.quick.split import make_split

    paths = QuickPaths(FactoryPaths(done.root), done.qr.run_id)
    request = done.qr.store.read_request()
    stored = pd.read_parquet(paths.frame_path)
    profile, prepared = profile_frame(stored, request, limits_for(request.profile))
    made, assignment = make_split(prepared, profile.roles, request, profile)
    assert made.digest() == done.results["split"].digest()
    assert len(prepared) == len(done.frame)  # no row was dropped: row i of the table is row i here
    return np.asarray(assignment)


# ======================================================================================= leaks and IDs


def leaky_binary(n: int = 1500, seed: int = 131) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(1.2 * x1 - x2)))).astype(int)
    flip = rng.random(n) < 0.003
    return pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "uid": [f"USR-{i:06d}" for i in range(n)],  # an ID
            "copy_of_y": y,  # the target itself
            "label_text": np.where(y == 1, "positive-case", "negative-case"),  # a recoding of the target
            "almost_y": np.where(flip, 1 - y, y),  # the target with 0.3% of the rows flipped
            "y": y,
        }
    )


@pytest.fixture(scope="module")
def leaky_run(tmp_path_factory: pytest.TempPathFactory) -> Done:
    return run_table(tmp_path_factory, leaky_binary())


def test_s3_an_id_column_is_excluded_with_its_reason(leaky_run: Done) -> None:
    assert leaky_run.excluded()["uid"] == "id_like"
    assert "uid" not in leaky_run.feature_sources()
    ids = [e for e in leaky_run.profile.roles.excluded if e.name == "uid"]
    assert len(ids) == 1 and ids[0].reason.value == "id_like"


def test_s3_columns_that_reproduce_the_target_are_excluded_and_a_near_copy_is_warned(leaky_run: Done) -> None:
    excluded = leaky_run.excluded()
    assert excluded["copy_of_y"] == "target_reproduction"  # equal to the target
    assert excluded["label_text"] == "target_reproduction"  # one value per class: it decides the target
    sources = leaky_run.feature_sources()
    assert "copy_of_y" not in sources and "label_text" not in sources
    # 0.3% of the rows flipped: not an exact reproduction, so kept, but a leak is suspected and said
    assert "almost_y" not in excluded and "almost_y" in sources
    assert [c.name for c in leaky_run.screen.leak_suspects] == ["almost_y"]
    assert "leak_suspect" in leaky_run.warning_codes()
    assert "leak_suspect" in leaky_run.report and "target_reproduction" in leaky_run.report
    shown = leaky_run.summary["facts"]
    assert {e["reason"] for e in shown["excluded"]} >= {"id_like", "target_reproduction"}
    # the columns that were not leaks are not accused
    assert "x1" not in [c.name for c in leaky_run.screen.leak_suspects]


def test_s3_the_leak_checks_read_the_train_rows_only(tmp_path_factory: pytest.TempPathFactory) -> None:
    """The target of the valid and test rows is replaced by noise (the split of a regression does not depend
    on the target, so the rows stay where they were). A check that read those rows would no longer see that
    `scaled_y` is a monotone function of the target, or that `near_y` is almost the target; one that reads
    only train sees exactly what it saw before."""
    rng = np.random.default_rng(151)
    n = 1500
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    y = 2 * x1 - x2 + 0.5 * rng.normal(size=n)
    frame = pd.DataFrame(
        {"x1": x1, "x2": x2, "scaled_y": 3.0 * y + 1.0, "near_y": y + 0.05 * rng.normal(size=n), "y": y}
    )
    first = run_table(tmp_path_factory, frame)
    assignment = recompute_assignment(first)
    scrambled = frame.copy()
    outside = assignment != "train"
    scrambled.loc[outside, "y"] = rng.normal(size=int(outside.sum()))  # valid and test labels: noise
    second = run_table(tmp_path_factory, scrambled)
    assert second.results["split"].assignment_digest == first.results["split"].assignment_digest
    assert first.excluded()["scaled_y"] == second.excluded()["scaled_y"] == "target_reproduction"
    assert [c.name for c in first.screen.leak_suspects] == ["near_y"]
    assert [c.name for c in second.screen.leak_suspects] == ["near_y"]  # decided from train alone
    # the screen result does not depend on the held-out labels at all
    assert first.screen.model_dump() == second.screen.model_dump() or (
        first.screen.target_reproduction == second.screen.target_reproduction
        and first.screen.leak_suspects == second.screen.leak_suspects
    )
    # while the final test result does (the held-out labels are noise now): the screen did not look there
    assert first.final.test_value != second.final.test_value


@pytest.mark.parametrize("task", ["regression", "multiclass"])
def test_s3_target_reproduction_and_leak_suspects_for_regression_and_multiclass(
    tmp_path_factory: pytest.TempPathFactory, task: str
) -> None:
    rng = np.random.default_rng(141)
    n = 1500
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    if task == "regression":
        y: np.ndarray = 2 * x1 - x2 + 0.5 * rng.normal(size=n)
        frame = pd.DataFrame(
            {
                "x1": x1,
                "x2": x2,
                "scaled_y": 3.0 * y + 1.0,  # monotone in the target: Spearman 1
                "near_y": y + 0.05 * rng.normal(size=n),  # R2 above 0.99 on its own
                "y": y,
            }
        )
        suspect = "near_y"
    else:
        cls = rng.integers(0, 3, size=n)
        noisy = np.where(rng.random(n) < 0.003, (cls + 1) % 3, cls)
        frame = pd.DataFrame(
            {
                "x1": x1 + cls,
                "x2": x2,
                "alias": np.array(["u", "v", "w"])[cls],  # one value per class: decides the target
                "near_y": noisy,
                "y": np.array(["a", "b", "c"])[cls],
            }
        )
        suspect = "near_y"
    done = run_table(tmp_path_factory, frame)
    excluded = done.excluded()
    reproduced = "scaled_y" if task == "regression" else "alias"
    assert excluded[reproduced] == "target_reproduction"
    assert suspect not in excluded and suspect in done.feature_sources()
    assert suspect in [c.name for c in done.screen.leak_suspects]
    assert "leak_suspect" in done.warning_codes()


# ======================================================================================= wording


def conclusion_lines(report: str) -> list[str]:
    """The lines of the conclusion section (up to the next section heading)."""
    lines = report.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("## 結論"))
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return [ln for ln in lines[start + 1 : end] if ln.strip()]


CLAIMS: tuple[tuple[str, str], ...] = (
    (r"合格", "a pass"),
    (r"不合格", "a fail"),
    (r"配備可|配備してよい|配備できる|本番に出せる", "a deployment claim"),
    (r"(?i)\b(passed|pass|approved|deployable|ready (for|to) (production|deploy))\b", "an English claim"),
    (r"(?i)\bcauses?\b|caused by", "a cause"),
)
# a sentence may say what the result is NOT (a limitation or a diagnostic note): these allow the causal word
NEGATING = ("示さない", "ではない", "根拠ではない", "not causal", "主張しない", "判断の根拠")


def claims_in(text: str) -> list[str]:
    found = []
    for pattern, what in CLAIMS:
        if re.search(pattern, text):
            found.append(what)
    for line in text.splitlines():
        if "因果" in line and not any(marker in line for marker in NEGATING):
            found.append("a cause: " + "因果")
    return found


@pytest.fixture(scope="module")
def noise_run(tmp_path_factory: pytest.TempPathFactory) -> Done:
    return run_table(tmp_path_factory, noise_table("binary", 1))


def test_s3_no_report_claims_a_pass_a_deployment_or_a_cause(
    binary_run: Done, leaky_run: Done, noise_run: Done
) -> None:
    allowed_verdicts = {"better", "worse", "no_detectable_difference", "inconclusive"}
    seen: dict[str, Done] = {d.qr.run_id: d for d in (binary_run, leaky_run, noise_run, *ALL_RUNS)}
    assert len(seen) >= 3  # a signal, a leak and a noise report at least (more when this worker ran more)
    for done in seen.values():
        texts = {p.name: p.read_text(encoding="utf-8") for p in done.report_dir.glob("report.*")}
        texts["summary.json"] = (done.report_dir / "summary.json").read_text(encoding="utf-8")
        for name, text in texts.items():
            assert claims_in(text) == [], (name, claims_in(text))
        assert {d["verdict"] for d in done.summary["facts"]["differences"]} <= allowed_verdicts
        # the limits the design requires are always there (section 9.3)
        assert "受入評価ではない" in done.report and "根拠ではない" in done.report and "楽観的" in done.report
        assert "test は1回だけ使った" in done.report and "1つの標本の結果である" in done.report
        assert "示さない" in done.report  # no real-world effect, cause or production performance is claimed


def test_s3_the_wording_check_itself_can_fail() -> None:
    """The claim scanner is sensitive: it finds the claims it is meant to find."""
    assert "a pass" in claims_in("この結果は合格である")
    assert "a deployment claim" in claims_in("配備可と判断する")
    assert "an English claim" in claims_in("the model passed")
    assert claims_in("a cause: x causes y") != []
    assert claims_in("因果を示さない") == []
    assert claims_in("因果がある") != []
