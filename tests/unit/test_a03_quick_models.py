"""A03 (M11): features, baselines, candidate models and metrics of Quick modeling (design 18 5.7, 5.8, 6, 7).

A03-S1  the feature transformer is fitted on the training rows only and applied to valid and test (no
        statistic of valid or test reaches the fit); missing values, unknown categories, datetimes, bools
        and high-cardinality categories are handled; features are named by number with a map from source
        column to treatment to count; no category value, cell value or raw name appears in a name, a plan,
        a result, a repr or an exception; the expanded matrix size is checked against the profile.
A03-S2  per task: the two baselines (priors / median and an untuned linear model) and the candidate
        families; the metrics against hand-computed values and directions; the interval method follows the
        split kind; the verdict matrix; the sign of the paired difference.
A03-S3  (the part that runs in-process) a metric of a single-class or class-missing sample is None, macro_f1
        gets n_classes, log_loss works from class priors, and `available_boosters()` never raises. The
        booster fits themselves run in `tests/integration/test_a03_quick_boosters.py` (a child process:
        the pytest process may not import xgboost or lightgbm).

The canary tests plant distinctive category and cell values and look for them everywhere a result or an
exception could carry them. The last section shows that the checks fail on a weakened implementation.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
import sys
import traceback
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import OneHotEncoder

from mlops_factory.evaluation import bootstrap as bs
from mlops_factory.quick import boosters, features, metrics, models
from mlops_factory.quick.errors import QuickError, Reason, WarningCode
from mlops_factory.quick.limits import limits_for
from mlops_factory.quick.request import METRICS_BY_TASK, metric_direction
from mlops_factory.quick.results import ColumnRef, ColumnRoles, FeatureResult

N, N_TRAIN, N_VALID = 300, 200, 50
CANARY_CAT = "CANARY_CAT"  # category values start with this
CANARY_NEW = "CANARY_ONLY_IN_VALID_OR_TEST"
SENTINEL = 9.87654321e8  # a number only valid and test rows carry


# ------------------------------------------------------------------------------------------ the data


def _frame(seed: int = 0) -> pd.DataFrame:
    """300 rows: train 0..199, valid 200..249, test 250..299. Valid and test differ from train on purpose."""
    rng = np.random.default_rng(seed)
    later = np.arange(N) >= N_TRAIN
    num_a = rng.normal(10.0, 2.0, N)
    num_a[later] = SENTINEL + rng.normal(0.0, 1.0, later.sum())
    num_b = rng.normal(0.0, 1.0, N)
    num_b[rng.random(N) < 0.15] = np.nan
    num_c = rng.normal(5.0, 1.0, N)
    num_c[later & (rng.random(N) < 0.5)] = np.nan  # missing only after train
    cat_low = rng.choice([f"{CANARY_CAT}_A", f"{CANARY_CAT}_B", f"{CANARY_CAT}_C"], N).astype(object)
    cat_low[later] = f"{CANARY_NEW}_low"
    high = [f"{CANARY_CAT}_H{i:02d}" for i in range(30)]
    cat_high = rng.choice(high, N, p=_zipf(30)).astype(object)
    cat_high[later] = f"{CANARY_NEW}_high"
    start = pd.Timestamp("2021-06-01 00:00:00")
    stamps = start + pd.to_timedelta(rng.integers(0, 24 * 60, N), unit="h")
    stamps = pd.Series(stamps)
    stamps[later] = pd.Timestamp("1999-01-01 05:00:00")  # earlier than anything in train
    dt_const = pd.Series(pd.date_range("2022-01-01", periods=N, freq="D"))  # always midnight
    return pd.DataFrame(
        {
            "target": rng.integers(0, 2, N),
            "num_a": num_a,
            "num_b": num_b,
            "num_c": num_c,
            "cat_low": cat_low,
            "cat_high": cat_high,
            "stamp": stamps,
            "day": dt_const,
            "flag": rng.random(N) < 0.4,
            "int_low": rng.integers(0, 5, N),
            "int_high": rng.integers(0, 100, N),
            "iso": dt_const.dt.strftime("%Y-%m-%d"),
        }
    )


def _zipf(k: int) -> np.ndarray:
    weights = 1.0 / np.arange(1, k + 1)
    return weights / weights.sum()


def _roles(
    frame: pd.DataFrame, *, features_: list[str] | None = None, time: str | None = None
) -> ColumnRoles:
    names = list(frame.columns)
    cols = features_ if features_ is not None else [c for c in names if c not in ("target", time)]
    return ColumnRoles(
        target=ColumnRef(position=0, name="target"),
        time_column=None if time is None else ColumnRef(position=names.index(time), name=time),
        features=tuple(ColumnRef(position=names.index(c), name=c) for c in cols),
    )


def _split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return (
        frame.iloc[:N_TRAIN].reset_index(drop=True),
        frame.iloc[N_TRAIN : N_TRAIN + N_VALID].reset_index(drop=True),
        frame.iloc[N_TRAIN + N_VALID :].reset_index(drop=True),
    )


def _fit(frame: pd.DataFrame, *, linear: bool, columns: list[str] | None = None, **kw: Any):  # type: ignore[no-untyped-def]
    train, _, _ = _split(frame)
    plan = features.build_feature_plan(_roles(frame, features_=columns), train, for_linear=linear)
    return features.fit_transform(plan, train, **kw)


def _single(series: pd.Series, train_n: int = 20):  # type: ignore[no-untyped-def]
    """One feature column: a fitted features object on the first `train_n` rows, and the whole frame."""
    frame = pd.DataFrame({"target": np.zeros(len(series), dtype=int), "x": series.reset_index(drop=True)})
    plan = features.build_feature_plan(
        _roles(frame), frame.iloc[:train_n].reset_index(drop=True), for_linear=False
    )
    fitted, train_matrix = features.fit_transform(plan, frame.iloc[:train_n].reset_index(drop=True))
    return fitted, train_matrix, frame


def _stats(fitted: features.FittedFeatures, step: str) -> dict[str, float]:
    """name -> fitted statistic of the numeric block (`statistics_` of the imputer, `mean_` of the scaler)."""
    block = fitted._transformer.named_transformers_["num"]
    imputer = block.named_steps["impute"]
    out = dict(zip(imputer.feature_names_in_, imputer.statistics_.tolist(), strict=True))
    if step == "mean":
        scaler = block.named_steps["scale"]
        out = dict(zip(imputer.feature_names_in_, scaler.mean_.tolist(), strict=True))
    return out


def _json(obj: Any) -> str:
    return json.dumps(obj, default=str, sort_keys=True)


# =========================================================================================== A03-S1


def test_s1_the_fit_uses_train_rows_only() -> None:
    frame = _frame()
    train, valid, test = _split(frame)
    fitted, _ = _fit(frame, linear=True)
    median = _stats(fitted, "median")
    mean = _stats(fitted, "mean")
    pos = {c: i for i, c in enumerate(frame.columns)}
    # reference values computed independently, from the train rows only
    assert median[f"p{pos['num_a']}_value"] == pytest.approx(float(train["num_a"].median()))
    assert median[f"p{pos['num_b']}_value"] == pytest.approx(float(train["num_b"].median(skipna=True)))
    assert mean[f"p{pos['num_a']}_value"] == pytest.approx(float(train["num_a"].mean()))
    # ... and different from what valid + test (or all rows) would give: the canary can tell them apart
    all_median = float(frame["num_a"].median())
    assert (
        abs(all_median - float(train["num_a"].median())) > 0.5
    )  # the median over every row is another number
    assert (
        float(frame["num_a"].mean()) > 1e7 > 1e3 > mean[f"p{pos['num_a']}_value"]
    )  # and the mean is far off
    assert median[f"p{pos['num_a']}_value"] < 1e3
    assert mean[f"p{pos['num_a']}_value"] < 1e3
    # the datetime base is the TRAIN minimum, not the (earlier) minimum of valid and test
    stamp = next(c for c in fitted.plan.columns if c.position == pos["stamp"])
    assert stamp.base_ns == int(pd.Timestamp(train["stamp"].min()).value)
    assert stamp.base_ns > int(pd.Timestamp(frame["stamp"].min()).value)
    # one-hot levels and the ordinal order are train-only
    onehot = fitted._transformer.named_transformers_["oh"]
    seen = {str(v) for levels in onehot.categories_ for v in levels}
    assert not any(CANARY_NEW in v for v in seen)
    assert {f"{CANARY_CAT}_A", f"{CANARY_CAT}_B", f"{CANARY_CAT}_C"} <= seen
    ordinal = fitted._transformer.named_transformers_["ord"].named_steps["encode"]
    assert not any(CANARY_NEW in str(v) for v in ordinal.categories_[0])
    expected_order = train["cat_high"].value_counts()
    top = max(expected_order.values)
    assert expected_order[ordinal.categories_[0][0]] == top  # most frequent first
    assert valid["num_a"].min() > 1e8 and test["num_a"].min() > 1e8  # the data really does differ


def test_s1_transform_applies_the_fit_and_never_refits() -> None:
    frame = _frame()
    _, valid, test = _split(frame)
    fitted, _ = _fit(frame, linear=True)
    before = (_stats(fitted, "median"), _stats(fitted, "mean"))
    onehot_before = [list(c) for c in fitted._transformer.named_transformers_["oh"].categories_]
    for part in (valid, test):
        features.transform(fitted, part)
    assert (_stats(fitted, "median"), _stats(fitted, "mean")) == before
    assert [list(c) for c in fitted._transformer.named_transformers_["oh"].categories_] == onehot_before


def test_s1_a_leakage_sentinel_in_test_does_not_change_the_fit() -> None:
    frame = _frame()
    changed = frame.copy()
    changed.loc[N_TRAIN + N_VALID :, "num_b"] = -SENTINEL
    changed.loc[N_TRAIN:, "int_low"] = 4
    a, matrix_a = _fit(frame, linear=True)
    b, matrix_b = _fit(changed, linear=True)
    assert np.array_equal(matrix_a, matrix_b)
    assert _stats(a, "mean") == _stats(b, "mean")
    assert a.n_features == b.n_features


def test_s1_the_final_refit_on_train_plus_valid_is_a_new_plan() -> None:
    frame = _frame()
    train, valid, _ = _split(frame)
    both = pd.concat([train, valid], ignore_index=True)
    plan = features.build_feature_plan(_roles(frame), both, for_linear=True)
    fitted, _ = features.fit_transform(plan, both)
    key = f"p{list(frame.columns).index('num_a')}_value"
    assert _stats(fitted, "mean")[key] > 1e6  # the refit now sees valid
    assert _stats(fitted, "median")[key] > float(train["num_a"].median())
    with pytest.raises(QuickError) as exc:  # a plan cannot be fitted on a different frame
        features.fit_transform(plan, train)
    assert exc.value.reason is Reason.internal_error


def test_s1_unknown_categories_are_ignored_or_minus_one() -> None:
    levels = [f"{CANARY_CAT}_{i}" for i in range(3)]
    low = pd.Series(np.array(levels * 20, dtype=object))
    fitted, _, _ = _single(low)
    assert fitted.plan.columns[0].treatment == "categorical_onehot"
    unseen = pd.DataFrame({"target": [0, 0], "x": [f"{CANARY_NEW}_x", levels[0]]})
    out = features.transform(fitted, unseen)
    assert out.shape == (2, 3)
    assert out[0].sum() == 0.0  # an unknown level is all zero
    assert out[1].sum() == 1.0
    high_levels = [f"{CANARY_CAT}_h{i:02d}" for i in range(25)]
    high = pd.Series(np.array((high_levels * 3)[:70], dtype=object))
    fitted_h, _, _ = _single(high, train_n=70)
    assert fitted_h.plan.columns[0].treatment == "categorical_ordinal"
    got = features.transform(
        fitted_h, pd.DataFrame({"target": [0, 0, 0], "x": [f"{CANARY_NEW}_y", high_levels[3], None]})
    )
    assert got[0, 0] == -1.0 and got[2, 0] == -1.0  # unknown and missing
    assert got[1, 0] >= 0.0


def test_s1_ordinal_is_the_frequency_rank_with_a_stable_tie_order() -> None:
    values = ["b"] * 5 + ["a"] * 5 + ["c"] * 3 + [f"u{i}" for i in range(20)]  # 23 levels: ordinal
    fitted, _, _ = _single(pd.Series(np.array(values, dtype=object)), train_n=len(values))
    order = list(fitted._transformer.named_transformers_["ord"].named_steps["encode"].categories_[0])
    assert order[:3] == ["a", "b", "c"]  # equal counts are ordered by value
    out = features.transform(fitted, pd.DataFrame({"target": [0, 0], "x": ["a", "c"]}))
    assert out[:, 0].tolist() == [0.0, 2.0]


def test_s1_missing_values_are_imputed_and_flagged_only_when_train_has_them() -> None:
    frame = _frame()
    train, valid, _ = _split(frame)
    fitted, train_matrix = _fit(frame, linear=False, columns=["num_b", "num_c"])
    # num_b has missing values in train: value + flag; num_c has none in train: value only
    assert [(m.source.name, m.n_features) for m in fitted.mapping] == [("num_b", 2), ("num_c", 1)]
    assert not np.isnan(train_matrix).any()
    out = features.transform(fitted, valid)
    assert not np.isnan(out).any()  # num_c is missing in valid: imputed, with no flag column for it
    values_b = out[:, 0]
    flag_b = out[:, 1]  # output order is source column by source column: b's value, b's flag, then c
    assert np.array_equal(flag_b, valid["num_b"].isna().to_numpy().astype(float))
    median_b = float(train["num_b"].median())
    assert np.all(values_b[valid["num_b"].isna().to_numpy()] == median_b)
    median_c = float(train["num_c"].median())
    assert np.all(out[:, 2][valid["num_c"].isna().to_numpy()] == median_c)


def test_s1_datetime_parts_and_days_since_the_train_minimum() -> None:
    frame = _frame()
    train, valid, _ = _split(frame)
    fitted, matrix = _fit(frame, linear=False, columns=["stamp"])
    (entry,) = fitted.mapping
    assert entry.treatment == "datetime" and entry.n_features == 6  # hour varies in train
    base = train["stamp"].min()
    ts = pd.to_datetime(train["stamp"])
    expected = np.column_stack(
        [ts.dt.year, ts.dt.month, ts.dt.day, ts.dt.dayofweek, ts.dt.hour, (ts - base) / pd.Timedelta(days=1)]
    )
    assert np.allclose(matrix, expected.astype(float))
    out = features.transform(fitted, valid)
    assert out[:, 0].tolist() == [1999.0] * len(valid)
    assert (out[:, 5] < 0).all()  # earlier than the train minimum: negative days, not a refit
    # a column that is constant in hour gets no hour feature
    fitted_day, _ = _fit(frame, linear=False, columns=["day"])
    assert fitted_day.mapping[0].n_features == 5


def test_s1_date_like_text_is_a_datetime_and_other_text_is_not() -> None:
    frame = _frame()
    fitted, _ = _fit(frame, linear=False, columns=["iso", "cat_low"])
    assert [m.treatment for m in fitted.mapping] == ["datetime", "categorical_onehot"]
    tz = pd.Series(pd.date_range("2020-01-01", periods=40, freq="D", tz="Asia/Tokyo"))
    fitted_tz, matrix, _ = _single(tz, train_n=40)
    assert fitted_tz.plan.columns[0].treatment == "datetime"
    assert np.isfinite(matrix).all()
    with_missing = pd.Series(pd.date_range("2020-01-01", periods=40, freq="D"))
    with_missing[3] = pd.NaT
    fitted_nat, matrix_nat, _ = _single(with_missing, train_n=40)
    assert fitted_nat.mapping[0].n_features == 5 + 1  # parts + the missing flag (hour is constant)
    assert not np.isnan(matrix_nat).any()


def test_s1_bool_is_zero_one_and_a_low_cardinality_integer_is_a_category() -> None:
    frame = _frame()
    train, _, _ = _split(frame)
    fitted, matrix = _fit(frame, linear=False, columns=["flag", "int_low", "int_high"])
    treatments = {m.source.name: (m.treatment, m.n_features) for m in fitted.mapping}
    assert treatments["flag"] == ("boolean", 1)
    assert treatments["int_low"][0] == "categorical_onehot"
    assert treatments["int_low"][1] == train["int_low"].nunique()
    assert treatments["int_high"] == ("numeric", 1)
    flag_column = matrix[:, 0]  # the numeric block comes first: flag, then int_high
    assert set(np.unique(flag_column)) <= {0.0, 1.0}
    assert np.array_equal(flag_column, train["flag"].to_numpy().astype(float))


def test_s1_features_are_named_by_number_with_a_map_to_source_columns() -> None:
    frame = _frame()
    fitted, matrix = _fit(frame, linear=True)
    names = fitted.feature_names
    assert len(names) == matrix.shape[1] == fitted.n_features
    assert names == tuple(f"f{i:04d}" for i in range(1, len(names) + 1))
    assert all(re.fullmatch(r"f\d{4}", n) for n in names)
    assert sum(m.n_features for m in fitted.mapping) == fitted.n_features
    assert [m.source.position for m in fitted.mapping] == [r.position for r in _roles(frame).features]
    one_hot = {m.source.name: m.n_features for m in fitted.mapping if m.treatment == "categorical_onehot"}
    encoder = fitted._transformer.named_transformers_["oh"]
    assert list(one_hot.values()) == [len(c) for c in encoder.categories_]  # counts are the fitted levels


def test_s1_the_time_and_group_columns_are_never_features() -> None:
    frame = _frame()
    roles = _roles(frame, time="stamp")
    assert "stamp" not in {c.name for c in roles.features}
    train, _, _ = _split(frame)
    plan = features.build_feature_plan(roles, train, for_linear=False)
    assert all(c.name != "stamp" for c in plan.columns)
    overlap = roles.model_copy(update={"features": (*roles.features, roles.time_column)})
    with pytest.raises(QuickError) as exc:
        features.build_feature_plan(overlap, train, for_linear=False)
    assert exc.value.reason is Reason.internal_error
    on_target = roles.model_copy(update={"features": (roles.target,)})
    with pytest.raises(QuickError):
        features.build_feature_plan(on_target, train, for_linear=False)
    empty = roles.model_copy(update={"features": ()})
    with pytest.raises(QuickError) as no_features:
        features.build_feature_plan(empty, train, for_linear=False)
    assert no_features.value.reason is Reason.no_model


def test_s1_linear_models_get_a_standardised_numeric_block() -> None:
    frame = _frame()
    linear, matrix_lin = _fit(frame, linear=True, columns=["num_a", "int_high"])
    plain, matrix_plain = _fit(frame, linear=False, columns=["num_a", "int_high"])
    assert np.allclose(matrix_lin.mean(axis=0), 0.0, atol=1e-9)
    assert np.allclose(matrix_lin.std(axis=0), 1.0, atol=1e-9)
    assert matrix_plain[:, 1].max() > 10  # the raw integer column
    assert "scale" in linear._transformer.named_transformers_["num"].named_steps
    assert "scale" not in plain._transformer.named_transformers_["num"].named_steps


def test_s1_the_frame_is_not_modified() -> None:
    frame = _frame()
    snapshot = frame.copy(deep=True)
    fitted, _ = _fit(frame, linear=True)
    features.transform(fitted, frame.iloc[N_TRAIN:])
    pd.testing.assert_frame_equal(frame, snapshot)
    with_inf = frame.copy()
    with_inf.loc[0, "num_a"] = np.inf
    before = with_inf.copy(deep=True)
    out, matrix = _fit(with_inf, linear=False, columns=["num_a"])
    assert np.isfinite(matrix).all()  # infinity is read as missing
    assert out.mapping[0].n_features == 2
    pd.testing.assert_frame_equal(with_inf, before)


def test_s1_the_expanded_matrix_is_checked_against_the_profile() -> None:
    lite = limits_for("lite")
    features.check_expanded_size(1000, 100, lite)  # small: fine
    cells = lite.expanded_matrix_budget_bytes // 8 // features.EXPANSION_PEAK_FACTOR
    features.check_expanded_size(cells, 1, lite)  # exactly the budget
    with pytest.raises(QuickError) as exc:
        features.check_expanded_size(cells + 1, 1, lite)
    assert exc.value.reason is Reason.too_large_for_profile
    assert exc.value.exit_code == 1
    assert exc.value.detail["limit"] == "expanded_matrix"


def test_s1_the_size_is_checked_before_the_matrix_is_built(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _frame()
    train, _, _ = _split(frame)
    plan = features.build_feature_plan(_roles(frame), train, for_linear=False)
    tiny = dataclasses.replace(limits_for("lite"), rss_target_gib=1e-6)

    def must_not_run(*_a: object, **_k: object) -> None:
        raise AssertionError("the matrix was built before the size check")

    monkeypatch.setattr(features, "_prepare", must_not_run)
    with pytest.raises(QuickError) as exc:
        features.fit_transform(plan, train, limits=tiny)
    assert exc.value.reason is Reason.too_large_for_profile
    # the plan knows the width before any fit
    assert plan.expected_n_features == sum(c.n_features for c in plan.columns) > 0


def test_s1_feature_result_carries_the_map_the_size_and_the_digest(tmp_path: Path) -> None:
    frame = _frame()
    fitted, _ = _fit(frame, linear=False)
    digest = features.save_features(fitted, tmp_path / "models" / "features.skops")
    limits = limits_for("lite")
    result = features.feature_result(fitted, train_rows=N_TRAIN, limits=limits, transformer_digest=digest)
    assert isinstance(result, FeatureResult)
    assert result.n_features == fitted.n_features
    assert result.expanded_matrix_bytes == N_TRAIN * fitted.n_features * 8
    assert result.transformer_digest == digest and result.digest().startswith("sha256:")
    assert [m.treatment for m in result.mapping] == [m.treatment for m in fitted.mapping]
    with pytest.raises(QuickError):
        features.feature_result(fitted, train_rows=10**9, limits=limits, transformer_digest=digest)


def test_s1_the_saved_transformer_loads_and_checks_its_digest(tmp_path: Path) -> None:
    frame = _frame()
    _, valid, test = _split(frame)
    fitted, _ = _fit(frame, linear=True)
    path = tmp_path / "features.skops"
    digest = features.save_features(fitted, path)
    loaded = features.load_features(path, expected_digest=digest)
    for part in (valid, test):
        assert np.array_equal(features.transform(loaded, part), features.transform(fitted, part))
    assert [m.treatment for m in loaded.mapping] == [m.treatment for m in fitted.mapping]
    other = "sha256:" + "0" * 64
    with pytest.raises(QuickError) as exc:
        features.load_features(path, expected_digest=other)
    assert exc.value.reason is Reason.run_corrupt
    path.write_bytes(path.read_bytes()[:-20])
    with pytest.raises(QuickError):
        features.load_features(path)


# ------------------------------------------------------------------------- canaries: nothing leaks


def _all_text(*objects: Any) -> str:
    return "\n".join(str(o) + repr(o) for o in objects)


def test_s1_no_category_or_cell_value_reaches_a_name_plan_result_or_repr(tmp_path: Path) -> None:
    frame = _frame()
    train, _, _ = _split(frame)
    plan = features.build_feature_plan(_roles(frame), train, for_linear=True)
    fitted, _ = features.fit_transform(plan, train)
    digest = features.save_features(fitted, tmp_path / "f.skops")
    result = features.feature_result(
        fitted, train_rows=len(train), limits=limits_for("lite"), transformer_digest=digest
    )
    published = _all_text(
        fitted.feature_names,
        fitted.mapping,
        _json(plan.summary()),
        plan,
        fitted,
        result,
        result.model_dump_json(),
        _json(result.model_dump(mode="json")),
    )
    for canary in (CANARY_CAT, CANARY_NEW, "CANARY"):
        assert canary not in published
    # the cell values of the data frame are not there either
    assert not any(str(v) in published for v in train["cat_high"].unique()[:5])


def test_s1_a_failure_inside_the_libraries_leaks_no_value(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _frame()
    train, _, _ = _split(frame)
    plan = features.build_feature_plan(_roles(frame), train, for_linear=False)

    def boom(self: OneHotEncoder, *_a: object, **_k: object) -> None:
        raise ValueError(f"cannot encode {CANARY_CAT}_A {CANARY_NEW}")

    monkeypatch.setattr(OneHotEncoder, "fit_transform", boom)
    monkeypatch.setattr(OneHotEncoder, "fit", boom)
    with pytest.raises(QuickError) as exc:
        features.fit_transform(plan, train)
    err = exc.value
    text = "".join(traceback.format_exception(err)) + str(err) + repr(err) + str(err.detail)
    assert "CANARY" not in text
    assert err.reason is Reason.internal_error and err.__cause__ is None and err.__suppress_context__


def test_s1_refusals_and_bad_input_carry_no_value() -> None:
    frame = _frame()
    train, valid, _ = _split(frame)
    plan = features.build_feature_plan(_roles(frame), train, for_linear=False)
    fitted, _ = features.fit_transform(plan, train)
    narrow = valid.iloc[:, :3]  # the columns the plan reads are gone
    with pytest.raises(QuickError) as exc:
        features.transform(fitted, narrow)
    assert exc.value.reason is Reason.internal_error
    out_of_range = ColumnRoles(
        target=ColumnRef(position=0, name="target"), features=(ColumnRef(position=99, name="x"),)
    )
    with pytest.raises(QuickError) as exc2:
        features.build_feature_plan(out_of_range, train, for_linear=False)
    assert "CANARY" not in "".join(traceback.format_exception(exc2.value))


# =========================================================================================== A03-S2


def _rows(n: int, task: str, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4))
    if task == "regression":
        return x, x[:, 0] * 2.0 + rng.normal(0, 0.1, n) + 5.0
    if task == "binary":
        return x, (x[:, 0] + rng.normal(0, 0.5, n) > 0).astype(int)
    return x, np.digitize(x[:, 0] + rng.normal(0, 0.3, n), [-0.5, 0.5])


def test_s2_binary_dummy_gives_the_train_prior_and_the_most_frequent_class() -> None:
    x = np.zeros((10, 2))
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])  # 30% positive
    model = models.make_baseline("dummy", "binary", seed=1).fit(x, y)
    score = model.predict_scores(np.zeros((5, 2)))
    assert score.shape == (5,) and np.allclose(score, 0.3)
    assert (metrics.hard_labels("binary", score) == 0).all()  # the most frequent class
    assert metrics.compute(
        "binary", "average_precision", np.array([1, 0, 0, 0]), np.full(4, 0.3)
    ) == pytest.approx(0.25)


def test_s2_multiclass_dummy_gives_the_class_priors_and_a_log_loss() -> None:
    y = np.array([0] * 6 + [1] * 3 + [2] * 1)
    model = models.make_baseline("dummy", "multiclass", seed=1, n_classes=3).fit(np.zeros((10, 2)), y)
    proba = model.predict_scores(np.zeros((4, 2)))
    assert proba.shape == (4, 3)
    assert np.allclose(proba, [[0.6, 0.3, 0.1]] * 4)
    assert (metrics.hard_labels("multiclass", proba) == 0).all()
    y_test = np.array([0, 1, 2, 0])
    expected = -(math.log(0.6) + math.log(0.3) + math.log(0.1) + math.log(0.6)) / 4
    assert metrics.compute("multiclass", "log_loss", y_test, proba, n_classes=3) == pytest.approx(expected)


def test_s2_regression_dummy_is_the_train_median() -> None:
    y = np.array([1.0, 2.0, 3.0, 100.0, 4.0])
    model = models.make_baseline("dummy", "regression", seed=1).fit(np.zeros((5, 1)), y)
    assert np.allclose(model.predict_scores(np.zeros((3, 1))), 3.0)  # the median, not the mean (22)


@pytest.mark.parametrize(
    ("task", "family", "kind"),
    [
        ("binary", "logistic", "LogisticRegression"),
        ("multiclass", "logistic", "LogisticRegression"),
        ("regression", "ridge", "Ridge"),
    ],
)
def test_s2_the_linear_baseline_is_untuned(task: str, family: str, kind: str) -> None:
    model = models.make_baseline("linear", task, seed=3, n_classes=3 if task == "multiclass" else None)  # type: ignore[arg-type]
    assert model.family == family
    x, y = _rows(120, task)
    model.fit(x, y)
    estimator = model.estimator
    assert type(estimator).__name__ == kind
    if kind == "Ridge":
        assert estimator.alpha == 1.0
    else:
        assert estimator.C == 1.0 and estimator.max_iter >= 1000
    assert model.converged is True
    assert model.params == {}  # nothing is tuned


@pytest.mark.parametrize("boosters_ok", [True, False])
@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_s2_the_family_matrix(task: str, boosters_ok: bool) -> None:
    got = models.available_families(task, boosters_ok)  # type: ignore[arg-type]
    linear = "ridge" if task == "regression" else "logistic"
    if task == "multiclass":
        assert got == ("hgb", "logistic")  # the boosters do not do multiclass, available or not
    elif boosters_ok:
        assert got == ("hgb", linear, "lightgbm", "xgboost")
    else:
        assert got == ("hgb", linear)
    assert models.candidate_families(task)[0] == linear  # type: ignore[arg-type]
    assert set(got) <= set(models.candidate_families(task))  # type: ignore[arg-type]


def test_s2_priority_and_tie_break_orders() -> None:
    assert models.FAMILY_PRIORITY == ("hgb", "linear", "lightgbm", "xgboost")
    assert models.TIE_BREAK_ORDER == ("linear", "hgb", "lightgbm", "xgboost")
    ranked = sorted(["xgboost", "hgb", "lightgbm", "ridge"], key=models.tie_break_rank)
    assert ranked == ["ridge", "hgb", "lightgbm", "xgboost"]
    assert models.tie_break_rank("logistic") == models.tie_break_rank("ridge") == 0
    assert models.linear_family("regression") == "ridge" and models.linear_family("binary") == "logistic"


def test_s2_hgb_is_deterministic_with_a_derived_seed_and_no_early_stopping() -> None:
    x, y = _rows(300, "binary")
    a = models.make_model("hgb", "binary", {"max_iter": 60}, seed=7, n_jobs=1).fit(x, y)
    b = models.make_model("hgb", "binary", {"max_iter": 60}, seed=7, n_jobs=1).fit(x, y)
    assert np.array_equal(a.predict_scores(x), b.predict_scores(x))
    assert a.estimator.early_stopping is False
    assert a.estimator.random_state == models.derive_seed(7, "hgb") != 7
    assert models.derive_seed(7, "hgb") == models.derive_seed(7, "hgb")
    assert models.derive_seed(7, "hgb") != models.derive_seed(8, "hgb")
    assert models.derive_seed(7, "hgb") != models.derive_seed(7, "xgboost")
    assert 0 <= models.derive_seed(2**32 - 1, "hgb") <= 2**31 - 1
    reg = models.make_model("hgb", "regression", {}, seed=1, n_jobs=1)
    assert type(models._estimator(reg)).__name__ == "HistGradientBoostingRegressor"


@pytest.mark.parametrize(
    ("task", "family"),
    [
        ("binary", "hgb"),
        ("binary", "logistic"),
        ("multiclass", "hgb"),
        ("multiclass", "logistic"),
        ("regression", "hgb"),
        ("regression", "ridge"),
    ],
)
def test_s2_candidates_fit_and_predict_the_score_form_the_metrics_need(task: str, family: str) -> None:
    x, y = _rows(240, task)
    k = 3 if task == "multiclass" else None
    model = models.make_model(family, task, {}, seed=1, n_jobs=1, n_classes=k)  # type: ignore[arg-type]
    model.fit(x[:180], y[:180])
    scores = model.predict_scores(x[180:])
    if task == "multiclass":
        assert scores.shape == (60, 3) and np.allclose(scores.sum(axis=1), 1.0)
    else:
        assert scores.shape == (60,)
    if task == "binary":
        assert ((scores >= 0) & (scores <= 1)).all()
    assert scores.dtype == np.float64 and np.isfinite(scores).all()
    value = metrics.compute(task, metrics.metric_names(task)[0], y[180:], scores, n_classes=k)  # type: ignore[arg-type]
    assert value is not None and math.isfinite(value)
    with pytest.raises(ValueError):  # the task of the call must be the model's task
        models.predict_scores(model, x, "regression" if task != "regression" else "binary")


def test_s2_booster_misuse_is_refused_before_anything_is_imported() -> None:
    with pytest.raises(ValueError):
        models.make_model("xgboost", "multiclass", {}, seed=1, n_jobs=1, n_classes=3)
    with pytest.raises(ValueError):
        models.make_model("ridge", "binary", {}, seed=1, n_jobs=1)
    with pytest.raises(ValueError, match="unknown parameters"):
        models.make_model("hgb", "binary", {"max_depth": 3}, seed=1, n_jobs=1)
    assert "xgboost" not in sys.modules and "lightgbm" not in sys.modules


def test_s2_search_space_names_and_concepts() -> None:
    assert set(models.SEARCH_SPACES) == {"hgb", "lightgbm", "xgboost", "logistic", "ridge"}
    for family, specs in models.SEARCH_SPACES.items():
        assert all(s.low < s.high and (not s.log or s.low > 0) for s in specs), family
    assert {s.name for s in models.SEARCH_SPACES["lightgbm"]} >= {
        "min_data_in_leaf",
        "bagging_fraction",
        "feature_fraction",
        "lambda_l2",
    }
    assert {s.name for s in models.SEARCH_SPACES["hgb"]} == {
        "learning_rate",
        "max_iter",
        "max_leaf_nodes",
        "min_samples_leaf",
        "l2_regularization",
    }
    for spec in models.SEARCH_SPACES["hgb"]:  # every searched hgb parameter is accepted
        assert spec.name in models._check_params("hgb", {spec.name: spec.low})
    low = {s.name: s.low for s in models.SEARCH_SPACES["hgb"]}
    high = {s.name: s.high for s in models.SEARCH_SPACES["hgb"]}
    x, y = _rows(150, "binary")
    for point in (low, high):
        typed = {
            k: (int(v) if next(s for s in models.SEARCH_SPACES["hgb"] if s.name == k).integer else v)
            for k, v in point.items()
        }
        models.make_model("hgb", "binary", typed, seed=1, n_jobs=1).fit(x, y)


# ------------------------------------------------------------------------------------ metric values

Y_BIN = np.array([1, 0, 1, 0])
S_BIN = np.array([0.9, 0.8, 0.7, 0.1])
Y_MC = np.array([0, 1, 2, 2])
P_MC = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6], [0.5, 0.3, 0.2]])
Y_REG = np.array([1.0, 2.0, 3.0, 4.0])
P_REG = np.array([1.0, 3.0, 2.0, 6.0])


@pytest.mark.parametrize(
    ("metric", "expected"),
    [
        ("average_precision", 0.5 + 0.5 * 2 / 3),
        ("roc_auc", 0.75),
        ("f1", 0.8),
        ("accuracy", 0.75),
        ("log_loss", -(math.log(0.9) + math.log(0.2) + math.log(0.7) + math.log(0.9)) / 4),
    ],
)
def test_s2_binary_metrics_equal_hand_computed_values(metric: str, expected: float) -> None:
    assert metrics.compute("binary", metric, Y_BIN, S_BIN) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("metric", "expected"),
    [
        ("macro_f1", (2 / 3 + 1.0 + 2 / 3) / 3),
        ("accuracy", 0.75),
        ("log_loss", -(math.log(0.7) + math.log(0.8) + math.log(0.6) + math.log(0.2)) / 4),
    ],
)
def test_s2_multiclass_metrics_equal_hand_computed_values(metric: str, expected: float) -> None:
    assert metrics.compute("multiclass", metric, Y_MC, P_MC, n_classes=3) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("metric", "expected"),
    [("mae", 1.0), ("rmse", math.sqrt(1.5)), ("r2", -0.2)],
)
def test_s2_regression_metrics_equal_hand_computed_values(metric: str, expected: float) -> None:
    assert metrics.compute("regression", metric, Y_REG, P_REG) == pytest.approx(expected)


def test_s2_metrics_come_from_the_named_libraries(monkeypatch: pytest.MonkeyPatch) -> None:
    from mlops_factory.evaluation import metrics as ev

    calls: list[str] = []

    def spy(name: str):  # type: ignore[no-untyped-def]
        real = getattr(ev, name)

        def wrapped(*args: Any, **kw: Any) -> Any:
            calls.append(name)
            return real(*args, **kw)

        return wrapped

    for name in ("average_precision", "macro_f1", "accuracy", "mae", "rmse"):
        monkeypatch.setattr(metrics.ev, name, spy(name))
    for task, scores, y, k in (
        ("binary", S_BIN, Y_BIN, None),
        ("multiclass", P_MC, Y_MC, 3),
        ("regression", P_REG, Y_REG, None),
    ):
        for metric in METRICS_BY_TASK[task]:
            metrics.compute(task, metric, y, scores, n_classes=k)  # type: ignore[arg-type]
    assert set(calls) == {
        "average_precision",
        "macro_f1",
        "accuracy",
        "mae",
        "rmse",
    }  # not roc_auc, f1, log_loss, r2


def test_s2_directions_and_the_allowed_metrics_per_task() -> None:
    lower = {
        m for task in METRICS_BY_TASK for m in METRICS_BY_TASK[task] if metrics.direction(m) == "minimize"
    }
    assert lower == {"log_loss", "mae", "rmse"}
    for task, names in METRICS_BY_TASK.items():
        assert metrics.metric_names(task) == names  # type: ignore[arg-type]
        for name in names:
            assert metrics.direction(name) == metric_direction(name)
    assert METRICS_BY_TASK["binary"][0] == "average_precision"
    assert METRICS_BY_TASK["multiclass"][0] == "macro_f1"
    assert METRICS_BY_TASK["regression"][0] == "mae"
    for task, bad in (
        ("regression", "f1"),
        ("binary", "macro_f1"),
        ("multiclass", "roc_auc"),
        ("binary", "mae"),
    ):
        with pytest.raises(QuickError) as exc:
            metrics.metric_fn(task, bad, n_classes=3)  # type: ignore[arg-type]
        assert exc.value.reason is Reason.metric_not_allowed and exc.value.exit_code == 1


def test_s2_compute_all_reports_every_allowed_metric() -> None:
    out = metrics.compute_all("binary", Y_BIN, S_BIN)
    assert tuple(out) == METRICS_BY_TASK["binary"] and all(v is not None for v in out.values())
    out_mc = metrics.compute_all("multiclass", Y_MC, P_MC, n_classes=3)
    assert tuple(out_mc) == METRICS_BY_TASK["multiclass"]


def test_s2_minority_counts() -> None:
    assert metrics.minority_count("binary", np.array([1, 0, 0, 0, 0])) == 1
    assert metrics.minority_count("binary", np.array([1, 1, 1, 1, 1])) == 0
    assert metrics.minority_count("multiclass", np.array([0, 0, 1, 1, 1, 2, 2]), n_classes=3) == 2
    assert metrics.minority_count("multiclass", np.array([0, 0, 1, 1]), n_classes=3) == 0
    assert metrics.minority_count("regression", Y_REG) is None


# ------------------------------------------------------------------------------------ the CI method


def test_s2_the_interval_method_follows_the_split_kind() -> None:
    assert metrics.interval_method("group") == "cluster_bootstrap"
    assert metrics.interval_method("time") == "block_bootstrap"
    assert metrics.interval_method("stratified") == "paired_bootstrap"
    assert metrics.interval_method("random") == "paired_bootstrap"
    groups = np.repeat(np.arange(20), 5)
    assert isinstance(metrics.sampler_for("group", 100, groups=groups), bs.ClusterSampler)
    time_sampler = metrics.sampler_for("time", 100, time_order=np.arange(100))
    assert isinstance(time_sampler, bs.MovingBlockSampler) and time_sampler.block_length == 10
    ceil_sqrt_50 = metrics.sampler_for("time", 50, time_order=np.arange(50))
    assert ceil_sqrt_50.block_length == 8  # type: ignore[attr-defined]
    assert isinstance(metrics.sampler_for("stratified", 100), bs.RowSampler)
    assert isinstance(metrics.sampler_for("random", 100), bs.RowSampler)
    with pytest.raises(ValueError):
        metrics.sampler_for("group", 100)  # clusters are needed


def test_s2_the_cluster_sampler_draws_whole_groups_and_the_block_sampler_draws_runs() -> None:
    sizes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 3
    groups = np.repeat(np.arange(len(sizes)), sizes)
    sampler = metrics.sampler_for("group", len(groups), groups=groups)
    rng = np.random.default_rng(0)
    for _ in range(20):
        idx = sampler.draw(rng)
        per_group = np.bincount(groups[idx], minlength=len(sizes))
        assert (per_group % np.array(sizes) == 0).all()  # a group is in a resample whole, any number of times
    blocks = metrics.sampler_for("time", 100, time_order=np.arange(100))
    idx = blocks.draw(rng)
    assert len(idx) == 100
    steps = np.diff(idx)
    assert (steps == 1).sum() >= 80  # consecutive runs, not independent rows
    rows = metrics.sampler_for("stratified", 100)
    assert (np.diff(rows.draw(rng)) == 1).sum() < 20


def _binary_sample(n: int = 200, seed: int = 0, signal: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.4).astype(int)
    return y, np.clip(0.5 + signal * (y - 0.5) * 0.3 + rng.normal(0, 0.25, n), 0.01, 0.99)


@pytest.mark.parametrize(
    ("strategy", "method"),
    [
        ("stratified", "paired_bootstrap"),
        ("random", "paired_bootstrap"),
        ("time", "block_bootstrap"),
        ("group", "cluster_bootstrap"),
    ],
)
def test_s2_the_interval_uses_the_method_of_the_split(strategy: str, method: str) -> None:
    y, s = _binary_sample()
    groups = np.arange(len(y)) // 4
    iv = metrics.interval(
        "binary",
        "average_precision",
        y,
        s,
        strategy=strategy,
        seed=3,
        groups=groups,  # type: ignore[arg-type]
        time_order=np.arange(len(y)),
    )
    assert iv.method == method and iv.n_boot == 1000 and not iv.undefined
    assert iv.lo is not None and iv.hi is not None and iv.value is not None
    assert iv.lo <= iv.value <= iv.hi
    assert iv.value == pytest.approx(metrics.compute("binary", "average_precision", y, s))
    kw: dict[str, Any] = {"groups": groups, "time_order": np.arange(len(y))}
    again = metrics.interval("binary", "average_precision", y, s, strategy=strategy, seed=3, **kw)
    assert again == iv  # a fixed seed gives the same interval
    other = metrics.interval("binary", "average_precision", y, s, strategy=strategy, seed=4, **kw)
    assert (other.lo, other.hi) != (iv.lo, iv.hi)


def test_s2_a_grouped_interval_is_wider_than_a_row_interval_when_groups_matter() -> None:
    rng = np.random.default_rng(5)
    group_effect = np.repeat(rng.normal(0, 1.0, 50), 6)  # rows in a group move together, so do their outcomes
    y = (rng.random(300) < 1 / (1 + np.exp(-2.0 * group_effect))).astype(int)
    s = 1 / (1 + np.exp(-(group_effect + rng.normal(0, 0.5, 300))))
    groups = np.repeat(np.arange(50), 6)
    rows = metrics.interval("binary", "roc_auc", y, s, strategy="stratified", seed=1)
    clusters = metrics.interval("binary", "roc_auc", y, s, strategy="group", seed=1, groups=groups)
    assert rows.lo is not None and rows.hi is not None and clusters.lo is not None and clusters.hi is not None
    assert (clusters.hi - clusters.lo) > (rows.hi - rows.lo)


# ------------------------------------------------------------------------------- verdict and pairs


@pytest.mark.parametrize(
    ("interval", "way", "n", "minority", "expected"),
    [
        ((0.1, 0.3), "maximize", 100, 20, "better"),
        ((-0.3, -0.1), "maximize", 100, 20, "worse"),
        ((-0.3, -0.1), "minimize", 100, 20, "better"),
        ((0.1, 0.3), "minimize", 100, 20, "worse"),
        ((-0.1, 0.3), "maximize", 100, 20, "no_detectable_difference"),
        ((-0.1, 0.3), "minimize", 100, 20, "no_detectable_difference"),
        ((0.0, 0.3), "maximize", 100, 20, "no_detectable_difference"),  # touching zero contains it
        ((-0.3, 0.0), "minimize", 100, 20, "no_detectable_difference"),
        ((0.1, 0.3), "maximize", 29, 20, "inconclusive"),  # fewer than 30 test rows
        ((0.1, 0.3), "maximize", 30, 20, "better"),
        ((0.1, 0.3), "maximize", 100, 4, "inconclusive"),  # fewer than 5 minority rows
        ((0.1, 0.3), "maximize", 100, 5, "better"),
        ((0.1, 0.3), "maximize", 100, None, "better"),  # regression has no minority
        ((None, None), "maximize", 100, 20, "inconclusive"),  # an undefined interval
        ((0.1, None), "maximize", 100, 20, "inconclusive"),
        ((float("nan"), 0.3), "maximize", 100, 20, "inconclusive"),
        ((None, None), "minimize", 29, 3, "inconclusive"),
    ],
)
def test_s2_the_verdict_matrix(
    interval: tuple[Any, Any], way: str, n: int, minority: int | None, expected: str
) -> None:
    assert metrics.verdict(interval, way, n, minority) == expected  # type: ignore[arg-type]


def test_s2_the_verdict_words_never_say_pass_or_fail() -> None:
    words = {"better", "worse", "no_detectable_difference", "inconclusive"}
    seen = {
        metrics.verdict(i, w, 100, 20)
        for i in ((0.1, 0.2), (-0.2, -0.1), (-0.1, 0.1), (None, None))
        for w in ("maximize", "minimize")
    }
    assert seen == words
    assert not any(bad in word for word in words for bad in ("pass", "fail", "deploy", "cause"))


def test_s2_paired_difference_is_final_minus_baseline_with_the_sign_of_the_direction() -> None:
    rng = np.random.default_rng(1)
    y = rng.normal(0, 3, 200)
    good = y + rng.normal(0, 0.5, 200)
    bad = y + rng.normal(0, 3.0, 200)
    kw: dict[str, Any] = {"strategy": "random", "seed": 2}
    mae_good = metrics.compute("regression", "mae", y, good)
    mae_bad = metrics.compute("regression", "mae", y, bad)
    assert mae_good is not None and mae_bad is not None
    better = metrics.paired_difference("regression", "mae", y, good, bad, baseline="dummy", **kw)
    assert better.baseline == "dummy" and better.verdict == "better"  # lower MAE is better
    assert better.diff == pytest.approx(mae_good - mae_bad) and better.diff is not None and better.diff < 0
    assert better.lo is not None and better.hi is not None and better.lo < better.diff < better.hi < 0
    worse = metrics.paired_difference("regression", "mae", y, bad, good, baseline="linear", **kw)
    assert (
        worse.verdict == "worse"
        and worse.diff == pytest.approx(mae_bad - mae_good)
        and worse.diff is not None
        and worse.diff > 0
    )
    assert worse.lo is not None and worse.lo > 0
    # a maximised metric: the informative score beats a constant one
    yb, sb = _binary_sample(300, seed=4, signal=2.5)
    ap = metrics.paired_difference(
        "binary", "average_precision", yb, sb, np.full(300, yb.mean()), baseline="dummy", **kw
    )
    assert ap.verdict == "better" and ap.diff is not None and ap.diff > 0 and ap.lo is not None and ap.lo > 0
    ll = metrics.paired_difference("binary", "log_loss", yb, sb, np.full(300, 0.5), baseline="dummy", **kw)
    assert ll.diff is not None and ll.diff < 0 and ll.verdict == "better"  # lower log loss is better
    same = metrics.paired_difference("binary", "average_precision", yb, sb, sb, baseline="linear", **kw)
    assert (
        same.diff == 0.0 and same.lo == 0.0 and same.hi == 0.0 and same.verdict == "no_detectable_difference"
    )


def test_s2_paired_difference_uses_the_methods_of_the_split() -> None:
    yb, sb = _binary_sample(300, seed=4, signal=2.5)
    base = np.full(300, yb.mean())
    groups = np.arange(300) // 3
    for strategy in ("group", "time", "stratified"):
        pair = metrics.paired_difference(
            "binary",
            "roc_auc",
            yb,
            sb,
            base + np.linspace(0, 1e-3, 300),
            baseline="dummy",
            strategy=strategy,
            seed=1,
            groups=groups,  # type: ignore[arg-type]
            time_order=np.arange(300),
        )
        assert pair.verdict in {"better", "no_detectable_difference"} and pair.lo is not None


def test_s2_a_small_or_thin_test_set_is_inconclusive() -> None:
    y, s = _binary_sample(200, seed=2, signal=3.0)
    base = np.full(200, y.mean())
    big = metrics.paired_difference(
        "binary", "average_precision", y, s, base, baseline="dummy", strategy="stratified", seed=1
    )
    assert big.verdict == "better"
    small = metrics.paired_difference(
        "binary",
        "average_precision",
        y[:29],
        s[:29],
        base[:29],
        baseline="dummy",
        strategy="stratified",
        seed=1,
    )
    assert small.verdict == "inconclusive"
    thin_y = np.zeros(200, dtype=int)
    thin_y[:3] = 1
    thin = metrics.paired_difference(
        "binary", "average_precision", thin_y, s, base, baseline="dummy", strategy="stratified", seed=1
    )
    assert thin.verdict == "inconclusive"  # three minority rows
    assert thin.lo is None and thin.hi is None  # and more than 1% of the resamples have no positive


# =========================================================================================== A03-S3


def test_s3_a_single_class_or_class_missing_sample_has_no_value() -> None:
    ones, scores = np.ones(10, dtype=int), np.linspace(0.1, 0.9, 10)
    for metric in ("average_precision", "roc_auc", "log_loss"):  # these need both classes
        assert metrics.compute("binary", metric, ones, scores) is None, metric
    assert metrics.compute("binary", "accuracy", ones, scores) == pytest.approx(0.5)  # always defined
    assert metrics.compute("binary", "f1", ones, scores) is not None  # a positive exists
    only_01 = np.array([0, 1, 0, 1, 0, 1])
    proba = np.full((6, 3), 1 / 3)
    for metric in ("macro_f1", "log_loss"):
        assert metrics.compute("multiclass", metric, only_01, proba, n_classes=3) is None, metric
    assert metrics.compute("multiclass", "accuracy", only_01, proba, n_classes=3) is not None
    assert (
        metrics.compute("regression", "r2", np.full(5, 2.0), np.arange(5.0)) is None
    )  # no variance to explain
    assert metrics.compute("regression", "mae", np.full(5, 2.0), np.arange(5.0)) is not None  # still defined
    bad = np.array([0.1, np.nan, 0.5, 0.7])
    for metric in METRICS_BY_TASK["binary"]:
        assert metrics.compute("binary", metric, np.array([0, 1, 0, 1]), bad) is None, metric
    assert metrics.compute("regression", "mae", np.array([1.0, 2.0]), np.array([1.0, np.nan])) is None


def test_s3_the_interval_of_an_undefined_sample_has_no_bounds() -> None:
    iv = metrics.interval(
        "binary", "roc_auc", np.ones(60, dtype=int), np.linspace(0, 1, 60), strategy="stratified", seed=1
    )
    assert iv.undefined and iv.value is None and iv.lo is None and iv.hi is None
    thin = np.zeros(300, dtype=int)
    thin[:3] = 1
    s = np.random.default_rng(0).random(300)
    iv2 = metrics.interval("binary", "average_precision", thin, s, strategy="stratified", seed=1)
    assert iv2.value is not None and iv2.undefined and iv2.lo is None  # >1% of the resamples lack a positive
    assert metrics.verdict((iv2.lo, iv2.hi), "maximize", 300, 3) == "inconclusive"
    const = metrics.interval("regression", "r2", np.full(60, 3.0), np.arange(60.0), strategy="random", seed=1)
    assert const.undefined and const.value is None


def test_s3_macro_f1_gets_n_classes(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, float]] = []
    real = metrics.ev.macro_f1

    def spy(y_true: np.ndarray, y_pred: np.ndarray, /, **params: float) -> float | None:
        seen.append(dict(params))
        return real(y_true, y_pred, **params)

    monkeypatch.setattr(metrics.ev, "macro_f1", spy)
    metrics.compute("multiclass", "macro_f1", Y_MC, P_MC, n_classes=3)
    assert seen == [{"n_classes": 3}]
    # a resample that lacks a class cannot shrink the mean: no value instead of a mean over two classes
    lacking = np.array([0, 0, 1, 1])
    assert metrics.compute("multiclass", "macro_f1", lacking, P_MC, n_classes=3) is None
    with pytest.raises(ValueError):
        metrics.metric_fn("multiclass", "macro_f1")  # n_classes is required


def test_s3_the_multiclass_interval_counts_a_missing_class_as_undefined() -> None:
    rng = np.random.default_rng(3)
    y = np.array([0] * 30 + [1] * 30 + [2] * 3)  # a class with 3 rows is often missing from a resample
    proba = rng.dirichlet(np.ones(3), size=len(y))
    iv = metrics.interval("multiclass", "macro_f1", y, proba, strategy="stratified", seed=1, n_classes=3)
    assert iv.undefined and iv.lo is None
    healthy = np.array([0] * 40 + [1] * 40 + [2] * 40)
    p2 = rng.dirichlet(np.ones(3), size=len(healthy))
    ok = metrics.interval("multiclass", "macro_f1", healthy, p2, strategy="stratified", seed=1, n_classes=3)
    assert not ok.undefined and ok.lo is not None


def test_s3_available_boosters_never_raises_in_the_pytest_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(boosters.DISABLE_ENV, raising=False)
    status = boosters.available_boosters()  # the tripwire turns the import into an ImportError
    assert isinstance(status, boosters.BoosterStatus)
    if "xgboost" not in sys.modules and "lightgbm" not in sys.modules:
        assert not status.available and status.families == () and status.reason == "import_failed"
        assert status.unavailable_families == ("lightgbm", "xgboost")
        warned = status.warnings()
        assert [w.code for w in warned] == [WarningCode.booster_unavailable] * 2
        assert [w.detail for w in warned] == ["lightgbm import_failed", "xgboost import_failed"]
        assert "xgboost" not in sys.modules and "lightgbm" not in sys.modules  # nothing slipped in


def test_s3_the_environment_switch_disables_the_boosters_without_importing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(boosters.DISABLE_ENV, "1")
    status = boosters.available_boosters()
    assert not status.available and status.reason == "disabled" and status.families == ()
    assert [w.detail for w in status.warnings()] == ["lightgbm disabled", "xgboost disabled"]
    monkeypatch.setenv(boosters.DISABLE_ENV, "0")  # only "1" disables
    assert boosters.available_boosters().reason != "disabled"


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (ImportError("no module"), "import_failed"),
        (RuntimeError("anything"), "import_failed"),
        (
            OSError("Library not loaded: libomp.dylib"),
            "import_failed",
        ),  # unclassified here: tabular classifies
    ],
)
def test_s3_any_failure_while_checking_becomes_a_reason_code(
    monkeypatch: pytest.MonkeyPatch, error: Exception, reason: str
) -> None:
    monkeypatch.delenv(boosters.DISABLE_ENV, raising=False)

    def broken(_name: str) -> Any:
        raise error

    monkeypatch.setattr(boosters, "importlib", types.SimpleNamespace(import_module=broken))
    status = boosters.available_boosters()
    assert not status.available and status.reason == reason
    assert "no module" not in _all_text(status)  # the library text is never kept


def test_s3_tabular_reason_codes_pass_through(monkeypatch: pytest.MonkeyPatch) -> None:
    class Fake:
        @staticmethod
        def ensure_safe_process() -> None:
            raise _Coded("libomp_missing")

        @staticmethod
        def booster_versions() -> dict[str, str]:
            return {}

    monkeypatch.delenv(boosters.DISABLE_ENV, raising=False)
    monkeypatch.setattr(boosters, "importlib", types.SimpleNamespace(import_module=lambda _n: Fake))
    status = boosters.available_boosters()
    assert status.reason == "libomp_missing" and not status.available
    monkeypatch.setattr(Fake, "ensure_safe_process", staticmethod(lambda: None))
    assert boosters.available_boosters().reason == "import_failed"  # no versions: not usable


class _Coded(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__("text that must not be kept")
        self.reason = reason


def test_s3_the_booster_status_lists_what_is_available() -> None:
    ok = boosters.BoosterStatus(True, boosters.BOOSTER_FAMILIES, None, {"xgboost": "3", "lightgbm": "4"})
    assert ok.unavailable_families == () and ok.warnings() == ()
    assert models.available_families("binary", ok.available) == ("hgb", "logistic", "lightgbm", "xgboost")


def test_s3_models_are_saved_with_skops_and_without_pickle(tmp_path: Path) -> None:
    x, y = _rows(150, "binary")
    for family in ("logistic", "hgb"):
        model = models.make_model(family, "binary", {}, seed=1, n_jobs=1).fit(x, y)
        path, digest = models.save_model(model, tmp_path, f"m_{family}")
        assert path.suffix == ".skops" and digest == "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        assert not path.read_bytes().startswith((b"\x80", b"\x89"))  # a zip archive, not a pickle stream
        loaded = models.load_model(path, family=family, task="binary", expected_digest=digest)
        assert np.array_equal(loaded.predict_scores(x), model.predict_scores(x))
        with pytest.raises(QuickError) as exc:
            models.load_model(path, family=family, task="binary", expected_digest="sha256:" + "1" * 64)
        assert exc.value.reason is Reason.run_corrupt
    dummy = models.make_baseline("dummy", "multiclass", seed=1, n_classes=3).fit(
        np.zeros((9, 1)), np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    )
    path, digest = models.save_model(dummy, tmp_path, "dummy")
    again = models.load_model(path, family="dummy", task="multiclass", n_classes=3, expected_digest=digest)
    assert np.allclose(again.predict_scores(np.zeros((2, 1))), 1 / 3)
    unfitted = models.make_model("hgb", "binary", {}, seed=1, n_jobs=1)
    with pytest.raises(ValueError):
        models.save_model(unfitted, tmp_path, "x")


def test_s3_product_code_keeps_to_the_repository_rules() -> None:
    root = Path(__file__).resolve().parents[2] / "src" / "mlops_factory" / "quick"
    for name in ("features", "models", "metrics", "boosters"):
        text = (root / f"{name}.py").read_text(encoding="utf-8")
        assert not re.search(
            r"^\s*(import|from)\s+(pickle|joblib|mlops_factory\.testing|mlops_factory\.harness)\b", text, re.M
        ), name
        assert not re.search(r"^\s*import skops", text, re.M), (
            name
        )  # skops comes through mlops_factory.skops_io
        assert not re.search(r"^\s*from skops", text, re.M), name
    booster_text = (root / "boosters.py").read_text(encoding="utf-8")
    # nothing heavy is imported at module level (the import is inside `available_boosters`)
    assert not re.search(r"^(import|from)\s+\S*(tabular|xgboost|lightgbm|torch)", booster_text, re.M)


# ====================================================================== self-check of the tests above


def test_selfcheck_the_train_only_canary_fails_on_a_fit_over_all_rows() -> None:
    frame = _frame()
    plan = features.build_feature_plan(_roles(frame), frame, for_linear=True)  # a weak fit: every row
    weak, _ = features.fit_transform(plan, frame)
    pos = list(frame.columns).index("num_a")
    assert _stats(weak, "mean")[f"p{pos}_value"] > 1e3  # the check `< 1e3` of the real test would fail
    assert _stats(weak, "median")[f"p{pos}_value"] != float(_split(frame)[0]["num_a"].median())
    stamp = next(c for c in weak.plan.columns if c.position == list(frame.columns).index("stamp"))
    train, _, _ = _split(frame)
    assert stamp.base_ns != int(pd.Timestamp(train["stamp"].min()).value)
    seen = {str(v) for levels in weak._transformer.named_transformers_["oh"].categories_ for v in levels}
    assert any(CANARY_NEW in v for v in seen)


def test_selfcheck_the_name_canary_would_catch_value_bearing_names() -> None:
    frame = _frame()
    train, _, _ = _split(frame)
    levels = sorted(train["cat_low"].unique())
    weak_names = tuple(f"cat_low={v}" for v in levels)  # the `col=value` form the design forbids
    assert CANARY_CAT in _all_text(weak_names)
    assert not all(re.fullmatch(r"f\d{4}", n) for n in weak_names)


def test_selfcheck_the_verdict_matrix_is_direction_sensitive() -> None:
    assert metrics.verdict((0.1, 0.3), "maximize", 100, 20) != metrics.verdict(
        (0.1, 0.3), "minimize", 100, 20
    )
    assert metrics.verdict((-0.3, -0.1), "minimize", 100, 20) != metrics.verdict(
        (-0.3, -0.1), "maximize", 100, 20
    )


# =========================================================================== review fixes (A03-fix)
#
# Each test below came from a reproduced defect of the independent review of A03: the time-split interval
# collapsing on tied timestamps, the undefined rule of accuracy and f1, feature numbers that did not map to
# their source columns, an under-counted memory estimate, an unclamped n_jobs, time-of-day text read as a
# date, transformer leaks, a scaler overflow, a swallowed SystemExit, and labels whose class count was
# guessed. They fail on the code before the fix.


def _noise_pair(n: int = 300, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    return y, rng.random(n), rng.random(n)  # two scores that carry no signal about y


def test_fix1_tied_timestamps_do_not_collapse_the_time_interval() -> None:
    y, s, _ = _noise_pair()
    day = np.repeat(np.arange(10), 30)  # ten days, thirty rows each: real timestamps tie
    by_rank = metrics.interval(
        "binary", "average_precision", y, s, strategy="time", seed=1, time_order=np.arange(len(y))
    )
    by_day = metrics.interval("binary", "average_precision", y, s, strategy="time", seed=1, time_order=day)
    assert by_day.lo is not None and by_day.hi is not None and by_day.hi > by_day.lo  # not zero width
    assert (by_day.lo, by_day.hi) == (by_rank.lo, by_rank.hi)  # a unit is one row: same as row order
    assert by_day.hi - by_day.lo > 0.02  # and of the width of noise on 300 rows


def test_fix1_tied_keys_on_shuffled_rows_equal_the_sorted_rows() -> None:
    y, s, _ = _noise_pair(seed=3)
    day = np.repeat(np.arange(10), 30)
    perm = np.random.default_rng(7).permutation(len(y))
    shuffled = metrics.interval(
        "binary", "average_precision", y[perm], s[perm], strategy="time", seed=2, time_order=day[perm]
    )
    order = np.argsort(day[perm], kind="stable")
    sorted_rows = metrics.interval(
        "binary",
        "average_precision",
        y[perm][order],
        s[perm][order],
        strategy="time",
        seed=2,
        time_order=np.arange(len(y)),
    )
    assert shuffled.lo == pytest.approx(sorted_rows.lo) and shuffled.hi == pytest.approx(sorted_rows.hi)
    assert shuffled.value == pytest.approx(sorted_rows.value)


def test_fix1_the_sampler_unit_is_one_row_and_blocks_follow_time() -> None:
    day = np.repeat(np.arange(10), 10)
    sampler = metrics.sampler_for("time", 100, time_order=day)
    assert isinstance(sampler, bs.MovingBlockSampler)
    assert sampler.n_units == 100 and sampler.block_length == 10  # not 10 units of 10 rows
    reverse = metrics.sampler_for("time", 100, time_order=-np.arange(100))  # rows in descending time
    idx = reverse.draw(np.random.default_rng(0))
    assert (np.diff(idx) == -1).sum() >= 80  # a block is consecutive in TIME order, whatever the row order


def test_fix1_noise_does_not_give_a_verdict_of_better_on_tied_timestamps() -> None:
    y, s, base = _noise_pair(seed=5)
    day = np.repeat(np.arange(10), 30)
    out = metrics.paired_difference(
        "binary",
        "average_precision",
        y,
        s,
        base,
        baseline="dummy",
        strategy="time",
        seed=1,
        time_order=day,
    )
    assert out.lo is not None and out.hi is not None and out.lo < out.hi
    assert out.verdict == "no_detectable_difference"  # two noise scores: the interval holds 0


def test_fix1_a_datetime_key_works_and_a_missing_one_is_refused() -> None:
    y, s, base = _noise_pair(120, seed=2)
    stamps = np.datetime64("2024-01-01") + np.repeat(np.arange(12), 10).astype("timedelta64[D]")
    ok = metrics.interval("binary", "roc_auc", y, s, strategy="time", seed=1, time_order=stamps)
    assert ok.lo is not None and ok.hi is not None and ok.hi > ok.lo
    calls: list[Any] = [
        lambda: metrics.sampler_for("time", 120),
        lambda: metrics.interval("binary", "roc_auc", y, s, strategy="time", seed=1),
        lambda: metrics.paired_difference(
            "binary", "roc_auc", y, s, base, baseline="dummy", strategy="time", seed=1
        ),
        lambda: metrics.paired_differences(
            "binary", "roc_auc", y, s, {"dummy": base}, strategy="time", seed=1
        ),
        lambda: metrics.sampler_for("time", 120, time_order=np.arange(119)),  # not aligned with the rows
        lambda: metrics.sampler_for("time", 120, time_order=np.full(120, np.nan)),  # no missing key
    ]
    for call in calls:
        with pytest.raises(QuickError) as exc:
            call()
        assert exc.value.reason is Reason.internal_error


def test_fix2_accuracy_and_f1_are_defined_where_they_have_a_value() -> None:
    ones, scores = np.ones(10, dtype=int), np.linspace(0.1, 0.9, 10)
    assert metrics.compute("binary", "accuracy", ones, scores) == pytest.approx(0.5)  # one class: defined
    assert metrics.compute("binary", "f1", ones, scores) is not None  # a positive exists
    zeros = np.zeros(10, dtype=int)
    assert metrics.compute("binary", "accuracy", zeros, scores) == pytest.approx(0.5)
    assert metrics.compute("binary", "f1", zeros, scores) is None  # no positive in the truth: not 0
    for metric in ("average_precision", "roc_auc", "log_loss"):  # these need both classes
        assert metrics.compute("binary", metric, ones, scores) is None
        assert metrics.compute("binary", metric, zeros, scores) is None
    only_01 = np.array([0, 1, 0, 1, 0, 1])
    proba = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]] * 3)
    assert metrics.compute("multiclass", "accuracy", only_01, proba, n_classes=3) == pytest.approx(1.0)
    for metric in ("macro_f1", "log_loss"):  # these need every class
        assert metrics.compute("multiclass", metric, only_01, proba, n_classes=3) is None
    for task, metric in (("binary", "accuracy"), ("multiclass", "accuracy"), ("binary", "f1")):
        empty = np.zeros((0, 3)) if task == "multiclass" else np.zeros(0)
        assert metrics.compute(task, metric, np.zeros(0, dtype=int), empty, n_classes=3) is None  # type: ignore[arg-type]


def test_fix2_the_interval_of_accuracy_survives_resamples_that_lack_a_class() -> None:
    y = np.zeros(300, dtype=int)
    y[:3] = 1  # a resample often has no positive
    s = np.random.default_rng(0).random(300)
    accuracy = metrics.interval("binary", "accuracy", y, s, strategy="stratified", seed=1)
    assert not accuracy.undefined and accuracy.lo is not None and accuracy.hi is not None
    f1 = metrics.interval("binary", "f1", y, s, strategy="stratified", seed=1)
    assert f1.undefined and f1.lo is None  # more than 1% of the resamples have no positive row
    ap = metrics.interval("binary", "average_precision", y, s, strategy="stratified", seed=1)
    assert ap.undefined and ap.lo is None
    assert metrics.verdict((f1.lo, f1.hi), "maximize", 300, 3) == "inconclusive"


def _probe_frame(n: int = 160, seed: int = 0) -> pd.DataFrame:
    """Every treatment, in an order that interleaves them: the old output order was grouped by treatment."""
    rng = np.random.default_rng(seed)
    levels = np.array([f"{CANARY_CAT}_L{i}" for i in range(4)], dtype=object)
    high = np.array([f"{CANARY_CAT}_Z{i:02d}" for i in range(25)], dtype=object)
    stamps = pd.Series(pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 24 * 700, n), unit="h"))
    stamps[rng.random(n) < 0.1] = pd.NaT
    onehot = rng.choice(levels, n).astype(object)
    onehot[rng.random(n) < 0.1] = None
    num = rng.normal(size=n)
    num[rng.random(n) < 0.2] = np.nan
    return pd.DataFrame(
        {
            "target": rng.integers(0, 2, n),
            "num_flag": num,
            "onehot_nan": onehot,
            "stamp": stamps,
            "plain": rng.normal(size=n),
            "ordinal": rng.choice(high, n).astype(object),
            "flag": rng.random(n) < 0.5,
            "num_flag2": np.where(rng.random(n) < 0.3, np.nan, rng.normal(size=n)),
            "int_low": rng.integers(0, 4, n),
        }
    )


def _perturb(frame: pd.DataFrame, column: str, seed: int) -> pd.DataFrame:
    """Replace one source column by different content of the same kind (known levels, new missing cells)."""
    rng = np.random.default_rng(seed)
    out = frame.copy()
    n = len(out)
    source = out[column]
    if column in ("num_flag", "num_flag2"):
        values = rng.normal(5, 3, n)
        values[rng.random(n) < 0.5] = np.nan
        out[column] = values
    elif column == "plain":
        out[column] = rng.normal(9, 3, n)
    elif column == "flag":
        out[column] = ~source
    elif column == "stamp":
        values = pd.Series(
            pd.Timestamp("2000-01-01") + pd.to_timedelta(rng.integers(0, 24 * 9000, n), unit="h")
        )
        values[rng.random(n) < 0.5] = pd.NaT
        out[column] = values
    elif column == "int_low":
        out[column] = (source + rng.integers(1, 4, n)) % 4
    else:  # a category: another draw among the same values (and missing)
        pool = [*pd.unique(source.dropna()).tolist(), None]
        out[column] = pd.Series([pool[i] for i in rng.integers(0, len(pool), n)], dtype=object)
    return out


def test_fix3_each_source_columns_features_are_contiguous_and_equal_the_mapping() -> None:
    frame = _probe_frame()
    plan = features.build_feature_plan(_roles(frame), frame, for_linear=False)
    fitted, matrix = features.fit_transform(plan, frame)
    assert [m.treatment for m in fitted.mapping] == [
        "numeric",
        "categorical_onehot",
        "datetime",
        "numeric",
        "categorical_ordinal",
        "boolean",
        "numeric",
        "categorical_onehot",
    ]
    assert fitted.mapping[0].n_features == 2 and fitted.mapping[1].n_features == 5  # flag; four levels + NaN
    assert fitted.mapping[2].n_features >= 6  # six parts and a missing flag
    base = features.transform(fitted, frame)
    assert np.array_equal(base, matrix)
    cursor = 0
    covered: set[int] = set()
    for entry in fitted.mapping:
        expected = set(range(cursor, cursor + entry.n_features))
        cursor += entry.n_features
        changed: set[int] = set()
        for seed in range(3):
            moved = features.transform(fitted, _perturb(frame, entry.source.name, seed))
            changed |= {int(j) for j in np.flatnonzero((moved != base).any(axis=0))}
        assert changed, entry.source.name  # the probe does reach the features
        assert changed == expected, entry.source.name  # exactly its contiguous range, no other column
        assert not covered & changed
        covered |= changed
    assert cursor == fitted.n_features and covered == set(range(fitted.n_features))


def test_fix3_the_order_survives_a_save_and_a_load_and_a_linear_plan(tmp_path: Path) -> None:
    frame = _probe_frame(seed=2)
    for linear in (False, True):
        plan = features.build_feature_plan(_roles(frame), frame, for_linear=linear)
        fitted, matrix = features.fit_transform(plan, frame)
        digest = features.save_features(fitted, tmp_path / f"f{linear}.skops")
        loaded = features.load_features(tmp_path / f"f{linear}.skops", expected_digest=digest)
        assert np.array_equal(features.transform(loaded, frame), matrix)
        first = fitted.mapping[0]
        assert first.source.name == "num_flag" and first.n_features == 2
        # the first source column's flag is its second feature: it is 1 exactly where the value is missing
        assert np.array_equal(matrix[:, 1], frame["num_flag"].isna().to_numpy().astype(float))


def test_fix4_the_expanded_estimate_counts_the_peak_factor() -> None:
    assert features.EXPANSION_PEAK_FACTOR == 4
    lite = limits_for("lite")
    cells = lite.expanded_matrix_budget_bytes // 8  # the old (matrix only) limit
    features.check_expanded_size(cells // 4, 1, lite)
    with pytest.raises(QuickError) as exc:
        features.check_expanded_size(cells, 1, lite)  # the old limit is now refused
    assert exc.value.reason is Reason.too_large_for_profile
    assert exc.value.detail["estimated_mib"] >= 4 * (cells * 8 // 1024**2) - 4
    # the reviewer's repro: 350k rows x 143 features is far over the lite budget
    with pytest.raises(QuickError):
        features.check_expanded_size(350_000, 143, lite)


def test_fix4_fit_transform_checks_the_factor_up_front(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _frame()
    train, _, _ = _split(frame)
    plan = features.build_feature_plan(_roles(frame), train, for_linear=False)
    matrix_bytes = len(train) * plan.expected_n_features * 8
    # a profile whose budget holds the bare matrix twice over, but not four times
    budget_gib = matrix_bytes * 2 / 0.35 / 1024**3
    limits = dataclasses.replace(limits_for("lite"), rss_target_gib=budget_gib)
    assert limits.expanded_matrix_budget_bytes >= matrix_bytes  # the old rule would accept it

    def must_not_run(*_a: object, **_k: object) -> None:
        raise AssertionError("the matrix was built before the size check")

    monkeypatch.setattr(features, "_prepare", must_not_run)
    with pytest.raises(QuickError) as exc:
        features.fit_transform(plan, train, limits=limits)
    assert exc.value.reason is Reason.too_large_for_profile


@pytest.mark.parametrize("family", ["dummy", "logistic", "hgb"])
def test_fix5_n_jobs_is_clamped_to_the_profile_for_every_family(
    family: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cap = limits_for("lite").cpu_threads
    model = models.make_model(family, "binary", {}, seed=1, n_jobs=64, profile="lite")
    assert model.n_jobs == cap < 64
    seen: list[int] = []
    real = models.thread_limits

    def spy(n_jobs: int):  # type: ignore[no-untyped-def]
        seen.append(n_jobs)
        return real(n_jobs)

    monkeypatch.setattr(models, "thread_limits", spy)
    x, y = _rows(80, "binary")
    model.fit(x, y)
    model.predict_scores(x)
    assert seen and set(seen) == {cap}
    assert models.make_model("ridge", "regression", {}, seed=1, n_jobs=0).n_jobs == 1  # never below 1
    big = limits_for("extended").cpu_threads
    assert models.make_model("hgb", "binary", {}, 1, 64, profile="extended").n_jobs == big
    assert models.make_baseline("linear", "binary", seed=1, n_jobs=64).n_jobs == cap
    with pytest.raises(QuickError) as unknown:
        models.make_model("hgb", "binary", {}, 1, 4, profile="nonexistent")
    assert unknown.value.reason is Reason.invalid_argument


def test_fix5_load_model_clamps_n_jobs_too(tmp_path: Path) -> None:
    x, y = _rows(80, "binary")
    model = models.make_model("logistic", "binary", {}, seed=1, n_jobs=1).fit(x, y)
    path, _ = models.save_model(model, tmp_path, "m")
    loaded = models.load_model(path, family="logistic", task="binary", n_jobs=64)
    assert loaded.n_jobs == limits_for("lite").cpu_threads


@pytest.mark.parametrize("cell", ["10:30", "23:59:59", "9:05"])
def test_fix6_a_time_of_day_is_not_a_date(cell: str) -> None:
    series = pd.Series([cell] * 40, dtype=object)
    assert features._looks_like_datetime(series) is False
    parsed = features._as_datetime(pd.Series([cell, "2021-03-04", None], dtype=object))
    assert pd.isna(parsed[0]) and pd.isna(parsed[2])  # no date is invented for a clock time
    assert parsed[1] == pd.Timestamp("2021-03-04")
    frame = pd.DataFrame({"target": np.zeros(40, dtype=int), "x": [cell, "12:00"] * 20})
    plan = features.build_feature_plan(_roles(frame), frame, for_linear=False)
    assert plan.columns[0].treatment == "categorical_onehot"  # a category, so the run date is no feature


def test_fix6_clock_cells_in_a_date_column_are_missing_and_never_stamped_today() -> None:
    days = [f"2022-05-{d:02d} 08:00:00" for d in range(1, 29)]
    # the clock times come first: pandas would stamp them with the date of the run (today)
    cells = ["10:30", "11:45", *days, *days]  # 56 dates and 2 clock times: 96.6% dates, so a date column
    frame = pd.DataFrame({"target": np.zeros(len(cells), dtype=int), "when": pd.Series(cells, dtype=object)})
    plan = features.build_feature_plan(_roles(frame), frame, for_linear=False)
    assert plan.columns[0].treatment == "datetime" and plan.columns[0].flag_missing
    fitted, matrix = features.fit_transform(plan, frame)
    flag = matrix[:, -1]
    assert flag[:2].tolist() == [1.0, 1.0] and flag[2:].sum() == 0.0  # missing, so flagged
    assert set(matrix[:, 0].tolist()) == {2022.0}  # no row carries the year of the run
    assert not np.isin(matrix[:, 0], [float(pd.Timestamp.now().year)]).any()
    # and the imputed parts are the train medians, whatever day the run is on
    assert np.array_equal(features.transform(fitted, frame), matrix)


@pytest.mark.parametrize(
    "cell",
    ["2021-03-04", "2021/3/4", "4/3/2021", "04-03-2021", "2021-03-04T10:15:00Z", "2021-03-04 10:15:00+09:00"],
)
def test_fix6_full_dates_in_common_shapes_are_dates(cell: str) -> None:
    assert features._looks_like_datetime(pd.Series([cell] * 30, dtype=object)) is True
    assert features._as_datetime(pd.Series([cell], dtype=object)).notna().all()


@pytest.mark.parametrize("cell", ["18-25", "26-35", "1-2", "10/12", "5-6-7", "v1.2.3", "12:30-13:30"])
def test_fix6_brackets_ranges_and_versions_are_not_dates(cell: str) -> None:
    assert features._looks_like_datetime(pd.Series([cell] * 30, dtype=object)) is False


def _all_public_text(*objects: Any) -> list[str]:
    out: list[str] = []
    for o in objects:
        out += [str(o), repr(o), f"{o}", f"{o!s:>5}", _json(o)]
    return out


def test_fix7_the_transformer_is_private_and_no_public_object_prints_a_category(tmp_path: Path) -> None:
    frame = _frame()
    train, _, _ = _split(frame)
    plan = features.build_feature_plan(_roles(frame), train, for_linear=True)
    fitted, _ = features.fit_transform(plan, train)
    digest = features.save_features(fitted, tmp_path / "f.skops")
    loaded = features.load_features(tmp_path / "f.skops", expected_digest=digest)
    result = features.feature_result(
        fitted, train_rows=len(train), limits=limits_for("lite"), transformer_digest=digest
    )
    # no public attribute hands out the scikit-learn object
    from sklearn.base import BaseEstimator

    for obj in (fitted, loaded):
        public = [getattr(obj, n) for n in dir(obj) if not n.startswith("_")]
        assert not any(isinstance(v, BaseEstimator) for v in public)
        assert not hasattr(obj, "transformer")
    ordinal = next(c for c in plan.columns if c.treatment == "categorical_ordinal")
    assert len(ordinal.levels) == 30 or len(ordinal.levels) > 20
    shown = _all_public_text(
        fitted,
        loaded,
        plan,
        *plan.columns,
        ordinal.levels,
        fitted.mapping,
        fitted.feature_names,
        result,
        plan.summary(),
        dataclasses.asdict(plan),
        dataclasses.asdict(fitted.plan.columns[0]),
    )
    shown.append(result.model_dump_json())
    for text in shown:
        assert "CANARY" not in text
    values = [v for v in ordinal.levels.values]
    assert values and all(v.startswith(CANARY_CAT) for v in values)  # the values are really held, just sealed


def test_fix7_the_saved_file_is_still_loadable_with_the_sealed_levels(tmp_path: Path) -> None:
    frame = _frame()
    train, valid, _ = _split(frame)
    plan = features.build_feature_plan(_roles(frame), train, for_linear=False)
    fitted, _ = features.fit_transform(plan, train)
    features.save_features(fitted, tmp_path / "f.skops")
    again = features.load_features(tmp_path / "f.skops")
    assert np.array_equal(features.transform(again, valid), features.transform(fitted, valid))


def test_fix8_huge_numbers_are_clipped_and_never_turn_the_matrix_into_nan() -> None:
    n = 60
    rng = np.random.default_rng(0)
    big = rng.normal(size=n)
    big[:5] = [1e154, 1e200, -1e300, np.inf, -np.inf]
    frame = pd.DataFrame(
        {"target": (rng.random(n) < 0.5).astype(int), "big": big, "small": rng.normal(size=n)}
    )
    plan = features.build_feature_plan(_roles(frame), frame, for_linear=True)
    fitted, matrix = features.fit_transform(plan, frame)
    assert np.isfinite(matrix).all()
    assert plan.columns[0].flag_missing  # infinity is read as missing
    model = models.make_baseline("linear", "binary", seed=1).fit(matrix, frame["target"].to_numpy())
    assert np.isfinite(model.predict_scores(matrix)).all()
    other = features.transform(fitted, frame.assign(big=1.7e308))
    assert np.isfinite(other).all()
    # an ordinary value is untouched by the clip
    assert features._numeric(pd.Series([1.5, -2.0, np.nan]))[:2].tolist() == [1.5, -2.0]
    assert features._numeric(pd.Series([1e31, -1e99]))[:].tolist() == [
        features.MAX_ABS_VALUE,
        -features.MAX_ABS_VALUE,
    ]


def test_fix9_a_booster_import_that_exits_is_unavailable_and_ctrl_c_is_not_swallowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(boosters.DISABLE_ENV, raising=False)

    def raising(error: BaseException):  # type: ignore[no-untyped-def]
        def fake(_name: str) -> Any:
            raise error

        return types.SimpleNamespace(import_module=fake)

    monkeypatch.setattr(boosters, "importlib", raising(SystemExit(3)))
    status = boosters.available_boosters()
    assert not status.available and status.reason == "import_failed" and status.families == ()
    monkeypatch.setattr(boosters, "importlib", raising(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        boosters.available_boosters()


@pytest.mark.parametrize("reason", ["/Users/x/secret/path", "boom: row 12 = CANARY", "", "Import_Failed", 5])
def test_fix9_an_unknown_reason_is_import_failed(reason: object) -> None:
    class Odd(Exception):
        pass

    error = Odd("text")
    error.reason = reason  # type: ignore[attr-defined]
    assert boosters._reason_of(error) == "import_failed"


@pytest.mark.parametrize("reason", sorted(boosters.KNOWN_REASONS))
def test_fix9_the_known_reasons_pass_through(reason: str) -> None:
    assert boosters._reason_of(_Coded(reason)) == reason
    assert "disabled" not in boosters.KNOWN_REASONS  # that one is this module's own switch


def test_t1_n_classes_is_required_for_multiclass_and_never_guessed() -> None:
    for call in (
        lambda: models.make_model("logistic", "multiclass", {}, seed=1, n_jobs=1),
        lambda: models.make_baseline("dummy", "multiclass", seed=1),
        lambda: models.make_baseline("linear", "multiclass", seed=1, n_classes=1),
        lambda: models.make_model("logistic", "binary", {}, seed=1, n_jobs=1, n_classes=3),
        lambda: models.make_model("ridge", "regression", {}, seed=1, n_jobs=1, n_classes=2),
    ):
        with pytest.raises(QuickError) as exc:
            call()
        assert exc.value.reason is Reason.internal_error
    assert models.make_model("logistic", "binary", {}, seed=1, n_jobs=1).n_classes == 2
    assert models.make_model("ridge", "regression", {}, seed=1, n_jobs=1).n_classes is None


def test_t1_a_training_set_without_the_top_class_still_scores_n_classes_columns(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(90, 3))
    y = rng.integers(0, 2, 90)  # classes 0 and 1 only; the model has 4 classes
    for family in ("dummy", "logistic", "hgb"):
        model = (
            models.make_baseline("dummy", "multiclass", seed=1, n_classes=4)
            if family == "dummy"
            else models.make_model(family, "multiclass", {}, seed=1, n_jobs=1, n_classes=4)
        )
        model.fit(x, y)
        assert model.n_classes == 4
        proba = model.predict_scores(x)
        assert proba.shape == (90, 4)
        assert np.all(proba[:, 2:] == 0.0) and np.allclose(proba.sum(axis=1), 1.0)
        path, digest = models.save_model(model, tmp_path, family)
        loaded = models.load_model(path, family=family, task="multiclass", expected_digest=digest)
        assert loaded.n_classes == 4  # restored from the file: the caller does not repeat it
        assert np.array_equal(loaded.predict_scores(x), proba)
        with pytest.raises(QuickError) as exc:  # a caller that disagrees with the file
            models.load_model(path, family=family, task="multiclass", n_classes=3)
        assert exc.value.reason is Reason.run_corrupt


def test_t1_labels_outside_the_class_range_are_refused() -> None:
    x = np.zeros((6, 2))
    bad_cases = [
        ("multiclass", 3, np.array([0, 1, 2, 3, 0, 1])),
        ("multiclass", 3, np.array([0, 1, 2, -1, 0, 1])),
        ("multiclass", 3, np.array([0.0, 1.0, 2.0, 0.5, 0.0, 1.0])),
        ("binary", None, np.array([0, 1, 2, 0, 1, 0])),
        ("binary", None, np.array([0.0, np.nan, 1.0, 0.0, 1.0, 0.0])),
    ]
    for task, k, y in bad_cases:
        model = models.make_baseline("dummy", task, seed=1, n_classes=k)  # type: ignore[arg-type]
        with pytest.raises(QuickError) as exc:
            model.fit(x, y)
        assert exc.value.reason is Reason.internal_error
    ok = models.make_baseline("dummy", "multiclass", seed=1, n_classes=3).fit(
        x, np.array([0.0, 1, 2, 0, 1, 2])
    )
    assert ok.n_classes == 3


def test_t2_the_bundle_digest_covers_the_estimator_and_the_transformer() -> None:
    model_digest = "sha256:" + "a" * 64
    features_digest = "sha256:" + "b" * 64
    bundle = metrics.model_bundle_digest(model_digest, features_digest)
    assert bundle.startswith("sha256:") and len(bundle) == len("sha256:") + 64
    assert bundle == metrics.model_bundle_digest(model_digest, features_digest)
    assert bundle != metrics.model_bundle_digest("sha256:" + "c" * 64, features_digest)
    assert bundle != metrics.model_bundle_digest(model_digest, "sha256:" + "c" * 64)  # the transformer counts
    assert bundle != metrics.model_bundle_digest(features_digest, model_digest)  # and so does the order
    assert bundle not in (model_digest, features_digest)
    for bad in ("", "not-a-digest", "sha256:abc"):
        with pytest.raises(ValueError):
            metrics.model_bundle_digest(bad, features_digest)
        with pytest.raises(ValueError):
            metrics.model_bundle_digest(model_digest, bad)


def test_t3_paired_differences_computes_the_candidate_once_and_equals_the_single_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    yb, sb = _binary_sample(300, seed=4, signal=2.5)
    rng = np.random.default_rng(1)
    baselines = {"dummy": np.full(300, yb.mean()), "linear": np.clip(sb + rng.normal(0, 0.2, 300), 0, 1)}
    kw: dict[str, Any] = {"strategy": "time", "seed": 3, "time_order": np.arange(300), "n_boot": 50}
    many = metrics.paired_differences("binary", "average_precision", yb, sb, baselines, **kw)
    assert list(many) == ["dummy", "linear"]
    for name, base in baselines.items():
        one = metrics.paired_difference(
            "binary",
            "average_precision",
            yb,
            sb,
            base,
            baseline=name,
            **kw,  # type: ignore[arg-type]
        )
        assert one == many[name]
        assert many[name].baseline == name
    calls = {"n": 0}
    real_metric_fn = metrics.metric_fn

    def counting(*a: Any, **k: Any):  # type: ignore[no-untyped-def]
        fn = real_metric_fn(*a, **k)

        def wrapped(y: np.ndarray, s: np.ndarray, /) -> Any:
            calls["n"] += 1
            return fn(y, s)

        return wrapped

    monkeypatch.setattr(metrics, "metric_fn", counting)
    metrics.paired_differences("binary", "average_precision", yb, sb, baselines, **kw)
    assert calls["n"] == 50 * (1 + 2) + (1 + 2)  # the candidate once per resample, not once per baseline
    calls["n"] = 0
    for name, base in baselines.items():
        metrics.paired_difference("binary", "average_precision", yb, sb, base, baseline=name, **kw)  # type: ignore[arg-type]
    assert calls["n"] == 2 * (50 * 2 + 2)  # the old function pays for the candidate each time


def test_t3_paired_differences_refuses_a_bad_baseline_or_a_misaligned_score() -> None:
    yb, sb = _binary_sample(100, seed=1)
    with pytest.raises(ValueError):
        metrics.paired_differences("binary", "roc_auc", yb, sb, {"other": sb}, strategy="random", seed=1)
    with pytest.raises(ValueError):
        metrics.paired_differences("binary", "roc_auc", yb, sb, {"dummy": sb[:50]}, strategy="random", seed=1)
    assert metrics.paired_differences("binary", "roc_auc", yb, sb, {}, strategy="random", seed=1) == {}
