"""A02 (M11): understanding the data, the quick-specific split and the screen.

A02-S1  `profile_frame` (label independent): drops the rows whose target is missing (an integer-valued float
        target becomes an integer), decides the task and the positive class, excludes constant, ID-like,
        high-missing, text-like, unparsed-datetime, user-excluded and split-key columns with the first reason
        of the priority order, counts duplicate rows and missing cells, and warns. No value is in the result.
A02-S2  `make_split`: the key is the hash of the feature content (same content, same split; the order of the
        rows does not matter; the same input and seed give the same split); time is cut by row ratio, groups
        are whole, classification has exact counts per class; the realised ratios and the minority counts are
        checked; too small a split, an unbalanced group split and `--time-column` with `--group-column` are
        refused.
A02-S3  `screen` (train only): finds the columns that equal, are monotone with, or fully determine the
        target (`target_reproduction`) and warns for a column that predicts the target alone (`leak_suspect`,
        only when clearly better than the dummy); it has a time budget and calls the kill switch per column.

The canary tests plant a distinctive value in a cell, a category and a column name and look for it in every
result, repr, exception text and formatted traceback. The last section checks that the tests fail on a
weakened implementation (self-checks of the tests); the hand mutations are run by the author and reported.
"""

from __future__ import annotations

import traceback
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

from mlops_factory.quick import profile as qprofile
from mlops_factory.quick import split as qsplit
from mlops_factory.quick.errors import (
    EXCLUSION_PRIORITY,
    ExclusionReason,
    QuickError,
    Reason,
    WarningCode,
)
from mlops_factory.quick.limits import limits_for
from mlops_factory.quick.profile import (
    apply_screen,
    final_roles,
    positive_value,
    profile_frame,
    screen,
)
from mlops_factory.quick.request import QuickRequest
from mlops_factory.quick.results import ColumnRoles, ProfileResult, ScreenResult, SplitResult
from mlops_factory.quick.split import largest_remainder, make_split, row_hashes

CANARY = "ZQ7-CANARY-9f3k"
LITE = limits_for("lite")


# ======================================================================= helpers


def _req(**kw: Any) -> QuickRequest:
    kw.setdefault("target", "y")
    return QuickRequest(data="x.csv", **kw)


def _profile(df: pd.DataFrame, **kw: Any) -> tuple[QuickRequest, ProfileResult, pd.DataFrame]:
    req = _req(**kw)
    result, prepared = profile_frame(df, req, LITE)
    return req, result, prepared


def _refusal(call: Callable[[], object]) -> QuickError:
    with pytest.raises(QuickError) as info:
        call()
    return info.value


def _warning_codes(result: ProfileResult | ScreenResult) -> list[str]:
    return [w.code.value for w in result.warnings]


def _excluded(result: ProfileResult) -> dict[str, str]:
    return {e.name: e.reason.value for e in result.roles.excluded}


def _decision(result: ProfileResult, name: str) -> Any:
    return next(c for c in result.columns if c.name == name)


def _everything_about(obj: object) -> str:
    """Every text that could carry a value: str, repr, the safe detail and the formatted traceback."""
    parts = [str(obj), repr(obj)]
    if isinstance(obj, BaseException):
        parts += traceback.format_exception(obj)
        parts.append(repr(getattr(obj, "detail", "")))
    else:
        dump = getattr(obj, "model_dump_json", None)
        if dump is not None:
            parts.append(dump())
    return "\n".join(parts)


def _binary_y(n: int, positives: int, rng: np.random.Generator) -> np.ndarray[Any, Any]:
    y = np.zeros(n, dtype=int)
    y[:positives] = 1
    rng.shuffle(y)
    return y


def _frame(n: int = 600, positives: int | None = None, seed: int = 0) -> pd.DataFrame:
    """A numeric/categorical table with a weak signal and a binary integer target."""
    rng = np.random.default_rng(seed)
    y = _binary_y(n, positives if positives is not None else n // 4, rng)
    return pd.DataFrame(
        {
            "x1": rng.normal(size=n) + 0.5 * y,
            "x2": rng.normal(size=n),
            "cat": rng.choice(["a", "b", "c"], n),
            "y": y,
        }
    )


def _strings(n_unique: int, length: int, n: int, rng: np.random.Generator) -> np.ndarray[Any, Any]:
    """`n` strings of `length` characters with exactly `n_unique` distinct values."""
    pool = np.array([f"{i:0{length}d}" for i in range(n_unique)], dtype=object)
    picks = np.concatenate([np.arange(n_unique), rng.integers(0, n_unique, max(n - n_unique, 0))])
    return pool[rng.permutation(picks)][:n]


def _shuffled(df: pd.DataFrame, seed: int = 1) -> pd.DataFrame:
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _split(
    df: pd.DataFrame, **kw: Any
) -> tuple[QuickRequest, ProfileResult, pd.DataFrame, SplitResult, np.ndarray[Any, Any]]:
    req, result, prepared = _profile(df, **kw)
    split_result, assignment = make_split(prepared, result.roles, req, result)
    return req, result, prepared, split_result, assignment


def _counts(assignment: np.ndarray[Any, Any]) -> tuple[int, int, int]:
    return tuple(int(np.sum(assignment == s)) for s in ("train", "valid", "test"))  # type: ignore[return-value]


# =============================================================== A02-S1 profile: the target and the task


def test_rows_with_a_missing_target_are_dropped_and_counted() -> None:
    df = _frame(300)
    df["y"] = df["y"].astype(float)
    df.loc[[3, 9, 27, 81], "y"] = np.nan
    before = df.copy(deep=True)
    _, result, prepared = _profile(df)
    assert result.n_rows_in == 300 and result.n_rows == 296 and result.target_missing_dropped == 4
    assert len(prepared) == 296 and prepared["y"].notna().all()
    assert prepared.index.equals(pd.RangeIndex(296))
    pd.testing.assert_frame_equal(df, before)  # the loaded frame is not modified


def test_an_integer_valued_float_target_with_nan_becomes_an_integer_before_the_task_is_decided() -> None:
    df = _frame(300)
    df["y"] = df["y"].astype(float)
    df.loc[[0, 1, 2], "y"] = np.nan
    _, result, prepared = _profile(df)
    assert prepared["y"].dtype == np.int64
    assert result.task == "binary"  # 0.0/1.0 with NaN is a 0/1 label, not a regression
    assert result.positive_label == "1"
    assert WarningCode.numeric_as_class.value in _warning_codes(result)


def test_non_integer_floats_stay_a_regression_target() -> None:
    df = _frame(300)
    df["y"] = df["x1"] * 2.5 + 0.1
    _, result, prepared = _profile(df)
    assert result.task == "regression" and prepared["y"].dtype == np.float64
    assert result.class_counts == () and result.positive_label is None
    assert WarningCode.numeric_as_class.value not in _warning_codes(result)


def test_infinite_target_values_are_treated_as_missing() -> None:
    df = _frame(300)
    df["y"] = df["x1"] * 2.5
    df.loc[[5, 6], "y"] = [np.inf, -np.inf]
    _, result, _ = _profile(df)
    assert result.target_missing_dropped == 2 and result.n_rows == 298


def _target_variants() -> list[tuple[str, Callable[[int, np.random.Generator], Any], str, bool]]:
    return [
        ("bool", lambda n, r: r.random(n) < 0.4, "binary", False),
        ("two strings", lambda n, r: np.where(r.random(n) < 0.4, "spam", "ham"), "binary", False),
        ("three strings", lambda n, r: r.choice(["u", "v", "w"], n), "multiclass", False),
        ("category", lambda n, r: pd.Series(r.choice(["u", "v"], n)).astype("category"), "binary", False),
        ("ints few", lambda n, r: r.integers(0, 5, n), "multiclass", True),
        ("ints exactly 20", lambda n, r: np.arange(n) % 20, "multiclass", True),
        ("ints 21 distinct", lambda n, r: np.arange(n) % 21, "regression", False),
        ("many ints", lambda n, r: r.integers(0, 1000, n), "regression", False),
        ("floats", lambda n, r: r.normal(size=n), "regression", False),
        ("floats few values", lambda n, r: r.choice([0.5, 1.5, 2.5], n), "regression", False),
        ("two ints 5/9", lambda n, r: r.choice([5, 9], n), "binary", True),
    ]


@pytest.mark.parametrize(
    ("label", "make", "task", "as_class"), _target_variants(), ids=[v[0] for v in _target_variants()]
)
def test_task_detection_matrix(label: str, make: Callable[..., Any], task: str, as_class: bool) -> None:
    rng = np.random.default_rng(3)
    n = 420
    df = pd.DataFrame({"x1": rng.normal(size=n), "y": make(n, rng)})
    _, result, _ = _profile(df)
    assert result.task == task, label
    assert (WarningCode.numeric_as_class.value in _warning_codes(result)) is as_class, label


def test_explicit_task_overrides_the_detection() -> None:
    rng = np.random.default_rng(3)
    n = 420
    df = pd.DataFrame({"x1": rng.normal(size=n), "y": rng.choice([0.5, 1.5, 2.5], n)})
    assert _profile(df, task="classification")[1].task == "multiclass"
    assert _profile(df, task="regression")[1].task == "regression"
    ints = pd.DataFrame({"x1": rng.normal(size=n), "y": rng.integers(0, 4, n)})
    assert _profile(ints, task="regression")[1].task == "regression"
    assert _profile(ints, task="auto")[1].task == "multiclass"
    assert _profile(ints, task="classification")[1].task == "multiclass"


def test_regression_is_refused_for_a_text_or_boolean_target() -> None:
    df = _frame(200)
    df["y"] = np.where(df["x1"] > 0, "up", "down")
    err = _refusal(lambda: _profile(df, task="regression"))
    assert err.reason is Reason.invalid_argument and err.exit_code == 1
    df["y"] = df["x1"] > 0
    assert _refusal(lambda: _profile(df, task="regression")).exit_code == 1


def test_more_than_50_classes_and_one_class_are_refused() -> None:
    rng = np.random.default_rng(0)
    n = 400
    many = pd.DataFrame({"x1": rng.normal(size=n), "y": [f"k{i % 51}" for i in range(n)]})
    err = _refusal(lambda: _profile(many))
    assert err.reason is Reason.too_many_classes and err.exit_code == 1
    fifty = many.assign(y=[f"k{i % 50}" for i in range(n)])
    assert _profile(fifty)[1].task == "multiclass"  # 50 is the limit
    one = many.assign(y="same")
    err = _refusal(lambda: _profile(one))
    assert err.reason is Reason.single_class and err.exit_code == 1


def test_a_regression_target_that_is_constant_is_not_a_class_error() -> None:
    df = _frame(100)
    df["y"] = 1.5
    assert _profile(df, task="regression")[1].task == "regression"  # reported as read; not a class refusal


def test_a_metric_that_does_not_fit_the_decided_task_fails_with_exit_1() -> None:
    df = _frame(300)
    ok = _profile(df, metric="roc_auc")[1]
    assert ok.task == "binary"
    err = _refusal(lambda: _profile(df, metric="mae"))
    assert err.reason is Reason.metric_not_allowed and err.exit_code == 1  # decided after the data was read
    multi = _frame(300).assign(y=lambda d: np.arange(len(d)) % 3)
    err = _refusal(lambda: _profile(multi, metric="roc_auc", task="classification"))
    assert err.reason is Reason.metric_not_allowed and err.exit_code == 1
    reg = _frame(300).assign(y=lambda d: d["x1"] * 3.3)
    assert _profile(reg, metric="rmse")[1].task == "regression"
    assert _refusal(lambda: _profile(reg, metric="macro_f1")).exit_code == 1


def test_a_missing_column_is_a_usage_error_without_the_name_shown_unless_safe() -> None:
    df = _frame(100)
    err = _refusal(lambda: profile_frame(df, _req(target="nope"), LITE))
    assert err.reason is Reason.column_not_found and err.exit_code == 64
    err = _refusal(lambda: profile_frame(df, _req(time_column="no such column"), LITE))
    assert err.reason is Reason.column_not_found and err.exit_code == 64


def test_too_few_rows_after_the_target_rows_are_dropped() -> None:
    df = _frame(80)
    df["y"] = df["y"].astype(float)
    df.loc[range(40), "y"] = np.nan
    err = _refusal(lambda: _profile(df))
    assert err.reason is Reason.too_few_rows and err.exit_code == 1
    assert err.detail["n_rows"] == 40 and err.detail["min_rows"] == 50
    assert _profile(_frame(50))[1].n_rows == 50  # 50 rows is the minimum that runs


# ======================================================================= A02-S1 profile: the positive class


def test_positive_label_rule_for_a_binary_target() -> None:
    # {0, 1}: the label 1, also when it is the majority
    majority_ones = _frame(300).assign(y=lambda d: (np.arange(len(d)) % 10 != 0).astype(int))
    result = _profile(majority_ones)[1]
    assert result.positive_label == "1"
    assert [c.label for c in result.class_counts] == ["1", "0"]  # most frequent first
    # {False, True}: True
    flags = _frame(300).assign(y=lambda d: np.arange(len(d)) % 10 != 0)
    assert _profile(flags)[1].positive_label == "True"
    # otherwise the minority class
    rare = _frame(300).assign(y=lambda d: np.where(np.arange(len(d)) % 10 == 0, "fraud_demo", "legit"))
    assert _profile(rare)[1].positive_label == "fraud_demo"
    # an equal count: the class that sorts later
    tie = _frame(300).assign(y=lambda d: np.where(np.arange(len(d)) % 2 == 0, "alpha", "beta"))
    assert _profile(tie)[1].positive_label == "beta"
    odd = _frame(300).assign(y=lambda d: np.where(np.arange(len(d)) % 2 == 0, 5, 9))
    assert _profile(odd)[1].positive_label == "9"
    assert _profile(_frame(300).assign(y=lambda d: d["x1"]))[1].positive_label is None  # regression
    three = _frame(300).assign(y=lambda d: np.arange(len(d)) % 3)
    assert _profile(three)[1].positive_label is None  # multiclass


def test_positive_value_returns_the_raw_class() -> None:
    assert positive_value(pd.Series([0, 1, 1, 1, 0, 1])) == 1
    assert (
        positive_value(pd.Series([True, False, False, True, True])) is True
        or positive_value(pd.Series([True, False, False, True, True])) == 1
    )
    assert positive_value(pd.Series(["a", "a", "a", "b"])) == "b"
    assert positive_value(pd.Series(["a", "b"])) == "b"
    assert positive_value(pd.Series(["a", "b", "c"])) is None


def test_class_counts_use_only_safe_labels() -> None:
    labels = np.array(["ok_label", f"bad|{CANARY}", "x" * 41])
    df = _frame(300).assign(y=lambda d: labels[np.arange(len(d)) % 3])
    result = _profile(df)[1]
    shown = [c.label for c in result.class_counts]
    assert "ok_label" in shown and len(shown) == 3
    assert all(s == "ok_label" or s.startswith("class_") for s in shown)
    assert CANARY not in result.model_dump_json()
    assert sum(c.count for c in result.class_counts) == 300


# ======================================================================= A02-S1 profile: columns and priority


def _with_column(name: str, values: Any, n: int = 300, **kw: Any) -> tuple[ProfileResult, pd.DataFrame]:
    df = _frame(n)
    df[name] = values
    _, result, prepared = _profile(df, **kw)
    return result, prepared


def test_each_exclusion_reason_is_found() -> None:
    n = 300
    rng = np.random.default_rng(0)
    df = _frame(n)
    df["konst"] = 7.0
    df["konst_with_nan"] = np.where(np.arange(n) % 5 == 0, np.nan, 3.0)
    df["rid"] = np.arange(n)  # unique integers
    df["uid"] = [f"u{i:06d}" for i in range(n)]  # unique strings
    df["mostly_nan"] = np.where(rng.random(n) < 0.7, np.nan, rng.normal(size=n))
    df["prose"] = _strings(200, 60, n, rng)  # long, not unique enough for an id
    df["when"] = [f"2020-01-{1 + i % 28:02d}" if i % 5 else "2020-99-99" for i in range(n)]
    df["skip"] = rng.normal(size=n)
    result = _profile(df, exclude=("skip",))[1]
    excluded = _excluded(result)
    assert excluded == {
        "konst": "constant",
        "konst_with_nan": "constant",
        "rid": "id_like",
        "uid": "id_like",
        "mostly_nan": "high_missing",
        "prose": "text_like",
        "when": "datetime_unparsed",
        "skip": "user_excluded",
    }
    assert {f.name for f in result.roles.features} == {"x1", "x2", "cat"}


def test_priority_user_excluded_beats_every_other_reason() -> None:
    n = 300
    df = _frame(n)
    df["g"] = np.where(np.arange(n) % 10 < 7, np.nan, np.arange(n) % 5)  # a group key, also 70% missing
    df["empty"] = np.nan
    df["k"] = 1
    result = _profile(df, group_column="g", exclude=("g", "empty", "k"))[1]
    assert _excluded(result) == {"g": "user_excluded", "empty": "user_excluded", "k": "user_excluded"}
    assert (
        result.roles.group_column is not None and result.roles.group_column.name == "g"
    )  # still the split key


def test_priority_split_key_beats_high_missing_and_constant() -> None:
    n = 300
    df = _frame(n)
    df["g"] = np.where(np.arange(n) % 10 < 7, np.nan, np.arange(n) % 5)
    result = _profile(df, group_column="g")[1]
    assert _excluded(result) == {"g": "split_key"}
    constant_time = _frame(n).assign(t=5)
    assert _excluded(_profile(constant_time, time_column="t")[1]) == {"t": "split_key"}


def test_priority_high_missing_beats_constant() -> None:
    n = 300
    one_value = np.where(np.arange(n) % 10 < 7, np.nan, 2.0)  # 70% missing and constant otherwise
    assert _excluded(_with_column("c", one_value)[0]) == {"c": "high_missing"}
    assert _excluded(_with_column("c", np.nan)[0]) == {"c": "high_missing"}  # all missing: not "constant"


def test_priority_id_like_beats_text_like_and_datetime_unparsed() -> None:
    n = 300
    rng = np.random.default_rng(0)
    unique_prose = [f"{i:060d}" for i in range(n)]
    assert _excluded(_with_column("c", unique_prose)[0]) == {"c": "id_like"}  # also long
    unique_dates = [f"2020-13-{i}" for i in range(n)]  # date-like, never parseable, all distinct
    assert _excluded(_with_column("c", unique_dates)[0]) == {"c": "id_like"}
    prose = _strings(200, 60, n, rng)
    assert _excluded(_with_column("c", prose)[0]) == {"c": "text_like"}
    padded = [f"2020-13-{i % 200:03d}" + " " * 50 for i in range(n)]  # date-like, unparseable, long
    assert _excluded(_with_column("c", padded)[0]) == {"c": "text_like"}  # text_like before datetime_unparsed


def test_priority_matches_the_declared_order() -> None:
    assert [r.value for r in EXCLUSION_PRIORITY] == [
        "user_excluded",
        "split_key",
        "high_missing",
        "constant",
        "id_like",
        "text_like",
        "datetime_unparsed",
    ]
    assert ExclusionReason.target_reproduction not in EXCLUSION_PRIORITY  # decided later, by screen


def test_id_like_needs_more_than_50_distinct_values_and_text_or_integer_type() -> None:
    n50 = _frame(50).assign(c=np.arange(50))
    assert _excluded(_profile(n50)[1]) == {}  # 50 distinct is not more than 50
    n51 = _frame(51).assign(c=np.arange(51))
    assert _excluded(_profile(n51)[1]) == {"c": "id_like"}
    floats = _frame(300).assign(c=np.random.default_rng(0).normal(size=300))
    assert _excluded(_profile(floats)[1]) == {}  # a float is never an ID
    ratio = _frame(300).assign(c=lambda d: np.arange(len(d)) % 250)  # 250/300 distinct: under 0.98
    assert _excluded(_profile(ratio)[1]) == {}
    almost = _frame(300).assign(c=lambda d: np.minimum(np.arange(len(d)), 294))  # 295/300 = 0.983
    assert _excluded(_profile(almost)[1]) == {"c": "id_like"}


def test_text_like_needs_a_mean_length_over_50_and_a_unique_ratio_over_half() -> None:
    n = 300
    rng = np.random.default_rng(0)
    assert _excluded(_with_column("c", _strings(200, 50, n, rng))[0]) == {}  # mean length 50: not over
    assert _excluded(_with_column("c", _strings(200, 51, n, rng))[0]) == {"c": "text_like"}
    assert _excluded(_with_column("c", _strings(100, 80, n, rng))[0]) == {}  # 100/300 distinct: a category


def test_high_missing_is_over_60_percent() -> None:
    values = np.random.default_rng(0).normal(size=100)
    df = _frame(100).assign(c=values)
    df.loc[range(60), "c"] = np.nan
    assert _excluded(_profile(df)[1]) == {}
    df.loc[60, "c"] = np.nan
    assert _excluded(_profile(df)[1]) == {"c": "high_missing"}


def test_split_keys_leave_the_features_and_the_time_column_is_prepared() -> None:
    n = 300
    df = _frame(n)
    df["day"] = pd.date_range("2024-01-01", periods=n, freq="D").astype(str)
    result, prepared = _profile(df, time_column="day")[1:]
    assert _excluded(result) == {"day": "split_key"}
    assert result.roles.time_column is not None and result.roles.time_column.name == "day"
    assert "day" not in {f.name for f in result.roles.features}
    assert np.issubdtype(prepared["day"].dtype, np.datetime64)  # parsed for the split
    assert _decision(result, "day").role == "time"
    gdf = _frame(n).assign(grp=np.arange(n) % 12)
    gres = _profile(gdf, group_column="grp")[1]
    assert gres.roles.group_column is not None and _decision(gres, "grp").role == "group"
    assert _excluded(gres) == {"grp": "split_key"}


def test_a_time_column_that_cannot_be_read_as_time_is_refused() -> None:
    df = _frame(300)
    for bad in (
        [f"{CANARY}-{i}" for i in range(300)],
        ["2024-13-45"] * 300,
        np.where(np.arange(300) % 2, "2024-01-02", "not a date"),
        [True, False] * 150,
    ):
        err = _refusal(lambda b=bad: _profile(df.assign(when=b), time_column="when"))
        assert err.reason is Reason.datetime_unparsed and err.exit_code == 1
        assert err.detail["why"] == "unparsed" and err.detail["column"] == "when"
        assert CANARY not in _everything_about(err)
    allnan = df.assign(when=np.nan)
    assert _refusal(lambda: _profile(allnan, time_column="when")).exit_code == 1
    ok = df.assign(when=np.arange(300))  # a number can be ordered
    assert _profile(ok, time_column="when")[1].roles.time_column is not None


# ======================================================================= A02-S1 profile: datetimes


def test_datetime_detection() -> None:
    n = 300
    rng = np.random.default_rng(0)
    base = pd.Timestamp("2023-01-01")
    df = _frame(n)
    df["native"] = base + pd.to_timedelta(rng.integers(0, 400, n), unit="D")
    df["zoned"] = (base + pd.to_timedelta(rng.integers(0, 400, n), unit="h")).tz_localize("Asia/Tokyo")
    parseable = (base + pd.to_timedelta(rng.integers(0, 60, n), unit="D")).strftime("%Y-%m-%d").to_numpy()
    df["strings"] = parseable
    mostly = parseable.copy()
    mostly[-int(n * 0.04) :] = "2023-99-99"  # 96% parse: still a date
    df["mostly"] = mostly
    partly = parseable.copy()
    partly[-int(n * 0.10) :] = "2023-99-99"  # 90% parse: not a date, but date-like
    df["partly"] = partly
    df["numbers_as_text"] = rng.integers(1, 12, n).astype(str)  # "5" parses as a date but is not date-like
    df["plain"] = rng.choice(["red", "green", "blue"], n)
    result, prepared = _profile(df)[1:]
    assert _excluded(result) == {"partly": "datetime_unparsed"}
    for name in ("native", "zoned", "strings", "mostly"):
        decision = _decision(result, name)
        assert decision.dtype_kind == "datetime" and decision.treatment == "datetime", name
        assert str(prepared[name].dtype) == "datetime64[ns]", name  # naive UTC
    assert _decision(result, "numbers_as_text").dtype_kind == "object"
    assert _decision(result, "plain").treatment == "categorical_onehot"
    assert prepared["mostly"].isna().sum() == int(
        n * 0.04
    )  # the unparsed cells are missing in the prepared frame


def test_datetime_columns_are_normalised_to_naive_utc() -> None:
    n = 120
    zoned = pd.Series(pd.date_range("2024-03-01 09:00", periods=n, freq="h", tz="Asia/Tokyo"))
    df = _frame(n).assign(z=zoned)
    prepared = _profile(df)[2]
    assert prepared["z"].iloc[0] == pd.Timestamp("2024-03-01 00:00:00")  # 09:00 +09:00 is 00:00 UTC


# ======================================================================= A02-S1 profile: treatments, warnings


def test_column_decisions_hold_types_missing_rates_and_unique_counts() -> None:
    df = _frame(300)
    df["flag"] = np.arange(300) % 2 == 0
    df["many"] = [f"v{i % 40}" for i in range(300)]
    df.loc[:29, "x2"] = np.nan
    result = _profile(df)[1]
    assert _decision(result, "y").role == "target"
    assert _decision(result, "x2").missing_rate == pytest.approx(0.1)
    assert _decision(result, "x2").treatment == "numeric"
    assert _decision(result, "cat").n_unique == 3 and _decision(result, "cat").dtype_kind == "object"
    assert _decision(result, "flag").treatment == "boolean" and _decision(result, "flag").dtype_kind == "bool"
    assert _decision(result, "many").treatment == "categorical_ordinal"  # over 20 distinct values
    positions = [c.position for c in result.columns]
    assert positions == list(range(len(df.columns)))
    assert [c.name for c in result.columns] == list(df.columns)
    assert result.roles.target.position == list(df.columns).index("y")


def test_small_data_warning_at_200_rows() -> None:
    assert WarningCode.small_data.value in _warning_codes(_profile(_frame(199))[1])
    assert WarningCode.small_data.value not in _warning_codes(_profile(_frame(200, positives=100))[1])


def test_class_imbalance_warning_below_5_percent() -> None:
    assert WarningCode.class_imbalance.value in _warning_codes(_profile(_frame(1000, positives=49))[1])
    assert WarningCode.class_imbalance.value not in _warning_codes(_profile(_frame(1000, positives=50))[1])
    assert WarningCode.class_imbalance.value not in _warning_codes(
        _profile(_frame(1000).assign(y=lambda d: d["x1"] * 1.1))[1]  # regression: no classes
    )
    skew = _frame(1000).assign(y=lambda d: np.where(np.arange(len(d)) < 20, 2, np.arange(len(d)) % 2))
    assert WarningCode.class_imbalance.value in _warning_codes(
        _profile(skew)[1]
    )  # multiclass: the smallest class


def _with_duplicates(n_dup: int, n: int = 1000) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "y": rng.integers(0, 2, n)})
    df.loc[:, "x1"] = np.arange(n, dtype=float)  # all rows distinct
    for k in range(n_dup):
        df.iloc[n - 1 - k] = df.iloc[k]  # the last rows repeat earlier rows (features and target)
    return df


def test_duplicate_rows_warning_at_1_percent() -> None:
    at = _profile(_with_duplicates(10))[1]
    assert WarningCode.duplicate_rows.value in _warning_codes(at)
    assert at.duplicate_row_rate == pytest.approx(0.01)
    below = _profile(_with_duplicates(9))[1]
    assert WarningCode.duplicate_rows.value not in _warning_codes(below)
    assert below.duplicate_row_rate == pytest.approx(0.009)
    warning = next(w for w in at.warnings if w.code is WarningCode.duplicate_rows)
    assert warning.count == 10


def test_duplicate_rows_count_features_and_target_only_and_ignore_excluded_columns() -> None:
    df = _with_duplicates(0)
    df["noise"] = np.random.default_rng(1).normal(size=len(df))  # distinct in every row
    df["konst"] = 1.0  # excluded as constant: not part of the comparison
    df.iloc[900:, df.columns.get_loc("x1")] = 5.0  # 100 rows with equal x1 ...
    df.iloc[900:, df.columns.get_loc("x2")] = 5.0
    df.iloc[900:, df.columns.get_loc("y")] = 1
    df.iloc[900:, df.columns.get_loc("noise")] = 5.0  # ... and equal everywhere else: 99 repeats
    result = _profile(df)[1]
    assert result.duplicate_row_rate == pytest.approx(0.099)
    same_but_noise = df.copy()
    same_but_noise.iloc[900:, same_but_noise.columns.get_loc("noise")] = np.arange(100.0)
    assert _profile(same_but_noise)[1].duplicate_row_rate == 0.0  # different features: no duplicates
    different_target = df.copy()
    different_target.iloc[900:, different_target.columns.get_loc("y")] = np.arange(100) % 2
    assert 0.0 < _profile(different_target)[1].duplicate_row_rate < 0.099  # the target counts too


def test_many_missing_counts_kept_columns_over_30_percent() -> None:
    n = 300
    rng = np.random.default_rng(0)
    df = _frame(n)
    for name, pct in (("a", 31), ("b", 45), ("c", 30), ("d", 10)):
        values = rng.normal(size=n)
        values[: n * pct // 100] = np.nan
        df[name] = values
    values = rng.normal(size=n)
    values[: int(n * 0.8)] = np.nan
    df["e"] = values  # high_missing: excluded, so not counted
    result = _profile(df)[1]
    warning = next(w for w in result.warnings if w.code is WarningCode.many_missing)
    assert warning.count == 2  # a and b; c is exactly 30%
    assert WarningCode.many_missing.value not in _warning_codes(_profile(_frame(n))[1])


# ======================================================================= A02-S1 profile: no value leaves


def _canary_frame() -> pd.DataFrame:
    n = 240
    rng = np.random.default_rng(0)
    df = _frame(n)
    df["cat_c"] = rng.choice([f"{CANARY}-red", f"{CANARY}-blue", f"{CANARY}-green"], n)
    df[f"bad name|{CANARY}"] = rng.normal(size=n)
    df["ids"] = [f"{CANARY}-id{i}" for i in range(n)]
    df["prose"] = [f"{CANARY} " + "word " * 15 + f"{i % 150}" for i in range(n)]
    df["dates"] = [f"{CANARY}-13-{i % 30}" for i in range(n)]
    df["const_c"] = f"{CANARY}-const"
    df["blank_c"] = np.nan
    return df


def test_the_profile_result_holds_no_cell_category_id_or_raw_column_name() -> None:
    df = _canary_frame()
    for kwargs in ({}, {"task": "classification"}, {"exclude": ("cat_c",)}):
        _, result, _ = _profile(df, **kwargs)
        text = _everything_about(result) + _everything_about(result.roles) + repr(result.columns)
        assert CANARY not in text
        assert "bad name|" not in text
        assert any(
            c.name.startswith("col_") for c in result.columns
        )  # the unsafe name is replaced by a position
    assert _excluded(_profile(df)[1]).keys() >= {"ids", "prose", "const_c", "blank_c"}


def test_refusals_of_the_profile_hold_no_value() -> None:
    base = _canary_frame()
    cases: list[Callable[[], object]] = [
        lambda: _profile(base.assign(y=f"{CANARY}-only")),  # single class
        lambda: _profile(base.assign(y=[f"{CANARY}{i}" for i in range(len(base))])),  # too many classes
        lambda: _profile(base.iloc[:30]),  # too few rows
        lambda: _profile(
            base.assign(y=np.where(base["x1"] > 0, f"{CANARY}a", f"{CANARY}b")), task="regression"
        ),
        lambda: _profile(base.assign(when=[f"{CANARY}-{i}" for i in range(len(base))]), time_column="when"),
        lambda: _profile(base, metric="mae"),
    ]
    for case in cases:
        err = _refusal(case)
        assert CANARY not in _everything_about(err), err.reason
        assert err.__cause__ is None and (err.__context__ is None or err.__suppress_context__)


def test_an_unexpected_library_error_becomes_internal_error_with_the_class_name_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Boom(Exception):
        pass

    def explode(*_: Any, **__: Any) -> Any:
        raise Boom(f"the cell was {CANARY}")

    monkeypatch.setattr(qprofile, "_decide_task", explode)
    err = _refusal(lambda: _profile(_frame(100)))
    assert err.reason is Reason.internal_error and err.exit_code == 1
    assert err.detail["exception"] == "Boom"
    assert CANARY not in _everything_about(err)
    assert err.__cause__ is None and err.__suppress_context__


# ======================================================================= A02-S2 split: counts and the key


def test_largest_remainder_counts() -> None:
    for n in range(0, 400):
        a, b, c = largest_remainder(n)
        assert a + b + c == n
        assert abs(a - 0.70 * n) < 1 and abs(b - 0.15 * n) < 1 and abs(c - 0.15 * n) < 1
    assert largest_remainder(100) == (70, 15, 15)
    assert largest_remainder(70) == (49, 11, 10)  # the extra row goes to the earlier of two equal remainders
    assert largest_remainder(17) == (12, 3, 2)
    assert largest_remainder(18) == (12, 3, 3)


def test_the_same_input_and_seed_give_the_same_split_and_another_seed_another() -> None:
    df = _frame(800)
    _, _, _, first, a1 = _split(df)
    _, _, _, second, a2 = _split(df.copy())
    assert (a1 == a2).all() and first.assignment_digest == second.assignment_digest
    assert first.model_dump() == second.model_dump()
    _, _, _, other, a3 = _split(df, seed=7)
    assert other.assignment_digest != first.assignment_digest and not (a1 == a3).all()


def test_a_shuffled_row_order_gives_the_same_split_for_each_row() -> None:
    n = 700
    rng = np.random.default_rng(5)
    base = _frame(n).assign(rid=np.arange(n))
    reg = base.assign(y=lambda d: d["x1"] * 2.0 + d["x2"])
    grp = base.assign(g=lambda d: d["rid"] % 40)
    for df, kw in ((base, {}), (reg, {}), (grp, {"group_column": "g"})):
        shuffled = df.sample(frac=1.0, random_state=int(rng.integers(1000))).reset_index(drop=True)
        kw2 = {**kw, "exclude": ("rid",)}
        _, _, _, _, a = _split(df, **kw2)
        _, _, _, _, b = _split(shuffled, **kw2)
        by_row_a = pd.Series(a, index=df["rid"].to_numpy())
        by_row_b = pd.Series(b, index=shuffled["rid"].to_numpy())
        assert (by_row_a.sort_index() == by_row_b.sort_index()).all(), kw


def test_a_shuffled_order_gives_the_same_time_split_when_times_are_distinct() -> None:
    n = 400
    df = _frame(n).assign(rid=np.arange(n), t=lambda d: np.random.default_rng(1).permutation(n))
    shuffled = _shuffled(df, 11)
    _, _, _, _, a = _split(df, time_column="t", exclude=("rid",))
    _, _, _, _, b = _split(shuffled, time_column="t", exclude=("rid",))
    by_a = pd.Series(a, index=df["rid"].to_numpy()).sort_index()
    by_b = pd.Series(b, index=shuffled["rid"].to_numpy()).sort_index()
    assert (by_a == by_b).all()


def test_rows_with_the_same_feature_content_land_in_the_same_split() -> None:
    n_groups, copies = 100, 6
    rng = np.random.default_rng(0)
    base = pd.DataFrame(
        {
            "x1": rng.normal(size=n_groups),
            "cat": rng.choice(["a", "b", "c"], n_groups),
            "y": np.arange(n_groups) % 2,
        }
    )
    base["combo"] = np.arange(n_groups)
    df = base.loc[np.repeat(np.arange(n_groups), copies)].reset_index(drop=True)
    for kwargs in ({}, {"seed": 3}):  # stratified (rows with the same class too)
        _, _, _, _, assignment = _split(df.drop(columns="combo"), **kwargs)
        frame = pd.DataFrame({"combo": df["combo"], "a": assignment})
        assert (frame.groupby("combo")["a"].nunique() == 1).all(), kwargs
    reg = df.assign(
        y=lambda d: d["x1"] * 3 + np.arange(len(d)) % 7
    )  # random: the target differs inside a block
    _, _, _, _, assignment = _split(reg.drop(columns="combo"), task="regression")
    frame = pd.DataFrame({"combo": reg["combo"], "a": assignment})
    assert (frame.groupby("combo")["a"].nunique() == 1).all()


def test_the_key_ignores_the_target_the_keys_and_excluded_columns() -> None:
    df = _frame(500).assign(rid=np.arange(500))
    req, result, prepared = _profile(df, exclude=("rid",))
    u = qsplit.feature_u(prepared, result.roles, req.seed)
    changed_target = prepared.assign(y=1 - prepared["y"])
    assert (qsplit.feature_u(changed_target, result.roles, req.seed) == u).all()
    changed_excluded = prepared.assign(rid=prepared["rid"][::-1].to_numpy())
    assert (qsplit.feature_u(changed_excluded, result.roles, req.seed) == u).all()
    changed_feature = prepared.copy()
    changed_feature.loc[0, "x1"] += 1.0
    other = qsplit.feature_u(changed_feature, result.roles, req.seed)
    assert other[0] != u[0] and (other[1:] == u[1:]).all()
    assert ((u >= 0) & (u < 1)).all() and len(np.unique(u)) == len(u)


def test_row_hashes_are_stable_across_types_and_seeds() -> None:
    frame = pd.DataFrame(
        {
            "f": [0.0, -0.0, np.nan, 1.5, np.nan],
            "i": [1, 1, 2, 3, 3],
            "s": ["a", "a", None, "b", np.nan],
            "b": [True, True, False, False, False],
            "d": pd.to_datetime(["2020-01-01", "2020-01-01", None, "2021-01-01", None]),
        }
    )
    h = row_hashes(frame, [0, 1, 2, 3, 4], 42)
    assert h[0] == h[1]  # 0.0 and -0.0 are the same content
    assert h[2] != h[4]  # rows 2 and 4 differ in the integer column
    assert len(set(h.tolist())) == 4
    assert (row_hashes(frame, [0, 1, 2, 3, 4], 42) == h).all()
    assert (row_hashes(frame, [0, 1, 2, 3, 4], 43) != h).all()
    only_f = pd.DataFrame({"f": [np.nan, np.nan]})
    assert len(set(row_hashes(only_f, [0], 1).tolist())) == 1  # NaN equals NaN
    assert len(set(row_hashes(frame, [], 1).tolist())) == 1  # no feature: one block
    nan_and_none = pd.DataFrame({"s": ["x", None, np.nan, pd.NA]})
    hashes = row_hashes(nan_and_none, [0], 1)
    assert hashes[1] == hashes[2] == hashes[3] != hashes[0]  # every missing is the same content


def test_a_missing_cell_is_not_the_same_content_as_zero_or_an_empty_string() -> None:
    floats = pd.DataFrame({"f": [0.0, np.nan, 1.0]})
    h = row_hashes(floats, [0], 1)
    assert len({int(v) for v in h}) == 3
    ints = pd.DataFrame({"i": pd.array([0, None, 1], dtype="Int64")})
    h = row_hashes(ints, [0], 1)
    assert len({int(v) for v in h}) == 3
    strings = pd.DataFrame({"s": ["", None, "0"]})
    h = row_hashes(strings, [0], 1)
    assert len({int(v) for v in h}) == 3
    flags = pd.DataFrame({"b": pd.array([False, None, True], dtype="boolean")})
    h = row_hashes(flags, [0], 1)
    assert len({int(v) for v in h}) == 3


def test_row_hashes_do_not_depend_on_the_process() -> None:
    import subprocess
    import sys

    code = (
        "import pandas as pd;from mlops_factory.quick.split import row_hashes;"
        "f=pd.DataFrame({'s':['a','b','c'],'x':[1.5,2.5,3.5]});"
        "print(row_hashes(f,[0,1],42).tolist())"
    )
    outputs = {
        subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env={"PYTHONHASHSEED": str(seed), "PATH": "/usr/bin"},
        ).stdout
        for seed in (0, 1, 12345)
    }
    assert len(outputs) == 1  # hash randomisation of str does not matter


def test_stratified_counts_are_exact_per_class() -> None:
    sizes = {"a": 1003, "b": 301, "c": 77, "d": 21}
    rng = np.random.default_rng(0)
    y = np.concatenate([np.full(v, k) for k, v in sizes.items()])
    df = pd.DataFrame({"x1": rng.normal(size=len(y)), "x2": rng.normal(size=len(y)), "y": y})
    _request, result, prepared, split_result, assignment = _split(df)
    assert result.task == "multiclass" and split_result.strategy == "stratified"
    for label, size in sizes.items():
        mask = (prepared["y"] == label).to_numpy()
        got = tuple(int(np.sum(assignment[mask] == s)) for s in ("train", "valid", "test"))
        assert got == largest_remainder(size), label
    counts = _counts(assignment)
    assert split_result.counts.model_dump() == {
        "n_train": counts[0],
        "n_valid": counts[1],
        "n_test": counts[2],
    }
    assert sum(counts) == len(df)
    assert split_result.realised_ratios == pytest.approx(tuple(c / len(df) for c in counts))
    assert split_result.minority_counts == tuple(
        min(int(np.sum((prepared["y"] == k).to_numpy() & (assignment == s))) for k in sizes)
        for s in ("train", "valid", "test")
    )
    assert split_result.target_ratios == (0.70, 0.15, 0.15)
    assert isinstance(assignment, np.ndarray) and set(np.unique(assignment)) == {"train", "valid", "test"}


def test_binary_and_regression_realised_ratios_are_within_tolerance() -> None:
    binary = _split(_frame(1000, positives=300))
    assert binary[3].strategy == "stratified" and binary[3].n_groups is None
    assert binary[3].realised_ratios == pytest.approx((0.70, 0.15, 0.15), abs=0.03)
    regression = _split(_frame(997).assign(y=lambda d: d["x1"] * 2.2))
    assert regression[3].strategy == "random" and _counts(regression[4]) == largest_remainder(997)
    assert regression[3].minority_counts == (None, None, None)  # nothing to count in a regression


def test_minority_counts_boundary_3_passes_and_2_fails() -> None:
    def frame(n_minority: int) -> pd.DataFrame:
        n = 200
        rng = np.random.default_rng(0)
        y = np.zeros(n, dtype=int)
        y[:n_minority] = 1
        return pd.DataFrame({"x1": rng.normal(size=n), "y": rng.permutation(y)})

    ok = _split(frame(20))[3]  # 14 / 3 / 3
    assert ok.minority_counts == (14, 3, 3)
    err = _refusal(lambda: _split(frame(17)))  # 12 / 3 / 2
    assert err.reason is Reason.class_too_small and err.exit_code == 1
    # the spare row of the tie goes to valid or to test (by the seed): the other part has 2
    assert err.detail["split"] in ("valid", "test") and err.detail["min_class_count"] == 2
    assert _split(frame(18))[3].minority_counts == (12, 3, 3)


def test_a_class_with_fewer_than_3_rows_in_train_is_refused() -> None:
    n = 300
    rng = np.random.default_rng(0)
    y = np.zeros(n, dtype=int)
    y[:3] = 1  # 3 rows: 2 / 0 / 1 or similar
    df = pd.DataFrame({"x1": rng.normal(size=n), "y": rng.permutation(y)})
    err = _refusal(lambda: _split(df))
    assert err.reason is Reason.class_too_small and err.exit_code == 1


# ======================================================================= A02-S2 split: time


def test_time_split_cuts_by_row_ratio_with_the_newest_rows_in_test() -> None:
    n = 400
    t = pd.date_range("2024-01-01", periods=n, freq="D")
    df = _frame(n).assign(t=t.astype(str))
    df = df.assign(rid=np.arange(n))
    shuffled = _shuffled(df, 2)
    _request, _result, prepared, split_result, assignment = _split(
        shuffled, time_column="t", exclude=("rid",)
    )
    assert split_result.strategy == "time"
    assert _counts(assignment) == largest_remainder(n) == (280, 60, 60)
    times = pd.to_datetime(prepared["t"])
    for left, right in (("train", "valid"), ("valid", "test"), ("train", "test")):
        assert times[assignment == left].max() <= times[assignment == right].min()
    assert times[assignment == "test"].min() == t[340]  # the newest 15%
    assert split_result.realised_ratios == (0.7, 0.15, 0.15)


def test_time_split_works_with_a_numeric_time_column_and_a_missing_time_sorts_last() -> None:
    n = 300
    df = _frame(n).assign(t=np.arange(n, dtype=float), rid=np.arange(n))
    df.loc[[0, 1, 2], "t"] = np.nan  # unknown time: treated as newest
    _, _, prepared, _, assignment = _split(df, time_column="t", exclude=("rid",))
    assert (assignment[[0, 1, 2]] == "test").all()  # never trained on as if known
    known = prepared["t"].notna().to_numpy()
    for left, right in (("train", "valid"), ("valid", "test")):
        assert (
            prepared["t"][(assignment == left) & known].max()
            <= prepared["t"][(assignment == right) & known].min()
        )
    assert _counts(assignment) == largest_remainder(n)


def test_time_ties_are_cut_by_row_order_and_by_ratio_not_by_time() -> None:
    n = 200
    df = _frame(n).assign(t="2024-05-05 10:00:00")  # every row has the same time
    _, _, _prepared, _result, assignment = _split(df, time_column="t")
    order = np.array(["train"] * 140 + ["valid"] * 30 + ["test"] * 30)
    assert (assignment == order).all()  # the original row number breaks the tie
    reversed_frame = df.iloc[::-1].reset_index(drop=True)
    _, _, _, _, assignment2 = _split(reversed_frame, time_column="t")
    assert (assignment2 == order).all()  # by position, so the last rows of the original are now first
    two_days = _frame(n).assign(t=np.where(np.arange(n) < 100, "2024-01-01", "2024-01-02"))
    _, _, _, _, a3 = _split(two_days, time_column="t")
    assert _counts(a3) == (140, 30, 30)  # the 15% is by rows, even though the day is cut


def test_time_split_checks_the_size_and_class_rules_too() -> None:
    n = 60
    df = _frame(n).assign(t=np.arange(n))
    err = _refusal(lambda: _split(df, time_column="t"))
    assert err.reason is Reason.split_too_small
    skew = _frame(300, positives=12).assign(t=np.arange(300))
    skew["y"] = 0
    skew.loc[range(250, 258), "y"] = 1  # the minority lives in the newest rows: none in train or valid
    err = _refusal(lambda: _split(skew, time_column="t"))
    assert err.reason is Reason.class_too_small


# ======================================================================= A02-S2 split: groups


def test_groups_are_never_split_and_are_assigned_whole() -> None:
    n = 900
    rng = np.random.default_rng(0)
    g = rng.integers(0, 90, n)
    df = _frame(n).assign(g=g)
    _request, _result, _prepared, split_result, assignment = _split(df, group_column="g")
    assert split_result.strategy == "group" and split_result.n_groups == len(np.unique(g))
    frame = pd.DataFrame({"g": g, "a": assignment})
    assert (frame.groupby("g")["a"].nunique() == 1).all()
    assert split_result.realised_ratios == pytest.approx((0.70, 0.15, 0.15), abs=0.10)
    assert sum(_counts(assignment)) == n


def test_group_split_follows_the_hash_order_of_the_groups() -> None:
    n_groups = 60
    g = np.repeat(np.arange(n_groups), 10)  # 600 rows, 10 per group
    df = _frame(600).assign(g=g)
    req, result, prepared, _split_result, assignment = _split(df, group_column="g")
    hashes = row_hashes(prepared, [result.roles.group_column.position], req.seed)  # type: ignore[union-attr]
    order = [
        grp for grp, _ in sorted(((grp, hashes[g == grp][0]) for grp in range(n_groups)), key=lambda p: p[1])
    ]
    labels = ["train" if i < 42 else "valid" if i < 51 else "test" for i in range(n_groups)]  # 420/90/90 rows
    expected = {grp: labels[i] for i, grp in enumerate(order)}
    assert all(assignment[g == grp][0] == expected[grp] for grp in range(n_groups))


def _crafted_group_frame(sizes_in_hash_order: list[int], seed: int = 42) -> pd.DataFrame:
    """Groups whose sizes are given in the hash order the split will use (so the outcome is decided here)."""
    n_groups = len(sizes_in_hash_order)
    probe = pd.DataFrame({"g": np.arange(n_groups)})
    hashes = row_hashes(probe, [0], seed)
    rank_of_group = np.argsort(np.argsort(hashes, kind="stable"), kind="stable")
    size_of_group = [sizes_in_hash_order[rank_of_group[k]] for k in range(n_groups)]
    g = np.repeat(np.arange(n_groups), size_of_group)
    rng = np.random.default_rng(0)
    n = len(g)
    return pd.DataFrame(
        {"x1": rng.normal(size=n), "x2": rng.normal(size=n), "y": rng.permutation(np.arange(n) % 2), "g": g}
    )


def test_an_unbalanced_group_split_is_refused() -> None:
    err = _refusal(lambda: _split(_crafted_group_frame([830, 85, 85]), group_column="g"))
    assert err.reason is Reason.group_split_unbalanced and err.exit_code == 1  # train 83%, valid 8.5%
    assert CANARY not in _everything_about(err)
    ok = _split(_crafted_group_frame([420, 90, 90, 100, 100, 100, 100]), group_column="g")[3]
    assert ok.strategy == "group"
    just_inside = _split(_crafted_group_frame([790, 105, 105]), group_column="g")[
        3
    ]  # 9 points off train: inside
    assert just_inside.realised_ratios[0] == pytest.approx(0.79)
    at_ten = _refusal(
        lambda: _split(_crafted_group_frame([800, 100, 100]), group_column="g")
    )  # exactly 10 points
    assert at_ten.reason is Reason.group_split_unbalanced


def test_the_group_rule_is_ten_points_and_the_others_three() -> None:
    # a 10-point drift is fine for groups only; a block of equal rows cannot be cut and drifts the ratio
    result = _split(_crafted_group_frame([760, 120, 120]), group_column="g")[3]
    assert result.realised_ratios[0] == pytest.approx(0.76)
    rng = np.random.default_rng(0)
    n = 200
    heavy = pd.DataFrame({"x1": rng.normal(size=n), "y": rng.normal(size=n)})
    heavy.loc[:99, "x1"] = 1.0  # 100 rows with the same features (not cuttable): half the data is one block
    outcomes = set()
    for seed in range(25):
        try:
            _, _, _, res, assignment = _split(heavy, seed=seed)
        except QuickError as err:
            outcomes.add(err.reason.value)
            assert err.reason in (Reason.split_invariant_violated, Reason.split_too_small)
        else:
            block = assignment[:100]
            assert len(set(block)) == 1  # the block is never cut
            outcomes.add("ok")
            assert res.realised_ratios == pytest.approx((0.7, 0.15, 0.15), abs=0.03 + 1 / n)
    assert "split_invariant_violated" in outcomes  # some seeds put the block where the ratio cannot hold


def test_a_group_split_still_checks_the_class_counts() -> None:
    n = 600
    g = np.repeat(np.arange(60), 10)
    y = np.zeros(n, dtype=int)
    y[:5] = 1  # all five in the first group
    df = pd.DataFrame({"x1": np.random.default_rng(0).normal(size=n), "y": y, "g": g})
    err = _refusal(lambda: _split(df, group_column="g"))
    assert err.reason is Reason.class_too_small


# ======================================================================= A02-S2 split: refusals and guards


def test_the_time_order_invariant_check_catches_a_reversal() -> None:
    keys = np.arange(10, dtype=float)
    good = np.array([0, 0, 0, 0, 0, 0, 1, 1, 2, 2], dtype=np.int8)
    qsplit._check_time_order(keys, good)  # train <= valid <= test: fine
    for bad in (
        np.array([0, 0, 0, 0, 0, 1, 0, 1, 2, 2], dtype=np.int8),  # a train row newer than a valid row
        np.array([0, 0, 0, 0, 0, 0, 1, 2, 1, 2], dtype=np.int8),  # a valid row newer than a test row
        np.array([2, 0, 0, 0, 0, 0, 1, 1, 2, 2], dtype=np.int8),  # a test row older than everything
    ):
        err = _refusal(lambda b=bad: qsplit._check_time_order(keys, b))
        assert err.reason is Reason.split_invariant_violated and err.exit_code == 1
    with_missing = np.array([0, 0, 0, 0, 0, 0, 1, 1, 2, 2], dtype=np.int8)
    unknown = keys.copy()
    unknown[[0, 7]] = np.nan  # a row whose time is unknown does not take part in the order
    qsplit._check_time_order(unknown, with_missing)


def test_the_group_invariant_check_catches_a_group_in_two_splits() -> None:
    hashes = np.array([5, 5, 6, 6, 7, 7], dtype=np.uint64)
    qsplit._check_groups_not_crossing(hashes, np.array([0, 0, 1, 1, 2, 2], dtype=np.int8))
    err = _refusal(
        lambda: qsplit._check_groups_not_crossing(hashes, np.array([0, 1, 1, 1, 2, 2], dtype=np.int8))
    )
    assert err.reason is Reason.split_invariant_violated and err.exit_code == 1


def test_the_duplicate_invariant_check_catches_equal_rows_in_two_splits() -> None:
    u = np.array([0.1, 0.1, 0.5, 0.5, 0.9])
    classes = np.array([0, 0, 0, 1, 1])
    qsplit._check_duplicates_not_crossing(u, classes, np.array([0, 0, 1, 2, 2], dtype=np.int8))
    # rows 2 and 3 have equal features but different classes: a stratified split may separate them
    err = _refusal(
        lambda: qsplit._check_duplicates_not_crossing(u, classes, np.array([0, 1, 1, 2, 2], dtype=np.int8))
    )
    assert err.reason is Reason.split_invariant_violated
    err = _refusal(
        lambda: qsplit._check_duplicates_not_crossing(u, None, np.array([0, 0, 1, 2, 2], dtype=np.int8))
    )
    assert err.reason is Reason.split_invariant_violated  # without classes, rows 2 and 3 must stay together


def test_the_ratio_check_has_a_3_point_tolerance_with_rounding_and_10_for_groups() -> None:
    check = qsplit._check_ratios
    assert check([70, 15, 15], 100, "stratified", 1) == (0.7, 0.15, 0.15)
    check([73, 12, 15], 100, "random", 0)  # exactly 3 points off with no stratum rounding
    err = _refusal(lambda: check([74, 11, 15], 100, "random", 0))
    assert err.reason is Reason.split_invariant_violated and err.exit_code == 1
    check([74, 11, 15], 100, "stratified", 1)  # one row of rounding per stratum is allowed on top
    err = _refusal(lambda: check([74, 11, 15], 100, "stratified", 0))
    assert err.reason is Reason.split_invariant_violated
    check([79, 10, 11], 100, "group", 1)  # 9 points
    for counts in ([80, 10, 10], [60, 20, 20], [70, 30, 0]):
        err = _refusal(lambda c=counts: check(c, 100, "group", 1))
        assert err.reason is Reason.group_split_unbalanced and err.exit_code == 1
    check([10, 10, 80], 100, "time", 1)  # a time split is cut by rows: the ratio is not rechecked


def test_a_split_that_is_too_small_is_refused() -> None:
    err = _refusal(lambda: _split(_frame(60).assign(y=lambda d: d["x1"])))  # 42 / 9 / 9
    assert err.reason is Reason.split_too_small and err.exit_code == 1
    assert err.detail["n_valid"] == 9 and err.detail["n_test"] == 9
    ok = _split(_frame(70).assign(y=lambda d: d["x1"]))[3]  # 49 / 11 / 10: the smallest run
    assert (ok.counts.n_train, ok.counts.n_valid, ok.counts.n_test) == (49, 11, 10)


def test_the_smallest_runnable_data_is_about_70_rows() -> None:
    sizes = {}
    for n in range(50, 75):
        df = _frame(n).assign(y=lambda d: d["x1"] * 1.7)
        try:
            sizes[n] = _split(df)[3].counts.n_test
        except QuickError as err:
            assert err.reason is Reason.split_too_small
            sizes[n] = None
    runnable = [n for n, v in sizes.items() if v is not None]
    assert min(runnable) == 65 and runnable == list(range(65, 75))  # a regression table: about 70 rows
    assert sizes[70] == 10


def test_the_size_check_has_limits_20_10_10() -> None:
    qsplit._check_sizes([20, 10, 10])
    for counts in ([19, 10, 10], [20, 9, 10], [20, 10, 9], [100, 0, 0]):
        err = _refusal(lambda c=counts: qsplit._check_sizes(c))
        assert err.reason is Reason.split_too_small and err.exit_code == 1


def test_a_split_with_a_train_under_20_rows_is_refused() -> None:
    df = _frame(25).assign(y=lambda d: d["x1"])
    req = _req()
    result, _prepared = profile_frame(_frame(60).assign(y=lambda d: d["x1"]), req, LITE)
    err = _refusal(lambda: make_split(df, result.roles, req, result))  # a frame the profile would not admit
    assert err.reason is Reason.split_too_small and err.exit_code == 1


def test_time_and_group_columns_together_are_refused_with_64() -> None:
    n = 300
    df = _frame(n).assign(t=np.arange(n), g=np.arange(n) % 10)
    req, result, prepared = _profile(df, time_column="t")
    group_only = _profile(df, group_column="g")[1]
    both = result.roles.model_copy(update={"group_column": group_only.roles.group_column})
    err = _refusal(lambda: make_split(prepared, both, req, result))
    assert err.reason is Reason.time_group_conflict and err.exit_code == 64
    loose = QuickRequest.model_construct(
        **{**req.model_dump(), "group_column": "g"}
    )  # bypass the request check
    err = _refusal(lambda: make_split(prepared, result.roles, loose, result))
    assert err.reason is Reason.time_group_conflict and err.exit_code == 64
    with pytest.raises(QuickError) as built:
        QuickRequest(data="x.csv", target="y", time_column="t", group_column="g")
    assert built.value.reason is Reason.time_group_conflict and built.value.exit_code == 64


def test_strategy_priority_is_time_then_group_then_class_then_random() -> None:
    n = 300
    df = _frame(n).assign(t=np.arange(n), g=np.arange(n) % 30)
    assert _split(df, time_column="t")[3].strategy == "time"
    assert _split(df, group_column="g")[3].strategy == "group"
    assert _split(df)[3].strategy == "stratified"
    assert _split(df.assign(y=lambda d: d["x1"]))[3].strategy == "random"
    assert _split(df.assign(y=lambda d: d["x1"]), time_column="t")[3].strategy == "time"


def test_the_split_result_holds_aggregates_only() -> None:
    df = _canary_frame()
    df = pd.concat([df] * 3, ignore_index=True)
    df["y"] = np.tile(np.arange(240) % 2, 3)
    df["cat_c"] = np.tile(df["cat_c"].to_numpy()[:240], 3)
    _, _result, _prepared, split_result, assignment = _split(df, exclude=("ids",))
    text = _everything_about(split_result)
    assert CANARY not in text
    assert set(split_result.model_dump()) == {
        "strategy",
        "seed",
        "counts",
        "target_ratios",
        "realised_ratios",
        "minority_counts",
        "n_groups",
        "assignment_digest",
    }
    assert set(np.unique(assignment)) <= {"train", "valid", "test"}


def test_refusals_of_the_split_hold_no_value() -> None:
    skew = _canary_frame().assign(y=lambda d: np.where(np.arange(len(d)) < 3, f"{CANARY}a", f"{CANARY}b"))
    err = _refusal(lambda: _split(skew))
    assert err.reason is Reason.class_too_small and CANARY not in _everything_about(err)
    small = _canary_frame().iloc[:60]
    err = _refusal(lambda: _split(small.assign(y=lambda d: d["x1"])))
    assert CANARY not in _everything_about(err)


# ======================================================================= A02-S3 screen


def _screen_frame(n: int = 2000, seed: int = 0, task: str = "binary") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    if task == "binary":
        y = _binary_y(n, n // 5, rng)
    elif task == "multiclass":
        y = rng.choice([0, 1, 2], n, p=[0.5, 0.3, 0.2])
    else:
        y = rng.normal(size=n) * 3 + 10
    return pd.DataFrame(
        {
            "noise1": rng.normal(size=n),
            "noise2": rng.integers(0, 50, n).astype(float),
            "cat": rng.choice(list("abcde"), n),
            "y": y,
        }
    )


def _run_screen(
    df: pd.DataFrame, req: QuickRequest | None = None, **kw: Any
) -> tuple[ScreenResult, ColumnRoles, ProfileResult]:
    request = req or _req()
    result, prepared = profile_frame(df, request, LITE)
    _split_result, assignment = make_split(prepared, result.roles, request, result)
    return screen(prepared, assignment, result.roles, request, result, **kw), result.roles, result


def _names(refs: Any) -> set[str]:
    return {r.name for r in refs}


def test_screen_finds_a_column_equal_to_the_target() -> None:
    df = _screen_frame()
    df["copy_int"] = df["y"]
    df["copy_text"] = df["y"].astype(str)
    out, _, _ = _run_screen(df)
    assert _names(out.target_reproduction) == {"copy_int", "copy_text"}
    assert all(c.reason is ExclusionReason.target_reproduction for c in out.target_reproduction)
    words = np.where(df["y"] == 1, "yes", "no")
    text_target = df.assign(y=words, copy_str=words)
    assert _names(_run_screen(text_target)[0].target_reproduction) >= {"copy_str"}


def test_screen_finds_a_monotone_function_of_the_target() -> None:
    df = _screen_frame(task="regression")
    df["double"] = df["y"] * 2 + 1
    df["cube"] = (df["y"] - 10) ** 3
    df["flipped"] = -df["y"]
    df["exp"] = np.exp(df["y"] / 10)
    df["with_nan"] = np.where(np.arange(len(df)) % 7 == 0, np.nan, df["y"] * 5)
    df["noisy"] = df["y"] + np.random.default_rng(1).normal(size=len(df)) * 0.5  # not perfectly monotone
    out, _, _ = _run_screen(df)
    assert _names(out.target_reproduction) == {"double", "cube", "flipped", "exp", "with_nan"}
    assert "noisy" not in _names(out.target_reproduction)


def test_screen_finds_a_low_cardinality_column_that_determines_the_target() -> None:
    df = _screen_frame(task="multiclass")
    mapping = {0: "p", 1: "q", 2: "r"}
    df["code"] = df["y"].map(mapping)  # one value per class
    df["split_code"] = (
        df["y"]
        .map({0: "a1", 1: "b1", 2: "c1"})
        .where(np.arange(len(df)) % 2 == 0, df["y"].map({0: "a2", 1: "b2", 2: "c2"}))
    )
    df["code_nan"] = df["code"].where(np.arange(len(df)) % 5 != 0)  # a missing cell does not hide it
    df["partial"] = np.where(np.arange(len(df)) % 100 == 0, "p", df["code"])  # one class has a stray value
    out, _, _ = _run_screen(df)
    assert _names(out.target_reproduction) >= {"code", "split_code", "code_nan"}
    assert "partial" not in _names(out.target_reproduction)
    assert "cat" not in _names(out.target_reproduction)


def test_screen_does_not_flag_low_cardinality_noise_or_high_cardinality_columns() -> None:
    df = _screen_frame()
    df["ids_ish"] = np.random.default_rng(3).permutation(len(df)).astype(float)  # unique floats
    out, _, _ = _run_screen(df)
    assert out.target_reproduction == () and out.leak_suspects == ()
    assert out.columns_checked == len([c for c in df.columns if c != "y"])
    assert out.time_cut is False and out.warnings == ()


def test_screen_skips_an_all_missing_column() -> None:
    df = _screen_frame()
    roles_df = df.assign(empty=np.nan)
    req = _req()
    result, prepared = profile_frame(roles_df, req, LITE)
    assert "empty" in _excluded(result)  # the profile already excluded it (high_missing) ...
    _split_result, assignment = make_split(prepared, result.roles, req, result)
    forced = result.roles.model_copy(update={"features": (*result.roles.features, _ref(result, "empty"))})
    out = screen(
        prepared, assignment, forced, req, result
    )  # ... and screen skips it when it is handed one anyway
    assert "empty" not in _names(out.target_reproduction) and "empty" not in _names(out.leak_suspects)
    assert out.columns_checked == len(result.roles.features)


def _ref(result: ProfileResult, name: str) -> Any:
    from mlops_factory.quick.results import ColumnRef

    return ColumnRef(position=_decision(result, name).position, name=name)


def test_screen_warns_for_a_binary_leak_and_keeps_the_column() -> None:
    n = 2000
    df = _screen_frame(n)
    rng = np.random.default_rng(2)
    df["leaky"] = df["y"] * 10.0 + rng.uniform(-1, 1, n)  # a gap between the classes: perfect for a stump
    df["weak"] = df["y"] * 0.6 + rng.normal(size=n)  # a real but weak signal
    out, roles, _ = _run_screen(df)
    assert _names(out.leak_suspects) == {"leaky"}
    assert out.target_reproduction == ()  # not monotone with the target in the Spearman sense: it stays
    assert WarningCode.leak_suspect.value in _warning_codes(out)
    assert next(w for w in out.warnings if w.code is WarningCode.leak_suspect).count == 1
    kept = apply_screen(roles, out)
    assert "leaky" in _names(kept.features)  # the column is kept: a warning only


def test_screen_warns_for_a_multiclass_leak() -> None:
    n = 2400
    df = _screen_frame(n, task="multiclass")
    rng = np.random.default_rng(2)
    df["leaky"] = df["y"] * 5.0 + rng.uniform(-1, 1, n)
    out, _, _ = _run_screen(df)
    assert _names(out.leak_suspects) == {"leaky"}


def test_screen_warns_for_a_regression_leak_by_r2_alone() -> None:
    n = 2400
    df = _screen_frame(n, task="regression")
    rng = np.random.default_rng(2)
    y = df["y"].to_numpy()
    # an invertible but not monotone function of the target (so Spearman does not see it): a stump finds it
    df["leaky"] = np.where(y > 10, 200.0 - y, y) + rng.normal(size=n) * 0.01
    df["weak"] = df["y"] * 0.1 + rng.normal(size=n) * 5
    out, _, _ = _run_screen(df)
    assert "leaky" in _names(out.leak_suspects) and out.target_reproduction == ()
    assert "weak" not in _names(out.leak_suspects)


def test_screen_does_not_warn_for_a_strong_but_imperfect_signal() -> None:
    n = 4000
    rng = np.random.default_rng(7)
    binary = _screen_frame(n)
    binary["strong"] = binary["y"] * 3.0 + rng.normal(size=n)  # AP around 0.8
    assert _run_screen(binary)[0].leak_suspects == ()
    multiclass = _screen_frame(n, task="multiclass")
    multiclass["strong"] = multiclass["y"] * 2.0 + rng.normal(size=n) * 0.5  # accuracy around 0.85
    assert _run_screen(multiclass)[0].leak_suspects == ()
    regression = _screen_frame(n, task="regression")
    regression["strong"] = regression["y"] + rng.normal(size=n) * 1.5  # R2 around 0.8
    assert _run_screen(regression)[0].leak_suspects == ()


def test_screen_flags_an_exact_copy_that_no_cardinality_rule_would_catch() -> None:
    # 12 train rows with 8 distinct class labels: 8/12 distinct is not "low cardinality", and a string is not
    # a number, so only the equality rule can see that the column is the target
    rng = np.random.default_rng(0)
    base = pd.DataFrame({"y": np.tile(["a", "b", "c"], 100), "c": rng.normal(size=300)})
    request = _req()
    result, _ = profile_frame(base, request, LITE)
    labels = np.array(list("abcdefgh") + list("abcd"))
    train = pd.DataFrame({"y": labels, "c": rng.normal(size=12), "same": labels})
    roles = result.roles.model_copy(update={"features": (_ref_at(1, "c"), _ref_at(2, "same"))})
    out = screen(train, np.full(len(train), "train"), roles, request, result)
    assert _names(out.target_reproduction) == {"same"}


def _ref_at(position: int, name: str) -> Any:
    from mlops_factory.quick.results import ColumnRef

    return ColumnRef(position=position, name=name)


def test_screen_warns_for_a_leak_when_the_positive_label_is_the_majority() -> None:
    n = 3000
    rng = np.random.default_rng(4)
    y = _binary_y(n, int(n * 0.9), rng)  # {0, 1} with 90% ones: the positive label is 1, the majority
    df = pd.DataFrame({"a": rng.normal(size=n), "y": y})
    df["leaky"] = y * 10.0 + rng.uniform(-1, 1, n)
    out, _, result = _run_screen(df)
    assert result.positive_label == "1" and result.class_counts[0].label == "1"
    assert _names(out.leak_suspects) == {
        "leaky"
    }  # judged on the rare class, so the 0.9 prior does not hide it


def test_screen_does_not_warn_for_noise_a_weak_signal_or_a_99_percent_majority() -> None:
    n = 4000
    rng = np.random.default_rng(0)
    y = np.where(rng.random(n) < 0.99, 0, rng.integers(1, 3, n))  # 99% majority, two rare classes
    df = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.integers(0, 80, n).astype(float),
            "c": rng.choice(list("xyzw"), n),
            "y": y,
        }
    )
    out, _, result = _run_screen(df)
    assert result.task == "multiclass" and out.leak_suspects == () and out.target_reproduction == ()
    binary = _screen_frame(n)
    assert _run_screen(binary)[0].leak_suspects == ()
    rare = _screen_frame(n).assign(y=lambda d: (np.arange(len(d)) % 100 == 0).astype(int))
    assert _run_screen(rare)[0].leak_suspects == ()  # AP of noise stays near the 1% prior
    reg = _screen_frame(n, task="regression")
    assert _run_screen(reg)[0].leak_suspects == ()


def _flipped_copy(y: np.ndarray[Any, Any], rng: np.random.Generator, rate: float) -> np.ndarray[Any, Any]:
    """The target with a small share of cells replaced by another class: not an exact copy."""
    flip = rng.random(len(y)) < rate
    return np.where(flip, (y + 1) % 3, y)


def test_screen_needs_a_clear_gain_over_the_dummy() -> None:
    n = 6000
    rng = np.random.default_rng(0)
    for probabilities, warns in (([0.97, 0.015, 0.015], False), ([0.6, 0.2, 0.2], True)):
        y = rng.choice([0, 1, 2], n, p=probabilities)
        df = pd.DataFrame(
            {"a": rng.normal(size=n), "nearly": _flipped_copy(y, rng, 0.004).astype(float), "y": y}
        )
        out, _, result = _run_screen(df)
        assert result.task == "multiclass" and out.target_reproduction == ()
        # accuracy ~0.996 on the probe: a clear gain over a 0.6 dummy, but not 0.05 over a 0.97 dummy
        assert (_names(out.leak_suspects) == {"nearly"}) is warns, probabilities


def test_screen_reads_the_train_rows_only() -> None:
    n = 2400
    df = _screen_frame(n)
    df["leaky"] = df["y"] * 10.0 + np.random.default_rng(2).uniform(-1, 1, n)
    df["vt_leak"] = np.random.default_rng(3).normal(size=n)
    df["vt_copy"] = np.random.default_rng(4).normal(size=n)
    req = _req()
    result, prepared = profile_frame(df, req, LITE)
    _split_result, assignment = make_split(prepared, result.roles, req, result)
    outside = assignment != "train"
    assert outside.sum() > 600 and (assignment == "train").sum() > 1600
    # a perfect leak and an exact copy of the target exist in valid and test only; train holds noise there
    planted = prepared.copy()
    planted.loc[outside, "vt_leak"] = planted.loc[outside, "y"] * 10.0 + 0.1
    planted.loc[outside, "vt_copy"] = planted.loc[outside, "y"].astype(float)
    base = screen(planted, assignment, result.roles, req, result)
    assert _names(base.leak_suspects) == {"leaky"}  # the train rows are read ...
    assert "vt_leak" not in _names(base.leak_suspects) | _names(
        base.target_reproduction
    )  # ... valid/test not
    assert "vt_copy" not in _names(base.leak_suspects) | _names(base.target_reproduction)
    # whatever valid and test hold (other targets, other columns altogether) the result is the same
    for scramble in ("target", "columns", "both"):
        frame = planted.copy()
        if scramble in ("target", "both"):
            frame.loc[outside, "y"] = 1 - frame.loc[outside, "y"]
        if scramble in ("columns", "both"):
            for name in ("noise1", "noise2", "leaky", "vt_leak", "vt_copy"):
                frame.loc[outside, name] = 1e9
            frame.loc[outside, "cat"] = "zzz"
        assert screen(frame, assignment, result.roles, req, result).model_dump() == base.model_dump()
    # the check bites: the same change to the TRAIN rows does change the result
    changed = planted.copy()
    changed.loc[~outside, "y"] = 1 - changed.loc[~outside, "y"]
    assert changed.loc[~outside, "y"].mean() != planted.loc[~outside, "y"].mean()
    assert _names(screen(changed, assignment, result.roles, req, result).leak_suspects) == {"leaky"}
    changed.loc[~outside, "leaky"] = np.random.default_rng(9).normal(size=int((~outside).sum()))
    assert "leaky" not in _names(screen(changed, assignment, result.roles, req, result).leak_suspects)


def test_screen_refuses_an_assignment_that_does_not_belong_to_the_frame() -> None:
    df = _screen_frame(1200)
    req = _req()
    result, prepared = profile_frame(df, req, LITE)
    _split_result, assignment = make_split(prepared, result.roles, req, result)
    for wrong in (assignment[:-1], np.concatenate([assignment, assignment[:1]]), assignment.reshape(-1, 1)):
        err = _refusal(lambda w=wrong: screen(prepared, w, result.roles, req, result))
        assert err.reason is Reason.internal_error and err.detail["why"] == "assignment_length"
    # the positions of a train-only slice are not the positions of the frame: handing the train slice with
    # the full assignment is the misuse that the signature now rules out
    train = prepared[assignment == "train"].reset_index(drop=True)
    err = _refusal(lambda: screen(train, assignment, result.roles, req, result))
    assert err.reason is Reason.internal_error


def test_final_roles_applies_the_screen_to_the_profile_roles() -> None:
    df = _screen_frame().assign(copy=lambda d: d["y"])
    req = _req()
    result, prepared = profile_frame(df, req, LITE)
    _split_result, assignment = make_split(prepared, result.roles, req, result)
    out = screen(prepared, assignment, result.roles, req, result)
    final = final_roles(result, out)
    assert final == apply_screen(result.roles, out)
    assert "copy" in _names(result.roles.features) and "copy" not in _names(final.features)  # pre vs post
    assert {e.name: e.reason for e in final.excluded}["copy"] is ExclusionReason.target_reproduction
    empty = ScreenResult(columns_checked=0)
    assert final_roles(result, empty) == result.roles


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_screen_survives_infinite_and_huge_values(task: str) -> None:
    n = 1500
    rng = np.random.default_rng(5)
    df = _screen_frame(n, task=task)
    plus = rng.normal(size=n)
    plus[::7] = np.inf
    minus = rng.normal(size=n)
    minus[::11] = -np.inf
    huge = rng.normal(size=n) * 1e300  # beyond float32
    huge[::13] = 3.5e38
    both = np.where(np.arange(n) % 2 == 0, np.inf, -np.inf)
    df["plus_inf"], df["minus_inf"], df["huge"], df["both_inf"] = plus, minus, huge, both
    out, roles, _ = _run_screen(df)
    assert out.columns_checked == len(roles.features) == 7 and out.time_cut is False
    assert out.target_reproduction == ()


class _Clock:
    def __init__(self, step: float) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        value = self.now
        self.now += self.step
        return value


def test_screen_stops_at_20_percent_of_the_minutes() -> None:
    df = _screen_frame(1200)
    req = _req(minutes=1)  # 20% of one minute: 12 seconds
    clock = _Clock(5.0)  # the first call is the start (0), then 5, 10, 15 ...
    out, roles, _ = _run_screen(df, req, clock=clock)
    assert (
        out.time_cut is True and out.columns_checked == 2
    )  # 5 s and 10 s are inside the budget, 15 s is not
    assert WarningCode.screen_time_cut.value in _warning_codes(out)
    assert len(roles.features) == 3
    slow = _Clock(0.001)
    full = _run_screen(df, req, clock=slow)[0]
    assert full.time_cut is False and full.columns_checked == 3 and full.warnings == ()


def test_screen_budget_can_be_given_directly_and_zero_checks_nothing() -> None:
    out, _, _ = _run_screen(_screen_frame(1200), budget_seconds=0.0)
    assert out.time_cut is True and out.columns_checked == 0 and out.target_reproduction == ()
    assert [w.code for w in out.warnings] == [WarningCode.screen_time_cut]
    assert _run_screen(_screen_frame(1200), _req(minutes=10))[0].time_cut is False


def test_screen_calls_the_kill_switch_before_each_column_and_stops_when_it_raises() -> None:
    df = _screen_frame(1200)
    calls = {"n": 0}

    def before() -> None:
        calls["n"] += 1

    out, roles, _ = _run_screen(df, before_check=before)
    assert calls["n"] == len(roles.features) == out.columns_checked

    stop_after = {"n": 0}

    def kill() -> None:
        stop_after["n"] += 1
        if stop_after["n"] == 2:
            raise QuickError(Reason.kill_switch_set)

    err = _refusal(lambda: _run_screen(df, before_check=kill))
    assert err.reason is Reason.kill_switch_set and err.exit_code == 75
    assert stop_after["n"] == 2  # nothing is checked after the switch is set

    class Custom(Exception):
        pass

    def odd() -> None:
        raise Custom("x")

    with pytest.raises(Custom):
        _run_screen(df, before_check=odd)  # an exception from the check is not rewrapped


def test_apply_screen_moves_the_columns_to_the_excluded_list() -> None:
    df = _screen_frame().assign(copy=lambda d: d["y"])
    out, roles, _ = _run_screen(df)
    after = apply_screen(roles, out)
    assert "copy" not in _names(after.features) and "copy" in {e.name for e in after.excluded}
    assert {e.reason for e in after.excluded if e.name == "copy"} == {ExclusionReason.target_reproduction}
    assert _names(after.features) == _names(roles.features) - {"copy"}
    assert after.target == roles.target and apply_screen(roles, ScreenResult(columns_checked=0)) == roles
    positions = [e.position for e in after.excluded]
    assert positions == sorted(positions)


def test_screen_is_deterministic() -> None:
    df = _screen_frame(2000).assign(
        leaky=lambda d: d["y"] * 10.0 + np.random.default_rng(2).uniform(-1, 1, len(d))
    )
    first = _run_screen(df)[0]
    second = _run_screen(df.copy())[0]
    assert first.model_dump() == second.model_dump() and first.digest() == second.digest()


def test_the_screen_result_holds_no_value() -> None:
    n = 600
    rng = np.random.default_rng(0)
    y = np.where(rng.random(n) < 0.5, "ok_a", "ok_b")
    df = pd.DataFrame({"y": y, "noise": rng.normal(size=n)})
    df["cat_c"] = np.where(y == "ok_a", f"{CANARY}-red", f"{CANARY}-blue")  # determines the target
    df["copy_c"] = y
    df[f"bad|{CANARY}"] = np.where(y == "ok_a", 1.0, 5.0) + rng.uniform(-1, 1, n)
    out, _, _ = _run_screen(df)
    assert _names(out.target_reproduction) == {"cat_c", "copy_c"}
    assert _names(out.leak_suspects) == {"col_4"}  # the unsafe name is shown as its position
    text = _everything_about(out) + repr(out)
    assert CANARY not in text and "bad|" not in text


def test_an_unexpected_error_in_the_screen_becomes_internal_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class Boom(Exception):
        pass

    def explode(*_: Any, **__: Any) -> Any:
        raise Boom(f"cell {CANARY}")

    monkeypatch.setattr(qprofile, "_leak_suspect", explode)
    err = _refusal(lambda: _run_screen(_screen_frame(800)))
    assert err.reason is Reason.internal_error and err.detail["exception"] == "Boom"
    assert CANARY not in _everything_about(err) and err.__suppress_context__


# ======================================================================= review fixes (A02-fix)


def _strings_frame(n: int, **columns: Any) -> pd.DataFrame:
    return _frame(n).assign(**columns)


def test_a_time_of_day_is_not_a_date_and_nothing_is_stamped_with_today() -> None:
    n = 300
    rng = np.random.default_rng(0)
    clock = [f"{h:02d}:{m:02d}" for h, m in zip(rng.integers(0, 24, n), rng.integers(0, 60, n), strict=True)]
    df = _strings_frame(n, hour=clock, hms=[c + ":15" for c in clock])
    result, prepared = _profile(df)[1:]
    for name in ("hour", "hms"):
        assert _decision(result, name).dtype_kind == "object", name
        assert prepared[name].dtype == object and prepared[name].tolist() == df[name].tolist(), name
        assert name not in _excluded(result), (
            name
        )  # not even "date-like but unparsed": it is a plain category
    # as the time column it is refused, with a reason that names the column and no value
    err = _refusal(lambda: _profile(df, time_column="hour"))
    assert err.reason is Reason.datetime_unparsed and err.exit_code == 1 and err.detail["column"] == "hour"
    # a column of dates and times of day: the times do not become today
    mixed = ["2024-03-01"] * 200 + clock[:100]
    parsed_status = qprofile._datetime_strings(pd.Series(mixed))
    assert parsed_status == (
        "unparsed",
        None,
    )  # two thirds of the cells have a date: date-like but not parsed


def test_age_brackets_scores_and_fractions_are_plain_features_not_dates() -> None:
    n = 300
    rng = np.random.default_rng(1)
    df = _strings_frame(
        n,
        age=rng.choice(["18-25", "26-35", "36-45", "46-60"], n),
        score=rng.choice(["2:1", "1:0", "3:2", "0:0", "1:1"], n),
        frac=rng.choice(["1/2", "3/4", "5/6"], n),
        ratio=rng.choice(["10-12", "1-2-3", "4.5.6"], n),
    )
    result, prepared = _profile(df)[1:]
    assert _excluded(result) == {}
    for name in ("age", "score", "frac", "ratio"):
        decision = _decision(result, name)
        assert decision.dtype_kind == "object" and decision.treatment == "categorical_onehot", name
        assert prepared[name].tolist() == df[name].tolist(), name
    assert qprofile._datelike_mask(df["age"]).sum() == 0


def test_a_date_like_cell_needs_a_full_written_date() -> None:
    like = qprofile._datelike_mask
    yes = ["2020-01-02", "2020/1/2", "2020-01-02 10:00:00", "2020-01-02T10:00:00Z", "31/12/2020", "1-2-2020"]
    no = [
        "10:30",
        "10:30:15",
        "2:1",
        "1/2",
        "18-25",
        "2020-01",
        "01/2021",
        "12.5",
        "2020",
        "2020-01-023",
        "20-01-02",
        "99-12-31",
        "",
    ]
    assert like(pd.Series(yes)).all()
    assert not like(pd.Series(no)).any()
    assert not like(pd.Series([None, np.nan, 5, 20200102], dtype=object)).any()


def test_a_column_mixing_date_formats_parses_every_cell() -> None:
    n = 300
    base = pd.Timestamp("2023-01-01")
    days = pd.to_timedelta(np.arange(n) % 90, unit="D")
    iso = (base + days).strftime("%Y-%m-%d").to_numpy().astype(object)
    full = (base + days).strftime("%Y-%m-%d %H:%M:%S").to_numpy().astype(object)
    slashed = (base + days).strftime("%Y/%m/%d").to_numpy().astype(object)
    tee = (base + days).strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy().astype(object)
    cells = np.where(
        np.arange(n) % 4 == 0,
        iso,
        np.where(np.arange(n) % 4 == 1, full, np.where(np.arange(n) % 4 == 2, slashed, tee)),
    )
    df = _strings_frame(n, when=cells)
    result, prepared = _profile(df)[1:]
    decision = _decision(result, "when")
    assert decision.dtype_kind == "datetime" and decision.treatment == "datetime"
    assert prepared["when"].isna().sum() == 0  # no cell lost to a format that is not the first one's
    assert (prepared["when"].dt.normalize() == (base + days)).all()
    as_time = _profile(df, time_column="when")[2]
    assert str(as_time["when"].dtype) == "datetime64[ns]" and as_time["when"].notna().all()


def test_day_first_and_month_first_dates_parse_and_match_what_is_written() -> None:
    n = 120
    cells = [
        f"{d:02d}/{m:02d}/2021" for d, m in zip(np.arange(n) % 28 + 1, np.arange(n) % 12 + 1, strict=True)
    ]
    status, parsed = qprofile._datetime_strings(pd.Series(cells))
    assert status == "datetime" and parsed.notna().all()
    assert (parsed.dt.year == 2021).all()
    assert (
        qprofile._datetime_strings(pd.Series(["13-12-2020", "12-31-2020", "1-2-2020"] * 10))[0] == "datetime"
    )


def test_a_parse_that_is_not_the_written_date_is_never_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    """A parser that fills the parts a cell does not write from today's date must be rejected; the outcome
    does not depend on the run date (two simulated dates give the same answer)."""
    written = pd.Series(["2001-02-03", "2004-05-06", "2007-08-09"] * 40)
    real = pd.to_datetime
    answers = []
    for today in ("2026-11-28", "2030-01-15"):

        def stamping(arg: Any, *a: Any, _today: str = today, **kw: Any) -> Any:
            if isinstance(arg, pd.DataFrame):
                return real(arg, *a, **kw)  # building the written date from its parts
            return pd.Series(pd.Timestamp(_today, tz="UTC"), index=arg.index)  # the parse: always "today"

        monkeypatch.setattr(pd, "to_datetime", stamping)  # `profile` imports pandas inside its functions
        answers.append(qprofile._datetime_strings(written))
        monkeypatch.undo()
    assert answers == [("unparsed", None), ("unparsed", None)]


def test_the_written_date_check_allows_a_utc_offset_and_both_day_orders() -> None:
    text = pd.Series(["2024-03-01T01:00:00+09:00", "2024-12-31T23:30:00-05:00", "04/03/2020", "03/04/2020"])
    parsed = pd.to_datetime(text, utc=True, format="mixed")
    assert qprofile._matches_written_date(parsed, text).all()  # the offset moves the day by one at most
    wrong = pd.to_datetime(pd.Series(["2026-11-28"] * 4), utc=True)
    assert not qprofile._matches_written_date(wrong, text).any()
    off_by_a_week = pd.to_datetime(pd.Series(["2020-03-12"] * 4), utc=True)
    assert not qprofile._matches_written_date(off_by_a_week, pd.Series(["2020-03-04"] * 4)).any()


def test_dates_parse_the_same_whatever_the_run_date() -> None:
    n = 200
    base = pd.Timestamp("2022-05-01")
    cells = (base + pd.to_timedelta(np.arange(n), unit="D")).strftime("%Y-%m-%d").to_numpy().astype(object)
    df = _strings_frame(n, when=cells)
    first = _profile(df, time_column="when")[2]
    second = _profile(df.copy(), time_column="when")[2]
    pd.testing.assert_frame_equal(first, second)
    assert first["when"].iloc[0] == base and first["when"].iloc[-1] == base + pd.Timedelta(days=n - 1)
    # no parsed date is today's: nothing was filled in
    assert not (first["when"].dt.year >= pd.Timestamp.now().year).any()


def test_a_split_by_a_time_of_day_column_is_refused_not_dated_by_today() -> None:
    n = 300
    df = _strings_frame(n, clock=[f"{i % 24:02d}:{i % 60:02d}" for i in range(n)])
    err = _refusal(lambda: _split(df, time_column="clock"))
    assert err.reason is Reason.datetime_unparsed


# --- m1: group strategy reports the ratio first


def test_a_badly_unbalanced_group_split_is_reported_as_unbalanced_not_too_small() -> None:
    for sizes in ([500, 300, 200], [500, 500], [600, 300, 100], [500, 300, 200, 0 + 1]):
        df = _crafted_group_frame(sizes, seed=42)
        err = _refusal(lambda d=df: _split(d, group_column="g"))
        assert err.reason is Reason.group_split_unbalanced and err.exit_code == 1, sizes
        assert set(err.detail) == {"train_ratio", "valid_ratio", "test_ratio"}


def test_the_ratio_check_comes_before_the_size_check_for_groups_only() -> None:
    # train 100%: for groups the ratio is what is wrong; for a random split (blocks) the size comes first
    df = _crafted_group_frame([500, 500], seed=42)
    assert _refusal(lambda: _split(df, group_column="g")).reason is Reason.group_split_unbalanced
    two_values = (
        _frame(1000)
        .assign(y=lambda d: d["x1"])
        .drop(columns=["x2", "cat"])
        .assign(x1=lambda d: np.arange(1000) % 2)
    )
    assert _refusal(lambda: _split(two_values)).reason is Reason.split_too_small


# --- m2: duplicate blocks are named when they break the checks


def _blocks_frame(n: int, n_values: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"f": np.arange(n) % n_values, "y": rng.normal(size=n)})


def test_few_distinct_feature_rows_that_break_the_size_check_are_named() -> None:
    err = _refusal(lambda: _split(_blocks_frame(1000, 4)))  # 4 blocks of 250 rows: valid or test is empty
    assert err.reason is Reason.split_too_small and err.exit_code == 1
    assert err.detail["why"] == "duplicate_blocks" and err.detail["n_blocks"] == 4
    assert err.detail["n_train"] + err.detail["n_valid"] + err.detail["n_test"] == 1000
    assert CANARY not in _everything_about(err)


def test_few_distinct_feature_rows_that_break_the_ratio_check_are_named() -> None:
    err = _refusal(lambda: _split(_blocks_frame(1000, 10)))  # blocks of 100: valid 10%, test 20%
    assert err.reason is Reason.split_invariant_violated and err.exit_code == 1
    assert err.detail["why"] == "duplicate_blocks" and err.detail["n_blocks"] == 10
    assert err.detail["check"] == "ratio" and 0.0 < err.detail["valid_ratio"] < err.detail["test_ratio"]  # type: ignore[operator]


def test_a_stratified_split_names_the_blocks_too() -> None:
    n = 1000
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"f": np.arange(n) % 4, "y": rng.integers(0, 2, n)})
    err = _refusal(lambda: _split(df))
    assert err.reason in (Reason.split_too_small, Reason.split_invariant_violated, Reason.class_too_small)
    if err.reason is not Reason.class_too_small:
        assert err.detail["why"] == "duplicate_blocks" and err.detail["n_blocks"] == 8  # 4 values x 2 classes


def test_a_refusal_not_caused_by_blocks_does_not_blame_them() -> None:
    err = _refusal(lambda: _split(_frame(60).assign(y=lambda d: d["x1"])))  # distinct rows: just too small
    assert err.reason is Reason.split_too_small and "why" not in err.detail and "n_blocks" not in err.detail
    # duplicates exist but even exact counts would be too small: the size is the cause, not the blocks
    small = pd.DataFrame({"f": np.arange(60) % 30, "y": np.random.default_rng(0).normal(size=60)})
    err = _refusal(lambda: _split(small))
    assert err.reason is Reason.split_too_small and "why" not in err.detail
    # a failed ratio check keeps its own reason when there are no duplicates (unit level)
    err = _refusal(lambda: qsplit._check_ratios([74, 11, 15], 100, "random", 0))
    assert err.detail["why"] == "ratio" and "n_blocks" not in err.detail
    err = _refusal(lambda: qsplit._check_ratios([74, 11, 15], 100, "random", 0, n_blocks=7))
    assert err.detail["why"] == "duplicate_blocks" and err.detail["n_blocks"] == 7


# --- m3: the largest remainder does not favour a part on a tie


def test_a_tie_in_the_largest_remainder_is_broken_by_the_seed_and_the_stratum() -> None:
    assert largest_remainder(70) == (49, 11, 10)  # without a key the earlier part wins (the legacy rule)
    outcomes = {largest_remainder(70, tiebreak=qsplit.tiebreak_key(0, k)) for k in range(200)}
    assert outcomes == {(49, 11, 10), (49, 10, 11)}
    valid_bigger = sum(
        largest_remainder(70, tiebreak=qsplit.tiebreak_key(seed, 0))[1] > 10 for seed in range(400)
    )
    assert 140 <= valid_bigger <= 260  # about half of the seeds, not all and not none
    for n in range(0, 300):
        for key in (0, 1, 12345):
            counts = largest_remainder(n, tiebreak=qsplit.tiebreak_key(key, 3))
            assert sum(counts) == n and counts[0] in (n * 70 // 100, n * 70 // 100 + 1)
            assert max(abs(c - n * w / 100) for c, w in zip(counts, (70, 15, 15), strict=True)) < 1.0
    assert qsplit.tiebreak_key(5, 2) == qsplit.tiebreak_key(5, 2)  # deterministic


def test_over_many_strata_the_test_part_is_not_systematically_smaller_than_valid() -> None:
    n_classes, per_class = 12, 70  # every class: 49 / 10.5 / 10.5 rows, a tie
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(n_classes), per_class)
    df = pd.DataFrame({"x1": rng.normal(size=len(y)), "x2": rng.normal(size=len(y)), "y": y})
    differences = []
    for seed in range(8):
        result = _split(df, seed=seed)[3]
        differences.append(result.counts.n_valid - result.counts.n_test)
    # with a fixed order valid would be 12 rows larger than test for every seed
    assert any(d > 0 for d in differences) and any(d < 0 for d in differences), differences
    assert max(differences) < n_classes and min(differences) > -n_classes
    # within one split the spare rows are spread over both parts instead of all going to valid
    _, _, _, result, assignment = _split(df, seed=0)
    per_class_valid = [int(np.sum((assignment == "valid") & (y == k))) for k in range(n_classes)]
    per_class_test = [int(np.sum((assignment == "test") & (y == k))) for k in range(n_classes)]
    assert set(per_class_valid) == {10, 11} and set(per_class_test) == {10, 11}
    assert 0 < sum(c == 11 for c in per_class_valid) < n_classes
    assert [a + b for a, b in zip(per_class_valid, per_class_test, strict=True)] == [21] * n_classes
    again = _split(df, seed=0)[4]
    assert (again == assignment).all()  # and the split is still the same for the same seed


# --- m4/m5: the time column's missing cells


def _timed(n: int, missing: int, text: bool = True) -> pd.DataFrame:
    base = pd.Timestamp("2023-01-01")
    when = base + pd.to_timedelta(np.arange(n), unit="D")
    values = when.strftime("%Y-%m-%d").to_numpy().astype(object) if text else np.arange(n, dtype=float)
    values[:missing] = None if text else np.nan
    return _frame(n).assign(when=values)


@pytest.mark.parametrize("text", [True, False])
def test_a_time_column_with_over_5_percent_missing_warns_and_over_20_percent_is_refused(text: bool) -> None:
    n = 400
    for missing, warns in ((0, False), (20, False), (21, True), (80, True)):  # 5% of 400 is 20
        result = _profile(_timed(n, missing, text), time_column="when")[1]
        found = [
            w for w in result.warnings if w.code is WarningCode.many_missing and w.detail == "time_column"
        ]
        assert bool(found) is warns, missing
    for missing in (81, 100, 200):
        err = _refusal(lambda m=missing: _profile(_timed(n, m, text), time_column="when"))
        assert err.reason is Reason.datetime_unparsed and err.exit_code == 1
        assert err.detail["why"] == "time_missing_rate" and err.detail["column"] == "when"
        assert err.detail["missing_rate"] == pytest.approx(missing / n, abs=1e-4)
        assert err.detail["limit"] == 0.20


def test_unparsed_time_cells_count_as_missing_for_the_time_column() -> None:
    n = 400
    df = _timed(n, 0)
    cells = df["when"].to_numpy().copy()
    cells[:30] = "2023-99-99"  # 7.5%: parses at 92.5% < 95%: unparsed, refused as a column
    err = _refusal(lambda: _profile(df.assign(when=cells), time_column="when"))
    assert err.reason is Reason.datetime_unparsed and err.detail["why"] == "unparsed"
    cells[:20] = None
    cells[20:35] = "2023-99-99"  # 5% missing + 3.75% unparsed: 8.75% of the cells have no time
    result = _profile(df.assign(when=cells), time_column="when")[1]
    assert any(w.code is WarningCode.many_missing and w.detail == "time_column" for w in result.warnings)


def test_the_time_missing_warning_does_not_change_the_feature_missing_count() -> None:
    n = 400
    df = _timed(n, 100)  # 25%: warns for the time column
    df["sparse"] = np.where(np.arange(n) < 140, np.nan, np.random.default_rng(0).normal(size=n))
    result = _profile(df.assign(when=_timed(n, 40)["when"]), time_column="when")[1]
    counts = [w.count for w in result.warnings if w.code is WarningCode.many_missing and w.detail is None]
    assert counts == [1]  # only `sparse` (35%); the time column is not a feature


# --- m6: the positive label


def test_the_strings_0_and_1_follow_the_0_1_rule_and_only_exactly_those() -> None:
    n = 300
    majority_ones = np.where(np.arange(n) % 10 == 0, "0", "1")
    result = _profile(_frame(n).assign(y=majority_ones))[1]
    assert result.task == "binary" and result.positive_label == "1"  # the majority, as for the integer 1
    assert positive_value(pd.Series(["0", "1", "1"])) == "1" and positive_value(pd.Series(["1", "0"])) == "1"
    minority_zero = np.where(np.arange(n) % 10 == 0, "1", "0")
    assert _profile(_frame(n).assign(y=minority_zero))[1].positive_label == "1"
    # not exactly those two strings: the minority class
    for pair in (("0", "2"), ("1", "2"), ("00", "01"), ("yes", "no")):
        values = np.where(np.arange(n) % 10 == 0, pair[0], pair[1])
        label = _profile(_frame(n).assign(y=values))[1].positive_label
        assert label == pair[0], pair
    assert positive_value(pd.Series(["0", "1", "2"])) is None


# --- H3/H4: no usable features


def test_a_table_without_a_usable_feature_is_refused_by_the_profile() -> None:
    n = 300
    rng = np.random.default_rng(0)
    only_target_and_constant = pd.DataFrame({"c": np.ones(n), "y": rng.integers(0, 2, n)})
    err = _refusal(lambda: _profile(only_target_and_constant))
    assert err.reason is Reason.no_model and err.exit_code == 1 and err.detail["why"] == "no_features"
    df = _frame(n)
    err = _refusal(lambda: _profile(df, exclude=("x1", "x2", "cat")))
    assert err.reason is Reason.no_model and err.detail["why"] == "no_features"
    keys_only = pd.DataFrame({"t": np.arange(n), "y": rng.integers(0, 2, n)})
    err = _refusal(lambda: _profile(keys_only, time_column="t"))
    assert err.reason is Reason.no_model
    assert _profile(_frame(n), exclude=("x1", "x2"))[1].roles.features[0].name == "cat"  # one is enough


def test_the_profile_is_deterministic_given_the_stored_frame() -> None:
    n = 400
    df = _strings_frame(
        n, when=_timed(n, 10)["when"], age=np.random.default_rng(0).choice(["18-25", "26-35"], n)
    )
    first_result, first_frame = _profile(df, time_column="when")[1:]
    second_result, second_frame = _profile(df.copy(), time_column="when")[1:]
    assert (
        first_result.model_dump() == second_result.model_dump()
        and first_result.digest() == second_result.digest()
    )
    pd.testing.assert_frame_equal(first_frame, second_frame)


# ======================================================================= self-checks of the tests


def test_self_check_the_identical_rows_test_notices_a_cut_through_a_block() -> None:
    """The block-aware cut never separates equal `u`; the naive exact cut would, and the assertion sees it."""
    u = np.repeat(np.linspace(0.0, 0.99, 30), 20)[:590]  # blocks of 20 rows
    first, second = qsplit._block_cuts(u, 413, 88)
    for cut in (first, second):
        assert cut in (0, len(u)) or u[cut - 1] != u[cut]
    assert (first, second) != (413, 501)
    assert u[412] == u[413] and u[500] == u[501]  # cutting at the exact counts would split two blocks
    assert qsplit._block_cuts(np.arange(590.0), 413, 88) == (413, 501)  # no duplicates: the counts are exact


def test_self_check_the_canary_helper_detects_a_leaking_error() -> None:
    class Leaky(Exception):
        pass

    def chained() -> None:
        try:
            raise Leaky(f"pandas said {CANARY}")
        except Leaky:
            raise QuickError(Reason.internal_error)  # noqa: B904 - the mutant: no `from None`

    err = _refusal(chained)
    assert CANARY in _everything_about(err)  # the chained traceback shows it
    assert CANARY not in _everything_about(QuickError(Reason.internal_error, exception="Leaky"))
