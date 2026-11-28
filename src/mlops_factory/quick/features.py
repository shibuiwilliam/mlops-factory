"""Features of Quick modeling: fitted on the training rows only (design 18 section 5.7).

`build_feature_plan(roles, train_df, for_linear=...)` reads the TRAINING frame and decides, per source
column, the treatment and everything that must come from train alone: the one-hot levels (decided by the
encoder at fit), the frequency order of a high-cardinality category, the base date of a datetime (the train
minimum), the datetime parts, and which columns get a missing flag. `fit_transform(plan, train_df)` fits
the `ColumnTransformer` on that frame; `transform(fitted, df)` only applies it (valid, test, the final
refit's own frame). The final refit on train + valid builds a new plan from the concatenated frame, so
that no statistic of valid or test reaches a fit that must not see it.

Treatments (source column -> features):

- numeric: the value (median imputed), plus a missing flag when train has a missing value
- bool: 0 / 1 (plus a missing flag)
- string, category, or an integer with at most 20 values: one-hot, one feature per level seen in train
  (an unknown level is all zero), or, with more than 20 levels, the frequency rank in train (unknown and
  missing are -1)
- datetime (also date-like text, 95% parse): year, month, day, dayofweek, hour (only if not constant in
  train) and the days since the train minimum (plus a missing flag)

Linear models (`for_linear=True`) additionally standardise the numeric block. The time and the group
column are never features (they only split). Numbers are clipped to +-1e30 (after infinity is read as
missing) so that no scaler overflows into NaN.

Features are NAMED BY NUMBER, `f0001`..., in the order of the output matrix. The output is ordered SOURCE
COLUMN BY SOURCE COLUMN, in the order of `roles.features`: the features of one source column are contiguous
(its value parts, then its missing flag; a one-hot column's levels), so the cumulative `n_features` of
`FittedFeatures.mapping` is the true map from a feature number to its source column. What is kept per
source column is its treatment and its feature count (`FeatureMapEntry`).

Privacy. No category value, cell or raw column name is put in a feature name, a plan summary, a result, a
repr or an exception text. The category lists live only inside the fitted scikit-learn transformer, which
is private (`FittedFeatures._transformer`; scikit-learn prints category values in its repr and in
`get_params`, so it is never handed out or printed) and in the ordinal `levels` of the plan, which are
sealed (their repr and str are a count). A failure inside pandas or scikit-learn is re-raised as a
`QuickError` without the library's text, which can echo a value. The saved `.skops` file (`save_features`)
DOES contain the category values (a prediction needs them): it sits in `.factory/quick/<id>/models`, and
the Claude Code file tools cannot read it, but a Bash command can; it is never shown or logged here.

Size. `check_expanded_size` counts the matrix `EXPANSION_PEAK_FACTOR` (4) times: the float64 matrix, the
intermediates of the transform (one block per group and the column reorder), and the float32 copies the
boosters make later.
"""

from __future__ import annotations

import re
import warnings
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from mlops_factory.canonical import digest_bytes
from mlops_factory.quick.errors import QuickError, Reason
from mlops_factory.quick.limits import Limits
from mlops_factory.quick.manifest import atomic_write_bytes
from mlops_factory.quick.results import (
    ColumnRef,
    ColumnRoles,
    FeatureMapEntry,
    FeatureResult,
    Treatment,
)
from mlops_factory.skops_io import skops_io

ONEHOT_MAX_LEVELS = 20  # more distinct values than this -> frequency-rank ordinal
LOW_CARDINALITY_INT = 20  # an integer column with at most this many values is a category
DATETIME_PARSE_SHARE = 0.95
UNKNOWN_ORDINAL = -1
EXPANSION_PEAK_FACTOR = 4  # float64 matrix + transform intermediates + the later float32 copies of boosters
MAX_ABS_VALUE = 1e30  # numbers are clipped to +-this (a larger value overflows StandardScaler to NaN)
DATETIME_PARTS: tuple[str, ...] = ("year", "month", "day", "dayofweek", "hour", "days")
# a date-like cell holds a full DATE (year-month-day or day-month-year): "10:30" and "18-25" are not dates
_DATE_SHAPE = re.compile(r"(?<!\d)(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{4})(?!\d)")
FEATURES_SUFFIX = ".skops"
_TRUSTED_PREFIXES = ("sklearn.", "numpy.")


def feature_name(index: int) -> str:
    """`f0001` for the first feature (a number, never a value)."""
    return f"f{index + 1:04d}"


class _Sealed:
    """Values kept in a plan that must never be shown: repr, str and format give only the count."""

    __slots__ = ("values",)

    def __init__(self, values: tuple[str, ...] = ()) -> None:
        self.values = tuple(values)

    def __repr__(self) -> str:
        return f"<sealed:{len(self.values)}>"

    __str__ = __repr__

    def __format__(self, spec: str) -> str:
        return format(repr(self), spec)

    def __len__(self) -> int:
        return len(self.values)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Sealed) and self.values == other.values

    def __hash__(self) -> int:
        return hash(self.values)

    def __reduce__(self) -> tuple[Any, ...]:
        return (_Sealed, (self.values,))


@dataclass(frozen=True)
class ColumnPlan:
    """What one source column becomes. `levels` (ordinal only) are values: never shown or put in a result."""

    position: int
    name: str  # the safe name
    treatment: Treatment
    parts: tuple[str, ...] = ()  # datetime parts
    base_ns: int | None = None  # datetime base: the train minimum, as integer nanoseconds
    flag_missing: bool = False  # the train has a missing value in this column
    levels: _Sealed = field(default_factory=_Sealed, repr=False)  # ordinal: most frequent first
    n_levels: int = 0  # categorical: distinct non-missing values in train
    train_has_nan: bool = False  # categorical: missing is a level of its own

    @property
    def n_features(self) -> int:
        """The number of output columns this source column makes (known before the fit)."""
        flag = 1 if self.flag_missing else 0
        if self.treatment == "categorical_onehot":
            return self.n_levels + (1 if self.train_has_nan else 0)
        if self.treatment == "categorical_ordinal":
            return 1
        if self.treatment == "datetime":
            return len(self.parts) + flag
        return 1 + flag  # numeric, boolean


@dataclass(frozen=True)
class FeaturePlan:
    """The decisions made on the training frame; the fit follows them (`fit_transform`)."""

    columns: tuple[ColumnPlan, ...]
    for_linear: bool
    n_fit_rows: int

    @property
    def expected_n_features(self) -> int:
        return sum(c.n_features for c in self.columns)

    def summary(self) -> dict[str, Any]:
        """Aggregates only: the treatment and the feature count per source position (no value, no name)."""
        return {
            "for_linear": self.for_linear,
            "n_fit_rows": self.n_fit_rows,
            "n_features": self.expected_n_features,
            "columns": [
                {"position": c.position, "treatment": c.treatment, "n_features": c.n_features}
                for c in self.columns
            ],
        }


@dataclass
class FittedFeatures:
    """A fitted transformer and the plan it follows. The transformer is private: its repr, `get_params` and
    feature names carry category values (see the module text)."""

    plan: FeaturePlan
    _transformer: ColumnTransformer = field(repr=False)
    n_features: int
    _order: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0, dtype=np.int64))

    def __repr__(self) -> str:
        return f"FittedFeatures(n_features={self.n_features}, columns={len(self.plan.columns)})"

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(feature_name(i) for i in range(self.n_features))

    @property
    def mapping(self) -> tuple[FeatureMapEntry, ...]:
        """Source column -> treatment -> number of features, in the order of the source columns (and of the
        output columns: the features of one source column are contiguous)."""
        return tuple(
            FeatureMapEntry(
                source=ColumnRef(position=c.position, name=c.name), treatment=c.treatment, n_features=n
            )
            for c, n in zip(self.plan.columns, _counts(self), strict=True)
        )

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        return transform(self, frame)


# ---------------------------------------------------------------------------------------------- errors


def _failed(step: str, *, why: str) -> QuickError:
    return QuickError(Reason.internal_error, step=step, why=why)


def _column(frame: pd.DataFrame, position: int) -> pd.Series:
    if position < 0 or position >= frame.shape[1]:
        raise _failed("features", why="column_position_out_of_range")
    return frame.iloc[:, position]


# --------------------------------------------------------------------------------- column preparation


def _as_datetime(series: pd.Series) -> pd.Series:
    """The values as naive datetime64[ns] (UTC wall time); what cannot be parsed is NaT.

    A text cell is parsed only when it holds a full date (`_DATE_SHAPE`): a time of day such as "10:30"
    would otherwise be stamped with today's date and the features would depend on the day of the run.
    """
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        parsed = series
    else:
        text = series.astype("string")
        dated_only = text.where(text.str.contains(_DATE_SHAPE, na=False)).astype(object)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(dated_only, errors="coerce", utc=True, format="mixed")
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_convert("UTC").dt.tz_localize(None)
    return parsed.astype("datetime64[ns]")


def _looks_like_datetime(series: pd.Series) -> bool:
    """Design 18 section 5.4.1: 95% of the values are full dates and parse (a time of day or an age bracket
    such as "18-25" is not a date)."""
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return True
    if series.dtype != object and not pd.api.types.is_string_dtype(series.dtype):
        return False
    values = series.dropna()
    if len(values) == 0:
        return False
    text = values.astype(str)
    dated = text.str.contains(_DATE_SHAPE)
    if float(dated.mean()) < DATETIME_PARSE_SHARE:
        return False
    parsed = _as_datetime(values)
    return float(parsed.notna().mean()) >= DATETIME_PARSE_SHARE


def _numeric(series: pd.Series) -> np.ndarray:
    """Float values with infinity read as missing (a feature never carries an infinite value), clipped to
    +-`MAX_ABS_VALUE` (a larger magnitude overflows the scaler's variance into NaN)."""
    values = np.array(
        pd.to_numeric(series, errors="coerce").to_numpy(dtype="float64", na_value=np.nan), dtype=np.float64
    )  # a copy: the caller's frame is never modified
    values[~np.isfinite(values)] = np.nan
    return np.clip(values, -MAX_ABS_VALUE, MAX_ABS_VALUE)  # NaN stays NaN


def _text(series: pd.Series) -> np.ndarray:
    """Category values as strings, missing kept as NaN (object array)."""
    missing = series.isna().to_numpy()
    out = np.array(series.astype(str).to_numpy(dtype=object), dtype=object)
    out[missing] = np.nan
    return out


def _datetime_parts(series: pd.Series, parts: Sequence[str], base_ns: int | None) -> dict[str, np.ndarray]:
    ts = _as_datetime(series)
    out: dict[str, np.ndarray] = {}
    for part in parts:
        if part == "days":
            base = pd.Timestamp(0 if base_ns is None else base_ns, unit="ns")
            values = ((ts - base) / pd.Timedelta(days=1)).to_numpy(dtype="float64", na_value=np.nan)
        elif part == "dayofweek":
            values = ts.dt.dayofweek.to_numpy(dtype="float64", na_value=np.nan)
        else:
            values = getattr(ts.dt, part).to_numpy(dtype="float64", na_value=np.nan)
        out[part] = values
    return out


def _constant(values: np.ndarray) -> bool:
    finite = values[np.isfinite(values)]
    return len(finite) == 0 or bool(np.all(finite == finite[0]))


def _plan_column(ref: ColumnRef, series: pd.Series) -> ColumnPlan:
    position, name = ref.position, ref.name
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return ColumnPlan(position, name, "boolean", flag_missing=bool(series.isna().any()))
    if _looks_like_datetime(series):
        ts = _as_datetime(series)
        valid = ts.dropna()
        base_ns = int(valid.min().value) if len(valid) else 0
        parts = ["year", "month", "day", "dayofweek"]
        hour = ts.dt.hour.to_numpy(dtype="float64", na_value=np.nan)
        if not _constant(hour):
            parts.append("hour")
        parts.append("days")
        return ColumnPlan(
            position,
            name,
            "datetime",
            parts=tuple(parts),
            base_ns=base_ns,
            flag_missing=bool(ts.isna().any()),
        )
    if pd.api.types.is_integer_dtype(dtype):
        n_unique = int(series.nunique(dropna=True))
        if n_unique > LOW_CARDINALITY_INT:
            return ColumnPlan(position, name, "numeric", flag_missing=bool(series.isna().any()))
        return _categorical_plan(position, name, series)
    if pd.api.types.is_numeric_dtype(dtype):
        return ColumnPlan(position, name, "numeric", flag_missing=bool(np.isnan(_numeric(series)).any()))
    return _categorical_plan(position, name, series)


def _categorical_plan(position: int, name: str, series: pd.Series) -> ColumnPlan:
    text = _text(series)
    missing = pd.isna(text)
    counts = Counter(text[~missing].tolist())
    n_levels = len(counts)
    has_nan = bool(missing.any())
    if n_levels <= ONEHOT_MAX_LEVELS:
        return ColumnPlan(position, name, "categorical_onehot", n_levels=n_levels, train_has_nan=has_nan)
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return ColumnPlan(
        position,
        name,
        "categorical_ordinal",
        levels=_Sealed(tuple(level for level, _ in ordered)),
        n_levels=n_levels,
        train_has_nan=has_nan,
    )


def build_feature_plan(roles: ColumnRoles, train_df: pd.DataFrame, *, for_linear: bool) -> FeaturePlan:
    """Decide the treatment of every feature column from the TRAINING frame alone.

    `roles.features` are the source columns (positions in `train_df`); the target, the time column and the
    group column must not be among them. Raises `QuickError(no_model)` when there is no feature and
    `QuickError(internal_error)` for an overlap with the target, time or group column.
    """
    reserved = {roles.target.position}
    reserved.update(r.position for r in (roles.time_column, roles.group_column) if r is not None)
    if any(ref.position in reserved for ref in roles.features):
        raise _failed("features", why="feature_overlaps_role")
    if not roles.features:
        raise QuickError(Reason.no_model, why="no_features")
    try:
        columns = tuple(_plan_column(ref, _column(train_df, ref.position)) for ref in roles.features)
    except QuickError:
        raise
    except Exception:  # noqa: BLE001 - the library text may echo a value
        raise _failed("features", why="plan_failed") from None
    return FeaturePlan(columns=columns, for_linear=for_linear, n_fit_rows=len(train_df))


def check_expanded_size(train_rows: int, n_features: int, limits: Limits) -> None:
    """The expanded matrix, counted `EXPANSION_PEAK_FACTOR` times (rows x features x 8 bytes x 4: the matrix,
    the transform's intermediates and the boosters' later copies), must fit 35% of `rss_target_gib`
    (`QuickError(too_large_for_profile)` otherwise). Call it before the matrix is built."""
    limits.check_expanded_matrix(train_rows * EXPANSION_PEAK_FACTOR, n_features)


# --------------------------------------------------------------------------------------- the transform

_NUM = "num"
_FLAG = "flag"
_ORD = "ord"
_OH = "oh"


def _num_name(position: int, part: str) -> str:
    return f"p{position}_{part}"


def _flag_name(position: int) -> str:
    return f"p{position}_missing"


def _prepare(plan: FeaturePlan, frame: pd.DataFrame) -> pd.DataFrame:
    """The frame the transformer reads: numbers (value columns, flags) and category text, by internal name."""
    data: dict[str, np.ndarray] = {}
    for c in plan.columns:
        series = _column(frame, c.position)
        if c.treatment in ("categorical_onehot", "categorical_ordinal"):
            group = _OH if c.treatment == "categorical_onehot" else _ORD
            data[_num_name(c.position, group)] = _text(series)
            continue
        if c.treatment == "datetime":
            for part, values in _datetime_parts(series, c.parts, c.base_ns).items():
                data[_num_name(c.position, part)] = values
            missing = _as_datetime(series).isna().to_numpy()
        elif c.treatment == "boolean":
            values = pd.to_numeric(series.astype("Float64"), errors="coerce").to_numpy(
                dtype="float64", na_value=np.nan
            )
            data[_num_name(c.position, "value")] = values
            missing = np.isnan(values)
        else:
            values = _numeric(series)
            data[_num_name(c.position, "value")] = values
            missing = np.isnan(values)
        if c.flag_missing:
            data[_flag_name(c.position)] = missing.astype("float64")
    return pd.DataFrame(data, index=range(len(frame)))


def _groups(plan: FeaturePlan) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {_NUM: [], _FLAG: [], _ORD: [], _OH: []}
    for c in plan.columns:
        if c.treatment in ("numeric", "boolean"):
            groups[_NUM].append(_num_name(c.position, "value"))
        elif c.treatment == "datetime":
            groups[_NUM].extend(_num_name(c.position, p) for p in c.parts)
        elif c.treatment == "categorical_ordinal":
            groups[_ORD].append(_num_name(c.position, _ORD))
        else:
            groups[_OH].append(_num_name(c.position, _OH))
        if c.flag_missing and c.treatment in ("numeric", "boolean", "datetime"):
            groups[_FLAG].append(_flag_name(c.position))
    return groups


def _make_transformer(plan: FeaturePlan) -> ColumnTransformer:
    groups = _groups(plan)
    steps: list[tuple[str, Any, list[str]]] = []
    if groups[_NUM]:
        num_steps: list[tuple[str, Any]] = [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True))
        ]
        if plan.for_linear:
            num_steps.append(("scale", StandardScaler()))
        steps.append((_NUM, Pipeline(num_steps), groups[_NUM]))
    if groups[_FLAG]:
        steps.append((_FLAG, "passthrough", groups[_FLAG]))
    if groups[_ORD]:
        levels = [c.levels.values for c in plan.columns if c.treatment == "categorical_ordinal"]
        encoder = OrdinalEncoder(
            categories=[np.asarray(lv, dtype=object) for lv in levels],
            handle_unknown="use_encoded_value",
            unknown_value=UNKNOWN_ORDINAL,
            encoded_missing_value=UNKNOWN_ORDINAL,
            dtype=np.float64,
        )
        ord_steps: list[tuple[str, Any]] = [("encode", encoder)]
        if plan.for_linear:
            ord_steps.append(("scale", StandardScaler()))
        steps.append((_ORD, Pipeline(ord_steps), groups[_ORD]))
    if groups[_OH]:
        steps.append(
            (
                _OH,
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64),
                groups[_OH],
            )
        )
    return ColumnTransformer(steps, remainder="drop", sparse_threshold=0.0, verbose_feature_names_out=False)


def _counts_of(plan: FeaturePlan, transformer: ColumnTransformer) -> list[int]:
    """Features per source column. One-hot counts are read from the fitted encoder (the levels it saw in the
    fitting frame); the others follow from the treatment. `fit_transform` checks the total."""
    onehot_sizes: list[int] = []
    if _OH in {name for name, _, _ in transformer.transformers_}:
        encoder = transformer.named_transformers_[_OH]
        onehot_sizes = [len(levels) for levels in encoder.categories_]
    sizes = iter(onehot_sizes)
    counts: list[int] = []
    for c in plan.columns:
        counts.append(next(sizes) if c.treatment == "categorical_onehot" else c.n_features)
    return counts


def _counts(fitted: FittedFeatures) -> list[int]:
    return _counts_of(fitted.plan, fitted._transformer)


def _source_order(plan: FeaturePlan, transformer: ColumnTransformer) -> np.ndarray:
    """The permutation from the transformer's output (grouped: numbers, flags, ordinals, one-hot) to the
    output ordered source column by source column: column j of the result is column `order[j]` of the raw
    output. One-hot widths come from the fitted encoder, so the order is true even if a plan width is off."""
    groups = _groups(plan)
    width = dict(zip((c.position for c in plan.columns), _counts_of(plan, transformer), strict=True))
    start: dict[str, int] = {}
    cursor = 0
    for group in (_NUM, _FLAG, _ORD):
        for name in groups[group]:
            start[name] = cursor
            cursor += 1
    for c in plan.columns:  # the one-hot block, in the order of the source columns
        if c.treatment == "categorical_onehot":
            start[_num_name(c.position, _OH)] = cursor
            cursor += width[c.position]
    order: list[int] = []
    for c in plan.columns:
        if c.treatment in ("numeric", "boolean"):
            order.append(start[_num_name(c.position, "value")])
        elif c.treatment == "datetime":
            order.extend(start[_num_name(c.position, p)] for p in c.parts)
        elif c.treatment == "categorical_ordinal":
            order.append(start[_num_name(c.position, _ORD)])
        else:
            first = start[_num_name(c.position, _OH)]
            order.extend(range(first, first + width[c.position]))
        if c.flag_missing and c.treatment in ("numeric", "boolean", "datetime"):
            order.append(start[_flag_name(c.position)])
    return np.asarray(order, dtype=np.int64)


def fit_transform(
    plan: FeaturePlan, train_df: pd.DataFrame, *, limits: Limits | None = None
) -> tuple[FittedFeatures, np.ndarray]:
    """Fit on `train_df` (the frame the plan was built from) and return the fitted features and its matrix.

    With `limits` the expanded size is checked BEFORE the matrix is built (`too_large_for_profile`).
    """
    if len(train_df) != plan.n_fit_rows:
        raise _failed("features", why="frame_is_not_the_planned_one")
    if limits is not None:
        check_expanded_size(len(train_df), plan.expected_n_features, limits)
    try:
        transformer = _make_transformer(plan)
        raw = np.asarray(transformer.fit_transform(_prepare(plan, train_df)), dtype=np.float64)
        order = _source_order(plan, transformer)
        if raw.shape[1] != plan.expected_n_features or len(order) != raw.shape[1]:
            raise _failed("features", why="feature_count_mismatch")
        matrix = raw[:, order]
    except QuickError:
        raise
    except Exception:  # noqa: BLE001 - the library text may echo a value
        raise _failed("features", why="fit_failed") from None
    return (
        FittedFeatures(plan=plan, _transformer=transformer, n_features=int(matrix.shape[1]), _order=order),
        matrix,
    )


def transform(fitted: FittedFeatures, frame: pd.DataFrame) -> np.ndarray:
    """Apply the fitted features to another frame (valid, test): nothing is refitted."""
    try:
        raw = np.asarray(fitted._transformer.transform(_prepare(fitted.plan, frame)), dtype=np.float64)
        if raw.shape[1] != fitted.n_features or len(fitted._order) != raw.shape[1]:
            raise _failed("features", why="feature_count_mismatch")
        return raw[:, fitted._order]
    except QuickError:
        raise
    except Exception:  # noqa: BLE001 - the library text may echo a value
        raise _failed("features", why="transform_failed") from None


# ---------------------------------------------------------------------------------- result and storage


def feature_result(
    fitted: FittedFeatures, *, train_rows: int, limits: Limits, transformer_digest: str
) -> FeatureResult:
    """The step result: the map from source columns to features, the expanded size and the digest of the
    saved transformer. Checks the expanded size against the profile."""
    check_expanded_size(train_rows, fitted.n_features, limits)
    return FeatureResult(
        mapping=fitted.mapping,
        n_features=fitted.n_features,
        expanded_matrix_bytes=limits.estimated_expanded_bytes(train_rows, fitted.n_features),
        transformer_digest=transformer_digest,
    )


def _state(plan: FeaturePlan) -> dict[str, Any]:
    """The plan as plain data (the ordinal levels are inside the fitted encoder, not repeated here)."""
    return {
        "for_linear": plan.for_linear,
        "n_fit_rows": plan.n_fit_rows,
        "columns": [
            {
                "position": c.position,
                "name": c.name,
                "treatment": c.treatment,
                "parts": list(c.parts),
                "base_ns": c.base_ns,
                "flag_missing": c.flag_missing,
                "n_levels": c.n_levels,
                "train_has_nan": c.train_has_nan,
            }
            for c in plan.columns
        ],
    }


def _from_state(state: dict[str, Any]) -> FeaturePlan:
    return FeaturePlan(
        columns=tuple(
            ColumnPlan(
                position=int(c["position"]),
                name=str(c["name"]),
                treatment=c["treatment"],
                parts=tuple(str(p) for p in c["parts"]),
                base_ns=None if c["base_ns"] is None else int(c["base_ns"]),
                flag_missing=bool(c["flag_missing"]),
                n_levels=int(c["n_levels"]),
                train_has_nan=bool(c["train_has_nan"]),
            )
            for c in state["columns"]
        ),
        for_linear=bool(state["for_linear"]),
        n_fit_rows=int(state["n_fit_rows"]),
    )


def save_features(fitted: FittedFeatures, path: str | Path) -> str:
    """Save the fitted transformer with skops (no pickle, no joblib) atomically; return its digest.

    The file holds the category lists: it belongs in `models/` and is never shown.
    """
    data = skops_io().dumps({"state": _state(fitted.plan), "transformer": fitted._transformer})
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(target, data)
    return digest_bytes(data)


def load_features(path: str | Path, *, expected_digest: str | None = None) -> FittedFeatures:
    """Load a transformer saved by `save_features`. Types outside scikit-learn and numpy are refused, and the
    file's digest must equal `expected_digest` when it is given."""
    data = Path(path).read_bytes()
    if expected_digest is not None and digest_bytes(data) != expected_digest:
        raise QuickError(Reason.run_corrupt, why="features_digest_mismatch")
    sio = skops_io()
    try:
        present = sorted(set(sio.get_untrusted_types(data=data)))
        if any(not t.startswith(_TRUSTED_PREFIXES) for t in present):
            raise QuickError(Reason.run_corrupt, why="features_untrusted_type")
        loaded = sio.loads(data, trusted=present)
        plan = _from_state(loaded["state"])
        transformer = loaded["transformer"]
        order = _source_order(plan, transformer)
    except QuickError:
        raise
    except Exception:  # noqa: BLE001 - the library text may echo content
        raise QuickError(Reason.run_corrupt, why="features_unreadable") from None
    n_features = plan.expected_n_features
    if len(order) != n_features:
        raise QuickError(Reason.run_corrupt, why="features_unreadable")
    return FittedFeatures(plan=plan, _transformer=transformer, n_features=n_features, _order=order)
