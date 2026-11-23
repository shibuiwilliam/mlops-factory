"""Data validation and leakage gates (D02). Each gate raises `LeakageError` or
`SchemaError` with the offending rows/columns; none of them repairs data silently.

Gates
- schema: declared columns, dtypes, nullability, allowed label values;
- target-derived features: forbidden/target columns in the feature set, and
  columns that reproduce the target (equality, or a pair summing to it);
- group crossing: a group (duplicate text, invoice) present in two splits;
- point in time: features recomputed on data truncated at the prediction time
  must equal the features computed on the full data (catches future rolling
  windows and future labels); labels used as features must be available
  (`available_at <= prediction_at`), and corrections recorded later must not be
  visible earlier;
- mixed schema: snapshots with different schema digests are not concatenated;
- fit on train only: a fitted transformer carries the digest of the rows it saw.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.canonical import digest_json
from mlops_factory.contracts.contracts import DataContract


class SchemaError(ValueError):
    pass


class LeakageError(ValueError):
    pass


DTYPE_CHECK: dict[str, Callable[[pd.Series], bool]] = {
    "int": lambda s: (
        pd.api.types.is_integer_dtype(s)
        or (pd.api.types.is_float_dtype(s) and bool((s.dropna() % 1 == 0).all()))
    ),
    "float": lambda s: pd.api.types.is_numeric_dtype(s),
    "str": lambda s: pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s),
    "text": lambda s: pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s),
    "category": lambda s: True,
    "bool": lambda s: pd.api.types.is_bool_dtype(s) or set(s.dropna().unique()) <= {0, 1},
    "datetime": lambda s: pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_string_dtype(s),
    "image": lambda s: True,
}


def schema_digest(df: pd.DataFrame) -> str:
    return digest_json([[c, str(t)] for c, t in df.dtypes.items()])


def validate_schema(df: pd.DataFrame, contract: DataContract, *, skip: Iterable[str] = ()) -> list[str]:
    """Raise on missing columns / wrong dtypes / unexpected nulls. Returns warnings (extra columns)."""
    skip = set(skip)
    problems = []
    for col in contract.columns:
        if col.name in skip:
            continue
        if col.name not in df.columns:
            problems.append(f"missing column {col.name!r}")
            continue
        s = df[col.name]
        if not col.nullable and s.isna().any():
            problems.append(f"{col.name!r} has {int(s.isna().sum())} nulls but is not nullable")
        if not DTYPE_CHECK[col.dtype](s):
            problems.append(f"{col.name!r} is {s.dtype}, expected {col.dtype}")
    if problems:
        raise SchemaError("; ".join(problems))
    declared = {c.name for c in contract.columns}
    return [f"undeclared column {c!r}" for c in df.columns if c not in declared]


def check_feature_columns(features: Sequence[str], contract: DataContract) -> None:
    bad = sorted(set(features) & set(contract.forbidden_features))
    if bad:
        raise LeakageError(f"forbidden/target/id columns used as features: {bad}")
    lagged = sorted(set(features) & set(contract.lag_only))
    if lagged:
        raise LeakageError(
            f"columns known only after a lag used as same-interval features: {lagged}; "
            "pass them as lagged inputs and shift them by at least their lag"
        )


def detect_target_reproduction(df: pd.DataFrame, features: Sequence[str], target: str) -> list[str]:
    """Columns (or pairs) that reproduce the target exactly — a target-derived leak."""
    y = pd.to_numeric(df[target], errors="coerce")
    hits = []
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    for c in numeric:
        if np.allclose(df[c].to_numpy(dtype=float), y.to_numpy(dtype=float), equal_nan=True):
            hits.append(c)
    for i, a in enumerate(numeric):
        for b in numeric[i + 1 :]:
            if np.allclose((df[a] + df[b]).to_numpy(dtype=float), y.to_numpy(dtype=float), equal_nan=True):
                hits.append(f"{a}+{b}")
    return hits


def check_group_crossing(groups: pd.Series, split: pd.Series, what: str) -> None:
    per = pd.DataFrame({"g": groups, "s": split}).groupby("g")["s"].nunique()
    crossing = per[per > 1]
    if len(crossing):
        raise LeakageError(
            f"{len(crossing)} {what} groups span more than one split (e.g. {list(crossing.index[:3])})"
        )


def check_label_availability(used_at: pd.Series, available_at: pd.Series) -> None:
    """Every label used for a feature at `used_at` must have `available_at <= used_at`."""
    used = pd.to_datetime(used_at, utc=True)
    avail = pd.to_datetime(available_at, utc=True)
    late = avail.isna() | (avail > used)
    if late.any():
        raise LeakageError(f"{int(late.sum())} labels used before they were available")


def labels_as_of(events: pd.DataFrame, at: pd.Timestamp) -> pd.DataFrame:
    """Latest label version per item observed at or before `at` (later corrections invisible)."""
    seen = events[events["observed_at"] <= at]
    if seen.empty:
        return seen
    return seen.sort_values(["transaction_id", "version"]).groupby("transaction_id", as_index=False).last()


def check_point_in_time(
    build: Callable[[pd.DataFrame, pd.Timestamp], pd.DataFrame],
    data: pd.DataFrame,
    time_col: str,
    probes: Sequence[pd.Timestamp],
    available_after: pd.Timedelta | None = None,
) -> None:
    """Features at time t computed from all data must equal features computed only from rows
    already *available* at t (row time + `available_after` <= t).

    Review fix: truncating at `time <= t` kept the target interval's own covariates (e.g. the
    weather of [t, t+1h)), so a same-interval leak passed. Interval data needs its lag here."""
    lag = available_after if available_after is not None else pd.Timedelta(0)
    for t in probes:
        full = build(data, t)
        trunc = build(data[data[time_col] + lag <= t], t)
        if not full.reset_index(drop=True).equals(trunc.reset_index(drop=True)):
            raise LeakageError(
                f"features at {t} change when future rows are removed (future information used)"
            )


def check_same_schema(frames: Sequence[pd.DataFrame]) -> None:
    digests = {schema_digest(f) for f in frames}
    if len(digests) > 1:
        raise SchemaError(f"refusing to combine snapshots with {len(digests)} different schemas")


@dataclass
class FitRecord:
    """Wraps a transformer and records which rows it was fitted on."""

    transformer: Any
    fitted_on: str | None = None

    def fit(self, frame: pd.DataFrame, row_ids: pd.Series) -> FitRecord:
        self.transformer.fit(frame)
        self.fitted_on = digest_json(sorted(map(str, row_ids)))
        return self

    def assert_fitted_on(self, row_ids: pd.Series) -> None:
        if self.fitted_on != digest_json(sorted(map(str, row_ids))):
            raise LeakageError("transformer was not fitted on exactly the train rows")
