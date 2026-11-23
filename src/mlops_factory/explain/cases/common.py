"""Helpers shared by the E02 case units (trusted side; no agent-side import).

- times as integer microseconds since the epoch (UTC), parsed with `interfaces.cases.parse_time` and
  written with `canonical_time`, like the trusted builders;
- strict type checks of a caller's record (local explanations): exact field sets, no coercion of a
  wrong type; error texts name fields and counts only, never a value;
- verified reads of the candidate's split files and the evaluation contract's primary metric.
"""

from __future__ import annotations

import functools
import io
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.evaluation.metrics import get_metric
from mlops_factory.explain import data as dd
from mlops_factory.explain.scoring import ExplanationError
from mlops_factory.interfaces.cases import TimeFormatError, canonical_time, parse_time
from mlops_factory.paths import FactoryPaths

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
ONE_US = timedelta(microseconds=1)
US_PER_HOUR = 3_600_000_000
US_PER_DAY = 24 * US_PER_HOUR


@functools.lru_cache(maxsize=1 << 17)
def _micros(value: str) -> int:
    return (parse_time(value) - EPOCH) // ONE_US


def micros(value: Any, what: str = "time") -> int:
    """Microseconds since the epoch of a request time string (`TimeFormatError` -> ExplanationError).
    Memoized: the times of one history recur in every coalition of its request."""
    if type(value) is not str:
        raise ExplanationError(f"{what}: not a UTC time string")
    try:
        return _micros(value)
    except TimeFormatError as exc:
        raise ExplanationError(f"{what}: not a UTC time string") from exc


@functools.lru_cache(maxsize=1 << 17)
def time_text(us: int) -> str:
    return canonical_time(EPOCH + timedelta(microseconds=int(us)))


def read_frame(
    paths: FactoryPaths, manifest: CandidateManifest, rel: str, columns: Sequence[str]
) -> tuple[pd.DataFrame, str]:
    """A verified parquet file of the candidate's split (bytes re-hashed against the manifest)."""
    raw, digest = dd.split_file(paths, manifest, rel)
    try:
        frame = pd.read_parquet(io.BytesIO(raw), columns=list(columns))
    except (OSError, ValueError, KeyError) as exc:
        raise ExplanationError(f"{rel} is unreadable ({type(exc).__name__})") from exc
    if dd.ROW_ID in frame.columns:
        frame[dd.ROW_ID] = frame[dd.ROW_ID].astype(str)
    return frame, digest


def primary_metric(contracts: dd.Contracts) -> str:
    evaluation = contracts.evaluation
    metric = evaluation.primary_metric.name
    if get_metric(metric).direction != evaluation.primary_metric.direction:
        raise ExplanationError(f"metric {metric}: contract and registry disagree on the direction")
    return metric


def require_case(manifest: CandidateManifest, case: str) -> None:
    if manifest.case != case:
        raise ExplanationError(f"candidate is for case {manifest.case}, not {case}")


def require_ci(contracts: dd.Contracts, method: str, key: str | None = None) -> None:
    ci = contracts.evaluation.ci
    got_key = ci.cluster_key if method == "cluster_bootstrap" else ci.block
    if ci.method != method or (key is not None and got_key != key):
        raise ExplanationError(
            f"{contracts.evaluation.case}: CI method {ci.method} ({got_key}) is not the one these units "
            f"support ({method}, {key}); a new unit set version is needed"
        )


def mode_int(values: pd.Series, name: str) -> int:
    arr = pd.to_numeric(values, errors="coerce").dropna()
    if arr.empty:
        raise ExplanationError(f"dev values of {name!r} are missing; no mode reference")
    counts = arr.astype(np.int64).value_counts()
    top = int(counts.max())
    return int(min(int(v) for v, c in counts.items() if int(c) == top))


# ----------------------------------------------------------------------------- strict record checks


def record_fields(record: Any, names: Sequence[str], what: str = "record") -> Mapping[str, Any]:
    if not isinstance(record, Mapping):
        raise ExplanationError(f"a {what} must be an object")
    keys = {str(k) for k in record}
    missing = [n for n in names if n not in record]
    extra = len(keys - set(names))
    if missing or extra:
        raise ExplanationError(
            f"{what} fields differ from the request contract (missing {missing}, {extra} extra)"
        )
    return record


def strict_str(value: Any, name: str, *, nullable: bool = False, max_chars: int | None = None) -> str | None:
    if value is None and nullable:
        return None
    if type(value) is not str:
        raise ExplanationError(f"{name}: must be a string")
    if max_chars is not None and not 1 <= len(value) <= max_chars:
        raise ExplanationError(f"{name}: must have 1..{max_chars} characters")
    return value


def strict_time(value: Any, name: str) -> str:
    text = strict_str(value, name)
    assert text is not None
    micros(text, name)
    return text


def strict_float(
    value: Any, name: str, *, nullable: bool = False, minimum: float | None = None
) -> float | None:
    if value is None and nullable:
        return None
    ok = isinstance(value, int | float | np.integer | np.floating) and not isinstance(value, bool | np.bool_)
    if not ok or not math.isfinite(float(value)):
        raise ExplanationError(f"{name}: must be a finite number")
    out = float(value)
    if minimum is not None and out < minimum:
        raise ExplanationError(f"{name}: must be >= {minimum}")
    return out


def strict_int(
    value: Any, name: str, *, nullable: bool = False, values: Sequence[int] | None = None
) -> int | None:
    if value is None and nullable:
        return None
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise ExplanationError(f"{name}: must be an integer")
    out = int(value)
    if values is not None and out not in values:
        raise ExplanationError(f"{name}: outside its declared values")
    return out


def strict_list(value: Any, name: str, max_items: int) -> list[Any]:
    if not isinstance(value, list):
        raise ExplanationError(f"{name}: must be a list")
    if len(value) > max_items:
        raise ExplanationError(f"{name}: more than {max_items} entries")
    return value
