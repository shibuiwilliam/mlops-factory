"""Inputs, time axis and window features of the forecast case (U03, `forecast-features/1`).

Point in time. The target of origin `t` is the demand of `[t, t + 1h)`. At `t` the known values are
the counts and weather of hours `<= t - 1h` (data contract `available_after: 1h`) and the calendar of
the target hour itself (a known future value). Every feature is computed from a *window*: the 336
hourly slots `t - 336h .. t - 1h` (`interfaces/cases.py` rule F1) plus the target-hour calendar.
The pipeline builds the windows of all origins from the hourly grid (`Grid.windows`), the Predictor
builds the same arrays from a request; both call `window_features` on them, so a request built by the
F1–F3 rules gives exactly the features (and the prediction) of the dev file.

Checks
- `check_contract`: the configured features are the time axis and the calendar only; the weather is
  configured as lagged inputs; forbidden/target/id columns and lag-only columns used as same-interval
  features are refused (`LeakageError`); `casual`/`registered` must stay forbidden; the lag used here
  (`MIN_LAG_HOURS`) must be at least every lag-only column's `available_after`.
- `check_time_axis` (before anything is fitted): `ts` is aware UTC, on the hour, strictly increasing
  and equally spaced by 1h within each split (missing hours are rows with `target_missing`), dev
  starts after train, `target_missing` agrees with `cnt`, counts are finite and >= 0, and the
  calendar of every row that has one agrees with its `ts` (hour, month, weekday Sunday=0, year
  offset 2011, working day = weekday 1..5 and not a holiday), and observed weather is finite with a
  whole-number `weathersit` (requests carry it as an integer, so both paths see the same value).

Missing values are never interpolated: an unobserved slot is NaN in the window. Means are taken over
the observed slots only (sum and count; counts are whole numbers, so the sums are exact in any order).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.canonical import digest_json
from mlops_factory.contracts.contracts import DataContract
from mlops_factory.contracts.registry import load_document
from mlops_factory.data import validate as va
from mlops_factory.interfaces.cases import (
    FORECAST_CALENDAR,
    FORECAST_HISTORY_HOURS,
    FORECAST_HORIZON_HOURS,
    FORECAST_WEATHER,
)

PREPROCESS_VERSION = "forecast-features/1"
ROW_ID = "row_id"
TS = "ts"
TARGET = "cnt"
TARGET_MISSING = "target_missing"
LAG_PREFIX = "lagged_input__"  # set by the generic features stage (pipelines/stage.py)
CALENDAR: tuple[str, ...] = FORECAST_CALENDAR
WEATHER: tuple[str, ...] = FORECAST_WEATHER
CONFIG_FEATURES: tuple[str, ...] = (TS, *CALENDAR, TARGET_MISSING)
HISTORY_HOURS = FORECAST_HISTORY_HOURS
HORIZON_HOURS = FORECAST_HORIZON_HOURS
MIN_LAG_HOURS = 1  # the most recent value used is the one of [t-1h, t)
YEAR_ORIGIN = 2011  # `yr` = year - 2011 (UCI Bike Sharing readme)
# declared again here (and checked against the contract) so a contract edit cannot silently turn one
# of them into a feature
FORBIDDEN_COLUMNS: tuple[str, ...] = ("instant", "casual", "registered", TARGET)
TARGET_COMPONENTS: tuple[str, ...] = ("casual", "registered")

CNT_LAGS: tuple[int, ...] = (1, 2, 3, 24, 48, 168, 336)
REQUIRED_LAGS: tuple[int, ...] = (1, 24, 168)  # any of them missing -> the seasonal-naive fallback
SAME_HOUR_LAGS: tuple[int, ...] = tuple(24 * k for k in range(1, 15))
ROLLING_HOURS: tuple[int, ...] = (24, 168)
FEATURE_NAMES: tuple[str, ...] = (
    *(f"cal_{c}" for c in CALENDAR),
    *(f"cnt_lag_{lag}h" for lag in CNT_LAGS),
    *(f"cnt_mean_{h}h" for h in ROLLING_HOURS),
    "cnt_same_hour_mean_14d",
    "cnt_observed_24h",
    *(f"{w}_lag_1h" for w in WEATHER),
)
# calendar value ranges (checked in the time axis and in requests)
CALENDAR_RANGES: dict[str, tuple[int, int]] = {
    "season": (1, 4),
    "yr": (0, 99),
    "mnth": (1, 12),
    "hr": (0, 23),
    "holiday": (0, 1),
    "weekday": (0, 6),
    "workingday": (0, 1),
}


class FeatureError(ValueError):
    """The configuration or the frame cannot be turned into model inputs."""


class TimeAxisError(ValueError):
    """The hourly time axis is not what the features assume (checked before training)."""


# ----------------------------------------------------------------------------- contract


def load_contract(root: Path) -> DataContract:
    doc = load_document(root / "contracts" / "cases" / "forecast_demo" / "data.yaml", expect=DataContract)
    assert isinstance(doc, DataContract)
    return doc


def lag_hours(value: str) -> float:
    """`available_after` ("1h", "30min", "2D") in hours."""
    for suffix, scale in (("min", 1 / 60), ("h", 1.0), ("D", 24.0)):
        if value.endswith(suffix):
            return float(value.removesuffix(suffix)) * scale
    raise FeatureError(f"unknown availability lag {value!r}")


def check_contract(contract: DataContract, features: Sequence[str], lagged: Sequence[str]) -> None:
    """Raise `LeakageError` / `FeatureError` unless the configuration is the one this encoding knows
    and the contract still forbids the target components and declares the lags this code respects."""
    va.check_feature_columns(features, contract)  # forbidden/target/id and lag-only -> LeakageError
    forbidden_lagged = sorted(set(lagged) & set(contract.forbidden_features))
    if forbidden_lagged:  # a forbidden column stays forbidden when passed as a lagged input
        raise va.LeakageError(f"forbidden/target/id columns passed as lagged inputs: {forbidden_lagged}")
    missing_forbidden = sorted(set(FORBIDDEN_COLUMNS) - set(contract.forbidden_features))
    if missing_forbidden:
        raise va.LeakageError(f"data contract no longer declares {missing_forbidden} as forbidden/target/id")
    lag_only = contract.lag_only
    for col in (*lagged, TARGET):
        if col not in lag_only:
            raise va.LeakageError(
                f"{col!r} is used from past hours but the contract declares no availability"
            )
        if lag_hours(lag_only[col]) > MIN_LAG_HOURS:
            raise va.LeakageError(
                f"{col!r} is available only after {lag_only[col]}; "
                f"these features use it after {MIN_LAG_HOURS}h"
            )
    if list(features) != list(CONFIG_FEATURES):
        raise FeatureError(
            f"features {list(features)} differ from the {PREPROCESS_VERSION} inputs {list(CONFIG_FEATURES)}"
        )
    if list(lagged) != list(WEATHER):
        raise FeatureError(
            f"lagged inputs {list(lagged)} differ from the {PREPROCESS_VERSION} weather {list(WEATHER)}"
        )
    # `hr` is declared as a time column, the others as known calendar features; none has a lag
    declared = {c.name for c in contract.columns if c.role in ("feature", "time") and not c.available_after}
    if not set(CALENDAR) <= declared:
        raise FeatureError(
            f"calendar columns {sorted(set(CALENDAR) - declared)} are not known features in the contract"
        )


def check_lagged_meta(meta: Mapping[str, Any], contract: DataContract) -> None:
    """features.json must say that the weather arrived as lagged inputs with the contract's lags."""
    got = dict(meta.get("lagged_inputs") or {})
    want = {c: contract.lag_only[c] for c in WEATHER}
    if got != want:
        raise va.LeakageError(
            f"features.json lagged inputs {got} are not the contract's lag-only weather {want}"
        )


def spec() -> dict[str, Any]:
    """The preprocessing description stored next to every model (`preprocess.json`)."""
    return {
        "version": PREPROCESS_VERSION,
        "horizon_hours": HORIZON_HOURS,
        "history_hours": HISTORY_HOURS,
        "min_lag_hours": MIN_LAG_HOURS,
        "calendar": list(CALENDAR),
        "weather": list(WEATHER),
        "cnt_lags_hours": list(CNT_LAGS),
        "required_lags_hours": list(REQUIRED_LAGS),
        "rolling_hours": list(ROLLING_HOURS),
        "same_hour_lags_hours": list(SAME_HOUR_LAGS),
        "features": list(FEATURE_NAMES),
        "dropped": list(FORBIDDEN_COLUMNS),
        "missing": "NaN slot, never interpolated; means over observed slots",
    }


def spec_digest() -> str:
    return digest_json(spec())


# ----------------------------------------------------------------------------- time axis


def _weather_problems(frame: pd.DataFrame, name: str, prefix: str) -> list[str]:
    """Observed weather must be finite; `weathersit` (a category code) a whole number, so that the
    pipeline and a request carry the same value (requests send it as an integer)."""
    absent = [prefix + w for w in WEATHER if prefix + w not in frame.columns]
    if absent:
        return [f"{name}: missing weather columns {absent}"]
    problems = []
    for w in WEATHER:
        v = pd.to_numeric(frame[prefix + w], errors="coerce")
        given = frame[prefix + w].notna()
        if (given & v.isna()).any() or not np.isfinite(v[given].to_numpy(dtype=np.float64)).all():
            problems.append(f"{name}: weather {w!r} must be a finite number where observed")
        elif w == "weathersit" and ((v[given] % 1) != 0).any():
            problems.append(f"{name}: weather 'weathersit' must be a whole number where observed")
    return problems


def _axis_problems(
    frame: pd.DataFrame, name: str, prefix: str = LAG_PREFIX
) -> tuple[list[str], dict[str, Any]]:
    problems: list[str] = []
    if TS not in frame.columns:
        return [f"{name}: no {TS!r} column"], {}
    ts = frame[TS]
    if not isinstance(ts.dtype, pd.DatetimeTZDtype) or str(ts.dt.tz) != "UTC":
        return [f"{name}: {TS!r} is {ts.dtype}, expected an aware UTC datetime"], {}
    if len(ts) == 0:
        return [f"{name}: no rows"], {}
    if ts.isna().any():
        return [f"{name}: {int(ts.isna().sum())} rows without a time"], {}
    if not (ts.dt.floor("h") == ts).all():
        problems.append(f"{name}: {int((ts.dt.floor('h') != ts).sum())} times are not on the hour")
    step = ts.diff().iloc[1:]
    if ts.duplicated().any():
        problems.append(f"{name}: {int(ts.duplicated().sum())} duplicate hours")
    if (step <= pd.Timedelta(0)).any():
        problems.append(
            f"{name}: times are not strictly increasing ({int((step <= pd.Timedelta(0)).sum())} steps)"
        )
    gaps = step[step > pd.Timedelta(hours=1)]
    if len(gaps):
        hours = int((gaps / pd.Timedelta(hours=1)).sum() - len(gaps))
        problems.append(
            f"{name}: not equally spaced by 1h ({len(gaps)} gaps, {hours} hours absent from the grid)"
        )
    odd = step[(step > pd.Timedelta(0)) & (step < pd.Timedelta(hours=1))]
    if len(odd):
        problems.append(f"{name}: {len(odd)} steps shorter than 1h")
    if TARGET not in frame.columns or TARGET_MISSING not in frame.columns:
        problems.append(f"{name}: needs {TARGET!r} and {TARGET_MISSING!r}")
        return problems, {}
    y = pd.to_numeric(frame[TARGET], errors="coerce")
    missing = frame[TARGET_MISSING].astype(bool)
    if (missing != y.isna()).any():
        problems.append(
            f"{name}: {TARGET_MISSING!r} disagrees with missing {TARGET!r} "
            f"on {int((missing != y.isna()).sum())} rows"
        )
    observed = y[~y.isna()]
    if not np.isfinite(observed.to_numpy(dtype=np.float64)).all() or (observed < 0).any():
        problems.append(f"{name}: observed {TARGET!r} must be finite and >= 0")
    problems += _calendar_problems(frame, name)
    problems += _weather_problems(frame, name, prefix)
    facts = {
        "first": ts.iloc[0].isoformat(),
        "last": ts.iloc[-1].isoformat(),
        "grid_hours": len(frame),
        "missing_target_hours": int(missing.sum()),
    }
    return problems, facts


def calendar_of(ts: pd.Series) -> dict[str, pd.Series]:
    """The calendar fields that follow from the time alone."""
    return {
        "hr": ts.dt.hour,
        "mnth": ts.dt.month,
        "weekday": (ts.dt.dayofweek + 1) % 7,  # Sunday = 0 (the dataset's convention)
        "yr": ts.dt.year - YEAR_ORIGIN,
    }


def _calendar_problems(frame: pd.DataFrame, name: str) -> list[str]:
    absent = [c for c in CALENDAR if c not in frame.columns]
    if absent:
        return [f"{name}: missing calendar columns {absent}"]
    cal = frame.loc[:, list(CALENDAR)]
    known = cal.notna().all(axis=1)
    partial = int((cal.notna().any(axis=1) & ~known).sum())
    problems = [f"{name}: {partial} rows have a partial calendar"] if partial else []
    observed = ~frame[TARGET_MISSING].astype(bool)
    if (observed & ~known).any():
        problems.append(f"{name}: {int((observed & ~known).sum())} observed hours have no calendar")
    rows = cal[known]
    for c, (lo, hi) in CALENDAR_RANGES.items():
        v = rows[c]
        if ((v % 1) != 0).any() or (v < lo).any() or (v > hi).any():
            problems.append(f"{name}: calendar {c!r} outside whole numbers {lo}..{hi}")
    for c, want in calendar_of(frame.loc[known, TS]).items():
        bad = int((rows[c] != want).sum())
        if bad:
            problems.append(f"{name}: calendar {c!r} disagrees with {TS!r} on {bad} rows")
    working = ((rows["weekday"] >= 1) & (rows["weekday"] <= 5) & (rows["holiday"] == 0)).astype(int)
    bad = int((rows["workingday"] != working).sum())
    if bad:
        problems.append(f"{name}: workingday disagrees with weekday/holiday on {bad} rows")
    return problems


def check_time_axis(
    train: pd.DataFrame, dev: pd.DataFrame, *, weather_prefix: str = LAG_PREFIX
) -> dict[str, Any]:
    """Check the hourly axis of both splits before anything is fitted. Raises `TimeAxisError` with
    every problem found; returns the facts recorded in `train.json`."""
    problems: list[str] = []
    facts: dict[str, Any] = {"spacing": "1h", "timezone": "UTC (nominal local clock, contract assumption)"}
    for name, frame in (("train", train), ("dev", dev)):
        p, f = _axis_problems(frame, name, weather_prefix)
        problems += p
        facts[name] = f
    if facts["train"] and facts["dev"]:  # both axes are readable: dev must follow train
        gap = dev[TS].min() - train[TS].max()
        if gap <= pd.Timedelta(0):
            problems.append("dev does not start after the end of train")
        facts["boundary_gap_hours"] = int(gap / pd.Timedelta(hours=1)) - 1
    if problems:
        raise TimeAxisError("; ".join(problems))
    return facts


# ----------------------------------------------------------------------------- grid and windows


@dataclass(frozen=True)
class Grid:
    """Contiguous hourly series: one slot per hour, NaN where nothing was observed."""

    ts: pd.DatetimeIndex
    cnt: np.ndarray  # (n,)
    weather: np.ndarray  # (n, len(WEATHER))
    calendar: np.ndarray  # (n, len(CALENDAR)), NaN where unknown
    row_id: np.ndarray  # (n,) str, "" for hours that no split row describes

    @classmethod
    def from_frames(cls, frames: Sequence[pd.DataFrame], *, weather_prefix: str = LAG_PREFIX) -> Grid:
        """Frames of one series (train then dev, already checked by `check_time_axis`). Hours between
        the frames that no frame describes become empty slots."""
        cols = [ROW_ID, TS, TARGET, *(weather_prefix + w for w in WEATHER), *CALENDAR]
        parts = [f.loc[:, cols] for f in frames if len(f)]
        if not parts:
            raise FeatureError("no rows to build the hourly grid from")
        df = pd.concat(parts, ignore_index=True)
        if not df[TS].is_monotonic_increasing or df[TS].duplicated().any():
            raise TimeAxisError("the frames do not form one increasing hourly series")
        full = pd.date_range(df[TS].iloc[0], df[TS].iloc[-1], freq="h", tz="UTC")
        df = df.set_index(TS).reindex(full)
        return cls(
            ts=full,
            cnt=df[TARGET].to_numpy(dtype=np.float64),
            weather=df.loc[:, [weather_prefix + w for w in WEATHER]].to_numpy(dtype=np.float64),
            calendar=df.loc[:, list(CALENDAR)].to_numpy(dtype=np.float64),
            row_id=df[ROW_ID].fillna("").astype(str).to_numpy(),
        )

    def __len__(self) -> int:
        return len(self.ts)

    def positions(self, times: Sequence[pd.Timestamp] | pd.Series) -> np.ndarray:
        idx = self.ts.get_indexer(pd.DatetimeIndex(times))
        if (idx < 0).any():
            raise FeatureError(f"{int((idx < 0).sum())} origins are not hours of the grid")
        return np.asarray(idx, dtype=np.int64)

    def windows(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For origins at grid `positions`: the counts of the 336 slots before each origin
        (column k = origin - 336h + k h) and the weather of the hour before it. Slots before the first
        grid hour are NaN. Nothing at or after an origin is read."""
        pos = np.asarray(positions, dtype=np.int64)
        padded = np.concatenate([np.full(HISTORY_HOURS, np.nan), self.cnt])
        view = np.lib.stride_tricks.sliding_window_view(padded, HISTORY_HOURS)
        cnt_win = np.ascontiguousarray(
            view[pos]
        )  # row i = padded[pos_i : pos_i + 336] = grid[pos_i - 336 : pos_i]
        prev = pos - MIN_LAG_HOURS
        wx = np.full((len(pos), len(WEATHER)), np.nan)
        ok = prev >= 0
        wx[ok] = self.weather[prev[ok]]
        return cnt_win, wx


def _mean_observed(block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    obs = ~np.isnan(block)
    with np.errstate(over="ignore"):  # huge but finite request counts sum to inf (a valid, extreme input)
        total = np.where(obs, block, 0.0).sum(axis=1)
    count = obs.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return mean, count.astype(np.float64)


def lag(cnt_win: np.ndarray, hours: int) -> np.ndarray:
    """The count of the slot `hours` before the origin (column 336 - hours)."""
    if not MIN_LAG_HOURS <= hours <= HISTORY_HOURS:
        raise FeatureError(f"lag {hours}h is outside {MIN_LAG_HOURS}..{HISTORY_HOURS}h")
    return np.asarray(cnt_win[:, HISTORY_HOURS - hours], dtype=np.float64)


def window_features(cnt_win: np.ndarray, wx_last: np.ndarray, calendar: np.ndarray) -> np.ndarray:
    """(n, len(FEATURE_NAMES)) float64 from the windows (`Grid.windows` or a request) and the
    target-hour calendar. NaN marks an unobserved input (HistGradientBoosting handles it)."""
    n = cnt_win.shape[0]
    if cnt_win.shape != (n, HISTORY_HOURS) or wx_last.shape != (n, len(WEATHER)):
        raise FeatureError(f"windows have shapes {cnt_win.shape} / {wx_last.shape}")
    if calendar.shape != (n, len(CALENDAR)) or np.isnan(calendar).any():
        raise FeatureError("every origin needs the complete calendar of its target hour")
    cols: list[np.ndarray] = [calendar[:, j] for j in range(len(CALENDAR))]
    cols += [lag(cnt_win, h) for h in CNT_LAGS]
    cols += [_mean_observed(cnt_win[:, HISTORY_HOURS - h :])[0] for h in ROLLING_HOURS]
    cols.append(_mean_observed(cnt_win[:, [HISTORY_HOURS - h for h in SAME_HOUR_LAGS]])[0])
    cols.append(_mean_observed(cnt_win[:, HISTORY_HOURS - 24 :])[1])
    cols += [wx_last[:, j] for j in range(len(WEATHER))]
    out = np.column_stack(cols).astype(np.float64)
    assert out.shape == (n, len(FEATURE_NAMES))
    return out


def required_lags_observed(cnt_win: np.ndarray) -> np.ndarray:
    observed: np.ndarray = np.all([~np.isnan(lag(cnt_win, h)) for h in REQUIRED_LAGS], axis=0)
    return observed


def origins(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows of a split that are evaluable origins: the target was observed (its calendar is known)."""
    keep = ~frame[TARGET_MISSING].astype(bool)
    return frame.loc[keep].reset_index(drop=True)


def rows_digest(row_ids: Sequence[str] | pd.Series | np.ndarray) -> str:
    """Digest of a set of row ids (order-free), as in `data.validate.FitRecord`."""
    return digest_json(sorted(map(str, row_ids)))
