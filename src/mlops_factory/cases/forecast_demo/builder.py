"""Agent-side request builder of the forecast case (U03; rules F1–F3 of `interfaces/cases.py`).

Used for the dev parity check (the Predictor on built requests must reproduce the dev prediction
file), for batch inputs and for tests. The trusted acceptance side (G04) implements the same rules with
its own code; U07 compares the two builders.

For an origin `t` (on the hour):
- F1/F2 `history` lists *every* hour `t - 336h .. t - 1h` in increasing order. An hour that the series
  does not describe or whose count was not observed has `cnt` null, and every weather field it lacks is
  null; nothing is interpolated. Only hours before the origin are read.
- F3 `calendar` is the calendar of the target hour `[t, t + 1h)` (known in advance). A target hour
  without a calendar cannot be requested (`BuildError`).
The request never contains the row id, the target of the predicted hour or a forbidden column.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa

from mlops_factory.cases.forecast_demo import features as ft
from mlops_factory.interfaces.cases import canonical_time


class BuildError(ValueError):
    pass


def _num(value: float) -> float | None:
    return None if math.isnan(value) else float(value)


def _int(value: float) -> int | None:
    """A category code as the request's integer; a fractional code is refused, never truncated."""
    if math.isnan(value):
        return None
    if value % 1 != 0:
        raise BuildError("weathersit is not a whole number (the time-axis check refuses such data)")
    return int(value)


def series(frames: Sequence[pd.DataFrame], *, weather_prefix: str = "") -> ft.Grid:
    """The hourly grid of split frames (`.factory/data/splits/forecast_demo/*.parquet`, weather columns
    unprefixed) or of features frames (`weather_prefix=features.LAG_PREFIX`)."""
    return ft.Grid.from_frames(frames, weather_prefix=weather_prefix)


def build_request(grid: ft.Grid, origin: pd.Timestamp) -> dict[str, Any]:
    return build_requests(grid, [origin])[0]


def _entry(grid: ft.Grid, q: int, ts: pd.Timestamp) -> dict[str, Any]:
    """History entry of grid slot `q` (q < 0: an hour before the series, nothing observed)."""
    entry: dict[str, Any] = {"ts": canonical_time(ts), "cnt": None if q < 0 else _num(float(grid.cnt[q]))}
    for j, name in enumerate(ft.WEATHER):
        value = None if q < 0 else float(grid.weather[q, j])
        if name == "weathersit":
            entry[name] = None if value is None else _int(value)
        else:
            entry[name] = None if value is None else _num(value)
    return entry


def build_requests(grid: ft.Grid, origins: Sequence[pd.Timestamp] | pd.Series) -> list[dict[str, Any]]:
    times = pd.DatetimeIndex(origins)
    if times.tz is None or str(times.tz) != "UTC":
        raise BuildError("origins must be aware UTC times")
    if not (times.floor("h") == times).all():
        raise BuildError("origins must be on the hour")
    pos = grid.positions(times)
    slots: dict[int, dict[str, Any]] = {}  # entries depend on the slot only; each request gets copies
    out: list[dict[str, Any]] = []
    for t, p in zip(times, pos, strict=True):
        cal = grid.calendar[p]
        if np.isnan(cal).any():
            raise BuildError(f"the target hour {canonical_time(t)} has no calendar")
        history = []
        for k in range(ft.HISTORY_HOURS, 0, -1):  # t - 336h .. t - 1h, never the origin or later
            q = int(p) - k
            if q not in slots:
                slots[q] = _entry(grid, q, t - pd.Timedelta(hours=k))
            history.append(dict(slots[q]))
        out.append(
            {
                "origin": canonical_time(t),
                "horizon_hours": ft.HORIZON_HOURS,
                "calendar": {c: int(cal[j]) for j, c in enumerate(ft.CALENDAR)},
                "history": history,
            }
        )
    return out


def batch_table(requests: Sequence[dict[str, Any]], row_ids: Sequence[str]) -> pa.Table:
    """A batch input (S03): `row_id` + the request fields, with explicit Arrow types so that nulls and
    integer fields keep their declared types through Parquet."""
    entry = pa.struct(
        [
            ("ts", pa.string()),
            ("cnt", pa.float64()),
            ("weathersit", pa.int64()),
            *((w, pa.float64()) for w in ft.WEATHER if w != "weathersit"),
        ]
    )
    schema = pa.schema(
        [
            ("row_id", pa.string()),
            ("origin", pa.string()),
            ("horizon_hours", pa.int64()),
            ("calendar", pa.struct([(c, pa.int64()) for c in ft.CALENDAR])),
            ("history", pa.list_(entry)),
        ]
    )
    rows = [{"row_id": str(r), **req} for r, req in zip(row_ids, requests, strict=True)]
    return pa.Table.from_pylist(rows, schema=schema)
