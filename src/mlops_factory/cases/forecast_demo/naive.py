"""Baseline: seasonal naive 168h and the fixed fallback rule (U03, experiment model `seasonal-naive`).

The forecast of `[t, t + 1h)` is the count of the same hour one week earlier (`t - 168h`). When that
hour was not observed, the fixed rule `seasonal-naive/1` takes the first available of
1. the count at `t - 168h` (same hour last week),
2. the count at `t - 336h` (same hour two weeks earlier),
3. the train profile of the target hour: the mean train count of its (weekday, hour) cell (weekday
   and hour from the target-hour calendar), or the overall train mean for a cell without train rows.
Only hours before the origin and values fitted on train are used; nothing is interpolated, and no
value after the origin is read. `fallback` is true when step 1 was not available. The comparison model
uses the same rule (its own copy in `fallback.json`) when one of its required lags is missing.

Saved as canonical JSON (`model.json` / `fallback.json`); predictions are >= 0 because counts are.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mlops_factory.cases.forecast_demo import features as ft
from mlops_factory.cases.forecast_demo.artifacts import ArtifactError, json_bytes, read_json

FAMILY = "seasonal_naive_168h"
SCHEMA = "factory.forecast.seasonal_naive/v1"
SEASON_HOURS = 168
SECOND_SEASON_HOURS = 336
FALLBACK_RULE = "seasonal-naive/1"
SOURCES: tuple[str, ...] = ("lag_168h", "lag_336h", "profile")
CELLS = 7 * 24
_WEEKDAY = ft.CALENDAR.index("weekday")
_HOUR = ft.CALENDAR.index("hr")


def cell(calendar: np.ndarray) -> np.ndarray:
    """Profile cell of each target hour: weekday (Sunday = 0) * 24 + hour."""
    return (calendar[:, _WEEKDAY].astype(np.int64) * 24 + calendar[:, _HOUR].astype(np.int64)).astype(
        np.int64
    )


@dataclass(frozen=True)
class SeasonalNaive:
    profile: np.ndarray  # (168,) mean train count per cell (overall mean for an empty cell)
    profile_rows: np.ndarray  # (168,) train rows per cell
    overall_mean: float
    fit_rows: int

    @classmethod
    def fit(cls, calendar: np.ndarray, y: np.ndarray) -> SeasonalNaive:
        """`calendar`: target-hour calendars of the observed train hours, `y` their counts."""
        y = np.asarray(y, dtype=np.float64)
        if y.ndim != 1 or len(y) == 0 or calendar.shape != (len(y), len(ft.CALENDAR)):
            raise ValueError(f"need observed train hours with calendars, got {calendar.shape} / {y.shape}")
        if not np.isfinite(y).all() or (y < 0).any():
            raise ValueError("train counts must be finite and >= 0")
        c = cell(calendar)
        rows = np.bincount(c, minlength=CELLS).astype(np.int64)
        sums = np.bincount(c, weights=y, minlength=CELLS)
        overall = float(y.sum() / len(y))
        with np.errstate(invalid="ignore", divide="ignore"):
            profile = np.where(rows > 0, sums / np.maximum(rows, 1), overall)
        return cls(profile.astype(np.float64), rows, overall, len(y))

    @property
    def empty_cells(self) -> int:
        return int((self.profile_rows == 0).sum())

    def predict(self, cnt_win: np.ndarray, calendar: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(prediction, fallback, source index into `SOURCES`) for each window."""
        week = ft.lag(cnt_win, SEASON_HOURS)
        two = ft.lag(cnt_win, SECOND_SEASON_HOURS)
        prof = self.profile[cell(calendar)]
        has_week = ~np.isnan(week)
        has_two = ~np.isnan(two)
        pred = np.where(has_week, week, np.where(has_two, two, prof))
        source = np.where(has_week, 0, np.where(has_two, 1, 2)).astype(np.int64)
        return np.maximum(pred, 0.0) + 0.0, ~has_week, source

    # ------------------------------------------------------------------ files

    def to_doc(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA,
            "family": FAMILY,
            "rule": FALLBACK_RULE,
            "steps": list(SOURCES),
            "season_hours": SEASON_HOURS,
            "profile_key": "weekday * 24 + hr of the target-hour calendar (weekday Sunday = 0)",
            "profile": [float(v) for v in self.profile],
            "profile_rows": [int(v) for v in self.profile_rows],
            "overall_mean": float(self.overall_mean),
            "empty_cells": self.empty_cells,
            "fit_rows": int(self.fit_rows),
        }

    def to_bytes(self) -> bytes:
        return json_bytes(self.to_doc())

    @classmethod
    def from_doc(cls, doc: Any) -> SeasonalNaive:
        if (
            not isinstance(doc, dict)
            or doc.get("schema_version") != SCHEMA
            or doc.get("rule") != FALLBACK_RULE
        ):
            raise ArtifactError(f"not a {FALLBACK_RULE} seasonal-naive document")
        if doc.get("season_hours") != SEASON_HOURS or doc.get("steps") != list(SOURCES):
            raise ArtifactError("seasonal-naive document describes another rule")
        try:
            profile = np.asarray(doc["profile"], dtype=np.float64)
            rows = np.asarray(doc["profile_rows"], dtype=np.int64)
            overall = float(doc["overall_mean"])
            fit_rows = int(doc["fit_rows"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ArtifactError(f"seasonal-naive document is incomplete ({exc})") from exc
        if profile.shape != (CELLS,) or rows.shape != (CELLS,):
            raise ArtifactError("seasonal-naive profile must have 168 cells")
        if not (
            np.isfinite(profile).all() and (profile >= 0).all() and math.isfinite(overall) and overall >= 0
        ):
            raise ArtifactError("seasonal-naive profile must be finite and >= 0")
        return cls(profile, rows, overall, fit_rows)

    @classmethod
    def load(cls, path: Path) -> SeasonalNaive:
        try:
            return cls.from_doc(read_json(path))
        except ValueError as exc:
            if isinstance(exc, ArtifactError):
                raise
            raise ArtifactError(f"{path.name}: not strict JSON ({exc})") from exc
