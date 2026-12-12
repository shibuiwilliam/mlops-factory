"""One predict interface over the forecast models (used by `predict_dev` and the Predictor).

`predict(cnt_win, wx_last, calendar)` takes the windows of `features.Grid.windows` (or the same arrays
built from requests) and returns the prediction (>= 0), the fallback flag and the source of each value
(`SOURCES`: the model itself, or a step of the seasonal-naive rule).

M03: `xgboost` and `lightgbm` (native boosters, `boosters.py`) answer exactly where `hgb-lag` does: the model
for the hours whose required lags were observed, the frozen seasonal-naive fallback elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from mlops_factory.cases.forecast_demo import boosters, hgb, naive
from mlops_factory.cases.forecast_demo import features as ft
from mlops_factory.cases.forecast_demo.naive import SeasonalNaive

# experiment-contract model id -> (model file, loader); loaders match the case's experiment.yaml
MODEL_FILES: dict[str, tuple[str, str]] = {
    "seasonal-naive": ("model.json", "json"),
    "hgb-lag": ("model.skops", "skops"),
    **boosters.MODEL_FILES,  # M03 (experiment.v2): native booster files, candidate.v2 only
}
FALLBACK_FILE = "fallback.json"  # the seasonal-naive rule next to the comparison model
FAMILIES: dict[str, str] = {"seasonal-naive": naive.FAMILY, "hgb-lag": hgb.FAMILY, **boosters.FAMILIES}
SOURCES: tuple[str, ...] = ("model", *naive.SOURCES)


def model_artifacts(model_id: str) -> tuple[str, ...]:
    """Model files of one model (fitted on train), in bundle order."""
    files = (MODEL_FILES[model_id][0],)
    return (*files, FALLBACK_FILE) if model_id != "seasonal-naive" else files


class Forecaster(Protocol):
    def predict(
        self, cnt_win: np.ndarray, wx_last: np.ndarray, calendar: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


@dataclass(frozen=True)
class NaiveForecaster:
    model: SeasonalNaive

    def predict(
        self, cnt_win: np.ndarray, wx_last: np.ndarray, calendar: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ft.window_features(cnt_win, wx_last, calendar)  # same input checks as the comparison model
        pred, fallback, source = self.model.predict(cnt_win, calendar)
        return pred, fallback, source + 1


@dataclass(frozen=True)
class HgbForecaster:
    model: HistGradientBoostingRegressor
    fallback: SeasonalNaive

    def predict(
        self, cnt_win: np.ndarray, wx_last: np.ndarray, calendar: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = ft.window_features(cnt_win, wx_last, calendar)
        use = ft.required_lags_observed(cnt_win)
        pred, _, source = self.fallback.predict(cnt_win, calendar)
        pred = pred.copy()
        source = source + 1
        if use.any():
            pred[use] = hgb.predict(self.model, x[use])
            source[use] = 0
        return pred, ~use, source


@dataclass(frozen=True)
class BoosterForecaster:
    """A native booster over the same composition as `HgbForecaster` (M03)."""

    model: Any
    fallback: SeasonalNaive

    def predict(
        self, cnt_win: np.ndarray, wx_last: np.ndarray, calendar: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = ft.window_features(cnt_win, wx_last, calendar)
        use = ft.required_lags_observed(cnt_win)
        pred, _, source = self.fallback.predict(cnt_win, calendar)
        pred = pred.copy()
        source = source + 1
        if use.any():
            pred[use] = boosters.predict(self.model, x[use])
            source[use] = 0
        return pred, ~use, source


def load_forecaster(
    model_id: str,
    model_dir_files: dict[str, Path],
    trusted: tuple[str, ...] = hgb.TRUSTED_TYPES,
    *,
    digest: str | None = None,
) -> Forecaster:
    """`model_dir_files`: file name (`model_artifacts`) -> path. `digest` pins a booster's model file (the
    digest the train stage recorded); without it a booster file is probed by a sacrificial child first."""
    if model_id == "seasonal-naive":
        return NaiveForecaster(SeasonalNaive.load(model_dir_files["model.json"]))
    if model_id == "hgb-lag":
        return HgbForecaster(
            hgb.load(model_dir_files["model.skops"], trusted),
            SeasonalNaive.load(model_dir_files[FALLBACK_FILE]),
        )
    if model_id in boosters.BOOSTERS:
        return BoosterForecaster(
            boosters.load(model_id, model_dir_files[MODEL_FILES[model_id][0]], digest=digest),
            SeasonalNaive.load(model_dir_files[FALLBACK_FILE]),
        )
    raise ValueError(f"unknown forecast model {model_id!r}")


def load_dir(model_id: str, directory: Path, *, digest: str | None = None) -> Forecaster:
    return load_forecaster(
        model_id, {name: directory / name for name in model_artifacts(model_id)}, digest=digest
    )
