"""Trusted-side dev evaluation inputs for the forecast case (U03; G01 threshold drafts and dev gates).

Joins the saved dev predictions (`.factory/work/forecast_demo/predictions/<model>/dev.parquet`: `row_id`,
`prediction`, `fallback`; no target) with the dev targets, the target-hour calendar and the time of
the D02 split. Returns aligned arrays: `y_true` (counts), `scores` (the predictions), `row_ids`,
`slices` (the evaluation contract's slices, parsed strictly by `report.slice_mask`, never evaluated
as code) and `blocks` (the UTC day of each origin: the contract's `ci.block: day`). Only the evaluable
dev hours (observed target) are predicted; a missing target is not evaluable and is not an input
here. Nothing is printed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.cases.forecast_demo import CASE, STAGE_MODEL_DIRS, STAGE_MODELS
from mlops_factory.cases.forecast_demo import features as ft
from mlops_factory.cases.forecast_demo.report import day_blocks, slice_masks
from mlops_factory.contracts.contracts import EvaluationContract
from mlops_factory.paths import FactoryPaths


class EvalDataError(ValueError):
    pass


@dataclass(frozen=True)
class DevEvalInputs:
    model: str
    source: Path  # the dev prediction file (checked again by G01's dev-source rules)
    row_ids: np.ndarray
    y_true: np.ndarray
    scores: np.ndarray  # predictions (rentals in the hour)
    slices: dict[str, np.ndarray]
    blocks: np.ndarray  # UTC day of each origin
    fallback: np.ndarray
    metric_params: dict[str, dict[str, float]] = field(default_factory=dict)
    coverage: dict[str, Any] = field(default_factory=dict)


def dev_inputs(root: Path, model: str, contract: EvaluationContract) -> DevEvalInputs:
    model_dir = STAGE_MODEL_DIRS.get(model, model)
    if model_dir not in STAGE_MODELS:
        raise EvalDataError(f"unknown model {model!r}; choose from {sorted(STAGE_MODELS)}")
    paths = FactoryPaths(root)
    source = paths.work / CASE / "predictions" / model_dir / "dev.parquet"
    pred = pd.read_parquet(source, columns=["row_id", "prediction", "fallback"])
    dev = pd.read_parquet(
        paths.data / "splits" / CASE / "dev.parquet",
        columns=["row_id", ft.TS, ft.TARGET, ft.TARGET_MISSING, *ft.CALENDAR],
    )
    pred["row_id"] = pred["row_id"].astype(str)
    dev["row_id"] = dev["row_id"].astype(str)
    evaluable = dev.loc[~dev[ft.TARGET_MISSING].astype(bool)]
    if pred["row_id"].duplicated().any() or set(pred["row_id"]) != set(evaluable["row_id"]):
        raise EvalDataError(f"{model_dir}: dev predictions do not cover the evaluable dev hours exactly once")
    joined = pred.merge(evaluable, on="row_id", how="inner", validate="one_to_one").sort_values(ft.TS)
    calendar = joined.loc[:, list(ft.CALENDAR)].to_numpy(dtype=np.float64)
    missing = int(dev[ft.TARGET_MISSING].astype(bool).sum())
    return DevEvalInputs(
        model=model_dir,
        source=source,
        row_ids=joined["row_id"].to_numpy(),
        y_true=joined[ft.TARGET].to_numpy(dtype=np.float64),
        scores=joined["prediction"].to_numpy(dtype=np.float64),
        slices=slice_masks(contract, calendar),
        blocks=day_blocks(joined[ft.TS]),
        fallback=joined["fallback"].to_numpy(dtype=bool),
        coverage={
            "dev_grid_hours": len(dev),
            "evaluable_hours": len(evaluable),
            "missing_target_hours": missing,
        },
    )
