"""Trusted-side dev evaluation inputs for the anomaly case (added at U01/G01 integration).

Joins the saved dev predictions (`.factory/work/anomaly_demo/predictions/<model>/dev.parquet`, no
labels) with the dev labels and slice masks from the D02 split, on the trusted side, for the G01
threshold proposal and dev gate. Slice definitions come from the evaluation contract and are
parsed strictly (`<column> == '<value>'` on an allowed input column); they are never evaluated as
code. Only arrays leave this module; nothing is printed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from mlops_factory.cases.anomaly_demo import MODELS
from mlops_factory.cases.anomaly_demo import features as ft
from mlops_factory.contracts.contracts import EvaluationContract
from mlops_factory.paths import FactoryPaths

CASE = "anomaly_demo"
_SLICE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 _\[\]]*?)\s*==\s*'([^'\\]{1,64})'\s*$")


class EvalDataError(ValueError):
    pass


@dataclass(frozen=True)
class DevEvalInputs:
    model: str
    source: Path  # the dev prediction file (checked again by G01's dev-source rules)
    row_ids: np.ndarray
    y_true: np.ndarray
    scores: np.ndarray
    slices: dict[str, np.ndarray]
    threshold: float  # the dev-chosen cut frozen into the candidate
    alert_rate_cap: float


def slice_masks(contract: EvaluationContract, frame: pd.DataFrame) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for spec in contract.slices:
        m = _SLICE.match(spec.definition)
        if m is None or m.group(1) not in ft.INPUT_COLUMNS:
            raise EvalDataError(f"slice {spec.name}: unsupported definition {spec.definition!r}")
        out[spec.name] = (frame[m.group(1)].astype(str) == m.group(2)).to_numpy()
    return out


def dev_inputs(root: Path, model: str, contract: EvaluationContract) -> DevEvalInputs:
    if model not in MODELS:
        raise EvalDataError(f"unknown model {model!r}; choose from {sorted(MODELS)}")
    paths = FactoryPaths(root)
    source = paths.work / CASE / "predictions" / model / "dev.parquet"
    pred = pd.read_parquet(source, columns=["row_id", "score"])
    dev = pd.read_parquet(
        paths.data / "splits" / CASE / "dev.parquet", columns=["row_id", ft.TARGET, *ft.INPUT_COLUMNS]
    )
    pred["row_id"] = pred["row_id"].astype(str)
    dev["row_id"] = dev["row_id"].astype(str)
    if pred["row_id"].duplicated().any() or set(pred["row_id"]) != set(dev["row_id"]):
        raise EvalDataError(f"{model}: dev predictions do not cover the dev split exactly once")
    joined = pred.merge(dev, on="row_id", how="inner", validate="one_to_one")
    doc = json.loads((paths.work / CASE / "model" / model / "threshold.json").read_text())
    return DevEvalInputs(
        model=model,
        source=source,
        row_ids=joined["row_id"].to_numpy(),
        y_true=joined[ft.TARGET].astype(np.int64).to_numpy(),
        scores=joined["score"].astype(np.float64).to_numpy(),
        slices=slice_masks(contract, joined),
        threshold=float(doc["threshold"]),
        alert_rate_cap=float(doc["alert_rate_cap"]),
    )
