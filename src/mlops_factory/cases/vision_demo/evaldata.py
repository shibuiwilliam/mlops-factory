"""Trusted-side dev evaluation inputs of the vision case (G01 threshold drafts, U05).

Joins the saved dev predictions (`.factory/work/vision_demo/predictions/<model>/dev.parquet`, predicted
`label` and class probabilities, no true label) with the dev labels of the D02 split
(`.factory/data/splits/vision_demo/dev.npz`) by row id. `scores` are the predicted labels (the
multiclass column of `interfaces/evaluation.py`); `metric_params` give `n_classes = 10` to macro-F1
and accuracy. Slices are the evaluation contract's `label == <k>` definitions, parsed strictly
(never evaluated as code). Only arrays leave this module; nothing is printed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from mlops_factory.cases.vision_demo import CASE, MODEL_DIRS, MODELS, N_CLASSES
from mlops_factory.cases.vision_demo import data as vd
from mlops_factory.contracts.contracts import EvaluationContract
from mlops_factory.paths import FactoryPaths

_SLICE = re.compile(r"^\s*label\s*==\s*([0-9])\s*$")


class EvalDataError(ValueError):
    pass


@dataclass(frozen=True)
class DevEvalInputs:
    model: str
    source: Path  # the dev prediction file (checked again by G01's dev-source rules)
    row_ids: np.ndarray
    y_true: np.ndarray
    scores: np.ndarray  # predicted labels (int64)
    slices: dict[str, np.ndarray]
    metric_params: dict[str, dict[str, float]] = field(default_factory=dict)


def slice_masks(contract: EvaluationContract, y_true: np.ndarray) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for spec in contract.slices:
        m = _SLICE.match(spec.definition)
        if m is None or int(m.group(1)) >= N_CLASSES:
            raise EvalDataError(f"slice {spec.name}: unsupported definition {spec.definition!r}")
        out[spec.name] = np.asarray(y_true) == int(m.group(1))
    return out


def dev_inputs(root: Path, model: str, contract: EvaluationContract) -> DevEvalInputs:
    model_dir = MODEL_DIRS.get(model, model)
    if model_dir not in MODELS:
        raise EvalDataError(f"unknown model {model!r}; choose from {sorted(MODELS)}")
    paths = FactoryPaths(root)
    source = paths.work / CASE / "predictions" / model_dir / "dev.parquet"
    pred = pd.read_parquet(source, columns=["row_id", "label"])
    pred["row_id"] = pred["row_id"].astype(str)
    dev = vd.load_split(paths.data / "splits" / CASE / "dev.npz")
    truth = pd.DataFrame({"row_id": dev.row_ids.astype(str), "y_true": dev.labels})
    if pred["row_id"].duplicated().any() or set(pred["row_id"]) != set(truth["row_id"]):
        raise EvalDataError(f"{model_dir}: dev predictions do not cover the dev split exactly once")
    joined = pred.merge(truth, on="row_id", how="inner", validate="one_to_one")
    y_true = joined["y_true"].astype(np.int64).to_numpy()
    params = {"n_classes": float(N_CLASSES)}
    return DevEvalInputs(
        model=model_dir,
        source=source,
        row_ids=joined["row_id"].to_numpy(),
        y_true=y_true,
        scores=joined["label"].astype(np.int64).to_numpy(),
        slices=slice_masks(contract, y_true),
        metric_params={"macro_f1": dict(params), "accuracy": dict(params)},
    )
