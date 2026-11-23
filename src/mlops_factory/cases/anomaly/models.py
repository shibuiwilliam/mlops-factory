"""One scoring interface over the two anomaly models (used by `predict_dev` and the Predictor)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from sklearn.ensemble import IsolationForest

from mlops_factory.cases.anomaly import baseline, iforest
from mlops_factory.cases.anomaly.baseline import RobustDistance

# experiment-contract model id -> (file name, loader); loaders match contracts/cases/anomaly/experiment.yaml
MODEL_FILES: dict[str, tuple[str, str]] = {
    "robust-distance": ("model.npz", "npz"),
    "iforest": ("model.skops", "skops"),
}
FAMILIES: dict[str, str] = {"robust-distance": baseline.FAMILY, "iforest": iforest.FAMILY}


class Scorer(Protocol):
    def score(self, x: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class IForestScorer:
    model: IsolationForest

    def score(self, x: np.ndarray) -> np.ndarray:
        return iforest.score(self.model, x)


def load_scorer(model_id: str, path: Path, trusted: tuple[str, ...] = iforest.TRUSTED_TYPES) -> Scorer:
    if model_id == "robust-distance":
        return RobustDistance.load(path)
    if model_id == "iforest":
        return IForestScorer(iforest.load(path, trusted))
    raise ValueError(f"unknown anomaly model {model_id!r}")
