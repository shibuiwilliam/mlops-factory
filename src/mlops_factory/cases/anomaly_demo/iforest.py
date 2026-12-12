"""Comparison model: scikit-learn IsolationForest on the train normals (U01, model `iforest`).

- Fitted on the encoded matrix of normal train rows only, as a DataFrame with `ENCODED_NAMES`
  columns (so `feature_names_in_` documents and enforces the input columns), fixed
  `random_state`, `n_jobs=1` (one CPU training at a time, CLAUDE.md §3).
- Score = `-score_samples(x)`: scikit-learn's value is higher for normal points, the negation
  makes a larger score more anomalous, like every score in this case.
- Trees run in float32. A finite reading beyond the float32 range would make scikit-learn refuse
  the input, so readings are clipped to +/-`FLOAT32_SAFE` first; every tree threshold lies inside
  the train range, so a value beyond it takes the same branch as the clipped one (same score).
- Saved with skops (never pickle/joblib). `TRUSTED_TYPES` is the approved allowlist for this
  family: loading refuses any other type the archive asks for.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from mlops_factory.cases.anomaly_demo import features as ft
from mlops_factory.cases.anomaly_demo.artifacts import ArtifactError, canonical_skops, write_atomic
from mlops_factory.skops_io import skops_io

sio = skops_io()  # without importing torch (mlops_factory/skops_io.py)

FAMILY = "isolation_forest"
TRUSTED_TYPES: tuple[str, ...] = ("sklearn.tree._tree.Tree",)
FLOAT32_SAFE = 1.0e30
DEFAULTS: dict[str, Any] = {"n_estimators": 100, "max_samples": 256, "max_features": 1.0}


def _frame(x: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(np.clip(x, -FLOAT32_SAFE, FLOAT32_SAFE), columns=list(ft.ENCODED_NAMES))


def fit(x: np.ndarray, *, seed: int, params: Mapping[str, Any] | None = None) -> IsolationForest:
    """`x` is an encoded matrix (`features.encode`) of train normals only."""
    if x.ndim != 2 or x.shape[1] != len(ft.ENCODED_NAMES) or x.shape[0] < 2:
        raise ValueError(f"need an (n>=2, {len(ft.ENCODED_NAMES)}) encoded matrix, got {x.shape}")
    p = {**DEFAULTS, **(params or {})}
    model = IsolationForest(
        n_estimators=int(p["n_estimators"]),
        max_samples=min(int(p["max_samples"]), x.shape[0]),
        max_features=float(p["max_features"]),
        random_state=int(seed),
        n_jobs=1,
    )
    model.fit(_frame(x))
    return model


def score(model: IsolationForest, x: np.ndarray) -> np.ndarray:
    if x.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    return np.asarray(-model.score_samples(_frame(x)), dtype=np.float64)


def to_bytes(model: IsolationForest) -> bytes:
    data = canonical_skops(sio.dumps(model))
    check = loads(data)  # the renumbered archive must load to a model that scores identically
    probe = np.vstack(
        [
            np.zeros(len(ft.ENCODED_NAMES)),
            np.linspace(-3.0, 3.0, len(ft.ENCODED_NAMES)),
            np.full(len(ft.ENCODED_NAMES), 1.0e3),
        ]
    )
    if not np.array_equal(score(check, probe), score(model, probe)):
        raise ArtifactError("canonical skops archive does not reproduce the model's scores")
    return data


def save(model: IsolationForest, path: Path) -> None:
    write_atomic(path, to_bytes(model))


def loads(data: bytes, trusted: tuple[str, ...] = TRUSTED_TYPES) -> IsolationForest:
    present = sorted(set(sio.get_untrusted_types(data=data)))
    outside = [t for t in present if t not in set(TRUSTED_TYPES) or t not in set(trusted)]
    if outside:
        raise ArtifactError(f"skops archive needs types outside the approved allowlist: {outside}")
    model = sio.loads(data, trusted=present)
    if not isinstance(model, IsolationForest):
        raise ArtifactError(f"skops archive holds {type(model).__name__}, not IsolationForest")
    names = [str(n) for n in getattr(model, "feature_names_in_", [])]
    if names != list(ft.ENCODED_NAMES):
        raise ArtifactError(f"model was fitted on {names}, expected {list(ft.ENCODED_NAMES)}")
    return model


def load(path: Path, trusted: tuple[str, ...] = TRUSTED_TYPES) -> IsolationForest:
    return loads(path.read_bytes(), trusted)
