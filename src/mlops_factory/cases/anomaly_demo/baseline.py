"""Baseline: robust distance from the train normals (U01, experiment model `robust-distance`).

Fit: per numeric reading, the median and the MAD (scaled by 1.4826, the normal-consistency
factor) of the *normal* train rows. A reading whose MAD is 0 falls back to its standard
deviation, then to 1.0, and the fallback is recorded. `Type` is part of the validated input but
not of the distance (a one-hot column has no meaningful MAD).

Score: the root mean square of the robust z values, so 0 is the train-normal median and a larger
score is further from it (more anomalous). Each |z| saturates at `Z_CAP`, which keeps an extreme
but finite reading scoreable (a finite, maximal score) instead of overflowing to inf.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mlops_factory.cases.anomaly_demo import features as ft
from mlops_factory.cases.anomaly_demo.artifacts import ArtifactError, npz_bytes, read_npz, write_atomic

FAMILY = "robust_mahalanobis_distance"
MAD_TO_SIGMA = 1.4826
Z_CAP = 1.0e6
USED: tuple[str, ...] = ft.NUMERIC_COLUMNS


@dataclass(frozen=True)
class RobustDistance:
    feature_names: tuple[str, ...]  # the encoded columns this model reads, in order
    center: np.ndarray
    scale: np.ndarray
    scale_fallbacks: int = 0

    @property
    def columns(self) -> list[int]:
        return [ft.ENCODED_NAMES.index(n) for n in self.feature_names]

    @classmethod
    def fit(cls, x: np.ndarray) -> RobustDistance:
        """`x` is an encoded matrix (`features.encode`) of train normals only."""
        if x.ndim != 2 or x.shape[1] != len(ft.ENCODED_NAMES) or x.shape[0] < 2:
            raise ValueError(f"need an (n>=2, {len(ft.ENCODED_NAMES)}) encoded matrix, got {x.shape}")
        cols = [ft.ENCODED_NAMES.index(n) for n in USED]
        sub = x[:, cols]
        center = np.median(sub, axis=0)
        scale = MAD_TO_SIGMA * np.median(np.abs(sub - center), axis=0)
        fallbacks = 0
        for j in range(len(cols)):
            if not scale[j] > 1e-12:
                fallbacks += 1
                sd = float(np.std(sub[:, j]))
                scale[j] = sd if sd > 1e-12 else 1.0
        return cls(USED, center.astype(np.float64), scale.astype(np.float64), fallbacks)

    def score(self, x: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore", invalid="ignore"):
            z = (x[:, self.columns] - self.center) / self.scale
        z = np.clip(np.nan_to_num(z, nan=Z_CAP, posinf=Z_CAP, neginf=-Z_CAP), -Z_CAP, Z_CAP)
        return np.asarray(np.sqrt(np.mean(z * z, axis=1)), dtype=np.float64)

    # ------------------------------------------------------------------ files

    def to_bytes(self) -> bytes:
        return npz_bytes(
            {
                "feature_names": np.array(self.feature_names, dtype=str),
                "center": self.center,
                "scale": self.scale,
                "scale_fallbacks": np.array(self.scale_fallbacks, dtype=np.int64),
            }
        )

    def save(self, path: Path) -> None:
        write_atomic(path, self.to_bytes())

    @classmethod
    def load(cls, path: Path) -> RobustDistance:
        z = read_npz(path)
        try:
            names = tuple(str(n) for n in z["feature_names"].tolist())
            center = np.asarray(z["center"], dtype=np.float64)
            scale = np.asarray(z["scale"], dtype=np.float64)
            fallbacks = int(z["scale_fallbacks"])
        except KeyError as exc:
            raise ArtifactError(f"{path.name}: missing array {exc}") from exc
        if names != USED or center.shape != (len(USED),) or scale.shape != (len(USED),):
            raise ArtifactError(f"{path.name}: unexpected features {names} or shapes")
        if not (np.isfinite(center).all() and np.isfinite(scale).all() and (scale > 0).all()):
            raise ArtifactError(f"{path.name}: non-finite center or non-positive scale")
        return cls(names, center, scale, fallbacks)
