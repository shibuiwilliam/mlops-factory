"""Monitored rows of a scenario window: derived fields, model outputs, labels and times (O03).

A `Frame` holds what one window of a case looks like to the monitor, already reduced to the fields of
the case's O03 setting (`settings.py`): the input summaries (`summaries.py`), the predictor's outputs,
the label field and the model output the concept metric scores, and the prediction time of each row.
Raw texts, images, histories and baskets never enter a frame. Train/dev frames carry the `row_id` of
their split rows (O02 checks them against the split assignment); serving frames do not need them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

ROW_ID = "row_id"


@dataclass(frozen=True)
class Frame:
    inputs: pd.DataFrame
    outputs: pd.DataFrame
    labels: np.ndarray | None = None
    scores: np.ndarray | None = None
    """The model output aligned with `labels` that the concept metric scores."""

    def __post_init__(self) -> None:
        n = len(self.inputs)
        if len(self.outputs) != n:
            raise ValueError("inputs and outputs must be aligned")
        for arr in (self.labels, self.scores):
            if arr is not None and len(arr) != n:
                raise ValueError("labels and scores must be aligned with the rows")

    def __len__(self) -> int:
        return len(self.inputs)

    def take(self, idx: Sequence[int] | np.ndarray) -> Frame:
        pos = np.asarray(idx, dtype=np.int64)
        return Frame(
            self.inputs.iloc[pos].reset_index(drop=True),
            self.outputs.iloc[pos].reset_index(drop=True),
            None if self.labels is None else self.labels[pos],
            None if self.scores is None else self.scores[pos],
        )

    def without_ids(self) -> Frame:
        """The rows as serving records (no split row ids)."""
        return Frame(
            self.inputs.drop(columns=[ROW_ID], errors="ignore"), self.outputs, self.labels, self.scores
        )

    @property
    def row_ids(self) -> list[str]:
        return [str(r) for r in self.inputs[ROW_ID]] if ROW_ID in self.inputs.columns else []


def concat(frames: Sequence[Frame]) -> Frame:
    def cat(arrs: list[np.ndarray | None]) -> np.ndarray | None:
        return None if any(a is None for a in arrs) else np.concatenate([a for a in arrs if a is not None])

    return Frame(
        pd.concat([f.inputs for f in frames], ignore_index=True),
        pd.concat([f.outputs for f in frames], ignore_index=True),
        cat([f.labels for f in frames]),
        cat([f.scores for f in frames]),
    )


def subsample(n: int, size: int, seed: int, *, replace: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=size, replace=replace or size > n))


def spaced_times(start: datetime, n: int, spacing: timedelta) -> list[datetime]:
    """Replay times of `n` predictions without a time axis: one per `spacing` from `start`."""
    return [start + i * spacing for i in range(n)]
