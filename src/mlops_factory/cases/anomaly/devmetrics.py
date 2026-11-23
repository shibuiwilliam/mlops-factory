"""Dev metrics for the anomaly case (U01): average precision and recall at the alert threshold.

The values come from the G01 metric library (`mlops_factory.evaluation.metrics`, one
definition per metric; switched at U01 integration). Recall uses the dev-chosen threshold that
is frozen into the candidate, never a cut re-derived on the evaluated rows (ADR-0022). A metric
that is undefined for the data (no rows, only normals, only failures) is reported with
`status="inconclusive"` and `value=None`; it is never reported as 0 (or as the trivial 1.0 that
average precision gives when every row is a failure). Only aggregates leave this module: no
row-level labels.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from mlops_factory.evaluation import metrics as lib

Status = Literal["ok", "inconclusive"]


@dataclass(frozen=True)
class DevMetric:
    name: str
    value: float | None
    status: Status
    n: int
    n_positive: int
    n_negative: int
    reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _counts(y: np.ndarray) -> tuple[int, int, int]:
    n = int(y.size)
    pos = int((y == 1).sum())
    return n, pos, n - pos


def _undefined(y: np.ndarray) -> str | None:
    n, pos, neg = _counts(y)
    if n == 0:
        return "no rows"
    if pos == 0:
        return "no failures (single class)"
    if neg == 0:
        return "no normal rows (single class)"
    return None


def _labels(y_true: np.ndarray) -> np.ndarray:
    y = np.asarray(y_true)
    if y.size and not np.isin(y, [0, 1]).all():
        raise ValueError("labels must be 0/1")
    return y.astype(np.int64)


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> DevMetric:
    y = _labels(y_true)
    n, pos, neg = _counts(y)
    why = _undefined(y)
    if why is not None:
        return DevMetric("average_precision", None, "inconclusive", n, pos, neg, why)
    value = lib.average_precision(y, np.asarray(scores, dtype=np.float64))
    if value is None:
        return DevMetric("average_precision", None, "inconclusive", n, pos, neg, "undefined for these scores")
    return DevMetric("average_precision", value, "ok", n, pos, neg)


def recall_at_alert_rate(
    y_true: np.ndarray, scores: np.ndarray, threshold: float, alert_rate_cap: float = 1.0
) -> DevMetric:
    y = _labels(y_true)
    n, pos, neg = _counts(y)
    why = _undefined(y)
    if why is not None:
        return DevMetric("recall_at_alert_rate", None, "inconclusive", n, pos, neg, why)
    sc = np.asarray(scores, dtype=np.float64)
    # the cut is the frozen threshold; the cap is only reported alongside (ADR-0022)
    value = lib.recall_at_alert_rate(y, sc, alert_rate=float(alert_rate_cap), threshold=float(threshold))
    if value is None:
        why = "undefined for these scores"
        return DevMetric("recall_at_alert_rate", None, "inconclusive", n, pos, neg, why)
    return DevMetric("recall_at_alert_rate", value, "ok", n, pos, neg)


def dev_metrics(
    y_true: np.ndarray, scores: np.ndarray, threshold: float, alert_rate_cap: float = 1.0
) -> dict[str, DevMetric]:
    return {
        "average_precision": average_precision(y_true, scores),
        "recall_at_alert_rate": recall_at_alert_rate(y_true, scores, threshold, alert_rate_cap),
    }
