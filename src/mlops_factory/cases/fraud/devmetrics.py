"""Dev metrics for the fraud case (U02): AP, recall within the daily review cap, the assumed loss.

The values come from the G01 metric library (`mlops_factory.evaluation.metrics`, one definition per
metric), on the dev rows whose label has been *observed* (the matured label events). A dev row whose
label never arrived is unknown: it is left out of the label-based metrics and counted, never taken
as a negative. Recall uses the frozen per-day cap (`recall_at_daily_review_cap`, the highest scores of
each day) and the frozen threshold (`recall_at_threshold`, `score >= threshold`); neither is re-derived
from the labels.

A metric is `status="inconclusive"` with `value=None` — never 0 — when it is undefined for the rows (no
labelled rows, a single class) or when the class counts are below the evaluation contract's
`min_samples` (an extremely rare class: a value from a handful of positives is not evidence).

`assumed_loss_per_day` = (reviews + `missed_fraud_cost` x missed labelled frauds) / dev days, in units
of one review. `missed_fraud_cost` is a synthetic assumption pending the business owner (business.yaml
loss_assumptions unknown); the value is reported, never used to choose anything. Only aggregates leave
this module.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from mlops_factory.evaluation import metrics as lib

Status = Literal["ok", "inconclusive"]
NAMES = ("average_precision", "recall_at_daily_review_cap", "recall_at_threshold", "assumed_loss_per_day")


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


def _labels(y_true: np.ndarray) -> np.ndarray:
    y = np.asarray(y_true)
    if y.size and not np.isin(y, [0, 1]).all():
        raise ValueError("labels must be 0/1 (unknown labels are excluded before, never passed)")
    return y.astype(np.int64)


def undefined(y: np.ndarray, min_positives: int | None, min_negatives: int | None) -> str | None:
    n = int(y.size)
    pos = int((y == 1).sum())
    neg = n - pos
    if n == 0:
        return "no labelled rows"
    if pos == 0:
        return "no positive labels (single class)"
    if neg == 0:
        return "no negative labels (single class)"
    if min_positives is not None and pos < min_positives:
        return f"rare class: {pos} positives < min_samples.positives {min_positives}"
    if min_negatives is not None and neg < min_negatives:
        return f"{neg} negatives < min_samples.negatives {min_negatives}"
    return None


def dev_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    days: np.ndarray,
    *,
    threshold: float,
    review_cap: int,
    missed_fraud_cost: float,
    reviews: int,
    n_days: int,
    min_positives: int | None = None,
    min_negatives: int | None = None,
) -> dict[str, DevMetric]:
    """`y_true`, `scores`, `days` cover the labelled dev rows; `reviews` and `n_days` count all dev rows
    (an unlabelled transaction still takes a review when recommended)."""
    y = _labels(y_true)
    s = np.asarray(scores, dtype=np.float64)
    d = np.asarray(days)
    if not (y.size == s.size == d.size):
        raise ValueError("labels, scores and days are not aligned")
    n, pos = int(y.size), int((y == 1).sum())
    neg = n - pos
    why = undefined(y, min_positives, min_negatives)

    def make(name: str, value: float | None) -> DevMetric:
        if why is not None:
            return DevMetric(name, None, "inconclusive", n, pos, neg, why)
        if value is None:
            return DevMetric(name, None, "inconclusive", n, pos, neg, "undefined for these scores")
        return DevMetric(name, float(value), "ok", n, pos, neg)

    if why is not None:
        return {name: make(name, None) for name in NAMES}
    codes = np.unique(d, return_inverse=True)[1].astype(np.int64)
    missed = int(((y == 1) & (s < threshold)).sum())
    return {
        "average_precision": make("average_precision", lib.average_precision(y, s)),
        "recall_at_daily_review_cap": make(
            "recall_at_daily_review_cap",
            lib.recall_at_daily_review_cap(np.column_stack([y, codes]), s, review_cap=float(review_cap)),
        ),
        "recall_at_threshold": make(
            "recall_at_threshold", lib.recall_at_alert_rate(y, s, alert_rate=1.0, threshold=float(threshold))
        ),
        "assumed_loss_per_day": make(
            "assumed_loss_per_day", (reviews + float(missed_fraud_cost) * missed) / max(1, int(n_days))
        ),
    }
