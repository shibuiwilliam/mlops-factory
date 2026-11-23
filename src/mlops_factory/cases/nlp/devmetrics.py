"""Dev metrics of the NLP case (U06): spam AP, ham false-positive rate, F1, per length slice.

- `average_precision` (spam = 1) and `ham_false_positive_rate` come from the G01 metric library
  (`mlops_factory.evaluation.metrics`, one definition per metric). The ham false-positive rate uses
  the dev-chosen threshold that is frozen into the candidate, never a cut re-derived on the rows.
- `f1` and `spam_recall` at the same threshold are computed here (the library has no binary F1).
- A metric that is undefined for the rows (no rows, a single class) is `status="inconclusive"`,
  `value=None`: never 0, never the trivial 1.0 of AP on spam-only rows.
- `slice_metrics` repeats the three metrics on the length slices (`text.LENGTH_SLICES`).
Only aggregates leave this module (counts and values), never row-level labels.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from mlops_factory.evaluation import metrics as lib

Status = Literal["ok", "inconclusive"]
METRICS = ("average_precision", "ham_false_positive_rate", "f1", "spam_recall")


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
        raise ValueError("labels must be 0 (ham) / 1 (spam)")
    return y.astype(np.int64)


def _counts(y: np.ndarray) -> tuple[int, int, int]:
    n = int(y.size)
    pos = int((y == 1).sum())
    return n, pos, n - pos


def _metric(name: str, y: np.ndarray, value: float | None, why: str | None) -> DevMetric:
    n, pos, neg = _counts(y)
    if why is not None or value is None:
        return DevMetric(name, None, "inconclusive", n, pos, neg, why or "undefined for these rows")
    return DevMetric(name, float(value), "ok", n, pos, neg)


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> DevMetric:
    y = _labels(y_true)
    n, pos, neg = _counts(y)
    why = (
        "no rows"
        if n == 0
        else "no spam (single class)"
        if pos == 0
        else "no ham (single class)"
        if neg == 0
        else None
    )
    value = None if why else lib.average_precision(y, np.asarray(scores, dtype=np.float64))
    return _metric("average_precision", y, value, why)


def ham_false_positive_rate(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> DevMetric:
    y = _labels(y_true)
    n, _pos, neg = _counts(y)
    why = "no rows" if n == 0 else "no ham" if neg == 0 else None
    value = (
        None
        if why
        else lib.ham_false_positive_rate(y, np.asarray(scores, dtype=np.float64), threshold=threshold)
    )
    return _metric("ham_false_positive_rate", y, value, why)


def _confusion(y: np.ndarray, scores: np.ndarray, threshold: float) -> tuple[int, int, int]:
    pred = np.asarray(scores, dtype=np.float64) >= float(threshold)
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    return tp, fp, fn


def f1(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> DevMetric:
    y = _labels(y_true)
    n, pos, _neg = _counts(y)
    why = "no rows" if n == 0 else "no spam" if pos == 0 else None
    value = None
    if why is None:
        tp, fp, fn = _confusion(y, scores, threshold)
        value = 2 * tp / (2 * tp + fp + fn)
    return _metric("f1", y, value, why)


def spam_recall(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> DevMetric:
    y = _labels(y_true)
    n, pos, _neg = _counts(y)
    why = "no rows" if n == 0 else "no spam" if pos == 0 else None
    value = None
    if why is None:
        tp, _fp, fn = _confusion(y, scores, threshold)
        value = tp / (tp + fn)
    return _metric("spam_recall", y, value, why)


def dev_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, DevMetric]:
    return {
        "average_precision": average_precision(y_true, scores),
        "ham_false_positive_rate": ham_false_positive_rate(y_true, scores, threshold),
        "f1": f1(y_true, scores, threshold),
        "spam_recall": spam_recall(y_true, scores, threshold),
    }


def slice_metrics(
    y_true: np.ndarray, scores: np.ndarray, threshold: float, masks: Mapping[str, np.ndarray]
) -> dict[str, dict[str, DevMetric]]:
    y = _labels(y_true)
    s = np.asarray(scores, dtype=np.float64)
    out: dict[str, dict[str, DevMetric]] = {}
    for name, mask in masks.items():
        m = np.asarray(mask, dtype=bool)
        out[name] = dev_metrics(y[m], s[m], threshold)
    return out
