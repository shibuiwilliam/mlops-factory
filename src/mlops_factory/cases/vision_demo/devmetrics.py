"""Dev metrics of the vision case (U05-S4): macro-F1, accuracy, per-class recall, confusion matrix.

macro-F1 and accuracy come from the G01 metric library (`mlops_factory.evaluation.metrics`, one
definition per metric) with `n_classes = 10` (classes are never inferred from the rows). A metric
that is undefined for the rows (no rows, a class without true rows for macro-F1 or recall) is
`inconclusive` with `value=None`, never 0. The confusion matrix has true classes as rows and
predicted classes as columns. Only aggregates leave this module (counts and rates), no row-level
labels or predictions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from mlops_factory.cases.vision_demo import N_CLASSES
from mlops_factory.evaluation import metrics as lib

Status = Literal["ok", "inconclusive"]
REPORT_SCHEMA = "factory.vision.dev-report/v1"


@dataclass(frozen=True)
class DevMetric:
    name: str
    value: float | None
    status: Status
    n: int
    reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _metric(name: str, y: np.ndarray, p: np.ndarray) -> DevMetric:
    n = int(y.size)
    if n == 0:
        return DevMetric(name, None, "inconclusive", 0, "no rows")
    value = lib.compute(name, y, p, n_classes=float(N_CLASSES))
    if value is None:
        missing = [k for k in range(N_CLASSES) if not (y == k).any()]
        why = f"classes without dev rows: {missing}" if missing else "undefined for these rows"
        return DevMetric(name, None, "inconclusive", n, why)
    return DevMetric(name, float(value), "ok", n)


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> list[list[int]]:
    m = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    np.add.at(m, (np.asarray(y_true, dtype=np.int64), np.asarray(y_pred, dtype=np.int64)), 1)
    return [[int(v) for v in row] for row in m]


def dev_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, DevMetric]:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_pred, dtype=np.int64)
    if y.shape != p.shape:
        raise ValueError("labels and predictions are not aligned")
    if y.size and (y.min() < 0 or y.max() >= N_CLASSES or p.min() < 0 or p.max() >= N_CLASSES):
        raise ValueError(f"classes must be in 0..{N_CLASSES - 1}")
    out = {"macro_f1": _metric("macro_f1", y, p), "accuracy": _metric("accuracy", y, p)}
    for k in range(N_CLASSES):
        is_k = y == k
        n_k = int(is_k.sum())
        name = f"recall.class_{k}"
        if n_k == 0:
            out[name] = DevMetric(name, None, "inconclusive", 0, "no dev rows of this class")
        else:
            out[name] = DevMetric(name, float((p[is_k] == k).sum() / n_k), "ok", n_k)
    return out


def dev_report(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    metrics = dev_metrics(y_true, y_pred)
    y = np.asarray(y_true, dtype=np.int64)
    return {
        "schema_version": REPORT_SCHEMA,
        "split": "dev",
        "rows": int(y.size),
        "n_classes": N_CLASSES,
        "per_class_rows": [int(v) for v in np.bincount(y, minlength=N_CLASSES)],
        "metrics": {k: v.as_dict() for k, v in metrics.items()},
        "confusion_matrix": {
            "rows": "true class",
            "columns": "predicted class",
            "counts": confusion(y, y_pred),
        },
    }
