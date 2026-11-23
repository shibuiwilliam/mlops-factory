"""Metric registry for the six cases (G01).

Every function is a `MetricFn` (interfaces/evaluation.py): `y_true` and `y_pred` are aligned by row,
parameters are floats, and the result is `None` when the metric is undefined for the data (empty
input, a missing class, a zero denominator, non-finite predictions or labels). Undefined is never
reported as 0. Misuse (unknown, missing or non-finite parameters, misaligned or malformed arrays,
non-integral class labels) raises `MetricParamError`. Class labels are never cast silently.
Thresholds chosen on dev are passed as parameters (e.g. `recall_at_alert_rate(threshold=...)`) and are
never re-derived on the evaluated rows, except in the documented dev-exploration mode.

Layouts of `y_true` / `y_pred` per task kind (prediction columns follow `PREDICTION_COLUMNS`):

| kind | y_true | y_pred |
|---|---|---|
| binary | labels in {0, 1} (bool accepted) | `score`, larger = more likely positive |
| binary, per-day cap | (n, 2) int array `[label, day_code]` | `score` |
| regression | float target | `prediction` |
| multiclass | int label | `label` |
| ranking | object array, one collection of relevant items per subject | object array of ranked item lists |

The registry is keyed by the metric names used in `contracts/cases/*/evaluation.yaml`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from mlops_factory.interfaces.evaluation import MetricFn, TaskKind

Direction = Literal["maximize", "minimize"]


class MetricParamError(ValueError):
    """The metric was called incorrectly (not: the metric is undefined for the data)."""


# ---------------------------------------------------------------- helpers


def _params(params: dict[str, float], allowed: Sequence[str], required: Sequence[str] = ()) -> None:
    unknown = sorted(set(params) - set(allowed))
    if unknown:
        raise MetricParamError(f"unknown metric parameters: {unknown}")
    missing = [p for p in required if p not in params]
    if missing:
        raise MetricParamError(f"missing metric parameters: {missing}")


def _finite(params: dict[str, float], name: str) -> float:
    try:
        value = float(params[name])
    except (TypeError, ValueError):
        raise MetricParamError(f"{name} must be a number") from None
    if not math.isfinite(value):
        raise MetricParamError(f"{name} must be finite, got {value!r}")
    return value


def _aligned(y_true: np.ndarray, y_pred: np.ndarray) -> int:
    if len(y_true) != len(y_pred):
        raise MetricParamError(f"y_true has {len(y_true)} rows but y_pred has {len(y_pred)}")
    return len(y_true)


def class_labels(y: np.ndarray, what: str = "labels") -> np.ndarray | None:
    """Integer class labels. None when any value is missing/non-finite (the metric is then undefined);
    `MetricParamError` for non-integral numbers or non-numeric values. Never truncates or casts NaN."""
    arr = np.asarray(y)
    if arr.ndim != 1:
        raise MetricParamError(f"{what} must be one-dimensional")
    if arr.dtype == bool or arr.dtype.kind in "iu":
        return arr.astype(np.int64)
    if arr.dtype.kind not in "fO":
        raise MetricParamError(f"{what} must be integer class labels, got dtype {arr.dtype}")
    try:
        num = arr.astype(np.float64)
    except (TypeError, ValueError):
        raise MetricParamError(f"{what} must be integer class labels") from None
    if not np.isfinite(num).all():
        return None
    if not (num == np.round(num)).all():
        raise MetricParamError(f"{what} must be whole numbers, got non-integral values")
    return num.astype(np.int64)


def _labels(y: np.ndarray) -> np.ndarray | None:
    """Binary labels in {0, 1}; None when a label is missing/non-finite."""
    arr = class_labels(y, "binary labels")
    if arr is not None and arr.size and not np.isin(arr, (0, 1)).all():
        raise MetricParamError("binary labels must be 0/1")
    return arr


def _scores(y: np.ndarray) -> np.ndarray | None:
    """Float scores, or None when any score is not finite (the metric is then undefined)."""
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim != 1:
        raise MetricParamError("scores must be one-dimensional")
    if not np.isfinite(arr).all():
        return None
    return arr


def _expected_hits_in_top(labels: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Positives among the `k` highest scores; a tie at the cut gets the expected share under
    uniform random tie-breaking (deterministic, and never more than `k` alerts)."""
    n = len(scores)
    if k <= 0 or n == 0:
        return 0.0
    if k >= n:
        return float(labels.sum())
    cut = np.sort(scores)[::-1][k - 1]
    above = scores > cut
    tied = scores == cut
    slots = k - int(above.sum())
    tied_n = int(tied.sum())
    return float(labels[above].sum()) + float(labels[tied].sum()) * slots / tied_n


def as_ranking_array(rows: Iterable[Iterable[Any]]) -> np.ndarray:
    """A 1-D object array holding one list per subject (numpy would make equal-length lists 2-D)."""
    items = [list(r) for r in rows]
    out = np.empty(len(items), dtype=object)
    for i, r in enumerate(items):
        out[i] = r
    return out


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return list(value.tolist())
    if isinstance(value, str | bytes):
        raise MetricParamError("ranking rows must be collections of items, not strings")
    return list(value)


def _top_unique(pred: Any, k: int) -> list[Any]:
    seen: set[Any] = set()
    out: list[Any] = []
    for item in _as_list(pred):
        if item not in seen:
            seen.add(item)
            out.append(item)
            if len(out) == k:
                break
    return out


# ---------------------------------------------------------------- binary


def average_precision(y_true: np.ndarray, y_pred: np.ndarray, /, **params: float) -> float | None:
    """`sklearn.metrics.average_precision_score`: sum over distinct score thresholds of
    (R_k - R_{k-1}) * P_k. Not the trapezoidal PR-AUC. Undefined for a single class."""
    _params(params, ())
    n = _aligned(y_true, y_pred)
    labels = _labels(y_true)
    scores = _scores(y_pred)
    if n == 0 or scores is None or labels is None:
        return None
    positives = int(labels.sum())
    if positives in (0, n):
        return None
    order = np.argsort(-scores, kind="mergesort")
    s = scores[order]
    y = labels[order]
    last_of_threshold = np.r_[np.flatnonzero(np.diff(s)), n - 1]
    tps = np.cumsum(y)[last_of_threshold]
    precision = tps / (last_of_threshold + 1)
    recall = tps / positives
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def observed_alert_rate(y_pred: np.ndarray, threshold: float) -> float | None:
    """Share of rows alerted by the frozen cut `score >= threshold`; None for no rows or non-finite
    scores. Reported next to `recall_at_alert_rate` so the alert-rate cap can be checked."""
    if not math.isfinite(float(threshold)):
        raise MetricParamError(f"threshold must be finite, got {threshold!r}")
    scores = _scores(y_pred)
    if scores is None or scores.size == 0:
        return None
    return float(np.mean(scores >= float(threshold)))


def recall_at_alert_rate(y_true: np.ndarray, y_pred: np.ndarray, /, **params: float) -> float | None:
    """Recall under an alert-rate cap.

    - With `threshold` (the cut chosen on dev and frozen into the candidate's inference config): the
      recall of `score >= threshold`. The cut is *not* re-derived on the evaluated rows; `alert_rate`
      is only the cap, and `observed_alert_rate(y_pred, threshold)` is reported alongside it.
      Acceptance evaluation must use this mode with the candidate's frozen threshold.
    - Without `threshold` (dev exploration only): the top floor(`alert_rate` * n) rows by score, a cut
      re-picked on the rows given; a tie at the cut gets its expected share."""
    _params(params, ("alert_rate", "threshold"), ("alert_rate",))
    rate = _finite(params, "alert_rate")
    if not 0.0 < rate <= 1.0:
        raise MetricParamError("alert_rate must be in (0, 1]")
    threshold = _finite(params, "threshold") if "threshold" in params else None
    n = _aligned(y_true, y_pred)
    labels = _labels(y_true)
    scores = _scores(y_pred)
    if n == 0 or scores is None or labels is None or int(labels.sum()) == 0:
        return None
    positives = int(labels.sum())
    if threshold is not None:
        return float(labels[scores >= threshold].sum()) / positives
    k = math.floor(rate * n + 1e-9)
    return _expected_hits_in_top(labels, scores, k) / positives


def recall_at_daily_review_cap(y_true: np.ndarray, y_pred: np.ndarray, /, **params: float) -> float | None:
    """Recall when each day reviews at most `review_cap` transactions (highest scores of that day).
    `y_true` is an (n, 2) integer array `[label, day_code]`; the day comes from the trusted split."""
    _params(params, ("review_cap",), ("review_cap",))
    cap = _finite(params, "review_cap")
    if cap < 0 or cap != int(cap):
        raise MetricParamError("review_cap must be a non-negative whole number")
    truth = np.asarray(y_true)
    if truth.ndim != 2 or truth.shape[1] != 2:
        raise MetricParamError("recall_at_daily_review_cap needs y_true as (n, 2) [label, day_code]")
    n = _aligned(truth, y_pred)
    labels = _labels(truth[:, 0])
    days = truth[:, 1]
    scores = _scores(y_pred)
    if n == 0 or scores is None or labels is None or int(labels.sum()) == 0:
        return None
    positives = int(labels.sum())
    hits = 0.0
    for day in np.unique(days):
        sel = days == day
        hits += _expected_hits_in_top(labels[sel], scores[sel], int(cap))
    return hits / positives


def ham_false_positive_rate(y_true: np.ndarray, y_pred: np.ndarray, /, **params: float) -> float | None:
    """Share of ham (label 0) rows with score >= `threshold` (the threshold is fixed on dev)."""
    _params(params, ("threshold",), ("threshold",))
    threshold = _finite(params, "threshold")
    _aligned(y_true, y_pred)
    labels = _labels(y_true)
    scores = _scores(y_pred)
    if scores is None or labels is None:
        return None
    ham = labels == 0
    if not ham.any():
        return None
    return float(np.mean(scores[ham] >= threshold))


# ---------------------------------------------------------------- regression


def _errors(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray | None:
    _aligned(y_true, y_pred)
    t = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    if t.ndim != 1 or p.ndim != 1:
        raise MetricParamError("regression targets and predictions must be one-dimensional")
    if t.size == 0 or not (np.isfinite(t).all() and np.isfinite(p).all()):
        return None
    return p - t


def mae(y_true: np.ndarray, y_pred: np.ndarray, /, **params: float) -> float | None:
    _params(params, ())
    err = _errors(y_true, y_pred)
    return None if err is None else float(np.mean(np.abs(err)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray, /, **params: float) -> float | None:
    _params(params, ())
    err = _errors(y_true, y_pred)
    return None if err is None else float(np.sqrt(np.mean(err * err)))


# ---------------------------------------------------------------- multiclass


def _classes(y_true: np.ndarray, params: dict[str, float]) -> np.ndarray:
    if "n_classes" in params:
        k = _finite(params, "n_classes")
        if k < 1 or k != int(k):
            raise MetricParamError("n_classes must be a positive whole number")
        return np.arange(int(k))
    return np.unique(y_true)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, /, **params: float) -> float | None:
    """Mean over classes of 2TP / (2TP + FP + FN). Classes are 0..n_classes-1 when `n_classes` is
    given, else the labels present in `y_true`. Undefined when a class has no true rows (its recall is
    undefined) or fewer than two classes are evaluated."""
    _params(params, ("n_classes",))
    n = _aligned(y_true, y_pred)
    t = class_labels(y_true, "true labels")
    p = class_labels(y_pred, "predicted labels")
    if n == 0 or t is None or p is None:
        return None
    classes = _classes(t, params)
    if len(classes) < 2:
        return None
    scores = []
    for c in classes:
        is_t = t == c
        is_p = p == c
        if not is_t.any():
            return None
        tp = int(np.sum(is_t & is_p))
        fp = int(np.sum(~is_t & is_p))
        fn = int(np.sum(is_t & ~is_p))
        scores.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores))


def accuracy(y_true: np.ndarray, y_pred: np.ndarray, /, **params: float) -> float | None:
    _params(params, ("n_classes",))
    if "n_classes" in params:
        _classes(np.zeros(0, dtype=np.int64), params)  # validates the parameter
    n = _aligned(y_true, y_pred)
    t = class_labels(y_true, "true labels")
    p = class_labels(y_pred, "predicted labels")
    if n == 0 or t is None or p is None:
        return None
    return float(np.mean(t == p))


# ---------------------------------------------------------------- ranking


def _per_subject(
    y_true: np.ndarray, y_pred: np.ndarray, k: int, score: Callable[[set[Any], list[Any], int], float]
) -> float | None:
    _aligned(y_true, y_pred)
    values = []
    for rel_raw, pred in zip(y_true, y_pred, strict=True):
        rel = set(_as_list(rel_raw))
        if rel:
            values.append(score(rel, _top_unique(pred, k), k))
    return float(np.mean(values)) if values else None


def _recall(rel: set[Any], top: list[Any], k: int) -> float:
    return len(rel.intersection(top)) / len(rel)


def _ndcg(rel: set[Any], top: list[Any], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, item in enumerate(top) if item in rel)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(rel))))
    return dcg / ideal


def recall_at_10(y_true: np.ndarray, y_pred: np.ndarray, /, **params: float) -> float | None:
    """Subject-averaged |top-10 ∩ relevant| / |relevant|; subjects without relevant items are not
    averaged (undefined for them), and duplicate recommendations count once."""
    _params(params, ())
    return _per_subject(y_true, y_pred, 10, _recall)


def ndcg_at_10(y_true: np.ndarray, y_pred: np.ndarray, /, **params: float) -> float | None:
    """Subject-averaged NDCG@10 with binary relevance; the ideal DCG uses min(10, |relevant|) hits."""
    _params(params, ())
    return _per_subject(y_true, y_pred, 10, _ndcg)


def catalog_coverage(y_true: np.ndarray, y_pred: np.ndarray, /, **params: float) -> float | None:
    """Distinct items among all top-10 lists divided by `catalog_size`.

    Only the catalog size is known here (parameters are floats), so items outside the catalog cannot
    be told apart; more distinct recommended items than `catalog_size` proves that the output or the
    size is wrong and raises `MetricParamError` instead of reporting a coverage above 1 or capping it.
    Checking every item against the catalog belongs to the evaluator's output-schema check (G02)."""
    _params(params, ("catalog_size",), ("catalog_size",))
    size = _finite(params, "catalog_size")
    if size <= 0 or size != int(size):
        raise MetricParamError("catalog_size must be a positive whole number")
    n = _aligned(y_true, y_pred)
    if n == 0:
        return None
    items: set[Any] = set()
    for pred in y_pred:
        items.update(_top_unique(pred, 10))
    if len(items) > size:
        raise MetricParamError(
            f"{len(items)} distinct recommended items exceed catalog_size {int(size)}: "
            "items outside the catalog or a wrong catalog_size"
        )
    return len(items) / size


# ---------------------------------------------------------------- registry


@dataclass(frozen=True)
class MetricDef:
    name: str
    kind: TaskKind
    direction: Direction
    fn: MetricFn
    params: tuple[str, ...] = ()
    required_params: tuple[str, ...] = ()
    bounds: tuple[float, float] = (0.0, 1.0)
    truth: str = "label"
    """Layout of y_true: `label`, `label+day` ((n, 2) [label, day_code]), `target`, `relevant_items`."""


METRICS: dict[str, MetricDef] = {
    m.name: m
    for m in (
        MetricDef("average_precision", "binary", "maximize", average_precision),
        MetricDef(
            "recall_at_alert_rate",
            "binary",
            "maximize",
            recall_at_alert_rate,
            ("alert_rate", "threshold"),
            ("alert_rate",),
        ),
        MetricDef(
            "recall_at_daily_review_cap",
            "binary",
            "maximize",
            recall_at_daily_review_cap,
            ("review_cap",),
            ("review_cap",),
            truth="label+day",
        ),
        MetricDef(
            "ham_false_positive_rate",
            "binary",
            "minimize",
            ham_false_positive_rate,
            ("threshold",),
            ("threshold",),
        ),
        MetricDef("mae", "regression", "minimize", mae, bounds=(0.0, math.inf), truth="target"),
        MetricDef("rmse", "regression", "minimize", rmse, bounds=(0.0, math.inf), truth="target"),
        MetricDef("macro_f1", "multiclass", "maximize", macro_f1, ("n_classes",)),
        MetricDef("accuracy", "multiclass", "maximize", accuracy, ("n_classes",)),
        MetricDef("recall_at_10", "ranking", "maximize", recall_at_10, truth="relevant_items"),
        MetricDef("ndcg_at_10", "ranking", "maximize", ndcg_at_10, truth="relevant_items"),
        MetricDef(
            "catalog_coverage",
            "ranking",
            "maximize",
            catalog_coverage,
            ("catalog_size",),
            ("catalog_size",),
            bounds=(0.0, math.inf),
            truth="relevant_items",
        ),
    )
}


class UnknownMetricError(KeyError):
    pass


def get_metric(name: str) -> MetricDef:
    try:
        return METRICS[name]
    except KeyError:
        raise UnknownMetricError(f"no metric named {name!r}; known: {sorted(METRICS)}") from None


def compute(name: str, y_true: np.ndarray, y_pred: np.ndarray, /, **params: float) -> float | None:
    return get_metric(name).fn(y_true, y_pred, **params)
