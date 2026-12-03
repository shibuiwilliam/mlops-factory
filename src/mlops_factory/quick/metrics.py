"""Metrics, confidence intervals and verdicts of Quick modeling (design 18 section 6).

One function per (task, metric) with the same shape, `fn(y_true, scores) -> float | None`, where `scores`
is what the model produces (`models.predict_scores`):

- binary: the probability of the positive class (1-D); classes are 0 and 1, the hard label is `score >= 0.5`
- multiclass: the probability matrix (n, K); classes are 0..K-1, the hard label is the arg-max
- regression: the predicted values (1-D)

`average_precision`, `macro_f1`, `accuracy`, `mae` and `rmse` come from `mlops_factory.evaluation.metrics`
(read, never edited); `roc_auc`, `f1`, `log_loss` and `r2` from `sklearn.metrics`, wrapped so that they
return `None` (undefined, never 0) where the metric has no value. When a sample is undefined depends on the
metric: `average_precision`, `roc_auc`, `macro_f1` and `log_loss` need every class in the sample (a
single-class resample, a class missing from a bootstrap resample, is undefined); `accuracy` is defined on
any non-empty sample; the binary `f1` is undefined only when the truth has no positive row (zero_division
would otherwise report 0, a value that is not one). `macro_f1` gets `n_classes`, so a resample that lacks a
class cannot silently shrink the mean.

Intervals use `mlops_factory.evaluation.bootstrap` (read, never edited): a percentile bootstrap, 1000
resamples, 95%, a fixed seed, and the method follows the split (group -> `cluster_bootstrap` over the test
groups, time -> `block_bootstrap` with block length ceil(sqrt(n)), otherwise `paired_bootstrap`). When more
than 1% of the resamples are undefined the interval is undefined and the verdict is `inconclusive`.

Time splits: the block bootstrap needs `time_order` (each test row's sort key; ties are fine). It is turned
into dense row ranks, so a unit is ONE row and a block is ceil(sqrt(n)) consecutive rows in time order
(ties broken by row order). A time split whose test rows hold the positives in a few clusters can make many
block resamples miss a class, so its interval can be undefined (verdict `inconclusive`); A07 measures how
often that happens.

Label contract (the pipeline encodes, this module and `models` only read): `y` is integer; binary positive
class = 1, everything else = 0; multiclass 0..K-1 in class order; regression is the float target. The
bundle that a `test_claim` declares must hold BOTH the estimator digest and the feature transformer digest:
`model_bundle_digest(model_digest, features_digest)` gives the one digest of the pair.

Verdict words describe a difference in this one sample and never a pass or a fail (design 18 section 6.3).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Literal

import numpy as np
import pandas as pd
from sklearn import metrics as skm

from mlops_factory.canonical import digest_json, is_digest
from mlops_factory.evaluation import bootstrap as bs
from mlops_factory.evaluation import metrics as ev
from mlops_factory.interfaces.evaluation import MetricFn
from mlops_factory.quick.errors import QuickError, Reason
from mlops_factory.quick.request import METRICS_BY_TASK, check_metric_allowed, metric_direction
from mlops_factory.quick.results import (
    IntervalMethod,
    MetricInterval,
    PairedDifference,
    SplitStrategy,
    TaskKind,
    Verdict,
)

N_BOOT = 1000
LEVEL = 0.95
MAX_UNDEFINED_FRACTION = bs.DEFAULT_MAX_UNDEFINED_FRACTION  # 1%
MIN_TEST_ROWS = 30
MIN_MINORITY = 5
THRESHOLD = 0.5  # the cut of the hard label of a binary score (f1, accuracy)

Direction = Literal["minimize", "maximize"]
Scalar = float | None

__all__ = [
    "LEVEL",
    "MAX_UNDEFINED_FRACTION",
    "MIN_MINORITY",
    "MIN_TEST_ROWS",
    "N_BOOT",
    "THRESHOLD",
    "compute",
    "compute_all",
    "direction",
    "hard_labels",
    "interval",
    "interval_method",
    "metric_fn",
    "metric_names",
    "minority_count",
    "model_bundle_digest",
    "paired_difference",
    "paired_differences",
    "sampler_for",
    "verdict",
]


def metric_names(task: TaskKind) -> tuple[str, ...]:
    """The metrics a task allows; the first is the default primary metric (design 18 section 6.1)."""
    return METRICS_BY_TASK[task]


def direction(metric: str) -> Direction:
    """`minimize` for `log_loss`, `mae` and `rmse`; `maximize` for the others."""
    return metric_direction(metric)


# ------------------------------------------------------------------------------------------ helpers


def _finite(scores: np.ndarray) -> bool:
    return bool(np.isfinite(scores).all())


def hard_labels(task: TaskKind, scores: np.ndarray) -> np.ndarray:
    """The hard class of each row: `score >= 0.5` (binary) or the arg-max (multiclass)."""
    if task == "binary":
        return (np.asarray(scores, dtype=np.float64) >= THRESHOLD).astype(np.int64)
    if task == "multiclass":
        return np.asarray(np.argmax(np.asarray(scores, dtype=np.float64), axis=1), dtype=np.int64)
    raise ValueError("hard labels exist only for classification")


def _classes_present(y: np.ndarray, n_classes: int) -> bool:
    labels = np.asarray(y)
    if labels.size == 0:
        return False
    counts = np.bincount(labels.astype(np.int64), minlength=n_classes)
    return bool((counts[:n_classes] > 0).all())


# what a sample must hold for the metric to have a value
_ALL_CLASSES = "all_classes"  # average_precision, roc_auc, macro_f1, log_loss
_POSITIVE = "positive"  # the binary f1
_ANYTHING = "anything"  # accuracy: any non-empty sample


def _classification(
    n_classes: int, compute_value: Callable[[np.ndarray, np.ndarray], Scalar], needs: str = _ALL_CLASSES
) -> MetricFn:
    """Wrap a classification metric: undefined on non-finite scores, an empty sample, or a sample that lacks
    what the metric needs (`needs`: every class, a positive row, or nothing more)."""

    def fn(y_true: np.ndarray, scores: np.ndarray, /, **params: float) -> Scalar:
        if params:
            raise ValueError("quick metrics take no parameters")
        y = np.asarray(y_true)
        s = np.asarray(scores, dtype=np.float64)
        if len(y) != len(s) or len(y) == 0 or not _finite(s):
            return None
        if needs == _ALL_CLASSES and not _classes_present(y, n_classes):
            return None
        if needs == _POSITIVE and not bool((y.astype(np.int64) == 1).any()):
            return None
        value = compute_value(y.astype(np.int64), s)
        return None if value is None or not math.isfinite(value) else float(value)

    return fn


def _regression(compute_value: Callable[[np.ndarray, np.ndarray], Scalar]) -> MetricFn:
    def fn(y_true: np.ndarray, scores: np.ndarray, /, **params: float) -> Scalar:
        if params:
            raise ValueError("quick metrics take no parameters")
        y = np.asarray(y_true, dtype=np.float64)
        s = np.asarray(scores, dtype=np.float64)
        if y.ndim != 1 or s.ndim != 1 or len(y) != len(s) or len(y) == 0:
            return None
        if not (_finite(y) and _finite(s)):
            return None
        value = compute_value(y, s)
        return None if value is None or not math.isfinite(value) else float(value)

    return fn


def _r2(y: np.ndarray, s: np.ndarray) -> Scalar:
    if len(y) < 2 or float(np.ptp(y)) == 0.0:  # a constant target has no variance to explain
        return None
    return float(skm.r2_score(y, s))


def _log_loss(n_classes: int) -> Callable[[np.ndarray, np.ndarray], Scalar]:
    labels = list(range(n_classes))

    def compute_value(y: np.ndarray, s: np.ndarray) -> Scalar:
        # binary: s is P(class 1); multiclass: s is the (n, K) matrix. Probabilities are clipped by sklearn.
        return float(skm.log_loss(y, s, labels=labels))

    return compute_value


def metric_fn(task: TaskKind, metric: str, *, n_classes: int | None = None) -> MetricFn:
    """The metric function of a task. `n_classes` is 2 for binary and required for multiclass.

    Raises `QuickError(metric_not_allowed)` for a metric the task does not allow.
    """
    check_metric_allowed(task, metric, decided=True)
    if task == "regression":
        if metric == "mae":
            return _regression(lambda y, s: ev.mae(y, s))
        if metric == "rmse":
            return _regression(lambda y, s: ev.rmse(y, s))
        return _regression(_r2)
    k = 2 if task == "binary" else n_classes
    if k is None or k < 2:
        raise ValueError("a multiclass metric needs n_classes >= 2")
    if task == "binary":
        by_name: dict[str, Callable[[np.ndarray, np.ndarray], Scalar]] = {
            "average_precision": lambda y, s: ev.average_precision(y, s),
            "roc_auc": lambda y, s: float(skm.roc_auc_score(y, s)),
            "f1": lambda y, s: float(skm.f1_score(y, (s >= THRESHOLD).astype(np.int64), zero_division=0)),
            "log_loss": _log_loss(2),
            "accuracy": lambda y, s: ev.accuracy(y, (s >= THRESHOLD).astype(np.int64)),
        }
    else:
        by_name = {
            "macro_f1": lambda y, s: ev.macro_f1(y, hard_labels("multiclass", s), n_classes=k),
            "accuracy": lambda y, s: ev.accuracy(y, hard_labels("multiclass", s), n_classes=k),
            "log_loss": _log_loss(k),
        }
    needs = _ANYTHING if metric == "accuracy" else _POSITIVE if metric == "f1" else _ALL_CLASSES
    return _classification(k, by_name[metric], needs)


def compute(
    task: TaskKind, metric: str, y_true: np.ndarray, scores: np.ndarray, *, n_classes: int | None = None
) -> Scalar:
    """One metric of one sample; `None` when it is undefined (never 0, never NaN)."""
    return metric_fn(task, metric, n_classes=n_classes)(np.asarray(y_true), np.asarray(scores))


def compute_all(
    task: TaskKind, y_true: np.ndarray, scores: np.ndarray, *, n_classes: int | None = None
) -> dict[str, Scalar]:
    """Every metric the task allows (the primary one and the auxiliary ones), `None` where undefined."""
    return {m: compute(task, m, y_true, scores, n_classes=n_classes) for m in metric_names(task)}


# ------------------------------------------------------------------------------------------ minority


def minority_count(task: TaskKind, y_true: np.ndarray, *, n_classes: int | None = None) -> int | None:
    """The smaller class count of the test rows (binary: positives or negatives, multiclass: the smallest
    class; a class that does not occur counts 0). `None` for regression."""
    if task == "regression":
        return None
    k = 2 if task == "binary" else int(n_classes or 0)
    if k < 2:
        raise ValueError("multiclass needs n_classes >= 2")
    counts = np.bincount(np.asarray(y_true).astype(np.int64), minlength=k)[:k]
    return int(counts.min())


# ------------------------------------------------------------------------------------------ intervals


def interval_method(strategy: SplitStrategy) -> IntervalMethod:
    """group -> cluster, time -> block, stratified or random -> paired (design 18 section 6.2)."""
    if strategy == "group":
        return "cluster_bootstrap"
    if strategy == "time":
        return "block_bootstrap"
    return "paired_bootstrap"


def _time_ranks(time_order: np.ndarray | None, n: int) -> np.ndarray:
    """Dense row ranks of the rows' sort keys (ties broken by row order): a time unit is ONE row.

    Raw keys are never used as units: with real timestamps many rows share a key, and a unit holding many
    rows collapses the block bootstrap into a handful of units (an interval of zero width).
    """
    if time_order is None:
        raise QuickError(Reason.internal_error, step="metrics", why="time_order_required")
    key = np.asarray(time_order)
    if key.ndim != 1 or len(key) != n or bool(pd.isna(key).any()):
        raise QuickError(Reason.internal_error, step="metrics", why="time_order_invalid")
    order = np.argsort(key, kind="stable")
    ranks: np.ndarray = np.argsort(order, kind="stable")
    return ranks


def sampler_for(
    strategy: SplitStrategy,
    n: int,
    *,
    groups: np.ndarray | None = None,
    time_order: np.ndarray | None = None,
) -> bs.Sampler:
    """The resampler of the split strategy over the `n` test rows.

    group: `groups` are the test rows' group ids (clusters are drawn whole). time: `time_order` (each row's
    sort key, ties allowed) is REQUIRED (`QuickError(internal_error)` without it): it becomes dense row
    ranks, and blocks are runs of ceil(sqrt(n)) consecutive rows in time order. Otherwise rows are drawn one
    by one.
    """
    method = interval_method(strategy)
    if method == "cluster_bootstrap":
        if groups is None:
            raise ValueError("a group split needs the test group ids")
        return bs.make_sampler(method, n, clusters=np.asarray(groups))
    if method == "block_bootstrap":
        blocks = _time_ranks(time_order, n)
        return bs.make_sampler(method, n, blocks=blocks, block_length=max(1, math.ceil(math.sqrt(n))))
    return bs.make_sampler(method, n)


def _label(metric: str) -> str:
    # one label for the point interval and every paired interval: they share the same resamples
    return f"quick:{metric}"


def _to_interval(metric: str, result: bs.Interval) -> MetricInterval:
    return MetricInterval(
        metric=metric,
        value=result.value,
        lo=result.low,
        hi=result.high,
        method=_method(result.method),
        n_boot=result.resamples,
        undefined=not result.ok,
    )


def _method(name: str) -> IntervalMethod:
    if name == "cluster_bootstrap":
        return "cluster_bootstrap"
    if name == "block_bootstrap":
        return "block_bootstrap"
    return "paired_bootstrap"


def interval(
    task: TaskKind,
    metric: str,
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    strategy: SplitStrategy,
    seed: int,
    n_classes: int | None = None,
    groups: np.ndarray | None = None,
    time_order: np.ndarray | None = None,
    n_boot: int = N_BOOT,
    level: float = LEVEL,
) -> MetricInterval:
    """The percentile interval of one metric on the test rows (`undefined=True` with no bounds when more
    than 1% of the resamples are undefined or the value itself is undefined)."""
    fn = metric_fn(task, metric, n_classes=n_classes)
    y = np.asarray(y_true)
    s = np.asarray(scores)
    result = bs.metric_interval(
        fn,
        y,
        s,
        sampler=sampler_for(strategy, len(y), groups=groups, time_order=time_order),
        resamples=n_boot,
        level=level,
        seed=seed,
        label=_label(metric),
        max_undefined_fraction=MAX_UNDEFINED_FRACTION,
    )
    return _to_interval(metric, result)


# ------------------------------------------------------------------------------------------ verdict


def verdict(
    delta_interval: tuple[Scalar, Scalar],
    metric_direction_: Direction,
    test_n: int,
    minority_n: int | None,
) -> Verdict:
    """The verdict of one comparison from the interval (lo, hi) of `final - baseline` (raw, not oriented).

    `inconclusive` when the test has fewer than 30 rows, its minority class fewer than 5 rows
    (`minority_n=None` for regression), or the interval is undefined. Otherwise `better` / `worse` when the
    interval excludes 0 in the improving / worsening direction of the metric, else `no_detectable_difference`
    (an interval that touches 0 contains it).
    """
    lo, hi = delta_interval
    if test_n < MIN_TEST_ROWS:
        return "inconclusive"
    if minority_n is not None and minority_n < MIN_MINORITY:
        return "inconclusive"
    if lo is None or hi is None or not (math.isfinite(lo) and math.isfinite(hi)):
        return "inconclusive"
    if lo <= 0.0 <= hi:
        return "no_detectable_difference"
    improves = lo > 0.0 if metric_direction_ == "maximize" else hi < 0.0
    return "better" if improves else "worse"


def paired_differences(
    task: TaskKind,
    metric: str,
    y_true: np.ndarray,
    final_scores: np.ndarray,
    baselines: Mapping[str, np.ndarray],
    *,
    strategy: SplitStrategy,
    seed: int,
    n_classes: int | None = None,
    groups: np.ndarray | None = None,
    time_order: np.ndarray | None = None,
    n_boot: int = N_BOOT,
    level: float = LEVEL,
) -> dict[str, PairedDifference]:
    """`final - baseline` for every baseline (`dummy`, `linear`) on the same resamples; the candidate's
    resampled metric is computed once. Each entry is what `paired_difference` returns for that baseline
    (the raw difference: its sign is read with the metric's direction, `verdict` does that)."""
    fn = metric_fn(task, metric, n_classes=n_classes)
    way = direction(metric)
    y = np.asarray(y_true)
    final = np.asarray(final_scores)
    names = list(baselines)
    if any(name not in ("dummy", "linear") for name in names):
        raise ValueError("a baseline is `dummy` or `linear`")
    arrays = [np.asarray(baselines[name]) for name in names]
    if len(final) != len(y) or any(len(a) != len(y) for a in arrays):
        raise ValueError("the candidate, the baselines and y_true must be aligned by row")

    def stat(scores: np.ndarray) -> Callable[[np.ndarray], Scalar]:
        return lambda idx: fn(y[idx], scores[idx])

    sampler = sampler_for(strategy, len(y), groups=groups, time_order=time_order)
    values = bs.replicate(
        [stat(final), *(stat(a) for a in arrays)],
        sampler,
        resamples=n_boot,
        rng=bs.rng_for(seed, _label(metric)),
    )
    candidate_point = fn(y, final)
    minority = minority_count(task, y, n_classes=n_classes)
    out: dict[str, PairedDifference] = {}
    for column, (name, scores) in enumerate(zip(names, arrays, strict=True), start=1):
        base_point = fn(y, scores)
        point = None if candidate_point is None or base_point is None else candidate_point - base_point
        delta = bs.summarize(
            point,
            values[:, 0] - values[:, column],  # raw: final - baseline
            level=level,
            method=sampler.method,
            max_undefined_fraction=MAX_UNDEFINED_FRACTION,
        )
        lo: float | None = None
        hi: float | None = None
        if delta.ok and delta.low is not None and delta.high is not None:
            lo, hi = delta.low, delta.high
        out[name] = PairedDifference(
            baseline=name,  # ty: ignore[invalid-argument-type]
            diff=point,
            lo=lo,
            hi=hi,
            verdict=verdict((lo, hi), way, len(y), minority),
        )
    return out


def paired_difference(
    task: TaskKind,
    metric: str,
    y_true: np.ndarray,
    final_scores: np.ndarray,
    baseline_scores: np.ndarray,
    *,
    baseline: Literal["dummy", "linear"],
    strategy: SplitStrategy,
    seed: int,
    n_classes: int | None = None,
    groups: np.ndarray | None = None,
    time_order: np.ndarray | None = None,
    n_boot: int = N_BOOT,
    level: float = LEVEL,
) -> PairedDifference:
    """`final - baseline` of the metric on the same resamples (the raw difference: its sign is read with the
    metric's direction, `verdict` does that) and the verdict against that baseline. For several baselines
    use `paired_differences`, which computes the candidate's resamples once."""
    return paired_differences(
        task,
        metric,
        y_true,
        final_scores,
        {baseline: baseline_scores},
        strategy=strategy,
        seed=seed,
        n_classes=n_classes,
        groups=groups,
        time_order=time_order,
        n_boot=n_boot,
        level=level,
    )[baseline]


def model_bundle_digest(model_digest: str, features_digest: str) -> str:
    """The one digest of a fitted pair: the estimator file and the feature transformer file.

    A `test_claim` (design 18 section 5.11) declares model digests that must cover BOTH files; a digest of the
    estimator alone would let the transformer change after the claim. Both arguments are `sha256:` digests.
    """
    if not (is_digest(model_digest) and is_digest(features_digest)):
        raise ValueError("a model bundle is made of two sha256 digests")
    return digest_json({"model": model_digest, "features": features_digest})
