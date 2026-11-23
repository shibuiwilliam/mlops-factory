"""Global explanations on a dev sample: permutation importance and contribution summaries (E01).

Permutation importance of unit `j`: the unit's part of every request is taken from another request of
the sample (a seeded permutation, `repeats` times), the requests are scored through the Predictor, and
the case's primary metric (the G01 registry, `evaluation.metrics`) is recomputed. The importance is
the oriented drop `sign * (metric(original) - metric(permuted))`, mean over the repeats, so positive
means the metric got worse without the unit (`sign = -1` for a metric to minimize). Its interval is a
paired bootstrap over rows (`evaluation.bootstrap.replicate` / `summarize`): every unit, and the
original predictions, are evaluated on the same resampled rows. An undefined metric stays undefined
(None), never 0.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from mlops_factory.evaluation.bootstrap import (
    Interval,
    RowSampler,
    Sampler,
    Statistic,
    replicate,
    rng_for,
    summarize,
)
from mlops_factory.evaluation.metrics import MetricDef, get_metric
from mlops_factory.explain.scoring import Evaluator, ExplanationError
from mlops_factory.explain.shapley import Attribution
from mlops_factory.explain.units import TransplantUnits, same_units

DEFAULT_REPEATS = 3
DEFAULT_RESAMPLES = 1000
DEFAULT_LEVEL = 0.95
PERMUTATION_VERSION = "permutation-importance/1"
ZERO_TOL = 1e-12

Predictions = Callable[[Evaluator, Sequence[Mapping[str, Any]]], np.ndarray]


def score_predictions(evaluator: Evaluator, requests: Sequence[Mapping[str, Any]]) -> np.ndarray:
    return evaluator.scores(requests)


@dataclass(frozen=True)
class UnitPermutation:
    unit: str
    interval: Interval
    repeats: int


@dataclass(frozen=True)
class PermutationImportance:
    metric: str
    direction: str
    params: dict[str, float]
    value: float | None
    """Metric of the unpermuted predictions."""
    units: tuple[UnitPermutation, ...]
    repeats: int
    resamples: int
    level: float
    method: str


def permutation_plan(n: int, k: int, repeats: int) -> int:
    return n * (1 + k * repeats)


def permutation_importance(
    evaluator: Evaluator,
    units: TransplantUnits,
    requests: Sequence[Mapping[str, Any]],
    y_true: np.ndarray,
    *,
    metric: str,
    params: Mapping[str, float] | None = None,
    seed: int = 0,
    repeats: int = DEFAULT_REPEATS,
    resamples: int = DEFAULT_RESAMPLES,
    level: float = DEFAULT_LEVEL,
    sampler: Sampler | None = None,
    predictions: Predictions = score_predictions,
) -> PermutationImportance:
    if repeats < 1:
        raise ExplanationError("permutation importance needs at least one repeat")
    n = len(requests)
    if n < 2:
        raise ExplanationError("permutation importance needs at least two requests")
    if len(y_true) != n:
        raise ExplanationError("labels are not aligned with the requests")
    names = same_units(units, requests)
    mdef: MetricDef = get_metric(metric)
    p = {k: float(v) for k, v in (params or {}).items()}
    sign = 1.0 if mdef.direction == "maximize" else -1.0
    smp: Sampler = sampler if sampler is not None else RowSampler(n)
    if smp.n_units < 1:
        raise ExplanationError("the bootstrap sampler has no units")
    evaluator.budget.require(permutation_plan(n, len(names), repeats), "permutation importance")

    base = predictions(evaluator, requests)
    permuted: list[list[np.ndarray]] = []
    for j, name in enumerate(names):
        per_unit = []
        for r in range(repeats):
            perm = rng_for(seed, f"permutation-importance:{name}:{r}").permutation(n)
            moved = [units.transplant(requests[i], requests[int(perm[i])], j) for i in range(n)]
            per_unit.append(predictions(evaluator, moved))
        permuted.append(per_unit)

    def metric_on(idx: np.ndarray | None, pred: np.ndarray) -> float | None:
        if idx is None:
            return mdef.fn(y_true, pred, **p)
        return mdef.fn(y_true[idx], pred[idx], **p)

    def drop(j: int, idx: np.ndarray | None) -> float | None:
        original = metric_on(idx, base)
        if original is None:
            return None
        drops = []
        for pred in permuted[j]:
            m = metric_on(idx, pred)
            if m is None:
                return None
            drops.append(sign * (original - m))
        return math.fsum(drops) / len(drops)

    def stat_for(j: int) -> Statistic:
        return lambda idx: drop(j, idx)

    stats = [stat_for(j) for j in range(len(names))]
    values = replicate(stats, smp, resamples=resamples, rng=rng_for(seed, "permutation-importance:bootstrap"))
    out = []
    for j, name in enumerate(names):
        point = drop(j, None)
        out.append(
            UnitPermutation(
                unit=name,
                interval=summarize(point, values[:, j], level=level, method=smp.method),
                repeats=repeats,
            )
        )
    return PermutationImportance(
        metric=metric,
        direction=mdef.direction,
        params=p,
        value=metric_on(None, base),
        units=tuple(out),
        repeats=repeats,
        resamples=resamples,
        level=level,
        method=smp.method,
    )


@dataclass(frozen=True)
class ContributionSummary:
    unit: str
    mean_abs: float
    mean: float
    positive_share: float
    negative_share: float
    share_of_abs: float


def contribution_summary(attributions: Sequence[Attribution]) -> tuple[ContributionSummary, ...]:
    """Per unit over the sample: mean |phi|, mean phi, share of rows with phi > 0 / < 0, and the unit's
    share of the total mean |phi| (0 for every unit when all contributions are 0)."""
    if not attributions:
        raise ExplanationError("no attributions to summarize")
    names = attributions[0].units
    if any(a.units != names for a in attributions):
        raise ExplanationError("attributions have different units; a summary needs fixed units")
    phi = np.stack([a.values for a in attributions])
    scale = max(1.0, float(np.max(np.abs([a.prediction for a in attributions]))))
    tol = ZERO_TOL * scale
    mean_abs = np.mean(np.abs(phi), axis=0)
    total = float(np.sum(mean_abs))
    return tuple(
        ContributionSummary(
            unit=name,
            mean_abs=float(mean_abs[j]),
            mean=float(np.mean(phi[:, j])),
            positive_share=float(np.mean(phi[:, j] > tol)),
            negative_share=float(np.mean(phi[:, j] < -tol)),
            share_of_abs=float(mean_abs[j] / total) if total > tol else 0.0,
        )
        for j, name in enumerate(names)
    )
