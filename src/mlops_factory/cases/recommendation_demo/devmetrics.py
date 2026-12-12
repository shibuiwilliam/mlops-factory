"""Dev ranking metrics of the recommendation case (U04): Recall@10, NDCG@10, catalog coverage.

The values come from the G01 metric library (`mlops_factory.evaluation.metrics`, one definition
per metric). Relevance is binary and only purchased items are relevant: an item the customer did
not buy is not a negative, and a relevant item outside the train catalog stays in the truth (it
can never be recommended, so it is a miss) and is counted as out-of-catalog.

CIs follow the evaluation contract's `ci` (cluster bootstrap over CustomerID) for the two subject
means: the resampled rows are drawn with `evaluation.bootstrap.ClusterSampler` and the stream
`rng_for(seed, label)`, exactly as `bootstrap.metric_interval` does, and the per-subject values are
computed once and averaged per resample (the same numbers, faster; the tests check equality with
`metric_interval`). Catalog coverage is a distinct count, not a subject mean: a resample can only
lose items, so its percentile interval lies below the point (`COVERAGE_NO_CI`); it is reported as
a point value with that reason.

Slices are those of the evaluation contract: `known_customers` (cleaned train lines exist) and
`cold_start` (none). Fewer subjects than `min_samples.subjects` is reported (`sample_warnings`),
not hidden. Only aggregates leave this module.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from mlops_factory.evaluation import bootstrap as bs
from mlops_factory.evaluation import metrics as lib

METRICS = ("recall_at_10", "ndcg_at_10", "catalog_coverage")
COVERAGE_NO_CI = (
    "no bootstrap CI: coverage counts distinct recommended items; the subjects of a resample are a "
    "subset of the dev subjects, so a resampled coverage never exceeds the point estimate and the "
    "percentile interval lies below it"
)
SLICES = ("known_customers", "cold_start")


def top_unique(ranked: Sequence[Any], k: int = 10) -> list[Any]:
    """The first `k` distinct items of a ranked list (the metric library's reading of a list)."""
    out: list[Any] = []
    for item in ranked:
        if item not in out:
            out.append(item)
            if len(out) == k:
                break
    return out


def _interval_doc(iv: bs.Interval) -> dict[str, Any]:
    return {
        "value": iv.value,
        "ci_low": iv.low,
        "ci_high": iv.high,
        "se": iv.se,
        "level": iv.level,
        "method": iv.method,
        "resamples": iv.resamples,
        "undefined_resamples": iv.undefined,
        "reason": iv.reason,
    }


def _per_subject(name: str, y: np.ndarray, p: np.ndarray) -> np.ndarray:
    fn = lib.get_metric(name).fn
    out = np.full(len(y), np.nan)
    for i in range(len(y)):
        v = fn(y[i : i + 1], p[i : i + 1])
        if v is not None:
            out[i] = v
    return out


def mean_interval(
    name: str,
    y: np.ndarray,
    p: np.ndarray,
    clusters: np.ndarray,
    *,
    resamples: int,
    level: float,
    seed: int,
    label: str,
) -> bs.Interval:
    """CI of a subject-mean metric (recall_at_10, ndcg_at_10): identical to `metric_interval`."""
    point = lib.compute(name, y, p)
    per = _per_subject(name, y, p)
    sampler = bs.ClusterSampler(clusters)
    rng = bs.rng_for(seed, label)
    values = np.full(resamples, np.nan)
    for r in range(resamples):
        drawn = per[sampler.draw(rng)]
        drawn = drawn[np.isfinite(drawn)]
        if drawn.size:
            values[r] = float(np.mean(drawn))
    return bs.summarize(point, values, level=level, method=sampler.method)


def evaluate(
    relevant: Sequence[Sequence[str]],
    ranked: Sequence[Sequence[str]],
    customers: Sequence[str],
    known: Sequence[bool],
    *,
    catalog_size: int,
    resamples: int,
    level: float,
    seed: int,
    min_subjects: int | None = None,
) -> dict[str, Any]:
    if not (len(relevant) == len(ranked) == len(customers) == len(known)):
        raise ValueError("relevant, ranked, customers and known must be aligned")
    y = lib.as_ranking_array(relevant)
    p = lib.as_ranking_array(ranked)
    clusters = np.asarray([str(c) for c in customers], dtype=object)
    known_mask = np.asarray(known, dtype=bool)
    n = len(y)
    doc: dict[str, Any] = {
        "subjects": n,
        "customers": len(set(clusters.tolist())),
        "catalog_size": catalog_size,
    }
    warnings: list[str] = []
    if min_subjects is not None and n < min_subjects:
        warnings.append(f"subjects {n} < min_samples.subjects {min_subjects}")
    if n == 0:
        doc.update({m: None for m in METRICS})
        doc["slices"] = {s: {"subjects": 0} for s in SLICES}
        doc["sample_warnings"] = [*warnings, "no subjects"]
        return doc
    kw: dict[str, Any] = {"resamples": resamples, "level": level, "seed": seed}
    for name in ("recall_at_10", "ndcg_at_10"):
        doc[name] = _interval_doc(mean_interval(name, y, p, clusters, label=f"dev:{name}", **kw))
    doc["catalog_coverage"] = {
        "value": lib.catalog_coverage(y, p, catalog_size=float(catalog_size)),
        "ci_low": None,
        "ci_high": None,
        "method": "point",
        "reason": COVERAGE_NO_CI,
    }
    slices: dict[str, Any] = {}
    for sname, mask in (("known_customers", known_mask), ("cold_start", ~known_mask)):
        entry: dict[str, Any] = {"subjects": int(mask.sum())}
        if mask.any():
            for name in ("recall_at_10", "ndcg_at_10"):
                iv = mean_interval(name, y[mask], p[mask], clusters[mask], label=f"dev:{sname}:{name}", **kw)
                entry[name] = _interval_doc(iv)
        else:
            entry["reason"] = "no subjects in this slice"
            warnings.append(f"slice {sname}: no subjects")
        slices[sname] = entry
    doc["slices"] = slices
    doc["sample_warnings"] = warnings
    return doc
