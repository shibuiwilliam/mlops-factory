"""Latency summaries with the sample size stated (Q03).

Percentiles are nearest-rank (the value at 1-based rank `ceil(p/100 * n)` of the sorted sample), the
same rule as the S05 shadow check (`release.checks._p95`). With `n < 20` the p95 *is* the maximum
(`p95_is_max`); the summary says so instead of presenting it as a tail estimate. No interpolation,
no smoothing, no dropping of outliers.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

METHOD = "nearest-rank"
MIN_N_P95 = 20  # below this the nearest-rank p95 is the sample maximum


def rank(p: float, n: int) -> int:
    """1-based nearest rank of percentile `p` (0 < p <= 100) in a sample of `n`."""
    if n < 1:
        raise ValueError("no values")
    if not 0 < p <= 100:
        raise ValueError(f"percentile {p} outside (0, 100]")
    return max(1, math.ceil(p / 100.0 * n))


def percentile(values: Sequence[float], p: float) -> float:
    ordered = sorted(values)
    return float(ordered[rank(p, len(ordered)) - 1])


def summarize(values_ms: Sequence[float]) -> dict[str, Any]:
    """n, min/p50/p95/p99/max/mean in milliseconds (rounded to 0.001 ms), the method and ranks."""
    n = len(values_ms)
    if n == 0:
        return {"n": 0, "method": METHOD}
    ordered = sorted(float(v) for v in values_ms)
    if not all(math.isfinite(v) for v in ordered):
        raise ValueError("non-finite latency")

    def at(p: float) -> float:
        return round(ordered[rank(p, n) - 1], 3)

    return {
        "n": n,
        "method": METHOD,
        "min_ms": round(ordered[0], 3),
        "p50_ms": at(50),
        "p95_ms": at(95),
        "p99_ms": at(99),
        "max_ms": round(ordered[-1], 3),
        "mean_ms": round(sum(ordered) / n, 3),
        "p95_rank": rank(95, n),
        "p95_is_max": rank(95, n) == n,
    }


def size_summary(sizes: Sequence[int]) -> dict[str, Any]:
    if not sizes:
        return {"n": 0}
    ordered = sorted(int(s) for s in sizes)
    return {
        "n": len(ordered),
        "min_bytes": ordered[0],
        "median_bytes": ordered[rank(50, len(ordered)) - 1],
        "max_bytes": ordered[-1],
    }
