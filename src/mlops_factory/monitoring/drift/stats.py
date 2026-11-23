"""Drift statistics on fixed bins and reference sketches (O02). numpy and scipy.special only.

- `fixed_bin_edges` / `bin_fractions`: PSI bins are fixed once on the reference (inner inverted-CDF quantiles,
  duplicates removed; bins are `(-inf, e1], (e1, e2], ..., (ek, inf)`), never re-cut on the window.
- `psi`: population stability index `sum((a - e) * ln(a / e))` with fractions clipped at `EPS`
  (an empty bin would otherwise be infinite). Not renormalized after clipping.
- `ks_statistic`: exact two-sample Kolmogorov–Smirnov statistic. `QuantileSketch` keeps a reference as
  `SKETCH_LEVELS + 1` inverted-CDF quantiles (an aggregate, no rows); `ks_against_cdf` computes the
  statistic of a sample against that reference CDF (atoms keep their jumps, linear between them), within
  about `1 / SKETCH_LEVELS` of the exact value. `ks_pvalue`: asymptotic Kolmogorov distribution with
  Stephens' small-sample correction and `n_eff = n * m / (n + m)`.
- `js_distance`: Jensen–Shannon distance (square root of the divergence) with base-2 logarithms, in [0, 1].
- `chi2_contingency`: 2 x k test of reference counts against window counts (columns empty in both are
  dropped), survival function from `scipy.special.chdtrc`.
- `adjust_pvalues`: Holm (family-wise, the default), Bonferroni, or Benjamini–Hochberg (false discovery).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import special

EPS = 1e-4
SKETCH_LEVELS = 1000
Multiplicity = Literal["holm", "bonferroni", "benjamini_hochberg"]


class DriftStatsError(ValueError):
    """A statistic was asked for on data that cannot support it (empty, misaligned, malformed)."""


def finite(values: np.ndarray | Sequence[float]) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    out: np.ndarray = x[np.isfinite(x)]
    return out


# ---------------------------------------------------------------- bins and PSI


def fixed_bin_edges(values: np.ndarray | Sequence[float], bins: int = 10) -> tuple[float, ...]:
    """Inner bin edges at the reference's inverted-CDF quantiles 1/bins ... (bins-1)/bins (values of the
    reference, so a discrete field gets no empty bin between its values), duplicates removed."""
    if bins < 2:
        raise DriftStatsError("bins must be >= 2")
    x = finite(values)
    if x.size == 0:
        raise DriftStatsError("no finite reference values to cut bins on")
    qs = np.quantile(x, np.linspace(0.0, 1.0, bins + 1)[1:-1], method="inverted_cdf")
    edges = np.unique(qs)
    if edges.size == 0:  # pragma: no cover - quantiles of a non-empty array are never empty
        edges = np.array([float(x[0])])
    return tuple(float(e) for e in edges)


def bin_counts(values: np.ndarray | Sequence[float], edges: Sequence[float]) -> np.ndarray:
    """Counts per bin `(-inf, e1], (e1, e2], ..., (ek, inf)` of the finite values."""
    x = finite(values)
    idx = np.searchsorted(np.asarray(edges, dtype=float), x, side="left")
    return np.bincount(idx, minlength=len(edges) + 1).astype(np.int64)


def bin_fractions(values: np.ndarray | Sequence[float], edges: Sequence[float]) -> np.ndarray:
    counts = bin_counts(values, edges)
    total = counts.sum()
    if total == 0:
        raise DriftStatsError("no finite values to bin")
    return np.asarray(counts / total, dtype=float)


def _fractions(p: np.ndarray | Sequence[float], what: str) -> np.ndarray:
    a = np.asarray(p, dtype=float)
    if a.ndim != 1 or a.size == 0 or not np.all(np.isfinite(a)) or np.any(a < 0):
        raise DriftStatsError(f"{what} must be a non-empty vector of non-negative finite numbers")
    s = a.sum()
    if s <= 0:
        raise DriftStatsError(f"{what} sums to zero")
    return np.asarray(a / s, dtype=float)


def psi(
    expected: np.ndarray | Sequence[float], actual: np.ndarray | Sequence[float], eps: float = EPS
) -> float:
    """Population stability index of `actual` against `expected` (fractions or counts per bin)."""
    e, a = _fractions(expected, "expected"), _fractions(actual, "actual")
    if e.shape != a.shape:
        raise DriftStatsError("expected and actual need the same bins")
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


# ---------------------------------------------------------------- Kolmogorov–Smirnov


def ks_statistic(a: np.ndarray | Sequence[float], b: np.ndarray | Sequence[float]) -> float:
    """Exact two-sample KS statistic sup |F_a - F_b| of the finite values."""
    x, y = np.sort(finite(a)), np.sort(finite(b))
    if x.size == 0 or y.size == 0:
        raise DriftStatsError("KS needs two non-empty samples")
    grid = np.concatenate([x, y])
    fa = np.searchsorted(x, grid, side="right") / x.size
    fb = np.searchsorted(y, grid, side="right") / y.size
    return float(np.max(np.abs(fa - fb)))


def ks_pvalue(d: float, n: int, m: int) -> float:
    """Asymptotic two-sided p-value of a KS statistic `d` for sample sizes n and m."""
    if n < 1 or m < 1:
        raise DriftStatsError("KS p-value needs positive sample sizes")
    ne = n * m / (n + m)
    lam = (math.sqrt(ne) + 0.12 + 0.11 / math.sqrt(ne)) * max(0.0, float(d))
    return float(min(1.0, max(0.0, special.kolmogorov(lam))))


CDF = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]
"""x -> (F(x-), F(x)): left and right limits of a reference CDF."""


@dataclass(frozen=True)
class QuantileSketch:
    """A reference distribution kept as evenly spaced inverted-CDF quantiles (an aggregate)."""

    quantiles: tuple[float, ...]

    @classmethod
    def of(cls, values: np.ndarray | Sequence[float], levels: int = SKETCH_LEVELS) -> QuantileSketch:
        x = finite(values)
        if x.size == 0:
            raise DriftStatsError("no finite reference values for a sketch")
        q = np.quantile(x, np.linspace(0.0, 1.0, levels + 1), method="inverted_cdf")
        return cls(tuple(float(v) for v in q))

    def cdf(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = np.asarray(self.quantiles, dtype=float)
        levels = np.linspace(0.0, 1.0, q.size)
        u, first = np.unique(q, return_index=True)
        last = np.r_[first[1:] - 1, q.size - 1]
        # an atom at u[i] carries the levels first..last; F(u-) and F(u) are their ends
        left_at, right_at = levels[first], levels[last]
        left_at[0] = 0.0  # nothing lies below the minimum
        x = np.asarray(x, dtype=float)
        i = np.searchsorted(u, x, side="right") - 1
        exact = (i >= 0) & (u[np.clip(i, 0, None)] == x)
        lo = np.clip(i, 0, u.size - 1)
        hi = np.clip(i + 1, 0, u.size - 1)
        span = np.where(hi > lo, u[hi] - u[lo], 1.0)
        t = np.where(hi > lo, (x - u[lo]) / span, 0.0)
        between = right_at[lo] + t * (left_at[hi] - right_at[lo])
        right = np.where(exact, right_at[lo], between)
        left = np.where(exact, left_at[lo], between)
        below, above = i < 0, x > u[-1]
        right = np.where(below, 0.0, np.where(above, 1.0, right))
        left = np.where(below, 0.0, np.where(above, 1.0, left))
        return left, right


def mixture_cdf(parts: Sequence[tuple[float, CDF]]) -> CDF:
    """CDF of a weighted mixture (e.g. seasonal references weighted by the window's seasons)."""
    total = sum(w for w, _ in parts)
    if total <= 0:
        raise DriftStatsError("mixture weights sum to zero")

    def cdf(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        left = np.zeros(len(x))
        right = np.zeros(len(x))
        for w, f in parts:
            lo, hi = f(x)
            left += w / total * lo
            right += w / total * hi
        return left, right

    return cdf


def ks_against_cdf(cdf: CDF, sample: np.ndarray | Sequence[float]) -> float:
    """sup |F_sample - F_ref|, evaluated at the jumps of the sample ECDF (left and right limits)."""
    x = np.sort(finite(sample))
    if x.size == 0:
        raise DriftStatsError("KS needs a non-empty sample")
    v, counts = np.unique(x, return_counts=True)
    right_s = np.cumsum(counts) / x.size
    left_s = np.r_[0.0, right_s[:-1]]
    left_r, right_r = cdf(v)
    return float(max(np.max(np.abs(right_s - right_r)), np.max(np.abs(left_s - left_r))))


# ---------------------------------------------------------------- categorical


def js_distance(p: np.ndarray | Sequence[float], q: np.ndarray | Sequence[float]) -> float:
    """Jensen–Shannon distance with base-2 logs (0 = identical, 1 = disjoint support)."""
    a, b = _fractions(p, "p"), _fractions(q, "q")
    if a.shape != b.shape:
        raise DriftStatsError("p and q need the same categories")
    m = (a + b) / 2.0

    def kl(x: np.ndarray) -> float:
        nz = x > 0
        return float(np.sum(x[nz] * np.log2(x[nz] / m[nz])))

    jsd = max(0.0, 0.5 * kl(a) + 0.5 * kl(b))
    return float(math.sqrt(min(1.0, jsd)))


@dataclass(frozen=True)
class Chi2:
    statistic: float
    df: int
    p_value: float


def chi2_contingency(reference: Sequence[float], current: Sequence[float]) -> Chi2:
    """Pearson chi-square test of homogeneity on the 2 x k table [reference counts; current counts]."""
    r, c = np.asarray(reference, dtype=float), np.asarray(current, dtype=float)
    if r.shape != c.shape or r.ndim != 1 or np.any(r < 0) or np.any(c < 0):
        raise DriftStatsError("reference and current counts must be aligned non-negative vectors")
    keep = (r + c) > 0
    r, c = r[keep], c[keep]
    nr, nc = r.sum(), c.sum()
    if nr <= 0 or nc <= 0:
        raise DriftStatsError("chi-square needs counts in both rows")
    if r.size < 2:
        return Chi2(0.0, 0, 1.0)
    col = r + c
    total = nr + nc
    er, ec = col * nr / total, col * nc / total
    stat = float(np.sum((r - er) ** 2 / er) + np.sum((c - ec) ** 2 / ec))
    df = int(r.size - 1)
    return Chi2(stat, df, float(special.chdtrc(df, stat)))


# ---------------------------------------------------------------- multiplicity


def adjust_pvalues(p_values: Sequence[float], method: Multiplicity = "holm") -> list[float]:
    """Adjusted p-values (compare with the family's alpha). Order of the input is kept."""
    p = np.asarray(p_values, dtype=float)
    if p.size == 0:
        return []
    if np.any(~np.isfinite(p)) or np.any(p < 0) or np.any(p > 1):
        raise DriftStatsError("p-values must be in [0, 1]")
    m = p.size
    order = np.argsort(p, kind="stable")
    ranked = p[order]
    if method == "bonferroni":
        adj = np.minimum(1.0, ranked * m)
    elif method == "holm":
        adj = np.maximum.accumulate(np.minimum(1.0, ranked * (m - np.arange(m))))
    elif method == "benjamini_hochberg":
        adj = np.minimum.accumulate(np.minimum(1.0, ranked * m / np.arange(1, m + 1))[::-1])[::-1]
    else:
        raise DriftStatsError(f"unknown multiplicity method {method!r}")
    out = np.empty(m)
    out[order] = adj
    return [float(v) for v in out]
