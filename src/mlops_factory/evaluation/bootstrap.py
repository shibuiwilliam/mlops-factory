"""Deterministic percentile bootstrap CIs (G01).

- `RowSampler` (contract `ci.method: paired_bootstrap`): rows i.i.d. with replacement.
- `ClusterSampler` (`cluster_bootstrap`): whole groups (customer, duplicate group) with replacement.
- `MovingBlockSampler` (`block_bootstrap`): runs of `block_length` consecutive time units (e.g. days),
  start positions drawn uniformly, concatenated and cut to the original number of units.

Every method is *paired*: candidate and baseline are evaluated on the same resampled rows, and the
delta (oriented so that positive = better) is computed per resample. Randomness comes only from a
`numpy.random.Generator` built from the given seed, so the same inputs and seed give the same CI.

Resamples on which a metric is undefined (`None`) are counted. If their share exceeds
`max_undefined_fraction`, the interval has no bounds and carries a reason (inconclusive); they are
never silently dropped from the record.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np

from mlops_factory.interfaces.evaluation import MetricFn

CIMethod = Literal["paired_bootstrap", "cluster_bootstrap", "block_bootstrap"]
Statistic = Callable[[np.ndarray], float | None]
"""A statistic of a row-index array (the rows of one resample)."""

DEFAULT_MAX_UNDEFINED_FRACTION = 0.01


class BootstrapError(ValueError):
    pass


class Sampler(Protocol):
    @property
    def method(self) -> CIMethod: ...

    @property
    def n_units(self) -> int: ...

    def draw(self, rng: np.random.Generator) -> np.ndarray: ...


@dataclass(frozen=True)
class RowSampler:
    n: int
    method: CIMethod = "paired_bootstrap"

    @property
    def n_units(self) -> int:
        return self.n

    def draw(self, rng: np.random.Generator) -> np.ndarray:
        return rng.integers(0, self.n, size=self.n)


class _Grouped:
    """Row indices grouped by unit; units are sorted by id (time order for blocks)."""

    def __init__(self, units: np.ndarray) -> None:
        arr = np.asarray(units)
        if arr.ndim != 1:
            raise BootstrapError("group/block ids must be one-dimensional")
        if arr.size and arr.dtype.kind == "f" and not np.isfinite(arr).all():
            raise BootstrapError("group/block ids must not be missing")
        if arr.dtype == object and any(v is None for v in arr):
            raise BootstrapError("group/block ids must not be missing")
        _ids, inverse = np.unique(arr, return_inverse=True)
        self.order: np.ndarray = np.argsort(inverse, kind="stable")
        self.counts: np.ndarray = np.bincount(inverse) if arr.size else np.zeros(0, dtype=np.int64)
        self.starts: np.ndarray = (
            np.r_[0, np.cumsum(self.counts)[:-1]] if arr.size else np.zeros(0, dtype=np.int64)
        )
        self.n_units: int = len(self.counts)

    def rows(self, units: np.ndarray) -> np.ndarray:
        lengths = self.counts[units]
        total = int(lengths.sum())
        seg_start = np.repeat(self.starts[units], lengths)
        within = np.arange(total) - np.repeat(np.cumsum(lengths) - lengths, lengths)
        rows: np.ndarray = self.order[seg_start + within]
        return rows


class ClusterSampler:
    method: CIMethod = "cluster_bootstrap"

    def __init__(self, clusters: np.ndarray) -> None:
        self._g = _Grouped(clusters)

    @property
    def n_units(self) -> int:
        return self._g.n_units

    def draw(self, rng: np.random.Generator) -> np.ndarray:
        picked = rng.integers(0, self._g.n_units, size=self._g.n_units)
        return self._g.rows(picked)


def default_block_length(n_units: int) -> int:
    """ceil(U^(1/3)), the usual order for variance estimation with moving blocks."""
    root: float = float(n_units) ** (1.0 / 3.0)
    return max(1, math.ceil(root - 1e-9))


class MovingBlockSampler:
    method: CIMethod = "block_bootstrap"

    def __init__(self, units: np.ndarray, block_length: int | None = None) -> None:
        self._g = _Grouped(units)
        if block_length is not None and block_length < 1:
            raise BootstrapError("block_length must be >= 1")
        u = self._g.n_units
        self.block_length = min(block_length or default_block_length(u), max(u, 1))

    @property
    def n_units(self) -> int:
        return self._g.n_units

    def unit_sequence(self, rng: np.random.Generator) -> np.ndarray:
        u, b = self._g.n_units, self.block_length
        n_blocks = math.ceil(u / b)
        starts = rng.integers(0, u - b + 1, size=n_blocks)
        seq: np.ndarray = (starts[:, None] + np.arange(b)[None, :]).ravel()[:u]
        return seq

    def draw(self, rng: np.random.Generator) -> np.ndarray:
        return self._g.rows(self.unit_sequence(rng))


def make_sampler(
    method: CIMethod,
    n: int,
    *,
    clusters: np.ndarray | None = None,
    blocks: np.ndarray | None = None,
    block_length: int | None = None,
) -> Sampler:
    if method == "paired_bootstrap":
        return RowSampler(n)
    if method == "cluster_bootstrap":
        if clusters is None:
            raise BootstrapError("cluster_bootstrap needs cluster ids")
        if len(clusters) != n:
            raise BootstrapError("cluster ids are not aligned with the rows")
        return ClusterSampler(clusters)
    if method == "block_bootstrap":
        if blocks is None:
            raise BootstrapError("block_bootstrap needs time-block ids")
        if len(blocks) != n:
            raise BootstrapError("block ids are not aligned with the rows")
        return MovingBlockSampler(blocks, block_length)
    raise BootstrapError(f"unknown CI method {method!r}")


def rng_for(seed: int, label: str = "") -> np.random.Generator:
    """Independent deterministic stream per (seed, label), e.g. one per slice."""
    return np.random.default_rng([seed, zlib.crc32(label.encode("utf-8"))])


# ---------------------------------------------------------------- intervals


@dataclass(frozen=True)
class Interval:
    value: float | None
    """Point estimate on all rows."""
    low: float | None
    high: float | None
    level: float
    method: str
    resamples: int
    undefined: int
    se: float | None = None
    reason: str | None = None
    """Why the interval is unusable (point undefined, too many undefined resamples); None if usable."""

    @property
    def ok(self) -> bool:
        return self.reason is None and self.low is not None and self.high is not None

    @property
    def width(self) -> float | None:
        return None if self.low is None or self.high is None else self.high - self.low

    @property
    def undefined_fraction(self) -> float:
        return self.undefined / self.resamples if self.resamples else 0.0


@dataclass(frozen=True)
class PairedInterval:
    candidate: Interval
    baseline: Interval
    delta: Interval
    """candidate - baseline for `maximize`, baseline - candidate for `minimize` (positive = better)."""


def replicate(
    stats: Sequence[Statistic], sampler: Sampler, *, resamples: int, rng: np.random.Generator
) -> np.ndarray:
    """(resamples, len(stats)) values; NaN where a statistic is undefined on that resample."""
    if resamples < 1:
        raise BootstrapError("resamples must be >= 1")
    out = np.full((resamples, len(stats)), np.nan)
    for r in range(resamples):
        idx = sampler.draw(rng)
        for j, stat in enumerate(stats):
            v = stat(idx)
            if v is not None and math.isfinite(v):
                out[r, j] = v
    return out


def summarize(
    point: float | None,
    values: np.ndarray,
    *,
    level: float,
    method: str,
    max_undefined_fraction: float = DEFAULT_MAX_UNDEFINED_FRACTION,
) -> Interval:
    if not 0.0 < level < 1.0:
        raise BootstrapError("level must be in (0, 1)")
    resamples = len(values)
    defined = values[np.isfinite(values)]
    undefined = resamples - len(defined)
    common: dict[str, Any] = {
        "level": level,
        "method": method,
        "resamples": resamples,
        "undefined": undefined,
    }
    if point is None or not math.isfinite(point):
        return Interval(None, None, None, reason="point estimate undefined on all rows", **common)
    if resamples == 0 or undefined / resamples > max_undefined_fraction or len(defined) < 2:
        return Interval(
            point,
            None,
            None,
            reason=(
                f"metric undefined in {undefined} of {resamples} resamples "
                f"(more than {max_undefined_fraction:.1%})"
            ),
            **common,
        )
    alpha = 1.0 - level
    low, high = np.quantile(defined, [alpha / 2.0, 1.0 - alpha / 2.0])
    return Interval(point, float(low), float(high), se=float(np.std(defined, ddof=1)), **common)


def metric_interval(
    fn: MetricFn,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    sampler: Sampler,
    resamples: int,
    level: float,
    seed: int,
    label: str = "",
    params: Mapping[str, float] | None = None,
    max_undefined_fraction: float = DEFAULT_MAX_UNDEFINED_FRACTION,
) -> Interval:
    """CI of one model's metric."""
    p = dict(params or {})

    def stat(idx: np.ndarray) -> float | None:
        return fn(y_true[idx], y_pred[idx], **p)

    values = replicate([stat], sampler, resamples=resamples, rng=rng_for(seed, label))[:, 0]
    return summarize(
        fn(y_true, y_pred, **p),
        values,
        level=level,
        method=sampler.method,
        max_undefined_fraction=max_undefined_fraction,
    )


def paired_interval(
    fn: MetricFn,
    y_true: np.ndarray,
    candidate: np.ndarray,
    baseline: np.ndarray,
    *,
    direction: Literal["maximize", "minimize"],
    sampler: Sampler,
    resamples: int,
    level: float,
    seed: int,
    label: str = "",
    params: Mapping[str, float] | None = None,
    baseline_params: Mapping[str, float] | None = None,
    max_undefined_fraction: float = DEFAULT_MAX_UNDEFINED_FRACTION,
) -> PairedInterval:
    """Candidate, baseline and oriented delta on the same resampled rows.

    `params` apply to the candidate and, unless `baseline_params` is given, to the baseline too; a
    model-specific frozen value (e.g. each model's own dev-chosen threshold) goes in the latter."""
    if len(candidate) != len(y_true) or len(baseline) != len(y_true):
        raise BootstrapError("candidate, baseline and y_true must be aligned by row")
    p = dict(params or {})
    bp = dict(p if baseline_params is None else baseline_params)
    sign = 1.0 if direction == "maximize" else -1.0

    def cand(idx: np.ndarray) -> float | None:
        return fn(y_true[idx], candidate[idx], **p)

    def base(idx: np.ndarray) -> float | None:
        return fn(y_true[idx], baseline[idx], **bp)

    values = replicate([cand, base], sampler, resamples=resamples, rng=rng_for(seed, label))
    delta_values = sign * (values[:, 0] - values[:, 1])
    c_point = fn(y_true, candidate, **p)
    b_point = fn(y_true, baseline, **bp)
    d_point = None if c_point is None or b_point is None else sign * (c_point - b_point)
    kw: dict[str, Any] = {
        "level": level,
        "method": sampler.method,
        "max_undefined_fraction": max_undefined_fraction,
    }
    return PairedInterval(
        candidate=summarize(c_point, values[:, 0], **kw),
        baseline=summarize(b_point, values[:, 1], **kw),
        delta=summarize(d_point, delta_values, **kw),
    )
