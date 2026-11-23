"""Statistics of the fixed-horizon two-arm A/B test (S06, ADR-0049).

One procedure is used everywhere (the record-based analysis, the replays through it, the planned sample
and the report validator), so that the planned power and the analysed test are the same:

- conversion (one 0/1 value per subject): the **pooled score test** of H0 `p_t = p_c`,
  `z = (p̂_t - p̂_c) / sqrt(p̄ (1 - p̄) (1/n_c + 1/n_t))` with the pooled rate `p̄`, and its inverted
  interval (Miettinen-Nurminen / Farrington-Manning score interval without the N/(N-1) factor): the
  interval holds every difference `δ` whose restricted-MLE score `|z(δ)|` is at most `z_{1-alpha/2}`.
  At `δ = 0` the restricted MLE is the pooled rate, so the interval excludes 0 exactly when `p < alpha`.
  An arm with zero events keeps a positive variance under H0 (the unpooled Wald test gave it 0).
- mean (predictive loss per unit): Welch's large-sample z test and interval, `se = sqrt(s_c²/n_c + s_t²/n_t)`.

Validity (the tests are asymptotic): a plan's arms have a probability of at least `MIN_ARM_PROBABILITY`;
each arm needs at least `MIN_SUBJECTS_PER_ARM` analysed subjects, and a conversion plan is sized for at
least `MIN_PLANNED_EVENTS_PER_ARM` expected events (and non-events) per arm. At analysis time a conversion
comparison whose pooled expected events (or non-events) are below `MIN_EVENTS_PER_ARM` in an arm is not
tested (`too_few_events`), e.g. when the true rate is far below the planned baseline.

Required sample (`required_sample`): `N_test = ((z_{1-alpha/2} sd0 + z_power sd1) / mde)²` with the
standard deviation of `sqrt(N) (p̂_t - p̂_c)` under H0 (pooled rate of the planned split) and under the
planned alternative (Fleiss). Each arm's minimum is `max(ceil(w_i N_test), validity floor)`. The total to
assign is the smallest `N` for which each arm reaches its minimum with probability `ALLOCATION_CONFIDENCE`
under the random split (normal approximation of the binomial), so a run of `required_total` subjects
has at least the planned power unless outcomes are missing.

Scalars only (pure `math`): each analysis is one call; replays call the analysis once per replay.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal

MetricKind = Literal["conversion", "mean"]
Direction = Literal["increase", "decrease"]
TestName = Literal["pooled_score", "welch_z"]

MIN_ARM_PROBABILITY = 0.1
MIN_SUBJECTS_PER_ARM = 30
MIN_PLANNED_EVENTS_PER_ARM = 10
MIN_EVENTS_PER_ARM = 5
ALLOCATION_CONFIDENCE = 0.999

_NORMAL = NormalDist()
_SQRT2 = math.sqrt(2.0)
_BISECT = 80
_EDGE = 1e-12


def z_quantile(q: float) -> float:
    return _NORMAL.inv_cdf(q)


def two_sided_p(z: float) -> float:
    if math.isnan(z):
        return 1.0
    return min(1.0, max(0.0, math.erfc(abs(z) / _SQRT2)))


# ----------------------------------------------------------------------------- planning


@dataclass(frozen=True)
class SampleSize:
    per_arm: tuple[int, int]  # minimum analysed subjects (control, treatment)
    total: int  # subjects to assign
    test_total: float  # N_test of the formula (unrounded)


def _rates(baseline: float, mde: float, direction: Direction) -> tuple[float, float]:
    p_c = baseline
    p_t = baseline + mde if direction == "increase" else baseline - mde
    if not (0 < p_c < 1 and 0 < p_t < 1):
        raise ValueError("conversion baseline and baseline ± mde must lie strictly between 0 and 1")
    return p_c, p_t


def _check_shares(shares: tuple[float, float]) -> None:
    if abs(shares[0] + shares[1] - 1) > 1e-9 or min(shares) < MIN_ARM_PROBABILITY - 1e-12:
        raise ValueError(f"arm probabilities must sum to 1 and each be at least {MIN_ARM_PROBABILITY}")


def _allocation_total(minimum: int, w: float, z: float) -> int:
    """Smallest N with `w N - z sqrt(N w (1 - w)) >= minimum`."""
    a = z * math.sqrt(w * (1 - w))
    s = (a + math.sqrt(a * a + 4 * w * minimum)) / (2 * w)
    n = max(1, math.floor(s * s) - 2)
    while w * n - a * math.sqrt(n) < minimum:
        n += 1
    return n


def required_sample(
    kind: MetricKind,
    baseline: float,
    mde: float,
    direction: Direction,
    shares: tuple[float, float],
    *,
    alpha: float,
    power: float,
) -> SampleSize:
    """The planned sample (see the module docstring); `shares` is the (control, treatment) split."""
    if not (math.isfinite(baseline) and math.isfinite(mde)) or mde <= 0:
        raise ValueError("baseline and mde must be finite, mde > 0")
    if not (0 < alpha < 1 and 0 < power < 1):
        raise ValueError("alpha and power must be in (0, 1)")
    _check_shares(shares)
    w_c, w_t = shares
    if kind == "conversion":
        p_c, p_t = _rates(baseline, mde, direction)
        p_bar = w_c * p_c + w_t * p_t
        sd0 = math.sqrt(p_bar * (1 - p_bar) * (1 / w_c + 1 / w_t))
        sd1 = math.sqrt(p_c * (1 - p_c) / w_c + p_t * (1 - p_t) / w_t)
        rare = min(p_c, 1 - p_c, p_t, 1 - p_t)
        floor = max(MIN_SUBJECTS_PER_ARM, math.ceil(MIN_PLANNED_EVENTS_PER_ARM / rare - 1e-9))
    else:
        if baseline <= 0:
            raise ValueError("the planned standard deviation of a mean metric must be > 0")
        sd0 = sd1 = baseline * math.sqrt(1 / w_c + 1 / w_t)
        floor = MIN_SUBJECTS_PER_ARM
    n_test = ((z_quantile(1 - alpha / 2) * sd0 + z_quantile(power) * sd1) / mde) ** 2
    per_arm = (
        max(math.ceil(w_c * n_test - 1e-9), floor),
        max(math.ceil(w_t * n_test - 1e-9), floor),
    )
    z = z_quantile(ALLOCATION_CONFIDENCE)
    total = max(_allocation_total(m, w, z) for m, w in zip(per_arm, shares, strict=True))
    return SampleSize(per_arm=per_arm, total=total, test_total=n_test)


# ----------------------------------------------------------------------------- tests


@dataclass(frozen=True)
class Difference:
    test: TestName
    value_control: float
    value_treatment: float
    diff: float  # treatment - control
    p_value: float
    ci_low: float
    ci_high: float
    alpha: float

    @property
    def significant(self) -> bool:
        """The decision: `p < alpha`. The interval excludes 0 in the same cases, except for rounding when p
        is within about 1e-9 of alpha."""
        return self.p_value < self.alpha

    @property
    def excludes_zero(self) -> bool:
        return self.ci_low > 0 or self.ci_high < 0


def _restricted(x_c: float, n_c: float, x_t: float, n_t: float, delta: float) -> tuple[float, float]:
    """MLE of (p_t, p_c) under `p_t - p_c = delta` (Farrington & Manning 1990, closed form)."""
    p1, p2 = x_t / n_t, x_c / n_c
    theta = n_c / n_t
    a = 1 + theta
    b = -(1 + theta + p1 + theta * p2 + delta * (theta + 2))
    c = delta * delta + delta * (2 * p1 + theta + 1) + p1 + theta * p2
    d = -p1 * delta * (1 + delta)
    v = b**3 / (27 * a**3) - b * c / (6 * a * a) + d / (2 * a)
    u = math.sqrt(max(b * b / (9 * a * a) - c / (3 * a), 0.0))
    if v < 0:
        u = -u
    if u == 0:
        p1t = -b / (3 * a)
    else:
        w = (math.pi + math.acos(max(-1.0, min(1.0, v / u**3)))) / 3
        p1t = 2 * u * math.cos(w) - b / (3 * a)
    p1t = min(1.0, max(0.0, p1t))
    return p1t, min(1.0, max(0.0, p1t - delta))


def _score(x_c: float, n_c: float, x_t: float, n_t: float, delta: float) -> float:
    p1t, p2t = _restricted(x_c, n_c, x_t, n_t, delta)
    var = p1t * (1 - p1t) / n_t + p2t * (1 - p2t) / n_c
    num = (x_t / n_t - x_c / n_c) - delta
    if var <= 0:
        return 0.0 if num == 0 else math.copysign(math.inf, num)
    return num / math.sqrt(var)


def _bound(x_c: float, n_c: float, x_t: float, n_t: float, lo: float, hi: float, target: float) -> float:
    """The δ in [lo, hi] where the (decreasing) score equals `target`."""
    for _ in range(_BISECT):
        mid = (lo + hi) / 2
        if _score(x_c, n_c, x_t, n_t, mid) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def pooled_z(x_c: float, n_c: float, x_t: float, n_t: float) -> float:
    """The pooled score statistic of H0 `p_t = p_c` (0 when both arms are all 0 or all 1). It equals the
    restricted-MLE score at δ = 0, computed here in closed form without the cubic's rounding."""
    p_bar = (x_c + x_t) / (n_c + n_t)
    var = p_bar * (1 - p_bar) * (1 / n_c + 1 / n_t)
    diff = x_t / n_t - x_c / n_c
    if var <= 0:
        return 0.0 if diff == 0 else math.copysign(math.inf, diff)
    return diff / math.sqrt(var)


def conversion_test(x_c: int, n_c: int, x_t: int, n_t: int, *, alpha: float) -> Difference:
    """Pooled score test and score interval of two conversion rates (`x` of `n` subjects converted)."""
    if n_c < 1 or n_t < 1 or not (0 <= x_c <= n_c and 0 <= x_t <= n_t):
        raise ValueError("every arm needs subjects, and events between 0 and the subjects")
    zc = z_quantile(1 - alpha / 2)
    d = x_t / n_t - x_c / n_c
    lo_edge, hi_edge = -1 + _EDGE, 1 - _EDGE
    reaches_low = _score(x_c, n_c, x_t, n_t, lo_edge) > zc
    reaches_high = _score(x_c, n_c, x_t, n_t, hi_edge) < -zc
    low = _bound(x_c, n_c, x_t, n_t, lo_edge, d, zc) if reaches_low else -1.0
    high = _bound(x_c, n_c, x_t, n_t, d, hi_edge, -zc) if reaches_high else 1.0
    return Difference(
        test="pooled_score",
        value_control=x_c / n_c,
        value_treatment=x_t / n_t,
        diff=d,
        p_value=two_sided_p(pooled_z(x_c, n_c, x_t, n_t)),
        ci_low=min(low, d),
        ci_high=max(high, d),
        alpha=alpha,
    )


def mean_difference(
    mean_c: float, sd_c: float, n_c: int, mean_t: float, sd_t: float, n_t: int, *, alpha: float
) -> Difference:
    """Welch's large-sample z test and interval of two per-unit means (`sd`: sample standard deviation)."""
    if n_c < 2 or n_t < 2:
        raise ValueError("every arm needs at least two values")
    d = mean_t - mean_c
    se = math.sqrt(sd_c * sd_c / n_c + sd_t * sd_t / n_t)
    zc = z_quantile(1 - alpha / 2)
    p = two_sided_p(d / se) if se > 0 else (1.0 if d == 0 else 0.0)
    return Difference(
        test="welch_z",
        value_control=mean_c,
        value_treatment=mean_t,
        diff=d,
        p_value=p,
        ci_low=d - zc * se,
        ci_high=d + zc * se,
        alpha=alpha,
    )


def too_few_events(x_c: int, n_c: int, x_t: int, n_t: int) -> bool:
    """A conversion comparison whose pooled expected events or non-events are below the minimum."""
    n = n_c + n_t
    if n_c < 1 or n_t < 1:
        return True
    p_bar = (x_c + x_t) / n
    return min(n_c, n_t) * min(p_bar, 1 - p_bar) < MIN_EVENTS_PER_ARM


def srm_testable(total: int, shares: tuple[float, float]) -> bool:
    """The chi-square approximation needs an expected count of at least 5 in every arm."""
    return total > 0 and min(shares) * total >= 5


def srm_test(n_c: int, n_t: int, shares: tuple[float, float]) -> tuple[float, float]:
    """(chi-square, p) of the observed (control, treatment) counts against the planned split (1 df)."""
    total = n_c + n_t
    if total == 0:
        return 0.0, 1.0
    e_c, e_t = total * shares[0], total * shares[1]
    chi2 = (n_c - e_c) ** 2 / e_c + (n_t - e_t) ** 2 / e_t
    return chi2, min(1.0, max(0.0, math.erfc(math.sqrt(chi2 / 2.0))))
