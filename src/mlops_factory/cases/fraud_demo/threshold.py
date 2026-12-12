"""Daily review cap and review threshold chosen on dev (U02).

- `daily_review_cap(days, review_share)`: the number of transactions one UTC day can review,
  `max(1, ceil(review_share * median dev rows per day))`. `review_share` (0.02 in
  `pipelines/fraud_demo/params.yaml`) is a *proposal*: the review capacity belongs to the business owner
  (contracts/cases/fraud_demo/business.yaml: decision under a daily review capacity, loss assumptions
  unknown). It is recorded with `review_cap_status` everywhere it is used.
- `select_threshold(scores, days, cap)`: a transaction is recommended for review when
  `score >= threshold`. The threshold is the *lowest* observed dev score at which no dev day has more
  than `cap` recommendations. Tied scores are never split (they are recommended together or not at
  all), so no dev day exceeds the cap. When even the highest score alone exceeds it (for example ties
  at the top of a busy day), the threshold is the next float above the highest dev score.

Labels are not used: only the dev score distribution and the day of each transaction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReviewChoice:
    threshold: float
    daily_review_cap: int
    review_share: float
    dev_rows: int
    dev_days: int
    median_daily_rows: float
    dev_reviews: int
    dev_max_daily_reviews: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "threshold": self.threshold,
            "daily_review_cap": self.daily_review_cap,
            "review_share": self.review_share,
            "dev_rows": self.dev_rows,
            "dev_days": self.dev_days,
            "median_daily_rows": self.median_daily_rows,
            "dev_reviews": self.dev_reviews,
            "dev_max_daily_reviews": self.dev_max_daily_reviews,
            "dev_review_rate": self.dev_reviews / self.dev_rows,
        }


def _days(days: np.ndarray, n: int) -> np.ndarray:
    d = np.asarray(days)
    if d.shape != (n,):
        raise ValueError(f"need one day per score ({n}), got shape {d.shape}")
    return d


def daily_review_cap(days: np.ndarray, review_share: float) -> tuple[int, float]:
    """(cap, median rows per day) of the dev days."""
    d = np.asarray(days)
    if d.size == 0:
        raise ValueError("need dev rows to size the daily review cap")
    share = float(review_share)
    if not (math.isfinite(share) and 0.0 < share < 1.0):
        raise ValueError(f"review_share must be in (0, 1), got {review_share!r}")
    _, counts = np.unique(d, return_counts=True)
    median = float(np.median(counts))
    return max(1, math.ceil(share * median)), median


def max_daily(scores: np.ndarray, days: np.ndarray, threshold: float) -> int:
    s = np.asarray(scores, dtype=np.float64)
    hit = s >= threshold
    if not hit.any():
        return 0
    _, counts = np.unique(_days(days, s.size)[hit], return_counts=True)
    return int(counts.max())


def select_threshold(scores: np.ndarray, days: np.ndarray, cap: int) -> float:
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 1 or s.size == 0:
        raise ValueError("need a non-empty 1-d array of dev scores")
    if not np.isfinite(s).all():
        raise ValueError("dev scores must be finite")
    if isinstance(cap, bool) or not isinstance(cap, int | np.integer) or cap < 1:
        raise ValueError(f"cap must be a whole number >= 1, got {cap!r}")
    d = _days(days, s.size)
    # every allowed threshold lies above the (cap + 1)-th highest score of each day
    floor = -np.inf
    for day in np.unique(d):
        sd = np.sort(s[d == day])[::-1]
        if sd.size > cap:
            floor = max(floor, float(sd[cap]))
    above = s[s > floor]
    threshold = float(above.min()) if above.size else float(np.nextafter(s.max(), np.inf))
    if max_daily(s, d, threshold) > cap:  # pragma: no cover - guaranteed by construction; a second check
        raise AssertionError("threshold selection exceeded the daily review cap")
    return threshold


def choose(scores: np.ndarray, days: np.ndarray, review_share: float) -> ReviewChoice:
    s = np.asarray(scores, dtype=np.float64)
    d = _days(days, s.size)
    cap, median = daily_review_cap(d, review_share)
    t = select_threshold(s, d, cap)
    return ReviewChoice(
        threshold=t,
        daily_review_cap=cap,
        review_share=float(review_share),
        dev_rows=int(s.size),
        dev_days=int(np.unique(d).size),
        median_daily_rows=median,
        dev_reviews=int((s >= t).sum()),
        dev_max_daily_reviews=max_daily(s, d, t),
    )
