"""Alert threshold chosen on dev scores under the alert-rate cap (U01).

Rule: a reading is recommended for review when `score >= threshold`. The threshold is the
*lowest* observed dev score whose alert count stays within `floor(cap * n)`; tied scores are
never split (they alert together or not at all), so the dev alert rate never exceeds the cap.
When even the highest score alone would exceed the cap (for example `cap * n < 1`, or ties at
the top), the threshold is the next float above the highest dev score: no dev alerts.

The cap itself (`alert_rate_cap` in `pipelines/anomaly_demo/params.yaml`, 0.05) is a proposal pending
the business owner (contracts/cases/anomaly_demo/business.yaml: loss assumptions unknown), not an
approved operating point. Labels are not used: only the score distribution on dev.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ThresholdChoice:
    threshold: float
    alert_rate_cap: float
    alerts: int
    n: int

    @property
    def alert_rate(self) -> float:
        return self.alerts / self.n

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "threshold": self.threshold,
            "alert_rate_cap": self.alert_rate_cap,
            "dev_alert_rate": self.alert_rate,
            "dev_alerts": self.alerts,
            "dev_rows": self.n,
            "rule": "anomaly_score_gte_threshold",
        }


def select_threshold(scores: np.ndarray, alert_rate_cap: float) -> ThresholdChoice:
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 1 or s.size == 0:
        raise ValueError("need a non-empty 1-d array of dev scores")
    if not np.isfinite(s).all():
        raise ValueError("dev scores must be finite")
    cap = float(alert_rate_cap)
    if not (math.isfinite(cap) and 0.0 < cap < 1.0):
        raise ValueError(f"alert_rate_cap must be in (0, 1), got {alert_rate_cap!r}")
    n = int(s.size)
    budget = math.floor(cap * n)
    ordered = np.sort(s)
    values = np.unique(ordered)
    at_or_above = n - np.searchsorted(ordered, values, side="left")  # decreasing in the value
    ok = at_or_above <= budget
    # the lowest allowed observed score, or (nothing allowed) just above the highest one
    threshold = float(values[ok][0]) if ok.any() else float(np.nextafter(values[-1], np.inf))
    alerts = int((s >= threshold).sum())
    if alerts > budget:  # pragma: no cover - guaranteed by construction; a second check
        raise AssertionError("threshold selection exceeded the alert budget")
    return ThresholdChoice(threshold=threshold, alert_rate_cap=cap, alerts=alerts, n=n)


def recommend(scores: np.ndarray, threshold: float) -> np.ndarray:
    return np.asarray(scores, dtype=np.float64) >= threshold
