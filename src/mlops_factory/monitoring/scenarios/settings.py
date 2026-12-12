"""Per-case drift monitoring settings of the O03 scenarios, built on the O02 configuration.

Each case's setting is a chain of protected versions of the O02 `MonitoringConfig`:

1. v1: the O02 default (`monitoring/drift/defaults/<case>.yaml`), unchanged;
2. v2 (`o03_config`): the fields O03 fixes for the case — the predictor's real output names, derived
   summary fields for text, images, histories and baskets (`summaries.py`: lengths, rates, pixel
   statistics, counts; never the raw content), plausible ranges for unit errors, and the season
   column (forecast: the hour of day). Thresholds stay unknown;
3. v3 (`replay_limits_config`): the values people own (quality limits, rejected/operational limits,
   minimum mature labels, concept margin) filled in with synthetic replay values, as scenario
   parameters. v3 is *not* a decision: it is derived with `next_version` (status stays `default`, no
   `Decision` and no human role is recorded), its notes start with `SIMULATED_MARKER`, and the replay
   workspace that holds it carries a structured marker (`replay.ReplayWorkspace`, `simulated: true`,
   the values listed). O02's config model has no field for "simulated values"; the O02 change that
   would make this first-class is listed in ADR-0020;
4. v4: `calibrate.calibrate` (O02) on no-drift dev windows (`CAP` false alarms per signal and window):
   alpha, the PSI/JS thresholds and the minimum window size come from O02's calibration, unchanged.

The versions are stored only under a replay workspace (`.factory/replays/drift/<id>/`), never in the
live config directory `.factory/monitoring/drift/<case>/`.

`on_drift` is the case's policy for the diagnosis (`diagnosis.py`): `review` or `confirm_with_labels`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any

from mlops_factory.monitoring.drift.config import MonitoringConfig, default_config, next_version

from .diagnosis import OnDrift

CAP = 0.05
"""False-alarm cap per signal and window for the calibration (a replay value)."""
CALIBRATION_WINDOWS = 100
"""Fit windows and, separately, held-out windows per calibration (O02's minimum is `ceil(2 / CAP)` =
40). History: the first runs used 40 + 40; O02 refused the recommendation calibration (held-out
label-prior false-alarm rate 0.075 > 0.05) and the count was then raised to 100 + 100 for every case.
The refusal depends on the subsampling seed near the cap (a review reproduced refusals for 4 of 10
seeds at 40 + 40 and 2 of 10 at 100 + 100 for recommendation); the scenarios use one fixed seed. The
fit and held-out windows are subsamples of the same dev rows (distinct windows, overlapping rows)."""
SETTINGS_AT = datetime(2026, 11, 16, tzinfo=UTC)
SIMULATED_MARKER = "SIMULATED-REPLAY-VALUES(O03)"
REPLAY_NOTE = (
    f"{SIMULATED_MARKER}: quality, operational, minimum-label and concept-margin values are synthetic"
    " replay parameters of the O03 drift scenarios, not a person's decision; never for live monitoring"
)
COMMON_LIMITS: Mapping[str, Any] = MappingProxyType(
    {
        "quality.max_missing_rate_increase": 0.05,
        "quality.max_unknown_rate": 0.05,
        "quality.max_out_of_range_rate": 0.01,
        "quality.max_rejected_rate": 0.02,
        "operational.max_error_rate": 0.02,
        "operational.max_p95_latency_ms": 500.0,
    }
)


def _num(name: str, valid_range: tuple[float, float] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"name": name, "kind": "numeric"}
    if valid_range is not None:
        out["valid_range"] = valid_range
    return out


def _cat(
    name: str, categories: list[str] | None = None, max_unknown_rate: float | None = None
) -> dict[str, Any]:
    out: dict[str, Any] = {"name": name, "kind": "categorical"}
    if categories is not None:
        out["categories"] = categories
    if max_unknown_rate is not None:
        out["max_unknown_rate"] = max_unknown_rate
    return out


@dataclass(frozen=True)
class CaseSettings:
    case: str
    inputs: tuple[dict[str, Any], ...]
    outputs: tuple[dict[str, Any], ...]
    label: dict[str, Any] | None
    on_drift: OnDrift
    window_rows: int
    """Rows per calibration window (O02 sets `min_window_rows` to it)."""
    min_mature_labels: int
    max_degradation: float | None
    """Concept margin (metric units); None keeps it unknown (the concept signal stays inconclusive)."""
    season_column: str | None = None
    concept: dict[str, Any] | None = None
    """Replaces the O02 default concept spec when given."""
    notes: tuple[str, ...] = ()
    extra_limits: Mapping[str, Any] = field(default_factory=dict)

    def limits(self) -> dict[str, Any]:
        out = dict(COMMON_LIMITS)
        out["min_mature_labels"] = self.min_mature_labels
        if self.max_degradation is not None:
            out["concept.max_degradation"] = self.max_degradation
        out.update(self.extra_limits)
        return out


SETTINGS: Mapping[str, CaseSettings] = MappingProxyType(
    {
        "anomaly_demo": CaseSettings(
            case="anomaly_demo",
            inputs=(
                _cat("Type", ["L", "M", "H"], 0.0),
                _num("Air temperature [K]", (250.0, 350.0)),
                _num("Process temperature [K]", (250.0, 360.0)),
                _num("Rotational speed [rpm]", (0.0, 4000.0)),
                _num("Torque [Nm]", (0.0, 150.0)),
                _num("Tool wear [min]", (0.0, 400.0)),
            ),
            outputs=(_num("anomaly_score"), _cat("review_recommended", ["false", "true"], 0.0)),
            label=_cat("Machine failure", ["0", "1"], 0.0),
            on_drift="review",
            window_rows=60,
            min_mature_labels=40,
            max_degradation=0.1,
            notes=(
                "O03: plausible ranges per sensor (a torque in N*cm instead of N*m is out of range: a"
                " quality failure, not drift); the ranges are replay assumptions, not equipment specs",
            ),
        ),
        "fraud_demo": CaseSettings(
            case="fraud_demo",
            inputs=(
                _num("amount", (0.0, 1.0e6)),
                _num("cust_tx_7d"),
                _num("term_tx_1d"),
                _num("term_tx_7d"),
            ),
            outputs=(_num("fraud_score"), _cat("review_recommended", ["false", "true"], 0.0)),
            label=_cat("is_fraud", ["0", "1"], 0.0),
            on_drift="confirm_with_labels",
            window_rows=60,
            min_mature_labels=40,
            max_degradation=0.1,
            notes=(
                "O03: history counts are derived from the request's customer/terminal history lists"
                " (counts only; no history entry is kept)",
                "labels are disclosed 7 days later (F01): drift is confirmed on mature cohorts (X22)",
            ),
        ),
        "forecast_demo": CaseSettings(
            case="forecast_demo",
            inputs=(
                _cat("weekday"),
                _cat("workingday"),
                _cat("weathersit"),
                _num("temp"),
                _num("atemp"),
                _num("hum"),
                _num("windspeed"),
                _num("lag1_cnt"),
                _num("lag24_cnt"),
            ),
            outputs=(_num("prediction"), _cat("fallback", ["false", "true"], 0.0)),
            label=_num("cnt"),
            season_column="hour_of_week",
            on_drift="confirm_with_labels",
            window_rows=48,
            min_mature_labels=24,
            max_degradation=10.0,
            notes=(
                "O03: the season column is the hour of week of the target (weekday x 24 + hour: the same"
                " weekday and hour in the baseline, X21);"
                " season, yr, mnth and holiday are calendar functions of time and always differ from a"
                " past baseline, so they are not monitored as distributions",
                "weather and lagged demand are the latest history entry the request carries (lag >= 1h)",
            ),
        ),
        "recommendation_demo": CaseSettings(
            case="recommendation_demo",
            inputs=(_num("history_lines"), _cat("cold_start", ["false", "true"], 0.0)),
            outputs=(
                _cat("fallback", ["none", "unknown_customer", "no_usable_history"], 0.0),
                _num("rec_popularity"),
            ),
            label=_num("basket_popularity"),
            on_drift="review",
            window_rows=40,
            min_mature_labels=20,
            max_degradation=None,
            notes=(
                "O03: rec_popularity is the mean train-popularity percentile of the recommended items;"
                " basket_popularity is the same for a basket's items, items outside the frozen train catalog"
                " counting as the least popular (catalog drift). Item codes are never part of a window or"
                " report",
                "the ranking concept metric is not implemented by O02 (inconclusive); coverage, cold-start"
                " and fallback rates are reported per window by the scenario",
            ),
        ),
        "vision_demo": CaseSettings(
            case="vision_demo",
            inputs=(_num("brightness", (0.0, 255.0)), _num("contrast", (0.0, 128.0)), _num("orientation")),
            outputs=(_cat("label", [str(k) for k in range(10)], 0.0),),
            label=_cat("label", [str(k) for k in range(10)], 0.0),
            on_drift="confirm_with_labels",
            window_rows=20,
            min_mature_labels=10,
            max_degradation=0.1,
            notes=(
                "O03: pixel statistics per image (mean, standard deviation, log ratio of row to column"
                " profile variance); no image is kept. A frozen embedding needs pretrained weights the"
                " offline fixture does not have",
                "input drift is confirmed on a labelled audit sample before any decision",
            ),
        ),
        "nlp_demo": CaseSettings(
            case="nlp_demo",
            inputs=(
                _num("char_length"),
                _num("token_count"),
                _num("unknown_token_rate"),
                _cat("scope", ["in_scope"]),
            ),
            outputs=(_num("spam_score"), _cat("label", ["ham", "spam"], 0.0)),
            label=_cat("is_spam", ["0", "1"], 0.0),
            on_drift="review",
            window_rows=50,
            min_mature_labels=30,
            max_degradation=0.1,
            notes=(
                "O03: text statistics only (lengths, the share of tokens outside the train vocabulary,"
                " the script scope); no SMS text is kept in a window, a config or a report",
                "an out-of-scope language (letters outside the Latin script) is a quality failure",
            ),
        ),
    }
)


def settings(case: str) -> CaseSettings:
    try:
        return SETTINGS[case]
    except KeyError:
        raise ValueError(f"no O03 drift settings for case {case!r}") from None


def o03_config(case: str) -> MonitoringConfig:
    """v2: the O02 default with the fields O03 fixes (thresholds still unknown)."""
    s = settings(case)
    base = default_config(case)
    changes: dict[str, Any] = {
        "inputs": [dict(f) for f in s.inputs],
        "outputs": [dict(f) for f in s.outputs],
        "label": None if s.label is None else dict(s.label),
        "season_column": s.season_column,
        "notes": [*base.notes, *s.notes],
    }
    if s.concept is not None:
        changes["concept"] = {**(base.concept.model_dump(mode="python") if base.concept else {}), **s.concept}
    return next_version(base, **changes)


def replay_limits_config(config: MonitoringConfig) -> MonitoringConfig:
    """v3: the people-owned values filled in with the case's synthetic replay values (`limits()`), as a
    plain derived version: no `Decision`, no role, status unchanged, notes marked `SIMULATED_MARKER`."""
    data = config.model_dump(mode="python")
    touched: set[str] = set()
    for path, value in settings(config.case).limits().items():
        node: Any = data
        *parents, leaf = path.split(".")
        for part in parents:
            node = node[part]
        if not isinstance(node, dict) or leaf not in node:
            raise ValueError(f"{path}: no such config field")
        node[leaf] = value
        touched.add(parents[0] if parents else leaf)
    changes = {k: data[k] for k in sorted(touched)}
    changes["notes"] = [REPLAY_NOTE, *config.notes]
    return next_version(config, **changes)


def is_replay_config(config: MonitoringConfig) -> bool:
    """True for a config holding synthetic replay values (refuse it anywhere outside a replay)."""
    return any(n.startswith(SIMULATED_MARKER) for n in config.notes)
