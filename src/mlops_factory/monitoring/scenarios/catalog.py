"""The expected-diagnosis table of the O03 drift scenarios.

One row per scenario and monitored candidate (`model`: the case's frozen `baseline` model, or the
trained `comparison` model where it was run): the case, the kind (`control` dev rows unchanged,
`synthesized` a change that also occurs without anyone injecting it, synthesized for the replay,
`injected` a fault or shift injected on purpose), the expected diagnosis of each step
(`diagnosis.DIAGNOSES`), and the fields the drift must be attributed to (per signal, in the first
detecting step) or must not be (in any step). Every scenario result is `simulated`.

`basis` says where a row's expectation comes from: `design` (the outcome the design table of
12-drift-detection prescribes, e.g. a unit error is quarantined) or `observed` (an outcome the design
leaves open, such as whether an audit sample shows a degradation, recorded after an exploratory run of
the scenario; such a row is a regression check, not an independent prediction). L02 (operations loop)
can read the same table to replay the scenarios against its own rules.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from .diagnosis import Diagnosis


@dataclass(frozen=True)
class Expected:
    scenario: str
    case: str
    kind: str
    steps: tuple[Diagnosis, ...]
    model: str = "baseline"
    """`baseline` (the case's frozen baseline model) or `comparison` (its trained comparison model)."""
    basis: str = "design"
    drift_in: Mapping[str, frozenset[str]] = field(default_factory=dict)
    """Signal -> field keys that must be among the drifting fields of the first detecting step."""
    not_drift_in: Mapping[str, frozenset[str]] = field(default_factory=dict)
    """Signal -> field keys that must not drift in any step."""
    quality_failed: frozenset[str] = frozenset()
    """Input keys that must fail the quality check (quarantine steps)."""
    x: tuple[str, ...] = ()
    """Failure scenarios (docs/dev/plan/failure-scenarios.md) the row exercises."""

    @property
    def final(self) -> Diagnosis:
        return self.steps[-1]


def _f(*keys: str) -> frozenset[str]:
    return frozenset(keys)


_ROWS: tuple[Expected, ...] = (
    # anomaly (on_drift: review; labels 1 day later)
    Expected("anomaly-no-drift", "anomaly_demo", "control", ("keep_monitoring", "keep_monitoring")),
    Expected(
        "anomaly-type-mix",
        "anomaly_demo",
        "synthesized",
        ("review", "review"),
        drift_in={"input": _f("type")},
    ),
    Expected(
        "anomaly-calibration-offset",
        "anomaly_demo",
        "injected",
        ("review", "review", "review"),
        basis="observed",
        drift_in={"input": _f("process_temperature_k")},
        not_drift_in={"input": _f("torque_nm", "type"), "concept": _f("average_precision")},
    ),
    Expected(
        "anomaly-torque-unit-error",
        "anomaly_demo",
        "injected",
        ("quarantine", "quarantine"),
        quality_failed=_f("torque_nm"),
        x=("X13",),
    ),
    # fraud (on_drift: confirm_with_labels; labels 7 days later), both frozen models
    *(
        Expected("fraud-no-drift", "fraud_demo", "control", ("keep_monitoring", "keep_monitoring"), model=m)
        for m in ("baseline", "comparison")
    ),
    *(
        Expected(
            "fraud-volume-growth",
            "fraud_demo",
            "synthesized",
            ("wait", "wait", "review"),
            model=m,
            basis="observed",
            drift_in={"input": _f("term_tx_7d")},
            not_drift_in={"concept": _f("average_precision")},
            x=("X22",),
        )
        for m in ("baseline", "comparison")
    ),
    Expected(
        "fraud-new-pattern",
        "fraud_demo",
        "injected",
        ("wait", "wait", "improvement_case"),
        basis="observed",
        drift_in={"input": _f("term_tx_7d")},
        x=("X22",),
    ),
    Expected(
        "fraud-new-pattern",
        "fraud_demo",
        "injected",
        ("wait", "wait", "review"),
        model="comparison",
        basis="observed",
        drift_in={"input": _f("term_tx_7d")},
        not_drift_in={"concept": _f("average_precision")},
        x=("X22",),
    ),
    # forecast (on_drift: confirm_with_labels; labels 1 hour later)
    Expected(
        "forecast-daily-season",
        "forecast_demo",
        "synthesized",
        ("keep_monitoring", "keep_monitoring"),
        x=("X21",),
    ),
    Expected(
        "forecast-weather-sensor-outage",
        "forecast_demo",
        "injected",
        ("quarantine", "quarantine"),
        quality_failed=_f("weathersit", "temp", "atemp", "hum", "windspeed"),
        x=("X13",),
    ),
    Expected(
        "forecast-demand-level-shift",
        "forecast_demo",
        "injected",
        ("improvement_case", "improvement_case"),
        drift_in={"input": _f("lag1_cnt"), "concept": _f("mae")},
    ),
    # recommendation (on_drift: review; the basket is the label at the purchase)
    Expected(
        "recommendation-no-drift", "recommendation_demo", "control", ("keep_monitoring", "keep_monitoring")
    ),
    Expected(
        "recommendation-year-end",
        "recommendation_demo",
        "synthesized",
        ("review", "review"),
        drift_in={"label_prior": _f("basket_popularity")},
    ),
    Expected(
        "recommendation-stock-out",
        "recommendation_demo",
        "injected",
        ("review", "review"),
        drift_in={"label_prior": _f("basket_popularity")},
    ),
    Expected(
        "recommendation-new-customer-surge",
        "recommendation_demo",
        "injected",
        ("review", "review"),
        drift_in={"input": _f("cold_start"), "prediction": _f("fallback")},
    ),
    # vision (on_drift: confirm_with_labels on a labelled audit sample, labels 2 hours later)
    Expected(
        "vision-no-drift", "vision_demo", "control", ("keep_monitoring", "keep_monitoring", "keep_monitoring")
    ),
    Expected(
        "vision-brightness",
        "vision_demo",
        "injected",
        ("wait", "wait", "review"),
        basis="observed",
        drift_in={"input": _f("brightness")},
        not_drift_in={"concept": _f("macro_f1")},
    ),
    Expected(
        "vision-contrast",
        "vision_demo",
        "injected",
        ("wait", "wait", "review"),
        basis="observed",
        drift_in={"input": _f("contrast")},
        not_drift_in={"input": _f("brightness"), "concept": _f("macro_f1")},
    ),
    Expected(
        "vision-rotation",
        "vision_demo",
        "injected",
        ("wait", "wait", "improvement_case"),
        basis="observed",
        drift_in={"input": _f("orientation")},
        not_drift_in={"input": _f("brightness", "contrast")},
    ),
    Expected(
        "vision-class-prior",
        "vision_demo",
        "injected",
        ("wait", "wait", "review"),
        basis="observed",
        drift_in={"prediction": _f("label")},
        not_drift_in={"concept": _f("macro_f1")},
    ),
    # nlp (on_drift: review; labels 6 hours later)
    Expected("nlp-no-drift", "nlp_demo", "control", ("keep_monitoring", "keep_monitoring")),
    Expected(
        "nlp-new-scam-vocabulary",
        "nlp_demo",
        "injected",
        ("review", "review", "review"),
        basis="observed",
        drift_in={"input": _f("unknown_token_rate")},
        not_drift_in={"input": _f("char_length", "token_count")},
    ),
    Expected(
        "nlp-message-length",
        "nlp_demo",
        "injected",
        ("review", "review"),
        drift_in={"input": _f("char_length")},
        not_drift_in={"input": _f("unknown_token_rate")},
    ),
    Expected(
        "nlp-out-of-scope-language",
        "nlp_demo",
        "injected",
        ("quarantine", "quarantine"),
        quality_failed=_f("scope"),
        x=("X13",),
    ),
)

EXPECTED: Mapping[tuple[str, str], Expected] = MappingProxyType({(e.scenario, e.model): e for e in _ROWS})
KINDS = ("control", "synthesized", "injected")


def expected(scenario: str, model: str = "baseline") -> Expected:
    return EXPECTED[(scenario, model)]


def for_case(case: str, model: str = "baseline") -> list[Expected]:
    return [e for e in _ROWS if e.case == case and e.model == model]


def table() -> list[dict[str, object]]:
    """The table as plain data (for documents, evidence and L02)."""
    return [
        {
            "scenario": e.scenario,
            "case": e.case,
            "model": e.model,
            "kind": e.kind,
            "basis": e.basis,
            "steps": list(e.steps),
            "final": e.final,
            "drift_in": {k: sorted(v) for k, v in e.drift_in.items()},
            "not_drift_in": {k: sorted(v) for k, v in e.not_drift_in.items()},
            "quality_failed": sorted(e.quality_failed),
            "x": list(e.x),
        }
        for e in _ROWS
    ]
