"""Case specs known to the explainer (E01: anomaly; E02: fraud, forecast, recommendation, vision, nlp)."""

from __future__ import annotations

from mlops_factory.explain import anomaly
from mlops_factory.explain.cases import forecast, fraud, nlp, recommendation, vision
from mlops_factory.explain.scoring import ExplanationError
from mlops_factory.explain.specs import CaseSpec

CASE_SPECS: dict[str, CaseSpec] = {
    anomaly.CASE: anomaly.SPEC,
    fraud.CASE: fraud.SPEC,
    forecast.CASE: forecast.SPEC,
    recommendation.CASE: recommendation.SPEC,
    vision.CASE: vision.SPEC,
    nlp.CASE: nlp.SPEC,
}


def spec_for(case: str) -> CaseSpec:
    try:
        return CASE_SPECS[case]
    except KeyError:
        raise ExplanationError(
            f"no explanation units are defined for case {case!r}; known: {sorted(CASE_SPECS)}"
        ) from None
