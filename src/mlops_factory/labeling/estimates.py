"""Quality estimates from review labels (F02, X14): only the random-audit sample estimates the
population; selected samples are described, never generalised.

Population: the frames of the case's `random_audit` requests, i.e. the recorded `ok` predictions
with a referenceable input that the requests named, whatever their labels or review outcomes
(each prediction belongs to at most one audit frame, `store.already_sampled`). Each frame is a
Poisson sample with a known inclusion probability `pi`; the sampled items are the audit selections.

For each sampled item that a reviewer resolved (state `labelled` or `confirmed`) the item metric
`y` (`signals.METRICS`, e.g. whether the model's decision matches the human label) is computed from
the recorded model output and the prediction's current label (F01's label thread). Then

- the Hajek (ratio) estimator `sum(w y) / sum(w)` with `w = 1/pi` adjusted for non-response per
  frame (`hajek`: the resolved items of a frame carry the weight of its unresolved ones);
- its linearised variance under Poisson sampling `sum((w^2 - w) (y - est)^2) / sum(w)^2`
  (reported); the 95% interval of a share is the Wilson score interval at the Kish effective
  sample size `sum(w)^2 / sum(w^2)` (a Wald interval collapses when every sampled item agrees), of
  the absolute error the normal interval of the linearised variance;
- a frame without any resolved item is excluded and reported (frames, predictions, share): the
  estimate covers the other frames only and says so, and it is `inconclusive` when the excluded
  share is above `max_excluded_share` (one small unresolvable frame never blocks it for good);
- `estimated` only with at least `min_estimate_labels` resolved items and a response rate of at
  least `min_response_rate` among the sampled ones; otherwise `inconclusive` with no value.
  Unresolved sampled items (open, held, disputed, rejected) are non-response; the estimate assumes
  they are missing at random within their frame, which the response-rate floor only bounds.

Items selected for `uncertainty` or `high_risk` enter the population estimate only through their
own audit selection (an item can be in several kinds). The unweighted mean of each selected kind
is reported under `selected_samples` with `representative: false`, and withheld below
`min_estimate_labels` items (a mean of a few items would disclose single judgements). Labels are
never returned: values, counts and probabilities only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from mlops_factory.feedback.rules import LabelRule

from . import signals
from .store import ReviewStore

Z95 = 1.959963984540054
SHARE_METRICS = ("decision_accuracy", "accuracy", "recall_at_k")
RESOLVED = ("labelled", "confirmed")


@dataclass(frozen=True)
class Unit:
    """One sampled audit item: its frame (the audit request), inclusion probability and metric
    value (None: not resolved, i.e. non-response)."""

    frame: str
    probability: float
    value: float | None


def _wilson(p: float, n: float) -> tuple[float, float]:
    """The 95% Wilson score interval of a share `p` observed on `n` (effective) items."""
    z2 = Z95**2
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = (Z95 / (1 + z2 / n)) * math.sqrt(max(p * (1 - p) / n + z2 / (4 * n * n), 0.0))
    return max(0.0, centre - half), min(1.0, centre + half)


def hajek(
    units: list[Unit],
    *,
    share: bool,
    frame_sizes: dict[str, int] | None = None,
    max_excluded_share: float = 1.0,
) -> dict[str, Any]:
    """The response-adjusted Hajek estimate over the frames that have respondents.

    Within each frame (a Poisson sample) the resolved units stand for the frame's non-responding
    ones: their weight `1/pi` is multiplied by `sum(1/pi) over the sampled / sum(1/pi) over the
    resolved` of that frame (a weighting-class adjustment). That is the stated assumption: within a
    frame, non-response is at random.

    A frame without any resolved unit (none sampled, or every sampled one unresolved) has nothing to
    stand for it: it is *excluded* and reported (frames, predictions, share of the predictions of all
    frames; `frame_sizes` gives each frame's N, else its Horvitz-Thompson size `sum(1/pi)`). The
    estimate then covers the other frames only and says so; an excluded share above
    `max_excluded_share` (or no covered frame) gives no estimate (`problems`)."""
    frames: dict[str, list[Unit]] = {f: [] for f in (frame_sizes or {})}
    for u in units:
        frames.setdefault(u.frame, []).append(u)
    sizes = {
        f: float((frame_sizes or {}).get(f, sum(1.0 / u.probability for u in us))) for f, us in frames.items()
    }
    total = sum(sizes.values())
    excluded = sorted(
        f for f, us in frames.items() if sizes[f] > 0 and not any(u.value is not None for u in us)
    )
    covered = [f for f, us in frames.items() if any(u.value is not None for u in us)]
    excluded_n = sum(sizes[f] for f in excluded)
    excluded_share = (excluded_n / total) if total else 0.0
    coverage: dict[str, Any] = {
        "covered": {"frames": len(covered), "predictions": sum(sizes[f] for f in covered)},
        "excluded": {
            "frames": len(excluded),
            "predictions": excluded_n,
            "share": excluded_share,
            "requests": excluded[:20],
            "why": "no resolved audit item stands for these frames: the estimate does not cover them",
        },
    }
    problems = []
    if not covered:
        problems.append("no audit request has a resolved sampled item")
    elif excluded_share > max_excluded_share:
        problems.append(
            f"{excluded_share:.3f} of the audited predictions are in frames without a resolved item "
            f"(above {max_excluded_share:g}): the estimate would not cover them"
        )
    if problems:
        return {"problems": problems, "coverage": coverage}
    frames = {f: frames[f] for f in covered}
    weighted: list[tuple[float, float]] = []
    for us in frames.values():
        sampled = sum(1.0 / u.probability for u in us)
        resolved = sum(1.0 / u.probability for u in us if u.value is not None)
        factor = sampled / resolved
        weighted += [((1.0 / u.probability) * factor, u.value) for u in us if u.value is not None]
    sw = sum(w for w, _ in weighted)
    est = sum(w * y for w, y in weighted) / sw
    # linearised variance with the adjusted inclusion probability pi* = 1 / w
    var = sum(max(w * w - w, 0.0) * (y - est) ** 2 for w, y in weighted) / sw**2
    n_eff = sw**2 / sum(w * w for w, _ in weighted)
    if share:
        # a Wald interval collapses when every sampled item agrees; the Wilson score interval at the
        # Kish effective sample size does not, and it never leaves [0, 1]
        low, high = _wilson(est, n_eff)
        interval = "Wilson score at the Kish effective sample size"
    else:
        half = Z95 * math.sqrt(max(var, 0.0))
        low, high = max(0.0, est - half), est + half
        interval = "normal (linearised variance)"
    return {
        "problems": [],
        "coverage": coverage,
        "value": est,
        "ci95": [low, high],
        "interval": interval,
        "effective_sample_size": n_eff,
        "linearised_variance": var,
        "weights_sum": sw,
    }


def _label_of(store: ReviewStore, prediction_id: str) -> Any:
    thread = store.ledger.thread(prediction_id)
    return thread.head.label if thread.status == "labelled" and thread.head is not None else None


def estimate(store: ReviewStore, case: str) -> dict[str, Any]:
    """The case's population estimate from the audit sample and the description of selected samples
    (RuleUnavailable when the case has no label rule)."""
    rule: LabelRule = store.ledger.rule(case)
    metric, meaning = signals.METRICS[case]
    audits = store.requests(case, "random_audit")
    frame_size = sum(int(r["n_frame"]) for r in audits)
    units: list[Unit] = []
    selected: dict[str, list[float]] = {"uncertainty": [], "high_risk": []}
    for item in store.items(case):
        y: float | None = None
        if item.state in RESOLVED:
            pred = store.ledger.prediction(item.prediction_id)
            label = _label_of(store, item.prediction_id)
            if pred is not None and pred.output is not None and label is not None:
                y = signals.item_value(case, pred.output, label, rule)
        sel = item.selection("random_audit")
        if sel is not None:
            units.append(Unit(sel.request_id, sel.probability, y))
        if y is not None:
            for kind in item.kinds:
                if kind in selected:
                    selected[kind].append(y)
    n_sampled = len(units)
    n_resolved = sum(1 for u in units if u.value is not None)
    response = n_resolved / n_sampled if n_sampled else 0.0
    design = store.design
    reasons: list[str] = []
    if not audits:
        reasons.append(
            "no random_audit request for this case: selected samples cannot estimate the population"
        )
    if n_resolved < design.min_estimate_labels:
        reasons.append(
            f"{n_resolved} resolved audit item(s); at least {design.min_estimate_labels} are needed"
        )
    if n_sampled and response < design.min_response_rate:
        reasons.append(
            f"response rate {response:.3f} of the audit sample is below {design.min_response_rate:g}"
        )
    sizes = {r["request_id"]: int(r["n_frame"]) for r in audits if int(r["n_frame"]) > 0}
    computed = hajek(
        units,
        share=metric in SHARE_METRICS,
        frame_sizes=sizes,
        max_excluded_share=design.max_excluded_share,
    )
    if not reasons:
        reasons += computed["problems"]
    population: dict[str, Any] = {
        "metric": metric,
        "meaning": meaning,
        "source": "random_audit only (inverse-probability weighted, response-adjusted per frame, Hajek)",
        "audit_requests": len(audits),
        "frame_size": frame_size,
        "sampled": n_sampled,
        "resolved": n_resolved,
        "nonresponse": n_sampled - n_resolved,
        "response_rate": round(response, 6),
        "status": "inconclusive" if reasons else "estimated",
        "coverage": computed.get("coverage"),
        "value": None,
        "ci95": None,
        "reasons": reasons,
    }
    if not reasons:
        population |= {k: v for k, v in computed.items() if k not in ("problems", "coverage")}
        population["assumption"] = "unresolved sampled items are missing at random within their frame"
        population["covers"] = (
            "the predictions of the covered audit frames only; the excluded frames are not covered "
            "by this estimate"
        )
    minimum = design.min_estimate_labels
    return {
        "case": case,
        "population_estimate": population,
        "selected_samples": {
            kind: {
                "resolved": len(values),
                # withheld below the minimum: a mean of a few items would disclose single judgements
                "unweighted_mean": (sum(values) / len(values)) if len(values) >= minimum else None,
                "withheld": 0 < len(values) < minimum,
                "representative": False,
                "note": f"{kind} items are a selected sample: not an estimate of the population",
            }
            for kind, values in selected.items()
        },
        "design": design.version,
    }
