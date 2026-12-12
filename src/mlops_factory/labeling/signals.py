"""Per-case selection signals from a recorded model output, the model's own label, and the per-item
metric of the estimates (F02).

The output fields are the cases' fixed output schemas (`interfaces.cases`, anomaly's predictor). A
signal reads only the recorded output, never the input or a label.

- anomaly / fraud / nlp: uncertainty margin `abs(score - threshold)`; risk: the model's positive
  decision (`review_recommended`, or `label == "spam"`: the message would be filtered); the model
  label is that decision; item metric: decision accuracy.
- vision: margin between the top two class probabilities; risk: top-1 probability below the
  design's confidence; model label `label`; item metric: accuracy.
- forecast: margin 0 when the seasonal-naive fallback was used, otherwise no signal; risk: the
  highest predicted demand of the request (ranked); no model label; item metric: absolute error.
- recommendation: margin 0 for a fallback list, else the relative spread of the item scores; risk:
  a generic fallback list; no model label; item metric: recall of the human basket in the list.

The rules are this implementation's fixed design (`QueueDesign.version`), not a user's decision.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from mlops_factory.feedback.rules import STOCK_CODE, InvalidLabel, LabelRule


@dataclass(frozen=True)
class Risk:
    flagged: bool | None  # None: ranked by `score` within the request (forecast)
    score: float
    rule: str


METRICS: dict[str, tuple[str, str]] = {
    "anomaly_demo": ("decision_accuracy", "share of predictions whose failure flag matches the human label"),
    "fraud_demo": (
        "decision_accuracy",
        "share of predictions whose review recommendation matches the human label",
    ),
    "nlp_demo": ("decision_accuracy", "share of messages whose spam/ham label matches the human label"),
    "vision_demo": ("accuracy", "share of images whose predicted class matches the human label"),
    "forecast_demo": (
        "absolute_error",
        "mean absolute error of the predicted hourly demand against the human count",
    ),
    "recommendation_demo": (
        "recall_at_k",
        "mean share of the human basket's items that are in the recommended list",
    ),
}
UNCERTAINTY_RULES: dict[str, str] = {
    "anomaly_demo": "margin |anomaly_score - threshold|",
    "fraud_demo": "margin |fraud_score - threshold|",
    "nlp_demo": "margin |spam_score - threshold|",
    "vision_demo": "margin between the top two class probabilities",
    "forecast_demo": "the seasonal-naive fallback was used (lags missing)",
    "recommendation_demo": "fallback list, else the relative spread of the item scores",
}


def _num(out: dict[str, Any], key: str) -> float | None:
    value = out.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return float(value)


def uncertainty(case: str, out: dict[str, Any]) -> float | None:
    """The case's margin (>= 0, smaller = less certain), or None when the output has no signal."""
    if case in ("anomaly_demo", "fraud_demo", "nlp_demo"):
        score_key = {"anomaly_demo": "anomaly_score", "fraud_demo": "fraud_score", "nlp_demo": "spam_score"}[
            case
        ]
        s, t = _num(out, score_key), _num(out, "threshold")
        return None if s is None or t is None else abs(s - t)
    if case == "vision_demo":
        probs = sorted((p for k in range(10) if (p := _num(out, f"score_{k}")) is not None), reverse=True)
        return probs[0] - probs[1] if len(probs) == 10 else None
    if case == "forecast_demo":
        return 0.0 if out.get("fallback") is True else None
    if case == "recommendation_demo":
        if out.get("fallback") not in (None, "none"):
            return 0.0
        scores = out.get("scores")
        if not isinstance(scores, list) or len(scores) < 2:
            return None
        first, last = scores[0], scores[-1]
        if not all(isinstance(x, int | float) and math.isfinite(x) for x in (first, last)):
            return None
        return abs(float(first) - float(last)) / max(abs(float(first)), 1e-12)
    return None


def risk(case: str, out: dict[str, Any], *, vision_confidence: float) -> Risk | None:
    """The case's risk rule on one output (None: the output does not have the fields)."""
    if case in ("anomaly_demo", "fraud_demo"):
        flag = out.get("review_recommended")
        score = _num(out, "anomaly_score" if case == "anomaly_demo" else "fraud_score")
        if not isinstance(flag, bool) or score is None:
            return None
        what = "a machine failure" if case == "anomaly_demo" else "a fraud review"
        return Risk(flag, score, f"the model recommends {what} (score >= its frozen threshold)")
    if case == "nlp_demo":
        score = _num(out, "spam_score")
        if out.get("label") not in ("spam", "ham") or score is None:
            return None
        return Risk(out["label"] == "spam", score, "the model labels the message spam (it would be filtered)")
    if case == "vision_demo":
        probs = [p for k in range(10) if (p := _num(out, f"score_{k}")) is not None]
        if len(probs) != 10:
            return None
        top = max(probs)
        return Risk(top < vision_confidence, 1.0 - top, f"top class probability below {vision_confidence:g}")
    if case == "forecast_demo":
        pred = _num(out, "prediction")
        if pred is None:
            return None
        return Risk(None, pred, "peak demand: among the highest predicted hourly demand of the request")
    if case == "recommendation_demo":
        fb = out.get("fallback")
        if not isinstance(fb, str):
            return None
        return Risk(fb != "none", 1.0 if fb != "none" else 0.0, "a generic fallback list (no usable history)")
    return None


def model_label(case: str, out: dict[str, Any]) -> Any:
    """The model's own decision in the label's stored form (None when it is not a label)."""
    if case in ("anomaly_demo", "fraud_demo"):
        flag = out.get("review_recommended")
        return int(flag) if isinstance(flag, bool) else None
    if case == "nlp_demo":
        return out.get("label") if out.get("label") in ("spam", "ham") else None
    if case == "vision_demo":
        value = out.get("label")
        return value if isinstance(value, int) and not isinstance(value, bool) else None
    return None


def item_value(case: str, out: dict[str, Any], label: Any, rule: LabelRule) -> float | None:
    """The per-item metric of the estimates (`METRICS`) from the output and a stored label."""
    if label is None:
        return None
    if case in ("anomaly_demo", "fraud_demo", "nlp_demo", "vision_demo"):
        mine = model_label(case, out)
        return None if mine is None else float(mine == label)
    if case == "forecast_demo":
        pred = _num(out, "prediction")
        return None if pred is None or not isinstance(label, int) else abs(pred - float(label))
    if case == "recommendation_demo":
        basket = rule.decode(label)
        items = out.get("items")
        if not isinstance(basket, list) or not basket or not isinstance(items, list):
            return None
        return len(set(map(str, basket)) & set(map(str, items))) / len(set(map(str, basket)))
    return None


_SEP = re.compile(r"[,\r\n]+")  # stock codes may contain spaces


def parse_form_label(rule: LabelRule, text: object) -> Any:
    """A label typed into the review form, in the wire form F01 accepts (InvalidLabel otherwise; the
    message names the expected form, never the value)."""
    bad = InvalidLabel(f"the label is not a valid {rule.case} label (expected {rule.expected()})")
    if not isinstance(text, str) or not text.strip() or len(text) > 40_000:
        raise bad
    value = text.strip()
    if rule.kind == "basket":
        codes = [c.strip() for c in _SEP.split(value) if c.strip()]
        if not codes or not all(STOCK_CODE.fullmatch(c) for c in codes):
            raise bad
        return codes
    if rule.kind in ("binary", "class", "count"):
        if not re.fullmatch(r"[0-9]{1,6}", value):
            raise bad
        return int(value)
    return value
