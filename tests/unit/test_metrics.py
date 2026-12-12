"""G01: metric library for the six cases (hand-computed values; undefined is None, never 0)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, f1_score

from mlops_factory.contracts.contracts import EvaluationContract
from mlops_factory.contracts.registry import load_document
from mlops_factory.evaluation import metrics as m
from mlops_factory.interfaces.evaluation import CASE_KIND

ROOT = Path(__file__).resolve().parents[2]
CASES = ("anomaly_demo", "fraud_demo", "forecast_demo", "recommendation_demo", "vision_demo", "nlp_demo")


def _contract(case: str) -> EvaluationContract:
    doc = load_document(ROOT / "contracts" / "cases" / case / "evaluation.yaml", expect=EvaluationContract)
    assert isinstance(doc, EvaluationContract)
    return doc


def _a(*values: float) -> np.ndarray:
    return np.array(values)


def test_registry_covers_every_contract_metric() -> None:
    for case in CASES:
        contract = _contract(case)
        for spec in (contract.primary_metric, *contract.secondary_metrics):
            metric = m.get_metric(spec.name)
            assert metric.direction == spec.direction, (case, spec.name)
            assert metric.kind == CASE_KIND[case], (case, spec.name)
    with pytest.raises(m.UnknownMetricError):
        m.get_metric("pr_auc_trapezoid")


def test_metrics_match_hand_computed_values() -> None:
    # anomaly / nlp / fraud primary: average precision = sum_k (R_k - R_{k-1}) P_k
    # ranks: + - + - - +  ->  P@1=1 (R=1/3), P@3=2/3 (R=2/3), P@6=1/2 (R=1)  ->  (1 + 2/3 + 1/2) / 3
    y, s = _a(1, 0, 1, 0, 0, 1), _a(0.9, 0.8, 0.7, 0.6, 0.5, 0.4)
    assert m.compute("average_precision", y, s) == pytest.approx(13 / 18)
    # ties form one threshold: {0.9: -}, {0.5: +,-}, {0.1: +}  ->  0.5 * 1/3 + 0.5 * 1/2
    assert m.compute("average_precision", _a(0, 1, 0, 1), _a(0.9, 0.5, 0.5, 0.1)) == pytest.approx(5 / 12)
    # the same definition as sklearn's average_precision_score (not the trapezoidal PR-AUC)
    rng = np.random.default_rng(3)
    yy = (rng.random(300) < 0.2).astype(int)
    ss = np.round(rng.random(300) + 0.4 * yy, 2)  # rounding creates ties
    assert m.average_precision(yy, ss) == pytest.approx(average_precision_score(yy, ss), abs=1e-12)

    # anomaly secondary: alert rate 0.3 of 10 rows = top 3 = {+, -, +} of 3 positives
    y10 = _a(1, 0, 1, 0, 0, 1, 0, 0, 0, 0)
    s10 = _a(0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05)
    assert m.compute("recall_at_alert_rate", y10, s10, alert_rate=0.3) == pytest.approx(2 / 3)
    # 2 alerts of 5 rows; the cut falls inside a tie of 3 rows (1 positive) with 1 slot left:
    # 1 (score 0.9) + 1/3 expected  ->  (4/3) / 3 positives
    assert m.compute(
        "recall_at_alert_rate", _a(1, 1, 0, 0, 1), _a(0.9, 0.5, 0.5, 0.5, 0.1), alert_rate=0.4
    ) == pytest.approx(4 / 9)

    # fraud secondary: day 0 = (0.9 +), (0.8 -), (0.3 +); day 1 = (0.7 -), (0.6 +), (0.2 +); 4 positives
    truth = np.array([[1, 0], [0, 0], [1, 0], [0, 1], [1, 1], [1, 1]])
    scores = _a(0.9, 0.8, 0.3, 0.7, 0.6, 0.2)
    assert m.compute("recall_at_daily_review_cap", truth, scores, review_cap=1) == pytest.approx(1 / 4)
    assert m.compute("recall_at_daily_review_cap", truth, scores, review_cap=2) == pytest.approx(2 / 4)
    # a global top-2 would review 0.9 and 0.8 only: the cap is per day, not pooled
    assert m.compute("recall_at_daily_review_cap", truth, scores, review_cap=3) == pytest.approx(4 / 4)

    # forecast: errors 2, 1, 0, 4
    target, pred = _a(10, 0, 5, 3), _a(8, 1, 5, 7)
    assert m.compute("mae", target, pred) == pytest.approx(7 / 4)
    assert m.compute("rmse", target, pred) == pytest.approx(2.29128784747792)  # sqrt(21 / 4)

    # recommendation: subject 1 rel {a,b,e} top [a,c,b]; subject 2 rel {d} top [c,d]; 3 rel {x} top [a,b]
    rel = m.as_ranking_array([["a", "b", "e"], ["d"], ["x"]])
    top = m.as_ranking_array([["a", "c", "b"], ["c", "d"], ["a", "b"]])
    assert m.compute("recall_at_10", rel, top) == pytest.approx((2 / 3 + 1 + 0) / 3)
    # DCG1 = 1 + 1/log2(4) = 1.5, IDCG1 = 1 + 1/log2(3) + 1/log2(4) = 2.1309297535714575
    # DCG2 = 1/log2(3) = 0.6309297535714575, IDCG2 = 1
    assert m.compute("ndcg_at_10", rel, top) == pytest.approx((0.7039180890341347 + 0.6309297535714575) / 3)
    assert m.compute("catalog_coverage", rel, top, catalog_size=8) == pytest.approx(4 / 8)  # {a,b,c,d}
    # only the first 10 distinct items count; a duplicate counts once
    late = m.as_ranking_array([["i0", "i0", "i1", "i2", "i3", "i4", "i5", "i6", "i7", "i8", "i9", "z"]])
    assert m.compute("recall_at_10", m.as_ranking_array([["z"]]), late) == 0.0
    assert m.compute("catalog_coverage", m.as_ranking_array([["z"]]), late, catalog_size=20) == pytest.approx(
        0.5
    )

    # vision: class 0 TP1 FP1 FN1 -> 1/2; class 1 TP2 FP1 FN0 -> 4/5; class 2 TP1 FP0 FN1 -> 2/3
    yt, yp = np.array([0, 0, 1, 1, 2, 2]), np.array([0, 1, 1, 1, 2, 0])
    assert m.compute("macro_f1", yt, yp) == pytest.approx((1 / 2 + 4 / 5 + 2 / 3) / 3)
    assert m.compute("macro_f1", yt, yp) == pytest.approx(f1_score(yt, yp, average="macro"))
    assert m.compute("accuracy", yt, yp) == pytest.approx(4 / 6)

    # nlp secondary: 2 of 4 ham rows have score >= 0.5
    yh, sh = _a(0, 0, 0, 0, 1, 1), _a(0.1, 0.6, 0.7, 0.2, 0.9, 0.4)
    assert m.compute("ham_false_positive_rate", yh, sh, threshold=0.5) == pytest.approx(0.5)


def test_undefined_metrics_are_none() -> None:
    empty = np.array([], dtype=float)
    # binary: a single class or no rows
    for y in (_a(0, 0, 0), _a(1, 1, 1), empty):
        assert m.average_precision(y, np.linspace(0, 1, len(y))) is None
    assert m.recall_at_alert_rate(_a(0, 0, 0, 0), _a(0.4, 0.3, 0.2, 0.1), alert_rate=0.5) is None
    assert m.recall_at_daily_review_cap(np.array([[0, 0], [0, 1]]), _a(0.2, 0.1), review_cap=1) is None
    assert m.ham_false_positive_rate(_a(1, 1), _a(0.9, 0.1), threshold=0.5) is None
    # non-finite predictions make the metric undefined (not a number to compare)
    assert m.average_precision(_a(0, 1, 0, 1), _a(0.1, np.nan, 0.3, 0.4)) is None
    assert m.mae(_a(1, 2), _a(1, np.inf)) is None
    assert m.mae(empty, empty) is None and m.rmse(empty, empty) is None
    # ranking: no subject with relevant items, or no subjects
    no_rel = m.as_ranking_array([[], []])
    some = m.as_ranking_array([["a"], ["b"]])
    assert m.recall_at_10(no_rel, some) is None and m.ndcg_at_10(no_rel, some) is None
    assert m.recall_at_10(m.as_ranking_array([]), m.as_ranking_array([])) is None
    assert m.catalog_coverage(m.as_ranking_array([]), m.as_ranking_array([]), catalog_size=5) is None
    # multiclass: a declared class without true rows, a single class, no rows
    assert m.macro_f1(np.array([0, 1, 0, 1]), np.array([0, 1, 2, 1]), n_classes=3) is None
    assert m.macro_f1(np.array([1, 1, 1]), np.array([1, 0, 1])) is None
    assert m.macro_f1(np.array([], dtype=int), np.array([], dtype=int)) is None
    assert m.accuracy(np.array([], dtype=int), np.array([], dtype=int)) is None

    # a legitimately bad result is 0.0, not None: the distinction is kept
    assert m.recall_at_alert_rate(_a(0, 0, 1), _a(0.9, 0.8, 0.1), alert_rate=0.34) == 0.0
    assert m.recall_at_10(m.as_ranking_array([["x"]]), m.as_ranking_array([["a"]])) == 0.0
    assert m.ham_false_positive_rate(_a(0, 0, 1), _a(0.1, 0.2, 0.9), threshold=0.5) == 0.0

    # misuse is an error, not an undefined value
    with pytest.raises(m.MetricParamError):
        m.recall_at_alert_rate(_a(0, 1), _a(0.1, 0.9))  # missing alert_rate
    with pytest.raises(m.MetricParamError):
        m.average_precision(_a(0, 1), _a(0.1, 0.9), alert_rate=0.1)  # unknown parameter
    with pytest.raises(m.MetricParamError):
        m.average_precision(_a(0, 1, 2), _a(0.1, 0.9, 0.5))  # not binary labels
    with pytest.raises(m.MetricParamError):
        m.mae(_a(1, 2, 3), _a(1, 2))  # misaligned rows
    with pytest.raises(m.MetricParamError):
        m.recall_at_daily_review_cap(_a(0, 1), _a(0.1, 0.9), review_cap=1)  # day ids missing


def test_recall_at_alert_rate_uses_the_frozen_threshold() -> None:
    """Review fix: with the dev-chosen threshold the cut is not re-picked on the evaluated rows."""
    y10 = _a(1, 0, 1, 0, 0, 1, 0, 0, 0, 0)
    s10 = _a(0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05)
    # dev exploration (no threshold): top floor(0.3 * 10) = 3 rows hold 2 of the 3 positives
    assert m.recall_at_alert_rate(y10, s10, alert_rate=0.3) == pytest.approx(2 / 3)
    # frozen cut 0.35 alerts 0.9 .. 0.4 (6 rows) and catches all 3 positives; the cap does not move it
    assert m.recall_at_alert_rate(y10, s10, alert_rate=0.3, threshold=0.35) == pytest.approx(3 / 3)
    assert m.observed_alert_rate(s10, 0.35) == pytest.approx(6 / 10)  # above the 0.3 cap, reported
    # frozen cut 0.75 alerts 0.9 and 0.8: 1 of 3
    assert m.recall_at_alert_rate(y10, s10, alert_rate=0.3, threshold=0.75) == pytest.approx(1 / 3)
    assert m.observed_alert_rate(s10, 0.75) == pytest.approx(2 / 10)
    # score == threshold is alerted (>=, as the predictor's review_recommended)
    assert m.recall_at_alert_rate(y10, s10, alert_rate=0.3, threshold=0.7) == pytest.approx(2 / 3)
    assert m.observed_alert_rate(s10, 0.7) == pytest.approx(3 / 10)
    # on shifted scores the frozen cut alerts nothing, while top-k would re-pick a cut
    assert m.recall_at_alert_rate(y10, s10 - 0.5, alert_rate=0.3, threshold=0.75) == 0.0
    assert m.recall_at_alert_rate(y10, s10 - 0.5, alert_rate=0.3) == pytest.approx(2 / 3)
    assert m.observed_alert_rate(np.array([], dtype=float), 0.5) is None
    assert m.observed_alert_rate(_a(0.1, np.nan), 0.5) is None
    with pytest.raises(m.MetricParamError):
        m.recall_at_alert_rate(y10, s10, alert_rate=0.3, threshold=float("nan"))


def test_labels_parameters_and_coverage_are_validated() -> None:
    """Review fixes: no silent casts of class labels, finite parameters, coverage never above 1."""
    # NaN class labels are undefined, not class 0 (a cast would have made them 0 / INT64_MIN)
    assert m.macro_f1(np.array([0, 1, 0, 1]), np.array([0, 1, np.nan, 1])) is None
    assert m.accuracy(np.array([0, 1, 0, 1]), np.array([0, 1, np.nan, 1])) is None
    assert m.macro_f1(np.array([0, 1, np.nan, 1]), np.array([0, 1, 0, 1])) is None  # missing true label
    assert m.average_precision(_a(0, 1, np.nan, 1), _a(0.1, 0.9, 0.5, 0.7)) is None
    # whole-number floats are labels; fractional values are an error (0.9 would have become 0)
    assert m.accuracy(np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 1.0])) == pytest.approx(2 / 3)
    with pytest.raises(m.MetricParamError):
        m.macro_f1(np.array([0, 1, 0, 1]), np.array([0.9, 1.9, 0.0, 1.0]))
    with pytest.raises(m.MetricParamError):
        m.accuracy(np.array([0, 1]), np.array(["a", "b"]))
    # parameters must be finite numbers
    truth = np.array([[1, 0], [0, 0]])
    for cap in (float("nan"), float("inf")):
        with pytest.raises(m.MetricParamError):
            m.recall_at_daily_review_cap(truth, _a(0.1, 0.2), review_cap=cap)
    with pytest.raises(m.MetricParamError):
        m.macro_f1(np.array([0, 1]), np.array([0, 1]), n_classes=float("nan"))
    with pytest.raises(m.MetricParamError):
        m.ham_false_positive_rate(_a(0, 1), _a(0.1, 0.9), threshold=float("inf"))
    # 10 distinct recommended items cannot be a share of a 2-item catalog
    ten = m.as_ranking_array([[f"x{i}" for i in range(10)]])
    with pytest.raises(m.MetricParamError):
        m.catalog_coverage(m.as_ranking_array([["a"]]), ten, catalog_size=2)
    assert m.catalog_coverage(m.as_ranking_array([["a"]]), ten, catalog_size=10) == 1.0
