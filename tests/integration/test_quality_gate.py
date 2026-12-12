"""G01: quality gate on dev predictions and dev-only threshold proposals (synthetic arrays)."""

from __future__ import annotations

import copy
import dataclasses
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from mlops_factory.contracts.contracts import EvaluationContract
from mlops_factory.contracts.registry import load_document
from mlops_factory.evaluation.gate import GateError, GateInputs, evaluate_gate
from mlops_factory.evaluation.metrics import MetricParamError, as_ranking_array
from mlops_factory.evaluation.thresholds import (
    ThresholdInputRefused,
    check_dev_source,
    dev_row_ids_from_assignment,
    propose_thresholds,
    read_dev_predictions,
    write_threshold_draft,
)
from mlops_factory.interfaces.evaluation import GateResult
from mlops_factory.paths import FactoryPaths

ROOT = Path(__file__).resolve().parents[2]
CASES = ("anomaly_demo", "fraud_demo", "forecast_demo", "recommendation_demo", "vision_demo", "nlp_demo")
DECISIONS = (
    "improved:",
    "regressed:",
    "no_clear_difference:",
    "floor_met:",
    "below_floor:",
    "floor_uncertain:",
    "slice_regression:",
    "slice_inconclusive:",
)


def _contract(case: str) -> EvaluationContract:
    doc = load_document(ROOT / "contracts" / "cases" / case / "evaluation.yaml", expect=EvaluationContract)
    assert isinstance(doc, EvaluationContract)
    return doc


def _pending(case: str) -> EvaluationContract:
    """A real contract with every threshold still Unknown: anomaly's preserved v1 (v2 decided its
    thresholds on 2026-11-15), the committed contract for the other cases."""
    if case != "anomaly_demo":
        return _contract(case)
    path = ROOT / "contracts" / "cases" / "anomaly_demo" / "history" / "evaluation.v1.yaml"
    doc = load_document(path, expect=EvaluationContract)
    assert isinstance(doc, EvaluationContract) and doc.version == 1
    return doc


def _decided(
    case: str,
    *,
    floor: float | None = None,
    improvement: float | None = None,
    margin: float | None = None,
    slice_margin: float | None = None,
    keep_slices: tuple[str, ...] | None = None,
    resamples: int = 200,
) -> EvaluationContract:
    """The real contract with the given thresholds decided (None keeps the field Unknown)."""
    base = _pending(case)
    doc: dict[str, Any] = base.model_dump(mode="json")
    if floor is not None:
        doc["absolute_floor"] = floor
    if improvement is not None:
        doc["min_improvement"] = improvement
    if margin is not None:
        doc["non_inferiority_margin"] = margin
    if keep_slices is not None:
        doc["slices"] = [s for s in doc["slices"] if s["name"] in keep_slices]
    if slice_margin is not None:
        for s in doc["slices"]:
            s["non_inferiority_margin"] = slice_margin
    doc["ci"]["resamples"] = resamples
    return type(base).model_validate(
        doc
    )  # the version of the case's own contract (V16: the demo cases read v2)


def _anomaly(seed: int = 0, h_positives: int = 60) -> dict[str, Any]:
    """Machine types L/M/H with 150/90/h_positives failures; scores share the same noise (paired)."""
    rng = np.random.default_rng(seed)
    parts = [("L", 1000, 150), ("M", 600, 90), ("H", 400, h_positives)]
    y = np.concatenate([np.r_[np.ones(p), np.zeros(k - p)] for _t, k, p in parts]).astype(int)
    types = np.concatenate([[t] * k for t, k, _p in parts])
    noise = rng.normal(size=len(y))
    return {
        "y": y,
        "types": types,
        "base": 1.0 * y + noise,
        "good": 2.5 * y + 0.8 * noise,
        "bad": 0.3 * y + noise,
        "slices": {f"type_{t.lower()}": types == t for t in ("L", "M", "H")},
    }


def _forecast(seed: int = 0, days: int = 40) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    hours = np.tile(np.arange(24), days)
    y = 100 + 50 * np.sin(2 * np.pi * hours / 24) + rng.normal(0, 10, size=len(hours))
    return {
        "y": y,
        "day": np.repeat(np.arange(days), 24),
        "base": y + rng.normal(0, 20, size=len(y)),  # E|error| = 20 * sqrt(2/pi) = 15.96
        "good": y + rng.normal(0, 8, size=len(y)),
        "bad": y + rng.normal(0, 40, size=len(y)),
        "slices": {"night": hours <= 5, "daytime": (hours >= 10) & (hours <= 15)},
    }


def _codes(result: GateResult) -> list[str]:
    return [r.split(":", 1)[0] for r in result.reasons]


def test_gate_improvement_regression_and_no_change() -> None:
    contract = _decided("anomaly_demo", floor=0.2, improvement=0.02, margin=0.02, slice_margin=0.05)
    d = _anomaly()
    params = {"recall_at_alert_rate": {"alert_rate": 0.15}}

    better = evaluate_gate(
        contract, GateInputs(d["y"], d["good"], d["base"], slices=d["slices"]), metric_params=params
    )
    assert better.verdict == "pass"
    assert better.slices == {"type_l": "pass", "type_m": "pass", "type_h": "pass"}
    primary = better.comparisons[0]
    assert primary.metric == "average_precision" and primary.delta.ci_low > 0.02  # type: ignore[operator]
    assert primary.candidate.n_positive == 300 and primary.candidate.n_negative == 1700
    assert [c.metric for c in better.comparisons] == ["average_precision", "recall_at_alert_rate"]
    assert "improved" in _codes(better)

    worse = evaluate_gate(
        contract, GateInputs(d["y"], d["bad"], d["base"], slices=d["slices"]), metric_params=params
    )
    assert worse.verdict == "fail"
    assert worse.comparisons[0].delta.ci_high < -0.02  # type: ignore[operator]
    assert "regressed" in _codes(worse)

    same = evaluate_gate(contract, GateInputs(d["y"], d["base"].copy(), d["base"], slices=d["slices"]))
    assert same.verdict == "inconclusive"
    assert (same.comparisons[0].delta.ci_low, same.comparisons[0].delta.ci_high) == (0.0, 0.0)
    assert "no_clear_difference" in _codes(same)

    # better overall but clearly worse on one required slice -> fail on that slice
    h = d["slices"]["type_h"]
    mixed = np.where(h, d["bad"], d["good"])
    sliced = evaluate_gate(contract, GateInputs(d["y"], mixed, d["base"], slices=d["slices"]))
    assert sliced.verdict == "fail"
    assert sliced.slices["type_h"] == "fail" and sliced.slices["type_l"] == "pass"
    assert any(r.startswith("slice_regression: slice 'type_h'") for r in sliced.reasons)

    # minimize metric with time blocks: lower MAE is better and gives a positive delta
    f = _forecast()
    fc = _decided(
        "forecast_demo", improvement=1.0, margin=1.0, slice_margin=2.0, keep_slices=("night", "daytime")
    )
    good = evaluate_gate(fc, GateInputs(f["y"], f["good"], f["base"], slices=f["slices"], blocks=f["day"]))
    bad = evaluate_gate(fc, GateInputs(f["y"], f["bad"], f["base"], slices=f["slices"], blocks=f["day"]))
    assert good.verdict == "pass" and good.comparisons[0].delta.value > 0  # type: ignore[operator]
    assert good.comparisons[0].delta.method == "block_bootstrap"
    assert bad.verdict == "fail" and bad.comparisons[0].delta.value < 0  # type: ignore[operator]


def test_gate_inconclusive_conditions() -> None:
    contract = _decided("anomaly_demo", floor=0.2, improvement=0.02, margin=0.02, slice_margin=0.05)
    d = _anomaly()
    full = GateInputs(d["y"], d["good"], d["base"], slices=d["slices"])
    assert evaluate_gate(contract, full).verdict == "pass"  # the reference case passes

    # a class is missing
    no_pos = np.zeros_like(d["y"])
    r = evaluate_gate(contract, GateInputs(no_pos, d["good"], d["base"], slices=d["slices"]))
    assert r.verdict == "inconclusive" and "class_missing: no positive rows" in r.reasons

    # fewer positives than min_samples (50): keep 30 failures
    few = d["y"].copy()
    few[np.flatnonzero(few)[30:]] = 0
    r = evaluate_gate(contract, GateInputs(few, d["good"], d["base"], slices=d["slices"]))
    assert r.verdict == "inconclusive"
    assert "min_samples: positives 30 < min_samples.positives 50" in r.reasons

    # the deciding CI is wider than the evaluation_owner's limit
    r = evaluate_gate(contract, full, max_ci_width=0.01)
    assert r.verdict == "inconclusive" and "ci_too_wide" in _codes(r)

    # a required slice is too small (5 failures among type H), although the whole set improves
    small = _anomaly(h_positives=5)
    r = evaluate_gate(contract, GateInputs(small["y"], small["good"], small["base"], slices=small["slices"]))
    assert r.verdict == "inconclusive"
    assert r.slices["type_h"] == "inconclusive" and r.slices["type_l"] == "pass"
    assert "slice_too_small: slice 'type_h': positives 5 < min_samples.positives 50" in r.reasons

    # a required slice mask is not provided
    partial = {k: v for k, v in d["slices"].items() if k != "type_m"}
    r = evaluate_gate(contract, GateInputs(d["y"], d["good"], d["base"], slices=partial))
    assert r.verdict == "inconclusive"
    assert "evidence_missing: slice 'type_m' mask not provided" in r.reasons

    # cluster bootstrap without cluster ids (fraud: customer_id)
    fraud = _decided(
        "fraud_demo", floor=0.1, improvement=0.01, margin=0.01, slice_margin=0.05, keep_slices=()
    )
    r = evaluate_gate(fraud, GateInputs(d["y"], d["good"], d["base"]))
    assert r.verdict == "inconclusive"
    assert any(x.startswith("evidence_missing: cluster_bootstrap needs cluster ids") for x in r.reasons)
    assert "customer_id" in " ".join(r.reasons)

    # time blocks below min_samples.time_blocks (30) for forecast
    f = _forecast(days=20)
    fc = _decided("forecast_demo", floor=40.0, keep_slices=())
    r = evaluate_gate(fc, GateInputs(f["y"], f["base"], blocks=f["day"]))
    assert (
        r.verdict == "inconclusive"
        and "min_samples: time blocks 20 < min_samples.time_blocks 30" in r.reasons
    )

    # multiclass: class 9 never occurs in the labels
    vision = _decided("vision_demo", floor=0.5, keep_slices=())
    labels = np.repeat(np.arange(9), 60)
    r = evaluate_gate(
        vision, GateInputs(labels, labels.copy()), metric_params={"macro_f1": {"n_classes": 10}}
    )
    assert r.verdict == "inconclusive" and "class_missing: classes [9] have no rows" in r.reasons


def test_initial_baseline_floor_is_separate_from_comparison() -> None:
    d = _anomaly()
    ap_base = average_precision_score(d["y"], d["base"])  # independent point estimate
    assert 0.3 < ap_base < 0.6

    # floor decided, margins still pending: the initial baseline is decided on the floor alone
    floor_only = _decided("anomaly_demo", floor=0.2)
    first = evaluate_gate(floor_only, GateInputs(d["y"], d["base"]))
    assert first.verdict == "pass" and "floor_met" in _codes(first)
    ref = first.comparisons[0]
    assert ref.baseline.method == "absolute_floor" and ref.baseline.value == 0.2
    assert ref.delta.value == pytest.approx(ap_base - 0.2)
    assert first.slices == {}  # slice margins are non-inferiority margins: not used for a first model
    assert evaluate_gate(_decided("anomaly_demo", floor=0.8), GateInputs(d["y"], d["base"])).verdict == "fail"
    straddle = evaluate_gate(_decided("anomaly_demo", floor=float(ap_base)), GateInputs(d["y"], d["base"]))
    assert straddle.verdict == "inconclusive" and "floor_uncertain" in _codes(straddle)
    # ...but the same contract cannot decide an update (its comparison thresholds are pending)
    upd = evaluate_gate(floor_only, GateInputs(d["y"], d["good"], d["base"], slices=d["slices"]))
    assert upd.verdict == "inconclusive"
    assert any(r.startswith("threshold_pending: min_improvement") for r in upd.reasons)

    # margins decided, floor pending: updates are decided by comparison, a first model is not
    compare_only = _decided("anomaly_demo", improvement=0.02, margin=0.02, slice_margin=0.05)
    assert (
        evaluate_gate(compare_only, GateInputs(d["y"], d["good"], d["base"], slices=d["slices"])).verdict
        == "pass"
    )
    r = evaluate_gate(compare_only, GateInputs(d["y"], d["base"]))
    assert r.verdict == "inconclusive" and any(
        x.startswith("threshold_pending: absolute_floor") for x in r.reasons
    )

    # clearing the floor does not stand in for the comparison: above the floor, worse than current
    both = _decided("anomaly_demo", floor=0.2, improvement=0.02, margin=0.02, slice_margin=0.05)
    assert evaluate_gate(both, GateInputs(d["y"], d["base"])).verdict == "pass"
    assert evaluate_gate(both, GateInputs(d["y"], d["base"], d["good"], slices=d["slices"])).verdict == "fail"

    # minimize metric: the floor is the worst acceptable MAE (about 16 here)
    f = _forecast()
    assert (
        evaluate_gate(
            _decided("forecast_demo", floor=30.0), GateInputs(f["y"], f["base"], blocks=f["day"])
        ).verdict
        == "pass"
    )
    assert (
        evaluate_gate(
            _decided("forecast_demo", floor=10.0), GateInputs(f["y"], f["base"], blocks=f["day"])
        ).verdict
        == "fail"
    )


def test_threshold_proposal_uses_dev_only(tmp_path: Path) -> None:
    contract = _decided("anomaly_demo")  # thresholds still pending (fewer resamples to stay fast)
    assert contract.absolute_floor == _pending("anomaly_demo").absolute_floor
    d = _anomaly(h_positives=5)
    kw: dict[str, Any] = {"slices": d["slices"]}

    operator = tmp_path / ".factory" / "operator" / "acceptance" / "anomaly_demo"
    operator.mkdir(parents=True)
    acc_file = operator / "acceptance.parquet"
    pd.DataFrame({"row_id": ["a", "b"], "score": [0.1, 0.9]}).to_parquet(acc_file)
    dev_dir = tmp_path / ".factory" / "work" / "anomaly_demo" / "predictions" / "baseline"
    dev_dir.mkdir(parents=True)
    disguised = dev_dir / "dev.parquet"
    disguised.symlink_to(acc_file)
    for source in (
        acc_file,
        tmp_path / ".FACTORY" / "Operator" / "x" / "dev.parquet",  # case-folded like APFS
        disguised,  # a dev-looking symlink into the operator area
        dev_dir / "acceptance.parquet",
    ):
        with pytest.raises(ThresholdInputRefused):
            propose_thresholds(contract, d["y"], d["base"], split="dev", source=source, **kw)
    with pytest.raises(ThresholdInputRefused):
        read_dev_predictions(disguised, "binary")
    disguised.unlink()
    with pytest.raises(ThresholdInputRefused):
        read_dev_predictions(dev_dir / "train.parquet", "binary")
    pd.DataFrame({"row_id": ["r1", "r2"], "score": [0.2, 0.7]}).to_parquet(disguised)
    assert list(read_dev_predictions(disguised, "binary").columns) == ["row_id", "score"]
    # refused by split name even with a genuine dev file, and a source is mandatory
    for split in ("acceptance", "ACCEPTANCE", "train"):
        with pytest.raises(ThresholdInputRefused):
            propose_thresholds(contract, d["y"], d["base"], split=split, source=disguised, **kw)
    with pytest.raises(ThresholdInputRefused):
        propose_thresholds(contract, d["y"], d["base"], split="dev", source=None, **kw)

    # dev baseline -> a draft; the contract file is not touched
    contract_file = ROOT / "contracts" / "cases" / "anomaly_demo" / "evaluation.yaml"
    before = contract_file.read_bytes()
    proposal = propose_thresholds(contract, d["y"], d["base"], split="dev", source=disguised, **kw)
    ap_base = average_precision_score(d["y"], d["base"])
    assert proposal.split == "dev" and proposal.baseline.value == pytest.approx(ap_base)
    assert 0.0 <= proposal.absolute_floor < proposal.baseline.low < ap_base  # type: ignore[operator]
    assert 0.0 < proposal.min_improvement < 0.1 and 0.0 < proposal.non_inferiority_margin < 0.1
    assert proposal.slice_margins["type_l"] is not None and proposal.slice_margins["type_m"] is not None
    assert proposal.slice_margins["type_h"] is None  # 5 failures: too small to propose a margin
    assert any("type_h" in w for w in proposal.warnings)
    again = propose_thresholds(contract, d["y"], d["base"], split="dev", source=disguised, **kw)
    assert again == proposal  # deterministic

    path = write_threshold_draft(proposal, FactoryPaths(tmp_path))
    assert path.is_relative_to(tmp_path / ".factory" / "reports" / "evaluation" / "anomaly_demo")
    doc = json.loads(path.read_text())
    assert doc["status"] == "draft" and doc["requires_confirmation_by"] == "evaluation_owner"
    assert doc["source_split"] == "dev" and doc["evaluation_contract"] == contract.content_digest()
    assert doc["source_digest"] == proposal.source_digest and proposal.source_digest.startswith("sha256:")
    assert len(path.read_text()) < 5000  # aggregates only, no rows
    assert contract_file.read_bytes() == before

    # once the evaluation_owner adopts the draft, the gate can decide with it
    adopted = _decided(
        "anomaly_demo",
        floor=proposal.absolute_floor,
        improvement=proposal.min_improvement,
        margin=proposal.non_inferiority_margin,
        slice_margin=0.05,
        resamples=contract.ci.resamples,
    )
    full = _anomaly()
    assert evaluate_gate(adopted, GateInputs(d["y"], d["base"])).verdict == "pass"
    assert (
        evaluate_gate(
            adopted, GateInputs(full["y"], full["good"], full["base"], slices=full["slices"])
        ).verdict
        == "pass"
    )
    unchanged = evaluate_gate(
        adopted, GateInputs(full["y"], full["base"].copy(), full["base"], slices=full["slices"])
    )
    assert unchanged.verdict == "inconclusive"


def _tiny(case: str) -> tuple[GateInputs, GateInputs, dict[str, dict[str, float]]]:
    """(initial, update, params) with a perfect candidate, so only pending thresholds can block."""
    rng = np.random.default_rng(1)
    if case in ("anomaly_demo", "fraud_demo", "nlp_demo"):
        y = np.r_[np.ones(60), np.zeros(60)].astype(int)
        cand, base = y + 0.01 * rng.random(120), rng.random(120)
        clusters = np.arange(120) // 2
        return GateInputs(y, cand, clusters=clusters), GateInputs(y, cand, base, clusters=clusters), {}
    if case == "forecast_demo":
        y = rng.normal(100, 10, size=24 * 35)
        day = np.repeat(np.arange(35), 24)
        return GateInputs(y, y.copy(), blocks=day), GateInputs(y, y.copy(), y + 20, blocks=day), {}
    if case == "vision_demo":
        y = np.repeat(np.arange(10), 60)
        params = {"macro_f1": {"n_classes": 10.0}}
        return GateInputs(y, y.copy()), GateInputs(y, y.copy(), (y + 1) % 10), params
    rel = as_ranking_array([[f"i{k % 7}"] for k in range(120)])
    cand = as_ranking_array([[f"i{k % 7}", "x"] for k in range(120)])
    base = as_ranking_array([["x"] for _ in range(120)])
    subjects = np.arange(120)
    return GateInputs(rel, cand, clusters=subjects), GateInputs(rel, cand, base, clusters=subjects), {}


# anomaly's thresholds were decided by the evaluation_owner in contract v2 (2026-11-15); the other
# committed contracts are still pending.
PENDING_CASES = tuple(c for c in CASES if c != "anomaly_demo")


@pytest.mark.parametrize("case", PENDING_CASES)
def test_pending_thresholds_make_the_gate_inconclusive(case: str) -> None:
    contract = _contract(case)  # the committed contract: every threshold is Unknown (owner evaluation_owner)
    initial, update, params = _tiny(case)
    first = evaluate_gate(contract, initial, metric_params=params)
    assert first.verdict == "inconclusive"
    pending = [r for r in first.reasons if r.startswith("threshold_pending:")]
    assert pending == [
        "threshold_pending: absolute_floor is Unknown (owner evaluation_owner, resolution_task G01); "
        "no decision is made"
    ]
    assert not any(r.startswith(DECISIONS) for r in first.reasons)

    upd = evaluate_gate(contract, update, metric_params=params)
    assert upd.verdict == "inconclusive"
    named = {
        r.split(" is Unknown")[0].removeprefix("threshold_pending: ")
        for r in upd.reasons
        if "is Unknown" in r
    }
    assert named == {"min_improvement", "non_inferiority_margin"} | {
        f"slices[{s.name}].non_inferiority_margin" for s in contract.slices
    }
    assert not any(r.startswith(DECISIONS) for r in upd.reasons)
    assert all(v == "inconclusive" for v in upd.slices.values())
    assert upd.comparisons and upd.comparisons[0].delta.value is not None  # estimates are still reported


def test_decided_anomaly_contract_v2_makes_decisions() -> None:
    """The committed anomaly v2 contract decides; its report-only slices never block (G01 integration)."""
    contract = _contract("anomaly_demo")
    assert contract.version == 2 and contract.absolute_floor == 0.05
    assert contract.min_improvement == contract.non_inferiority_margin == 0.037
    assert all(not s.required for s in contract.slices)
    initial, update, params = _tiny("anomaly_demo")
    n = len(initial.y_true)
    slices = {
        "type_l": np.arange(n) % 3 == 0,
        "type_m": np.arange(n) % 3 == 1,
        "type_h": np.arange(n) % 3 == 2,
    }
    first = evaluate_gate(contract, dataclasses.replace(initial, slices=slices), metric_params=params)
    assert first.verdict == "pass", first.reasons
    assert any(r.startswith("floor_met:") for r in first.reasons)
    assert not any(r.startswith("threshold_pending:") for r in first.reasons)
    upd = evaluate_gate(contract, dataclasses.replace(update, slices=slices), metric_params=params)
    assert upd.verdict == "pass", upd.reasons
    assert any(r.startswith("improved:") for r in upd.reasons)
    assert not any(r.startswith(("threshold_pending:", "slice_too_small:")) for r in upd.reasons)
    # swapping the models makes the same evidence a regression
    worse = dataclasses.replace(update, candidate=update.baseline, baseline=update.candidate, slices=slices)
    assert evaluate_gate(contract, worse, metric_params=params).verdict == "fail"


def test_one_pending_slice_margin_blocks_only_updates() -> None:
    d = _anomaly()
    doc = _decided("anomaly_demo", floor=0.2, improvement=0.02, margin=0.02, slice_margin=0.05).model_dump(
        mode="json"
    )
    doc["slices"][2]["non_inferiority_margin"] = _pending("anomaly_demo").model_dump(mode="json")["slices"][
        2
    ]["non_inferiority_margin"]
    contract = type(_pending("anomaly_demo")).model_validate(doc)
    upd = evaluate_gate(contract, GateInputs(d["y"], d["good"], d["base"], slices=d["slices"]))
    assert upd.verdict == "inconclusive"
    assert [r for r in upd.reasons if r.startswith("threshold_pending:")] == [
        "threshold_pending: slices[type_h].non_inferiority_margin is Unknown (owner evaluation_owner, "
        "resolution_task G01); no decision is made"
    ]
    assert evaluate_gate(contract, GateInputs(d["y"], d["base"])).verdict == "pass"


# ---------------------------------------------------------------- review regressions (2026-11-15)


def test_multiclass_gate_needs_n_classes_and_finite_predictions() -> None:
    vision = _decided("vision_demo", floor=0.9, keep_slices=())
    labels = np.repeat(np.arange(9), 60)  # class 9 absent
    r = evaluate_gate(vision, GateInputs(labels, labels.copy()))  # no n_classes: not inferred
    assert r.verdict == "inconclusive"
    assert any(x.startswith("evidence_missing: n_classes is required") for x in r.reasons)
    assert not any(x.startswith(DECISIONS) for x in r.reasons)

    params = {"macro_f1": {"n_classes": 10.0}}
    y = np.repeat(np.arange(10), 60)
    nan_pred = y.astype(float)
    nan_pred[y == 0] = np.nan  # no prediction for any class-0 row
    first = evaluate_gate(vision, GateInputs(y, nan_pred), metric_params=params)
    assert first.verdict == "inconclusive"
    assert any(x.startswith("metric_undefined: macro_f1") for x in first.reasons)
    update = _decided("vision_demo", improvement=0.0, margin=0.01, slice_margin=0.01)
    masks = {f"class_{k}": y == k for k in range(10)}
    base = np.where(np.arange(len(y)) % 10 == 0, (y + 1) % 10, y)  # 90% correct
    upd = evaluate_gate(update, GateInputs(y, nan_pred, base, slices=masks), metric_params=params)
    assert upd.verdict == "inconclusive" and upd.slices["class_0"] == "inconclusive"
    with pytest.raises(MetricParamError):  # fractional labels are not truncated to a class
        evaluate_gate(vision, GateInputs(y, y + 0.5), metric_params=params)
    with pytest.raises(GateError):  # a label outside 0..n_classes-1
        evaluate_gate(vision, GateInputs(np.r_[y, 10], np.r_[y, 10]), metric_params=params)


def test_contract_ci_max_width_and_slice_min_samples() -> None:
    d = _anomaly()
    base_doc = _decided(
        "anomaly_demo", floor=0.2, improvement=0.02, margin=0.02, slice_margin=0.05
    ).model_dump(mode="json")
    pending = _pending("anomaly_demo").model_dump(mode="json")["min_improvement"]

    def variant(edit: Any) -> EvaluationContract:
        doc = copy.deepcopy(base_doc)
        edit(doc)
        return type(_pending("anomaly_demo")).model_validate(doc)

    full = GateInputs(d["y"], d["good"], d["base"], slices=d["slices"])
    narrow = variant(lambda doc: doc["ci"].update(max_width=0.01))
    wide = variant(lambda doc: doc["ci"].update(max_width=1.0))
    r = evaluate_gate(narrow, full)
    assert r.verdict == "inconclusive" and "ci_too_wide" in _codes(r)
    assert evaluate_gate(narrow, full, max_ci_width=1.0).verdict == "inconclusive"  # the contract wins
    assert evaluate_gate(wide, full, max_ci_width=0.001).verdict == "pass"
    unset = variant(lambda doc: None)
    assert evaluate_gate(unset, full, max_ci_width=0.001).verdict == "inconclusive"  # argument when unset
    width_pending = variant(lambda doc: doc["ci"].update(max_width=pending))
    for inputs in (full, GateInputs(d["y"], d["base"])):
        r = evaluate_gate(width_pending, inputs)
        assert r.verdict == "inconclusive"
        assert any(x.startswith("threshold_pending: ci.max_width is Unknown") for x in r.reasons)

    # type_h has 20 failures: too small for the contract-wide 50, enough for its own minimum of 20
    small = _anomaly(h_positives=20)
    inputs = GateInputs(small["y"], small["good"], small["base"], slices=small["slices"])
    assert evaluate_gate(unset, inputs).slices["type_h"] == "inconclusive"
    own = evaluate_gate(variant(lambda doc: doc["slices"][2].update(min_samples={"positives": 20})), inputs)
    assert own.verdict == "pass" and own.slices["type_h"] == "pass"
    strict = evaluate_gate(variant(lambda doc: doc["slices"][0].update(min_samples={"positives": 500})), full)
    assert strict.verdict == "inconclusive"
    assert "slice_too_small: slice 'type_l': positives 150 < min_samples.positives 500" in strict.reasons


def test_dev_source_check_catches_links_names_and_foreign_rows(tmp_path: Path) -> None:
    contract = _decided("anomaly_demo")
    d = _anomaly()
    operator = tmp_path / ".factory" / "operator" / "acceptance" / "anomaly_demo"
    operator.mkdir(parents=True)
    acc = operator / "acceptance.parquet"
    pd.DataFrame({"row_id": ["a1", "a2"], "score": [0.1, 0.9]}).to_parquet(acc)
    work = tmp_path / ".factory" / "work" / "anomaly_demo" / "predictions" / "baseline"
    work.mkdir(parents=True)

    # a hard link to acceptance data under a dev name (same inode)
    hard = work / "dev.parquet"
    os.link(acc, hard)
    with pytest.raises(ThresholdInputRefused):
        read_dev_predictions(hard, "binary")
    with pytest.raises(ThresholdInputRefused):
        propose_thresholds(contract, d["y"], d["base"], split="dev", source=hard)
    outside = tmp_path / "elsewhere" / "dev.parquet"
    outside.parent.mkdir()
    os.link(acc, outside)
    for kwargs in ({}, {"paths": FactoryPaths(tmp_path)}):
        with pytest.raises(ThresholdInputRefused):
            check_dev_source("dev", outside, **kwargs)
    hard.unlink()
    outside.unlink()

    # any path component starting with the acceptance split's name
    for named in (
        work / "acceptance.v2.parquet",
        tmp_path / ".factory" / "work" / "acceptance" / "dev.parquet",
        work / "Acceptance-old" / "dev.parquet",
    ):
        named.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"row_id": ["x"], "score": [0.5]}).to_parquet(named)
        with pytest.raises(ThresholdInputRefused):
            check_dev_source("dev", named)
    with pytest.raises(ThresholdInputRefused):  # a source that does not exist cannot be vouched for
        check_dev_source("dev", work / "missing.parquet")

    # a genuine dev file passes; with dev ids, every prediction row must be a dev row
    dev = work / "dev.parquet"
    pd.DataFrame({"row_id": ["d1", "d2", "a1"], "score": [0.2, 0.4, 0.9]}).to_parquet(dev)
    assert check_dev_source("dev", dev) == dev.resolve()
    with pytest.raises(ThresholdInputRefused):
        read_dev_predictions(dev, "binary", dev_row_ids={"d1", "d2"})
    assert len(read_dev_predictions(dev, "binary", dev_row_ids={"d1", "d2", "a1"})) == 3
    assignment = tmp_path / ".factory" / "data" / "splits" / "anomaly_demo" / "assignment.parquet"
    assignment.parent.mkdir(parents=True)
    ids = np.array([f"r{i}" for i in range(len(d["y"]))])
    pd.DataFrame(
        {"row_id": ids, "split": np.where(np.arange(len(ids)) < 10, "acceptance", "dev")}
    ).to_parquet(assignment)
    dev_ids = dev_row_ids_from_assignment(assignment)
    assert len(dev_ids) == len(ids) - 10 and "r0" not in dev_ids
    with pytest.raises(ThresholdInputRefused):  # 10 acceptance rows among the arrays
        propose_thresholds(
            contract, d["y"], d["base"], split="dev", source=dev, row_ids=ids, dev_row_ids=dev_ids
        )
    with pytest.raises(ThresholdInputRefused):  # dev ids without row ids cannot be checked
        propose_thresholds(contract, d["y"], d["base"], split="dev", source=dev, dev_row_ids=dev_ids)
    ok = propose_thresholds(
        contract, d["y"][10:], d["base"][10:], split="dev", source=dev, row_ids=ids[10:], dev_row_ids=dev_ids
    )
    assert ok.dev_rows_checked and ok.to_document()["dev_rows_checked"] is True


def test_threshold_draft_never_follows_a_symlink_into_contracts(tmp_path: Path) -> None:
    d = _anomaly()
    dev = tmp_path / "dev" / "dev.parquet"
    dev.parent.mkdir()
    pd.DataFrame({"row_id": ["r1"], "score": [0.5]}).to_parquet(dev)
    proposal = propose_thresholds(_decided("anomaly_demo"), d["y"], d["base"], split="dev", source=dev)

    def project(name: str) -> Path:
        root = tmp_path / name
        (root / "contracts").mkdir(parents=True)
        (root / ".factory").mkdir()
        return root

    a = project("a")  # .factory/reports -> contracts/
    (a / ".factory" / "reports").symlink_to(a / "contracts")
    b = project("b")  # .factory/reports/evaluation/anomaly -> contracts/
    (b / ".factory" / "reports" / "evaluation").mkdir(parents=True)
    (b / ".factory" / "reports" / "evaluation" / "anomaly_demo").symlink_to(b / "contracts")
    c = project("c")  # the draft file itself -> contracts/evaluation.yaml
    (c / ".factory" / "reports" / "evaluation" / "anomaly_demo").mkdir(parents=True)
    (c / "contracts" / "evaluation.yaml").write_text("kept\n")
    (c / ".factory" / "reports" / "evaluation" / "anomaly_demo" / "threshold-proposal-v1.json").symlink_to(
        c / "contracts" / "evaluation.yaml"
    )
    for root in (a, b, c):
        with pytest.raises(ThresholdInputRefused):
            write_threshold_draft(proposal, FactoryPaths(root))
    assert [p.name for p in (a / "contracts").iterdir()] == []
    assert [p.name for p in (b / "contracts").iterdir()] == []
    assert (c / "contracts" / "evaluation.yaml").read_text() == "kept\n"
    ok = project("ok")
    written = write_threshold_draft(proposal, FactoryPaths(ok))
    assert (
        written
        == (
            ok / ".factory" / "reports" / "evaluation" / "anomaly_demo" / "threshold-proposal-v1.json"
        ).resolve()
    )


def test_frozen_thresholds_are_passed_per_model() -> None:
    contract = _decided("anomaly_demo", improvement=0.02, margin=0.02, slice_margin=0.05)
    d = _anomaly()
    inputs = GateInputs(d["y"], d["good"], d["base"], slices=d["slices"])
    common = {"recall_at_alert_rate": {"alert_rate": 0.15}}
    r = evaluate_gate(
        contract,
        inputs,
        metric_params=common,
        candidate_params={"recall_at_alert_rate": {"threshold": 1.5}},
        baseline_params={"recall_at_alert_rate": {"threshold": 9.0}},
    )
    secondary = r.comparisons[1]
    assert secondary.metric == "recall_at_alert_rate"
    positives = d["y"] == 1
    assert secondary.candidate.value == pytest.approx(np.mean(d["good"][positives] >= 1.5))
    assert secondary.baseline.value == 0.0  # no baseline score reaches its own cut of 9.0
    rate = np.mean(d["good"] >= 1.5)
    note = [x for x in r.reasons if x.startswith("note: recall_at_alert_rate candidate frozen threshold")]
    assert note == [
        f"note: recall_at_alert_rate candidate frozen threshold 1.5000 alerts {rate:.4f} of rows "
        f"(alert_rate cap 0.1500{', over the cap' if rate > 0.15 else ''})"
    ]
    # without a threshold the top-k cut is flagged as dev exploration only
    explore = evaluate_gate(contract, inputs, metric_params=common)
    assert any("dev exploration only" in x for x in explore.reasons)
