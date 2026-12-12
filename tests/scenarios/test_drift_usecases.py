"""O03: drift use cases of the six cases, replayed on a virtual clock (docs/design/12-drift-detection.md,
docs/dev/adr/0020-drift-usecases.md).

Each case test takes a private copy of the case's trained fixture project (the G03 approval template
for anomaly, `testing.m3.shared_trained` for the others; built once per session and shared by the
xdist workers), sets up monitoring with the O02 library only (train profiles, an out-of-sample concept
reference, v1..v3 settings, O02's calibration on dev windows) in a replay workspace, replays the
case's scenarios (`monitoring.scenarios.<case>`) and compares the diagnoses with the expected-diagnosis
table (`monitoring.scenarios.catalog`). The data are synthetic fixtures and every scenario result is
simulated: structure checks, never evidence about real drift. Assertions compare verdicts, field keys,
counts and digests; no text, image, history, item code or label value is printed.
"""

from __future__ import annotations

import itertools
import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mlops_factory.contracts.base import Role
from mlops_factory.feedback.rules import LabelRule
from mlops_factory.monitoring.drift.alerts import AlertLedger
from mlops_factory.monitoring.drift.config import decide, default_config, load_config, store_config
from mlops_factory.monitoring.drift.report import load_report
from mlops_factory.monitoring.scenarios import catalog, diagnosis
from mlops_factory.monitoring.scenarios.replay import (
    Monitor,
    ReplayRefused,
    ScenarioRun,
    changes,
    factory_state,
    mark_replay_project,
    rule_maturity,
)
from mlops_factory.monitoring.scenarios.settings import CAP, SIMULATED_MARKER, settings
from mlops_factory.paths import FactoryPaths

pytestmark = pytest.mark.timeout(900)


# ----------------------------------------------------------------------------- projects


def _project(tmp_path_factory: pytest.TempPathFactory, case: str, dest: Path) -> tuple[FactoryPaths, Any]:
    """A private copy of the case's trained fixture project and its frozen candidates."""
    from mlops_factory.control.ledger import Ledger

    if case == "anomaly_demo":
        from mlops_factory.testing.kits import approval as approval

        template = approval.shared_template(tmp_path_factory)
        root = dest / "proj"
        shutil.copytree(template.root, root, symlinks=True)
        with Ledger(FactoryPaths(root).control_db):
            pass  # migrate once before any writer
        return FactoryPaths(root), {"baseline": template.candidates[0]}
    from mlops_factory.testing import m3

    trained = m3.copy_project(m3.shared_trained(tmp_path_factory, case), dest)
    return trained.paths, {"baseline": trained.baseline, "comparison": trained.comparison}


def _world(paths: FactoryPaths, case: str, candidate: str) -> tuple[Monitor, Any]:
    import importlib

    world = importlib.import_module(f"mlops_factory.monitoring.scenarios.{case.removesuffix('_demo')}").build(
        paths, candidate
    )
    return world.prepare(paths), world


# ----------------------------------------------------------------------------- shared checks


def check_setup(paths: FactoryPaths, monitor: Monitor) -> None:
    """The thresholds in use are O02's calibration of the O03 settings: v1 (O02 default) .. v4
    (calibrated) stored in the replay workspace only; v3 holds the synthetic values without any human
    decision; the live drift paths stay empty, so a person can still store the case's real versions;
    the concept reference comes from out-of-sample rows."""
    case, cfg = monitor.case, monitor.config
    store = monitor.paths
    assert store.root.is_relative_to(paths.factory / "replays" / "drift")
    assert not (paths.factory / "monitoring" / "drift").exists()  # live configs, baselines, alerts
    assert not (paths.factory / "reports" / "drift").exists()  # live reports
    assert (cfg.version, cfg.status) == (4, "calibrated")
    chain = [load_config(store, case, v) for v in (1, 2, 3, 4)]
    assert chain[-1].content_digest() == cfg.content_digest()
    assert [c.status for c in chain] == ["default", "default", "default", "calibrated"]
    assert all(chain[i + 1].parent == chain[i].content_digest() for i in range(3))
    assert all(c.decision is None for c in chain)  # no synthetic value poses as a person's decision
    assert chain[2].notes[0].startswith(SIMULATED_MARKER) and cfg.notes[0].startswith(SIMULATED_MARKER)
    marker = json.loads((monitor.workspace.marker).read_text(encoding="utf-8"))
    assert marker["simulated"] is True and marker["case"] == case
    assert marker["synthetic_values"] == settings(case).limits()
    assert marker["configs"] == list(monitor.prepared.configs)
    concept = marker["concept_reference"]
    stored = json.loads((monitor.workspace.root / "concept_reference.json").read_text(encoding="utf-8"))
    assert stored == concept == dict(monitor.prepared.concept)
    assert (stored["baseline"], stored["profiles_split"]) == (monitor.prepared.baseline, "train")
    if monitor.baseline.concept is not None:
        assert concept["rows"] == monitor.baseline.concept.n == monitor.prepared.concept_rows > 0
        assert (
            concept["source"].startswith(("dev", "all dev", "the earliest"))
            and "train" not in concept["source"]
        )
    cal = cfg.calibration
    assert (
        cal is not None and cal.false_alarm_cap == CAP and cal.baseline == monitor.baseline.content_digest()
    )
    assert cal.fit_windows >= 40 and cal.held_out_windows >= 40
    assert {"input", "prediction"} <= set(cal.signals)
    assert all(s.held_out_false_alarm_rate <= CAP for s in cal.signals.values())
    assert cfg.input.alpha == CAP and cfg.min_window_rows == settings(case).window_rows
    assert monitor.baseline.split == "train"
    # the live directory is free: a person's own v1 and decided v2 are stored and read back
    store_config(paths, default_config(case))
    human = decide(
        default_config(case),
        {"min_mature_labels": 7},
        decided_by="local-operator",
        role=Role.evaluation_owner,
        decided_at=datetime(2026, 11, 16, tzinfo=UTC),
        reason="a person's decision on the live project",
    )
    store_config(paths, human)
    live = load_config(paths, case)
    assert (live.version, live.status, live.content_digest()) == (2, "decided", human.content_digest())


def check_expected(run: ScenarioRun, model: str = "baseline") -> None:
    """The run matches its row of the expected-diagnosis table."""
    exp = catalog.expected(run.scenario, model)
    assert (run.case, run.kind, run.simulated) == (exp.case, exp.kind, True)
    assert run.diagnoses == exp.steps, (run.scenario, model)
    detection = next(
        (s for s in run.steps if s.decision.diagnosis not in ("keep_monitoring", "quarantine")), None
    )
    for signal, keys in exp.drift_in.items():
        assert detection is not None, run.scenario
        assert keys <= set(detection.drift_fields.get(signal, ())), (run.scenario, signal)
    for signal, keys in exp.not_drift_in.items():
        for s in run.steps:
            assert not keys & set(s.drift_fields.get(signal, ())), (run.scenario, signal)
    for s in run.steps:
        d = s.decision
        assert d.diagnosis in diagnosis.DIAGNOSES and d.effect == "diagnostic_only"
        if d.diagnosis == "quarantine":
            assert s.verdict == "quality_failure" and s.signals["quality"] == "failed"
            assert exp.quality_failed <= set(s.quality_failed), run.scenario
        if d.diagnosis == "improvement_case":  # only on degradation measured with mature labels
            assert s.signals["concept"] == "drift" and d.labels.status in ("mature", "partial")
            assert d.labels.mature >= settings(run.case).min_mature_labels
        if d.diagnosis == "wait":  # labels pending: performance is not judged (X22)
            assert s.signals["concept"] == "inconclusive"
            assert d.labels.status in ("immature", "partial", "insufficient_coverage")
        if s.signals["concept"] != "inconclusive":  # a concept verdict rests on covered mature labels
            assert d.labels.status in ("mature", "partial")
        if d.diagnosis == "keep_monitoring":
            assert not s.drift_fields and "failed" not in s.signals.values()
        if exp.kind == "control":
            assert s.verdict != "drift" and not s.drift_fields


def check_reports(monitor: Monitor, runs: list[ScenarioRun], forbidden: tuple[str, ...] = ()) -> None:
    """Every report is stored in the replay workspace, simulated, diagnostic only, aggregate only."""
    seen = 0
    for run in runs:
        assert run.replay == monitor.workspace.relative()
        assert run.as_dict()["concept_reference"] == dict(monitor.prepared.concept)
        for s in run.steps:
            for digest in filter(None, (s.report, s.global_report)):
                report = load_report(monitor.paths, digest)
                assert report.simulated and report.effect == "diagnostic_only"
                assert report.window.split == "serving" and report.case == run.case
                assert report.monitoring_config == monitor.config.content_digest()
                seen += 1
        text = json.dumps(run.as_dict(), ensure_ascii=False)
        assert not any(f in text for f in forbidden)
    stored = sorted((monitor.paths.reports / "drift").glob("*.json"))
    assert len(stored) >= seen
    for p in stored:
        body = p.read_text(encoding="utf-8")
        assert body.isascii() and not any(f in body for f in forbidden)


def check_alerts(monitor: Monitor, runs: list[ScenarioRun]) -> None:
    """A flagged signal raises an incident only after two consecutive windows; a raise is a diagnosis
    request, never a retrain, promotion or rollback."""
    for run in runs:
        with AlertLedger(monitor.workspace.alerts(run.scenario)) as ledger:
            rows = ledger.decisions()
        assert rows and {r["action"] for r in rows} <= {
            "none",
            "pending_confirmation",
            "raise",
            "suppressed_cooldown",
            "suppressed_duplicate",
        }
        assert "raise" not in run.steps[0].alerts.values()  # one window is never enough
        for s in run.steps:
            for signal, action in s.alerts.items():
                if action == "raise":
                    assert s.signals[signal] in ("drift", "failed"), (run.scenario, signal)


def concept_delta(monitor: Monitor, run: ScenarioRun) -> float:
    """The point estimate of the oriented metric delta of the run's last step (better = positive)."""
    concept = load_report(monitor.paths, run.steps[-1].report).signal("concept")
    values = [s.value for f in concept.fields for s in f.stats if s.name == "metric_delta"]
    assert len(values) == 1 and values[0] is not None
    return float(values[0])


def check_no_training(before: dict[str, Any], paths: FactoryPaths) -> None:
    diff = changes(before, factory_state(paths))
    assert diff == {"files": [], "tables": []}, diff


def run_all(monitor: Monitor, scenarios: Any) -> list[ScenarioRun]:
    return [monitor.run(s) for s in scenarios]


# ----------------------------------------------------------------------------- O03-S1 anomaly


def test_anomaly_calibration_shift_and_unit_error(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    """Calibration offset -> input drift -> review (maintenance), still review once the labels are
    mature; torque in N*cm -> quality failure -> quarantine, never drift (X13); the synthesized
    equipment mix change is an input drift; the plain replay keeps monitoring."""
    paths, models = _project(tmp_path_factory, "anomaly_demo", tmp_path)
    before = factory_state(paths)
    monitor, world = _world(paths, "anomaly_demo", models["baseline"])
    runs = run_all(monitor, world.scenarios)
    assert {r.scenario for r in runs} == {e.scenario for e in catalog.for_case("anomaly_demo")}
    for run in runs:
        check_expected(run)
    by = {r.scenario: r for r in runs}
    unit = by["anomaly-torque-unit-error"]
    for s in unit.steps:
        assert "torque_nm" not in s.drift_fields.get("input", ())
        assert s.signals["prediction"] == "inconclusive"  # withheld: outputs of broken inputs
    assert [s.alerts["quality"] for s in unit.steps] == ["pending_confirmation", "raise"]
    offset = by["anomaly-calibration-offset"]
    assert [s.alerts["input"] for s in offset.steps[:2]] == ["pending_confirmation", "raise"]
    assert all(s.signals["quality"] == "ok" for s in offset.steps)  # in range: drift, not quality
    mature = offset.steps[-1]  # the concept path on mature labels is exercised
    assert mature.step == "labels-mature" and mature.decision.labels.status == "mature"
    assert load_report(monitor.paths, mature.report).signal("concept").n_current >= 40
    # a rerun in the same project gets its own workspace: nothing is suppressed as a duplicate
    again = world.prepare(paths)
    assert again.workspace.root != monitor.workspace.root
    rerun = again.run(next(s for s in world.scenarios if s.id == "anomaly-calibration-offset"))
    assert rerun.diagnoses == offset.diagnoses
    assert [s.alerts["input"] for s in rerun.steps] == [s.alerts["input"] for s in offset.steps]
    assert rerun.steps[0].alerts["input"] == "pending_confirmation"
    check_reports(monitor, runs)
    check_alerts(monitor, runs)
    check_no_training(before, paths)
    check_setup(paths, monitor)


# ----------------------------------------------------------------------------- O03-S2 fraud


def test_fraud_new_pattern_and_label_delay(tmp_path_factory: pytest.TempPathFactory, tmp_path: Path) -> None:
    """fraud-gen/1.1.0 (terminal compromise with small skimming withdrawals) is predicted by each frozen
    model in the serving app and its labels are disclosed through F01's ledger 7 days later: while the
    cohorts are immature the diagnosis is wait (no performance claim, X22); on mature cohorts the
    amount rule's degradation is confirmed (improvement case), the trained model's is not (review).
    Volume growth waits and, without a confirmed degradation, ends in review. The F01 replay refuses a
    project that is not marked as a replay copy."""
    from mlops_factory.data import fraud_generator as fg
    from mlops_factory.feedback.ledger import FeedbackLedger
    from mlops_factory.monitoring.scenarios import fraud, fraud_gen

    paths, models = _project(tmp_path_factory, "fraud_demo", tmp_path)
    before = factory_state(paths)
    with pytest.raises(ReplayRefused):
        fraud.new_pattern(paths, models["baseline"])
    with FeedbackLedger.open(paths) as ledger:
        assert ledger.versions(case="fraud_demo") == []
    check_no_training(before, paths)
    mark_replay_project(paths, reason="private test copy of the fraud fixture project (O03-S2)")
    for model in ("baseline", "comparison"):
        monitor, world = _world(paths, "fraud_demo", models[model])
        runs = run_all(monitor, [*world.scenarios, fraud.new_pattern(paths, models[model])])
        assert {r.scenario for r in runs} == {e.scenario for e in catalog.for_case("fraud_demo", model)}
        for run in runs:
            check_expected(run, model)
        by = {r.scenario: r for r in runs}
        pattern = by["fraud-new-pattern"]
        assert pattern.generator == fraud_gen.GENERATOR_VERSION == "fraud-gen/1.1.0"
        assert pattern.generator_source == fraud_gen.base_source_digest()
        days, mature = pattern.steps[:-1], pattern.steps[-1]
        for s in days:  # X22: signs of change during the label delay, nothing concluded
            assert s.signals["input"] == "drift" and s.signals["concept"] == "inconclusive"
            assert s.decision.labels.status == "immature" and s.decision.labels.mature == 0
            assert s.decision.rule == "drift-awaiting-labels"
        assert mature.decision.labels.status == "mature" and mature.as_of > days[-1].as_of
        assert (mature.signals["concept"] == "drift") == (model == "baseline")
        growth = by["fraud-volume-growth"]
        assert growth.steps[-1].decision.labels.status == "mature"
        assert growth.steps[-1].signals["concept"] != "drift"  # maturity alone is not a degradation
        # like with like: the reference and the judged windows carry labels in the same state (the
        # generator's 14-day corrections due on both sides); then volume growth shows no degradation
        # beyond the margin, while the amount rule's degradation under the new pattern remains
        margin = settings("fraud_demo").max_degradation
        assert margin is not None and fraud.LABEL_STATE in monitor.prepared.concept["source"]
        for r in (growth, pattern):
            assert r.steps[-1].as_of - r.steps[-2].as_of >= fraud.CORRECTIONS_DUE
        assert concept_delta(monitor, growth) > -margin
        if model == "baseline":
            assert concept_delta(monitor, pattern) < -margin
        check_reports(monitor, runs)
        check_alerts(monitor, runs)
        if model == "baseline":
            check_setup(paths, monitor)
    assert fg.GENERATOR_VERSION == "fraud-gen/1.0.0" and fraud_gen.BASE_VERSION == fg.GENERATOR_VERSION
    tx11, _ = fraud_gen.generate(fraud.WORLD, fraud.PATTERN)
    tx10, _ = fg.generate(fraud.WORLD)
    assert int((tx11["fraud_scenario"] == "terminal_skimming").sum()) > 0
    assert int((tx10["fraud_scenario"] == "terminal_skimming").sum()) == 0
    # the replayed predictions are recorded and labelled through F01, never bound to train/dev rows
    with FeedbackLedger.open(paths) as ledger:
        assert len(ledger.versions(case="fraud_demo")) > 0
        assert ledger.bindings("fraud_demo") == {}
    after = changes(before, factory_state(paths))
    assert after["tables"] == [] and all(
        f.startswith(("monitoring/drift/", "replays/")) for f in after["files"]
    )


# ----------------------------------------------------------------------------- O03-S3 forecast


def test_forecast_seasonality_is_not_drift(tmp_path_factory: pytest.TempPathFactory, tmp_path: Path) -> None:
    """X21: windows of daytime hours show no drift against the same weekday-hours of the seasonal
    baseline, while the comparison without the seasonal baseline detects the difference; both reports
    are stored and told apart. A weather sensor outage is a quality failure (quarantine) and a demand
    level shift is confirmed as a degradation on mature labels (improvement case)."""
    paths, models = _project(tmp_path_factory, "forecast_demo", tmp_path)
    before = factory_state(paths)
    monitor, world = _world(paths, "forecast_demo", models["baseline"])
    assert monitor.config.season_column == "hour_of_week" and monitor.baseline.seasonal_inputs
    runs = run_all(monitor, world.scenarios)
    assert {r.scenario for r in runs} == {e.scenario for e in catalog.for_case("forecast_demo")}
    for run in runs:
        check_expected(run)
    by = {r.scenario: r for r in runs}
    for s in by["forecast-daily-season"].steps:
        assert s.global_report is not None and s.global_report != s.report
        seasonal, plain = load_report(monitor.paths, s.report), load_report(monitor.paths, s.global_report)
        assert (seasonal.baseline_mode, plain.baseline_mode) == ("seasonal", "global")
        assert seasonal.window.digest == plain.window.digest  # the same window, two comparisons
        assert s.signals["input"] == s.signals["prediction"] == "no_drift"
        assert s.global_signals is not None and s.global_signals["prediction"] == "drift"
        assert s.global_drift_fields is not None and "prediction" in s.global_drift_fields["prediction"]
        assert set(s.alerts.values()) == {"none"}  # the configured (seasonal) check raises nothing
    for s in by["forecast-demand-level-shift"].steps:
        assert s.decision.labels.status == "mature"
    check_reports(monitor, runs)
    check_alerts(monitor, runs)
    check_no_training(before, paths)
    check_setup(paths, monitor)


# ----------------------------------------------------------------------------- O03-S4 recommendation


def test_recommendation_catalog_drift(tmp_path_factory: pytest.TempPathFactory, tmp_path: Path) -> None:
    """Year-end catalog drift (new seasonal items, synthesized from dev) and a stock-out are reported as
    a basket (label prior) drift for review; a new-customer surge shows as cold-start input drift and a
    rising popularity-fallback rate; coverage, cold-start and fallback rates are reported per window."""
    paths, models = _project(tmp_path_factory, "recommendation_demo", tmp_path)
    before = factory_state(paths)
    monitor, world = _world(paths, "recommendation_demo", models["baseline"])
    runs = run_all(monitor, world.scenarios)
    assert {r.scenario for r in runs} == {e.scenario for e in catalog.for_case("recommendation_demo")}
    for run in runs:
        check_expected(run)
    by = {r.scenario: r for r in runs}

    def extra(scenario: str, key: str) -> float:
        return float(np.mean([s.extras[key] for s in by[scenario].steps]))

    for run in runs:
        for s in run.steps:
            assert set(s.extras) == {
                "catalog_coverage",
                "cold_start_rate",
                "fallback_rate",
                "basket_unseen_share",
                "out_of_stock_recommended_share",
            }
            assert 0.0 < s.extras["catalog_coverage"] <= 1.0
    control = "recommendation-no-drift"
    assert (
        extra("recommendation-year-end", "basket_unseen_share") > extra(control, "basket_unseen_share") + 0.2
    )
    assert (
        extra("recommendation-new-customer-surge", "cold_start_rate")
        > extra(control, "cold_start_rate") + 0.2
    )
    assert extra("recommendation-new-customer-surge", "fallback_rate") > extra(control, "fallback_rate") + 0.2
    assert extra("recommendation-stock-out", "out_of_stock_recommended_share") > 0.0
    assert extra(control, "out_of_stock_recommended_share") == 0.0
    for s in by["recommendation-year-end"].steps:
        assert s.signals["input"] == "no_drift"  # the requests did not change, the baskets did
    assert monitor.baseline.concept is None  # the ranking concept metric is not implemented (O02)
    check_reports(monitor, runs)
    check_alerts(monitor, runs)
    check_no_training(before, paths)
    check_setup(paths, monitor)


# ----------------------------------------------------------------------------- O03-S5 vision


def test_vision_capture_shift(tmp_path_factory: pytest.TempPathFactory, tmp_path: Path) -> None:
    """Brightness, contrast, rotation and class prior changes are detected (input or prediction drift)
    and wait for the labelled audit sample; the audit then decides: a degradation (rotation) becomes an
    improvement case, no degradation (brightness, contrast, class prior) stays a review."""
    paths, models = _project(tmp_path_factory, "vision_demo", tmp_path)
    before = factory_state(paths)
    monitor, world = _world(paths, "vision_demo", models["baseline"])
    runs = run_all(monitor, world.scenarios)
    assert {r.scenario for r in runs} == {e.scenario for e in catalog.for_case("vision_demo")}
    for run in runs:
        check_expected(run)
    for run in runs:
        audit = run.steps[-1]
        assert audit.step == "audit-sample" and audit.as_of > run.steps[-2].as_of
        assert audit.decision.labels.status == "mature" and audit.decision.labels.pending > 0
        assert all(s.decision.labels.status == "immature" for s in run.steps[:-1])
    by = {r.scenario: r for r in runs}
    assert by["vision-rotation"].steps[-1].signals["concept"] == "drift"
    assert by["vision-brightness"].steps[-1].signals["concept"] == "no_drift"
    assert by["vision-class-prior"].steps[-1].signals["label_prior"] == "drift"
    check_reports(monitor, runs)
    check_alerts(monitor, runs)
    check_no_training(before, paths)
    check_setup(paths, monitor)


# ----------------------------------------------------------------------------- O03-S6 nlp


def test_nlp_vocabulary_and_language_shift(tmp_path_factory: pytest.TempPathFactory, tmp_path: Path) -> None:
    """A new scam vocabulary drifts the unknown-token rate (lengths unchanged), longer messages drift
    the lengths (vocabulary unchanged), an out-of-scope language is a quality failure (quarantine).
    No text reaches a report or a run record."""
    from mlops_factory.monitoring.scenarios import transforms

    paths, models = _project(tmp_path_factory, "nlp_demo", tmp_path)
    before = factory_state(paths)
    monitor, world = _world(paths, "nlp_demo", models["baseline"])
    runs = run_all(monitor, world.scenarios)
    assert {r.scenario for r in runs} == {e.scenario for e in catalog.for_case("nlp_demo")}
    for run in runs:
        check_expected(run)
    by = {r.scenario: r for r in runs}
    for s in by["nlp-out-of-scope-language"].steps:
        assert s.verdict == "quality_failure" and "scope" in s.quality_failed
    vocab = by["nlp-new-scam-vocabulary"].steps[-1]  # the concept path on mature labels
    assert vocab.step == "labels-mature" and vocab.decision.labels.status == "mature"
    assert load_report(monitor.paths, vocab.report).signal("concept").n_current >= 30
    forbidden = (*transforms.OUT_OF_SCOPE_TEXTS, *(w for w in transforms.NEW_SCAM_WORDS if len(w) > 3))
    check_reports(monitor, runs, forbidden)
    check_alerts(monitor, runs)
    check_no_training(before, paths)
    check_setup(paths, monitor)


# ----------------------------------------------------------------------------- O03-S7


def oracle(signals: dict[str, str], status: str, policy: str) -> str:
    """The diagnosis the design prescribes, written independently of `diagnosis.RULES`."""
    drifting = any(signals[k] == "drift" for k in ("input", "prediction", "label_prior"))
    if signals["quality"] == "failed":
        return "quarantine"
    if signals["concept"] == "drift":
        return "improvement_case" if status in ("mature", "partial") else "review"
    if signals["operational"] == "failed":
        return "review"
    pending = status in ("immature", "partial", "insufficient_coverage")
    if drifting and policy == "confirm_with_labels" and pending and signals["concept"] == "inconclusive":
        return "wait"
    return "review" if drifting else "keep_monitoring"


def sig(**changed: str) -> dict[str, str]:
    base = {"quality": "ok", "input": "no_drift", "prediction": "no_drift", "label_prior": "no_drift"}
    return {**base, "concept": "inconclusive", "operational": "ok", **changed}


C, R = "confirm_with_labels", "review"
EDGE_CASES: list[tuple[dict[str, str], str, str, str]] = [
    # (signals, label status, on_drift, expected) - hand-written rows, both directions
    (sig(concept="drift"), "mature", R, "improvement_case"),
    (sig(concept="drift"), "partial", R, "improvement_case"),
    (sig(concept="drift"), "insufficient_coverage", R, "review"),
    (sig(concept="drift"), "immature", C, "review"),
    (sig(concept="drift"), "not_tracked", R, "review"),
    (sig(concept="drift", operational="failed"), "mature", R, "improvement_case"),
    (sig(quality="failed", concept="drift"), "mature", R, "quarantine"),
    (sig(input="drift"), "immature", C, "wait"),
    (sig(input="drift"), "partial", C, "wait"),
    (sig(prediction="drift"), "insufficient_coverage", C, "wait"),
    (sig(label_prior="drift"), "partial", C, "wait"),
    (sig(input="drift"), "mature", C, "review"),
    (sig(input="drift", concept="no_drift"), "partial", C, "review"),
    (sig(input="drift"), "immature", R, "review"),
    (sig(input="drift", operational="failed"), "immature", C, "review"),
    (sig(operational="failed"), "mature", R, "review"),
    (sig(), "immature", C, "keep_monitoring"),
    (sig(concept="no_drift", operational="inconclusive"), "mature", R, "keep_monitoring"),
]


def _all_evidence() -> list[diagnosis.Evidence]:
    health, drift = diagnosis.HEALTH_VERDICTS, diagnosis.DRIFT_VERDICTS
    out = []
    for q, i, p, lp, c, o in itertools.product(health, drift, drift, drift, drift, health):
        signals = {
            "quality": q,
            "input": i,
            "prediction": p,
            "label_prior": lp,
            "concept": c,
            "operational": o,
        }
        for status in diagnosis.LABEL_STATUSES:
            mature = 0 if status in ("immature", "unknown", "not_tracked", "insufficient_coverage") else 50
            for policy in diagnosis.ON_DRIFT:
                out.append(diagnosis.Evidence(signals, diagnosis.LabelState(status, mature, 10), policy))
    return out


def test_drift_alone_never_retrains_or_promotes(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    """Every combination of signal verdicts, label states and policies gets exactly the diagnosis of an
    independent oracle (and hand-written edge rows): an improvement case needs a degradation on mature
    labels, never a drift signal alone; a concept drift without mature labels is reviewed, never
    reported as nothing flagged; a quality failure is always quarantined. Replaying every anomaly
    scenario writes only into the replay workspace: no training run, candidate, release, permit, route
    or snapshot appears, the live drift paths stay empty, and a raised incident only asks for a
    diagnosis."""
    evidence = _all_evidence()
    assert len(evidence) == 3 * 3**4 * 3 * len(diagnosis.LABEL_STATUSES) * len(diagnosis.ON_DRIFT)
    mismatches = 0
    counts: dict[str, int] = dict.fromkeys(diagnosis.DIAGNOSES, 0)
    for ev in evidence:
        d = diagnosis.diagnose(ev)
        counts[d.diagnosis] += 1
        mismatches += d.diagnosis != oracle(dict(ev.signals), ev.labels.status, ev.on_drift)
        assert d.effect == "diagnostic_only" and d.rule != "unclassified"
        assert not set(d.next_step.split()) & {"retrain", "promote", "rollback"}
        assert d.requires_human == (d.diagnosis in ("review", "improvement_case"))
        if d.diagnosis == "keep_monitoring":
            assert "drift" not in ev.signals.values() and "failed" not in ev.signals.values()
    assert mismatches == 0
    for signals, status, policy, want in EDGE_CASES:
        ev = diagnosis.Evidence(
            signals, diagnosis.LabelState(status, 0 if status == "immature" else 50, 5), policy
        )  # type: ignore[arg-type]
        assert diagnosis.diagnose(ev).diagnosis == want == oracle(signals, status, policy), (signals, status)
    assert all(counts[k] > 0 for k in diagnosis.DIAGNOSES)
    assert not set(diagnosis.DIAGNOSES) & set(diagnosis.FORBIDDEN_EFFECTS)
    assert [r["id"] for r in diagnosis.rules_table()][-1] == "unclassified"
    assert {e.final for e in catalog.EXPECTED.values()} <= set(diagnosis.DIAGNOSES)
    assert {e.kind for e in catalog.EXPECTED.values()} <= set(catalog.KINDS)

    # only covered, mature labels may feed a concept check (F01 watermark and coverage)
    rule = LabelRule("fraud_demo", timedelta(days=7), "contract", "-", "binary", "synthetic_truth")
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    times = [t0 + timedelta(hours=i) for i in range(10)]
    seen = np.array([True] * 7 + [False] * 3)
    mask, state = rule_maturity(times, rule, t0 + timedelta(days=9), observed=seen, min_coverage=0.9)
    assert (state.status, int(mask.sum()), state.mature) == ("insufficient_coverage", 0, 0)
    mask, state = rule_maturity(times, rule, t0 + timedelta(days=9), observed=seen, min_coverage=0.7)
    assert (state.status, int(mask.sum())) == ("mature", 7)
    mask, state = rule_maturity(times, rule, t0 + timedelta(days=7, hours=4, minutes=30), min_coverage=0.9)
    assert (state.status, int(mask.sum())) == ("partial", 5)
    mask, state = rule_maturity(times, rule, t0 + timedelta(days=1))
    assert (state.status, int(mask.sum())) == ("immature", 0)

    # a full anomaly replay changes nothing outside its replay workspace
    paths, models = _project(tmp_path_factory, "anomaly_demo", tmp_path)
    mlflow_before = {p.relative_to(paths.mlflow).as_posix() for p in paths.mlflow.rglob("*") if p.is_file()}
    before = factory_state(paths)
    monitor, world = _world(paths, "anomaly_demo", models["baseline"])
    with pytest.raises(ReplayRefused):  # a replay monitors only configs marked as simulated values
        Monitor(monitor.workspace, default_config("anomaly_demo"), monitor.baseline, monitor.prepared)
    runs = run_all(monitor, world.scenarios)
    assert any(s.decision.diagnosis == "review" for r in runs for s in r.steps)
    assert any("raise" in s.alerts.values() for r in runs for s in r.steps)
    check_no_training(before, paths)
    assert not (paths.factory / "monitoring" / "drift").exists()
    assert not (paths.factory / "reports" / "drift").exists()
    mlflow_after = {p.relative_to(paths.mlflow).as_posix() for p in paths.mlflow.rglob("*") if p.is_file()}
    assert mlflow_after == mlflow_before
    written = [p for p in monitor.workspace.root.rglob("*") if p.is_file()]
    assert written and not [p for p in written if p.suffix in (".pkl", ".pickle", ".joblib")]
    check_alerts(monitor, runs)
