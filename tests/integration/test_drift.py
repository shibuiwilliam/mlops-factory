"""Drift detection foundation (O02): six separate signals, false alarms measured out of sample, power
on injected shifts, inconclusive small windows and immature labels, quality vs drift (X13),
cooldown/dedup, traceable aggregate-only reports, and the review regressions (O02-R1..R10).

The data are synthetic (seeded) windows in the formats the factory produces: exported PredictionEvents
(S02), completed batch jobs of S03's runner (in process, with a stand-in predictor), and dev frames
whose row ids are registered in a temporary project's split assignment.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import shutil
import sqlite3
import stat
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from mlops_factory.canonical import digest_file, digest_json
from mlops_factory.contracts.base import Role, Unknown
from mlops_factory.contracts.manifests import FeedbackEvent, InputRef, ModelRef, PredictionEvent
from mlops_factory.interfaces.batch import BatchRequest, BatchResult
from mlops_factory.interfaces.predictor import InvalidInput, PredictorInfo
from mlops_factory.monitoring.drift.alerts import AlertError, AlertLedger
from mlops_factory.monitoring.drift.baseline import Baseline, BaselineError, build_baseline
from mlops_factory.monitoring.drift.calibrate import (
    CalibrationError,
    PowerCheck,
    calibrate,
    observed_false_alarms,
)
from mlops_factory.monitoring.drift.config import (
    ConfigError,
    MonitoringConfig,
    decide,
    default_config,
    load_config,
    store_config,
)
from mlops_factory.monitoring.drift.guard import AcceptanceRefused, check_reference_file, check_split_rows
from mlops_factory.monitoring.drift.report import (
    SIGNAL_KINDS,
    DriftReport,
    SignalResult,
    load_report,
    store_report,
    verify_sources,
)
from mlops_factory.monitoring.drift.signals import check
from mlops_factory.monitoring.drift.windows import (
    LabelCohort,
    Window,
    WindowError,
    cohort_from_arrays,
    cohort_from_feedback,
    window_from_batch,
    window_from_events,
    window_from_exported_events,
    window_from_frame,
)
from mlops_factory.paths import FactoryPaths

REPO = Path(__file__).resolve().parents[2]
T0 = datetime(2026, 11, 15, tzinfo=UTC)
CAP = 0.05  # false-alarm cap per signal and window
N = 500  # declared window size (calibration, power)
CAND = "sha256:" + "a" * 64
RELEASE = "rel-drift-test"
TYPES, CHANNELS = ["L", "M", "H"], ["web", "app", "shop"]
FIT, HELD, SHIFTED = range(100, 140), range(140, 180), range(180, 220)
S_FIT, S_HELD = range(200, 240), range(240, 280)
HUMAN = {  # human-owned values, decided before the calibration
    "min_mature_labels": 500,
    "concept.max_degradation": 0.1,
    "quality.max_missing_rate_increase": 0.05,
    "quality.max_unknown_rate": 0.05,
    "quality.max_out_of_range_rate": 0.01,
    "quality.max_rejected_rate": 0.02,
    "operational.max_error_rate": 0.02,
    "operational.max_p95_latency_ms": 200.0,
}


# ---------------------------------------------------------------- synthetic case


def make_config(*, season: bool = False) -> MonitoringConfig:
    data = default_config("anomaly_demo").model_dump(mode="python")
    unknown = data["concept"]["max_degradation"]
    data.update(
        inputs=[
            {"name": "x1", "kind": "numeric"},
            {"name": "x2", "kind": "numeric"},
            {"name": "x3", "kind": "numeric"},
            {"name": "x4", "kind": "numeric", "valid_range": (-10.0, 10.0)},
            {"name": "type", "kind": "categorical", "categories": TYPES, "max_unknown_rate": 0.0},
            {"name": "channel", "kind": "categorical", "max_unknown_rate": 0.2},
        ],
        outputs=[
            {"name": "score", "kind": "numeric"},
            {
                "name": "review",
                "kind": "categorical",
                "categories": ["false", "true"],
                "max_unknown_rate": 0.0,
            },
        ],
        label={"name": "label", "kind": "categorical", "categories": ["0", "1"], "max_unknown_rate": 0.0},
        concept={
            "metric": "average_precision",
            "resamples": 200,
            "seed": 7,
            "level": 0.95,
            "max_degradation": unknown,
        },
        season_column="hour" if season else None,
        notes=["synthetic test case (O02)"],
    )
    return MonitoringConfig.model_validate(data)


def human(config: MonitoringConfig, **extra: Any) -> MonitoringConfig:
    return decide(
        config,
        {**HUMAN, **extra},
        decided_by="local-operator",
        role=Role.model_operator,
        decided_at=T0,
        reason="test limits for the synthetic case",
    )


def rid(tag: str, seed: int, n: int) -> list[str]:
    return [f"{tag}-{seed}-{i}" for i in range(n)]


def make_inputs(
    rng: np.random.Generator,
    n: int,
    *,
    ids: Sequence[str] | None = None,
    x1_mean: float = 0.0,
    x2_sd: float = 1.0,
    x3_mean: float = 0.0,
    type_p: Sequence[float] = (0.6, 0.3, 0.1),
    unseen: float = 0.0,
    unseen_value: str = "newchan",
    season: str | None = None,
) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "row_id": list(ids) if ids is not None else [f"w-{i}" for i in range(n)],
            "x1": rng.normal(x1_mean, 1.0, n),
            "x2": rng.normal(0.0, x2_sd, n),
            "x3": rng.normal(x3_mean, 1.0, n),
            "x4": rng.normal(0.0, 1.0, n),
            "type": rng.choice(TYPES, n, p=list(type_p)),
        }
    )
    channel = rng.choice(CHANNELS, n, p=[0.5, 0.3, 0.2]).astype(object)
    channel[rng.random(n) < unseen] = unseen_value
    df["channel"] = channel
    if season is not None:
        df["hour"] = season
    return df


def score_of(df: pd.DataFrame) -> np.ndarray:
    """The stand-in model: it scores whatever it is given (missing or non-numeric values count as 0)."""

    def col(name: str) -> np.ndarray:
        if name not in df.columns:
            return np.zeros(len(df))
        return np.asarray(pd.to_numeric(df[name], errors="coerce").fillna(0.0), dtype=float)

    return np.asarray(0.8 * col("x1") + 0.6 * col("x2"))


def outputs_of(df: pd.DataFrame, shift: float = 0.0) -> pd.DataFrame:
    s = score_of(df) + shift
    return pd.DataFrame({"score": s, "review": s > 1.5})


def labels_of(
    rng: np.random.Generator, score: np.ndarray, *, related: bool = True, bias: float = -3.0
) -> np.ndarray:
    p = 1.0 / (1.0 + np.exp(-(3.0 * score + bias)))
    if not related:  # same prevalence, no relation to the score (concept change)
        p = np.full(len(score), float(p.mean()))
    return (rng.random(len(score)) < p).astype(np.int64)


CONFIG0 = make_config()


def serving(
    df: pd.DataFrame, out: pd.DataFrame | None = None, *, hour: int | None = None, **kw: Any
) -> Window:
    span = (
        {} if hour is None else {"start": T0 + timedelta(hours=hour), "end": T0 + timedelta(hours=hour + 1)}
    )
    return window_from_frame(
        CONFIG0, df, outputs=outputs_of(df) if out is None else out, split="serving", **span, **kw
    )


def dev_window(
    paths: FactoryPaths, k: int, *, tag: str = "dev", config: MonitoringConfig = CONFIG0, **kw: Any
) -> tuple[Window, LabelCohort]:
    rng = np.random.default_rng(k)
    df = make_inputs(rng, N, ids=rid(tag, k, N), **kw)
    w = window_from_frame(config, df, outputs=outputs_of(df), split="dev", paths=paths)
    s = score_of(df)
    return w, cohort_from_arrays(w, labels_of(rng, s), s)


def seasonal_dev(paths: FactoryPaths, config: MonitoringConfig, k: int) -> Window:
    night = k % 2 == 1
    rng = np.random.default_rng(k)
    df = make_inputs(
        rng, N, ids=rid("sdev", k, N), x1_mean=1.0 if night else 0.0, season="night" if night else "day"
    )
    return window_from_frame(config, df, outputs=outputs_of(df), split="dev", paths=paths)


def write_assignment(paths: FactoryPaths, case: str, splits: Mapping[str, Sequence[str]]) -> None:
    rows = [(r, s) for s, ids in splits.items() for r in ids]
    target = paths.data / "splits" / case / "assignment.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["row_id", "split"]).to_parquet(target, index=False)


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> FactoryPaths:
    paths = FactoryPaths(tmp_path_factory.mktemp("drift"))
    dev = [
        r
        for ks, tag in ((FIT, "dev"), (HELD, "dev"), (SHIFTED, "dev"), (S_FIT, "sdev"), (S_HELD, "sdev"))
        for k in ks
        for r in rid(tag, k, N)
    ]
    write_assignment(
        paths,
        "anomaly_demo",
        {
            "train": rid("ref", 1, 6000) + rid("sref-day", 2, 3000) + rid("sref-night", 2, 3000),
            "dev": dev,
            "acceptance": rid("acc", 9, 300),
        },
    )
    return paths


@pytest.fixture(scope="module")
def baseline(project: FactoryPaths) -> Baseline:
    rng = np.random.default_rng(1)
    ref = make_inputs(rng, 6000, ids=rid("ref", 1, 6000))
    s = score_of(ref)
    y = labels_of(rng, s)
    return build_baseline(
        CONFIG0,
        ref,
        split="train",
        paths=project,
        outputs=outputs_of(ref),
        labels=y,
        predictions_for_concept=s,
        created_at=T0,
    )


@pytest.fixture(scope="module")
def fit(project: FactoryPaths) -> list[tuple[Window, LabelCohort]]:
    return [dev_window(project, k) for k in FIT]


@pytest.fixture(scope="module")
def held(project: FactoryPaths) -> list[tuple[Window, LabelCohort]]:
    return [dev_window(project, k) for k in HELD]


def _calibrate(
    config: MonitoringConfig, baseline: Baseline, fit: Any, held: Any, **kw: Any
) -> MonitoringConfig:
    return calibrate(
        config,
        baseline,
        [w for w, _ in fit],
        [w for w, _ in held],
        fit_cohorts=[c for _, c in fit],
        held_out_cohorts=[c for _, c in held],
        false_alarm_cap=CAP,
        calibrated_at=T0,
        calibrated_by="o02-test",
        **kw,
    )


@pytest.fixture(scope="module")
def calibrated(baseline: Baseline, fit: Any, held: Any) -> MonitoringConfig:
    """Human limits first (v2), then the statistical thresholds from no-drift dev windows (v3)."""
    return _calibrate(human(CONFIG0), baseline, fit, held)


# ---------------------------------------------------------------- online records


def make_events(
    df: pd.DataFrame,
    out: pd.DataFrame,
    *,
    start: datetime = T0,
    errors: float = 0.0,
    rejected: float = 0.0,
    latency_ms: float = 20.0,
    seed: int = 0,
    prefix: str = "p",
    secret: str = "",
    release: str = RELEASE,
) -> list[PredictionEvent]:
    rng = np.random.default_rng(seed)
    events = []
    for i in range(len(df)):
        pid = f"{prefix}-{i:06d}.0"
        u = rng.random()
        status = "error" if u < errors else ("rejected" if u < errors + rejected else "ok")
        ok = status == "ok"
        row = df.iloc[i]
        output: dict[str, Any] = (
            {"score": float(out["score"].iloc[i]), "review": bool(out["review"].iloc[i])}
            if ok
            else {"error": "timeout" if status == "error" else "invalid_input"}
        )
        if secret and ok:
            output["note"] = secret  # an undeclared output field: never part of a report
        events.append(
            PredictionEvent(
                schema_version="factory.prediction/v1",
                prediction_id=pid,
                request_id=f"r-{prefix}-{i:06d}",
                idempotency_key=f"{secret or 'ik'}-{prefix}-{i}",
                case="anomaly_demo",
                release_id=release,
                candidate=CAND,
                model=ModelRef(name="toy", version=1, artifact_digest="sha256:" + "b" * 64),
                route_generation=0,
                input_ref=InputRef(
                    uri=f"urn:factory:input:{prefix}-{i}", digest=digest_json({"i": i, "p": prefix})
                ),
                feature_summary={k: float(row[k]) for k in ("x1", "x2", "x3", "x4")} if ok else {},
                output=output,
                latency_ms=float(latency_ms * (1 + rng.random())) if ok else 5.0,
                status=status,
                event_at=start + timedelta(seconds=i),
                recorded_at=start + timedelta(seconds=i),
            )
        )
    return events


def make_feedback(
    events: Sequence[PredictionEvent],
    labels: np.ndarray,
    *,
    maturity: str = "mature",
    at: datetime = T0 + timedelta(days=1),
    version: int = 1,
) -> list[FeedbackEvent]:
    ok = [e for e in events if e.status == "ok"]
    return [
        FeedbackEvent(
            schema_version="factory.feedback/v1",
            feedback_id=f"f-{e.prediction_id}-v{version}",
            prediction_id=e.prediction_id,
            label=int(y),
            source="synthetic_truth",
            observed_at=at,
            recorded_at=at,
            version=version,
            corrects=None if version == 1 else f"f-{e.prediction_id}-v{version - 1}",
            maturity=maturity,  # type: ignore[arg-type]
        )
        for e, y in zip(ok, labels, strict=False)
    ]


def online_case(
    config: MonitoringConfig,
    baseline: Baseline,
    *,
    seed: int,
    n: int = 2000,
    inputs: dict[str, Any] | None = None,
    out_shift: float = 0.0,
    related: bool = True,
    bias: float = -3.0,
    errors: float = 0.0,
    rejected: float = 0.0,
    latency_ms: float = 20.0,
) -> DriftReport:
    rng = np.random.default_rng(seed)
    df = make_inputs(rng, n, **(inputs or {}))
    out = outputs_of(df, out_shift)
    events = make_events(df, out, errors=errors, rejected=rejected, latency_ms=latency_ms, seed=seed)
    ok_idx = [i for i, e in enumerate(events) if e.status == "ok"]
    y = labels_of(rng, score_of(df)[ok_idx], related=related, bias=bias)
    window = window_from_events(config, events, release_id=RELEASE)
    cohort = cohort_from_feedback(
        window, events, make_feedback(events, y), as_of=T0 + timedelta(days=2), prediction_field="score"
    )
    return check(window, baseline, config, labels=cohort, created_at=T0 + timedelta(days=2))


def flagged(report: DriftReport) -> set[str]:
    return {s.kind for s in report.signals if s.verdict in ("drift", "failed")}


def drift_fields(signal: SignalResult) -> list[str]:
    return sorted(f.field for f in signal.fields if f.verdict == "drift")


# ---------------------------------------------------------------- O02-S1


def test_signals_are_kept_separate(baseline: Baseline, calibrated: MonitoringConfig) -> None:
    cfg = calibrated
    clean = online_case(cfg, baseline, seed=11)
    assert [s.kind for s in clean.signals] == list(SIGNAL_KINDS)
    assert {s.kind: s.verdict for s in clean.signals} == {
        "quality": "ok",
        "input": "no_drift",
        "prediction": "no_drift",
        "label_prior": "no_drift",
        "concept": "no_drift",
        "operational": "ok",
    }
    assert clean.verdict == "no_drift" and clean.diagnoses == ["continue_monitoring"]
    # online records do not carry categorical inputs: reported as not recorded, never guessed
    assert any("not recorded by this source: channel,type" in r for r in clean.signal("input").reasons)

    # each injected problem moves exactly its own signal
    covariate = online_case(cfg, baseline, seed=12, inputs={"x3_mean": 0.6})  # x3 is not used by the model
    assert flagged(covariate) == {"input"} and drift_fields(covariate.signal("input")) == ["x3"]
    assert (
        "review_input_drift" in covariate.diagnoses
        and "confirm_with_mature_labels" not in covariate.diagnoses
    )

    prediction = online_case(cfg, baseline, seed=13, out_shift=0.6)  # same inputs, shifted scores
    assert flagged(prediction) == {"prediction"}
    assert "score" in drift_fields(prediction.signal("prediction"))

    concept = online_case(cfg, baseline, seed=14, related=False)  # same inputs/prevalence, no relation
    assert flagged(concept) == {"concept"}
    assert concept.signal("concept").fields[0].stats[1].value < -0.1  # oriented delta of average precision
    assert "propose_improvement_case" in concept.diagnoses

    prior = online_case(cfg, baseline, seed=15, bias=-1.5)  # more positives, same relation
    assert "label_prior" in flagged(prior)
    assert flagged(prior) - {"concept"} == {"label_prior"}  # AP depends on prevalence; nothing else moves

    ops = online_case(cfg, baseline, seed=16, errors=0.06, latency_ms=400.0)
    assert flagged(ops) == {"operational"}
    assert {f.field: f.verdict for f in ops.signal("operational").fields} == {
        "errors": "failed",
        "latency": "failed",
    }
    assert ops.diagnoses == ["investigate_operations"]

    rejected = online_case(cfg, baseline, seed=17, rejected=0.08)
    assert flagged(rejected) == {"quality"} and rejected.signal("input").verdict == "no_drift"
    assert rejected.verdict == "quality_failure"

    # the vocabularies are separate: a quality or operational signal cannot say "drift"
    for kind in ("quality", "operational"):
        with pytest.raises(ValidationError):
            SignalResult(kind=kind, verdict="drift", n_current=1, reasons=["x"])
    with pytest.raises(ValidationError):
        SignalResult(kind="input", verdict="failed", n_current=1, reasons=["x"])
    assert {r.effect for r in (clean, covariate, prediction, concept, prior, ops, rejected)} == {
        "diagnostic_only"
    }


# ---------------------------------------------------------------- O02-S2


def test_false_alarm_rate_on_no_drift_windows(
    tmp_path: Path,
    project: FactoryPaths,
    baseline: Baseline,
    calibrated: MonitoringConfig,
    fit: Any,
    held: Any,
) -> None:
    # the default config starts unknown: statistics are reported but nothing is called no_drift/drift
    report0 = check(fit[0][0], baseline, CONFIG0, created_at=T0)
    assert report0.signal("input").verdict == "inconclusive"
    assert report0.signal("input").fields[0].stats[0].value is not None
    assert "calibrate_thresholds" in report0.diagnoses

    cal = calibrated.calibration
    assert calibrated.status == "calibrated" and calibrated.version == 3
    assert cal is not None and cal.false_alarm_cap == CAP and cal.window_rows == N
    assert (cal.fit_windows, cal.held_out_windows) == (len(FIT), len(HELD))
    assert cal.baseline == baseline.content_digest()
    assert set(cal.signals) == {"quality", "input", "prediction", "label_prior"} and cal.not_calibrated == {}
    assert all(s.held_out_false_alarm_rate <= CAP for s in cal.signals.values())
    assert "held-out" in cal.rule and "holm" in cal.rule and calibrated.multiplicity == "holm"

    # A/A windows the calibration never saw (other seeds, same distribution): at or below the cap
    windows = [serving(make_inputs(np.random.default_rng(k), N)) for k in range(1000, 1200)]
    cohorts = []
    for w, k in zip(windows[:100], range(1000, 1100), strict=True):
        rng = np.random.default_rng(k)
        s = score_of(make_inputs(rng, N))
        cohorts.append(cohort_from_arrays(w, labels_of(rng, s), s))
    rates = observed_false_alarms(calibrated, baseline, windows, cohorts)
    assert set(rates) == {"quality", "input", "prediction", "label_prior"}
    assert all(rate <= CAP for rate in rates.values()), rates
    no_drift = sum(
        check(w, baseline, calibrated, created_at=T0).signal("input").verdict == "no_drift"
        for w in windows[:50]
    )
    assert no_drift >= 45  # verdicts are decided, not left inconclusive

    # calibration refuses too few, unverified, simulated or overlapping windows
    fw, hw = [w for w, _ in fit], [w for w, _ in held]
    kw: dict[str, Any] = {"false_alarm_cap": CAP, "calibrated_at": T0, "calibrated_by": "t"}
    with pytest.raises(CalibrationError, match="cannot resolve"):
        calibrate(CONFIG0, baseline, fw[:10], hw, **kw)
    with pytest.raises(CalibrationError, match="split"):
        calibrate(CONFIG0, baseline, [*fw[:-1], windows[0]], hw, **kw)  # a serving window
    with pytest.raises(CalibrationError, match="simulated"):
        calibrate(CONFIG0, baseline, [*fw[:-1], dataclasses.replace(fw[-1], simulated=True)], hw, **kw)
    with pytest.raises(CalibrationError, match="must not include"):
        calibrate(CONFIG0, baseline, fw, [*hw[:-1], fw[0]], **kw)

    # the calibrated version is protected: written once, a changed threshold needs a new version
    paths = FactoryPaths(tmp_path)
    store_config(paths, CONFIG0)
    v2 = human(CONFIG0)
    store_config(paths, v2)
    d3, p3 = store_config(paths, calibrated)
    assert calibrated.parent == v2.content_digest()
    assert not p3.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)
    tampered = calibrated.model_copy(update={"input": calibrated.input.model_copy(update={"psi": 9.0})})
    with pytest.raises(ConfigError):
        store_config(paths, tampered)
    assert load_config(paths, "anomaly_demo").content_digest() == d3
    orphan = human(calibrated).model_copy(update={"parent": "sha256:" + "f" * 64})
    with pytest.raises(ConfigError, match="parent"):
        store_config(paths, orphan)

    # optional seasonal reference: an ordinary seasonal level is not drift, the global comparison sees it
    s_cfg = human(make_config(season=True))
    rng = np.random.default_rng(2)
    ref = pd.concat(
        [
            make_inputs(rng, 3000, ids=rid("sref-day", 2, 3000), season="day"),
            make_inputs(rng, 3000, ids=rid("sref-night", 2, 3000), x1_mean=1.0, season="night"),
        ]
    )
    s_base = build_baseline(s_cfg, ref, split="train", paths=project, outputs=outputs_of(ref), created_at=T0)
    s_cal = calibrate(
        s_cfg,
        s_base,
        [seasonal_dev(project, s_cfg, k) for k in S_FIT],
        [seasonal_dev(project, s_cfg, k) for k in S_HELD],
        **kw,
    )
    nights = []
    for k in range(3001, 3081, 2):
        df = make_inputs(np.random.default_rng(k), N, x1_mean=1.0, season="night")
        nights.append(window_from_frame(s_cal, df, outputs=outputs_of(df), split="serving"))
    seasonal_reports = [check(w, s_base, s_cal, created_at=T0) for w in nights]
    global_reports = [check(w, s_base, s_cal, seasonal=False, created_at=T0) for w in nights]
    assert {r.baseline_mode for r in seasonal_reports} == {"seasonal"}
    assert {r.baseline_mode for r in global_reports} == {"global"}
    assert sum(r.signal("input").verdict == "drift" for r in seasonal_reports) / len(nights) <= CAP
    assert sum(r.signal("input").verdict == "drift" for r in global_reports) / len(nights) >= 0.9


# ---------------------------------------------------------------- O02-S3


def _shifted(seeds: range, **kw: Any) -> list[Window]:
    out = []
    for k in seeds:
        df = make_inputs(np.random.default_rng(k), N, **kw)
        out.append(window_from_frame(CONFIG0, df, outputs=outputs_of(df), split="serving", simulated=True))
    return out


def test_detects_injected_shifts_with_recorded_power(baseline: Baseline, fit: Any, held: Any) -> None:
    shifts = {
        "mean_shift_0_5sd": ({"x1_mean": 0.5}, "x1"),
        "variance_x1_6": ({"x2_sd": 1.6}, "x2"),
        "category_ratio_change": ({"type_p": (0.35, 0.3, 0.35)}, "type"),
        "unseen_category_10pct": ({"unseen": 0.10}, "channel"),
    }
    trials = 30
    checks = [
        PowerCheck(
            shift=name, signal="input", windows=_shifted(range(5000 + 100 * i, 5000 + 100 * i + trials), **kw)
        )
        for i, (name, (kw, _)) in enumerate(shifts.items())
    ]
    weak = PowerCheck(
        shift="mean_shift_0_05sd", signal="input", windows=_shifted(range(9000, 9000 + trials), x1_mean=0.05)
    )
    cfg = _calibrate(human(CONFIG0), baseline, fit, held, power_checks=[*checks, weak])
    assert cfg.calibration is not None
    power = {p.shift: p for p in cfg.calibration.power}
    assert set(power) == {*shifts, "mean_shift_0_05sd"}
    for name in shifts:
        p = power[name]
        assert (p.window_rows, p.trials, p.signal, p.simulated) == (N, trials, "input", True)
        assert p.power >= 0.8 and p.meets_min_power, p
        assert p.detected == round(p.power * trials)
    # a shift too small for this window size is recorded as such (a fact, not a claim)
    assert power["mean_shift_0_05sd"].power < 0.5 and not power["mean_shift_0_05sd"].meets_min_power

    # the drift is attributed to the shifted field, not spread over the others
    for check_, (_, field) in zip(checks, shifts.values(), strict=True):
        report = check(check_.windows[0], baseline, cfg, created_at=T0)
        assert drift_fields(report.signal("input")) == [field], (check_.shift, report.signal("input"))
        assert report.quality == "ok"  # 10% unseen channel values stay below the field's limit (0.2)
        assert report.simulated


# ---------------------------------------------------------------- O02-S4


def test_small_windows_and_immature_labels_are_inconclusive(
    baseline: Baseline, calibrated: MonitoringConfig
) -> None:
    cfg = calibrated
    # a strong shift on too few records is not called drift
    rep = check(
        serving(make_inputs(np.random.default_rng(21), 60, x1_mean=1.5)), baseline, cfg, created_at=T0
    )
    assert rep.signal("input").verdict == "inconclusive" and rep.verdict == "inconclusive"
    assert any("below the minimum of 500" in r for r in rep.signal("input").reasons)
    assert {f.verdict for f in rep.signal("input").fields} == {"inconclusive"}
    assert "collect_more_records" in rep.diagnoses
    big = serving(make_inputs(np.random.default_rng(21), 600, x1_mean=1.5))
    assert check(big, baseline, cfg, created_at=T0).signal("input").verdict == "drift"
    # nor with an uncalibrated (unknown) config
    assert check(big, baseline, CONFIG0, created_at=T0).signal("input").verdict == "inconclusive"

    # a concept change while the labels are immature: wait, do not judge performance
    rng = np.random.default_rng(22)
    df = make_inputs(rng, 2000)
    events = make_events(df, outputs_of(df), seed=22)
    window = window_from_events(cfg, events, release_id=RELEASE)
    y = labels_of(rng, score_of(df), related=False)
    immature = make_feedback(events, y, maturity="immature", at=T0 + timedelta(hours=1))
    cohort = cohort_from_feedback(
        window, events, immature, as_of=T0 + timedelta(hours=2), prediction_field="score"
    )
    assert (cohort.mature, cohort.immature) == (0, 2000)
    waiting = check(window, baseline, cfg, labels=cohort, created_at=T0 + timedelta(hours=2))
    assert waiting.signal("concept").verdict == "inconclusive"
    assert waiting.signal("label_prior").verdict == "inconclusive"
    assert waiting.labels is not None and waiting.labels.immature == 2000
    assert "wait_for_labels" in waiting.diagnoses and "propose_improvement_case" not in waiting.diagnoses

    # partly matured, still below the minimum of 500 mature labels: immature ones are not used
    mature_part = make_feedback(
        events[:300], y[:300], maturity="mature", at=T0 + timedelta(days=3), version=2
    )
    partial = cohort_from_feedback(
        window, events, immature + mature_part, as_of=T0 + timedelta(days=3), prediction_field="score"
    )
    assert (partial.mature, partial.immature) == (300, 1700)
    rep_partial = check(window, baseline, cfg, labels=partial, created_at=T0 + timedelta(days=3))
    assert rep_partial.signal("concept").verdict == "inconclusive"
    assert rep_partial.signal("concept").n_current == 300

    # once matured (a later label version), the same cohort shows the degradation
    matured = make_feedback(events, y, maturity="mature", at=T0 + timedelta(days=8), version=2)
    later = cohort_from_feedback(
        window, events, immature + matured, as_of=T0 + timedelta(days=8), prediction_field="score"
    )
    assert (later.mature, later.immature) == (2000, 0)
    assert check(window, baseline, cfg, labels=later).signal("concept").verdict == "drift"
    # labels recorded after the check time are not visible yet
    early = cohort_from_feedback(
        window, events, matured, as_of=T0 + timedelta(days=1), prediction_field="score"
    )
    assert early.mature == 0


# ---------------------------------------------------------------- O02-S5 (X13)


def _broken(kind: str, rng: np.random.Generator) -> tuple[pd.DataFrame, str]:
    """Inputs broken in one way; callers score the broken rows (the predictor sees what it is given)."""
    df = make_inputs(rng, N)
    if kind == "schema_missing_column":
        return df.drop(columns=["x2"]), "x2"
    if kind == "nan_burst":
        df.loc[rng.random(N) < 0.3, "x1"] = np.nan
        return df, "x1"
    if kind == "closed_category_unknown":
        df.loc[rng.random(N) < 0.05, "type"] = "Z"
        return df, "type"
    if kind == "open_category_burst":
        df.loc[rng.random(N) < 0.4, "channel"] = "garbled"
        return df, "channel"
    if kind == "unit_error":
        df["x4"] = df["x4"] * 1000.0  # e.g. a unit change upstream: values outside the declared range
        return df, "x4"
    if kind == "type_break":
        x3 = df["x3"].astype(object)
        x3[rng.random(N) < 0.1] = "n/a"
        df["x3"] = x3
        return df, "x3"
    raise AssertionError(kind)


KINDS = [
    "schema_missing_column",
    "nan_burst",
    "closed_category_unknown",
    "open_category_burst",
    "unit_error",
    "type_break",
]


def test_quality_failures_are_not_drift(
    tmp_path: Path, baseline: Baseline, calibrated: MonitoringConfig
) -> None:
    cfg = calibrated
    for i, kind in enumerate(KINDS):
        df, field = _broken(kind, np.random.default_rng(300 + i))
        report = check(serving(df, outputs_of(df)), baseline, cfg, created_at=T0)  # broken rows scored
        quality = {f.field: f for f in report.signal("quality").fields}
        assert report.quality == "failed" and quality[field].verdict == "failed", kind
        assert {k for k, f in quality.items() if f.verdict == "failed"} == {field}, kind
        inp = {f.field: f for f in report.signal("input").fields}
        assert inp[field].verdict == "inconclusive" and "quality failure" in (inp[field].reason or ""), kind
        assert report.signal("input").verdict != "drift" and report.verdict == "quality_failure", kind
        for kind_ in ("prediction", "label_prior", "concept"):
            assert report.signal(kind_).verdict == "inconclusive", (kind, kind_)
        assert "quarantine_inputs" in report.diagnoses and "review_input_drift" not in report.diagnoses, kind

    # a real covariate shift on a field that passes quality is still shown, apart from the failure
    rng = np.random.default_rng(320)
    df = make_inputs(rng, N, x1_mean=0.8)
    df.loc[rng.random(N) < 0.3, "x3"] = np.nan
    both = check(serving(df, outputs_of(df)), baseline, cfg, created_at=T0)
    assert both.quality == "failed" and drift_fields(both.signal("input")) == ["x1"]
    assert both.verdict == "quality_failure" and {"quarantine_inputs", "review_input_drift"} <= set(
        both.diagnoses
    )

    # through the alert ledger: the quality incident is raised, no drift incident ever opens
    with AlertLedger(tmp_path / "alerts.sqlite") as ledger:
        actions: dict[str, list[str]] = {}
        for k in range(3):
            df, _ = _broken("unit_error", np.random.default_rng(330 + k))
            rep = check(serving(df, outputs_of(df), hour=k), baseline, cfg, created_at=T0)
            for d in ledger.record(rep, rep.content_digest(), cfg, now=T0 + timedelta(hours=k)):
                actions.setdefault(d.signal, []).append(d.action)
    assert actions["quality"] == ["pending_confirmation", "raise", "suppressed_cooldown"]
    for kind_ in ("input", "prediction", "label_prior", "concept"):
        assert set(actions[kind_]) == {"none"}, kind_


# ---------------------------------------------------------------- O02-S6


def test_cooldown_and_dedup(tmp_path: Path, baseline: Baseline, calibrated: MonitoringConfig) -> None:
    cfg = calibrated
    assert (cfg.suppression.cooldown_hours, cfg.suppression.confirm_windows) == (24.0, 2)

    def report(seed: int, shift: float, hour: int, config: MonitoringConfig = cfg) -> DriftReport:
        df = make_inputs(np.random.default_rng(seed), N, x3_mean=shift)
        return check(serving(df, hour=hour), baseline, config, created_at=T0)

    drifting = [report(400 + k, 0.8, k) for k in range(10)]
    assert all(r.signal("input").verdict == "drift" for r in drifting)
    calm = report(450, 0.0, 12)
    assert calm.signal("input").verdict == "no_drift"
    later = [report(460 + k, 0.8, 30 + k) for k in range(2)]

    def input_action(
        ledger: AlertLedger, r: DriftReport, at: datetime, config: MonitoringConfig = cfg
    ) -> tuple[str, str | None]:
        d = next(d for d in ledger.record(r, r.content_digest(), config, now=at) if d.signal == "input")
        return d.action, d.next_step

    with AlertLedger.for_paths(FactoryPaths(tmp_path)) as ledger:
        seq = [input_action(ledger, r, T0 + timedelta(hours=h)) for h, r in enumerate(drifting)]
        assert seq[0] == ("pending_confirmation", None)  # one window is not enough
        assert seq[1] == ("raise", "diagnose")  # confirmed: open a diagnosis, nothing else
        assert seq[2:] == [("suppressed_cooldown", None)] * 8  # 8 more drifting windows, no storm
        # the same window again (re-check, replay, or another config version) is a duplicate
        assert input_action(ledger, drifting[4], T0 + timedelta(hours=11)) == ("suppressed_duplicate", None)
        same_window = report(404, 0.8, 4, CONFIG0)
        assert same_window.content_digest() != drifting[4].content_digest()  # another config version
        assert same_window.window.digest == drifting[4].window.digest
        assert input_action(ledger, same_window, T0 + timedelta(hours=12), CONFIG0) == (
            "suppressed_duplicate",
            None,
        )
        # a calm window resets the confirmation streak; after the cooldown a new incident can open
        assert input_action(ledger, calm, T0 + timedelta(hours=13)) == ("none", None)
        assert input_action(ledger, later[0], T0 + timedelta(hours=31)) == ("pending_confirmation", None)
        assert input_action(ledger, later[1], T0 + timedelta(hours=32)) == ("raise", "diagnose")
        decisions = [d for d in ledger.decisions() if d["signal"] == "input"]
    # 13 distinct input windows (duplicates are not recorded): 2 incidents raised in total
    assert len(decisions) == 13
    assert sum(d["action"] == "raise" for d in decisions) == 2
    assert {d["action"] for d in decisions} <= {
        "raise",
        "pending_confirmation",
        "suppressed_cooldown",
        "none",
    }


# ---------------------------------------------------------------- O02-S7

SMS = "WINNER!! Claim your prize now, call 09061701461"
SECRET_CHANNEL = "secret-channel-label"


def _write_events(paths: FactoryPaths, events: Sequence[PredictionEvent]) -> Path:
    out = paths.events / "predictions" / f"{0:012d}-{len(events):012d}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(e.model_dump_json() + "\n" for e in events), encoding="utf-8")
    return out


class StandInPredictor:
    """Scores like `score_of`; rejects records whose x1 is not a finite number (no real model)."""

    def __init__(self) -> None:
        self.info = PredictorInfo(
            case="anomaly_demo",
            candidate=CAND,
            model_id="drift-stand-in",
            model_version=1,
            input_schema="sha256:" + "1" * 64,
            output_schema="sha256:" + "2" * 64,
            preprocess_version="stand-in-1",
            max_batch=256,
        )

    def validate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        bad = [
            {"index": i, "field": "x1", "error": "must be a finite number"}
            for i, r in enumerate(records)
            if not isinstance(r.get("x1"), int | float) or not math.isfinite(float(r["x1"]))
        ]
        if bad:
            raise InvalidInput(bad)
        return [dict(r) for r in records]

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for r in self.validate(records):
            s = 0.8 * float(r["x1"]) + 0.6 * float(r["x2"])
            out.append({"score": float(s), "review": bool(s > 1.5)})
        return out

    def warmup(self) -> None:
        return None


@pytest.fixture()
def batch_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FactoryPaths:
    """A project where S03's runner scores with the stand-in predictor (tolerance 5% failed rows)."""
    from mlops_factory.serving.loader import LoadedCandidate

    root = tmp_path / "proj"
    contract = root / "contracts" / "cases" / "anomaly_demo" / "deployment.yaml"
    contract.parent.mkdir(parents=True)
    text = (REPO / "contracts" / "cases" / "anomaly_demo" / "deployment.yaml").read_text(encoding="utf-8")
    assert "batch_max_failed_row_rate: 0.0" in text
    contract.write_text(text.replace("batch_max_failed_row_rate: 0.0", "batch_max_failed_row_rate: 0.05"))
    bundle = root / "bundle"
    (bundle / "schema").mkdir(parents=True)
    (bundle / "schema" / "input.json").write_text(
        json.dumps({"fields": [{"name": c, "dtype": "float"} for c in ("x1", "x2", "x3", "x4")]})
    )
    (bundle / "schema" / "output.json").write_text(
        json.dumps({"fields": [{"name": "score", "dtype": "float"}, {"name": "review", "dtype": "bool"}]})
    )
    loaded = LoadedCandidate(
        candidate=CAND,
        object_digest="sha256:" + "3" * 64,
        bundle_dir=bundle,
        manifest=None,  # type: ignore[arg-type]  # the runner does not read it
        predictor=StandInPredictor(),  # type: ignore[arg-type]
        warmed=True,
    )
    monkeypatch.setattr("mlops_factory.batch.run.load_predictor", lambda paths, candidate: loaded)
    # S05-S9: a batch job may name only a release recorded for its candidate. Recording a real one
    # needs a human permit for a trained candidate (minutes), so the release records are stood in
    # for like the predictor: RELEASE is recorded for CAND, and S05's own check still runs.
    from mlops_factory.runtime.releases import ReleaseRecord

    recorded = ReleaseRecord(
        case="anomaly_demo",
        release_id=RELEASE,
        candidate=CAND,
        permit_id="permit-drift-test",
        permit_digest="sha256:" + "4" * 64,
        recorded_by="drift-test",
        recorded_at=T0,
    )
    monkeypatch.setattr(
        "mlops_factory.runtime.releases.history",
        lambda paths, case: [recorded] if case == "anomaly_demo" else [],
    )
    return FactoryPaths(root)


def run_job(
    paths: FactoryPaths, df: pd.DataFrame, name: str, *, release: str | None = RELEASE
) -> tuple[BatchRequest, BatchResult]:
    from mlops_factory.batch.run import run_batch

    inp = paths.root / "inputs" / f"{name}.parquet"
    inp.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(inp, index=False)
    request = BatchRequest(
        case="anomaly_demo", candidate=CAND, input_path=inp, release_id=release, chunk_rows=250
    )
    return request, run_batch(paths, request)


def test_reports_are_traceable_and_aggregate_only(
    tmp_path: Path, batch_project: FactoryPaths, baseline: Baseline, calibrated: MonitoringConfig
) -> None:
    cfg = calibrated
    paths = FactoryPaths(tmp_path)
    rng = np.random.default_rng(700)
    df = make_inputs(rng, 1200)
    events = make_events(df, outputs_of(df), seed=700, prefix="psecret", secret=SMS)
    events_file = _write_events(paths, events)

    # online: exported PredictionEvents -> window -> report -> content-addressed file
    window = window_from_exported_events(paths, cfg, release_id=RELEASE)
    report = check(window, baseline, cfg, created_at=T0 + timedelta(days=1))
    digest, path = store_report(paths, report)
    assert path.name == digest.removeprefix("sha256:") + ".json" and digest_file(path) == digest
    assert not path.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)
    assert store_report(paths, report) == (digest, path)  # idempotent, never rewritten
    assert load_report(paths, digest) == report
    # lineage: candidate, release, config, baseline and the window's source files are named by digest
    assert (report.candidate, report.release_id) == (CAND, RELEASE)
    assert (report.monitoring_config, report.baseline) == (cfg.content_digest(), baseline.content_digest())
    assert window_from_exported_events(paths, cfg, release_id=RELEASE).digest == report.window.digest
    assert [(r.kind, r.path, r.digest) for r in report.window.refs] == [
        ("prediction_events", events_file.relative_to(tmp_path).as_posix(), digest_file(events_file))
    ]
    assert verify_sources(paths, report) == []

    # batch: a completed S03 job, read from the ledger and its verified published files
    bpaths = batch_project
    bdf = make_inputs(rng, 600, unseen=0.05, unseen_value=SECRET_CHANNEL)
    bdf["row_id"] = [f"ROW-SECRET-{i:05d}" for i in range(len(bdf))]
    bdf["message"] = SMS  # an unmonitored text column of the input
    request, result = run_job(bpaths, bdf, "traced")
    assert result.state == "completed"
    bwin = window_from_batch(bpaths, cfg, request, result)
    breport = check(bwin, baseline, cfg, created_at=T0 + timedelta(days=1))
    bdigest, bpath = store_report(bpaths, breport)
    assert breport.window.source == "batch" and breport.window.rows == 600
    assert {r.kind for r in breport.window.refs} == {
        "batch_input",
        "batch_output",
        "batch_manifest",
        "batch_failed_rows",
    }
    assert all(r.path is not None for r in breport.window.refs)
    assert breport.signal("quality").verdict == "ok"  # 5% new channel values: below the field's limit
    assert verify_sources(bpaths, breport) == []

    # aggregates only: no row/prediction id, idempotency key, SMS text or unseen category value
    for p in (path, bpath):
        text = p.read_text(encoding="utf-8")
        for secret in ("ROW-SECRET", "psecret", "WINNER", "09061701461", SECRET_CHANNEL, "urn:factory"):
            assert secret.lower() not in text.lower(), (p.name, secret)
    # the guard refuses a report that would carry free text
    leaky = report.model_copy(
        update={"signals": [report.signals[0].model_copy(update={"reasons": [SMS]}), *report.signals[1:]]}
    )
    with pytest.raises(ValueError, match="not an aggregate"):
        store_report(paths, leaky)

    # a changed source is detected from the report alone
    events_file.write_text(events_file.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    rel = events_file.relative_to(tmp_path).as_posix()
    assert verify_sources(paths, report) == [f"prediction_events {rel}: changed since the report"]
    assert load_report(bpaths, bdigest) == breport


# ---------------------------------------------------------------- review regressions (O02-R1..R10)


def test_quality_failure_withholds_output_and_label_signals(
    tmp_path: Path, baseline: Baseline, calibrated: MonitoringConfig
) -> None:
    """R1 (X13): a unit error in a model input, scored by the model, is a quality failure; the shifted
    scores and labels of that window are not reported as prediction / label / concept drift."""
    inputs = [
        {**s.model_dump(mode="python"), **({"valid_range": (-10.0, 10.0)} if s.name == "x1" else {})}
        for s in calibrated.inputs
    ]
    cfg = decide(
        calibrated,
        {"inputs": inputs},
        decided_by="local-operator",
        role=Role.model_operator,
        decided_at=T0,
        reason="x1 range",
    )
    assert cfg.calibration is not None and {"input", "prediction"} <= set(
        cfg.calibration.signals
    )  # a range is not a drift basis
    with AlertLedger(tmp_path / "alerts.sqlite") as ledger:
        actions: dict[str, list[str]] = {}
        for k in range(3):
            rng = np.random.default_rng(900 + k)
            df = make_inputs(rng, 1000)
            df["x1"] = df["x1"] * 1000.0  # unit error upstream of the model
            out = outputs_of(df)  # the predictor scores the broken inputs
            events = make_events(
                df, out, seed=900 + k, prefix=f"u{k}", start=T0 + timedelta(seconds=1000 * k)
            )  # consecutive
            window = window_from_events(cfg, events, release_id=RELEASE)
            y = labels_of(rng, score_of(df), related=False)
            cohort = cohort_from_feedback(
                window,
                events,
                make_feedback(events, y),
                as_of=T0 + timedelta(days=2),
                prediction_field="score",
            )
            rep = check(window, baseline, cfg, labels=cohort, created_at=T0 + timedelta(days=2))
            assert rep.quality == "failed" and rep.verdict == "quality_failure"
            # the statistics are kept (facts) but no verdict is decided on them
            pred = rep.signal("prediction")
            assert pred.verdict == "inconclusive" and pred.reasons[0].startswith(
                "not judged: quality failure"
            )
            assert any(s.name == "psi" and (s.value or 0) > 1 for f in pred.fields for s in f.stats)
            assert {rep.signal(k_).verdict for k_ in ("label_prior", "concept")} == {"inconclusive"}
            assert "quarantine_inputs" in rep.diagnoses
            assert not {"review_prediction_drift", "propose_improvement_case"} & set(rep.diagnoses)
            for d in ledger.record(rep, rep.content_digest(), cfg, now=T0 + timedelta(hours=k)):
                actions.setdefault(d.signal, []).append(d.action)
    assert actions["quality"] == ["pending_confirmation", "raise", "suppressed_cooldown"]
    assert {a for k_ in ("input", "prediction", "label_prior", "concept") for a in actions[k_]} == {"none"}


def test_batch_windows_are_read_only_from_the_verified_ledger(
    batch_project: FactoryPaths, baseline: Baseline, calibrated: MonitoringConfig
) -> None:
    """R2: the batch window comes from S03's ledger and verified files, never from the caller."""
    paths, cfg = batch_project, calibrated
    df = make_inputs(np.random.default_rng(31), 600)
    request, result = run_job(paths, df, "ok")
    assert result.state == "completed"
    # the caller's counts and state are ignored: the verified manifest decides
    lying = dataclasses.replace(result, rows=5000, failed_rows=4400, state="tolerance_exceeded")
    w = window_from_batch(paths, cfg, request, lying)
    assert (w.rows, w.failed_rows, w.scored_rows, w.release_id) == (600, 0, 600, RELEASE)
    refused = {
        "not in the batch ledger": (request, dataclasses.replace(result, job_key="bj-" + "0" * 64)),
        "another release": (dataclasses.replace(request, release_id="rel-other"), result),
        "another candidate": (dataclasses.replace(request, candidate="sha256:" + "c" * 64), result),
        "different cases": (dataclasses.replace(request, case="fraud_demo"), result),
    }
    for message, (req, res) in refused.items():
        with pytest.raises(WindowError, match=message):
            window_from_batch(paths, cfg, req, res)
    fake = paths.root / "fake-manifest.json"
    fake.write_text("{}")
    with pytest.raises(WindowError, match="another manifest"):
        window_from_batch(paths, cfg, request, dataclasses.replace(result, output_manifest=fake))
    other_input = paths.root / "inputs" / "other.parquet"
    make_inputs(np.random.default_rng(32), 600).to_parquet(other_input, index=False)
    with pytest.raises(WindowError, match="not the input"):
        window_from_batch(paths, cfg, dataclasses.replace(request, input_path=other_input), result)
    # a job over its failed-row tolerance publishes nothing and is never a window
    bad = make_inputs(np.random.default_rng(33), 600)
    bad.loc[bad.index[:60], "x1"] = np.nan  # 10% rejected > 5% tolerance
    req_bad, res_bad = run_job(paths, bad, "over-tolerance")
    assert res_bad.state == "tolerance_exceeded"
    with pytest.raises(WindowError, match="tolerance_exceeded"):
        window_from_batch(paths, cfg, req_bad, dataclasses.replace(res_bad, state="completed"))
    # a published output changed after the job: refused by S03's verification
    from mlops_factory.batch.job import load_job

    job = load_job(paths.control_db, result.job_key)
    assert job is not None and job.manifest_path is not None
    out_file = (paths.root / job.manifest_path).parent / "output.parquet"
    out_file.chmod(0o644)
    out_file.write_bytes(out_file.read_bytes() + b"\0")
    with pytest.raises(WindowError, match="does not verify"):
        window_from_batch(paths, cfg, request, result)


def test_batch_failed_rows_are_a_quality_signal(
    batch_project: FactoryPaths, baseline: Baseline, calibrated: MonitoringConfig
) -> None:
    """R9: rows the predictor rejected in a batch are rejected inputs (quality), like online `rejected`."""
    df = make_inputs(np.random.default_rng(41), 600)
    df.loc[df.index[:24], "x1"] = np.nan  # 4%: within the job tolerance (5%), above the quality limit (2%)
    request, result = run_job(batch_project, df, "rejects")
    assert result.state == "completed" and result.failed_rows == 24
    rep = check(
        window_from_batch(batch_project, calibrated, request, result), baseline, calibrated, created_at=T0
    )
    records = next(f for f in rep.signal("quality").fields if f.field == "records")
    assert records.verdict == "failed" and records.stats[0].name == "failed_row_rate"
    assert records.stats[0].value == pytest.approx(0.04)
    assert rep.quality == "failed" and "quarantine_inputs" in rep.diagnoses
    assert (
        rep.signal("operational").verdict == "inconclusive" and "investigate_operations" not in rep.diagnoses
    )


def test_undecided_quality_blocks_drift_verdicts(baseline: Baseline) -> None:
    """R3: with quality limits unknown, a unit error is not reported as input drift."""
    cfg = decide(
        CONFIG0,
        {"input.alpha": 0.05, "input.psi": 0.2, "input.js": 0.1, "min_window_rows": 500},
        decided_by="local-operator",
        role=Role.model_operator,
        decided_at=T0,
        reason="input thresholds first",
    )
    df = make_inputs(np.random.default_rng(7), N)
    df["x4"] = df["x4"] * 1000.0
    rep = check(serving(df, outputs_of(df)), baseline, cfg, created_at=T0)
    x4 = next(f for f in rep.signal("input").fields if f.field == "x4")
    assert x4.verdict == "inconclusive" and "quality limits unknown" in (x4.reason or "")
    assert rep.signal("input").verdict == "inconclusive" and rep.verdict != "drift"
    assert rep.signal("prediction").reasons[0].startswith("not judged: input quality undecided")
    # only a human's explicit "quality not monitored" lets the field's drift be decided
    inputs = [{**s.model_dump(mode="python"), "quality_monitored": s.name != "x4"} for s in cfg.inputs]
    opted = decide(
        cfg,
        {"inputs": inputs},
        decided_by="local-operator",
        role=Role.model_operator,
        decided_at=T0,
        reason="x4 unchecked",
    )
    rep2 = check(serving(df, outputs_of(df)), baseline, opted, created_at=T0)
    assert "x4" in drift_fields(rep2.signal("input"))


def test_acceptance_data_never_becomes_a_reference(
    tmp_path: Path, project: FactoryPaths, baseline: Baseline
) -> None:
    """R4: location, symlink and hard-link guards, row-level split checks, explicit window splits."""
    paths = FactoryPaths(tmp_path)
    acc = paths.operator / "acceptance" / "anomaly_demo" / "acceptance.parquet"
    acc.parent.mkdir(parents=True)
    make_inputs(np.random.default_rng(9), 300, ids=rid("acc", 9, 300)).to_parquet(acc, index=False)
    link = tmp_path / "ref.parquet"
    link.symlink_to(acc)
    hard = tmp_path / "train_copy.parquet"
    os.link(acc, hard)
    named = tmp_path / "data" / "Acceptance_v2" / "train.parquet"
    named.parent.mkdir(parents=True)
    shutil.copy(acc, named)
    for p in (acc, link, hard, named):
        with pytest.raises(AcceptanceRefused):
            check_reference_file(p, paths=paths)
    copy = tmp_path / "copy.parquet"
    shutil.copy(acc, copy)  # a plain copy passes the file checks ...
    assert check_reference_file(copy, paths=paths) == copy.resolve()
    rows = pd.read_parquet(copy)
    with pytest.raises(BaselineError, match="300 of 300 rows are not in"):  # ... but not the row check
        build_baseline(CONFIG0, rows, split="train", paths=project, created_at=T0)
    mixed = pd.concat([make_inputs(np.random.default_rng(1), 20, ids=rid("ref", 1, 20)), rows.iloc[:5]])
    with pytest.raises(AcceptanceRefused, match="5 acceptance"):
        check_split_rows(project, "anomaly_demo", mixed["row_id"].tolist(), {"train"})
    with pytest.raises(BaselineError, match="need ids"):
        build_baseline(CONFIG0, rows.drop(columns=["row_id"]), split="train", paths=project, created_at=T0)
    # windows: the split is explicit, acceptance is refused, dev rows are checked
    with pytest.raises(TypeError):
        window_from_frame(CONFIG0, rows)  # type: ignore[call-arg]
    with pytest.raises(WindowError, match="refused 'acceptance'"):
        window_from_frame(CONFIG0, rows, split="acceptance")
    with pytest.raises(WindowError, match="dev window refused"):
        window_from_frame(CONFIG0, rows, split="dev", paths=project)
    with pytest.raises(WindowError, match="needs `paths`"):
        window_from_frame(CONFIG0, rows, split="dev")
    forged = dataclasses.replace(serving(rows), split="dev")  # not checked against the assignment
    with pytest.raises(ValueError, match="checked against the split assignment"):
        check(forged, baseline, CONFIG0, created_at=T0)


def test_cli_init_refuses_acceptance_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R4 at the command line: operator path, symlink, hard link and acceptance rows are refused."""
    from typer.testing import CliRunner

    from mlops_factory.monitoring.drift.cli import drift_app

    (tmp_path / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n")
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(tmp_path))
    paths = FactoryPaths(tmp_path)
    acc = paths.operator / "acceptance" / "anomaly_demo" / "acceptance.parquet"
    acc.parent.mkdir(parents=True)
    _cli_reference(np.random.default_rng(0), "acc", 300).to_parquet(acc, index=False)
    write_assignment(paths, "anomaly_demo", {"acceptance": rid("acc", 0, 300)})
    (tmp_path / "ref.parquet").symlink_to(acc)
    os.link(acc, tmp_path / "train_copy.parquet")
    shutil.copy(acc, tmp_path / "plain_copy.parquet")
    runner = CliRunner()
    for name in (str(acc), "ref.parquet", "train_copy.parquet", "plain_copy.parquet"):
        res = runner.invoke(
            drift_app,
            ["init", "--case", "anomaly_demo", "--reference", str(tmp_path / name), "--split", "train"],
        )
        assert res.exit_code == 1, (name, res.output)
    assert not (paths.factory / "monitoring" / "drift" / "anomaly_demo" / "baselines").exists()


def test_decisions_void_calibrations_they_invalidate(
    baseline: Baseline, calibrated: MonitoringConfig
) -> None:
    """R5: a decision that changes what a calibration depended on drops it and resets its thresholds."""

    def dec(values: dict[str, Any]) -> MonitoringConfig:
        return decide(
            calibrated,
            values,
            decided_by="local-operator",
            role=Role.model_operator,
            decided_at=T0,
            reason="r",
        )

    extra = [*(s.model_dump(mode="python") for s in calibrated.inputs), {"name": "x5", "kind": "numeric"}]
    for change, voided in (
        ({"multiplicity": "benjamini_hochberg"}, {"quality", "input", "prediction", "label_prior"}),
        ({"psi_bins": 20}, {"quality", "input", "prediction", "label_prior"}),
        ({"inputs": extra}, {"quality", "input"}),
        ({"min_mature_labels": 800}, {"label_prior"}),
        ({"input.psi": 0.5}, {"input"}),
    ):
        d = dec(change)
        assert d.calibration is not None and d.status == "decided"
        assert set(d.calibration.not_calibrated) == voided, change
        assert not voided & set(d.calibration.signals), change
        for sig in voided & {"input", "prediction", "label_prior"}:
            thresholds = getattr(d, sig)
            for name in ("alpha", "psi", "js"):
                if f"{sig}.{name}" not in change:
                    assert isinstance(getattr(thresholds, name), Unknown), (change, sig, name)
    assert dec({"input.psi": 0.5}).input.psi == 0.5  # an explicit human value is kept
    kept = dec({"concept.max_degradation": 0.2, "operational.max_error_rate": 0.05})
    assert kept.calibration is not None and kept.calibration.not_calibrated == {}
    # after voiding, the drift verdicts are inconclusive until recalibrated
    df = make_inputs(np.random.default_rng(51), N, x1_mean=1.5)
    rep = check(serving(df), baseline, dec({"multiplicity": "benjamini_hochberg"}), created_at=T0)
    assert rep.signal("input").verdict == "inconclusive" and "calibrate_thresholds" in rep.diagnoses
    # a config edited without validation cannot carry a calibration that no longer applies
    forged = calibrated.model_copy(update={"multiplicity": "bonferroni"})
    with pytest.raises(ValidationError, match="does not apply"):
        check(serving(df), baseline, forged, created_at=T0)


def test_calibration_false_alarm_rate_is_measured_out_of_sample(
    project: FactoryPaths, baseline: Baseline, fit: Any, held: Any
) -> None:
    """R6: the refusal fires on held-out windows; quality limits and minimums are never auto-set."""
    shifted = [dev_window(project, k, x1_mean=0.35) for k in SHIFTED]  # registered as dev, but not A/A
    with pytest.raises(CalibrationError, match="held-out false-alarm rate above the cap"):
        _calibrate(human(CONFIG0), baseline, fit, shifted)
    # unknown human values stay unknown: nothing calibrates to 0.0 because nothing was out of range
    cfg = _calibrate(CONFIG0, baseline, fit, held)
    assert cfg.calibration is not None
    for name in (
        "max_missing_rate_increase",
        "max_unknown_rate",
        "max_out_of_range_rate",
        "max_rejected_rate",
    ):
        assert isinstance(getattr(cfg.quality, name), Unknown), name
    assert cfg.calibration.quality_observed["out_of_range_rate"] == 0.0  # an observation, not a limit
    assert isinstance(cfg.min_mature_labels, Unknown) and isinstance(cfg.label_prior.alpha, Unknown)
    assert set(cfg.calibration.not_calibrated) == {"quality", "label_prior"}
    assert set(cfg.calibration.signals) == {"input", "prediction"}
    for record in cfg.calibration.signals.values():
        assert record.held_out_false_alarm_rate <= CAP


def test_unverifiable_sources_are_reported(
    baseline: Baseline, calibrated: MonitoringConfig, tmp_path: Path
) -> None:
    """R7: a report whose sources cannot be re-checked says so."""
    paths = FactoryPaths(tmp_path)
    frame_report = check(
        serving(make_inputs(np.random.default_rng(61), N)), baseline, calibrated, created_at=T0
    )
    (problem,) = verify_sources(paths, frame_report)
    assert problem.startswith("unverifiable source: frame")
    df = make_inputs(np.random.default_rng(62), 600)
    bare = window_from_events(calibrated, make_events(df, outputs_of(df), seed=62), release_id=RELEASE)
    assert verify_sources(paths, check(bare, baseline, calibrated, created_at=T0)) == [
        "unverifiable source: the report records no source of its window"
    ]


def test_alert_ledger_is_bound_to_the_report_and_append_only(
    tmp_path: Path, baseline: Baseline, calibrated: MonitoringConfig
) -> None:
    """R8: the report's own config, no UPDATE/DELETE, confirmation by distinct non-overlapping windows."""
    cfg = calibrated

    def rep(seed: int, start_h: float, hours: float = 1.0) -> DriftReport:
        df = make_inputs(np.random.default_rng(seed), N, x3_mean=0.8)
        span = {"start": T0 + timedelta(hours=start_h), "end": T0 + timedelta(hours=start_h + hours)}
        return check(
            window_from_frame(cfg, df, outputs=outputs_of(df), split="serving", **span),
            baseline,
            cfg,
            created_at=T0,
        )

    path = tmp_path / "alerts.sqlite"
    with AlertLedger(path) as ledger:
        r0 = rep(700, 0)
        loose = cfg.model_copy(
            update={"suppression": cfg.suppression.model_copy(update={"confirm_windows": 1})}
        )
        with pytest.raises(AlertError, match="not the one the report was made with"):
            ledger.record(r0, r0.content_digest(), loose, now=T0)
        with pytest.raises(AlertError, match="digest"):
            ledger.record(r0, "sha256:" + "0" * 64, cfg, now=T0)

        def act(r: DriftReport, h: float) -> str:
            return next(
                d.action
                for d in ledger.record(r, r.content_digest(), cfg, now=T0 + timedelta(hours=h))
                if d.signal == "input"
            )

        assert act(r0, 0) == "pending_confirmation"
        assert act(rep(701, 0.5), 1) == "pending_confirmation"  # overlaps [0, 1): not a second window
        assert act(rep(702, 10), 2) == "pending_confirmation"  # [0.5, 1.5) is not consecutive with [10, 11)
        # recorded after [10, 11) but earlier in time: the later window does not confirm it
        assert act(rep(703, 9), 3) == "pending_confirmation"
        assert act(rep(704, 11), 4) == "raise"  # [9,10) and [10,11) precede [11,12): confirmed
    with sqlite3.connect(path) as conn:
        for sql in ("DELETE FROM drift_decisions", "UPDATE drift_decisions SET action='none'"):
            with pytest.raises(sqlite3.DatabaseError, match="append-only"):
                conn.execute(sql)
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "drift_incidents" not in tables  # no mutable state: every decision derives from the log
    with AlertLedger(path) as ledger:  # the same window is still a duplicate after reopening
        assert (
            next(
                d.action
                for d in ledger.record(r0, r0.content_digest(), cfg, now=T0 + timedelta(hours=9))
                if d.signal == "input"
            )
            == "suppressed_duplicate"
        )


def test_label_cohorts_belong_to_their_window(baseline: Baseline, calibrated: MonitoringConfig) -> None:
    """R10: feedback is filtered to the window's events; a cohort cannot be paired with another window."""
    cfg = calibrated
    rng = np.random.default_rng(81)
    df = make_inputs(rng, 1200)
    first = make_events(df.iloc[:600], outputs_of(df.iloc[:600]), seed=81, prefix="a")
    second = make_events(
        df.iloc[600:], outputs_of(df.iloc[600:]), seed=82, prefix="b", start=T0 + timedelta(hours=2)
    )
    other_release = make_events(
        df.iloc[:600], outputs_of(df.iloc[:600]), seed=83, prefix="c", release="rel-other"
    )
    events = first + second + other_release
    w1 = window_from_events(cfg, events, release_id=RELEASE, start=T0, end=T0 + timedelta(hours=1))
    w2 = window_from_events(
        cfg, events, release_id=RELEASE, start=T0 + timedelta(hours=2), end=T0 + timedelta(hours=3)
    )
    y = labels_of(rng, score_of(df))
    feedback = (
        make_feedback(first, y[:600]) + make_feedback(second, y[600:]) + make_feedback(other_release, y[:600])
    )
    c1 = cohort_from_feedback(w1, events, feedback, as_of=T0 + timedelta(days=2), prediction_field="score")
    assert (c1.mature, c1.window) == (600, w1.digest)  # only the window's own events' labels
    with pytest.raises(ValueError, match="another window"):
        check(w2, baseline, cfg, labels=c1, created_at=T0)
    with pytest.raises(WindowError, match="do not form this window"):
        cohort_from_feedback(w1, other_release, feedback, as_of=T0 + timedelta(days=2))
    frame = serving(df.iloc[:N])
    with pytest.raises(WindowError, match="aligned"):
        cohort_from_arrays(frame, y[: N - 1])
    rep = check(w1, baseline, cfg, labels=c1, created_at=T0 + timedelta(days=2))
    assert rep.labels is not None and rep.labels.window == rep.window.digest


# ---------------------------------------------------------------- supporting checks


def test_default_configs_start_unknown_and_stub_unimplemented_signals(tmp_path: Path) -> None:
    from mlops_factory.caseids import ACTIVE_CASES as CASES
    from mlops_factory.contracts.base import blocked_operations

    for case in CASES:
        cfg = default_config(case)
        assert cfg.version == 1 and cfg.status == "default" and cfg.parent is None
        assert blocked_operations(cfg), case  # thresholds are explicit unknowns with an owner
    nlp = default_config("nlp_demo")
    paths = FactoryPaths(tmp_path)
    write_assignment(paths, "nlp_demo", {"train": ["m1", "m2", "m3"]})
    frame = pd.DataFrame({"row_id": ["m1", "m2", "m3"], "text": ["some message"] * 3})
    w = window_from_frame(nlp, frame, split="serving")
    nlp_base = build_baseline(nlp, frame, split="train", paths=paths, created_at=T0)
    rep = check(w, nlp_base, nlp, created_at=T0)
    (field,) = rep.signal("input").fields
    assert field.verdict == "inconclusive" and "not implemented for this case (O03)" in (field.reason or "")
    with pytest.raises(ValueError, match="acceptance"):
        build_baseline(
            CONFIG0, make_inputs(np.random.default_rng(1), 10), split="acceptance", paths=paths, created_at=T0
        )


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_offline_html_report_with_evidently(
    tmp_path: Path, baseline: Baseline, calibrated: MonitoringConfig
) -> None:
    from mlops_factory.monitoring.drift.html import write_html_report

    rng = np.random.default_rng(800)
    ref = make_inputs(rng, 1000)
    cur = make_inputs(rng, 400, x1_mean=0.7, unseen=0.05, unseen_value=SECRET_CHANNEL)
    cur["row_id"] = [f"ROW-SECRET-{i:05d}" for i in range(len(cur))]
    cur["message"] = SMS
    report = check(serving(cur), baseline, calibrated, created_at=T0)
    digest, _ = store_report(FactoryPaths(tmp_path), report)
    page = write_html_report(FactoryPaths(tmp_path), calibrated, ref, cur, report_digest=digest)
    text = page.read_text(encoding="utf-8")
    assert page.parent == tmp_path / ".factory" / "reports" / "drift" / "html"
    assert digest in text and "decide nothing" in text
    for secret in ("ROW-SECRET", "WINNER", "09061701461"):
        assert secret not in text


def _cli_reference(rng: np.random.Generator, tag: str, n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "row_id": rid(tag, 0, n),
            "Type": rng.choice(TYPES, n),
            **{c: rng.normal(300, 5, n) for c in ("Air temperature [K]", "Process temperature [K]")},
            "Rotational speed [rpm]": rng.normal(1500, 100, n),
            "Torque [Nm]": rng.normal(40, 10, n),
            "Tool wear [min]": rng.integers(0, 250, n).astype(float),
        }
    )


def test_cli_init_and_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from mlops_factory.monitoring.drift.cli import drift_app

    (tmp_path / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n")
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(tmp_path))
    paths = FactoryPaths(tmp_path)
    cfg = default_config("anomaly_demo")
    ref = _cli_reference(np.random.default_rng(900), "tr", 800)
    write_assignment(paths, "anomaly_demo", {"train": rid("tr", 0, 800)})
    ref.to_parquet(tmp_path / "train.parquet", index=False)
    runner = CliRunner()
    res = runner.invoke(
        drift_app, ["init", "--case", "anomaly_demo", "--reference", str(tmp_path / "train.parquet")]
    )
    assert res.exit_code == 0, res.output
    assert load_config(paths, "anomaly_demo").content_digest() == cfg.content_digest()
    events = []
    for i in range(50):
        row = ref.iloc[i]
        events.append(
            PredictionEvent(
                schema_version="factory.prediction/v1",
                prediction_id=f"cli-{i}.0",
                request_id=f"r-{i}",
                idempotency_key=f"k-{i}",
                case="anomaly_demo",
                release_id=RELEASE,
                candidate=CAND,
                model=ModelRef(name="m", version=1, artifact_digest="sha256:" + "b" * 64),
                route_generation=0,
                input_ref=InputRef(uri=f"urn:x:{i}", digest=digest_json(i)),
                feature_summary={
                    "air_temperature_k": float(row["Air temperature [K]"]),
                    "process_temperature_k": float(row["Process temperature [K]"]),
                    "rotational_speed_rpm": float(row["Rotational speed [rpm]"]),
                    "torque_nm": float(row["Torque [Nm]"]),
                    "tool_wear_min": float(row["Tool wear [min]"]),
                },
                output={"anomaly_score": 0.1, "threshold": 0.5, "review_recommended": False},
                latency_ms=3.0,
                status="ok",
                event_at=T0 + timedelta(seconds=i),
                recorded_at=T0 + timedelta(seconds=i),
            )
        )
    _write_events(paths, events)
    res = runner.invoke(drift_app, ["check", "--case", "anomaly_demo", "--release", RELEASE])
    assert res.exit_code == 0, res.output
    summary = json.loads(res.stdout.strip().splitlines()[-1])
    assert summary["effect"] == "diagnostic_only"
    assert summary["signals"]["input"] == "inconclusive"  # version 1: thresholds unknown
    assert "calibrate_thresholds" in summary["diagnoses"]
    assert load_report(paths, summary["report"]).release_id == RELEASE
    res = runner.invoke(drift_app, ["check", "--case", "fraud_demo"])
    assert res.exit_code == 1 and "no stored monitoring config" in res.output
