"""A/B design and offline analysis (S06, ADR-0049): plans, assignment records, ITT, A/A and power.

Every replay is simulated (synthetic responder, synthetic subject ids `sim-<n>`/`cust-<n>`); nothing is
a real user's rate. Stores live in temporary projects and run on an injected clock that the tests move
forward (records never come from the future). Assertion messages carry counts and shares only.
"""

from __future__ import annotations

import json
import math
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.stats import binom
from typer.testing import CliRunner

from mlops_factory.abtest.analysis import analyse, from_micros
from mlops_factory.abtest.assignment import UnknownSubject
from mlops_factory.abtest.cli import abtest_app
from mlops_factory.abtest.plan import (
    CASE_DESIGNS,
    HISTORICAL_NOTE,
    SIMULATED_NOTE,
    ABPlan,
    Guardrail,
    PlanError,
    PlannedValue,
    make_plan,
    template_plan,
)
from mlops_factory.abtest.responder import (
    REPLAY_START,
    Replay,
    SimulatedResponder,
    replay_many,
    simulate,
    simulated_plan,
    write_replay,
)
from mlops_factory.abtest.store import (
    ABStore,
    ClockError,
    ExperimentClosed,
    ExperimentNotRunning,
    ExposureRow,
    OutcomeRow,
    PlanConflict,
    PlanNotReady,
    PredictionRow,
    RecordError,
)
from mlops_factory.paths import FactoryPaths

T0 = REPLAY_START
H = timedelta(hours=1)
D = timedelta(days=1)


class Clock:
    """The store's injected clock; tests move it forward explicitly."""

    def __init__(self, t: datetime) -> None:
        self.t = t

    def __call__(self) -> datetime:
        return self.t


def _store(root: Path, clock: Clock) -> ABStore:
    return ABStore.for_paths(FactoryPaths(root / "project"), clock=clock)


def _count(store: ABStore, sql: str, *args: object) -> int:
    return int(store.connection.execute(sql, args).fetchone()[0])


def _sim(v: float) -> PlannedValue:
    return PlannedValue(value=v, source="simulated")


# ----------------------------------------------------------------------------- S06-S1


def test_assignment_survives_a_restart_and_unknown_subjects_follow_the_plan(tmp_path: Path) -> None:
    plan = simulated_plan(experiment_id="exp-restart", salt="salt-a")
    subjects = [f"cust-{i:04d}" for i in range(400)]
    clock = Clock(T0)
    with _store(tmp_path, clock) as store:
        digest = store.register_plan(plan)
        with pytest.raises(ExperimentNotRunning):
            store.assign(digest, subjects[0])  # not started yet
        store.start(digest)
        clock.t = T0 + 3 * H
        with pytest.raises(ClockError):
            store.assign(digest, subjects[0], at=T0 + 4 * H)  # a time later than now
        early = [store.assign(digest, s, at=T0 + H).arm for s in subjects[:50]]
        batch = store.assign_many(digest, subjects, [T0 + 2 * H] * len(subjects))
        arms = [d.arm for d in batch if d is not None]
        assert arms[:50] == early
        # unknown subjects (missing or blank id): served by control, not in the experiment, counted
        unknown = [store.assign(digest, s) for s in (None, "   ")]
        assert all(d.arm == plan.control.name and not d.in_experiment for d in unknown)
        assert unknown[0].to_contract().subject_id is None and unknown[0].to_contract().probability is None
        assert _count(store, "SELECT COUNT(*) FROM ab_assignments WHERE plan_digest=?", digest) == 400
        clock.t = plan.ends_at
        with pytest.raises(ExperimentClosed):
            store.assign(digest, "cust-late")  # no subject enters at/after the fixed end

    # another process computes the arms from the plan document alone
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(plan.model_dump_json(), encoding="utf-8")
    script = (
        "import json, sys\n"
        "from mlops_factory.abtest.assignment import assign\n"
        "from mlops_factory.abtest.plan import ABPlan\n"
        "plan = ABPlan.model_validate_json(open(sys.argv[1]).read())\n"
        "subjects = [f'cust-{i:04d}' for i in range(400)][::-1]\n"
        "print(json.dumps([assign(plan, s).arm for s in subjects][::-1]))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, str(plan_file)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-400:]
    assert json.loads(proc.stdout) == arms

    # restart: a new store on the same database returns the recorded arms, in any order, without new rows
    with _store(tmp_path, clock) as store:
        again = store.assign_many(digest, subjects[::-1], [T0 + 2 * D] * len(subjects))
        assert [d.arm for d in again if d is not None][::-1] == arms
        assert _count(store, "SELECT COUNT(*) FROM ab_assignments WHERE plan_digest=?", digest) == 400
        first_seen = _count(
            store,
            "SELECT COUNT(*) FROM ab_assignments WHERE plan_digest=? AND assigned_at LIKE ?",
            digest,
            "%T01:%",
        )
        assert first_seen == 50  # the first assignment time is kept, never overwritten

        # a plan whose policy refuses unknown subjects: no answer, and the refusal is counted
        strict = simulated_plan(
            experiment_id="exp-refuse", salt="salt-b", unknown_subject="refuse", starts_at=clock.t
        )
        strict_digest = store.register_plan(strict)
        store.start(strict_digest)
        clock.t += H
        with pytest.raises(UnknownSubject):
            store.assign(strict_digest, None)
        assert store.assign(strict_digest, "cust-0001").in_experiment

        clock.t = plan.mature_at()
        report = store.analyse(digest)
        assert report.unknown_subject_requests == 2 and report.refused_unknown_subjects == 0
        assert sum(a.assigned_subjects for a in report.arms) == 400
        clock.t = strict.mature_at()
        strict_report = store.analyse(strict_digest)
        assert strict_report.refused_unknown_subjects == 1 and strict_report.unknown_subject_requests == 1


# ----------------------------------------------------------------------------- S06-S2


def test_plan_is_fixed_before_start_and_changes_are_new_versions(tmp_path: Path) -> None:
    v1 = simulated_plan(experiment_id="exp-versions", salt="salt-1", mde=0.04)
    data = v1.model_dump(mode="json")
    # the required sample is computed from the plan, never typed in
    assert v1.required_total is not None and v1.required_per_arm is not None
    assert v1.required_total >= sum(v1.required_per_arm.values())
    for bad in (
        {"required_total": v1.required_total - 1},
        {"required_per_arm": {"control": 10, "treatment": 10}},
        {"alpha": 0.1},
        {"power": 0.9},
        {"created_at": (T0 + D).isoformat()},  # created after its start
        {"ends_at": (T0 - D).isoformat()},
    ):
        with pytest.raises(ValidationError):
            ABPlan.model_validate({**data, **bad})
    halved = simulated_plan(experiment_id="exp-versions", salt="salt-1", mde=0.02)
    assert halved.required_total is not None and halved.required_total > 3 * v1.required_total
    # the document round-trips to the same digest
    assert ABPlan.model_validate_json(v1.model_dump_json()).digest() == v1.digest()

    clock = Clock(T0)
    with _store(tmp_path, clock) as store:
        # a template with pending human values can be registered but never started
        pending = template_plan(
            "recommendation_demo",
            experiment_id="exp-pending",
            salt="s",
            starts_at=T0,
            ends_at=v1.ends_at,
            created_at=T0,
        )
        pending_digest = store.register_plan(pending)
        with pytest.raises(PlanNotReady, match="mde"):
            store.start(pending_digest)

        d1 = store.register_plan(v1)
        assert store.register_plan(v1) == d1  # idempotent
        changed_same_version = simulated_plan(experiment_id="exp-versions", salt="salt-1", mde=0.05)
        with pytest.raises(PlanConflict):
            store.register_plan(changed_same_version)
        with pytest.raises(PlanConflict):
            store.register_plan(simulated_plan(experiment_id="exp-versions", salt="salt-1", version=3))
        store.start(d1)
        clock.t = T0 + 7 * H
        subjects = [f"cust-{i:04d}" for i in range(300)]
        store.assign_many(d1, subjects, [T0 + 5 * H] * 300)
        store.record_outcomes(
            d1, [OutcomeRow(f"o-{i}", s, 1.0, T0 + 6 * H, T0 + 7 * H) for i, s in enumerate(subjects[:30])]
        )
        # the stored plan cannot be edited in place
        with pytest.raises(sqlite3.DatabaseError):
            store.connection.execute("UPDATE ab_plans SET plan_json='{}' WHERE plan_digest=?", (d1,))

        # a change after the start is a new version with a new digest; starting it supersedes version 1
        v2 = simulated_plan(experiment_id="exp-versions", salt="salt-2", mde=0.05, version=2)
        d2 = store.register_plan(v2)
        assert d2 != d1 and store.versions("exp-versions") == [(1, d1), (2, d2)]
        clock.t = T0 + 3 * D
        store.start(d2)
        clock.t = T0 + 4 * D
        with pytest.raises(ExperimentClosed):
            store.assign(d1, "cust-9999")  # version 1 takes no new data
        store.assign_many(d2, subjects[:100], [T0 + 4 * D] * 100)

        clock.t = v2.mature_at()
        r1 = store.analyse(d1)
        r2 = store.analyse(d2)
        # version 1's data is analysed only under version 1, which ended early (superseded)
        assert r1.plan_digest == d1 and r2.plan_digest == d2
        assert sum(a.assigned_subjects for a in r1.arms) == 300 and r1.outcomes.rows == 30
        assert (
            "plan_superseded" in r1.reasons and r1.verdict == "inconclusive" and r1.end_state == "superseded"
        )
        assert r1.primary is None
        assert sum(a.assigned_subjects for a in r2.arms) == 100 and r2.outcomes.rows == 0
        assert r2.required_total == v2.required_total != r1.required_total
        # records are analysed only under their own plan: the pure analysis refuses another digest
        with pytest.raises(ValueError, match="digest"):
            analyse(v2, d1, store.run_info(d1), store.load_records(d1), clock.t)


def test_plan_values_cannot_switch_checks_off() -> None:
    base = simulated_plan().model_dump(mode="json")
    arms = base["arms"]
    refused = (
        ({"guardrails": []}, "guardrails"),  # the fallback guardrail is required (its limit may be pending)
        (
            {"guardrails": [{"name": "fallback_rate", "max_value": {"value": 1.0, "source": "simulated"}}]},
            "fallback_rate limit",
        ),
        ({"max_unexplained_exposure_loss": 1.0}, "max_unexplained_exposure_loss"),
        ({"max_unexplained_exposure_loss": 0.0}, "max_unexplained_exposure_loss"),
        ({"label_maturity_hours": 0.0}, "label_maturity_hours"),
        ({"primary": {**base["primary"], "window_hours": 0.5}}, "outcome window"),
        # a 5/95 split makes the planned test unreliable for the small arm
        ({"arms": [{**arms[0], "probability": 0.95}, {**arms[1], "probability": 0.05}]}, r"at least 0\.1"),
    )
    for bad, reason in refused:
        with pytest.raises(ValidationError, match=reason):
            ABPlan.model_validate({**base, **bad})
    with pytest.raises(PlanError, match=r"at least 0\.1"):
        simulated_plan(treatment_share=0.05)
    # the bounds themselves are accepted
    ok = simulated_plan(treatment_share=0.1, label_maturity_hours=1.0, max_fallback_rate=0.5)
    assert ok.required_per_arm is not None and min(ok.required_per_arm.values()) >= 30


# ----------------------------------------------------------------------------- S06-S3


def test_itt_counts_subjects_not_requests_and_keeps_fallback_users(tmp_path: Path) -> None:
    plan = simulated_plan(experiment_id="exp-itt", salt="salt-itt")
    assert plan.required_total is not None
    responder = SimulatedResponder(
        base_rate=0.10,
        effect=0.08,
        fallback_rate=0.35,
        exposure_rate=0.9,
        mean_extra_requests=3.0,
        mean_extra_outcomes=1.5,
        stray_outcome_rate=0.05,
    )
    replay = simulate(plan, responder, n_subjects=math.ceil(plan.required_total * 1.2), seed=11)
    end_time = max(plan.mature_at(), replay.latest)
    t_idx = next(i for i, a in enumerate(plan.arms) if a.role == "treatment")
    c_idx = 1 - t_idx
    is_t = replay.arm == t_idx
    converters = np.flatnonzero(replay.counted())

    def run(root: Path, extra: bool) -> tuple[ABStore, str]:
        clock = Clock(T0)
        store = _store(root, clock)
        digest = store.register_plan(plan)
        store.start(digest)
        clock.t = end_time
        write_replay(store, digest, replay)
        if extra:  # more requests (shown) and more outcomes of the same subjects
            preds = [
                PredictionRow(
                    f"extra-{j}", replay.subjects[s], plan.arms[int(replay.arm[s])].name, at=_at(replay, s, 1)
                )
                for j, s in enumerate(converters)
            ]
            assert store.record_predictions(digest, preds) == len(converters) > 100
            shown = [ExposureRow(f"{p.prediction_id}.x", p.prediction_id, True, at=p.at) for p in preds]
            assert store.record_exposures(digest, shown) == len(preds)
            store.record_outcomes(
                digest,
                [
                    OutcomeRow(f"extra-o-{j}", replay.subjects[s], 1.0, _at(replay, s, 5), _at(replay, s, 9))
                    for j, s in enumerate(converters)
                ],
            )
            # an arm other than the assigned one serves only as a recorded fallback
            t_subject = replay.subjects[int(np.flatnonzero(is_t)[0])]
            with pytest.raises(RecordError, match="fallback"):
                store.record_predictions(
                    digest, [PredictionRow("bad-1", t_subject, plan.arms[c_idx].name, at=T0 + D)]
                )
        return store, digest

    store, digest = run(tmp_path / "a", extra=False)
    with store:
        report = store.analyse(digest)
        direct = analyse(plan, digest, store.run_info(digest), replay.record_set(end_time), end_time)
    primary = report.primary
    assert primary is not None and report.reasons == [] and report.phase == "complete"

    # one value per subject: the analysed n is the number of subjects, not of requests or outcomes
    n_requests = len(replay.req_subject)
    assert n_requests > 3 * replay.n_subjects
    assert sum(a.predictions for a in report.arms) == n_requests
    assert primary.n_treatment == int(is_t.sum()) and primary.n_control == int((~is_t).sum())
    assert primary.events_treatment == int(replay.counted()[is_t].sum())
    assert primary.events_control == int(replay.counted()[~is_t].sum())
    assert report.outcomes.distinct_ids > len(converters)  # several outcomes per converter
    assert report.outcomes.outside_window > 0  # stray outcomes after the window are not counted

    # fallback subjects stay in their assigned arm (ITT)
    fell_back = np.bincount(replay.req_subject[replay.req_fallback], minlength=replay.n_subjects)
    requests = np.bincount(replay.req_subject, minlength=replay.n_subjects)
    only_fallback = int(np.sum(is_t & (fell_back == requests)))
    assert only_fallback > 0
    assert report.arm("treatment").assigned_subjects == primary.n_treatment
    assert report.arm("treatment").fallback_predictions == int(replay.req_fallback.sum()) > 0
    assert report.arm("control").fallback_predictions == 0

    # the per-exposure analysis is a labelled secondary one: subjects grouped by the arm shown
    assert len(report.secondary) == 1
    second = report.secondary[0]
    assert second.analysis == "per_exposure_secondary" and "not randomized" in second.label
    assert second.n_treatment <= primary.n_treatment - only_fallback
    assert second.n_control > primary.n_control  # fallback-only treatment subjects were shown control
    assert "intention-to-treat" in primary.label and SIMULATED_NOTE in report.notes

    # the same analysis straight from the replay's arrays (no store) gives the same report
    assert direct.model_dump(exclude={"interim_analyses"}) == report.model_dump(exclude={"interim_analyses"})

    # more requests and more outcomes of the same subjects do not change the primary analysis
    store_b, digest_b = run(tmp_path / "b", extra=True)
    with store_b:
        after = store_b.analyse(digest_b)
    assert sum(a.predictions for a in after.arms) == n_requests + len(converters)
    assert after.primary == primary


def _at(replay: Replay, s: int, offset_us: int) -> datetime:
    return from_micros(int(replay.assigned_us[s]) + offset_us)


# ----------------------------------------------------------------------------- S06-S4


def test_aa_replays_calibrate_the_false_positive_rate() -> None:
    plan = simulated_plan(experiment_id="exp-aa", salt="salt-aa")
    assert plan.required_total is not None and plan.required_per_arm is not None
    replays = 2000
    batch = replay_many(
        plan,
        SimulatedResponder(base_rate=0.10, fallback_rate=0.2),
        n_replays=replays,
        n_subjects=plan.required_total,
        seed=20261116,
    )
    assert batch.label == "simulated" and batch.true_difference == 0.0
    assert np.all(batch.n_control + batch.n_treatment == plan.required_total)

    # assignment: the pooled treatment share follows the plan
    pooled = batch.n_treatment.sum() / (replays * plan.required_total)
    assert abs(pooled - 0.5) <= 5 * math.sqrt(0.25 / (replays * plan.required_total))

    # false winners occur at about alpha (not zero): inside the 99.9% binomial interval around alpha
    lo, hi = binom.interval(0.999, replays, plan.alpha)
    assert lo <= batch.false_winners <= hi
    for role in ("treatment", "control"):  # two-sided: both directions occur
        lo_r, hi_r = binom.interval(0.999, replays, plan.alpha / 2)
        assert lo_r <= batch.count("winner", role) <= hi_r
    # the interval covers the true difference (0) about 95% of the time
    estimated = int(batch.estimated.sum())
    lo_c, hi_c = binom.interval(0.999, estimated, 1 - plan.alpha)
    assert lo_c <= int(batch.ci_covers_truth.sum()) <= hi_c

    # SRM: the alarm rate is about its alpha; its p-values are calibrated at a coarser level too
    assert batch.with_reason("sample_ratio_mismatch") <= binom.ppf(0.999, replays, plan.srm_alpha)
    lo_s, hi_s = binom.interval(0.999, replays, 0.05)
    assert lo_s <= int(np.sum(batch.srm_p < 0.05)) <= hi_s
    # each arm's planned minimum is enforced on its own (a replay whose arm fell short is not decided)
    short = (batch.n_control < plan.required_per_arm["control"]) | (
        batch.n_treatment < plan.required_per_arm["treatment"]
    )
    assert batch.with_reason("insufficient_sample") == int(short.sum()) <= binom.ppf(0.999, replays, 0.002)
    # every replay with an estimate is decided by it; the others name their reason
    assert batch.count("no_detectable_difference") + batch.false_winners == estimated


def test_aa_calibration_holds_for_unbalanced_splits_and_rates_below_the_plan() -> None:
    """A 10/90 split (the smallest allowed arm) with true rates below the planned baseline: the pooled score
    test keeps the false-winner rate at about alpha, and a comparison with too few events is not decided."""
    plan = simulated_plan(experiment_id="exp-aa-unbalanced", salt="salt-u", treatment_share=0.1)
    assert plan.required_total is not None
    low = replay_many(
        plan, SimulatedResponder(base_rate=0.03), n_replays=1000, n_subjects=plan.required_total, seed=31
    )
    lo, hi = binom.interval(0.999, 1000, plan.alpha)
    assert lo <= low.false_winners <= hi
    covered = int(low.ci_covers_truth.sum())
    lo_c, hi_c = binom.interval(0.999, int(low.estimated.sum()), 1 - plan.alpha)
    assert lo_c <= covered <= hi_c
    # a true rate far below the plan: the small arm expects about one event; nothing is decided
    rare = replay_many(
        plan, SimulatedResponder(base_rate=0.002), n_replays=300, n_subjects=plan.required_total, seed=32
    )
    assert rare.false_winners == 0
    assert rare.with_reason("too_few_events") == 300 and rare.count("inconclusive") == 300


# ----------------------------------------------------------------------------- S06-S5


def test_injected_effect_is_detected_at_the_planned_power() -> None:
    plan = simulated_plan(experiment_id="exp-power", salt="salt-power", base_rate=0.10, mde=0.04)
    assert plan.required_total is not None and isinstance(plan.mde, PlannedValue)
    replays = 1000
    responder = SimulatedResponder(
        base_rate=0.10, effect=plan.mde.value, fallback_rate=0.0, exposure_rate=1.0
    )
    batch = replay_many(plan, responder, n_replays=replays, n_subjects=plan.required_total, seed=4)
    assert batch.label == "simulated" and batch.true_difference == pytest.approx(plan.mde.value)
    detected = batch.count("winner", "treatment")
    # the planned power is a minimum: each arm reaches its minimum with probability 0.999, so slightly more
    lo, _ = binom.interval(0.999, replays, plan.power)
    _, hi = binom.interval(0.999, replays, 0.86)
    assert lo <= detected <= hi, f"detected {detected} of {replays}"
    assert batch.count("winner", "control") <= 2  # the wrong direction essentially never wins
    lo_c, hi_c = binom.interval(0.999, int(batch.estimated.sum()), 1 - plan.alpha)
    assert lo_c <= int(batch.ci_covers_truth.sum()) <= hi_c

    # half of the treatment requests falling back dilutes the ITT difference: power drops, nothing is hidden
    diluted = replay_many(
        plan,
        responder.model_copy(update={"fallback_rate": 0.5, "mean_extra_requests": 0.0}),
        n_replays=500,
        n_subjects=plan.required_total,
        seed=5,
    )
    assert diluted.true_difference == pytest.approx(plan.mde.value / 2)
    assert diluted.count("winner", "treatment") / 500 < plan.power - 0.3


# ----------------------------------------------------------------------------- S06-S7

EXPECTED = {
    "recommendation_demo": ("customer", "subject_itt"),
    "fraud_demo": ("customer", "predictive_loss"),
    "anomaly_demo": ("input_digest", "predictive_loss"),
    "vision_demo": ("input_digest", "predictive_loss"),
    "nlp_demo": ("input_digest", "predictive_loss"),
    "forecast_demo": ("origin_day", "mechanism_and_backtest"),
}


def test_every_case_has_a_unit_and_an_honest_analysis_kind(tmp_path: Path) -> None:
    assert set(CASE_DESIGNS) == set(EXPECTED)
    end = T0 + 14 * D
    clock = Clock(T0)
    with _store(tmp_path, clock) as store:
        for case, (unit, kind) in EXPECTED.items():
            plan = template_plan(
                case, experiment_id=f"tpl-{case}", salt="s", starts_at=T0, ends_at=end, created_at=T0
            )
            assert (plan.unit, plan.analysis_kind, plan.evidence) == (unit, kind, "online")
            assert plan.pending() and SIMULATED_NOTE not in plan.notes
            with pytest.raises(PlanNotReady):
                store.start(store.register_plan(plan))
            if kind == "subject_itt":
                assert plan.primary is not None and plan.primary.kind == "conversion"
                assert HISTORICAL_NOTE in plan.notes
            elif kind == "predictive_loss":
                assert plan.primary is not None and (plan.primary.kind, plan.primary.direction) == (
                    "mean",
                    "decrease",
                )
                assert any("not a causal effect" in n for n in plan.notes)
            else:
                assert plan.primary is None and plan.mde is None and plan.required_total is None
                assert any("no user-level causal estimate" in n for n in plan.notes)
            assert plan.primary is None or "ctr" not in plan.primary.name

        reco = template_plan(
            "recommendation_demo", experiment_id="x", salt="s", starts_at=T0, ends_at=end, created_at=T0
        ).model_dump(mode="json")
        refused = (
            {"analysis_kind": "predictive_loss"},  # not the case's design
            {"unit": "request"},  # requests are not the unit
            {"evidence": "historical"},  # a historical rate is not an intervention effect
            {"primary": {**reco["primary"], "name": "ctr_uplift"}},
            {"baseline": {"value": 0.1, "source": "simulated"}},  # simulated values with online evidence
        )
        for bad in refused:
            with pytest.raises(ValidationError):
                ABPlan.model_validate({**reco, **bad})
        nlp = template_plan("nlp_demo", experiment_id="x", salt="s", starts_at=T0, ends_at=end, created_at=T0)
        with pytest.raises(ValidationError):
            ABPlan.model_validate({**nlp.model_dump(mode="json"), "analysis_kind": "subject_itt"})

        # forecast: the mechanism is checked, no causal estimate is made
        human = [Guardrail(name="fallback_rate", max_value=PlannedValue(value=0.2, source="human"))]
        fc = make_plan(
            experiment_id="fc",
            case="forecast_demo",
            salt="s",
            starts_at=T0,
            ends_at=end,
            created_at=T0,
            guardrails=human,
        )
        fc_digest = store.register_plan(fc)
        store.start(fc_digest)
        # predictive loss (simulated losses): the arm with the lower mean loss wins
        loss = make_plan(
            experiment_id="nlp-loss",
            case="nlp_demo",
            salt="s",
            starts_at=T0,
            ends_at=end,
            created_at=T0,
            evidence="simulated",
            baseline=_sim(0.2),
            mde=_sim(0.05),
            guardrails=[Guardrail(name="fallback_rate", max_value=_sim(0.5))],
        )
        assert loss.required_total is not None
        d = store.register_plan(loss)
        store.start(d)
        clock.t = T0 + 14 * D - H
        days = [f"2026-12-{day:02d}" for day in range(1, 15)]
        store.assign_many(fc_digest, days, [T0 + i * D for i in range(14)])
        units = [f"digest-{i:05d}" for i in range(loss.required_total + 100)]
        decisions = store.assign_many(d, units, [T0 + H] * len(units))
        rng = np.random.default_rng(3)
        rows = []
        for i, dec in enumerate(decisions):
            assert dec is not None
            mean = 0.30 if dec.arm == loss.control.name else 0.20
            rows.append(OutcomeRow(f"l-{i}", units[i], float(rng.normal(mean, 0.2)), T0 + 2 * H, T0 + 3 * H))
        store.record_outcomes(d, rows)

        clock.t = max(fc.mature_at(), loss.mature_at())
        fc_report = store.analyse(fc_digest)
        assert fc_report.verdict == "mechanism_checked" and fc_report.primary is None
        assert fc_report.reasons == ["no_causal_estimate"] and fc_report.evidence == "online"
        loss_report = store.analyse(d)
        assert loss_report.verdict == "winner" and loss_report.winner_arm == loss.treatment.name
        assert loss_report.primary is not None and loss_report.primary.difference < 0
        assert loss_report.coverage_p_value is not None and loss_report.coverage_p_value > 0.5


def test_cli_template_register_start_and_analyse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "project"
    root.mkdir()
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(root))
    runner = CliRunner()
    when = ["--starts-at", "2026-12-01T00:00:00Z", "--ends-at", "2026-12-15T00:00:00Z"]
    for case, (unit, kind) in EXPECTED.items():
        res = runner.invoke(
            abtest_app, ["template", "--case", case, "--experiment-id", f"cli-{case}", "--salt", "s", *when]
        )
        assert res.exit_code == 0, res.output[-300:]
        out = json.loads(res.stdout)
        assert (out["plan"]["unit"], out["plan"]["analysis_kind"]) == (unit, kind) and out["pending"]
    res = runner.invoke(abtest_app, ["sample-size", "--baseline", "0.1", "--mde", "0.04"])
    assert res.exit_code == 0 and json.loads(res.stdout)["required_total"] == simulated_plan().required_total

    # a plan running now (the CLI uses the system clock; there is no option to choose another time)
    start = datetime.now(UTC).replace(minute=0, second=0, microsecond=0) - D
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(
        simulated_plan(experiment_id="cli-sim", starts_at=start).model_dump_json(), encoding="utf-8"
    )
    res = runner.invoke(abtest_app, ["register", str(plan_file)])
    assert res.exit_code == 0, res.output[-300:]
    digest = json.loads(res.stdout)["digest"]
    assert runner.invoke(abtest_app, ["start", digest]).exit_code == 0
    assert runner.invoke(abtest_app, ["start", digest]).exit_code == 1
    for look in (0, 1):
        res = runner.invoke(abtest_app, ["analyse", digest])
        assert res.exit_code == 0, res.output[-300:]
        report = json.loads(res.stdout)["report"]
        assert report["verdict"] == "inconclusive" and "analysis_before_fixed_end" in report["reasons"]
        assert report["primary"] is None and report["plan"]["evidence"] == "simulated"
        assert report["plan_digest"] == digest
        assert report["interim_analyses"] == look  # every look is recorded and counted
    assert runner.invoke(abtest_app, ["analyse", digest, "--as-of", "2099-01-01T00:00:00Z"]).exit_code != 0
    assert runner.invoke(abtest_app, ["analyse", digest, "--no-record"]).exit_code != 0
    assert (root / ".factory" / "control.sqlite").is_file()
