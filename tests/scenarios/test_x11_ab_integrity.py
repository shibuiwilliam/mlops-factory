"""X11: integrity faults of an A/B experiment never produce a winner (S06-S6, ADR-0049).

Each test injects one fault into a simulated replay whose clean version declares the injected winner
(`test_clean_replay_declares_the_injected_winner`), so a refusal is caused by the fault, not by a lack of
effect. Faults: sample ratio mismatch (lost treatment records), duplicate outcomes, unexplained exposure
loss, immature labels, early peeking (also with a chosen future analysis time), insufficient sample, arms
that do not follow the plan's hash, an emergency stop, late labels after the cut-off, differential outcome
missingness, outcomes of unassigned subjects, conversion values, an arm with (almost) no events, rewriting
records with INSERT OR REPLACE, and forged reports. Stores run on an injected clock that the tests move
forward; records are written only once they have happened. Synthetic subject ids only; assertion
messages carry counts and reason codes.
"""

from __future__ import annotations

import inspect
import math
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from mlops_factory.abtest import stats
from mlops_factory.abtest.analysis import RecordSet, RunInfo, analyse, from_micros, micros
from mlops_factory.abtest.plan import ABPlan, Guardrail, PlannedValue, make_plan
from mlops_factory.abtest.report import INTEGRITY_REASONS, ABReport
from mlops_factory.abtest.responder import (
    REPLAY_START,
    Replay,
    SimulatedResponder,
    simulate,
    simulated_plan,
    write_replay,
)
from mlops_factory.abtest.store import ABError, ABStore, ClockError, ExperimentClosed, OutcomeRow, RecordError
from mlops_factory.canonical import canonical_bytes
from mlops_factory.paths import FactoryPaths

T0 = REPLAY_START
H = timedelta(hours=1)
D = timedelta(days=1)
RESPONDER = SimulatedResponder(
    base_rate=0.10, effect=0.10, fallback_rate=0.1, exposure_rate=0.9, label_delay_hours=24.0
)


class Clock:
    def __init__(self, t: datetime) -> None:
        self.t = t

    def __call__(self) -> datetime:
        return self.t


def _replay(
    n_factor: float = 1.3, seed: int = 2026, responder: SimulatedResponder = RESPONDER
) -> tuple[ABPlan, Replay]:
    plan = simulated_plan(experiment_id="x11", salt="x11-salt")
    assert plan.required_total is not None
    return plan, simulate(plan, responder, n_subjects=math.ceil(plan.required_total * n_factor), seed=seed)


def _started(root: Path, plan: ABPlan) -> tuple[ABStore, str, Clock]:
    clock = Clock(plan.starts_at)
    store = ABStore.for_paths(FactoryPaths(root / "project"), clock=clock)
    digest = store.register_plan(plan)
    store.start(digest)
    return store, digest, clock


def _recorded(
    root: Path,
    plan: ABPlan,
    replay: Replay,
    *,
    drop_subjects: np.ndarray | None = None,
    drop_exposures: np.ndarray | None = None,
) -> tuple[ABStore, str, Clock]:
    """A started store whose clock is after the last label cut-off, with the whole replay written."""
    store, digest, clock = _started(root, plan)
    clock.t = max(plan.mature_at(), replay.latest)
    write_replay(store, digest, replay, drop_subjects=drop_subjects, drop_exposures=drop_exposures)
    return store, digest, clock


def _recompute(store: ABStore, plan: ABPlan, digest: str) -> ABReport:
    """The analysis of the stored records as of the time they were read, without recording it (test only)."""
    records = store.load_records(digest)
    return analyse(plan, digest, store.run_info(digest), records, from_micros(records.read_at_us))


def _no_winner(report: ABReport, reason: str) -> None:
    assert reason in report.reasons, report.reasons
    assert report.verdict in ("invalid", "inconclusive") and report.winner_arm is None
    assert report.verdict == ("invalid" if set(report.reasons) & INTEGRITY_REASONS else "inconclusive")
    assert report.primary is None and report.secondary == []  # any refusal hides the estimate
    assert 0.0 <= report.label_coverage <= 1.0


def _t_idx(plan: ABPlan) -> int:
    return next(i for i, a in enumerate(plan.arms) if a.role == "treatment")


def test_clean_replay_declares_the_injected_winner(tmp_path: Path) -> None:
    plan, replay = _replay()
    store, digest, _ = _recorded(tmp_path, plan, replay)
    with store:
        report = store.analyse(digest)
    assert report.reasons == [] and report.verdict == "winner" and report.winner_arm == plan.treatment.name
    assert report.label_coverage == 1.0 and not report.srm.mismatch and report.srm.tested
    # explained non-exposure (not shown, with a reason) is not a loss
    assert all(a.not_shown_explained > 0 and a.exposure_missing == 0 for a in report.arms)
    assert report.evidence == "simulated" and report.primary is not None


def test_sample_ratio_mismatch_blocks_the_winner(tmp_path: Path) -> None:
    plan, replay = _replay()
    rng = np.random.default_rng(1)
    lost = (replay.arm == _t_idx(plan)) & (rng.random(replay.n_subjects) < 0.25)  # treatment records lost
    store, digest, _ = _recorded(tmp_path, plan, replay, drop_subjects=lost)
    with store:
        report = store.analyse(digest)
    _no_winner(report, "sample_ratio_mismatch")
    assert report.srm.p_value is not None and report.srm.p_value < plan.srm_alpha
    assert report.arm("treatment").assigned_subjects < report.arm("control").assigned_subjects
    assert report.outcomes.without_assignment > 0  # outcomes of the lost subjects are not attributed


def test_duplicate_outcomes_are_detected_not_double_counted(tmp_path: Path) -> None:
    plan, replay = _replay()
    store, digest, _ = _recorded(tmp_path / "a", plan, replay)
    with store:
        before = _recompute(store, plan, digest)
        first = [
            OutcomeRow(
                replay.outcome_id(j),
                replay.outcome_subject_id(j),
                1.0,
                from_micros(int(replay.out_event_us[j])),
                from_micros(int(replay.out_observed_us[j])),
            )
            for j in range(20)
        ]
        # an identical resend is not stored again and changes nothing
        assert store.record_outcomes(digest, first) == ["replayed"] * 20
        resent = _recompute(store, plan, digest)
        assert resent.outcomes == before.outcomes and resent.primary == before.primary
        assert resent.verdict == "winner"
        # the same outcome id with another content is stored, counted once and invalidates the analysis
        changed = OutcomeRow(
            first[0].outcome_id, first[0].subject_id, 1.0, first[0].event_at, first[0].observed_at + H
        )
        assert store.record_outcomes(digest, [changed]) == ["conflict"]
        report = store.analyse(digest)
    _no_winner(report, "duplicate_outcomes")
    assert report.outcomes.duplicate_ids == 1
    assert report.outcomes.rows == before.outcomes.rows + 1
    assert report.outcomes.distinct_ids == before.outcomes.distinct_ids

    # a duplicate row written past the store's API is found by the analysis as well
    store, digest, _ = _recorded(tmp_path / "b", plan, replay)
    with store:
        store.connection.execute(
            "INSERT INTO ab_outcomes(plan_digest, outcome_id, subject_id, value, content_digest, event_at,"
            " event_us, observed_at, observed_us) SELECT plan_digest, outcome_id, subject_id, value,"
            " content_digest, event_at, event_us, observed_at, observed_us FROM ab_outcomes"
            " WHERE plan_digest=? ORDER BY seq LIMIT 3",
            (digest,),
        )
        raw = store.analyse(digest)
    _no_winner(raw, "duplicate_outcomes")
    assert raw.outcomes.duplicate_ids == 3


def test_unexplained_exposure_loss_blocks_the_winner(tmp_path: Path) -> None:
    plan, replay = _replay()
    rng = np.random.default_rng(2)
    in_treatment = replay.arm[replay.req_subject] == _t_idx(plan)
    lost = in_treatment & (rng.random(len(replay.req_subject)) < 0.05)  # exposure records that never came
    store, digest, _ = _recorded(tmp_path, plan, replay, drop_exposures=lost)
    with store:
        report = store.analyse(digest)
    _no_winner(report, "unexplained_exposure_loss")
    assert report.arm("treatment").exposure_missing == int(lost.sum()) > 0
    assert report.arm("control").exposure_missing == 0


def test_immature_labels_withhold_the_winner_and_show_coverage(tmp_path: Path) -> None:
    plan, replay = _replay()
    store, digest, clock = _started(tmp_path, plan)
    with store:
        reports = []
        previous: datetime | None = None
        for t in (
            plan.ends_at + plan.window,
            plan.ends_at + plan.window + plan.maturity / 2,
            plan.mature_at(),
        ):
            clock.t = t
            write_replay(store, digest, replay, since=previous)  # only what has happened by now
            previous = t
            reports.append(store.analyse(digest))
    early, later, final = reports
    _no_winner(early, "labels_not_mature")
    assert "analysis_before_fixed_end" not in early.reasons and early.phase == "labels_maturing"
    assert 0.5 < early.label_coverage < later.label_coverage < 1.0
    assert "labels_not_mature" in later.reasons
    assert final.label_coverage == 1.0 and final.verdict == "winner" and final.phase == "complete"
    assert final.interim_analyses == 0  # analyses after the end of the run are not interim looks


def test_early_peeking_shows_no_estimate_and_is_counted(tmp_path: Path) -> None:
    plan, replay = _replay()
    store, digest, clock = _started(tmp_path, plan)
    midpoint = plan.starts_at + (plan.ends_at - plan.starts_at) / 2
    with store:
        # there is no way to choose the analysis time: it is the store's clock
        assert "as_of" not in inspect.signature(store.analyse).parameters
        with pytest.raises(TypeError):
            store.analyse(digest, as_of=plan.mature_at())  # type: ignore[call-arg]
        peeks = []
        previous: datetime | None = None
        for t in (midpoint, midpoint + D):
            clock.t = t
            write_replay(store, digest, replay, since=previous)
            previous = t
            peeks.append(store.analyse(digest))
        # records read mid-run cannot be analysed as of a later time (no future as_of in the library either)
        with pytest.raises(ValueError, match="later than the time the records were read"):
            analyse(plan, digest, store.run_info(digest), store.load_records(digest), plan.mature_at())
        # the run goes on after a look; the final analysis is made once, after the last cut-off
        clock.t = plan.mature_at()
        write_replay(store, digest, replay, since=previous)
        final = store.analyse(digest)
        looks = store.connection.execute("SELECT COUNT(*) FROM ab_analyses WHERE plan_digest=?", (digest,))
        assert looks.fetchone()[0] == 3  # every look is recorded
    for peek in peeks:
        _no_winner(peek, "analysis_before_fixed_end")
        assert peek.phase == "running"
        assert peek.model_dump_json().count('"p_value"') == 1  # the SRM's only: no effect p-value leaks
        assert peek.srm.tested  # the ratio can be watched during the run; the effect cannot
    assert [p.interim_analyses for p in peeks] == [0, 1]
    assert final.verdict == "winner" and final.interim_analyses == 2


def test_insufficient_sample_blocks_the_winner_even_with_a_large_effect(tmp_path: Path) -> None:
    plan, replay = _replay(n_factor=0.5)
    t = replay.arm == _t_idx(plan)
    counted = replay.counted()
    # the data alone would look significant ...
    raw = stats.conversion_test(
        int(counted[~t].sum()), int((~t).sum()), int(counted[t].sum()), int(t.sum()), alpha=plan.alpha
    )
    assert raw.significant
    store, digest, _ = _recorded(tmp_path, plan, replay)
    with store:
        report = store.analyse(digest)
    # ... but the plan's test needs the planned sample in every arm
    _no_winner(report, "insufficient_sample")
    assert all(a.analysed_subjects < (report.required_subjects(a.role) or 0) for a in report.arms)


def test_assignment_that_does_not_follow_the_hash_is_flagged(tmp_path: Path) -> None:
    plan, replay = _replay()
    store, digest, _ = _recorded(tmp_path, plan, replay)
    at = plan.starts_at + D
    with store:
        # 60 subjects written past the store's API, all in the first arm whatever their hash says
        rows = [
            (
                digest,
                f"intruder-{i:03d}",
                plan.arms[0].name,
                0.5,
                plan.arms[0].probability,
                at.isoformat(),
                micros(at),
            )
            for i in range(60)
        ]
        store.connection.executemany(
            "INSERT INTO ab_assignments(plan_digest, subject_id, arm, bucket, probability, assigned_at,"
            " assigned_us) VALUES (?,?,?,?,?,?,?)",
            rows,
        )
        report = store.analyse(digest)
        honest = store.load_records(digest)
    flagged = int(np.sum(honest.arm != honest.expected_arm))
    assert 0 < flagged <= 60  # every intruder whose hash arm is not the recorded one
    _no_winner(report, "assignment_mismatch")
    assert report.assignment_mismatches == flagged


def test_emergency_stop_is_inconclusive_and_hides_the_estimate(tmp_path: Path) -> None:
    plan, replay = _replay(n_factor=2.2)  # enough subjects by the stop: the stop is the only reason
    store, digest, clock = _started(tmp_path, plan)
    stop_at = plan.starts_at + 10 * D
    with store:
        clock.t = stop_at
        after_stop = replay.assigned_us >= micros(stop_at)  # these subjects never enter the run
        write_replay(store, digest, replay, drop_subjects=after_stop)
        store.stop(digest, reason="emergency stop (pre-approved)")
        clock.t = stop_at + H
        with pytest.raises(ExperimentClosed):
            store.assign(digest, "sim-late")
        clock.t = stop_at + plan.window + plan.maturity
        # outcomes keep arriving for the subjects who entered before the stop (nobody else is in the run)
        s = replay.out_subject
        entered = (s >= 0) & (replay.assigned_us[np.maximum(s, 0)] < micros(stop_at))
        late = (
            entered & (replay.out_observed_us > micros(stop_at)) & (replay.out_observed_us <= micros(clock.t))
        )
        rows = [
            OutcomeRow(
                replay.outcome_id(int(j)),
                replay.outcome_subject_id(int(j)),
                1.0,
                from_micros(int(replay.out_event_us[j])),
                from_micros(int(replay.out_observed_us[j])),
            )
            for j in np.flatnonzero(late)
        ]
        assert set(store.record_outcomes(digest, rows)) == {"recorded"}
        report = store.analyse(digest)
    _no_winner(report, "stopped_early")
    assert report.reasons == ["stopped_early"]
    assert report.end_state == "stopped" and report.ended_at == stop_at
    assert report.phase == "complete" and report.label_coverage == 1.0


def test_late_labels_do_not_change_the_final_result(tmp_path: Path) -> None:
    """Outcomes observed after a subject's label cut-off are excluded and counted; the final analysis is
    fixed once, and later analyses return it."""
    responder = RESPONDER.model_copy(update={"effect": 0.0})
    plan, replay = _replay(responder=responder, seed=7)
    at_maturity = analyse(
        plan,
        plan.digest(),
        RunInfo(plan.starts_at, None),
        replay.record_set(plan.mature_at()),
        plan.mature_at(),
    )
    assert at_maturity.verdict == "no_detectable_difference" and at_maturity.primary is not None

    # late conversions of treatment subjects that had none: in their window, observed after their cut-off
    t_idx = _t_idx(plan)
    counted = replay.counted()
    late_subjects = np.flatnonzero((replay.arm == t_idx) & ~counted)[:300]
    window, maturity = plan.window, plan.maturity
    late = [
        OutcomeRow(
            f"late-{i}",
            replay.subjects[s],
            1.0,
            from_micros(int(replay.assigned_us[s])) + H,
            from_micros(int(replay.assigned_us[s])) + window + maturity + D,
        )
        for i, s in enumerate(late_subjects)
    ]
    p = at_maturity.primary
    assert p.events_treatment is not None and p.events_control is not None
    counted_late = stats.conversion_test(
        p.events_control, p.n_control, p.events_treatment + len(late), p.n_treatment, alpha=plan.alpha
    )
    assert counted_late.significant  # counting them would have produced a winner

    store, digest, clock = _started(tmp_path, plan)
    with store:
        clock.t = plan.mature_at() + 20 * D
        write_replay(store, digest, replay)
        store.record_outcomes(digest, late)
        final = store.analyse(digest)
        assert final.verdict == at_maturity.verdict and final.primary == at_maturity.primary
        assert final.outcomes.after_cutoff == len(late)
        # fixed once: a later call returns the same report, records nothing new and accepts no record
        clock.t += 5 * D
        assert store.analyse(digest).content_digest() == final.content_digest()
        assert store.connection.execute("SELECT COUNT(*) FROM ab_analyses").fetchone()[0] == 1
        with pytest.raises(ExperimentClosed):
            store.record_outcomes(
                digest, [OutcomeRow("after-final", replay.subjects[0], 1.0, T0 + H, T0 + 2 * H)]
            )


def test_differential_outcome_missingness_is_invalid(tmp_path: Path) -> None:
    """A mean (predictive-loss) plan where the treatment arm's high-loss labels never arrive."""
    sim = PlannedValue(value=0.2, source="simulated")
    plan = make_plan(
        experiment_id="x11-loss",
        case="nlp_demo",
        salt="s",
        starts_at=T0,
        ends_at=T0 + 14 * D,
        created_at=T0,
        evidence="simulated",
        baseline=sim,
        mde=PlannedValue(value=0.05, source="simulated"),
        guardrails=[Guardrail(name="fallback_rate", max_value=PlannedValue(value=0.5, source="simulated"))],
    )
    assert plan.required_total is not None
    store, digest, clock = _started(tmp_path, plan)
    rng = np.random.default_rng(5)
    with store:
        clock.t = T0 + 3 * H
        units = [f"digest-{i:05d}" for i in range(int(plan.required_total * 1.5))]
        decisions = store.assign_many(digest, units, [T0 + H] * len(units))
        rows, kept = [], {"control": [], "treatment": []}
        for i, dec in enumerate(decisions):
            assert dec is not None
            loss = float(rng.normal(0.30, 0.2))  # the same loss distribution in both arms
            role = "treatment" if dec.arm == plan.treatment.name else "control"
            if role == "treatment" and loss > 0.30:
                continue  # the label of a high-loss treatment record never arrives
            kept[role].append(loss)
            rows.append(OutcomeRow(f"l-{i}", units[i], loss, T0 + 2 * H, T0 + 3 * H))
        store.record_outcomes(digest, rows)
        clock.t = plan.mature_at()
        report = store.analyse(digest)
    naive = stats.mean_difference(
        float(np.mean(kept["control"])),
        float(np.std(kept["control"], ddof=1)),
        len(kept["control"]),
        float(np.mean(kept["treatment"])),
        float(np.std(kept["treatment"], ddof=1)),
        len(kept["treatment"]),
        alpha=plan.alpha,
    )
    assert naive.significant and naive.diff < 0  # the observed labels alone would crown the treatment
    _no_winner(report, "differential_outcome_missingness")
    assert report.coverage_p_value is not None and report.coverage_p_value < plan.srm_alpha
    assert report.arm("treatment").analysed_subjects < report.arm("treatment").assigned_subjects


def test_outcome_subject_ids_are_normalised_and_unassigned_outcomes_are_a_reason(tmp_path: Path) -> None:
    plan, replay = _replay()
    store, digest, _ = _recorded(tmp_path / "a", plan, replay)
    with store:
        before = _recompute(store, plan, digest)
        s = int(np.flatnonzero(~replay.counted())[0])
        role = plan.arms[int(replay.arm[s])].role
        at = from_micros(int(replay.assigned_us[s]))
        padded = f"  {replay.subjects[s]} "  # the same subject with surrounding whitespace
        assert store.record_outcomes(digest, [OutcomeRow("padded-1", padded, 1.0, at + H, at + 2 * H)]) == [
            "recorded"
        ]
        with pytest.raises(RecordError):
            store.record_outcomes(digest, [OutcomeRow("blank-1", "   ", 1.0, at + H, at + 2 * H)])
        after = _recompute(store, plan, digest)
    assert after.outcomes.without_assignment == before.outcomes.without_assignment
    assert after.arm(role).events == (before.arm(role).events or 0) + 1

    # a material share of outcomes of never-assigned subjects means the join is broken: invalid
    leaky = RESPONDER.model_copy(update={"unassigned_outcome_rate": 0.05})
    plan_b, replay_b = _replay(responder=leaky)
    store, digest, _ = _recorded(tmp_path / "b", plan_b, replay_b)
    with store:
        report = store.analyse(digest)
    _no_winner(report, "outcomes_without_assignment")
    assert report.outcomes.without_assignment > 0.01 * report.outcomes.distinct_ids


def test_conversion_counts_only_outcomes_with_value_one(tmp_path: Path) -> None:
    plan = simulated_plan(experiment_id="x11-values", salt="s")
    store, digest, clock = _started(tmp_path, plan)
    with store:
        clock.t = T0 + 3 * H
        subjects = [f"cust-{i:04d}" for i in range(300)]
        store.assign_many(digest, subjects, [T0 + H] * len(subjects))
        # observed non-conversions (value 0) are not conversions
        store.record_outcomes(
            digest, [OutcomeRow(f"z-{i}", s, 0.0, T0 + 2 * H, T0 + 3 * H) for i, s in enumerate(subjects)]
        )
        with pytest.raises(RecordError):
            store.record_outcomes(digest, [OutcomeRow("half", subjects[0], 0.5, T0 + 2 * H, T0 + 3 * H)])
        clock.t = plan.mature_at()
        report = store.analyse(digest)
    assert report.outcomes.distinct_ids == 300
    assert [a.events for a in report.arms] == [0, 0]
    assert sum(a.analysed_subjects for a in report.arms) == 300


def test_an_arm_with_almost_no_events_is_not_a_winner() -> None:
    """0 of 1100 vs 4 of 1100: the unpooled Wald test gave the zero arm no variance (p about 0.045)."""
    plan = simulated_plan(experiment_id="x11-rare", salt="s")
    n = 1100
    arm = np.repeat(np.arange(2, dtype=np.intp), n)
    t_idx = _t_idx(plan)
    start = micros(plan.starts_at)
    assigned = start + np.arange(2 * n, dtype=np.int64) * 1_000_000
    treated = np.flatnonzero(arm == t_idx)[:4].astype(np.intp)
    events = assigned[treated] + 1_000
    records = RecordSet(
        arm=arm,
        expected_arm=arm,
        assigned_us=assigned,
        pred_subject=np.zeros(0, dtype=np.intp),
        pred_served=np.zeros(0, dtype=np.intp),
        pred_fallback=np.zeros(0, dtype=bool),
        pred_us=np.zeros(0, dtype=np.int64),
        pred_exposure=np.zeros(0, dtype=np.int8),
        out_subject=treated,
        out_value=np.ones(4),
        out_event_us=events,
        out_observed_us=events,
        out_rows=4,
        out_duplicate_ids=0,
        read_at_us=micros(plan.mature_at()),
    )
    report = analyse(plan, plan.digest(), RunInfo(plan.starts_at, None), records, plan.mature_at())
    assert stats.too_few_events(0, n, 4, n)
    _no_winner(report, "too_few_events")
    assert report.reasons == ["too_few_events"]


def test_insert_or_replace_cannot_rewrite_records(tmp_path: Path) -> None:
    plan, replay = _replay(n_factor=0.2)
    store, digest, _ = _recorded(tmp_path, plan, replay)
    with store:
        store.analyse(digest)
        c = store.connection
        tables = {
            "ab_plans": "plan_digest",
            "ab_runs": "seq",
            "ab_assignments": "subject_id",
            "ab_predictions": "prediction_id",
            "ab_exposures": "exposure_id",
            "ab_outcomes": "seq",
            "ab_analyses": "seq",
            "ab_clock": "id",
        }
        for table, key in tables.items():
            cols = [r[1] for r in c.execute(f"PRAGMA table_info({table})")]
            before = c.execute(f"SELECT * FROM {table} ORDER BY {key} LIMIT 1").fetchone()
            assert before is not None, table
            with pytest.raises(sqlite3.DatabaseError):
                c.execute(
                    f"INSERT OR REPLACE INTO {table}({', '.join(cols)}) "
                    f"SELECT {', '.join(cols)} FROM {table} ORDER BY {key} LIMIT 1"
                )
            after = c.execute(f"SELECT * FROM {table} ORDER BY {key} LIMIT 1").fetchone()
            assert tuple(after) == tuple(before), table
            n_rows = c.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            assert n_rows >= 1


def test_forged_reports_are_refused(tmp_path: Path) -> None:
    """Every threshold comes from the embedded plan, whose digest is the report's plan digest; reasons,
    phase, checks, estimates and the verdict are re-derived from the report's own counts."""
    plan, replay = _replay()
    store, digest, _ = _recorded(tmp_path, plan, replay)
    with store:
        report = store.analyse(digest)
    assert report.verdict == "winner" and report.primary is not None
    assert report.plan == plan and report.plan_digest == digest
    good: dict[str, Any] = report.model_dump(mode="json")
    plan_doc = good["plan"]
    lenient = simulated_plan(experiment_id="x11", salt="x11-salt", mde=0.2).model_dump(mode="json")

    def forged(**changes: Any) -> dict[str, Any]:
        return {**good, **changes}

    forgeries = {
        "srm mismatch with no reason": forged(srm={**good["srm"], "mismatch": True}),
        "running phase": forged(phase="running", as_of=good["started_at"]),
        "assignment mismatches": forged(assignment_mismatches=17),
        "duplicate outcomes": forged(outcomes={**good["outcomes"], "duplicate_ids": 40}),
        "lower arm minimum in the embedded plan": forged(
            plan={**plan_doc, "required_per_arm": dict.fromkeys(plan_doc["required_per_arm"], 30)}
        ),
        "no guardrail in the embedded plan": forged(plan={**plan_doc, "guardrails": []}),
        "a lenient plan under this plan's digest": forged(plan=lenient),
        "p-value against the interval": forged(primary={**good["primary"], "p_value": 0.9}),
        "another verdict": forged(verdict="no_detectable_difference", winner_arm=None),
        "reasons with the estimate kept": forged(reasons=["stopped_early"]),
        "notes removed": forged(notes=[]),
    }
    refused = []
    for name, doc in forgeries.items():
        with pytest.raises(ValidationError):
            ABReport.model_validate(doc)
        refused.append(name)
    assert len(refused) == len(forgeries)
    assert ABReport.model_validate(good) == report


def test_a_future_clock_cannot_fix_the_final_from_partial_data(tmp_path: Path) -> None:
    """A live run on the system clock, a week in: another process whose clock says the labels are mature
    can neither analyse nor write; the library cannot read records as of a later time either."""
    wall = datetime.now(UTC).replace(microsecond=0)
    plan = simulated_plan(experiment_id="x11-live", salt="live", starts_at=wall - 7 * D)
    assert plan.required_total is not None
    replay = simulate(plan, RESPONDER, n_subjects=math.ceil(plan.required_total * 2.5), seed=7)
    paths = FactoryPaths(tmp_path / "project")
    with ABStore.for_paths(paths, clock=lambda: plan.starts_at) as starter:  # the run began a week ago
        digest = starter.register_plan(plan)
        starter.start(digest)
    with ABStore.for_paths(paths) as live:  # the system clock
        write_replay(live, digest, replay)  # only what has happened by now
        first = live.analyse(digest)
        _no_winner(first, "analysis_before_fixed_end")
        assert "read_at" not in inspect.signature(live.load_records).parameters
        with pytest.raises(ValueError, match="later than the time the records were read"):
            analyse(plan, digest, live.run_info(digest), live.load_records(digest), plan.mature_at())

        future = ABStore.for_paths(paths, clock=plan.mature_at)
        with future:
            for attempt in (
                lambda: future.analyse(digest),
                lambda: future.assign(digest, "sim-future", at=wall),
                lambda: future.record_outcomes(
                    digest, [OutcomeRow("f-1", replay.subjects[0], 1.0, wall, wall)]
                ),
                lambda: future.stop(digest, reason="x"),
            ):
                with pytest.raises(ClockError, match="ahead of the system clock"):
                    attempt()
        # nothing was fixed: the live run goes on and its next look is still an interim one
        assert live.final_report(digest) is None
        assert live.assign(digest, "sim-late-subject").in_experiment
        second = live.analyse(digest)
        assert second.phase == "running" and second.primary is None and second.interim_analyses == 1


def test_a_clock_behind_stored_times_is_refused_and_a_small_skew_is_tolerated(tmp_path: Path) -> None:
    plan = simulated_plan(experiment_id="x11-clock", salt="c")
    paths = FactoryPaths(tmp_path / "project")
    clock = Clock(plan.starts_at)
    with ABStore.for_paths(paths, clock=clock) as store:
        digest = store.register_plan(plan)
        store.start(digest)
        clock.t = plan.starts_at + 3 * D
        store.assign(digest, "cust-1", at=plan.starts_at + D)
        # the high-water mark only moves forward, also against SQL past the API
        with pytest.raises(sqlite3.DatabaseError):
            store.connection.execute("UPDATE ab_clock SET high_water_us = 0")
    behind = ABStore.for_paths(paths, clock=lambda: plan.starts_at + D)
    with behind:
        for attempt in (
            lambda: behind.analyse(digest),
            lambda: behind.assign(digest, "cust-2", at=plan.starts_at + D),
            lambda: behind.record_outcomes(
                digest, [OutcomeRow("o-1", "cust-1", 1.0, plan.starts_at + D, plan.starts_at + D)]
            ),
        ):
            with pytest.raises(ClockError, match="behind times already stored"):
                attempt()
    # two processes whose clocks differ by two seconds: the later stored time is the store's time
    skewed = ABStore.for_paths(paths, clock=lambda: plan.starts_at + 3 * D - timedelta(seconds=2))
    with skewed:
        look = skewed.analyse(digest)
    assert look.as_of == plan.starts_at + 3 * D and look.phase == "running"


def test_a_planted_final_of_another_plan_is_refused(tmp_path: Path) -> None:
    """A final row whose report names another plan - here the same records analysed under a lenient plan
    with its own (valid) digest - is an integrity error, not this plan's final, and does not close it."""
    plan, replay = _replay(n_factor=0.4)
    store, digest, _ = _recorded(tmp_path, plan, replay)
    lenient = simulated_plan(experiment_id="x11", salt="x11-salt", mde=0.2)
    with store:
        records = store.load_records(digest)
        as_of = from_micros(records.read_at_us)
        other = analyse(lenient, lenient.digest(), store.run_info(digest), records, as_of)
        # consistent with the plan it embeds, so it validates - but it is a report of another plan
        assert ABReport.model_validate(other.model_dump(mode="json")) == other
        assert other.plan_digest != digest and other.verdict == "winner"
        store.connection.execute(
            "INSERT INTO ab_analyses(plan_digest, as_of, as_of_us, final, verdict, report_digest,"
            " report_json, at) VALUES (?,?,?,?,?,?,?,?)",
            (digest, as_of.isoformat(), micros(as_of), 1, other.verdict, other.content_digest(),
             canonical_bytes(other).decode("utf-8"), as_of.isoformat()),
        )  # fmt: skip
        for attempt in (
            lambda: store.analyse(digest),
            lambda: store.final_report(digest),
            lambda: store.record_outcomes(
                digest, [OutcomeRow("p-1", replay.subjects[0], 1.0, T0 + H, T0 + H)]
            ),
        ):
            with pytest.raises(ABError, match="names another plan"):
                attempt()
