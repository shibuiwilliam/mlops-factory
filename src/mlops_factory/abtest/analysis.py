"""Fixed-horizon analysis of one plan's records (S06, ADR-0049).

`analyse(plan, digest, run, records, as_of)` is a pure function of the plan, the run's start/end and the
records collected under that plan's digest (`RecordSet`, built by `ABStore` from SQLite or by a replay
directly). Times are integer microseconds since the Unix epoch, so both paths compare exactly.

- `digest` must be the plan's own digest. `as_of` must not be later than the time the records were read
  (`RecordSet.read_at_us`: data read mid-run cannot be analysed as if the run had ended) nor earlier than
  any record it reads (it cannot cut the data at an earlier, chosen point). `ABStore.analyse` reads the
  records and takes `as_of` from its clock at the same moment.
- Subjects: those first assigned in [start, end) (end = the fixed end, or the stop/supersede time) at or
  before `as_of`. The primary analysis is intention-to-treat by the *recorded assigned* arm: a subject whose
  requests fell back to control stays in its assigned arm, and every subject counts once, however many
  requests, predictions or outcomes it has.
- Label cut-off: an outcome counts only if its event time is in the subject's window
  [first assignment, first assignment + window) and it was observed at or before the subject's cut-off
  (window end + label maturity). Later observations are excluded and counted (`after_cutoff`), so an
  analysis after the last cut-off gives the same result at any later time.
- Metric per subject: conversion = 1 if at least one counted outcome has the value 1 (value 0 is an explicit
  non-conversion), else 0; mean = the mean of the counted outcome values (subjects without one are not
  analysed; the arms' coverage is compared).
- Reasons are derived by `report.derive_reasons` from the counts (the same function the report validator
  uses); the estimate is computed only when there is no reason at all.
- Secondary (labelled, never the verdict): subjects grouped by the arm they were actually *shown*; a
  subject shown both arms is left out.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from mlops_factory.abtest import stats
from mlops_factory.abtest.plan import ABPlan
from mlops_factory.abtest.report import (
    REPORT_SCHEMA,
    ABReport,
    ArmSummary,
    Estimate,
    OutcomeCounts,
    ReasonFacts,
    coverage_p_of,
    decide,
    derive_reasons,
    estimate_of,
    expected_notes,
    phase_of,
    srm_of,
)

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_US = timedelta(microseconds=1)
EndState = Literal["fixed_end", "stopped", "superseded"]


def micros(value: datetime) -> int:
    """Integer microseconds since the epoch of an aware datetime (exact)."""
    if value.tzinfo is None:
        raise ValueError("naive datetime: timezone unknown")
    return (value - EPOCH) // _US


def from_micros(us: int) -> datetime:
    return EPOCH + timedelta(microseconds=int(us))


@dataclass(frozen=True)
class RunInfo:
    started_at: datetime | None
    ended_at: datetime | None  # stop or supersede time; None while running or at the fixed end
    end_state: EndState = "fixed_end"


def run_end(plan: ABPlan, run: RunInfo) -> tuple[datetime, EndState]:
    """(end of the run, how it ended): the fixed end, or an earlier stop/supersede time."""
    if run.ended_at is not None and run.ended_at < plan.ends_at:
        return run.ended_at, run.end_state
    return plan.ends_at, "fixed_end"


@dataclass(frozen=True)
class RecordSet:
    """One plan's records as arrays. Subject arrays are indexed by subject position."""

    arm: NDArray[np.intp]  # recorded arm index (position in plan.arms)
    expected_arm: NDArray[np.intp]  # the plan's hash arm
    assigned_us: NDArray[np.int64]
    pred_subject: NDArray[np.intp]
    pred_served: NDArray[np.intp]
    pred_fallback: NDArray[np.bool_]
    pred_us: NDArray[np.int64]
    pred_exposure: NDArray[np.int8]  # 1 shown, 0 not shown with a reason, -1 no exposure record
    out_subject: NDArray[np.intp]  # -1: not assigned under this plan
    out_value: NDArray[np.float64]
    out_event_us: NDArray[np.int64]
    out_observed_us: NDArray[np.int64]
    out_rows: int  # stored rows (before keeping the first row of each outcome id)
    out_duplicate_ids: int
    read_at_us: int  # when the records were read: nothing later than this is known
    unknown_subject_requests: int = 0
    refused_unknown_subjects: int = 0

    @property
    def n_subjects(self) -> int:
        return len(self.arm)

    def latest_us(self) -> int | None:
        parts = [a.max() for a in (self.assigned_us, self.pred_us, self.out_observed_us) if len(a)]
        return int(max(parts)) if parts else None


def _secondary(
    plan: ABPlan,
    value: NDArray[np.float64],
    groups: NDArray[np.intp],
    c_idx: int,
    t_idx: int,
) -> Estimate | None:
    assert plan.primary is not None
    v_c, v_t = value[groups == c_idx], value[groups == t_idx]
    if len(v_c) < 2 or len(v_t) < 2:
        return None
    return _estimate("per_exposure_secondary", plan, v_c, v_t)


def _estimate(
    analysis: Literal["itt_per_subject", "per_exposure_secondary"],
    plan: ABPlan,
    v_c: NDArray[np.float64],
    v_t: NDArray[np.float64],
) -> Estimate | None:
    assert plan.primary is not None
    n = (len(v_c), len(v_t))
    if plan.primary.kind == "conversion":
        events = (int(v_c.sum()), int(v_t.sum()))
        if stats.too_few_events(events[0], n[0], events[1], n[1]):
            return None
        d = stats.conversion_test(events[0], n[0], events[1], n[1], alpha=plan.alpha)
        return estimate_of(analysis, plan.primary.name, d, n, events=events, sds=None, alpha=plan.alpha)
    sds = (float(v_c.std(ddof=1)), float(v_t.std(ddof=1)))
    d = stats.mean_difference(
        float(v_c.mean()), sds[0], n[0], float(v_t.mean()), sds[1], n[1], alpha=plan.alpha
    )
    return estimate_of(analysis, plan.primary.name, d, n, events=None, sds=sds, alpha=plan.alpha)


def analyse(
    plan: ABPlan,
    digest: str,
    run: RunInfo,
    records: RecordSet,
    as_of: datetime,
    *,
    interim_analyses: int = 0,
) -> ABReport:
    """The report of `plan` as of `as_of` (see the module docstring)."""
    if plan.digest() != digest:
        raise ValueError("the digest is not this plan's digest: records are analysed only under their plan")
    now = micros(as_of)
    if now > records.read_at_us:
        raise ValueError("the analysis time is later than the time the records were read (no future as_of)")
    latest = records.latest_us()
    if latest is not None and latest > now:
        raise ValueError("the analysis time is earlier than records it would read")
    arms = plan.arms
    c_idx = next(i for i, a in enumerate(arms) if a.role == "control")
    t_idx = 1 - c_idx
    window = plan.window // _US
    maturity = plan.maturity // _US
    end_at, end_state = run_end(plan, run)
    end = micros(end_at)
    started = micros(run.started_at) if run.started_at is not None else None

    a_us = records.assigned_us
    if started is None or now < started:
        keep = np.zeros(records.n_subjects, dtype=bool)
    else:
        keep = (a_us >= started) & (a_us < end) & (a_us <= now)
    arm = records.arm
    cutoff = a_us + window + maturity
    matured = keep & (cutoff <= now)

    # predictions and exposures (by the subject's assigned arm)
    ps = records.pred_subject
    pmask = keep[ps] & (records.pred_us <= now)
    p_arm = arm[ps]
    exp = records.pred_exposure
    due = records.pred_us + window <= now

    # outcomes
    os_ = records.out_subject
    known = os_ >= 0
    valid = np.zeros(len(os_), dtype=bool)
    valid[known] = keep[os_[known]]
    start_of = np.zeros(len(os_), dtype=np.int64)
    start_of[known] = a_us[os_[known]]
    ev, ob = records.out_event_us, records.out_observed_us
    in_window = (ev >= start_of) & (ev < start_of + window)
    before_cut = ob <= start_of + window + maturity
    used = valid & in_window & before_cut  # every record is observed by `as_of` (checked above)
    outcomes = OutcomeCounts(
        rows=records.out_rows,
        distinct_ids=len(os_),
        duplicate_ids=records.out_duplicate_ids,
        without_assignment=int(np.sum(~valid)),
        outside_window=int(np.sum(valid & ~in_window)),
        after_cutoff=int(np.sum(valid & in_window & ~before_cut)),
    )

    n = records.n_subjects
    kind = plan.primary.kind if plan.primary is not None else None
    if kind == "mean":
        sums = np.bincount(os_[used], weights=records.out_value[used], minlength=n)
        counts = np.bincount(os_[used], minlength=n)
        has = keep & (counts > 0)
        value = np.divide(sums, counts, out=np.zeros(n, dtype=np.float64), where=counts > 0)
    else:
        value = np.zeros(n, dtype=np.float64)
        value[os_[used & (records.out_value == 1.0)]] = 1.0
        has = keep.copy()

    summaries: list[ArmSummary] = []
    for i, a_ in enumerate(arms):
        m = pmask & (p_arm == i)
        in_arm = has & (arm == i)
        summaries.append(
            ArmSummary(
                arm=a_.name,
                role=a_.role,
                assigned_subjects=int(np.sum(keep & (arm == i))),
                analysed_subjects=int(np.sum(in_arm)),
                events=int(value[in_arm].sum()) if kind == "conversion" else None,
                predictions=int(np.sum(m)),
                fallback_predictions=int(np.sum(m & records.pred_fallback)),
                shown_predictions=int(np.sum(m & (exp == 1))),
                not_shown_explained=int(np.sum(m & (exp == 0))),
                exposure_missing=int(np.sum(m & (exp == -1) & due)),
                exposure_pending=int(np.sum(m & (exp == -1) & ~due)),
                matured_subjects=int(np.sum(matured & (arm == i))),
            )
        )
    facts = ReasonFacts(
        plan=plan,
        as_of=as_of,
        started_at=run.started_at,
        ended_at=end_at,
        end_state=end_state,
        arms=tuple(summaries),
        assignment_mismatches=int(np.sum(keep & (arm != records.expected_arm))),
        outcomes=outcomes,
    )
    reasons = derive_reasons(facts)

    primary: Estimate | None = None
    secondary: list[Estimate] = []
    if plan.analysis_kind != "mechanism_and_backtest" and not reasons:
        primary = _estimate("itt_per_subject", plan, value[has & (arm == c_idx)], value[has & (arm == t_idx)])
        assert primary is not None  # enough subjects and events, else a reason was derived
        shown = pmask & (exp == 1)
        shown_c = np.bincount(ps[shown & (records.pred_served == c_idx)], minlength=n) > 0
        shown_t = np.bincount(ps[shown & (records.pred_served == t_idx)], minlength=n) > 0
        groups = np.full(n, -1, dtype=np.intp)
        groups[has & shown_c & ~shown_t] = c_idx
        groups[has & shown_t & ~shown_c] = t_idx
        second = _secondary(plan, value, groups, c_idx, t_idx)
        if second is not None:
            secondary.append(second)

    direction = plan.primary.direction if plan.primary is not None else None
    verdict, role = decide(reasons, primary, plan.analysis_kind, direction)
    winner = None if role is None else (arms[t_idx].name if role == "treatment" else arms[c_idx].name)
    n_assigned = int(np.sum(keep))
    return ABReport(
        schema_version=REPORT_SCHEMA,
        plan_digest=digest,
        plan=plan,
        as_of=as_of,
        phase=phase_of(facts),
        started_at=run.started_at,
        ended_at=end_at,
        end_state=end_state,
        verdict=verdict,
        winner_arm=winner,
        reasons=reasons,
        arms=summaries,
        srm=srm_of(plan, summaries),
        coverage_p_value=coverage_p_of(plan, summaries),
        analysed_total=int(np.sum(has)),
        label_coverage=float(np.sum(matured)) / n_assigned if n_assigned else 0.0,
        assignment_mismatches=facts.assignment_mismatches,
        unknown_subject_requests=records.unknown_subject_requests,
        refused_unknown_subjects=records.refused_unknown_subjects,
        outcomes=outcomes,
        interim_analyses=interim_analyses,
        primary=primary,
        secondary=secondary,
        notes=expected_notes(plan),
    )
