"""The simulated responder and offline replays of the recommendation A/B (S06, ADR-0049).

Everything here is **simulated**: the base rate, the effect, the heterogeneity, the request counts, the
fallback and exposure rates and the label delay are fixed synthetic values chosen for the replay. They
are not a real customer's click-through or purchase rate, and a replay's result is not a business effect
(`SIMULATED_NOTE`). The historical Online Retail purchases are never used as outcomes of an intervention.

Model of one subject (customer) in a replay:
- first assignment at a uniform time in [start, end); the arm is the plan's hash (`assignment.buckets`),
  exactly as online;
- `1 + Poisson(mean_extra_requests)` requests in its window (requests are not independent samples: they
  belong to one subject); a treatment request falls back to control with `fallback_rate`; a prediction is
  shown with `exposure_rate` (otherwise "not shown" with a reason, i.e. explained);
- a propensity `p ~ Beta(base_rate * concentration, (1 - base_rate) * concentration)`; a subject that was
  shown at least one treatment prediction converts with `p + effect`, every other subject with `p`;
- a converted subject has `1 + Poisson(mean_extra_outcomes)` outcome events (value 1) in its window, each
  observed after a delay `U(0, label_delay_hours)` (a delay beyond the plan's maturity is a late label);
  `stray_outcome_rate` adds outcomes after the window, `unassigned_outcome_rate` outcomes of subjects that
  were never assigned (both are ignored by the analysis and counted).

`simulate` makes one replay with every record; `write_replay` writes the part of it that has happened by
a given time through the store's API (records never come from the future). `replay_many` makes many
replays at the subject level (numpy) and decides each with `analysis.analyse` itself, so the A/A and power
replays check the same code that analyses real records.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from mlops_factory.abtest.analysis import RecordSet, RunInfo, analyse, from_micros, micros
from mlops_factory.abtest.assignment import arm_index, buckets
from mlops_factory.abtest.plan import ABPlan, Guardrail, PlannedValue, UnknownSubjectPolicy, make_plan
from mlops_factory.abtest.report import Verdict
from mlops_factory.abtest.store import ABStore, ExposureRow, OutcomeRow, PredictionRow
from mlops_factory.contracts.base import FactoryModel, NonNegFloat, PosFloat, Probability

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
_HOUR_US = 3_600_000_000
NOT_SHOWN_REASON = "not_rendered"
REPLAY_START = datetime(2025, 6, 2, tzinfo=UTC)  # in the past of the system clock (see `ABStore`)


class SimulatedResponder(FactoryModel):
    """Fixed synthetic parameters of a replay (not real user behaviour)."""

    label: Literal["simulated"] = "simulated"
    base_rate: Probability
    effect: FiniteFloat = 0.0
    concentration: PosFloat = 20.0
    mean_extra_requests: NonNegFloat = 1.5
    fallback_rate: Probability = 0.0
    exposure_rate: Probability = 1.0
    mean_extra_outcomes: NonNegFloat = 0.5
    label_delay_hours: NonNegFloat = 24.0
    stray_outcome_rate: Probability = 0.0
    unassigned_outcome_rate: Probability = 0.0

    def exposed_share(self) -> float:
        """P(a treatment subject is shown at least one treatment prediction)."""
        q = (1 - self.fallback_rate) * self.exposure_rate
        return 1 - (1 - q) * math.exp(-self.mean_extra_requests * q)

    def itt_difference(self) -> float:
        """The true intention-to-treat difference of the conversion rates (no clipping at 1)."""
        return self.effect * self.exposed_share()


def simulated_plan(
    *,
    experiment_id: str = "sim-reco",
    salt: str = "sim-salt",
    version: int = 1,
    base_rate: float = 0.10,
    mde: float = 0.04,
    treatment_share: float = 0.5,
    starts_at: datetime = REPLAY_START,
    days: float = 14.0,
    window_hours: float = 168.0,
    label_maturity_hours: float = 72.0,
    max_fallback_rate: float = 0.5,
    unknown_subject: UnknownSubjectPolicy | None = None,
) -> ABPlan:
    """A recommendation plan for a replay: every planning value is a fixed synthetic value
    (`source="simulated"`, `evidence="simulated"`), never a real user assumption."""

    def sim(value: float) -> PlannedValue:
        return PlannedValue(value=value, source="simulated")

    return make_plan(
        experiment_id=experiment_id,
        case="recommendation_demo",
        salt=salt,
        version=version,
        starts_at=starts_at,
        ends_at=starts_at + timedelta(days=days),
        created_at=starts_at,
        evidence="simulated",
        baseline=sim(base_rate),
        mde=sim(mde),
        treatment_share=treatment_share,
        guardrails=[Guardrail(name="fallback_rate", max_value=sim(max_fallback_rate))],
        window_hours=window_hours,
        label_maturity_hours=label_maturity_hours,
        unknown_subject=unknown_subject,
    )


def _require_conversion(plan: ABPlan) -> None:
    if plan.analysis_kind != "subject_itt" or plan.primary is None or plan.primary.kind != "conversion":
        raise ValueError("the simulated responder replays subject-level conversion plans (recommendation)")


def _beta(
    rng: np.random.Generator, r: SimulatedResponder, size: int | tuple[int, int]
) -> NDArray[np.float64]:
    a = max(r.base_rate * r.concentration, 1e-9)
    b = max((1 - r.base_rate) * r.concentration, 1e-9)
    return rng.beta(a, b, size)


def _window(us: NDArray[np.int64], since: int | None, until: int | None) -> NDArray[np.bool_]:
    keep = np.ones(len(us), dtype=bool)
    if since is not None:
        keep &= us > since
    if until is not None:
        keep &= us <= until
    return keep


@dataclass(frozen=True)
class Replay:
    """One simulated experiment with every record (subject ids are synthetic: `<prefix>-<n>`)."""

    plan: ABPlan
    responder: SimulatedResponder
    seed: int
    prefix: str
    subjects: list[str]
    arm: NDArray[np.intp]
    assigned_us: NDArray[np.int64]
    req_subject: NDArray[np.intp]
    req_us: NDArray[np.int64]
    req_served: NDArray[np.intp]
    req_fallback: NDArray[np.bool_]
    req_shown: NDArray[np.bool_]
    out_subject: NDArray[np.intp]  # -1: an outcome of a subject that was never assigned
    out_event_us: NDArray[np.int64]
    out_observed_us: NDArray[np.int64]
    converted: NDArray[np.bool_]  # ground truth: the subject has an outcome event in its window

    @property
    def n_subjects(self) -> int:
        return len(self.subjects)

    @property
    def latest(self) -> datetime:
        """The time of the replay's last record."""
        return from_micros(
            int(max(self.assigned_us.max(), self.req_us.max(), self.out_observed_us.max(initial=0)))
        )

    def prediction_id(self, j: int) -> str:
        return f"{self.prefix}-p{j:07d}"

    def outcome_id(self, j: int) -> str:
        return f"{self.prefix}-o{j:07d}"

    def outcome_subject_id(self, j: int) -> str:
        s = int(self.out_subject[j])
        return self.subjects[s] if s >= 0 else f"{self.prefix}-never-{j:07d}"

    def counted(self) -> NDArray[np.bool_]:
        """Ground truth of the analysis: subjects with an outcome in the window observed by the cut-off."""
        window = self.plan.window // timedelta(microseconds=1)
        cut = window + self.plan.maturity // timedelta(microseconds=1)
        s = self.out_subject
        ok = s >= 0
        start = np.where(ok, self.assigned_us[np.maximum(s, 0)], 0)
        good = ok & (self.out_event_us < start + window) & (self.out_event_us >= start)
        good &= self.out_observed_us <= start + cut
        return np.bincount(s[good], minlength=self.n_subjects) > 0

    def record_set(self, until: datetime | None = None) -> RecordSet:
        """The records that exist at `until` (default: all), as the analysis reads them (no store)."""
        u = None if until is None else micros(until)
        s_keep = _window(self.assigned_us, None, u)
        pos = np.full(self.n_subjects, -1, dtype=np.intp)
        pos[s_keep] = np.arange(int(s_keep.sum()), dtype=np.intp)
        r_keep = _window(self.req_us, None, u) & s_keep[self.req_subject]
        o_keep = _window(self.out_observed_us, None, u)
        subj = self.out_subject[o_keep]
        n_out = int(o_keep.sum())
        return RecordSet(
            arm=self.arm[s_keep],
            expected_arm=self.arm[s_keep],
            assigned_us=self.assigned_us[s_keep],
            pred_subject=pos[self.req_subject[r_keep]],
            pred_served=self.req_served[r_keep],
            pred_fallback=self.req_fallback[r_keep],
            pred_us=self.req_us[r_keep],
            pred_exposure=self.req_shown[r_keep].astype(np.int8),
            out_subject=np.where(subj >= 0, pos[np.maximum(subj, 0)], -1).astype(np.intp),
            out_value=np.ones(n_out, dtype=np.float64),
            out_event_us=self.out_event_us[o_keep],
            out_observed_us=self.out_observed_us[o_keep],
            out_rows=n_out,
            out_duplicate_ids=0,
            read_at_us=micros(self.latest) if u is None else u,
        )


def simulate(
    plan: ABPlan, responder: SimulatedResponder, *, n_subjects: int, seed: int, prefix: str = "sim"
) -> Replay:
    _require_conversion(plan)
    rng = np.random.default_rng(seed)
    n = int(n_subjects)
    c_idx = next(i for i, a in enumerate(plan.arms) if a.role == "control")
    t_idx = 1 - c_idx
    subjects = [f"{prefix}-{i:06d}" for i in range(n)]
    arm = arm_index(plan.probabilities, buckets(plan.experiment_id, plan.salt, subjects))
    start, end = micros(plan.starts_at), micros(plan.ends_at)
    window = plan.window // timedelta(microseconds=1)
    assigned = start + rng.integers(0, end - start, n, dtype=np.int64)

    n_req = 1 + rng.poisson(responder.mean_extra_requests, n)
    req_subject = np.repeat(np.arange(n, dtype=np.intp), n_req)
    span = np.minimum(window, end - assigned)[req_subject]
    offset = (rng.random(len(req_subject)) * span).astype(np.int64)
    first = np.ones(len(req_subject), dtype=bool)
    first[1:] = req_subject[1:] != req_subject[:-1]
    offset[first] = 0
    req_us = assigned[req_subject] + offset
    req_fallback = (arm[req_subject] == t_idx) & (rng.random(len(req_subject)) < responder.fallback_rate)
    req_served = np.where(req_fallback, c_idx, arm[req_subject]).astype(np.intp)
    req_shown = rng.random(len(req_subject)) < responder.exposure_rate
    exposed_t = np.bincount(req_subject[req_shown & (req_served == t_idx)], minlength=n) > 0

    p = np.clip(_beta(rng, responder, n) + responder.effect * exposed_t, 0.0, 1.0)
    converted = rng.random(n) < p
    k = converted * (1 + rng.poisson(responder.mean_extra_outcomes, n))
    out_subject = np.repeat(np.arange(n, dtype=np.intp), k)
    event = assigned[out_subject] + (rng.random(len(out_subject)) * window).astype(np.int64)
    late_subject = np.flatnonzero(rng.random(n) < responder.stray_outcome_rate).astype(np.intp)
    late_event = assigned[late_subject] + window + (rng.random(len(late_subject)) * window).astype(np.int64)
    n_never = int(rng.binomial(n, responder.unassigned_outcome_rate))
    never_event = start + rng.integers(0, end - start, n_never, dtype=np.int64)
    out_subject = np.concatenate([out_subject, late_subject, np.full(n_never, -1, dtype=np.intp)])
    event = np.concatenate([event, late_event, never_event])
    delay = (rng.random(len(event)) * responder.label_delay_hours * _HOUR_US).astype(np.int64)
    return Replay(
        plan=plan,
        responder=responder,
        seed=seed,
        prefix=prefix,
        subjects=subjects,
        arm=arm,
        assigned_us=assigned,
        req_subject=req_subject,
        req_us=req_us,
        req_served=req_served,
        req_fallback=req_fallback,
        req_shown=req_shown,
        out_subject=out_subject,
        out_event_us=event,
        out_observed_us=event + delay,
        converted=converted,
    )


def write_replay(
    store: ABStore,
    digest: str,
    replay: Replay,
    *,
    since: datetime | None = None,
    until: datetime | None = None,
    drop_subjects: NDArray[np.bool_] | None = None,
    drop_exposures: NDArray[np.bool_] | None = None,
) -> None:
    """Records, through the store's public API, the replay's records whose time is in (since, until]
    (default until: the store's now; a record never comes from the future). `drop_subjects` (per subject)
    simulates lost assignment and prediction records (outcomes come from another system and are still
    written); `drop_exposures` (per request) simulates exposure records that never arrived."""
    plan = replay.plan
    names = [a.name for a in plan.arms]
    lo = None if since is None else micros(since)
    hi = micros(until or store.now())
    keep = np.ones(replay.n_subjects, dtype=bool) if drop_subjects is None else ~drop_subjects
    new_subjects = np.flatnonzero(keep & _window(replay.assigned_us, lo, hi))
    if len(new_subjects):
        store.assign_many(
            digest,
            [replay.subjects[i] for i in new_subjects],
            [from_micros(int(replay.assigned_us[i])) for i in new_subjects],
        )
    preds: list[PredictionRow] = []
    exposures: list[ExposureRow] = []
    requests = _window(replay.req_us, lo, hi) & keep[replay.req_subject]
    for j in np.flatnonzero(requests):
        s = int(replay.req_subject[j])
        at = from_micros(int(replay.req_us[j]))
        pid = replay.prediction_id(int(j))
        preds.append(
            PredictionRow(
                prediction_id=pid,
                subject_id=replay.subjects[s],
                served_arm=names[int(replay.req_served[j])],
                at=at,
                fallback_reason="treatment_unavailable" if replay.req_fallback[j] else None,
            )
        )
        if drop_exposures is not None and drop_exposures[j]:
            continue
        shown = bool(replay.req_shown[j])
        exposures.append(
            ExposureRow(
                exposure_id=f"{pid}.x",
                prediction_id=pid,
                shown=shown,
                at=at,
                reason=None if shown else NOT_SHOWN_REASON,
            )
        )
    if preds:
        store.record_predictions(digest, preds)
    if exposures:
        store.record_exposures(digest, exposures)
    outcomes = [
        OutcomeRow(
            outcome_id=replay.outcome_id(int(j)),
            subject_id=replay.outcome_subject_id(int(j)),
            value=1.0,
            event_at=from_micros(int(replay.out_event_us[j])),
            observed_at=from_micros(int(replay.out_observed_us[j])),
        )
        for j in np.flatnonzero(_window(replay.out_observed_us, lo, hi))
    ]
    if outcomes:
        store.record_outcomes(digest, outcomes)


@dataclass(frozen=True)
class ReplayBatch:
    """Many simulated experiments of one plan, each decided by `analysis.analyse`."""

    label: Literal["simulated"]
    n_replays: int
    n_subjects: int
    true_difference: float  # the responder's ITT difference (treatment - control)
    n_control: NDArray[np.int64]  # assigned subjects per replay
    n_treatment: NDArray[np.int64]
    verdicts: list[Verdict]
    winners: list[str | None]  # winning arm role per replay
    reasons: list[tuple[str, ...]]
    difference: NDArray[np.float64]  # NaN where the estimate was withheld
    ci_low: NDArray[np.float64]
    ci_high: NDArray[np.float64]
    p_value: NDArray[np.float64]
    srm_p: NDArray[np.float64]  # NaN where the SRM was not tested

    def count(self, verdict: str, winner: str | None = None) -> int:
        return sum(
            1 for v, w in zip(self.verdicts, self.winners, strict=True) if v == verdict and w == winner
        )

    def with_reason(self, reason: str) -> int:
        return sum(1 for r in self.reasons if reason in r)

    @property
    def false_winners(self) -> int:
        return self.count("winner", "treatment") + self.count("winner", "control")

    @property
    def estimated(self) -> NDArray[np.bool_]:
        return np.asarray(~np.isnan(self.difference))

    @property
    def ci_covers_truth(self) -> NDArray[np.bool_]:
        """Per estimated replay: the interval holds the true difference."""
        m = self.estimated
        return np.asarray(
            (self.ci_low[m] <= self.true_difference) & (self.true_difference <= self.ci_high[m])
        )


def replay_many(
    plan: ABPlan, responder: SimulatedResponder, *, n_replays: int, n_subjects: int, seed: int
) -> ReplayBatch:
    """`n_replays` complete experiments of `n_subjects` subjects each, analysed at the plan's last label
    cut-off. Replay `r` uses the salt `<plan salt>-r<r>` (a fresh assignment through the real hash) and its
    own random draws; outcomes are observed within the plan's maturity."""
    _require_conversion(plan)
    digest = plan.digest()
    rng = np.random.default_rng(seed)
    big_r, n = int(n_replays), int(n_subjects)
    t_idx = next(i for i, a in enumerate(plan.arms) if a.role == "treatment")
    subjects = [f"sim-{i:06d}" for i in range(n)]
    arms = np.empty((big_r, n), dtype=np.intp)
    for r in range(big_r):
        arms[r] = arm_index(plan.probabilities, buckets(plan.experiment_id, f"{plan.salt}-r{r}", subjects))
    start, end = micros(plan.starts_at), micros(plan.ends_at)
    window = plan.window // timedelta(microseconds=1)
    max_delay = min(responder.label_delay_hours * _HOUR_US, plan.maturity // timedelta(microseconds=1))
    assigned = start + rng.integers(0, end - start, (big_r, n), dtype=np.int64)
    q = (1 - responder.fallback_rate) * responder.exposure_rate
    n_req = 1 + rng.poisson(responder.mean_extra_requests, (big_r, n))
    exposed = (arms == t_idx) & (rng.random((big_r, n)) < 1 - (1 - q) ** n_req)
    p = np.clip(_beta(rng, responder, (big_r, n)) + responder.effect * exposed, 0.0, 1.0)
    conv = rng.random((big_r, n)) < p
    offset = (rng.random((big_r, n)) * window).astype(np.int64)
    delay = (rng.random((big_r, n)) * max_delay).astype(np.int64)

    run = RunInfo(plan.starts_at, None)
    as_of = plan.mature_at()
    read_at = micros(as_of)
    no_int = np.zeros(0, dtype=np.intp)
    no_us = np.zeros(0, dtype=np.int64)
    verdicts: list[Verdict] = []
    winners: list[str | None] = []
    reasons: list[tuple[str, ...]] = []
    est = np.full((4, big_r), np.nan)
    srm_p = np.full(big_r, np.nan)
    for r in range(big_r):
        idx = np.flatnonzero(conv[r]).astype(np.intp)
        ev = assigned[r][idx] + offset[r][idx]
        records = RecordSet(
            arm=arms[r],
            expected_arm=arms[r],
            assigned_us=assigned[r],
            pred_subject=no_int,
            pred_served=no_int,
            pred_fallback=np.zeros(0, dtype=bool),
            pred_us=no_us,
            pred_exposure=np.zeros(0, dtype=np.int8),
            out_subject=idx,
            out_value=np.ones(len(idx), dtype=np.float64),
            out_event_us=ev,
            out_observed_us=ev + delay[r][idx],
            out_rows=len(idx),
            out_duplicate_ids=0,
            read_at_us=read_at,
        )
        report = analyse(plan, digest, run, records, as_of)
        verdicts.append(report.verdict)
        winners.append(None if report.winner_arm is None else report.arm_role(report.winner_arm))
        reasons.append(tuple(report.reasons))
        if report.primary is not None:
            e = report.primary
            est[:, r] = (e.difference, e.ci_low, e.ci_high, e.p_value)
        if report.srm.p_value is not None:
            srm_p[r] = report.srm.p_value
    is_t = arms == t_idx
    n_t = is_t.sum(axis=1).astype(np.int64)
    return ReplayBatch(
        label="simulated",
        n_replays=big_r,
        n_subjects=n,
        true_difference=responder.itt_difference(),
        n_control=(n - n_t).astype(np.int64),
        n_treatment=n_t,
        verdicts=verdicts,
        winners=winners,
        reasons=reasons,
        difference=est[0],
        ci_low=est[1],
        ci_high=est[2],
        p_value=est[3],
        srm_p=srm_p,
    )
