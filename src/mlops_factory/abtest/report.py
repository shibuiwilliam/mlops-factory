"""The A/B analysis report (`factory.abtest.report/v1`, S06, ADR-0049) and its rules.

A report embeds the plan it was analysed under (`plan`) and names it by digest (`plan_digest`, which must
be the embedded plan's digest). It holds times, counts, rates, the estimate and the checks; never a
subject id, a record or a label.

Verdicts (the names say what the data supports, nothing more):
- `invalid`: an integrity check failed (`INTEGRITY_REASONS`): sample ratio mismatch, duplicate outcomes,
  unexplained exposure loss, recorded arms that do not follow the plan's hash, outcomes that differ in
  coverage between the arms (mean metrics), or a material share of outcomes of unassigned subjects.
- `inconclusive`: the records are consistent but the evidence the plan requires is not there
  (`EVIDENCE_REASONS`): not started, analysed before the fixed end, labels not mature, an arm with fewer
  analysed subjects than planned, too few events for the test, stopped early or superseded, a guardrail
  exceeded.
- `mechanism_checked`: a `mechanism_and_backtest` plan (forecast) whose mechanism checks passed. There is
  no causal estimate; the models are compared by the backtest.
- `no_detectable_difference`: no reason at all, and p >= alpha. Not a proof of equality: the plan was
  powered only for its MDE.
- `winner`: no reason at all, and p < alpha; `winner_arm` is the better arm in the metric's direction.

The primary estimate is shown only when there is no reason at all (any refusal hides it, including an
early stop); a `mechanism_and_backtest` plan has no estimate.

Facts, not claims. The validator does not trust the report's own conclusions or thresholds:
- every threshold (alpha, SRM alpha, arm probabilities, the minimum analysed subjects per arm, the
  fallback limit, the exposure-loss tolerance, window, maturity, fixed end, metric, direction, evidence)
  comes from the embedded plan, whose own validator recomputes its required sample, and whose digest must
  be `plan_digest`;
- it re-derives the phase, the SRM check, the coverage check and every reason from the report's times and
  counts with those thresholds (`derive_reasons`), recomputes each estimate from its own counts
  (`Estimate`), checks the primary estimate's counts against the arms, and derives the verdict.
What it cannot check is that the counts are those of the records: the store keeps the final report of a
plan and refuses one that names another plan; re-running the analysis on the records checks the counts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Literal

from pydantic import Field, model_validator

from mlops_factory.abtest import stats
from mlops_factory.abtest.plan import CASE_DESIGNS, SIMULATED_NOTE, ABPlan, AnalysisKind, Evidence
from mlops_factory.contracts.base import (
    Digest,
    FactoryModel,
    Identifier,
    NonEmptyStr,
    NonNegFloat,
    NonNegInt,
    PosInt,
    Probability,
    UtcDateTime,
)

REPORT_SCHEMA = "factory.abtest.report/v1"
FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]

Verdict = Literal["winner", "no_detectable_difference", "inconclusive", "invalid", "mechanism_checked"]
Phase = Literal["not_started", "running", "labels_maturing", "complete"]
EndState = Literal["fixed_end", "stopped", "superseded"]
Role = Literal["control", "treatment"]

MAX_UNASSIGNED_OUTCOME_SHARE = 0.01  # outcomes of never-assigned subjects above this share are a broken join
BOUNDARY_TOLERANCE = 1e-9  # |p - alpha| within which the interval and p may disagree by rounding

INTEGRITY_REASONS: frozenset[str] = frozenset(
    {
        "sample_ratio_mismatch",
        "duplicate_outcomes",
        "unexplained_exposure_loss",
        "assignment_mismatch",
        "differential_outcome_missingness",
        "outcomes_without_assignment",
    }
)
EVIDENCE_REASONS: frozenset[str] = frozenset(
    {
        "not_started",
        "analysis_before_fixed_end",
        "labels_not_mature",
        "insufficient_sample",
        "too_few_events",
        "stopped_early",
        "plan_superseded",
        "guardrail_exceeded.fallback_rate",
    }
)
INFO_REASONS: frozenset[str] = frozenset({"no_causal_estimate"})
REASONS: frozenset[str] = INTEGRITY_REASONS | EVIDENCE_REASONS | INFO_REASONS

PRIMARY_LABEL = (
    "primary: intention-to-treat by the assigned arm, one aggregated value per subject in the fixed window; "
    "requests are not independent samples; fallback subjects stay in their assigned arm"
)
SECONDARY_LABEL = (
    "secondary (not randomized): subjects grouped by the arm they were actually shown; fallback and exposure "
    "selection can bias it; never used for the verdict"
)


def _close(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is b
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


class Estimate(FactoryModel):
    """One comparison; its p-value and interval are recomputed from its own counts by the validator."""

    analysis: Literal["itt_per_subject", "per_exposure_secondary"]
    label: NonEmptyStr
    metric: Identifier
    test: stats.TestName
    n_control: PosInt
    n_treatment: PosInt
    events_control: NonNegInt | None  # pooled_score: subjects with the event
    events_treatment: NonNegInt | None
    sd_control: NonNegFloat | None  # welch_z: sample standard deviation of the per-unit values
    sd_treatment: NonNegFloat | None
    value_control: FiniteFloat
    value_treatment: FiniteFloat
    difference: FiniteFloat  # treatment - control
    ci_low: FiniteFloat
    ci_high: FiniteFloat
    p_value: Probability
    alpha: Probability

    @property
    def significant(self) -> bool:
        """The decision: p < alpha (the interval excludes 0 in the same cases, up to boundary rounding)."""
        return self.p_value < self.alpha

    def recomputed(self) -> stats.Difference:
        if self.test == "pooled_score":
            if self.events_control is None or self.events_treatment is None:
                raise ValueError("a pooled score test states its event counts")
            if self.sd_control is not None or self.sd_treatment is not None:
                raise ValueError("a pooled score test has no standard deviations")
            return stats.conversion_test(
                self.events_control, self.n_control, self.events_treatment, self.n_treatment, alpha=self.alpha
            )
        if self.sd_control is None or self.sd_treatment is None:
            raise ValueError("a Welch test states its standard deviations")
        if self.events_control is not None or self.events_treatment is not None:
            raise ValueError("a Welch test has no event counts")
        return stats.mean_difference(
            self.value_control,
            self.sd_control,
            self.n_control,
            self.value_treatment,
            self.sd_treatment,
            self.n_treatment,
            alpha=self.alpha,
        )

    @model_validator(mode="after")
    def _check(self) -> Estimate:
        d = self.recomputed()
        stated = (self.value_control, self.value_treatment, self.difference, self.ci_low, self.ci_high)
        derived = (d.value_control, d.value_treatment, d.diff, d.ci_low, d.ci_high)
        if not all(_close(a, b) for a, b in zip(stated, derived, strict=True)) or not _close(
            self.p_value, d.p_value
        ):
            raise ValueError("the estimate's values, p-value and interval follow from its own counts")
        excludes_zero = self.ci_low > 0 or self.ci_high < 0
        if excludes_zero != self.significant and abs(self.p_value - self.alpha) > BOUNDARY_TOLERANCE:
            raise ValueError("the interval excludes 0 exactly when p < alpha (up to boundary rounding)")
        expected = PRIMARY_LABEL if self.analysis == "itt_per_subject" else SECONDARY_LABEL
        if self.label != expected:
            raise ValueError("the estimate carries the label of its analysis")
        return self


def estimate_of(
    analysis: Literal["itt_per_subject", "per_exposure_secondary"],
    metric: str,
    d: stats.Difference,
    n: tuple[int, int],
    *,
    events: tuple[int, int] | None,
    sds: tuple[float, float] | None,
    alpha: float,
) -> Estimate:
    return Estimate(
        analysis=analysis,
        label=PRIMARY_LABEL if analysis == "itt_per_subject" else SECONDARY_LABEL,
        metric=metric,
        test=d.test,
        n_control=n[0],
        n_treatment=n[1],
        events_control=None if events is None else events[0],
        events_treatment=None if events is None else events[1],
        sd_control=None if sds is None else sds[0],
        sd_treatment=None if sds is None else sds[1],
        value_control=d.value_control,
        value_treatment=d.value_treatment,
        difference=d.diff,
        ci_low=d.ci_low,
        ci_high=d.ci_high,
        p_value=d.p_value,
        alpha=alpha,
    )


class SrmCheck(FactoryModel):
    tested: bool  # False when an arm's expected count is below 5
    chi2: FiniteFloat | None
    p_value: Probability | None
    alpha: Probability
    mismatch: bool


class ArmSummary(FactoryModel):
    """Counts of one arm (its probability and minimum are the embedded plan's)."""

    arm: Identifier
    role: Role
    assigned_subjects: NonNegInt
    analysed_subjects: NonNegInt
    events: NonNegInt | None  # conversion: analysed subjects with the event
    predictions: NonNegInt
    fallback_predictions: NonNegInt
    shown_predictions: NonNegInt
    not_shown_explained: NonNegInt
    exposure_missing: NonNegInt  # predictions older than the window without any exposure record
    exposure_pending: NonNegInt  # younger predictions without an exposure record yet
    matured_subjects: NonNegInt


class OutcomeCounts(FactoryModel):
    rows: NonNegInt  # stored outcome rows of this plan
    distinct_ids: NonNegInt
    duplicate_ids: NonNegInt  # outcome ids with more than one stored row (counted once, flagged)
    without_assignment: NonNegInt  # outcomes of subjects never assigned in the run (ignored)
    outside_window: NonNegInt  # event outside the subject's window (ignored)
    after_cutoff: NonNegInt  # in the window but observed after the subject's maturity cut-off (ignored)


@dataclass(frozen=True)
class ReasonFacts:
    """What the reasons are derived from: the plan (every threshold) and the run's times and counts."""

    plan: ABPlan
    as_of: datetime
    started_at: datetime | None
    ended_at: datetime
    end_state: EndState
    arms: tuple[ArmSummary, ...]
    assignment_mismatches: int
    outcomes: OutcomeCounts

    @property
    def mature_at(self) -> datetime:
        return self.ended_at + self.plan.window + self.plan.maturity


def _by_role(arms: tuple[ArmSummary, ...] | list[ArmSummary]) -> tuple[ArmSummary, ArmSummary]:
    c = next(a for a in arms if a.role == "control")
    t = next(a for a in arms if a.role == "treatment")
    return c, t


def phase_of(f: ReasonFacts) -> Phase:
    if f.started_at is None or f.as_of < f.started_at:
        return "not_started"
    if f.as_of < f.ended_at:
        return "running"
    return "labels_maturing" if f.as_of < f.mature_at else "complete"


def srm_of(plan: ABPlan, arms: tuple[ArmSummary, ...] | list[ArmSummary]) -> SrmCheck:
    c, t = _by_role(arms)
    shares = (plan.control.probability, plan.treatment.probability)
    total = c.assigned_subjects + t.assigned_subjects
    if not stats.srm_testable(total, shares):
        return SrmCheck(tested=False, chi2=None, p_value=None, alpha=plan.srm_alpha, mismatch=False)
    chi2, p = stats.srm_test(c.assigned_subjects, t.assigned_subjects, shares)
    return SrmCheck(tested=True, chi2=chi2, p_value=p, alpha=plan.srm_alpha, mismatch=p < plan.srm_alpha)


def coverage_p_of(plan: ABPlan, arms: tuple[ArmSummary, ...] | list[ArmSummary]) -> float | None:
    """Mean metrics: p-value of equal outcome coverage (analysed / assigned) in both arms (pooled z)."""
    if plan.primary is None or plan.primary.kind != "mean":
        return None
    c, t = _by_role(arms)
    if c.assigned_subjects == 0 or t.assigned_subjects == 0:
        return None
    z = stats.pooled_z(c.analysed_subjects, c.assigned_subjects, t.analysed_subjects, t.assigned_subjects)
    return stats.two_sided_p(z)


def expected_notes(plan: ABPlan) -> list[str]:
    return ([SIMULATED_NOTE] if plan.evidence == "simulated" else []) + list(CASE_DESIGNS[plan.case].notes)


def derive_reasons(f: ReasonFacts) -> list[str]:
    """The reasons that follow from the facts, with every threshold taken from the plan."""
    plan = f.plan
    out: set[str] = set()
    if phase_of(f) == "not_started":
        out.add("not_started")
    if f.as_of < f.ended_at:
        out.add("analysis_before_fixed_end")
    if f.as_of < f.mature_at:
        out.add("labels_not_mature")
    if f.end_state == "stopped":
        out.add("stopped_early")
    elif f.end_state == "superseded":
        out.add("plan_superseded")
    if f.assignment_mismatches:
        out.add("assignment_mismatch")
    if srm_of(plan, f.arms).mismatch:
        out.add("sample_ratio_mismatch")
    if f.outcomes.duplicate_ids:
        out.add("duplicate_outcomes")
    if f.outcomes.distinct_ids and f.outcomes.without_assignment / f.outcomes.distinct_ids > (
        MAX_UNASSIGNED_OUTCOME_SHARE
    ):
        out.add("outcomes_without_assignment")
    for a in f.arms:
        due = a.predictions - a.exposure_pending
        if due > 0 and a.exposure_missing / due > plan.max_unexplained_exposure_loss:
            out.add("unexplained_exposure_loss")
    c, t = _by_role(f.arms)
    limit = plan.guardrail_limit("fallback_rate")
    if limit is not None and t.predictions and t.fallback_predictions / t.predictions > limit:
        out.add("guardrail_exceeded.fallback_rate")
    if plan.analysis_kind == "mechanism_and_backtest":
        out.add("no_causal_estimate")
        return sorted(out)
    cov = coverage_p_of(plan, f.arms)
    if cov is not None and cov < plan.srm_alpha:
        out.add("differential_outcome_missingness")
    minimum = plan.required_per_arm
    if minimum is None or any(a.analysed_subjects < max(minimum[a.arm], 2) for a in f.arms):
        out.add("insufficient_sample")
    if plan.primary is not None and plan.primary.kind == "conversion":
        if c.events is None or t.events is None:
            raise ValueError("conversion arms state their events")
        if stats.too_few_events(c.events, c.analysed_subjects, t.events, t.analysed_subjects):
            out.add("too_few_events")
    return sorted(out)


def decide(
    reasons: list[str], primary: Estimate | None, kind: AnalysisKind, direction: str | None
) -> tuple[Verdict, Role | None]:
    """(verdict, winner role) from the reasons and the estimate."""
    found = set(reasons)
    if found & INTEGRITY_REASONS:
        return "invalid", None
    if found & EVIDENCE_REASONS:
        return "inconclusive", None
    if kind == "mechanism_and_backtest":
        return "mechanism_checked", None
    if primary is None:
        raise ValueError("an effect analysis without reasons has a primary estimate")
    if not primary.significant:
        return "no_detectable_difference", None
    better_is_higher = direction != "decrease"
    return "winner", "treatment" if (primary.difference > 0) == better_is_higher else "control"


class ABReport(FactoryModel):
    schema_version: Literal["factory.abtest.report/v1"]
    plan_digest: Digest
    plan: ABPlan  # the plan analysed under; every threshold comes from here
    as_of: UtcDateTime
    phase: Phase
    started_at: UtcDateTime | None
    ended_at: UtcDateTime  # the fixed end, or the stop/supersede time if earlier
    end_state: EndState
    verdict: Verdict
    winner_arm: Identifier | None
    reasons: list[Identifier]
    arms: Annotated[list[ArmSummary], Field(min_length=2, max_length=2)]
    srm: SrmCheck
    coverage_p_value: Probability | None  # mean metrics: equal outcome coverage in both arms
    analysed_total: NonNegInt
    label_coverage: Probability  # matured subjects / assigned subjects (0.0 when nobody is assigned)
    assignment_mismatches: NonNegInt
    unknown_subject_requests: NonNegInt
    refused_unknown_subjects: NonNegInt
    outcomes: OutcomeCounts
    interim_analyses: NonNegInt  # earlier recorded analyses with an as-of before the end of the run
    primary: Estimate | None
    secondary: list[Estimate]
    notes: list[NonEmptyStr]

    # ------------------------------------------------------------------ from the plan

    @property
    def experiment_id(self) -> str:
        return self.plan.experiment_id

    @property
    def case(self) -> str:
        return self.plan.case

    @property
    def evidence(self) -> Evidence:
        return self.plan.evidence

    @property
    def analysis_kind(self) -> AnalysisKind:
        return self.plan.analysis_kind

    @property
    def required_total(self) -> int | None:
        return self.plan.required_total

    @property
    def mature_at(self) -> datetime:
        return self.ended_at + self.plan.window + self.plan.maturity

    def required_subjects(self, role: str) -> int | None:
        minimum = self.plan.required_per_arm
        return None if minimum is None else minimum[self.arm(role).arm]

    def facts(self) -> ReasonFacts:
        return ReasonFacts(
            plan=self.plan,
            as_of=self.as_of,
            started_at=self.started_at,
            ended_at=self.ended_at,
            end_state=self.end_state,
            arms=tuple(self.arms),
            assignment_mismatches=self.assignment_mismatches,
            outcomes=self.outcomes,
        )

    @model_validator(mode="after")
    def _check(self) -> ABReport:
        plan = self.plan
        if self.plan_digest != plan.digest():
            raise ValueError("plan_digest is the digest of the embedded plan")
        if sorted((a.arm, a.role) for a in self.arms) != sorted((a.name, a.role) for a in plan.arms):
            raise ValueError("the arms are the plan's arms")
        c, t = _by_role(self.arms)
        effect = plan.analysis_kind != "mechanism_and_backtest"
        conversion = plan.primary is not None and plan.primary.kind == "conversion"
        if self.ended_at > plan.ends_at or (self.end_state == "fixed_end") != (self.ended_at == plan.ends_at):
            raise ValueError("the run ends at the plan's fixed end unless stopped or superseded earlier")
        if self.started_at is not None and not plan.starts_at <= self.started_at < self.ended_at:
            raise ValueError("the run starts within the plan's period")
        if self.phase != phase_of(self.facts()):
            raise ValueError("the phase follows from the report's times and the plan")
        for a in self.arms:
            if (a.events is not None) != conversion:
                raise ValueError("arms state events exactly for conversion metrics")
            if a.analysed_subjects > a.assigned_subjects or (a.events or 0) > a.analysed_subjects:
                raise ValueError("analysed subjects are assigned ones, events are analysed ones")
        srm, mine = srm_of(plan, self.arms), self.srm
        same_srm = (srm.tested, srm.mismatch, srm.alpha) == (mine.tested, mine.mismatch, mine.alpha)
        if not (same_srm and _close(srm.chi2, mine.chi2) and _close(srm.p_value, mine.p_value)):
            raise ValueError("the SRM check follows from the arms' assigned counts and the plan")
        if not _close(coverage_p_of(plan, self.arms), self.coverage_p_value):
            raise ValueError("the coverage check follows from the arms' counts")
        if self.analysed_total != c.analysed_subjects + t.analysed_subjects:
            raise ValueError("analysed_total is the sum of the arms")
        assigned = c.assigned_subjects + t.assigned_subjects
        matured = c.matured_subjects + t.matured_subjects
        if not _close(self.label_coverage, matured / assigned if assigned else 0.0):
            raise ValueError("label_coverage is matured / assigned subjects")
        if set(self.reasons) - REASONS or self.reasons != sorted(set(self.reasons)):
            raise ValueError("reasons are known codes, sorted and unique")
        derived = derive_reasons(self.facts())
        if self.reasons != derived:
            raise ValueError(f"the reasons follow from the report's facts and its plan: {derived}")
        if (self.primary is not None) != (effect and not self.reasons):
            raise ValueError("the primary estimate is shown exactly when an effect analysis has no reason")
        if self.primary is None and self.secondary:
            raise ValueError("no secondary analysis without the primary one")
        test = "pooled_score" if conversion else "welch_z"
        for e in [self.primary, *self.secondary]:
            if e is None:
                continue
            assert plan.primary is not None
            if (e.metric, e.alpha, e.test) != (plan.primary.name, plan.alpha, test):
                raise ValueError("estimates use the plan's metric, alpha and test")
        if self.primary is not None:
            p = self.primary
            if p.analysis != "itt_per_subject" or (p.n_control, p.n_treatment) != (
                c.analysed_subjects,
                t.analysed_subjects,
            ):
                raise ValueError("the primary analysis is the per-subject ITT of the arms' analysed subjects")
            if (p.events_control, p.events_treatment) != (c.events, t.events):
                raise ValueError("the primary estimate's events are the arms' events")
        if any(s.analysis != "per_exposure_secondary" for s in self.secondary):
            raise ValueError("secondary analyses are labelled per_exposure_secondary")
        direction = plan.primary.direction if plan.primary is not None else None
        verdict, role = decide(self.reasons, self.primary, plan.analysis_kind, direction)
        winner = None if role is None else (t.arm if role == "treatment" else c.arm)
        if (verdict, winner) != (self.verdict, self.winner_arm):
            raise ValueError(f"the verdict follows from the reasons and the estimate: {verdict}, {winner}")
        if self.notes != expected_notes(plan):
            raise ValueError("the notes are the plan's (simulated evidence, case design)")
        return self

    def arm(self, role: str) -> ArmSummary:
        return next(a for a in self.arms if a.role == role)

    def arm_role(self, name: str) -> Role:
        return next(a.role for a in self.arms if a.arm == name)
