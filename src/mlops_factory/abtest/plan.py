"""The immutable A/B experiment plan (`factory.abtest.plan/v1`, S06, ADR-0049) and the per-case designs.

A plan is fixed before its experiment starts and is identified by the SHA-256 of its canonical JSON
(`ABPlan.digest()`, ADR-0004). Every record (assignment, prediction, exposure, outcome) and every
analysis names the digest of the plan it was collected under; a changed plan is a new version with a
new digest, and data of one digest is never analysed under another (`ABStore`).

What the plan fixes:
- the experiment id, the version, the case and whether the data will be `simulated` (the synthetic
  responder of a replay) or `online` (S09); there is no historical evidence kind - a historical
  purchase rate is not the effect of an intervention;
- the assignment: salt, unit (the case design's), the unknown-subject policy and exactly two arms
  (one control, one treatment) with their probabilities;
- the analysis kind of the case (`CASE_DESIGNS`): `subject_itt` (recommendation: one aggregated
  conversion per customer in a fixed window, intention-to-treat), `predictive_loss`
  (fraud/anomaly/vision/nlp: the per-unit mean loss of the served predictions from matured labels,
  which do not depend on the arm) or `mechanism_and_backtest` (forecast: no user-level causal estimate;
  only the mechanism is checked, the models are compared by the backtest of the acceptance evaluator);
- the primary metric with its window, the planned baseline and MDE (absolute), alpha = 0.05,
  power = 0.8, the SRM alpha 0.001, the tolerated unexplained exposure loss, the fixed start and end,
  the label maturity and the guardrails;
- the required sample, computed from the above (`stats.required_sample`): `required_per_arm` is the
  minimum number of *analysed* subjects per arm for the planned power (with validity floors), and
  `required_total` the number to assign so that each arm reaches its minimum with probability 0.999; the
  validator recomputes both and refuses typed-in numbers that differ (facts, not claims).

Values that would switch a check off are refused: an arm probability below `stats.MIN_ARM_PROBABILITY`,
no `fallback_rate` guardrail (its limit may be pending, a decided limit is at most `MAX_FALLBACK_LIMIT`),
an exposure-loss tolerance of 0 or above `MAX_UNEXPLAINED_EXPOSURE_LOSS`, an outcome window or a label
maturity below one hour.

Values a human decides (baseline, MDE, guardrail limits) start as `Unknown` (pending) in the case
templates; a plan with a pending value cannot start. Synthetic values for a replay are
`PlannedValue(source="simulated")` and force `evidence="simulated"`; such a plan carries
`SIMULATED_NOTE`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Annotated, Literal

from pydantic import Field, model_validator

from mlops_factory.abtest import stats
from mlops_factory.caseids import CaseTable
from mlops_factory.contracts.base import (
    Digest,
    FactoryModel,
    Identifier,
    NonEmptyStr,
    Operation,
    PosFloat,
    PosInt,
    Probability,
    RecordCaseId,
    Role,
    Unknown,
    UtcDateTime,
)

PLAN_SCHEMA = "factory.abtest.plan/v1"
ALPHA = 0.05
POWER = 0.8
SRM_ALPHA = 0.001
DEFAULT_MAX_UNEXPLAINED_EXPOSURE_LOSS = 0.01
# Bounds that keep every check switched on (a value outside them is refused, not silently accepted):
MAX_UNEXPLAINED_EXPOSURE_LOSS = 0.05  # the tolerated share of predictions without an exposure record
MAX_FALLBACK_LIMIT = 0.5  # a fallback-rate guardrail above this would not guard anything
MIN_WINDOW_HOURS = 1.0
MIN_LABEL_MATURITY_HOURS = 1.0
REQUIRED_GUARDRAILS: tuple[str, ...] = ("fallback_rate",)

Evidence = Literal["simulated", "online"]
AnalysisKind = Literal["subject_itt", "predictive_loss", "mechanism_and_backtest"]
UnknownSubjectPolicy = Literal["control_excluded", "refuse"]
ArmRole = Literal["control", "treatment"]
FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
OpenProbability = Annotated[float, Field(gt=0, lt=1, allow_inf_nan=False)]

SIMULATED_NOTE = (
    "simulated: outcomes come from a synthetic responder whose base rate and effect are fixed synthetic "
    "values; they are not a real user's click-through or conversion rate and not a business effect"
)
HISTORICAL_NOTE = (
    "a historical purchase rate of recommended items is not a click-through rate and not the effect of "
    "showing recommendations; only a randomized experiment (or the simulated responder, labelled "
    "simulated) is analysed as an effect"
)


class PlanError(ValueError):
    pass


class PlannedValue(FactoryModel):
    """A decided planning value. `simulated`: a fixed synthetic value of a replay, not a user assumption."""

    value: FiniteFloat
    source: Literal["simulated", "human"]


PlanValue = PlannedValue | Unknown


class Arm(FactoryModel):
    name: Identifier
    role: ArmRole
    probability: OpenProbability
    candidate: Digest | None = None  # the frozen candidate the arm serves (bound by S09); None in templates


class PrimaryMetric(FactoryModel):
    """One value per subject: `conversion` = 1 if the subject has at least one outcome whose event time
    is in [first assignment, first assignment + window), else 0; `mean` = the mean of the subject's
    outcome values in that window (subjects without a value are not analysed and are counted)."""

    name: Identifier
    kind: stats.MetricKind
    direction: stats.Direction
    window_hours: PosFloat
    description: NonEmptyStr


class Guardrail(FactoryModel):
    """`fallback_rate`: the share of the treatment arm's predictions answered by control (S09 fallback).
    Above `max_value` the treatment as delivered is not the treatment as planned: no winner."""

    name: Literal["fallback_rate"]
    max_value: PlanValue


@dataclass(frozen=True)
class CaseDesign:
    """How an experiment of a case is assigned and analysed (fixed by S06; a plan must follow it)."""

    case: str
    unit: str
    subject: str  # where the subject key of a request comes from
    analysis_kind: AnalysisKind
    unknown_subject: UnknownSubjectPolicy
    primary: PrimaryMetric | None
    window_hours: float
    label_maturity_hours: float
    notes: tuple[str, ...]


_LOSS_NOTE = (
    "labels of this case do not depend on which arm scored a record, so the comparison is of predictive "
    "loss on matured labels, not a causal effect on users; a decision that blocks or hides a record can "
    "hide its label, which this comparison assumes does not happen"
)


def _loss_metric(name: str, what: str, window: float) -> PrimaryMetric:
    return PrimaryMetric(
        name=name,
        kind="mean",
        direction="decrease",
        window_hours=window,
        description=(
            f"mean per-{what} loss of the predictions served to the unit within the window, computed by the "
            "trusted side from matured labels (the case's evaluation loss); one value per unit"
        ),
    )


_CASE_DESIGNS_ROWS: dict[str, CaseDesign] = {
    "recommendation_demo": CaseDesign(
        case="recommendation_demo",
        unit="customer",
        subject="the request's customer_id (a null customer_id is unknown: served by control, excluded)",
        analysis_kind="subject_itt",
        unknown_subject="control_excluded",
        primary=PrimaryMetric(
            name="conversion_within_window",
            kind="conversion",
            direction="increase",
            window_hours=168.0,
            description=(
                "1 if the customer bought at least one recommended item within the window after the first "
                "assignment, else 0; one value per customer (requests are not independent samples)"
            ),
        ),
        window_hours=168.0,
        label_maturity_hours=72.0,
        notes=(HISTORICAL_NOTE,),
    ),
    "fraud_demo": CaseDesign(
        case="fraud_demo",
        unit="customer",
        subject="the request's customer_id (every transaction of a customer is in one arm)",
        analysis_kind="predictive_loss",
        unknown_subject="refuse",
        primary=_loss_metric("transaction_loss", "transaction", 720.0),
        window_hours=720.0,
        label_maturity_hours=1440.0,
        notes=(_LOSS_NOTE,),
    ),
    "anomaly_demo": CaseDesign(
        case="anomaly_demo",
        unit="input_digest",
        subject="the keyed record digest of the request record (ADR-0047); identical records share an arm",
        analysis_kind="predictive_loss",
        unknown_subject="refuse",
        primary=_loss_metric("record_loss", "record", 24.0),
        window_hours=24.0,
        label_maturity_hours=168.0,
        notes=(_LOSS_NOTE,),
    ),
    "vision_demo": CaseDesign(
        case="vision_demo",
        unit="input_digest",
        subject="the keyed record digest of the image record (ADR-0047); identical images share an arm",
        analysis_kind="predictive_loss",
        unknown_subject="refuse",
        primary=_loss_metric("image_loss", "image", 24.0),
        window_hours=24.0,
        label_maturity_hours=168.0,
        notes=(_LOSS_NOTE,),
    ),
    "nlp_demo": CaseDesign(
        case="nlp_demo",
        unit="input_digest",
        subject="the keyed record digest of the message (ADR-0047); duplicate messages share an arm",
        analysis_kind="predictive_loss",
        unknown_subject="refuse",
        primary=_loss_metric("message_loss", "message", 24.0),
        window_hours=24.0,
        label_maturity_hours=168.0,
        notes=(_LOSS_NOTE,),
    ),
    "forecast_demo": CaseDesign(
        case="forecast_demo",
        unit="origin_day",
        subject="the UTC day of the request's origin (a switchback by day; requests are hours, not users)",
        analysis_kind="mechanism_and_backtest",
        unknown_subject="refuse",
        primary=None,
        window_hours=24.0,
        label_maturity_hours=24.0,
        notes=(
            "forecast requests are hours of one demand series, not users: there is no user-level causal "
            "estimate; the experiment checks the mechanism (assignment by day, records, fallback, SRM) and "
            "the models are compared by the backtest of the acceptance evaluator",
        ),
    ),
}
# the other name of a built-in case answers too (V16, `caseids.CaseTable`)
CASE_DESIGNS: dict[str, CaseDesign] = CaseTable(_CASE_DESIGNS_ROWS)


def required_for(
    primary: PrimaryMetric | None,
    baseline: PlanValue | None,
    mde: PlanValue | None,
    control: Arm,
    treatment: Arm,
) -> tuple[int, dict[str, int]] | None:
    """(subjects to assign, minimum analysed subjects per arm) at ALPHA and POWER (`stats.required_sample`),
    or None while a value is pending."""
    if not (primary is not None and isinstance(baseline, PlannedValue) and isinstance(mde, PlannedValue)):
        return None
    size = stats.required_sample(
        primary.kind,
        baseline.value,
        mde.value,
        primary.direction,
        (control.probability, treatment.probability),
        alpha=ALPHA,
        power=POWER,
    )
    return size.total, {control.name: size.per_arm[0], treatment.name: size.per_arm[1]}


def _pending(note: str) -> Unknown:
    return Unknown(owner=Role.business_owner, resolution_task="S09", blocks=[Operation.deploy], note=note)


class ABPlan(FactoryModel):
    schema_version: Literal["factory.abtest.plan/v1"]
    experiment_id: Identifier
    version: PosInt
    case: RecordCaseId
    evidence: Evidence
    unit: Identifier
    unknown_subject: UnknownSubjectPolicy
    analysis_kind: AnalysisKind
    salt: Identifier
    arms: Annotated[list[Arm], Field(min_length=2, max_length=2)]
    primary: PrimaryMetric | None
    baseline: PlanValue | None  # conversion: control rate; mean: per-subject standard deviation
    mde: PlanValue | None  # absolute difference the test is powered for
    alpha: Probability = ALPHA
    power: Probability = POWER
    srm_alpha: Probability = SRM_ALPHA
    max_unexplained_exposure_loss: Annotated[
        float, Field(gt=0, le=MAX_UNEXPLAINED_EXPOSURE_LOSS, allow_inf_nan=False)
    ] = DEFAULT_MAX_UNEXPLAINED_EXPOSURE_LOSS
    required_total: PosInt | None
    required_per_arm: dict[Identifier, PosInt] | None
    starts_at: UtcDateTime
    ends_at: UtcDateTime
    label_maturity_hours: Annotated[float, Field(ge=MIN_LABEL_MATURITY_HOURS, allow_inf_nan=False)]
    guardrails: list[Guardrail]
    created_at: UtcDateTime
    notes: list[NonEmptyStr] = []

    @model_validator(mode="after")
    def _check(self) -> ABPlan:
        if (self.alpha, self.power, self.srm_alpha) != (ALPHA, POWER, SRM_ALPHA):
            raise ValueError(f"alpha, power and srm_alpha are fixed at {ALPHA}, {POWER} and {SRM_ALPHA}")
        names = [a.name for a in self.arms]
        roles = sorted(a.role for a in self.arms)
        if len(set(names)) != 2 or roles != ["control", "treatment"]:
            raise ValueError("a plan has exactly one control and one treatment arm with distinct names")
        if abs(sum(a.probability for a in self.arms) - 1.0) > 1e-9:
            raise ValueError("arm probabilities must sum to 1")
        if min(a.probability for a in self.arms) < stats.MIN_ARM_PROBABILITY - 1e-12:
            raise ValueError(
                f"each arm needs a probability of at least {stats.MIN_ARM_PROBABILITY}: a smaller arm makes"
                " the planned test unreliable"
            )
        if self.ends_at <= self.starts_at:
            raise ValueError("ends_at must be after starts_at")
        if self.created_at > self.starts_at:
            raise ValueError("a plan is fixed before its start: created_at must not be after starts_at")
        design = CASE_DESIGNS[self.case]
        if self.analysis_kind != design.analysis_kind or self.unit != design.unit:
            raise ValueError(
                f"case {self.case} is analysed as {design.analysis_kind} by unit {design.unit}"
                f" (got {self.analysis_kind} by {self.unit})"
            )
        self._check_metric(design)
        values = [v for v in (self.baseline, self.mde) if v is not None]
        values += [g.max_value for g in self.guardrails]
        simulated = any(isinstance(v, PlannedValue) and v.source == "simulated" for v in values)
        if simulated and self.evidence != "simulated":
            raise ValueError("a plan with simulated planning values can only analyse simulated evidence")
        if (self.evidence == "simulated") != (SIMULATED_NOTE in self.notes):
            raise ValueError("a simulated plan carries SIMULATED_NOTE (and only a simulated plan does)")
        if sorted(g.name for g in self.guardrails) != sorted(REQUIRED_GUARDRAILS):
            raise ValueError(f"guardrails {list(REQUIRED_GUARDRAILS)} are required (limits may be pending)")
        for g in self.guardrails:
            if isinstance(g.max_value, PlannedValue) and not 0 <= g.max_value.value <= MAX_FALLBACK_LIMIT:
                raise ValueError(f"the {g.name} limit must be in [0, {MAX_FALLBACK_LIMIT}]")
        if self.primary is not None and self.primary.window_hours < MIN_WINDOW_HOURS:
            raise ValueError(f"the outcome window must be at least {MIN_WINDOW_HOURS} hour")
        expected = self.computed_required()
        got = None if self.required_total is None else (self.required_total, self.required_per_arm)
        if got != expected:
            raise ValueError(f"required sample is computed from the plan: expected {expected}, got {got}")
        return self

    def _check_metric(self, design: CaseDesign) -> None:
        if self.analysis_kind == "mechanism_and_backtest":
            if self.primary is not None or self.baseline is not None or self.mde is not None:
                raise ValueError("a mechanism-and-backtest plan has no primary metric, baseline or mde")
            return
        if self.primary is None or self.baseline is None or self.mde is None:
            raise ValueError("an effect plan needs a primary metric, a baseline and an mde (pending allowed)")
        if self.analysis_kind == "subject_itt" and self.primary.kind != "conversion":
            raise ValueError("subject_itt analyses one conversion per subject")
        if self.analysis_kind == "predictive_loss" and (self.primary.kind, self.primary.direction) != (
            "mean",
            "decrease",
        ):
            raise ValueError("predictive_loss analyses a mean loss per unit (lower is better)")
        if "ctr" in re.split(r"[^a-z0-9]+", self.primary.name):
            raise ValueError(
                "a primary metric is never called a CTR (it is not a measured click-through rate)"
            )

    def computed_required(self) -> tuple[int, dict[str, int]] | None:
        return required_for(self.primary, self.baseline, self.mde, self.control, self.treatment)

    # ------------------------------------------------------------------ derived

    def digest(self) -> str:
        return self.content_digest()

    @property
    def control(self) -> Arm:
        return next(a for a in self.arms if a.role == "control")

    @property
    def treatment(self) -> Arm:
        return next(a for a in self.arms if a.role == "treatment")

    @property
    def probabilities(self) -> tuple[float, ...]:
        return tuple(a.probability for a in self.arms)

    @property
    def window(self) -> timedelta:
        hours = (
            self.primary.window_hours if self.primary is not None else CASE_DESIGNS[self.case].window_hours
        )
        return timedelta(hours=hours)

    @property
    def maturity(self) -> timedelta:
        return timedelta(hours=self.label_maturity_hours)

    def mature_at(self, end: datetime | None = None) -> datetime:
        """When every subject's window is closed and its labels are mature (`end`: the run's end)."""
        return (end or self.ends_at) + self.window + self.maturity

    def pending(self) -> list[str]:
        """The planning values a human has not decided yet (an experiment cannot start with any)."""
        out = [n for n, v in (("baseline", self.baseline), ("mde", self.mde)) if isinstance(v, Unknown)]
        out += [f"guardrail.{g.name}" for g in self.guardrails if isinstance(g.max_value, Unknown)]
        return out

    def guardrail_limit(self, name: str) -> float | None:
        for g in self.guardrails:
            if g.name == name and isinstance(g.max_value, PlannedValue):
                return g.max_value.value
        return None


def make_plan(
    *,
    experiment_id: str,
    case: str,
    salt: str,
    starts_at: datetime,
    ends_at: datetime,
    created_at: datetime,
    evidence: Evidence = "online",
    version: int = 1,
    baseline: PlanValue | None = None,
    mde: PlanValue | None = None,
    treatment_share: float = 0.5,
    arm_names: tuple[str, str] = ("control", "treatment"),
    candidates: tuple[str | None, str | None] = (None, None),
    guardrails: list[Guardrail] | None = None,
    window_hours: float | None = None,
    label_maturity_hours: float | None = None,
    unknown_subject: UnknownSubjectPolicy | None = None,
    max_unexplained_exposure_loss: float = DEFAULT_MAX_UNEXPLAINED_EXPOSURE_LOSS,
) -> ABPlan:
    """A plan of the case's design with the required sample computed (values not given stay pending)."""
    design = CASE_DESIGNS.get(case)
    if design is None:
        raise PlanError(f"unknown case {case!r}")
    effect = design.analysis_kind != "mechanism_and_backtest"
    primary = design.primary
    if primary is not None and window_hours is not None:
        primary = primary.model_copy(update={"window_hours": float(window_hours)})
    if effect:
        baseline = baseline if baseline is not None else _pending("planning baseline (a human decides)")
        mde = mde if mde is not None else _pending("minimum detectable effect (a human decides)")
    if guardrails is None:
        guardrails = [
            Guardrail(name="fallback_rate", max_value=_pending("fallback rate limit (a human decides)"))
        ]
    notes = list(design.notes)
    if evidence == "simulated":
        notes.insert(0, SIMULATED_NOTE)
    control = Arm(name=arm_names[0], role="control", probability=1 - treatment_share, candidate=candidates[0])
    treatment = Arm(name=arm_names[1], role="treatment", probability=treatment_share, candidate=candidates[1])
    baseline = baseline if effect else None
    mde = mde if effect else None
    try:
        required = required_for(primary, baseline, mde, control, treatment)
    except ValueError as exc:  # a split or baseline the planned test cannot use
        raise PlanError(str(exc)) from exc
    draft = {
        "schema_version": PLAN_SCHEMA,
        "experiment_id": experiment_id,
        "version": version,
        "case": case,
        "evidence": evidence,
        "unit": design.unit,
        "unknown_subject": unknown_subject or design.unknown_subject,
        "analysis_kind": design.analysis_kind,
        "salt": salt,
        "arms": [control, treatment],
        "primary": primary,
        "baseline": baseline,
        "mde": mde,
        "max_unexplained_exposure_loss": max_unexplained_exposure_loss,
        "required_total": None if required is None else required[0],
        "required_per_arm": None if required is None else required[1],
        "starts_at": starts_at,
        "ends_at": ends_at,
        "label_maturity_hours": float(
            design.label_maturity_hours if label_maturity_hours is None else label_maturity_hours
        ),
        "guardrails": guardrails,
        "created_at": created_at,
        "notes": notes,
    }
    return ABPlan.model_validate(draft)


def template_plan(
    case: str, *, experiment_id: str, salt: str, starts_at: datetime, ends_at: datetime, created_at: datetime
) -> ABPlan:
    """The case's online plan with every human value pending (cannot start until a human decides them)."""
    return make_plan(
        experiment_id=experiment_id,
        case=case,
        salt=salt,
        starts_at=starts_at,
        ends_at=ends_at,
        created_at=created_at,
        evidence="online",
    )
