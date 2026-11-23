"""Documents of the explainer (E01): the global `ExplanationReport` and the per-request `LocalExplanation`.

Both are frozen `FactoryModel`s identified by the SHA-256 of their canonical JSON (ADR-0004), like the
other factory documents. Reference direction (no circular digest): a report names the frozen candidate,
its split manifest and contracts; nothing names the report except the store that files it.

A report holds aggregates only: unit names, the reference values (dev median / mode), importance
estimates with their intervals, contribution summaries, check results, counts and digests. It never
holds a dev row's values, its label or its row id (the sampled ids enter only as a digest).

Facts, not claims: the report's model validator recomputes everything that follows from its own numbers
and refuses a document that disagrees (review of E01):

- the six checks (`CHECK_NAMES`, in this order) are all present; a report's method is always a Shapley
  method, so none of them may be `not_applicable`;
- each check's status follows from its own value, interval and the fixed limits below (e.g. `deletion`
  passes only with a CI lower bound > 0 and, since `explanation-checks/4`, fails only when the CI upper
  bound is below `DELETION_NO_GAIN`; `completeness` and `dummy` must pass, otherwise no report exists);
- `status` follows from the checks (`status_of`), `reasons` from the checks (`reasons_for`), `warnings`
  from the importance rows (`report_warnings`), and `limitations` is exactly `LIMITATIONS`;
- the methods are one Shapley method, permutation importance and the faithfulness checks.

What the validator cannot see (that the numbers were computed from the data the digests name) is checked
when a report is attached (`explain.store.verify_references`).

E02 (ADR-0044) adds optional fields only:
- `LocalExplanation`: `explained` (which output the contributions are about, e.g. `score_3`); `basis` /
  `fallback` / `reference_fallback` / `fallback_units` (the candidate answered with its own fallback,
  e.g. recommendation's popularity or forecast's seasonal naive; an interaction the contributions
  include); `items` (recommendation: every recommended item's rank and score without each unit);
  `notes` (facts about the composition, e.g. a country that could not be looked up). A local explanation
  is returned to its caller and never stored; its unit names are positional (`word_03`, `basket_2`,
  `patch_r1_c4`), never a word, pixel or history line.
- `ExplanationReport.fallback` (`FallbackSummary`): on how many sampled rows the candidate answered with
  its fallback, for the request itself, for the all-replaced reference and when only one unit is
  replaced; the report's warnings then carry a fallback/interaction note derived from these counts.

Checks versions: the validator applies the deletion rule of the version a report records
(`faithfulness_checks` method): up to `explanation-checks/3` a deletion check that does not pass fails;
from `explanation-checks/4` a CI that includes no gain is `inconclusive` (missing evidence) and only a CI
whose upper bound is below `DELETION_NO_GAIN` fails (evidence that the order is no better than random).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Annotated, Literal

from pydantic import Field, JsonValue, model_validator

from mlops_factory.contracts.base import (
    CaseId,
    Digest,
    FactoryModel,
    Identifier,
    NonEmptyStr,
    NonNegFloat,
    NonNegInt,
    PosInt,
    Probability,
)

REPORT_SCHEMA = "factory.explanation.report/v1"
LOCAL_SCHEMA = "factory.explanation.local/v1"

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
Status = Literal["faithful", "unfaithful", "inconclusive"]
CheckStatus = Literal["pass", "fail", "inconclusive", "not_applicable"]
CheckName = Literal["completeness", "dummy", "deletion", "model_randomization", "stability", "sample"]
CHECK_NAMES: tuple[str, ...] = (
    "completeness",
    "dummy",
    "deletion",
    "model_randomization",
    "stability",
    "sample",
)
ProfileName = Literal["lite", "standard", "extended"]
SHAPLEY_METHODS: tuple[str, ...] = ("exact_shapley", "sampled_shapley")
REPORT_METHODS: tuple[str, ...] = ("permutation_importance", "faithfulness_checks")

# Fixed limits of the checks (current version `explain.checks.CHECKS_VERSION`, `explanation-checks/4`);
# `explain.checks` uses these values and the report validator re-derives each check's status from them.
# Design values, not calibrated (ADR-0043, ADR-0044).
AXIOM_TOL = 1e-8
DETERMINISM_TOL = 1e-9
MIN_SAMPLE_ROWS = 30
MAX_RANK_CORRELATION = 0.5
SEED_STABILITY_BOUND = 0.25
SHORTCUT_SHARE = 0.5
SHORTCUT_MIN_IMPORTANCE = 0.01
DELETION_NO_GAIN = 0.05
"""Deletion (from `explanation-checks/4`): a CI upper bound below this normalized area difference is
evidence that the explanation's order is no better than a random order (`fail`)."""
LEGACY_DELETION_VERSIONS = ("explanation-checks/1", "explanation-checks/2", "explanation-checks/3")

# Fixed wording, copied into every report (docs/design/13-explainability.md, ADR-0042, ADR-0043).
LIMITATIONS: tuple[str, ...] = (
    "Not causal: an explanation describes how this frozen candidate's output responds when parts of a "
    "request are replaced by reference values; it is not a cause or effect in the world.",
    "Not an acceptance criterion: explanations never change an evaluation verdict, a gate or a release "
    "permit; acceptance is decided from saved predictions only.",
    "Not a basis for decisions or actions about individuals (people, customers, transactions, machines); "
    "the case's prohibited uses stay in force whatever the explanation shows.",
    "Computed on a dev sample of the candidate's own split; values depend on the reference values and on "
    "the unit definitions, and inputs are replaced independently, so the model may be scored on "
    "combinations that do not occur in the data.",
    "Local replay on this machine is not evidence of real-world effectiveness; fixture or synthetic data "
    "gives structure checks only.",
    "The explainer (src/mlops_factory/explain/) is not yet a protected path of the development loop "
    "(autonomy contract decision pending, factory_admin); its source digest (the explain package and every "
    "factory module it imports) is recorded so a change is visible as a new version.",
)


class MethodRef(FactoryModel):
    """One method used, with the parameters that determine its numbers."""

    name: Identifier
    version: NonEmptyStr
    params: dict[Identifier, int | float | str] = {}


class UnitReference(FactoryModel):
    """An explanation unit and the reference that replaces it (an aggregate such as the dev median,
    or a rule such as "removed"; never a row's value)."""

    unit: NonEmptyStr
    rule: NonEmptyStr
    value: JsonValue = None


class Interval(FactoryModel):
    """Bootstrap percentile interval (evaluation.bootstrap). `reason` says why bounds are missing."""

    value: FiniteFloat | None
    ci_low: FiniteFloat | None
    ci_high: FiniteFloat | None
    level: Probability
    method: Identifier
    resamples: NonNegInt
    undefined: NonNegInt
    reason: NonEmptyStr | None = None

    @model_validator(mode="after")
    def _bounds(self) -> Interval:
        if self.reason is None:
            if self.value is None or self.ci_low is None or self.ci_high is None:
                raise ValueError("an interval without a reason needs a value and both bounds")
            if self.ci_low > self.ci_high:
                raise ValueError("interval lower bound above the upper bound")
        elif self.ci_low is not None or self.ci_high is not None:
            raise ValueError("an interval with a reason (unusable) has no bounds")
        return self


class UnitImportance(FactoryModel):
    unit: NonEmptyStr
    permutation_importance: Interval
    """Drop of the primary metric when this unit is permuted across the sample (positive = the metric
    gets worse), mean over the repeats, with a paired bootstrap interval over rows."""
    mean_abs_contribution: NonNegFloat
    mean_contribution: FiniteFloat
    positive_share: Probability
    negative_share: Probability
    share_of_abs_contribution: Probability

    @model_validator(mode="after")
    def _shares(self) -> UnitImportance:
        if self.positive_share + self.negative_share > 1.0 + 1e-12:
            raise ValueError("positive and negative shares exceed 1")
        return self


class CheckResult(FactoryModel):
    name: CheckName
    status: CheckStatus
    value: FiniteFloat | None = None
    threshold: FiniteFloat | None = None
    ci_low: FiniteFloat | None = None
    ci_high: FiniteFloat | None = None
    n: NonNegInt = 0
    detail: NonEmptyStr


class MetricRef(FactoryModel):
    name: Identifier
    direction: Literal["maximize", "minimize"]
    params: dict[Identifier, FiniteFloat] = {}
    value: FiniteFloat | None
    """The metric of the unpermuted predictions on the sample (undefined -> None, never 0)."""


class SampleRef(FactoryModel):
    split: Literal["dev"] = "dev"
    file: Digest
    """Digest of the dev file read (as listed in the split manifest)."""
    available_rows: PosInt
    rows: PosInt
    positives: NonNegInt | None = None
    negatives: NonNegInt | None = None
    row_ids: Digest
    """Digest of the sorted sampled row ids (the ids themselves are not stored)."""

    @model_validator(mode="after")
    def _within(self) -> SampleRef:
        if self.rows > self.available_rows:
            raise ValueError("sample has more rows than the split")
        return self


class CallCount(FactoryModel):
    evaluations: NonNegInt
    """Requests scored through the Predictor (control predictors included)."""
    batches: NonNegInt
    """`predict` calls, each with at most `max_batch` requests."""
    planned_evaluations: NonNegInt
    max_evaluations: PosInt
    max_batch: PosInt

    @model_validator(mode="after")
    def _bounded(self) -> CallCount:
        if self.evaluations > self.max_evaluations or self.planned_evaluations > self.max_evaluations:
            raise ValueError("evaluations exceed the budget")
        return self


def status_of(checks: Sequence[CheckResult]) -> Status:
    """`unfaithful` if any check failed, else `inconclusive` if any was inconclusive, else `faithful`."""
    if any(c.status == "fail" for c in checks):
        return "unfaithful"
    if any(c.status == "inconclusive" for c in checks):
        return "inconclusive"
    return "faithful"


def reasons_for(checks: Sequence[CheckResult]) -> list[str]:
    """The reasons that follow from the checks: the failed and inconclusive ones, or a single pass line."""
    if status_of(checks) == "faithful":
        passed = ", ".join(c.name for c in checks if c.status == "pass")
        return [f"all applicable checks passed ({passed})"]
    order = {"fail": 0, "inconclusive": 1}
    bad = sorted((c for c in checks if c.status in order), key=lambda c: order[c.status])
    return [f"{c.name} {c.status}: {c.detail}" for c in bad]


def shortcut_messages(
    contribution_shares: Sequence[tuple[str, float]],
    importance: Sequence[tuple[str, float | None, float | None]],
    metric: str | None,
) -> list[str]:
    """Shortcut suspicion for people (never a status).

    - contributions: one unit holds more than `SHORTCUT_SHARE` of the mean absolute contribution;
    - permutation importance `(unit, value, ci_low)`: the unit with the largest importance is clearly
      important (CI lower bound > 0 and value >= `SHORTCUT_MIN_IMPORTANCE`, in metric units) and holds
      more than `SHORTCUT_SHARE` of the total *absolute* importance of all units (noise of both signs
      therefore dilutes it instead of leaving one positive value at 100%)."""
    out: list[str] = []
    if contribution_shares:
        unit, share = max(contribution_shares, key=lambda kv: kv[1])
        if share > SHORTCUT_SHARE:
            out.append(
                f"possible shortcut: unit {unit!r} holds {share:.0%} of the mean absolute contribution; "
                "check for a leak or an over-reliance (a warning for people, not a verdict)"
            )
    defined = [(u, v, low) for u, v, low in importance if v is not None]
    total = math.fsum(abs(v) for _, v, _ in defined)
    if defined and total > 0.0:
        unit, value, low = max(defined, key=lambda t: t[1])
        if (
            low is not None
            and low > 0.0
            and value >= SHORTCUT_MIN_IMPORTANCE
            and value / total > SHORTCUT_SHARE
        ):
            out.append(
                f"possible shortcut: unit {unit!r} holds {value / total:.0%} of the absolute permutation "
                f"importance ({metric}; CI lower bound {low:.3g} > 0); check for a leak or an over-reliance "
                "(a warning, not a verdict)"
            )
    return out


class UnitFallback(FactoryModel):
    unit: NonEmptyStr
    switches: NonNegInt
    """Sampled rows on which replacing only this unit changes whether the candidate answers with its
    fallback (model -> fallback or fallback -> model)."""


class FallbackSummary(FactoryModel):
    """How often the candidate answered with its own fallback rule on the sampled rows (E02)."""

    names: list[Identifier]
    """The fallback values seen (e.g. `seasonal_naive`, `unknown_customer`), sorted."""
    rows: NonNegInt
    """Rows whose own request was answered by the fallback."""
    reference_rows: NonNegInt
    """Rows whose all-replaced reference request was answered by the fallback."""
    by_unit: Annotated[list[UnitFallback], Field(min_length=1)]


def fallback_note(f: FallbackSummary, rows: int) -> str | None:
    """The fallback/interaction note of a report (derived from the counts; None when never used)."""
    if f.rows == 0 and f.reference_rows == 0 and not any(u.switches for u in f.by_unit):
        return None
    switching = ", ".join(f"{u.unit!r} on {u.switches}" for u in f.by_unit if u.switches)
    return (
        f"fallback: the candidate answered {f.rows} of {rows} sampled requests with its fallback "
        f"({', '.join(f.names) or 'none seen'}) and {f.reference_rows} of the all-replaced references; "
        f"replacing one unit alone switches between the model and the fallback for "
        f"{switching or 'no unit'}. Contributions then include that switch (an interaction of the units "
        "with the candidate's fallback rule), not only each unit's own effect (a note, not a verdict)"
    )


def report_warnings(
    importance: Sequence[UnitImportance],
    metric: str,
    fallback: FallbackSummary | None = None,
    rows: int = 0,
) -> list[str]:
    """The warnings a report carries: shortcut suspicion, importance rows without an interval, then the
    fallback/interaction note (E02)."""
    out = shortcut_messages(
        [(u.unit, u.share_of_abs_contribution) for u in importance],
        [(u.unit, u.permutation_importance.value, u.permutation_importance.ci_low) for u in importance],
        metric,
    )
    out += [
        f"permutation importance of {u.unit!r} has no interval: {u.permutation_importance.reason}"
        for u in importance
        if u.permutation_importance.reason is not None
    ]
    note = fallback_note(fallback, rows) if fallback is not None else None
    if note is not None:
        out.append(note)
    return out


def _ci(c: CheckResult) -> tuple[float, float] | None:
    if c.ci_low is None and c.ci_high is None:
        return None
    if c.ci_low is None or c.ci_high is None or c.ci_low > c.ci_high or c.value is None:
        raise ValueError(f"check {c.name}: an interval needs a value and both bounds in order")
    return c.ci_low, c.ci_high


def deletion_status(ci: tuple[float, float] | None, version: str) -> str:
    """The deletion check's status from its CI under a checks version (see the module docstring)."""
    if ci is None:
        return "inconclusive"
    if ci[0] > 0.0:
        return "pass"
    if version in LEGACY_DELETION_VERSIONS or ci[1] < DELETION_NO_GAIN:
        return "fail"
    return "inconclusive"


def check_problems(
    c: CheckResult, *, shapley_method: str, sample_rows: int, version: str = "explanation-checks/4"
) -> list[str]:
    """Why a report check's status does not follow from its own numbers (empty when it does)."""
    p: list[str] = []
    if c.status == "not_applicable":
        return [f"{c.name}: every check applies to a {shapley_method} report"]
    if c.name in ("completeness", "dummy"):
        if c.status != "pass" or c.value is None or c.threshold != AXIOM_TOL or c.value > AXIOM_TOL:
            p.append(f"{c.name} must pass with a value <= {AXIOM_TOL} (otherwise no report is made)")
    elif c.name == "deletion":
        ci = _ci(c)
        if ci is not None and c.threshold != 0.0:
            p.append("deletion: the limit is a CI lower bound > 0")
        want = deletion_status(ci, version)
        if c.status != want:
            p.append(f"deletion: status {c.status} but its numbers give {want}")
    elif c.name == "model_randomization":
        ci = _ci(c)
        if c.threshold != MAX_RANK_CORRELATION:
            p.append(f"model_randomization: the limit is {MAX_RANK_CORRELATION}")
        if ci is None:
            want = "inconclusive"
        elif ci[1] < MAX_RANK_CORRELATION:
            want = "pass"
        elif ci[0] >= MAX_RANK_CORRELATION:
            want = "fail"
        else:
            want = "inconclusive"
        if c.status != want:
            p.append(f"model_randomization: status {c.status} but its numbers give {want}")
    elif c.name == "stability":
        allowed = {DETERMINISM_TOL} | (
            {SEED_STABILITY_BOUND} if shapley_method == "sampled_shapley" else set()
        )
        if c.value is None or c.threshold not in allowed:
            p.append(f"stability: needs a value and a limit in {sorted(allowed)}")
        else:
            if (
                shapley_method == "sampled_shapley"
                and c.threshold == DETERMINISM_TOL
                and c.value <= DETERMINISM_TOL
            ):
                p.append("stability: a deterministic sampled explanation is judged against the seed bound")
            want = "pass" if c.value <= c.threshold else "inconclusive"
            if c.status != want:
                p.append(f"stability: status {c.status} but its numbers give {want}")
    elif c.name == "sample":
        if c.value != float(sample_rows) or c.n != sample_rows or c.threshold != float(MIN_SAMPLE_ROWS):
            p.append(f"sample: must count the sample's {sample_rows} rows against {MIN_SAMPLE_ROWS}")
        elif sample_rows < MIN_SAMPLE_ROWS and c.status != "inconclusive":
            p.append("sample: too few rows must be inconclusive")
        elif c.status == "fail":
            p.append("sample: an inadequate sample is inconclusive, never a failure")
    return p


class ExplanationReport(FactoryModel):
    schema_version: Literal["factory.explanation.report/v1"]
    candidate: Digest
    case: CaseId
    model_id: Identifier
    explainer: Digest
    """Digest of the explainer source (every file of `mlops_factory/explain/`)."""
    methods: Annotated[list[MethodRef], Field(min_length=1)]
    unit_set: NonEmptyStr
    units: Digest
    """Digest of the unit set definition (names, fields, reference values and rules)."""
    unit_references: Annotated[list[UnitReference], Field(min_length=1)]
    split_manifest: Digest
    data_contract: Digest
    evaluation_contract: Digest
    sample: SampleRef
    seed: NonNegInt
    profile: ProfileName
    metric: MetricRef
    prediction_mean: FiniteFloat
    reference_prediction: FiniteFloat
    importance: Annotated[list[UnitImportance], Field(min_length=1)]
    checks: Annotated[list[CheckResult], Field(min_length=1)]
    status: Status
    reasons: Annotated[list[NonEmptyStr], Field(min_length=1)]
    warnings: list[NonEmptyStr] = []
    limitations: Annotated[list[NonEmptyStr], Field(min_length=1)]
    calls: CallCount
    fallback: FallbackSummary | None = None
    """E02: the candidate's use of its own fallback rule on the sample (cases that have one)."""

    @model_validator(mode="after")
    def _consistent(self) -> ExplanationReport:
        names = [u.unit for u in self.unit_references]
        if len(set(names)) != len(names):
            raise ValueError("unit names must be unique")
        if [u.unit for u in self.importance] != names:
            raise ValueError("importance must list exactly the units, in the unit order")
        check_names = tuple(c.name for c in self.checks)
        if check_names != CHECK_NAMES:
            raise ValueError(f"a report has exactly the checks {list(CHECK_NAMES)}, in this order")
        method_names = [m.name for m in self.methods]
        shapley = [m for m in method_names if m in SHAPLEY_METHODS]
        if len(shapley) != 1 or sorted(m for m in method_names if m not in SHAPLEY_METHODS) != sorted(
            REPORT_METHODS
        ):
            raise ValueError(f"methods must be one of {list(SHAPLEY_METHODS)} plus {list(REPORT_METHODS)}")
        version = next(m.version for m in self.methods if m.name == "faithfulness_checks")
        problems = [
            p
            for c in self.checks
            for p in check_problems(
                c, shapley_method=shapley[0], sample_rows=self.sample.rows, version=version
            )
        ]
        if problems:
            raise ValueError("checks contradict their own numbers: " + "; ".join(problems))
        if self.status != status_of(self.checks):
            raise ValueError(
                f"status {self.status!r} does not follow from the checks ({status_of(self.checks)})"
            )
        if self.reasons != reasons_for(self.checks):
            raise ValueError("reasons do not follow from the checks")
        if self.fallback is not None:
            f = self.fallback
            if [u.unit for u in f.by_unit] != names:
                raise ValueError("fallback counts must list exactly the units, in the unit order")
            if max(f.rows, f.reference_rows, *(u.switches for u in f.by_unit)) > self.sample.rows:
                raise ValueError("fallback counts exceed the sample")
            used = bool(f.rows or f.reference_rows or any(u.switches for u in f.by_unit))
            if f.names != sorted(set(f.names)) or bool(f.names) != used:
                raise ValueError(
                    "fallback names must be sorted, unique and present exactly when one was used"
                )

        if self.warnings != report_warnings(
            self.importance, self.metric.name, self.fallback, self.sample.rows
        ):
            raise ValueError("warnings do not follow from the importance rows and the fallback counts")
        if tuple(self.limitations) != LIMITATIONS:
            raise ValueError("limitations must be the fixed LIMITATIONS text")
        total = math.fsum(u.share_of_abs_contribution for u in self.importance)
        if any(u.mean_abs_contribution > 0.0 for u in self.importance) and abs(total - 1.0) > 1e-9:
            raise ValueError("shares of the absolute contribution must sum to 1")
        return self


class UnitContribution(FactoryModel):
    unit: NonEmptyStr
    contribution: FiniteFloat
    ablation: FiniteFloat | None = None
    """f(x) - f(x with only this unit replaced by its reference)."""
    crosses_threshold: bool | None = None
    """Counterfactual cue: replacing only this unit moves the output across the candidate's frozen
    decision threshold (None when the case has no threshold)."""


class RankChange(FactoryModel):
    """A recommended item when only one unit is replaced by its reference."""

    unit: NonEmptyStr
    rank: PosInt | None
    """1-based rank among the recommended items; None when the item is no longer recommended."""
    score: FiniteFloat | None
    """The item's model score then (None when it is no longer recommended)."""

    @model_validator(mode="after")
    def _both(self) -> RankChange:
        if (self.rank is None) != (self.score is None):
            raise ValueError("an item without a rank has no score, and the reverse")
        return self


class ItemEffect(FactoryModel):
    """One recommended item of the explained request and how it moves without each unit."""

    item: NonEmptyStr
    rank: PosInt
    score: FiniteFloat
    changes: Annotated[list[RankChange], Field(min_length=1)]


class LocalExplanation(FactoryModel):
    schema_version: Literal["factory.explanation.local/v1"]
    candidate: Digest
    case: CaseId
    model_id: Identifier
    explainer: Digest
    method: MethodRef
    unit_set: NonEmptyStr
    units: Digest
    input: Digest
    """Digest of the validated request (the payload itself is not copied)."""
    reference: Annotated[list[UnitReference], Field(min_length=1)]
    contributions: Annotated[list[UnitContribution], Field(min_length=1)]
    prediction: FiniteFloat
    reference_prediction: FiniteFloat
    threshold: FiniteFloat | None = None
    completeness_residual: FiniteFloat
    """sum(contributions) - (prediction - reference_prediction); ~0 for the Shapley methods."""
    evaluations: PosInt
    max_evaluations: PosInt
    seed: NonNegInt
    truncated: bool = False
    truncation_note: NonEmptyStr | None = None
    explained: NonEmptyStr | None = None
    """The output the contributions are about (E02), e.g. `spam_score` or `score_3`."""
    basis: Literal["model", "popularity", "fallback"] | None = None
    """`model`, or how the candidate answered the request itself when it used its fallback rule
    (recommendation: `popularity`; forecast: `fallback`, the seasonal naive rule)."""
    fallback: Identifier | None = None
    """The candidate's fallback value for the request (`none`, `unknown_customer`, `seasonal_naive`, ...)."""
    reference_fallback: Identifier | None = None
    """The fallback value for the all-replaced reference request (the reference prediction's basis)."""
    fallback_units: list[NonEmptyStr] | None = None
    """Units whose replacement alone switches the answer between the model and its fallback: their
    contributions include that switch (an interaction), not only their own effect."""
    items: list[ItemEffect] | None = None
    """Recommendation: every recommended item, best first, with its rank and score without each unit."""
    notes: list[NonEmptyStr] = []
    """Facts about how the explained requests were composed (e.g. a country that could not be looked up)."""

    @model_validator(mode="after")
    def _consistent(self) -> LocalExplanation:
        names = [c.unit for c in self.contributions]
        if names != [r.unit for r in self.reference] or len(set(names)) != len(names):
            raise ValueError("contributions must list exactly the reference units, once each, in order")
        total = math.fsum(c.contribution for c in self.contributions)
        residual = total - (self.prediction - self.reference_prediction)
        scale = max(1.0, abs(self.prediction), abs(self.reference_prediction), abs(total))
        if abs(residual - self.completeness_residual) > 1e-9 * scale:
            raise ValueError("completeness_residual does not match the contributions")
        if self.method.name in SHAPLEY_METHODS and abs(residual) > 1e-6 * scale:
            raise ValueError("Shapley contributions must sum to prediction - reference_prediction")
        if self.evaluations > self.max_evaluations:
            raise ValueError("evaluations exceed the budget")
        if self.truncated != (self.truncation_note is not None):
            raise ValueError("a truncated explanation needs a truncation_note (and only then)")
        if self.basis is not None and (
            self.fallback is None or (self.basis == "model") != (self.fallback == "none")
        ):
            raise ValueError("basis model goes with fallback none, a fallback basis with another fallback")
        if self.fallback_units is not None and not set(self.fallback_units) <= set(names):
            raise ValueError("fallback_units must be units of the explanation")
        if self.items is not None:
            for rank, effect in enumerate(self.items, start=1):
                if effect.rank != rank:
                    raise ValueError("items must be listed best first with ranks 1..n")
                if [c.unit for c in effect.changes] != names:
                    raise ValueError("every item lists one change per unit, in the unit order")
                if any(c.rank is not None and c.rank > len(self.items) for c in effect.changes):
                    raise ValueError("a changed rank is outside the recommended list")
        return self
