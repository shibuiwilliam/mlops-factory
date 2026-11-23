"""Deterministic diagnosis of one drift check (O03; consumed by the operations loop L02).

Interface (stable for L02):

- `Evidence` — what one check knows: the verdict of each of the six O02 signals of a `DriftReport`
  (`quality`, `input`, `prediction`, `label_prior`, `concept`, `operational`), the label state of the
  window's predictions (`LabelState`, from F01's label rule / cohorts) and the case's `on_drift` policy.
  `Evidence.of(report, labels, on_drift)` builds it from a report.
- `RULES` — an ordered tuple of `Rule` records (data, not code paths): the first rule whose conditions
  all hold gives the diagnosis. A rule names the signals it constrains with their allowed verdicts, an
  optional "some distribution signal drifts" condition, the label states and policies it applies to.
  L02 may pass its own tuple (e.g. `RULES` with extra rules in front) to `diagnose(evidence, rules)`.
- `diagnose(evidence, rules=RULES) -> Decision` — the diagnosis from the closed set `DIAGNOSES`, the
  id of the rule that fired and its reason. Every decision has `effect = "diagnostic_only"`: no
  diagnosis starts training, promotes, or rolls anything back (`FORBIDDEN_EFFECTS`). An
  `improvement_case` is a proposal for people (it needs a human decision before any work starts).

Closed set of diagnoses:

- `quarantine`: meaning: the inputs fail a quality/schema check: isolate them (quality is not drift, X13)
- `wait`: meaning: a drift signal is open and the case confirms drift with labels, but the labels of the
  window are not mature yet: no performance claim (X22)
- `review`: meaning: a drift (input, prediction, label prior), an operational failure, or a concept drift
  measured without mature labels (inconsistent evidence) that people should review; no degradation is
  claimed
- `keep_monitoring`: meaning: no signal is flagged (quality and operations not failed, no drift in any of
  the four drift signals): keep checking
- `improvement_case`: meaning: the concept signal shows a degradation on mature labels: propose an
  improvement case

`on_drift` policy of a case: `review` (drift is reviewed by people as it is, e.g. a sensor
calibration) or `confirm_with_labels` (drift is confirmed with mature labels or a labelled audit
sample first; while those labels are pending the diagnosis is `wait`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, get_args

Diagnosis = Literal["quarantine", "wait", "review", "keep_monitoring", "improvement_case"]
DIAGNOSES: tuple[Diagnosis, ...] = get_args(Diagnosis)
LabelStatus = Literal["mature", "partial", "immature", "insufficient_coverage", "unknown", "not_tracked"]
"""Label state of the window's predictions (F01): all due and covered (`mature`), some mature cohorts
(`partial`), none due yet (`immature`), due but too few labels arrived (`insufficient_coverage`), no
label rule (`unknown`), or no labels are followed for this check (`not_tracked`)."""
LABEL_STATUSES: tuple[LabelStatus, ...] = get_args(LabelStatus)
OnDrift = Literal["review", "confirm_with_labels"]
ON_DRIFT: tuple[OnDrift, ...] = get_args(OnDrift)
SIGNALS: tuple[str, ...] = ("quality", "input", "prediction", "label_prior", "concept", "operational")
DISTRIBUTION_SIGNALS: tuple[str, ...] = ("input", "prediction", "label_prior")
HEALTH_VERDICTS = ("ok", "failed", "inconclusive")
DRIFT_VERDICTS = ("no_drift", "drift", "inconclusive")
FORBIDDEN_EFFECTS: tuple[str, ...] = ("retrain", "promote", "rollback", "start_training")
NEXT_STEP: Mapping[Diagnosis, str] = MappingProxyType(
    {
        "quarantine": "quarantine the inputs and fix the source; no drift verdict is drawn from them",
        "wait": "wait for the label watermark (mature cohorts) before judging performance",
        "review": "human review of the drift; no degradation is claimed",
        "keep_monitoring": "continue monitoring",
        "improvement_case": "propose an improvement case for human approval; no training is started",
    }
)
_PENDING: frozenset[LabelStatus] = frozenset({"immature", "partial", "insufficient_coverage"})
_HAS_MATURE: frozenset[LabelStatus] = frozenset({"mature", "partial"})


class DiagnosisError(ValueError):
    """Evidence or rules outside the closed vocabularies."""


@dataclass(frozen=True)
class LabelState:
    status: LabelStatus
    mature: int = 0
    """Labels usable for performance (labelled members of mature cohorts / due rows)."""
    pending: int = 0
    """Predictions whose labels are not mature yet (not due, or missing in a due cohort)."""

    def __post_init__(self) -> None:
        if self.status not in LABEL_STATUSES:
            raise DiagnosisError(f"unknown label status {self.status!r}")
        if self.mature < 0 or self.pending < 0:
            raise DiagnosisError("label counts are non-negative")

    def as_dict(self) -> dict[str, Any]:
        return {"status": self.status, "mature": self.mature, "pending": self.pending}


@dataclass(frozen=True)
class Evidence:
    signals: Mapping[str, str]
    labels: LabelState
    on_drift: OnDrift

    def __post_init__(self) -> None:
        if set(self.signals) != set(SIGNALS):
            raise DiagnosisError(f"evidence names the six signals {SIGNALS}")
        for kind, verdict in self.signals.items():
            allowed = HEALTH_VERDICTS if kind in ("quality", "operational") else DRIFT_VERDICTS
            if verdict not in allowed:
                raise DiagnosisError(f"a {kind} signal cannot have the verdict {verdict!r}")
        if self.on_drift not in ON_DRIFT:
            raise DiagnosisError(f"unknown on_drift policy {self.on_drift!r}")

    @classmethod
    def of(cls, report: Any, labels: LabelState, on_drift: OnDrift) -> Evidence:
        """Evidence of an O02 `DriftReport` (its six signal verdicts)."""
        return cls({s.kind: s.verdict for s in report.signals}, labels, on_drift)

    @property
    def drifting(self) -> tuple[str, ...]:
        return tuple(k for k in DISTRIBUTION_SIGNALS if self.signals[k] == "drift")


@dataclass(frozen=True)
class Rule:
    id: str
    diagnosis: Diagnosis
    reason: str
    signals: Mapping[str, frozenset[str]] = field(default_factory=dict)
    """Each named signal's verdict must be one of the given verdicts."""
    distribution_drift: bool | None = None
    """True: at least one of input / prediction / label_prior drifts; False: none does."""
    labels: frozenset[LabelStatus] | None = None
    on_drift: frozenset[OnDrift] | None = None

    def __post_init__(self) -> None:
        if self.diagnosis not in DIAGNOSES:
            raise DiagnosisError(f"rule {self.id}: {self.diagnosis!r} is not in the closed set {DIAGNOSES}")
        for kind, verdicts in self.signals.items():
            allowed = HEALTH_VERDICTS if kind in ("quality", "operational") else DRIFT_VERDICTS
            if kind not in SIGNALS or not verdicts or not set(verdicts) <= set(allowed):
                raise DiagnosisError(f"rule {self.id}: bad condition on {kind!r}")
        if self.labels is not None and not set(self.labels) <= set(LABEL_STATUSES):
            raise DiagnosisError(f"rule {self.id}: unknown label status")
        if self.on_drift is not None and not set(self.on_drift) <= set(ON_DRIFT):
            raise DiagnosisError(f"rule {self.id}: unknown on_drift policy")

    def matches(self, ev: Evidence) -> bool:
        if any(ev.signals[k] not in v for k, v in self.signals.items()):
            return False
        if self.distribution_drift is not None and bool(ev.drifting) != self.distribution_drift:
            return False
        if self.labels is not None and ev.labels.status not in self.labels:
            return False
        return self.on_drift is None or ev.on_drift in self.on_drift


def _v(*verdicts: str) -> frozenset[str]:
    return frozenset(verdicts)


RULES: tuple[Rule, ...] = (
    Rule(
        "quality-failure",
        "quarantine",
        "the inputs fail a quality or schema check: a quality failure is not drift (X13)",
        signals={"quality": _v("failed")},
    ),
    Rule(
        "degradation-on-mature-labels",
        "improvement_case",
        "the primary metric on mature labels is worse than the reference beyond the margin",
        signals={"concept": _v("drift")},
        labels=_HAS_MATURE,
    ),
    Rule(
        "degradation-without-mature-labels",
        "review",
        "a concept drift is reported but the window has no mature labels: the evidence is inconsistent"
        " and is reviewed, never turned into an improvement case",
        signals={"concept": _v("drift")},
    ),
    Rule(
        "operational-failure",
        "review",
        "error rate or latency above the operational limits (an operations issue, not drift)",
        signals={"operational": _v("failed")},
    ),
    Rule(
        "drift-awaiting-labels",
        "wait",
        "a drift signal is open and this case confirms drift with labels, which are not mature yet:"
        " performance is not judged on immature labels (X22)",
        signals={"concept": _v("inconclusive")},
        distribution_drift=True,
        labels=_PENDING,
        on_drift=frozenset({"confirm_with_labels"}),
    ),
    Rule(
        "drift-for-review",
        "review",
        "a distribution signal drifts; people review it (drift alone is not a degradation)",
        distribution_drift=True,
    ),
    Rule(
        "nothing-flagged",
        "keep_monitoring",
        "no signal is flagged: keep monitoring",
        signals={
            "quality": _v("ok", "inconclusive"),
            "operational": _v("ok", "inconclusive"),
            "concept": _v("no_drift", "inconclusive"),
        },
        distribution_drift=False,
    ),
    Rule(
        "unclassified",
        "review",
        "evidence no rule classifies: reviewed by people (never reported as nothing flagged)",
    ),
)


@dataclass(frozen=True)
class Decision:
    diagnosis: Diagnosis
    rule: str
    reason: str
    drifting: tuple[str, ...]
    labels: LabelState
    next_step: str
    effect: Literal["diagnostic_only"] = "diagnostic_only"
    requires_human: bool = False
    """True for `review` and `improvement_case`: nothing happens without a person's decision."""

    def as_dict(self) -> dict[str, Any]:
        return {
            "diagnosis": self.diagnosis,
            "rule": self.rule,
            "reason": self.reason,
            "drifting": list(self.drifting),
            "labels": self.labels.as_dict(),
            "next_step": self.next_step,
            "effect": self.effect,
            "requires_human": self.requires_human,
        }


def diagnose(evidence: Evidence, rules: Iterable[Rule] = RULES) -> Decision:
    """The first matching rule's diagnosis. The rule list must end with a rule that always matches
    (`unclassified`: review)."""
    for rule in rules:
        if rule.matches(evidence):
            return Decision(
                diagnosis=rule.diagnosis,
                rule=rule.id,
                reason=rule.reason,
                drifting=evidence.drifting,
                labels=evidence.labels,
                next_step=NEXT_STEP[rule.diagnosis],
                requires_human=rule.diagnosis in ("review", "improvement_case"),
            )
    raise DiagnosisError("no rule matched: a rule list ends with an unconditional rule")


def rules_table(rules: Iterable[Rule] = RULES) -> list[dict[str, Any]]:
    """The rules as plain data (for documents and for L02 to extend)."""
    return [
        {
            "id": r.id,
            "diagnosis": r.diagnosis,
            "signals": {k: sorted(v) for k, v in r.signals.items()},
            "distribution_drift": r.distribution_drift,
            "labels": None if r.labels is None else sorted(r.labels),
            "on_drift": None if r.on_drift is None else sorted(r.on_drift),
            "reason": r.reason,
        }
        for r in rules
    ]
