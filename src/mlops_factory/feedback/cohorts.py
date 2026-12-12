"""Label watermark, cohorts and their maturity; quality on mature cohorts only (F01).

A cohort is the `ok` predictions of one case made by one model - one (release, candidate) - in one
window `[start, start + window)` (windows start at multiples of the window since the Unix epoch,
UTC). Two models (an A/B test, a Blue-Green switch, a rollback) are never one cohort, and their
scores are never averaged. As of a time `T` (point in time: only predictions and label versions
recorded by `T` count; `T` may not be after the ledger's clock):

- the case's **label watermark** is `T - delay`: predictions made before it have had the full label
  delay of the case's rule;
- a cohort is **due** when its end is at or before the watermark (`end + delay <= T`);
- each prediction is `labelled` (a complete label thread whose current version has a label),
  `unobserved` (declared not observed, with a reason), `incomplete` (a correction without the
  version it corrects, or a gap) or `missing` (nothing arrived). Only `labelled` counts as labelled;
  a missing or unobserved label is never a negative;
- coverage = labelled / predictions. A due cohort is `mature` when coverage >= the policy's
  `min_coverage` and labelled >= `min_labels`, else `insufficient_coverage`; a cohort that is not
  due is `immature`; without a label rule (contract) every cohort is `unknown`.

The view records where the coverage policy came from (`policy_provenance`: the case's recorded
human decision, or the caller's own value). Only mature cohorts reach quality metrics (`quality`,
one candidate at a time) and snapshots (`snapshot.build_snapshot`).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import numpy as np

from mlops_factory.caseids import CaseTable

from .ledger import AsOfInFuture, FeedbackLedger, StoredVersion, Thread
from .predictions import PredictionRef, case_predictions
from .rules import CoveragePolicy, LabelRule, RuleUnavailable

CohortStatus = Literal["mature", "immature", "insufficient_coverage", "unknown"]
MemberStatus = Literal["labelled", "unobserved", "incomplete", "missing"]
# the output field the case's primary metric scores (the evaluator's prediction column)
_OUTPUT_FIELD_ROWS: dict[str, str] = {
    "anomaly_demo": "anomaly_score",
    "fraud_demo": "fraud_score",
    "forecast_demo": "prediction",
    "recommendation_demo": "items",
    "vision_demo": "label",
    "nlp_demo": "spam_score",
}
# the other name of a built-in case answers too (V16, `caseids.CaseTable`)
OUTPUT_FIELD: dict[str, str] = CaseTable(_OUTPUT_FIELD_ROWS)
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

__all__ = ["AsOfInFuture", "Cohort", "CohortView", "Member", "Quality", "cohorts", "qualities", "quality"]


def window_start(at: datetime, window: timedelta) -> datetime:
    width = window.total_seconds()
    seconds = (at.astimezone(UTC) - EPOCH).total_seconds()
    return EPOCH + timedelta(seconds=(seconds // width) * width)


@dataclass(frozen=True)
class Member:
    prediction: PredictionRef
    status: MemberStatus
    head: StoredVersion | None  # the current label version (labelled / unobserved)
    # some version of the chain arrived after the input retention (the chain was not complete while
    # the input was retained): the prediction never enters a snapshot
    input_expired: bool = False


@dataclass(frozen=True)
class Cohort:
    case: str
    start: datetime
    end: datetime
    due_at: datetime | None
    status: CohortStatus
    reason: str
    members: tuple[Member, ...] = field(repr=False)
    release_id: str | None = None  # the model that made the cohort's predictions
    candidate: str | None = None

    def count(self, status: MemberStatus) -> int:
        return sum(1 for m in self.members if m.status == status)

    @property
    def predictions(self) -> int:
        return len(self.members)

    @property
    def labelled(self) -> int:
        return self.count("labelled")

    @property
    def coverage(self) -> float | None:
        return self.labelled / self.predictions if self.members else None

    def as_dict(self) -> dict[str, Any]:
        """Counts and times only (no labels, no outputs)."""
        return {
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "release_id": self.release_id,
            "candidate": self.candidate,
            "due_at": self.due_at.isoformat() if self.due_at else None,
            "status": self.status,
            "reason": self.reason,
            "predictions": self.predictions,
            "labelled": self.labelled,
            "unobserved": self.count("unobserved"),
            "incomplete": self.count("incomplete"),
            "missing": self.count("missing"),
            "coverage": self.coverage,
        }


@dataclass(frozen=True)
class CohortView:
    case: str
    as_of: datetime
    rule: LabelRule | None
    rule_problem: str | None
    policy: CoveragePolicy
    cohorts: tuple[Cohort, ...]
    policy_provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def watermark(self) -> datetime | None:
        return None if self.rule is None else self.as_of - self.rule.delay

    @property
    def approved(self) -> bool:
        """The coverage policy is the case's recorded human decision."""
        return bool(self.policy_provenance.get("approved"))

    def candidates(self) -> list[str]:
        return sorted({c.candidate for c in self.cohorts if c.candidate is not None})

    def mature(self) -> list[Cohort]:
        return [c for c in self.cohorts if c.status == "mature"]

    def labelled(self) -> list[Member]:
        """The labelled members of mature cohorts: the only labels quality and retraining may use."""
        return [m for c in self.mature() for m in c.members if m.status == "labelled"]

    def as_dict(self) -> dict[str, Any]:
        return {
            "case": self.case,
            "as_of": self.as_of.isoformat(),
            "watermark": self.watermark.isoformat() if self.watermark else None,
            "rule": None if self.rule is None else self.rule.describe(),
            "rule_basis": None if self.rule is None else self.rule.basis,
            "rule_problem": self.rule_problem,
            "min_coverage": self.policy.min_coverage,
            "min_labels": self.policy.min_labels,
            "policy_provenance": dict(self.policy_provenance),
            "cohorts": [c.as_dict() for c in self.cohorts],
        }


def _member(pred: PredictionRef, thread: Thread | None) -> Member:
    if thread is None:
        return Member(pred, "missing", None)
    expired = any(v.input_expired for v in thread.versions)
    if thread.status == "incomplete":
        return Member(pred, "incomplete", None, expired)
    return Member(pred, thread.status, thread.head, expired)


def _status(
    end: datetime,
    members: list[Member],
    rule: LabelRule | None,
    problem: str | None,
    policy: CoveragePolicy,
    as_of: datetime,
) -> tuple[datetime | None, CohortStatus, str]:
    if rule is None:
        return None, "unknown", problem or "no label rule"
    due_at = end + rule.delay
    if due_at > as_of:
        return due_at, "immature", f"labels are due at {due_at.isoformat()} (window end + {rule.delay})"
    labelled = sum(1 for m in members if m.status == "labelled")
    coverage = labelled / len(members)
    if coverage < policy.min_coverage or labelled < policy.min_labels:
        return (
            due_at,
            "insufficient_coverage",
            f"{labelled} of {len(members)} predictions labelled (coverage {coverage:.3f} < "
            f"{policy.min_coverage} or fewer than {policy.min_labels})",
        )
    return due_at, "mature", f"due and covered ({labelled} of {len(members)} labelled)"


def cohorts(ledger: FeedbackLedger, case: str, as_of: datetime, policy: CoveragePolicy) -> CohortView:
    """The case's cohorts as of `as_of` (see the module docstring). AsOfInFuture if `as_of` is after
    the ledger's clock."""
    as_of = ledger.check_as_of(as_of)
    rule: LabelRule | None
    problem: str | None = None
    try:
        rule = ledger.rule(case)
    except RuleUnavailable as exc:
        rule, problem = None, str(exc)
    window = rule.window if rule is not None else timedelta(days=1)
    threads = ledger.threads(case, as_of)
    with ledger._lock:  # one connection: reads are serialized with writes of this ledger
        preds = list(case_predictions(ledger.conn, ledger.outputs, case, as_of))
    grouped: dict[tuple[datetime, str, str], list[Member]] = {}
    for p in preds:
        key = (window_start(p.event_at, window), p.release_id or "", p.candidate)
        grouped.setdefault(key, []).append(_member(p, threads.get(p.prediction_id)))
    out = []
    for start, release, candidate in sorted(grouped):
        members = grouped[(start, release, candidate)]
        due_at, status, reason = _status(start + window, members, rule, problem, policy, as_of)
        out.append(
            Cohort(
                case,
                start,
                start + window,
                due_at,
                status,
                reason,
                tuple(members),
                release or None,
                candidate,
            )
        )
    return CohortView(case, as_of, rule, problem, policy, tuple(out), ledger.provenance(case, policy))


# ----------------------------------------------------------------------------- quality


@dataclass(frozen=True)
class Quality:
    """The case's primary metric over the labelled members of one candidate's mature cohorts."""

    case: str
    metric: str
    value: float | None  # None: inconclusive (no mature labels, several models, or undefined)
    n: int
    mature_cohorts: int
    excluded: dict[str, int]  # cohort status -> cohorts not used
    unused_labels: int  # labels that exist but sit in cohorts that are not mature
    simulated: bool  # any label came from a replay
    reason: str
    candidate: str | None = None  # the model measured (None: not measured)
    release_ids: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "case": self.case,
            "candidate": self.candidate,
            "release_ids": list(self.release_ids),
            "metric": self.metric,
            "value": self.value,
            "verdict": "measured" if self.value is not None else "inconclusive",
            "n": self.n,
            "mature_cohorts": self.mature_cohorts,
            "excluded_cohorts": dict(self.excluded),
            "unused_labels": self.unused_labels,
            "simulated": self.simulated,
            "reason": self.reason,
        }


def primary_metric(ledger: FeedbackLedger, case: str) -> str:
    from mlops_factory.contracts.contracts import EvaluationContract
    from mlops_factory.contracts.registry import load_document

    doc = load_document(
        ledger.paths.root / "contracts" / "cases" / case / "evaluation.yaml", expect=EvaluationContract
    )
    assert isinstance(doc, EvaluationContract)
    return str(doc.primary_metric.name)


def _arrays(rule: LabelRule, case: str, members: Iterable[Member]) -> tuple[np.ndarray, np.ndarray]:
    from mlops_factory.evaluation.metrics import as_ranking_array

    truth, pred = [], []
    column = OUTPUT_FIELD[case]
    for m in members:
        assert m.head is not None and m.prediction.output is not None
        truth.append(rule.numeric(m.head.label))
        pred.append(m.prediction.output[column])
    if rule.kind == "basket":
        return as_ranking_array(truth), as_ranking_array(pred)
    return np.asarray(truth), np.asarray(pred)


def quality(view: CohortView, ledger: FeedbackLedger, *, candidate: str | None = None) -> Quality:
    """The primary metric of one candidate's mature cohorts. Without `candidate`, the view's only
    candidate; a view with several candidates is inconclusive (see `qualities`), never averaged."""
    metric = primary_metric(ledger, view.case)
    names = view.candidates()
    if candidate is None and len(names) > 1:
        return Quality(
            view.case,
            metric,
            None,
            0,
            len(view.mature()),
            {},
            0,
            False,
            f"the view holds predictions of {len(names)} candidates: quality is per candidate (qualities)",
        )
    chosen = candidate if candidate is not None else (names[0] if names else None)
    mine = [c for c in view.cohorts if c.candidate == chosen]
    mature = [c for c in mine if c.status == "mature"]
    used = [m for c in mature for m in c.members if m.status == "labelled"]
    excluded: dict[str, int] = {}
    unused = 0
    for c in mine:
        if c.status != "mature":
            excluded[c.status] = excluded.get(c.status, 0) + 1
            unused += c.labelled
    simulated = any(m.head is not None and m.head.channel == "replay" for m in used)
    releases = tuple(sorted({c.release_id for c in mine if c.release_id}))
    if view.rule is None or not used:
        reason = (
            view.rule_problem or "no mature cohort: inconclusive, nothing is concluded from immature labels"
        )
        return Quality(
            view.case, metric, None, 0, len(mature), excluded, unused, simulated, reason, chosen, releases
        )
    from mlops_factory.evaluation.metrics import compute

    y_true, y_pred = _arrays(view.rule, view.case, used)
    value = compute(metric, y_true, y_pred)
    reason = "labelled predictions of this candidate's mature cohorts only" + (
        " (simulated replay labels)" if simulated else ""
    )
    if value is None:
        reason = "the metric is undefined on these labels: inconclusive"
    return Quality(
        view.case,
        metric,
        None if value is None else float(value),
        len(used),
        len(mature),
        excluded,
        unused,
        simulated,
        reason,
        chosen,
        releases,
    )


def qualities(view: CohortView, ledger: FeedbackLedger) -> list[Quality]:
    """One `Quality` per candidate of the view."""
    return [quality(view, ledger, candidate=c) for c in view.candidates()]
