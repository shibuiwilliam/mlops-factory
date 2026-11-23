"""Signals, incidents and diagnosis rules of the operations loop (L02).

**Signals and incidents.** Each of the six O02 signals of a DriftReport is its own incident (case,
release or candidate, signal), grouped into separate families (`model.FAMILY`): data quality (quality),
drift (input, prediction, label prior), performance (concept), service (operational; the route records
of a release operation are the `route` signal). Per incident and observation the decision follows O02's
alert rules (`monitoring.drift.alerts`), kept here as loop events:

- the decision key is the window, plus the label cohort for the label signals: a re-check of the same
  window on matured labels is a new decision; the same window and cohort again is `suppressed_duplicate`;
- a flagged signal counts towards confirmation only in a window of at least the config's
  `min_window_rows` (smaller: `below_minimum`, never a confirmation);
- a drift signal flagged in a window whose quality failed (a quarantined window) never counts
  towards confirmation (`quarantined_window`): the drift of the intact fields of broken inputs is not
  evidence to act on;
- `confirm_windows` consecutive flagged windows raise the incident (multiple checks); within
  `cooldown_hours` of its last raise it is `suppressed_cooldown`;
- a degradation on mature labels (concept) is also confirmed when a drift incident of the same model was
  raised in a window inside the concept window (the drift was confirmed on its own windows, the
  degradation on the matured labels of those windows: `corroborated`).

**Diagnosis.** O03's rules (`monitoring.scenarios.diagnosis`), with one L02 rule in front of
`drift-awaiting-labels`: `label-shortage` - a drift is open, the case confirms drift with labels and
the window's due labels lack coverage (`insufficient_coverage`): ask the review queue for an audit
sample instead of waiting for labels that are not coming.

**Actions** (`ACTION_OF`): the diagnosis rule decides the action, the incident decides whether it is
taken now:

| rule | action | needs |
|---|---|---|
| quality-failure | quarantine (the window's inputs) | - (every failed window, once per window) |
| degradation-on-mature-labels | improvement_case | the concept incident raised/corroborated; case bounds |
| degradation-without-mature-labels | escalate | the concept incident raised |
| operational-failure | escalate (cause unknown here) | the operational incident raised |
| label-shortage | request_review (random audit, reason `label_shortage`) | - (once per label incident) |
| drift-awaiting-labels | wait_for_labels | - (every window) |
| drift-for-review | escalate (people review the drift) | a drifting signal's incident raised |
| nothing-flagged | none | - |
| unclassified | escalate | - |

An action that needs a raised incident is `held` otherwise (with the incident's decision as reason),
unless the window flags an incident that was raised earlier and not acted on since (e.g. raised while
the labels were awaited); an action on an incident that is open (handed to people, not resolved), or
while another incident of the same family and model is open (one drift seen in the input and in the
prediction is handed over once), is `held` (`open_incident`).
No action trains, freezes, promotes or deploys; the only operation on a release is the pre-authorised
rollback of a known failure (`service_action`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from mlops_factory.canonical import digest_json, format_utc
from mlops_factory.monitoring.drift.alerts import (
    LABEL_KINDS,
    decide_action,
    decision_key,
    flagged,
    incident_key,
)
from mlops_factory.monitoring.drift.config import MonitoringConfig, known
from mlops_factory.monitoring.drift.report import SIGNAL_KINDS, DriftReport
from mlops_factory.monitoring.scenarios import diagnosis as o03

from .model import FAMILY
from .store import OpsView

DISTRIBUTION = ("input", "prediction", "label_prior")
DRIFT_KINDS = (*DISTRIBUTION, "concept")

LABEL_SHORTAGE = o03.Rule(
    "label-shortage",
    "review",
    "a drift is open and the case confirms drift with labels, but the due labels of the window lack"
    " coverage: an audit sample is requested from the review queue (label shortage)",
    signals={"concept": frozenset({"inconclusive"}), "quality": frozenset({"ok", "inconclusive"})},
    distribution_drift=True,
    labels=frozenset({"insufficient_coverage"}),
    on_drift=frozenset({"confirm_with_labels"}),
)


def _rules() -> tuple[o03.Rule, ...]:
    ids = [r.id for r in o03.RULES]
    cut = ids.index("drift-awaiting-labels")
    return (*o03.RULES[:cut], LABEL_SHORTAGE, *o03.RULES[cut:])


RULES: tuple[o03.Rule, ...] = _rules()

ACTION_OF: Mapping[str, tuple[str, tuple[str, ...] | None]] = {
    # rule id -> (action, the signals one of which must be raised; None = no incident needed)
    "quality-failure": ("quarantine", None),
    "degradation-on-mature-labels": ("improvement_case", ("concept",)),
    "degradation-without-mature-labels": ("escalate", ("concept",)),
    "operational-failure": ("escalate", ("operational",)),
    "label-shortage": ("request_review", None),
    "drift-awaiting-labels": ("wait_for_labels", None),
    "drift-for-review": ("escalate", DISTRIBUTION),
    "nothing-flagged": ("none", None),
    "unclassified": ("escalate", None),
}


def target_of(report: DriftReport) -> str:
    return report.release_id or report.candidate or "unattributed"


def labels_incident(case: str, target: str) -> str:
    return digest_json({"case": case, "target": target, "signal": "labels"})


def service_incident(case: str, target: str) -> str:
    return digest_json({"case": case, "target": target, "signal": "route"})


@dataclass(frozen=True)
class SignalDecision:
    signal: str
    incident: str
    key: str
    window: str
    start: str | None
    end: str | None
    flagged: bool
    counts: bool
    action: str
    target: str
    corroborated_by: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "signal": self.signal,
            "family": FAMILY[self.signal],
            "incident": self.incident,
            "key": self.key,
            "window": self.window,
            "start": self.start,
            "end": self.end,
            "flagged": self.flagged,
            "counts": self.counts,
            "action": self.action,
            "target": self.target,
            "corroborated_by": list(self.corroborated_by),
        }


def _raised_inside(view: OpsView, report: DriftReport, start: str | None, end: str | None) -> tuple[str, ...]:
    """Windows of raised drift incidents of the same model that lie inside [start, end]."""
    if start is None or end is None:
        return ()
    out: list[str] = []
    for signal in DISTRIBUTION:
        for p in view.prior.get(incident_key(report, signal), []):
            inside = p.start is not None and p.end is not None and start <= p.start and p.end <= end
            if p.action == "raise" and inside:
                out.append(p.window)
    return tuple(sorted(set(out)))


def decide_signals(
    view: OpsView, report: DriftReport, config: MonitoringConfig, now: datetime
) -> list[SignalDecision]:
    """Each signal's incident decision for this report (see the module docstring)."""
    start = None if report.window.start is None else format_utc(report.window.start)
    end = None if report.window.end is None else format_utc(report.window.end)
    min_rows = known(config.min_window_rows)
    big_enough = min_rows is None or report.window.rows >= min_rows
    target = target_of(report)
    out: list[SignalDecision] = []
    for kind in SIGNAL_KINDS:
        ikey, dkey = incident_key(report, kind), decision_key(report, kind)
        is_flagged = flagged(report, kind)
        quarantined = report.quality == "failed" and kind in DRIFT_KINDS
        counts = is_flagged and (big_enough or kind in LABEL_KINDS) and not quarantined
        corroborated: tuple[str, ...] = ()
        if (ikey, dkey) in view.decided:
            action = "suppressed_duplicate"
        elif is_flagged and quarantined:
            action = "quarantined_window"
        elif is_flagged and not counts:
            action = "below_minimum"
        else:
            action = decide_action(view.prior.get(ikey, []), counts, start, end, now, config.suppression)
            if kind == "concept" and action == "pending_confirmation":
                corroborated = _raised_inside(view, report, start, end)
                if corroborated:
                    raised = [p.decided_at for p in view.prior.get(ikey, []) if p.action == "raise"]
                    # the cooldown still applies to a corroborated confirmation
                    action = (
                        "suppressed_cooldown"
                        if raised
                        and (now - datetime.fromisoformat(max(raised).replace("Z", "+00:00"))).total_seconds()
                        < config.suppression.cooldown_hours * 3600
                        else "raise"
                    )
        out.append(
            SignalDecision(
                kind,
                ikey,
                dkey,
                report.window.digest,
                start,
                end,
                is_flagged,
                counts,
                action,
                target,
                corroborated,
            )
        )
    return out


def diagnose(report: DriftReport, labels: o03.LabelState, on_drift: o03.OnDrift) -> o03.Decision:
    return o03.diagnose(o03.Evidence.of(report, labels, on_drift), RULES)


@dataclass(frozen=True)
class Plan:
    """The action a diagnosis leads to and the incident it belongs to (None: no incident)."""

    action: str
    status: str  # "taken" | "held" | "pending"
    reason: str
    incident: str | None = None
    incident_signal: str | None = None


def plan_action(view: OpsView, rule: str, decisions: Sequence[SignalDecision], report: DriftReport) -> Plan:
    """The action of a diagnosis rule, taken or held by its incident (module table). Effects that
    reach outside the loop (`request_review`, `improvement_case`) are `pending` here."""
    action, needs = ACTION_OF[rule]
    by = {d.signal: d for d in decisions}
    if action == "none":
        return Plan("none", "taken", "nothing to do")
    if action == "quarantine":
        if report.window.digest in view.quarantined:
            return Plan("quarantine", "held", "already_quarantined")
        return Plan("quarantine", "taken", "quality failure: the window's inputs are quarantined")
    if action == "wait_for_labels":
        return Plan("wait_for_labels", "taken", "labels of the window are not mature yet")
    if action == "request_review":
        key = labels_incident(report.case, target_of(report))
        return _open_or_held(view, Plan("request_review", "pending", "label_shortage", key, "labels"))
    if needs is None:  # unclassified
        key = digest_json({"case": report.case, "target": target_of(report), "signal": "unclassified"})
        return _open_or_held(view, Plan(action, "taken", f"rule {rule}", key, "unclassified"))
    raised = [by[s] for s in needs if by[s].action == "raise"]
    if not raised:  # a flagged window of an incident raised earlier and not acted on since
        raised = [
            by[s]
            for s in needs
            if by[s].counts
            and by[s].action != "suppressed_duplicate"
            and (inc := view.incidents.get(by[s].incident)) is not None
            and inc.unacted_raise
        ]
    if not raised:
        flagged_ones = [by[s] for s in needs if by[s].flagged]
        why = flagged_ones[0].action if flagged_ones else "not_flagged"
        first = flagged_ones[0] if flagged_ones else by[needs[0]]
        return Plan(action, "held", why, first.incident, first.signal)
    d = raised[0]
    status = "pending" if action == "improvement_case" else "taken"
    return _open_or_held(view, Plan(action, status, f"rule {rule}", d.incident, d.signal), d.target)


def _open_or_held(view: OpsView, plan: Plan, target: str | None = None) -> Plan:
    """Held while the incident, or another incident of the same family and model (e.g. the prediction
    drift of a drift whose input incident is with people), is open."""
    inc = view.incidents.get(plan.incident or "")
    family = FAMILY.get(plan.incident_signal or "", "unknown")
    same = [
        i
        for i in view.incidents.values()
        if i.open and target is not None and i.family == family and i.target == target
    ]
    if (inc is not None and inc.open) or same:
        return Plan(plan.action, "held", "open_incident", plan.incident, plan.incident_signal)
    return plan


__all__ = [
    "ACTION_OF",
    "DISTRIBUTION",
    "LABEL_SHORTAGE",
    "RULES",
    "Plan",
    "SignalDecision",
    "decide_signals",
    "diagnose",
    "labels_incident",
    "plan_action",
    "service_incident",
    "target_of",
]
