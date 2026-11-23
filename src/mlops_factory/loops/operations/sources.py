"""Reading the evidence of an observation (L02). Only aggregates and ids leave this module.

- `load_drift`: the stored DriftReport (its digest verified by O02's `load_report`) and the monitoring
  config version it names (verified against the report's config digest). A config with synthetic replay
  values is refused for a report that is not simulated (`check_provenance`), and O02's `load_config`
  refuses such a config outside a replay store.
- `f01_labels`: the label state of the predictions of one model in a time span, from F01's cohorts as of
  the check time (label watermark, maturity, coverage), and the unlabelled predictions of the due
  cohorts that lack coverage (the candidates of a review request). A ledger opened on the loop's clock
  (a replay passes virtual times; `as_of` is never after it).
- `service_evidence`: the latest completed release operation of the current release (or a named one),
  the release record, and S05's switch outcome from the route records up to the check time. A known
  failure is a release the controller deployed that fails its switch outcome while the release it
  replaced is still known: its remedy, the rollback, is pre-authorised. Anything else is unknown.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from mlops_factory.monitoring.drift.config import MonitoringConfig, check_provenance, load_config
from mlops_factory.monitoring.drift.report import DriftReport, load_report
from mlops_factory.monitoring.scenarios.diagnosis import LabelState
from mlops_factory.paths import FactoryPaths

from .model import CoverageSpec, DriftCheck


class EvidenceError(ValueError):
    """The observation's evidence cannot be read or does not hold together."""


def store_paths(paths: FactoryPaths, store: str | None) -> FactoryPaths:
    if store is None:
        return paths
    root = (paths.root / store).resolve()
    if not root.is_relative_to(paths.root.resolve()):
        raise EvidenceError("a report store must lie inside the project")
    return FactoryPaths(root)


def load_drift(paths: FactoryPaths, obs: DriftCheck) -> tuple[DriftReport, MonitoringConfig]:
    from mlops_factory.monitoring.drift.config import ConfigError
    from mlops_factory.monitoring.drift.report import ReportError

    where = store_paths(paths, obs.store)
    try:
        report = load_report(where, obs.report)
        config = load_config(where, report.case, report.config_version)
        if config.content_digest() != report.monitoring_config:
            raise EvidenceError("the stored config version is not the one the report was made with")
        check_provenance(config, window_simulated=report.simulated)
    except (ReportError, ConfigError, OSError) as exc:
        raise EvidenceError(f"{type(exc).__name__}: {exc}") from exc
    return report, config


# ----------------------------------------------------------------------------- F01 labels


@dataclass(frozen=True)
class LabelEvidence:
    state: LabelState
    cohorts: int
    due: int
    shortage: tuple[str, ...] = ()
    """Unlabelled predictions of due cohorts below the coverage (sorted ids; never labels)."""
    short_cohorts: tuple[str, ...] = ()
    """The due cohorts below the coverage (start, release, candidate), whatever their members' state."""
    policy: dict[str, Any] = field(default_factory=dict)
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": "f01_cohorts",
            "status": self.state.status,
            "mature": self.state.mature,
            "pending": self.state.pending,
            "cohorts": self.cohorts,
            "due": self.due,
            "shortage": len(self.shortage),
            "short_cohorts": len(self.short_cohorts),
            "policy": dict(self.policy),
            "reason": self.reason,
        }


def f01_labels(
    paths: FactoryPaths,
    case: str,
    *,
    start: datetime | None,
    end: datetime | None,
    candidate: str | None,
    release_id: str | None,
    at: datetime,
    coverage: CoverageSpec | None,
) -> LabelEvidence:
    from mlops_factory.feedback.cohorts import cohorts
    from mlops_factory.feedback.ledger import FeedbackLedger
    from mlops_factory.feedback.rules import CoveragePolicy

    with FeedbackLedger.open(paths, clock=lambda: at) as ledger:
        if coverage is None:
            decision = ledger.coverage_decision(case)
            if decision is None:
                return LabelEvidence(
                    LabelState("unknown"), 0, 0, reason="no recorded coverage decision for the case (F01)"
                )
            policy = CoveragePolicy(decision.min_coverage, decision.min_labels)
            provenance = {"provenance": "recorded_decision", "decision": decision.version}
        else:
            policy = CoveragePolicy(coverage.min_coverage, coverage.min_labels)
            provenance = {"provenance": coverage.provenance}
        view = cohorts(ledger, case, at, policy)
    statuses: list[str] = []
    mature = 0
    shortage: list[str] = []
    short_cohorts: set[str] = set()
    seen: set[tuple[Any, ...]] = set()
    due = 0
    for c in view.cohorts:
        if candidate is not None and c.candidate != candidate:
            continue
        if release_id is not None and c.release_id != release_id:
            continue
        inside = [
            m
            for m in c.members
            if (start is None or m.prediction.event_at >= start)
            and (end is None or m.prediction.event_at < end)
        ]
        if not inside:
            continue
        if (c.start, c.release_id, c.candidate) not in seen:
            seen.add((c.start, c.release_id, c.candidate))
            due += int(c.due_at is not None and c.due_at <= at)
        for m in inside:
            statuses.append(c.status)
            if c.status == "mature" and m.status == "labelled":
                mature += 1
            if c.status == "insufficient_coverage":
                short_cohorts.add(f"{c.start.isoformat()}|{c.release_id}|{c.candidate}")
                if m.status == "missing":  # unobserved/incomplete labels cannot be reviewed into labels
                    shortage.append(m.prediction.prediction_id)
    n = len(statuses)
    kinds = set(statuses)
    if not kinds:
        status = "not_tracked"
    elif kinds == {"mature"}:
        status = "mature"
    elif "mature" in kinds:
        status = "partial"
    elif "insufficient_coverage" in kinds:
        status = "insufficient_coverage"
    elif kinds <= {"unknown"}:
        status = "unknown"
    else:
        status = "immature"
    policy_info = {"min_coverage": policy.min_coverage, "min_labels": policy.min_labels, **provenance}
    return LabelEvidence(
        LabelState(status, mature=mature, pending=n - mature),  # type: ignore[arg-type]
        cohorts=len(seen),
        due=due,
        shortage=tuple(sorted(shortage)),
        short_cohorts=tuple(sorted(short_cohorts)),
        policy=policy_info,
        reason=f"{n} prediction(s) in {len(seen)} cohort(s)",
    )


# ----------------------------------------------------------------------------- service


@dataclass(frozen=True)
class ServiceEvidence:
    operation: str | None
    kind: str | None
    to_release: str | None
    current_release: str | None
    current_by: str | None
    previous_release: str | None
    verdict: str  # "failed" | "ok" | "inconclusive"
    outcome: str | None  # S05 verdict: keep | rollback | inconclusive
    counts: dict[str, Any] = field(default_factory=dict)
    reasons: tuple[str, ...] = ()
    route_generation: int | None = None

    @property
    def known_failure(self) -> bool:
        """A release the controller deployed fails after its switch while it is still current and the
        release it replaced is known: the pre-authorised rollback applies."""
        from mlops_factory.release.controller import ACTOR_DEPLOY

        return (
            self.verdict == "failed"
            and self.kind == "deploy"
            and self.current_release == self.to_release
            and self.current_by == ACTOR_DEPLOY
            and self.previous_release is not None
        )

    @property
    def already_restored(self) -> bool:
        return (
            self.verdict == "failed"
            and self.to_release is not None
            and self.current_release != self.to_release
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "kind": self.kind,
            "to_release": self.to_release,
            "current_release": self.current_release,
            "current_by": self.current_by,
            "previous_release": self.previous_release,
            "verdict": self.verdict,
            "outcome": self.outcome,
            "counts": dict(self.counts),
            "reasons": [r[:300] for r in self.reasons],
            "route_generation": self.route_generation,
            "known_failure": self.known_failure,
        }


def service_evidence(
    paths: FactoryPaths, case: str, *, operation: str | None, at: datetime, min_requests: int
) -> ServiceEvidence:
    from mlops_factory.release.outcome import switch_outcome
    from mlops_factory.release.store import ReleaseStore
    from mlops_factory.runtime import releases
    from mlops_factory.runtime.router import read_route

    cur = releases.current_record(paths, case)
    route = read_route(paths, case)
    with ReleaseStore(paths) as store:
        done = [
            o for o in store.operations(case) if o.state == "completed" and o.kind in ("deploy", "rollback")
        ]
        mine = [o for o in done if cur is not None and o.to_release == cur.release_id]
        op = mine[-1] if mine else None
        if operation is not None and (op is None or op.op_id != operation):
            # only the operation that put the current release in place is judged: an older deploy of
            # a release deployed again (or a replaced one) would mix in its old failures
            raise EvidenceError(
                f"release operation {operation} is not the latest completed operation of the current"
                f" release of {case}; only that one is judged"
            )
    base: dict[str, Any] = {
        "current_release": None if cur is None else cur.release_id,
        "current_by": None if cur is None else cur.recorded_by,
        "previous_release": None if cur is None else cur.previous_release,
        "route_generation": None if route is None else route.generation,
    }
    if op is None:
        return ServiceEvidence(
            None,
            None,
            None,
            verdict="inconclusive",
            outcome=None,
            reasons=("no completed release operation",),
            **base,
        )
    out = switch_outcome(paths, case, op.op_id, until=at.timestamp(), min_requests=min_requests)
    target = out.after.get(op.to_release, {})
    counts = {
        k: target.get(k)
        for k in ("requests", "ok", "server_errors", "errors", "unrecorded", "misattributed", "replayed")
    }
    verdict = {"rollback": "failed", "keep": "ok"}.get(out.verdict, "inconclusive")
    return ServiceEvidence(
        op.op_id,
        op.kind,
        op.to_release,
        verdict=verdict,
        outcome=out.verdict,
        counts=counts,
        reasons=tuple(out.reasons),
        **base,
    )


def unlabelled_ids(evidence: LabelEvidence, limit: int) -> tuple[str, ...]:
    return evidence.shortage[:limit]


def relative(paths: FactoryPaths, path: Path) -> str:
    return path.resolve().relative_to(paths.root.resolve()).as_posix()


def _ids(values: Sequence[str]) -> list[str]:
    return sorted(set(values))


__all__ = [
    "EvidenceError",
    "LabelEvidence",
    "ServiceEvidence",
    "f01_labels",
    "load_drift",
    "relative",
    "service_evidence",
    "store_paths",
    "unlabelled_ids",
]
