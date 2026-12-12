"""The operations loop (L02): replay observations on a virtual clock, diagnose, act, stop for people.

    loop = OperationsLoop(root, OpsConfig(case="forecast_demo", stream="replay-1", simulated=True))
    summary = loop.run(observations)        # idempotent: an observation is processed once
    loop.status()                           # incidents, actions, improvement cases
    resolve(root, case, stream, incident, by=..., role=..., reason=...)   # a person closes an incident

`run` takes the loop's lease, verifies the ledger's hash chain, finishes the effects a previous process
left pending (an improvement case whose request was not written, a review request or a rollback without
a recorded result), then processes the observations in time order (`at`, then kind, then id). An
observation already processed (or refused) is skipped, so a replay or a restart never decides twice.
The loop's clock is the latest `at` it has processed; a late observation is decided at that clock and
marked `late` (the clock never moves back).

Per drift check: the report and its config are read and verified (`sources.load_drift`); the first
check pins the baseline and the monitoring config (the reference period, `pinned`), later checks must
name the same ones; a check that is not the configured comparison (a global comparison of a seasonal
config, X21) is recorded only. The label state comes from the observation (a replay rule) or from F01's
cohorts. Then each signal's incident is decided and the diagnosis rule picks the action
(`rules.plan_action`). Per label check: a due cohort without coverage is a label shortage (review
request). Per service check: a known failure (`sources.ServiceEvidence.known_failure`) is rolled back
after the operation policy allows it; any other failure goes to people.

The loop stops for people (the incident stays `open`) when it escalates, requests a review, issues an
improvement case or rolls back; it never acts on that incident again until a person resolves it.
Improvement cases are bounded (`OpsLimits`): at most `max_open_cases` open for the case,
`max_cases` per loop, none within `case_cooldown_hours` of the last one.

Crash points (`FACTORY_CRASH_AT`): `ops_after_observed` (the decision with a pending effect is
recorded, the effect not started), `ops_effect_started` (`effect_started` is recorded, the outside call
not made), `ops_after_effect` (the review request or rollback was made, its result not recorded). A
started effect is reconciled at the restart, never assumed cancelled.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

from mlops_factory.canonical import digest_json, format_utc
from mlops_factory.contracts.base import Role
from mlops_factory.control.crash import crash_point
from mlops_factory.control.ledger import Ledger
from mlops_factory.monitoring.scenarios.diagnosis import LabelState, OnDrift
from mlops_factory.paths import FactoryPaths

from . import effects, rules, sources, store
from .model import (
    FAMILY,
    CohortLabels,
    DeclaredLabels,
    DriftCheck,
    ImprovementCase,
    L01Input,
    LabelCheck,
    OpsLimits,
    Resolution,
    ServiceCheck,
    observation_id,
)
from .store import OpsError, OpsView

Observation = DriftCheck | LabelCheck | ServiceCheck
ControllerFactory = Callable[[str], Any]
"""case -> a `release.controller.ReleaseController` for that case (ports, router)."""
KIND_ORDER = {"service_check": 0, "label_check": 1, "drift_check": 2}
HUMAN_ROLES = tuple(r for r in Role if r not in (Role.agent, Role.service))
FUTURE_SKEW = timedelta(minutes=5)
"""A live loop refuses observations dated later than the wall clock plus this skew."""
NON_HUMAN_ACTORS = (effects.ACTOR, "dev-loop", "claude-loop", "experiment-loop")


@dataclass(frozen=True)
class OpsConfig:
    case: str
    stream: str
    """Names the observation stream (e.g. one replay); one loop per (case, stream)."""
    simulated: bool
    """The stream is a replay (simulated evidence): its reports must be simulated and its results are
    labelled simulated; outside effects need a project marked as a replay copy."""
    on_drift: OnDrift | None = None
    """The case's drift policy; default: the O03 setting of the case."""
    limits: OpsLimits = field(default_factory=OpsLimits)
    actor: str = effects.ACTOR
    token: str | None = field(default=None, repr=False)
    """The loop's own token in the G03 actor registry (actor `ops-loop`, role `agent`); used only to
    ask the operation policy for a rollback, never recorded. Without it no rollback is authorised."""


def _parse(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def _stamp(t: datetime) -> str:
    return format_utc(t.astimezone(UTC))


def _short(digest: str, n: int = 12) -> str:
    return digest.removeprefix("sha256:")[:n]


class OperationsLoop:
    def __init__(
        self,
        root: Path,
        cfg: OpsConfig,
        *,
        review_queue: effects.ReviewOpener | None = None,
        controller: ControllerFactory | None = None,
    ) -> None:
        from mlops_factory.caseids import ACTIVE_CASES as CASES

        if cfg.case not in CASES:
            raise OpsError(f"unknown case {cfg.case!r}")
        lid = store.loop_id(cfg.case, cfg.stream)
        from mlops_factory.evaluation.intake import valid_request_id

        if not valid_request_id(lid):
            raise OpsError("a stream name is lower case letters, digits, '-', '_', '.' or ':'")
        self.root = root.resolve()
        self.paths = FactoryPaths(self.root)
        self.cfg = cfg
        self.lid = lid
        self.review_queue: effects.ReviewOpener = review_queue or effects.default_review_queue
        self.controller = controller
        self.owner = f"{cfg.actor}:{os.getpid()}"
        if cfg.on_drift is not None:
            self.on_drift: OnDrift = cfg.on_drift
        else:
            from mlops_factory.monitoring.scenarios.settings import settings

            self.on_drift = settings(cfg.case).on_drift

    # ------------------------------------------------------------------ public

    def run(self, observations: Iterable[Observation]) -> dict[str, Any]:
        obs = sorted(observations, key=lambda o: (o.at, KIND_ORDER[o.kind], observation_id(o)))
        with Ledger(self.paths.control_db) as led:
            self.led = led
            if led.verify_chain():
                return {"loop": self.lid, "state": "refused", "reason": "ledger_chain_broken"}
            if not store.exists(led, self.lid):
                store.create(led, self.lid, actor=self.cfg.actor, detail=self._created())
            view = store.fold(led, self.lid)
            if view.simulated != self.cfg.simulated:
                raise OpsError(f"{self.lid} was created with simulated={view.simulated}")
            if view.simulated and not effects.replay_project(self.paths):
                raise OpsError(
                    "a simulated (replay) loop runs only in a project marked as a disposable replay copy"
                    " (mark_replay_project): replays never share a live project's ledger"
                )
            prev = store.acquire_lease(led, self.lid, self.owner)
            new = replayed = 0
            try:
                if prev is not None and prev["pid"] != os.getpid():
                    view = store.append(
                        led, view, [("resumed", {"previous_owner": prev["owner"]})], self.cfg.actor
                    )
                view = self._finish_pending(view)
                for o in obs:
                    oid = observation_id(o)
                    if oid in view.processed or oid in view.refused:
                        replayed += 1
                        continue
                    view = self._observe(view, o, oid)
                    new += 1
                    view = self._finish_pending(view)
            finally:
                store.release_lease(led, self.lid)
            return {**summary(view, led), "new": new, "replayed": replayed}

    def status(self) -> dict[str, Any]:
        with Ledger(self.paths.control_db) as led:
            if not store.exists(led, self.lid):
                raise OpsError(f"no operations loop {self.lid}")
            return summary(store.fold(led, self.lid), led)

    # ------------------------------------------------------------------ creation

    def _created(self) -> dict[str, Any]:
        return {
            "case": self.cfg.case,
            "stream": self.cfg.stream,
            "simulated": self.cfg.simulated,
            "on_drift": self.on_drift,
            "limits": self.cfg.limits.model_dump(mode="json"),
            "effect": "diagnostic_and_bounded_actions",
            "never": ["train", "freeze", "promote", "deploy"],
        }

    # ------------------------------------------------------------------ observations

    def _now(self, view: OpsView, at: datetime) -> tuple[datetime, bool]:
        if view.clock is not None and at < _parse(view.clock):
            return _parse(view.clock), True
        return at, False

    def _refuse(self, view: OpsView, oid: str, obs: Observation, reason: str, detail: str = "") -> OpsView:
        body = {
            "obs": oid,
            "kind": obs.kind,
            "at": _stamp(obs.at),
            "reason": reason,
            "detail": effects.clip(detail),
        }
        return store.append(self.led, view, [("refused_observation", body)], self.cfg.actor)

    def _observe(self, view: OpsView, obs: Observation, oid: str) -> OpsView:
        if not view.simulated:
            if obs.at > datetime.now(UTC) + FUTURE_SKEW:
                return self._refuse(view, oid, obs, "future", "a live loop observes no time after now")
            if isinstance(obs, DriftCheck) and isinstance(obs.labels, DeclaredLabels):
                return self._refuse(
                    view, oid, obs, "declared_labels", "a live loop reads label states from F01 only"
                )
        now, late = self._now(view, obs.at)
        if isinstance(obs, DriftCheck):
            return self._drift(view, obs, oid, now, late)
        if isinstance(obs, LabelCheck):
            return self._label_check(view, obs, oid, now, late)
        return self._service(view, obs, oid, now, late)

    def _record(
        self,
        view: OpsView,
        oid: str,
        obs: Observation,
        now: datetime,
        late: bool,
        body: dict[str, Any],
        action: dict[str, Any],
        *,
        pre: list[tuple[str, dict[str, Any]]] | None = None,
    ) -> OpsView:
        action = self._hold_elsewhere(action)
        detail = {
            "obs": oid,
            "kind": obs.kind,
            "at": _stamp(obs.at),
            "now": _stamp(now),
            "late": late,
            "simulated": view.simulated,
            **body,
            "action": action,
        }
        view = store.append(self.led, view, [*(pre or []), ("observed", detail)], self.cfg.actor)
        if action.get("status") == "pending":
            crash_point("ops_after_observed")
        return view

    def _effect_id(self, oid: str, kind: str) -> str:
        return digest_json({"loop": self.lid, "obs": oid, "effect": kind})

    def _others(self) -> list[OpsView]:
        return store.others(self.led, self.cfg.case, self.lid, simulated=self.cfg.simulated)

    def _hold_elsewhere(self, action: dict[str, Any]) -> dict[str, Any]:
        """An action that would hand an incident on is held while that incident, or another incident
        of the same family and model, is open in another stream of the case with the same provenance
        (a replay never holds a live stream, nor the reverse)."""
        if (
            action.get("status") not in ("taken", "pending")
            or action.get("kind") not in store.OPENING_ACTIONS
        ):
            return action
        where = store.open_elsewhere(
            self._others(), action.get("incident"), action.get("family", ""), action.get("target", "")
        )
        if where is None:
            return action
        held = {k: v for k, v in action.items() if k not in ("effect", "case", "prediction_ids")}
        return {**held, "status": "held", "reason": f"open_incident_elsewhere:{where}"}

    def _case_bounds(self, view: OpsView, incident: str, evidence: str, now: datetime) -> str | None:
        """Why an improvement case cannot be issued now (None: it can). Every bound is per case,
        across all streams (loops) of the case with the same provenance. `max_cases` is a rolling
        bound: the cases still open or issued within `case_window_hours` of `now`."""
        lim = self.cfg.limits
        others = self._others()
        cases = [*view.cases, *(c for o in others for c in o.cases)]
        rid = case_request_id(self.cfg.case, incident, evidence)
        if any(c["incident"] == incident and c.get("evidence") == evidence for c in cases):
            return "already_issued"
        if effects.request_state(self.led.conn, rid) is not None:
            return "already_issued"
        window = timedelta(hours=lim.case_window_hours)
        recent = [
            c
            for c in cases
            if now - _parse(c["issued_at"]) < window or effects.open_cases(self.led.conn, [c["request_id"]])
        ]
        if len(recent) >= lim.max_cases:
            return "case_limit"
        if effects.open_cases(self.led.conn, [c["request_id"] for c in cases]) >= lim.max_open_cases:
            return "open_case_limit"
        if cases and now - max(_parse(c["issued_at"]) for c in cases) < timedelta(
            hours=lim.case_cooldown_hours
        ):
            return "case_cooldown"  # also when another stream's case is later on its own clock
        if not self._outside_allowed(view):
            return "replay_project_required"
        return None

    def _outside_allowed(self, view: OpsView) -> bool:
        return not view.simulated or effects.replay_project(self.paths)

    # .................................................................. drift checks

    def _drift(self, view: OpsView, obs: DriftCheck, oid: str, now: datetime, late: bool) -> OpsView:
        try:
            report, config = sources.load_drift(self.paths, obs)
        except sources.EvidenceError as exc:
            return self._refuse(view, oid, obs, "evidence", str(exc))
        if report.case != self.cfg.case:
            return self._refuse(view, oid, obs, "another_case")
        if report.simulated != view.simulated:
            return self._refuse(
                view,
                oid,
                obs,
                "provenance",
                f"report simulated={report.simulated}, loop simulated={view.simulated}",
            )
        pin = {
            "baseline": report.baseline,
            "baseline_split": report.baseline_split,
            "config": report.monitoring_config,
            "config_version": report.config_version,
            "config_status": report.config_status,
            "season_column": config.season_column,
            "min_window_rows": None if config.min_window_rows is None else _num(config.min_window_rows),
            "suppression": config.suppression.model_dump(mode="json"),
            "store": obs.store,
        }
        pre: list[tuple[str, dict[str, Any]]] = []
        if view.pinned is None:
            pre.append(("pinned", pin))
        elif (view.pinned["baseline"], view.pinned["config"]) != (report.baseline, report.monitoring_config):
            return self._refuse(view, oid, obs, "another_baseline_or_config")
        body: dict[str, Any] = {
            "report": obs.report,
            "store": obs.store,
            "window": report.window.digest,
            "span": {
                "start": None if report.window.start is None else _stamp(report.window.start),
                "end": None if report.window.end is None else _stamp(report.window.end),
            },
            "rows": report.window.rows,
            "baseline_mode": report.baseline_mode,
            "verdict": report.verdict,
            "signals": {s.kind: s.verdict for s in report.signals},
            "target": rules.target_of(report),
        }
        if config.season_column is not None and report.baseline_mode != "seasonal":
            body["recorded_only"] = "not the configured comparison (seasonal baseline): never diagnosed"
            return self._record(
                view,
                oid,
                obs,
                now,
                late,
                body,
                {"kind": "none", "status": "taken", "reason": "recorded_only"},
                pre=pre,
            )
        shortage: tuple[str, ...] = ()
        if isinstance(obs.labels, DeclaredLabels):
            labels = LabelState(obs.labels.status, obs.labels.mature, obs.labels.pending)
            body["labels"] = {"source": "replay_rule", **labels.as_dict()}
        else:
            assert isinstance(obs.labels, CohortLabels)
            ev = sources.f01_labels(
                self.paths,
                self.cfg.case,
                start=report.window.start,
                end=report.window.end,
                candidate=report.candidate,
                release_id=report.release_id,
                at=obs.at,
                coverage=obs.labels.coverage,
            )
            labels, shortage = ev.state, ev.shortage
            body["labels"] = ev.as_dict()
        decisions = rules.decide_signals(view, report, config, now)
        dx = rules.diagnose(report, labels, self.on_drift)
        body["decisions"] = [d.as_dict() for d in decisions]
        body["diagnosis"] = {
            "rule": dx.rule,
            "diagnosis": dx.diagnosis,
            "requires_human": dx.requires_human,
            "drifting": list(dx.drifting),
            "effect": dx.effect,
        }
        plan = rules.plan_action(view, dx.rule, decisions, report)
        action = self._action(view, plan, report.window.digest, rules.target_of(report))
        if plan.action == "request_review" and plan.status == "pending":
            ids = shortage[: self.cfg.limits.max_review_ids]
            if not ids:
                action.update(
                    kind="escalate",
                    status="taken",
                    reason="label shortage without recorded predictions to review: people decide",
                )
            elif not self._outside_allowed(view):
                action.update(status="held", reason="replay_project_required")
            else:
                action.update(
                    effect=self._effect_id(oid, "request_review"),
                    prediction_ids=list(ids),
                    review_key=review_key(self.cfg.case, action["incident"], report.window.digest),
                )
        if plan.action == "improvement_case" and plan.status == "pending":
            action = self._case_action(view, oid, obs, report, config, decisions, labels, now, action)
        return self._record(view, oid, obs, now, late, body, action, pre=pre)

    def _action(self, view: OpsView, plan: rules.Plan, window: str, target: str) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": plan.action, "status": plan.status, "reason": plan.reason}
        if plan.incident is not None:
            out.update(
                incident=plan.incident,
                incident_signal=plan.incident_signal,
                family=FAMILY.get(plan.incident_signal or "", "unknown"),
                target=target,
            )
        if plan.action == "quarantine":
            out["window"] = window
        return out

    def _case_action(
        self,
        view: OpsView,
        oid: str,
        obs: DriftCheck,
        report: Any,
        config: Any,
        decisions: list[rules.SignalDecision],
        labels: LabelState,
        now: datetime,
        action: dict[str, Any],
    ) -> dict[str, Any]:
        concept = next(d for d in decisions if d.signal == "concept")
        held = self._case_bounds(view, concept.incident, concept.key, now)
        if held is not None:
            return {**action, "status": "held", "reason": held}
        prior = view.prior.get(concept.incident, [])
        confirmed = sorted(
            {
                p.window
                for p in prior
                if p.flagged and p.end is not None and concept.start and p.end <= concept.start
            }
        ) or list(concept.corroborated_by)
        reports = [
            o["report"]
            for o in view.processed.values()
            if o.get("window") in set(confirmed) and o.get("report")
        ]
        metric, delta, margin = _concept_stats(report)
        request_id = case_request_id(self.cfg.case, concept.incident, concept.key)
        case_doc = {
            "request_id": request_id,
            "case": self.cfg.case,
            "loop": self.lid,
            "incident": concept.incident,
            "evidence": concept.key,
            "rule": "degradation-on-mature-labels",
            "report": obs.report,
            "store": obs.store,
            "window": report.window.digest,
            "labels": None if report.labels is None else report.labels.digest,
            "label_status": labels.status,
            "mature_labels": labels.mature,
            "metric": metric,
            "metric_delta": delta,
            "threshold": margin,
            "confirmed_by": sorted(set(reports)),
            "drift_signals": [d.signal for d in decisions if d.signal in rules.DISTRIBUTION and d.flagged],
            "simulated": view.simulated,
            "l01": {"command": f"factory experiment run {self.cfg.case} --request {request_id}"},
            "issued_at": _stamp(now),
        }
        return {**action, "effect": self._effect_id(oid, "improvement_case"), "case": case_doc}

    # .................................................................. label checks

    def _label_check(self, view: OpsView, obs: LabelCheck, oid: str, now: datetime, late: bool) -> OpsView:
        ev = sources.f01_labels(
            self.paths,
            self.cfg.case,
            start=obs.start,
            end=obs.end,
            candidate=obs.candidate,
            release_id=obs.release_id,
            at=obs.at,
            coverage=obs.coverage,
        )
        target = obs.release_id or obs.candidate or "unattributed"
        ikey = rules.labels_incident(self.cfg.case, target)
        short = ev.state.status == "insufficient_coverage"
        dkey = (
            digest_json({"cohorts": list(ev.short_cohorts), "shortage": list(ev.shortage)}) if short else oid
        )
        dup = (ikey, dkey) in view.decided
        decision: dict[str, Any] = {
            "signal": "labels",
            "family": "labels",
            "incident": ikey,
            "key": dkey,
            "window": dkey,
            "start": _stamp(obs.start),
            "end": _stamp(obs.end),
            "flagged": short,
            "counts": short,
            "action": "suppressed_duplicate" if dup else ("raise" if short else "none"),
            "target": target,
            "corroborated_by": [],
        }
        body = {"labels": ev.as_dict(), "decisions": [decision], "target": target}
        action: dict[str, Any] = {"kind": "none", "status": "taken", "reason": f"labels {ev.state.status}"}
        if short:
            base = {
                "kind": "request_review",
                "incident": ikey,
                "incident_signal": "labels",
                "family": "labels",
                "target": target,
            }
            inc = view.incidents.get(ikey)
            if dup:
                action = {**base, "status": "held", "reason": "suppressed_duplicate"}
            elif inc is not None and inc.open:
                action = {**base, "status": "held", "reason": "open_incident"}
            elif not ev.shortage:
                action = {
                    **base,
                    "kind": "escalate",
                    "status": "taken",
                    "target": target,
                    "reason": "label shortage without predictions a review can label (unobserved or"
                    " incomplete labels): people decide",
                }
            elif not self._outside_allowed(view):
                action = {**base, "status": "held", "reason": "replay_project_required"}
            else:
                ids = ev.shortage[: self.cfg.limits.max_review_ids]
                action = {
                    **base,
                    "status": "pending",
                    "reason": "label_shortage",
                    "effect": self._effect_id(oid, "request_review"),
                    "prediction_ids": list(ids),
                    "review_key": review_key(self.cfg.case, ikey, dkey),
                    "target": target,
                }
        return self._record(view, oid, obs, now, late, body, action)

    # .................................................................. service checks

    def _service(self, view: OpsView, obs: ServiceCheck, oid: str, now: datetime, late: bool) -> OpsView:
        if view.simulated:
            return self._refuse(
                view,
                oid,
                obs,
                "simulated_stream",
                "route records are live: a replay stream judges no release",
            )
        try:
            ev = sources.service_evidence(
                self.paths,
                self.cfg.case,
                operation=obs.operation,
                at=obs.at,
                min_requests=self.cfg.limits.service_min_requests,
            )
        except (sources.EvidenceError, OSError, KeyError) as exc:
            return self._refuse(view, oid, obs, "evidence", str(exc))
        target = ev.to_release or ev.current_release or "unattributed"
        ikey = rules.service_incident(self.cfg.case, target)
        failed = ev.verdict == "failed"
        dkey = (ev.operation or "none") if failed else oid
        dup = (ikey, dkey) in view.decided
        decision: dict[str, Any] = {
            "signal": "route",
            "family": "service",
            "incident": ikey,
            "key": dkey,
            "window": dkey,
            "start": None,
            "end": None,
            "flagged": failed,
            "counts": failed,
            "action": "suppressed_duplicate" if dup else ("raise" if failed else "none"),
            "target": target,
            "corroborated_by": [],
        }
        body: dict[str, Any] = {"service": ev.as_dict(), "decisions": [decision], "target": target}
        base = {"incident": ikey, "incident_signal": "route", "family": "service", "target": target}
        inc = view.incidents.get(ikey)
        action: dict[str, Any]
        if not failed:
            action = {"kind": "none", "status": "taken", "reason": f"service {ev.verdict}"}
        elif dup:
            action = {
                "kind": "rollback" if ev.known_failure else "escalate",
                **base,
                "status": "held",
                "reason": "suppressed_duplicate",
            }
        elif ev.already_restored:
            action = {
                "kind": "none",
                "status": "taken",
                "reason": "already_restored: the failing release is not current",
            }
        elif inc is not None and inc.open:
            action = {
                "kind": "rollback" if ev.known_failure else "escalate",
                **base,
                "status": "held",
                "reason": "open_incident",
            }
        elif where := store.open_elsewhere(self._others(), ikey, "service", target):
            action = {
                "kind": "rollback" if ev.known_failure else "escalate",
                **base,
                "status": "held",
                "reason": f"open_incident_elsewhere:{where}",
            }
        elif not ev.known_failure:
            action = {
                "kind": "escalate",
                **base,
                "status": "taken",
                "reason": "service failure of unknown cause (no pre-authorised remedy): people decide",
            }
        else:
            auth = effects.authorize_rollback(
                self.paths, self.cfg.case, target=ev.previous_release, token=self.cfg.token
            )
            body["authorization"] = auth.as_dict()
            if not auth.allowed:
                action = {
                    "kind": "escalate",
                    **base,
                    "status": "taken",
                    "reason": f"rollback not authorised by the operation policy ({auth.outcome})",
                }
            elif not self._outside_allowed(view):
                action = {"kind": "rollback", **base, "status": "held", "reason": "replay_project_required"}
            elif self.controller is None:
                action = {
                    "kind": "escalate",
                    **base,
                    "status": "taken",
                    "reason": "no release controller configured for this loop: people roll back",
                }
            else:
                action = {
                    "kind": "rollback",
                    **base,
                    "status": "pending",
                    "reason": "known failure after a deploy: pre-authorised rollback",
                    "effect": self._effect_id(oid, "rollback"),
                    "from_release": ev.current_release,
                    "to_release": ev.previous_release,
                    "expected_generation": ev.route_generation,
                    "operation": ev.operation,
                }
        return self._record(view, oid, obs, now, late, body, action)

    # ------------------------------------------------------------------ effects

    def _finish_pending(self, view: OpsView) -> OpsView:
        """Do the effects decided but not done (also after a crash).

        - Not started yet: immediately before the call the incident must still be open (a person's
          resolution cancels it), a rollback asks the operation policy again, an improvement case
          re-checks its bounds; then `effect_started` is written (durably) and only then the call.
        - Started before (a crash, or the result's append was lost): never assumed cancelled; the
          outcome is reconciled from the other side's own records - the release controller's
          operations for a rollback, the queue's idempotent answer to the same key for a review.

        A person may resolve the incident while an effect is in flight: the resolution does not cancel
        a started effect, and the result is appended after re-reading the loop (never lost to the
        compare-and-swap)."""
        waiting: set[str] = set()  # started effects the controller is still running
        for _ in range(3 * len(view.pending) + 3):
            todo = [p for p in view.pending.values() if p["effect"] not in waiting]
            if not todo:
                break
            p = todo[0]
            before = view.seq
            try:
                view = self._one_effect(view, p)
            except store.StaleLoop:
                view = store.fold(self.led, self.lid)  # someone (a person's resolve) appended: re-read
                continue
            if view.seq == before:
                waiting.add(p["effect"])
        return view

    def _one_effect(self, view: OpsView, p: dict[str, Any]) -> OpsView:
        if p.get("started") is not None:
            if p["kind"] == "rollback":
                return self._reconcile_rollback(view, p)
            if p["kind"] == "request_review":
                return self._review(view, p, reconcile=True)
        inc = view.incidents.get(p.get("incident") or "")
        if inc is not None and not inc.open:
            return self._effect_end(view, p, "cancelled", "the incident was resolved by a person")
        if p["kind"] == "improvement_case":
            return self._issue_case(view, p)
        if p["kind"] == "request_review":
            return self._review(view, p)
        return self._rollback(view, p)

    def _start(self, view: OpsView, p: dict[str, Any], **detail: Any) -> OpsView:
        """`effect_started`, durably, before the outside call (a person's resolve can no longer cancel
        it; a restart reconciles it)."""
        body = {"effect": p["effect"], "kind": p["kind"], "incident": p.get("incident"), "epoch": time.time()}
        return store.append(self.led, view, [("effect_started", {**body, **detail})], self.cfg.actor)

    def _result(self, view: OpsView, p: dict[str, Any], events: list[tuple[str, dict[str, Any]]]) -> OpsView:
        """Append an effect's result after the call; re-read the loop if a person appended meanwhile
        (the result of a call that happened is never dropped)."""
        for _ in range(5):
            try:
                return store.append(self.led, view, events, self.cfg.actor)
            except store.StaleLoop:
                view = store.fold(self.led, self.lid)
                if p["effect"] in view.effects:
                    return view
        raise OpsError(f"could not record the result of effect {p['effect']}")

    def _escalation(self, view: OpsView, p: dict[str, Any], reason: str) -> list[tuple[str, dict[str, Any]]]:
        inc = view.incidents.get(p.get("incident") or "")
        if inc is None or not inc.open:
            return []  # a person closed it meanwhile
        return [
            (
                "escalated",
                {
                    "incident": p["incident"],
                    "reason": effects.clip(reason),
                    "at": p["now"],
                    "effect": p["effect"],
                },
            )
        ]

    def _effect_end(self, view: OpsView, p: dict[str, Any], status: str, reason: str) -> OpsView:
        """End a pending effect that was not done; the incident goes back to people (unless a person
        closed it already)."""
        events: list[tuple[str, dict[str, Any]]] = [
            (
                "effect",
                {
                    "effect": p["effect"],
                    "kind": p["kind"],
                    "incident": p.get("incident"),
                    "status": status,
                    "reason": effects.clip(reason),
                },
            )
        ]
        if status != "cancelled":
            events += self._escalation(view, p, f"{p['kind']} {status} at effect time: {reason}")
        return store.append(self.led, view, events, self.cfg.actor)

    def _issue_case(self, view: OpsView, p: dict[str, Any]) -> OpsView:
        doc = ImprovementCase.model_validate(
            {**p["case"], "l01": L01Input(command=p["case"]["l01"]["command"])}
        )
        request_id, case = doc.request_id, doc.case
        held = self._case_bounds(view, doc.incident, doc.evidence, _parse(p["now"]))
        if held is not None:
            return self._effect_end(view, p, "held", held)

        def write_request(led: Ledger) -> None:
            if effects.request_state(led.conn, request_id) is not None:
                raise OpsError(f"request {request_id} exists already")  # never two cases, one evidence
            effects.insert_request(led, request_id, case)

        event = {
            "effect": p["effect"],
            "kind": "improvement_case",
            "status": "done",
            "request_id": request_id,
            "case": doc.model_dump(mode="json"),
            "digest": doc.content_digest(),
            "incident": doc.incident,
        }
        # the W01 request and its event are one transaction: no `effect_started` is needed
        return store.append(
            self.led, view, [("improvement_case", event)], self.cfg.actor, extra=write_request
        )

    def _review(self, view: OpsView, p: dict[str, Any], *, reconcile: bool = False) -> OpsView:
        """The review request. Reconciling a started one sends the same request with the same key
        again: the queue answers `replayed` if it had it (nothing new happens), or does it now (it
        had started before the person's resolution, so it stands)."""
        key = p.get("review_key") or f"ops-{_short(p['effect'], 24)}"
        if not reconcile:
            view = self._start(view, p, request_key=key)
            crash_point("ops_effect_started")
        result = effects.request_review(
            self.review_queue,
            self.paths,
            case=self.cfg.case,
            prediction_ids=tuple(p["prediction_ids"]),
            incident=p["incident"],
            request_key=key,
            at=_parse(p["now"]),
        )
        crash_point("ops_after_effect")
        events: list[tuple[str, dict[str, Any]]] = [
            (
                "effect",
                {
                    "effect": p["effect"],
                    "kind": "request_review",
                    "incident": p["incident"],
                    "request_key": key,
                    "reconciled": reconcile,
                    **result,
                },
            )
        ]
        if result["status"] != "done":
            events += self._escalation(
                view, p, f"review request {result['status']}: label shortage goes to people"
            )
        return self._result(view, p, events)

    def _rollback(self, view: OpsView, p: dict[str, Any]) -> OpsView:
        auth = effects.authorize_rollback(
            self.paths, self.cfg.case, target=p["to_release"], token=self.cfg.token
        )
        if not auth.allowed:
            return self._effect_end(
                view, p, "refused", f"the operation policy no longer allows the rollback ({auth.outcome})"
            )
        if self.controller is None:
            return self._effect_end(view, p, "refused", "no release controller configured")
        view = self._start(view, p, expected_generation=p["expected_generation"], to_release=p["to_release"])
        crash_point("ops_effect_started")
        return self._call_rollback(view, p)

    def _call_rollback(self, view: OpsView, p: dict[str, Any]) -> OpsView:
        from mlops_factory.release.controller import ReleaseRefused
        from mlops_factory.release.store import ReleaseBusy

        assert self.controller is not None
        ctl = self.controller(self.cfg.case)
        reason = f"ops-loop {self.lid}: known failure of {p['from_release']} after deploy {p['operation']}"
        result: dict[str, Any]
        try:
            res = ctl.rollback(reason=reason, expected_generation=p["expected_generation"])
        except ReleaseRefused as exc:
            result = {"status": "refused", "reasons": [effects.clip(r) for r in exc.reasons]}
        except ReleaseBusy as exc:
            result = {"status": "busy", "reasons": [effects.clip(str(exc))]}
        else:
            result = {
                "status": "done" if res.ok else "failed",
                "operation": res.op_id,
                "state": res.state,
                "release_id": res.release_id,
                "route_generation": res.route_generation,
                "reasons": [effects.clip(r) for r in res.reasons],
                "router_confirmed": res.detail.get("router_confirmed"),
                "recovery_s": res.detail.get("recovery_s"),
            }
        crash_point("ops_after_effect")
        events: list[tuple[str, dict[str, Any]]] = [
            ("effect", {"effect": p["effect"], "kind": "rollback", "incident": p["incident"], **result})
        ]
        if result["status"] != "done":
            events += self._escalation(view, p, f"rollback {result['status']}: people decide what serves")
        return self._result(view, p, events)

    def _reconcile_rollback(self, view: OpsView, p: dict[str, Any]) -> OpsView:
        """A rollback that started before: what the release controller recorded since then decides.
        A recorded rollback to the target (completed, or ended otherwise) is the result; one still in
        progress is left pending; none means the call never reached the controller: done now if the
        incident is still open (asking the policy again), else recorded as not done."""
        from mlops_factory.release.store import ReleaseStore

        since = float(p["started"]["epoch"]) - 1.0
        with ReleaseStore(self.paths) as rs:
            ops = [
                o
                for o in rs.operations(self.cfg.case)
                if o.kind == "rollback" and o.to_release == p["to_release"] and o.started_epoch >= since
            ]
        if ops:
            op = ops[-1]
            if op.active:
                return view  # the controller's operation is still running: a later run reconciles it
            result = {
                "status": "done" if op.state == "completed" else "failed",
                "operation": op.op_id,
                "state": op.state,
                "release_id": op.to_release,
                "route_generation": op.to_generation,
                "reconciled": "from the release controller's operation record",
            }
            events: list[tuple[str, dict[str, Any]]] = [
                ("effect", {"effect": p["effect"], "kind": "rollback", "incident": p["incident"], **result})
            ]
            if result["status"] != "done":
                events += self._escalation(view, p, f"rollback {result['status']}: people decide what serves")
            return self._result(view, p, events)
        inc = view.incidents.get(p.get("incident") or "")
        if inc is not None and inc.open and self.controller is not None:
            auth = effects.authorize_rollback(
                self.paths, self.cfg.case, target=p["to_release"], token=self.cfg.token
            )
            if not auth.allowed:
                return self._effect_end(
                    view, p, "refused", f"the operation policy no longer allows the rollback ({auth.outcome})"
                )
            return self._call_rollback(view, p)
        return self._effect_end(
            view, p, "not_done", "no rollback was recorded by the release controller after it started"
        )


def case_request_id(case: str, incident: str, evidence: str) -> str:
    """The W01 request id of an improvement case: one per case, incident and evidence (any stream)."""
    return f"ops-{case}-{_short(digest_json({'case': case, 'incident': incident, 'evidence': evidence}), 16)}"


def review_key(case: str, incident: str, evidence: str) -> str:
    """The review request's idempotency key: one per case, incident and evidence (any stream)."""
    return f"ops-{_short(digest_json({'case': case, 'incident': incident, 'evidence': evidence}), 24)}"


def _num(value: Any) -> Any:
    from mlops_factory.monitoring.drift.config import known

    return known(value)


def _concept_stats(report: Any) -> tuple[str | None, float | None, float | None]:
    concept = report.signal("concept")
    metric: str | None = None
    delta: float | None = None
    margin: float | None = None
    for f in concept.fields:
        for s in f.stats:
            if s.name == "metric_delta":  # the drift report's stat (an untyped `report`)
                delta, margin = cast("float | None", s.value), cast("float | None", s.threshold)
                metric = cast("str | None", f.field)
    return metric, delta, margin


def summary(view: OpsView, led: Ledger) -> dict[str, Any]:
    """Counts, incidents and cases of a loop (ids, digests and counts only)."""
    actions: dict[str, int] = {}
    for a in view.actions():
        k = f"{a['kind']}:{a['status']}"
        actions[k] = actions.get(k, 0) + 1
    cases = []
    for c in view.cases:
        st = effects.request_state(led.conn, c["request_id"])
        cases.append(
            {
                "request_id": c["request_id"],
                "incident": c["incident"],
                "report": c["report"],
                "issued_at": c["issued_at"],
                "request_state": None if st is None else st[0],
                "simulated": c["simulated"],
            }
        )
    return {
        "loop": view.loop_id,
        "case": view.case,
        "stream": view.stream,
        "simulated": view.simulated,
        "observations": len(view.processed),
        "refused": len(view.refused),
        "clock": view.clock,
        "pinned": view.pinned,
        "actions": dict(sorted(actions.items())),
        "incidents": [
            {
                "incident": i.key,
                "signal": i.signal,
                "family": i.family,
                "target": i.target,
                "open": i.open,
                "action": i.action,
                "resolved": i.resolved,
            }
            for i in view.incidents.values()
        ],
        "improvement_cases": cases,
        "quarantined_windows": len(view.quarantined),
        "waits": view.waits,
        "escalations": len(view.escalations),
        "pending_effects": len(view.pending),
        "effects": {k: v.get("status") for k, v in view.effects.items()},
        "reports": len(view.reports),
        "resumes": view.resumes,
    }


class ResolveRefused(OpsError):
    """The resolution does not come from an authenticated person."""


def authenticate_person(paths: FactoryPaths, token: str | None) -> tuple[str, Role]:
    """The person behind a G03 token (the approval, labeling and feedback apps' registry). Refused:
    no or an unknown token, an agent or service role, the loops' own actor names, and calls from
    inside a Claude session (`CLAUDECODE=1`, `FACTORY_CLAUDE_CHILD=1`; the dev loop's rule)."""
    from mlops_factory.approval.tokens import identify, load_token_hashes
    from mlops_factory.loops.refusals import ENV_REFUSALS

    for var, value in ENV_REFUSALS:
        if os.environ.get(var) == value:
            raise ResolveRefused(
                f"refused: a person's decision cannot come from inside a Claude session ({var})"
            )
    who = identify(token, load_token_hashes(paths))
    if who is None:
        raise ResolveRefused("unauthenticated: a person's token from the actor registry is required")
    actor, role = who
    if role not in HUMAN_ROLES:
        raise ResolveRefused(f"refused: the role {role.value} cannot decide for a person")
    if actor.strip() in NON_HUMAN_ACTORS:
        raise ResolveRefused(f"refused: {actor!r} is a loop, not a person (self-approval)")
    return actor, role


def resolve(
    root: Path,
    case: str,
    stream: str,
    incident: str,
    *,
    token: str | None,
    reason: str,
    at: datetime | None = None,
) -> dict[str, Any]:
    """A person (authenticated by a G03 token) closes an incident the loop handed back. Effects of the
    incident that were decided but have not started are cancelled in the same append, so a restart
    never does what the person decided against. An effect that already started (its outside call may
    be running or done) is not cancelled: the resolution records it under `started_effects` and the
    loop records its outcome (reconciled from the other side's records after a crash)."""
    paths = FactoryPaths(root.resolve())
    actor, role = authenticate_person(paths, token)
    if not reason.strip():
        raise ResolveRefused("a reason is required")
    lid = store.loop_id(case, stream)
    with Ledger(paths.control_db) as led:
        for _ in range(5):
            view = store.fold(led, lid)
            inc = view.incidents.get(incident)
            if inc is None:
                raise OpsError("unknown incident")
            if not inc.open:
                raise OpsError("the incident is not open")
            when = at or (_parse(view.clock) if view.clock else datetime.now(UTC))
            pending = [p for p in view.pending.values() if p.get("incident") == incident]
            waiting = [p for p in pending if p.get("started") is None]
            started = [p for p in pending if p.get("started") is not None]
            doc = Resolution(
                incident=incident,
                by=actor,
                role=role.value,
                reason=reason,
                at=when,
                cancelled_effects=[p["effect"] for p in waiting],
                started_effects=[p["effect"] for p in started],
            )
            events: list[tuple[str, dict[str, Any]]] = [
                (
                    "effect",
                    {
                        "effect": p["effect"],
                        "kind": p["kind"],
                        "incident": incident,
                        "status": "cancelled",
                        "reason": "resolved by a person before the effect started",
                    },
                )
                for p in waiting
            ]
            try:
                view = store.append(led, view, [*events, ("resolved", doc.model_dump(mode="json"))], actor)
            except store.StaleLoop:
                continue  # the loop appended meanwhile (e.g. an effect started): decide again
            return summary(view, led)
        raise OpsError("the loop kept changing; try again")


__all__ = ["OperationsLoop", "OpsConfig", "ResolveRefused", "authenticate_person", "resolve", "summary"]
