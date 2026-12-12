"""Release controller: Blue-Green deploy, rollback and recovery to a known route (S05, ADR-0030).

    ctl = ReleaseController(paths, ControllerConfig(case="anomaly_demo", router_url="http://127.0.0.1:8000"))
    ctl.deploy(candidate, permit_id, shadow_records=records)   # Green: start, check, switch, drain
    ctl.rollback(reason="...")                                  # back to the release it replaced
    ctl.reconcile()                                             # after a crash: a known route again
    ctl.status()                                                # what is deployed (never the alias)
    ctl.guard(op_id, window_s=60)                               # roll back a failing new release

Two documents decide what serves a case: the newest **release record** (`runtime.releases`, in the
hash-chained ledger) and the **route document** (`runtime.router`, one generation per route,
compare-and-swap). The release record is authoritative; the route converges to it. At every
instant the route names exactly one release and generation, so a response is never from an
unknown version: each one carries `X-Factory-Route-Generation` and `X-Factory-Release`.

Before a deploy starts anything (no slot stopped, no route written, no worker started, no
prediction made) it is refused (`ReleaseRefused`) unless: the case has a recorded release named by
the route, the route is at the expected generation, the candidate is not already current, the kill
switch is off, the permit was never used, and G03's `check_permit` allows the permit against the
current release now. Another active operation refuses it (`ReleaseBusy`).

Deploy (states of `release_operations`; one active operation per case, its owner holds a lease):

    started -> green_ready -> checked -> shadowed -> admitted -> switching -> routed -> recorded -> completed
       \\___________ any failure before the route switch: aborted (route untouched) ___/      |
                                                     failure after the route switch: rolled_back

1. `started`: the target slot is the port the route does not use (Blue :8101 / Green :8102). A route
   entry that retains a release on that port is removed first (a new generation) - also when its
   worker already died - and a retained worker of ours there is drained and stopped.
2. `green_ready`: the Green worker is up and its `/readyz` names the candidate after warm-up.
3. `checked`: schema digests equal the current release's, preprocessing and threshold in the bundle.
4. `shadowed`: the shadow sample through both releases' Predictors (`checks.shadow`, never a worker).
5. `admitted`: `check_permit` again, right before the switch.
6. `switching`: one transaction records the permit's use (`permit_uses`, never undone) and the state.
7. `routed`: `publish_route` to generation g+1 (CAS on g), naming Green and retaining Blue.
8. `recorded`: `record_release` (CAS on the current release, permit not revoked) - the commit point.
   If it is refused, the route goes back to Blue (g+2) and the deploy is `rolled_back`.
9. `completed`: the operation ends **at the commit point**. The follow-ups - router confirmation,
   the drain of requests routed under the old generation, the MLflow alias (bounded by
   `alias_timeout_s`; `alias_state` done, failed or skipped; a failed or timed-out alias never
   changes the route and is retried by `reconcile`) - run after it, recorded in its detail, and
   never hold the operation lock: a rollback or the guard can start at once.

Rollback: the current release must come from a deploy; its target is the release it replaced (its
permit not revoked, its bundle verified). `started -> green_ready` (the retained worker, or a cold
start) `-> switching -> recorded` (the commit point: a rollback record, `recorded_by`
`release-rollback`, naming the restored release's permit) `-> routed` (the route converges to the
record) `-> completed`, then the same follow-ups. `recovery_s` (operation start to the router
reporting the new generation) is recorded **only when the router confirmed it**; otherwise the
detail says `router_confirmed: false` and why, and no recovery time is claimed.

Recovery (`reconcile`, also run first by every deploy and rollback): an active operation whose owner
is gone or stalled (its lease is over) is taken over and finished by one rule - the route converges
to the newest release record. A deploy that never reached `recorded` is undone (aborted, or
rolled_back if its route was published) and Green is stopped; a deploy or rollback whose record
exists is completed. Then a route that names another release than the record is republished to the
record's worker - under a `reconcile` operation of its own, so never over a live operation. An
operation this controller cannot finish (any exception) gets its lease released at once so the next
reconcile in any process takes it over.

Crash points (`FACTORY_CRASH_AT`): `release_before_switch` (admitted, nothing used or switched),
`release_after_route` (route published, release not recorded), `release_after_record` (recorded,
not completed), `rollback_after_record` (rollback recorded, route not yet converged).

A Registry alias is never evidence of a deploy: `status()` derives "deployed" from the release
record and the route only, and reports the alias as a follow-up that may lag.

Under a running supervisor (S08, ADR-0052): every worker of the case is a slot with a record
(`runtime.manifest.SlotRecord`), the supervisor's own worker included, so the launcher finds it and
the controller retires it like any slot (drained, dropped from the route, stopped; the supervisor
records it as retired, not failed). The supervisor adopts the workers the controller starts into its
runtime manifest, stops them when it stops, and hands a route that differs from the record to
`reconcile` when it starts. While the supervisor serves the recorded release it holds the case's
operation (kind `reconcile`, `by: supervisor`): a deploy is refused meanwhile (`ReleaseBusy`), but a
rollback - the pre-authorised way back - waits for it (`supervisor_wait_s`), and the guard retries a
rollback the case refused as busy, so a rollback is delayed, never lost.

Online A/B experiments (S09, docs/dev/adr/0053-online-ab.md, `abtest.online`): `start_experiment(plan,
permit)` runs the treatment of a fixed S06 plan next to the current release (the control arm), under
an operation of its own (kind `reconcile`, detail `by: abtest`, so no deploy, rollback or supervisor
start interleaves). It is refused before anything starts unless the plan is registered, online, decided
(no pending value) and within its period, its control arm is the current release named by the route,
its treatment is another candidate, the kill switch is off, no experiment of the case is open, the
control's worker is ready, and G03's `check_permit` allows the permit for the treatment against the
current release, and the permit admitted no experiment before. A permit admits one experiment (its
use of kind experiment, recorded with the binding: a unique permit id); its deploy use
(`permit_uses`) stays separate, so the same permit can still deploy the treatment once - an A/B serves
the treatment to part of the traffic, less than the deploy the permit allows. A revoked permit stops a
running experiment (the router stops it as `revoked`).
Then: the free slot is cleared like a deploy's (a retained release there is retired), the treatment's
worker is started by the launcher (`ProcessLauncher`: a slot record, so the supervisor adopts it and
`make stop` stops it), must become ready and compatible (the deploy's schema checks), the deploy's
shadow check runs the shadow sample through both Predictors, the permit is checked again, and
`abtest.online.activate` publishes the experiment document and then starts the S06 run and writes the
binding in one transaction; the router's confirmation (the document and the running binding) is
recorded.
While a case's experiment is open (`abtest.online.open_binding`), deploys and rollbacks are refused
(checked before an operation starts and again right after, so a race ends `aborted` before anything
moves) - except the guard's rollback (`rollback(stop_experiment=True)`, the pre-authorised emergency
way back), which first stops the experiment as `emergency` (the S06 run is `stopped`: its analysis is
inconclusive) and its treatment worker. `stop_experiment` is the planned stop.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

from mlops_factory.contracts.manifests import CandidateManifest, ModelRef, ReleaseManifest, ReleaseTarget
from mlops_factory.control.crash import crash_point
from mlops_factory.paths import FactoryPaths
from mlops_factory.runtime import releases
from mlops_factory.runtime.router import (
    RetainedRelease,
    RouteConflict,
    RouteDoc,
    RouteError,
    publish_route,
    read_route,
)

from .checks import (
    GreenUnhealthy,
    Incompatible,
    PredictorSource,
    ShadowFailed,
    ShadowPolicy,
    bundle_predictors,
    compatibility_problems,
    config_digest,
    deployment_contract,
    get_json,
    preprocess_digest,
    shadow,
    wait_ready,
)
from .slots import ProcessLauncher, Slot, SlotBusy, SlotLauncher, upstream_of
from .store import LostOwnership, Operation, PermitAlreadyUsed, ReleaseBusy, ReleaseStore, running

ACTOR_DEPLOY = "release-controller"
ACTOR_ROLLBACK = "release-rollback"
CRASH_BEFORE_SWITCH = "release_before_switch"
CRASH_AFTER_ROUTE = "release_after_route"
CRASH_AFTER_RECORD = "release_after_record"
CRASH_ROLLBACK_AFTER_RECORD = "rollback_after_record"
MAX_REASON = 600

__all__ = [
    "ACTOR_DEPLOY",
    "ACTOR_ROLLBACK",
    "AliasRegistry",
    "ControllerConfig",
    "GreenUnhealthy",
    "GuardResult",
    "Incompatible",
    "PermitAlreadyUsed",
    "PermitRejected",
    "ReleaseBusy",
    "ReleaseController",
    "ReleaseRefused",
    "ReleaseResult",
    "ShadowFailed",
]


class ReleaseRefused(RuntimeError):
    """Refused before any operation started; nothing was changed."""

    def __init__(self, reasons: Sequence[str]) -> None:
        super().__init__("; ".join(reasons))
        self.reasons = tuple(reasons)


class PermitRejected(RuntimeError):
    pass


class AliasRegistry(Protocol):
    def set_alias(self, name: str, alias: str, version: int) -> None: ...

    def resolve_alias(self, name: str, alias: str) -> Any: ...


@dataclass(frozen=True)
class ControllerConfig:
    case: str
    ports: tuple[int, int] = (8101, 8102)  # Blue, Green
    router_url: str | None = None
    ready_timeout_s: float = 300.0
    drain_timeout_s: float = 20.0
    confirm_timeout_s: float = 10.0
    grace_s: float = 15.0
    alias: str = "live"
    alias_timeout_s: float = 5.0
    lease_s: float = 60.0  # an owner that makes no progress for this long can be taken over
    # S08: how long a rollback waits for the operation the supervisor holds while it serves the
    # recorded release (worker and router warm-up, each up to its ready timeout, 300 s by default)
    supervisor_wait_s: float = 900.0


@dataclass(frozen=True)
class ReleaseResult:
    op_id: str | None
    kind: str
    state: str
    release_id: str | None
    route_generation: int | None
    reasons: tuple[str, ...] = ()
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.state == "completed"

    def as_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "reasons": list(self.reasons), "ok": self.ok}


@dataclass(frozen=True)
class GuardResult:
    rolled_back: bool
    reason: str | None
    detected_after_s: float | None
    rollback: ReleaseResult | None
    outcome: Any

    def as_dict(self) -> dict[str, Any]:
        return {
            "rolled_back": self.rolled_back,
            "reason": self.reason,
            "detected_after_s": self.detected_after_s,
            "rollback": None if self.rollback is None else self.rollback.as_dict(),
            "outcome": None if self.outcome is None else self.outcome.as_dict(),
        }


def _clip(text: str) -> str:
    return text if len(text) <= MAX_REASON else text[: MAX_REASON - 1] + "…"


def held_by_supervisor(op: Operation) -> bool:
    """The operation the supervisor holds while it serves the recorded release (S08)."""
    held: bool = op.kind == "reconcile" and op.detail.get("by") == "supervisor"
    return held


def _result(op: Operation, reasons: Sequence[str] = ()) -> ReleaseResult:
    return ReleaseResult(
        op_id=op.op_id,
        kind=op.kind,
        state=op.state,
        release_id=op.to_release,
        route_generation=op.to_generation,
        reasons=tuple(reasons) or ((op.reason,) if op.reason else ()),
        detail=op.detail,
    )


class AliasTimeout(TimeoutError):
    pass


class ReleaseController:
    """Deploy, rollback, reconcile, status and guard of one case (see the module docstring)."""

    def __init__(
        self,
        paths: FactoryPaths,
        config: ControllerConfig,
        *,
        launcher: SlotLauncher | None = None,
        registry: AliasRegistry | None = None,
        clock: Callable[[], datetime] | None = None,
        shadow_source: PredictorSource | None = None,
    ) -> None:
        self.paths = paths
        self.cfg = config
        self.case = config.case
        self.launcher: SlotLauncher = launcher or ProcessLauncher(paths)
        self.registry = registry
        self.clock = clock or (lambda: datetime.now(UTC))
        self.shadow_source = shadow_source or bundle_predictors(paths)
        self.token = uuid.uuid4().hex
        self._slots: dict[int, Slot] = {}

    # ------------------------------------------------------------------ helpers

    def _route(self) -> RouteDoc | None:
        return read_route(self.paths, self.case)

    def slot_name(self, port: int | None) -> str:
        return "blue" if port == self.cfg.ports[0] else "green"

    def _port_of(self, upstream: str) -> int:
        return int(upstream.rsplit(":", 1)[1])

    def _slot(self, port: int) -> Slot | None:
        slot = self._slots.get(port)
        if slot is not None and slot.alive():
            return slot
        found = self.launcher.find(self.case, port)
        if found is not None:
            self._slots[port] = found
        return found

    def _serves(self, upstream: str, candidate: str) -> bool:
        status, body = get_json(upstream + "/readyz")
        serves: bool = status == 200 and isinstance(body, dict) and body.get("candidate") == candidate
        return serves

    def _in_flight(self, upstream: str) -> int | None:
        status, body = get_json(upstream + "/readyz")
        if status == 200 and isinstance(body, dict) and isinstance(body.get("in_flight"), int):
            return int(body["in_flight"])
        return None

    def _beat(self, store: ReleaseStore, op_id: str) -> Callable[[], None]:
        """Renew the lease while a step waits (at most every second); a lost lease stops the step."""
        last = [time.monotonic()]
        every = min(1.0, self.cfg.lease_s / 4)

        def beat() -> None:
            t = time.monotonic()
            if t - last[0] >= every:
                last[0] = t
                if not store.renew(op_id, self.token):
                    raise LostOwnership(f"release operation {op_id} was taken over or ended")

        return beat

    def _stop(self, port: int | None, *, keep_upstreams: Sequence[str] = ()) -> str | None:
        """Stop the slot this launcher runs on `port`, unless a route still needs it."""
        if port is None or upstream_of(port) in keep_upstreams:
            return None
        # a slot this controller started is stopped (reaped) even when it already failed
        slot = self._slots.pop(port, None) or self.launcher.find(self.case, port)
        if slot is None:
            return None
        return slot.stop(self.cfg.grace_s)

    def _confirm(self, generation: int) -> float | None:
        """Seconds until the router reports `generation` (None without a router or on timeout)."""
        if self.cfg.router_url is None:
            return None
        t0 = time.monotonic()
        deadline = t0 + self.cfg.confirm_timeout_s
        while time.monotonic() < deadline:
            status, body = get_json(self.cfg.router_url + "/routez")
            if status == 200 and isinstance(body, dict) and int(body.get("generation", -1)) >= generation:
                return round(time.monotonic() - t0, 4)
            time.sleep(0.02)
        return None

    def _unconfirmed(self, generation: int) -> str:
        if self.cfg.router_url is None:
            return "no router is configured: the route was written, its use is not confirmed"
        return f"the router did not report generation {generation} within {self.cfg.confirm_timeout_s:g} s"

    def _drain(
        self,
        old_generation: int,
        new_generation: int,
        old_upstream: str,
        beat: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """Wait (bounded) until no request routed under a generation before `new_generation` is in
        flight at the router, or - without a router - until the old worker has none in flight."""
        t0 = time.monotonic()
        deadline = t0 + self.cfg.drain_timeout_s
        first: int | None = None
        while True:
            if beat is not None:
                beat()
            if self.cfg.router_url is not None:
                status, body = get_json(self.cfg.router_url + "/routez")
                if status == 200 and isinstance(body, dict):
                    loaded = int(body.get("generation", -1))
                    counts = body.get("in_flight") or {}
                    old = sum(int(n) for g, n in counts.items() if int(g) < new_generation)
                    first = old if first is None else first
                    if loaded >= new_generation and old == 0:
                        return {
                            "drained": True,
                            "waited_s": round(time.monotonic() - t0, 3),
                            "in_flight_seen": first,
                        }
                else:
                    old = -1
            else:
                n = self._in_flight(old_upstream)
                first = n if first is None else first
                if n is None or n == 0:
                    return {
                        "drained": True,
                        "waited_s": round(time.monotonic() - t0, 3),
                        "in_flight_seen": first,
                    }
                old = n
            if time.monotonic() > deadline:
                return {
                    "drained": False,
                    "waited_s": round(time.monotonic() - t0, 3),
                    "in_flight_seen": first,
                    "in_flight_left": old,
                    "old_generation": old_generation,
                }
            time.sleep(0.02)

    def _manifest(self, rec: releases.ReleaseRecord, m: CandidateManifest, port: int | None) -> str | None:
        """The ReleaseManifest of a recorded release in the lineage store (its digest), or None."""
        from mlops_factory.lineage.docs import DocStore
        from mlops_factory.lineage.freeze import bundle_object_digest

        pre, conf, version = preprocess_digest(m), config_digest(m), m.run.mlflow_model_version
        if pre is None or conf is None or version is None or not m.run.mlflow_model_name:
            return None
        doc = ReleaseManifest(
            schema_version="factory.release/v1",
            release_id=rec.release_id,
            case=rec.case,
            model=ModelRef(
                name=m.run.mlflow_model_name, version=version, artifact_digest=bundle_object_digest(m)
            ),
            candidate=rec.candidate,
            permit=rec.permit_digest,
            preprocess=pre,
            config=conf,
            slot=self.slot_name(port),  # ty: ignore[invalid-argument-type]
            route_generation=rec.route_generation,
            recovery_release=rec.previous_release,
            created_at=rec.recorded_at,
        )
        return DocStore.for_paths(self.paths).put(doc)

    def _set_alias(self, name: str, version: int) -> None:
        """`registry.set_alias`, bounded by `alias_timeout_s` (AliasTimeout; the call is abandoned and
        the follow-up recorded as failed - reconcile sets the alias of the current release later)."""
        assert self.registry is not None
        registry = self.registry
        errors: list[BaseException] = []

        def call() -> None:
            try:
                registry.set_alias(name, self.cfg.alias, version)
            except BaseException as exc:  # noqa: BLE001 - handed to the caller
                errors.append(exc)

        worker = threading.Thread(target=call, name="alias-follow-up", daemon=True)
        worker.start()
        worker.join(self.cfg.alias_timeout_s)
        if worker.is_alive():
            raise AliasTimeout(f"the Registry did not answer within {self.cfg.alias_timeout_s:g} s")
        if errors:
            raise errors[0]

    def _follow_alias(self, store: ReleaseStore, op_id: str, release_id: str, candidate: str) -> str:
        """Move the Registry alias to the release's numeric model version (a follow-up only). Skipped
        when the release is no longer the current one (a later operation owns the alias)."""
        from mlops_factory.lineage.freeze import load_candidate

        m = load_candidate(self.paths, candidate)
        name, version = m.run.mlflow_model_name, m.run.mlflow_model_version
        detail: dict[str, Any] = {"model": name, "alias": self.cfg.alias, "version": version}
        if releases.current_release(self.paths, self.case) != release_id:
            store.set_alias_state(op_id, "skipped", {**detail, "why": "superseded by a later release"})
            return "skipped"
        if self.registry is None or not name or version is None:
            store.set_alias_state(op_id, "skipped", {**detail, "why": "no registry or no numeric version"})
            return "skipped"
        try:
            self._set_alias(name, int(version))
        except Exception as exc:  # noqa: BLE001 - the route and the record stay as they are
            store.set_alias_state(op_id, "failed", {**detail, "error": type(exc).__name__})
            return "failed"
        store.set_alias_state(op_id, "done", detail)
        return "done"

    def _prune(self, store: ReleaseStore) -> None:
        with suppress(Exception):  # housekeeping only
            keep = float(deployment_contract(self.paths, self.case).keep_previous_release_hours) * 3600.0
            store.prune_route_requests(self.case, older_than_s=keep)

    def _follow_up(
        self,
        store: ReleaseStore,
        op: Operation,
        *,
        old_generation: int,
        new_generation: int,
        old_upstream: str,
        t0: float | None = None,
    ) -> ReleaseResult:
        """After an operation ended at its commit point: confirm, drain, alias (no operation lock)."""
        confirmed = self._confirm(new_generation)
        note: dict[str, Any] = {"router_confirmed": confirmed is not None, "router_confirmed_s": confirmed}
        if t0 is not None:
            if confirmed is not None:
                note["recovery_s"] = round(time.monotonic() - t0, 4)
            else:
                note["recovery_s"] = None
                note["recovery_unconfirmed"] = self._unconfirmed(new_generation)
        store.annotate(op.op_id, note)
        drained = self._drain(old_generation, new_generation, old_upstream)
        alias = self._follow_alias(store, op.op_id, op.to_release, op.candidate)
        store.annotate(op.op_id, {"drain": drained, "alias": alias})
        self._prune(store)
        done = store.operation(op.op_id)
        assert done is not None
        return _result(done)

    def _retained(self, rec: releases.ReleaseRecord, upstream: str) -> list[RetainedRelease]:
        if self._serves(upstream, rec.candidate):
            return [RetainedRelease(release_id=rec.release_id, candidate=rec.candidate, upstream=upstream)]
        return []

    def _publish_converging(
        self,
        *,
        release_id: str,
        candidate: str,
        upstream: str,
        retained: Sequence[RetainedRelease],
        attempts: int = 5,
    ) -> RouteDoc:
        """Publish a route to this release on top of whatever generation is current (a recovery
        write: retried on a concurrent write, never rewriting a generation)."""
        last: Exception | None = None
        for _ in range(attempts):
            cur = self._route()
            try:
                return publish_route(
                    self.paths,
                    case=self.case,
                    generation=0 if cur is None else cur.generation + 1,
                    release_id=release_id,
                    candidate=candidate,
                    upstream=upstream,
                    expected_generation=None if cur is None else cur.generation,
                    retained=retained,
                )
            except RouteConflict as exc:
                last = exc
        raise RouteError(f"route {self.case} could not be republished: {last}")

    def _busy(self, store: ReleaseStore) -> Operation | None:
        active = store.active(self.case)
        return active if active is not None and active.owner_alive() else None

    # ------------------------------------------------------------------ deploy

    def deploy(
        self,
        candidate: str,
        permit_id: str,
        *,
        shadow_records: Sequence[Mapping[str, Any]],
        shadow_policy: ShadowPolicy | None = None,
        expected_generation: int | None = None,
    ) -> ReleaseResult:
        """Deploy `candidate` to the free slot under `permit_id` (see the module docstring).
        Raises ReleaseRefused (nothing started) or ReleaseBusy (another operation is active);
        otherwise returns the operation's final state (`completed`, `aborted`, `rolled_back`)."""
        from mlops_factory.approval.permits import check_permit

        with running(self.token), ReleaseStore(self.paths) as store:
            self._reconcile(store)
            busy = self._busy(store)
            if busy is not None:
                raise ReleaseBusy(f"{self.case} has an active release operation: {busy.kind} {busy.op_id}")
            cur = releases.current_record(self.paths, self.case)
            route = self._route()
            reasons: list[str] = []
            if cur is None:
                reasons.append(
                    f"{self.case} has no recorded release: the first release is served by the supervisor"
                )
            elif route is None or route.release_id != cur.release_id:
                reasons.append("the route does not name the recorded release; run reconcile first")
            if (
                route is not None
                and expected_generation is not None
                and route.generation != expected_generation
            ):
                reasons.append(
                    f"the route is at generation {route.generation}, not the expected {expected_generation}"
                )
            if cur is not None and cur.candidate == candidate:
                reasons.append(f"candidate {candidate} is already the current release {cur.release_id}")
            if store.kill_switch():
                reasons.append("the kill switch is active (factory stop): no deploy starts")
            open_ab = self._open_experiment()
            if open_ab is not None:
                reasons.append(self._experiment_blocks(open_ab, "deploy"))
            used = store.permit_use_reason(permit_id)
            if used:
                reasons.append(used)
            if not reasons:
                # the human permit is checked before anything is touched (audited either way)
                chk = check_permit(
                    self.paths,
                    permit_id,
                    candidate=candidate,
                    target=ReleaseTarget(case=self.case),  # ty: ignore[invalid-argument-type]
                    current_release=None if cur is None else cur.release_id,
                    now=self.clock(),
                )
                if not chk.allowed:
                    reasons.append("permit refused at the deploy check: " + "; ".join(chk.reasons))
            if reasons:
                raise ReleaseRefused(reasons)
            assert cur is not None and route is not None
            policy = shadow_policy or ShadowPolicy.from_contract(deployment_contract(self.paths, self.case))
            op = store.begin(
                case=self.case,
                kind="deploy",
                candidate=candidate,
                to_release=releases.release_id_for(candidate),
                from_release=cur.release_id,
                from_generation=route.generation,
                permit_id=permit_id,
                token=self.token,
                lease_s=self.cfg.lease_s,
                detail={
                    "from_candidate": cur.candidate,
                    "from_upstream": route.upstream,
                    "expected_generation": expected_generation,
                },
            )
            raced = self._open_experiment()
            if raced is not None:  # started between the check and the operation: nothing moved yet
                done = store.advance(
                    op.op_id, self.token, "aborted", reason=self._experiment_blocks(raced, "deploy")
                )
                return _result(done)
            try:
                return self._deploy(store, op, cur, route, shadow_records, policy)
            except Exception as exc:  # noqa: BLE001 - every failure ends in a known route
                return self._fail(store, op.op_id, exc)

    def _free_port(self, store: ReleaseStore, op: Operation, route: RouteDoc, port: int) -> RouteDoc:
        """The target port must be free and no route entry may name it. A retained entry on it is
        removed from the route (a new generation) even when its worker already died, so a key of the
        retained release is never forwarded to the next worker on that port; a retained worker of
        ours there is drained and stopped; anything else on the port is never touched."""
        upstream = upstream_of(port)
        if route.upstream == upstream:
            raise SlotBusy(f"port {port} serves the current route")
        beat = self._beat(store, op.op_id)
        slot = self._slot(port)
        if slot is not None:
            deadline = time.monotonic() + self.cfg.drain_timeout_s
            while (n := self._in_flight(slot.upstream)) and time.monotonic() < deadline:
                beat()
                time.sleep(0.05)
            if n:
                raise SlotBusy(f"the retained worker on port {port} still has {n} request(s) in flight")
        if any(r.upstream == upstream for r in route.retained):
            route = publish_route(
                self.paths,
                case=self.case,
                generation=route.generation + 1,
                release_id=route.release_id,
                candidate=route.candidate,
                upstream=route.upstream,
                expected_generation=route.generation,
                retained=[r for r in route.retained if r.upstream != upstream],
            )
            store.advance(
                op.op_id,
                self.token,
                "started",
                from_generation=route.generation,
                detail={
                    "retired_retained": upstream,
                    "retired_worker_alive": slot is not None,
                    "from_generation": route.generation,
                },
            )
        if slot is not None:
            started_by = getattr(slot, "started_by", None)  # S08: also the supervisor's own worker
            end = self._stop(port)
            store.advance(
                op.op_id,
                self.token,
                "started",
                detail={"stopped_retained_slot": port, "end": end, "slot_started_by": started_by},
            )
        return route

    def _deploy(
        self,
        store: ReleaseStore,
        op: Operation,
        cur: releases.ReleaseRecord,
        route: RouteDoc,
        records: Sequence[Mapping[str, Any]],
        policy: ShadowPolicy,
    ) -> ReleaseResult:
        from mlops_factory.approval.permits import check_permit
        from mlops_factory.lineage.freeze import load_candidate

        t, candidate, op_id = self.token, op.candidate, op.op_id
        assert op.permit_id is not None
        beat = self._beat(store, op_id)
        blue_port = self._port_of(route.upstream)
        port = self.cfg.ports[0] if blue_port == self.cfg.ports[1] else self.cfg.ports[1]
        route = self._free_port(store, op, route, port)
        store.advance(
            op_id, t, "started", port=port, upstream=upstream_of(port), detail={"slot": self.slot_name(port)}
        )
        slot = self.launcher.start(self.case, candidate, port)
        self._slots[port] = slot
        ready = wait_ready(slot, case=self.case, timeout_s=self.cfg.ready_timeout_s, beat=beat)
        seen = self._route()
        store.advance(
            op_id,
            t,
            "green_ready",
            detail={
                "warmup_s": ready.get("warmup_s"),
                "max_batch": ready.get("max_batch"),
                "route_generation_seen": None if seen is None else seen.generation,
            },
        )

        current_m, green_m = load_candidate(self.paths, cur.candidate), load_candidate(self.paths, candidate)
        problems = compatibility_problems(current_m, green_m, ready, candidate)
        if problems:
            raise Incompatible("; ".join(problems))
        store.advance(
            op_id,
            t,
            "checked",
            detail={
                "input_schema": green_m.input_schema,
                "output_schema": green_m.output_schema,
                "preprocess": preprocess_digest(green_m),
                "config": config_digest(green_m),
            },
        )

        report = shadow(
            self.shadow_source,
            cur.candidate,
            candidate,
            records,
            max_batch=int(ready.get("max_batch") or 64),
            policy=policy,
            beat=beat,
        )
        if not report.passed:
            raise ShadowFailed("shadow check failed: " + "; ".join(report.problems), report)
        seen = self._route()
        store.advance(
            op_id,
            t,
            "shadowed",
            detail={
                "shadow": report.as_dict(),
                "route_generation_seen": None if seen is None else seen.generation,
            },
        )

        chk = check_permit(
            self.paths,
            op.permit_id,
            candidate=candidate,
            target=ReleaseTarget(case=self.case),  # ty: ignore[invalid-argument-type]
            current_release=releases.current_release(self.paths, self.case),
            now=self.clock(),
        )
        if not chk.allowed or chk.permit is None or chk.permit_digest is None:
            raise PermitRejected("permit refused at the deploy check: " + "; ".join(chk.reasons))
        store.advance(
            op_id,
            t,
            "admitted",
            permit_digest=chk.permit_digest,
            detail={"evaluation_report": chk.permit.evaluation_report, "permit_digest": chk.permit_digest},
        )
        crash_point(CRASH_BEFORE_SWITCH)

        now_route = self._route()
        if now_route is None or now_route.generation != route.generation:
            have = None if now_route is None else now_route.generation
            raise RouteConflict(
                f"the route moved to generation {have} during the checks (expected {route.generation})"
            )
        to_gen = route.generation + 1
        store.use_permit(
            op_id,
            t,
            permit_id=op.permit_id,
            candidate=candidate,
            release_id=op.to_release,
            to_generation=to_gen,
            detail={"to_generation": to_gen},
        )
        retained = self._retained(cur, route.upstream)
        doc = publish_route(
            self.paths,
            case=self.case,
            generation=to_gen,
            release_id=op.to_release,
            candidate=candidate,
            upstream=slot.upstream,
            expected_generation=route.generation,
            retained=retained,
        )
        store.advance(
            op_id,
            t,
            "routed",
            detail={
                "generation": doc.generation,
                "retained": [r.release_id for r in retained],
                "routed_epoch": time.time(),
            },
        )
        crash_point(CRASH_AFTER_ROUTE)

        rec = releases.record_release(
            self.paths,
            case=self.case,
            candidate=candidate,
            expected_current=cur.release_id,
            recorded_by=ACTOR_DEPLOY,
            permit_id=op.permit_id,
            permit_digest=chk.permit_digest,
            route_generation=to_gen,
            evaluation_report=chk.permit.evaluation_report,
        )
        manifest = self._manifest(rec, green_m, port)
        store.advance(
            op_id,
            t,
            "recorded",
            detail={"release_manifest": manifest, "recorded_at": rec.recorded_at.isoformat()},
        )
        crash_point(CRASH_AFTER_RECORD)
        done = store.advance(op_id, t, "completed")  # ends at the commit point: nothing below blocks
        return self._follow_up(
            store, done, old_generation=route.generation, new_generation=to_gen, old_upstream=route.upstream
        )

    def _fail(self, store: ReleaseStore, op_id: str, exc: Exception) -> ReleaseResult:
        """End a failed operation in a known route (see the module docstring). If that fails too,
        the lease is released at once so the next reconcile - in any process - takes it over."""
        reason = _clip(f"{type(exc).__name__}: {exc}")
        detail: dict[str, Any] = {}
        if isinstance(exc, ShadowFailed):
            detail["shadow"] = exc.report.as_dict()
        try:
            op = store.operation(op_id)
            assert op is not None
            return self._finish(store, op, reason, detail)
        except Exception as again:  # noqa: BLE001 - never left abandoned under a live lease
            why = _clip(f"not finished: {type(again).__name__}: {again}")
            with suppress(Exception):
                store.release_lease(op_id, self.token, f"{reason}; {why}")
            left = None
            with suppress(Exception):
                left = store.operation(op_id)
            return ReleaseResult(
                op_id=op_id,
                kind=left.kind if left else "unknown",
                state=left.state if left else "unknown",
                release_id=left.to_release if left else None,
                route_generation=left.to_generation if left else None,
                reasons=(reason, why + "; the lease was released: reconcile takes the operation over"),
                detail=left.detail if left else {},
            )

    def _finish(
        self, store: ReleaseStore, op: Operation, reason: str, detail: dict[str, Any]
    ) -> ReleaseResult:
        """Finish an operation that did not complete, by the rule: the route converges to the
        newest release record."""
        t = self.token
        rec = releases.current_record(self.paths, self.case)
        route = self._route()
        recorded = rec is not None and rec.release_id == op.to_release
        if op.kind == "deploy" and not recorded:
            switched = (
                route is not None
                and op.to_generation is not None
                and route.generation >= op.to_generation
                and route.release_id == op.to_release
            )
            if switched and rec is not None and route is not None:
                back = self._converge(store, rec, route, retain_old=False)
                drained = self._drain(
                    route.generation, back.generation, route.upstream, self._beat(store, op.op_id)
                )
                self._stop(op.port, keep_upstreams=[back.upstream, *(r.upstream for r in back.retained)])
                done = store.advance(
                    op.op_id,
                    t,
                    "rolled_back",
                    reason=reason,
                    detail={**detail, "route_back_to": back.generation, "drain": drained},
                )
                return _result(done)
            self._stop(op.port, keep_upstreams=[] if route is None else [route.upstream])
            done = store.advance(op.op_id, t, "aborted", reason=reason, detail=detail)
            return _result(done)
        if op.kind == "rollback" and not recorded:
            keep = [] if route is None else [route.upstream, *(r.upstream for r in route.retained)]
            if op.detail.get("cold_start"):
                self._stop(op.port, keep_upstreams=keep)
            done = store.advance(op.op_id, t, "aborted", reason=reason, detail=detail)
            return _result(done)
        # recorded (or a reconcile of the recorded release): the release is in force; the route follows
        assert rec is not None
        doc = route
        if route is None or route.release_id != rec.release_id:
            doc = self._converge(store, rec, route)
        done = store.advance(op.op_id, t, "completed", reason=reason, detail=detail)
        if op.kind != "reconcile":
            self._follow_alias(store, op.op_id, op.to_release, op.candidate)
        if doc is not None:
            store.annotate(op.op_id, {"generation": doc.generation})
        finished = store.operation(op.op_id)
        assert finished is not None
        return _result(finished or done)

    # ------------------------------------------------------------------ converge

    def _converge(
        self,
        store: ReleaseStore,
        rec: releases.ReleaseRecord,
        route: RouteDoc | None,
        *,
        retain_old: bool = True,
    ) -> RouteDoc:
        """Republish the route to the worker of the recorded release (retained, a slot this
        launcher runs, else a cold start on a port the route does not use). The release the route
        named is retained if it is a recorded one (`retain_old`) and its worker still answers.
        Called only by the owner of an active operation (the operation lock)."""
        if route is not None and route.release_id == rec.release_id:
            return route
        upstream: str | None = None
        if route is not None:
            kept = route.retained_release(rec.release_id)
            if kept is not None and self._serves(kept.upstream, rec.candidate):
                upstream = kept.upstream
        if upstream is None:
            for port in self.cfg.ports:
                slot = self._slot(port)
                if (
                    slot is not None
                    and slot.candidate == rec.candidate
                    and self._serves(slot.upstream, rec.candidate)
                ):
                    upstream = slot.upstream
                    break
        if upstream is None:
            busy = set() if route is None else {self._port_of(route.upstream)}
            port = next(p for p in self.cfg.ports if p not in busy)
            self._stop(port, keep_upstreams=[] if route is None else [route.upstream])
            slot = self.launcher.start(self.case, rec.candidate, port)
            self._slots[port] = slot
            wait_ready(slot, case=self.case, timeout_s=self.cfg.ready_timeout_s)
            upstream = slot.upstream
        retained: list[RetainedRelease] = []
        if (
            retain_old
            and route is not None
            and route.upstream != upstream
            and self._serves(route.upstream, route.candidate)
        ):
            retained = [
                RetainedRelease(
                    release_id=route.release_id, candidate=route.candidate, upstream=route.upstream
                )
            ]
        return self._publish_converging(
            release_id=rec.release_id, candidate=rec.candidate, upstream=upstream, retained=retained
        )

    def reconcile(self) -> list[ReleaseResult]:
        """Finish abandoned operations and make the route name the recorded release. A result with
        state `busy` means another live operation owns the case (nothing was changed)."""
        with running(self.token), ReleaseStore(self.paths) as store:
            return self._reconcile(store)

    def _reconcile(self, store: ReleaseStore) -> list[ReleaseResult]:
        out: list[ReleaseResult] = []
        active = store.active(self.case)
        if active is not None:
            if active.owner_alive():
                out.append(
                    ReleaseResult(
                        active.op_id,
                        active.kind,
                        "busy",
                        active.to_release,
                        active.to_generation,
                        (
                            f"{active.kind} {active.op_id} is in progress ({active.state});"
                            " nothing was changed",
                        ),
                    )
                )
                return out
            mine = store.take_over(active, self.token, self.cfg.lease_s)
            if mine is not None:
                try:
                    out.append(
                        self._finish(
                            store, mine, "taken over after its controller stopped", {"recovered": True}
                        )
                    )
                except Exception as exc:  # noqa: BLE001 - released for the next attempt
                    out.append(self._fail(store, mine.op_id, exc))
                    return out
        rec = releases.current_record(self.paths, self.case)
        route = self._route()
        if rec is not None and route is not None and route.release_id != rec.release_id:
            # the route follows the record under an operation of its own: never over a live operation
            try:
                op = store.begin(
                    case=self.case,
                    kind="reconcile",
                    candidate=rec.candidate,
                    to_release=rec.release_id,
                    from_release=route.release_id,
                    from_generation=route.generation,
                    permit_id=None,
                    token=self.token,
                    lease_s=self.cfg.lease_s,
                    detail={"why": "the route named another release than the record"},
                )
            except ReleaseBusy as exc:
                out.append(ReleaseResult(None, "reconcile", "busy", rec.release_id, None, (str(exc),)))
                return out
            try:
                out.append(self._finish(store, op, "the route followed the record", {}))
            except Exception as exc:  # noqa: BLE001
                out.append(self._fail(store, op.op_id, exc))
                return out
        ops = [o for o in store.operations(self.case) if o.kind in ("deploy", "rollback")]
        last = next((o for o in reversed(ops) if o.state == "completed"), None)
        stale = (
            last is not None
            and rec is not None
            and last.to_release == rec.release_id
            and (last.alias_state in ("failed", "pending") or not self._alias_matches(rec.candidate))
        )
        if stale and last is not None:
            self._follow_alias(store, last.op_id, last.to_release, last.candidate)
        self._prune(store)
        return out

    def _alias_matches(self, candidate: str) -> bool:
        """The Registry alias names the model version of `candidate` (True without a registry: there
        is nothing to repair). A late write of an abandoned alias call is caught here."""
        if self.registry is None:
            return True
        from mlops_factory.lineage.freeze import load_candidate

        m = load_candidate(self.paths, candidate)
        if not m.run.mlflow_model_name or m.run.mlflow_model_version is None:
            return True
        try:
            found = self.registry.resolve_alias(m.run.mlflow_model_name, self.cfg.alias)
            return int(found.version) == m.run.mlflow_model_version
        except Exception:  # noqa: BLE001 - unknown alias, registry down: try to set it
            return False

    # ------------------------------------------------------------------ rollback

    def rollback(
        self, *, reason: str, expected_generation: int | None = None, stop_experiment: bool = False
    ) -> ReleaseResult:
        """Back to the release the current one replaced (see the module docstring). While an A/B
        experiment of the case is open it is refused, unless `stop_experiment` (the guard's
        pre-authorised emergency rollback): then the experiment is stopped first as `emergency`."""
        from mlops_factory.approval.permits import PermitStore
        from mlops_factory.lineage.freeze import verify_candidate

        t0 = time.monotonic()
        open_ab = self._open_experiment()
        if open_ab is not None:
            if not stop_experiment:
                raise ReleaseRefused([self._experiment_blocks(open_ab, "rollback")])
            self.stop_experiment(reason=f"emergency rollback: {reason}", emergency=True)
        with running(self.token), ReleaseStore(self.paths) as store:
            self._wait_turn(store)
            cur = releases.current_record(self.paths, self.case)
            route = self._route()
            reasons: list[str] = []
            target: releases.ReleaseRecord | None = None
            if cur is None or route is None:
                reasons.append(f"{self.case} has no recorded release and route to roll back")
            elif cur.recorded_by != ACTOR_DEPLOY or cur.previous_release is None:
                reasons.append(
                    f"the current release {cur.release_id} was not deployed by the release controller "
                    "(a first release or a rollback): there is no release to roll back to"
                )
            else:
                target = next(
                    (
                        r
                        for r in reversed(releases.history(self.paths, self.case))
                        if r.release_id == cur.previous_release
                    ),
                    None,
                )
                if target is None:
                    reasons.append(f"the release {cur.previous_release} has no record")
            if (
                route is not None
                and expected_generation is not None
                and route.generation != expected_generation
            ):
                reasons.append(
                    f"the route is at generation {route.generation}, not the expected {expected_generation}"
                )
            if target is not None:
                permits = PermitStore.open(self.paths)
                try:
                    if permits.is_revoked(target.permit_id):
                        reasons.append(
                            f"the permit {target.permit_id} of {target.release_id} was revoked: "
                            "a human decides what serves now (the current release is kept)"
                        )
                finally:
                    permits.close()
                checked = verify_candidate(self.paths, target.candidate)
                if not checked.ok:
                    reasons.append(
                        "the rollback target's bundle failed verification: " + "; ".join(checked.problems[:3])
                    )
            if reasons:
                raise ReleaseRefused(reasons)
            assert cur is not None and route is not None and target is not None
            op = store.begin(
                case=self.case,
                kind="rollback",
                candidate=target.candidate,
                to_release=target.release_id,
                from_release=cur.release_id,
                from_generation=route.generation,
                permit_id=target.permit_id,
                token=self.token,
                lease_s=self.cfg.lease_s,
                detail={
                    "reason": _clip(reason),
                    "from_candidate": cur.candidate,
                    "from_upstream": route.upstream,
                },
            )
            raced = self._open_experiment()
            if raced is not None:  # an experiment started meanwhile: nothing moved yet
                done = store.advance(
                    op.op_id, self.token, "aborted", reason=self._experiment_blocks(raced, "rollback")
                )
                return _result(done)
            try:
                return self._rollback(store, op, cur, route, target, t0)
            except Exception as exc:  # noqa: BLE001 - every failure ends in a known route
                return self._fail(store, op.op_id, exc)

    def _wait_turn(self, store: ReleaseStore) -> None:
        """Before a rollback (the pre-authorised way back to a known release, never lost to a
        supervisor start): an operation the supervisor holds while it serves the recorded release
        is waited for (bounded by `supervisor_wait_s`; it renews its lease, so a dead supervisor's
        hold is taken over after the lease); any other live operation refuses at once
        (`ReleaseBusy`: deploys and rollbacks are never interleaved)."""
        deadline = time.monotonic() + self.cfg.supervisor_wait_s
        while True:
            self._reconcile(store)
            busy = self._busy(store)
            if busy is None:
                return
            if not held_by_supervisor(busy) or time.monotonic() > deadline:
                raise ReleaseBusy(f"{self.case} has an active release operation: {busy.kind} {busy.op_id}")
            time.sleep(0.2)

    def _rollback(
        self,
        store: ReleaseStore,
        op: Operation,
        cur: releases.ReleaseRecord,
        route: RouteDoc,
        target: releases.ReleaseRecord,
        t0: float,
    ) -> ReleaseResult:
        from mlops_factory.lineage.freeze import load_candidate

        t, op_id = self.token, op.op_id
        beat = self._beat(store, op_id)
        upstream: str | None = None
        kept = route.retained_release(target.release_id)
        if kept is not None and self._serves(kept.upstream, target.candidate):
            upstream = kept.upstream
        cold = False
        if upstream is None:
            for port in self.cfg.ports:
                slot = self._slot(port)
                if (
                    slot is not None
                    and slot.candidate == target.candidate
                    and self._serves(slot.upstream, target.candidate)
                ):
                    upstream = slot.upstream
        if upstream is None:
            cold = True
            busy = self._port_of(route.upstream)
            port = next(p for p in self.cfg.ports if p != busy)
            store.advance(
                op_id, t, "started", port=port, upstream=upstream_of(port), detail={"cold_start": True}
            )
            self._stop(port, keep_upstreams=[route.upstream])
            slot = self.launcher.start(self.case, target.candidate, port)
            self._slots[port] = slot
            wait_ready(slot, case=self.case, timeout_s=self.cfg.ready_timeout_s, beat=beat)
            upstream = slot.upstream
        port = self._port_of(upstream)
        store.advance(
            op_id,
            t,
            "green_ready",
            port=port,
            upstream=upstream,
            detail={"cold_start": cold, "ready_s": round(time.monotonic() - t0, 4)},
        )
        to_gen = route.generation + 1
        store.advance(op_id, t, "switching", to_generation=to_gen)
        rec = releases.record_release(
            self.paths,
            case=self.case,
            candidate=target.candidate,
            expected_current=cur.release_id,
            recorded_by=ACTOR_ROLLBACK,
            permit_id=target.permit_id,
            permit_digest=target.permit_digest,
            route_generation=to_gen,
            evaluation_report=target.evaluation_report,
        )
        manifest = self._manifest(rec, load_candidate(self.paths, target.candidate), port)
        store.advance(op_id, t, "recorded", detail={"release_manifest": manifest})
        crash_point(CRASH_ROLLBACK_AFTER_RECORD)
        retained = self._retained(cur, route.upstream)
        doc = self._publish_converging(
            release_id=target.release_id, candidate=target.candidate, upstream=upstream, retained=retained
        )
        store.advance(
            op_id,
            t,
            "routed",
            detail={"generation": doc.generation, "routed_s": round(time.monotonic() - t0, 4)},
        )
        done = store.advance(op_id, t, "completed")  # nothing below blocks another operation
        return self._follow_up(
            store,
            done,
            old_generation=route.generation,
            new_generation=doc.generation,
            old_upstream=route.upstream,
            t0=t0,
        )

    # ------------------------------------------------------------------ A/B experiments (S09)

    def _open_experiment(self) -> Any:
        """The case's open A/B binding (`abtest.online.Binding`), or None."""
        from mlops_factory.abtest import online
        from mlops_factory.control.db import connect, migrate

        conn = connect(self.paths.control_db)
        try:
            migrate(conn)
            return online.open_binding(conn, self.case)
        finally:
            conn.close()

    def _permit_admitted_experiment(self, permit_id: str) -> bool:
        from mlops_factory.abtest import online
        from mlops_factory.control.db import connect

        conn = connect(self.paths.control_db)
        try:
            return online.permit_admitted_experiment(conn, permit_id)
        finally:
            conn.close()

    def _experiment_blocks(self, b: Any, what: str) -> str:
        return (
            f"the A/B experiment {b.experiment_id} (plan {b.plan_digest}) is open for {self.case}: "
            f"no {what} while it runs; stop it first (factory abtest online-stop), or roll back through "
            "the guard (the pre-authorised emergency stop)"
        )

    def _confirm_experiment(self, generation: int, running: str | None) -> float | None:
        """Seconds until the router reports experiment document `generation` and the running binding of
        plan `running` (None: no binding) - None without a router or on timeout."""
        if self.cfg.router_url is None:
            return None
        t0 = time.monotonic()
        deadline = t0 + self.cfg.confirm_timeout_s
        while time.monotonic() < deadline:
            status, body = get_json(self.cfg.router_url + "/routez")
            exp = (body.get("experiment") or {}) if isinstance(body, dict) else {}
            doc = exp.get("document") if isinstance(exp, dict) else None
            if (
                status == 200
                and isinstance(doc, dict)
                and int(doc.get("generation", -1)) >= generation
                and exp.get("running_plan") == running
            ):
                return round(time.monotonic() - t0, 4)
            time.sleep(0.02)
        return None

    def start_experiment(
        self,
        plan_digest: str,
        permit_id: str,
        *,
        shadow_records: Sequence[Mapping[str, Any]],
        shadow_policy: ShadowPolicy | None = None,
    ) -> ReleaseResult:
        """Start the online A/B experiment of a registered S06 plan (see the module docstring). Raises
        ReleaseRefused (nothing started) or ReleaseBusy; otherwise the operation's final state
        (`completed`, or `aborted` with the treatment's worker stopped and no experiment running).
        `shadow_records` go through both releases' Predictors before live traffic (the deploy's check)."""
        from mlops_factory.abtest.store import ABError, ABStore
        from mlops_factory.approval.permits import check_permit

        with running(self.token), ReleaseStore(self.paths) as store:
            self._reconcile(store)
            busy = self._busy(store)
            if busy is not None:
                raise ReleaseBusy(f"{self.case} has an active release operation: {busy.kind} {busy.op_id}")
            cur = releases.current_record(self.paths, self.case)
            route = self._route()
            reasons: list[str] = []
            plan = None
            found = None
            try:
                with ABStore.for_paths(self.paths) as ab:
                    found = ab.plan(plan_digest)
                    started = ab.run_info(plan_digest).started_at is not None
                    now = ab.now()
            except ABError as exc:
                why = f"({type(exc).__name__}: {exc})"
                if found is None:
                    reasons.append(f"no fixed plan {plan_digest} is registered {why}")
                else:  # the plan exists, its run or the store's clock (e.g. a ClockError) could not be read
                    reasons.append(
                        f"the plan {plan_digest}'s run or the store's clock could not be read {why}"
                    )
            else:
                plan = found
                if plan.case != self.case:
                    reasons.append(f"the plan is for {plan.case}, not {self.case}")
                if plan.evidence != "online":
                    reasons.append("the plan is not an online plan (evidence must be online)")
                if plan.pending():
                    reasons.append(
                        "plan values are still pending (a human decides): " + ", ".join(plan.pending())
                    )
                if started:
                    reasons.append("this plan was already started (a changed plan is a new version)")
                if not plan.starts_at <= now < plan.ends_at:
                    reasons.append("now is outside the plan's period [starts_at, ends_at)")
                if plan.control.candidate is None or plan.treatment.candidate is None:
                    reasons.append("the plan's arms do not name their candidates")
                elif plan.control.candidate == plan.treatment.candidate:
                    reasons.append("the treatment is the control's candidate")
            if cur is None or route is None or route.release_id != cur.release_id:
                reasons.append(f"{self.case} has no recorded release named by its route")
            elif plan is not None and plan.control.candidate != cur.candidate:
                reasons.append(f"the plan's control arm is not the current release {cur.release_id}")
            if store.kill_switch():
                reasons.append("the kill switch is active (factory stop): no experiment starts")
            open_ab = self._open_experiment()
            if open_ab is not None:
                reasons.append(f"the experiment {open_ab.experiment_id} of {self.case} was not stopped")
            if route is not None and cur is not None and not self._serves(route.upstream, cur.candidate):
                reasons.append(f"the control's worker ({route.upstream}) is not ready for {cur.candidate}")
            treatment = None if plan is None else plan.treatment.candidate
            if not reasons and treatment is not None and cur is not None:
                used = store.permit_use_reason(permit_id)
                if used:
                    reasons.append(used)
                if self._permit_admitted_experiment(permit_id):
                    reasons.append(
                        f"permit {permit_id} already admitted an online experiment (one per permit)"
                    )
                chk = check_permit(
                    self.paths,
                    permit_id,
                    candidate=treatment,
                    target=ReleaseTarget(case=self.case),  # ty: ignore[invalid-argument-type]
                    current_release=cur.release_id,
                    now=self.clock(),
                )
                if not chk.allowed:
                    reasons.append("permit refused for the treatment: " + "; ".join(chk.reasons))
            if reasons:
                raise ReleaseRefused(reasons)
            assert plan is not None and treatment is not None and cur is not None and route is not None
            policy = shadow_policy or ShadowPolicy.from_contract(deployment_contract(self.paths, self.case))
            op = store.begin(
                case=self.case,
                kind="reconcile",
                candidate=cur.candidate,
                to_release=cur.release_id,
                from_release=cur.release_id,
                from_generation=route.generation,
                permit_id=None,
                token=self.token,
                lease_s=self.cfg.lease_s,
                detail={
                    "by": "abtest",
                    "action": "start_experiment",
                    "experiment_id": plan.experiment_id,
                    "plan_digest": plan_digest,
                    "treatment": treatment,
                    "permit_id": permit_id,
                },
            )
            activated: list[bool] = []
            try:
                return self._start_experiment(
                    store, op, plan, plan_digest, cur, route, permit_id, activated, shadow_records, policy
                )
            except Exception as exc:  # noqa: BLE001 - every failure ends with no experiment running
                return self._abort_experiment(store, op, exc, activated)

    def _start_experiment(
        self,
        store: ReleaseStore,
        op: Operation,
        plan: Any,
        digest: str,
        cur: releases.ReleaseRecord,
        route: RouteDoc,
        permit_id: str,
        activated: list[bool],
        records: Sequence[Mapping[str, Any]],
        policy: ShadowPolicy,
    ) -> ReleaseResult:
        from mlops_factory.abtest import online
        from mlops_factory.approval.permits import check_permit
        from mlops_factory.lineage.freeze import load_candidate

        t, op_id, treatment = self.token, op.op_id, plan.treatment.candidate
        beat = self._beat(store, op_id)
        used = self._port_of(route.upstream)
        port = self.cfg.ports[0] if used == self.cfg.ports[1] else self.cfg.ports[1]
        route = self._free_port(store, op, route, port)
        store.advance(
            op_id, t, "started", port=port, upstream=upstream_of(port), detail={"slot": self.slot_name(port)}
        )
        slot = self.launcher.start(self.case, treatment, port)
        self._slots[port] = slot
        ready = wait_ready(slot, case=self.case, timeout_s=self.cfg.ready_timeout_s, beat=beat)
        store.advance(op_id, t, "green_ready", detail={"warmup_s": ready.get("warmup_s")})
        problems = compatibility_problems(
            load_candidate(self.paths, cur.candidate), load_candidate(self.paths, treatment), ready, treatment
        )
        if problems:
            raise Incompatible("; ".join(problems))
        if not self._serves(route.upstream, cur.candidate):
            raise GreenUnhealthy(f"the control's worker is not ready for {cur.candidate}")
        store.advance(op_id, t, "checked", detail={"control_ready": True, "treatment_ready": True})
        report = shadow(
            self.shadow_source,
            cur.candidate,
            treatment,
            records,
            max_batch=int(ready.get("max_batch") or 64),
            policy=policy,
            beat=beat,
        )
        if not report.passed:
            raise ShadowFailed("shadow check failed: " + "; ".join(report.problems), report)
        store.advance(op_id, t, "shadowed", detail={"shadow": report.as_dict()})
        chk = check_permit(
            self.paths,
            permit_id,
            candidate=treatment,
            target=ReleaseTarget(case=self.case),  # ty: ignore[invalid-argument-type]
            current_release=releases.current_release(self.paths, self.case),
            now=self.clock(),
        )
        if not chk.allowed or chk.permit_digest is None:
            raise PermitRejected("permit refused for the treatment: " + "; ".join(chk.reasons))
        now_route = self._route()
        if now_route is None or now_route.generation != route.generation:
            raise RouteConflict("the route moved during the experiment's start")
        doc = online.activate(
            self.paths,
            plan=plan,
            digest=digest,
            control=online.ArmBinding(
                arm=plan.control.name,
                role="control",
                release_id=cur.release_id,
                candidate=cur.candidate,
                upstream=route.upstream,
            ),
            treatment=online.ArmBinding(
                arm=plan.treatment.name,
                role="treatment",
                release_id=releases.release_id_for(treatment),
                candidate=treatment,
                upstream=slot.upstream,
            ),
            route_generation=route.generation,
            permit_id=permit_id,
            permit_digest=chk.permit_digest,
        )
        activated.append(True)
        store.advance(
            op_id,
            t,
            "recorded",
            detail={"experiment_generation": doc.generation, "permit_digest": chk.permit_digest},
        )
        confirmed = self._confirm_experiment(doc.generation, digest)
        done = store.advance(
            op_id,
            t,
            "completed",
            detail={"router_confirmed": confirmed is not None, "router_confirmed_s": confirmed},
        )
        return _result(done)

    def _abort_experiment(
        self, store: ReleaseStore, op: Operation, exc: Exception, activated: list[bool]
    ) -> ReleaseResult:
        """A start that failed ends with no experiment: a written binding is stopped (`start_failed`),
        the treatment's worker is stopped, the operation is `aborted` (the route was never moved)."""
        from mlops_factory.abtest import online

        reason = _clip(f"{type(exc).__name__}: {exc}")
        detail: dict[str, Any] = {}
        try:
            if activated:
                online.deactivate(self.paths, self.case, kind="start_failed", reason=reason)
                detail["experiment"] = "start_failed"
            op_now = store.operation(op.op_id)
            route = self._route()
            port = None if op_now is None else op_now.port
            detail["treatment_worker"] = self._stop(
                port, keep_upstreams=[] if route is None else [route.upstream]
            )
            done = store.advance(op.op_id, self.token, "aborted", reason=reason, detail=detail)
            return _result(done)
        except Exception as again:  # never left abandoned under a live lease
            with suppress(Exception):
                store.release_lease(op.op_id, self.token, f"{reason}; not finished: {type(again).__name__}")
            raise

    def stop_experiment(self, *, reason: str, emergency: bool = False) -> dict[str, Any]:
        """Stop the case's open A/B experiment (`emergency`: the pre-authorised emergency stop): the S06
        run and the binding end in one transaction, the router's document says `stopped`, the treatment's
        worker is drained (bounded) and stopped. With nothing open, an active document is republished as
        stopped. The route is never touched."""
        from mlops_factory.abtest import online

        out = online.deactivate(
            self.paths, self.case, kind="emergency" if emergency else "stopped", reason=reason
        )
        result: dict[str, Any] = {
            "case": self.case,
            "stopped": None if out.binding is None else out.binding.public(),
            "run_stopped": out.run_stopped,
            "document_generation": None if out.doc is None else out.doc.generation,
        }
        if out.doc is not None:
            result["router_confirmed_s"] = self._confirm_experiment(out.doc.generation, None)
        b = out.binding
        if b is not None:
            t = b.treatment
            route = self._route()
            port = self._port_of(t.upstream)
            if route is None or route.upstream != t.upstream:
                slot = self._slot(port)
                if slot is not None and slot.candidate == t.candidate:
                    deadline = time.monotonic() + (0.0 if emergency else self.cfg.drain_timeout_s)
                    while self._in_flight(slot.upstream) and time.monotonic() < deadline:
                        time.sleep(0.05)
                    result["treatment_worker"] = self._stop(
                        port, keep_upstreams=[] if route is None else [route.upstream]
                    )
        return result

    # ------------------------------------------------------------------ status and guard

    def status(self) -> dict[str, Any]:
        """What is deployed: the recorded release *and* a route naming it. The Registry alias is
        reported next to it and never decides it."""
        from mlops_factory.lineage.freeze import load_candidate

        rec = releases.current_record(self.paths, self.case)
        route = self._route()
        with ReleaseStore(self.paths) as store:
            active = store.active(self.case)
            ops = store.operations(self.case)
        consistent = rec is not None and route is not None and route.release_id == rec.release_id
        deployed: dict[str, Any] | None = None
        if consistent:
            assert rec is not None and route is not None
            deployed = {
                "release_id": rec.release_id,
                "candidate": rec.candidate,
                "route_generation": route.generation,
                "upstream": route.upstream,
                "slot": self.slot_name(self._port_of(route.upstream)),
                "ready": self._serves(route.upstream, rec.candidate),
                "permit_id": rec.permit_id,
                "recorded_by": rec.recorded_by,
            }
        alias: dict[str, Any] | None = None
        if rec is not None:
            m = load_candidate(self.paths, rec.candidate)
            alias = {
                "model": m.run.mlflow_model_name,
                "alias": self.cfg.alias,
                "release_version": m.run.mlflow_model_version,
            }
            if self.registry is not None and m.run.mlflow_model_name:
                try:
                    found = self.registry.resolve_alias(m.run.mlflow_model_name, self.cfg.alias)
                    alias["version"] = int(found.version)
                    alias["matches_release"] = int(found.version) == m.run.mlflow_model_version
                except KeyError:
                    alias["version"] = None
                    alias["matches_release"] = False
                except Exception as exc:  # noqa: BLE001 - the registry is a follow-up, not the source
                    alias["error"] = type(exc).__name__
        return {
            "case": self.case,
            "deployed": deployed,
            "consistent": consistent,
            "route": None if route is None else route.model_dump(mode="json"),
            "release": None if rec is None else rec.model_dump(mode="json"),
            "active_operation": None if active is None else active.public(),
            "last_operation": None if not ops else ops[-1].public(),
            "alias": alias,
            "alias_decides_deploy": False,
        }

    def guard(
        self,
        op_id: str,
        *,
        window_s: float,
        poll_s: float = 0.2,
        judge: Callable[[Mapping[str, Any]], bool | None] | None = None,
        min_requests: int = 1,
    ) -> GuardResult:
        """Watch a completed deploy for `window_s` (only while this call runs): if the new release's
        worker is not ready for its candidate, or the request records say its 5xx rate breaks the
        contract or an answer is not the routed release's (`outcome.SwitchTracker`, read
        incrementally per poll; replays of earlier answers are not counted against it), roll back.
        A rollback refused because the case is busy is retried (S08) until it runs, the release is
        no longer current, or `max(window_s, supervisor_wait_s)` passed (then ReleaseBusy)."""
        from .outcome import SwitchTracker

        with ReleaseStore(self.paths) as store:
            op = store.operation(op_id)
        if op is None or op.kind != "deploy" or op.state != "completed" or op.upstream is None:
            raise ReleaseRefused([f"{op_id} is not a completed deploy"])
        tracker = SwitchTracker(self.paths, self.case, op_id, judge=judge, min_requests=min_requests)
        deadline = time.monotonic() + window_s
        while True:
            if releases.current_release(self.paths, self.case) != op.to_release:
                return GuardResult(False, "the release is no longer current", None, None, tracker.outcome())
            healthy = self._serves(op.upstream, op.candidate)
            out = tracker.update()
            why = None
            if not healthy:
                why = f"the worker of {op.to_release} is not ready for its candidate"
            elif out.verdict == "rollback":
                why = "; ".join(out.reasons)
            if why is not None:
                detected = time.monotonic()
                give_up = detected + max(self.cfg.supervisor_wait_s, deadline - detected)
                while True:  # S08: a busy case delays the rollback, never cancels it
                    try:  # S09: the guard's rollback is the pre-authorised emergency stop of an A/B
                        rb = self.rollback(reason=f"guard: {why}", stop_experiment=True)
                        break
                    except ReleaseBusy:
                        if releases.current_release(self.paths, self.case) != op.to_release:
                            out = tracker.update()
                            return GuardResult(False, "the release is no longer current", None, None, out)
                        if time.monotonic() > give_up:
                            raise
                        time.sleep(max(poll_s, 0.2))
                return GuardResult(True, why, round(time.monotonic() - detected, 4), rb, out)
            if time.monotonic() >= deadline:
                return GuardResult(False, None, None, None, out)
            time.sleep(poll_s)
