"""The local ServingTarget: `release/slots.py` and `runtime/router.py` behind the port (design 19 §3, P08).

The adapter calls today's code unchanged, so a slot it starts and a route it switches are the ones the release
controller (`release.controller`) starts and switches:

- `start` finds the slot with `ProcessLauncher.find` (an owned worker on the slot's port, also one whose
  record is only an intent left by a crash) and otherwise launches one with `ProcessLauncher.start` (slot
  record claimed before the spawn, `python -I -m mlops_factory.serving.worker` in its own session); it then
  waits with `release.checks.wait_ready` until the worker's `/readyz` names the candidate and the case, as the
  controller does before a switch;
- `find` and `ready` read the slot record (`runtime.manifest.read_slot`) and judge its worker as today
  (`slot_process`: pid, start time, token, project, command line), then probe `/readyz` once (`get_json`);
- `stop` stops the worker with `ProcessSlot.stop` / `runtime.manifest.stop_slot` (record marked, graceful then
  forced, record removed; a worker not proven ours is never signalled and its record is left);
- `switch_route` calls `runtime.router.publish_route`, the compare-and-swap on the route generation (a stale
  or non-increasing generation raises `RouteConflict` and writes nothing), and `route` calls `read_route`.

Slot names: Blue and Green are the controller's ports (`ControllerConfig.ports`, 8101 and 8102 by default).
Every upstream is `http://127.0.0.1:<port>` (`slots.upstream_of`); a retained release must name a loopback
upstream too (`router.RetainedRelease` validates it), so the route never leaves loopback.

Two phases per call, as the other local adapters. First the input is checked (the case is one of the six, the
slot is Blue or Green, the release id, candidate, generation and retained releases validate as a route
document): a `ValueError` there is `Refused` and nothing was applied. Then today's code runs; its errors are
mapped: `SlotBusy` (the port is held by something not ours, or another candidate runs there) -> `Refused`;
`SlotFailed` (the worker could not be started or exited at once) and a worker that exits or reports a failed
warm-up before it is ready -> the status `failed` (the slot never becomes ready); `RouteConflict` ->
`StaleVersion`; an unreadable route document (`RouteError`) -> `CorruptData`; a file lock that was not
acquired in time -> `PortTimeout`; an `OSError` -> `PortUnavailable`. A worker that is still not ready when
the time limit ends is `PortTimeout` (it may still become ready: `find` confirms, and a re-sent `start`
launches nothing).

Time limits: each call runs through `BoundedCalls`. `start` and `ready` wait in steps and stop waiting when
the caller gave up; `ready` answers False when its limit ends. Building the adapter imports neither the
launcher nor the router (both are imported at the first call), so the composition root stays light.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from mlops_factory.adapters.local._calls import BoundedCalls, check_timeout
from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.paths import FactoryPaths
from mlops_factory.ports.errors import (
    CorruptData,
    PortError,
    PortTimeout,
    PortUnavailable,
    Refused,
    StaleVersion,
)
from mlops_factory.ports.serving import RetainedRelease, Route, SlotName, SlotSpec, SlotState, SlotStatus

if TYPE_CHECKING:
    from mlops_factory.release.slots import Slot, SlotLauncher
    from mlops_factory.runtime.router import RouteDoc

# the release controller's Blue and Green ports (`release.controller.ControllerConfig.ports`)
DEFAULT_PORTS: Mapping[SlotName, int] = {"blue": 8101, "green": 8102}
READY_POLL_S = 0.1
PROBE_TIMEOUT_S = 2.0  # one `/readyz` probe (as `release.checks.get_json`)


class _Abandoned(Exception):
    """The caller of a waiting call gave up (its time limit passed); the wait ends without an answer."""


def port_error(exc: BaseException) -> PortError | None:
    """The port exception for an exception today's slot or route code raised while it was called (after the
    input check), or None for one that is not a slot, route or store failure (a programming error is not
    converted)."""
    from mlops_factory.release.slots import SlotBusy
    from mlops_factory.runtime.router import RouteConflict, RouteError

    if isinstance(exc, PortError):
        return exc
    if isinstance(exc, SlotBusy):
        return Refused(str(exc))
    if isinstance(exc, RouteConflict):
        return StaleVersion(str(exc))
    if isinstance(exc, RouteError):  # the stored route document cannot be read or validated
        return CorruptData(str(exc))
    if isinstance(exc, TimeoutError):  # a file lock (route or slots) that was not acquired in time
        return PortTimeout(f"{type(exc).__name__}: {exc}")
    if isinstance(exc, OSError):
        return PortUnavailable(f"{type(exc).__name__}: {exc}")
    return None


def refusal(exc: ValueError) -> Refused:
    """The input check refused the request (nothing was applied); a validation error names each field and
    its message (e.g. a retained upstream that is not loopback)."""
    if isinstance(exc, ValidationError):
        return Refused("; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()))
    text = str(exc)
    return Refused(text.splitlines()[0] if text else type(exc).__name__)


def route_of(doc: RouteDoc) -> Route:
    """Today's route document as the port's `Route`."""
    return Route(
        case=doc.case,
        generation=doc.generation,
        release_id=doc.release_id,
        candidate=doc.candidate,
        upstream=doc.upstream,
        retained=tuple(
            RetainedRelease(release_id=r.release_id, candidate=r.candidate, upstream=r.upstream)
            for r in doc.retained
        ),
    )


class LocalServingTarget:
    """The ServingTarget port over today's slots (`ProcessLauncher`, slot records) and route document."""

    def __init__(
        self,
        paths: FactoryPaths,
        *,
        ports: Mapping[SlotName, int] = DEFAULT_PORTS,
        launcher: SlotLauncher | None = None,
        calls: BoundedCalls | None = None,
        ready_poll_s: float = READY_POLL_S,
    ) -> None:
        """`launcher` replaces today's `ProcessLauncher(paths)` (a test runs a stand-in worker program through
        it); the composition root leaves it None."""
        blue, green = int(ports["blue"]), int(ports["green"])
        if blue == green or not all(0 < p < 65536 for p in (blue, green)):
            raise ValueError(f"Blue and Green need two different TCP ports, got {blue} and {green}")
        self.paths = paths
        self.ports: dict[SlotName, int] = {"blue": blue, "green": green}
        self._launcher = launcher
        self._calls = calls or BoundedCalls()
        self._poll_s = ready_poll_s
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        return f"LocalServingTarget({self.paths.root}, ports={self.ports})"

    # ------------------------------------------------------------------ plumbing

    @property
    def launcher(self) -> SlotLauncher:
        """Today's launcher (`ProcessLauncher`), made at the first call."""
        with self._lock:
            if self._launcher is None:
                from mlops_factory.release.slots import ProcessLauncher

                self._launcher = ProcessLauncher(self.paths)
            return self._launcher

    def _port(self, slot: str) -> int:
        if slot not in self.ports:
            raise ValueError(f"slot must be blue or green, got {slot!r}")
        return self.ports[slot]

    @staticmethod
    def _case(case: str) -> None:
        if case not in CASES:
            raise ValueError(f"unknown case {case!r}")

    def _run[T](
        self,
        op: str,
        fn: Callable[[threading.Event], T],
        timeout_s: float,
        *,
        check: Callable[[], None] | None = None,
    ) -> T:
        """Run `check` (the input check: a `ValueError` is `Refused`), then `fn` (its errors mapped by
        `port_error`), both within `timeout_s`."""
        check_timeout(op, timeout_s)

        def call(stop: threading.Event) -> T:
            if check is not None:
                try:
                    check()
                except ValueError as exc:
                    raise refusal(exc) from exc
            try:
                return fn(stop)
            except _Abandoned:
                raise
            except Exception as exc:
                mapped = port_error(exc)
                if mapped is None or mapped is exc:
                    raise
                raise mapped from exc

        return self._calls.run(op, call, timeout_s)

    def _status(self, case: str, slot: SlotName, *, probe_s: float = PROBE_TIMEOUT_S) -> SlotStatus | None:
        """The slot as its record and its worker are now (no wait): None without a record (or after a stop);
        `not_owned` for a worker that cannot be proven ours; `starting` for an intent whose worker is not
        found yet or a worker that is not ready; `ready` when `/readyz` names the candidate and the case;
        `failed` for a recorded worker that is gone or reported a failed warm-up."""
        from mlops_factory.release.checks import get_json
        from mlops_factory.release.slots import upstream_of
        from mlops_factory.runtime.manifest import read_slot, slot_process

        port = self._port(slot)
        record = read_slot(self.paths, case, port)
        if record is None or (record.case, record.port) != (case, port):
            return None
        upstream = upstream_of(port)

        def status(state: SlotState) -> SlotStatus:
            return SlotStatus(
                case=case, slot=slot, candidate=record.candidate, upstream=upstream, state=state
            )

        found = self.launcher.find(case, port)  # owned (an intent left by a crash is completed here)
        if found is None:
            state, _ = slot_process(self.paths, record)
            if state == "starting":
                return status("starting")
            if state in ("foreign", "not_owned", "owned"):  # `owned` here: it changed between the two reads
                return status("not_owned" if state != "owned" else "starting")
            return None if record.stop_requested_at is not None else status("failed")
        code, body = get_json(upstream + "/readyz", timeout_s=probe_s)
        if code == 200 and isinstance(body, dict):
            if body.get("candidate") == record.candidate and body.get("case") == case:
                return status("ready")
            return status("not_owned")  # it answers for another candidate or case: not this slot's worker
        if isinstance(body, dict) and body.get("status") == "failed":
            return status("failed")
        return status("starting")

    def _await_ready(self, spec: SlotSpec, slot: Slot, deadline: float, stop: threading.Event) -> SlotStatus:
        """Wait (today's `wait_ready`) until the launched worker is ready, it ends or fails its warm-up
        (`failed`), or the time limit passes (`PortTimeout`)."""
        from mlops_factory.release.checks import GreenUnhealthy, wait_ready

        def beat() -> None:
            if stop.is_set():
                raise _Abandoned("the caller gave up waiting for the worker")

        try:
            wait_ready(
                slot,
                case=spec.case,
                timeout_s=max(deadline - time.monotonic(), 0.0),
                poll_s=self._poll_s,
                beat=beat,
            )
        except GreenUnhealthy as exc:
            if slot.alive() and time.monotonic() >= deadline:
                raise PortTimeout(f"the worker of {spec.case}/{spec.slot} is not ready yet ({exc})") from exc
            return self._status_of(spec, "failed")
        return self._status_of(spec, "ready")

    def _status_of(self, spec: SlotSpec, state: SlotState) -> SlotStatus:
        from mlops_factory.release.slots import upstream_of

        return SlotStatus(
            case=spec.case,
            slot=spec.slot,
            candidate=spec.candidate,
            upstream=upstream_of(self._port(spec.slot)),
            state=state,
        )

    # ------------------------------------------------------------------ the port

    def start(self, spec: SlotSpec, *, timeout_s: float) -> SlotStatus:
        deadline = time.monotonic() + timeout_s

        def check() -> None:
            self._case(spec.case)
            self._port(spec.slot)

        def call(stop: threading.Event) -> SlotStatus:
            from mlops_factory.release.slots import SlotFailed

            port = self._port(spec.slot)
            while True:
                current = self._status(spec.case, spec.slot)
                if current is None or current.state == "failed":
                    break  # nothing runs there: launch
                if current.state == "not_owned" or current.candidate != spec.candidate:
                    raise Refused(
                        f"slot {spec.case}/{spec.slot} is held by another worker or candidate; "
                        "whatever holds it was not touched"
                    )
                found = self.launcher.find(spec.case, port)
                if current.state == "ready":
                    return current
                if found is not None:  # ours and starting: wait for it, launch nothing
                    return self._await_ready(spec, found, deadline, stop)
                if time.monotonic() >= deadline:  # an intent whose worker is not found yet
                    raise PortTimeout(f"slot {spec.case}/{spec.slot} is still being started")
                if stop.wait(self._poll_s):
                    raise _Abandoned("the caller gave up waiting for the slot")
            try:
                slot = self.launcher.start(spec.case, spec.candidate, port)
            except SlotFailed:  # not started, or exited at once; its record was removed
                return self._status_of(spec, "failed")
            return self._await_ready(spec, slot, deadline, stop)

        return self._run("start", call, timeout_s, check=check)

    def find(self, case: str, slot: SlotName, *, timeout_s: float) -> SlotStatus | None:
        def check() -> None:
            self._case(case)
            self._port(slot)

        return self._run("find", lambda _stop: self._status(case, slot), timeout_s, check=check)

    def ready(self, case: str, slot: SlotName, *, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s

        def check() -> None:
            self._case(case)
            self._port(slot)

        def call(stop: threading.Event) -> bool:
            while True:
                left = deadline - time.monotonic()
                status = self._status(case, slot, probe_s=max(min(PROBE_TIMEOUT_S, left), 0.01))
                if status is None or status.state in ("failed", "not_owned"):
                    return False
                if status.state == "ready":
                    return True
                if deadline - time.monotonic() <= self._poll_s or stop.wait(self._poll_s):
                    return False

        try:
            return self._run("ready", call, timeout_s, check=check)
        except PortTimeout:  # the limit ended before an answer: not known to be ready
            return False

    def stop(self, case: str, slot: SlotName, *, grace_s: float, timeout_s: float) -> SlotState:
        def check() -> None:
            self._case(case)
            self._port(slot)
            if not grace_s >= 0:
                raise ValueError(f"grace_s must be >= 0, got {grace_s!r}")

        def call(_stop: threading.Event) -> SlotState:
            from mlops_factory.runtime.manifest import read_slot, stop_slot

            port = self._port(slot)
            found = self.launcher.find(case, port)
            if found is not None:
                end: str = found.stop(grace_s)  # ProcessSlot.stop: stop_slot with the spawned process
            else:
                record = read_slot(self.paths, case, port)
                if record is None:
                    return "stopped"  # nothing recorded: nothing to stop
                end = str(stop_slot(self.paths, record, grace_s))
            if end in ("stopped", "gone"):
                return "stopped"
            if end in ("not_owned", "foreign"):
                return "not_owned"  # never signalled; its record is left as it is
            if end == "starting":
                return "starting"  # an intent whose worker may still be spawning: stop again later
            raise PortUnavailable(f"slot {case}/{slot}: the worker did not stop ({end})")

        return self._run("stop", call, timeout_s, check=check)

    def switch_route(
        self,
        case: str,
        *,
        slot: SlotName,
        release_id: str,
        candidate: str,
        generation: int,
        expected_generation: int | None,
        retained: Sequence[RetainedRelease] = (),
        timeout_s: float,
    ) -> Route:
        kept: list[Any] = []

        def check() -> None:
            from mlops_factory.release.slots import upstream_of
            from mlops_factory.runtime import router as rt
            from mlops_factory.runtime.manifest import now

            self._case(case)
            upstream = upstream_of(self._port(slot))
            # today's models: a retained release names a loopback upstream; the route document validates
            kept.extend(
                rt.RetainedRelease(release_id=r.release_id, candidate=r.candidate, upstream=r.upstream)
                for r in retained
            )
            rt.RouteDoc(
                case=case,  # ty: ignore[invalid-argument-type]
                generation=generation,
                release_id=release_id,
                candidate=candidate,
                upstream=upstream,
                written_at=now(),
                retained=tuple(kept),
            )
            if expected_generation is not None and expected_generation < 0:
                raise ValueError(f"expected_generation must be None or >= 0, got {expected_generation}")

        def call(_stop: threading.Event) -> Route:
            from mlops_factory.runtime.router import publish_route

            status = self._status(case, slot)
            if status is None or status.state != "ready" or status.candidate != candidate:
                state = "no record" if status is None else f"{status.state}, {status.candidate}"
                raise Refused(
                    f"slot {case}/{slot} does not serve {candidate} ({state}); the route is unchanged"
                )
            doc = publish_route(
                self.paths,
                case=case,
                generation=generation,
                release_id=release_id,
                candidate=candidate,
                upstream=status.upstream,
                expected_generation=expected_generation,
                retained=kept,
            )
            return route_of(doc)

        return self._run("switch_route", call, timeout_s, check=check)

    def route(self, case: str, *, timeout_s: float) -> Route | None:
        def call(_stop: threading.Event) -> Route | None:
            from mlops_factory.runtime.router import read_route

            doc = read_route(self.paths, case)
            return None if doc is None else route_of(doc)

        return self._run("route", call, timeout_s, check=lambda: self._case(case))
