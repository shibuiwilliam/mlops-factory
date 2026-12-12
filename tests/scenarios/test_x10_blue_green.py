"""X10 (S05-S3): Green not ready, a crash before / right after / after the switch, a concurrent deploy, a
request during the drain and a failed Registry alias update all end in a known route.

One temporary copy of G03's approval template (synthetic fixture readings, structure checks only;
the loss assumption and the fixture evaluation contract are decided only in that copy; permits are
issued there by the model operator's in-memory token). Blue/Green run in-process except where a
real process is the point: the crash right after the route switch is a real `os._exit` of a
controller *process* (`FACTORY_CRASH_AT=release_after_route`) whose Green is a real worker process.
The other crash points raise a BaseException at the same named point in this process, which runs
no cleanup the controller would not also skip in a real crash (its failure handling catches
`Exception` only).

Client traffic runs through the real router during the whole scenario. At the end every answer
must name a route generation and a release and must come from that release, the generations must
only grow, and the route must name the recorded release.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import httpx
import psutil
import pytest

import mlops_factory.release.controller as controller_module
from mlops_factory.interfaces.tracking import TrackingUnavailable
from mlops_factory.release.checks import get_json
from mlops_factory.release.controller import (
    CRASH_AFTER_RECORD,
    CRASH_AFTER_ROUTE,
    CRASH_BEFORE_SWITCH,
    ReleaseBusy,
    ReleaseRefused,
)
from mlops_factory.release.slots import ProcessLauncher, slot_file
from mlops_factory.release.store import ReleaseStore
from mlops_factory.runtime import releases
from mlops_factory.runtime import router as rt
from mlops_factory.testing.kits.approval import shared_template
from mlops_factory.testing.kits.release import CASE, ReleaseWorld, release_world

pytestmark = [pytest.mark.slow, pytest.mark.timeout(900)]

RUNNER = r"""
import json, sys
from datetime import datetime
from pathlib import Path
from mlops_factory.paths import FactoryPaths
from mlops_factory.release.controller import ControllerConfig, ReleaseController
from mlops_factory.release.slots import ProcessLauncher

a = json.loads(sys.argv[1])
paths = FactoryPaths(Path(a["root"]))
now = datetime.fromisoformat(a["now"])
cfg = ControllerConfig(
    case="anomaly_demo", ports=tuple(a["ports"]), router_url=a["router"], ready_timeout_s=300
)
ctl = ReleaseController(paths, cfg, launcher=ProcessLauncher(paths), clock=lambda: now)
res = ctl.deploy(a["candidate"], a["permit"], shadow_records=a["records"])
print(json.dumps(res.as_dict(), default=str))
"""


class SimulatedCrash(BaseException):
    """Ends the controller at a crash point without any cleanup it would skip in a real crash."""


def crash_at(name: str) -> Any:
    def point(at: str) -> None:
        if at == name:
            raise SimulatedCrash(at)

    return point


class FakeRegistry:
    """A Registry alias store that can be down (the follow-up must never change the route)."""

    def __init__(self) -> None:
        self.aliases: dict[tuple[str, str], int] = {}
        self.down = False
        self.calls = 0

    def set_alias(self, name: str, alias: str, version: int) -> None:
        self.calls += 1
        if self.down:
            raise TrackingUnavailable("registry is down")
        self.aliases[(name, alias)] = version

    def resolve_alias(self, name: str, alias: str) -> Any:
        if self.down:
            raise TrackingUnavailable("registry is down")
        return SimpleNamespace(version=self.aliases[(name, alias)])


class Traffic:
    def __init__(self, w: ReleaseWorld, records: list[dict[str, Any]]) -> None:
        assert w.router is not None
        self.http = httpx.Client(base_url=w.router.url, trust_env=False, timeout=30.0)
        self.records = records
        self.seen: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        i = 0
        while not self._stop.is_set():
            rec = self.records[i % len(self.records)]
            i += 1
            try:
                r = self.http.post(f"/v1/{CASE}/predict", json={"records": [rec]})
            except httpx.HTTPError as exc:  # the router itself never goes away in this scenario
                self.seen.append({"status": -1, "error": type(exc).__name__})
                continue
            body = r.json()
            self.seen.append(
                {
                    "status": r.status_code,
                    "generation": r.headers.get("x-factory-route-generation"),
                    "release": r.headers.get("x-factory-release"),
                    "candidate": body.get("candidate") if r.status_code == 200 else None,
                    "error": body.get("error") if r.status_code != 200 else None,
                }
            )
            time.sleep(0.03)

    def stop(self) -> None:
        self._stop.set()
        self.thread.join(60)
        self.http.close()


def rel(candidate: str) -> str:
    return releases.release_id_for(candidate)


def known(w: ReleaseWorld) -> tuple[int, str, str | None]:
    """(route generation, route release, recorded release); also asserts they agree."""
    doc = rt.read_route(w.paths, CASE)
    assert doc is not None
    current = releases.current_release(w.paths, CASE)
    assert doc.release_id == current, (doc.release_id, current)
    assert get_json(doc.upstream + "/readyz")[1]["candidate"] == doc.candidate
    return doc.generation, doc.release_id, current


def ops(w: ReleaseWorld) -> list[Any]:
    with ReleaseStore(w.paths) as store:
        return store.operations(CASE)


def uses(w: ReleaseWorld) -> list[str]:
    with ReleaseStore(w.paths) as store:
        return [u["permit_id"] for u in store.permit_uses()]


@pytest.mark.timeout(1200)
def test_crash_and_conflict_points_recover_a_known_route(
    template_world: ReleaseWorld, monkeypatch: pytest.MonkeyPatch, record_property: Any
) -> None:
    w = template_world
    blue_c, green_c, third_c = w.candidates
    w.establish_blue(blue_c)
    registry = FakeRegistry()
    shadow = w.records(8)
    traffic = Traffic(w, w.records(6, offset=30))
    procs = ProcessLauncher(w.paths)
    try:
        ctl = w.controller(registry=registry, ready_timeout_s=60.0)

        # 1. Green never becomes healthy: a failed warm-up, then a warm-up slower than the timeout
        permit = w.approve(green_c)
        w.launcher.prepare[green_c] = lambda f: setattr(f, "fail_warmup", True)
        res = ctl.deploy(green_c, permit, shadow_records=shadow)
        assert res.state == "aborted" and "warm-up failed" in res.reasons[0]
        w.launcher.prepare[green_c] = lambda f: setattr(f, "warmup_delay_s", 3.0)
        slow = w.controller(registry=registry, ready_timeout_s=0.5)
        res = slow.deploy(green_c, permit, shadow_records=shadow)
        assert res.state == "aborted" and "not ready within" in res.reasons[0]
        w.launcher.prepare.pop(green_c)
        assert known(w) == (0, rel(blue_c), rel(blue_c)) and uses(w) == []
        assert get_json(f"http://127.0.0.1:{w.green_port}/readyz")[0] == 0

        # 2. the controller dies right before the switch (checked, permit admitted, nothing used)
        monkeypatch.setattr(controller_module, "crash_point", crash_at(CRASH_BEFORE_SWITCH))
        with pytest.raises(SimulatedCrash):
            ctl.deploy(green_c, permit, shadow_records=shadow)
        monkeypatch.setattr(controller_module, "crash_point", lambda name: None)
        left = ops(w)[-1]
        assert left.active and left.state == "admitted" and not left.owner_alive()
        assert known(w) == (0, rel(blue_c), rel(blue_c))
        assert w.launcher.find(CASE, w.green_port) is not None  # its Green worker still runs
        restarted = w.controller(registry=registry)
        (done,) = restarted.reconcile()
        assert (done.op_id, done.state) == (left.op_id, "aborted")
        assert w.launcher.find(CASE, w.green_port) is None and uses(w) == []
        assert known(w) == (0, rel(blue_c), rel(blue_c))

        # 3. a real controller process dies right after it published the route (release not recorded)
        args = {
            "root": str(w.root),
            "now": w.approval.clock().isoformat(),
            "ports": [w.blue_port, w.green_port],
            "router": w.router.url if w.router else None,
            "candidate": green_c,
            "permit": permit,
            "records": shadow,
        }
        env = {**os.environ, "FACTORY_CRASH_AT": CRASH_AFTER_ROUTE, "FACTORY_NO_NETWORK": "1"}
        proc = subprocess.run(
            [sys.executable, "-c", RUNNER, json.dumps(args)],
            env=env,
            capture_output=True,
            timeout=600,
            check=False,
        )
        assert proc.returncode == 137, proc.stderr.decode()[-2000:]
        doc = rt.read_route(w.paths, CASE)
        assert doc is not None and (doc.generation, doc.release_id) == (1, rel(green_c))
        assert releases.current_release(w.paths, CASE) == rel(blue_c)  # not recorded: not deployed
        green_proc = procs.find(CASE, w.green_port)
        assert green_proc is not None and green_proc.alive()  # the Green worker process outlived it
        pid = green_proc.entry.pid
        answered = httpx.post(
            f"{w.router.url if w.router else ''}/v1/{CASE}/predict", json={"records": shadow[:1]}, timeout=30
        )
        assert answered.status_code == 200 and answered.json()["candidate"] == green_c
        assert answered.headers["x-factory-release"] == rel(green_c)  # the route is Green, and says so
        t0 = time.monotonic()
        (back,) = w.controller(registry=registry, launcher=procs).reconcile()
        recover_s = time.monotonic() - t0
        record_property("x10_crash_after_route_reconcile_s", round(recover_s, 4))
        print(f"X10 crash after route switch: reconcile back to Blue in {recover_s:.3f} s")
        assert back.state == "rolled_back" and back.detail["recovered"] is True
        assert known(w) == (2, rel(blue_c), rel(blue_c))
        assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
        assert not slot_file(w.paths, CASE, w.green_port).exists()
        assert uses(w) == [permit]  # the switch was started: the permit is used, also after the rollback
        with pytest.raises(ReleaseRefused, match="already used"):
            ctl.deploy(green_c, permit, shadow_records=shadow)

        # 4. the controller dies after the release record (before the drain and the alias)
        permit2 = w.approve(green_c)
        monkeypatch.setattr(controller_module, "crash_point", crash_at(CRASH_AFTER_RECORD))
        with pytest.raises(SimulatedCrash):
            ctl.deploy(green_c, permit2, shadow_records=shadow)
        monkeypatch.setattr(controller_module, "crash_point", lambda name: None)
        assert known(w) == (3, rel(green_c), rel(green_c))  # recorded and routed: deployed
        (finished,) = w.controller(registry=registry).reconcile()
        assert finished.state == "completed" and registry.aliases  # the alias followed on recovery
        assert known(w) == (3, rel(green_c), rel(green_c))

        # 5. a concurrent deploy (and rollback) while one is in progress; a request in flight on the
        #    old release during the drain; 6. the Registry alias update fails
        entered, go = threading.Event(), threading.Event()

        def block(_faulty: Any) -> None:  # the deploy waits inside its Green start
            entered.set()
            go.wait(60)

        w.launcher.prepare[third_c] = block
        permit3 = w.approve(third_c)
        rival_permit = w.approve(blue_c)
        registry.down = True
        result: list[Any] = []
        a = threading.Thread(
            target=lambda: result.append(ctl.deploy(third_c, permit3, shadow_records=shadow))
        )
        a.start()
        assert entered.wait(60)
        rival = w.controller(registry=registry)
        with pytest.raises(ReleaseBusy):
            rival.deploy(blue_c, rival_permit, shadow_records=shadow)
        with pytest.raises(ReleaseBusy):
            rival.rollback(reason="x10 rival rollback")
        green = w.launcher.slot_of(green_c)
        assert green is not None
        release_held = green.predictor.hold_next()
        held: list[httpx.Response] = []
        h = threading.Thread(
            target=lambda: held.append(
                httpx.post(
                    f"{w.router.url if w.router else ''}/v1/{CASE}/predict",
                    json={"records": shadow[:2]},
                    headers={"Idempotency-Key": "x10-held"},
                    timeout=60,
                )
            )
        )
        h.start()
        assert green.predictor.holding.wait(30)
        go.set()
        deadline = time.monotonic() + 120
        while (rt.read_route(w.paths, CASE) or doc).release_id != rel(third_c):
            assert time.monotonic() < deadline and a.is_alive(), result
            time.sleep(0.02)
        time.sleep(0.3)
        assert a.is_alive()  # draining the request still in flight on the old release
        release_held.set()
        h.join(60)
        a.join(120)
        assert held[0].status_code == 200 and held[0].json()["candidate"] == green_c
        assert held[0].headers["x-factory-route-generation"] == "4"
        res = result[0]
        assert res.state == "completed" and res.detail["drain"]["drained"] is True
        assert res.detail["drain"]["in_flight_seen"] >= 1
        assert res.detail["alias"] == "failed"  # the alias lags; the route and the record do not
        gen, current, _ = known(w)
        assert current == rel(third_c) and gen == res.route_generation
        status = w.controller(registry=registry).status()
        assert status["consistent"] and status["deployed"]["release_id"] == rel(third_c)
        assert status["alias"].get("error") == "TrackingUnavailable"
        registry.down = False
        w.controller(registry=registry).reconcile()
        status = w.controller(registry=registry).status()
        assert status["alias"]["matches_release"] is True
        assert [o.alias_state for o in ops(w)][-1] == "done"

        # a cold rollback through a real worker process: the retained Green is gone, the target starts first
        retained = w.launcher.slot_of(green_c)
        assert retained is not None
        retained.stop(2.0)
        t0 = time.monotonic()
        cold = w.controller(registry=registry, launcher=procs).rollback(reason="x10 cold rollback")
        record_property("x10_cold_process_rollback_s", cold.detail.get("recovery_s"))
        print(f"X10 cold rollback with a worker process: {cold.detail.get('recovery_s')} s")
        assert cold.state == "completed" and cold.detail["router_confirmed"] is True, cold
        assert cold.detail["recovery_s"] < 30.0
        assert known(w)[1] == rel(green_c)
    finally:
        traffic.stop()
        for port in (w.blue_port, w.green_port):
            slot = procs.find(CASE, port)
            if slot is not None:
                slot.stop(5.0)

    # no answer from an unknown version during the whole scenario; generations only grew
    seen = traffic.seen
    assert seen and all(s["status"] != -1 for s in seen)
    by_release = {rel(c): c for c in w.candidates}
    for s in seen:
        assert s["generation"] is not None and s["release"] in by_release, s
        if s["status"] == 200:
            assert s["candidate"] == by_release[s["release"]], s
    gens = [int(s["generation"]) for s in seen]
    assert gens == sorted(gens)
    errors = [s for s in seen if s["status"] != 200]
    assert all(s["error"] in ("overloaded", "upstream_unavailable") for s in errors), errors
    record_property("x10_traffic_requests", len(seen))
    record_property("x10_traffic_errors", len(errors))
    assert all(not o.active for o in ops(w))


@pytest.fixture
def template_world(tmp_path_factory: pytest.TempPathFactory, tmp_path: Any) -> Any:
    w = release_world(shared_template(tmp_path_factory), tmp_path)
    try:
        yield w
    finally:
        w.close()
