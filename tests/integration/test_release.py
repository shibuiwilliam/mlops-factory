"""S05: Blue-Green release, route switch, drain, rollback, single-use permits and batch attribution.

Every test runs on a fresh copy of G03's approval template (`testing.kits.approval`): a temporary anomaly
project of synthetic fixture readings (structure checks only, never performance evidence) with three
candidates that passed the G02 intake. The loss assumption and the fixture-sized evaluation contract
are decided only inside that temporary copy; permits are issued there by the registered model
operator's in-memory token through the real `PermitDesk`. The repository's contracts are never read
for a decision and never changed.

Blue and Green are the real serving app with real prediction records, run in-process on loopback
ports (`testing.kits.release.ThreadLauncher`); the router is the real router app with its request records
(`testing.kits.release.RouterThread`). Clients talk HTTP to the router only, and every expectation below
is computed from what the client received or from the ledger, never from the controller's own
report alone.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import closing
from datetime import timedelta
from typing import Any

import httpx
import pytest

from mlops_factory.approval.permits import check_permit
from mlops_factory.batch.job import BatchRequestError
from mlops_factory.control.budget import STOP_FLAG, Budget
from mlops_factory.control.db import connect
from mlops_factory.control.ledger import Ledger
from mlops_factory.interfaces.batch import BatchRequest, resolve_runner
from mlops_factory.lineage.freeze import load_candidate, verify_candidate
from mlops_factory.release.checks import get_json
from mlops_factory.release.controller import ReleaseRefused
from mlops_factory.release.outcome import switch_outcome
from mlops_factory.release.retention import RetentionRefused, ensure_deletable, retention
from mlops_factory.release.store import ReleaseStore
from mlops_factory.runtime import releases
from mlops_factory.runtime import router as rt
from mlops_factory.serving.records import BundleInUse, RecordDigester
from mlops_factory.testing.kits.approval import TARGET, shared_template
from mlops_factory.testing.kits.release import CASE, ReleaseWorld, release_world

pytestmark = [pytest.mark.slow, pytest.mark.timeout(900)]

SLO_ROLLBACK_S = 30.0  # contracts/cases/anomaly_demo/deployment.yaml slo.rollback_seconds (initial SLO)


@pytest.fixture(scope="session")
def template(tmp_path_factory: pytest.TempPathFactory) -> Any:
    return shared_template(tmp_path_factory)


@pytest.fixture
def rw(template: Any, tmp_path: Any) -> Iterator[ReleaseWorld]:
    w = release_world(template, tmp_path)
    try:
        yield w
    finally:
        w.close()


class Client:
    """HTTP to the router; keeps what every answer said (status, route headers, answering candidate)."""

    def __init__(self, w: ReleaseWorld) -> None:
        assert w.router is not None
        self.http = httpx.Client(base_url=w.router.url, trust_env=False, timeout=30.0)
        self.seen: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def predict(self, records: list[dict[str, Any]], key: str | None = None) -> httpx.Response:
        headers = {"Idempotency-Key": key} if key else {}
        r = self.http.post(f"/v1/{CASE}/predict", json={"records": records}, headers=headers)
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        with self._lock:
            self.seen.append(
                {
                    "t": time.monotonic(),
                    "status": r.status_code,
                    "generation": r.headers.get("x-factory-route-generation"),
                    "release": r.headers.get("x-factory-release"),
                    "reserved": r.headers.get("x-factory-reserved-release") == "true",
                    "candidate": body.get("candidate") if r.status_code == 200 else None,
                    "predictions": body.get("predictions") if r.status_code == 200 else None,
                    "error": body.get("error") if r.status_code != 200 else None,
                    "key": r.headers.get("idempotency-key"),
                    "records": records,
                }
            )
        return r

    def close(self) -> None:
        self.http.close()


class Traffic:
    """Requests through the router in a background thread until stopped."""

    def __init__(self, client: Client, records: list[dict[str, Any]], pause_s: float = 0.01) -> None:
        self.client, self.records, self.pause_s = client, records, pause_s
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        i = 0
        while not self._stop.is_set():
            self.client.predict(self.records[i % len(self.records) : i % len(self.records) + 1])
            i += 1
            time.sleep(self.pause_s)

    def stop(self) -> None:
        self._stop.set()
        self.thread.join(60)


def rel(candidate: str) -> str:
    return releases.release_id_for(candidate)


def db_rows(w: ReleaseWorld, sql: str, *args: Any) -> list[tuple[Any, ...]]:
    with closing(connect(w.paths.control_db)) as conn:
        return [tuple(r) for r in conn.execute(sql, args).fetchall()]


def route(w: ReleaseWorld) -> rt.RouteDoc:
    doc = rt.read_route(w.paths, CASE)
    assert doc is not None
    return doc


def assert_known_answers(seen: list[dict[str, Any]], candidates: list[str]) -> None:
    """Every answer names a route generation and a release; every 200 came from exactly that release."""
    by_release = {rel(c): c for c in candidates}
    for s in seen:
        assert s["generation"] is not None and s["release"] in by_release, s
        if s["status"] == 200:
            assert s["candidate"] == by_release[s["release"]], s


# ----------------------------------------------------------------------------- S05-S1


def test_green_is_warmed_checked_and_shadowed_before_switch(rw: ReleaseWorld) -> None:
    blue_c, green_c, _ = rw.candidates
    rw.establish_blue(blue_c)
    client = Client(rw)
    # the shadow check runs on the verified models; this source lets the test inject a fault there
    ctl = rw.controller(shadow_source=rw.launcher.shadow_source)
    permit = rw.approve(green_c)
    shadow = rw.records(16)

    def unchanged_after_refusal(res: Any, why: str) -> None:
        assert res.state == "aborted" and why in (res.reasons[0] if res.reasons else ""), res
        doc = route(rw)
        assert (doc.generation, doc.release_id) == (0, rel(blue_c))
        assert releases.current_release(rw.paths, CASE) == rel(blue_c)
        assert get_json(f"http://127.0.0.1:{rw.green_port}/readyz")[0] == 0  # Green was stopped
        r = client.predict(rw.records(1))
        assert r.status_code == 200 and r.json()["candidate"] == blue_c

    # (a) the warm-up fails: never switched
    rw.launcher.prepare[green_c] = lambda f: setattr(f, "fail_warmup", True)
    unchanged_after_refusal(ctl.deploy(green_c, permit, shadow_records=shadow), "GreenUnhealthy")
    # (b) Green serves another input schema than the current release
    rw.launcher.prepare[green_c] = lambda f: setattr(
        f, "info_override", {"input_schema": "sha256:" + "e" * 64}
    )
    unchanged_after_refusal(ctl.deploy(green_c, permit, shadow_records=shadow), "Incompatible")
    # (c) Green's model fails a shadow request
    rw.launcher.prepare.pop(green_c)
    rw.launcher.shadow_prepare[green_c] = lambda f: setattr(f, "fail_next", 1)
    unchanged_after_refusal(ctl.deploy(green_c, permit, shadow_records=shadow), "ShadowFailed")
    rw.launcher.shadow_prepare.pop(green_c)
    # an aborted deploy never reached the switch: the permit is still unused
    with ReleaseStore(rw.paths) as store:
        assert store.permit_uses() == []
        assert [o.state for o in store.operations(CASE)] == ["aborted"] * 3

    # (d) a healthy Green: a probe watches Green's readiness and the route while the deploy runs
    rw.launcher.shadow_calls.clear()
    first_ready: list[float] = []
    route_changed: list[float] = []
    stop = threading.Event()

    def probe() -> None:
        while not stop.is_set():
            if not first_ready and get_json(f"http://127.0.0.1:{rw.green_port}/readyz")[0] == 200:
                first_ready.append(time.time())
            if not route_changed and route(rw).generation > 0:
                route_changed.append(time.time())
            time.sleep(0.005)

    watcher = threading.Thread(target=probe, daemon=True)
    watcher.start()
    traffic = Traffic(client, rw.records(8))
    try:
        res = ctl.deploy(green_c, permit, shadow_records=shadow)
    finally:
        traffic.stop()
        stop.set()
        watcher.join(10)
    assert res.state == "completed", res.reasons
    doc = route(rw)
    assert (doc.generation, doc.release_id, doc.candidate) == (1, rel(green_c), green_c)
    assert doc.upstream == f"http://127.0.0.1:{rw.green_port}"

    # Green was ready (after its warm-up) before the route changed
    assert first_ready and route_changed and first_ready[0] < route_changed[0]
    ready = get_json(doc.upstream + "/readyz")[1]
    assert ready["warmup_s"] is not None and ready["candidate"] == green_c

    # the shadow sample went through both models before the route was written, and through no
    # worker: no shadow prediction is recorded (prediction records hold client requests only)
    calls = rw.launcher.shadow_calls
    assert {c for c, _ in calls} == {blue_c, green_c}
    assert max(t for c, t in calls if c == green_c) < doc.written_at.timestamp()
    report = res.detail["shadow"]
    assert report["passed"] and report["records"] == len(shadow) and report["compared"] == len(shadow)
    assert db_rows(rw, "SELECT count(*) FROM prediction_requests WHERE idempotency_key LIKE 'shadow-%'") == [
        (0,)
    ]
    recorded = {r[0] for r in db_rows(rw, "SELECT idempotency_key FROM prediction_requests")}
    assert recorded == {s["key"] for s in client.seen}  # what clients sent, nothing else

    # no client request reached Green before generation 1; every answer is from the release it names
    sent = db_rows(rw, "SELECT generation, release_id, status FROM route_requests")
    assert sent and all(g >= 1 for g, r, _ in sent if r == rel(green_c))
    assert all(status == 200 for _, _, status in sent)
    assert_known_answers(client.seen, rw.candidates)
    assert {s["release"] for s in client.seen} == {rel(blue_c), rel(green_c)}

    # the state machine went through every check, in order, before the switch
    with ReleaseStore(rw.paths) as store:
        states = [e["state"] for e in store.events(res.op_id)]
    order = ["green_ready", "checked", "shadowed", "admitted", "switching", "routed", "recorded", "completed"]
    assert [s for s in states if s in order] == order
    record = releases.current_record(rw.paths, CASE)
    assert record is not None and (record.release_id, record.route_generation) == (rel(green_c), 1)
    assert record.permit_id == permit and record.previous_release == rel(blue_c)
    client.close()


# ----------------------------------------------------------------------------- S05-S2


def test_switch_checks_permit_and_generation_and_drains_inflight(rw: ReleaseWorld) -> None:
    blue_c, green_c, other_c = rw.candidates
    blue = rw.establish_blue(blue_c)
    client = Client(rw)
    ctl = rw.controller(drain_timeout_s=30.0)
    shadow = rw.records(8)

    def nothing_switched() -> None:
        assert (route(rw).release_id, releases.current_release(rw.paths, CASE)) == (rel(blue_c), rel(blue_c))
        with ReleaseStore(rw.paths) as store:
            assert store.permit_uses() == []

    # a permit for another candidate, a revoked permit: refused by the deploy check before anything starts
    started = len(rw.launcher.started)
    other_permit = rw.approve(other_c)
    with pytest.raises(ReleaseRefused, match="differs from the approved candidate"):
        ctl.deploy(green_c, other_permit, shadow_records=shadow)
    nothing_switched()
    revoked = rw.approve(green_c)
    rw.revoke(revoked)
    with pytest.raises(ReleaseRefused, match="was revoked"):
        ctl.deploy(green_c, revoked, shadow_records=shadow)
    nothing_switched()
    assert len(rw.launcher.started) == started

    # the operator's expected generation is not the route's: refused before anything starts
    permit = rw.approve(green_c)
    started = len(rw.launcher.started)
    with pytest.raises(ReleaseRefused, match="not the expected 7"):
        ctl.deploy(green_c, permit, shadow_records=shadow, expected_generation=7)
    assert len(rw.launcher.started) == started
    nothing_switched()

    # another writer moves the route while Green is checked: the compare-and-swap refuses the switch
    def bump(_faulty: Any) -> None:
        cur = route(rw)
        rt.publish_route(
            rw.paths,
            case=CASE,
            generation=cur.generation + 1,
            release_id=cur.release_id,
            candidate=cur.candidate,
            upstream=cur.upstream,
            expected_generation=cur.generation,
        )

    rw.launcher.prepare[green_c] = bump
    res = ctl.deploy(green_c, permit, shadow_records=shadow, expected_generation=0)
    assert res.state == "aborted" and "RouteConflict" in res.reasons[0]
    assert (route(rw).generation, route(rw).release_id) == (1, rel(blue_c))  # the other writer's route
    nothing_switched()
    rw.launcher.prepare.pop(green_c)

    # an in-flight request on Blue at the switch: it finishes on Blue, the deploy waits for it
    release_held = blue.predictor.hold_next()
    held: list[httpx.Response] = []
    inflight = threading.Thread(target=lambda: held.append(client.predict(rw.records(2), key="s05-held")))
    inflight.start()
    assert blue.predictor.holding.wait(30)
    result: list[Any] = []
    deploy = threading.Thread(
        target=lambda: result.append(
            ctl.deploy(green_c, permit, shadow_records=shadow, expected_generation=1)
        )
    )
    deploy.start()
    deadline = time.monotonic() + 120
    while route(rw).generation < 2:
        assert time.monotonic() < deadline and deploy.is_alive(), result
        time.sleep(0.01)
    after = client.predict(rw.records(1))  # sent after the switch, while Blue still runs the old one
    assert after.status_code == 200 and after.json()["candidate"] == green_c
    assert after.headers["x-factory-route-generation"] == "2"
    time.sleep(0.5)
    assert deploy.is_alive() and not result  # still draining (a follow-up after the commit point)
    with ReleaseStore(rw.paths) as store:
        assert store.active(CASE) is None  # ... which holds no operation lock: a rollback could start
    released_at = time.time()
    release_held.set()
    inflight.join(30)
    deploy.join(60)
    assert held[0].status_code == 200 and held[0].json()["candidate"] == blue_c
    assert held[0].headers["x-factory-route-generation"] == "1"
    assert held[0].headers["x-factory-release"] == rel(blue_c)
    res = result[0]
    assert res.state == "completed", res.reasons
    drain = res.detail["drain"]
    assert drain["drained"] is True and drain["in_flight_seen"] >= 1 and drain["waited_s"] >= 0.5
    assert res.detail["router_confirmed"] is True
    with ReleaseStore(rw.paths) as store:
        op = store.operation(res.op_id)
        assert op is not None and op.ended_epoch is not None and op.ended_epoch < released_at
        drained_at = [e["epoch"] for e in store.events(res.op_id) if "drain" in e["detail"]]
        assert drained_at and drained_at[0] >= released_at
        uses = store.permit_uses()
    assert [(u["permit_id"], u["release_id"]) for u in uses] == [(permit, rel(green_c))]
    rec = db_rows(rw, "SELECT state, release_id FROM prediction_requests WHERE idempotency_key='s05-held'")
    assert rec == [("ok", rel(blue_c))]
    record = releases.current_record(rw.paths, CASE)
    assert record is not None and (record.release_id, record.route_generation, record.permit_id) == (
        rel(green_c),
        2,
        permit,
    )
    assert_known_answers(client.seen, rw.candidates)
    client.close()


# ----------------------------------------------------------------------------- S05-S4


def test_rollback_within_slo_is_measured(rw: ReleaseWorld, record_property: Any) -> None:
    blue_c, green_c, _ = rw.candidates
    rw.establish_blue(blue_c)
    client = Client(rw)
    ctl = rw.controller()
    res = ctl.deploy(green_c, rw.approve(green_c), shadow_records=rw.records(8))
    assert res.state == "completed", res.reasons
    green = rw.launcher.slot_of(green_c)
    assert green is not None

    # warm path: Green crashes under traffic; the guard detects it and rolls back to the retained Blue
    traffic = Traffic(client, rw.records(8), pause_s=0.005)
    time.sleep(0.3)
    killed = time.monotonic()
    green.kill()
    guard = ctl.guard(res.op_id, window_s=SLO_ROLLBACK_S, poll_s=0.05)
    time.sleep(0.3)
    traffic.stop()
    assert guard.rolled_back and guard.rollback is not None and guard.rollback.state == "completed"
    first_blue = next(
        (s["t"] for s in client.seen if s["t"] > killed and s["status"] == 200 and s["candidate"] == blue_c),
        None,
    )
    assert first_blue is not None
    client_recovery_s = first_blue - killed
    assert guard.rollback.detail["router_confirmed"] is True  # a recovery time only for a confirmed route
    controller_recovery_s = guard.rollback.detail["recovery_s"]
    record_property("rollback_warm_client_recovery_s", round(client_recovery_s, 4))
    record_property("rollback_warm_controller_recovery_s", controller_recovery_s)
    print(f"S05-S4 warm rollback: client {client_recovery_s:.3f} s, controller {controller_recovery_s:.3f} s")
    assert client_recovery_s < SLO_ROLLBACK_S and controller_recovery_s < SLO_ROLLBACK_S

    # the route was never unknown: every answer names a generation and a release and came from it;
    # generations only grew; errors happened only while the crashed Green was still routed
    assert_known_answers(client.seen, rw.candidates)
    gens = [int(s["generation"]) for s in client.seen]
    assert gens == sorted(gens)
    failed = [s for s in client.seen if s["status"] != 200]
    assert all(s["release"] == rel(green_c) and s["t"] >= killed for s in failed)
    assert all(s["error"] in ("upstream_unavailable", "upstream_timeout") for s in failed)
    after = [s for s in client.seen if s["t"] > first_blue]
    assert after and all(s["status"] == 200 and s["candidate"] == blue_c for s in after)
    status = ctl.status()
    assert status["consistent"] and status["deployed"]["release_id"] == rel(blue_c)
    assert status["deployed"]["route_generation"] == guard.rollback.detail["generation"]

    # cold path: no worker of the target runs (and no cached model): the rollback starts it first
    permit = rw.approve(green_c)
    res2 = ctl.deploy(green_c, permit, shadow_records=rw.records(8))
    assert res2.state == "completed", res2.reasons
    blue_slot = rw.launcher.slot_of(blue_c)
    assert blue_slot is not None
    blue_slot.stop(2.0)
    from mlops_factory.testing.kits.release import ThreadLauncher

    cold_ctl = rw.controller(launcher=ThreadLauncher(rw.paths))
    t0 = time.monotonic()
    cold = cold_ctl.rollback(reason="s05-s4 cold rollback")
    elapsed = time.monotonic() - t0
    assert cold.state == "completed" and cold.detail["router_confirmed"] is True
    assert cold.detail.get("recovery_s") is not None
    r = client.predict(rw.records(1))
    assert r.status_code == 200 and r.json()["candidate"] == blue_c
    record_property("rollback_cold_inprocess_recovery_s", cold.detail["recovery_s"])
    print(
        f"S05-S4 cold in-process rollback: controller {cold.detail['recovery_s']:.3f} s "
        f"(call {elapsed:.3f} s)"
    )
    assert cold.detail["recovery_s"] < SLO_ROLLBACK_S
    with ReleaseStore(rw.paths) as store:
        ev = [e for e in store.events(cold.op_id) if e["state"] == "green_ready"]
    assert ev and ev[-1]["detail"]["cold_start"] is True
    cold_ctl.launcher.stop_all()  # type: ignore[attr-defined]
    client.close()


# ----------------------------------------------------------------------------- S05-S5


def test_permit_is_used_once(rw: ReleaseWorld) -> None:
    blue_c, green_c, third_c = rw.candidates
    rw.establish_blue(blue_c)
    blue_permit = next(iter(rw.permits))
    ctl = rw.controller()
    p1 = rw.approve(green_c)
    res = ctl.deploy(green_c, p1, shadow_records=rw.records(8))
    assert res.state == "completed", res.reasons
    with ReleaseStore(rw.paths) as store:
        assert [u["permit_id"] for u in store.permit_uses()] == [p1]

    back = ctl.rollback(reason="s05-s5")
    assert back.state == "completed" and releases.current_release(rw.paths, CASE) == rel(blue_c)
    # after the rollback the current release is again the one P1 was approved against, so G03's check
    # alone would admit P1 again; the release controller refuses it as used
    again = check_permit(
        rw.paths, p1, candidate=green_c, target=TARGET, current_release=rel(blue_c), now=rw.approval.clock()
    )
    assert again.allowed
    started, generation = len(rw.launcher.started), route(rw).generation
    with pytest.raises(ReleaseRefused, match="already used"):
        ctl.deploy(green_c, p1, shadow_records=rw.records(8))
    # the first release's permit (recorded by the supervisor) is used as well
    with pytest.raises(ReleaseRefused, match="already admitted a recorded release"):
        ctl.deploy(third_c, blue_permit, shadow_records=rw.records(8))
    assert len(rw.launcher.started) == started and route(rw).generation == generation
    assert releases.current_release(rw.paths, CASE) == rel(blue_c)

    # a new human decision deploys the same candidate again - but not while the kill switch is set
    p2 = rw.approve(green_c)
    with Ledger(rw.paths.control_db) as led:
        Budget(led).set_flag(STOP_FLAG, "1", actor="operator", reason="s05-s5 stop")
    with pytest.raises(ReleaseRefused, match="kill switch"):
        ctl.deploy(green_c, p2, shadow_records=rw.records(8))
    assert len(rw.launcher.started) == started
    with Ledger(rw.paths.control_db) as led:
        Budget(led).set_flag(STOP_FLAG, "0", actor="operator", reason="s05-s5 resume")
    res = ctl.deploy(green_c, p2, shadow_records=rw.records(8))
    assert res.state == "completed", res.reasons
    record = releases.current_record(rw.paths, CASE)
    assert record is not None and (record.release_id, record.permit_id) == (rel(green_c), p2)
    # a rollback is a recovery to a known release: it is allowed under the kill switch
    with Ledger(rw.paths.control_db) as led:
        Budget(led).set_flag(STOP_FLAG, "1", actor="operator", reason="s05-s5 stop again")
    under_stop = ctl.rollback(reason="s05-s5 recovery under the kill switch")
    assert under_stop.state == "completed" and releases.current_release(rw.paths, CASE) == rel(blue_c)

    # the uses are final
    with ReleaseStore(rw.paths) as store:
        assert [u["permit_id"] for u in store.permit_uses()] == [p1, p2]
    with closing(connect(rw.paths.control_db)) as conn:
        with pytest.raises(sqlite3.IntegrityError, match="final"):
            conn.execute("DELETE FROM permit_uses WHERE permit_id=?", (p1,))
        with pytest.raises(sqlite3.IntegrityError, match="final"):
            conn.execute("UPDATE permit_uses SET op_id='x' WHERE permit_id=?", (p1,))
    # the rollback named the restored release's own permit; deploys named their own
    hist = releases.history(rw.paths, CASE)
    assert [(h.release_id, h.permit_id, h.recorded_by) for h in hist] == [
        (rel(blue_c), blue_permit, "supervisor"),
        (rel(green_c), p1, "release-controller"),
        (rel(blue_c), blue_permit, "release-rollback"),
        (rel(green_c), p2, "release-controller"),
        (rel(blue_c), blue_permit, "release-rollback"),
    ]


# ----------------------------------------------------------------------------- S05-S6


def test_previous_release_is_kept_for_the_recovery_window(rw: ReleaseWorld) -> None:
    blue_c, green_c, third_c = rw.candidates
    blue = rw.establish_blue(blue_c)
    client = Client(rw)
    # an unfinished request on Blue: its key is reserved for Blue's release, the attempt failed
    blue.predictor.fail_next = 1
    pinned = rw.records(2, offset=20)
    assert client.predict(pinned, key="s05-pinned").status_code == 500
    ctl = rw.controller(drain_timeout_s=1.0)
    res = ctl.deploy(green_c, rw.approve(green_c), shadow_records=rw.records(8))
    assert res.state == "completed", res.reasons
    record = releases.current_record(rw.paths, CASE)
    assert record is not None
    replaced_at = record.recorded_at

    # inside the window: Blue's bundle is kept, its worker is retained by the route and still serves
    kept = {r.release_id: r for r in retention(rw.paths, CASE, now=replaced_at + timedelta(hours=1))}
    b = kept[rel(blue_c)]
    assert not b.current and b.retained_worker and b.keep_until == replaced_at + timedelta(hours=24)
    assert any("recovery window" in x for x in b.reasons) and b.unfinished_reservations == 1
    assert kept[rel(green_c)].current and not kept[rel(green_c)].deletable
    with pytest.raises(RetentionRefused, match="recovery window"):
        ensure_deletable(rw.paths, CASE, blue_c, now=replaced_at + timedelta(hours=1))
    assert [r.release_id for r in route(rw).retained] == [rel(blue_c)]
    assert get_json(blue.upstream + "/readyz")[1]["candidate"] == blue_c
    assert verify_candidate(rw.paths, blue_c).ok

    # after the window: still not deletable while the unfinished reservation may resume on it
    late = replaced_at + timedelta(hours=25)
    with pytest.raises((RetentionRefused, BundleInUse), match="unfinished"):
        ensure_deletable(rw.paths, CASE, blue_c, now=late)

    # a later deploy needs Blue's port, but a request is in flight on the retained Blue: it is not stopped
    release_held = blue.predictor.hold_next()
    resent: list[httpx.Response] = []
    t = threading.Thread(target=lambda: resent.append(client.predict(pinned, key="s05-pinned")))
    t.start()
    assert blue.predictor.holding.wait(30)
    third_permit = rw.approve(third_c)
    busy = ctl.deploy(third_c, third_permit, shadow_records=rw.records(8))
    assert busy.state == "aborted" and "in flight" in busy.reasons[0], busy
    assert blue.alive() and route(rw).release_id == rel(green_c)
    release_held.set()
    t.join(30)
    assert resent[0].status_code == 200 and resent[0].json()["candidate"] == blue_c

    # the reservation completed: after the window only the running retained worker keeps the bundle
    assert {r.release_id: r.reasons for r in retention(rw.paths, CASE, now=late)}[rel(blue_c)] == (
        "its worker is retained by the route",
    )

    # now the port is free of in-flight work: the deploy drains and stops the retained Blue; its bundle stays
    res3 = ctl.deploy(third_c, third_permit, shadow_records=rw.records(8))
    assert res3.state == "completed", res3.reasons
    assert not blue.alive() and route(rw).upstream == blue.upstream  # the third release took Blue's port
    assert [r.release_id for r in route(rw).retained] == [rel(green_c)]
    assert verify_candidate(rw.paths, blue_c).ok
    # Blue's window still counts from when it was replaced; after it nothing keeps its bundle
    with pytest.raises(RetentionRefused, match="recovery window"):
        ensure_deletable(rw.paths, CASE, blue_c, now=replaced_at + timedelta(hours=23))
    ensure_deletable(rw.paths, CASE, blue_c, now=late)
    with pytest.raises(RetentionRefused, match="current"):
        ensure_deletable(rw.paths, CASE, third_c, now=late)
    client.close()


# ----------------------------------------------------------------------------- S05-S7


def register_second_version(store: Any, name: str) -> int:
    """Another numeric version of the model in the temporary project's MLflow store (no release)."""
    v1 = store.get_model_version(name, 1)
    return int(store.ensure_model_version(name, v1.run_id, v1.source, "s05-alias-only-version").version)


def test_switch_outcome_is_explained_from_request_records(rw: ReleaseWorld) -> None:
    blue_c, green_c, _ = rw.candidates
    rw.establish_blue(blue_c)
    client = Client(rw)
    registry = rw.approval.tracking  # the temporary project's MLflow store (SQLite file, no server)
    name = load_candidate(rw.paths, blue_c).run.mlflow_model_name
    assert name is not None
    version_of = {c: load_candidate(rw.paths, c).run.mlflow_model_version for c in (blue_c, green_c)}
    ctl = rw.controller(registry=registry)

    # moving the Registry alias alone deploys nothing
    v2 = register_second_version(registry, name)
    registry.set_alias(name, "live", v2)
    status = ctl.status()
    assert status["deployed"]["release_id"] == rel(blue_c) and status["alias_decides_deploy"] is False
    assert status["alias"]["version"] == v2 and status["alias"]["matches_release"] is False
    r = client.predict(rw.records(1))
    assert r.json()["candidate"] == blue_c and r.headers["x-factory-route-generation"] == "0"
    with ReleaseStore(rw.paths) as store:
        assert store.operations(CASE) == []
    n0 = len(client.seen)

    labelled = rw.labelled(40, offset=40)
    digester = RecordDigester.for_paths(rw.paths)  # labels join by the keyed digest (S07)
    label_of = {digester.record_digest(rec): label for rec, label in labelled}

    def judge(event: Any) -> bool | None:
        label = label_of.get(event["input_ref"]["digest"])
        return None if label is None else event["output"]["review_recommended"] != label

    # traffic from inside the deploy (after its operation began) until it returned: Blue, then Green
    box: dict[str, Traffic] = {}
    rw.launcher.prepare[green_c] = lambda f: box.setdefault(
        "t", Traffic(client, [x for x, _ in labelled[:10]], 0.02)
    )
    res = ctl.deploy(green_c, rw.approve(green_c), shadow_records=rw.records(8))
    box["t"].stop()
    assert res.state == "completed", res.reasons
    assert (
        res.detail["alias"] == "done" and registry.resolve_alias(name, "live").version == version_of[green_c]
    )

    # after the switch Green answers wrongly (inverted decisions) and fails three requests
    green = rw.launcher.slot_of(green_c)
    assert green is not None
    green.predictor.flip = True
    green.predictor.fail_next = 3
    for rec, _ in labelled[10:]:
        client.predict([rec])

    out = switch_outcome(rw.paths, CASE, res.op_id, judge=judge)
    switch = res.route_generation
    assert switch == 1 and out.switched_generation == 1

    # the client's own account, from the answers it received and its labels
    window = client.seen[n0:]

    def account(release: str, after: bool) -> dict[str, Any]:
        xs = [s for s in window if s["release"] == release and (int(s["generation"]) >= switch) == after]
        ok = [s for s in xs if s["status"] == 200]
        wrong = sum(
            p["review_recommended"] != label_of[digester.record_digest(x)]
            for s in ok
            for x, p in zip(s["records"], s["predictions"], strict=True)
        )
        errors: dict[str, int] = {}
        for s in xs:
            if s["status"] >= 500:
                errors[s["error"]] = errors.get(s["error"], 0) + 1
        return {
            "requests": len(xs),
            "ok": len(ok),
            "server_errors": sum(s["status"] >= 500 for s in xs),
            "errors": errors,
            "wrong": wrong,
            "judged": sum(len(s["records"]) for s in ok),
        }

    keys = ("requests", "ok", "server_errors", "errors", "wrong", "judged")
    green_after = out.after[rel(green_c)]
    assert {k: green_after[k] for k in keys} == account(rel(green_c), True)
    assert green_after["errors"] == {"inference_failed": 3} and green_after["wrong"] > 0
    assert green_after["misattributed"] == 0 and green_after["unrecorded"] == 0
    blue_before = out.before[rel(blue_c)]
    assert {k: blue_before[k] for k in keys} == account(rel(blue_c), False)
    assert blue_before["requests"] > 0 and blue_before["server_errors"] == 0
    assert rel(green_c) not in out.before  # no client request reached Green before the switch
    assert out.verdict == "rollback" and any("inference_failed" in x for x in out.reasons)
    # only counts leave the outcome: no record, output value or label
    text = str(out.as_dict())
    assert "review_recommended" not in text and "Air temperature" not in text

    # the explanation leads to a rollback; the alias follows back to Blue's version
    back = ctl.rollback(reason="; ".join(out.reasons))
    assert back.state == "completed" and back.detail["alias"] == "done"
    assert registry.resolve_alias(name, "live").version == version_of[blue_c]
    registry.set_alias(name, "live", v2)  # again: an alias change alone changes nothing
    status = ctl.status()
    assert status["deployed"]["release_id"] == rel(blue_c) and status["alias"]["matches_release"] is False
    assert client.predict(rw.records(1)).json()["candidate"] == blue_c
    client.close()


# ----------------------------------------------------------------------------- S05-S8


def test_unfinished_key_resend_goes_to_its_reserved_release(rw: ReleaseWorld) -> None:
    blue_c, green_c, _ = rw.candidates
    blue = rw.establish_blue(blue_c)
    client = Client(rw)
    records = rw.records(3, offset=5)
    # two keys reserved for Blue whose attempts failed (unfinished: a resend resumes them)
    blue.predictor.fail_next = 2
    assert client.predict(records, key="s05-k1").status_code == 500
    assert client.predict(records, key="s05-k4").status_code == 500
    assert db_rows(
        rw, "SELECT state, release_id FROM prediction_requests WHERE idempotency_key='s05-k1'"
    ) == [("failed", rel(blue_c))]
    ctl = rw.controller()
    res = ctl.deploy(green_c, rw.approve(green_c), shadow_records=rw.records(8))
    assert res.state == "completed", res.reasons
    assert route(rw).release_id == rel(green_c)

    # the resend goes to Blue, the release it was reserved for, not to the route's Green
    again = client.predict(records, key="s05-k1")
    assert again.status_code == 200, again.text
    assert again.json()["candidate"] == blue_c and again.headers["x-factory-release"] == rel(blue_c)
    assert again.headers["x-factory-reserved-release"] == "true"
    assert again.headers["x-factory-route-generation"] == str(route(rw).generation)
    rows = db_rows(
        rw, "SELECT state, release_id, attempt FROM prediction_requests WHERE idempotency_key='s05-k1'"
    )
    assert rows == [("ok", rel(blue_c), 2)]
    events = db_rows(rw, "SELECT event_json FROM prediction_events WHERE idempotency_key='s05-k1'")
    assert events and all(rel(blue_c) in e[0] and rel(green_c) not in e[0] for e in events)
    # a new key goes to Green; the completed key replays Blue's stored answer byte for byte
    fresh = client.predict(records, key="s05-k2")
    assert fresh.json()["candidate"] == green_c and "x-factory-reserved-release" not in fresh.headers
    replay = client.predict(records, key="s05-k1")
    assert replay.status_code == 200 and replay.content == again.content
    # a replay names the release that produced its body (Blue), and says it is a replay
    assert (
        replay.headers["x-factory-release"] == rel(blue_c) and replay.headers["idempotent-replayed"] == "true"
    )
    green_replay = client.predict(records, key="s05-k2")
    assert green_replay.content == fresh.content and green_replay.headers["x-factory-release"] == rel(green_c)
    sent = db_rows(rw, "SELECT idempotency_key, release_id, reserved FROM route_requests ORDER BY seq")
    assert ("s05-k1", rel(blue_c), 1) in sent and ("s05-k2", rel(green_c), 0) in sent

    # without a running worker of its release the key is never moved to Green
    blue.kill()
    lost = client.predict(records, key="s05-k4")
    assert lost.status_code == 503 and lost.headers["x-factory-release"] == rel(blue_c)
    assert lost.json()["error"] == "reserved_release_unavailable"
    # a finished key of the dead Blue is replayed by Green's worker, still named as Blue's answer
    late = client.predict(records, key="s05-k1")
    assert late.content == again.content and late.headers["x-factory-release"] == rel(blue_c)
    assert db_rows(
        rw, "SELECT state, release_id FROM prediction_requests WHERE idempotency_key='s05-k4'"
    ) == [("failed", rel(blue_c))]
    # after a rollback starts Blue again, the resend completes there
    back = ctl.rollback(reason="s05-s8: Blue's unfinished keys")
    assert back.state == "completed" and back.detail["drain"]["drained"]
    done = client.predict(records, key="s05-k4")
    assert done.status_code == 200 and done.json()["candidate"] == blue_c
    assert "x-factory-reserved-release" not in done.headers  # Blue is the route again
    # after the rollback, Green's finished key is replayed with Green named (retained Green answers it)
    after_rb = client.predict(records, key="s05-k2")
    assert after_rb.content == fresh.content and after_rb.headers["x-factory-release"] == rel(green_c)
    assert after_rb.headers["idempotent-replayed"] == "true"
    green = rw.launcher.slot_of(green_c)
    assert green is not None
    green.kill()  # ... and by Blue's worker when Green is gone: still named Green's
    gone = client.predict(records, key="s05-k2")
    assert gone.content == fresh.content and gone.headers["x-factory-release"] == rel(green_c)
    replays = db_rows(
        rw, "SELECT release_id, replayed FROM route_requests WHERE idempotency_key='s05-k2' ORDER BY seq"
    )
    assert replays == [(rel(green_c), 0)] + [(rel(green_c), 1)] * 3
    client.close()


# ----------------------------------------------------------------------------- S05-S9


def test_batch_release_id_must_match_a_recorded_release_of_its_candidate(
    rw: ReleaseWorld, tmp_path: Any
) -> None:
    import pandas as pd

    blue_c, green_c, third_c = rw.candidates
    rw.establish_blue(blue_c)
    res = rw.controller().deploy(green_c, rw.approve(green_c), shadow_records=rw.records(8))
    assert res.state == "completed", res.reasons
    frame = pd.DataFrame(rw.records(5))
    frame.insert(0, "row_id", [f"r{i}" for i in range(5)])
    src = tmp_path / "batch-input.parquet"
    frame.to_parquet(src, index=False)
    run = resolve_runner()

    def jobs() -> int:
        return int(db_rows(rw, "SELECT count(*) FROM batch_jobs")[0][0])

    def request(candidate: str, release_id: str | None) -> BatchRequest:
        return BatchRequest(
            case=CASE, candidate=candidate, input_path=src, release_id=release_id, chunk_rows=5
        )

    # the current release and the release it replaced: both recorded for their candidates
    for candidate in (green_c, blue_c):
        out = run(rw.paths, request(candidate, rel(candidate)))
        assert out.state == "completed" and out.output_manifest is not None
        assert f'"release_id":"{rel(candidate)}"' in out.output_manifest.read_text().replace(" ", "")
    n = jobs()
    # another candidate's release, a release id never recorded, a recorded id of another case's form
    with pytest.raises(BatchRequestError, match="recorded for candidate"):
        run(rw.paths, request(green_c, rel(blue_c)))
    with pytest.raises(BatchRequestError, match="not a recorded release"):
        run(rw.paths, request(third_c, rel(third_c)))
    with pytest.raises(BatchRequestError, match="not a recorded release"):
        run(rw.paths, request(green_c, "rel-made-up"))
    assert jobs() == n  # nothing was created for a refused attribution
    # without a release the job is attributed to the candidate only: another job than the release's
    plain = run(rw.paths, request(third_c, None))
    assert plain.state == "completed" and jobs() == n + 1
    unattributed = run(rw.paths, request(green_c, None))
    assert unattributed.job_key != run(rw.paths, request(green_c, rel(green_c))).job_key
    assert jobs() == n + 2


# ----------------------------------------------------------------------------- review regressions (S05)


class SimulatedCrash(BaseException):
    """Ends the controller at a crash point; its failure handling catches Exception only."""


def crash_at(name: str, exc: BaseException | None = None) -> Any:
    def point(at: str) -> None:
        if at == name:
            raise exc if exc is not None else SimulatedCrash(at)

    return point


def test_replay_of_a_finished_key_names_its_release_and_never_rolls_back(rw: ReleaseWorld) -> None:
    """Review 1: a resend of a key Blue answered before the switch is Blue's stored answer, named Blue,
    counted as a replay (never a misattribution), and the guard keeps the healthy Green."""
    blue_c, green_c, _ = rw.candidates
    rw.establish_blue(blue_c)
    client = Client(rw)
    recs = rw.records(2, offset=3)
    first = client.predict(recs, key="r1-k1")
    assert first.status_code == 200 and first.headers["x-factory-release"] == rel(blue_c)
    ctl = rw.controller()
    res = ctl.deploy(green_c, rw.approve(green_c), shadow_records=rw.records(8))
    assert res.state == "completed", res.reasons
    for i in range(5):
        assert client.predict(rw.records(1, offset=10 + i)).json()["candidate"] == green_c
    again = client.predict(recs, key="r1-k1")  # the client retries a lost answer
    assert again.status_code == 200 and again.content == first.content
    assert again.json()["candidate"] == blue_c and again.headers["x-factory-release"] == rel(blue_c)
    assert again.headers["idempotent-replayed"] == "true"
    assert_known_answers(client.seen, rw.candidates)  # every 200 names the release that produced it
    out = switch_outcome(rw.paths, CASE, res.op_id)
    assert out.verdict == "keep", out.reasons
    assert (out.after[rel(blue_c)]["replayed"], out.after[rel(blue_c)]["requests"]) == (1, 0)
    assert out.after[rel(green_c)]["requests"] == 5 and out.after[rel(green_c)]["replayed"] == 0
    every = [*out.before.values(), *out.after.values()]
    assert all(c["misattributed"] == 0 and c["unrecorded"] == 0 for c in every)
    guard = ctl.guard(res.op_id, window_s=1.0, poll_s=0.1)
    assert not guard.rolled_back and releases.current_release(rw.paths, CASE) == rel(green_c)
    client.close()


def test_an_invalid_permit_changes_nothing(rw: ReleaseWorld) -> None:
    """Review 2: unknown, revoked, other-candidate and expired permits are refused before any slot is
    stopped, any route written, any worker started or any prediction made; shadows are never recorded."""
    blue_c, green_c, third_c = rw.candidates
    blue = rw.establish_blue(blue_c)
    client = Client(rw)
    blue.predictor.fail_next = 1
    assert client.predict(rw.records(2), key="r2-unfinished").status_code == 500
    ctl = rw.controller()
    green_permit = rw.approve(green_c)
    res = ctl.deploy(green_c, green_permit, shadow_records=rw.records(8))
    assert res.state == "completed", res.reasons

    def snapshot() -> Any:
        return (
            route(rw).model_dump(mode="json"),
            [r.release_id for r in releases.history(rw.paths, CASE)],
            db_rows(rw, "SELECT count(*) FROM prediction_requests"),
            db_rows(rw, "SELECT count(*) FROM prediction_events"),
            len(rw.launcher.started),
            blue.alive(),
            get_json(blue.upstream + "/readyz")[0],
            len(ReleaseStore(rw.paths).operations(CASE)),
        )

    before = snapshot()
    assert before[0]["retained"] and before[6] == 200  # Blue is retained and serves
    revoked = rw.approve(third_c)
    rw.revoke(revoked)
    for_blue = rw.approve(blue_c)
    expiring = rw.approve(third_c)
    for permit, why in (
        ("no-such-permit", "unknown permit"),
        (revoked, "was revoked"),
        (for_blue, "differs from the approved candidate"),
    ):
        with pytest.raises(ReleaseRefused, match=why):
            ctl.deploy(third_c, permit, shadow_records=rw.records(8))
        assert snapshot() == before, why
    rw.approval.clock.advance(hours=25)
    with pytest.raises(ReleaseRefused, match="expired"):
        ctl.deploy(third_c, expiring, shadow_records=rw.records(8))
    assert snapshot() == before
    # the unfinished key still resumes on its retained Blue; no shadow prediction was ever recorded
    resumed = client.predict(rw.records(2), key="r2-unfinished")
    assert resumed.status_code == 200 and resumed.json()["candidate"] == blue_c
    assert db_rows(rw, "SELECT count(*) FROM prediction_requests WHERE idempotency_key LIKE 'shadow-%'") == [
        (0,)
    ]
    assert {r[0] for r in db_rows(rw, "SELECT idempotency_key FROM prediction_requests")} == {
        s["key"] for s in client.seen
    }
    with ReleaseStore(rw.paths) as store:
        assert [u["permit_id"] for u in store.permit_uses()] == [green_permit]
    client.close()


class SlowRegistry:
    def __init__(self, delay_s: float) -> None:
        self.delay_s = delay_s
        self.aliases: dict[tuple[str, str], int] = {}

    def set_alias(self, name: str, alias: str, version: int) -> None:
        time.sleep(self.delay_s)
        self.aliases[(name, alias)] = version

    def resolve_alias(self, name: str, alias: str) -> Any:
        return type("V", (), {"version": self.aliases[(name, alias)]})()


def test_rollback_is_not_blocked_after_the_commit_point(rw: ReleaseWorld) -> None:
    """Review 3: after the release record (the commit point) the deploy's follow-ups - router
    confirmation, drain, a stalled Registry - never block a rollback; the alias call is bounded."""
    blue_c, green_c, third_c = rw.candidates
    rw.establish_blue(blue_c)
    client = Client(rw)
    ctl = rw.controller(registry=SlowRegistry(5.0), alias_timeout_s=30.0)
    out: dict[str, Any] = {}
    t = threading.Thread(
        target=lambda: out.update(res=ctl.deploy(green_c, rw.approve(green_c), shadow_records=rw.records(8)))
    )
    t.start()
    deadline = time.monotonic() + 120
    while releases.current_release(rw.paths, CASE) != rel(green_c) or route(rw).release_id != rel(green_c):
        assert time.monotonic() < deadline and t.is_alive()
        time.sleep(0.02)
    time.sleep(0.3)  # the deploy is now in its follow-ups (the Registry stalls for 5 s)
    assert t.is_alive()
    green = rw.launcher.slot_of(green_c)
    assert green is not None
    green.kill()
    killed = time.monotonic()
    rb = rw.controller().rollback(reason="operator: Green is down")  # never ReleaseBusy
    took = time.monotonic() - killed
    assert rb.state == "completed" and rb.detail["router_confirmed"] is True, rb
    assert took < 5.0 and rb.detail["recovery_s"] < 5.0
    r = client.predict(rw.records(1))
    assert r.status_code == 200 and r.json()["candidate"] == blue_c
    t.join(60)
    assert out["res"].state == "completed"

    # a Registry that does not answer: the alias step gives up after alias_timeout_s and says so
    bounded = rw.controller(registry=SlowRegistry(3.0), alias_timeout_s=0.3)
    t0 = time.monotonic()
    res = bounded.deploy(third_c, rw.approve(third_c), shadow_records=rw.records(8))
    assert res.state == "completed" and res.detail["alias"] == "failed"
    with ReleaseStore(rw.paths) as store:
        failed = [e for e in store.events(res.op_id) if e["state"] == "alias_failed"]
    assert failed and failed[-1]["detail"]["error"] == "AliasTimeout"
    assert time.monotonic() - t0 < 3.0 + 60.0  # bounded (the deploy itself is the rest)
    fast = SlowRegistry(0.0)
    rw.controller(registry=fast).reconcile()  # reconcile follows the alias of the current release
    assert fast.aliases and [o.alias_state for o in ReleaseStore(rw.paths).operations(CASE)][-1] == "done"
    # a late or foreign alias write is repaired too: the alias follows the current release
    ((name, alias),) = fast.aliases
    version = load_candidate(rw.paths, third_c).run.mlflow_model_version
    fast.aliases[(name, alias)] = 99
    rw.controller(registry=fast).reconcile()
    assert fast.aliases[(name, alias)] == version
    client.close()


HELPER = r"""
import json, sys
from pathlib import Path
from mlops_factory.paths import FactoryPaths
from mlops_factory.release.controller import ControllerConfig, ReleaseController

a = json.loads(sys.argv[1])
cfg = ControllerConfig(case="anomaly_demo", ports=tuple(a["ports"]), router_url=a["router"])
ctl = ReleaseController(FactoryPaths(Path(a["root"])), cfg)
print("ready", flush=True)
for _line in sys.stdin:
    results = ctl.reconcile()
    s = ctl.status()
    active = s["active_operation"] or {}
    print(json.dumps({"results": [[r.kind, r.state] for r in results], "consistent": s["consistent"],
                      "active": active.get("state")}), flush=True)
"""


def test_an_operation_abandoned_in_a_live_process_is_taken_over_after_its_lease(
    rw: ReleaseWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 4: an operation left behind inside a process that keeps running is busy for another
    process only while its lease lasts, then taken over; a failure while finishing releases the lease."""
    import json
    import os
    import subprocess
    import sys

    import mlops_factory.release.controller as controller_module

    blue_c, green_c, third_c = rw.candidates
    rw.establish_blue(blue_c)
    assert rw.router is not None
    args = {"root": str(rw.root), "ports": [rw.blue_port, rw.green_port], "router": rw.router.url}
    helper = subprocess.Popen(
        [sys.executable, "-c", HELPER, json.dumps(args)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "FACTORY_NO_NETWORK": "1"},
    )
    try:
        assert helper.stdout is not None and helper.stdin is not None
        assert helper.stdout.readline().strip() == "ready"  # imports done before the clock starts

        def other_process() -> dict[str, Any]:
            assert helper.stdin is not None and helper.stdout is not None
            helper.stdin.write("go\n")
            helper.stdin.flush()
            reply: dict[str, Any] = json.loads(helper.stdout.readline())
            return reply

        ctl = rw.controller(lease_s=3.0)
        monkeypatch.setattr(controller_module, "crash_point", crash_at(controller_module.CRASH_AFTER_ROUTE))
        with pytest.raises(SimulatedCrash):
            ctl.deploy(green_c, rw.approve(green_c), shadow_records=rw.records(8))
        monkeypatch.setattr(controller_module, "crash_point", lambda name: None)
        left = ReleaseStore(rw.paths).active(CASE)
        assert left is not None and left.state == "routed"  # this process lives on; its owner stopped
        busy = other_process()
        if time.time() < left.lease_expires_epoch:  # still inside the lease (it always is on time)
            assert busy == {"results": [["deploy", "busy"]], "consistent": False, "active": "routed"}
        time.sleep(max(0.0, left.lease_expires_epoch - time.time()) + 0.2)
        taken = other_process()
        assert taken == {"results": [["deploy", "rolled_back"]], "consistent": True, "active": None}
        assert route(rw).release_id == rel(blue_c) == releases.current_release(rw.paths, CASE)
    finally:
        if helper.stdin is not None:
            helper.stdin.close()
        helper.wait(60)

    # finishing fails too (here: the route cannot be converged once): the lease is released at once
    calls = {"n": 0}
    real_converge = controller_module.ReleaseController._converge

    def failing_once(self: Any, *a: Any, **kw: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise sqlite3.OperationalError("database is locked")
        return real_converge(self, *a, **kw)

    monkeypatch.setattr(controller_module.ReleaseController, "_converge", failing_once)
    monkeypatch.setattr(
        controller_module,
        "crash_point",
        crash_at(controller_module.CRASH_AFTER_ROUTE, controller_module.GreenUnhealthy("Green died")),
    )
    res = rw.controller().deploy(third_c, rw.approve(third_c), shadow_records=rw.records(8))
    monkeypatch.setattr(controller_module, "crash_point", lambda name: None)
    assert res.state == "routed" and "lease was released" in res.reasons[-1]
    with ReleaseStore(rw.paths) as store:
        op = store.operation(str(res.op_id))
        assert op is not None and op.active and op.lease_expires_epoch == 0 and not op.owner_alive()
        assert "lease_released" in [e["state"] for e in store.events(str(res.op_id))]
    (recovered,) = rw.controller().reconcile()
    assert recovered.state == "rolled_back" and route(rw).release_id == rel(blue_c)


def test_a_dead_retained_release_is_dropped_before_its_port_is_reused(rw: ReleaseWorld) -> None:
    """Review 5: a dead retained worker's route entry is removed (a new generation) before the next
    worker takes its port, and the router never forwards a reserved key to another candidate's worker."""
    blue_c, green_c, third_c = rw.candidates
    blue = rw.establish_blue(blue_c)
    client = Client(rw)
    blue.predictor.fail_next = 1
    records = rw.records(2)
    assert client.predict(records, key="r5-kA").status_code == 500  # unfinished, reserved for Blue
    ctl = rw.controller()
    assert ctl.deploy(green_c, rw.approve(green_c), shadow_records=rw.records(8)).state == "completed"
    blue.kill()  # the retained Blue dies
    res = ctl.deploy(third_c, rw.approve(third_c), shadow_records=rw.records(8))
    assert res.state == "completed", res.reasons
    with ReleaseStore(rw.paths) as store:
        events = store.events(res.op_id)
    states = [e["state"] for e in events]
    retired = next(i for i, e in enumerate(events) if e["detail"].get("retired_retained") == blue.upstream)
    assert events[retired]["detail"]["retired_worker_alive"] is False and retired < states.index(
        "green_ready"
    )
    doc = route(rw)
    assert (doc.release_id, doc.upstream) == (rel(third_c), blue.upstream)
    assert [r.release_id for r in doc.retained] == [rel(green_c)]
    # Blue's key is not forwarded to the new worker on Blue's old port: the route's worker refuses it
    r = client.predict(records, key="r5-kA")
    assert r.status_code == 409 and r.json()["error"] == "release_mismatch"
    assert r.headers["x-factory-release"] == rel(third_c) and "x-factory-reserved-release" not in r.headers
    # even a stale entry naming that port is never used for another candidate's worker
    rt.publish_route(
        rw.paths,
        case=CASE,
        generation=doc.generation + 1,
        release_id=doc.release_id,
        candidate=doc.candidate,
        upstream=doc.upstream,
        expected_generation=doc.generation,
        retained=[rt.RetainedRelease(release_id=rel(blue_c), candidate=blue_c, upstream=doc.upstream)],
    )
    r = client.predict(records, key="r5-kA")
    assert r.status_code == 503 and r.json()["error"] == "reserved_release_unavailable"
    assert r.headers["x-factory-release"] == rel(blue_c)
    rows = db_rows(
        rw, "SELECT state, release_id, attempt FROM prediction_requests WHERE idempotency_key='r5-kA'"
    )
    assert rows == [("failed", rel(blue_c), 1)]  # no worker of another candidate ever took it
    client.close()


def test_reconcile_never_publishes_over_a_live_operation(
    rw: ReleaseWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 6 (and the CLI exit code of review 4): while a deploy is between its route switch and its
    record, reconcile reports `busy` and writes nothing; `factory release reconcile` exits 1 until the
    route names the recorded release with no operation left."""
    from typer.testing import CliRunner

    import mlops_factory.release.controller as controller_module
    from mlops_factory.release.cli import release_app

    blue_c, green_c, _ = rw.candidates
    rw.establish_blue(blue_c)
    routed, go = threading.Event(), threading.Event()

    def hold(at: str) -> None:
        if at == controller_module.CRASH_AFTER_ROUTE:
            routed.set()
            go.wait(60)

    monkeypatch.setattr(controller_module, "crash_point", hold)
    out: dict[str, Any] = {}
    t = threading.Thread(
        target=lambda: out.update(
            res=rw.controller().deploy(green_c, rw.approve(green_c), shadow_records=rw.records(8))
        )
    )
    t.start()
    assert routed.wait(120)
    doc = route(rw)
    assert doc.release_id == rel(green_c) and releases.current_release(rw.paths, CASE) == rel(blue_c)
    results = rw.controller().reconcile()
    assert [r.state for r in results] == ["busy"] and route(rw) == doc
    assert rw.router is not None
    cli = [
        "reconcile",
        "--case",
        CASE,
        "--router-url",
        rw.router.url,
        "--blue-port",
        str(rw.blue_port),
        "--green-port",
        str(rw.green_port),
        "--no-registry",
    ]
    env = {"FACTORY_PROJECT_ROOT": str(rw.root)}
    runner = CliRunner()
    first = runner.invoke(release_app, cli, env=env)
    assert first.exit_code == 1, first.output
    assert '"busy"' in first.output and route(rw) == doc
    go.set()
    t.join(60)
    assert out["res"].state == "completed"
    second = runner.invoke(release_app, cli, env=env)
    assert second.exit_code == 0, second.output


def test_request_records_are_bounded_and_malformed_keys_are_digested(
    rw: ReleaseWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 7: a malformed client key is stored only as its digest; request records older than the
    recovery window are pruned (by the store and by the router); the outcome is read incrementally."""
    from mlops_factory.release.outcome import SwitchTracker

    blue_c, green_c, _ = rw.candidates
    rw.establish_blue(blue_c)
    client = Client(rw)
    raw = "not a valid key: <client text>"
    bad = client.http.post(
        f"/v1/{CASE}/predict", json={"records": rw.records(1)}, headers={"Idempotency-Key": raw}
    )
    assert bad.status_code == 400
    keys = [r[0] for r in db_rows(rw, "SELECT idempotency_key FROM route_requests")]
    assert raw not in keys and any(
        k.startswith("malformed:") and len(k) == len("malformed:") + 64 for k in keys
    )

    ctl = rw.controller()
    res = ctl.deploy(green_c, rw.approve(green_c), shadow_records=rw.records(8))
    assert res.state == "completed"
    for i in range(7):
        client.predict(rw.records(1, offset=i))
    tracker = SwitchTracker(rw.paths, CASE, res.op_id, batch=3)
    seen = []
    while True:
        part = tracker.update()
        seen.append(part.after.get(rel(green_c), {}).get("requests", 0))
        if tracker.drained():
            break
    assert len(seen) >= 3 and seen == sorted(seen)  # at most 3 new records per update, never re-read
    whole = switch_outcome(rw.paths, CASE, res.op_id)
    assert part.after == whole.after and whole.after[rel(green_c)]["requests"] == 7

    old = time.time() - 25 * 3600
    with closing(connect(rw.paths.control_db)) as conn:
        conn.execute(
            "INSERT INTO route_requests(case_id, epoch, at, generation, release_id, upstream,"
            " idempotency_key, client_key, reserved, replayed, status, latency_ms)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (CASE, old, "2026-11-14T00:00:00Z", 0, rel(blue_c), blue_c, "r7-old", 1, 0, 0, 200, 1.0),
        )
    n = db_rows(rw, "SELECT count(*) FROM route_requests")[0][0]
    with ReleaseStore(rw.paths) as store:
        assert store.prune_route_requests(CASE, older_than_s=24 * 3600) == 1
    assert db_rows(rw, "SELECT count(*) FROM route_requests")[0][0] == n - 1
    # the router prunes by itself every PRUNE_EVERY records
    with closing(connect(rw.paths.control_db)) as conn:
        conn.execute(
            "INSERT INTO route_requests(case_id, epoch, at, generation, release_id, upstream,"
            " idempotency_key, client_key, reserved, replayed, status, latency_ms)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (CASE, old, "2026-11-14T00:00:00Z", 0, rel(blue_c), blue_c, "r7-old-2", 1, 0, 0, 200, 1.0),
        )
    monkeypatch.setattr(rt, "PRUNE_EVERY", 1)
    assert client.predict(rw.records(1)).status_code == 200
    assert db_rows(rw, "SELECT count(*) FROM route_requests WHERE idempotency_key LIKE 'r7-old%'") == [(0,)]
    client.close()


def test_recovery_time_is_claimed_only_when_the_router_confirms_it(rw: ReleaseWorld) -> None:
    """Review 8: without router confirmation no recovery time is recorded; `factory release guard`
    watches a deploy and rolls back with a confirmed recovery time."""
    from typer.testing import CliRunner

    from mlops_factory.release.cli import release_app

    blue_c, green_c, _ = rw.candidates
    rw.establish_blue(blue_c)
    unrouted = rw.controller(router_url=None)
    res = unrouted.deploy(green_c, rw.approve(green_c), shadow_records=rw.records(8))
    assert res.state == "completed" and res.detail["router_confirmed"] is False
    back = unrouted.rollback(reason="r8 without a router")
    assert back.state == "completed" and back.detail["router_confirmed"] is False
    assert back.detail["recovery_s"] is None and "no router" in back.detail["recovery_unconfirmed"]

    assert rw.router is not None
    res = rw.controller().deploy(green_c, rw.approve(green_c), shadow_records=rw.records(8))
    assert res.state == "completed" and res.detail["router_confirmed"] is True
    common = [
        "--case",
        CASE,
        "--router-url",
        rw.router.url,
        "--blue-port",
        str(rw.blue_port),
        "--green-port",
        str(rw.green_port),
        "--no-registry",
    ]
    env = {"FACTORY_PROJECT_ROOT": str(rw.root)}
    runner = CliRunner()
    kept = runner.invoke(
        release_app,
        ["guard", "--op", str(res.op_id), "--window-s", "0.5", "--poll-s", "0.1", *common],
        env=env,
    )
    assert kept.exit_code == 0, kept.output
    green = rw.launcher.slot_of(green_c)
    assert green is not None
    green.kill()
    rolled = runner.invoke(
        release_app,
        ["guard", "--op", str(res.op_id), "--window-s", "10", "--poll-s", "0.1", *common],
        env=env,
    )
    assert rolled.exit_code == 1, rolled.output
    import json

    body = json.loads(rolled.output)
    assert body["rolled_back"] is True and body["rollback"]["detail"]["router_confirmed"] is True
    assert body["rollback"]["detail"]["recovery_s"] < SLO_ROLLBACK_S
    assert releases.current_release(rw.paths, CASE) == rel(blue_c)
