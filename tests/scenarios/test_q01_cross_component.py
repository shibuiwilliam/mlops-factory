"""Q01-S3: a process killed in the middle of work that spans components converges to one logical result.

Both scenarios run on a fresh copy of G03's approval template (`testing.kits.approval`, synthetic fixture
readings of the anomaly case: structure checks only, never performance evidence; the loss assumption,
the fixture evaluation contract and the permits are decided only inside that temporary copy). Blue (and,
in the second scenario, Green) are in-process workers behind the real router of the world; the work that
is killed runs in a separate process and dies by the existing mechanism (`FACTORY_CRASH_AT`,
`control.crash`: `os._exit(137)`, no cleanup).

1. Release controller x G03 permits x router x worker processes: a deploy process dies right before the
   route switch (`release_before_switch`; its Green worker process outlives it), the release controller
   reconciles; a second deploy process with the same permit dies right after the release record
   (`release_after_record`), the controller reconciles again.
2. Operations loop (L02) x release controller (S05) x operation policy (G03 token) x router records: Green
   fails after its deploy (route records), the live operations loop decides the pre-authorised rollback
   and is killed at every boundary of that effect in turn - after the decision (`ops_after_observed`),
   after `effect_started` (`ops_effect_started`), inside the release controller after the rollback record
   (`rollback_after_record`), and in a second world after the controller rolled back but before the loop
   recorded the result (`ops_after_effect`).

After the restarts the state is read by independent oracles - SQL on the control ledger
(`release_operations`, `permit_uses`, the `release` and `ops_loop` events, `route_requests`,
`reservations`, `charges`), the route document file, the processes the OS lists and the router's answers
- and must show: no duplicate (one rollback operation and one rollback record, one generation step per
switch, one `effect_started` and one result per effect, the permit used once, one Green worker process),
no lost record (every route record written before a crash is still there, the ledger's hash chain
verifies), no budget hold or charge created by any restart (these operations reserve no budget; the rows
are compared before and after), and one logical result (the recovered route names the recorded release,
and a resend or replay changes nothing). This is at-least-once work converged by idempotency and
reconciliation on one host, not an exactly-once guarantee.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import subprocess
import sys
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import psutil
import pytest

from mlops_factory.control.ledger import Ledger
from mlops_factory.paths import FactoryPaths
from mlops_factory.release.controller import (
    CRASH_AFTER_RECORD,
    CRASH_BEFORE_SWITCH,
    CRASH_ROLLBACK_AFTER_RECORD,
    ReleaseRefused,
)
from mlops_factory.release.slots import ProcessLauncher
from mlops_factory.runtime import releases
from mlops_factory.runtime.manifest import ROOT_ENV
from mlops_factory.runtime.router import route_path
from mlops_factory.testing.kits.approval import shared_template
from mlops_factory.testing.kits.release import CASE, ReleaseWorld, release_world

pytestmark = [pytest.mark.slow, pytest.mark.timeout(900)]

CRASHED = 137
WORKER_MODULE = "mlops_factory.serving.worker"
DEPLOYER = r"""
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
    case="anomaly_demo", ports=tuple(a["ports"]), router_url=a["router"], ready_timeout_s=300, grace_s=5
)
ctl = ReleaseController(paths, cfg, launcher=ProcessLauncher(paths), clock=lambda: now)
res = ctl.deploy(a["candidate"], a["permit"], shadow_records=a["records"])
print(json.dumps(res.as_dict(), default=str))
"""


def rel(candidate: str) -> str:
    return releases.release_id_for(candidate)


def _env(root: Path, crash: str | None) -> dict[str, str]:
    drop = (
        "FACTORY_CRASH",
        "PYTEST",
        "CLAUDECODE",
        "FACTORY_CLAUDE_CHILD",
        "FACTORY_AGENT_SESSION",
        "FACTORY_OPS_TOKEN",
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith(drop)}
    env |= {"FACTORY_PROJECT_ROOT": str(root), "FACTORY_NO_NETWORK": "1"}
    if crash is not None:
        env["FACTORY_CRASH_AT"] = crash
    return env


def deploy_process(
    w: ReleaseWorld, candidate: str, permit: str, crash: str
) -> subprocess.CompletedProcess[str]:
    """A release controller process (Green started by `ProcessLauncher`) that dies at `crash`."""
    assert w.router is not None
    args = {
        "root": str(w.root),
        "now": w.approval.clock().isoformat(),
        "ports": [w.blue_port, w.green_port],
        "router": w.router.url,
        "candidate": candidate,
        "permit": permit,
        "records": w.records(8),
    }
    return subprocess.run(
        [sys.executable, "-c", DEPLOYER, json.dumps(args)],
        cwd=w.root,
        env=_env(w.root, crash),
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )


def ops_process(
    w: ReleaseWorld, args: list[str], token: str, crash: str | None = None
) -> subprocess.CompletedProcess[str]:
    """`factory ops run ...` (L02's CLI) in its own process, with the loop's G03 token."""
    env = _env(w.root, crash) | {"FACTORY_OPS_TOKEN": token}
    return subprocess.run(
        [sys.executable, "-m", "mlops_factory.loops.operations.cli", *args],
        cwd=w.root,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )


# ----------------------------------------------------------------------------- independent oracles


@contextlib.contextmanager
def ledger_db(paths: FactoryPaths) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(paths.control_db, timeout=30)
    try:
        yield conn
    finally:
        conn.close()


def release_ops(paths: FactoryPaths) -> list[tuple[str, str, bool, str]]:
    """(kind, state, active, to_release) of every release operation, in start order (SQL)."""
    with ledger_db(paths) as c:
        rows = c.execute(
            "SELECT kind, state, ended_epoch IS NULL, to_release FROM release_operations"
            " WHERE case_id=? ORDER BY started_epoch, rowid",
            (CASE,),
        ).fetchall()
    return [(str(k), str(s), bool(a), str(t)) for k, s, a, t in rows]


def permit_uses(paths: FactoryPaths) -> list[tuple[str, str]]:
    with ledger_db(paths) as c:
        rows = c.execute("SELECT permit_id, release_id FROM permit_uses WHERE case_id=?", (CASE,)).fetchall()
    return [(str(p), str(r)) for p, r in rows]


def release_records(paths: FactoryPaths) -> list[tuple[str, str]]:
    """(release_id, recorded_by) of every release record in the ledger, in order (SQL on `events`)."""
    with ledger_db(paths) as c:
        rows = c.execute(
            "SELECT detail_json FROM events WHERE entity='release' AND entity_id=?"
            " AND kind='release_recorded' ORDER BY seq",
            (CASE,),
        ).fetchall()
    return [(json.loads(r)["release_id"], json.loads(r)["recorded_by"]) for (r,) in rows]


def route(paths: FactoryPaths) -> tuple[int, str]:
    """(generation, release_id) of the route document, read from its file."""
    doc = json.loads(route_path(paths, CASE).read_text(encoding="utf-8"))
    return int(doc["generation"]), str(doc["release_id"])


def route_request_seqs(paths: FactoryPaths) -> list[int]:
    with ledger_db(paths) as c:
        return [int(s) for (s,) in c.execute("SELECT seq FROM route_requests WHERE case_id=?", (CASE,))]


def budget_rows(paths: FactoryPaths) -> tuple[list[Any], list[Any]]:
    with ledger_db(paths) as c:
        res = c.execute("SELECT * FROM reservations ORDER BY reservation_id").fetchall()
        charges = c.execute("SELECT * FROM charges ORDER BY reservation_id").fetchall()
    return res, charges


def ops_events(paths: FactoryPaths, loop_id: str) -> list[tuple[str, dict[str, Any]]]:
    with ledger_db(paths) as c:
        rows = c.execute(
            "SELECT kind, detail_json FROM events WHERE entity='ops_loop' AND entity_id=? ORDER BY seq",
            (loop_id,),
        ).fetchall()
    return [(str(k), json.loads(d) if d else {}) for k, d in rows]


def kinds(events: list[tuple[str, dict[str, Any]]], kind: str) -> list[dict[str, Any]]:
    return [d for k, d in events if k == kind]


def chain_ok(paths: FactoryPaths) -> bool:
    with Ledger(paths.control_db) as led:
        return led.verify_chain() == []


def worker_pids(root: Path) -> dict[int, list[int]]:
    """Serving worker *processes* of this project by port, as the OS lists them."""
    want = str(root.resolve())
    out: dict[int, list[int]] = {}
    for p in psutil.process_iter():
        try:
            cmd = p.cmdline()
            if WORKER_MODULE not in cmd or p.status() == psutil.STATUS_ZOMBIE:
                continue
            if Path(p.environ().get(ROOT_ENV, "/nonexistent")).resolve().as_posix() != want:
                continue
            port = int(cmd[cmd.index("--port") + 1])
        except (psutil.Error, ValueError, IndexError):
            continue
        out.setdefault(port, []).append(p.pid)
    return {k: sorted(v) for k, v in out.items()}


def answered_by(w: ReleaseWorld, n: int = 3) -> set[tuple[int, str | None]]:
    """(status, X-Factory-Release) of requests through the world's router."""
    assert w.router is not None
    with httpx.Client(base_url=w.router.url, trust_env=False, timeout=30.0) as c:
        return {
            (r.status_code, r.headers.get("x-factory-release"))
            for r in (
                c.post(f"/v1/{CASE}/predict", json={"records": [rec]}) for rec in w.records(n, offset=50)
            )
        }


def wait_gone(pid: int, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                return True
        except psutil.NoSuchProcess:
            return True
        time.sleep(0.1)
    return False


# ----------------------------------------------------------------------------- fixtures


@pytest.fixture(scope="session")
def template(tmp_path_factory: pytest.TempPathFactory) -> Any:
    return shared_template(tmp_path_factory)


@pytest.fixture
def world(template: Any, tmp_path: Path) -> Iterator[ReleaseWorld]:
    w = release_world(template, tmp_path / "world")
    procs = ProcessLauncher(w.paths)
    try:
        yield w
    finally:
        for port in (w.blue_port, w.green_port):  # worker processes a crashed controller left
            with contextlib.suppress(Exception):
                slot = procs.find(CASE, port)
                if slot is not None:
                    slot.stop(2.0)
        w.close()


def failing_green(w: ReleaseWorld) -> tuple[str, str, str]:
    """Blue serves, Green is deployed in-process and then fails every request through the router
    (route records of 10 server errors after the switch): a known failure after a deploy."""
    from mlops_factory.approval.tokens import register_actor
    from mlops_factory.contracts.base import Role

    token = register_actor(w.paths, "ops-loop", Role.agent)  # the loop's own principal (G03 registry)
    blue_c, green_c, _ = w.candidates
    w.establish_blue(blue_c)
    res = w.controller().deploy(green_c, w.approve(green_c), shadow_records=w.records(8))
    assert res.state == "completed", res.reasons
    green = w.launcher.slot_of(green_c)
    assert green is not None
    green.predictor.fail_always = True
    assert {s for s, _ in answered_by(w, 10)} == {500}
    return token, blue_c, green_c


def ops_args(w: ReleaseWorld, stream: str, tmp_path: Path) -> list[str]:
    from mlops_factory.loops.operations.model import ServiceCheck, dump_observations

    assert w.router is not None
    file = tmp_path / f"{stream}.jsonl"
    dump_observations(file, [ServiceCheck(at=datetime.now(UTC))])
    return [
        "run",
        "--case",
        CASE,
        "--stream",
        stream,
        "--observations",
        str(file),
        "--ports",
        f"{w.blue_port},{w.green_port}",
        "--router-url",
        w.router.url,
    ]


# ----------------------------------------------------------------------------- 1. deploy


def test_deploy_crashes_before_switch_and_after_record_converge_to_one_release(
    world: ReleaseWorld, record_property: Any
) -> None:
    w, paths = world, world.paths
    blue_c, green_c, _ = w.candidates
    blue_rel, green_rel = rel(blue_c), rel(green_c)
    w.establish_blue(blue_c)
    assert answered_by(w) == {(200, blue_rel)}
    permit = w.approve(green_c)
    budget0, seqs0 = budget_rows(paths), route_request_seqs(paths)
    procs = ProcessLauncher(paths)

    # (a) the deploy process dies after the permit was admitted, right before the switch
    p1 = deploy_process(w, green_c, permit, CRASH_BEFORE_SWITCH)
    assert p1.returncode == CRASHED, p1.stderr[-2000:]
    assert release_ops(paths) == [("deploy", "admitted", True, green_rel)]
    assert route(paths) == (0, blue_rel) and permit_uses(paths) == []
    assert release_records(paths) == [(blue_rel, "supervisor")]
    (orphan,) = worker_pids(w.root)[w.green_port]  # its Green worker process outlived it
    t0 = time.monotonic()
    (undone,) = w.controller(launcher=procs).reconcile()
    record_property("q01_deploy_before_switch_reconcile_s", round(time.monotonic() - t0, 4))
    assert undone.state == "aborted"
    assert release_ops(paths) == [("deploy", "aborted", False, green_rel)]
    assert wait_gone(orphan) and w.green_port not in worker_pids(w.root)
    assert route(paths) == (0, blue_rel) and permit_uses(paths) == []  # never switched: not used
    assert answered_by(w) == {(200, blue_rel)}

    # (b) the same permit: the next deploy process dies after the release record (the commit point)
    p2 = deploy_process(w, green_c, permit, CRASH_AFTER_RECORD)
    assert p2.returncode == CRASHED, p2.stderr[-2000:]
    assert release_ops(paths)[-1] == ("deploy", "recorded", True, green_rel)
    assert route(paths) == (1, green_rel) and permit_uses(paths) == [(permit, green_rel)]
    assert release_records(paths) == [(blue_rel, "supervisor"), (green_rel, "release-controller")]
    (green_pid,) = worker_pids(w.root)[w.green_port]
    t0 = time.monotonic()
    (finished,) = w.controller(launcher=procs).reconcile()
    record_property("q01_deploy_after_record_reconcile_s", round(time.monotonic() - t0, 4))
    assert finished.state == "completed"
    assert release_ops(paths) == [
        ("deploy", "aborted", False, green_rel),
        ("deploy", "completed", False, green_rel),
    ]
    # one logical result: recorded and routed once, the same Green process (adopted, not restarted)
    assert route(paths) == (1, green_rel)
    assert release_records(paths) == [(blue_rel, "supervisor"), (green_rel, "release-controller")]
    assert permit_uses(paths) == [(permit, green_rel)]
    assert worker_pids(w.root) == {w.green_port: [green_pid]}
    assert answered_by(w) == {(200, green_rel)}

    # a resend changes nothing: the permit is used, a second reconcile finds nothing to finish
    with pytest.raises(ReleaseRefused):
        w.controller(launcher=procs).deploy(green_c, permit, shadow_records=w.records(8))
    assert all(
        r.state != "completed" or r.kind == "reconcile" for r in w.controller(launcher=procs).reconcile()
    )
    assert [(k, s) for k, s, _a, _t in release_ops(paths) if k != "reconcile"] == [
        ("deploy", "aborted"),
        ("deploy", "completed"),
    ]
    assert route(paths) == (1, green_rel) and permit_uses(paths) == [(permit, green_rel)]
    assert set(seqs0) <= set(route_request_seqs(paths))  # no route record lost
    assert budget_rows(paths) == budget0 and chain_ok(paths)


# ----------------------------------------------------------------------------- 2. ops loop x release


def test_ops_rollback_killed_at_each_boundary_converges_to_one_rollback(
    world: ReleaseWorld, tmp_path: Path, record_property: Any
) -> None:
    from mlops_factory.loops.operations.store import loop_id

    w, paths = world, world.paths
    token, blue_c, green_c = failing_green(w)
    blue_rel, green_rel = rel(blue_c), rel(green_c)
    stream = "q01-rollback"
    lid = loop_id(CASE, stream)
    args = ops_args(w, stream, tmp_path)
    budget0, seqs0 = budget_rows(paths), route_request_seqs(paths)
    deployed = [("deploy", "completed", False, green_rel)]
    assert release_ops(paths) == deployed and route(paths) == (1, green_rel)

    # (a) killed right after the rollback was decided (the decision is durable, nothing started)
    p1 = ops_process(w, args, token, crash="ops_after_observed")
    assert p1.returncode == CRASHED, p1.stderr[-2000:]
    ev = ops_events(paths, lid)
    (obs,) = kinds(ev, "observed")
    assert (obs["action"]["kind"], obs["action"]["status"]) == ("rollback", "pending")
    assert obs["action"]["to_release"] == blue_rel and kinds(ev, "effect_started") == []
    assert release_ops(paths) == deployed and route(paths) == (1, green_rel)

    # (b) the restart asks the policy again, records `effect_started`, and is killed before the call
    p2 = ops_process(w, args, token, crash="ops_effect_started")
    assert p2.returncode == CRASHED, p2.stderr[-2000:]
    ev = ops_events(paths, lid)
    assert len(kinds(ev, "effect_started")) == 1 and kinds(ev, "effect") == []
    assert release_ops(paths) == deployed and route(paths) == (1, green_rel)

    # (c) the next restart reconciles the started effect (no rollback recorded since it started), calls
    #     the release controller, which is killed after the rollback record, before the route moved
    p3 = ops_process(w, args, token, crash=CRASH_ROLLBACK_AFTER_RECORD)
    assert p3.returncode == CRASHED, p3.stderr[-2000:]
    assert release_ops(paths) == [*deployed, ("rollback", "recorded", True, blue_rel)]
    assert release_records(paths)[-1] == (blue_rel, "release-rollback")
    assert route(paths) == (1, green_rel)  # recorded, not yet routed
    ev = ops_events(paths, lid)
    assert len(kinds(ev, "effect_started")) == 1 and kinds(ev, "effect") == []

    # (d) a loop restart before anyone reconciled the release: the controller's operation is still
    #     open, so the effect stays pending - no second rollback is started
    p4 = ops_process(w, args, token)
    assert p4.returncode == 0, p4.stderr[-2000:]
    assert release_ops(paths) == [*deployed, ("rollback", "recorded", True, blue_rel)]
    assert kinds(ops_events(paths, lid), "effect") == []

    # (e) the release controller reconciles (as a supervisor start or `factory release reconcile`
    #     would), then the loop reconciles its effect from the controller's operation record
    t0 = time.monotonic()
    (done,) = w.controller().reconcile()
    assert (done.kind, done.state) == ("rollback", "completed")
    p5 = ops_process(w, args, token)
    record_property("q01_ops_rollback_recovery_s", round(time.monotonic() - t0, 4))
    assert p5.returncode == 0, p5.stderr[-2000:]
    ev = ops_events(paths, lid)
    (effect,) = kinds(ev, "effect")
    assert (effect["kind"], effect["status"], effect["release_id"]) == ("rollback", "done", blue_rel)
    assert effect["reconciled"] == "from the release controller's operation record"
    assert len(kinds(ev, "effect_started")) == 1 and len(kinds(ev, "observed")) == 1
    assert len(kinds(ev, "resumed")) == 3  # three processes died holding the loop

    # one logical result: one rollback operation and record, one generation step, Blue answers
    rollbacks = [o for o in release_ops(paths) if o[0] == "rollback"]
    assert rollbacks == [("rollback", "completed", False, blue_rel)]
    assert [r for r in release_records(paths) if r[1] == "release-rollback"] == [
        (blue_rel, "release-rollback")
    ]
    assert route(paths) == (2, blue_rel) and releases.current_release(paths, CASE) == blue_rel
    assert answered_by(w) == {(200, blue_rel)}

    # a replay of the same observations and a release reconcile change nothing
    p6 = ops_process(w, args, token)
    assert p6.returncode == 0 and json.loads(p6.stdout)["new"] == 0
    w.controller().reconcile()
    assert [o for o in release_ops(paths) if o[0] != "reconcile"] == [
        *deployed,
        ("rollback", "completed", False, blue_rel),
    ]
    assert route(paths) == (2, blue_rel) and len(kinds(ops_events(paths, lid), "effect")) == 1
    assert set(seqs0) <= set(route_request_seqs(paths))  # no route record lost
    assert budget_rows(paths) == budget0 and chain_ok(paths)


def test_ops_loop_killed_after_the_rollback_reconciles_instead_of_repeating(
    world: ReleaseWorld, tmp_path: Path, record_property: Any
) -> None:
    from mlops_factory.loops.operations.store import loop_id

    w, paths = world, world.paths
    token, blue_c, green_c = failing_green(w)
    blue_rel, green_rel = rel(blue_c), rel(green_c)
    stream = "q01-after-effect"
    lid = loop_id(CASE, stream)
    args = ops_args(w, stream, tmp_path)
    budget0, seqs0 = budget_rows(paths), route_request_seqs(paths)

    # the release controller rolled back (route, record, operation completed); the loop process dies
    # before it recorded the result
    p1 = ops_process(w, args, token, crash="ops_after_effect")
    assert p1.returncode == CRASHED, p1.stderr[-2000:]
    after_crash = release_ops(paths)
    assert after_crash == [
        ("deploy", "completed", False, green_rel),
        ("rollback", "completed", False, blue_rel),
    ]
    assert route(paths) == (2, blue_rel)
    ev = ops_events(paths, lid)
    assert len(kinds(ev, "effect_started")) == 1 and kinds(ev, "effect") == []

    t0 = time.monotonic()
    p2 = ops_process(w, args, token)
    record_property("q01_ops_after_effect_reconcile_s", round(time.monotonic() - t0, 4))
    assert p2.returncode == 0, p2.stderr[-2000:]
    ev = ops_events(paths, lid)
    (effect,) = kinds(ev, "effect")
    assert (effect["status"], effect["release_id"]) == ("done", blue_rel)
    assert effect["reconciled"] == "from the release controller's operation record"
    assert release_ops(paths) == after_crash  # never a second rollback
    assert route(paths) == (2, blue_rel)  # no further generation
    assert [r for r in release_records(paths) if r[1] == "release-rollback"] == [
        (blue_rel, "release-rollback")
    ]
    assert answered_by(w) == {(200, blue_rel)}
    p3 = ops_process(w, args, token)
    assert p3.returncode == 0 and json.loads(p3.stdout)["new"] == 0
    assert release_ops(paths) == after_crash and len(kinds(ops_events(paths, lid), "effect")) == 1
    assert set(seqs0) <= set(route_request_seqs(paths))
    assert budget_rows(paths) == budget0 and chain_ok(paths)
