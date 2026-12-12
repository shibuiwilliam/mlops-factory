"""S08: the supervisor (S04) and the release controller (S05) together, as real processes.

Every test runs on a fresh copy of G03's approval template (`testing.kits.approval`): a temporary anomaly
project of synthetic fixture readings (structure checks only, never performance evidence) with three
candidates that passed the G02 intake; the loss assumption and the fixture evaluation contract are
decided only inside that copy, and permits are issued there by the model operator's in-memory token
through the real `PermitDesk`. The first release is recorded as the supervisor records it (with the
world's clock) and a supervisor *process* serves it: its review page, its worker (Blue) and its
router are real processes on free loopback ports. Green workers are real `serving.worker` processes
started by the release controller (`ProcessLauncher`); a crashing controller is a real process that
ends with `os._exit(137)` at a named crash point.

What runs is observed independently of the manifest and the slot records: the processes of this
user whose command line is `mlops_factory.serving.worker` and whose environment names this project,
their `--port`, and each port's `/readyz`. Client requests go through the supervisor's router. The
test signals only its own supervisor processes and its own sleepers; everything else is stopped by
the code under test (`stop_runtime` is also the cleanup, which only touches processes proven ours).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import psutil
import pytest

from mlops_factory.control.budget import STOP_FLAG, Budget, stop_all
from mlops_factory.control.executor import Executor
from mlops_factory.control.ledger import Ledger
from mlops_factory.paths import FactoryPaths
from mlops_factory.release.checks import get_json, wait_ready
from mlops_factory.release.controller import CRASH_AFTER_ROUTE
from mlops_factory.release.slots import CRASH_SLOT_AFTER_SPAWN, ProcessLauncher, SlotBusy
from mlops_factory.release.store import ReleaseStore
from mlops_factory.runtime import manifest as manifest_module
from mlops_factory.runtime import releases
from mlops_factory.runtime import router as rt
from mlops_factory.runtime.manifest import (
    ROOT_ENV,
    TOKEN_ENV,
    ProcessEntry,
    SlotRecord,
    claim_slot,
    is_owned,
    layout,
    listening,
    now,
    pid_state,
    read_manifest,
    read_slot,
    remove_slot,
    slot_path,
    slot_process,
    slot_records,
    write_slot,
)
from mlops_factory.runtime.supervisor import (
    EXIT_BUSY,
    EXIT_FAIL,
    EXIT_OK,
    EXIT_WAITING_HUMAN,
    Ports,
    StartOptions,
    Supervisor,
    stop_runtime,
)
from mlops_factory.testing.kits.approval import shared_template
from mlops_factory.testing.kits.release import (
    CASE,
    ReleaseWorld,
    SupervisorProcess,
    free_ports,
    release_world,
    start_supervisor,
)
from mlops_factory.tracking.server import port_in_use

pytestmark = [pytest.mark.slow, pytest.mark.timeout(600)]

WORKER_MODULE = "mlops_factory.serving.worker"
IMPOSTOR = r"""
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

port, candidate = int(sys.argv[1]), sys.argv[2]


class H(BaseHTTPRequestHandler):
    def _send(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send({"status": "ready", "case": "anomaly_demo", "candidate": candidate})

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self._send({"candidate": candidate, "predictions": []})

    def log_message(self, *args):
        pass


HTTPServer(("127.0.0.1", port), H).serve_forever()
"""
CONTROLLER = r"""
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


def worker_processes(root: Path) -> dict[int, list[int]]:
    """What runs, seen from the OS: port -> pids of this project's serving workers."""
    want = str(root.resolve())
    out: dict[int, list[int]] = {}
    for p in psutil.process_iter():
        try:
            cmd = p.cmdline()
            if WORKER_MODULE not in cmd or p.status() == psutil.STATUS_ZOMBIE:
                continue
            env = p.environ()
            if Path(env.get(ROOT_ENV, "/nonexistent")).resolve().as_posix() != want:
                continue
            port = int(cmd[cmd.index("--port") + 1])
        except (psutil.Error, ValueError, IndexError):
            continue
        out.setdefault(port, []).append(p.pid)
    return {k: sorted(v) for k, v in sorted(out.items())}


class Stack:
    """A release world with a supervisor process on it (ports: review, router, Blue, Green)."""

    def __init__(self, w: ReleaseWorld, tmp_path: Path) -> None:
        self.w = w
        self.tmp_path = tmp_path
        review, router = free_ports(2)
        self.ports = {"review": review, "router": router, "worker": w.blue_port, "green": w.green_port}
        self.blue, self.green = w.blue_port, w.green_port
        self.sups: list[SupervisorProcess] = []
        self.launcher = ProcessLauncher(w.paths)

    @property
    def paths(self) -> Any:
        return self.w.paths

    @property
    def router_url(self) -> str:
        return f"http://127.0.0.1:{self.ports['router']}"

    def start(self, *extra: str) -> SupervisorProcess:
        err = self.tmp_path / f"supervisor-{len(self.sups)}.err"
        sup = start_supervisor(self.paths, ports=self.ports, err=err, extra=extra)
        self.sups.append(sup)
        return sup

    def controller(self, **over: Any) -> Any:
        settings: dict[str, Any] = {"router_url": self.router_url, "grace_s": 5.0, "launcher": self.launcher}
        settings.update(over)
        return self.w.controller(**settings)

    def crashing_controller(self, candidate: str, permit: str, crash_at: str) -> None:
        """A release controller *process* that deploys and dies (`os._exit(137)`) at `crash_at`."""
        args = {
            "root": str(self.w.root),
            "now": self.w.approval.clock().isoformat(),
            "ports": [self.blue, self.green],
            "router": self.router_url,
            "candidate": candidate,
            "permit": permit,
            "records": self.w.records(8),
        }
        env = {**os.environ, "FACTORY_CRASH_AT": crash_at, "FACTORY_NO_NETWORK": "1"}
        proc = subprocess.run(
            [sys.executable, "-c", CONTROLLER, json.dumps(args)],
            env=env,
            capture_output=True,
            timeout=600,
            check=False,
        )
        assert proc.returncode == 137, (proc.stdout.decode(errors="replace")[-3000:], proc.stderr[-3000:])

    def manifest_slots(self) -> dict[int, ProcessEntry]:
        man = read_manifest(self.paths)
        assert man is not None
        return {s.port: s for s in man.live_slots()}

    def check_slots(self, expected: dict[int, str], timeout: float = 60.0) -> dict[int, ProcessEntry]:
        """The runtime manifest lists exactly the slot workers that run (port, pid, candidate), each
        is ours, listens on its port, answers `/readyz` for its candidate and has its record."""
        deadline = time.monotonic() + timeout
        while True:
            live = self.manifest_slots()
            real = worker_processes(self.w.root)
            listed = {p: s.candidate for p, s in live.items()}
            if listed == expected and {p: [s.pid] for p, s in live.items()} == real:
                ready = {p: get_json(f"http://127.0.0.1:{p}/readyz") for p in live}
                if all(st == 200 and body["candidate"] == expected[p] for p, (st, body) in ready.items()):
                    break  # (a worker may still warm up: e.g. one whose starter died right after the spawn)
            assert time.monotonic() < deadline, (listed, {p: s.pid for p, s in live.items()}, real)
            time.sleep(0.2)
        for port, s in live.items():
            assert is_owned(s, self.w.root) and listening(s, self.w.root), port
            rec = read_slot(self.paths, CASE, port)
            assert rec is not None and rec.process is not None
            assert (rec.process.pid, rec.token, rec.candidate) == (s.pid, s.token, expected[port])
        return live

    def answers(self, release_id: str, candidate: str, n: int = 3) -> None:
        """Requests through the supervisor's router are answered by that release."""
        records = self.w.records(2, offset=40)
        with httpx.Client(base_url=self.router_url, trust_env=False, timeout=30.0) as c:
            for _ in range(n):
                r = c.post(f"/v1/{CASE}/predict", json={"records": records})
                assert r.status_code == 200, r.text
                assert r.headers["x-factory-release"] == release_id
                assert r.json()["candidate"] == candidate

    def route_and_record(self) -> tuple[int, str, str | None]:
        doc = rt.read_route(self.paths, CASE)
        assert doc is not None
        return doc.generation, doc.release_id, releases.current_release(self.paths, CASE)

    def operations(self) -> list[Any]:
        with ReleaseStore(self.paths) as store:
            return store.operations(CASE)

    def cleanup(self) -> None:
        for sup in self.sups:
            if sup.alive():
                with contextlib.suppress(Exception):
                    sup.stop(signal.SIGTERM, timeout=120)
        with contextlib.suppress(Exception):
            stop_runtime(self.paths, timeout_s=60, grace_s=5)


@pytest.fixture(scope="session")
def template(tmp_path_factory: pytest.TempPathFactory) -> Any:
    return shared_template(tmp_path_factory)


@pytest.fixture
def stack(template: Any, tmp_path: Path) -> Iterator[Stack]:
    w = release_world(template, tmp_path, router=False)
    s = Stack(w, tmp_path)
    try:
        yield s
    finally:
        s.cleanup()
        w.close()


@pytest.fixture
def sleeper() -> Iterator[Callable[..., subprocess.Popen[bytes]]]:
    """Unrelated processes of the same user (started and stopped by the test itself)."""
    procs: list[subprocess.Popen[bytes]] = []

    def start(env: dict[str, str] | None = None) -> subprocess.Popen[bytes]:
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(600)"],
            env={**os.environ, **(env or {})},
            start_new_session=True,
        )
        procs.append(proc)
        return proc

    yield start
    for proc in procs:
        if proc.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)  # its own session: the group is only ours
        proc.wait(30)


def gone(pid: int, create_time: float) -> bool:
    return pid_state(pid, create_time) == "gone"


def wait_for(cond: Callable[[], Any], what: str, timeout: float = 60.0) -> Any:
    deadline = time.monotonic() + timeout
    while not (got := cond()):
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.05)
    return got


def zombie_children(pid: int) -> list[int]:
    try:
        return [c.pid for c in psutil.Process(pid).children() if c.status() == psutil.STATUS_ZOMBIE]
    except psutil.Error:
        return []


FAKE_WORKER = """
import socket, sys, time
args = sys.argv[1:]
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", int(args[args.index("--port") + 1])))
s.listen(8)
time.sleep(600)
"""


def fake_worker_package(base: Path) -> Path:
    """A directory whose `mlops_factory.serving.worker` only listens on its --port: run with it as
    the working directory, a process gets a serving worker's command line without loading a model."""
    serving = base / "fakepkg" / "mlops_factory" / "serving"
    serving.mkdir(parents=True)
    (serving.parent / "__init__.py").write_text("")
    (serving / "__init__.py").write_text("")
    (serving / "worker.py").write_text(FAKE_WORKER)
    return base / "fakepkg"


class GatedLauncher:
    """A ProcessLauncher whose `start` waits for the test (the operation is live meanwhile)."""

    def __init__(self, inner: ProcessLauncher) -> None:
        self.inner = inner
        self.entered = threading.Event()
        self.go = threading.Event()

    def start(self, case: str, candidate: str, port: int) -> Any:
        self.entered.set()
        assert self.go.wait(180)
        return self.inner.start(case, candidate, port)

    def find(self, case: str, port: int) -> Any:
        return self.inner.find(case, port)


# ----------------------------------------------------------------------------- S08-S1


def test_three_releases_under_a_running_supervisor(stack: Stack) -> None:
    w = stack.w
    a, b, c = w.candidates
    shadow = w.records(8)
    w.record_first_release(a)
    sup = stack.start()
    running = sup.wait_state("running")
    assert (running["release_id"], running["release_source"]) == (rel(a), "recorded")
    first = stack.check_slots({stack.blue: a})
    man = read_manifest(stack.paths)
    assert man is not None and man.green_port == stack.green
    own = man.entry("worker")
    assert own is not None and first[stack.blue].pid == own.pid  # the supervisor's worker is a slot
    assert first[stack.blue].started_by == "supervisor"
    stack.answers(rel(a), a)

    ctl = stack.controller()
    # deploy 1: Green next to the supervisor's Blue
    r1 = ctl.deploy(b, w.approve(b), shadow_records=shadow)
    assert r1.state == "completed", r1
    second = stack.check_slots({stack.blue: a, stack.green: b})
    assert second[stack.blue].pid == own.pid and second[stack.green].started_by == "release-controller"
    stack.answers(rel(b), b)

    # deploy 2: Blue is the supervisor's own worker; it is retired (not SlotBusy) and the run goes on
    r2 = ctl.deploy(c, w.approve(c), shadow_records=shadow)
    assert r2.state == "completed", r2
    with ReleaseStore(stack.paths) as store:
        retired = [e["detail"] for e in store.events(r2.op_id) if "stopped_retained_slot" in e["detail"]]
    assert retired == [
        {"stopped_retained_slot": stack.blue, "end": "stopped", "slot_started_by": "supervisor"}
    ]
    third = stack.check_slots({stack.blue: c, stack.green: b})
    assert gone(own.pid, own.create_time) and third[stack.green].pid == second[stack.green].pid
    stack.answers(rel(c), c)
    assert sup.alive()
    man = read_manifest(stack.paths)
    assert man is not None and man.state == "running"
    worker = man.entry("worker")
    assert worker is not None and worker.end == "stopped"  # retired, not failed

    # rollback: back to B on the retained Green; no worker is started
    r3 = ctl.rollback(reason="s08 rollback under the supervisor")
    assert r3.state == "completed" and r3.detail["router_confirmed"] is True, r3
    after = stack.check_slots({stack.blue: c, stack.green: b})
    assert {p: s.pid for p, s in after.items()} == {p: s.pid for p, s in third.items()}
    stack.answers(rel(b), b)
    gen, route_rel, recorded = stack.route_and_record()
    assert route_rel == recorded == rel(b)
    deadline = time.monotonic() + 30
    while (m := read_manifest(stack.paths)) is not None and (
        m.release is None or (m.release.release_id, m.release.route_generation) != (rel(b), gen)
    ):
        assert time.monotonic() < deadline, m.release
        time.sleep(0.2)
    assert [r.release_id for r in releases.history(stack.paths, CASE)] == [rel(a), rel(b), rel(c), rel(b)]
    assert sup.alive() and sup.last()["state"] == "running"

    # stopping the supervisor stops every slot worker, also those the controller started
    assert sup.stop(signal.SIGTERM) == EXIT_OK
    final = sup.last()
    assert final["state"] == "stopped" and final["stopped"] == {
        "router": "stopped",
        "worker": "stopped",
        "review": "stopped",
    }
    assert final["slots"] == {str(stack.blue): "stopped", str(stack.green): "stopped"}
    for s in after.values():
        assert gone(s.pid, s.create_time)
    assert worker_processes(w.root) == {}
    assert (
        read_slot(stack.paths, CASE, stack.blue) is None and read_slot(stack.paths, CASE, stack.green) is None
    )
    assert not any(port_in_use("127.0.0.1", p) for p in stack.ports.values())
    end = read_manifest(stack.paths)
    assert end is not None and end.state == "stopped" and all(s.end == "stopped" for s in end.slots)


# ----------------------------------------------------------------------------- S08-S2


def test_restarted_supervisor_adopts_slots_and_converges_the_route(stack: Stack) -> None:
    w = stack.w
    a, b, c = w.candidates
    w.record_first_release(a)
    sup1 = stack.start()
    run1 = sup1.wait_state("running")
    r1 = stack.controller().deploy(b, w.approve(b), shadow_records=w.records(8))
    assert r1.state == "completed", r1
    stack.check_slots({stack.blue: a, stack.green: b})

    # a controller process switches the route to C and dies before C is recorded
    stack.crashing_controller(c, w.approve(c), CRASH_AFTER_ROUTE)
    gen, route_rel, recorded = stack.route_and_record()
    assert (route_rel, recorded) == (rel(c), rel(b))  # the route differs from the record
    before = stack.check_slots({stack.blue: c, stack.green: b})  # the running supervisor adopted C
    assert sup1.alive()

    # the supervisor dies; its review, router and the slot workers keep running
    man1 = read_manifest(stack.paths)
    assert man1 is not None
    services = {e.role: e for e in man1.processes if e.end is None}
    assert set(services) == {"review", "router"} and all(is_owned(e, w.root) for e in services.values())
    sup1.kill()
    assert worker_processes(w.root) == {
        stack.blue: [before[stack.blue].pid],
        stack.green: [before[stack.green].pid],
    }

    sup2 = stack.start()
    run2 = sup2.wait_state("running")
    assert run2["run_id"] != run1["run_id"]
    assert (run2["release_id"], run2["release_source"]) == (rel(b), "recorded")
    # the route followed the record (reconcile took the abandoned deploy over), one generation on
    gen2, route_rel2, recorded2 = stack.route_and_record()
    assert (gen2, route_rel2, recorded2) == (gen + 1, rel(b), rel(b))
    assert run2["route_generation"] == gen2
    deploy_c = next(o for o in reversed(stack.operations()) if o.to_release == rel(c))
    assert (
        deploy_c.state == "rolled_back" and deploy_c.detail.get("recovered") is True and not deploy_c.active
    )
    # Green was adopted, never started twice; C's worker was stopped with the undone deploy
    after = stack.check_slots({stack.green: b})
    assert after[stack.green].pid == before[stack.green].pid
    blue_c = before[stack.blue]
    assert gone(blue_c.pid, blue_c.create_time) and read_slot(stack.paths, CASE, stack.blue) is None
    man2 = read_manifest(stack.paths)
    assert man2 is not None and man2.run_id == run2["run_id"]
    assert [e.role for e in man2.processes] == ["review", "router"]  # no worker was started
    assert run2["urls"]["worker"] == f"http://127.0.0.1:{stack.green}"
    for e in services.values():  # the dead run's services were stopped (they were provably ours)
        assert gone(e.pid, e.create_time), e.role
    stack.answers(rel(b), b)

    assert sup2.stop(signal.SIGTERM) == EXIT_OK
    assert sup2.last()["slots"] == {str(stack.green): "stopped"}
    assert worker_processes(w.root) == {}


# ----------------------------------------------------------------------------- S08-S3


def test_stop_ends_every_owned_slot_and_spares_foreign_processes(
    stack: Stack, sleeper: Callable[..., subprocess.Popen[bytes]], tmp_path: Path
) -> None:
    w = stack.w
    a, b, _c = w.candidates
    w.record_first_release(a)
    sup = stack.start()
    sup.wait_state("running")
    assert stack.controller().deploy(b, w.approve(b), shadow_records=w.records(8)).state == "completed"
    ours = stack.check_slots({stack.blue: a, stack.green: b})

    # not ours: an unrelated process, another project's runtime child named by a copied slot record,
    # and a process on a pid that a stale slot record names with another start time (pid reuse)
    unrelated = sleeper()
    other_token = secrets.token_hex(16)
    other = sleeper({TOKEN_ENV: other_token, ROOT_ENV: str(tmp_path / "another-project")})
    reused = sleeper()
    copied_port, stale_port = free_ports(2)

    def record(port: int, pid: int, token: str, create_time: float) -> None:
        t = now()
        entry = ProcessEntry(
            role="worker",
            pid=pid,
            create_time=create_time,
            port=port,
            url=f"http://127.0.0.1:{port}",
            token_env=TOKEN_ENV,
            token=token,
            started_at=t,
            candidate=a,
        )
        write_slot(
            stack.paths,
            SlotRecord(
                case=CASE,  # type: ignore[arg-type]
                port=port,
                candidate=a,
                token_env=TOKEN_ENV,
                token=token,
                started_by="release-controller",
                intended_at=t,
                process=entry,
            ),
        )

    record(copied_port, other.pid, other_token, psutil.Process(other.pid).create_time())
    record(stale_port, reused.pid, secrets.token_hex(16), psutil.Process(reused.pid).create_time() - 5.0)
    copied, stale = (read_slot(stack.paths, CASE, p) for p in (copied_port, stale_port))
    assert copied is not None and slot_process(stack.paths, copied)[0] == "foreign"
    assert stale is not None and slot_process(stack.paths, stale)[0] == "not_owned"

    # `make stop`: the kill switch (the supervisor stops itself), then the runtime stop
    with Ledger(stack.paths.control_db) as led:
        stop_all(led, Budget(led), Executor(led, stack.paths, {}), actor="operator", reason="s08 stop")
    report = stop_runtime(stack.paths, grace_s=5.0)
    assert sup.proc.wait(120) == EXIT_OK
    final = sup.last()
    assert final["state"] == "stopped" and final["slots"] == {
        str(stack.blue): "stopped",
        str(stack.green): "stopped",
    }
    assert report.slots == {f"{CASE}:{copied_port}": "foreign", f"{CASE}:{stale_port}": "not_owned"}
    for s in ours.values():
        assert gone(s.pid, s.create_time)
    assert worker_processes(w.root) == {}
    assert not any(port_in_use("127.0.0.1", p) for p in stack.ports.values())
    man = read_manifest(stack.paths)
    assert man is not None and man.state == "stopped" and all(s.end == "stopped" for s in man.slots)
    assert [p.poll() for p in (unrelated, other, reused)] == [None, None, None]
    assert (
        slot_path(stack.paths, CASE, copied_port).exists()
        and slot_path(stack.paths, CASE, stale_port).exists()
    )

    # a Green the release controller started without any supervisor: `make stop` stops it as well
    lone = ProcessLauncher(w.paths).start(CASE, b, stack.green)
    wait_ready(lone, case=CASE, timeout_s=120)
    assert worker_processes(w.root) == {stack.green: [lone.entry.pid]}
    report = stop_runtime(stack.paths, grace_s=5.0)
    assert report.slots[f"{CASE}:{stack.green}"] == "stopped"
    assert (
        gone(lone.entry.pid, lone.entry.create_time)
        and lone.popen is not None
        and lone.popen.wait(30) is not None
    )
    assert worker_processes(w.root) == {} and read_slot(stack.paths, CASE, stack.green) is None
    assert [p.poll() for p in (unrelated, other, reused)] == [None, None, None]

    # a start next to a copied slot record whose worker still runs is refused; nothing is touched
    opts = StartOptions(
        case=CASE,
        ports=Ports(5001, stack.ports["review"], stack.blue, stack.ports["router"], stack.green),
        mlflow=False,
    )
    out, err = io.StringIO(), io.StringIO()
    assert Supervisor(stack.paths, opts, out=out, err=err).run() == EXIT_BUSY
    (refused,) = [json.loads(line) for line in out.getvalue().splitlines()]
    reason = refused["reason"]
    assert refused["state"] == "refused" and "another project" in reason and "copied" in reason
    assert f"{CASE}-{copied_port}.json" in reason and "make stop" not in reason
    assert "starting" not in err.getvalue() and other.poll() is None
    with Ledger(stack.paths.control_db) as led:
        Budget(led).set_flag(STOP_FLAG, "0", actor="operator", reason="s08 resume")


# ----------------------------------------------------------------------------- S08-S4


def test_crash_between_slot_start_and_manifest_is_recovered(stack: Stack) -> None:
    w = stack.w
    a, b, _c = w.candidates
    w.record_first_release(a)
    sup1 = stack.start()
    sup1.wait_state("running")
    blue = stack.check_slots({stack.blue: a})[stack.blue]

    # the controller process dies right after it spawned Green, before Green's record is complete
    permit = w.approve(b)
    stack.crashing_controller(b, permit, CRASH_SLOT_AFTER_SPAWN)
    intent = read_slot(stack.paths, CASE, stack.green)
    running = worker_processes(w.root)
    assert running.get(stack.blue) == [blue.pid] and len(running.get(stack.green, [])) == 1
    orphan = running[stack.green][0]
    (op,) = [o for o in stack.operations() if o.kind == "deploy"]
    assert op.active and op.state == "started" and op.port == stack.green and not op.owner_alive()
    assert intent is not None and intent.started_by == "release-controller"
    # (the running supervisor may already have completed the intent; either way it names the orphan)
    assert intent.process is None or intent.process.pid == orphan

    # the running supervisor finds the worker by its slot token and lists it: owned, not orphaned
    listed = stack.check_slots({stack.blue: a, stack.green: b})
    assert listed[stack.green].pid == orphan and listed[stack.blue].pid == blue.pid
    assert stack.route_and_record() == (0, rel(a), rel(a))

    # restart: the abandoned deploy is undone and its worker stopped; Blue is adopted, not restarted
    sup1.kill()
    sup2 = stack.start()
    run2 = sup2.wait_state("running")
    assert (run2["release_id"], run2["route_generation"]) == (rel(a), 0)
    (done,) = [o for o in stack.operations() if o.op_id == op.op_id]
    assert done.state == "aborted" and done.detail.get("recovered") is True and not done.active
    after = stack.check_slots({stack.blue: a})
    assert after[stack.blue].pid == blue.pid
    assert worker_processes(w.root) == {stack.blue: [blue.pid]}  # no duplicate, no orphan
    assert read_slot(stack.paths, CASE, stack.green) is None and not port_in_use("127.0.0.1", stack.green)
    assert stack.route_and_record() == (0, rel(a), rel(a))
    with ReleaseStore(stack.paths) as store:
        assert store.permit_use_reason(permit) is None  # never switched: the permit is not used
    stack.answers(rel(a), a)

    # the same permit deploys B now: exactly one Green worker, listed in the manifest
    res = stack.controller().deploy(b, permit, shadow_records=w.records(8))
    assert res.state == "completed", res
    final = stack.check_slots({stack.blue: a, stack.green: b})
    assert final[stack.green].pid != orphan and final[stack.blue].pid == blue.pid
    stack.answers(rel(b), b)
    assert sup2.stop(signal.SIGTERM) == EXIT_OK
    assert worker_processes(w.root) == {}


# ----------------------------------------------------------------------------- regression (S08 change)


def test_route_worker_gone_beyond_the_grace_fails_the_run(stack: Stack) -> None:
    """A slot worker that ends on its own no longer fails the run at once (a guard or a human may
    roll back meanwhile); if the route's worker stays gone beyond `--slot-grace-s`, the run fails
    and stops everything it owns, as before S08."""
    w = stack.w
    a = w.candidates[0]
    w.record_first_release(a)
    sup = stack.start("--slot-grace-s", "5")
    sup.wait_state("running")
    blue = stack.check_slots({stack.blue: a})[stack.blue]
    os.kill(blue.pid, signal.SIGKILL)  # the route's worker dies on its own (nobody retired it)
    deadline = time.monotonic() + 30
    while True:
        man = read_manifest(stack.paths)
        worker = None if man is None else man.entry("worker")
        if worker is not None and worker.end is not None:
            break
        assert time.monotonic() < deadline and sup.alive(), sup.stderr()
        time.sleep(0.05)
    assert worker.end == "gone" and sup.alive()  # recorded as gone, the run waits for a rollback
    assert sup.proc.wait(60) == EXIT_FAIL
    final = sup.last()
    assert final["state"] == "failed" and "did not move within 5s" in final["reason"]
    assert final["stopped"] == {"router": "stopped", "worker": "gone", "review": "stopped"}
    assert worker_processes(w.root) == {} and read_slot(stack.paths, CASE, stack.blue) is None
    assert not any(port_in_use("127.0.0.1", p) for p in stack.ports.values())
    assert stack.route_and_record() == (0, rel(a), rel(a))  # the record and the route are kept


# ----------------------------------------------------------------------------- review findings (S08)


def test_a_slot_record_is_claimed_never_overwritten(stack: Stack) -> None:
    """Finding 1: a starter writes its record only when the port has no record or its worker is
    gone; a record of a still spawning or running worker (another controller's or the supervisor's)
    is SlotBusy and stays as it is - no second worker is started on the port."""
    w = stack.w
    a, b, _c = w.candidates
    port = stack.green
    intent = SlotRecord(
        case=CASE,  # type: ignore[arg-type]
        port=port,
        candidate=a,
        token_env=TOKEN_ENV,
        token=secrets.token_hex(16),
        started_by="supervisor",
        intended_at=now(),
    )
    write_slot(stack.paths, intent)  # another starter is about to spawn its worker here
    with pytest.raises(SlotBusy, match="recorded for another"):
        ProcessLauncher(w.paths).start(CASE, b, port)
    assert read_slot(stack.paths, CASE, port) == intent and worker_processes(w.root) == {}
    remove_slot(stack.paths, intent)

    first = ProcessLauncher(w.paths).start(CASE, b, port)  # spawned; it may not listen yet
    with pytest.raises(SlotBusy):
        ProcessLauncher(w.paths).start(CASE, a, port)  # a concurrent controller (or supervisor)
    rec = read_slot(stack.paths, CASE, port)
    assert rec is not None and rec.process is not None and rec.process.pid == first.entry.pid
    wait_ready(first, case=CASE, timeout_s=120)
    assert worker_processes(w.root) == {port: [first.entry.pid]}

    os.killpg(first.entry.pid, signal.SIGKILL)  # its worker is gone: the record may be replaced
    assert first.popen is not None and first.popen.wait(30) is not None
    second = ProcessLauncher(w.paths).start(CASE, a, port)
    rec = read_slot(stack.paths, CASE, port)
    assert rec is not None and rec.token == second.record.token != first.record.token
    assert second.stop(5.0) == "stopped" and read_slot(stack.paths, CASE, port) is None


def test_a_forged_slot_record_never_reaches_another_process(
    tmp_path: Path, sleeper: Callable[..., subprocess.Popen[bytes]]
) -> None:
    """Finding 2: a slot record is believed only for the serving worker of its candidate on its
    port, with a runtime token, in the file named for its case and port. A record naming a
    training job's token, another runtime process or another file's port is never stopped,
    adopted or retired."""
    root = tmp_path / "bare"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nname = "bare"\n\n[tool.mlops-factory]\nroot = true\n')
    paths = FactoryPaths(root).ensure()
    slots = layout(paths).ensure().slots
    job = sleeper({ROOT_ENV: str(root), "FACTORY_JOB_TOKEN": "jobtok"})  # as control/executor runs it
    token = secrets.token_hex(16)
    child = sleeper({ROOT_ENV: str(root), TOKEN_ENV: token})  # a runtime process that is no worker
    time.sleep(0.3)
    p1, p2, p3, p4, p5 = free_ports(5)
    cand = "sha256:" + "0" * 64
    base = {
        "schema_version": "factory.runtime.slot/v1",
        "case": CASE,
        "candidate": cand,
        "started_by": "release-controller",
        "intended_at": now().isoformat(),
        "process": None,
    }
    entry = {
        "role": "worker",
        "pid": child.pid,
        "create_time": psutil.Process(child.pid).create_time(),
        "url": "http://127.0.0.1:1",
        "token_env": TOKEN_ENV,
        "token": token,
        "started_at": now().isoformat(),
        "candidate": cand,
    }
    forged = {
        p1: {**base, "port": p1, "token_env": "FACTORY_JOB_TOKEN", "token": "jobtok"},  # a job's marker
        p2: {**base, "port": p2, "token_env": TOKEN_ENV, "token": token},  # intent: its token, no worker
        p3: {**base, "port": p3, "token_env": TOKEN_ENV, "token": token, "process": {**entry, "port": p3}},
        p4: {**base, "port": p1, "token_env": TOKEN_ENV, "token": token},  # its file is for another port
        p5: {**base, "port": p5, "token_env": "MLFLOW_TRACKING_TOKEN", "token": token},
    }
    for port, body in forged.items():
        (slots / f"{CASE}-{port}.json").write_text(json.dumps(body))

    assert [r.port for r in slot_records(paths)] == [p2, p3]  # the others are not slot records at all
    assert [slot_process(paths, r)[0] for r in slot_records(paths)] == ["starting", "not_owned"]
    assert all(ProcessLauncher(paths).find(CASE, p) is None for p in forged)
    report = stop_runtime(paths, grace_s=1.0)
    assert report.slots == {f"{CASE}:{p2}": "starting", f"{CASE}:{p3}": "not_owned"}
    time.sleep(0.5)
    assert job.poll() is None and child.poll() is None  # nobody was signalled
    assert all((slots / f"{CASE}-{p}.json").exists() for p in forged)  # nothing removed


def test_supervisor_start_and_release_operations_never_interleave(stack: Stack) -> None:
    """Findings 1, A and B: a supervisor start waits for a live deploy instead of starting a worker
    next to it - also past its own ready timeout, without failing or stopping the deploy's worker -
    then serves what the deploy recorded with the deploy's worker. While the next supervisor
    serves the recorded release it holds the release operation; a guard that finds the deployed
    worker gone right then rolls back as soon as the supervisor is done (the rollback waits, it is
    never lost), and the supervisor keeps running."""
    w = stack.w
    a, b, _c = w.candidates
    rec_a = w.record_first_release(a)
    rt.publish_route(  # what a stopped runtime leaves: the route of the record, no worker running
        stack.paths,
        case=CASE,
        generation=0,
        release_id=rec_a.release_id,
        candidate=a,
        upstream=f"http://127.0.0.1:{stack.blue}",
        expected_generation=None,
    )
    gate = GatedLauncher(ProcessLauncher(w.paths))
    result: list[Any] = []
    permit_b = w.approve(b)
    deploy = threading.Thread(
        target=lambda: result.append(
            stack.controller(launcher=gate, router_url=None).deploy(b, permit_b, shadow_records=w.records(8))
        )
    )
    deploy.start()
    try:
        assert gate.entered.wait(120)  # the deploy is live, its Green not spawned yet
        sup = stack.start("--ready-timeout-s", "8")
        wait_for(lambda: "waiting for the live release operation" in sup.stderr(), "the supervisor to wait")
        time.sleep(10.0)  # longer than the supervisor's ready timeout: a slow deploy is no failure
        assert sup.alive() and worker_processes(w.root) == {} and slot_records(stack.paths) == []
    finally:
        gate.go.set()
        deploy.join(300)
    assert result and result[0].state == "completed", result
    running = sup.wait_state("running")
    assert (running["release_id"], running["route_generation"]) == (rel(b), 1)
    assert running["urls"]["worker"] == f"http://127.0.0.1:{stack.green}"
    slots = stack.check_slots({stack.green: b})
    assert slots[stack.green].pid == gate.inner.started[-1].entry.pid  # the deploy's worker, adopted
    man = read_manifest(stack.paths)
    assert man is not None and [e.role for e in man.processes] == ["review", "router"]
    ops = stack.operations()
    deploy_op = next(o for o in ops if o.kind == "deploy")
    held = [o for o in ops if o.kind == "reconcile" and o.detail.get("by") == "supervisor"]
    assert len(held) == 1 and held[0].state == "completed" and not held[0].active
    assert deploy_op.ended_epoch is not None and held[0].started_epoch >= deploy_op.ended_epoch
    stack.answers(rel(b), b)
    assert sup.stop(signal.SIGTERM) == EXIT_OK  # (B's Green worker stops with it)

    # the guard of that deploy fires while the next supervisor serves the record: it rolls back
    sup2 = stack.start()

    def supervisor_hold() -> Any:
        with ReleaseStore(stack.paths) as store:
            op = store.active(CASE)
        return op if op is not None and op.kind == "reconcile" and op.owner_pid == sup2.proc.pid else None

    hold = wait_for(supervisor_hold, "the supervisor to hold the release operation")
    guarded = stack.controller().guard(deploy_op.op_id, window_s=5.0)
    assert guarded.rolled_back and guarded.rollback is not None, guarded
    back = guarded.rollback
    assert back.state == "completed" and back.detail["router_confirmed"] is True, back
    (done_hold,) = [o for o in stack.operations() if o.op_id == hold.op_id]
    rollback_op = next(o for o in stack.operations() if o.op_id == back.op_id)
    assert done_hold.ended_epoch is not None and rollback_op.started_epoch >= done_hold.ended_epoch
    assert stack.route_and_record()[1:] == (rel(a), rel(a))
    sup2.wait_state("running")
    assert sup2.alive()
    stack.check_slots({stack.blue: b, stack.green: a})  # its own B (now retained) and the rollback's A
    stack.answers(rel(a), a)
    assert sup2.stop(signal.SIGTERM) == EXIT_OK
    assert worker_processes(w.root) == {}


def test_a_process_on_the_routes_port_is_never_served_under_its_release(
    stack: Stack, sleeper: Callable[..., subprocess.Popen[bytes]]
) -> None:
    """Finding 3: while the route's worker is gone the router answers 503 (no other model); a
    process that takes the route's port is not the owned worker of the route's candidate, so the
    run fails at once - stopping its router first - instead of after the grace period, and that
    process is not touched."""
    w = stack.w
    a = w.candidates[0]
    w.record_first_release(a)
    sup = stack.start("--slot-grace-s", "120")
    sup.wait_state("running")
    blue = stack.check_slots({stack.blue: a})[stack.blue]
    os.kill(blue.pid, signal.SIGKILL)
    wait_for(lambda: (m := read_manifest(stack.paths)) and (e := m.entry("worker")) and e.end, "gone worker")
    with httpx.Client(base_url=stack.router_url, trust_env=False, timeout=30.0) as c:
        r = c.post(f"/v1/{CASE}/predict", json={"records": w.records(1)})
    assert r.status_code == 503 and r.json()["error"] == "upstream_unavailable"  # nobody answers for A
    assert sup.alive()

    proc = subprocess.Popen(
        [sys.executable, "-c", IMPOSTOR, str(stack.blue), a],
        env={**os.environ},
        start_new_session=True,
    )
    try:
        wait_for(lambda: port_in_use("127.0.0.1", stack.blue), "the other process to listen")
        t0 = time.monotonic()
        assert sup.proc.wait(30) == 1  # well within the 120 s grace
        reacted = time.monotonic() - t0
        final = sup.last()
        assert final["state"] == "failed" and "is not the owned worker" in final["reason"], final
        assert final["stopped"]["router"] == "stopped" and not port_in_use("127.0.0.1", stack.ports["router"])
        assert proc.poll() is None and port_in_use("127.0.0.1", stack.blue)  # that process was not touched
        print(f"S08 finding 3: the run failed {reacted:.2f} s after another process took the route's port")
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(30)


def test_workers_the_supervisor_reconcile_starts_are_reaped(stack: Stack) -> None:
    """Finding 4 (and the cold start of reconcile at start): a route naming another release than
    the record, with no worker for the record, is converged at start by a worker the release
    controller starts inside the supervisor; when another process retires it, the supervisor
    reaps it (no zombie)."""
    w = stack.w
    a, b, _c = w.candidates
    w.record_first_release(a)
    rt.publish_route(  # a route naming another release than the record (no worker runs)
        stack.paths,
        case=CASE,
        generation=0,
        release_id=rel(b),
        candidate=b,
        upstream=f"http://127.0.0.1:{stack.blue}",
        expected_generation=None,
    )
    sup = stack.start("--slot-grace-s", "120")  # (the retired route worker must not end the run here)
    running = sup.wait_state("running")
    assert (running["release_id"], running["route_generation"]) == (rel(a), 1)
    green = stack.check_slots({stack.green: a})[stack.green]
    assert green.started_by == "release-controller"
    assert psutil.Process(green.pid).ppid() == sup.proc.pid  # started by the reconcile in the supervisor
    man = read_manifest(stack.paths)
    assert man is not None and [e.role for e in man.processes] == ["review", "router"]
    (rc,) = [o for o in stack.operations() if o.kind == "reconcile" and o.detail.get("by") != "supervisor"]
    assert rc.state == "completed" and rc.to_release == rel(a)

    slot = ProcessLauncher(w.paths).find(CASE, stack.green)  # retired by another process
    assert slot is not None and slot.stop(5.0) == "stopped"
    reaped = lambda: not zombie_children(sup.proc.pid) and not psutil.pid_exists(green.pid)  # noqa: E731
    wait_for(reaped, "the supervisor to reap the retired worker", timeout=10.0)  # it polls every 0.5 s
    assert sup.alive()
    assert sup.stop(signal.SIGTERM) == EXIT_OK


def test_a_failed_ownership_probe_never_stops_the_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding C: a slot adopted earlier stays served while reading its environment or command line
    fails (same pid and start time); another process on the route's port fails the run only when
    seen on two consecutive polls, never a worker this run knew."""
    root = tmp_path / "bare"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nname = "bare"\n\n[tool.mlops-factory]\nroot = true\n')
    paths = FactoryPaths(root).ensure()
    port, review, router, green = free_ports(4)
    cand, token = "sha256:" + "1" * 64, secrets.token_hex(16)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {ROOT_ENV: str(root), TOKEN_ENV: token}
    worker = subprocess.Popen(
        [sys.executable, "-m", "mlops_factory.serving.worker", "--candidate", cand, "--port", str(port)],
        cwd=fake_worker_package(tmp_path),
        env=env,
        start_new_session=True,
    )
    holder: socket.socket | None = None
    try:
        wait_for(lambda: port_in_use("127.0.0.1", port), "the worker to listen")
        entry = ProcessEntry(
            role="worker",
            pid=worker.pid,
            create_time=psutil.Process(worker.pid).create_time(),
            port=port,
            url=f"http://127.0.0.1:{port}",
            token_env=TOKEN_ENV,
            token=token,
            started_at=now(),
            candidate=cand,
            started_by="release-controller",
        )
        claim_slot(
            paths,
            SlotRecord(
                case=CASE,  # type: ignore[arg-type]
                port=port,
                candidate=cand,
                token_env=TOKEN_ENV,
                token=token,
                started_by="release-controller",
                intended_at=now(),
                process=entry,
            ),
        )
        rt.publish_route(
            paths,
            case=CASE,
            generation=0,
            release_id=rel(cand),
            candidate=cand,
            upstream=f"http://127.0.0.1:{port}",
            expected_generation=None,
        )
        opts = StartOptions(case=CASE, ports=Ports(5001, review, port, router, green), mlflow=False)
        sup = Supervisor(paths, opts, out=io.StringIO(), err=io.StringIO())
        sup.lay.ensure()
        sup._begin()
        sup._save(state="running")
        assert sup._sync_slots() and not sup._route_unserved()
        assert [s.pid for s in sup._m().live_slots()] == [worker.pid]

        def denied(self: psutil.Process) -> list[str]:
            raise psutil.AccessDenied(self.pid)

        monkeypatch.setattr(manifest_module, "_environ", lambda p: None)  # every probe fails now
        monkeypatch.setattr(psutil.Process, "cmdline", denied)
        for _ in range(3):
            sup._sync_slots()
            assert not sup._route_unserved() and sup.failure is None
        assert [s.pid for s in sup._m().live_slots()] == [worker.pid]
        monkeypatch.undo()

        os.killpg(worker.pid, signal.SIGKILL)  # the worker is gone and another process takes the port
        worker.wait(30)
        holder = socket.socket()
        holder.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        holder.bind(("127.0.0.1", port))
        holder.listen(1)
        sup._sync_slots()
        assert sup._m().live_slots() == []
        assert not sup._route_unserved() and sup.failure is None  # seen once
        assert sup._route_unserved() and "is not the owned worker" in (sup.failure or "")  # seen twice
    finally:
        if holder is not None:
            holder.close()
        if worker.poll() is None:
            os.killpg(worker.pid, signal.SIGKILL)
            worker.wait(30)


def test_waiting_human_rechecks_leave_no_release_operation(stack: Stack) -> None:
    """Minor: a run that waits for a human (the recorded release's permit was revoked) holds no
    release operation - neither at start nor when the permits change and it checks again - so the
    release ledger gets no no-op operations."""
    w = stack.w
    a, b, _c = w.candidates
    rec = w.record_first_release(a)
    w.revoke(rec.permit_id)
    sup = stack.start()
    waiting = sup.wait_state("waiting_human")
    assert any("revoked" in r for r in waiting["reasons"])
    w.approve(b)  # the permits change: the run checks again and still waits
    wait_for(lambda: "still waiting_human" in sup.stderr(), "the run to check again")
    assert stack.operations() == []
    assert sup.stop(signal.SIGTERM) == EXIT_WAITING_HUMAN
