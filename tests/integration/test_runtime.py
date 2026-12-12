"""S04: the local runtime started, stopped and restarted as real processes.

The project is a temporary anomaly project built once per session (synthetic fixture readings:
structure checks only, never performance evidence): trained models, one frozen iforest candidate with
a passing G02 intake report, and the business owner's loss-assumption decision made only in the
temporary copy (as G03's testkit does). Each test copies it and registers an operator token that
exists only in memory. Ports are free loopback ports from the OS.

The test signals only what it started: its supervisor processes, the children those supervisors
recorded *and* that are verified to carry their run token, and its own sleeper processes. MLflow is
started once (S04-S1, the full order); the other tests run with `--no-mlflow`.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import psutil
import pytest
from filelock import FileLock

from mlops_factory.approval.permits import PermitDesk, PermitRequest
from mlops_factory.approval.tokens import load_token_hashes, register_actor
from mlops_factory.canonical import digest_file
from mlops_factory.contracts.base import Role
from mlops_factory.control.budget import STOP_FLAG, Budget, stop_all
from mlops_factory.control.executor import Executor
from mlops_factory.control.ledger import Ledger
from mlops_factory.paths import FactoryPaths
from mlops_factory.runtime import releases
from mlops_factory.runtime import router as rt
from mlops_factory.runtime.exclusive import (
    LEASE,
    ExclusiveBusy,
    acquire,
    current_holder,
    hold,
    release,
)
from mlops_factory.runtime.manifest import (
    ORDER,
    TOKEN_ENV,
    RuntimeManifest,
    SupervisorEntry,
    is_owned,
    layout,
    listening,
    ownership,
    pid_state,
    read_manifest,
    supervisor_alive,
    terminate,
    token_holders,
    write_manifest,
)
from mlops_factory.runtime.supervisor import (
    EXIT_BUSY,
    EXIT_INTERRUPTED,
    EXIT_OK,
    EXIT_STOPPED,
    EXIT_WAITING_HUMAN,
    Ports,
    StartOptions,
    Supervisor,
    status,
    stop_runtime,
)
from mlops_factory.testing.kits.approval import (
    FIXTURE_CONTRACT,
    TARGET,
    decide_loss_assumption,
    write_evaluation_contract,
)
from mlops_factory.tracking.server import port_in_use

pytestmark = [pytest.mark.slow, pytest.mark.timeout(900)]

CASE = "anomaly_demo"
TEMPLATE_FILE = "s04-template.json"
SUPERVISOR = [sys.executable, "-m", "mlops_factory.runtime.supervisor"]


# ----------------------------------------------------------------------------- project


def _build_template(dest: Path) -> dict[str, str]:
    from mlops_factory.cases.anomaly_demo.candidate import freeze_candidate
    from mlops_factory.evaluation.acceptance import evidence_problems, run_acceptance
    from mlops_factory.lineage.toy import REPO
    from mlops_factory.testing import anomaly_demo as anomaly_project

    root = anomaly_project.make_project(dest)
    policy = root / "contracts" / "policy" / "operations.yaml"
    policy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO / "contracts" / "policy" / "operations.yaml", policy)
    anomaly_project.stage_inputs(root)
    store = anomaly_project.local_store(root)
    anomaly_project.train(root, store)
    write_evaluation_contract(root, **FIXTURE_CONTRACT)
    decide_loss_assumption(root)  # in this temporary copy only, as G03's testkit does
    fc = freeze_candidate(root, "iforest", store, request_id="req-s04", budget_reservation_id="res-s04")
    paths = FactoryPaths(root)
    res = run_acceptance(paths, fc.digest, request_id="req-s04")
    assert res.report.verdict == "pass" and not evidence_problems(paths, res.report_digest)
    dev = pd.read_parquet(anomaly_project.work(root) / "features" / "dev.parquet")
    body = {"root": str(root), "candidate": fc.digest, "report": res.report_digest}
    body["dev"] = str(dest / "dev-inputs.parquet")
    from mlops_factory.cases.anomaly_demo import features as ft

    dev.loc[:, list(ft.INPUT_COLUMNS)].head(16).to_parquet(body["dev"], index=False)
    tmp = dest / f".{TEMPLATE_FILE}.tmp"
    tmp.write_text(json.dumps(body), encoding="utf-8")
    os.replace(tmp, dest / TEMPLATE_FILE)
    return body


@pytest.fixture(scope="session")
def template(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """Built once per session; pytest-xdist workers share the session's base directory."""
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    dest = shared / "s04-runtime-template"
    with FileLock(str(dest) + ".lock"):
        marker = dest / TEMPLATE_FILE
        if not marker.is_file():
            if dest.exists():
                shutil.rmtree(dest)  # an interrupted build
            dest.mkdir(parents=True)
            return _build_template(dest)
    data: dict[str, str] = json.loads(marker.read_text(encoding="utf-8"))
    return data


@dataclass
class Proj:
    root: Path
    candidate: str
    report: str
    operator: str  # the operator's token: only in this test's memory
    dev: Path

    @property
    def paths(self) -> FactoryPaths:
        return FactoryPaths(self.root)

    def records(self, n: int) -> list[dict[str, Any]]:
        from mlops_factory.cases.anomaly_demo import features as ft

        frame = pd.read_parquet(self.dev).head(n)
        return [
            {c: (str(v) if c == ft.TYPE_COLUMN else float(v)) for c, v in row.items()}
            for row in frame.to_dict(orient="records")
        ]


def make_proj(template: dict[str, str], dest: Path) -> Proj:
    root = dest / "proj"
    shutil.copytree(template["root"], root, symlinks=True)
    token = register_actor(FactoryPaths(root), "operator", Role.model_operator)
    return Proj(root, template["candidate"], template["report"], token, Path(template["dev"]))


@pytest.fixture
def proj(template: dict[str, str], tmp_path: Path) -> Proj:
    return make_proj(template, tmp_path)


def issue_permit(p: Proj) -> str:
    """The human's permit for the candidate as a first release (G03 desk, real clock)."""
    desk = PermitDesk(
        p.paths,
        tokens=load_token_hashes(p.paths),
        current_release=releases.provider(p.paths),
        model_card=lambda candidate, report: f"Model Card of {candidate} (test copy)",
    )
    with desk:
        desk.set_settings(p.operator, case=CASE, default_expiry_hours=24, max_expiry_hours=72)
        packet = desk.review(evaluation_report=p.report)
        assert not packet.problems, packet.problems
        req = PermitRequest(
            idempotency_key="s04-permit-0001",
            candidate=p.candidate,
            evaluation_report=p.report,
            target=TARGET,
            expected_current_release=None,
            review=packet.digest,
        )
        return desk.issue(p.operator, req).record.permit.permit_id


def free_ports(*roles: str) -> dict[str, int]:
    socks = []
    try:
        for _ in roles:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(("127.0.0.1", 0))
            socks.append(s)
        return {r: int(s.getsockname()[1]) for r, s in zip(roles, socks, strict=True)}
    finally:
        for s in socks:
            s.close()


def http(url: str, *, method: str = "GET", timeout: float = 30.0, **kw: Any) -> httpx.Response:
    with httpx.Client(trust_env=False, timeout=timeout) as c:
        return c.request(method, url, **kw)


def predict(url: str, records: list[dict[str, Any]], key: str) -> httpx.Response:
    return http(url, method="POST", json={"records": records}, headers={"Idempotency-Key": key}, timeout=60)


def db_rows(p: Proj, sql: str, *args: Any) -> list[Any]:
    with Ledger(p.paths.control_db) as led:
        return [tuple(r) for r in led.conn.execute(sql, args).fetchall()]


# ----------------------------------------------------------------------------- processes


@dataclass
class Sup:
    """One supervisor process started by the test (stdout: one JSON object per line)."""

    proj: Proj
    proc: subprocess.Popen[str]
    err: Path
    lines: list[dict[str, Any]] = field(default_factory=list)
    raw: list[str] = field(default_factory=list)
    cond: threading.Condition = field(default_factory=threading.Condition)

    def _read(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            with self.cond:
                self.raw.append(line)
                with contextlib.suppress(ValueError):
                    self.lines.append(json.loads(line))
                self.cond.notify_all()
        with self.cond:
            self.cond.notify_all()

    def wait_state(self, state: str, timeout: float = 480.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        with self.cond:
            while True:
                for rec in self.lines:
                    if rec.get("state") == state:
                        return rec
                    if rec.get("state") in ("failed", "refused", "stopped") and state not in ("stopped",):
                        raise AssertionError(f"supervisor ended with {rec}; stderr:\n{self.stderr()}")
                left = deadline - time.monotonic()
                if left <= 0 or (self.proc.poll() is not None and not self._reader_alive()):
                    raise AssertionError(f"no {state!r} line; got {self.lines}; stderr:\n{self.stderr()}")
                self.cond.wait(min(left, 1.0))

    def _reader_alive(self) -> bool:
        return any(t.name == f"sup-{self.proc.pid}" and t.is_alive() for t in threading.enumerate())

    def stderr(self) -> str:
        try:
            return self.err.read_text(errors="replace")[-4000:]
        except OSError:
            return ""

    def last(self) -> dict[str, Any]:
        with self.cond:
            return self.lines[-1] if self.lines else {}

    def stop(self, sig: int = signal.SIGTERM, timeout: float = 180.0) -> int:
        if self.proc.poll() is None:
            self.proc.send_signal(sig)
        code = self.proc.wait(timeout)
        for t in threading.enumerate():
            if t.name == f"sup-{self.proc.pid}":
                t.join(10)
        return code


class Runtime:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.sups: list[Sup] = []
        self.projects: list[Proj] = []

    def start(self, p: Proj, ports: dict[str, int], *args: str) -> Sup:
        argv = [*SUPERVISOR, "start", "--case", CASE, "--poll-s", "0.5", "--grace-s", "10"]
        for role in ("review", "worker", "router"):
            argv += [f"--{role}-port", str(ports[role])]
        argv += ["--mlflow-port", str(ports["mlflow"])] if "mlflow" in ports else ["--no-mlflow"]
        argv += list(args)
        env = {k: v for k, v in os.environ.items() if not k.startswith("FACTORY_CRASH")}
        env["FACTORY_PROJECT_ROOT"] = str(p.root)
        err = self.tmp_path / f"supervisor-{len(self.sups)}.err"
        with err.open("wb") as fh:
            proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=fh, env=env, cwd=p.root, text=True)
        sup = Sup(p, proc, err)
        threading.Thread(target=sup._read, name=f"sup-{proc.pid}", daemon=True).start()
        self.sups.append(sup)
        if p not in self.projects:
            self.projects.append(p)
        return sup

    def cleanup(self) -> None:
        for sup in self.sups:
            if sup.proc.poll() is None:
                sup.proc.terminate()
                try:
                    sup.proc.wait(120)
                except subprocess.TimeoutExpired:
                    sup.proc.kill()
                    sup.proc.wait(30)
        for p in self.projects:
            with contextlib.suppress(Exception):
                man = read_manifest(p.paths)
                if man is not None:
                    for entry in man.processes:
                        if is_owned(entry, p.root):  # started by our supervisor, verified by its token
                            terminate(entry, p.root, 5.0)
                    for proc in token_holders(man.token, p.root):
                        proc.kill()
            from mlops_factory.tracking.server import stop_server

            with contextlib.suppress(Exception):
                stop_server(p.paths.mlflow, grace_s=5.0)


@pytest.fixture
def runtime(tmp_path: Path) -> Iterator[Runtime]:
    r = Runtime(tmp_path)
    try:
        yield r
    finally:
        r.cleanup()


@pytest.fixture
def sleeper() -> Iterator[Callable[..., subprocess.Popen[bytes]]]:
    """Unrelated processes of the same user (started and stopped by the test itself)."""
    procs: list[subprocess.Popen[bytes]] = []

    def start(
        env: dict[str, str] | None = None, argv: list[str] | None = None, stdout: int | None = None
    ) -> subprocess.Popen[bytes]:
        proc = subprocess.Popen(
            argv or [sys.executable, "-c", "import time; time.sleep(900)"],
            env={**os.environ, **(env or {})},
            stdout=stdout,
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


def ctime(pid: int) -> float:
    return psutil.Process(pid).create_time()


def start_in_process(paths: FactoryPaths, ports: dict[str, int]) -> tuple[int, list[dict[str, Any]], str]:
    """A start in this process (the same code as `make demo`): only for starts that must be refused
    before anything runs. Returns (exit code, stdout JSON lines, stderr)."""
    opts = StartOptions(
        case=CASE,
        ports=Ports(ports.get("mlflow", 5001), ports["review"], ports["worker"], ports["router"]),
        mlflow="mlflow" in ports,
        poll_s=0.5,
        grace_s=10.0,
    )
    out, err = io.StringIO(), io.StringIO()
    code = Supervisor(paths, opts, out=out, err=err).run()
    return code, [json.loads(line) for line in out.getvalue().splitlines()], err.getvalue()


def no_url_before(sup: Sup, state: str) -> None:
    """stdout carries only JSON lines, and none before the line of `state` contains a URL."""
    with sup.cond:
        assert len(sup.raw) == len(sup.lines), sup.raw
        idx = next(i for i, rec in enumerate(sup.lines) if rec.get("state") == state)
        earlier = sup.raw[:idx]
    assert not any("http://" in line for line in earlier), earlier


# ----------------------------------------------------------------------------- S04-S1


def test_demo_starts_services_in_order_and_prints_urls(proj: Proj, runtime: Runtime) -> None:
    issue_permit(proj)
    ports = free_ports("mlflow", "review", "worker", "router")
    sup = runtime.start(proj, ports)
    running = sup.wait_state("running", timeout=800)
    urls = running["urls"]

    # the URLs are printed only when everything is ready: each answers ready at the first request
    expected = {r: f"http://127.0.0.1:{ports[r]}" for r in ORDER}
    assert urls == {**expected, "predict": f"{expected['router']}/v1/{CASE}/predict"}
    mlflow = http(urls["mlflow"] + "/health")
    assert (mlflow.status_code, mlflow.text.strip()) == (200, "OK")
    assert http(urls["review"] + "/livez").json() == {"status": "ok"}
    worker = http(urls["worker"] + "/readyz")
    assert worker.status_code == 200 and worker.json()["candidate"] == proj.candidate
    route = http(urls["router"] + "/readyz")
    assert route.status_code == 200
    assert route.json()["release_id"] == running["release_id"] == releases.release_id_for(proj.candidate)
    records = proj.records(3)
    r = predict(urls["predict"], records, "s04-s1-first")
    assert r.status_code == 200, r.text
    assert len(r.json()["predictions"]) == 3 and r.headers["x-factory-release"] == running["release_id"]
    no_url_before(sup, "running")

    # dependency order: each process was started by the OS only after the previous one was ready
    man = read_manifest(proj.paths)
    assert man is not None and man.state == "running"
    assert [e.role for e in man.processes] == list(ORDER)
    for prev, nxt in zip(man.processes, man.processes[1:], strict=False):
        assert prev.ready_at is not None
        assert ctime(nxt.pid) == pytest.approx(nxt.create_time, abs=0.05)
        assert nxt.create_time >= prev.ready_at.timestamp(), (prev.role, nxt.role)
    assert man.announced_at is not None
    assert all(e.ready_at is not None and e.ready_at <= man.announced_at for e in man.processes)

    # SIGTERM stops everything it started, MLflow included; nothing is listening any more
    assert sup.stop(signal.SIGTERM) == EXIT_OK
    final = sup.last()
    assert final["state"] == "stopped" and final["previous_state"] == "running"
    assert final["stopped"] == {r: "stopped" for r in ORDER}
    for e in man.processes:
        assert pid_state(e.pid, e.create_time) == "gone", e.role
    assert not (proj.paths.mlflow / "server.json").exists()
    assert not any(port_in_use("127.0.0.1", port) for port in ports.values())


# ----------------------------------------------------------------------------- S04-S2


def test_runtime_manifest_records_owned_processes(
    proj: Proj, runtime: Runtime, sleeper: Callable[..., subprocess.Popen[bytes]]
) -> None:
    issue_permit(proj)
    ports = free_ports("review", "worker", "router")
    sup = runtime.start(proj, ports)
    running = sup.wait_state("running")

    raw = json.loads(layout(proj.paths).manifest.read_text(encoding="utf-8"))
    assert raw["schema_version"] == "factory.runtime.manifest/v1"
    man = RuntimeManifest.model_validate(raw)
    assert (man.run_id, man.state, man.case, man.mlflow) == (running["run_id"], "running", CASE, False)
    assert man.ports == ports
    assert man.supervisor.pid == sup.proc.pid
    assert man.supervisor.create_time == pytest.approx(ctime(sup.proc.pid), abs=0.05)
    assert supervisor_alive(proj.paths, man)
    assert man.release is not None and man.release.release_id == running["release_id"]
    assert [e.role for e in man.processes] == ["review", "worker", "router"]
    for e in man.processes:
        p = psutil.Process(e.pid)
        assert e.create_time == pytest.approx(p.create_time(), abs=0.05)
        assert (e.port, e.url) == (ports[e.role], f"http://127.0.0.1:{ports[e.role]}")
        assert e.token == man.token and e.token_env == TOKEN_ENV
        assert p.environ()[TOKEN_ENV] == man.token
        assert os.getpgid(e.pid) == e.pid  # its own process group
        listen = {
            (c.laddr.ip, c.laddr.port)
            for c in p.net_connections(kind="inet")
            if c.status == psutil.CONN_LISTEN
        }
        assert ("127.0.0.1", e.port) in listen and all(ip == "127.0.0.1" for ip, _ in listen)
        assert is_owned(e, proj.root) and listening(e, proj.root)
        assert ownership(e, proj.root) == "owned"
        assert e.ready_at is not None and e.started_at <= e.ready_at
        assert e.log is not None and (proj.root / e.log).is_file()

    # look-alikes are not ours: another process on the pid, another start time, another run's token
    worker = man.entry("worker")
    assert worker is not None
    other = sleeper()
    assert not is_owned(
        worker.model_copy(update={"pid": other.pid, "create_time": ctime(other.pid)}), proj.root
    )
    assert not is_owned(worker.model_copy(update={"create_time": worker.create_time - 1.0}), proj.root)
    assert not is_owned(worker.model_copy(update={"token": secrets.token_hex(16)}), proj.root)
    assert ownership(worker, proj.root.parent / "elsewhere") == "foreign"  # the same process, another project

    view = status(proj.paths)
    assert view["supervisor_alive"] is True and [p["owned"] for p in view["processes"]] == [True] * 3
    assert man.token not in json.dumps(view)  # the ownership token is never shown

    assert sup.stop(signal.SIGTERM) == EXIT_OK
    after = read_manifest(proj.paths)
    assert after is not None and after.state == "stopped" and after.exit_code == EXIT_OK
    for e in after.processes:
        assert e.end == "stopped" and e.stopped_at is not None and not is_owned(e, proj.root)


# ----------------------------------------------------------------------------- S04-S3


def _bare_project(base: Path, name: str = "bare") -> FactoryPaths:
    root = base / name
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nname = "bare"\n\n[tool.mlops-factory]\nroot = true\n')
    return FactoryPaths(root).ensure()


def test_training_and_load_test_are_exclusive(
    tmp_path: Path, sleeper: Callable[..., subprocess.Popen[bytes]]
) -> None:
    paths = _bare_project(tmp_path)
    marks = tmp_path / "marks"
    marks.mkdir()
    env = {**os.environ, "FACTORY_PROJECT_ROOT": str(paths.root)}

    def run(kind: str, name: str, seconds: float = 0.0) -> subprocess.Popen[bytes]:
        mark = str(marks / name)
        work = f"import pathlib, time; pathlib.Path({mark!r}).write_text('ran'); time.sleep({seconds})"
        argv = [sys.executable, "-m", "mlops_factory.runtime.exclusive", "run", "--kind", kind]
        # its own session, as the executor starts jobs: the lease follows exactly this process group
        return subprocess.Popen([*argv, "--", sys.executable, "-c", work], env=env, start_new_session=True)

    def wait_for(path: Path, timeout: float = 120.0) -> None:
        deadline = time.monotonic() + timeout
        while not path.exists():
            assert time.monotonic() < deadline, f"{path.name} never ran"
            time.sleep(0.1)

    # a training run holds the lease while it runs (the command is exec'd: same pid and start time)
    training = run("training", "train-1", 600)
    wait_for(marks / "train-1")
    holder = current_holder(paths)
    assert holder is not None and (holder.kind, holder.pid) == ("training", training.pid)

    # a load test and a second training are refused at once; their commands never run
    with pytest.raises(ExclusiveBusy) as busy:
        acquire(paths, "load_test", detail="locust")
    assert busy.value.holder.pid == training.pid and "training" in str(busy.value)
    for kind, name in (("load_test", "load-1"), ("training", "train-2")):
        refused = run(kind, name)
        assert refused.wait(120) == 73
        assert not (marks / name).exists()

    # a crash (SIGKILL) leaves the row, but a holder that is gone is stale and is taken over
    training.kill()
    training.wait(30)
    assert current_holder(paths) is None
    with hold(paths, "load_test", detail="locust") as mine:
        assert (mine.kind, mine.pid) == ("load_test", os.getpid())
        assert current_holder(paths) == mine
        refused = run("training", "train-3")
        assert refused.wait(120) == 73 and not (marks / "train-3").exists()
    assert current_holder(paths) is None  # released on exit

    finished = run("training", "train-4")
    assert finished.wait(120) == 0 and (marks / "train-4").exists()
    assert current_holder(paths) is None  # the lease ended with its process

    # a recorded pid reused by an unrelated process (other start time) is not the holder
    other = sleeper()
    with Ledger(paths.control_db) as led:
        led.conn.execute(
            "UPDATE leases SET owner='training:x', pid=?, pid_create_time=? WHERE name=?",
            (other.pid, ctime(other.pid) - 100.0, LEASE),
        )
    assert current_holder(paths) is None
    taken = acquire(paths, "load_test", detail="after pid reuse")
    assert release(paths, taken) and not release(paths, taken)
    assert other.poll() is None  # the unrelated process was not touched

    with Ledger(paths.control_db) as led:
        events = [e for e in led.events(LEASE) if e["entity"] == "exclusive"]
        assert not led.verify_chain()
    kinds = [e["kind"] for e in events]
    assert kinds.count("refused") == 4 and "released" in kinds
    stale = [e["detail"]["took_over_stale"] for e in events if e["kind"] == "acquired"]
    assert any(s is not None and s["pid"] == training.pid for s in stale)


# ----------------------------------------------------------------------------- S04-S4


def test_start_predict_batch_stop_restart_keeps_state(proj: Proj, runtime: Runtime) -> None:
    from mlops_factory.interfaces.batch import BATCH_RUNNER, BatchRequest, resolve_runner
    from mlops_factory.lineage.freeze import verify_candidate

    permit_id = issue_permit(proj)
    paths = proj.paths
    scope = "request:req-s04-demo"
    with Ledger(paths.control_db) as led:
        budget = Budget(led)
        budget.set_limits(scope, {"wall_seconds": 600.0}, source="s04 test")
        hold_ = budget.reserve([scope], {"wall_seconds": 120.0}, key="s04-budget-1", actor="test")
        budget.settle(hold_.reservation_id, {"wall_seconds": 30.0}, actor="test")
        usage = budget.usage(scope)

    ports = free_ports("review", "worker", "router")
    sup = runtime.start(proj, ports)
    first = sup.wait_state("running")
    release_id = first["release_id"]
    assert first["release_source"] == "permit"
    records = proj.records(5)
    online = predict(first["urls"]["predict"], records, "s04-key-1")
    assert online.status_code == 200, online.text
    assert online.headers["x-factory-release"] == release_id
    rows = db_rows(
        proj, "SELECT state, release_id FROM prediction_requests WHERE idempotency_key=?", "s04-key-1"
    )
    assert rows == [("ok", release_id)]

    # batch through the fixed interface (S03); a missing runner fails this test, but only after the
    # restart part has been checked as well
    batch_problem: str | None = None
    batch_manifest: tuple[Path, str] | None = None
    try:
        run_batch = resolve_runner()
    except (ModuleNotFoundError, AttributeError) as exc:
        batch_problem = f"batch runner {BATCH_RUNNER} is not available (S03 not integrated yet): {exc}"
    else:
        frame = pd.DataFrame(records)
        frame.insert(0, "row_id", [f"r{i}" for i in range(len(records))])
        src = paths.work / "s04" / "batch-input.parquet"
        src.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(src, index=False)
        result = run_batch(
            paths, BatchRequest(case=CASE, candidate=proj.candidate, input_path=src, release_id=release_id)
        )
        assert (result.state, result.rows, result.failed_rows) == ("completed", 5, 0)
        assert result.output_manifest is not None and result.output_manifest.is_file()
        text = result.output_manifest.read_text(encoding="utf-8")
        assert proj.candidate in text and release_id in text
        batch_manifest = (result.output_manifest, digest_file(result.output_manifest))

    counts = db_rows(
        proj, "SELECT (SELECT count(*) FROM prediction_requests), (SELECT count(*) FROM prediction_events)"
    )

    # stop as `make stop` does: the W03 kill switch (the supervisor watches it), then the runtime
    # stop (only what is provably ours); whichever comes first stops the services
    with Ledger(paths.control_db) as led:
        stop_all(led, Budget(led), Executor(led, paths, {}), actor="operator", reason="s04 stop")
    report = stop_runtime(paths)
    assert report.supervisor in ("stopped", "gone") and set(report.processes.values()) == {"stopped"}
    assert sup.proc.wait(60) == EXIT_OK
    assert sup.last()["state"] == "stopped" and sup.last()["reason"] in ("kill switch", "SIGTERM")
    man = read_manifest(paths)
    assert man is not None and man.state == "stopped" and not token_holders(man.token, paths.root)
    assert not any(is_owned(e, paths.root) for e in man.processes)
    assert not any(port_in_use("127.0.0.1", port) for port in ports.values())

    # the state is kept: prediction records, budget, release record, route, artifacts
    def state_is_kept() -> None:
        counted = (
            "SELECT (SELECT count(*) FROM prediction_requests), (SELECT count(*) FROM prediction_events)"
        )
        assert db_rows(proj, counted) == counts
        with Ledger(paths.control_db) as led:
            assert Budget(led).usage(scope) == usage
            assert Budget(led).state(hold_.reservation_id) == "committed"
            assert not led.verify_chain()
        assert [r.release_id for r in releases.history(paths, CASE)] == [release_id]
        record = releases.current_record(paths, CASE)
        assert record is not None and record.permit_id == permit_id and record.candidate == proj.candidate
        route = rt.read_route(paths, CASE)
        assert route is not None and (route.generation, route.release_id) == (0, release_id)
        assert verify_candidate(paths, proj.candidate).ok
        if batch_manifest is not None:
            assert digest_file(batch_manifest[0]) == batch_manifest[1]

    state_is_kept()

    # while the kill switch is on, a restart is refused before anything starts
    code, lines, _err = start_in_process(proj.paths, ports)
    assert code == EXIT_STOPPED
    assert [x["state"] for x in lines] == ["refused"] and lines[0]["reason"].startswith(
        "the kill switch is active"
    )
    again = read_manifest(paths)
    assert again is not None and again.run_id == man.run_id

    with Ledger(paths.control_db) as led:
        Budget(led).set_flag(STOP_FLAG, "0", actor="operator", reason="s04 resume")
    sup2 = runtime.start(proj, ports)
    second = sup2.wait_state("running")
    assert (second["release_id"], second["release_source"]) == (release_id, "recorded")
    assert second["run_id"] != first["run_id"]
    replay = predict(second["urls"]["predict"], records, "s04-key-1")
    assert replay.status_code == 200 and replay.content == online.content  # recorded before the stop
    state_is_kept()  # a restart is not a new release and the replay records nothing new
    fresh = predict(second["urls"]["predict"], proj.records(2), "s04-key-2")
    assert fresh.status_code == 200
    after = db_rows(proj, "SELECT count(*) FROM prediction_requests")[0][0]
    assert after == counts[0][0] + 1
    assert sup2.stop(signal.SIGTERM) == EXIT_OK
    if batch_problem is not None:
        pytest.fail(batch_problem)


# ----------------------------------------------------------------------------- S04-S5


def test_sigint_leaves_no_owned_process_and_spares_foreign(
    proj: Proj, runtime: Runtime, sleeper: Callable[..., subprocess.Popen[bytes]]
) -> None:
    issue_permit(proj)
    foreign = sleeper()  # an unrelated process of the same user
    other_project = sleeper({TOKEN_ENV: secrets.token_hex(16)})  # another project's runtime child
    ports = free_ports("review", "worker", "router")
    sup = runtime.start(proj, ports)
    sup.wait_state("running")
    man = read_manifest(proj.paths)
    assert man is not None
    ours = {e.pid for e in man.processes}
    assert ours <= {p.pid for p in token_holders(man.token, proj.root)}

    os.kill(sup.proc.pid, signal.SIGINT)
    assert sup.proc.wait(180) == EXIT_OK
    final = sup.last()
    assert final["state"] == "stopped" and final["reason"] == "SIGINT"
    assert set(final["stopped"].values()) == {"stopped"}
    for e in man.processes:
        assert pid_state(e.pid, e.create_time) == "gone", e.role
    assert token_holders(man.token, proj.root) == []
    assert not any(port_in_use("127.0.0.1", port) for port in ports.values())
    assert foreign.poll() is None and other_project.poll() is None

    # a manifest whose pids now belong to other processes (pid reuse, another project): `stop`
    # signals none of them
    after = read_manifest(proj.paths)
    assert after is not None
    review, worker, router = (after.entry(r) for r in ("review", "worker", "router"))
    assert review is not None and worker is not None and router is not None
    reset = {"end": None, "stopped_at": None, "exit_code": None}
    forged = after.update(
        state="running",
        supervisor=SupervisorEntry(
            pid=foreign.pid, create_time=ctime(foreign.pid), started_at=after.started_at
        ),
        processes=[
            review.model_copy(update={**reset, "pid": foreign.pid, "create_time": ctime(foreign.pid) - 5.0}),
            worker.model_copy(update={**reset, "pid": foreign.pid, "create_time": ctime(foreign.pid)}),
            router.model_copy(
                update={**reset, "pid": other_project.pid, "create_time": ctime(other_project.pid)}
            ),
        ],
    )
    write_manifest(proj.paths, forged)
    report = stop_runtime(proj.paths, grace_s=2.0)
    assert report.supervisor == "not_running"  # same pid and start time, but not holding the lock
    assert report.processes == {"router": "not_owned", "worker": "not_owned", "review": "not_owned"}
    time.sleep(0.5)
    assert foreign.poll() is None and other_project.poll() is None


# ----------------------------------------------------------------------------- S04-S6


def test_double_start_is_refused(
    proj: Proj, runtime: Runtime, template: dict[str, str], tmp_path: Path
) -> None:
    ports = free_ports("review", "worker", "router")
    first = runtime.start(proj, ports)  # no permit yet: waiting_human with the review page up
    first.wait_state("waiting_human")
    before = read_manifest(proj.paths)
    assert before is not None

    # the same project again (other ports): refused at once, nothing started, nothing changed
    code, lines, err = start_in_process(proj.paths, free_ports("review", "worker", "router"))
    assert code == EXIT_BUSY and [x["state"] for x in lines] == ["refused"]
    assert "already running" in lines[0]["reason"] and str(first.proc.pid) in lines[0]["reason"]
    assert "starting" not in err
    assert read_manifest(proj.paths) == before
    assert first.proc.poll() is None
    assert http(f"http://127.0.0.1:{ports['review']}/livez").status_code == 200

    # another project on the same ports: refused as busy; the first run's processes are untouched
    other = make_proj(template, tmp_path / "other")
    code, lines, err = start_in_process(other.paths, ports)
    assert code == EXIT_BUSY and [x["state"] for x in lines] == ["refused"]
    busy = lines[0]["reason"]
    assert f"review port {ports['review']}" in busy and "not touched" in busy and "starting" not in err
    assert read_manifest(other.paths) is None
    assert read_manifest(proj.paths) == before and first.proc.poll() is None
    review = before.entry("review")
    assert review is not None and is_owned(review, proj.root)
    assert http(f"http://127.0.0.1:{ports['review']}/livez").status_code == 200

    assert first.stop(signal.SIGTERM) == EXIT_WAITING_HUMAN


# ----------------------------------------------------------------------------- S04-S7


def test_waiting_human_is_not_a_deploy(proj: Proj, runtime: Runtime) -> None:
    paths = proj.paths
    ports = free_ports("review", "worker", "router")
    review_base = f"http://127.0.0.1:{ports['review']}"

    # no permit: waiting_human, the review URL and how to resume; no worker, no router, no release
    sup = runtime.start(proj, ports)
    waiting = sup.wait_state("waiting_human")
    assert waiting["deployed"] is False
    assert waiting["review_url"] == f"{review_base}/review?report={proj.report}"
    assert any("no release permit" in r for r in waiting["reasons"])
    assert waiting["review_url"] in waiting["resume"] and "make demo" in waiting["resume"]
    assert waiting["urls"] == {"review": review_base}
    man = read_manifest(paths)
    assert man is not None and man.state == "waiting_human" and man.release is None
    assert man.waiting is not None and man.waiting.review_url == waiting["review_url"]
    assert [e.role for e in man.processes] == ["review"]
    index = http(review_base + "/")
    assert index.status_code == 200 and proj.report in index.text
    assert releases.current_release(paths, CASE) is None and rt.read_route(paths, CASE) is None
    assert not port_in_use("127.0.0.1", ports["worker"]) and not port_in_use("127.0.0.1", ports["router"])
    time.sleep(1.5)  # it keeps waiting (several permit polls)
    assert sup.proc.poll() is None and read_manifest(paths).state == "waiting_human"  # type: ignore[union-attr]

    # stopping the wait is not a success, and nothing was deployed
    code = sup.stop(signal.SIGTERM)
    assert code == EXIT_WAITING_HUMAN and code != EXIT_OK
    assert [rec["state"] for rec in sup.lines] == ["waiting_human", "stopped"]
    assert sup.last()["previous_state"] == "waiting_human"
    assert not (layout(paths).logs / "worker.log").exists()  # no worker was ever started
    assert releases.current_release(paths, CASE) is None

    # the human approves through the review page while a run waits; that run then deploys
    sup2 = runtime.start(proj, ports)
    sup2.wait_state("waiting_human")
    auth = {"Authorization": f"Bearer {proj.operator}"}
    with httpx.Client(base_url=review_base, trust_env=False, timeout=300) as c:
        settings = c.post(
            f"/settings/{CASE}", json={"default_expiry_hours": 24, "max_expiry_hours": 72}, headers=auth
        )
        assert settings.status_code == 201, settings.text
        packet = c.get("/api/review", params={"report": proj.report})
        assert packet.status_code == 200 and not packet.json()["problems"], packet.text
        assert packet.json()["rollback_target"] is None  # the release records: no release yet
        body = {
            "idempotency_key": "s04-human-0001",
            "candidate": proj.candidate,
            "evaluation_report": proj.report,
            "target": {"case": CASE},
            "expected_current_release": None,
            "review": packet.json()["review"],
        }
        issued = c.post("/permits", json=body, headers=auth)
        assert issued.status_code == 201, issued.text
    permit_id = issued.json()["permit"]["permit_id"]
    running = sup2.wait_state("running")
    assert running["deployed"] is True and running["release_source"] == "permit"
    assert running["release_id"] == releases.release_id_for(proj.candidate)
    record = releases.current_record(paths, CASE)
    assert record is not None and record.permit_id == permit_id
    assert releases.current_release(paths, CASE) == running["release_id"]
    r = predict(running["urls"]["predict"], proj.records(2), "s04-s7-after-approval")
    assert r.status_code == 200, r.text
    no_url_before(sup2, "waiting_human")
    assert sup2.stop(signal.SIGTERM) == EXIT_OK


# ----------------------------------------------------------------------------- review regressions
# In-process and cheap: the supervisor's decisions are driven step by step (or run() with stubbed
# services); every process here is the test's own (sleepers, lock holders, a fake MLflow server).

LOCK_HOLDER = (
    "import sys, time\n"
    "from pathlib import Path\n"
    "import psutil\n"
    "from filelock import FileLock\n"
    "from mlops_factory.paths import FactoryPaths\n"
    "from mlops_factory.runtime.manifest import Holder, layout, write_holder\n"
    "paths = FactoryPaths(Path(sys.argv[1]))\n"
    "lock = FileLock(str(layout(paths).supervisor_lock))\n"
    "lock.acquire()\n"
    "if sys.argv[2] != '-':\n"
    "    me = psutil.Process()\n"
    "    write_holder(paths, Holder(me.pid, me.create_time(), sys.argv[2], 'run-held'))\n"
    "print('locked', flush=True)\n"
    "time.sleep(600)\n"
)
FAKE_MLFLOW = (
    "import http.server, sys\n"
    "class H(http.server.BaseHTTPRequestHandler):\n"
    "    def do_GET(self):\n"
    "        self.send_response(200); self.end_headers(); self.wfile.write(b'OK')\n"
    "    def log_message(self, *a):\n"
    "        pass\n"
    "http.server.HTTPServer(('127.0.0.1', int(sys.argv[1])), H).serve_forever()\n"
)


def _lock_holder(spawned: Callable[..., subprocess.Popen[bytes]], paths: FactoryPaths, token: str) -> Any:
    """A process that holds the project's supervisor.lock (writing a holder record unless token is '-')."""
    proc = spawned(argv=[sys.executable, "-c", LOCK_HOLDER, str(paths.root), token], stdout=subprocess.PIPE)
    assert proc.stdout is not None and proc.stdout.readline().strip() == b"locked"
    return proc


def _entry(role: str, pid: int, token: str, token_env: str = TOKEN_ENV, managed: bool = True) -> Any:
    from mlops_factory.runtime.manifest import ProcessEntry, now

    t = now()
    return ProcessEntry(
        role=role,  # type: ignore[arg-type]
        pid=pid,
        create_time=ctime(pid),
        port=8101,
        url="http://127.0.0.1:8101",
        token_env=token_env,
        token=token,
        managed=managed,
        started_at=t,
        ready_at=t,
    )


def _manifest(sup_pid: int, token: str, processes: list[Any], run_id: str = "run-a") -> RuntimeManifest:
    from mlops_factory.runtime.manifest import now

    t = now()
    return RuntimeManifest(
        run_id=run_id,
        token=token,
        case=CASE,
        profile="lite",
        state="running",
        mlflow=any(p.role == "mlflow" for p in processes),
        ports={"review": 8200, "worker": 8101, "router": 8000},
        supervisor=SupervisorEntry(pid=sup_pid, create_time=ctime(sup_pid), started_at=t),
        processes=processes,
        started_at=t,
        updated_at=t,
    )


def _server_json(paths: FactoryPaths, pid: int, port: int, token: str) -> None:
    from dataclasses import asdict

    from mlops_factory.tracking import server as srv

    lay = srv.layout(paths.mlflow)
    lay.root.mkdir(parents=True, exist_ok=True)
    h = srv.ServerHandle(
        pid,
        ctime(pid),
        "127.0.0.1",
        port,
        lay.backend_uri,
        str(lay.artifacts),
        token,
        "2026-11-15T00:00:00+00:00",
        str(lay.log),
    )
    lay.state.write_text(json.dumps(asdict(h)))


def _alive(proc: subprocess.Popen[bytes]) -> bool:
    return proc.poll() is None


def test_copied_project_never_stops_the_original_runtime(
    tmp_path: Path, sleeper: Callable[..., subprocess.Popen[bytes]]
) -> None:
    """Review finding 1: `cp -R` copies `.factory`; `stop` and `demo` in the copy touch nothing of A."""
    from mlops_factory.runtime.manifest import MLFLOW_TOKEN_ENV, mlflow_home
    from mlops_factory.runtime.supervisor import project_mlflow

    pa = _bare_project(tmp_path, "A")
    token, mtoken = secrets.token_hex(16), secrets.token_hex(16)
    sup_a = _lock_holder(sleeper, pa, token)
    worker_a = sleeper({TOKEN_ENV: token, "FACTORY_PROJECT_ROOT": str(pa.root)})
    mlflow_a = sleeper({MLFLOW_TOKEN_ENV: mtoken, "HOME": str(mlflow_home(pa.root))})
    worker = _entry("worker", worker_a.pid, token)
    mlflow = _entry("mlflow", mlflow_a.pid, mtoken, token_env=MLFLOW_TOKEN_ENV)
    write_manifest(pa, _manifest(sup_a.pid, token, [mlflow, worker]))
    _server_json(pa, mlflow_a.pid, 5001, mtoken)
    assert supervisor_alive(pa, _manifest(sup_a.pid, token, [mlflow, worker]))  # A's own view
    shutil.copytree(pa.root, tmp_path / "B", symlinks=True)
    pb = FactoryPaths(tmp_path / "B")
    copied = read_manifest(pb)
    assert copied is not None and [e.pid for e in copied.processes] == [mlflow_a.pid, worker_a.pid]

    for e in (worker, mlflow):
        assert ownership(e, pa.root) == "owned" and ownership(e, pb.root) == "foreign"
    assert [p.pid for p in token_holders(token, pa.root)] == [worker_a.pid]
    assert token_holders(token, pb.root) == []  # the sweep of the copy finds nothing of A
    assert not supervisor_alive(pb, copied)
    assert project_mlflow(pa) is not None and project_mlflow(pb) is None  # B never borrows A's server

    # demo in B is refused without advising `make stop`; stop in B signals nothing
    code, lines, err = start_in_process(pb, free_ports("review", "worker", "router"))
    assert code == EXIT_BUSY and [x["state"] for x in lines] == ["refused"]
    reason = lines[0]["reason"]
    assert "another project" in reason and "copied" in reason and "make stop" not in reason
    assert "starting" not in err
    report = stop_runtime(pb, timeout_s=5, grace_s=1)
    assert report.supervisor == "not_running"  # alive with that start time, but not B's lock holder
    assert report.processes == {"worker": "foreign", "mlflow": "foreign"} and report.swept == []
    time.sleep(0.5)
    assert _alive(sup_a) and _alive(worker_a) and _alive(mlflow_a)

    # the same stop in A stops A's processes (the check is about the project, not "never")
    report = stop_runtime(pa, timeout_s=30, grace_s=2)
    assert report.supervisor == "stopped" and report.processes == {"worker": "stopped", "mlflow": "stopped"}
    for proc in (sup_a, worker_a, mlflow_a):
        proc.wait(30)


def _detached(argv: list[str], env: dict[str, str]) -> int:
    """Start a process that is *not* a child of this one (as `factory mlflow start` from another
    shell would leave it): an intermediate process starts it in a new session and exits."""
    launcher = (
        "import subprocess, sys; d = subprocess.DEVNULL; "
        "print(subprocess.Popen(sys.argv[1:], start_new_session=True, stdin=d, stdout=d, stderr=d).pid)"
    )
    out = subprocess.run(
        [sys.executable, "-c", launcher, *argv], env=env, capture_output=True, text=True, timeout=60
    )
    pid = int(out.stdout.strip())
    deadline = time.monotonic() + 30
    while psutil.Process(pid).ppid() == os.getpid():
        assert time.monotonic() < deadline
        time.sleep(0.05)
    return pid


def test_mlflow_server_this_run_did_not_spawn_is_never_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review finding 2: `managed` comes from evidence (a new record naming our own child), never
    from a health probe; a borrowed or concurrently started server is left running."""
    from mlops_factory.runtime.manifest import MLFLOW_TOKEN_ENV, mlflow_home
    from mlops_factory.runtime.supervisor import StartFailure
    from mlops_factory.tracking import server as srv

    paths = _bare_project(tmp_path)
    started: list[tuple[int, float]] = []

    def fake_server(child: bool, port: int | None = None) -> tuple[int, int, str]:
        port, token = port or free_ports("mlflow")["mlflow"], secrets.token_hex(16)
        env = {**os.environ, MLFLOW_TOKEN_ENV: token, "HOME": str(mlflow_home(paths.root))}
        argv = [sys.executable, "-c", FAKE_MLFLOW, str(port)]
        pid = subprocess.Popen(argv, env=env, start_new_session=True).pid if child else _detached(argv, env)
        started.append((pid, ctime(pid)))
        deadline = time.monotonic() + 60
        while not srv.health("127.0.0.1", port):
            assert time.monotonic() < deadline, "fake server did not answer"
            time.sleep(0.1)
        return pid, port, token

    def supervisor(port: int, timeout: float = 30.0) -> Supervisor:
        f = free_ports("review", "worker", "router")
        opts = StartOptions(
            mlflow=True, ports=Ports(port, f["review"], f["worker"], f["router"]), ready_timeout_s=timeout
        )
        sup = Supervisor(paths, opts, out=io.StringIO(), err=io.StringIO())
        sup.lay.ensure()
        sup._preflight()
        sup._begin()
        return sup

    def alive(pid: int) -> bool:
        return pid_state(pid, started[[p for p, _ in started].index(pid)][1]) == "same"

    try:
        # (a) a server of this project already runs; one health probe fails (slow host): borrowed
        pid, port, token = fake_server(child=False)
        _server_json(paths, pid, port, token)
        real, calls = srv.health, []

        def flaky(host: str, p: int, timeout: float = 5.0) -> bool:
            calls.append(p)
            return len(calls) != 1 and real(host, p)

        monkeypatch.setattr(srv, "health", flaky)
        sup = supervisor(port)
        sup._start_mlflow()
        entry = sup._m().entry("mlflow")
        assert entry is not None and entry.managed is False and entry.ready_at is not None
        sup._shutdown()
        assert sup._m().entry("mlflow").end == "left_running" and alive(pid)  # type: ignore[union-attr]

        # (b) it never becomes healthy: the start fails, the server is left as it is
        monkeypatch.setattr(srv, "health", lambda host, p, timeout=5.0: False)
        sup = supervisor(port, timeout=1.0)
        with pytest.raises(StartFailure):
            sup._start_mlflow()
        sup._shutdown()
        assert alive(pid)
        monkeypatch.setattr(srv, "health", real)
        os.kill(pid, signal.SIGKILL)
        srv.layout(paths.mlflow).state.unlink()

        # (c) another start won the race after the checks (e.g. `factory mlflow start` in another
        #     shell): start_server returns that server, which this run did not spawn
        port = free_ports("mlflow")["mlflow"]
        raced: list[int] = []

        def concurrent(mlflow_dir: Path, **kw: Any) -> Any:
            other_pid, _, other_token = fake_server(child=False, port=port)
            raced.append(other_pid)
            _server_json(paths, other_pid, port, other_token)
            return srv.read_state(mlflow_dir)

        monkeypatch.setattr(srv, "start_server", concurrent)
        sup = supervisor(port)
        sup._start_mlflow()
        assert sup.mlflow_started and sup._m().entry("mlflow").managed is False  # type: ignore[union-attr]
        sup._shutdown()
        assert sup._m().entry("mlflow").end == "left_running" and alive(raced[0])  # type: ignore[union-attr]
        os.kill(raced[0], signal.SIGKILL)
        srv.layout(paths.mlflow).state.unlink()

        # (d) control: the server this run spawned (our child, a new record) is stopped
        def spawn(mlflow_dir: Path, **kw: Any) -> Any:
            child_pid, child_port, child_token = fake_server(child=True)
            _server_json(paths, child_pid, child_port, child_token)
            return srv.read_state(mlflow_dir)

        monkeypatch.setattr(srv, "start_server", spawn)
        sup = supervisor(free_ports("mlflow")["mlflow"])
        sup._start_mlflow()
        mine = sup._m().entry("mlflow")
        assert mine is not None and mine.managed is True
        sup._shutdown()
        assert sup._m().entry("mlflow").end == "stopped" and not alive(mine.pid)  # type: ignore[union-attr]
    finally:
        for pid, ct in started:
            if pid_state(pid, ct) == "same":
                os.kill(pid, signal.SIGKILL)


class _StubServices(Supervisor):
    """The real decisions with cheap services: the review entry is a placeholder (this process,
    never token-owned, so never signalled); worker and router are sleepers started by the real
    `_spawn` (they carry the run token, so the real stop applies); readiness is immediate, after
    `during_warmup` ran."""

    during_warmup: Callable[[], None] = staticmethod(lambda: None)  # type: ignore[assignment]

    def _start_review(self) -> None:
        from mlops_factory.runtime.manifest import ProcessEntry, now

        port = self.opts.ports.review
        me = psutil.Process()
        self._save_entry(
            ProcessEntry(
                role="review",
                pid=me.pid,
                create_time=me.create_time(),
                port=port,
                url=f"http://127.0.0.1:{port}",
                token_env=TOKEN_ENV,
                token=self.token,
                started_at=now(),
                ready_at=now(),
            )
        )

    def _spawn(self, role: Any, argv: list[str], port: int, **extra: Any) -> Any:
        return super()._spawn(role, [sys.executable, "-c", "import time; time.sleep(600)"], port, **extra)

    def _await_ready(self, entry: Any, path: str, check: Callable[[Any], bool]) -> Any:
        from mlops_factory.runtime.manifest import now

        if entry.role == "worker":
            type(self).during_warmup()
        ready = entry.model_copy(update={"ready_at": now()})
        self._save_entry(ready)
        return ready


def _stub_supervisor(paths: FactoryPaths, clock: Callable[[], Any] | None = None) -> _StubServices:
    f = free_ports("review", "worker", "router")
    opts = StartOptions(mlflow=False, ports=Ports(5001, f["review"], f["worker"], f["router"]), grace_s=5.0)
    sup = _StubServices(paths, opts, out=io.StringIO(), err=io.StringIO(), clock=clock)
    sup.lay.ensure()
    sup._preflight()
    sup._begin()
    sup._start_review()
    return sup


def _states(sup: Supervisor) -> list[str]:
    assert isinstance(sup.out, io.StringIO)
    return [json.loads(line)["state"] for line in sup.out.getvalue().splitlines()]


def _revoke(p: Proj, permit_id: str) -> None:
    with PermitDesk(
        p.paths,
        tokens=load_token_hashes(p.paths),
        current_release=releases.provider(p.paths),
        model_card=lambda c, r: "test card",
    ) as desk:
        desk.revoke(p.operator, permit_id, reason="s04 regression")


def test_permit_must_still_hold_when_the_release_is_recorded(
    proj: Proj, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review finding 3: the permit is checked again after warm-up, right before the release is
    recorded; a restart refuses a recorded release whose permit was revoked, whose candidate no
    longer verifies, or while the kill switch is set (an expired deploy window is not a reason)."""
    from datetime import UTC, datetime, timedelta

    from mlops_factory.lineage.freeze import bundle_object_digest, load_candidate
    from mlops_factory.lineage.toy import flip_byte
    from mlops_factory.objects import object_dir
    from mlops_factory.runtime.supervisor import _Interrupt

    paths = proj.paths
    shift = {"by": timedelta(0)}

    def clock() -> datetime:
        return datetime.now(UTC) + shift["by"]

    def nothing_recorded() -> None:
        assert releases.current_release(paths, CASE) is None and rt.read_route(paths, CASE) is None

    def worker_stopped(sup: Supervisor) -> None:
        w = sup._m().entry("worker")
        assert w is not None and w.end == "stopped" and pid_state(w.pid, w.create_time) == "gone"

    # (a) revoked during warm-up: not recorded, the worker is stopped, the run waits for a human
    permit = issue_permit(proj)
    monkeypatch.setattr(_StubServices, "during_warmup", staticmethod(lambda: _revoke(proj, permit)))
    sup = _stub_supervisor(paths, clock=clock)
    choice, reasons = sup._select()
    assert choice is not None and choice.permit_id == permit and not reasons
    sup._deploy(choice)
    nothing_recorded()
    worker_stopped(sup)
    assert _states(sup) == ["waiting_human"] and sup._m().state == "waiting_human"
    assert any("revoked" in r for r in sup._m().waiting.reasons)  # type: ignore[union-attr]
    assert sup._shutdown() == EXIT_WAITING_HUMAN

    # (b) expired during warm-up
    permit = _issue(proj, "s04-permit-expiry")
    monkeypatch.setattr(
        _StubServices, "during_warmup", staticmethod(lambda: shift.update(by=timedelta(days=30)))
    )
    sup = _stub_supervisor(paths, clock=clock)
    choice, _ = sup._select()
    assert choice is not None and choice.permit_id == permit
    sup._deploy(choice)
    nothing_recorded()
    worker_stopped(sup)
    assert any("expired" in r for r in sup._m().waiting.reasons)  # type: ignore[union-attr]
    sup._shutdown()
    shift["by"] = timedelta(0)

    # (c) the kill switch during warm-up: the start ends, nothing is recorded
    permit = _issue(proj, "s04-permit-kill")

    def kill_switch(value: str) -> None:
        with Ledger(paths.control_db) as led:
            Budget(led).set_flag(STOP_FLAG, value, actor="operator", reason="s04 regression")

    monkeypatch.setattr(_StubServices, "during_warmup", staticmethod(lambda: kill_switch("1")))
    sup = _stub_supervisor(paths, clock=clock)
    choice, _ = sup._select()
    assert choice is not None
    with pytest.raises(_Interrupt):
        sup._deploy(choice)
    nothing_recorded()
    assert sup.stop_reason == "kill switch" and sup._shutdown() == EXIT_INTERRUPTED
    kill_switch("0")

    # (d) control: an undisturbed permit is recorded and announced
    monkeypatch.setattr(_StubServices, "during_warmup", staticmethod(lambda: None))
    sup = _stub_supervisor(paths, clock=clock)
    choice, _ = sup._select()
    assert choice is not None and choice.permit_id == permit
    sup._deploy(choice)
    record = releases.current_record(paths, CASE)
    assert record is not None and record.permit_id == permit and _states(sup) == ["running"]
    sup._shutdown()

    # restart of the recorded release: an expired deploy window is no reason to refuse it ...
    sup = _stub_supervisor(paths, clock=lambda: datetime.now(UTC) + timedelta(days=30))
    choice, reasons = sup._select()
    assert choice is not None and choice.source == "recorded" and not reasons
    sup._shutdown()

    # ... the kill switch is (the preflight refuses it first; a kill switch set later is seen here)
    sup = _stub_supervisor(paths)
    kill_switch("1")
    choice, reasons = sup._select()
    assert choice is None and any("kill switch" in r for r in reasons)
    kill_switch("0")
    sup._shutdown()

    # ... a candidate that no longer verifies is
    man = load_candidate(paths, proj.candidate)
    model = next(a for a in man.artifacts if a.path.startswith("model/"))
    flip = flip_byte(object_dir(paths.objects, bundle_object_digest(man)) / "artifacts" / model.path)
    sup = _stub_supervisor(paths)
    choice, reasons = sup._select()
    assert choice is None and any("failed verification" in r for r in reasons)
    sup._shutdown()
    flip.restore()

    # ... and a permit revoked after the deploy is: waiting_human with the reason, nothing recorded
    _revoke(proj, permit)
    sup = _stub_supervisor(paths)
    choice, reasons = sup._select()
    assert choice is None and any("was revoked" in r for r in reasons)
    sup._wait_for_human(reasons)
    assert _states(sup) == ["waiting_human"]
    assert [r.release_id for r in releases.history(paths, CASE)] == [record.release_id]
    sup._shutdown()


def _issue(p: Proj, key: str) -> str:
    """Another first-release permit for the same candidate (G03 desk, real clock)."""
    with PermitDesk(
        p.paths,
        tokens=load_token_hashes(p.paths),
        current_release=releases.provider(p.paths),
        model_card=lambda candidate, report: f"Model Card of {candidate} (test copy)",
    ) as desk:
        if desk.settings(CASE) is None:
            desk.set_settings(p.operator, case=CASE, default_expiry_hours=24, max_expiry_hours=72)
        packet = desk.review(evaluation_report=p.report)
        req = PermitRequest(
            idempotency_key=key,
            candidate=p.candidate,
            evaluation_report=p.report,
            target=TARGET,
            expected_current_release=None,
            review=packet.digest,
        )
        return desk.issue(p.operator, req).record.permit.permit_id


class _SelectStops(Supervisor):
    """Review finding 4: a stop request lands while the permit check runs."""

    calls = 0
    spawned: list[str] = []
    how = "signal"

    def _start_review(self) -> None:
        _StubServices._start_review(self)  # type: ignore[arg-type]

    def _reviewable_report(self) -> str | None:
        return None

    def _permit_fingerprint(self) -> Any:
        return time.monotonic()  # "a permit was issued" at every poll

    def _select(self) -> tuple[Any, list[str]]:
        from mlops_factory.runtime.supervisor import Choice

        self.calls += 1
        if self.calls == 1:
            return None, ["no permit yet"]
        if self.how == "signal":
            os.kill(os.getpid(), signal.SIGTERM)  # `make stop` during the deploy check
            time.sleep(0.2)
        else:
            with Ledger(self.paths.control_db) as led:
                Budget(led).set_flag(STOP_FLAG, "1", actor="operator", reason="s04 regression")
        return Choice("sha256:" + "a" * 64, "rel-" + "a" * 64, 0, "permit", "permit-1"), []

    def _spawn(self, role: Any, argv: list[str], port: int, **extra: Any) -> Any:
        self.spawned.append(role)
        raise AssertionError(f"{role} must not be started after a stop request")


def test_stop_during_the_permit_check_never_deploys(tmp_path: Path) -> None:
    assert threading.current_thread() is threading.main_thread()  # the supervisor's signal handlers
    paths = _bare_project(tmp_path)
    for how, reason in (("signal", "SIGTERM"), ("kill switch", "kill switch")):
        f = free_ports("review", "worker", "router")
        opts = StartOptions(
            mlflow=False, ports=Ports(5001, f["review"], f["worker"], f["router"]), poll_s=0.1
        )
        sup = _SelectStops(paths, opts, out=io.StringIO(), err=io.StringIO())
        sup.how = how
        sup.spawned = []
        code = sup.run()
        assert code == EXIT_WAITING_HUMAN, sup.err.getvalue()  # type: ignore[attr-defined]
        assert sup.calls == 2 and sup.spawned == []
        assert _states(sup) == ["waiting_human", "stopped"]
        assert sup._m().reason == reason and releases.current_release(paths, CASE) is None
        with Ledger(paths.control_db) as led:
            Budget(led).set_flag(STOP_FLAG, "0", actor="operator", reason="s04 regression")


def test_forged_supervisor_entry_is_never_signalled(
    tmp_path: Path, sleeper: Callable[..., subprocess.Popen[bytes]]
) -> None:
    """Review finding 5: the supervisor is the lock holder named by the holder record, nothing else."""
    from mlops_factory.runtime.manifest import Holder, write_holder

    paths = _bare_project(tmp_path)
    mark = tmp_path / "foreign-got"
    trap = f"import signal, sys, time; signal.signal(signal.SIGTERM, lambda *a: (open({str(mark)!r}, 'w').write('TERM'), sys.exit(3))); time.sleep(600)"  # noqa: E501
    foreign = sleeper(argv=[sys.executable, "-c", trap])
    token = secrets.token_hex(16)
    holder = _lock_holder(sleeper, paths, "-")  # someone holds the lock, without a holder record
    time.sleep(0.3)
    forged = _manifest(foreign.pid, token, [], run_id="run-x")
    write_manifest(paths, forged)
    assert not supervisor_alive(paths, forged)
    assert stop_runtime(paths, timeout_s=5, grace_s=1).supervisor == "not_running"
    # a forged holder record naming the foreign process: it does not have the lock file open
    write_holder(paths, Holder(foreign.pid, ctime(foreign.pid), token, "run-x"))
    write_manifest(paths, forged)
    assert not supervisor_alive(paths, forged)
    assert stop_runtime(paths, timeout_s=5, grace_s=1).supervisor == "not_running"
    time.sleep(0.5)
    assert _alive(foreign) and not mark.exists()

    # control: the real lock holder with its own holder record is recognised and stopped
    os.killpg(holder.pid, signal.SIGKILL)
    holder.wait(30)
    real = _lock_holder(sleeper, paths, token)
    named = _manifest(real.pid, token, [], run_id="run-y")
    write_manifest(paths, named)
    assert supervisor_alive(paths, named)
    real_ct = ctime(real.pid)
    assert stop_runtime(paths, timeout_s=30, grace_s=1).supervisor == "stopped"
    real.wait(30)  # (its exit code reads 0 here: stop_runtime's psutil wait reaped this test's child)
    assert pid_state(real.pid, real_ct) == "gone" and _alive(foreign) and not mark.exists()


def test_exclusive_lease_lasts_while_its_work_runs(
    tmp_path: Path, sleeper: Callable[..., subprocess.Popen[bytes]]
) -> None:
    """Review finding 6: killing the wrapper does not free the lease while forked work runs."""
    from mlops_factory.runtime.exclusive import ROOT_ENV
    from mlops_factory.runtime.exclusive import TOKEN_ENV as LEASE_ENV

    paths = _bare_project(tmp_path)
    env = {"FACTORY_PROJECT_ROOT": str(paths.root)}
    cmd = [sys.executable, "-m", "mlops_factory.runtime.exclusive", "run", "--kind", "training", "--"]

    def held_with_children(proc: subprocess.Popen[bytes], n: int) -> list[psutil.Process]:
        deadline = time.monotonic() + 120
        while True:
            h = current_holder(paths)
            kids = psutil.Process(proc.pid).children(recursive=True) if _alive(proc) else []
            if h is not None and len(kids) >= n:
                assert h.pid == proc.pid and h.pgid == proc.pid
                return kids
            assert time.monotonic() < deadline, "the training never started its work"
            time.sleep(0.1)

    # (a) a shell that forks the work (`sh -c`, like `uv run` / make): the process group keeps it
    #     (macOS does not show the environment of its system binaries)
    shell = sleeper(env, argv=[*cmd, "/bin/sh", "-c", "sleep 120; true"])
    work = held_with_children(shell, 1)[0]
    os.kill(shell.pid, signal.SIGKILL)
    shell.wait(30)
    assert work.is_running()
    with pytest.raises(ExclusiveBusy, match="of its work still run"):
        acquire(paths, "load_test")
    work.kill()
    work.wait(30)
    assert current_holder(paths) is None
    release(paths, acquire(paths, "load_test"))

    # (b) work that left the process group (its own session) still carries the lease token
    spawn = (
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], start_new_session=True)\n"
        "time.sleep(120)\n"
    )
    trainer = sleeper(env, argv=[*cmd, sys.executable, "-c", spawn])
    detached = held_with_children(trainer, 1)[0]
    assert os.getpgid(detached.pid) != trainer.pid and detached.environ()[LEASE_ENV]
    assert detached.environ()[ROOT_ENV] == str(paths.root.resolve())
    os.killpg(trainer.pid, signal.SIGKILL)  # the whole group of the command
    trainer.wait(30)
    with pytest.raises(ExclusiveBusy):
        acquire(paths, "load_test")
    detached.kill()
    detached.wait(30)
    assert current_holder(paths) is None

    # (c) a `hold` whose subprocess outlives the block: the lease stays until that work ends
    with hold(paths, "training", detail="in process"):
        child = sleeper()  # inherits the lease token from this process's environment
    assert current_holder(paths) is not None
    with pytest.raises(ExclusiveBusy):
        acquire(paths, "load_test")
    child.kill()
    child.wait(30)
    assert current_holder(paths) is None
    release(paths, acquire(paths, "load_test"))


def test_route_generations_only_increase_and_releases_need_a_permit(tmp_path: Path) -> None:
    """Review finding 7."""
    from mlops_factory.runtime.manifest import atomic_write_text

    paths = _bare_project(tmp_path)
    c1, c2 = "sha256:" + "1" * 64, "sha256:" + "2" * 64
    r1, r2 = releases.release_id_for(c1), releases.release_id_for(c2)
    first = rt.publish_route(
        paths,
        case=CASE,
        generation=0,
        release_id=r1,
        candidate=c1,
        upstream="http://127.0.0.1:8101",
        expected_generation=None,
    )
    table = rt.RouteTable(rt.route_path(paths, CASE), CASE)
    assert table.get() == first
    for gen in (0,):  # the generation in use, with another release and upstream
        with pytest.raises(rt.RouteConflict, match="must increase"):
            rt.publish_route(
                paths,
                case=CASE,
                generation=gen,
                release_id=r2,
                candidate=c2,
                upstream="http://127.0.0.1:9999",
                expected_generation=0,
            )
    assert rt.read_route(paths, CASE) == first and table.get() == first
    second = rt.publish_route(
        paths,
        case=CASE,
        generation=1,
        release_id=r2,
        candidate=c2,
        upstream="http://127.0.0.1:8102",
        expected_generation=0,
    )
    time.sleep(0.01)
    assert table.get() == second
    # a document rewritten in place at the generation in use is ignored by the router
    same_gen = second.model_copy(update={"upstream": "http://127.0.0.1:9999"})
    atomic_write_text(rt.route_path(paths, CASE), json.dumps(same_gen.model_dump(mode="json")))
    assert table.get() == second

    with pytest.raises(TypeError):
        releases.record_release(paths, case=CASE, candidate=c1, expected_current=None, recorded_by="x")  # type: ignore[call-arg]
    with pytest.raises(releases.ReleaseRefused, match="unknown"):
        releases.record_release(
            paths,
            case=CASE,
            candidate=c1,
            expected_current=None,
            recorded_by="anyone",
            permit_id="permit-0000000000000000",
            permit_digest="sha256:" + "3" * 64,
        )
    assert releases.current_release(paths, CASE) is None and releases.history(paths, CASE) == []


class _PortTaken(Supervisor):
    taken: socket.socket | None = None

    def _preflight(self) -> None:
        super()._preflight()
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", self.opts.ports.review))
        s.listen(1)
        self.taken = s  # someone else takes the port after the checks


def test_port_taken_after_the_checks_is_busy(tmp_path: Path) -> None:
    paths = _bare_project(tmp_path)
    f = free_ports("review", "worker", "router")
    opts = StartOptions(mlflow=False, ports=Ports(5001, f["review"], f["worker"], f["router"]))
    sup = _PortTaken(paths, opts, out=io.StringIO(), err=io.StringIO())
    try:
        code = sup.run()
        assert code == EXIT_BUSY
        assert _states(sup) == ["failed"] and "was taken" in (sup._m().reason or "")
        assert sup._m().processes == []  # nothing was started
        assert sup.taken is not None and port_in_use("127.0.0.1", f["review"])  # the holder untouched
    finally:
        if sup.taken is not None:
            sup.taken.close()
