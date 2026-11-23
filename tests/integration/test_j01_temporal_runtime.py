"""J01 (integration): the REAL `temporal server start-dev` under supervision, on loopback temp ports.

Scenarios: J01-S2 (loopback only, busy port refused without touching its holder, stop only what we own)
and J01-S3 (workflows survive stop and kill -9 through the persistent DB; the stale record is detected
and `start` recovers). `factory reconcile` after kill -9 belongs to J03; here the Factory-side recovery
is `status` -> stale -> `start`.

Never uses 7233/8233 and never the real `.factory`: every server lives under tmp_path with free ports.
A missing or too old `temporal` binary FAILS these tests with an explicit message (it is not a skip): the
Mac setup is part of the contract (`brew install temporal`, docs/dev/report/m7-spike.md).
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

import psutil
import pytest
from temporalio.client import Client, WorkflowExecutionStatus
from typer.testing import CliRunner

from mlops_factory.orchestration import runtime as rt
from mlops_factory.orchestration.cli import temporal_app
from mlops_factory.profiles import get_profile
from mlops_factory.tracking.env import merge_no_proxy

pytestmark = [pytest.mark.timeout(240)]

TASK_QUEUE = "j01-nobody-polls-this"


def _require_temporal() -> rt.TemporalBinary:
    try:
        return rt.resolve_binary(rt.layout_for(Path(__file__).resolve().parents[2] / ".factory").tools)
    except rt.TemporalRuntimeError as exc:
        pytest.fail(
            "J01 integration tests need the `temporal` CLI (Homebrew, version >= "
            f"{'.'.join(map(str, rt.MIN_VERSION))}) on PATH or in .factory/tools/: {exc} "
            "They do not skip when it is missing.",
            pytrace=False,
        )


@pytest.fixture(scope="module")
def temporal_binary() -> rt.TemporalBinary:
    return _require_temporal()


def _free_ports(n: int) -> list[int]:
    socks: list[socket.socket] = []
    ports: list[int] = []
    try:
        while len(ports) < n:
            s = socket.socket()
            s.bind(("127.0.0.1", 0))
            p = s.getsockname()[1]
            if p in rt.TEMPORAL_DEFAULT_PORTS:
                s.close()
                continue
            socks.append(s)
            ports.append(p)
    finally:
        for s in socks:
            s.close()
    return ports


def _kill_recorded_server(factory: Path) -> None:
    """Finalizer: whatever happened in the test, no server of this temp project survives."""
    with contextlib.suppress(Exception):  # a finalizer must reach the hard kill below
        rt.stop_server(factory, grace_s=5)
    lay = rt.layout_for(factory)
    handle = rt.read_state(lay)
    if handle is not None:
        for p in rt._owned_processes(handle):
            with contextlib.suppress(psutil.Error):
                p.kill()
    for p in psutil.process_iter():  # last resort: anything whose command line points at our temp db
        try:
            if str(lay.db) in " ".join(p.cmdline()):
                p.kill()
        except (psutil.Error, OSError):
            continue


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A temp `.factory` directory; its server (if any) is killed at teardown."""
    monkeypatch.setenv("no_proxy", merge_no_proxy(None))
    monkeypatch.setenv("NO_PROXY", merge_no_proxy(None))
    factory = tmp_path / "proj" / ".factory"
    factory.mkdir(parents=True)
    try:
        yield factory
    finally:
        _kill_recorded_server(factory)


def _gone(pid: int, timeout: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
            return True
        time.sleep(0.05)
    return False


def _workflow_status(address: str, workflow_id: str) -> str:
    async def go() -> str:
        client = await Client.connect(address)
        desc = await client.get_workflow_handle(workflow_id).describe()
        assert desc.status is not None
        return WorkflowExecutionStatus(desc.status).name

    return asyncio.run(asyncio.wait_for(go(), 30))


def _start_waiting_workflow(address: str, workflow_id: str) -> None:
    """A workflow with no worker polling its task queue: it stays RUNNING (no raw data involved)."""

    async def go() -> None:
        client = await Client.connect(address)
        await client.start_workflow("J01Wait", id=workflow_id, task_queue=TASK_QUEUE)

    asyncio.run(asyncio.wait_for(go(), 30))


def _listen_sockets(pid: int) -> list[tuple[str, int]]:
    """The OS socket table for the pid (psutil), independent of the runtime module's own helper."""
    return sorted(
        (str(c.laddr.ip), int(c.laddr.port))
        for c in psutil.Process(pid).net_connections(kind="inet")
        if c.status == psutil.CONN_LISTEN
    )


# ------------------------------------------------------------------ J01-S2 + J01-S3


def test_loopback_start_stop_persistence_and_kill9_recovery(
    project: Path, temporal_binary: rt.TemporalBinary
) -> None:
    grpc_port, ui_port = _free_ports(2)
    assert not {grpc_port, ui_port} & {7233, 8233}
    lay = rt.layout_for(project)
    wf_a, wf_b = f"j01-a-{uuid.uuid4().hex[:8]}", f"j01-b-{uuid.uuid4().hex[:8]}"
    lite = get_profile("lite")

    # --- start: ready, owned, loopback only
    t0 = time.monotonic()
    h1 = rt.start_server(project, grpc_port=grpc_port, ui_port=ui_port, profile=lite)
    start_s = time.monotonic() - t0
    assert start_s < 60
    assert h1.recovered_from_pid is None
    assert h1.version == temporal_binary.version
    assert Path(h1.db) == lay.db and lay.db.parent == project / "temporal"
    status = rt.server_status(project, profile=lite)
    assert status["state"] == "running" and status["serving"] is True and status["pid"] == h1.pid
    assert status["grpc_port"] == grpc_port and status["ui_port"] == ui_port
    assert status["rss_bytes"] and status["rss_bytes"] > 10 * 1024**2  # measured, not assumed
    assert status["rss_verdict"]["fits"] is True and "token" not in status
    assert status["rss_components_counted"] == ["temporal_server"]
    # the record is private (0600 in a 0700 directory) and the public view shows no absolute path
    assert lay.state.stat().st_mode & 0o777 == 0o600
    assert lay.root.stat().st_mode & 0o777 == 0o700 and lay.home.stat().st_mode & 0o777 == 0o700
    assert status["db"] == ".factory/temporal/temporal.db" and str(project.parent) not in json.dumps(status)

    listeners = _listen_sockets(h1.pid)
    assert (("127.0.0.1", grpc_port) in listeners) and (("127.0.0.1", ui_port) in listeners)
    assert {ip for ip, _ in listeners} == {"127.0.0.1"}  # no 0.0.0.0, no ::, no LAN address
    assert [x for x in psutil.Process(h1.pid).net_connections(kind="udp")] == []

    # --- a workflow that stays RUNNING (no worker)
    address = h1.address
    _start_waiting_workflow(address, wf_a)
    assert _workflow_status(address, wf_a) == "RUNNING"

    # --- graceful stop: only our process, DB kept, port freed
    assert rt.stop_server(project) is True
    assert _gone(h1.pid)
    assert not lay.state.exists() and lay.db.exists() and lay.db.stat().st_size > 0
    assert rt.server_status(project)["state"] == "stopped"
    assert not rt.port_in_use("127.0.0.1", grpc_port)
    assert rt.stop_server(project) is False  # nothing left to stop

    # --- restart on the same DB: the workflow is still RUNNING
    h2 = rt.start_server(project, grpc_port=grpc_port, ui_port=ui_port)
    assert h2.pid != h1.pid and h2.recovered_from_pid is None
    assert _workflow_status(h2.address, wf_a) == "RUNNING"
    # start is idempotent for the same ports: the same server comes back, nothing is restarted
    assert rt.start_server(project, grpc_port=grpc_port, ui_port=ui_port).pid == h2.pid
    # ...but a different port is refused while ours runs
    with pytest.raises(rt.TemporalRuntimeError) as err:
        rt.start_server(project, grpc_port=_free_ports(1)[0], ui_port=ui_port)
    assert err.value.code == rt.ALREADY_RUNNING
    _start_waiting_workflow(h2.address, wf_b)

    # --- kill -9: stale record detected, start recovers on the same DB
    os.kill(h2.pid, signal.SIGKILL)
    assert _gone(h2.pid)
    stale = rt.server_status(project)
    assert stale["state"] == "stale" and stale["pid"] == h2.pid
    assert lay.state.exists()  # the record is evidence until `start` replaces it
    h3 = rt.start_server(project, grpc_port=grpc_port, ui_port=ui_port)
    assert h3.recovered_from_pid == h2.pid and h3.pid not in (h1.pid, h2.pid)
    assert rt.server_status(project)["state"] == "running"
    assert _workflow_status(h3.address, wf_a) == "RUNNING"
    assert _workflow_status(h3.address, wf_b) == "RUNNING"

    assert rt.stop_server(project) is True
    assert _gone(h3.pid)


def test_a_copied_project_record_does_not_let_another_project_stop_our_server(
    project: Path, tmp_path: Path, temporal_binary: rt.TemporalBinary
) -> None:
    grpc_port, ui_port = _free_ports(2)
    handle = rt.start_server(project, grpc_port=grpc_port, ui_port=ui_port)
    other = tmp_path / "copy" / ".factory"
    other_lay = rt.layout_for(other)
    other_lay.root.mkdir(parents=True)
    shutil.copy(rt.layout_for(project).state, other_lay.state)
    assert rt.stop_server(other, grace_s=2) is False  # pid, start time and token match, the project does not
    assert psutil.pid_exists(handle.pid)
    assert rt.server_status(project)["state"] == "running"
    assert rt.stop_server(project) is True


# ------------------------------------------------------------------ J01-S2: busy ports


def _spawn_listener(port: int, host: str = "127.0.0.1") -> subprocess.Popen[str]:
    code = (
        "import socket,sys,time\n"
        "s=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
        f"s.bind(('{host}',{port})); s.listen(5); print('ready', flush=True)\n"
        "time.sleep(300)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert proc.stdout is not None and proc.stdout.readline().strip() == "ready"
    return proc


@pytest.mark.parametrize("busy", ["grpc", "ui", "grpc-wildcard"])
def test_busy_port_is_refused_and_the_occupying_process_stays_alive(
    project: Path, temporal_binary: rt.TemporalBinary, busy: str
) -> None:
    grpc_port, ui_port = _free_ports(2)
    # "grpc-wildcard": the holder listens on 0.0.0.0, which a bind-only probe misses on macOS
    holder = _spawn_listener(
        ui_port if busy == "ui" else grpc_port, "0.0.0.0" if busy == "grpc-wildcard" else "127.0.0.1"
    )
    try:
        before = psutil.Process(holder.pid).create_time()
        with pytest.raises(rt.TemporalRuntimeError) as err:
            rt.start_server(project, grpc_port=grpc_port, ui_port=ui_port)
        assert err.value.code == rt.PORT_IN_USE
        assert holder.poll() is None  # alive, same process
        assert psutil.Process(holder.pid).create_time() == before
        with socket.create_connection(("127.0.0.1", ui_port if busy == "ui" else grpc_port), timeout=2):
            pass  # still accepting connections
        assert not rt.layout_for(project).state.exists()
        assert rt.server_status(project)["state"] == "stopped"
        # `stop` while only a foreign process holds the port does not touch it either
        assert rt.stop_server(project, grace_s=2) is False
        assert holder.poll() is None
    finally:
        holder.kill()
        holder.wait(timeout=10)


def test_the_documented_default_ports_are_not_temporals_own() -> None:
    assert not {rt.DEFAULT_GRPC_PORT, rt.DEFAULT_UI_PORT} & {7233, 8233}


# ------------------------------------------------------------------ J01-S4: explicit stop over the target


def test_a_measured_rss_over_the_profile_target_stops_the_server_and_says_so(
    project: Path, temporal_binary: rt.TemporalBinary
) -> None:
    grpc_port, ui_port = _free_ports(2)
    tiny = dataclasses.replace(
        get_profile("lite"), rss_target_gib=16 / 1024
    )  # 16 MiB: a real server exceeds it
    with pytest.raises(rt.TemporalRuntimeError) as err:
        rt.start_server(project, grpc_port=grpc_port, ui_port=ui_port, profile=tiny)
    assert err.value.code == rt.RSS_EXCEEDS_PROFILE
    assert "EXCEEDS" in err.value.detail and "lite profile target" in err.value.detail
    assert not rt.layout_for(project).state.exists()
    assert not rt.port_in_use("127.0.0.1", grpc_port)  # the server it had started is gone
    assert not any(str(rt.layout_for(project).db) in " ".join(_cmd(p)) for p in psutil.process_iter())


def _cmd(p: psutil.Process) -> list[str]:
    try:
        return p.cmdline()
    except (psutil.Error, OSError):
        return []


# ------------------------------------------------------------------ the CLI over the real server


def test_cli_start_status_stop_reason_codes_and_exit_codes(
    project: Path, tmp_path: Path, temporal_binary: rt.TemporalBinary, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = project.parent
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n")
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(root))
    monkeypatch.chdir(tmp_path)  # the CLI chdirs into the root; monkeypatch restores this
    grpc_port, ui_port = _free_ports(2)
    runner = CliRunner()
    ports = ["--port", str(grpc_port), "--ui-port", str(ui_port)]

    out = runner.invoke(temporal_app, ["status"])
    assert out.exit_code == 0 and json.loads(out.stdout)["state"] == "stopped"

    out = runner.invoke(temporal_app, ["start", *ports, "--profile", "lite"])
    assert out.exit_code == 0, out.output
    started = json.loads(out.stdout)
    assert started["state"] == "running" and started["ok"] is True and "token" not in started
    assert started["grpc_port"] == grpc_port
    assert started["db"] == ".factory/temporal/temporal.db"
    assert str(root) not in out.stdout and str(Path.home()) not in out.stdout  # no absolute paths printed

    out = runner.invoke(temporal_app, ["status", "--profile", "lite"])
    doc = json.loads(out.stdout)
    assert str(root) not in out.stdout and str(Path.home()) not in out.stdout
    assert out.exit_code == 0 and doc["state"] == "running" and doc["serving"] is True
    assert doc["pid"] == started["pid"] and doc["rss_verdict"]["fits"] is True
    assert runner.invoke(temporal_app, ["status", "--text"]).stdout.startswith("temporal state=running")

    # a second start on a different port: explicit reason code, nonzero, the running server untouched
    other = runner.invoke(
        temporal_app, ["start", "--port", str(_free_ports(1)[0]), "--ui-port", str(ui_port)]
    )
    assert other.exit_code == 1
    assert json.loads(other.stdout)["reason"] == "already_running"
    assert psutil.pid_exists(started["pid"])

    assert runner.invoke(temporal_app, ["status", "--profile", "huge"]).exit_code == 64

    out = runner.invoke(temporal_app, ["stop"])
    assert out.exit_code == 0 and json.loads(out.stdout) == {"ok": True, "stopped": True}
    assert _gone(started["pid"])

    # after kill -9 the status is nonzero (stale) and start recovers
    out = runner.invoke(temporal_app, ["start", *ports])
    pid = json.loads(out.stdout)["pid"]
    os.kill(pid, signal.SIGKILL)
    assert _gone(pid)
    out = runner.invoke(temporal_app, ["status"])
    assert out.exit_code == 1 and json.loads(out.stdout)["state"] == "stale"
    out = runner.invoke(temporal_app, ["start", *ports])
    assert out.exit_code == 0 and json.loads(out.stdout)["recovered_from_pid"] == pid
    assert runner.invoke(temporal_app, ["stop"]).exit_code == 0


def test_cli_refuses_a_missing_binary_with_a_reason_code(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = project.parent
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n")
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(root))
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    monkeypatch.chdir(tmp_path)
    out = CliRunner().invoke(temporal_app, ["start", "--port", "19101", "--ui-port", "19102"])
    assert out.exit_code == 1
    assert json.loads(out.stdout)["reason"] == "temporal_missing"
    assert not (project / "temporal").exists()
