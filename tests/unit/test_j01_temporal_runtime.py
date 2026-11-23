"""J01 (unit): the Temporal runtime's refusals, ownership and RSS accounting, without the real server.

Scenarios: J01-S1 (binary and version refusals with reason codes, no network) and J01-S4 (RSS against the
profile target). The ownership and port-busy tests that use fake processes also back J01-S2; the real
server is in tests/integration/test_j01_temporal_runtime.py.
"""

from __future__ import annotations

import dataclasses
import json
import os
import socket
import stat
import subprocess
import sys
import textwrap
import time
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

import psutil
import pytest

from mlops_factory.orchestration import runtime as rt
from mlops_factory.profiles import GIB, PROFILES, get_profile, temporal_rss_fits

MIB = 1024**2


def _fake_temporal(directory: Path, body: str) -> Path:
    """An executable `temporal` stand-in: a shell script whose behaviour is `body`."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "temporal"
    path.write_text("#!/bin/sh\n" + textwrap.dedent(body))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _prints(version_line: str, code: int = 0) -> str:
    return f'if [ "$1" = "--version" ]; then echo "{version_line}"; exit {code}; fi\nexit 9\n'


# ------------------------------------------------------------------ J01-S1: binary and version


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("temporal version 1.6.1 (Server 1.30.1, UI 2.45.3)", ((1, 6, 1), False)),
        ("temporal version 1.10.1 (Server 1.31.0, UI 2.50.0)\n", ((1, 10, 1), False)),
        ("temporal version 2.0.0", ((2, 0, 0), False)),
        ("temporal version 1.6.1-rc2 (Server 1.30.1)", ((1, 6, 1), True)),
        ("temporal version 1.6.1+build7 (Server 1.30.1)", ((1, 6, 1), False)),
        ("temporal version 1.6 (Server 1.30.1)", None),
        ("tctl version 1.18.1", None),
        ("", None),
        ("version 1.6.1", None),
        ("temporal version one.six.one", None),
    ],
)
def test_parse_version(text: str, expected: tuple[tuple[int, int, int], bool] | None) -> None:
    assert rt.parse_version(text) == expected


@pytest.mark.parametrize("line", ["temporal version 1.6.1 (Server 1.30.1)", "temporal version 1.10.1 (S 1)"])
def test_measured_version_and_newer_are_accepted(tmp_path: Path, line: str) -> None:
    binary = _fake_temporal(tmp_path / "bin", _prints(line))
    assert rt.read_version(binary) == line.split()[2]


@pytest.mark.parametrize(
    "line",
    [
        "temporal version 1.6.0 (Server 1.30.0)",
        "temporal version 1.5.9",
        "temporal version 0.9.0",
        "temporal version 1.6.1-rc1 (Server 1.30.1)",  # a pre-release of the measured version is older
    ],
)
def test_older_than_the_measured_version_is_refused_with_a_reason_code(tmp_path: Path, line: str) -> None:
    binary = _fake_temporal(tmp_path / "bin", _prints(line))
    with pytest.raises(rt.TemporalRuntimeError) as err:
        rt.read_version(binary)
    assert err.value.code == rt.VERSION_TOO_OLD == "temporal_version_too_old"
    assert "1.6.1" in err.value.detail


@pytest.mark.parametrize(
    "body",
    [
        _prints("garbage that is not a version"),
        _prints(""),
        _prints("temporal version 1.6.1", code=3),  # a version line but the binary failed: not trusted
        "exit 0\n",  # prints nothing
        "sleep 30\n",  # hangs: bounded by the version timeout
    ],
)
def test_unreadable_version_is_refused_with_a_reason_code(
    tmp_path: Path, body: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rt, "VERSION_TIMEOUT_S", 1.0)
    binary = _fake_temporal(tmp_path / "bin", body)
    with pytest.raises(rt.TemporalRuntimeError) as err:
        rt.read_version(binary)
    assert err.value.code == rt.VERSION_UNREADABLE == "temporal_version_unreadable"


def test_non_executable_binary_is_unreadable_not_a_crash(tmp_path: Path) -> None:
    path = tmp_path / "temporal"
    path.write_text("not a program")
    with pytest.raises(rt.TemporalRuntimeError) as err:
        rt.read_version(path)
    assert err.value.code == rt.VERSION_UNREADABLE


def test_missing_binary_is_refused_with_install_guidance_and_nothing_is_downloaded(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(rt.TemporalRuntimeError) as err:
        rt.resolve_binary(tmp_path / "tools", path_env=str(empty))
    assert err.value.code == rt.TEMPORAL_MISSING == "temporal_missing"
    assert "does not download" in err.value.detail
    assert not (tmp_path / "tools").exists()  # a refusal creates nothing


def test_tools_copy_is_used_only_when_path_has_no_temporal(tmp_path: Path) -> None:
    tools = tmp_path / "tools"
    _fake_temporal(tools, _prints("temporal version 1.7.0"))
    empty = tmp_path / "empty"
    empty.mkdir()
    found = rt.resolve_binary(tools, path_env=str(empty))
    assert (found.source, found.version, Path(found.path)) == ("tools", "1.7.0", tools / "temporal")
    # PATH wins over the tools copy when both exist
    _fake_temporal(tmp_path / "onpath", _prints("temporal version 1.8.0"))
    found = rt.resolve_binary(tools, path_env=str(tmp_path / "onpath"))
    assert (found.source, found.version) == ("PATH", "1.8.0")


def test_a_refused_path_binary_is_never_replaced_by_a_good_tools_copy(tmp_path: Path) -> None:
    tools = tmp_path / "tools"
    _fake_temporal(tools, _prints("temporal version 1.9.0"))  # would pass
    _fake_temporal(tmp_path / "onpath", _prints("temporal version 1.2.0"))  # too old
    with pytest.raises(rt.TemporalRuntimeError) as err:
        rt.resolve_binary(tools, path_env=str(tmp_path / "onpath"))
    assert err.value.code == rt.VERSION_TOO_OLD


def test_tools_file_that_is_not_executable_does_not_count_as_a_binary(tmp_path: Path) -> None:
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "temporal").write_text("#!/bin/sh\n")  # no x bit
    with pytest.raises(rt.TemporalRuntimeError) as err:
        rt.resolve_binary(tools, path_env=str(tmp_path / "nothing"))
    assert err.value.code == rt.TEMPORAL_MISSING


def test_start_refuses_before_creating_anything_when_the_binary_is_unusable(tmp_path: Path) -> None:
    factory = tmp_path / ".factory"
    _fake_temporal(tmp_path / "bin", _prints("temporal version 1.0.0"))
    with pytest.raises(rt.TemporalRuntimeError) as err:
        rt.start_server(factory, grpc_port=19001, ui_port=19002, path_env=str(tmp_path / "bin"))
    assert err.value.code == rt.VERSION_TOO_OLD
    assert not factory.exists()


def test_binary_resolution_uses_no_network_and_runs_only_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Locating and version-checking the binary opens no socket and resolves no name; it executes the
    binary with `--version` only (and refusals take the same path)."""
    touched: list[object] = []
    real_run = subprocess.run
    runs: list[list[str]] = []

    def spy_run(args: list[str], *a: object, **kw: object) -> subprocess.CompletedProcess[str]:
        runs.append(list(args))
        return real_run(args, *a, **kw)  # type: ignore[call-overload,no-any-return]

    for name in ("connect", "connect_ex", "bind", "sendto"):
        monkeypatch.setattr(socket.socket, name, lambda *a, _n=name, **k: touched.append(_n))
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: touched.append("getaddrinfo"))
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: touched.append("create_connection"))
    monkeypatch.setattr(subprocess, "run", spy_run)

    good = _fake_temporal(tmp_path / "good", _prints("temporal version 1.6.1"))
    old = _fake_temporal(tmp_path / "old", _prints("temporal version 1.1.0"))
    assert rt.resolve_binary(tmp_path / "t", path_env=str(good.parent)).version == "1.6.1"
    for env in (str(old.parent), str(tmp_path / "none")):
        with pytest.raises(rt.TemporalRuntimeError):
            rt.resolve_binary(tmp_path / "t", path_env=env)
    assert touched == []
    assert runs
    assert all(r[1:] == ["--version"] for r in runs)


# ------------------------------------------------------------------ ports and loopback


def test_default_ports_avoid_temporals_own_defaults() -> None:
    assert (rt.DEFAULT_GRPC_PORT, rt.DEFAULT_UI_PORT) == (17233, 17234)
    assert set(rt.TEMPORAL_DEFAULT_PORTS) == {7233, 8233}
    assert not {rt.DEFAULT_GRPC_PORT, rt.DEFAULT_UI_PORT} & set(rt.TEMPORAL_DEFAULT_PORTS)
    assert rt.ports_from_env({}) == (17233, 17234)


def test_ports_are_configurable_by_environment_and_invalid_values_are_refused() -> None:
    assert rt.ports_from_env({rt.PORT_ENV: "18000", rt.UI_PORT_ENV: "18001"}) == (18000, 18001)
    assert rt.ports_from_env({rt.PORT_ENV: "", rt.UI_PORT_ENV: "18001"}) == (17233, 18001)
    with pytest.raises(rt.TemporalRuntimeError) as err:
        rt.ports_from_env({rt.PORT_ENV: "seventeen"})
    assert err.value.code == rt.PORT_INVALID
    for bad in ((80, 18001), (18000, 70000), (18000, 18000)):
        with pytest.raises(rt.TemporalRuntimeError) as err:
            rt.check_ports(*bad)
        assert err.value.code == rt.PORT_INVALID


@pytest.mark.parametrize("host", ["0.0.0.0", "", "::1", "localhost", "192.168.1.5", "*"])
def test_only_127_0_0_1_is_accepted(host: str, tmp_path: Path) -> None:
    with pytest.raises(rt.TemporalRuntimeError) as err:
        rt.start_server(tmp_path / ".factory", grpc_port=19011, ui_port=19012, host=host)
    assert err.value.code == rt.NOT_LOOPBACK
    assert not (tmp_path / ".factory").exists()
    rt.check_loopback("127.0.0.1")


def test_server_command_binds_loopback_and_uses_the_persistent_db(tmp_path: Path) -> None:
    lay = rt.layout_for(tmp_path / ".factory")
    cmd = rt.server_command("/x/temporal", lay, 19021, 19022)
    assert cmd[:3] == ["/x/temporal", "server", "start-dev"]
    opts = dict(zip(cmd[3::2], cmd[4::2], strict=False))
    assert opts["--ip"] == "127.0.0.1"
    assert (opts["--port"], opts["--ui-port"]) == ("19021", "19022")
    assert Path(opts["--db-filename"]) == lay.db
    assert lay.db.name == "temporal.db" and lay.db.parent.name == "temporal"
    assert "0.0.0.0" not in cmd


def test_port_in_use_sees_a_listener_and_a_free_port() -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    try:
        assert rt.port_in_use("127.0.0.1", port)
    finally:
        srv.close()
    assert not rt.port_in_use("127.0.0.1", port)


def _listener(port: int) -> socket.socket:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", port))
    srv.listen(5)
    return srv


def _free_pair() -> tuple[int, int]:
    socks = []
    try:
        for _ in range(2):
            s = socket.socket()
            s.bind(("127.0.0.1", 0))
            socks.append(s)
        return socks[0].getsockname()[1], socks[1].getsockname()[1]
    finally:
        for s in socks:
            s.close()


@pytest.mark.parametrize("busy", ["grpc", "ui"])
def test_busy_port_is_refused_and_the_holder_is_not_touched(tmp_path: Path, busy: str) -> None:
    """The other process keeps listening, no server is spawned and no record is written."""
    bindir = tmp_path / "bin"
    marker = tmp_path / "launched"
    _fake_temporal(
        bindir,
        _prints("temporal version 1.6.1").replace("exit 9", f"touch {marker}; exit 9"),
    )
    grpc_port, ui_port = _free_pair()
    holder = _listener(grpc_port if busy == "grpc" else ui_port)
    try:
        with pytest.raises(rt.TemporalRuntimeError) as err:
            rt.start_server(tmp_path / ".factory", grpc_port=grpc_port, ui_port=ui_port, path_env=str(bindir))
        assert err.value.code == rt.PORT_IN_USE == "port_in_use"
        assert "was not touched" in err.value.detail
        assert not marker.exists()  # `temporal server start-dev` was never executed
        lay = rt.layout_for(tmp_path / ".factory")
        assert not lay.state.exists()
        # the holder is intact: still bound and accepting
        with socket.create_connection(holder.getsockname(), timeout=2):
            pass
    finally:
        holder.close()


# ------------------------------------------------------------------ ownership (J01-S2)


@pytest.fixture
def sleeper_env(tmp_path: Path) -> Iterator[tuple[Path, rt.TemporalLayout]]:
    factory = tmp_path / "a" / ".factory"
    lay = rt.layout_for(factory)
    lay.home.mkdir(parents=True)
    yield factory, lay


def _spawn(lay: rt.TemporalLayout, token: str, *, with_token: bool = True) -> subprocess.Popen[bytes]:
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(lay.home)}
    if with_token:
        env[rt.TOKEN_ENV] = token
    return subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"], env=env, start_new_session=True
    )


def _record(
    lay: rt.TemporalLayout, proc: subprocess.Popen[bytes], token: str, *, create_time_shift: float = 0.0
) -> rt.ServerHandle:
    handle = rt.ServerHandle(
        pid=proc.pid,
        create_time=psutil.Process(proc.pid).create_time() + create_time_shift,
        host="127.0.0.1",
        grpc_port=1,
        ui_port=2,
        db=str(lay.db),
        binary="/nonexistent/temporal",
        version="1.6.1",
        token=token,
        started_at="2026-11-20T00:00:00Z",
        log=str(lay.log),
        home=str(lay.home),
    )
    lay.state.write_text(json.dumps(asdict(handle)))
    return handle


def _reap(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        proc.kill()
    proc.wait(timeout=10)


def test_stop_signals_a_process_with_matching_start_time_token_and_home(
    sleeper_env: tuple[Path, rt.TemporalLayout],
) -> None:
    factory, lay = sleeper_env
    proc = _spawn(lay, "tok-1")
    try:
        _record(lay, proc, "tok-1")
        assert rt.server_status(factory, check_endpoint=False)["state"] == "running"
        assert rt.stop_server(factory, grace_s=10) is True
        assert proc.wait(timeout=10) is not None  # it was terminated
        assert not lay.state.exists()
    finally:
        _reap(proc)


def test_stop_refuses_a_pid_whose_start_time_does_not_match(
    sleeper_env: tuple[Path, rt.TemporalLayout],
) -> None:
    """A recycled pid: same pid, token and HOME, but the process started at another time."""
    factory, lay = sleeper_env
    proc = _spawn(lay, "tok-2")
    try:
        _record(lay, proc, "tok-2", create_time_shift=-3600.0)
        assert rt.server_status(factory, check_endpoint=False)["state"] == "stale"
        assert rt.stop_server(factory, grace_s=2) is False
        assert proc.poll() is None  # untouched
        assert not lay.state.exists()  # the stale record is forgotten, nothing signalled
    finally:
        _reap(proc)


def test_stop_refuses_a_matching_pid_that_lacks_the_ownership_token(
    sleeper_env: tuple[Path, rt.TemporalLayout],
) -> None:
    factory, lay = sleeper_env
    proc = _spawn(lay, "tok-3", with_token=False)
    try:
        _record(lay, proc, "tok-3")
        assert rt.stop_server(factory, grace_s=2) is False
        assert proc.poll() is None
    finally:
        _reap(proc)


def test_stop_refuses_a_process_with_another_projects_token(
    sleeper_env: tuple[Path, rt.TemporalLayout],
) -> None:
    factory, lay = sleeper_env
    proc = _spawn(lay, "someone-elses")
    try:
        _record(lay, proc, "tok-4")
        assert rt.stop_server(factory, grace_s=2) is False
        assert proc.poll() is None
    finally:
        _reap(proc)


def test_a_copied_record_never_stops_the_original_server(
    tmp_path: Path, sleeper_env: tuple[Path, rt.TemporalLayout]
) -> None:
    """`cp -R` of `.factory/temporal/server.json` into another project: that project's HOME differs."""
    _factory, lay = sleeper_env
    proc = _spawn(lay, "tok-5")
    try:
        _record(lay, proc, "tok-5")
        other_factory = tmp_path / "b" / ".factory"
        other = rt.layout_for(other_factory)
        other.home.mkdir(parents=True)
        other.state.write_text(lay.state.read_text())
        assert rt.stop_server(other_factory, grace_s=2) is False
        assert proc.poll() is None
    finally:
        _reap(proc)


def test_status_distinguishes_stopped_stale_and_running(sleeper_env: tuple[Path, rt.TemporalLayout]) -> None:
    factory, lay = sleeper_env
    assert rt.server_status(factory)["state"] == "stopped"
    proc = _spawn(lay, "tok-6")
    handle = _record(lay, proc, "tok-6")
    running = rt.server_status(factory, check_endpoint=False)
    assert running["state"] == "running" and running["pid"] == handle.pid
    assert running["rss_bytes"] > 0 and "token" not in running
    proc.kill()
    proc.wait(timeout=10)
    stale = rt.server_status(factory)
    assert stale["state"] == "stale" and stale["pid"] == handle.pid and "token" not in stale


def test_unreadable_record_is_not_ownership(sleeper_env: tuple[Path, rt.TemporalLayout]) -> None:
    factory, lay = sleeper_env
    lay.state.write_text("{not json")
    assert rt.server_status(factory)["state"] == "stopped"
    assert rt.stop_server(factory, grace_s=1) is False


# ------------------------------------------------------------------ J01-S4: RSS against the profile


def test_server_alone_fits_but_server_plus_worker_may_not() -> None:
    lite = get_profile("lite")
    target = int(lite.rss_target_gib * GIB)
    server = target - 100 * MIB
    assert temporal_rss_fits(lite, {"temporal_server": server}).fits is True
    both = temporal_rss_fits(lite, {"temporal_server": server, "temporal_worker": 200 * MIB})
    assert both.fits is False
    assert both.total_bytes == server + 200 * MIB
    assert both.headroom_bytes == -100 * MIB
    assert "EXCEEDS" in both.reason() and "temporal_worker" in both.reason()
    assert both.as_dict()["fits"] is False


def test_the_target_boundary_is_inclusive_and_each_profile_uses_its_own_target() -> None:
    for prof in PROFILES.values():
        target = int(prof.rss_target_gib * GIB)
        assert temporal_rss_fits(prof, {"temporal_server": target}).fits is True
        over = temporal_rss_fits(prof, {"temporal_server": target + 1})
        assert over.fits is False and over.target_bytes == target and over.profile == prof.name
    lite, standard = get_profile("lite"), get_profile("standard")
    four_gib = {"temporal_server": 4 * GIB}
    assert temporal_rss_fits(lite, four_gib).fits is False
    assert temporal_rss_fits(standard, four_gib).fits is True


def test_unmeasured_or_invalid_rss_is_refused_not_counted_as_fitting() -> None:
    lite = get_profile("lite")
    with pytest.raises(ValueError, match="no RSS was measured"):
        temporal_rss_fits(lite, {})
    with pytest.raises(ValueError, match="non-negative"):
        temporal_rss_fits(lite, {"temporal_server": -1})
    with pytest.raises(ValueError, match="non-negative"):
        temporal_rss_fits(lite, {"temporal_server": 1.5e8})  # type: ignore[dict-item]


def test_status_reports_an_over_target_rss_explicitly(sleeper_env: tuple[Path, rt.TemporalLayout]) -> None:
    """A running process measured above the (here tiny) profile target is reported with fits=False."""
    factory, lay = sleeper_env
    proc = _spawn(lay, "tok-7")
    try:
        _record(lay, proc, "tok-7")
        tiny = dataclasses.replace(get_profile("lite"), rss_target_gib=1 / 1024)  # 1 MiB: nothing fits
        verdict = rt.server_status(factory, profile=tiny, check_endpoint=False)["rss_verdict"]
        assert verdict["fits"] is False
        assert verdict["total_bytes"] > verdict["target_bytes"]
        roomy = dataclasses.replace(get_profile("lite"), rss_target_gib=64.0)
        assert rt.server_status(factory, profile=roomy, check_endpoint=False)["rss_verdict"]["fits"] is True
    finally:
        _reap(proc)
        deadline = time.monotonic() + 5
        while psutil.pid_exists(proc.pid) and time.monotonic() < deadline:
            time.sleep(0.05)


# ------------------------------------------------------------------ review follow-up (2026-11-20)

SLEEP_SERVER = _prints("temporal version 1.6.1").replace("exit 9", "exec sleep 120")


def _no_process_left(pid: int) -> bool:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
            return True
        time.sleep(0.05)
    return False


@pytest.mark.parametrize("failure", [OSError("disk full"), KeyboardInterrupt()])
def test_an_interrupted_start_terminates_the_server_it_spawned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: BaseException
) -> None:
    """Between Popen and the record: an OSError or Ctrl-C must not leave a server without server.json."""
    bindir = tmp_path / "bin"
    _fake_temporal(bindir, SLEEP_SERVER)
    spawned: list[int] = []
    real_popen = subprocess.Popen

    def spy(*a: object, **kw: object) -> subprocess.Popen[bytes]:
        proc = real_popen(*a, **kw)  # type: ignore[call-overload]
        if "start-dev" in list(a[0]):  # type: ignore[call-overload]
            spawned.append(proc.pid)
        return proc  # type: ignore[no-any-return]

    def boom(*_a: object, **_k: object) -> None:
        raise failure

    monkeypatch.setattr(subprocess, "Popen", spy)
    monkeypatch.setattr(rt, "_write_state", boom)
    grpc_port, ui_port = _free_pair()
    factory = tmp_path / ".factory"
    with pytest.raises(type(failure)):
        rt.start_server(factory, grpc_port=grpc_port, ui_port=ui_port, path_env=str(bindir), grace_s=5)
    assert len(spawned) == 1  # the fake server really was started...
    assert _no_process_left(spawned[0])  # ...and is gone
    assert not rt.layout_for(factory).state.exists()
    assert rt.server_status(factory)["state"] == "stopped"


def _hide_environ(monkeypatch: pytest.MonkeyPatch, pid: int) -> None:
    real = psutil.Process.environ

    def environ(self: psutil.Process) -> dict[str, str]:
        if self.pid == pid:
            raise psutil.AccessDenied(pid)
        return real(self)

    monkeypatch.setattr(psutil.Process, "environ", environ)


def test_unknown_ownership_refuses_and_keeps_the_record(
    sleeper_env: tuple[Path, rt.TemporalLayout], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """psutil cannot read a live process with our recorded pid and start time: not 'not ours'."""
    factory, lay = sleeper_env
    proc = _spawn(lay, "tok-u")
    try:
        _record(lay, proc, "tok-u")
        before = lay.state.read_text()
        _hide_environ(monkeypatch, proc.pid)
        assert rt.ownership(rt.read_state(lay)) == rt.UNKNOWN  # type: ignore[arg-type]
        with pytest.raises(rt.TemporalRuntimeError) as err:
            rt.stop_server(factory, grace_s=1)
        assert err.value.code == rt.OWNERSHIP_UNKNOWN
        assert proc.poll() is None and lay.state.read_text() == before
        status = rt.server_status(factory)
        assert status["state"] == "unknown" and status["reason_code"] == rt.OWNERSHIP_UNKNOWN
        # `start` neither reuses nor replaces the record (which would orphan the live server)
        bindir = tmp_path / "bin"
        _fake_temporal(bindir, SLEEP_SERVER)
        with pytest.raises(rt.TemporalRuntimeError) as err:
            rt.start_server(factory, grpc_port=19031, ui_port=19032, path_env=str(bindir))
        assert err.value.code == rt.OWNERSHIP_UNKNOWN and lay.state.read_text() == before
    finally:
        _reap(proc)


def test_a_process_that_survives_sigkill_keeps_its_record(
    sleeper_env: tuple[Path, rt.TemporalLayout], monkeypatch: pytest.MonkeyPatch
) -> None:
    factory, lay = sleeper_env
    proc = _spawn(lay, "tok-s")
    try:
        _record(lay, proc, "tok-s")
        before = lay.state.read_text()
        with monkeypatch.context() as m:
            m.setattr(rt, "_signal", lambda *a, **k: None)  # no signal is delivered: it "survives"
            m.setattr(rt, "KILL_WAIT_S", 0.2)
            with pytest.raises(rt.TemporalRuntimeError) as err:
                rt.stop_server(factory, grace_s=0.2)
        assert err.value.code == rt.STOP_FAILED
        assert proc.poll() is None and lay.state.read_text() == before  # record kept: stop can be retried
        assert rt.stop_server(factory, grace_s=10) is True  # and the retry works
        assert not lay.state.exists()
    finally:
        _reap(proc)


def test_cli_stop_exits_nonzero_for_unknown_ownership_and_survivors(
    sleeper_env: tuple[Path, rt.TemporalLayout], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from typer.testing import CliRunner

    from mlops_factory.orchestration.cli import temporal_app

    factory, lay = sleeper_env
    root = factory.parent
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n")
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(root))
    monkeypatch.chdir(tmp_path)
    proc = _spawn(lay, "tok-c")
    try:
        _record(lay, proc, "tok-c")
        with monkeypatch.context() as m:
            _hide_environ(m, proc.pid)
            out = CliRunner().invoke(temporal_app, ["stop"])
            assert out.exit_code == 1 and json.loads(out.stdout)["reason"] == "ownership_unknown"
            assert CliRunner().invoke(temporal_app, ["status"]).exit_code == 1
        assert proc.poll() is None and lay.state.exists()
        with monkeypatch.context() as m:
            m.setattr(rt, "_signal", lambda *a, **k: None)
            m.setattr(rt, "KILL_WAIT_S", 0.2)
            out = CliRunner().invoke(temporal_app, ["stop", "--grace", "0.2"])
            assert out.exit_code == 1 and json.loads(out.stdout)["reason"] == "stop_failed"
        assert lay.state.exists()
        assert CliRunner().invoke(temporal_app, ["stop"]).exit_code == 0  # a normal stop still succeeds
    finally:
        _reap(proc)


@pytest.mark.parametrize("ports", [(7233, 17234), (17233, 8233), (7233, 8233)])
def test_temporals_own_default_ports_are_refused_unless_explicitly_allowed(
    ports: tuple[int, int], tmp_path: Path
) -> None:
    with pytest.raises(rt.TemporalRuntimeError) as err:
        rt.check_ports(*ports)
    assert err.value.code == rt.DEFAULT_PORT == "default_port"
    rt.check_ports(*ports, allow_default_ports=True)  # explicit opt-in
    with pytest.raises(rt.TemporalRuntimeError) as err:  # start refuses before touching anything
        rt.start_server(tmp_path / ".factory", grpc_port=ports[0], ui_port=ports[1])
    assert err.value.code == rt.DEFAULT_PORT and not (tmp_path / ".factory").exists()


def test_default_port_from_the_environment_is_refused_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(rt.PORT_ENV, "7233")
    with pytest.raises(rt.TemporalRuntimeError) as err:
        rt.start_server(tmp_path / ".factory")
    assert err.value.code == rt.DEFAULT_PORT


def test_cli_refuses_default_ports_without_the_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from mlops_factory.orchestration.cli import temporal_app

    (tmp_path / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n")
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    out = CliRunner().invoke(temporal_app, ["start", "--port", "7233", "--ui-port", "17234"])
    assert out.exit_code == 1 and json.loads(out.stdout)["reason"] == "default_port"
    assert "--allow-default-ports" in CliRunner().invoke(temporal_app, ["start", "--help"]).stdout


def test_version_parsing_is_linear_on_hostile_whitespace() -> None:
    start = time.perf_counter()
    assert rt.parse_version("\n" * 200_000 + "temporal version 1.6.1") is None  # beyond the 4 KiB bound
    assert rt.parse_version(" " * 200_000 + "x") is None
    assert rt.parse_version("\n \t" * 100_000) is None
    assert time.perf_counter() - start < 1.0
    # a normal banner with some leading blank lines is still read
    assert rt.parse_version("\n" * 50 + "temporal version 1.6.1 (Server 1.30.1)") == ((1, 6, 1), False)


def test_a_binary_that_floods_stdout_is_bounded_and_refused_quickly(tmp_path: Path) -> None:
    bindir = tmp_path / "bin"
    _fake_temporal(
        bindir,
        'if [ "$1" = "--version" ]; then yes "" | head -c 3000000; '
        'echo "temporal version 1.6.1"; exit 0; fi\n'
        "exit 9\n",
    )
    start = time.perf_counter()
    with pytest.raises(rt.TemporalRuntimeError) as err:
        rt.read_version(bindir / "temporal")
    assert err.value.code == rt.VERSION_UNREADABLE
    assert time.perf_counter() - start < 5.0


def test_port_in_use_catches_a_wildcard_listener_that_a_bind_probe_misses() -> None:
    """On macOS a bind-only probe succeeds on 127.0.0.1 while another process listens on 0.0.0.0 of the same
    port; only the connect probe sees it. A loopback listener is seen too."""
    for bind_host in ("0.0.0.0", "127.0.0.1"):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind((bind_host, 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        try:
            assert rt.port_in_use("127.0.0.1", port), f"listener on {bind_host} not detected"
        finally:
            srv.close()
        assert not rt.port_in_use("127.0.0.1", port)


def test_public_views_show_no_absolute_home_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home" / "alice"
    root = home / "work" / "proj"
    monkeypatch.setenv("HOME", str(home))
    factory = root / ".factory"
    lay = rt.layout_for(factory)
    lay.home.mkdir(parents=True)
    proc = _spawn(lay, "tok-p")
    try:
        handle = _record(lay, proc, "tok-p")
        relative = handle.describe(root)
        assert (
            relative["db"] == ".factory/temporal/temporal.db" and relative["home"] == ".factory/temporal/home"
        )
        abbreviated = handle.describe()
        assert abbreviated["db"] == "~/work/proj/.factory/temporal/temporal.db"
        assert "token" not in relative and "token" not in abbreviated
        running = rt.server_status(factory, check_endpoint=False)
        assert running["state"] == "running"
        blob = json.dumps(running)
        assert str(home) not in blob and str(tmp_path) not in blob
        scrubbed = rt.scrub_text(f"failed in {lay.log} (home {home})", root)
        assert scrubbed == "failed in <project>/.factory/temporal/server.log (home ~)"
        stopped = rt.server_status(root / "other" / ".factory")
        assert stopped["db"] == ".factory/temporal/temporal.db" and str(home) not in json.dumps(stopped)
    finally:
        _reap(proc)


def test_the_record_is_private_to_the_user(tmp_path: Path) -> None:
    lay = rt.layout_for(tmp_path / ".factory")
    lay.root.mkdir(parents=True)
    handle = rt.ServerHandle(
        pid=1, create_time=0.0, host="127.0.0.1", grpc_port=1, ui_port=2, db="d", binary="b", version="1.6.1",
        token="secret-token", started_at="t", log="l", home=str(lay.home),
    )  # fmt: skip
    old_umask = os.umask(0o022)  # a permissive umask must not widen the record
    try:
        rt._write_state(lay, handle)
    finally:
        os.umask(old_umask)
    assert lay.state.stat().st_mode & 0o777 == 0o600


def test_status_says_which_components_were_counted_and_the_docs_say_the_worker_comes_later(
    sleeper_env: tuple[Path, rt.TemporalLayout],
) -> None:
    factory, lay = sleeper_env
    proc = _spawn(lay, "tok-r")
    try:
        _record(lay, proc, "tok-r")
        status = rt.server_status(factory, profile=get_profile("lite"), check_endpoint=False)
        assert status["rss_components_counted"] == ["temporal_server"]
        assert "worker" in status["rss_note"] and "J03" in status["rss_note"]
        assert list(status["rss_verdict"]["components"]) == ["temporal_server"]
        assert rt.__doc__ is not None and "worker's RSS is added by J03" in rt.__doc__
    finally:
        _reap(proc)
