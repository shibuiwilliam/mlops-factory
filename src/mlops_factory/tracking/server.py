"""Loopback-only MLflow tracking server on a dedicated SQLite backend (R01).

Layout under `.factory/mlflow/` (FactoryPaths.mlflow): `mlflow.db` (tracking + registry, separate
from `control.sqlite`), `artifacts/` (served through the server, `mlflow-artifacts:/`), `server.json`
(pid, process start time, ownership token, port), `server.log`, `home/` (private HOME of the server).

Invariants
- Binds 127.0.0.1 only; any other host is refused before anything starts. The MLflow security
  middleware is narrowed to the exact `host:port` (Host header and CORS origin).
- A port that is in use is refused *without touching* whatever holds it. A start also verifies that
  the process answering on the port is the one it launched (a late race is a failure, not a success).
- Stop signals only processes that are provably ours: recorded pid + start time + the ownership token
  in the process environment. A reused pid after a reboot is left alone and the stale state removed.
- No egress: telemetry is disabled, job execution (an extra runner process) is off, the environment
  is an allowlist (no cloud credentials, HOME is private), and `--dev` auto-reload is never used.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil
from filelock import FileLock

from mlops_factory.tracking.env import NO_TELEMETRY, merge_no_proxy

DEFAULT_PORT = 5001
LOOPBACK_HOST = "127.0.0.1"
TOKEN_ENV = "FACTORY_MLFLOW_SERVER_TOKEN"  # noqa: S105 - env var name of an ownership marker
ENV_ALLOW = ("PATH", "LANG", "LC_ALL", "TMPDIR", "TZ")
# The host is often heavily loaded: `import mlflow` alone took 30-100 s in B02 (ADR-0003).
DEFAULT_READY_TIMEOUT_S = 300.0
DEFAULT_GRACE_S = 20.0
_CREATE_TIME_TOLERANCE_S = 0.05

# Popen objects of servers started by this process, so a stop can reap them (no zombies).
_SPAWNED: dict[int, subprocess.Popen[bytes]] = {}


class ServerError(RuntimeError):
    pass


class NotLoopback(ValueError):
    """Only 127.0.0.1 is allowed (CLAUDE.md §8)."""


class PortInUse(ServerError):
    """The port is held by another process; it was not touched."""


class AlreadyRunning(ServerError):
    pass


class StartTimeout(ServerError):
    pass


@dataclass(frozen=True)
class ServerLayout:
    root: Path

    @property
    def db(self) -> Path:
        return self.root / "mlflow.db"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"

    @property
    def state(self) -> Path:
        return self.root / "server.json"

    @property
    def log(self) -> Path:
        return self.root / "server.log"

    @property
    def lock(self) -> Path:
        return self.root / "server.lock"

    @property
    def home(self) -> Path:
        return self.root / "home"

    @property
    def backend_uri(self) -> str:
        return f"sqlite:///{self.db}"


def layout(mlflow_dir: Path) -> ServerLayout:
    return ServerLayout(mlflow_dir.resolve())


@dataclass(frozen=True)
class ServerHandle:
    pid: int
    create_time: float
    host: str
    port: int
    backend_uri: str
    artifacts: str
    token: str
    started_at: str
    log: str
    # The private HOME the server must run with: set by `start_server` and, on read, always replaced
    # by the HOME of the directory the record was read from, so a `server.json` copied with a project
    # (`cp -R`, a backup restore) never matches the other project's server (S04 review finding).
    home: str = ""

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def describe(self) -> dict[str, Any]:
        """Public view (no ownership token)."""
        d = asdict(self)
        d.pop("token")
        d["url"] = self.url
        return d


def check_loopback(host: str) -> None:
    if host != LOOPBACK_HOST:
        raise NotLoopback(f"MLflow server must bind {LOOPBACK_HOST}, not {host!r}")


def port_in_use(host: str, port: int) -> bool:
    """True if something accepts connections on host:port or the address cannot be bound."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(2.0)
        if s.connect_ex((host, port)) == 0:
            return True
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        # SO_REUSEADDR like uvicorn, so a TIME_WAIT left by our own previous server is not "in use"
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
        except OSError:
            return True
    return False


def server_command(lay: ServerLayout, host: str, port: int, workers: int = 1) -> list[str]:
    return [
        sys.executable,
        "-m",
        "mlflow",
        "server",
        "--host",
        host,
        "--port",
        str(port),
        "--workers",
        str(workers),
        "--backend-store-uri",
        lay.backend_uri,
        "--registry-store-uri",
        lay.backend_uri,
        "--serve-artifacts",
        "--artifacts-destination",
        str(lay.artifacts),
        "--allowed-hosts",
        f"{host}:{port},localhost:{port}",
        "--cors-allowed-origins",
        f"http://{host}:{port},http://localhost:{port}",
    ]


def server_env(lay: ServerLayout, token: str) -> dict[str, str]:
    env = {k: os.environ[k] for k in ENV_ALLOW if k in os.environ}
    env.update(NO_TELEMETRY)
    loopback = merge_no_proxy(None)
    env.update(
        {
            "HOME": str(lay.home),
            "MLFLOW_SERVER_ENABLE_JOB_EXECUTION": "false",
            "PYTHONDONTWRITEBYTECODE": "1",
            "NO_PROXY": loopback,
            "no_proxy": loopback,
            TOKEN_ENV: token,
        }
    )
    return env


# ---------------------------------------------------------------------- state


def _now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _write_state(lay: ServerLayout, handle: ServerHandle) -> None:
    tmp = lay.state.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(asdict(handle), sort_keys=True, indent=2) + "\n")
    os.replace(tmp, lay.state)


def read_state(mlflow_dir: Path) -> ServerHandle | None:
    path = layout(mlflow_dir).state
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    data["home"] = str(layout(mlflow_dir).home)  # what this project's server must carry, not the record's
    return ServerHandle(**data)


def _carries(p: psutil.Process, handle: ServerHandle) -> bool:
    """`p` carries the record's token and runs with the HOME of the project the record was read from."""
    if not handle.home:
        return False  # a handle not bound to a project directory is never ours
    try:
        env = p.environ()
    except psutil.Error:
        return False
    if env.get(TOKEN_ENV) != handle.token or "HOME" not in env:
        return False
    return os.path.realpath(env["HOME"]) == os.path.realpath(handle.home)


def is_owned(handle: ServerHandle) -> bool:
    """The recorded leader is alive, started at the recorded time, carries our token and runs with
    this project's private HOME (a copied project's record never matches the original's server)."""
    try:
        p = psutil.Process(handle.pid)
        if abs(p.create_time() - handle.create_time) > _CREATE_TIME_TOLERANCE_S:
            return False
        if p.status() == psutil.STATUS_ZOMBIE:
            return False
    except psutil.Error:
        return False
    return _carries(p, handle)


def _owned_processes(handle: ServerHandle) -> list[psutil.Process]:
    """Leader and descendants carrying our token. If the leader died (e.g. SIGKILL), find the
    members of its process group that still carry the token; nothing else is ever returned."""
    out: list[psutil.Process] = []
    if is_owned(handle):
        leader = psutil.Process(handle.pid)
        out.append(leader)
        with contextlib.suppress(psutil.Error):
            out.extend(c for c in leader.children(recursive=True) if _carries(c, handle))
        return out
    for p in psutil.process_iter():
        try:
            if os.getpgid(p.pid) == handle.pid and _carries(p, handle):
                out.append(p)
        except (OSError, psutil.Error):
            continue
    return out


def listening_addresses(handle: ServerHandle) -> list[tuple[str, int]]:
    """All TCP listen addresses held by the server's processes (evidence for loopback-only)."""
    addrs: list[tuple[str, int]] = []
    for p in _owned_processes(handle):
        try:
            conns = p.net_connections(kind="inet")
        except psutil.Error:
            continue
        addrs.extend(
            (str(c.laddr.ip), int(c.laddr.port))
            for c in conns
            if c.status == psutil.CONN_LISTEN and c.laddr  # ty: ignore[redundant-condition]  # psutil gives an empty tuple for an unbound socket
        )
    return sorted(set(addrs))


def health(host: str, port: int, timeout: float = 5.0) -> bool:
    """GET /health without proxies (http.client never reads proxy settings)."""
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", "/health")
        resp = conn.getresponse()
        return resp.status == 200 and resp.read().strip() == b"OK"
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def server_status(mlflow_dir: Path) -> dict[str, Any]:
    handle = read_state(mlflow_dir)
    if handle is None:
        return {"state": "stopped"}
    if not is_owned(handle):
        return {"state": "stale", **handle.describe()}
    return {
        "state": "running",
        "healthy": health(handle.host, handle.port),
        "listen": [f"{h}:{p}" for h, p in listening_addresses(handle)],
        **handle.describe(),
    }


# ---------------------------------------------------------------------- start / stop


def _log_tail(lay: ServerLayout, lines: int = 20) -> str:
    try:
        return "\n".join(lay.log.read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


def _wait_ready(
    lay: ServerLayout, handle: ServerHandle, proc: subprocess.Popen[bytes], timeout: float
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            raise ServerError(
                f"mlflow server exited with code {rc} before it was ready; log tail:\n{_log_tail(lay)}"
            )
        if health(handle.host, handle.port):
            if (handle.host, handle.port) not in listening_addresses(handle):
                raise PortInUse(f"another process answered on {handle.host}:{handle.port} during startup")
            return
        time.sleep(0.5)
    raise StartTimeout(f"mlflow server not ready after {timeout:.0f}s; log tail:\n{_log_tail(lay)}")


def start_server(
    mlflow_dir: Path,
    *,
    port: int = DEFAULT_PORT,
    host: str = LOOPBACK_HOST,
    ready_timeout_s: float = DEFAULT_READY_TIMEOUT_S,
    workers: int = 1,
) -> ServerHandle:
    """Start the factory MLflow server and wait until it answers /health.

    Idempotent for the same port: if our server is already running and healthy, its handle is
    returned. Raises NotLoopback, PortInUse (other process untouched), AlreadyRunning (ours, on a
    different port), ServerError/StartTimeout (our partial start is stopped and cleaned up).
    """
    check_loopback(host)
    lay = layout(mlflow_dir)
    for d in (lay.root, lay.artifacts, lay.home):
        d.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lay.lock), timeout=ready_timeout_s + 60):
        current = read_state(mlflow_dir)
        if current is not None:
            if is_owned(current):
                if (current.host, current.port) == (host, port) and health(host, port):
                    return current
                raise AlreadyRunning(
                    f"factory MLflow server already running (pid {current.pid}, {current.url}); stop it first"
                )
            # recorded process is gone or is not ours (pid reuse): forget it, signal nothing
            lay.state.unlink(missing_ok=True)
        if port_in_use(host, port):
            raise PortInUse(
                f"{host}:{port} is already in use; not starting (the other process was not touched)"
            )
        token = uuid.uuid4().hex
        with lay.log.open("ab") as log:
            log.write(f"--- {_now()} start {host}:{port}\n".encode())
            log.flush()
            proc = subprocess.Popen(
                server_command(lay, host, port, workers),
                cwd=lay.root,
                env=server_env(lay, token),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,  # own process group: stop signals exactly this tree
            )
        _SPAWNED[proc.pid] = proc
        try:
            create_time = psutil.Process(proc.pid).create_time()
        except psutil.Error as exc:
            proc.wait()
            _SPAWNED.pop(proc.pid, None)
            raise ServerError(f"mlflow server died immediately; log tail:\n{_log_tail(lay)}") from exc
        handle = ServerHandle(
            pid=proc.pid,
            create_time=create_time,
            host=host,
            port=port,
            backend_uri=lay.backend_uri,
            artifacts=str(lay.artifacts),
            token=token,
            started_at=_now(),
            log=str(lay.log),
            home=str(lay.home),
        )
        _write_state(lay, handle)  # before waiting: a crash here still leaves a stoppable record
        try:
            _wait_ready(lay, handle, proc, ready_timeout_s)
        except BaseException:
            _terminate(handle, DEFAULT_GRACE_S)
            lay.state.unlink(missing_ok=True)
            raise
        return handle


def _signal(handle: ServerHandle, procs: list[psutil.Process], sig: int) -> None:
    if is_owned(handle):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            if os.getpgid(handle.pid) == handle.pid:
                os.killpg(handle.pid, sig)  # the group we created with start_new_session
                return
    for p in procs:
        with contextlib.suppress(psutil.Error):
            p.send_signal(sig)


def _terminate(handle: ServerHandle, grace_s: float) -> bool:
    procs = _owned_processes(handle)
    if not procs:
        _SPAWNED.pop(handle.pid, None)
        return False
    _signal(handle, procs, signal.SIGTERM)
    _gone, alive = psutil.wait_procs(procs, timeout=grace_s)
    if alive:
        _signal(handle, alive, signal.SIGKILL)
        psutil.wait_procs(alive, timeout=10)
    proc = _SPAWNED.pop(handle.pid, None)
    if proc is not None:
        with contextlib.suppress(Exception):
            proc.wait(timeout=5)
    return True


def stop_server(mlflow_dir: Path, *, grace_s: float = DEFAULT_GRACE_S) -> bool:
    """Stop the server recorded in `server.json` if it is ours (SIGTERM, grace, SIGKILL).

    Returns True if a process was stopped. A stale record (process gone or pid reused) is removed
    without signalling anything.
    """
    lay = layout(mlflow_dir)
    if not lay.root.exists():
        return False
    with FileLock(str(lay.lock), timeout=grace_s + 120):
        handle = read_state(mlflow_dir)
        if handle is None:
            return False
        stopped = _terminate(handle, grace_s)
        lay.state.unlink(missing_ok=True)
        return stopped
