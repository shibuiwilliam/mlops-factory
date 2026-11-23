"""Test helpers for R01: one MLflow server shared by a test module, and a failure-injecting proxy.

`SharedServer` gives the pytest-xdist workers that run one test module a single server launch:
- `acquire` (module fixture setup, under a file lock) launches the server only if none is running;
- `test_finished` (after every test) records the test; when every *expected* test of the module
  (the selected items that use the server - the same list on every worker) has finished, it stops
  the server;
- `leave` (module fixture teardown) stops it as well if nothing is left; otherwise it waits a
  bounded time for another worker to take over (a test still queued elsewhere). If none comes
  (an aborted run), it stops the server anyway, so cleanup never depends on a later event.

`FlakyProxy` sits between the adapter and MLflow (loopback only) and injects the X05 failures:
`down()` closes the listening socket (clients get "connection refused", as with a stopped server)
and `drop_response(...)` forwards a matching request to MLflow, lets it commit, and then closes the
client connection without a response (a lost response).
"""

from __future__ import annotations

import http.client
import os
import socket
import threading
import time
from collections.abc import Collection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import psutil
from filelock import FileLock

from mlops_factory.canonical import sha256_hex
from mlops_factory.tracking.server import (
    DEFAULT_READY_TIMEOUT_S,
    PortInUse,
    ServerHandle,
    health,
    is_owned,
    read_state,
    start_server,
    stop_server,
)

_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _alive_users(users: Path) -> list[str]:
    alive = []
    for f in users.iterdir():
        try:
            pid = int(f.read_text().strip() or "0")
        except (OSError, ValueError):
            pid = 0
        if pid and psutil.pid_exists(pid):
            alive.append(f.name)
        else:
            f.unlink(missing_ok=True)  # a crashed worker never keeps the server
    return alive


class SharedServer:
    def __init__(
        self,
        base: Path,
        expected: Collection[str],
        *,
        ready_timeout_s: float = DEFAULT_READY_TIMEOUT_S,
    ) -> None:
        self.base = base
        self.mlflow_dir = base / "mlflow"
        self.users = base / "users"
        self.finished = base / "finished"
        for d in (base, self.users, self.finished):
            d.mkdir(parents=True, exist_ok=True)
        self.expected = frozenset(expected)
        self.ready_timeout_s = ready_timeout_s
        self._lock = FileLock(str(base / "pool.lock"), timeout=ready_timeout_s + 180)
        self.handle: ServerHandle | None = None

    @staticmethod
    def _name(nodeid: str) -> str:
        return sha256_hex(nodeid.encode())[:32]

    def _all_finished(self) -> bool:
        finished = {f.name for f in self.finished.iterdir()}
        return all(self._name(n) in finished for n in self.expected)

    def launches(self) -> int:
        """How many times a server was launched for this pool (evidence for 'one per module')."""
        log = self.mlflow_dir / "server.log"
        if not log.exists():
            return 0
        return sum(1 for line in log.read_text(errors="replace").splitlines() if line.startswith("--- "))

    def acquire(self, user: str) -> ServerHandle:
        with self._lock:
            handle = read_state(self.mlflow_dir)
            if handle is None or not is_owned(handle) or not health(handle.host, handle.port):
                stop_server(self.mlflow_dir)  # drops a stale record; signals only our own processes
                handle = None
                for attempt in range(3):
                    try:
                        handle = start_server(
                            self.mlflow_dir, port=free_port(), ready_timeout_s=self.ready_timeout_s
                        )
                        break
                    except PortInUse:  # the free port was taken in between; pick another
                        if attempt == 2:
                            raise
            assert handle is not None
            (self.users / user).write_text(str(os.getpid()))
            self.handle = handle
            return handle

    def test_finished(self, nodeid: str) -> None:
        with self._lock:
            (self.finished / self._name(nodeid)).write_text(nodeid)
            if self._all_finished():
                stop_server(self.mlflow_dir)

    def leave(self, user: str, *, wait_s: float = 180.0) -> None:
        deadline = time.monotonic() + wait_s
        with self._lock:
            (self.users / user).unlink(missing_ok=True)
        while True:
            with self._lock:
                if self._all_finished() or time.monotonic() >= deadline:
                    stop_server(self.mlflow_dir)
                    return
                if _alive_users(self.users):
                    return  # another worker holds the server and inherits the duty to stop it
            time.sleep(1.0)


class FlakyProxy:
    def __init__(self, upstream_host: str, upstream_port: int, port: int | None = None) -> None:
        self.upstream = (upstream_host, upstream_port)
        self.port = port or free_port()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._drops: list[tuple[str, str]] = []  # (method, path fragment), consumed once each
        self.dropped: list[str] = []  # paths whose response was dropped after MLflow processed them

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def drop_response(self, method: str, path_fragment: str) -> None:
        with self._lock:
            self._drops.append((method.upper(), path_fragment))

    def _take_drop(self, method: str, path: str) -> bool:
        with self._lock:
            for i, (m, frag) in enumerate(self._drops):
                if m == method and frag in path:
                    del self._drops[i]
                    self.dropped.append(path)
                    return True
        return False

    def up(self) -> FlakyProxy:
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            # HTTP/1.0: one request per connection, so `down()` really refuses the next request
            def _forward(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else None
                headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP}
                headers["Host"] = f"{proxy.upstream[0]}:{proxy.upstream[1]}"
                conn = http.client.HTTPConnection(*proxy.upstream, timeout=300)
                try:
                    conn.request(self.command, self.path, body=body, headers=headers)
                    resp = conn.getresponse()
                    data = resp.read()
                finally:
                    conn.close()
                if proxy._take_drop(self.command, self.path):
                    self.close_connection = True  # MLflow committed; the client never hears back
                    return
                self.send_response(resp.status)
                for k, v in resp.getheaders():
                    if k.lower() not in _HOP:
                        self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = _forward

            def log_message(self, format: str, *args: object) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        srv.daemon_threads = True
        self._server = srv
        self._thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()
        return self

    def down(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=10)
            self._thread = None
