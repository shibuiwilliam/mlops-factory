"""Y42-S1/S2 (ADR-0085 decision 5, design 17): the console's links to the Temporal UI's page of a workflow.

Y42-S1: pipeline workflows, the trials of a tuning loop and asynchronous inference jobs are linked from the ids their
own records hold (the ledger's workflow events: workflow id and Temporal run id; the experiment loop's trial link; the job
store's `workflow_id`), and `GET /api/temporal/server` gives the loopback UI base of the record `factory temporal start`
wrote. Kinds of run whose records hold no workflow id (a quick run, a case run, an acceptance record) and a batch job
(nothing in its record shows it ran in Temporal) carry no workflow id at all, so no screen can link them. The ids and the
shapes are compared with what the owners write (the real `ServerHandle`, `workflow_id_for`, `JobStore`, the loop store);
the route form of the UI is checked against the REAL `temporal server start-dev` of the locked CLI on loopback.

Y42-S2: a server that is not running (no record, a process that is gone or is another one, a look-alike that cannot be shown
to be this project's server by its marker, HOME and listening socket, an unreadable record) is a state and a reason in words
and no URL, and the record's ownership marker, pid, paths and log are in no answer.

The "server" of most tests is a child process of this test whose command line, environment and listening socket are those of
`temporal server start-dev`; it serves nothing.
"""

# ruff: noqa: E501  (the long lines are sentences of the description and the shapes of ids)

from __future__ import annotations

import dataclasses
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import psutil
import pytest
from fastapi.testclient import TestClient

from mlops_factory.console import e2echeck as e2e
from mlops_factory.console.app import create_app
from mlops_factory.console.webcheck import offline_env
from mlops_factory.control.db import connect, migrate, write_tx
from mlops_factory.control.ledger import Ledger
from mlops_factory.orchestration import runtime as rt
from mlops_factory.orchestration.inference import workflow_id_for as inference_workflow_id
from mlops_factory.orchestration.workflows import workflow_id_for as pipeline_workflow_id
from mlops_factory.paths import FactoryPaths
from mlops_factory.testing.kits.approval import shared_template

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
PORT = 8394
BASE = f"http://127.0.0.1:{PORT}"
TOKEN_ENV = "FACTORY_TEMPORAL_SERVER_TOKEN"
OTHER_SERVICES = frozenset({8000, 8101, 8102, 8200, 8300})
TOKEN = "OWNERSHIP-TOKEN-CANARY-42bb9e1f"
SECRET_PATH = "/Users/someone/CANARY-secret-42/temporal"
ROUTE = "/api/temporal/server"
SERVER_KEYS = {"schema_version", "generated_at", "sources", "scope", "server", "base_url", "note"}
NOTES = {
    "running": "the recorded Temporal server process is alive; the server was not called",
    "stopped": "the Temporal server is not running: no link is offered",
    "stale": "the Temporal server record is stale: its process is gone, so no link is offered",
    "unreadable": "the Temporal server record cannot be read: no link is offered",
    "unverified": "the recorded process could not be shown to be this project's Temporal server: no link is offered",
}
RUN_SHAPE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
D1, D2 = (f"sha256:{c * 64}" for c in "12")


def make_project(root: Path) -> FactoryPaths:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    paths = FactoryPaths(root)
    paths.factory.mkdir(exist_ok=True)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    return paths


@pytest.fixture
def paths(tmp_path: Path) -> FactoryPaths:
    made = make_project(tmp_path.resolve() / "proj")
    (made.factory / "temporal").mkdir(parents=True, exist_ok=True)
    return made


def serve(root: Path) -> Iterator[TestClient]:
    app = create_app(root, port=PORT, default_static=False)
    try:
        with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
            yield c
    finally:
        app.state.console.close()


@pytest.fixture
def client(paths: FactoryPaths) -> Iterator[TestClient]:
    yield from serve(paths.root)


# ----------------------------------------------------------------------------- a stand-in for the server process


def free_port(*taken: int) -> int:
    """A port above 1024 that is free now and that the factory gives to no service."""
    while True:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
        if port >= 1024 and port not in OTHER_SERVICES and port != PORT and port not in taken:
            return port


# the child's program: listen on the loopback ports given (or not), or start a descendant that listens, then sleep
LISTENER = (
    "import socket, sys, time\n"
    "socks = []\n"
    "for port in sys.argv[1:]:\n"
    "    s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
    "    s.bind(('127.0.0.1', int(port))); s.listen(5); socks.append(s)\n"
    "time.sleep(300)\n"
)
CHILD = (
    "import subprocess, sys, time\n"
    "mode, grpc, ui = sys.argv[1], sys.argv[2], sys.argv[3]\n"
    f"listener = {LISTENER!r}\n"
    "if mode == 'listen':\n"
    "    exec(listener.replace('time.sleep(300)', 'pass').replace('sys.argv[1:]', '[grpc, ui]'))\n"
    "elif mode == 'grpc_only':\n"
    "    exec(listener.replace('time.sleep(300)', 'pass').replace('sys.argv[1:]', '[grpc]'))\n"
    "elif mode == 'child':\n"
    "    subprocess.Popen([sys.executable, '-c', listener, grpc, ui])\n"
    "time.sleep(300)\n"
)


class FakeTemporal:
    """A child process that looks like the factory's Temporal dev server to everything the console checks: the command
    line of `temporal server start-dev --ip 127.0.0.1 --port G --ui-port U`, the ownership marker and the private HOME in
    its environment, and LISTEN sockets on the loopback ports (its own, or a child's). It serves nothing."""

    def __init__(
        self,
        paths: FactoryPaths,
        *,
        mode: str = "listen",  # listen | none (holds no socket) | child (a descendant listens) | grpc_only
        marker: str | None = TOKEN,
        home: Path | None = None,
        program: str = "temporal",
        subcommand: tuple[str, ...] = ("server", "start-dev"),
        ui_flag: str = "--ui-port",
    ) -> None:
        self.paths = paths
        self.grpc_port = free_port()
        self.ui_port = free_port(self.grpc_port)
        tail = (*subcommand, "--ip", "127.0.0.1", "--port", str(self.grpc_port), ui_flag, str(self.ui_port))
        env = {k: v for k, v in os.environ.items() if k != TOKEN_ENV}
        env["HOME"] = str((home if home is not None else paths.factory / "temporal" / "home").resolve())
        if marker is not None:
            env[TOKEN_ENV] = marker
        Path(env["HOME"]).mkdir(parents=True, exist_ok=True)
        # argv[0] is `program`: the process is started as `temporal ...` whatever the interpreter is
        self.proc = subprocess.Popen(
            [program, "-c", CHILD, mode, str(self.grpc_port), str(self.ui_port), *tail],
            executable=sys.executable,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.pid = self.proc.pid
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and mode not in ("none",):
            with socket.socket() as probe:
                probe.settimeout(0.2)
                if (
                    probe.connect_ex(("127.0.0.1", self.ui_port if mode != "grpc_only" else self.grpc_port))
                    == 0
                ):
                    break
            time.sleep(0.05)
        self.create_time = psutil.Process(self.pid).create_time()

    def kill(self) -> None:
        for child in psutil.Process(self.pid).children(recursive=True) if self.proc.poll() is None else []:
            child.kill()
        self.proc.kill()
        self.proc.wait(timeout=10)

    def record(self, **over: Any) -> dict[str, Any]:
        """The record `start_server` writes: made by the owner's own `ServerHandle`, so its field names are the owner's."""
        handle = rt.ServerHandle(
            pid=self.pid,
            create_time=self.create_time,
            host="127.0.0.1",
            grpc_port=self.grpc_port,
            ui_port=self.ui_port,
            db=f"{SECRET_PATH}/temporal.db",
            binary=f"{SECRET_PATH}/bin/temporal",
            version="1.6.1",
            token=TOKEN,
            started_at="2026-12-12T00:00:00Z",
            log=f"{SECRET_PATH}/server.log",
            home=f"{SECRET_PATH}/home",
        )
        doc = dataclasses.asdict(handle)
        doc.update(over)
        return doc


@pytest.fixture
def servers() -> Iterator[list[FakeTemporal]]:
    made: list[FakeTemporal] = []
    try:
        yield made
    finally:
        for fake in made:
            if fake.proc.poll() is None:
                fake.kill()


@pytest.fixture
def make(paths: FactoryPaths, servers: list[FakeTemporal]) -> Any:
    def build(**kw: Any) -> FakeTemporal:
        fake = FakeTemporal(paths, **kw)
        servers.append(fake)
        return fake

    return build


@pytest.fixture
def server(make: Any) -> FakeTemporal:
    fake: FakeTemporal = make()
    return fake


def write_record(paths: FactoryPaths, doc: Any) -> Path:
    path = paths.factory / "temporal" / "server.json"
    path.write_text(doc if isinstance(doc, str) else json.dumps(doc), encoding="utf-8")
    return path


def read(client: TestClient) -> dict[str, Any]:
    answer = client.get(ROUTE)
    assert answer.status_code == 200, answer.text[:300]
    assert TOKEN not in answer.text and SECRET_PATH not in answer.text and "CANARY" not in answer.text
    body: dict[str, Any] = answer.json()
    assert set(body) == SERVER_KEYS, set(body)
    return body


def no_link(body: dict[str, Any], state: str) -> None:
    assert (body["server"], body["base_url"]) == (state, None), body
    assert body["note"] == NOTES[state]


# ----------------------------------------------------------------------------- Y42-S1: the server's base


def test_s1_a_running_server_gives_the_loopback_ui_base_of_its_record_and_nothing_else(
    paths: FactoryPaths, client: TestClient, server: FakeTemporal
) -> None:
    write_record(paths, server.record())
    body = read(client)
    # the UI port, not the gRPC port
    assert (body["server"], body["base_url"], body["note"]) == (
        "running",
        f"http://127.0.0.1:{server.ui_port}",
        NOTES["running"],
    )
    assert body["scope"]["applied"] == "global" and body["sources"] == []
    # the whole answer is these fields and nothing of the record (no pid, time, grpc port, path, log, marker): compared as
    # a value, not searched for as text (the timestamp's digits could contain a short pid or port by chance)
    assert {k: v for k, v in body.items() if k != "generated_at"} == {
        "schema_version": body["schema_version"],
        "sources": [],
        "scope": {"project": None, "model": None, "applied": "global", "unfiltered_sections": []},
        "server": "running",
        "base_url": f"http://127.0.0.1:{server.ui_port}",
        "note": NOTES["running"],
    }
    rest = json.dumps({k: v for k, v in body.items() if k not in ("generated_at", "base_url")})
    for forbidden in ("token", "home", "binary", "started_at", SECRET_PATH, str(server.create_time)):
        assert forbidden not in rest, forbidden


def test_s1_the_record_is_the_owners_own_shape(
    paths: FactoryPaths, client: TestClient, server: FakeTemporal
) -> None:
    """The record is the one `runtime.start_server` writes (`_write_state` of a `ServerHandle`), field for field."""
    handle = rt.ServerHandle(
        pid=server.pid,
        create_time=server.create_time,
        host="127.0.0.1",
        grpc_port=server.grpc_port,
        ui_port=server.ui_port,
        db=str(paths.factory / "temporal" / "temporal.db"),
        binary="/opt/homebrew/bin/temporal",
        version="1.6.1",
        token=TOKEN,
        started_at="2026-12-12T00:00:00Z",
        log=str(paths.factory / "temporal" / "server.log"),
        home=str(paths.factory / "temporal" / "home"),
    )
    rt._write_state(rt.layout_for(paths.factory), handle)
    assert set(json.loads((paths.factory / "temporal" / "server.json").read_text())) >= {
        "pid",
        "create_time",
        "host",
        "grpc_port",
        "ui_port",
        "token",
    }
    assert read(client)["base_url"] == f"http://127.0.0.1:{server.ui_port}"


def test_s1_the_base_follows_the_record_when_the_server_moves_to_another_port(
    paths: FactoryPaths, client: TestClient, make: Any
) -> None:
    first, second = make(), make()
    assert first.ui_port != second.ui_port
    write_record(paths, second.record())
    assert read(client)["base_url"] == f"http://127.0.0.1:{second.ui_port}"


def test_s1_a_server_whose_listening_socket_is_a_childs_is_running(
    paths: FactoryPaths, client: TestClient, make: Any
) -> None:
    leader = make(mode="child")
    write_record(paths, leader.record())
    body = read(client)
    assert (body["server"], body["base_url"]) == ("running", f"http://127.0.0.1:{leader.ui_port}")


def test_s1_a_process_that_holds_only_the_grpc_port_is_not_a_ui(
    paths: FactoryPaths, client: TestClient, make: Any
) -> None:
    fake = make(mode="grpc_only")
    write_record(paths, fake.record())
    no_link(read(client), "unverified")


# ----------------------------------------------------------------------------- Y42-S2: no running server, no link


def test_s2_no_record_is_a_stopped_server_with_no_url(client: TestClient) -> None:
    no_link(read(client), "stopped")


def test_s2_a_record_whose_process_is_gone_is_stale_not_running(
    paths: FactoryPaths, client: TestClient, server: FakeTemporal
) -> None:
    write_record(paths, server.record())
    assert read(client)["server"] == "running"
    server.kill()
    no_link(read(client), "stale")


def test_s2_a_reused_pid_a_process_that_is_not_the_dev_server_and_a_server_of_another_ui_port_are_stale(
    paths: FactoryPaths, client: TestClient, server: FakeTemporal, make: Any
) -> None:
    write_record(
        paths, server.record(create_time=server.create_time + 5)
    )  # the pid now belongs to a later process
    no_link(read(client), "stale")
    write_record(
        paths, server.record(ui_port=free_port(server.grpc_port, server.ui_port))
    )  # it serves another UI port
    no_link(read(client), "stale")
    for fake in (
        make(program="not-temporal"),  # another program with the same arguments
        make(subcommand=("server", "start")),  # a Temporal server that is not the dev server
        make(ui_flag="--metrics-port"),  # no `--ui-port` at all
    ):
        write_record(paths, fake.record())
        no_link(read(client), "stale")
    # a pid that is this test's own process is not a Temporal server either
    write_record(paths, server.record(pid=os.getpid(), create_time=psutil.Process().create_time()))
    no_link(read(client), "stale")


def test_s2_a_look_alike_process_that_holds_no_socket_on_the_ui_port_is_not_running(
    paths: FactoryPaths, client: TestClient, make: Any
) -> None:
    fake = make(mode="none")
    write_record(paths, fake.record())
    no_link(read(client), "unverified")


def test_s2_a_look_alike_without_the_marker_or_with_another_one_or_another_home_is_not_running(
    paths: FactoryPaths, client: TestClient, make: Any, tmp_path: Path
) -> None:
    for fake in (
        make(marker=None),
        make(marker="another-marker"),
        make(home=tmp_path / "somebody-elses-home"),
        make(
            home=paths.factory / "mlflow" / "home"
        ),  # another tool's private HOME of this project is not Temporal's
    ):
        write_record(paths, fake.record())
        no_link(read(client), "unverified")
    # the record's own marker is what the process must carry: a record that names another is not this server's
    real = make()
    write_record(paths, real.record(token="not-the-processs-marker"))
    no_link(read(client), "unverified")
    # the MLflow server's variable is not Temporal's marker
    write_record(paths, real.record())
    assert read(client)["server"] == "running"


def test_s2_a_process_whose_environment_or_sockets_cannot_be_read_is_not_proof(
    paths: FactoryPaths, client: TestClient, server: FakeTemporal, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_record(paths, server.record())
    assert read(client)["server"] == "running"
    with monkeypatch.context() as m:
        m.setattr(psutil.Process, "environ", _denied)
        no_link(read(client), "unverified")
    with monkeypatch.context() as m:
        m.setattr(psutil.Process, "net_connections", _denied)
        no_link(read(client), "unverified")
    assert read(client)["server"] == "running"


def _denied(self: Any, *args: Any, **kwargs: Any) -> Any:
    raise psutil.AccessDenied(self.pid)


@pytest.mark.parametrize("port", [1, 5, 9, 22, 80, 1023, 8000, 8101, 8102, 8200, 8300, PORT])
def test_s2_a_record_naming_a_ui_port_of_another_service_or_the_console_or_below_1024_is_unreadable_not_a_failure(
    paths: FactoryPaths, client: TestClient, server: FakeTemporal, port: int
) -> None:
    write_record(paths, server.record(ui_port=port))
    no_link(read(client), "unreadable")
    write_record(paths, server.record(grpc_port=port))
    no_link(read(client), "unreadable")


def test_s2_the_two_ports_of_a_record_differ(
    paths: FactoryPaths, client: TestClient, server: FakeTemporal
) -> None:
    write_record(paths, server.record(grpc_port=server.ui_port))
    no_link(read(client), "unreadable")


@pytest.mark.parametrize(
    "change",
    [
        {"host": "0.0.0.0"},
        {"host": "localhost"},
        {"host": "127.0.0.1.evil.example"},
        {"host": "127.0.0.1@evil.example"},
        {"host": "evil.example"},
        {"host": "::1"},
        {"host": "2130706433"},
        {"host": None},
        {"host": 5},
        {"ui_port": 0},
        {"ui_port": 65536},
        {"ui_port": -1},
        {"ui_port": "17234"},
        {"ui_port": True},
        {"ui_port": 17234.5},
        {"ui_port": None},
        {"grpc_port": None},
        {"grpc_port": "17233"},
        {"pid": True},
        {"pid": 0},
        {"pid": "1"},
        {"pid": None},
        {"create_time": "now"},
        {"create_time": None},
        {"create_time": float("nan")},
        {"create_time": float("inf")},
        {"token": None},
        {"token": ""},
        {"token": 5},
        {"token": "x" * 500},
    ],
)
def test_s2_a_record_that_names_no_loopback_host_and_ports_or_no_process_is_unreadable_and_gives_no_url(
    paths: FactoryPaths, client: TestClient, server: FakeTemporal, change: dict[str, Any]
) -> None:
    write_record(paths, json.dumps(server.record(**change), allow_nan=True))
    no_link(read(client), "unreadable")


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json",
        "[]",
        "null",
        "5",
        '"x"',
        "{",
        '{"pid": 1}',
        "{}",
        "\x00\x01\x02",
        "[" * 5000,
        "x" * 40000,
    ],
)
def test_s2_a_record_that_is_not_a_record_is_unreadable_and_gives_no_url(
    paths: FactoryPaths, client: TestClient, text: str
) -> None:
    write_record(paths, text)
    no_link(read(client), "unreadable")


def test_s2_a_record_that_is_a_link_a_directory_or_a_pipe_is_not_opened(
    paths: FactoryPaths, client: TestClient, server: FakeTemporal, tmp_path: Path
) -> None:
    record = paths.factory / "temporal" / "server.json"
    target = tmp_path / "elsewhere.json"
    target.write_text(json.dumps(server.record()), encoding="utf-8")
    record.symlink_to(target)
    no_link(read(client), "unreadable")
    record.unlink()
    record.mkdir()
    no_link(read(client), "unreadable")
    record.rmdir()
    os.mkfifo(record)
    no_link(read(client), "unreadable")
    record.unlink()
    # a linked `.factory/temporal` directory is refused as a whole
    real = tmp_path / "real-temporal"
    real.mkdir()
    (real / "server.json").write_text(json.dumps(server.record()), encoding="utf-8")
    moved = paths.factory / "temporal-moved"
    (paths.factory / "temporal").rename(moved)
    (paths.factory / "temporal").symlink_to(real, target_is_directory=True)
    no_link(read(client), "unreadable")


def test_s2_the_token_is_in_no_answer_of_any_read_route(
    paths: FactoryPaths, client: TestClient, server: FakeTemporal
) -> None:
    write_record(paths, server.record())
    for route in (
        ROUTE,
        "/api/pipelines",
        "/api/async-jobs",
        "/api/batch-jobs",
        "/api/activity/now",
        "/api/overview",
        "/api/health",
        "/api/me",
    ):
        answer = client.get(route)
        assert answer.status_code in (200, 404, 503), (route, answer.status_code)
        for secret in (TOKEN, SECRET_PATH, "CANARY-secret-42"):
            assert secret not in answer.text, (route, secret)
            assert secret not in json.dumps(dict(answer.headers)), (route, secret)


def test_s2_reading_the_server_changes_no_file_and_takes_no_query(
    paths: FactoryPaths, client: TestClient, server: FakeTemporal
) -> None:
    record = write_record(paths, server.record())
    before = (
        record.read_bytes(),
        record.stat().st_mtime_ns,
        sorted(p.name for p in (paths.factory / "temporal").iterdir()),
    )
    for _ in range(3):
        assert read(client)["server"] == "running"
    assert (
        record.read_bytes(),
        record.stat().st_mtime_ns,
        sorted(p.name for p in (paths.factory / "temporal").iterdir()),
    ) == before
    # the route takes no parameter that could point it elsewhere
    answer = client.get(ROUTE, params={"path": "/etc/passwd", "port": "1", "host": "evil.example"})
    assert answer.status_code in (200, 400, 422)
    assert "evil.example" not in answer.text and "/etc/passwd" not in answer.text
    for method in ("post", "put", "patch", "delete"):
        assert getattr(client, method)(ROUTE).status_code in (401, 403, 405), method


# ----------------------------------------------------------------------------- Y42-S1: the ids the links are made of


def event(led: Ledger, entity: str, entity_id: str, kind: str, detail: dict[str, Any]) -> None:
    with write_tx(led.conn):
        led._append_event(entity, entity_id, kind, "t", detail=detail)


def pipeline_events(led: Ledger, workflow: str, case: str, run_id: str) -> None:
    base = {"run_id": run_id, "case": case, "request_digest": D1, "attempt": 1, "request_id": None}
    event(led, "pipeline_workflow", workflow, "workflow_started", base)
    event(
        led,
        "pipeline_workflow",
        workflow,
        "workflow_finished",
        {**base, "state": "succeeded", "reason": "completed"},
    )


def pipeline_world(paths: FactoryPaths) -> dict[str, Any]:
    """Three pipeline workflows of the owner's own id form: one with a real-shaped run id, one whose run id is not a run
    id (it must not be linked with it), and a later run of the first that supersedes it (the link names the latest run)."""
    led = Ledger(paths.control_db)
    try:
        with_run = pipeline_workflow_id("fraud_demo", D1, D2, D1)
        odd_run = pipeline_workflow_id("anomaly_demo", D1, D2, D2)
        resumed = pipeline_workflow_id("forecast_demo", D2, D1, D1)
        first, second, latest = str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())
        pipeline_events(led, with_run, "fraud_demo", first)
        pipeline_events(led, odd_run, "anomaly_demo", "run-1")
        pipeline_events(led, resumed, "forecast_demo", second)
        pipeline_events(
            led, resumed, "forecast_demo", latest
        )  # a resumed workflow is a new run of the same id
    finally:
        led.close()
    return {"with_run": (with_run, first), "odd_run": odd_run, "resumed": (resumed, latest)}


def test_s1_a_pipeline_workflow_carries_the_id_and_the_latest_run_its_ledger_events_record(
    paths: FactoryPaths, client: TestClient
) -> None:
    world = pipeline_world(paths)
    answer = client.get("/api/pipelines")
    assert answer.status_code == 200, answer.text[:300]
    by_id = {i["workflow_id"]: i for i in answer.json()["items"]}
    with_run, first = world["with_run"]
    resumed, latest = world["resumed"]
    assert by_id[with_run]["run_id"] == first
    assert by_id[resumed]["run_id"] == latest  # the latest run, not an earlier one
    # a run id that is not a run id is not offered (the workflow is linked without a run)
    assert by_id[world["odd_run"]]["run_id"] is None
    for item in by_id.values():
        assert item["run_id"] is None or RUN_SHAPE.fullmatch(item["run_id"])
        assert re.fullmatch(r"pipeline-[a-z]+(?:_demo)?-[0-9]{10}-[0-9]{10}-[0-9]{9}", item["workflow_id"])


def test_s1_an_asynchronous_job_carries_the_workflow_id_the_job_store_recorded_and_no_other_text(
    paths: FactoryPaths, client: TestClient
) -> None:
    from mlops_factory.serving.jobs import JobLimits, JobStore

    store = JobStore.open(paths, limits=JobLimits(max_active_jobs=20, max_active_per_owner=20))
    records = [{"n": 1}]
    started = store.create(
        owner="alice", case="fraud_demo", records=records, client_key="k-started"
    ).record.job_id
    never = store.create(
        owner="alice", case="fraud_demo", records=records, client_key="k-never"
    ).record.job_id
    other = store.create(owner="alice", case="nlp_demo", records=records, client_key="k-other").record.job_id
    forged = store.create(
        owner="alice", case="nlp_demo", records=records, client_key="k-forged"
    ).record.job_id
    store.set_workflow(
        started, inference_workflow_id(started)
    )  # what the job API records once the workflow started
    store.set_workflow(
        other, inference_workflow_id(started)
    )  # the id of another job's workflow is not this job's
    store.set_workflow(
        forged, "pipeline-fraud_demo-0000000007-0000000007-000000007"
    )  # nor a pipeline's, nor any other text
    body = client.get("/api/async-jobs", params={"limit": 100}).json()
    by_id = {i["job_id"]: i for i in body["items"]}
    assert by_id[started]["workflow_id"] == f"inference-{started}" == inference_workflow_id(started)
    assert by_id[never]["workflow_id"] is None
    assert by_id[other]["workflow_id"] is None
    assert by_id[forged]["workflow_id"] is None
    # the one job screen says the same
    detail = client.get(f"/api/jobs/{started}").json()
    assert detail["async_job"]["workflow_id"] == f"inference-{started}"


def test_s1_a_batch_job_a_quick_run_and_a_case_run_hold_no_workflow_id(
    paths: FactoryPaths, client: TestClient
) -> None:
    conn = connect(paths.control_db)
    try:
        conn.execute(
            "INSERT INTO batch_jobs(job_key, case_id, candidate, release_id, bundle, input_digest, key_json,"
            " n_rows, chunk_rows, n_chunks, row_ids_digest, state, failed_rows, created_at, updated_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "bj-" + "a" * 64,
                "fraud_demo",
                D1,
                "rel-" + "b" * 64,
                "bundle",
                D1,
                "{}",
                10,
                5,
                2,
                D2,
                "running",
                None,
                "2026-12-12T01:00:00+00:00",
                "2026-12-12T01:00:00+00:00",
            ),
        )
        conn.commit()
    finally:
        conn.close()
    body = client.get("/api/batch-jobs").json()
    assert body["total"]["value"] == 1
    assert_no_workflow(body)
    # the other kinds of run are read from the e2e fixture below; here a batch job is the whole claim: no key at all


def assert_no_workflow(doc: Any) -> None:
    """No key of the answer names a workflow or a Temporal run: nothing there could be linked."""
    if isinstance(doc, dict):
        for key, value in doc.items():
            assert "workflow" not in key and key != "workflow_run_id", key
            assert_no_workflow(value)
    elif isinstance(doc, list):
        for value in doc:
            assert_no_workflow(value)


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Iterator[e2e.FixtureProject]:
    template = shared_template(tmp_path_factory)
    made = e2e.build_fixture_project(tmp_path_factory.mktemp("y42") / "fixture", template=template)
    try:
        yield made
    finally:
        made.close()


def test_s1_quick_runs_case_runs_and_acceptance_records_hold_no_workflow_id(
    project: e2e.FixtureProject,
) -> None:
    """The records of a quick run, a case run (data and reports) and an acceptance evaluation name no Temporal workflow:
    no key of their answers does, so there is nothing to link, on any of their screens."""
    app = create_app(project.root, port=PORT, default_static=False)
    try:
        with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
            routes = [
                "/api/quick",
                "/api/data/runs",
                "/api/data/manifests",
                "/api/data/cards",
                "/api/evaluations",
                "/api/evaluations/intakes",
                "/api/releases",
                "/api/batch-jobs",
                "/api/cases",
            ]
            checked = 0
            for route in routes:
                answer = c.get(route)
                assert answer.status_code == 200, (route, answer.status_code)
                assert_no_workflow(answer.json())
                checked += 1
            assert checked == len(routes)
            quick = c.get("/api/quick").json()
            assert quick["items"], "the fixture has quick runs"
            for item in quick["items"]:
                assert_no_workflow(c.get(f"/api/quick/{item['run_id']}").json())
            reports = c.get("/api/evaluations").json()["items"]
            assert reports, "the fixture has evaluation reports"
            for report in reports:
                assert_no_workflow(c.get(f"/api/evaluations/{report['report']}").json())
    finally:
        app.state.console.close()


def test_s1_the_trials_of_a_tuning_loop_carry_the_workflow_and_the_run_their_link_records(
    paths: FactoryPaths, client: TestClient
) -> None:
    from mlops_factory.loops.experiment import store

    request = "y42-request"
    wf = pipeline_workflow_id("forecast_demo", D1, D1, D1)
    wf_other = pipeline_workflow_id("forecast_demo", D2, D2, D2)
    wf_none = pipeline_workflow_id("forecast_demo", D1, D2, D2)
    run = str(uuid.uuid4())
    led = Ledger(paths.control_db)
    try:
        for workflow, case in ((wf, "forecast_demo"), (wf_other, "forecast_demo")):
            pipeline_events(led, workflow, case, str(uuid.uuid4()))
        view = store.create(
            led,
            request,
            actor="t",
            generation=1,
            detail={
                "case": "forecast_demo",
                "model": "hgb",
                "proposer": "deterministic",
                "primary_metric": "mae",
                "metric_direction": "minimize",
            },
        )
        links = [
            {"engine": "temporal", "workflow_id": wf, "run_id": run, "disposition": "executed"},
            {"engine": "temporal", "workflow_id": wf_other, "run_id": "../x", "disposition": "executed"},
            {"engine": "dvc", "workflow_id": wf_none, "run_id": run, "disposition": "executed"},
            {"engine": "temporal", "workflow_id": "not-a-workflow", "run_id": run, "disposition": "executed"},
        ]
        for index, link in enumerate(links):
            view = store.append(
                led,
                view,
                "proposal",
                "t",
                detail={"proposal": index, "source": "optuna", "action": "propose"},
            )
            view = store.append(
                led,
                view,
                "tuning_trial",
                "t",
                detail={
                    "proposal": index,
                    "trial": index + 1,
                    "record": {
                        "state": "complete",
                        "value": 1.0,
                        "params": {},
                        "tuning": {"trial_number": index, "direction": "minimize"},
                    },
                    "workflow": link,
                },
            )
    finally:
        led.close()
    answer = client.get(f"/api/development/exploop-{request}-1")
    assert answer.status_code == 200, answer.text[:400]
    items = {i["proposal"]: i for i in answer.json()["iterations"]}
    assert (items[0]["workflow_id"], items[0]["workflow_run_id"], items[0]["workflow_recorded"]) == (
        wf,
        run,
        True,
    )
    # a run id that is not a run id is not offered; the workflow is still the recorded one
    assert (items[1]["workflow_id"], items[1]["workflow_run_id"]) == (wf_other, None)
    # a link of another engine names no Temporal run, and an id that is not a workflow id is no id
    assert items[2]["workflow_run_id"] is None
    assert items[3]["workflow_id"] is None and items[3]["workflow_run_id"] is None
    # a workflow with no events in the ledger did not run in Temporal here: it is not `recorded` (no link)
    assert items[2]["workflow_recorded"] is False


# ----------------------------------------------------------------------------- Y42-S1/S2: the real Temporal UI


@pytest.fixture(scope="module")
def temporal_binary() -> rt.TemporalBinary:
    try:
        return rt.resolve_binary(rt.layout_for(ROOT / ".factory").tools)
    except rt.TemporalRuntimeError as exc:
        pytest.fail(
            f"Y42 needs the `temporal` CLI (Homebrew, version >= 1.6.1) on PATH or in .factory/tools/: {exc}",
            pytrace=False,
        )


@pytest.mark.timeout(240)
def test_s1_the_real_dev_server_is_running_for_the_console_and_its_ui_has_the_route_forms_the_links_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, temporal_binary: rt.TemporalBinary
) -> None:
    """With the REAL `temporal server start-dev` (loopback, temp ports, a temp project): the console reads the record the
    owner wrote and its process as running, with the UI port as the base; the UI answers on that base at the workflow
    address and at the workflow-and-run address of a real workflow, and its own client bundle holds the two routes. After
    `stop` the same record is gone and the console says stopped (no link)."""
    import asyncio

    from temporalio.client import Client

    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    paths = make_project(tmp_path.resolve() / "proj")
    grpc_port, ui_port = free_port(), 0
    ui_port = free_port(grpc_port)
    workflow = pipeline_workflow_id("fraud_demo", D1, D2, D1)
    app = create_app(paths.root, port=PORT, default_static=False)
    try:
        with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
            handle = rt.start_server(paths.factory, grpc_port=grpc_port, ui_port=ui_port)
            try:
                body = read(c)
                assert (body["server"], body["base_url"]) == ("running", f"http://127.0.0.1:{ui_port}"), body
                assert handle.ui_port == ui_port

                async def start() -> str:
                    client = await Client.connect(handle.address)
                    started = await client.start_workflow(
                        "Y42Wait", id=workflow, task_queue="y42-nobody-polls-this"
                    )
                    return str(started.result_run_id)

                run_id = asyncio.run(asyncio.wait_for(start(), 30))
                assert RUN_SHAPE.fullmatch(run_id), (
                    "a real run id is a lower-case UUID, the shape the console accepts"
                )

                def fetch(path: str) -> tuple[int, str]:
                    with urllib.request.urlopen(f"{body['base_url']}{path}", timeout=15) as response:
                        return int(response.status), str(response.read().decode("utf-8", "replace"))

                for path in (
                    f"/namespaces/default/workflows/{workflow}",
                    f"/namespaces/default/workflows/{workflow}/{run_id}",
                ):
                    status, text = fetch(path)
                    assert status == 200 and '<div id="svelte">' in text, path
                _, shell = fetch("/")
                entry = re.search(r"/_app/immutable/entry/app\.[A-Za-z0-9_-]+\.js", shell)
                assert entry, "the UI's client bundle is named in its page"
                _, bundle = fetch(entry.group(0))
                for route in ("workflows/[workflow]", "workflows/[workflow]/[run]"):
                    assert f'"{route}"' in bundle or f'{route}":' in bundle, route
            finally:
                rt.stop_server(paths.factory, grace_s=10)
            body = read(c)
            assert body["server"] in ("stopped", "stale") and body["base_url"] is None, body
    finally:
        app.state.console.close()
        for p in psutil.process_iter():
            try:
                if str(rt.layout_for(paths.factory).db) in " ".join(p.cmdline()):
                    p.kill()
            except (psutil.Error, OSError):
                continue


# ----------------------------------------------------------------------------- Y42-S1/S2: the behaviour, run by name

VITEST_FILES = (
    "src/links/external.test.ts",
    "src/components/ExternalLink.test.tsx",
    "src/views/temporalLinks.test.tsx",
    "src/views/Pipelines.test.tsx",
)


def test_s1_s2_vitest_the_screens_link_from_recorded_ids_and_give_a_reason_when_the_server_is_not_running(
    tmp_path: Path,
) -> None:
    """The screens, run by Vitest: pipeline, workflow, async job and development-loop links, none for a batch job, a quick
    run, a case run or an acceptance record, a reason and no anchor for every state of a server that is not running, and
    no anchor from an id or a base of the wrong shape. Without Node or `console/node_modules` this FAILS (never skips)."""
    import shutil

    assert (
        shutil.which("node")
        and shutil.which("npm")
        and (CONSOLE / "node_modules" / ".package-lock.json").is_file()
    ), "Y42 tests need the frontend toolchain (node, npm, console/node_modules), not a skip"
    out = tmp_path / "report.json"
    env = dict(offline_env(os.environ, sys.executable))
    for name in list(env):
        if name.endswith("_LIVE_FIXTURES"):
            env.pop(name)
    run = subprocess.run(
        ["npx", "--no-install", "vitest", "run", "--reporter=json", f"--outputFile={out}", *VITEST_FILES],
        cwd=CONSOLE,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert out.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-800:]}"
    results = json.loads(out.read_text(encoding="utf-8"))
    tests = {t["fullName"]: t["status"] for s in results["testResults"] for t in s["assertionResults"]}
    assert run.returncode == 0 and all(status == "passed" for status in tests.values()), [
        (n, s) for n, s in tests.items() if s != "passed"
    ]

    def passed(file_fragment: str, name_fragment: str, at_least: int = 1) -> None:
        found = [n for n in tests if file_fragment in n and name_fragment in n]
        assert len(found) >= at_least, (name_fragment, len(found))

    passed("the Temporal links of the screens (Y42)", "an asynchronous job links to its workflow")
    passed("the Temporal links of the screens (Y42)", "a development loop links a trial's workflow")
    passed("the Temporal links of the screens (Y42)", "a batch job has no Temporal link")
    passed("the Temporal links of the screens (Y42)", "has no Temporal link: a quick run", at_least=9)
    passed("the Temporal links of the screens (Y42)", "gives a reason and no link on any screen", at_least=4)
    passed("the Temporal links of the screens (Y42)", "a workflow id of another shape", at_least=10)
    passed("the Temporal links of the screens (Y42)", "refused by the component", at_least=8)
    passed("pathAddress and temporalAddress (Y42)", "builds the workflow page")
