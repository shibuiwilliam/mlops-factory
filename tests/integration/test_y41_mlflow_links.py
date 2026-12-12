"""Y41-S1/S2 (ADR-0085 decisions 3 and 4, design 17): the console's links to MLflow's own screens.

Y41-S1: `GET /api/tracking/server` gives the loopback base of the MLflow server from the record `factory mlflow
start` wrote (`.factory/mlflow/server.json`) only when the process it names is alive; a stopped, stale or unreadable
server is a state and a reason in words and no URL; the record's ownership marker, its pid, paths and log are
never in an answer. The ids the links are made of (the experiment, the run, the registered model and its version)
are what the console already reads, compared here with the tracking database and the candidate documents as this
test reads them with its own SQL and JSON.

Y41-S2: the evaluation screen links to the candidate's own run and registry version; the acceptance record is not
in MLflow (no row of the tracking store names a report or a permit), and the screens say so, in both languages.

The project of the second part is the console's browser-check fixture (`e2echeck.build_fixture_project`): candidates
frozen by the real anomaly freeze in a real MLflow store. Nothing here starts MLflow or runs an evaluation: the
"server" is a child process of this test whose command line is that of an MLflow server.
"""

# ruff: noqa: E501  (the long lines are quoted SQL and sentences of the description)

from __future__ import annotations

import json
import os
import re
import socket
import sqlite3
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import psutil
import pytest
from fastapi.testclient import TestClient

from mlops_factory.console import e2echeck as e2e
from mlops_factory.console.app import create_app
from mlops_factory.console.webcheck import offline_env
from mlops_factory.control.db import connect, migrate
from mlops_factory.paths import FactoryPaths
from mlops_factory.testing.kits.approval import shared_template

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
PORT = 8392
BASE = f"http://127.0.0.1:{PORT}"
TOKEN_ENV = "FACTORY_MLFLOW_SERVER_TOKEN"
FIXED = frozenset({8000, 8101, 8102, 8200, 8300, 7233, 8233})
TOKEN = "OWNERSHIP-TOKEN-CANARY-41aa7c0d"
SECRET_PATH = "/Users/someone/CANARY-secret-41/artifacts"
ROUTE = "/api/tracking/server"
SERVER_KEYS = {"schema_version", "generated_at", "sources", "scope", "server", "base_url", "note"}
NOTES = {
    "running": "the recorded MLflow server process is alive; the server was not called",
    "stopped": "the MLflow server is not running: no link is offered",
    "stale": "the MLflow server record is stale: its process is gone, so no link is offered",
    "unreadable": "the MLflow server record cannot be read: no link is offered",
    "unverified": "the recorded process could not be shown to be this project's MLflow server: no link is offered",
}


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
    made.mlflow.mkdir(parents=True, exist_ok=True)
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


def free_port() -> int:
    """A port above 1024 that is free now and that the factory gives to no service."""
    while True:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
        if port >= 1024 and port not in FIXED and port != PORT:
            return port


# the child's program: listen on the loopback port (or not), or start a descendant that listens, then sleep
LISTENER = (
    "import socket, sys, time\n"
    "s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
    "s.bind(('127.0.0.1', int(sys.argv[1]))); s.listen(5); time.sleep(300)\n"
)
CHILD = (
    "import subprocess, sys, time\n"
    "mode, port = sys.argv[1], sys.argv[2]\n"
    f"listener = {LISTENER!r}\n"
    "if mode == 'listen':\n"
    "    exec(listener.replace('time.sleep(300)', 'pass').replace('sys.argv[1]', 'port'))\n"
    "elif mode == 'child':\n"
    "    subprocess.Popen([sys.executable, '-c', listener, port])\n"
    "time.sleep(300)\n"
)


class FakeServer:
    """A child process that looks like the factory's MLflow server to everything the console checks: the
    command line of an MLflow server (`... mlflow server --port N`), the ownership marker and the private HOME
    in its environment, and a LISTEN socket on the loopback port (its own, or a child's). It serves nothing."""

    def __init__(
        self,
        paths: FactoryPaths,
        *,
        mode: str = "listen",  # listen | none (holds no socket) | child (a descendant listens)
        marker: str | None = TOKEN,
        home: Path | None = None,
        argv_tail: tuple[str, ...] | None = None,
    ) -> None:
        self.paths = paths
        self.port = free_port()
        tail = argv_tail if argv_tail is not None else ("mlflow", "server", "--host", "127.0.0.1", "--port")
        env = {k: v for k, v in os.environ.items() if k != TOKEN_ENV}
        env["HOME"] = str((home if home is not None else paths.mlflow / "home").resolve())
        if marker is not None:
            env[TOKEN_ENV] = marker
        Path(env["HOME"]).mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(
            [sys.executable, "-c", CHILD, mode, str(self.port), *tail, str(self.port)],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.pid = self.proc.pid
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and mode != "none":
            with socket.socket() as probe:
                probe.settimeout(0.2)
                if probe.connect_ex(("127.0.0.1", self.port)) == 0:
                    break
            time.sleep(0.05)
        self.create_time = psutil.Process(self.pid).create_time()

    def kill(self) -> None:
        for child in psutil.Process(self.pid).children(recursive=True) if self.proc.poll() is None else []:
            child.kill()
        self.proc.kill()
        self.proc.wait(timeout=10)

    def record(self, **over: Any) -> dict[str, Any]:
        """The record `start_server` writes (`tracking.server.ServerHandle`), with the ownership marker and paths."""
        doc: dict[str, Any] = {
            "pid": self.pid,
            "create_time": self.create_time,
            "host": "127.0.0.1",
            "port": self.port,
            "backend_uri": f"sqlite:///{SECRET_PATH}/mlflow.db",
            "artifacts": f"{SECRET_PATH}/artifacts",
            "token": TOKEN,
            "started_at": "2026-12-12T00:00:00Z",
            "log": f"{SECRET_PATH}/server.log",
            "home": f"{SECRET_PATH}/home",
        }
        doc.update(over)
        return doc


@pytest.fixture
def servers() -> Iterator[list[FakeServer]]:
    made: list[FakeServer] = []
    try:
        yield made
    finally:
        for fake in made:
            if fake.proc.poll() is None:
                fake.kill()


@pytest.fixture
def make(paths: FactoryPaths, servers: list[FakeServer]) -> Any:
    def build(**kw: Any) -> FakeServer:
        fake = FakeServer(paths, **kw)
        servers.append(fake)
        return fake

    return build


@pytest.fixture
def server(make: Any) -> FakeServer:
    fake: FakeServer = make()
    return fake


def write_record(paths: FactoryPaths, doc: Any) -> Path:
    path = paths.mlflow / "server.json"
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


# ----------------------------------------------------------------------------- Y41-S1: the server


def test_s1_a_running_server_gives_the_loopback_base_of_its_record_and_nothing_else(
    paths: FactoryPaths, client: TestClient, server: FakeServer
) -> None:
    write_record(paths, server.record())
    body = read(client)
    assert (body["server"], body["base_url"], body["note"]) == (
        "running",
        f"http://127.0.0.1:{server.port}",
        NOTES["running"],
    )
    assert body["scope"]["applied"] == "global" and body["sources"] == []
    # nothing of the record is in the answer but the host and the port: no pid, time, path, log or marker
    text = json.dumps(body)
    for forbidden in (
        str(server.pid),
        str(server.create_time),
        "backend",
        "artifacts",
        "sqlite",
        "token",
        "home",
        "log",
        "started_at",
    ):
        assert forbidden not in text, forbidden


def test_s1_the_base_follows_the_record_when_the_server_moves_to_another_port(
    paths: FactoryPaths, client: TestClient, make: Any
) -> None:
    first, second = make(), make()
    assert first.port != second.port
    write_record(paths, second.record())
    assert read(client)["base_url"] == f"http://127.0.0.1:{second.port}"


def test_s1_a_server_whose_listening_socket_is_a_childs_is_running(
    paths: FactoryPaths, client: TestClient, make: Any
) -> None:
    """The recorded process may only supervise: a descendant that carries the marker holds the socket."""
    leader = make(mode="child")
    write_record(paths, leader.record())
    body = read(client)
    assert (body["server"], body["base_url"]) == ("running", f"http://127.0.0.1:{leader.port}")


def test_s1_no_record_is_a_stopped_server_with_no_url(client: TestClient) -> None:
    no_link(read(client), "stopped")


def test_s1_a_record_whose_process_is_gone_is_stale_not_running(
    paths: FactoryPaths, client: TestClient, server: FakeServer
) -> None:
    write_record(paths, server.record())
    assert read(client)["server"] == "running"
    server.kill()
    no_link(read(client), "stale")


def test_s1_a_reused_pid_a_process_that_is_not_an_mlflow_server_and_a_server_of_another_port_are_stale(
    paths: FactoryPaths, client: TestClient, server: FakeServer, make: Any
) -> None:
    write_record(
        paths, server.record(create_time=server.create_time + 5)
    )  # the pid now belongs to a later process
    no_link(read(client), "stale")
    other = free_port()
    write_record(paths, server.record(port=other))  # the process serves another port than the record's
    no_link(read(client), "stale")
    sleeper = make(argv_tail=("not-a-server", "--port"))
    write_record(paths, sleeper.record())
    no_link(read(client), "stale")
    # a pid that is this test's own process is not an MLflow server either
    write_record(paths, server.record(pid=os.getpid(), create_time=psutil.Process().create_time()))
    no_link(read(client), "stale")


# a planted record plus any process of the same user whose command line is `mlflow server <port>` was enough
# to offer a link to that port: the process must also be shown to be this project's server


def test_s1_a_look_alike_process_that_holds_no_socket_on_the_port_is_not_running(
    paths: FactoryPaths, client: TestClient, make: Any
) -> None:
    fake = make(mode="none")
    write_record(paths, fake.record())
    no_link(read(client), "unverified")


def test_s1_a_look_alike_without_the_marker_or_with_another_one_or_another_home_is_not_running(
    paths: FactoryPaths, client: TestClient, make: Any, tmp_path: Path
) -> None:
    for fake in (
        make(marker=None),
        make(marker="another-marker"),
        make(home=tmp_path / "somebody-elses-home"),
    ):
        write_record(paths, fake.record())
        no_link(read(client), "unverified")
    # the record's own marker is what the process must carry: a record that names another is not this server's
    real = make()
    write_record(paths, real.record(token="not-the-processs-marker"))
    no_link(read(client), "unverified")
    write_record(paths, real.record())
    assert read(client)["server"] == "running"


def test_s1_a_process_whose_environment_or_sockets_cannot_be_read_is_not_proof(
    paths: FactoryPaths, client: TestClient, server: FakeServer, monkeypatch: pytest.MonkeyPatch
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


@pytest.mark.parametrize("port", [1, 5, 9, 22, 80, 1023, 8000, 8101, 8102, 8200, 8300, 7233, 8233, PORT])
def test_s1_a_record_naming_a_port_of_another_service_or_the_console_or_below_1024_is_unreadable_not_a_failure(
    paths: FactoryPaths, client: TestClient, server: FakeServer, port: int
) -> None:
    """Ports 1 to 9 broke the answer's shape (a 503); the factory's own services and the console are never named."""
    write_record(paths, server.record(port=port))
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
        {"port": 0},
        {"port": 65536},
        {"port": -1},
        {"port": "5001"},
        {"port": True},
        {"port": 15891.5},
        {"port": None},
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
def test_s1_a_record_that_names_no_loopback_host_and_port_or_no_process_is_unreadable_and_gives_no_url(
    paths: FactoryPaths, client: TestClient, server: FakeServer, change: dict[str, Any]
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
def test_s1_a_record_that_is_not_a_record_is_unreadable_and_gives_no_url(
    paths: FactoryPaths, client: TestClient, text: str
) -> None:
    write_record(paths, text)
    no_link(read(client), "unreadable")


def test_s1_a_record_that_is_a_link_a_directory_or_a_pipe_is_not_opened(
    paths: FactoryPaths, client: TestClient, server: FakeServer, tmp_path: Path
) -> None:
    record = paths.mlflow / "server.json"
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
    # a linked `.factory/mlflow` directory is refused as a whole
    real = tmp_path / "real-mlflow"
    real.mkdir()
    (real / "server.json").write_text(json.dumps(server.record()), encoding="utf-8")
    moved = paths.factory / "mlflow-moved"
    paths.mlflow.rename(moved)
    paths.mlflow.symlink_to(real, target_is_directory=True)
    no_link(read(client), "unreadable")


def test_s1_the_token_is_in_no_answer_of_any_read_route(
    paths: FactoryPaths, client: TestClient, server: FakeServer
) -> None:
    write_record(paths, server.record())
    e2e.write_mlflow_store(paths)
    routes = [
        ROUTE,
        "/api/tracking",
        "/api/tracking/runs",
        "/api/tracking/models",
        "/api/tracking/experiments/1",
        f"/api/tracking/runs/{e2e.TRACKING_RUN_ID}",
        "/api/activity/now",
        "/api/activity",
        "/api/overview",
        "/api/health",
        "/api/me",
    ]
    for route in routes:
        answer = client.get(route)
        assert answer.status_code in (200, 404, 503), (route, answer.status_code)
        for secret in (TOKEN, SECRET_PATH, "CANARY-secret-41"):
            assert secret not in answer.text, (route, secret)
            assert secret not in json.dumps(dict(answer.headers)), (route, secret)


def test_s1_reading_the_server_changes_no_file_and_takes_no_query(
    paths: FactoryPaths, client: TestClient, server: FakeServer
) -> None:
    record = write_record(paths, server.record())
    before = (record.read_bytes(), record.stat().st_mtime_ns, sorted(p.name for p in paths.mlflow.iterdir()))
    for _ in range(3):
        assert read(client)["server"] == "running"
    assert (
        record.read_bytes(),
        record.stat().st_mtime_ns,
        sorted(p.name for p in paths.mlflow.iterdir()),
    ) == before
    # the route takes no parameter that could point it elsewhere
    answer = client.get(ROUTE, params={"path": "/etc/passwd", "port": "1", "host": "evil.example"})
    assert answer.status_code in (200, 400, 422)
    assert "evil.example" not in answer.text and "/etc/passwd" not in answer.text
    for method in ("post", "put", "patch", "delete"):
        assert getattr(client, method)(ROUTE).status_code in (401, 403, 405), method


# ----------------------------------------------------------------------------- Y41-S1/S2: the ids the links are made of


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Iterator[e2e.FixtureProject]:
    template = shared_template(tmp_path_factory)
    made = e2e.build_fixture_project(tmp_path_factory.mktemp("y41") / "fixture", template=template)
    try:
        yield made
    finally:
        made.close()


@pytest.fixture(scope="module")
def world(project: e2e.FixtureProject) -> Iterator[TestClient]:
    yield from serve(project.root)


def get(client: TestClient, route: str) -> dict[str, Any]:
    answer = client.get(route)
    assert answer.status_code == 200, (route, answer.status_code, answer.text[:300])
    body: dict[str, Any] = answer.json()
    return body


def candidate_doc(paths: FactoryPaths, digest: str) -> dict[str, Any]:
    path = paths.lineage / "docs" / "candidate-v1" / f"{digest.removeprefix('sha256:')}.json"
    doc: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return doc


def query(paths: FactoryPaths, sql: str, args: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    conn = sqlite3.connect((paths.mlflow / "mlflow.db").as_uri() + "?mode=ro", uri=True)
    try:
        return conn.execute(sql, args).fetchall()
    finally:
        conn.close()


def test_s1_the_ids_a_link_is_made_of_are_the_ones_the_tracking_store_holds(
    project: e2e.FixtureProject, world: TestClient
) -> None:
    experiments = get(world, "/api/tracking?limit=100")["items"]
    stored = {str(i): n for i, n in query(project.paths, "SELECT experiment_id, name FROM experiments")}
    shown = {i["experiment_id"]: i for i in experiments if i["integrity"] == "ok"}
    assert shown and set(shown) <= set(stored)
    for exp_id, item in shown.items():
        assert re.fullmatch(r"[0-9]{1,19}", exp_id)
        assert item["experiment_name"] == stored[exp_id] or item["experiment_name"].startswith("text-sha256:")
    runs = get(world, "/api/tracking/runs?limit=100")["items"]
    stored_runs = {r: str(e) for r, e in query(project.paths, "SELECT run_uuid, experiment_id FROM runs")}
    ok = [r for r in runs if r["integrity"] == "ok"]
    assert ok and all(
        re.fullmatch(r"[0-9a-f]{32}", r["run_id"]) and stored_runs[r["run_id"]] == r["experiment_id"]
        for r in ok
    )
    models = get(world, "/api/tracking/models?limit=100")["items"]
    versions = {(n, int(v)) for n, v in query(project.paths, "SELECT name, version FROM model_versions")}
    listed = {
        (m["model_name"], v["version"])
        for m in models
        for v in (m["versions"] or [])
        if v["version"] is not None
    }
    assert listed and listed <= versions


def test_s1_a_quick_runs_experiment_id_is_the_one_in_the_store(
    project: e2e.FixtureProject, world: TestClient
) -> None:
    body = get(world, f"/api/quick/{project.quick_run}")
    expected = query(
        project.paths, "SELECT experiment_id FROM experiments WHERE name = ?", (f"quick/{project.quick_run}",)
    )
    assert expected, "the fixture plants the quick run's experiment"
    assert (body["tracking_state"], body["tracking_experiment_id"]) == ("found", str(expected[0][0]))


def test_s2_the_evaluation_screen_has_the_candidates_run_and_version_and_the_store_holds_no_acceptance_record(
    project: e2e.FixtureProject, world: TestClient
) -> None:
    assert project.reports
    stored = json.dumps(
        [
            row
            for table in (
                "experiments",
                "runs",
                "params",
                "tags",
                "metrics",
                "latest_metrics",
                "registered_models",
                "model_versions",
                "model_version_tags",
                "registered_model_aliases",
            )
            for row in query(project.paths, f"SELECT * FROM {table}")
        ],
        default=str,
    )
    for report in project.reports:
        detail = get(world, f"/api/evaluations/{report}")
        candidate = detail["item"]["candidate"]
        assert candidate in project.candidates
        doc = candidate_doc(project.paths, candidate)["run"]
        # the run the screen links to: the one the candidate document names, found in the tracking store
        dev = get(world, f"/api/devmetrics/{candidate}")
        assert (dev["dev_state"], dev["run_id"]) == ("recorded", doc["mlflow_run_id"])
        # the version the screen links to: the registry model and version the candidate document names
        item = get(world, f"/api/candidates/{candidate}")["item"]
        assert item["registry_model"]["value"] == doc["mlflow_model_name"]
        assert item["registry_version"]["value"] == doc["mlflow_model_version"]
        assert (doc["mlflow_model_name"], int(doc["mlflow_model_version"])) in {
            (n, int(v)) for n, v in query(project.paths, "SELECT name, version FROM model_versions")
        }
        # the acceptance record is not in MLflow: no row of the store names the report or its digest
        assert report.removeprefix("sha256:") not in stored and report not in stored
        # it is the console's and the ledger's own: the report and its intake rows are read from them
        assert detail["item"]["integrity"] == "verified" and detail["intakes"] is not None
    for permit in project.permits.values():
        assert permit not in stored


def test_s2_the_screens_say_the_acceptance_record_is_not_in_mlflow_in_both_languages() -> None:
    en = (CONSOLE / "src/i18n/messages/en/views/EvaluationDetail.ts").read_text(encoding="utf-8")
    ja = (CONSOLE / "src/i18n/messages/ja/views/EvaluationDetail.ts").read_text(encoding="utf-8")
    assert re.search(r'"views\.evaluation_detail\.mlflow_not_acceptance": "[^"]*NOT in MLflow[^"]*ledger', en)
    assert re.search(
        r'"views\.evaluation_detail\.mlflow_not_acceptance": "[^"]*MLflow にはありません[^"]*台帳', ja
    )
    view = (CONSOLE / "src/views/EvaluationDetail.tsx").read_text(encoding="utf-8")
    assert "<CandidateMlflow" in view and "mlflow_not_acceptance" in view
    # the link comes only from the candidate's own run and version (CandidateMlflow), never from a report field
    helper = (CONSOLE / "src/links/CandidateMlflow.tsx").read_text(encoding="utf-8")
    assert "useCandidateDevMetrics" in helper and "registry_model" in helper and "registry_version" in helper


def test_s2_vitest_the_screens_link_to_the_candidates_run_and_version(tmp_path: Path) -> None:
    """The screens, run by Vitest (the `mlflowLinks` file): the evaluation links to the candidate's run and
    version and says the acceptance record is not in MLflow; a stopped server gives a sentence and no anchor.
    Without Node or `console/node_modules` this FAILS (never skips)."""
    import shutil

    assert (
        shutil.which("node")
        and shutil.which("npm")
        and (CONSOLE / "node_modules" / ".package-lock.json").is_file()
    ), "Y41 tests need the frontend toolchain (node, npm, console/node_modules), not a skip"
    out = tmp_path / "report.json"
    env = dict(offline_env(os.environ, sys.executable))
    for name in list(env):
        if name.endswith("_LIVE_FIXTURES"):
            env.pop(name)
    run = subprocess.run(
        [
            "npx",
            "--no-install",
            "vitest",
            "run",
            "--reporter=json",
            f"--outputFile={out}",
            "src/views/mlflowLinks.test.tsx",
        ],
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
    wanted = [
        n
        for n in tests
        if "an evaluation links to the candidate's run and version" in n
        or "gives a reason and no link on any screen" in n
    ]
    assert len(wanted) == 5, list(tests)
    assert [tests[n] for n in wanted] == ["passed"] * 5 and run.returncode == 0, [
        (n, s) for n, s in tests.items() if s != "passed"
    ]
