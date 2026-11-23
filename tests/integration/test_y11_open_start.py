"""Y11-S1: a console with no actor registered starts, shows everything, and signs nobody in.

The project is the one `factory console-e2e` builds (`console.e2echeck.build_fixture_project`), with its actor
registry then removed (no file) or replaced by a registry with no actor (an empty one). The server is a real
`factory console serve` child process (uvicorn on a loopback port, the default mode), spoken to over HTTP:

- it starts, and says on its start-up line that nobody can sign in yet and how to register an actor;
- every GET route of its OpenAPI document (and the hidden document itself) is 200 with no session, and
  `/api/me` is the anonymous viewer;
- the login is the 401 `invalid_credentials` of any wrong token, even for a well-formed token that was
  registered before the registry was emptied (the same body as on a console that has actors);
- a write is 401 with an Origin and 403 without one, and nothing in the ledger changes;
- an actor registered afterwards (`approval.tokens.register_actor`, what `factory permit actor-add` calls)
  signs in WITHOUT a restart, `/api/me` is authenticated, and a human's operation (the kill switch stop and
  resume of Y06) is carried out; a registry that is loosened or corrupted afterwards makes the login 503 and
  every write fail closed while reads stay anonymous;
- a registry that exists but is corrupt or not 0600 still stops the server from starting (exit 4 with its
  reason), and `--require-login` without an actor exits 4 with `no_actors`.
"""

from __future__ import annotations

import json
import os
import random
import signal
import socket
import sqlite3
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest

from mlops_factory.approval.tokens import register_actor, registry_path
from mlops_factory.console import e2echeck as e2e
from mlops_factory.contracts.base import Role
from mlops_factory.paths import FactoryPaths

EMPTY = json.dumps({"schema_version": "factory.approval.actors/v1", "actors": {}})
VIEWING_ONLY = "no actor is registered: viewing only"


# ----------------------------------------------------------------------------- the project and the server


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> Iterator[e2e.FixtureProject]:
    from mlops_factory.testing.kits.approval import shared_template

    built = e2e.build_fixture_project(
        tmp_path_factory.mktemp("y11-world"), template=shared_template(tmp_path_factory)
    )
    try:
        yield built
    finally:
        built.close()


@pytest.fixture(autouse=True)
def registry_restored(world: e2e.FixtureProject) -> Iterator[None]:
    """Every test starts from, and leaves, the registry the fixture built (and the kill switch clear)."""
    reg = registry_path(world.paths)
    good = reg.read_bytes()
    yield
    if reg.is_dir():
        reg.rmdir()
    reg.unlink(missing_ok=True)
    reg.write_bytes(good)
    os.chmod(reg, 0o600)
    conn = sqlite3.connect(world.paths.control_db)
    try:
        conn.execute("UPDATE flags SET value='0' WHERE name='stop'")
        conn.commit()
    finally:
        conn.close()


def free_port() -> int:
    worker = os.environ.get("PYTEST_XDIST_WORKER", "gw0")
    index = int(worker[2:]) if worker[2:].isdigit() else 0
    low = 21000 + 1000 * index
    for _ in range(200):
        port = random.randrange(low, low + 1000)
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("no free port in this worker's slice")


def serve_cmd(port: int, *extra: str) -> list[str]:
    code = "from mlops_factory.console.cli import console_app; console_app()"
    return [sys.executable, "-c", code, "serve", "--port", str(port), *extra]


def env_of(root: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != "FACTORY_NO_NETWORK"}
    env["FACTORY_PROJECT_ROOT"] = str(root)
    return env


def wait_ready(base: str, proc: subprocess.Popen[str]) -> None:
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise AssertionError(f"console exited early: {proc.stderr.read() if proc.stderr else ''}")
        try:
            if httpx.get(f"{base}/api/health", timeout=2, trust_env=False).status_code == 200:
                return
        except httpx.TransportError:
            time.sleep(0.2)
    raise AssertionError("console did not become ready")


class Running:
    def __init__(self, base: str) -> None:
        self.base = base
        self.err = ""
        self.out = ""

    def client(self) -> httpx.Client:
        return httpx.Client(base_url=self.base, timeout=20, trust_env=False)


@contextmanager
def console(root: Path, *extra: str) -> Iterator[Running]:
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        serve_cmd(port, *extra), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env_of(root)
    )
    running = Running(base)
    try:
        wait_ready(base, proc)
        yield running
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            running.out, running.err = proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            running.out, running.err = proc.communicate()
            raise


def without_actors(paths: FactoryPaths, state: str) -> None:
    reg = registry_path(paths)
    if state == "missing":
        reg.unlink()
    else:
        reg.write_text(EMPTY, encoding="utf-8")
        os.chmod(reg, 0o600)


def read_paths(c: httpx.Client, world: e2e.FixtureProject) -> list[str]:
    """Every GET path of the server's own OpenAPI document (the digest route once per candidate)."""
    doc = c.get("/api/openapi.json")
    assert doc.status_code == 200
    paths = sorted(p for p, ops in doc.json()["paths"].items() if "get" in ops)
    out = ["/api/openapi.json"]
    for path in paths:
        if "{digest}" in path:
            out += [path.replace("{digest}", d) for d in world.candidates]
        else:
            out.append(path)
    return out


def flag_value(paths: FactoryPaths) -> str | None:
    conn = sqlite3.connect(paths.control_db)
    try:
        row = conn.execute("SELECT value FROM flags WHERE name='stop'").fetchone()
    finally:
        conn.close()
    return None if row is None else str(row[0])


def ledger_counts(paths: FactoryPaths) -> dict[str, int]:
    conn = sqlite3.connect(paths.control_db)
    try:
        return {
            "audit": conn.execute("SELECT COUNT(*) FROM approval_audit").fetchone()[0],
            "events": conn.execute("SELECT COUNT(*) FROM events").fetchone()[0],
        }
    finally:
        conn.close()


# ----------------------------------------------------------------------------- S1


@pytest.mark.parametrize("state", ["missing", "empty"])
def test_a_console_without_actors_starts_shows_everything_and_signs_nobody_in(
    world: e2e.FixtureProject, state: str
) -> None:
    base_token = world.tokens[
        "human"
    ]  # a real, well-formed token: it was registered, then the registry emptied
    without_actors(world.paths, state)
    before = ledger_counts(world.paths)
    with console(world.root) as run, run.client() as c:
        # every read is open and 200 (/api/csrf belongs to a session: the viewer has none)
        paths = read_paths(c, world)
        assert len(paths) >= 20, paths
        seen = 0
        for path in paths:
            if path == "/api/csrf":
                continue
            r = c.get(path)
            assert r.status_code == 200, (path, r.status_code, r.text[:200])
            assert "set-cookie" not in r.headers, path
            seen += 1
        assert seen >= 20
        assert c.get("/api/csrf").status_code == 401
        me = c.get("/api/me").json()
        assert me["authenticated"] is False and me["read_only"] is True and me["role"] is None
        # the login: 401 `invalid_credentials` for a registered-before token and any wrong one, no cookie,
        # and the answer a console with actors gives to a wrong token (checked below)
        answers = []
        for token in (base_token, "fct_" + "Z" * 43, "x"):
            r = c.post("/api/session", json={"token": token}, headers={"Origin": run.base})
            assert r.status_code == 401 and r.json()["error"] == "invalid_credentials", (token, r.text)
            assert "set-cookie" not in r.headers
            answers.append((r.status_code, r.json(), r.headers["content-type"], r.headers["cache-control"]))
        assert len({json.dumps(a, sort_keys=True) for a in answers}) == 1
        # writes: anonymous 401 with the Origin, the Origin check's 403 without it; nothing changes
        stop = "/api/operations/kill-switch/stop"
        body = {"token": base_token, "request_id": "y11-anon-0001", "reason": "nobody signed in"}
        assert c.post(stop, json=body, headers={"Origin": run.base}).status_code == 401
        assert c.post(stop, json=body).status_code == 403
        assert c.post(stop, json=body, headers={"Origin": "http://evil.example"}).status_code == 403
        assert c.delete("/api/session", headers={"Origin": run.base}).status_code == 401
        assert flag_value(world.paths) in (None, "0")
    assert VIEWING_ONLY in run.err and "factory permit actor-add" in run.err
    assert "reading is open without a login" in run.err and "loopback only" in run.err
    for secret in world.tokens.values():
        assert secret not in run.out and secret not in run.err
    after = ledger_counts(world.paths)
    # the only rows added are audit rows of the failed logins (a console_login deny each), no operation
    assert after["events"] == before["events"]
    assert 1 <= after["audit"] - before["audit"] <= 3

    # a console that HAS actors answers a wrong token with the same status and body (it cannot be told empty)
    reg = registry_path(world.paths)
    reg.unlink(missing_ok=True)
    register_actor(world.paths, "someone", Role.reviewer)
    with console(world.root) as populated, populated.client() as c2:
        r = c2.post("/api/session", json={"token": "fct_" + "Z" * 43}, headers={"Origin": populated.base})
    assert (r.status_code, r.json(), r.headers["content-type"], r.headers["cache-control"]) == (
        answers[0][0],
        answers[0][1],
        answers[0][2],
        answers[0][3],
    )
    assert VIEWING_ONLY not in populated.err and "actor-add" not in populated.err


def test_an_actor_registered_after_the_start_signs_in_and_operates_without_a_restart(
    world: e2e.FixtureProject,
) -> None:
    without_actors(world.paths, "missing")
    with console(world.root) as run, run.client() as c:
        origin = {"Origin": run.base}
        assert c.get("/api/me").json()["authenticated"] is False
        denied = c.post("/api/session", json={"token": "fct_" + "Q" * 43}, headers=origin)
        assert denied.status_code == 401
        # `factory permit actor-add` creates the registry (0600) while the console runs
        token = register_actor(world.paths, "late-admin", Role.factory_admin)
        assert registry_path(world.paths).stat().st_mode & 0o077 == 0
        ok = c.post("/api/session", json={"token": token}, headers=origin)
        assert ok.status_code == 200, ok.text
        assert ok.json()["actor_id"] == "late-admin" and ok.json()["authenticated"] is True
        assert ok.json()["read_only"] is False and "httponly" in ok.headers["set-cookie"].lower()
        me = c.get("/api/me").json()
        assert me["authenticated"] is True and me["role"] == "factory_admin"
        csrf = c.get("/api/csrf").json()["csrf"]
        headers = {**origin, "X-CSRF-Token": csrf}
        # a human's operation (Y06) works as it did: the kill switch is set, then cleared
        stop = c.post(
            "/api/operations/kill-switch/stop",
            json={"token": token, "request_id": "y11-late-0001", "reason": "registered after the start"},
            headers=headers,
        )
        assert stop.status_code == 200 and stop.json()["outcome"] == "done", stop.text
        assert flag_value(world.paths) == "1"
        resume = c.post(
            "/api/operations/kill-switch/resume",
            json={"token": token, "request_id": "y11-late-0002", "reason": "checked after the start"},
            headers=headers,
        )
        assert resume.status_code == 200 and resume.json()["outcome"] == "done", resume.text
        assert flag_value(world.paths) == "0"
        # a wrong token is still refused, and an anonymous write still is
        c2 = run.client()
        try:
            wrong = c2.post("/api/session", json={"token": "fct_" + "Q" * 43}, headers=origin)
            assert wrong.status_code == 401 and wrong.json()["error"] == "invalid_credentials"
            anon = c2.post(
                "/api/operations/kill-switch/stop",
                json={"token": token, "request_id": "y11-late-0003", "reason": "no session"},
                headers=origin,
            )
            assert anon.status_code == 401
        finally:
            c2.close()
        assert flag_value(world.paths) == "0"
    assert VIEWING_ONLY in run.err
    assert token not in run.err and token not in run.out


@pytest.mark.parametrize("how", ["loose", "corrupt"])
def test_a_registry_that_goes_bad_while_the_console_runs_fails_closed_and_reads_stay_open(
    world: e2e.FixtureProject, how: str
) -> None:
    without_actors(world.paths, "missing")
    with console(world.root) as run, run.client() as c:
        origin = {"Origin": run.base}
        token = register_actor(world.paths, "late-admin", Role.factory_admin)
        assert c.post("/api/session", json={"token": token}, headers=origin).status_code == 200
        csrf = c.get("/api/csrf").json()["csrf"]
        reg = registry_path(world.paths)
        if how == "loose":
            os.chmod(reg, 0o644)
        else:
            reg.write_text("{ not json", encoding="utf-8")
        body = {"token": token, "request_id": "y11-bad-0001", "reason": "registry went bad"}
        w = c.post("/api/operations/kill-switch/stop", json=body, headers={**origin, "X-CSRF-Token": csrf})
        assert w.status_code == 503 and w.json()["error"] == "registry_unavailable", w.text
        assert flag_value(world.paths) in (None, "0")
        with run.client() as fresh:
            login = fresh.post("/api/session", json={"token": token}, headers=origin)
            assert login.status_code == 503 and "set-cookie" not in login.headers
            me = fresh.get("/api/me")
            assert me.status_code == 200 and me.json()["authenticated"] is False
            assert fresh.get("/api/overview").status_code == 200  # reads stay anonymous
        # the same session cookie is not honoured either: it reads as the viewer
        assert c.get("/api/me").json()["authenticated"] is False


# ----------------------------------------------------------------------------- what still refuses to start


def run_serve(root: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    port = free_port()
    return subprocess.run(
        serve_cmd(port, *extra),
        capture_output=True,
        text=True,
        env=env_of(root),
        timeout=120,
        check=False,
    )


@pytest.mark.parametrize(
    ("setup", "code"),
    [
        ("corrupt", "actor_registry_invalid"),
        ("shape", "actor_registry_invalid"),
        ("loose", "actor_registry_permissions"),
        ("loose_empty", "actor_registry_permissions"),
    ],
)
def test_a_registry_that_exists_but_is_suspect_still_stops_the_start(
    world: e2e.FixtureProject, setup: str, code: str
) -> None:
    reg = registry_path(world.paths)
    if setup == "corrupt":
        reg.write_text("{ not json", encoding="utf-8")
    elif setup == "shape":
        reg.write_text('{"actors": []}', encoding="utf-8")
    elif setup == "loose":
        os.chmod(reg, 0o644)
    else:
        reg.write_text(EMPTY, encoding="utf-8")
        os.chmod(reg, 0o666)
    res = run_serve(world.root)
    assert res.returncode == 4, (res.stdout, res.stderr)
    assert f"reason={code}" in res.stderr and "Traceback" not in res.stderr
    assert "console listening" not in res.stderr


@pytest.mark.parametrize("state", ["missing", "empty"])
def test_require_login_still_needs_an_actor(world: e2e.FixtureProject, state: str) -> None:
    without_actors(world.paths, state)
    res = run_serve(world.root, "--require-login")
    assert res.returncode == 4, (res.stdout, res.stderr)
    assert "reason=no_actors" in res.stderr and "console listening" not in res.stderr
    # while the default starts (the same project, the same moment)
    with console(world.root) as run, run.client() as c:
        assert c.get("/api/me").status_code == 200
    assert VIEWING_ONLY in run.err


def test_no_ledger_still_stops_the_start_without_actors(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    res = run_serve(root)
    assert res.returncode == 4 and "reason=ledger_missing" in res.stderr, res.stderr
    assert not (root / ".factory").exists() or not (root / ".factory" / "control.db").exists()
