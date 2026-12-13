"""Y11-S1 under the no-login contract (Y20, ADR-0073): a console with no actor registered starts, shows
everything, and operates nothing.

The project is the one `factory console-e2e` builds (`console.e2echeck.build_fixture_project`), with its actor
registry then removed (no file) or replaced by a registry with no actor (an empty one). The server is a real
`factory console serve` child process (uvicorn on a loopback port), spoken to over HTTP:

- it starts, and says on its start-up line that it is READ-ONLY, that there is no login, and how to register
  an actor (then restart: the operating subject is resolved once, at the start);
- every GET route of its OpenAPI document (and the hidden document itself) is 200 with nothing, and `/api/me`
  says nobody can operate and why;
- a write is refused (Origin first, then the CSRF value, then `no_operating_subject`) and nothing in the
  ledger changes; there is no login to try;
- an actor registered afterwards (`approval.tokens.register_actor`, what `factory permit actor-add` calls) is
  NOT used by the running console; a restart picks it up as the operating subject, and a human's operation
  (the kill switch stop and resume of Y06) is carried out as that actor with `via=console_open` in the audit;
  a registry that is loosened or corrupted afterwards makes every write fail closed while reads stay open;
- a registry that exists but is corrupt or not 0600 still stops the server from starting (exit 4 with its
  reason), and so does `--as` an unregistered, agent or service actor; `--require-login` does not exist.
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
READ_ONLY = "READ-ONLY"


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
    from mlops_factory.console.readmodels.scope import ROUTE_CLASSES

    out = ["/api/openapi.json"]
    for path in paths:
        if "{digest}" in path:
            out += [path.replace("{digest}", d) for d in world.candidates]
        elif "{" in path:
            # a route addressed by an id (`by_id`: Y18 six detail routes), with a real id of the fixture
            assert ROUTE_CLASSES[path] == "by_id", f"{path}: a templated route that is not addressed by an id"
            conn = sqlite3.connect(world.paths.control_db)
            try:
                job = conn.execute("SELECT job_id FROM jobs ORDER BY created_at LIMIT 1").fetchone()[0]
            finally:
                conn.close()
            ids = {
                "{case}": "anomaly_demo",
                "{release}": world.release_id,
                "{permit}": world.permits["fresh"],
                "{workflow}": "pipeline-anomaly_demo-0000000007-0000000007-000000007",
                "{run}": world.quick_run,
                "{experiment}": world.tracking_experiment,
                "{mlrun}": world.tracking_run,
                "{report}": world.reports[0],  # (Y33)
                "{request}": "req-y07-forecast",
                "{loop}": "exploop-req-y07-forecast-1",  # (Y34)
                "{job}": job,
            }
            for placeholder, value in ids.items():
                path = path.replace(placeholder, value)
            assert "{" not in path, path
            out.append(path)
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


STOP = "/api/operations/kill-switch/stop"
RESUME = "/api/operations/kill-switch/resume"


def audit_rows(paths: FactoryPaths) -> list[tuple[str, str, str | None, str | None]]:
    from mlops_factory.approval.audit import AuditTrail
    from mlops_factory.control.db import connect

    conn = connect(paths.control_db)
    try:
        return [(e.kind, e.outcome, e.actor_id, e.detail.get("via")) for e in AuditTrail(conn).entries()]
    finally:
        conn.close()


@pytest.mark.parametrize("state", ["missing", "empty"])
def test_a_console_without_actors_starts_shows_everything_and_operates_nothing(
    world: e2e.FixtureProject, state: str
) -> None:
    base_token = world.tokens["human"]  # a real, well-formed token: registered, then the registry emptied
    without_actors(world.paths, state)
    before = ledger_counts(world.paths)
    rows_before = audit_rows(world.paths)
    with console(world.root) as run, run.client() as c:
        # every read is open and 200
        paths = read_paths(c, world)
        assert len(paths) >= 20, paths
        for path in paths:
            r = c.get(path)
            assert r.status_code == 200, (path, r.status_code, r.text[:200])
            assert ("set-cookie" in r.headers) == (path == "/api/csrf"), path  # the CSRF value's own cookie
        me = c.get("/api/me").json()
        assert me["can_operate"] is False and me["read_only"] is True and me["role"] is None
        assert me["reason"] == "no_actor_registered" and me["remedies"] == ["factory permit actor-add"]
        # writes: the Origin check, then the CSRF value, then the missing subject; nothing changes
        body = {"request_id": "y11-nobody-0001", "reason": "nobody can operate"}
        assert c.post(STOP, json=body).status_code == 403
        assert c.post(STOP, json=body, headers={"Origin": "http://evil.example"}).status_code == 403
        assert c.post(STOP, json=body, headers={"Origin": run.base}).json()["error"] == "csrf_invalid"
        csrf = c.get("/api/csrf").json()["csrf"]
        r = c.post(STOP, json=body, headers={"Origin": run.base, "X-CSRF-Token": csrf})
        assert r.status_code == 403 and r.json()["error"] == "no_operating_subject"
        assert any("factory permit actor-add" in x for x in r.json()["reasons"])
        # there is no login, with a token that was registered before the registry was emptied or any other
        for token in (base_token, "fct_" + "Z" * 43):
            r = c.post(
                "/api/session", json={"token": token}, headers={"Origin": run.base, "X-CSRF-Token": csrf}
            )
            assert r.status_code in (403, 404, 405) and "set-cookie" not in r.headers
            assert token not in r.text
        assert flag_value(world.paths) in (None, "0")
    assert READ_ONLY in run.err and "factory permit actor-add" in run.err
    assert "no login" in run.err and "loopback only" in run.err
    for secret in world.tokens.values():
        assert secret not in run.out and secret not in run.err
    after = ledger_counts(world.paths)
    assert after["events"] == before["events"]  # no operation
    added = audit_rows(world.paths)[len(rows_before) :]
    assert added and {(k, o, a) for k, o, a, _ in added} <= {
        ("console_refused", "deny", None),
        ("console_audit_summary", "recorded", None),
    }, added


def test_an_actor_registered_after_the_start_is_used_only_after_a_restart(world: e2e.FixtureProject) -> None:
    without_actors(world.paths, "missing")
    rows_before = audit_rows(world.paths)
    with console(world.root) as run, run.client() as c:
        origin = {"Origin": run.base}
        assert c.get("/api/me").json()["can_operate"] is False
        # `factory permit actor-add` creates the registry (0600) while the console runs
        token = register_actor(world.paths, "late-admin", Role.factory_admin)
        assert registry_path(world.paths).stat().st_mode & 0o077 == 0
        me = c.get("/api/me").json()
        assert (
            me["can_operate"] is False and me["reason"] == "no_actor_registered"
        )  # resolved once, at the start
        csrf = c.get("/api/csrf").json()["csrf"]
        body = {"request_id": "y11-late-0001", "reason": "registered after the start"}
        r = c.post(STOP, json=body, headers={**origin, "X-CSRF-Token": csrf})
        assert r.status_code == 403 and r.json()["error"] == "no_operating_subject"
        assert flag_value(world.paths) in (None, "0")
    # a restart: the one human is the operating subject
    with console(world.root) as again, again.client() as c:
        origin = {"Origin": again.base}
        me = c.get("/api/me").json()
        assert (me["can_operate"], me["actor_id"], me["role"]) == (True, "late-admin", "factory_admin")
        csrf = c.get("/api/csrf").json()["csrf"]
        headers = {**origin, "X-CSRF-Token": csrf}
        # a human's operation (Y06) works as it did: the kill switch is set, then cleared
        stop = c.post(
            STOP, json={"request_id": "y11-late-0002", "reason": "after the restart"}, headers=headers
        )
        assert stop.status_code == 200 and stop.json()["outcome"] == "done", stop.text
        assert flag_value(world.paths) == "1"
        resume = c.post(
            RESUME,
            json={"request_id": "y11-late-0003", "reason": "checked after the restart"},
            headers=headers,
        )
        assert resume.status_code == 200 and resume.json()["outcome"] == "done", resume.text
        assert flag_value(world.paths) == "0"
    assert READ_ONLY in run.err and "operations run as late-admin (factory_admin)" in again.err
    for text in (run.err, run.out, again.err, again.out):
        assert token not in text
    done = [r for r in audit_rows(world.paths)[len(rows_before) :] if r[0] == "console_action"]
    assert [(o, a, via) for _, o, a, via in done] == [("allow", "late-admin", "console_open")] * 2


@pytest.mark.parametrize("how", ["loose", "corrupt"])
def test_a_registry_that_goes_bad_while_the_console_runs_fails_closed_and_reads_stay_open(
    world: e2e.FixtureProject, how: str
) -> None:
    without_actors(world.paths, "missing")
    register_actor(world.paths, "late-admin", Role.factory_admin)  # the one human: the operating subject
    with console(world.root) as run, run.client() as c:
        origin = {"Origin": run.base}
        assert c.get("/api/me").json()["actor_id"] == "late-admin"
        csrf = c.get("/api/csrf").json()["csrf"]
        reg = registry_path(world.paths)
        if how == "loose":
            os.chmod(reg, 0o644)
        else:
            reg.write_text("{ not json", encoding="utf-8")
        body = {"request_id": "y11-bad-0001", "reason": "registry went bad"}
        w = c.post(STOP, json=body, headers={**origin, "X-CSRF-Token": csrf})
        assert w.status_code == 503 and w.json()["error"] == "registry_unavailable", w.text
        assert flag_value(world.paths) in (None, "0")
        me = c.get("/api/me")
        assert me.status_code == 200 and me.json()["can_operate"] is False
        assert me.json()["reason"] == "registry_unavailable"
        assert c.get("/api/overview").status_code == 200  # reads stay open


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


@pytest.mark.parametrize(
    ("who", "code"),
    [("claude", "subject_not_human"), ("svc", "subject_not_human"), ("nobody", "subject_unknown")],
)
def test_as_an_actor_that_cannot_operate_stops_the_start(
    world: e2e.FixtureProject, who: str, code: str
) -> None:
    res = run_serve(world.root, "--as", who)
    assert res.returncode == 4, (res.stdout, res.stderr)
    assert f"reason={code}" in res.stderr and "Traceback" not in res.stderr
    assert "console listening" not in res.stderr
    for secret in world.tokens.values():
        assert secret not in res.stdout and secret not in res.stderr


def test_require_login_is_not_an_option_any_more(world: e2e.FixtureProject) -> None:
    res = run_serve(world.root, "--require-login")
    assert res.returncode == 2 and "console listening" not in res.stderr  # a usage error
    # while the project (three human actors, no `--as`) starts read-only, and `--as` chooses one
    with console(world.root) as run, run.client() as c:
        assert c.get("/api/me").json()["reason"] == "several_human_actors"
    assert READ_ONLY in run.err and "--as <actor-id>" in run.err
    with console(world.root, "--as", "operator") as chosen, chosen.client() as c:
        assert c.get("/api/me").json()["actor_id"] == "operator"
    assert "operations run as operator (model_operator)" in chosen.err


def test_no_ledger_still_stops_the_start_without_actors(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    res = run_serve(root)
    assert res.returncode == 4 and "reason=ledger_missing" in res.stderr, res.stderr
    assert not (root / ".factory").exists() or not (root / ".factory" / "control.db").exists()
