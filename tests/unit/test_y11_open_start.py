"""Y11-S2 under the no-login contract (Y20, ADR-0073): the console starts for viewing when no actor is
registered, and refuses what is suspect.

The default needs no actor: an actor registry that is missing, or present with no actor in it, is a fresh
environment, not a fault. The console starts READ-ONLY (it has no operating subject) and says what to do:
`factory permit actor-add`, then restart (the subject is resolved once, at the start). Everything else about
the registry is still checked before anything listens. A registry that exists but cannot be parsed, has an
unknown role or another shape, is not mode 0600, is not a file or cannot be read is refused with its reason
code (a sign of tampering or a mistake, never passed over). The control ledger is checked in every case.
After the start the registry is read again at every write: a registry that becomes broken or loose fails
closed (503) while reads stay open.

Temporary project roots only (never the real `.factory/`).
"""

from __future__ import annotations

import json
import os
import stat
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient
from typer.testing import CliRunner

from mlops_factory.approval.tokens import register_actor, registry_path
from mlops_factory.console import cli as console_cli
from mlops_factory.console.app import ConsoleStartupError, create_app, preflight
from mlops_factory.console.auth import RegistryUnavailable
from mlops_factory.console.cli import EXIT_STARTUP, console_app
from mlops_factory.contracts.base import Role
from mlops_factory.control.db import connect, migrate
from mlops_factory.paths import FactoryPaths

PORT = 8300
BASE = f"http://127.0.0.1:{PORT}"
ORIGIN = {"Origin": BASE}
CSRF_COOKIE = f"fct_csrf_{PORT}"
STOP = "/api/operations/kill-switch/stop"
EMPTY = json.dumps({"schema_version": "factory.approval.actors/v1", "actors": {}})


def make_root(root: Path, *, ledger: bool = True) -> FactoryPaths:
    """A project with a migrated ledger and NO actor registry."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    paths = FactoryPaths(root)
    if ledger:
        conn = connect(paths.control_db)
        migrate(conn)
        conn.close()
    return paths


@pytest.fixture
def paths(tmp_path: Path) -> FactoryPaths:
    return make_root(tmp_path / "proj")


def put_registry(paths: FactoryPaths, text: str, mode: int = 0o600) -> Path:
    reg = registry_path(paths)
    reg.parent.mkdir(parents=True, exist_ok=True)
    reg.write_text(text, encoding="utf-8")
    os.chmod(reg, mode)
    return reg


def refused(root: Path, code: str, **kw: Any) -> ConsoleStartupError:
    with pytest.raises(ConsoleStartupError) as err:
        create_app(root, **kw)
    assert err.value.code == code, err.value
    assert err.value.message and "fct_" not in str(err.value)
    return err.value


def started(root: Path, **kw: Any) -> TestClient:
    app = create_app(root, port=PORT, **kw)
    return TestClient(app, base_url=BASE, raise_server_exceptions=False)


def write_headers(client: TestClient) -> dict[str, str]:
    """Origin and the CSRF value as the frontend sends them (the cookie stays in the client's jar)."""
    return {**ORIGIN, "X-CSRF-Token": client.get("/api/csrf").json()["csrf"]}


@pytest.fixture
def clients() -> Iterator[list[TestClient]]:
    made: list[TestClient] = []
    yield made
    for c in made:
        c.app.state.console.close()  # type: ignore[attr-defined]


# ----------------------------------------------------------------------------- allowed: none, or empty


def test_no_registry_and_an_empty_registry_start_by_default(
    paths: FactoryPaths, clients: list[TestClient]
) -> None:
    assert not registry_path(paths).exists()
    clients.append(started(paths.root))  # no file
    put_registry(paths, EMPTY)
    clients.append(started(paths.root))  # a file with no actor (a different state from "no file")
    # the checks report which of the two it was
    checked, audit = preflight(paths.root)
    audit.close()
    assert checked.actors == 0 and checked.subject is None and checked.subject_reason == "no_actor_registered"
    os.unlink(registry_path(paths))
    checked, audit = preflight(paths.root)
    audit.close()
    assert checked.actors == 0 and checked.subject is None and checked.subject_reason == "no_actor_registered"


def test_one_registered_human_is_the_subject_and_there_is_no_require_login(paths: FactoryPaths) -> None:
    register_actor(paths, "alice", Role.reviewer)
    checked, audit = preflight(paths.root)
    audit.close()
    assert checked.actors == 1 and checked.subject is not None and checked.subject.actor_id == "alice"
    with pytest.raises(TypeError):
        create_app(paths.root, require_login=True)  # type: ignore[call-arg]  # the option is gone


def test_a_zero_byte_registry_is_not_empty_it_is_broken(paths: FactoryPaths) -> None:
    """Only a well-formed registry with no actor is `empty`; a file that is not JSON is a suspect file."""
    put_registry(paths, "")
    refused(paths.root, "actor_registry_invalid")


# ----------------------------------------------------------------------------- what is still refused


@pytest.mark.parametrize(
    "content",
    [
        "{ not json",
        "",
        "[]",
        "null",
        '"a string"',
        '{"actors": []}',
        '{"actors": "x"}',
        '{"actors": {"a": 5}}',
        '{"actors": {"a": null}}',
        '{"actors": {"a": {"role": "reviewer"}}}',
        '{"actors": {"a": {"role": "reviewer", "sha256": 7}}}',
        '{"actors": {"a": {"role": "wizard", "sha256": "00"}}}',
        '{"schema_version": "x"}',
    ],
)
def test_a_broken_registry_is_refused(paths: FactoryPaths, content: str) -> None:
    put_registry(paths, content)
    refused(paths.root, "actor_registry_invalid")
    refused(paths.root, "actor_registry_invalid", operate_as="alice")  # `--as` does not get past it


@pytest.mark.parametrize("mode", [0o644, 0o640, 0o604, 0o660, 0o666, 0o700 | 0o007])
@pytest.mark.parametrize("empty", [True, False])
def test_a_loose_registry_is_refused_even_when_it_has_no_actor(
    paths: FactoryPaths, mode: int, empty: bool
) -> None:
    if empty:
        put_registry(paths, EMPTY, mode)
    else:
        register_actor(paths, "alice", Role.reviewer)
        os.chmod(registry_path(paths), mode)
    refused(paths.root, "actor_registry_permissions")
    refused(paths.root, "actor_registry_permissions", operate_as="alice")
    os.chmod(registry_path(paths), 0o600)  # and the same file at 0600 starts (nothing else changed)
    create_app(paths.root).state.console.close()


def test_a_registry_that_is_not_a_file_is_refused(paths: FactoryPaths) -> None:
    reg = registry_path(paths)
    reg.mkdir(parents=True)  # a directory where the file belongs
    refused(paths.root, "actor_registry_invalid")
    reg.rmdir()
    reg.symlink_to(paths.root / "nowhere.json")  # a dangling link is not "no file" either
    refused(paths.root, "actor_registry_invalid")


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")
def test_a_registry_that_cannot_be_read_is_refused(paths: FactoryPaths) -> None:
    reg = put_registry(paths, EMPTY, 0o000)
    assert stat.S_IMODE(reg.stat().st_mode) == 0
    try:
        refused(paths.root, "actor_registry_invalid")
    finally:
        os.chmod(reg, 0o600)


def test_a_missing_ledger_is_refused_in_every_mode(tmp_path: Path) -> None:
    bare = make_root(tmp_path / "noledger", ledger=False)
    refused(bare.root, "ledger_missing")  # default, no actors: the ledger decides
    register_actor(bare, "alice", Role.reviewer)
    refused(bare.root, "ledger_missing")
    refused(bare.root, "ledger_missing", operate_as="alice")
    assert not bare.control_db.exists()  # not created behind the operator's back


def test_an_unreadable_ledger_is_refused_without_actors(tmp_path: Path) -> None:
    broken = make_root(tmp_path / "badledger", ledger=False)
    broken.control_db.parent.mkdir(parents=True, exist_ok=True)
    broken.control_db.write_bytes(b"this is not a sqlite database" * 100)
    with pytest.raises(ConsoleStartupError) as info:
        create_app(broken.root)
    assert info.value.code in ("ledger_unavailable", "ledger_invalid")


def test_no_project_root_is_refused(tmp_path: Path) -> None:
    bare = tmp_path / "not-a-project"
    bare.mkdir()
    refused(bare, "no_project_root")


# ----------------------------------------------------------------------------- what the viewing console does


def test_without_an_actor_the_console_reads_and_says_why_it_cannot_operate(
    paths: FactoryPaths, clients: list[TestClient]
) -> None:
    client = started(paths.root)
    clients.append(client)
    me = client.get("/api/me").json()
    assert me["can_operate"] is False and me["read_only"] is True and me["actor_id"] is None
    assert me["reason"] == "no_actor_registered" and me["remedies"] == ["factory permit actor-add"]
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/openapi.json").status_code == 200
    # a write: the Origin check first, the CSRF value next, then the subject (there is none: a coded 403)
    assert client.post(STOP, json={}).status_code == 403
    assert client.post(STOP, json={}, headers=ORIGIN).json()["error"] == "csrf_invalid"
    refused_write = client.post(STOP, json={}, headers=write_headers(client))
    assert refused_write.status_code == 403 and refused_write.json()["error"] == "no_operating_subject"
    assert any("factory permit actor-add" in r for r in refused_write.json()["reasons"])
    # there is no login to try, and `--as` has nobody to name
    assert client.post("/api/session", json={"token": "fct_" + "A" * 43}, headers=ORIGIN).status_code == 403
    gone = client.post("/api/session", json={}, headers=write_headers(client))
    assert gone.status_code == 403 and gone.json()["error"] == "no_operating_subject"  # nothing is a login
    refused(paths.root, "subject_unknown", operate_as="alice")


def test_a_cookie_or_token_does_not_make_anyone_the_subject_when_there_is_no_registry(
    paths: FactoryPaths, clients: list[TestClient]
) -> None:
    client = started(paths.root)
    clients.append(client)
    for headers in (
        {"Cookie": f"{CSRF_COOKIE}=nope"},
        {"Cookie": f"fct_console_{PORT}=" + "x" * 43},
        {"Authorization": "Bearer fct_" + "x" * 43},
    ):
        r = client.get("/api/me", headers=headers)
        assert r.status_code == 200 and r.json()["can_operate"] is False and r.json()["actor_id"] is None


def test_an_actor_registered_after_the_start_is_not_the_subject_until_a_restart(
    paths: FactoryPaths, clients: list[TestClient]
) -> None:
    """The subject is resolved ONCE, at the start (ADR-0073): the registry is checked again at every write,
    but only to confirm the subject, never to pick one. So a console that started without an actor stays
    read-only after `factory permit actor-add`, and says so; a restart picks the actor up."""
    client = started(paths.root)
    clients.append(client)
    register_actor(paths, "alice", Role.model_operator)  # `factory permit actor-add` does exactly this
    assert stat.S_IMODE(registry_path(paths).stat().st_mode) == 0o600
    me = client.get("/api/me").json()
    assert me["can_operate"] is False and me["reason"] == "no_actor_registered"
    r = client.post(STOP, json={}, headers=write_headers(client))
    assert r.status_code == 403 and r.json()["error"] == "no_operating_subject"
    assert client.app.state.console.actors_at_start == 0  # type: ignore[attr-defined]
    restarted = started(paths.root)
    clients.append(restarted)
    me = restarted.get("/api/me").json()
    assert me["can_operate"] is True and me["actor_id"] == "alice" and me["role"] == "model_operator"


@pytest.mark.parametrize("how", ["loose", "broken", "other_shape", "directory"])
def test_a_registry_that_goes_bad_after_the_start_fails_closed_for_writes_and_reads_stay_open(
    paths: FactoryPaths, clients: list[TestClient], how: str
) -> None:
    register_actor(paths, "alice", Role.model_operator)
    client = started(paths.root)  # a good registry at the start: alice is the subject
    clients.append(client)
    headers = write_headers(client)
    reg = registry_path(paths)
    assert client.get("/api/me").json()["actor_id"] == "alice"
    if how == "loose":
        os.chmod(reg, 0o644)  # valid JSON, wrong mode
    elif how == "broken":
        reg.write_text("{ not json", encoding="utf-8")
    elif how == "other_shape":
        reg.write_text('{"actors": []}', encoding="utf-8")
    else:
        reg.unlink()
        reg.mkdir()
    r = client.post(STOP, json={}, headers=headers)
    assert r.status_code == 503 and r.json()["error"] == "registry_unavailable", how
    assert "set-cookie" not in r.headers
    # reads go on, and say that nobody can operate for now
    me = client.get("/api/me")
    assert me.status_code == 200 and me.json()["can_operate"] is False
    assert me.json()["reason"] == "registry_unavailable"
    assert client.get("/api/overview").status_code in (200, 503)  # (the read model, not the registry)


def test_a_loose_registry_never_confirms_the_subject_at_runtime(paths: FactoryPaths) -> None:
    """The mode is checked on every read of the registry, not only at the start (a file that appears or
    loosens later is as suspect as one found at the start)."""
    register_actor(paths, "alice", Role.reviewer)
    client = started(paths.root)
    try:
        runtime = client.app.state.console  # type: ignore[attr-defined]
        subject, why = runtime.operating()
        assert subject is not None and subject.actor_id == "alice" and why is None
        os.chmod(registry_path(paths), 0o640)
        with pytest.raises(RegistryUnavailable):
            runtime.operating()
        os.chmod(registry_path(paths), 0o600)
        assert runtime.operating()[0] is not None
        register_actor(paths, "alice", Role.reviewer)  # a rotated token: the subject is no longer confirmed
        assert runtime.operating() == (None, "subject_changed")
    finally:
        client.app.state.console.close()  # type: ignore[attr-defined]


# ----------------------------------------------------------------------------- the command line


def serve(monkeypatch: pytest.MonkeyPatch, root: Path, *flags: str) -> Any:
    import socket

    import uvicorn

    class _Server:
        def __init__(self, config: Any) -> None:
            pass

        def run(self, sockets: Any = None) -> None:
            return None

    monkeypatch.setattr(uvicorn, "Server", _Server)
    monkeypatch.setattr(uvicorn, "Config", lambda *a, **k: None)
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(root))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    return CliRunner().invoke(console_app, ["serve", "--port", str(port), *flags])


def test_serve_starts_without_an_actor_and_says_that_it_is_read_only(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    res = serve(monkeypatch, paths.root)
    assert res.exit_code == 0, res.output
    assert "READ-ONLY" in res.output and "no_actor_registered" in res.output
    assert "factory permit actor-add" in res.output
    assert "no login" in res.output and "loopback only" in res.output
    # an empty registry says the same
    put_registry(paths, EMPTY)
    again = serve(monkeypatch, paths.root)
    assert again.exit_code == 0 and "READ-ONLY" in again.output


def test_serve_with_one_human_actor_says_who_the_operations_run_as(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    register_actor(paths, "alice", Role.reviewer)
    res = serve(monkeypatch, paths.root)
    assert res.exit_code == 0, res.output
    assert "READ-ONLY" not in res.output and "actor-add" not in res.output
    assert "operations run as alice (reviewer)" in res.output and "no login" in res.output
    # `--as` names one of several
    register_actor(paths, "olga", Role.model_operator)
    both = serve(monkeypatch, paths.root)
    assert "READ-ONLY" in both.output and "several_human_actors" in both.output
    chosen = serve(monkeypatch, paths.root, "--as", "olga")
    assert chosen.exit_code == 0 and "operations run as olga (model_operator)" in chosen.output
    nope = serve(monkeypatch, paths.root, "--as", "nobody")
    assert nope.exit_code == EXIT_STARTUP and "reason=subject_unknown" in nope.output


def test_serve_has_no_require_login_option(paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch) -> None:
    res = serve(monkeypatch, paths.root, "--require-login")
    assert res.exit_code == 2  # a usage error: there is no login to require


@pytest.mark.parametrize(
    ("content", "mode", "code"),
    [("{ not json", 0o600, "actor_registry_invalid"), (EMPTY, 0o644, "actor_registry_permissions")],
)
def test_serve_refuses_a_suspect_registry_by_default(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch, content: str, mode: int, code: str
) -> None:
    put_registry(paths, content, mode)
    res = serve(monkeypatch, paths.root)
    assert res.exit_code == EXIT_STARTUP and f"reason={code}" in res.output


def test_serve_without_a_ledger_exits_4_in_every_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bare = make_root(tmp_path / "noledger", ledger=False)
    register_actor(bare, "alice", Role.reviewer)
    for flags in ((), ("--as", "alice")):
        res = serve(monkeypatch, bare.root, *flags)
        assert res.exit_code == EXIT_STARTUP, flags
        assert "reason=ledger_missing" in res.output


def test_the_startup_line_helper_is_not_the_only_signal(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stub app that names no subject and no reason is read-only without a reason (no crash)."""
    import uvicorn

    class _Server:
        def __init__(self, config: Any) -> None:
            pass

        def run(self, sockets: Any = None) -> None:
            return None

    class _App:
        class state:
            class console:
                subject = None
                subject_reason = None

                @staticmethod
                def close() -> None:
                    return None

    monkeypatch.setattr(console_cli, "create_app", lambda root, **kw: _App)
    monkeypatch.setattr(uvicorn, "Server", _Server)
    monkeypatch.setattr(uvicorn, "Config", lambda *a, **k: None)
    res = CliRunner().invoke(console_app, ["serve", "--port", "18311"])
    assert res.exit_code == 0 and "READ-ONLY" in res.output
