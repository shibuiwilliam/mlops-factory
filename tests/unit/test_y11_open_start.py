"""Y11-S2: the console starts for viewing when no actor is registered, and refuses what is suspect.

The default (reading open, ADR-0072) needs no actor: an actor registry that is missing, or present with
no actor in it, is a fresh environment, not a fault. Everything else about the registry is still checked
before anything listens: a registry that exists but cannot be parsed, has an unknown role or another shape,
is not mode 0600, is not a file or cannot be read is refused with its reason code (a sign of tampering
or a mistake, never passed over). `--require-login` still needs an actor (`no_actors`). The control ledger
is checked in every mode. After start the registry is read again on every use: an actor registered later
signs in without a restart, and a registry that becomes broken or loose fails closed (503) while reads
stay anonymous.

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


def login(client: TestClient, token: str) -> Any:
    return client.post("/api/session", json={"token": token}, headers=ORIGIN)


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
    assert checked.actors == 0
    os.unlink(registry_path(paths))
    checked, audit = preflight(paths.root)
    audit.close()
    assert checked.actors == 0


def test_the_empty_file_and_the_missing_file_are_told_apart_under_require_login(paths: FactoryPaths) -> None:
    missing = refused(paths.root, "no_actors", require_login=True)
    put_registry(paths, EMPTY)
    empty = refused(paths.root, "no_actors", require_login=True)
    assert missing.message != empty.message  # the operator is told whether the file exists
    assert "actor-add" in missing.message or "register" in missing.message
    # and with an actor the same flag starts
    register_actor(paths, "alice", Role.reviewer)
    started(paths.root, require_login=True).app.state.console.close()  # type: ignore[attr-defined]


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
@pytest.mark.parametrize("require_login", [False, True])
def test_a_broken_registry_is_refused_by_default_too(
    paths: FactoryPaths, content: str, require_login: bool
) -> None:
    put_registry(paths, content)
    refused(paths.root, "actor_registry_invalid", require_login=require_login)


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
    refused(paths.root, "actor_registry_permissions", require_login=True)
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
    refused(bare.root, "ledger_missing", require_login=True)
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


def test_without_an_actor_reads_are_anonymous_and_login_and_writes_are_closed(
    paths: FactoryPaths, clients: list[TestClient]
) -> None:
    client = started(paths.root)
    clients.append(client)
    me = client.get("/api/me")
    assert me.status_code == 200 and me.json()["authenticated"] is False and me.json()["read_only"] is True
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/openapi.json").status_code == 200
    # a well-formed token that nobody registered: 401, the answer of every wrong token (never 503, no cookie)
    wrong = login(client, "fct_" + "A" * 43)
    assert wrong.status_code == 401 and wrong.json()["error"] == "invalid_credentials"
    assert "set-cookie" not in wrong.headers
    # a populated console answers a wrong token with the same status and body (no way to tell it is empty)
    other = make_root(paths.root.parent / "withactor")
    register_actor(other, "alice", Role.reviewer)
    twin = started(other.root)
    clients.append(twin)
    again = login(twin, "fct_" + "A" * 43)
    assert (again.status_code, again.json(), again.headers.get("content-type")) == (
        wrong.status_code,
        wrong.json(),
        wrong.headers.get("content-type"),
    )
    # a write is the anonymous 401 with an Origin, and the Origin check's 403 without one
    assert client.post("/api/operations/kill-switch/stop", json={}, headers=ORIGIN).status_code == 401
    assert client.post("/api/operations/kill-switch/stop", json={}).status_code == 403
    assert client.delete("/api/session", headers=ORIGIN).status_code == 401
    assert client.get("/api/csrf").status_code == 401


def test_a_cookie_does_not_make_a_viewer_anyone_when_there_is_no_registry(
    paths: FactoryPaths, clients: list[TestClient]
) -> None:
    client = started(paths.root)
    clients.append(client)
    for cookie in (f"fct_console_{PORT}=nope", f"fct_console_{PORT}=" + "x" * 43):
        r = client.get("/api/me", headers={"Cookie": cookie})
        assert r.status_code == 200 and r.json()["authenticated"] is False


def test_an_actor_registered_after_the_start_signs_in_without_a_restart(
    paths: FactoryPaths, clients: list[TestClient]
) -> None:
    client = started(paths.root)
    clients.append(client)
    assert login(client, "fct_" + "B" * 43).status_code == 401
    token = register_actor(paths, "alice", Role.reviewer)  # `factory permit actor-add` does exactly this
    assert stat.S_IMODE(registry_path(paths).stat().st_mode) == 0o600
    ok = login(client, token)
    assert ok.status_code == 200 and ok.json()["actor_id"] == "alice" and ok.json()["authenticated"] is True
    assert client.get("/api/me").json()["authenticated"] is True
    assert client.get("/api/csrf").status_code == 200
    # the console started without one: signing in did not change that actors_at_start is a start fact
    assert client.app.state.console.actors_at_start == 0  # type: ignore[attr-defined]
    # a wrong token is still 401 once the registry exists
    client.cookies.clear()
    assert login(client, "fct_" + "B" * 43).status_code == 401


def test_an_empty_registry_that_gains_an_actor_signs_in_too(
    paths: FactoryPaths, clients: list[TestClient]
) -> None:
    put_registry(paths, EMPTY)
    client = started(paths.root)
    clients.append(client)
    assert login(client, "fct_" + "C" * 43).status_code == 401
    token = register_actor(paths, "bob", Role.reviewer)
    assert login(client, token).status_code == 200


@pytest.mark.parametrize("how", ["loose", "broken", "other_shape", "directory"])
def test_a_registry_that_goes_bad_after_the_start_fails_closed_and_reads_stay_open(
    paths: FactoryPaths, clients: list[TestClient], how: str
) -> None:
    client = started(paths.root)  # no registry at the start
    clients.append(client)
    reg = registry_path(paths)
    token = register_actor(paths, "alice", Role.reviewer)  # a good registry appears ...
    if how == "loose":
        os.chmod(reg, 0o644)  # ... then loosens (valid JSON, wrong mode)
    elif how == "broken":
        reg.write_text("{ not json", encoding="utf-8")
    elif how == "other_shape":
        reg.write_text('{"actors": []}', encoding="utf-8")
    else:
        reg.unlink()
        reg.mkdir()
    r = login(client, token)
    assert r.status_code == 503 and r.json()["error"] == "registry_unavailable", how
    assert "set-cookie" not in r.headers
    # a wrong token is not told apart from the right one while nobody can be authenticated
    assert login(client, "fct_" + "D" * 43).status_code == 503
    # reads are the anonymous viewer's, and a write is refused
    me = client.get("/api/me")
    assert me.status_code == 200 and me.json()["authenticated"] is False
    assert client.post("/api/operations/kill-switch/stop", json={}, headers=ORIGIN).status_code == 401


def test_a_loose_registry_never_authenticates_anyone_at_runtime(paths: FactoryPaths) -> None:
    """The mode is checked on every read of the registry, not only at the start (a file that appears or
    loosens later is as suspect as one found at the start)."""
    client = started(paths.root)
    try:
        runtime = client.app.state.console  # type: ignore[attr-defined]
        assert runtime.identify("fct_nobody") is None  # no file: nobody, and no error
        token = register_actor(paths, "alice", Role.reviewer)
        assert runtime.identify(token) is not None
        os.chmod(registry_path(paths), 0o640)
        with pytest.raises(RegistryUnavailable):
            runtime.identify(token)
        os.chmod(registry_path(paths), 0o600)
        assert runtime.identify(token) is not None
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


def test_serve_starts_without_an_actor_and_says_that_it_is_viewing_only(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    res = serve(monkeypatch, paths.root)
    assert res.exit_code == 0, res.output
    assert "no actor is registered: viewing only" in res.output
    assert "factory permit actor-add" in res.output
    assert "reading is open" in res.output and "loopback only" in res.output
    # an empty registry says the same
    put_registry(paths, EMPTY)
    again = serve(monkeypatch, paths.root)
    assert again.exit_code == 0 and "no actor is registered: viewing only" in again.output


def test_serve_with_an_actor_prints_the_usual_line_only(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    register_actor(paths, "alice", Role.reviewer)
    res = serve(monkeypatch, paths.root)
    assert res.exit_code == 0, res.output
    assert "no actor is registered" not in res.output and "actor-add" not in res.output
    assert "reading is open without a login; writes need the actor-token login" in res.output


def test_serve_with_require_login_and_no_actor_still_exits_4_with_no_actors(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    res = serve(monkeypatch, paths.root, "--require-login")
    assert res.exit_code == EXIT_STARTUP and "reason=no_actors" in res.output
    put_registry(paths, EMPTY)
    res = serve(monkeypatch, paths.root, "--require-login")
    assert res.exit_code == EXIT_STARTUP and "reason=no_actors" in res.output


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
    for flags in ((), ("--require-login",)):
        res = serve(monkeypatch, bare.root, *flags)
        assert res.exit_code == EXIT_STARTUP, flags
        assert "reason=ledger_missing" in res.output or "reason=no_actors" in res.output
    res = serve(monkeypatch, bare.root)
    assert "reason=ledger_missing" in res.output  # by default the missing ledger is the reason


def test_the_startup_line_helper_is_not_the_only_signal(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stub app that does not say how many actors it started with gets the usual line (no false alarm)."""
    import uvicorn

    class _Server:
        def __init__(self, config: Any) -> None:
            pass

        def run(self, sockets: Any = None) -> None:
            return None

    class _App:
        class state:
            class console:
                @staticmethod
                def close() -> None:
                    return None

    monkeypatch.setattr(console_cli, "create_app", lambda root, **kw: _App)
    monkeypatch.setattr(uvicorn, "Server", _Server)
    monkeypatch.setattr(uvicorn, "Config", lambda *a, **k: None)
    res = CliRunner().invoke(console_app, ["serve", "--port", "18311"])
    assert res.exit_code == 0 and "no actor is registered" not in res.output
