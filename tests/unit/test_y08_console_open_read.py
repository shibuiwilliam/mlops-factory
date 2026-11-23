"""Y08-S2 / Y08-S3 (guard level): reads need no session, writes need everything they needed before.

S2: without a session POST/PUT/PATCH/DELETE are 401 (and never reach a route); the agent's token is 403
`read_only_role`; a missing Origin, a cross origin and a missing or wrong CSRF value are refused; the
anonymous viewer is never an actor of the approval audit (a refusal of a real session is recorded under
its own actor, an anonymous read or refused write is not recorded under any actor).
S3: a Host that is not this console's loopback address is a 403 for reads too (checked before anything
else), no `Access-Control-*` header is ever sent, the console still binds a loopback address only, and
`--require-login` restores the default deny (a read is 401 too).

Every refusal has a positive twin that succeeds, so removing a check turns a test red. Temporary project
roots and a throwaway actor registry (the existing tokens module) are used: never the real `.factory/`.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pytest
from fastapi import APIRouter, Depends, Response
from starlette.testclient import TestClient
from typer.testing import CliRunner

from mlops_factory.approval.audit import AuditTrail
from mlops_factory.approval.tokens import register_actor
from mlops_factory.console import cli as console_cli
from mlops_factory.console.app import ConsoleStartupError, create_app
from mlops_factory.console.auth import ANONYMOUS_ACTOR_ID, Session, cookie_name
from mlops_factory.console.cli import EXIT_STARTUP, EXIT_USAGE, console_app
from mlops_factory.console.schemas import ConsoleResponse
from mlops_factory.console.security import (
    SECURITY_HEADERS,
    current_session,
    current_viewer,
    require_human,
)
from mlops_factory.contracts.base import Role
from mlops_factory.control.db import connect, migrate
from mlops_factory.paths import FactoryPaths

PORT = 8300
BASE = f"http://127.0.0.1:{PORT}"
ORIGIN = {"Origin": BASE}
COOKIE = cookie_name(PORT)
WRITE_METHODS = ("POST", "PUT", "PATCH", "DELETE")


class ProbeOut(ConsoleResponse):
    done: bool
    who: Literal["anonymous:True:True", "alice", "claude", "serving", "(anonymous)"] | None = None


@dataclass
class Project:
    root: Path
    paths: FactoryPaths
    tokens: dict[str, str]
    calls: list[str]  # actors whose write reached the route


@pytest.fixture
def project(tmp_path: Path) -> Project:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    paths = FactoryPaths(root)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    tokens = {
        "human": register_actor(paths, "alice", Role.reviewer),
        "agent": register_actor(paths, "claude", Role.agent),
        "service": register_actor(paths, "serving", Role.service),
    }
    return Project(root, paths, tokens, [])


def probe_router(calls: list[str]) -> APIRouter:
    router = APIRouter(prefix="/api/probe")

    @router.post("/write", response_model=ProbeOut)
    def write(actor: Any = Depends(require_human)) -> ProbeOut:
        calls.append(actor.actor_id)
        return ProbeOut(done=True, who=actor.actor_id)

    @router.get("/viewer", response_model=ProbeOut)
    def viewer(sess: Session = Depends(current_viewer)) -> ProbeOut:
        if sess.anonymous:
            assert sess.read_only
            return ProbeOut(done=True, who="anonymous:True:True")
        return ProbeOut(done=True, who=sess.actor_id)  # type: ignore[arg-type]

    @router.get("/strict", response_model=ProbeOut)
    def strict(sess: Session = Depends(current_session)) -> ProbeOut:
        return ProbeOut(done=True, who=sess.actor_id)  # type: ignore[arg-type]

    @router.get("/bare", response_model=ProbeOut)
    def bare() -> ProbeOut:  # a GET route that forgot every dependency: reads are open by design
        return ProbeOut(done=True)

    @router.get("/cors", response_model=ProbeOut)
    def cors(response: Response) -> ProbeOut:
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["access-control-allow-credentials"] = "true"
        return ProbeOut(done=True)

    return router


def build(project: Project, **kw: Any) -> Iterator[TestClient]:
    app = create_app(
        project.root,
        port=PORT,
        routers=[probe_router(project.calls)],
        now=lambda: datetime(2026, 11, 23, tzinfo=UTC),
        **kw,
    )

    def nodep_write() -> ProbeOut:
        project.calls.append("nodep")
        return ProbeOut(done=True)

    # routes `create_app` would refuse (a write without require_human) are added after the build, so the
    # guard alone protects them
    for method in WRITE_METHODS:
        app.add_api_route(
            "/api/probe/unguarded",
            nodep_write,
            methods=[method],
            response_model=ProbeOut,
            operation_id=f"nodep_{method}",
        )
    with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture
def client(project: Project) -> Iterator[TestClient]:
    yield from build(project)


@pytest.fixture
def strict_client(project: Project) -> Iterator[TestClient]:
    yield from build(project, require_login=True)


def login(client: TestClient, token: str) -> Any:
    return client.post("/api/session", json={"token": token}, headers=ORIGIN)


def csrf_headers(client: TestClient) -> dict[str, str]:
    r = client.get("/api/csrf")
    assert r.status_code == 200, r.text
    return {**ORIGIN, "X-CSRF-Token": r.json()["csrf"]}


def audit_entries(project: Project, kind: str | None = None) -> list[Any]:
    conn = connect(project.paths.control_db)
    try:
        return AuditTrail(conn).entries(kind=kind)
    finally:
        conn.close()


def error_code(r: Any) -> str:
    assert r.headers["content-type"].startswith("application/json")
    return str(r.json()["error"])


# ============================================================================== reads without a session


def test_an_anonymous_viewer_reads_get_and_head_without_a_session(
    client: TestClient, project: Project
) -> None:
    for path in ("/api/health", "/api/me", "/api/openapi.json", "/api/probe/viewer", "/api/probe/bare"):
        r = client.get(path)
        assert r.status_code == 200, (path, r.status_code, r.text[:200])
        assert "set-cookie" not in r.headers, path  # a read never starts a session
    assert client.head("/api/health").status_code == 200
    # a path that does not exist is a 404 now, not a 401: the read is no longer refused for want of a session
    assert client.get("/api/unknown").status_code == 404
    assert not client.cookies
    runtime = client.app.state.console  # type: ignore[attr-defined]
    assert runtime.sessions.count() == 0  # the anonymous viewer is never stored
    # the anonymous viewer: a fixed, read-only identity that says so
    me = client.get("/api/me").json()
    assert me["authenticated"] is False and me["read_only"] is True and me["expires_in_s"] == 0
    assert client.get("/api/probe/viewer").json()["who"] == "anonymous:True:True"
    # HEAD answers as it does for a signed-in actor (the route table decides, not the session)
    anon_head = client.head("/api/probe/viewer").status_code
    login(client, project.tokens["human"])
    assert client.head("/api/probe/viewer").status_code == anon_head


def test_a_route_that_needs_a_real_session_still_refuses_the_viewer(client: TestClient) -> None:
    """`current_session` is the strict dependency: an anonymous viewer is no session."""
    r = client.get("/api/probe/strict")
    assert r.status_code == 401 and error_code(r) == "not_authenticated"
    r = client.get("/api/csrf")
    assert r.status_code == 401 and error_code(r) == "not_authenticated"
    assert set(r.json()) == {"error", "reasons"}  # no CSRF value is handed to a viewer


def test_csrf_and_logout_belong_to_a_real_session_only(client: TestClient, project: Project) -> None:
    assert client.get("/api/csrf").status_code == 401
    assert client.delete("/api/session", headers=ORIGIN).status_code == 401
    assert login(client, project.tokens["human"]).status_code == 200
    r = client.get("/api/csrf")
    assert r.status_code == 200 and r.json()["header"] == "X-CSRF-Token"
    assert client.get("/api/probe/strict").json()["who"] == "alice"
    me = client.get("/api/me").json()
    assert me["authenticated"] is True and me["actor_id"] == "alice" and me["read_only"] is False
    assert client.delete("/api/session", headers=csrf_headers(client)).status_code == 200
    assert client.get("/api/csrf").status_code == 401  # signed out: a viewer again
    assert client.get("/api/me").json()["authenticated"] is False


def test_me_differs_between_the_viewer_and_a_session_and_the_agent_is_not_a_human(
    client: TestClient, project: Project
) -> None:
    anon = client.get("/api/me").json()
    assert set(anon) == {"actor_id", "role", "read_only", "expires_in_s", "authenticated"}
    assert anon["authenticated"] is False and anon["actor_id"] == "(anonymous)"
    assert anon["role"] is None  # a viewer has no role: a client that ignores `authenticated` sees none
    assert login(client, project.tokens["agent"]).status_code == 200
    agent = client.get("/api/me").json()
    assert agent["authenticated"] is True and agent["actor_id"] == "claude" and agent["read_only"] is True
    assert agent["role"] == "agent"  # a real session keeps its role
    assert agent["actor_id"] != anon["actor_id"]


def test_a_forged_malformed_or_stale_cookie_reads_as_the_viewer(client: TestClient, project: Project) -> None:
    for cookie in (f"{COOKIE}=" + "A" * 43, f"{COOKIE}=", f"{COOKIE}={'B' * 5000}", "garbage", "a=b; ;;"):
        client.cookies.clear()
        r = client.get("/api/me", headers={"Cookie": cookie})
        assert r.status_code == 200 and r.json()["authenticated"] is False, cookie
        # ... and that cookie is still no way to write
        w = client.post("/api/probe/write", headers={**ORIGIN, "Cookie": cookie, "X-CSRF-Token": "x"})
        assert w.status_code == 401 and error_code(w) == "not_authenticated", cookie
    assert project.calls == []


def test_a_revoked_session_reads_as_the_viewer_and_cannot_write(client: TestClient, project: Project) -> None:
    assert login(client, project.tokens["human"]).status_code == 200
    headers = csrf_headers(client)
    assert client.get("/api/me").json()["authenticated"] is True
    register_actor(project.paths, "alice", Role.reviewer)  # rotate: the old session is revoked
    assert client.get("/api/me").json()["authenticated"] is False  # a read is not refused ...
    runtime = client.app.state.console  # type: ignore[attr-defined]
    assert runtime.sessions.count() == 0  # ... but the revoked session is ended
    r = client.post("/api/probe/write", headers=headers)  # ... and it never writes
    assert r.status_code == 401
    assert project.calls == []


def test_an_unreadable_actor_registry_does_not_turn_a_viewer_into_anyone(
    client: TestClient, project: Project
) -> None:
    assert login(client, project.tokens["human"]).status_code == 200
    headers = csrf_headers(client)
    registry = project.root / ".factory" / "operator" / "tokens" / "actors.json"
    registry.write_text("[]", encoding="utf-8")  # another shape: nobody can be authenticated
    r = client.get("/api/me")
    assert r.status_code == 200 and r.json()["authenticated"] is False
    w = client.post("/api/probe/write", headers=headers)
    assert w.status_code == 503 and error_code(w) == "registry_unavailable"  # a write fails closed
    assert project.calls == []


def test_the_viewers_id_is_not_an_actor_id_and_no_actor_can_sign_in_under_it(
    client: TestClient, project: Project
) -> None:
    """The actor registry has no rule for actor ids (any string registers), so the viewer's id cannot be made
    unregistrable. Instead it is not an identifier of the kind people register (and the registry's own sample
    ids), and the console refuses to sign anyone in under it: no real session has it."""
    import re

    assert not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@-]*", ANONYMOUS_ACTOR_ID)
    assert ANONYMOUS_ACTOR_ID not in {"alice", "claude", "serving", "operator", "svc"}
    token = register_actor(project.paths, ANONYMOUS_ACTOR_ID, Role.reviewer)  # registers: nothing stops it
    r = login(client, token)
    assert r.status_code == 401 and error_code(r) == "invalid_credentials"
    assert "set-cookie" not in r.headers
    me = client.get("/api/me").json()
    assert me["authenticated"] is False and me["role"] is None
    w = client.post("/api/probe/write", headers={**ORIGIN, "X-CSRF-Token": "x"})
    assert w.status_code == 401
    assert project.calls == []
    assert ANONYMOUS_ACTOR_ID not in [e.actor_id for e in audit_entries(project)]
    # a real human of the same registry still signs in
    assert login(client, project.tokens["human"]).status_code == 200


# ============================================================================== S2: writes are unchanged


@pytest.mark.parametrize("method", WRITE_METHODS)
@pytest.mark.parametrize(
    "path", ["/api/probe/write", "/api/probe/unguarded", "/api/probe/nowhere", "/api/me"]
)
def test_a_write_without_a_session_is_401_and_reaches_nothing(
    client: TestClient, project: Project, method: str, path: str
) -> None:
    r = client.request(method, path, headers=ORIGIN)
    assert r.status_code == 401 and error_code(r) == "not_authenticated", (method, path)
    # an invented CSRF value does not stand in for a session
    r = client.request(method, path, headers={**ORIGIN, "X-CSRF-Token": "anything"})
    assert r.status_code == 401, (method, path)
    assert project.calls == []


@pytest.mark.parametrize("method", WRITE_METHODS)
def test_a_write_without_origin_or_from_another_origin_is_refused_before_the_session(
    client: TestClient, project: Project, method: str
) -> None:
    r = client.request(method, "/api/probe/write")
    assert r.status_code == 403 and error_code(r) == "origin_required"
    r = client.request(method, "/api/probe/write", headers={"Origin": "http://evil.example"})
    assert r.status_code == 403 and error_code(r) == "cross_origin"
    r = client.request(method, "/api/probe/write", headers={"Origin": "null"})
    assert r.status_code == 403 and error_code(r) == "cross_origin"
    r = client.request(method, "/api/probe/write", headers={**ORIGIN, "Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 403 and error_code(r) == "cross_site"
    assert project.calls == []


def test_the_agents_and_the_services_tokens_never_write(client: TestClient, project: Project) -> None:
    for who in ("agent", "service"):
        client.cookies.clear()
        assert login(client, project.tokens[who]).status_code == 200
        headers = csrf_headers(client)  # even with every other check satisfied
        for method in WRITE_METHODS:
            for path in ("/api/probe/write", "/api/probe/unguarded"):
                r = client.request(method, path, headers=headers)
                assert r.status_code == 403 and error_code(r) == "read_only_role", (who, method, path)
    assert project.calls == []
    # the refusals are in the audit under the agent's and the service's own actors
    refused = audit_entries(project, "console_refused")
    assert {e.actor_id for e in refused} == {"claude", "serving"}
    assert all(e.outcome == "deny" for e in refused)


def test_a_human_needs_the_csrf_value_and_with_it_writes(client: TestClient, project: Project) -> None:
    assert login(client, project.tokens["human"]).status_code == 200
    for headers in (ORIGIN, {**ORIGIN, "X-CSRF-Token": "wrong"}):
        r = client.post("/api/probe/write", headers=headers)
        assert r.status_code == 403 and error_code(r) == "csrf_invalid"
    assert project.calls == []
    r = client.post("/api/probe/write", headers=csrf_headers(client))  # the positive twin
    assert r.status_code == 200 and project.calls == ["alice"]


def test_the_anonymous_viewer_is_never_an_actor_of_the_audit(client: TestClient, project: Project) -> None:
    before = len(audit_entries(project))
    for _ in range(25):
        for path in ("/api/me", "/api/health", "/api/openapi.json", "/api/probe/viewer", "/api/probe/bare"):
            assert client.get(path).status_code == 200
    assert len(audit_entries(project)) == before  # a read is not recorded, as anyone
    for method in WRITE_METHODS:
        client.request(method, "/api/probe/write", headers=ORIGIN)
        client.request(method, "/api/probe/write")
    # a refused anonymous write is not an entry of anyone (there is no actor to name)
    entries = audit_entries(project)
    assert all(e.actor_id != ANONYMOUS_ACTOR_ID for e in entries)
    assert "anonymous" not in " ".join(str(e.detail) for e in entries)
    assert not [e for e in entries if e.kind != "console_login_summary"], [e.kind for e in entries]
    # a signed-in read-only actor that is refused IS recorded, under its own name
    assert login(client, project.tokens["agent"]).status_code == 200
    assert client.post("/api/probe/write", headers=csrf_headers(client)).status_code == 403
    refused = audit_entries(project, "console_refused")
    assert [e.actor_id for e in refused] == ["claude"]
    assert all(e.actor_id != ANONYMOUS_ACTOR_ID for e in audit_entries(project))


def test_an_anonymous_read_never_writes_a_log_line_with_a_cookie_or_token_value(
    client: TestClient, project: Project, caplog: pytest.LogCaptureFixture
) -> None:
    cookie_value = "COOKIE-VALUE-" + "z" * 30
    secret = project.tokens["human"]
    with caplog.at_level(logging.DEBUG):
        r = client.get("/api/me", headers={"Cookie": f"{COOKIE}={cookie_value}", "Authorization": secret})
        client.get("/api/unknown", headers={"Cookie": f"{COOKIE}={cookie_value}"})
        client.get("/api/probe/viewer", headers={"X-Api-Key": secret})
    assert r.status_code == 200
    for needle in (cookie_value, secret):
        assert needle not in caplog.text
        assert needle not in r.text


# ============================================================================== S3: Host, CORS, bind, login


BAD_HOSTS = (
    "evil.example",
    "evil.example:8300",
    "127.0.0.1.evil.example",
    "127.0.0.1:8301",  # another port of ours
    "127.0.0.1",  # no port: that would be port 80
    "0.0.0.0:8300",
    "[::2]:8300",
    "localhost.evil.example:8300",
    "127.0.0.1:8300@evil.example",
    "",
)


@pytest.mark.parametrize("host", BAD_HOSTS)
def test_a_foreign_host_is_a_403_for_every_read_and_first(client: TestClient, host: str) -> None:
    for path in ("/api/me", "/api/health", "/api/openapi.json", "/api/probe/bare", "/api/probe/viewer", "/"):
        r = client.get(path, headers={"Host": host})
        assert r.status_code == 403 and error_code(r) == "bad_host", (host, path, r.status_code)
        assert not any(k.lower().startswith("access-control-") for k in r.headers)
    r = client.head("/api/health", headers={"Host": host})
    assert r.status_code == 403


@pytest.mark.parametrize("host", ["127.0.0.1:8300", "localhost:8300", "[::1]:8300"])
def test_the_loopback_names_of_the_bound_port_read(client: TestClient, host: str) -> None:
    assert client.get("/api/me", headers={"Host": host}).status_code == 200


def test_a_repeated_host_header_is_refused(client: TestClient) -> None:
    r = client.get("/api/me", headers=[("Host", f"127.0.0.1:{PORT}"), ("Host", "evil.example")])  # type: ignore[arg-type]
    assert r.status_code == 403 and error_code(r) == "bad_host"


def test_host_is_checked_before_the_session_even_when_the_cookie_is_valid(
    client: TestClient, project: Project
) -> None:
    assert login(client, project.tokens["human"]).status_code == 200
    r = client.get("/api/me", headers={"Host": "evil.example"})
    assert r.status_code == 403 and error_code(r) == "bad_host"
    assert client.get("/api/me").json()["authenticated"] is True  # the session itself is untouched


def test_no_cors_header_on_an_anonymous_read_a_preflight_or_an_error(client: TestClient) -> None:
    foreign = {"Origin": "http://evil.example"}
    responses = [
        client.get("/api/probe/cors", headers=foreign),  # a route that tries to send them is stripped
        client.get("/api/me", headers=foreign),
        client.get("/api/health", headers=foreign),
        client.get("/api/unknown", headers=foreign),
        client.options(
            "/api/me", headers={**foreign, "Access-Control-Request-Method": "GET"}
        ),  # a preflight is never answered with allow headers
        client.post("/api/probe/write", headers=foreign),
        client.get("/api/me", headers={"Host": "evil.example"}),
    ]
    for r in responses:
        assert not any(k.lower().startswith("access-control-") for k in r.headers), r.url
    assert responses[0].status_code == 200  # the route answered; only its header was removed


def test_security_headers_and_the_error_shape_are_the_same_for_the_viewer(client: TestClient) -> None:
    ok = client.get("/api/me")
    for name, value in SECURITY_HEADERS.items():
        assert ok.headers[name] == value, name
    assert ok.headers["cache-control"] == "no-store"
    err = client.get("/api/unknown")
    assert err.status_code == 404 and set(err.json()) == {"error", "reasons"}
    for name, value in SECURITY_HEADERS.items():
        assert err.headers[name] == value, name
    assert client.get("/api/candidates", params={"limit": "x"}).status_code == 422
    denied = client.post("/api/probe/write", headers=ORIGIN)
    assert set(denied.json()) == {"error", "reasons"} and denied.headers["cache-control"] == "no-store"


def test_the_console_still_binds_loopback_only() -> None:
    for host in ("0.0.0.0", "192.168.1.5", "::", "example.com", ""):
        for extra in ([], ["--require-login"]):
            result = CliRunner().invoke(console_app, ["serve", "--host", host, "--port", "18300", *extra])
            assert result.exit_code == EXIT_USAGE, (host, extra)
            assert "reason=host_not_loopback" in result.output


def test_reads_are_open_by_default_and_require_login_is_an_option(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, Any]] = []

    def fake_create_app(root: Any, **kw: Any) -> Any:
        seen.append(kw)
        raise ConsoleStartupError("no_actors", "stop here")

    monkeypatch.setattr(console_cli, "create_app", fake_create_app)
    for args in ([], ["--require-login"]):
        result = CliRunner().invoke(console_app, ["serve", "--port", "18300", *args])
        assert result.exit_code == EXIT_STARTUP
    assert [kw["require_login"] for kw in seen] == [False, True]
    helptext = CliRunner().invoke(console_app, ["serve", "--help"]).output
    assert "--require-login" in helptext
    assert "without" in " ".join(helptext.lower().split())  # the default is spelled out


def test_the_default_is_stated_when_the_console_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    """The startup line says which mode is running (reads open, or login required)."""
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
    lines = {}
    for flag in ([], ["--require-login"]):
        result = CliRunner().invoke(console_app, ["serve", "--port", str(_free_port()), *flag])
        assert result.exit_code == 0, result.output
        lines[bool(flag)] = result.output
    assert "reading is open" in lines[False] and "login required" not in lines[False]
    assert "login required" in lines[True] and "reading is open" not in lines[True]
    assert "loopback only" in lines[False] and "loopback only" in lines[True]


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_require_login_restores_the_default_deny_for_reads(
    strict_client: TestClient, project: Project
) -> None:
    client = strict_client
    assert client.get("/api/health").status_code == 200  # the one public read, as before
    assert client.head("/api/health").status_code == 200
    for path in (
        "/api/me",
        "/api/csrf",
        "/api/openapi.json",
        "/api/probe/viewer",
        "/api/probe/bare",
        "/api/x",
    ):
        r = client.get(path)
        assert r.status_code == 401 and error_code(r) == "not_authenticated", path
    assert client.head("/api/probe/viewer").status_code == 401
    assert login(client, project.tokens["human"]).status_code == 200
    for path in ("/api/me", "/api/openapi.json", "/api/probe/viewer", "/api/probe/bare"):
        assert client.get(path).status_code == 200, path
    assert client.get("/api/me").json()["authenticated"] is True
    # a revoked session is refused again, as before (not turned into a viewer)
    register_actor(project.paths, "alice", Role.reviewer)
    r = client.get("/api/me")
    assert r.status_code == 401 and error_code(r) == "session_revoked"


def test_require_login_keeps_every_write_check(strict_client: TestClient, project: Project) -> None:
    client = strict_client
    r = client.post("/api/probe/write", headers=ORIGIN)
    assert r.status_code == 401 and error_code(r) == "not_authenticated"
    assert client.post("/api/probe/write").status_code == 403
    assert login(client, project.tokens["human"]).status_code == 200
    assert client.post("/api/probe/write", headers=csrf_headers(client)).status_code == 200
    assert project.calls == ["alice"]


def test_require_login_still_checks_the_host_first(strict_client: TestClient) -> None:
    r = strict_client.get("/api/me", headers={"Host": "evil.example"})
    assert r.status_code == 403 and error_code(r) == "bad_host"
