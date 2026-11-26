"""Y08-S2 / Y08-S3 (guard level) under the no-login contract (Y20, ADR-0073): reads are open, writes keep
their checks.

S2: a GET of `/api` (HEAD: `/api/health` only) needs nothing: no session, no token, no cookie, and a read
never
sets a cookie (the CSRF value's own route is the one exception), writes an audit row or is recorded under an
actor. A write is refused (and never reaches a route) without the console's CSRF value in the cookie AND the
header, without this console's Origin, and without an operating subject.
S3: a Host that is not this console's loopback address is a 403 for reads too (checked before anything
else), no
`Access-Control-*` header is ever sent, and the console still binds a loopback address only. There is no
`--require-login` any more: the option is a usage error and the startup line says there is no login.

Every refusal has a positive twin that succeeds, so removing a check turns a test red. Temporary project
roots and a throwaway actor registry (the existing tokens module) are used: never the real `.factory/`.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi import APIRouter, Depends, Response
from starlette.testclient import TestClient
from typer.testing import CliRunner

from mlops_factory.approval.audit import AuditTrail
from mlops_factory.approval.tokens import register_actor
from mlops_factory.console import cli as console_cli
from mlops_factory.console.app import create_app
from mlops_factory.console.cli import EXIT_USAGE, console_app
from mlops_factory.console.schemas import ConsoleResponse
from mlops_factory.console.security import SECURITY_HEADERS, require_operator
from mlops_factory.contracts.base import Role
from mlops_factory.control.db import connect, migrate
from mlops_factory.paths import FactoryPaths

PORT = 8300
BASE = f"http://127.0.0.1:{PORT}"
ORIGIN = {"Origin": BASE}
CSRF_COOKIE = f"fct_csrf_{PORT}"
WRITE_METHODS = ("POST", "PUT", "PATCH", "DELETE")


class ProbeOut(ConsoleResponse):
    done: bool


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
    def write(actor: Any = Depends(require_operator)) -> ProbeOut:
        calls.append(actor.actor_id)
        return ProbeOut(done=True)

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

    # routes `create_app` would refuse (a write without require_operator) are added after the build, so the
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


# ============================================================================== reads need nothing


def test_reads_need_no_login_and_set_no_cookie_and_write_no_audit_row(
    client: TestClient, project: Project
) -> None:
    for path in ("/api/health", "/api/me", "/api/openapi.json", "/api/probe/bare"):
        r = client.get(path)
        assert r.status_code == 200, (path, r.status_code, r.text[:200])
        assert "set-cookie" not in r.headers, path  # a read never starts anything
    assert client.head("/api/health").status_code == 200
    # a path that does not exist is a 404: a read is never refused for want of a login
    assert client.get("/api/unknown").status_code == 404
    assert not client.cookies
    assert audit_entries(project) == []  # reading is recorded under no actor, and not at all
    # the one route that sets a cookie is the CSRF value's own
    assert "fct_csrf_8300=" in client.get("/api/csrf").headers["set-cookie"]
    # HEAD of a GET-only route is the route table's 405, with or without the CSRF cookie
    assert client.head("/api/probe/bare").status_code == 405
    assert client.get("/api/me").json()["actor_id"] == "alice"  # (the one human is the operating subject)


def test_a_write_never_depends_on_who_reads_or_on_a_cookie_other_than_the_csrf_one(
    client: TestClient, project: Project
) -> None:
    secret = project.tokens["human"]
    for headers in (
        {"Cookie": f"fct_console_{PORT}=sessionid"},  # the removed session cookie: nothing
        {"Authorization": f"Bearer {secret}"},
        {"X-Api-Key": secret},
    ):
        r = client.post("/api/probe/write", headers={**ORIGIN, **headers})
        assert r.status_code == 403 and error_code(r) == "csrf_invalid", headers
    assert project.calls == []


@pytest.mark.parametrize("method", WRITE_METHODS)
def test_a_write_without_the_csrf_value_is_refused_and_reaches_nothing(
    client: TestClient, project: Project, method: str
) -> None:
    for path in ("/api/probe/write", "/api/probe/unguarded", "/api/me", "/api/nothing"):
        r = client.request(method, path, headers=ORIGIN)
        assert r.status_code == 403 and error_code(r) == "csrf_invalid", (method, path)
    assert project.calls == []
    assert audit_entries(project, "console_action") == []


@pytest.mark.parametrize("method", WRITE_METHODS)
def test_a_write_without_origin_or_from_another_origin_is_refused_before_the_csrf_value(
    client: TestClient, project: Project, method: str
) -> None:
    good = csrf_headers(client)
    r = client.request(method, "/api/probe/write", headers={"X-CSRF-Token": good["X-CSRF-Token"]})
    assert r.status_code == 403 and error_code(r) == "origin_required"
    r = client.request(
        method,
        "/api/probe/write",
        headers={"Origin": "http://evil.example", "X-CSRF-Token": good["X-CSRF-Token"]},
    )
    assert r.status_code == 403 and error_code(r) == "cross_origin"
    assert project.calls == []


def test_a_human_with_the_csrf_value_writes_the_positive_control(
    client: TestClient, project: Project
) -> None:
    headers = csrf_headers(client)
    r = client.post("/api/probe/write", headers=headers)
    assert r.status_code == 200 and project.calls == ["alice"]
    assert client.post("/api/probe/unguarded", headers=headers).status_code == 200


def test_the_agents_and_the_services_tokens_do_not_write_and_are_not_the_subject(
    client: TestClient, project: Project
) -> None:
    headers = csrf_headers(client)
    for who in ("agent", "service"):
        r = client.post(
            "/api/probe/write", headers={**headers, "Authorization": f"Bearer {project.tokens[who]}"}
        )
        assert r.status_code == 200  # the request is the console's subject's (alice), not the token's
    assert project.calls == ["alice", "alice"]
    assert client.get("/api/me").json()["actor_id"] == "alice"


def test_reads_leave_no_actor_in_the_audit_and_a_refused_write_names_none(
    client: TestClient, project: Project
) -> None:
    client.get("/api/me")
    client.get("/api/probe/bare")
    client.post("/api/probe/write", headers=ORIGIN)  # no CSRF value
    client.post("/api/probe/write", headers={"Origin": "http://evil.example"})  # foreign Origin
    rows = audit_entries(project)
    assert [(e.kind, e.outcome, e.actor_id) for e in rows] == [("console_refused", "deny", None)]
    assert rows[0].detail["code"] == "csrf_invalid" and rows[0].detail["via"] == "console_open"
    assert "(anonymous)" not in str([e.detail for e in rows])


def test_a_read_never_writes_a_log_line_with_a_cookie_or_token_value(
    client: TestClient, project: Project, caplog: pytest.LogCaptureFixture
) -> None:
    cookie_value = "COOKIE-VALUE-" + "z" * 30
    secret = project.tokens["human"]
    with caplog.at_level(logging.DEBUG):
        r = client.get(
            "/api/me", headers={"Cookie": f"{CSRF_COOKIE}={cookie_value}", "Authorization": secret}
        )
        client.get("/api/unknown", headers={"Cookie": f"{CSRF_COOKIE}={cookie_value}"})
        client.get("/api/probe/bare", headers={"X-Api-Key": secret})
    assert r.status_code == 200
    for needle in (cookie_value, secret):
        assert needle not in caplog.text
        assert needle not in r.text


# ============================================================================== S3: Host, CORS, bind, the CLI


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
    for path in ("/api/me", "/api/health", "/api/openapi.json", "/api/probe/bare", "/api/csrf", "/"):
        r = client.get(path, headers={"Host": host})
        assert r.status_code == 403 and error_code(r) == "bad_host", (host, path, r.status_code)
        assert not any(k.lower().startswith("access-control-") for k in r.headers)
        assert "set-cookie" not in r.headers, path  # a rebound name is not even given the CSRF value
    r = client.head("/api/health", headers={"Host": host})
    assert r.status_code == 403


@pytest.mark.parametrize("host", ["127.0.0.1:8300", "localhost:8300", "[::1]:8300"])
def test_the_loopback_names_of_the_bound_port_read(client: TestClient, host: str) -> None:
    assert client.get("/api/me", headers={"Host": host}).status_code == 200


def test_a_repeated_host_header_is_refused(client: TestClient) -> None:
    r = client.get("/api/me", headers=[("Host", f"127.0.0.1:{PORT}"), ("Host", "evil.example")])  # type: ignore[arg-type]
    assert r.status_code == 403 and error_code(r) == "bad_host"


def test_host_is_checked_before_the_csrf_value_even_when_the_cookie_is_valid(
    client: TestClient, project: Project
) -> None:
    headers = csrf_headers(client)
    r = client.post("/api/probe/write", headers={**headers, "Host": "evil.example"})
    assert r.status_code == 403 and error_code(r) == "bad_host"
    assert project.calls == []
    assert client.post("/api/probe/write", headers=headers).status_code == 200  # the page itself is untouched


def test_no_cors_header_on_a_read_a_preflight_or_an_error(client: TestClient) -> None:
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


def test_security_headers_and_the_error_shape(client: TestClient) -> None:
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
        result = CliRunner().invoke(console_app, ["serve", "--host", host, "--port", "18300"])
        assert result.exit_code == EXIT_USAGE, host
        assert "reason=host_not_loopback" in result.output


def test_there_is_no_require_login_option_and_the_help_says_how_the_subject_is_chosen() -> None:
    result = CliRunner().invoke(console_app, ["serve", "--port", "18300", "--require-login"])
    assert result.exit_code == 2  # a usage error: no such option
    helptext = " ".join(CliRunner().invoke(console_app, ["serve", "--help"]).output.lower().split())
    assert "--require-login" not in helptext and "--as" in helptext
    assert "no login" in helptext


def test_the_startup_line_names_the_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """The startup line says there is no login, loopback only, and who the operations run as (or that the
    console is read-only and what to do about it)."""
    import uvicorn

    from mlops_factory.console.auth import Subject

    class _Server:
        def __init__(self, config: Any) -> None:
            pass

        def run(self, sockets: Any = None) -> None:
            return None

    def app_with(subject: Subject | None, reason: str | None) -> Any:
        class _App:
            class state:
                class console:
                    pass

                console.subject = subject  # type: ignore[attr-defined]
                console.subject_reason = reason  # type: ignore[attr-defined]
                console.close = staticmethod(lambda: None)  # type: ignore[attr-defined]

        return _App

    monkeypatch.setattr(uvicorn, "Server", _Server)
    monkeypatch.setattr(uvicorn, "Config", lambda *a, **k: None)
    seen: list[dict[str, Any]] = []
    lines = {}
    for name, subject, reason in (
        ("subject", Subject("alice", Role.reviewer, "h", "c"), None),
        ("none", None, "several_human_actors"),
    ):
        monkeypatch.setattr(
            console_cli,
            "create_app",
            lambda root, _s=subject, _r=reason, **kw: (seen.append(kw), app_with(_s, _r))[1],
        )
        result = CliRunner().invoke(console_app, ["serve", "--port", str(_free_port())])
        assert result.exit_code == 0, result.output
        lines[name] = result.output
    assert [kw["operate_as"] for kw in seen] == [None, None]
    for text in lines.values():
        assert "loopback only" in text and "no login" in text and "reading is open" not in text
    assert "operations run as alice (reviewer)" in lines["subject"] and "READ-ONLY" not in lines["subject"]
    assert "READ-ONLY" in lines["none"] and "several_human_actors" in lines["none"]
    assert "--as <actor-id>" in lines["none"]
    # `--as` is handed to the app as given
    monkeypatch.setattr(
        console_cli, "create_app", lambda root, **kw: (seen.append(kw), app_with(None, None))[1]
    )
    CliRunner().invoke(console_app, ["serve", "--port", str(_free_port()), "--as", "olga"])
    assert seen[-1]["operate_as"] == "olga"


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])
