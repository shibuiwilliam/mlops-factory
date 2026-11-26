"""Y01-S1 / Y01-S2 under the no-login contract (Y20, ADR-0073): who may write to the console, and the
browser-misuse guards.

S1: there is no login and no token. A write needs the operating subject the console resolved at start
(`--as`, or
the one registered human actor); without one the console is read-only and every write is a coded 403. The
agent
(and the service) can never be the subject, a subject that changed in the registry since the start no longer
writes, and an unreadable registry fails closed with a uniform 503.
S2: a wrong or missing Origin, a missing or wrong CSRF value (the cookie AND the header must carry this
start's
value), a foreign Host, a preflight and a cross-site request are refused; no `Access-Control-*` header is ever
sent; the console binds a loopback address only.

Every refusal is checked together with its absence of effect (the write route records its calls), and each
control has a positive twin that succeeds, so removing a check turns a test red instead of leaving it
vacuously
green. Temporary project roots and a throwaway actor registry made with the existing tokens module are used:
never the real `.factory/`.
"""

from __future__ import annotations

import json
import logging
import os
import random
import socket
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import typer
from fastapi import APIRouter, Depends, Request, Response
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from typer.testing import CliRunner

from mlops_factory.approval.audit import AuditTrail
from mlops_factory.approval.tokens import register_actor, registry_path
from mlops_factory.console.app import ConsoleStartupError, create_app
from mlops_factory.console.cli import EXIT_USAGE, bind_loopback, check_address, console_app
from mlops_factory.console.schemas import ConsoleResponse, RequestModel
from mlops_factory.console.security import (
    SECURITY_HEADERS,
    host_allowed,
    require_operator,
    split_host,
)
from mlops_factory.contracts.base import Role
from mlops_factory.control.db import connect, migrate
from mlops_factory.paths import FactoryPaths

PORT = 8300
BASE = f"http://127.0.0.1:{PORT}"
ORIGIN = {"Origin": BASE}
CSRF_COOKIE = f"fct_csrf_{PORT}"


class ProbeOut(ConsoleResponse):
    done: bool


class ProbeIn(RequestModel):
    request_id: str


@dataclass
class Project:
    root: Path
    paths: FactoryPaths
    tokens: dict[str, str]  # label -> token (returned once by the registry)
    calls: list[str]  # actors whose write reached the route


def make_project(root: Path, *, actors: bool = True) -> tuple[FactoryPaths, dict[str, str]]:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    paths = FactoryPaths(root)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    tokens: dict[str, str] = {}
    if actors:  # one human (so she is the operating subject), the agent and the inference service
        tokens = {
            "human": register_actor(paths, "alice", Role.reviewer),
            "agent": register_actor(paths, "claude", Role.agent),
            "service": register_actor(paths, "serving", Role.service),
        }
    return paths, tokens


@pytest.fixture
def project(tmp_path: Path) -> Project:
    paths, tokens = make_project(tmp_path / "proj")
    return Project(tmp_path / "proj", paths, tokens, [])


def probe_router(calls: list[str]) -> APIRouter:
    router = APIRouter(prefix="/api/probe")

    @router.post("/write", response_model=ProbeOut)
    def write(actor: Any = Depends(require_operator)) -> ProbeOut:
        calls.append(actor.actor_id)
        return ProbeOut(done=True)

    @router.post("/typed", response_model=ProbeOut)
    async def typed(request: Request, actor: Any = Depends(require_operator)) -> ProbeOut:
        # parsed in the route, as the operations do (the documented schemas stay about responses)
        try:
            ProbeIn.model_validate(await request.json())
        except ValidationError as exc:
            raise RequestValidationError([{**e, "loc": ("body", *e["loc"])} for e in exc.errors()]) from None
        calls.append(actor.actor_id)
        return ProbeOut(done=True)

    @router.get("/cors", response_model=ProbeOut)
    def cors(response: Response) -> ProbeOut:
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["access-control-allow-credentials"] = "true"
        return ProbeOut(done=True)

    @router.get("/boom", response_model=ProbeOut)
    def boom() -> ProbeOut:
        raise RuntimeError("raw sms text that must not be shown")

    return router


def build_client(project: Project, **options: Any) -> Iterator[TestClient]:
    app = create_app(
        project.root,
        port=PORT,
        routers=[probe_router(project.calls)],
        now=lambda: datetime(2026, 11, 20, tzinfo=UTC),
        **options,
    )

    # Routes that `create_app` would refuse (see the router tests) are added after the build, so the
    # guard alone is what protects them: no `require_operator`, or a path outside /api.
    def nodep_write() -> ProbeOut:
        project.calls.append("nodep")
        return ProbeOut(done=True)

    def leak() -> ProbeOut:
        return ProbeOut(done=True)

    for method in ("POST", "PUT", "DELETE"):
        app.add_api_route(
            "/api/probe/unguarded",
            nodep_write,
            methods=[method],
            response_model=ProbeOut,
            operation_id=f"nodep_{method}",
        )
    app.add_api_route("/leak", leak, methods=["GET"], response_model=ProbeOut)
    with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture
def client(project: Project) -> Iterator[TestClient]:
    """The console as `factory console serve` runs it: one human registered, so she is the operating
    subject."""
    yield from build_client(project)


def csrf_headers(client: TestClient) -> dict[str, str]:
    """What the frontend does: fetch the value (the cookie is kept in the jar) and send it back as the
    header."""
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


def me(client: TestClient) -> dict[str, Any]:
    r = client.get("/api/me")
    assert r.status_code == 200, r.text
    out: dict[str, Any] = r.json()
    return out


# ============================================================================== S1: who may write


def test_there_is_no_login_and_no_session(client: TestClient, project: Project) -> None:
    for method in ("POST", "DELETE", "PUT", "GET"):
        r = client.request(
            method, "/api/session", headers={**ORIGIN, **csrf_headers(client)}, json={"token": "x"}
        )
        assert r.status_code in (404, 405), method  # no such route, with a correct Origin and CSRF value
    # nothing the console says about "me" is about a session or a signed-in person
    assert set(me(client)) == {
        "can_operate",
        "actor_id",
        "role",
        "read_only",
        "reason",
        "remedies",
        "auto_selected",
    }
    assert not [c for c in client.cookies.jar if c.name != CSRF_COOKIE]
    assert project.calls == []


def test_writes_need_the_csrf_value_but_reads_are_open(client: TestClient, project: Project) -> None:
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/me").status_code == 200
    assert client.get("/api/openapi.json").status_code == 200
    assert client.get("/api/unknown").status_code == 404
    for path in ("/api/probe/write", "/api/probe/unguarded"):
        r = client.post(path, headers=ORIGIN)
        assert r.status_code == 403 and error_code(r) == "csrf_invalid", path
    assert project.calls == []  # not one write reached a route
    # the positive twin: with the value, the same request is the subject's
    headers = csrf_headers(client)
    assert client.post("/api/probe/write", headers=headers).status_code == 200
    assert project.calls == ["alice"]


def test_the_subject_is_the_one_registered_human_and_a_client_cannot_change_it(
    client: TestClient, project: Project
) -> None:
    assert me(client) == {
        "can_operate": True,
        "actor_id": "alice",
        "role": "reviewer",
        "read_only": False,
        "reason": None,
        "remedies": [],
        "auto_selected": True,  # the one registered human, chosen by the start (no `--as`)
    }
    headers = csrf_headers(client)
    # claims in headers, cookies or the body change nothing: the subject comes from the start only
    r = client.post(
        "/api/probe/write",
        headers={
            **headers,
            "X-Factory-Role": "factory_admin",
            "X-Actor": "claude",
            "Authorization": f"Bearer {project.tokens['agent']}",
        },
        json={"role": "factory_admin", "actor_id": "claude", "approved_by": "claude"},
    )
    assert r.status_code == 200 and project.calls == ["alice"]


def test_no_token_is_read_anywhere(
    client: TestClient, project: Project, caplog: pytest.LogCaptureFixture
) -> None:
    """A registered token sent as a header or a body field is just data: it neither
    authenticates nor is echoed or logged, and the subject is still alice."""
    token = project.tokens["agent"]
    headers = csrf_headers(client)
    with caplog.at_level(logging.DEBUG):
        r = client.post(
            "/api/probe/typed",
            headers={**headers, "Authorization": f"Bearer {token}", "X-Token": token},
            json={"request_id": "r1", "token": token},
        )
    assert r.status_code == 422 and token not in r.text and token not in caplog.text
    r = client.get("/api/me", headers={"Authorization": f"Bearer {token}"})
    assert r.json()["actor_id"] == "alice" and token not in r.text
    assert project.calls == []
    assert token not in json.dumps([e.detail for e in audit_entries(project)])


def test_the_guard_alone_stops_a_route_that_forgot_the_dependency(
    client: TestClient, project: Project
) -> None:
    # `/api/probe/unguarded` has no `require_operator`: the guard still refuses without the CSRF value ...
    assert client.post("/api/probe/unguarded", headers=ORIGIN).status_code == 403
    # ... and a request that has it reaches the route (the subject is the guard's, not the route's, to check)
    assert client.post("/api/probe/unguarded", headers=csrf_headers(client)).status_code == 200
    assert project.calls == ["nodep"]


@pytest.mark.parametrize(
    ("actors", "reason", "remedy"),
    [
        ({}, "no_actor_registered", "factory permit actor-add"),
        ({"claude": Role.agent, "serving": Role.service}, "no_human_actor", "factory permit actor-add"),
        (
            {"alice": Role.reviewer, "olivia": Role.data_owner},
            "several_human_actors",
            "factory console serve --as <actor-id>",
        ),
    ],
)
def test_without_exactly_one_human_the_console_is_read_only_with_a_reason(
    tmp_path: Path, actors: dict[str, Role], reason: str, remedy: str
) -> None:
    paths, _ = make_project(tmp_path / "p", actors=False)
    for actor, role in actors.items():
        register_actor(paths, actor, role)
    project = Project(paths.root, paths, {}, [])
    for c in build_client(project):
        m = me(c)
        assert m["can_operate"] is False and m["read_only"] is True and m["actor_id"] is None
        assert m["role"] is None and m["reason"] == reason and m["remedies"] == [remedy]
        assert c.get("/api/health").status_code == 200  # it starts and it reads
        r = c.post("/api/probe/write", headers=csrf_headers(c))
        assert r.status_code == 403 and error_code(r) == "no_operating_subject"
        assert any(remedy in x for x in r.json()["reasons"])  # the answer says what to do
        assert c.post("/api/probe/unguarded", headers=csrf_headers(c)).status_code == 403
        assert project.calls == []  # not one write reached a route


def test_as_chooses_among_several_humans_and_refuses_what_cannot_operate(tmp_path: Path) -> None:
    paths, _ = make_project(tmp_path / "p", actors=False)
    register_actor(paths, "alice", Role.reviewer)
    register_actor(paths, "olivia", Role.data_owner)
    register_actor(paths, "claude", Role.agent)
    register_actor(paths, "serving", Role.service)
    project = Project(paths.root, paths, {}, [])
    for c in build_client(project, operate_as="olivia"):
        assert me(c)["actor_id"] == "olivia" and me(c)["role"] == "data_owner"
        assert c.post("/api/probe/write", headers=csrf_headers(c)).status_code == 200
    assert project.calls == ["olivia"]
    for who, code in (
        ("claude", "subject_not_human"),
        ("serving", "subject_not_human"),
        ("ghost", "subject_unknown"),
    ):
        with pytest.raises(ConsoleStartupError) as info:
            create_app(paths.root, port=PORT, operate_as=who)
        assert info.value.code == code, who
    assert audit_entries(project) == [] or all(e.kind != "console_action" for e in audit_entries(project))


def test_a_subject_that_changed_in_the_registry_no_longer_writes(
    client: TestClient, project: Project
) -> None:
    headers = csrf_headers(client)
    assert client.post("/api/probe/write", headers=headers).status_code == 200
    reg = registry_path(project.paths)
    good = reg.read_text(encoding="utf-8")
    # a role-only edit (the token hash is unchanged): alice is now an agent
    data = json.loads(good)
    data["actors"]["alice"]["role"] = "agent"
    reg.write_text(json.dumps(data), encoding="utf-8")
    r = client.post("/api/probe/write", headers=headers)
    assert r.status_code == 403 and error_code(r) == "subject_changed"
    assert any("restart the console" in x for x in r.json()["reasons"])
    m = me(client)
    assert (m["can_operate"], m["reason"], m["remedies"]) == (
        False,
        "subject_changed",
        ["restart the console"],
    )
    reg.write_text(good, encoding="utf-8")
    assert client.post("/api/probe/write", headers=headers).status_code == 200  # put back: she writes again
    # a rotated token (a new hash, same role) ends the right to write until the console is restarted
    register_actor(project.paths, "alice", Role.reviewer)
    r = client.post("/api/probe/write", headers=headers)
    assert r.status_code == 403 and error_code(r) == "subject_changed"
    # a removed actor too
    data = json.loads(reg.read_text(encoding="utf-8"))
    del data["actors"]["alice"]
    reg.write_text(json.dumps(data), encoding="utf-8")
    assert client.post("/api/probe/write", headers=headers).status_code == 403
    assert project.calls == ["alice", "alice"]
    rows = audit_entries(project, "console_refused")
    assert rows and all(e.outcome == "deny" and e.detail["via"] == "console_open" for e in rows)


@pytest.mark.parametrize(
    "content",
    [
        '{"actors": []}',
        "[]",
        '"just a string"',
        "null",
        "",
        "{ not json",
        '{"actors": {"alice": 5}}',
        '{"actors": {"alice": {"role": "reviewer"}}}',
        '{"actors": {"alice": {"role": "reviewer", "sha256": 7}}}',
        '{"actors": {"alice": {"role": "wizard", "sha256": "00"}}}',
        '{"actors": {"alice": null}}',
    ],
)
def test_a_corrupt_registry_fails_closed_for_writes_with_a_uniform_503(
    client: TestClient, project: Project, content: str
) -> None:
    headers = csrf_headers(client)
    reg = registry_path(project.paths)
    good = reg.read_text(encoding="utf-8")
    reg.write_text(content, encoding="utf-8")
    try:
        r = client.post("/api/probe/write", headers=headers)
        assert r.status_code == 503 and error_code(r) == "registry_unavailable", content
        assert r.json()["reasons"] == ["the actor registry cannot be read"]
        for header, value in SECURITY_HEADERS.items():  # also on this refusal
            assert r.headers.get(header) == value, header
        assert r.headers["cache-control"] == "no-store"
        text = r.text.lower()
        assert "traceback" not in text and str(project.root).lower() not in text and "actors.json" not in text
        m = me(client)  # reading still works and says why nobody can operate
        assert (m["can_operate"], m["reason"]) == (False, "registry_unavailable")
        assert client.get("/api/health").status_code == 200
        assert project.calls == []
    finally:
        reg.write_text(good, encoding="utf-8")
    assert (
        client.post("/api/probe/write", headers=headers).status_code == 200
    )  # a repaired registry works again


# ============================================================================== S2: Origin, CSRF, Host, CORS


@pytest.mark.parametrize(
    "origin",
    [
        None,
        "http://evil.example",
        "http://127.0.0.1:9999",  # same host, other port
        "https://127.0.0.1:8300",  # other scheme
        "http://localhost:8300",  # the Host header says 127.0.0.1
        "null",
        "http://127.0.0.1:8300.evil.example",
        "http://127.0.0.1:8300/",
        "",
    ],
)
def test_unsafe_requests_need_this_apps_own_origin(
    client: TestClient, project: Project, origin: str | None
) -> None:
    good = csrf_headers(client)
    headers = {"X-CSRF-Token": good["X-CSRF-Token"]}
    if origin is not None:
        headers["Origin"] = origin
    for method, path in (
        ("POST", "/api/probe/write"),
        ("DELETE", "/api/probe/write"),
        ("PUT", "/api/me"),
        ("PATCH", "/api/me"),
    ):
        r = client.request(method, path, headers=headers)
        assert r.status_code == 403, (method, origin)
        assert error_code(r) in ("origin_required", "cross_origin")
    assert project.calls == []
    assert audit_entries(project) == []  # a foreign page's request is refused before anything is recorded


def test_the_origin_of_the_localhost_name_is_accepted_for_that_host(
    client: TestClient, project: Project
) -> None:
    host = f"localhost:{PORT}"
    csrf = client.get("/api/csrf", headers={"Host": host}).json()["csrf"]
    r = client.post(
        "/api/probe/write", headers={"Host": host, "Origin": f"http://{host}", "X-CSRF-Token": csrf}
    )
    assert r.status_code == 200 and project.calls == ["alice"]


def test_cross_site_fetch_metadata_is_refused_even_with_a_matching_origin(
    client: TestClient, project: Project
) -> None:
    headers = csrf_headers(client)
    for site in ("cross-site", "same-site"):
        r = client.post("/api/probe/write", headers={**headers, "Sec-Fetch-Site": site})
        assert r.status_code == 403 and error_code(r) == "cross_site"
    assert (
        client.post("/api/probe/write", headers={**headers, "Sec-Fetch-Site": "same-origin"}).status_code
        == 200
    )
    assert project.calls == ["alice"]


def test_the_csrf_value_is_a_double_submit_of_this_starts_value(client: TestClient, project: Project) -> None:
    good = csrf_headers(client)
    value = good["X-CSRF-Token"]
    assert len(value) >= 43 and client.cookies.get(CSRF_COOKIE) == value
    # the header alone, the cookie alone, empty, wrong, a prefix, a longer one, and the value in the
    # query/body
    for cookie, header in (
        (None, value),
        (value, None),
        (value, ""),
        (value, "wrong"),
        (value, value[:-1]),
        (value, value + "x"),
        ("wrong", value),
        (value[:-1], value),
        ("", value),
        ("x" * 43, "x" * 43),  # equal halves that are not this start's value
    ):
        client.cookies.clear()
        if cookie is not None:
            client.cookies.set(CSRF_COOKIE, cookie)
        hdr = dict(ORIGIN)
        if header is not None:
            hdr["X-CSRF-Token"] = header
        r = client.post("/api/probe/write", headers=hdr)
        assert r.status_code == 403 and error_code(r) == "csrf_invalid", (cookie, header)
    client.cookies.clear()
    r = client.post(f"/api/probe/write?csrf={value}", headers=ORIGIN, json={"csrf": value})
    assert r.status_code == 403
    assert project.calls == []
    # both halves right: the write runs
    client.cookies.set(CSRF_COOKIE, value)
    assert client.post("/api/probe/write", headers=good).status_code == 200
    assert project.calls == ["alice"]


def test_the_csrf_value_is_random_per_start_and_the_same_within_one(project: Project) -> None:
    values = []
    for _ in range(2):
        for c in build_client(project):
            a = c.get("/api/csrf").json()
            assert c.get("/api/csrf").json() == a and a["header"] == "X-CSRF-Token"
            values.append(a["csrf"])
    assert values[0] != values[1] and all(len(v) >= 43 for v in values)


def test_the_csrf_cookie_is_hardened_and_named_after_the_bound_port(
    client: TestClient, project: Project
) -> None:
    r = client.get("/api/csrf")
    cookie = r.headers["set-cookie"]
    assert cookie.startswith(f"{CSRF_COOKIE}=") and CSRF_COOKIE == "fct_csrf_8300"
    attrs = {a.strip().lower() for a in cookie.split(";")}
    assert {"httponly", "samesite=strict", "path=/"} <= attrs
    assert not any(a.startswith("domain=") for a in attrs)
    # a console on another port does not accept this console's value, and names its cookie after its port
    other = create_app(project.root, port=8301)
    try:
        with TestClient(other, base_url="http://127.0.0.1:8301", raise_server_exceptions=False) as oc:
            r2 = oc.get("/api/csrf")
            assert r2.headers["set-cookie"].startswith("fct_csrf_8301=")
            assert r2.json()["csrf"] != r.json()["csrf"]
            oc.cookies.set("fct_csrf_8301", r.json()["csrf"])
            refused = oc.post(
                "/api/operations/kill-switch/stop",
                headers={"Origin": "http://127.0.0.1:8301", "X-CSRF-Token": r.json()["csrf"]},
            )
            assert refused.status_code == 403 and error_code(refused) == "csrf_invalid"
    finally:
        other.state.console.close()


@pytest.mark.parametrize(
    "host",
    [
        "evil.example",
        "evil.example:8300",
        "127.0.0.1.evil.example:8300",
        "127.0.0.1",  # no port: not ours
        "127.0.0.1:9999",  # the wrong port
        "127.0.0.1:80",
        "0.0.0.0:8300",
        "[::2]:8300",
        "localhost:8300@evil.example",
        "127.0.0.1:8300/x",
        "127.0.0.1:+8300",
        "127.0.0.1: 8300",
        "user@127.0.0.1:8300",
        "[::1:8300",
    ],
)
def test_a_foreign_host_header_is_refused_for_every_route(client: TestClient, host: str) -> None:
    # DNS rebinding: the browser sends the attacker's name as Host
    for method, path in (
        ("GET", "/api/health"),
        ("GET", "/api/me"),
        ("POST", "/api/probe/write"),
        ("GET", "/"),
    ):
        r = client.request(method, path, headers={"Host": host, "Origin": f"http://{host}"})
        assert r.status_code == 403, (host, method, path)
        assert error_code(r) == "bad_host"


@pytest.mark.parametrize(
    "host", [f"127.0.0.1:{PORT}", f"localhost:{PORT}", f"LOCALHOST:{PORT}", f"[::1]:{PORT}"]
)
def test_loopback_names_with_the_bound_port_are_accepted(client: TestClient, host: str) -> None:
    assert client.get("/api/health", headers={"Host": host}).status_code == 200


def test_host_parsing_unit() -> None:
    assert split_host("127.0.0.1:8300") == ("127.0.0.1", 8300)
    assert split_host("[::1]") == ("[::1]", None)
    assert split_host("127.0.0.1:\u0668\u0663\u0660\u0660") is None  # Arabic-Indic digits are no port
    assert split_host("a:b:c") is None and split_host("") is None and split_host("[::1]x") is None
    assert host_allowed("127.0.0.1:8300", 8300) and not host_allowed("127.0.0.1:8300", 8301)
    assert (
        not host_allowed(None, 8300) and not host_allowed("127.0.0.1", 8300) and host_allowed("localhost", 80)
    )


def test_a_repeated_host_or_origin_header_is_refused(client: TestClient, project: Project) -> None:
    headers = csrf_headers(client)
    r = client.get(
        "/api/health",
        headers=[("Host", f"127.0.0.1:{PORT}"), ("Host", "evil.example")],  # type: ignore[arg-type]
    )
    assert r.status_code == 403
    r = client.post(
        "/api/probe/write", headers=[(k, v) for k, v in headers.items()] + [("Origin", "http://evil.example")]
    )  # type: ignore[arg-type]
    assert r.status_code == 403 and project.calls == []
    # a repeated Cookie header carries no usable CSRF value (the two halves could disagree)
    r = client.post(
        "/api/probe/write",
        headers=[
            ("Origin", BASE),
            ("X-CSRF-Token", headers["X-CSRF-Token"]),
            ("Cookie", f"{CSRF_COOKIE}={headers['X-CSRF-Token']}"),
            ("Cookie", f"{CSRF_COOKIE}=other"),
        ],  # type: ignore[arg-type]
    )
    assert r.status_code == 403 and error_code(r) == "csrf_invalid" and project.calls == []


def test_cors_is_never_answered_and_never_added(client: TestClient, project: Project) -> None:
    evil = {
        "Origin": "http://evil.example",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "x-csrf-token",
    }
    csrf_headers(client)
    responses = [
        client.options("/api/probe/write", headers=evil),  # preflight from another origin
        client.options("/api/probe/write", headers={**evil, "Origin": BASE}),  # preflight from ourselves
        client.options("/api/probe/write"),  # an OPTIONS without an Origin
        client.options("/api/me", headers=evil),
        client.get("/api/health", headers={"Origin": "http://evil.example"}),
        client.get("/api/me", headers={"Origin": "http://evil.example"}),
        client.get("/api/probe/cors"),  # a route that tries to add CORS headers itself
        client.get("/nonexistent", headers={"Origin": "http://evil.example"}),
    ]
    assert responses[0].status_code == 403 and responses[2].status_code == 403
    for r in responses:
        assert not [h for h in r.headers if h.lower().startswith("access-control-")], r.request.url
        assert "allow-origin" not in str(r.headers).lower()
    assert responses[6].status_code == 200  # the route answered, only its CORS headers were dropped
    assert project.calls == []


def test_every_response_carries_the_security_headers(client: TestClient, project: Project) -> None:
    headers = csrf_headers(client)
    big = "x" * (1024 * 1024)  # 1 MiB
    responses = {
        "200 health": client.get("/api/health"),
        "200 me": client.get("/api/me"),
        "200 csrf": client.get("/api/csrf"),
        "404": client.get("/api/missing"),
        "405": client.put("/api/health", headers=headers),
        "422": client.post("/api/probe/typed", json={}, headers=headers),
        "403 origin": client.post("/api/probe/write"),
        "403 csrf": client.post("/api/probe/write", headers=ORIGIN),
        "403 host": client.get("/api/health", headers={"Host": "evil.example"}),
        "413": client.post(
            "/api/probe/write", content=big, headers={**headers, "Content-Type": "application/json"}
        ),
        "500": client.get("/api/probe/boom"),
        "static 404": client.get("/index.html"),
    }
    assert responses["404"].status_code == 404 and responses["405"].status_code == 405
    assert responses["500"].status_code == 500 and responses["413"].status_code == 413
    for name, r in responses.items():
        for header, value in SECURITY_HEADERS.items():
            assert r.headers.get(header) == value, (name, header)
        csp = r.headers["content-security-policy"]
        assert "default-src 'self'" in csp and "frame-ancestors 'none'" in csp, name
        assert (
            r.headers["x-content-type-options"] == "nosniff" and r.headers["referrer-policy"] == "no-referrer"
        )
        if name != "static 404":
            assert r.headers["cache-control"] == "no-store", name
    assert responses["static 404"].headers["cache-control"] == "no-store"  # an error is never cached


def test_an_unhandled_error_is_a_generic_500_that_quotes_nothing(
    client: TestClient, project: Project, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG):
        r = client.get("/api/probe/boom")
    assert r.status_code == 500 and error_code(r) == "internal_error"
    assert "sms" not in r.text and "raw" not in r.text
    assert "raw sms text" not in caplog.text  # only the exception class is logged


def test_bodies_over_the_limit_are_refused_before_a_route_sees_them(
    client: TestClient, project: Project
) -> None:
    # literal sizes, not the constant: the limit is 16 KiB, so 8 KiB passes and 17 KiB, 64 KiB and
    # 1 MiB do not
    headers = csrf_headers(client)
    json_headers = {**headers, "Content-Type": "application/json"}
    ok = client.post("/api/probe/write", headers=json_headers, content=b"{" + b" " * (8 * 1024) + b"}")
    assert ok.status_code == 200
    for size in (17 * 1024, 64 * 1024, 1024 * 1024):
        r = client.post("/api/probe/write", headers=json_headers, content=b"x" * size)
        assert r.status_code == 413 and error_code(r) == "payload_too_large", size

    def chunks() -> Iterator[bytes]:  # no Content-Length: the limit applies while reading
        for _ in range(1024):
            yield b"z" * 1024  # 1 MiB in all

    r = client.post("/api/probe/write", headers=json_headers, content=chunks())
    assert r.status_code == 413
    assert project.calls == ["alice"]  # only the small request ran


def _raw_post(client: TestClient, content_length: str | None) -> list[dict[str, Any]]:
    """Drive the app with a client that sends headers and then nothing at all (a slow loris)."""
    import asyncio

    host = f"127.0.0.1:{PORT}"
    headers = [
        (b"host", host.encode()),
        (b"origin", f"http://{host}".encode()),
        (b"content-type", b"application/json"),
    ]
    if content_length is not None:
        headers.append((b"content-length", content_length.encode()))
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "path": "/api/probe/write",
        "raw_path": b"/api/probe/write",
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", PORT),
        "scheme": "http",
    }
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        await asyncio.sleep(3600)
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    async def main() -> None:
        await asyncio.wait_for(client.app(scope, receive, send), timeout=5)  # type: ignore[arg-type]

    asyncio.run(main())
    return sent


def test_a_body_that_does_not_arrive_is_cut_off_with_408_before_the_write_is_checked(
    client: TestClient, project: Project
) -> None:
    client.app.state.console.body_timeout_s = 0.2  # type: ignore[attr-defined]
    sent = _raw_post(client, None)
    start = sent[0]
    assert start["status"] == 408
    headers = {k.decode(): v.decode() for k, v in start["headers"]}
    assert (
        "default-src 'self'" in headers["content-security-policy"] and headers["cache-control"] == "no-store"
    )
    assert json.loads(sent[1]["body"])["error"] == "request_timeout"
    assert project.calls == [] and audit_entries(project) == []


def test_a_declared_oversize_body_is_refused_at_once_without_waiting_for_it(
    client: TestClient, project: Project
) -> None:
    client.app.state.console.body_timeout_s = 4  # a 408 would take four seconds: 413 must come first
    sent = _raw_post(client, str(1024 * 1024))
    assert sent[0]["status"] == 413
    sent = _raw_post(client, "not-a-number")
    assert sent[0]["status"] == 413


def test_websockets_are_not_served(client: TestClient) -> None:
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/api/ws"):
        pass


def test_the_openapi_description_is_a_read_and_there_is_no_fastapi_docs_route(client: TestClient) -> None:
    doc = client.get("/api/openapi.json")
    assert doc.status_code == 200 and doc.json()["openapi"].startswith("3.")
    assert not [p for p in doc.json()["paths"] if "session" in p]  # no login route is described
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


@pytest.mark.parametrize(
    "host", ["0.0.0.0", "::", "192.168.1.10", "10.0.0.1", "example.com", "", "127.0.0.2", "0", "*"]
)
def test_a_non_loopback_host_is_refused_before_anything_is_bound(host: str) -> None:
    with pytest.raises(typer.Exit) as err:
        check_address(host, 18300)
    assert err.value.exit_code == EXIT_USAGE
    result = CliRunner().invoke(console_app, ["serve", "--host", host, "--port", "18300"])
    assert result.exit_code == EXIT_USAGE
    assert "reason=host_not_loopback" in result.output


@pytest.mark.parametrize("port", [0, -1, 65536, 100000])
def test_an_impossible_port_is_refused(port: int) -> None:
    result = CliRunner().invoke(console_app, ["serve", "--port", str(port)])
    assert result.exit_code == EXIT_USAGE and "reason=bad_port" in result.output


def free_port() -> int:
    """A free loopback port from a slice of the range owned by this xdist worker (so two workers
    never pick the same port between the check and the use)."""
    worker = os.environ.get("PYTEST_XDIST_WORKER", "gw0")
    index = int(worker[2:]) if worker[2:].isdigit() else 0
    low = 20000 + 1000 * index
    for _ in range(200):
        port = random.randrange(low, low + 1000)
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("no free port in this worker's slice")


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost"])
def test_loopback_hosts_bind_on_loopback_only(host: str) -> None:
    port = free_port()
    sock = bind_loopback(host, port)
    try:
        assert sock.getsockname() == ("127.0.0.1", port)  # never a wildcard address
    finally:
        sock.close()


def test_ipv6_loopback_binds_to_the_ipv6_loopback() -> None:
    port = free_port()
    try:
        sock = bind_loopback("::1", port)
    except typer.Exit as exc:  # no IPv6 on this host: refused with a reason, not a crash
        assert exc.exit_code in (5, 6)
        pytest.skip("IPv6 loopback is not available here")
    try:
        assert sock.getsockname()[0] == "::1"
    finally:
        sock.close()


# ============================================================================== review follow-up


def test_every_unsafe_method_on_every_path_needs_the_csrf_value_and_the_subject(
    client: TestClient, project: Project
) -> None:
    for path in ("/leak", "/api/probe/unguarded", "/anything/else", "/index.html"):
        for method in ("POST", "PUT", "PATCH", "DELETE"):
            r = client.request(method, path, headers=ORIGIN)
            assert r.status_code == 403 and error_code(r) == "csrf_invalid", (method, path)
    assert client.get("/leak").status_code == 200  # reading stays open
    for path in ("/", "/index.html", "/anything/else"):
        assert client.get(path).status_code == 404, path  # no bundle: nothing there, and no secret
    assert project.calls == []


def test_the_frontend_shell_is_served_and_unsafe_methods_on_it_stay_closed(
    project: Project, tmp_path: Path
) -> None:
    bundle = tmp_path / "dist"
    bundle.mkdir()
    (bundle / "index.html").write_text("<!doctype html><title>console</title>", encoding="utf-8")
    app = create_app(project.root, port=PORT, static_dir=bundle)
    with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
        shell = c.get("/")
        assert shell.status_code == 200 and "console" in shell.text
        assert "default-src 'self'" in shell.headers["content-security-policy"]
        assert c.get("/index.html").status_code == 200
        assert c.get("/api/me").status_code == 200 and c.get("/api/openapi.json").status_code == 200
        assert c.get("/api/nothing").status_code == 404
        assert c.post("/index.html", headers=ORIGIN).status_code == 403
        assert c.post("/index.html", headers=csrf_headers(c)).status_code == 405  # a static mount is GET only
        assert c.get("/..%2f..%2fetc/passwd").status_code in (404, 400)


def test_a_validation_error_never_echoes_a_client_supplied_key(client: TestClient) -> None:
    leaky = "fct_clientsuppliedkey_abc123"
    headers = csrf_headers(client)
    for body in (
        {"request_id": "x", leaky: 1},
        {leaky: {"nested": 1}},
        {"request_id": "x", "role": "reviewer", leaky: "v"},
    ):
        r = client.post("/api/probe/typed", json=body, headers=headers)
        assert r.status_code == 422 and error_code(r) == "invalid_request"
        assert leaky not in r.text and "reviewer" not in r.text
        assert any("unknown_field" in reason for reason in r.json()["reasons"])
    # the field names the console declares are still named, so the message stays useful
    r = client.post("/api/probe/typed", json={}, headers=headers)
    assert r.json()["reasons"] == ["body.request_id: missing"]
