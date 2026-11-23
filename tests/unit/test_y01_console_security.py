"""Y01-S1 / Y01-S2: who may write to the console, and the browser-misuse guards.

S1: no token, a wrong token, an unknown/expired/idle/ended/revoked session and the agent's (or the
service's) token never write; the agent is read-only and a client cannot claim a role.
S2: a wrong or missing Origin, a missing or wrong CSRF value, a foreign Host, a preflight and a
cross-site request are refused; no `Access-Control-*` header is ever sent; the console binds a
loopback address only.

Every refusal is checked together with its absence of effect (the write route records its calls),
and each control has a positive twin that succeeds, so removing a check turns a test red instead of
leaving it vacuously green. Temporary project roots and a throwaway actor registry made with the
existing tokens module are used: never the real `.factory/`.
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
from fastapi import APIRouter, Depends, Response
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from typer.testing import CliRunner

from mlops_factory.approval.audit import AuditTrail
from mlops_factory.approval.tokens import register_actor
from mlops_factory.console.app import create_app
from mlops_factory.console.auth import SessionStore, cookie_name
from mlops_factory.console.cli import EXIT_USAGE, bind_loopback, check_address, console_app
from mlops_factory.console.schemas import ConsoleResponse
from mlops_factory.console.security import (
    SECURITY_HEADERS,
    host_allowed,
    require_human,
    split_host,
)
from mlops_factory.contracts.base import Role
from mlops_factory.control.db import connect, migrate
from mlops_factory.paths import FactoryPaths

PORT = 8300
BASE = f"http://127.0.0.1:{PORT}"
ORIGIN = {"Origin": BASE}
COOKIE = cookie_name(PORT)


class Clock:
    """A fake monotonic clock the tests advance."""

    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


class ProbeOut(ConsoleResponse):
    done: bool


@dataclass
class Project:
    root: Path
    paths: FactoryPaths
    tokens: dict[str, str]  # label -> token (returned once by the registry)
    calls: list[str]  # actors whose write reached the route
    sleeps: list[float]  # the delays the login throttle asked for (no real waiting in tests)
    clock: Clock


def make_project(root: Path) -> tuple[FactoryPaths, dict[str, str]]:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    paths = FactoryPaths(root)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    tokens = {
        "human": register_actor(paths, "alice", Role.reviewer),
        "owner": register_actor(paths, "olivia", Role.data_owner),
        "agent": register_actor(paths, "claude", Role.agent),
        "service": register_actor(paths, "serving", Role.service),
    }
    return paths, tokens


@pytest.fixture
def project(tmp_path: Path) -> Project:
    paths, tokens = make_project(tmp_path / "proj")
    return Project(tmp_path / "proj", paths, tokens, [], [], Clock())


def probe_router(calls: list[str]) -> APIRouter:
    router = APIRouter(prefix="/api/probe")

    @router.post("/write", response_model=ProbeOut)
    def write(actor: Any = Depends(require_human)) -> ProbeOut:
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
        clock=project.clock,
        now=lambda: datetime(2026, 11, 20, tzinfo=UTC),
        **options,
    )
    runtime = app.state.console

    async def record_sleep(delay: float) -> None:
        project.sleeps.append(delay)

    runtime.throttle.sleep = record_sleep

    # Routes that `create_app` would refuse (see the router tests) are added after the build, so the
    # guard alone is what protects them: no `require_human`, or a path outside /api.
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
    """The console as `factory console serve` runs it by default: reading needs no session (ADR-0072)."""
    yield from build_client(project)


@pytest.fixture
def strict_client(project: Project) -> Iterator[TestClient]:
    """The console with `--require-login`: the default deny of ADR-0071 (reading needs a session too)."""
    yield from build_client(project, require_login=True)


def login(client: TestClient, token: str, **kw: Any) -> Any:
    return client.post(
        "/api/session", json={"token": token}, headers={**ORIGIN, **kw.pop("headers", {})}, **kw
    )


def csrf_headers(client: TestClient) -> dict[str, str]:
    r = client.get("/api/csrf")
    assert r.status_code == 200, r.text
    return {**ORIGIN, "X-CSRF-Token": r.json()["csrf"]}


def signed_in(client: TestClient, project: Project, who: str) -> dict[str, str]:
    r = login(client, project.tokens[who])
    assert r.status_code == 200, r.text
    return csrf_headers(client)


def audit_entries(project: Project, kind: str | None = None) -> list[Any]:
    conn = connect(project.paths.control_db)
    try:
        return AuditTrail(conn).entries(kind=kind)
    finally:
        conn.close()


def live(client: TestClient, **kw: Any) -> bool:
    """Whether the request carries a live session. Reading needs none (ADR-0072): `/api/me` answers 200 for
    everyone, as the session's actor or as the anonymous viewer, and says which (`authenticated`)."""
    r = client.get("/api/me", **kw)
    assert r.status_code == 200, r.text
    return bool(r.json()["authenticated"])


def error_code(r: Any) -> str:
    assert r.headers["content-type"].startswith("application/json")
    return str(r.json()["error"])


# ============================================================================== S1: who may write


def test_no_session_means_no_write_and_only_the_viewers_read(client: TestClient, project: Project) -> None:
    assert client.get("/api/health").status_code == 200
    # reading is open (ADR-0072): the viewer is told apart, the CSRF value is a session's alone
    assert client.get("/api/me").json()["authenticated"] is False
    assert client.get("/api/openapi.json").status_code == 200
    assert client.get("/api/unknown").status_code == 404
    r = client.get("/api/csrf")
    assert r.status_code == 401 and error_code(r) == "not_authenticated"
    for path in ("/api/probe/write", "/api/probe/unguarded"):
        r = client.post(path, headers=ORIGIN)
        assert r.status_code == 401 and error_code(r) == "not_authenticated", path
    r = client.delete("/api/session", headers=ORIGIN)
    assert r.status_code == 401
    assert project.calls == []  # not one write reached a route


def test_with_require_login_no_session_means_no_read_but_health(
    strict_client: TestClient, project: Project
) -> None:
    client = strict_client
    assert client.get("/api/health").status_code == 200  # the one public read
    for path in ("/api/me", "/api/csrf", "/api/openapi.json", "/api/unknown"):
        r = client.get(path)
        assert r.status_code == 401 and error_code(r) == "not_authenticated", path
    for path in ("/api/probe/write", "/api/probe/unguarded"):
        r = client.post(path, headers=ORIGIN)
        assert r.status_code == 401 and error_code(r) == "not_authenticated", path
    r = client.delete("/api/session", headers=ORIGIN)
    assert r.status_code == 401
    assert project.calls == []


def test_unknown_forged_or_malformed_session_cookie_is_no_session(
    client: TestClient, project: Project
) -> None:
    for cookie in (
        f"{COOKIE}=" + "A" * 43,
        f"{COOKIE}=",
        f"{COOKIE}={'B' * 5000}",
        "garbage",
        "a=b; ;;",
    ):
        client.cookies.clear()
        r = client.post("/api/probe/write", headers={**ORIGIN, "Cookie": cookie, "X-CSRF-Token": "x"})
        assert r.status_code == 401, cookie
        assert not live(client, headers={"Cookie": cookie})
    assert project.calls == []


def test_wrong_token_is_refused_audited_and_never_echoed(
    client: TestClient, project: Project, caplog: pytest.LogCaptureFixture
) -> None:
    secret = "fct_" + "z" * 43
    with caplog.at_level(logging.DEBUG):
        r = login(client, secret)
    assert r.status_code == 401 and error_code(r) == "invalid_credentials"
    assert "set-cookie" not in r.headers and not client.cookies
    assert secret not in r.text and secret not in caplog.text
    entries = audit_entries(project, "console_login")
    assert [(e.outcome, e.actor_id, e.detail) for e in entries] == [
        ("deny", None, {"reason": "invalid_credentials"})
    ]
    assert secret not in json.dumps([e.detail for e in audit_entries(project)])
    # the failed login did not open a session: nothing can be written
    assert client.post("/api/probe/write", headers=csrf_like()).status_code == 401
    assert project.calls == []


def csrf_like() -> dict[str, str]:
    return {**ORIGIN, "X-CSRF-Token": "anything"}


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"token": ""},
        {"token": 12345},
        {"token": ["fct_leaked_value_in_a_list"]},
        {"token": "x" * 600},
        {"token": "fct_ok", "role": "reviewer"},  # a client cannot claim a role
        {"token": "fct_ok", "actor_id": "alice"},
    ],
)
def test_malformed_login_is_422_without_echoing_the_input(client: TestClient, body: dict[str, Any]) -> None:
    r = client.post("/api/session", json=body, headers=ORIGIN)
    assert r.status_code == 422 and error_code(r) == "invalid_request"
    text = r.text
    for leaked in ("fct_leaked_value_in_a_list", "12345", "x" * 40, "fct_ok"):
        assert leaked not in text
    assert "set-cookie" not in r.headers


def test_login_sets_a_hardened_cookie_and_never_returns_the_token(
    client: TestClient, project: Project, caplog: pytest.LogCaptureFixture
) -> None:
    token = project.tokens["human"]
    with caplog.at_level(logging.DEBUG):
        r = login(client, token)
    assert r.status_code == 200
    assert (
        r.json()["actor_id"] == "alice" and r.json()["role"] == "reviewer" and r.json()["read_only"] is False
    )
    cookie = r.headers["set-cookie"]
    attrs = {a.strip().lower() for a in cookie.split(";")}
    assert "httponly" in attrs and "samesite=strict" in attrs and "path=/" in attrs
    assert not any(a.startswith("domain=") for a in attrs)
    assert any(a.startswith("max-age=") for a in attrs)
    sid = cookie.split(";")[0].split("=", 1)[1]
    assert len(sid) >= 43 and sid != token and token not in cookie
    everything = r.text + cookie + caplog.text + json.dumps([e.detail for e in audit_entries(project)])
    assert token not in everything and sid not in json.dumps([e.detail for e in audit_entries(project)])
    ok = audit_entries(project, "console_login")
    assert [(e.outcome, e.actor_id, e.actor_role) for e in ok] == [("allow", "alice", "reviewer")]


def test_session_ids_are_random_and_a_planted_id_is_never_adopted(
    client: TestClient, project: Project
) -> None:
    r1 = login(client, project.tokens["human"])
    c1 = r1.headers["set-cookie"].split(";")[0]
    client.cookies.clear()
    planted = "P" * 43
    r2 = login(client, project.tokens["human"], headers={"Cookie": f"{COOKIE}={planted}"})
    c2 = r2.headers["set-cookie"].split(";")[0]
    assert c1 != c2 and planted not in c2
    client.cookies.clear()
    assert not live(client, headers={"Cookie": f"{COOKIE}={planted}"})


def test_signing_in_again_ends_the_session_that_was_held(client: TestClient, project: Project) -> None:
    login(client, project.tokens["human"])
    first = client.cookies.get(COOKIE)
    login(client, project.tokens["human"])  # the old cookie is still in the jar when this happens
    second = client.cookies.get(COOKIE)
    assert first and second and first != second
    client.cookies.clear()
    assert not live(client, headers={"Cookie": f"{COOKIE}={first}"})
    assert live(client, headers={"Cookie": f"{COOKIE}={second}"})


def test_human_can_write_the_positive_control(client: TestClient, project: Project) -> None:
    headers = signed_in(client, project, "human")
    r = client.post("/api/probe/write", headers=headers)
    assert r.status_code == 200 and r.json() == {"done": True}
    assert project.calls == ["alice"]
    me = client.get("/api/me").json()
    assert me["actor_id"] == "alice" and me["read_only"] is False and me["expires_in_s"] > 0


@pytest.mark.parametrize(
    ("who", "actor", "role"), [("agent", "claude", "agent"), ("service", "serving", "service")]
)
def test_agent_and_service_are_read_only_and_cannot_write_or_approve(
    client: TestClient, project: Project, who: str, actor: str, role: str
) -> None:
    headers = signed_in(client, project, who)
    me = client.get("/api/me").json()
    assert me == {**me, "actor_id": actor, "role": role, "read_only": True}
    # reads work
    assert client.get("/api/csrf").status_code == 200
    # every kind of write is refused, with a correct Origin and a correct CSRF value
    r = client.post("/api/probe/write", headers=headers)
    assert r.status_code == 403 and error_code(r) == "read_only_role"
    # claims in headers or the body change nothing: the role comes from the registry only
    r = client.post(
        "/api/probe/write",
        headers={
            **headers,
            "X-Factory-Role": "reviewer",
            "X-Actor": "alice",
            "Authorization": f"Bearer {project.tokens['human']}",
        },
        json={"role": "reviewer", "actor_id": "alice", "approved_by": "alice"},
    )
    assert r.status_code == 403
    # logging in again with a claimed role is refused outright
    r = client.post("/api/session", json={"token": project.tokens[who], "role": "reviewer"}, headers=ORIGIN)
    assert r.status_code == 422
    assert client.get("/api/me").json()["read_only"] is True
    assert project.calls == []


def test_the_guard_alone_stops_a_route_that_forgot_the_dependency(
    client: TestClient, project: Project
) -> None:
    # `/api/probe/unguarded` has no `require_human`: strangers are still refused (default deny) ...
    assert client.post("/api/probe/unguarded", headers=csrf_like()).status_code == 401
    # ... and so is a session without the CSRF value
    login(client, project.tokens["human"])
    assert client.post("/api/probe/unguarded", headers=ORIGIN).status_code == 403
    assert project.calls == []


def test_an_absolute_lifetime_ends_the_session(client: TestClient, project: Project) -> None:
    headers = signed_in(client, project, "human")
    store = client.app.state.console.sessions  # type: ignore[attr-defined]
    # keep it busy so the idle limit never fires, but pass the absolute limit
    start = project.clock.t
    while project.clock.t + 600 - start < store.ttl_s:
        project.clock.t += 600
        assert live(client)
    project.clock.t = start + store.ttl_s  # the lifetime is over, although the session was just used
    assert not live(client)
    r = client.post("/api/probe/write", headers=headers)
    assert r.status_code == 401 and error_code(r) == "not_authenticated"
    assert project.calls == []


def test_an_idle_session_ends_but_activity_keeps_it_alive(client: TestClient, project: Project) -> None:
    headers = signed_in(client, project, "human")
    idle = client.app.state.console.sessions.idle_s  # type: ignore[attr-defined]
    project.clock.t += idle - 1
    assert client.post("/api/probe/write", headers=headers).status_code == 200  # still alive, and touched
    project.clock.t += idle - 1
    assert live(client)
    project.clock.t += idle + 1  # now idle for too long
    assert not live(client)
    assert client.post("/api/probe/write", headers=headers).status_code == 401
    assert project.calls == ["alice"]


def test_logout_ends_the_session_for_every_holder_of_the_cookie(client: TestClient, project: Project) -> None:
    headers = signed_in(client, project, "human")
    sid = client.cookies.get(COOKIE)
    assert sid
    r = client.delete("/api/session", headers=headers)
    assert r.status_code == 200
    assert "max-age=0" in r.headers["set-cookie"].lower() or "expires=" in r.headers["set-cookie"].lower()
    client.cookies.clear()
    stolen = {"Cookie": f"{COOKIE}={sid}"}
    assert not live(client, headers=stolen)
    assert client.post("/api/probe/write", headers={**headers, **stolen}).status_code == 401
    assert [e.kind for e in audit_entries(project)][-1] == "console_logout"
    assert project.calls == []


def test_a_rotated_token_or_changed_role_ends_existing_sessions(client: TestClient, project: Project) -> None:
    headers = signed_in(client, project, "human")
    assert client.post("/api/probe/write", headers=headers).status_code == 200
    # rotate alice's token: the old session is revoked at the next request
    register_actor(project.paths, "alice", Role.reviewer)
    r = client.post("/api/probe/write", headers=headers)
    assert r.status_code == 401 and error_code(r) == "session_revoked"
    assert login(client, project.tokens["human"]).status_code == 401  # the old token no longer works
    assert project.calls == ["alice"]
    # a promotion/demotion also ends the session: an agent registered as an agent stays an agent
    new = register_actor(project.paths, "alice", Role.agent)
    assert login(client, new).json()["read_only"] is True


def test_failures_are_slowed_but_a_correct_token_is_never_delayed_or_refused(
    client: TestClient, project: Project
) -> None:
    for _ in range(40):
        assert login(client, "fct_wrong").status_code == 401  # always the same answer, never 429
    delays = project.sleeps
    assert delays and delays == sorted(delays)  # the delay only grows while failures keep coming
    assert max(delays) == 2.0 and all(0 < d <= 2.0 for d in delays)  # capped
    before = len(delays)
    for who in ("human", "agent", "owner"):
        r = login(client, project.tokens[who])  # in the middle of an attack: immediate and accepted
        assert r.status_code == 200 and "set-cookie" in r.headers
    assert len(delays) == before  # a correct token waited for nothing
    # a success does not wash out the failures: the next failure is still at the cap
    assert login(client, "fct_wrong").status_code == 401
    assert delays[-1] == 2.0
    # time does: after ten minutes the score has decayed and a failure is (almost) free
    project.clock.t += 600
    assert login(client, "fct_wrong").status_code == 401
    assert len(delays) == before + 1  # that failure needed no wait at all


def test_an_agent_cannot_lock_the_human_out_by_failing_logins(client: TestClient, project: Project) -> None:
    for _ in range(25):
        login(client, "fct_agent_guess")
    r = login(client, project.tokens["human"])
    assert r.status_code == 200 and r.json()["actor_id"] == "alice"
    assert login(client, project.tokens["agent"]).status_code == 200  # nor the agent's own right token


def test_a_flood_of_sleeping_failures_is_bounded() -> None:
    import asyncio

    from mlops_factory.console.auth import LoginThrottle

    clock = Clock()
    running: list[int] = []
    peak = 0

    async def slow(_d: float) -> None:
        nonlocal peak
        running.append(1)
        peak = max(peak, len(running))
        await asyncio.sleep(0.05)
        running.pop()

    throttle = LoginThrottle(clock=clock, sleep=slow, max_sleepers=4)

    async def main() -> None:
        for _ in range(10):
            throttle.record_failure()  # build up a score so that every failure has a delay
        await asyncio.gather(*(throttle.wait(1.0) for _ in range(50)))

    asyncio.run(main())
    assert peak == 4  # the other 46 were answered at once instead of tying up a thread each


def test_login_audit_rows_are_budgeted_and_summarised(client: TestClient, project: Project) -> None:
    for _ in range(300):
        login(client, "fct_wrong")
    for _ in range(60):
        login(client, project.tokens["human"])
    rows = audit_entries(project)
    denied = [e for e in rows if e.kind == "console_login" and e.outcome == "deny"]
    allowed = [e for e in rows if e.kind == "console_login" and e.outcome == "allow"]
    assert len(denied) == 5 and len(allowed) == 10  # the budgets of one window, not 360 rows
    assert len(rows) == 15
    # the next window writes one summary row per bucket that suppressed something
    project.clock.t += 61
    login(client, "fct_wrong")
    login(client, project.tokens["human"])
    summaries = [e.detail for e in audit_entries(project, "console_login_summary")]
    assert sorted((d["bucket"], d["suppressed"]) for d in summaries) == [
        ("login:alice", 50),
        ("login_failure", 295),
    ]
    assert len(audit_entries(project)) <= 15 + 2 + 2  # + the two summaries and the two new rows
    # an agent's flood does not use up the human's budget (one bucket per actor)
    project.clock.t += 61
    for _ in range(30):
        login(client, project.tokens["agent"])
    before = len(audit_entries(project, "console_login"))
    assert login(client, project.tokens["human"]).status_code == 200
    assert len(audit_entries(project, "console_login")) == before + 1


def test_session_store_keeps_only_a_hash_and_caps_the_sessions_of_each_actor() -> None:
    clock = Clock()
    store = SessionStore(clock=clock, max_per_actor=3)
    human_id, _ = store.create("alice", Role.reviewer, "h")
    ids = [store.create("claude", Role.agent, "h")[0] for _ in range(10)]
    assert store.count("claude") == 3 and store.count("alice") == 1
    assert store.lookup(ids[0]) is None and store.lookup(ids[6]) is None  # the agent's oldest are gone
    assert all(store.lookup(i) is not None for i in ids[7:])
    assert store.lookup(human_id) is not None  # the agent's logins never signed the human out
    assert all(sid not in repr(store._sessions) for sid in ids)  # only hashes are kept
    assert store.lookup(None) is None and store.lookup("") is None and store.lookup("x" * 500) is None


def test_many_agent_logins_do_not_log_the_human_out(client: TestClient, project: Project) -> None:
    headers = signed_in(client, project, "human")
    agent = TestClient(client.app, base_url=BASE)
    for _ in range(40):
        assert login(agent, project.tokens["agent"]).status_code == 200
        agent.cookies.clear()
    assert live(client)
    assert client.post("/api/probe/write", headers=headers).status_code == 200
    agent.close()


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
    good = signed_in(client, project, "human")
    headers = {"X-CSRF-Token": good["X-CSRF-Token"]}
    if origin is not None:
        headers["Origin"] = origin
    for method, path in (
        ("POST", "/api/probe/write"),
        ("DELETE", "/api/session"),
        ("PUT", "/api/me"),
        ("PATCH", "/api/me"),
    ):
        r = client.request(method, path, headers=headers)
        assert r.status_code == 403, (method, origin)
        assert error_code(r) in ("origin_required", "cross_origin")
    # the login is a state change too: a foreign Origin cannot sign a browser in
    client.cookies.clear()
    r = client.post(
        "/api/session",
        json={"token": project.tokens["human"]},
        headers={k: v for k, v in headers.items() if k == "Origin"},
    )
    assert r.status_code == 403 and "set-cookie" not in r.headers
    assert project.calls == []
    assert [e.kind for e in audit_entries(project)] == ["console_login"]  # only the one legitimate sign-in


def test_the_origin_of_the_localhost_name_is_accepted_for_that_host(
    client: TestClient, project: Project
) -> None:
    host = f"localhost:{PORT}"
    r = client.post(
        "/api/session",
        json={"token": project.tokens["human"]},
        headers={"Host": host, "Origin": f"http://{host}"},
    )
    assert r.status_code == 200
    csrf = client.get("/api/csrf", headers={"Host": host}).json()["csrf"]
    r = client.post(
        "/api/probe/write", headers={"Host": host, "Origin": f"http://{host}", "X-CSRF-Token": csrf}
    )
    assert r.status_code == 200 and project.calls == ["alice"]


def test_cross_site_fetch_metadata_is_refused_even_with_a_matching_origin(
    client: TestClient, project: Project
) -> None:
    headers = signed_in(client, project, "human")
    for site in ("cross-site", "same-site"):
        r = client.post("/api/probe/write", headers={**headers, "Sec-Fetch-Site": site})
        assert r.status_code == 403 and error_code(r) == "cross_site"
    assert (
        client.post("/api/probe/write", headers={**headers, "Sec-Fetch-Site": "same-origin"}).status_code
        == 200
    )
    assert project.calls == ["alice"]


def test_csrf_value_is_required_and_bound_to_the_session(client: TestClient, project: Project) -> None:
    good = signed_in(client, project, "human")
    # missing, empty, wrong, a prefix of the right one, and another session's value
    other = TestClient(client.app, base_url=BASE)
    other_headers = signed_in(other, project, "owner")
    for value in (
        None,
        "",
        "wrong",
        good["X-CSRF-Token"][:-1],
        good["X-CSRF-Token"] + "x",
        other_headers["X-CSRF-Token"],
    ):
        headers = dict(ORIGIN)
        if value is not None:
            headers["X-CSRF-Token"] = value
        r = client.post("/api/probe/write", headers=headers)
        assert r.status_code == 403 and error_code(r) == "csrf_invalid", value
        r = client.delete("/api/session", headers=headers)
        assert r.status_code == 403 and error_code(r) == "csrf_invalid"
    assert project.calls == []
    assert live(client)  # the failed logout did not end the session
    assert client.post("/api/probe/write", headers=good).status_code == 200
    # the CSRF value is not accepted from the query string or the body
    r = client.post(
        f"/api/probe/write?csrf={good['X-CSRF-Token']}", headers=ORIGIN, json={"csrf": good["X-CSRF-Token"]}
    )
    assert r.status_code == 403
    assert project.calls == ["alice"]
    other.close()


def test_csrf_value_is_the_same_for_a_session_but_differs_between_sessions(
    client: TestClient, project: Project
) -> None:
    login(client, project.tokens["human"])
    a = client.get("/api/csrf").json()
    assert client.get("/api/csrf").json() == a and a["header"] == "X-CSRF-Token" and len(a["csrf"]) >= 43
    client.cookies.clear()
    login(client, project.tokens["human"])
    assert client.get("/api/csrf").json()["csrf"] != a["csrf"]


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
    for method, path in (("GET", "/api/health"), ("GET", "/api/me"), ("POST", "/api/session"), ("GET", "/")):
        r = client.request(
            method,
            path,
            headers={"Host": host, "Origin": f"http://{host}"},
            json={"token": "x"} if method == "POST" else None,
        )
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
    headers = signed_in(client, project, "human")
    r = client.get("/api/health", headers=[("Host", f"127.0.0.1:{PORT}"), ("Host", "evil.example")])  # type: ignore[arg-type]
    assert r.status_code == 403
    r = client.post(
        "/api/probe/write", headers=[(k, v) for k, v in headers.items()] + [("Origin", "http://evil.example")]
    )  # type: ignore[arg-type]
    assert r.status_code == 403 and project.calls == []


def test_cors_is_never_answered_and_never_added(client: TestClient, project: Project) -> None:
    evil = {
        "Origin": "http://evil.example",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "x-csrf-token",
    }
    signed_in(client, project, "human")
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
    headers = signed_in(client, project, "human")
    big = "x" * (1024 * 1024)  # 1 MiB
    responses = {
        "200 health": client.get("/api/health"),
        "200 me": client.get("/api/me"),
        "404": client.get("/api/missing"),
        "405": client.put("/api/health", headers=headers),
        "422": client.post("/api/session", json={}, headers=ORIGIN),
        "403 origin": client.post("/api/probe/write"),
        "403 csrf": client.post("/api/probe/write", headers=ORIGIN),
        "403 host": client.get("/api/health", headers={"Host": "evil.example"}),
        "413": client.post(
            "/api/session", content=big, headers={**ORIGIN, "Content-Type": "application/json"}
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
    signed_in(client, project, "human")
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
    headers = signed_in(client, project, "human")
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
    # and before any authentication: a stranger cannot make the console read a megabyte either
    client.cookies.clear()
    r = client.post(
        "/api/session", headers={**ORIGIN, "Content-Type": "application/json"}, content=b"x" * 1024 * 1024
    )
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
        "path": "/api/session",
        "raw_path": b"/api/session",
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


def test_a_body_that_does_not_arrive_is_cut_off_with_408_before_authentication(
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
    assert project.calls == [] and audit_entries(project, "console_login") == []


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


def test_the_openapi_route_needs_a_session_only_with_require_login_and_there_is_no_fastapi_docs_route(
    client: TestClient, strict_client: TestClient, project: Project
) -> None:
    r = strict_client.get("/api/openapi.json")
    assert r.status_code == 401 and error_code(r) == "not_authenticated"
    anonymous = client.get("/api/openapi.json")  # reading the API description is a read (ADR-0072)
    assert anonymous.status_code == 200 and anonymous.json()["openapi"].startswith("3.")
    signed_in(client, project, "agent")
    r = client.get("/api/openapi.json")
    assert r.status_code == 200 and r.text == anonymous.text  # the same document for a session
    for c in (client, strict_client):
        for path in ("/docs", "/redoc", "/openapi.json"):
            assert c.get(path).status_code in (401, 404)  # no FastAPI docs route (401: --require-login)
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


# ============================================================================== S2: loopback only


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


@pytest.mark.parametrize("who", ["agent", "service"])
def test_read_only_roles_are_refused_by_the_guard_even_on_a_route_without_require_human(
    client: TestClient, project: Project, who: str
) -> None:
    headers = signed_in(client, project, who)
    for method in ("POST", "PUT", "DELETE"):
        r = client.request(method, "/api/probe/unguarded", headers=headers)  # Origin and CSRF are right
        assert r.status_code == 403 and error_code(r) == "read_only_role", method
    assert project.calls == []  # not one write reached the route
    assert client.get("/leak").status_code == 200  # reads are still allowed
    # the one write a read-only role may make is ending its own session
    assert client.delete("/api/session", headers=headers).status_code == 200
    assert not live(client)


def test_a_human_reaches_the_same_route_the_positive_control(client: TestClient, project: Project) -> None:
    headers = signed_in(client, project, "human")
    assert client.post("/api/probe/unguarded", headers=headers).status_code == 200
    assert project.calls == ["nodep"]


def test_every_path_needs_a_session_except_the_allowlist(strict_client: TestClient, project: Project) -> None:
    client = strict_client  # --require-login: the default deny of ADR-0071
    for path in ("/leak", "/api/probe/cors", "/api/openapi.json", "/", "/index.html", "/anything/else"):
        r = client.get(path)
        assert r.status_code == 401 and error_code(r) == "not_authenticated", path
    assert client.get("/api/health").status_code == 200
    # the same route is served once there is a session
    signed_in(client, project, "agent")
    assert client.get("/leak").status_code == 200 and client.get("/api/probe/cors").status_code == 200


def test_in_the_default_mode_a_get_is_served_and_every_unsafe_method_still_needs_a_session(
    client: TestClient, project: Project
) -> None:
    for path in ("/leak", "/api/probe/cors", "/api/openapi.json"):
        assert client.get(path).status_code == 200, path  # reading is open (ADR-0072)
    for path in ("/", "/index.html", "/anything/else"):
        assert client.get(path).status_code == 404, path  # no bundle: nothing there, and no secret
    for path in ("/leak", "/api/probe/unguarded", "/anything/else"):
        for method in ("POST", "PUT", "PATCH", "DELETE"):
            r = client.request(method, path, headers=ORIGIN)
            assert r.status_code == 401 and error_code(r) == "not_authenticated", (method, path)
    assert project.calls == []


@pytest.mark.parametrize("require_login", [True, False])
def test_the_frontend_shell_is_public_only_when_a_bundle_is_mounted(
    project: Project, tmp_path: Path, require_login: bool
) -> None:
    bundle = tmp_path / "dist"
    bundle.mkdir()
    (bundle / "index.html").write_text("<!doctype html><title>console</title>", encoding="utf-8")
    app = create_app(
        project.root, port=PORT, static_dir=bundle, clock=project.clock, require_login=require_login
    )
    with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
        shell = c.get("/")
        assert shell.status_code == 200 and "console" in shell.text
        assert "default-src 'self'" in shell.headers["content-security-policy"]
        assert c.get("/index.html").status_code == 200
        # under /api: closed with --require-login; otherwise only what a viewer may read (ADR-0072)
        if require_login:
            for path in ("/api/me", "/api/csrf", "/api/openapi.json", "/api/nothing"):
                assert c.get(path).status_code == 401, path
        else:
            assert c.get("/api/me").status_code == 200 and c.get("/api/openapi.json").status_code == 200
            assert c.get("/api/csrf").status_code == 401 and c.get("/api/nothing").status_code == 404
        # every unsafe method stays closed either way
        assert c.post("/index.html", headers=ORIGIN).status_code == 401
        assert c.get("/..%2f..%2fetc/passwd").status_code in (404, 400)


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
def test_a_corrupt_registry_fails_closed_with_a_uniform_503(
    strict_client: TestClient, project: Project, content: str
) -> None:
    """With `--require-login` (every read authenticates), as before. In the default mode the reads fall back
    to the anonymous viewer and every write fails closed with this same 503 (`test_y08_console_open_read`)."""
    client = strict_client
    from mlops_factory.approval.tokens import registry_path

    headers = signed_in(client, project, "human")
    reg = registry_path(project.paths)
    good = reg.read_text(encoding="utf-8")
    reg.write_text(content, encoding="utf-8")
    try:
        for method, path, hdr in (
            ("GET", "/api/me", {}),
            ("POST", "/api/probe/write", headers),
            ("GET", "/api/csrf", {}),
        ):
            r = client.request(method, path, headers=hdr)
            assert r.status_code == 503 and error_code(r) == "registry_unavailable", (path, content)
            assert r.json()["reasons"] == ["the actor registry cannot be read"]
            for header, value in SECURITY_HEADERS.items():  # also on this refusal
                assert r.headers.get(header) == value, header
            assert r.headers["cache-control"] == "no-store"
            text = r.text.lower()
            assert (
                "traceback" not in text
                and str(project.root).lower() not in text
                and "actors.json" not in text
            )
        client.cookies.clear()
        r = login(client, project.tokens["human"])
        assert (
            r.status_code == 503 and error_code(r) == "registry_unavailable" and "set-cookie" not in r.headers
        )
        r = login(client, "fct_wrong")
        assert r.status_code == 503  # nobody is authenticated and nobody is told which token was wrong
        assert client.get("/api/health").status_code == 200  # the public route does not read the registry
        assert project.calls == []
    finally:
        reg.write_text(good, encoding="utf-8")
    assert login(client, project.tokens["human"]).status_code == 200  # a repaired registry works again


def test_a_role_only_edit_of_the_registry_ends_the_session(client: TestClient, project: Project) -> None:
    from mlops_factory.approval.tokens import registry_path

    headers = signed_in(client, project, "human")
    assert client.post("/api/probe/write", headers=headers).status_code == 200
    reg = registry_path(project.paths)
    data = json.loads(reg.read_text(encoding="utf-8"))
    assert data["actors"]["alice"]["role"] == "reviewer"
    data["actors"]["alice"]["role"] = "agent"  # the token hash is unchanged: only the role differs
    reg.write_text(json.dumps(data), encoding="utf-8")
    r = client.post("/api/probe/write", headers=headers)
    assert r.status_code == 401 and error_code(r) == "session_revoked"
    assert not live(client)
    assert project.calls == ["alice"]


def test_the_session_cookie_is_named_after_the_bound_port(client: TestClient, project: Project) -> None:
    r = login(client, project.tokens["human"])
    assert r.headers["set-cookie"].startswith(f"fct_console_{PORT}=")
    assert COOKIE == "fct_console_8300"
    sid = client.cookies.get(COOKIE)
    assert sid
    # a console on another port does not take this console's cookie as its own, nor the reverse
    other = create_app(project.root, port=8301, clock=project.clock)
    try:
        with TestClient(other, base_url="http://127.0.0.1:8301", raise_server_exceptions=False) as oc:
            assert not live(oc, headers={"Cookie": f"{COOKIE}={sid}"})
            r2 = oc.post(
                "/api/session",
                json={"token": project.tokens["human"]},
                headers={"Origin": "http://127.0.0.1:8301"},
            )
            assert r2.headers["set-cookie"].startswith("fct_console_8301=")
    finally:
        other.state.console.close()
    client.cookies.clear()
    assert not live(client, headers={"Cookie": "fct_console_8301=" + sid})


@pytest.mark.parametrize("token", ["\\ud800", "\\udc00abc", "ok\\ud83d", "\\u0000", "\\ud800" * 50])
def test_an_unencodable_token_is_an_ordinary_failed_login(
    client: TestClient, project: Project, token: str
) -> None:
    # JSON allows a lone surrogate escape; it can never be a registered token, so it is a wrong token
    r = client.post(
        "/api/session",
        content=f'{{"token": "{token}"}}'.encode("ascii"),
        headers={**ORIGIN, "Content-Type": "application/json"},
    )
    assert r.status_code == 401 and error_code(r) == "invalid_credentials"
    assert "set-cookie" not in r.headers
    assert [(e.outcome, e.detail) for e in audit_entries(project, "console_login")] == [
        ("deny", {"reason": "invalid_credentials"})
    ]
    # it counts against the throttle like any failure: a second one is already slowed
    client.post(
        "/api/session",
        content=b'{"token": "\\ud800"}',
        headers={**ORIGIN, "Content-Type": "application/json"},
    )
    assert project.sleeps and project.sleeps[0] > 0


def test_a_validation_error_never_echoes_a_client_supplied_key(client: TestClient) -> None:
    leaky = "fct_clientsuppliedkey_abc123"
    for body in (
        {"token": "x", leaky: 1},
        {leaky: {"nested": 1}},
        {"token": "x", "role": "reviewer", leaky: "v"},
    ):
        r = client.post("/api/session", json=body, headers=ORIGIN)
        assert r.status_code == 422 and error_code(r) == "invalid_request"
        assert leaky not in r.text and "reviewer" not in r.text
        assert any("unknown_field" in reason for reason in r.json()["reasons"])
    # the field names the console declares are still named, so the message stays useful
    r = client.post("/api/session", json={}, headers=ORIGIN)
    assert r.json()["reasons"] == ["body.token: missing"]
