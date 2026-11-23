"""Y08-S1 / Y08-S3: reading the console needs no session, and shows what a signed-in actor sees, no more.

The project is the one `factory console-e2e` builds (`console.e2echeck.build_fixture_project`): releases and
permits, prediction records, jobs, a budget, pipeline and search events, the kill switch, with CANARY strings
(fake raw SMS text, image bytes, customer history, evaluation labels, a secret, job payloads, model
outputs, the kill-switch reason) and HOSTILE markup planted where such data could live. The app is the real
`create_app(routers=operation_routers())`, called over `TestClient` on the loopback Host.

S1: every GET route of the app (found in the app object and in its OpenAPI document, plus the hidden
`/api/openapi.json`) is 200 with no session, with the same body as for a human and for the agent, and not one
canary, actor token, hostile markup or project path is in a body, a header or an error; a read leaves the
approval audit and the ledger as they were.
S3: the Host check still answers first (a rebinding Host is a 403 for every read), no `Access-Control-*`
header exists, and an app built with `require_login=True` is the default deny again (every read but
`/api/health` is a 401) while giving the same content after login.

Also checked: a write over the real operation routes stays closed to the anonymous viewer (401, nothing
changes in the ledger) and to the agent (403), and `GET /api/me` differs between the viewer and a session.
"""

from __future__ import annotations

import copy
import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from mlops_factory.approval.audit import AuditTrail
from mlops_factory.console import e2echeck as e2e
from mlops_factory.console.app import create_app, dump_openapi, openapi_document
from mlops_factory.console.auth import ANONYMOUS_ACTOR_ID
from mlops_factory.console.readmodels.dashboard import ReadModels
from mlops_factory.console.routes import operation_routers
from mlops_factory.control.db import connect

PORT = 8300
BASE = f"http://127.0.0.1:{PORT}"
ORIGIN = {"Origin": BASE}
REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Iterator[e2e.FixtureProject]:
    from mlops_factory.testing.kits.approval import shared_template

    built = e2e.build_fixture_project(
        tmp_path_factory.mktemp("y08-world"),
        template=shared_template(tmp_path_factory),
        kill_switch=True,
    )
    try:
        yield built
    finally:
        built.close()


def _app(project: e2e.FixtureProject, **kw: Any) -> Any:
    app = create_app(project.root, port=PORT, routers=operation_routers(), **kw)
    # one cached read model for every client of the app, so two reads of one route are the same document
    app.state.read_models = ReadModels(project.paths, ttl_s=1e9)
    return app


@pytest.fixture(scope="module")
def app(project: e2e.FixtureProject) -> Iterator[Any]:
    app = _app(project)
    yield app
    app.state.console.close()


@pytest.fixture(scope="module")
def strict_app(project: e2e.FixtureProject, app: Any) -> Iterator[Any]:
    strict = _app(project, require_login=True)
    strict.state.read_models = app.state.read_models  # the same documents as the open app
    yield strict
    strict.state.console.close()


def client_of(app: Any) -> TestClient:
    return TestClient(app, base_url=BASE, raise_server_exceptions=False)


def signed_in(app: Any, token: str) -> TestClient:
    c = client_of(app)
    r = c.post("/api/session", json={"token": token}, headers=ORIGIN)
    assert r.status_code == 200, r.text
    return c


@pytest.fixture(scope="module")
def anonymous(app: Any) -> Iterator[TestClient]:
    with client_of(app) as c:
        yield c


@pytest.fixture(scope="module")
def human(app: Any, project: e2e.FixtureProject) -> Iterator[TestClient]:
    with signed_in(app, project.tokens["human"]) as c:
        yield c


@pytest.fixture(scope="module")
def agent(app: Any, project: e2e.FixtureProject) -> Iterator[TestClient]:
    with signed_in(app, project.tokens["agent"]) as c:
        yield c


# ----------------------------------------------------------------------------- the routes, enumerated


def flatten(routes: Any, prefix: str = "") -> set[tuple[str, str]]:
    """Every (method, path) of a router's routes, descending into the routers it includes."""
    found: set[tuple[str, str]] = set()
    for route in routes:
        inner = getattr(route, "original_router", None)
        if inner is not None:
            extra = getattr(getattr(route, "include_context", None), "prefix", "") or ""
            found |= flatten(inner.routes, prefix + extra)
        elif isinstance(route, APIRoute):
            found |= {(m, prefix + route.path) for m in route.methods}
    return found


def api_routes(app: Any) -> set[tuple[str, str]]:
    return flatten(app.routes)


def read_paths(app: Any, project: e2e.FixtureProject) -> list[str]:
    """Every GET path of the app object (the digest route once per candidate), the OpenAPI document's too."""
    in_app = sorted({p for (m, p) in api_routes(app) if m == "GET"} | {"/api/openapi.json"})
    doc = app.openapi()
    in_doc = {p for p, ops in doc["paths"].items() if "get" in ops}
    assert in_doc | {"/api/openapi.json"} == set(in_app), "the app and its OpenAPI document disagree"
    out: list[str] = []
    for path in in_app:
        if "{digest}" in path:
            out += [path.replace("{digest}", d) for d in project.candidates]
        else:
            out.append(path)
    return out


def write_routes(app: Any) -> list[tuple[str, str]]:
    return sorted((m, p) for (m, p) in api_routes(app) if m not in ("GET", "HEAD") and p != "/api/session")


QUERIES: list[dict[str, Any]] = [{}, {"limit": 100}, {"limit": 1, "offset": 1}, {"case": "anomaly"}]


def queries_for(path: str) -> list[dict[str, Any]]:
    return [q for q in QUERIES if not ("case" in q and "candidates" not in path and "jobs" not in path)]


# fields that carry the time of the answer rather than its content
VOLATILE = {"generated_at", "now", "as_of", "age_s", "expires_in_s", "taken_at"}


def normal(value: Any) -> Any:
    """The answer with the clock removed (the same project read twice differs only in when it was read)."""
    if isinstance(value, dict):
        return {k: normal(v) for k, v in value.items() if k not in VOLATILE}
    if isinstance(value, list):
        return [normal(v) for v in value]
    return value


def everything(r: Any) -> str:
    head = "\n".join(f"{k}: {v}" for k, v in r.headers.items())
    return f"{r.text}\n{head}"


def forbidden(project: e2e.FixtureProject) -> dict[str, str]:
    out = project.secrets()
    out.update({f"hostile:{k}": v for k, v in e2e.HOSTILE.items()})
    return out


def assert_clean(project: e2e.FixtureProject, where: str, r: Any) -> None:
    found = e2e.scan_texts({where: everything(r)}, forbidden(project))
    assert not found, found
    low = r.text.lower()
    for needle in ("sms_text", "messages.csv", "api-token", "labels.csv", "traceback"):
        assert needle not in low, f"{needle!r} in {where}"


# ============================================================================== S1: open, the same, clean


def test_every_read_route_is_200_without_a_session(
    app: Any, project: e2e.FixtureProject, anonymous: TestClient
) -> None:
    paths = read_paths(app, project)
    assert len(paths) >= 20, paths  # the read API, the workflow views, me
    assert "/api/openapi.json" in paths and "/api/me" in paths and "/api/csrf" in paths
    for path in paths:
        if path == "/api/csrf":
            continue  # a CSRF value belongs to a session: the viewer has none (checked below)
        for q in queries_for(path):
            r = anonymous.get(path, params=q)
            assert r.status_code == 200, (path, q, r.status_code, r.text[:200])
            assert "set-cookie" not in r.headers, path
    assert not anonymous.cookies
    r = anonymous.get("/api/csrf")
    assert r.status_code == 401 and r.json()["error"] == "not_authenticated"
    assert anonymous.get("/api/health").status_code == 200


@pytest.mark.parametrize("who", ["human", "agent"])
def test_the_viewer_sees_what_a_signed_in_actor_sees(
    who: str,
    app: Any,
    project: e2e.FixtureProject,
    anonymous: TestClient,
    human: TestClient,
    agent: TestClient,
) -> None:
    other = {"human": human, "agent": agent}[who]
    seen = 0
    for path in read_paths(app, project):
        if path in ("/api/me", "/api/csrf"):
            continue  # who is asking, by design
        for q in queries_for(path):
            a, b = anonymous.get(path, params=q), other.get(path, params=q)
            assert a.status_code == b.status_code == 200, (path, q, a.status_code, b.status_code)
            assert a.headers["content-type"] == b.headers["content-type"]
            if path == "/api/openapi.json":
                assert a.text == b.text  # byte for byte
            else:
                assert normal(a.json()) == normal(b.json()), (who, path, q)
            seen += 1
    assert seen >= 40
    # error answers are the same too: a 404, a 405 and a 422 say the same thing to everyone
    for method, path, params in (
        ("GET", "/api/nowhere", {}),
        ("GET", "/api/candidates/not-a-digest", {}),
        ("GET", "/api/candidates", {"limit": "x"}),
        ("GET", "/api/candidates", {"unknown": "1"}),
        ("HEAD", "/api/overview", {}),
        ("HEAD", "/api/health", {}),
    ):
        a, b = anonymous.request(method, path, params=params), other.request(method, path, params=params)
        assert a.status_code == b.status_code, (method, path)
        assert a.content == b.content, (method, path)


def test_nothing_secret_is_in_any_anonymous_response(
    app: Any, project: e2e.FixtureProject, anonymous: TestClient
) -> None:
    seen = 0
    for path in read_paths(app, project):
        for q in queries_for(path):
            r = anonymous.get(path, params=q)
            assert_clean(project, f"GET {path} {q}", r)
            seen += 1
    assert seen >= 40
    # the secrets were planted: the scan is not vacuous (they are in the ledger and on disk)
    conn = sqlite3.connect(f"file:{project.paths.control_db}?mode=ro", uri=True)
    try:
        dump = ""
        for table in ("jobs", "flags", "budgets", "pred_events", "prediction_events"):
            try:
                dump += json.dumps(conn.execute(f"SELECT * FROM {table}").fetchall(), default=str)
            except sqlite3.Error:
                continue
    finally:
        conn.close()
    assert e2e.KILL_REASON_SEEDED in dump
    assert (project.root / ".factory/secrets/api-token.txt").is_file()
    # error answers never echo the input, the canaries or the tokens either
    canary = e2e.CANARIES["sms"]
    token = project.tokens["human"]
    for path, params in (
        (f"/api/{canary}", {}),
        (f"/api/candidates/{canary}", {}),
        ("/api/candidates", {"limit": canary}),
        ("/api/candidates", {canary: token}),
        ("/api/ledger/jobs", {"state": token}),
        ("/api/overview/" + token, {}),
    ):
        r = anonymous.get(path, params=params)
        assert r.status_code in (404, 405, 422), (path, r.status_code)
        assert set(r.json()) == {"error", "reasons"}
        assert_clean(project, f"error {path}", r)
    r = anonymous.get("/api/me", headers={"Authorization": f"Bearer {token}", "X-Api-Key": token})
    assert_clean(project, "me with a token header", r)  # a token in a header is not read and not echoed


def test_the_viewer_is_told_apart_by_me(
    anonymous: TestClient, human: TestClient, agent: TestClient, project: e2e.FixtureProject
) -> None:
    a, h, g = (c.get("/api/me").json() for c in (anonymous, human, agent))
    assert a["authenticated"] is False and a["read_only"] is True and a["actor_id"] == "(anonymous)"
    assert a["role"] is None  # no role is shown for a viewer
    assert a["expires_in_s"] == 0
    assert (
        h["authenticated"] is True
        and h["read_only"] is False
        and h["actor_id"] != "(anonymous)"
        and h["role"] is not None
    )
    assert (
        g["authenticated"] is True
        and g["read_only"] is True
        and g["actor_id"] != "(anonymous)"
        and g["role"] == "agent"
    )
    assert {h["actor_id"], g["actor_id"]} & {a["actor_id"]} == set()
    assert h["role"] != g["role"]
    for c in (anonymous, human, agent):
        assert_clean(project, "me", c.get("/api/me"))


def test_a_read_changes_neither_the_audit_nor_the_ledger(
    app: Any, project: e2e.FixtureProject, anonymous: TestClient
) -> None:
    def state() -> tuple[int, list[Any], dict[str, int]]:
        conn = connect(project.paths.control_db)
        try:
            entries = AuditTrail(conn).entries()
            counts = {
                row[0]: conn.execute(f'SELECT count(*) FROM "{row[0]}"').fetchone()[0]
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                if not row[0].startswith("sqlite_")
            }
            return len(entries), [e.actor_id for e in entries], counts
        finally:
            conn.close()

    before = state()
    for path in read_paths(app, project):
        anonymous.get(path)
        anonymous.head(path)
    after = state()
    assert after == before
    assert ANONYMOUS_ACTOR_ID not in after[1] and "anonymous" not in after[1]


# ============================================================================== the GET allowlist

# Every GET route of the console is readable by anyone who reaches it (ADR-0072: there is no default deny
# for a read any more), so a GET route must have NO side effect: it writes no ledger row, no audit row, no
# file, and starts no process. The set below is the reviewed one. A route added to the app that is not in
# it fails `test_the_get_routes_are_the_reviewed_allowlist`, whose message says what to do.
REVIEWED_GET_ROUTES = frozenset(
    {
        "/api/async-jobs",
        "/api/batch-jobs",
        "/api/candidates",
        "/api/candidates/{digest}",
        "/api/cases",
        "/api/csrf",  # a real session's own CSRF value; a viewer gets 401
        "/api/development",
        "/api/drift",
        "/api/feedback",
        "/api/health",
        "/api/inference",
        "/api/kill-switch",
        "/api/ledger/budget",
        "/api/ledger/jobs",
        "/api/me",
        "/api/openapi.json",
        "/api/overview",
        "/api/pipelines",
        "/api/releases",
        "/api/releases/experiments",
        "/api/releases/operations",
        "/api/releases/permits",
        "/api/review-queue",
        "/api/tuning",
    }
)
HEAD_ROUTES = frozenset({"/api/health"})  # the only route that answers HEAD (the others are 405)


def test_the_get_routes_are_the_reviewed_allowlist(app: Any) -> None:
    found = {p for (m, p) in api_routes(app) if m == "GET"}
    head = {p for (m, p) in api_routes(app) if m == "HEAD"}
    hint = (
        "a GET route is readable without a login (ADR-0072). Before adding it to REVIEWED_GET_ROUTES, check "
        "that "
        "it has no side effect: it writes no ledger or audit row and no file, and starts no process "
        "(use POST with the human role for anything that changes state), and that its response model "
        "carries no raw data"
    )
    assert not (found - REVIEWED_GET_ROUTES), (
        f"new GET route(s) {sorted(found - REVIEWED_GET_ROUTES)}: {hint}"
    )
    assert not (REVIEWED_GET_ROUTES - found), (
        f"reviewed GET route(s) gone: {sorted(REVIEWED_GET_ROUTES - found)}"
    )
    assert head == HEAD_ROUTES, f"HEAD routes {sorted(head)}: only /api/health answers HEAD; {hint}"
    # no other method hides on a GET path under /api that a viewer could reach: every non-GET route is a
    # write (guarded by the session and the human role, `test_every_write_route_is_closed...`)
    others = {(m, p) for (m, p) in api_routes(app) if m not in ("GET", "HEAD")}
    assert {m for (m, _p) in others} <= {"POST", "PUT", "PATCH", "DELETE"}


def _file_digests(root: Path) -> dict[str, str]:
    import hashlib

    out: dict[str, str] = {}
    for f in sorted(root.rglob("*")):
        if f.is_file() and not f.name.endswith(("-shm", "-wal")):
            out[str(f.relative_to(root))] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


def test_every_allowlisted_get_leaves_the_factory_directory_unchanged_and_starts_no_process(
    app: Any, project: e2e.FixtureProject, anonymous: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import subprocess

    paths = read_paths(app, project)
    assert {p.replace(c, "{digest}") for p in paths for c in project.candidates} >= REVIEWED_GET_ROUTES
    anonymous.get("/api/overview")  # warm: the read models build their caches on first use
    before_files = _file_digests(project.paths.factory)
    assert len(before_files) >= 5 and any(k.endswith("control.sqlite") for k in before_files)  # not vacuous

    def no_process(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("a GET started a process")

    monkeypatch.setattr(subprocess.Popen, "__init__", no_process)
    monkeypatch.setattr(os, "system", no_process)
    monkeypatch.setattr(os, "posix_spawn", no_process)
    monkeypatch.setattr(os, "fork", no_process)
    statuses = []
    for path in paths:
        for q in queries_for(path):
            statuses.append(anonymous.get(path, params=q).status_code)
            anonymous.head(path, params=q)
    assert statuses.count(200) >= 40 and all(s in (200, 401, 422) for s in statuses)
    assert _file_digests(project.paths.factory) == before_files  # no file written, changed or removed


# ============================================================================== S3: Host, CORS, require-login


def test_a_rebinding_host_is_refused_for_every_read(
    app: Any, project: e2e.FixtureProject, anonymous: TestClient
) -> None:
    for host in ("evil.example", f"evil.example:{PORT}", f"127.0.0.1.evil.example:{PORT}", "127.0.0.1:1"):
        for path in [*read_paths(app, project), "/", "/api/health"]:
            r = anonymous.get(path, headers={"Host": host})
            assert r.status_code == 403 and r.json()["error"] == "bad_host", (host, path, r.status_code)
            assert_clean(project, "bad_host", r)


def test_no_cors_header_anywhere_for_a_foreign_origin(
    app: Any, project: e2e.FixtureProject, anonymous: TestClient
) -> None:
    foreign = {"Origin": "http://evil.example"}
    for path in read_paths(app, project):
        if path == "/api/csrf":
            continue  # no CSRF value for a viewer (401): the headers below are checked on that answer too
        r = anonymous.get(path, headers=foreign)
        assert r.status_code == 200, path
        assert not any(k.lower().startswith("access-control-") for k in r.headers), path
        assert "default-src 'self'" in r.headers["content-security-policy"]
    r = anonymous.get("/api/csrf", headers=foreign)
    assert r.status_code == 401 and not any(k.lower().startswith("access-control-") for k in r.headers)
    pre = anonymous.options("/api/overview", headers={**foreign, "Access-Control-Request-Method": "GET"})
    assert not any(k.lower().startswith("access-control-") for k in pre.headers)


def test_require_login_is_the_default_deny_again_and_gives_the_same_content(
    app: Any, strict_app: Any, project: e2e.FixtureProject, human: TestClient
) -> None:
    paths = read_paths(strict_app, project)
    with client_of(strict_app) as stranger:
        assert stranger.get("/api/health").status_code == 200
        for path in [p for p in paths if p != "/api/health"] + ["/api/nowhere"]:
            r = stranger.get(path)
            assert r.status_code == 401 and r.json()["error"] == "not_authenticated", path
            assert_clean(project, "strict stranger", r)
        assert stranger.head("/api/overview").status_code == 401
        assert stranger.get("/api/me", headers={"Host": "evil.example"}).status_code == 403  # Host first
    with signed_in(strict_app, project.tokens["human"]) as logged:
        for path in paths:
            if path in ("/api/me", "/api/csrf"):
                continue
            r = logged.get(path)
            assert r.status_code == 200, path
            assert normal(r.json() if path != "/api/openapi.json" else {}) == normal(
                human.get(path).json() if path != "/api/openapi.json" else {}
            ), path
        assert logged.get("/api/me").json()["authenticated"] is True


# ============================================================================== writes stay closed


def test_every_write_route_is_closed_to_the_viewer_and_the_agent(
    app: Any, project: e2e.FixtureProject, anonymous: TestClient, agent: TestClient
) -> None:
    writes = write_routes(app)
    assert len(writes) >= 6, writes  # the operations of Y06
    flag_before = normal(anonymous.get("/api/kill-switch").json())
    jobs_before = normal(anonymous.get("/api/ledger/jobs").json()["items"])
    csrf = {**ORIGIN, "X-CSRF-Token": agent.get("/api/csrf").json()["csrf"]}
    for method, path in writes:
        concrete = path.replace("{digest}", project.candidates[0]).replace("{id}", "x")
        r = anonymous.request(method, concrete, headers=ORIGIN, json={})
        assert r.status_code == 401 and r.json()["error"] == "not_authenticated", (method, path)
        r = anonymous.request(method, concrete, json={})  # no Origin: refused before anything else
        assert r.status_code == 403 and r.json()["error"] == "origin_required", (method, path)
        r = anonymous.request(
            method, concrete, headers={**ORIGIN, "X-CSRF-Token": csrf["X-CSRF-Token"]}, json={}
        )
        assert r.status_code == 401, (method, path)  # the agent's CSRF value is not a session either
        r = agent.request(method, concrete, headers=csrf, json={})
        assert r.status_code == 403 and r.json()["error"] == "read_only_role", (method, path)
    assert normal(anonymous.get("/api/kill-switch").json()) == flag_before  # nothing changed
    assert (
        normal(anonymous.get("/api/ledger/jobs").json()["items"]) == jobs_before
    )  # (the file grew: the agent's refusals are audited)
    conn = connect(project.paths.control_db)
    try:
        assert ANONYMOUS_ACTOR_ID not in [e.actor_id for e in AuditTrail(conn).entries()]
    finally:
        conn.close()


# ============================================================================== the OpenAPI document


def _diff(a: Any, b: Any, path: tuple[str, ...] = ()) -> list[tuple[str, ...]]:
    if isinstance(a, dict) and isinstance(b, dict):
        out: list[tuple[str, ...]] = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append((*path, str(k)))
            else:
                out += _diff(a[k], b[k], (*path, str(k)))
        return out
    return [] if a == b else [path]


def test_the_openapi_document_differs_from_the_committed_one_only_in_me_response() -> None:
    """The routes and schemas are the ones the generated client was made from, but `MeResponse` (which gained
    `authenticated`). Once the committed document is regenerated (Y09) the difference is empty."""
    committed = json.loads((REPO / "console" / "openapi.json").read_text(encoding="utf-8"))
    now = copy.deepcopy(openapi_document())
    differing = _diff(committed, json.loads(dump_openapi(now)))
    assert all(p[:3] == ("components", "schemas", "MeResponse") for p in differing), differing
    me = now["components"]["schemas"]["MeResponse"]
    assert me["properties"]["authenticated"]["type"] == "boolean"
    assert "authenticated" in me["required"]
    assert set(me["properties"]) == {"actor_id", "role", "read_only", "expires_in_s", "authenticated"}
