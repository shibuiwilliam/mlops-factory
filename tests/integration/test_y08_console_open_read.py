"""Y08-S1 / Y08-S3 under the no-login contract (Y20): reading the console needs nothing, and every reader sees
the same.

The project is the one `factory console-e2e` builds (`console.e2echeck.build_fixture_project`): releases and
permits, prediction records, jobs, a budget, pipeline and search events, the kill switch, with CANARY strings
(fake raw SMS text, image bytes, customer history, evaluation labels, a secret, job payloads, model
outputs, the kill-switch reason) and HOSTILE markup planted where such data could live. The app is the real
`create_app(routers=operation_routers())`, called over `TestClient` on the loopback Host.

S1: every GET route of the app (found in the app object and in its OpenAPI document, plus the hidden
`/api/openapi.json`) is 200 with nothing (no login, no token, no cookie), with the same body for a
stranger, for
a page that holds the CSRF cookie and for a request that carries a registered actor token (the token is
data, not
a login), and not one canary, actor token, hostile markup or project path is in a body, a header or an
error; a
read leaves the approval audit and the ledger as they were.
S3: the Host check still answers first (a rebinding Host is a 403 for every read) and no `Access-Control-*`
header exists. `GET /api/me` says who the operations run as, or why nobody can operate.

Also checked: every write over the real operation routes stays closed to a request without the console's CSRF
value, and (this project has several humans, so no operating subject) to a request that has it, and nothing
changes in the ledger.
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


def client_of(app: Any) -> TestClient:
    return TestClient(app, base_url=BASE, raise_server_exceptions=False)


@pytest.fixture(scope="module")
def operating(project: e2e.FixtureProject) -> Iterator[Any]:
    """The same project, the console started `--as operator` (the fixture has three human actors)."""
    app = _app(project, operate_as=e2e.OPERATOR)
    yield app
    app.state.console.close()


@pytest.fixture(scope="module")
def anonymous(app: Any) -> Iterator[TestClient]:
    """A stranger: no cookie, no header."""
    with client_of(app) as c:
        yield c


@pytest.fixture(scope="module")
def page(app: Any) -> Iterator[TestClient]:
    """A page of the console: it fetched the CSRF value, so its jar holds the cookie."""
    with client_of(app) as c:
        assert c.get("/api/csrf").status_code == 200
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
    from mlops_factory.console.readmodels.scope import ROUTE_CLASSES

    out: list[str] = []
    for path in in_app:
        if "{digest}" in path:
            out += [path.replace("{digest}", d) for d in project.candidates]
        elif "{" in path:
            # a route addressed by an id (the `by_id` class: Y18's six) with one real id of the fixture
            assert ROUTE_CLASSES[path] == "by_id", f"{path}: a templated route that is not addressed by an id"
            out.append(by_id_path(path, project))
        else:
            out.append(path)
    return out


def by_id_path(path: str, project: e2e.FixtureProject) -> str:
    """A route addressed by an id, with a real id of the fixture project (every one of them answers 200)."""
    conn = sqlite3.connect(project.paths.control_db)
    try:
        job = conn.execute("SELECT job_id FROM jobs ORDER BY created_at LIMIT 1").fetchone()[0]
    finally:
        conn.close()
    ids = {
        "{case}": "anomaly_demo",
        "{release}": project.release_id,
        "{permit}": project.permits["fresh"],
        "{workflow}": "pipeline-anomaly_demo-0000000007-0000000007-000000007",
        "{run}": project.quick_run,
        "{experiment}": project.tracking_experiment,
        "{mlrun}": project.tracking_run,
        "{report}": project.reports[0],  # (Y33)
        "{digest}": project.candidates[0],  # (Y33: the dev metrics of a candidate)
        "{request}": "req-y07-forecast",
        "{loop}": "exploop-req-y07-forecast-1",  # (Y34)
        "{job}": job,
    }
    for placeholder, value in ids.items():
        path = path.replace(placeholder, value)
    assert "{" not in path, path
    return path


def write_routes(app: Any) -> list[tuple[str, str]]:
    return sorted((m, p) for (m, p) in api_routes(app) if m not in ("GET", "HEAD") and p != "/api/session")


QUERIES: list[dict[str, Any]] = [{}, {"limit": 100}, {"limit": 1, "offset": 1}, {"case": "anomaly_demo"}]


def is_by_id_path(path: str) -> bool:
    """Whether a concrete path is a route of the `by_id` class (`ROUTE_CLASSES`): the template, any id."""
    import re

    from mlops_factory.console.readmodels.scope import ROUTE_CLASSES

    lists_under_releases = {"/api/releases/operations", "/api/releases/permits", "/api/releases/experiments"}
    lists = lists_under_releases | {"/api/evaluations/intakes"}  # (Y33: a list beside a report's route)
    return path not in lists and any(
        kind == "by_id" and re.fullmatch(re.sub(r"\{[a-z]+\}", "[^/]+", template), path) is not None
        for template, kind in ROUTE_CLASSES.items()
    )


def queries_for(path: str) -> list[dict[str, Any]]:
    if is_by_id_path(path):
        return [
            {}
        ]  # (a route addressed by an id accepts no query parameter: `test_a_route_addressed_by_an_id...`)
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


def test_every_read_route_is_200_with_nothing(
    app: Any, project: e2e.FixtureProject, anonymous: TestClient
) -> None:
    paths = read_paths(app, project)
    assert len(paths) >= 20, paths  # the read API, the workflow views, me
    assert "/api/openapi.json" in paths and "/api/me" in paths and "/api/csrf" in paths
    for path in paths:
        for q in queries_for(path):
            r = anonymous.get(path, params=q)
            assert r.status_code == 200, (path, q, r.status_code, r.text[:200])
            # a read never starts anything; the CSRF value's own route sets its cookie and nothing else does
            assert ("set-cookie" in r.headers) == (path == "/api/csrf"), path
    assert anonymous.get("/api/health").status_code == 200


@pytest.mark.parametrize("who", ["page", "token"])
def test_every_reader_sees_the_same(
    who: str,
    app: Any,
    project: e2e.FixtureProject,
    anonymous: TestClient,
    page: TestClient,
) -> None:
    """A page with the CSRF cookie, and a request that carries a registered actor token (the human's and the
    agent's: the token is data, not a login), are answered as a stranger is, byte for byte."""
    token_headers = {
        "Authorization": f"Bearer {project.tokens['human']}",
        "X-Actor-Token": project.tokens["agent"],
    }
    seen = 0
    for path in read_paths(app, project):
        if path == "/api/csrf":
            continue  # (its answer is this start's value for everybody, checked below)
        for q in queries_for(path):
            a = anonymous.get(path, params=q)
            b = (
                page.get(path, params=q)
                if who == "page"
                else anonymous.get(path, params=q, headers=token_headers)
            )
            assert a.status_code == b.status_code == 200, (path, q, a.status_code, b.status_code)
            assert a.headers["content-type"] == b.headers["content-type"]
            if path == "/api/openapi.json":
                assert a.text == b.text  # byte for byte
            else:
                assert normal(a.json()) == normal(b.json()), (who, path, q)
            seen += 1
    assert seen >= 40
    assert anonymous.get("/api/csrf").json() == page.get("/api/csrf").json()  # one value per start
    # error answers are the same too: a 404, a 405 and a 422 say the same thing to everyone
    for method, path, params in (
        ("GET", "/api/nowhere", {}),
        ("GET", "/api/candidates/not-a-digest", {}),
        ("GET", "/api/candidates", {"limit": "x"}),
        ("GET", "/api/candidates", {"unknown": "1"}),
        ("HEAD", "/api/overview", {}),
        ("HEAD", "/api/health", {}),
    ):
        a, b = anonymous.request(method, path, params=params), page.request(method, path, params=params)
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


def test_me_says_who_the_operations_run_as_or_why_nobody_can_operate(
    app: Any, operating: Any, anonymous: TestClient, project: e2e.FixtureProject
) -> None:
    # three human actors are registered and no `--as` was given: the console reads and does not operate
    me = anonymous.get("/api/me").json()
    assert me == {
        "can_operate": False,
        "actor_id": None,
        "role": None,
        "read_only": True,
        "reason": "several_human_actors",
        "remedies": ["factory console serve --as <actor-id>"],
        "auto_selected": False,
    }
    # started `--as operator`: the operations run as that actor, for every reader the same
    with client_of(operating) as c:
        me = c.get("/api/me").json()
        assert me["can_operate"] is True and me["actor_id"] == e2e.OPERATOR and me["role"] == "model_operator"
        assert me["read_only"] is False and me["reason"] is None and me["remedies"] == []
        assert c.get("/api/me", headers={"Authorization": f"Bearer {project.tokens['agent']}"}).json() == me
    for r in (anonymous.get("/api/me"),):
        assert_clean(project, "me", r)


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
    assert "(anonymous)" not in after[1] and "anonymous" not in after[1]  # a reader is never an actor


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
        "/api/cases/{case}",
        "/api/csrf",  # a real session's own CSRF value; a viewer gets 401
        "/api/development",
        "/api/drift",
        "/api/experiments/{request}",
        "/api/feedback",
        "/api/health",
        "/api/inference",
        "/api/jobs/{job}",
        "/api/kill-switch",
        "/api/ledger/budget",
        "/api/ledger/jobs",
        "/api/me",
        "/api/openapi.json",
        "/api/overview",
        "/api/permits/{permit}",
        "/api/pipelines",
        "/api/pipelines/{workflow}",
        "/api/releases",
        "/api/releases/{release}",
        "/api/releases/experiments",
        "/api/releases/operations",
        "/api/releases/permits",
        "/api/activity",  # (Y37; read only: no file, row or process)
        "/api/activity/recent",
        "/api/activity/now",  # (Y39; a light read of what is running: no file, row or process)
        "/api/data/cards",  # (Y35)
        "/api/data/manifests",
        "/api/data/runs",
        "/api/inference/by-backend",  # (Y36)
        "/api/inference/by-candidate",
        "/api/inference/by-release",
        "/api/inference/explanations",
        "/api/inference/job-summary",
        "/api/development/{loop}",  # (Y34)
        "/api/devmetrics/{digest}",  # (Y33)
        "/api/evaluations",
        "/api/evaluations/intakes",
        "/api/evaluations/{report}",
        "/api/quick",
        "/api/quick/{run}",
        "/api/tracking",
        "/api/tracking/experiments/{experiment}",
        "/api/tracking/models",
        "/api/tracking/server",  # Y41: reads a record file and a process; nothing is written or started
        "/api/temporal/server",  # Y42: reads a record file and a process; nothing is written or started
        "/api/tracking/runs",
        "/api/tracking/runs/{mlrun}",
        "/api/review-queue",
        "/api/tuning",
    }
)
HEAD_ROUTES = frozenset({"/api/health"})  # the only route that answers HEAD (the others are 405)


def test_a_route_addressed_by_an_id_refuses_every_query_parameter(
    app: Any, project: e2e.FixtureProject, anonymous: TestClient
) -> None:
    by_id = [p for p in read_paths(app, project) if is_by_id_path(p)]
    assert len(by_id) >= 9, by_id  # a candidate each (three) and the six detail routes
    for path in by_id:
        assert anonymous.get(path).status_code == 200, path
        for query in [*QUERIES[1:], {"project": "anomaly_demo"}, {"model": "iforest"}, {"project": "bogus"}]:
            r = anonymous.get(path, params=query)
            assert r.status_code == 422 and r.json()["error"] == "invalid_request", (
                path,
                query,
                r.status_code,
            )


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


def test_activity_now_is_a_get_only_read_with_a_closed_answer(app: Any, anonymous: TestClient) -> None:
    """Y39-S2: the light read of what is running answers a viewer, accepts no other method, and its answer
    model has no field that can hold a reason, an argument, a path or a value."""
    methods = {m for (m, p) in api_routes(app) if p == "/api/activity/now"}
    assert methods == {"GET"}, methods
    assert anonymous.get("/api/activity/now").status_code == 200
    for method in ("post", "put", "patch", "delete"):
        assert getattr(anonymous, method)("/api/activity/now").status_code in (401, 403, 405), method
    schemas = app.openapi()["components"]["schemas"]
    fields = {
        name: set(schemas[name]["properties"])
        for name in ("ActivityNowResponse", "ActivityNowItem", "ActivityNowStore")
    }
    forbidden = {"reason", "args", "arguments", "argv", "path", "value", "detail", "message", "error", "text"}
    for name, names in fields.items():
        assert not names & forbidden, (name, names & forbidden)
    assert fields["ActivityNowItem"] == {
        "kind",
        "phase",
        "run_state",
        "started_at",
        "ended_at",
        "case",
        "resource_kind",
        "resource_id",
        "source_ids",
    }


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
    folded = {p.replace(c, "{digest}") for p in paths for c in project.candidates}
    from mlops_factory.console.readmodels.scope import ROUTE_CLASSES

    by_id = {
        t: by_id_path(t, project)
        for t, kind in ROUTE_CLASSES.items()
        if kind == "by_id" and t != "/api/candidates/{digest}"
    }
    folded |= set(by_id)  # (each concrete id path above is the route it came from)
    assert set(by_id.values()) <= set(paths)
    assert folded >= REVIEWED_GET_ROUTES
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


# ============================================================================== S3: Host, CORS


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
        r = anonymous.get(path, headers=foreign)
        assert r.status_code == 200, path
        assert not any(k.lower().startswith("access-control-") for k in r.headers), path
        assert "default-src 'self'" in r.headers["content-security-policy"]
    pre = anonymous.options("/api/overview", headers={**foreign, "Access-Control-Request-Method": "GET"})
    assert not any(k.lower().startswith("access-control-") for k in pre.headers)


# ============================================================================== writes stay closed


def test_every_write_route_is_closed_without_the_csrf_value_and_without_a_subject(
    app: Any, project: e2e.FixtureProject, anonymous: TestClient, page: TestClient
) -> None:
    writes = write_routes(app)
    assert len(writes) >= 5, writes  # the operations: stop, resume, cancel job and workflow, review
    assert not [w for w in writes if "permit" in w[1] or "session" in w[1]], writes
    flag_before = normal(anonymous.get("/api/kill-switch").json())
    jobs_before = normal(anonymous.get("/api/ledger/jobs").json()["items"])
    csrf = {**ORIGIN, "X-CSRF-Token": page.get("/api/csrf").json()["csrf"]}
    for method, path in writes:
        concrete = path.replace("{digest}", project.candidates[0]).replace("{id}", "x")
        assert "{" not in concrete, path  # a write route with a template this test cannot fill
        r = anonymous.request(method, concrete, json={})  # no Origin: refused before anything else
        assert r.status_code == 403 and r.json()["error"] == "origin_required", (method, path)
        r = anonymous.request(method, concrete, headers=ORIGIN, json={})  # no CSRF value
        assert r.status_code == 403 and r.json()["error"] == "csrf_invalid", (method, path)
        with client_of(
            app
        ) as fresh:  # (the shared stranger fetched the value earlier: its jar has the cookie)
            r = fresh.request(method, concrete, headers=csrf, json={})  # the header without the cookie
        assert r.status_code == 403 and r.json()["error"] == "csrf_invalid", (method, path)
        # the whole of it, but the console has no operating subject (three humans, no --as): refused for that
        r = page.request(method, concrete, headers=csrf, json={})
        assert r.status_code == 403 and r.json()["error"] == "no_operating_subject", (method, path)
    assert normal(anonymous.get("/api/kill-switch").json()) == flag_before  # nothing changed
    assert normal(anonymous.get("/api/ledger/jobs").json()["items"]) == jobs_before
    conn = connect(project.paths.control_db)
    try:
        rows = AuditTrail(conn).entries()
        # the refusals are rows of the console's own, naming no actor (nobody is signed in)
        assert {e.kind for e in rows if e.kind.startswith("console_")} <= {
            "console_refused",
            "console_audit_summary",
        }
        assert all(e.actor_id is None for e in rows if e.kind.startswith("console_"))
        assert AuditTrail(conn).verify() == []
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


def test_the_openapi_document_has_the_new_me_response_and_no_login_route() -> None:
    """The app's document: no `/api/session`, and `MeResponse` is the no-login shape. (The committed
    `console/openapi.json` is regenerated from the app; `factory console-check` fails on any drift.)"""
    now = copy.deepcopy(openapi_document())
    assert "/api/session" not in now["paths"]
    me = now["components"]["schemas"]["MeResponse"]
    assert set(me["properties"]) == {
        "can_operate",
        "actor_id",
        "role",
        "read_only",
        "reason",
        "remedies",
        "auto_selected",
    }
    assert not {"authenticated", "expires_in_s"} & set(me["properties"])
    committed = json.loads((REPO / "console" / "openapi.json").read_text(encoding="utf-8"))
    assert "/api/session" not in committed["paths"]
    assert committed["components"]["schemas"]["MeResponse"] == me
    differing = _diff(committed, json.loads(dump_openapi(now)))
    # (Y14 adds the project/model queries to this document in parallel: only the read routes may differ)
    assert all(p[0] in ("paths", "components") for p in differing), differing
