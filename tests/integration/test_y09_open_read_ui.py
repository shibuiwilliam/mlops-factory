"""Y09-S2 / Y09-S3: the built console with no login, against the real backend (ADR-0072, ADR-0073).

The project is the one `factory console-e2e` builds (`console.e2echeck.build_fixture_project`: releases,
permits, prediction records, jobs, a budget, pipeline and search events, the kill switch SET, canary strings
and hostile markup planted where raw data could live). The app is the real
`create_app(routers=operation_routers(), static_dir=<the built bundle>, operate_as="operator")`: reads are
open, and the operations run as the actor the console resolved at its start. Here:

S3 (generated client, CSP, no outside origin):
* `console-check` (type check, lint, Vitest, build, API drift, bundle scan) passes on a copy of `console/`
  with no registry reachable; the generated client and `console/openapi.json` equal the OpenAPI document the
  backend publishes now; a spec changed in `MeResponse` (the pre-M9 shape) makes the drift check fail (so it
  cannot pass vacuously);
* the served HTML carries the CSP and the other security headers, has no inline script or style, and names
  only paths of its own origin; the bundle names no host but inert text, contains the open-operations UI and
  none of the login's words; the CSP names no outside origin.
S2 (no login):
* every read the frontend makes is a 200 with no cookie and no token, and the answers pass the typed client's
  validation (the Vitest file `openReadLive.test.tsx` is run on the REAL answers and asserted by name to pass;
  a `/api/me` of the wrong shape makes the same run fail);
* a write the frontend could make is refused without the Origin and without the CSRF value (nothing in the
  ledger moves), the removed routes (session, permits) are gone, and with the CSRF value the same route is
  carried out as the resolved actor (the contract the UI relies on: the CSRF header, an operation, no token).

These tests need Node, npm and `console/node_modules` (`make console-setup`); without them they FAIL with
that message (never skip). npm runs on a copy of `console/` in a temp dir with an unreachable registry; the
repository's `console/` and `console/dist` are not touched.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from mlops_factory.approval.audit import AuditTrail
from mlops_factory.console import e2echeck as e2e
from mlops_factory.console.app import create_app, openapi_document
from mlops_factory.console.readmodels.dashboard import ReadModels
from mlops_factory.console.routes import operation_routers
from mlops_factory.console.screens_generated import NAV_PATHS
from mlops_factory.console.security import CSP
from mlops_factory.console.static import validate_dist
from mlops_factory.console.webcheck import ALL_STEPS, CheckReport, offline_env
from mlops_factory.control.db import connect

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
PORT = 8300
BASE = f"http://127.0.0.1:{PORT}"
ORIGIN = {"Origin": BASE}
LIST_QUERY = {"limit": 50, "offset": 0}
INERT_HOSTS = {"www.w3.org", "react.dev", "reactrouter.com", "localhost"}


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y09 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def no_registry_env() -> dict[str, str]:
    env: dict[str, str] = dict(offline_env(os.environ, sys.executable))
    env["npm_config_registry"] = "http://127.0.0.1:9/"
    env["HTTP_PROXY"] = env["HTTPS_PROXY"] = "http://127.0.0.1:9"
    env.pop("Y04_LIVE_FIXTURES", None)
    env.pop("Y09_LIVE_FIXTURES", None)
    return env


def copy_console(dest: Path) -> Path:
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


@pytest.fixture(scope="module")
def built(
    tmp_path_factory: pytest.TempPathFactory, shared_console_build: Any
) -> Iterator[tuple[Path, CheckReport]]:
    """One full `console-check` on a copy of the console (node_modules shared, no registry). The check runs
    once per session (I02: `tests/integration/conftest.py`); this module gets its own copy of the checked
    console, so the live Vitest runs below write only into it."""
    require_toolchain()
    shared = shared_console_build.check_copy(tmp_path_factory.mktemp("y09") / "console")
    copy, report, lock_before = shared.copy, shared.report, shared.lock_before
    assert (copy / "package-lock.json").read_bytes() == lock_before, "console-check touched the lockfile"
    yield copy, report


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Iterator[e2e.FixtureProject]:
    from mlops_factory.testing.kits.approval import shared_template

    built_project = e2e.build_fixture_project(
        tmp_path_factory.mktemp("y09-world"),
        template=shared_template(tmp_path_factory),
        kill_switch=True,
    )
    try:
        yield built_project
    finally:
        built_project.close()


@pytest.fixture(scope="module")
def app(built: tuple[Path, CheckReport], project: e2e.FixtureProject) -> Iterator[Any]:
    copy, report = built
    assert report.ok, "the build did not pass; see test_console_check_passes_on_the_open_read_ui"
    application = create_app(
        project.root,
        port=PORT,
        routers=operation_routers(),
        static_dir=copy / "dist",
        operate_as="operator",
    )
    application.state.read_models = ReadModels(project.paths, ttl_s=1e9)
    yield application
    application.state.console.close()


@pytest.fixture(scope="module")
def client(app: Any) -> Iterator[TestClient]:
    """A client with no credential of any kind: there is no login to give one."""
    with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
        yield c


# ----------------------------------------------------------------------------- S3: build, drift, CSP


def test_console_check_passes_on_the_open_read_ui(built: tuple[Path, CheckReport]) -> None:
    copy, report = built
    detail = "\n".join(f"{s.name}: {s.status}\n{s.tail}" for s in report.steps)
    assert report.ok, f"reason={report.reason} {report.message}\n{detail}"
    assert [s.name for s in report.steps] == list(ALL_STEPS)
    assert all(s.status == "passed" and s.exit_code == 0 for s in report.steps), detail
    assert "check:api" in ALL_STEPS  # the drift check is one of the steps that passed
    assert validate_dist(copy / "dist") == []


def test_the_generated_client_and_the_snapshot_are_the_backends_openapi_document(app: Any) -> None:
    del app  # the document is the one `factory console openapi` prints (the read routes, no project needed)
    doc = openapi_document()
    snapshot = json.loads((CONSOLE / "openapi.json").read_text(encoding="utf-8"))
    assert snapshot == doc, (
        "console/openapi.json is not the backend's OpenAPI document (run `npm run gen:api`)"
    )
    me = doc["components"]["schemas"]["MeResponse"]
    assert "authenticated" not in me["properties"] and "can_operate" in me["required"]
    assert {"type": "null"} in me["properties"]["role"]["anyOf"]
    types = (CONSOLE / "src" / "api" / "generated" / "schema.d.ts").read_text(encoding="utf-8")
    assert "can_operate: boolean;" in types and "authenticated: boolean;" not in types


def test_the_drift_check_fails_when_the_spec_changes_and_passes_on_the_committed_one(tmp_path: Path) -> None:
    require_toolchain()
    copy = copy_console(tmp_path / "console")
    env = no_registry_env()

    def check(spec: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["node", "scripts/api.mjs", "check", "--openapi", str(spec)],
            cwd=copy,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    same = check(copy / "openapi.json")
    assert same.returncode == 0, same.stdout + same.stderr
    doc = json.loads((copy / "openapi.json").read_text(encoding="utf-8"))
    # the pre-M9 contract: an `authenticated` flag and no `can_operate`
    me = doc["components"]["schemas"]["MeResponse"]
    me["required"].remove("can_operate")
    del me["properties"]["can_operate"]
    me["properties"]["authenticated"] = {"type": "boolean", "title": "Authenticated"}
    me["required"].append("authenticated")
    old = tmp_path / "old-openapi.json"
    old.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    changed = check(old)
    assert changed.returncode != 0, (
        "the drift check accepted a spec the committed client was not generated from"
    )


def test_the_shell_is_served_with_the_csp_and_names_no_outside_origin(
    client: TestClient, built: tuple[Path, CheckReport]
) -> None:
    dist = built[0] / "dist"
    for path in ("/", "/index.html"):
        response = client.get(path)  # no token, no session: the console opens
        assert response.status_code == 200, path
        assert response.headers["content-type"].startswith("text/html")
        assert response.headers["content-security-policy"] == CSP
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["x-frame-options"] == "DENY"
        assert response.headers["referrer-policy"] == "no-referrer"
        assert "set-cookie" not in response.headers
        assert not [k for k in response.headers if k.lower().startswith("access-control-")]
        html = response.text
        assert html == (dist / "index.html").read_text(encoding="utf-8")
        refs = re.findall(r"""(?:src|href)\s*=\s*["']([^"']+)["']""", html)
        assert refs and all(r.startswith("/") and not r.startswith("//") for r in refs), refs
        assert not re.search(
            r"<style\b|\sstyle\s*=|\son[a-z]+\s*=|<script(?![^>]*\ssrc=)", html, re.IGNORECASE
        )
    assert "default-src 'self'" in CSP and "frame-ancestors 'none'" in CSP
    assert not re.search(r"https?:|wss?:|\*", CSP.replace("'self'", "")), CSP
    for ref in refs:
        asset = client.get(ref)
        assert asset.status_code == 200, ref
        assert asset.headers["content-security-policy"] == CSP, ref
        if ref.endswith((".js", ".css")):
            hosts = {
                m.split("/")[2].split(":")[0]
                for m in re.findall(r"(?:https?|wss?)://[^\s\"'`)<>\\]+", asset.text)
            }
            assert hosts <= INERT_HOSTS, (ref, sorted(hosts - INERT_HOSTS))
    assert validate_dist(dist) == []


def test_the_bundle_has_the_open_operations_ui_and_none_of_the_logins_words(
    built: tuple[Path, CheckReport],
) -> None:
    dist = built[0] / "dist"
    bundle = "".join(p.read_text(encoding="utf-8") for p in (dist / "assets").glob("*.js"))
    for marker in (
        "Operations are open: they run as",
        "Anyone who can reach this port can operate.",
        "operations-bar",
        "Review and confirm",
        "/api/me",
        "/api/csrf",
    ):
        assert marker in bundle, marker
    for gone in (
        "Sign in",
        "Sign out",
        "Actor token",
        "anonymous-notice",
        "sign-in-panel",
        "/api/session",
        "authenticated",
        "/api/operations/permits",
    ):
        assert gone not in bundle, gone
    # nothing is put where script (or an address) could keep it
    for forbidden in ("sessionStorage", "indexedDB", "document.cookie"):
        assert forbidden not in bundle, forbidden
    # Y19 (ADR-0073 decision 8): `localStorage` is used only by the first-visit banner, to read and write the
    # constant mark under ONE key; no other use of it, and no other key
    uses = re.findall(r"localStorage(?:\.(\w+))?", bundle)
    assert set(uses) <= {"getItem", "setItem"}, set(uses)
    assert bundle.count("localStorage") == len(uses) and len(uses) <= 4, len(uses)
    assert "mlops-factory.getting-started.dismissed" in bundle


# ----------------------------------------------------------------------------- S2: no token, real backend


def frontend_get_paths() -> list[str]:
    text = (CONSOLE / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    paths = sorted(
        set(re.findall(r"(?:\bget(?:At)?\(|\bsend\(\s*\"get\",)\s*\"(/api/[a-z0-9/{}\-]+)\"", text))
    )
    assert len(paths) >= 15, paths
    return paths


def concrete_path(path: str, client: TestClient, project: e2e.FixtureProject) -> str:
    """A route of the frontend's client with a real id of the fixture project in it. A templated route
    must be of the `by_id` class (`scope.ROUTE_CLASSES`: a candidate's and the six detail routes of Y18)."""
    from mlops_factory.console.readmodels.scope import ROUTE_CLASSES

    if "{" not in path:
        return path
    assert ROUTE_CLASSES[path] == "by_id", f"{path}: a templated route that is not addressed by an id"
    job = client.get("/api/ledger/jobs", params={"limit": 1}).json()["items"][0]["dimensions"]["job_id"]
    ids = {
        "{digest}": project.candidates[0],
        "{case}": "anomaly_demo",
        "{release}": project.release_id,
        "{permit}": project.permits["fresh"],
        "{workflow}": "pipeline-anomaly_demo-0000000007-0000000007-000000007",
        "{run}": project.quick_run,
        "{experiment}": project.tracking_experiment,
        "{mlrun}": project.tracking_run,
        "{report}": project.reports[0],  # (Y33)
        "{request}": "req-y07-forecast",
        "{loop}": "exploop-req-y07-forecast-1",  # (Y34)
        "{job}": job,
    }
    for placeholder, value in ids.items():
        path = path.replace(placeholder, value)
    assert "{" not in path, path
    return path


def takes_page(app: Any, path: str) -> bool:
    op = app.openapi()["paths"][path]["get"]
    return any(p["name"] == "limit" for p in op.get("parameters", []))


def test_every_read_the_frontend_makes_is_200_with_no_login_and_validates_in_the_typed_client(
    app: Any,
    client: TestClient,
    project: e2e.FixtureProject,
    tmp_path: Path,
) -> None:
    require_toolchain()
    recorded: dict[str, Any] = {}
    for path in frontend_get_paths():
        concrete = concrete_path(path, client, project)
        query = LIST_QUERY if takes_page(app, path) else None
        if path in {"/api/csrf"}:
            continue
        answer = client.get(concrete, params=query)
        assert answer.status_code == 200, (path, answer.status_code, answer.text[:200])
        assert "set-cookie" not in answer.headers, path
        recorded[f"GET {concrete}"] = {"status": 200, "body": answer.json()}
    me = recorded["GET /api/me"]["body"]
    assert me["can_operate"] is True and me["actor_id"] == "operator" and me["read_only"] is False
    assert me["reason"] is None and "authenticated" not in me
    secrets = sorted({v for v in project.secrets().values() if len(v) >= 6})
    recording = {"routes": recorded, "canaries": secrets, "candidate": project.candidates[0]}
    # no raw value, secret or token is in what the frontend will be given (the Y08 scan covers every route)
    blob = json.dumps(recorded)
    assert not [s for s in secrets if s in blob and not s.startswith(("/Users/", "Traceback"))], (
        "a canary in an answer"
    )

    report = run_open_read_live(tmp_path, recording)
    names = [t["fullName"] for t in report["tests"]]
    failed = [
        (t["fullName"], (t["failureMessages"] or [""])[0][:700])
        for t in report["tests"]
        if t["status"] != "passed"
    ]
    assert failed == [], failed
    assert report["exit_code"] == 0
    assert any("GET /api/me names the operating actor" in n for n in names)
    assert any("every read of the typed client validates the real answer" in n for n in names)
    shown = sum("is shown with no login, the open-operations bar and no canary" in n for n in names)
    assert shown == len(NAV_PATHS)  # one per declared screen (I08)
    assert any("the operations are enabled on the real answers" in n for n in names)


def run_open_read_live(tmp: Path, recording: dict[str, Any]) -> dict[str, Any]:
    tmp.mkdir(parents=True, exist_ok=True)
    fixtures = tmp / "recorded.json"
    fixtures.write_text(json.dumps(recording), encoding="utf-8")
    out = tmp / "report.json"
    env = no_registry_env()
    env["Y09_LIVE_FIXTURES"] = str(fixtures)
    run = subprocess.run(
        [
            "npx",
            "--no-install",
            "vitest",
            "run",
            "--reporter=json",
            f"--outputFile={out}",
            "src/openReadLive.test.tsx",
        ],
        cwd=CONSOLE,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert out.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-800:]}"
    report = json.loads(out.read_text(encoding="utf-8"))
    report["exit_code"] = run.returncode
    report["tests"] = [t for s in report["testResults"] for t in s["assertionResults"]]
    return report


def test_a_dishonest_me_makes_the_real_answer_run_fail(
    app: Any, client: TestClient, project: e2e.FixtureProject, tmp_path: Path
) -> None:
    """The live run is not vacuous: a `/api/me` of the pre-M9 shape (no `can_operate`) is not accepted."""
    require_toolchain()
    recorded: dict[str, Any] = {}
    for path in frontend_get_paths():
        if path == "/api/csrf":
            continue
        concrete = concrete_path(path, client, project)
        answer = client.get(concrete, params=LIST_QUERY if takes_page(app, path) else None)
        recorded[f"GET {concrete}"] = {"status": 200, "body": answer.json()}
    old_me = {k: v for k, v in recorded["GET /api/me"]["body"].items() if k != "can_operate"}
    recorded["GET /api/me"] = {"status": 200, "body": old_me}
    report = run_open_read_live(
        tmp_path, {"routes": recorded, "canaries": [], "candidate": project.candidates[0]}
    )
    failed = [t["fullName"] for t in report["tests"] if t["status"] == "failed"]
    assert report["exit_code"] != 0
    assert any("names the operating actor" in n for n in failed), failed


def test_the_writes_the_ui_could_make_are_refused_without_the_csrf_value_and_carried_out_with_it(
    app: Any, client: TestClient, project: e2e.FixtureProject
) -> None:
    body = {"request_id": "r" * 8, "reason": "maintenance"}
    review = {
        "request_id": "r" * 8,
        "item_id": "ri-" + "0" * 24,
        "expected_revision": 0,
        "action": "hold",
        "reason": "unsure",
    }
    unsafe = [
        ("/api/operations/kill-switch/stop", body),
        ("/api/operations/kill-switch/resume", body),
        ("/api/operations/jobs/cancel", {**body, "job_id": "job-0123456789abcdef"}),
        ("/api/operations/workflows/cancel", {**body, "workflow_id": "pipeline-anomaly_demo-1-2-3"}),
        ("/api/operations/review/decide", review),
    ]

    def audit_rows() -> list[Any]:
        conn = connect(project.paths.control_db)
        try:
            return list(AuditTrail(conn).entries())
        finally:
            conn.close()

    # One client for every write of this test: the console's SQLite connections belong to the thread of the
    # first client that writes. It holds no cookie until `/api/csrf` is asked, so the first refusals are cold.
    audit_before = len(audit_rows())
    switch_before = client.get("/api/kill-switch").json()["kill_switch"]
    for path, payload in unsafe:
        no_origin = client.post(path, json=payload)
        assert no_origin.status_code == 403 and no_origin.json()["error"] == "origin_required", path
        no_csrf = client.post(path, json=payload, headers=ORIGIN)
        assert no_csrf.status_code == 403 and no_csrf.json()["error"] == "csrf_invalid", path
        wrong = client.post(path, json=payload, headers={**ORIGIN, "X-CSRF-Token": "x" * 43})
        assert wrong.status_code == 403 and wrong.json()["error"] == "csrf_invalid", path
    # the routes the console no longer has: the session and the permit operations
    csrf = client.get("/api/csrf").json()
    assert csrf["header"] == "X-CSRF-Token"
    both = {**ORIGIN, csrf["header"]: csrf["csrf"]}
    for method, path in (
        ("delete", "/api/session"),
        ("post", "/api/session"),
        ("post", "/api/operations/permits/preview"),
        ("post", "/api/operations/permits/issue"),
        ("post", "/api/operations/permits/revoke"),
    ):
        gone = getattr(client, method)(path, headers=both)
        assert gone.status_code in (404, 405), (path, gone.status_code)
    # a refused write is audited as a refusal (rate-limited, no actor to name); nothing was carried out
    refusals = audit_rows()[audit_before:]
    kinds = {(e.kind, e.outcome) for e in refusals}
    # (the rate limit adds a summary row of what it did not write one by one)
    assert ("console_refused", "deny") in kinds, kinds
    assert kinds <= {("console_refused", "deny"), ("console_audit_summary", "recorded")}, kinds
    assert client.get("/api/kill-switch").json()["kill_switch"] == switch_before
    audit_before = len(audit_rows())
    # the contract the UI relies on: the CSRF value (cookie and header), the operation, no token. The kill
    # switch is SET in this project, so a stop is "already done" and changes nothing; the audit row names the
    # actor.
    me = client.get("/api/me").json()
    assert me["can_operate"] is True and me["actor_id"] == "operator"
    with_token = client.post(
        "/api/operations/kill-switch/stop", json={**body, "token": "fct_x" * 8}, headers=both
    )
    assert with_token.status_code == 422, "the console must not accept a token field"
    done = client.post("/api/operations/kill-switch/stop", json=body, headers=both)
    assert done.status_code == 200, done.text
    assert set(done.json()) == {"operation", "outcome", "at", "target", "result", "jobs_handled"}
    assert done.json()["outcome"] in {"done", "already_done"}
    assert client.get("/api/overview").status_code == 200
    rows = audit_rows()[audit_before:]
    actions = [e for e in rows if e.kind == "console_action"]
    assert actions and all(e.actor_id == "operator" and e.detail["via"] == "console_open" for e in actions)
