"""Y09-S2 / Y09-S3: the built console opened without a token, against the real backend.

The project is the one `factory console-e2e` builds (`console.e2echeck.build_fixture_project`: releases,
permits, prediction records, jobs, a budget, pipeline and search events, the kill switch SET, canary strings
and hostile markup planted where raw data could live). The app is the real
`create_app(routers=operation_routers(), static_dir=<the built bundle>)` with reads open (the default,
ADR-0072). Here:

S3 (generated client, CSP, no outside origin):
* `console-check` (type check, lint, Vitest, build, API drift, bundle scan) passes on a copy of `console/`
  with no registry reachable; the generated client and `console/openapi.json` equal the OpenAPI document the
  backend publishes now; a spec changed in `MeResponse` makes the drift check fail (so it cannot pass
  vacuously);
* the served HTML carries the CSP and the other security headers, has no inline script or style, and names
  only paths of its own origin; the bundle names no host but inert text and contains the open-read UI; the
  CSP names no outside origin.
S2 (the token):
* without a token every read the frontend makes is a 200 and the answers pass the typed client's validation
  (the Vitest file `openReadLive.test.tsx` is run on the REAL anonymous answers and asserted by name to
  pass; a dishonest `/api/me` makes the same run fail);
* a write the frontend could make stays closed to the anonymous viewer on the real operation routes (401,
  nothing in the ledger), and signing in with a token still opens the same routes (the contract the UI
  relies on: login, CSRF, an operation with the token again).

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
from mlops_factory.console.security import CSP
from mlops_factory.console.static import validate_dist
from mlops_factory.console.webcheck import ALL_STEPS, CheckReport, offline_env, run_console_check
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
def built(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, CheckReport]]:
    """One full `console-check` on a copy of the console (node_modules shared, no registry)."""
    require_toolchain()
    copy = copy_console(tmp_path_factory.mktemp("y09") / "console")
    lock_before = (copy / "package-lock.json").read_bytes()
    report = run_console_check(copy, env=no_registry_env(), timeout_s=300)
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
    application = create_app(project.root, port=PORT, routers=operation_routers(), static_dir=copy / "dist")
    application.state.read_models = ReadModels(project.paths, ttl_s=1e9)
    yield application
    application.state.console.close()


@pytest.fixture(scope="module")
def anonymous(app: Any) -> Iterator[TestClient]:
    with TestClient(app, base_url=BASE, raise_server_exceptions=False) as client:
        yield client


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
    assert "authenticated" in me["required"] and {"type": "null"} in me["properties"]["role"]["anyOf"]
    types = (CONSOLE / "src" / "api" / "generated" / "schema.d.ts").read_text(encoding="utf-8")
    assert "authenticated: boolean;" in types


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
    # the pre-Y09 contract: no `authenticated`, a role that is never null
    me = doc["components"]["schemas"]["MeResponse"]
    me["required"].remove("authenticated")
    del me["properties"]["authenticated"]
    me["properties"]["role"] = {"$ref": "#/components/schemas/Role"}
    old = tmp_path / "old-openapi.json"
    old.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    changed = check(old)
    assert changed.returncode != 0, (
        "the drift check accepted a spec the committed client was not generated from"
    )


def test_the_shell_is_served_with_the_csp_and_names_no_outside_origin(
    anonymous: TestClient, built: tuple[Path, CheckReport]
) -> None:
    dist = built[0] / "dist"
    for path in ("/", "/index.html"):
        response = anonymous.get(path)  # no token, no session: the console opens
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
        asset = anonymous.get(ref)
        assert asset.status_code == 200, ref
        assert asset.headers["content-security-policy"] == CSP, ref
        if ref.endswith((".js", ".css")):
            hosts = {
                m.split("/")[2].split(":")[0]
                for m in re.findall(r"(?:https?|wss?)://[^\s\"'`)<>\\]+", asset.text)
            }
            assert hosts <= INERT_HOSTS, (ref, sorted(hosts - INERT_HOSTS))
    assert validate_dist(dist) == []


def test_the_bundle_has_the_open_read_ui_and_no_login_only_entry(built: tuple[Path, CheckReport]) -> None:
    dist = built[0] / "dist"
    bundle = "".join(p.read_text(encoding="utf-8") for p in (dist / "assets").glob("*.js"))
    for marker in (
        "viewing without signing in",
        "Sign in to operate",
        "Operations need you to sign in",
        "anonymous-notice",
        "/api/me",
    ):
        assert marker in bundle, marker
    # the token is never put where script (or an address) could keep it
    for forbidden in ("localStorage", "sessionStorage", "indexedDB", "document.cookie"):
        assert forbidden not in bundle, forbidden


# ----------------------------------------------------------------------------- S2: no token, real backend


def frontend_get_paths() -> list[str]:
    text = (CONSOLE / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    paths = sorted(
        set(re.findall(r"(?:\bget(?:At)?\(|\bsend\(\s*\"get\",)\s*\"(/api/[a-z0-9/{}\-]+)\"", text))
    )
    assert len(paths) >= 15, paths
    return paths


def takes_page(app: Any, path: str) -> bool:
    op = app.openapi()["paths"][path]["get"]
    return any(p["name"] == "limit" for p in op.get("parameters", []))


def test_every_read_the_frontend_makes_is_200_without_a_token_and_validates_in_the_typed_client(
    app: Any,
    anonymous: TestClient,
    project: e2e.FixtureProject,
    tmp_path: Path,
) -> None:
    require_toolchain()
    recorded: dict[str, Any] = {}
    for path in frontend_get_paths():
        concrete = path.replace("{digest}", project.candidates[0])
        query = LIST_QUERY if takes_page(app, path) else None
        if path in {"/api/csrf"}:
            continue
        answer = anonymous.get(concrete, params=query)
        assert answer.status_code == 200, (path, answer.status_code, answer.text[:200])
        assert "set-cookie" not in answer.headers, path
        recorded[f"GET {concrete}"] = {"status": 200, "body": answer.json()}
    me = recorded["GET /api/me"]["body"]
    assert me["authenticated"] is False and me["role"] is None and me["read_only"] is True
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
    assert any("GET /api/me is the anonymous viewer" in n for n in names)
    assert any("every read of the typed client validates the real anonymous answer" in n for n in names)
    assert sum("is shown read-only with no login and no canary" in n for n in names) == 12
    assert any("the operations are locked on the real answers" in n for n in names)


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
    app: Any, anonymous: TestClient, project: e2e.FixtureProject, tmp_path: Path
) -> None:
    """The live run is not vacuous: `/api/me` of the pre-Y09 shape (no `authenticated`) is not accepted."""
    require_toolchain()
    recorded: dict[str, Any] = {}
    for path in frontend_get_paths():
        if path == "/api/csrf":
            continue
        concrete = path.replace("{digest}", project.candidates[0])
        answer = anonymous.get(concrete, params=LIST_QUERY if takes_page(app, path) else None)
        recorded[f"GET {concrete}"] = {"status": 200, "body": answer.json()}
    old_me = {k: v for k, v in recorded["GET /api/me"]["body"].items() if k != "authenticated"}
    recorded["GET /api/me"] = {"status": 200, "body": old_me}
    report = run_open_read_live(
        tmp_path, {"routes": recorded, "canaries": [], "candidate": project.candidates[0]}
    )
    failed = [t["fullName"] for t in report["tests"] if t["status"] == "failed"]
    assert report["exit_code"] != 0
    assert any("is the anonymous viewer" in n for n in failed), failed


def test_the_writes_the_ui_could_make_stay_closed_without_a_token_and_open_with_one(
    app: Any, anonymous: TestClient, project: e2e.FixtureProject
) -> None:
    unsafe = [
        (
            "post",
            "/api/operations/kill-switch/stop",
            {"token": "x", "request_id": "r" * 8, "reason": "maintenance"},
        ),
        (
            "post",
            "/api/operations/kill-switch/resume",
            {"token": "x", "request_id": "r" * 8, "reason": "maintenance"},
        ),
        (
            "post",
            "/api/operations/jobs/cancel",
            {"token": "x", "request_id": "r" * 8, "reason": "maintenance", "job_id": "job-0123456789abcdef"},
        ),
        (
            "post",
            "/api/operations/workflows/cancel",
            {
                "token": "x",
                "request_id": "r" * 8,
                "reason": "maintenance",
                "workflow_id": "pipeline-anomaly-1-2-3",
            },
        ),
        (
            "post",
            "/api/operations/permits/preview",
            {
                "request_id": "r" * 8,
                "candidate": project.candidates[0],
                "evaluation_report": project.reports[0],
            },
        ),
        (
            "post",
            "/api/operations/permits/revoke",
            {
                "token": "x",
                "request_id": "r" * 8,
                "reason": "maintenance",
                "permit_id": "permit-0123456789abcdef",
            },
        ),
        ("delete", "/api/session", None),
    ]

    def audit_count() -> int:
        conn = connect(project.paths.control_db)
        try:
            entries = AuditTrail(conn).entries()
            assert "(anonymous)" not in [e.actor_id for e in entries]
            return len(entries)
        finally:
            conn.close()

    audit_before = audit_count()
    switch_before = anonymous.get("/api/kill-switch").json()["kill_switch"]
    for method, path, body in unsafe:
        refused = getattr(anonymous, method)(
            path, **({"json": body} if body is not None else {})
        )  # no Origin: refused before anything else
        assert refused.status_code == 403 and refused.json()["error"] == "origin_required", path
        response = getattr(anonymous, method)(
            path, headers=ORIGIN, **({"json": body} if body is not None else {})
        )
        assert response.status_code == 401, (path, response.status_code, response.text[:200])
        assert response.json()["error"] == "not_authenticated", path
    assert audit_count() == audit_before  # a refused anonymous write leaves no trace in the approval audit
    assert anonymous.get("/api/kill-switch").json()["kill_switch"] == switch_before
    # the contract the UI's "Sign in" relies on: a login, the CSRF value, then the route is not a 401
    with TestClient(app, base_url=BASE, raise_server_exceptions=False) as person:
        me_before = person.get("/api/me").json()
        assert me_before["authenticated"] is False
        login = person.post("/api/session", json={"token": project.tokens["human"]}, headers=ORIGIN)
        assert login.status_code == 200 and login.json()["authenticated"] is True
        assert project.tokens["human"] not in login.text and "set-cookie" in login.headers
        assert "httponly" in login.headers["set-cookie"].lower()
        csrf = person.get("/api/csrf").json()
        assert csrf["header"] == "X-CSRF-Token"
        preview = person.post(
            "/api/operations/permits/preview",
            json=unsafe[4][2],
            headers={**ORIGIN, csrf["header"]: csrf["csrf"]},
        )
        assert preview.status_code != 401, preview.text[
            :200
        ]  # signed in: the policy answers, not "sign in first"
        out = person.delete("/api/session", headers={**ORIGIN, csrf["header"]: csrf["csrf"]})
        assert out.status_code == 200
        assert person.get("/api/me").json()["authenticated"] is False  # signed out: back to the open viewer
        assert person.get("/api/overview").status_code == 200
