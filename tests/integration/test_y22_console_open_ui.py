"""Y22-S2: the open operations of the UI against the real backend (ADR-0073 decision 9).

The project is the one `factory console-e2e` builds (`console.e2echeck.build_fixture_project`, the kill
switch clear). Two real apps are built over it: `create_app(operate_as="operator")` (the console resolved an
operating actor) and `create_app()` (the fixture has three human actors and no `--as`, so the console
resolved nobody).

* The real answers are recorded (`/api/me` of both, the CSRF value, every read, and the answers of a
  carried-out stop and resume) and the Vitest file `src/operationsLive.test.tsx` is run on them, asserted by
  name to pass: the typed client and the operation guard accept what the backend really sends, and the UI,
  driven the way a person drives it (type, "Review and confirm", press the action), sends all five
  operations, each only after its confirmation step, with the CSRF header and no token.
* The requests the UI sent are REPLAYED against the real backend: stop and resume are carried out (200) as
  the resolved actor, with an audit row that names the actor and `via=console_open`; cancel a job, cancel a
  workflow and the review decision are accepted by the request model and the guard (the answer is the
  policy's or the ledger's own, never a 422, a CSRF or Origin refusal, or "no operating subject").
* The console that resolved nobody refuses the same requests with 403 `no_operating_subject` (the UI shows
  its controls disabled for exactly that case), and says why in `/api/me`.
* The run is not vacuous: a `/api/me` of the wrong shape makes the same Vitest run fail.

These tests need Node, npm and `console/node_modules` (`make console-setup`); without them they FAIL with
that message (never skip).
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
from mlops_factory.console.app import create_app
from mlops_factory.console.readmodels.dashboard import ReadModels
from mlops_factory.console.routes import operation_routers
from mlops_factory.console.webcheck import offline_env
from mlops_factory.control.db import connect

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
PORT = 8300
BASE = f"http://127.0.0.1:{PORT}"
ORIGIN = {"Origin": BASE}
LIST_QUERY = {"limit": 50, "offset": 0}
# what the console answers when it refused a request BEFORE (or instead of) deciding it: none of these may be
# the answer to a request the UI built
NOT_ACCEPTED = {
    "invalid_request",
    "invalid_json",
    "unsupported_media_type",
    "csrf_invalid",
    "cross_origin",
    "origin_required",
    "no_operating_subject",
    "subject_changed",
    "bad_host",
}
OPERATIONS = ["stop", "resume", "cancel_job", "cancel_workflow", "review_decide"]


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y22 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def no_registry_env() -> dict[str, str]:
    env: dict[str, str] = dict(offline_env(os.environ, sys.executable))
    env["npm_config_registry"] = "http://127.0.0.1:9/"
    env["HTTP_PROXY"] = env["HTTPS_PROXY"] = "http://127.0.0.1:9"
    for name in ("Y04_LIVE_FIXTURES", "Y09_LIVE_FIXTURES", "Y22_LIVE_FIXTURES", "Y22_REQUESTS_OUT"):
        env.pop(name, None)
    return env


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Iterator[e2e.FixtureProject]:
    from mlops_factory.testing.kits.approval import shared_template

    built_project = e2e.build_fixture_project(
        tmp_path_factory.mktemp("y22-world"),
        template=shared_template(tmp_path_factory),
        kill_switch=False,
    )
    try:
        yield built_project
    finally:
        built_project.close()


@pytest.fixture(scope="module")
def operating(project: e2e.FixtureProject) -> Iterator[Any]:
    application = create_app(
        project.root, port=PORT, routers=operation_routers(), operate_as="operator", default_static=False
    )
    application.state.read_models = ReadModels(project.paths, ttl_s=1e9)
    yield application
    application.state.console.close()


@pytest.fixture(scope="module")
def read_only(project: e2e.FixtureProject) -> Iterator[Any]:
    application = create_app(project.root, port=PORT, routers=operation_routers(), default_static=False)
    yield application
    application.state.console.close()


@pytest.fixture(scope="module")
def person(operating: Any) -> Iterator[TestClient]:
    """One client of the operating console for the whole module: the console's SQLite connections belong to
    the thread of the first client that writes, so every write of this module goes through this one."""
    with TestClient(operating, base_url=BASE, raise_server_exceptions=False) as client:
        yield client


@pytest.fixture(scope="module")
def nobody(read_only: Any) -> Iterator[TestClient]:
    with TestClient(read_only, base_url=BASE, raise_server_exceptions=False) as client:
        yield client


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


def audit_entries(project: e2e.FixtureProject) -> list[Any]:
    conn = connect(project.paths.control_db)
    try:
        return list(AuditTrail(conn).entries())
    finally:
        conn.close()


def run_live(recording: dict[str, Any], tmp: Path) -> tuple[dict[str, Any], Path]:
    tmp.mkdir(parents=True, exist_ok=True)
    fixtures = tmp / "recorded.json"
    fixtures.write_text(json.dumps(recording), encoding="utf-8")
    requests_out = tmp / "requests.json"
    report_out = tmp / "report.json"
    env = no_registry_env()
    env["Y22_LIVE_FIXTURES"] = str(fixtures)
    env["Y22_REQUESTS_OUT"] = str(requests_out)
    run = subprocess.run(
        [
            "npx",
            "--no-install",
            "vitest",
            "run",
            "--reporter=json",
            f"--outputFile={report_out}",
            "src/operationsLive.test.tsx",
        ],
        cwd=CONSOLE,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert report_out.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-800:]}"
    report = json.loads(report_out.read_text(encoding="utf-8"))
    report["exit_code"] = run.returncode
    report["tests"] = [t for s in report["testResults"] for t in s["assertionResults"]]
    return report, requests_out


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


def record_real_answers(
    operating: Any, person: TestClient, nobody: TestClient, project: e2e.FixtureProject
) -> tuple[dict[str, Any], list[Any]]:
    """The real answers of both consoles, and the audit rows the recording itself added (a stop, a resume)."""
    before = len(audit_entries(project))
    recorded: dict[str, Any] = {}
    for path in frontend_get_paths():
        if path == "/api/csrf":
            continue
        concrete = concrete_path(path, person, project)
        answer = person.get(concrete, params=LIST_QUERY if takes_page(operating, path) else None)
        assert answer.status_code == 200, (path, answer.status_code, answer.text[:200])
        recorded[f"GET {concrete}"] = {"status": 200, "body": answer.json()}
    csrf = person.get("/api/csrf").json()
    both = {**ORIGIN, csrf["header"]: csrf["csrf"]}
    stop = person.post(
        "/api/operations/kill-switch/stop",
        json={"request_id": "y22-record-stop-0001", "reason": "recording the real answers"},
        headers=both,
    )
    assert stop.status_code == 200, stop.text
    switch_set = person.get("/api/kill-switch").json()
    resume = person.post(
        "/api/operations/kill-switch/resume",
        json={"request_id": "y22-record-resume-0001", "reason": "recording the real answers"},
        headers=both,
    )
    assert resume.status_code == 200, resume.text
    assert person.get("/api/kill-switch").json()["kill_switch"]["value"] == "clear"
    secrets = sorted({v for v in project.secrets().values() if len(v) >= 6})
    recording = {
        "routes": recorded,
        "read_only_me": nobody.get("/api/me").json(),
        "csrf": csrf,
        "kill_switch_set": switch_set,
        "stop_answer": stop.json(),
        "resume_answer": resume.json(),
        "canaries": secrets,
    }
    blob = json.dumps({k: v for k, v in recording.items() if k != "canaries"})
    assert not [s for s in secrets if s in blob and not s.startswith(("/Users/", "Traceback"))], (
        "a canary in a recorded answer"
    )
    return recording, audit_entries(project)[before:]


def test_the_backend_resolves_who_operations_run_as_in_the_shape_the_ui_expects(
    person: TestClient, nobody: TestClient
) -> None:
    me = person.get("/api/me")
    assert me.status_code == 200 and "set-cookie" not in me.headers
    assert me.json() == {
        "actor_id": "operator",
        "role": me.json()["role"],
        "read_only": False,
        "can_operate": True,
        "auto_selected": False,
        "reason": None,
        "remedies": [],
    }
    assert me.json()["role"] is not None
    none = nobody.get("/api/me").json()
    assert none["can_operate"] is False and none["read_only"] is True
    assert none["actor_id"] is None and none["role"] is None and none["auto_selected"] is False
    assert none["reason"] == "several_human_actors"
    assert none["remedies"] == ["factory console serve --as <actor-id>"]


def test_the_requests_the_ui_sends_are_accepted_by_the_real_backend_and_carried_out_as_the_actor(
    operating: Any, person: TestClient, nobody: TestClient, project: e2e.FixtureProject, tmp_path: Path
) -> None:
    require_toolchain()
    recording, recorded_rows = record_real_answers(operating, person, nobody, project)
    # the recording itself was two real operations: audited as the resolved actor, via the open console
    actions = [e for e in recorded_rows if e.kind == "console_action"]
    assert actions and all(e.actor_id == "operator" and e.detail["via"] == "console_open" for e in actions)

    report, requests_out = run_live(recording, tmp_path / "live")
    names = [t["fullName"] for t in report["tests"]]
    failed = [
        (t["fullName"], (t["failureMessages"] or [""])[0][:700])
        for t in report["tests"]
        if t["status"] != "passed"
    ]
    assert failed == [], failed
    assert report["exit_code"] == 0
    for title in (
        "the client accepts the real /api/me of a console with an operating actor",
        "the client accepts the real /api/me of a console that resolved nobody",
        "the real CSRF answer and the real answers of a carried-out stop and resume pass the guards",
        "the UI sends all five operations after their confirmations",
        "every screen of the real project is shown with the bar and no canary",
    ):
        assert any(title in n for n in names), title

    sent = json.loads(requests_out.read_text(encoding="utf-8"))
    assert [s["operation"] for s in sent] == OPERATIONS
    for s in sent:
        body = json.loads(s["body"])
        assert "token" not in body and "fct_" not in s["body"], s["operation"]
        assert s["headers"]["X-CSRF-Token"] == recording["csrf"]["csrf"], s["operation"]
    before = len(audit_entries(project))
    csrf = person.get("/api/csrf").json()
    assert csrf == recording["csrf"]  # one value per start: what the UI sent is the console's own
    outcomes: dict[str, Any] = {}
    for s in sent:
        # the request exactly as the UI sent it (header, body, path), plus the Origin a browser adds
        outcomes[s["operation"]] = person.post(
            s["url"],
            content=s["body"],
            headers={**ORIGIN, **s["headers"], "Content-Type": "application/json"},
        )
    for operation in ("stop", "resume"):
        done = outcomes[operation]
        assert done.status_code == 200, (operation, done.text)
        assert done.json()["operation"] == operation
        assert done.json()["outcome"] in {"done", "already_done", "replayed"}
    for operation, response in outcomes.items():
        error = response.json().get("error") if response.status_code >= 400 else None
        assert error not in NOT_ACCEPTED, (operation, response.status_code, response.text[:200])
        assert response.status_code != 422, operation
    # stop then resume left the switch clear; the audit holds the actor's name for each carried-out one
    assert person.get("/api/kill-switch").json()["kill_switch"]["value"] == "clear"
    new = audit_entries(project)[before:]
    done_rows = [e for e in new if e.kind == "console_action"]
    assert len(done_rows) >= 2
    assert all(e.actor_id == "operator" and e.detail["via"] == "console_open" for e in done_rows)
    assert not any(e.kind == "console_refused" for e in new), (
        "the UI's own requests were refused by the guard"
    )
    blob = json.dumps([e.detail for e in new])
    assert not [s for s in recording["canaries"] if s in blob and not s.startswith(("/Users/", "Traceback"))]


def test_the_console_that_resolved_nobody_refuses_what_the_disabled_controls_would_send(
    nobody: TestClient, project: e2e.FixtureProject
) -> None:
    before = len(audit_entries(project))
    bodies = {
        "/api/operations/kill-switch/stop": {"request_id": "y22-nobody-stop-0001", "reason": "nobody"},
        "/api/operations/kill-switch/resume": {"request_id": "y22-nobody-resume-0001", "reason": "nobody"},
        "/api/operations/jobs/cancel": {
            "request_id": "y22-nobody-job-0001",
            "reason": "nobody",
            "job_id": "job-0123456789abcdef",
        },
    }
    csrf = nobody.get("/api/csrf").json()
    for path, body in bodies.items():
        refused = nobody.post(path, json=body, headers={**ORIGIN, csrf["header"]: csrf["csrf"]})
        assert refused.status_code == 403, path
        assert refused.json()["error"] == "no_operating_subject", path
    assert nobody.get("/api/kill-switch").json()["kill_switch"]["value"] == "clear"
    new = audit_entries(project)[before:]
    assert not [e for e in new if e.kind == "console_action"], "a refused write was carried out"


def test_a_me_of_the_wrong_shape_makes_the_live_run_fail(
    operating: Any, person: TestClient, nobody: TestClient, project: e2e.FixtureProject, tmp_path: Path
) -> None:
    """The live run is not vacuous: a `/api/me` of the pre-M9 shape is not accepted by the typed client."""
    require_toolchain()
    recording, _ = record_real_answers(operating, person, nobody, project)
    old = {k: v for k, v in recording["routes"]["GET /api/me"]["body"].items() if k != "can_operate"}
    old.update({"authenticated": True, "expires_in_s": 900})
    recording["routes"]["GET /api/me"] = {"status": 200, "body": old}
    report, _out = run_live(recording, tmp_path / "bad")
    failed = [t["fullName"] for t in report["tests"] if t["status"] == "failed"]
    assert report["exit_code"] != 0
    assert any(
        "the client accepts the real /api/me of a console with an operating actor" in n for n in failed
    ), failed
