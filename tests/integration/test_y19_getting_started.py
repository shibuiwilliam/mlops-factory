"""Y19-S2: the Getting Started page against the real backend (ADR-0073 decisions 8 and 9).

The page says which operations the console has, that there is no login, how an operating actor is
resolved, and that a permit is issued elsewhere. Here what the page says is compared with what the
running backend does. The project is the one `factory console-e2e` builds
(`console.e2echeck.build_fixture_project`, the kill switch clear). Two real apps are built over it:
`create_app(operate_as="operator")` (the console resolved an operating actor) and `create_app()`
(the fixture has three human actors and no `--as`, so the console resolved nobody).

* The operations the backend serves (its POST routes under the operations prefix, by `operation_id`)
  are the backend's own `OPERATIONS`, the frontend's registry and the guide the page renders from:
  the page names exactly them, and each is a route that exists (a POST with the Origin and CSRF a
  browser sends is routed and reaches the policy, never a 404 or 405).
* What the page denies does not exist: no login or session route (a request to one is a 404 or 405),
  no token in the answer of `GET /api/me`, no permit write route; the permit list is still read. A
  console that resolved nobody refuses an operation with 403 `no_operating_subject`, as the page
  says (the controls are disabled).
* The commands the page names for operating (`--as`, `permit actor-add`) are the backend's own
  remedy texts.
* The real answers are written to a facts file and the Vitest file
  `src/gettingStarted/live.test.tsx` is run on them, asserted by name to pass (skipped is a
  failure): the page, rendered from the real answers of `GET /api/me`, lists the backend's
  operations and names its remedies. The run is not vacuous: facts with an extra operation, a
  missing one, a changed remedy or a login route make the same run fail.

These tests need Node, npm and `console/node_modules` (`make console-setup`); without them they FAIL
with that message (never skip).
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
import typer.main
import yaml
from fastapi.testclient import TestClient

from mlops_factory.approval.tokens import register_actor
from mlops_factory.cli.main import app as cli_app
from mlops_factory.console import e2echeck as e2e
from mlops_factory.console.actions import OPERATIONS as BACKEND_OPERATIONS
from mlops_factory.console.app import create_app
from mlops_factory.console.auth import REMEDIES, REMEDY_ACTOR_ADD, REMEDY_AS, SUBJECT_CHANGED
from mlops_factory.console.readmodels.dashboard import ReadModels
from mlops_factory.console.routes import operation_routers
from mlops_factory.console.webcheck import offline_env
from mlops_factory.contracts.base import Role

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
SRC = CONSOLE / "src"
PORT = 8300
BASE = f"http://127.0.0.1:{PORT}"
ORIGIN = {"Origin": BASE}
OPERATION_PREFIX = "/api/operations/"
POLICY_FILE = ROOT / "contracts" / "policy" / "operations.yaml"
# the console's operation -> the policy operation it is decided as (`console/actions.py`)
POLICY_OPERATION = {
    "stop": "stop",
    "resume": "stop",
    "cancel_job": "cancel_job",
    "cancel_workflow": "cancel_job",
    "review_decide": "review",
}
LIVE_TESTS = (
    "live: names the permit sub-commands that exist and the review screen's default port",
    "live: lists the operations the backend serves, no more and no fewer",
    "live: names the commands that the backend itself gives as the way to operate",
    "live: reads the same for a console that resolved an actor",
    "live: the backend has no login, session or permit write route, and the page claims none",
)


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y19 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*[\s\S]*?\*/", "", text)
    return re.sub(r"(?m)(?<![:\w])//[^\n]*", "", text)


def frontend_registry() -> list[str]:
    text = strip_comments((SRC / "api" / "operations.ts").read_text(encoding="utf-8"))
    block = re.search(r"export const OPERATION_NAMES = \[([^\]]*)\] as const", text)
    assert block, "the operation registry moved: update this test with the source"
    return re.findall(r'"(\w+)"', block.group(1))


def page_guide() -> list[str]:
    text = strip_comments((SRC / "gettingStarted" / "content.ts").read_text(encoding="utf-8"))
    block = text[text.index("export const OPERATION_GUIDE") : text.index("export interface ScreenNote")]
    return re.findall(r"^  (\w+): \{$", block, re.MULTILINE)


def page_roles() -> dict[str, list[str]]:
    """`operation -> roles` as content.ts writes them (the shared constant is resolved)."""
    text = strip_comments((SRC / "gettingStarted" / "content.ts").read_text(encoding="utf-8"))
    constant = re.search(r"const OPERATOR_ROLES = \[([^\]]*)\] as const", text)
    assert constant, "content.ts no longer has OPERATOR_ROLES: update this test with the source"
    operator_roles = re.findall(r'"(\w+)"', constant.group(1))
    block = text[text.index("export const OPERATION_GUIDE") : text.index("export interface ScreenNote")]
    found: dict[str, list[str]] = {}
    for name, body in re.findall(r"^  (\w+): \{\n((?:    .*\n)+?)  \},", block, re.MULTILINE):
        roles = re.search(r"roles: (OPERATOR_ROLES|\[[^\]]*\])", body)
        assert roles, name
        found[name] = (
            operator_roles if roles.group(1) == "OPERATOR_ROLES" else re.findall(r'"(\w+)"', roles.group(1))
        )
    return found


def policy_roles(console_operation: str) -> list[str]:
    """The roles of the policy for the operation a console operation is decided as, without the roles that can
    never be the console's operating subject (agent and service: read-only there)."""
    policy = yaml.safe_load(POLICY_FILE.read_text(encoding="utf-8"))
    roles = policy["operations"][POLICY_OPERATION[console_operation]]["roles"]
    return [r for r in roles if r not in {"agent", "service"}]


def permit_cli() -> Any:
    group = typer.main.get_command(cli_app).commands["permit"]  # type: ignore[attr-defined]
    return group


def review_default_port() -> str:
    command = typer.main.get_command(cli_app)
    serve = permit_cli().commands["serve"]
    port = next(p for p in serve.params if p.name == "port")
    demo = command.commands["demo"]  # type: ignore[attr-defined]
    demo_port = next(p for p in demo.params if p.name == "review_port")
    assert port.default == demo_port.default, (
        "`permit serve` and `demo --review-port` disagree on the review port"
    )
    return str(port.default)


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Iterator[e2e.FixtureProject]:
    from mlops_factory.testing.kits.approval import shared_template

    built_project = e2e.build_fixture_project(
        tmp_path_factory.mktemp("y19-world"),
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
    with TestClient(operating, base_url=BASE, raise_server_exceptions=False) as client:
        yield client


@pytest.fixture(scope="module")
def nobody(read_only: Any) -> Iterator[TestClient]:
    with TestClient(read_only, base_url=BASE, raise_server_exceptions=False) as client:
        yield client


def backend_operations(application: Any) -> dict[str, str]:
    """`operation name -> route path` of the POST routes the backend serves under the operations prefix."""
    paths = application.openapi()["paths"]
    found: dict[str, str] = {}
    for path, item in paths.items():
        if path.startswith(OPERATION_PREFIX) and "post" in item:
            operation_id = item["post"]["operationId"]
            assert operation_id.startswith("operation_"), operation_id
            found[operation_id.removeprefix("operation_")] = path
    return found


def write_paths(application: Any) -> list[str]:
    paths = application.openapi()["paths"]
    return sorted(p for p, item in paths.items() if set(item) & {"post", "put", "patch", "delete"})


def facts_of(operating: Any, person: TestClient, nobody: TestClient) -> dict[str, Any]:
    return {
        "operations": sorted(backend_operations(operating)),
        "remedies": {"serve_as": REMEDY_AS, "actor_add": REMEDY_ACTOR_ADD},
        "me_operating": person.get("/api/me").json(),
        "me_read_only": nobody.get("/api/me").json(),
        "write_paths": write_paths(operating),
        "permit_commands": [f"factory permit {name}" for name in ("issue", "revoke", "serve", "actor-add")],
        "review_port": review_default_port(),
    }


def run_live(facts: dict[str, Any], tmp: Path) -> dict[str, Any]:
    tmp.mkdir(parents=True, exist_ok=True)
    facts_file = tmp / "facts.json"
    facts_file.write_text(json.dumps(facts), encoding="utf-8")
    report_out = tmp / "report.json"
    env: dict[str, str] = dict(offline_env(os.environ, sys.executable))
    env["npm_config_registry"] = "http://127.0.0.1:9/"
    for name in ("Y04_LIVE_FIXTURES", "Y09_LIVE_FIXTURES", "Y22_LIVE_FIXTURES"):
        env.pop(name, None)
    env["Y19_BACKEND_FACTS"] = str(facts_file)
    run = subprocess.run(
        [
            "npx",
            "--no-install",
            "vitest",
            "run",
            "--reporter=json",
            f"--outputFile={report_out}",
            "src/gettingStarted/live.test.tsx",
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
    return report


# ---------------------------------------- the operations the page names exist


def test_the_operations_the_page_names_are_the_backends_routes_and_the_frontends_registry(
    operating: Any, read_only: Any
) -> None:
    served = backend_operations(operating)
    assert sorted(served) == sorted(BACKEND_OPERATIONS) == sorted(frontend_registry()) == sorted(page_guide())
    assert len(served) == 5 and sorted(served) == [
        "cancel_job",
        "cancel_workflow",
        "resume",
        "review_decide",
        "stop",
    ]
    # the console that resolved nobody serves the same routes (it refuses their use, below)
    assert backend_operations(read_only) == served
    # the page names no operation the backend lacks and leaves none out, in the page's own list
    assert set(page_guide()) == set(served)


def test_every_operation_the_page_names_is_a_route_that_exists_and_reaches_the_policy(
    person: TestClient, nobody: TestClient, operating: Any
) -> None:
    csrf = person.get("/api/csrf").json()
    both = {**ORIGIN, csrf["header"]: csrf["csrf"]}
    for name, path in backend_operations(operating).items():
        # a request the model refuses (no body fields): the route is there and answers about the request,
        # never "no such route" or "wrong method"
        answer = person.post(path, json={}, headers=both)
        assert answer.status_code not in {404, 405}, (name, path, answer.status_code)
        assert answer.status_code == 422 or answer.json().get("error") in {
            "invalid_request",
            "invalid_json",
        }, (
            name,
            answer.status_code,
            answer.text[:200],
        )
    # the console that resolved nobody refuses a well-formed operation, as the page says (controls disabled)
    ncsrf = nobody.get("/api/csrf").json()
    refused = nobody.post(
        backend_operations(operating)["resume"],
        json={"request_id": "y19-nobody-resume-0001", "reason": "the page says nobody can operate"},
        headers={**ORIGIN, ncsrf["header"]: ncsrf["csrf"]},
    )
    assert refused.status_code == 403 and refused.json()["error"] == "no_operating_subject", refused.text[
        :200
    ]


# ---------------------------------------- what the page denies does not exist


def test_there_is_no_login_session_token_or_permit_write_route_and_the_permits_are_still_read(
    person: TestClient, nobody: TestClient, operating: Any
) -> None:
    writes = write_paths(operating)
    assert [p for p in writes if re.search(r"session|login|logout|token|permit", p, re.IGNORECASE)] == []
    assert sorted(p for p in writes if not p.startswith(OPERATION_PREFIX)) == []
    csrf = person.get("/api/csrf").json()
    both = {**ORIGIN, csrf["header"]: csrf["csrf"]}
    for path in (
        "/api/session",
        "/api/login",
        "/api/permits",
        "/api/permits/issue",
        "/api/operations/permit/issue",
    ):
        # an operating console has no such route; one with nobody resolved refuses any write first
        answer = person.post(path, json={"token": "x"}, headers=both)
        assert answer.status_code in {404, 405}, (path, answer.status_code)
        answer = nobody.post(path, json={"token": "x"}, headers=both)
        assert answer.status_code in {403, 404, 405}, (path, answer.status_code)
    assert person.delete("/api/session", headers=both).status_code in {404, 405}
    me = person.get("/api/me").json()
    assert set(me) == {"actor_id", "role", "read_only", "can_operate", "auto_selected", "reason", "remedies"}
    assert "set-cookie" not in person.get("/api/me").headers
    # a permit is still shown (the page says the console's display of it is read-only)
    assert person.get("/api/releases/permits", params={"limit": 5, "offset": 0}).status_code == 200


def test_the_commands_the_page_names_to_operate_are_the_backends_own_remedies() -> None:
    commands = {r for remedies in REMEDIES.values() for r in remedies if r.startswith("factory ")}
    assert commands == {REMEDY_ACTOR_ADD, REMEDY_AS}, (
        "the backend has a new remedy command: the page must name it (content.ts COMMANDS)"
    )
    content = strip_comments((SRC / "gettingStarted" / "content.ts").read_text(encoding="utf-8"))
    assert f'serveAs: "{REMEDY_AS}"' in content and f'actorAdd: "{REMEDY_ACTOR_ADD}"' in content


def test_the_real_me_answers_have_the_shape_the_page_describes(
    person: TestClient, nobody: TestClient
) -> None:
    operating_me = person.get("/api/me").json()
    assert operating_me["can_operate"] is True and operating_me["actor_id"] == "operator"
    assert operating_me["reason"] is None and operating_me["remedies"] == []
    none = nobody.get("/api/me").json()
    # "when nobody was resolved: read-only, with a reason" (the page); the remedy is a command it names
    assert none["can_operate"] is False and none["read_only"] is True and none["actor_id"] is None
    assert none["reason"] == "several_human_actors" and none["remedies"] == [REMEDY_AS]


@pytest.fixture(scope="module")
def as_owner(project: e2e.FixtureProject) -> Iterator[TestClient]:
    """A console whose operating actor is a human `business_owner` (that role may not stop)."""
    application = create_app(
        project.root, port=PORT, routers=operation_routers(), operate_as="owner", default_static=False
    )
    with TestClient(application, base_url=BASE, raise_server_exceptions=False) as client:
        yield client
    application.state.console.close()


def post(client: TestClient, path: str, body: dict[str, Any]) -> Any:
    csrf = client.get("/api/csrf").json()
    return client.post(path, json=body, headers={**ORIGIN, csrf["header"]: csrf["csrf"]})


# ---------------------------------------- the role of the resolved actor decides which operation succeeds


def test_the_roles_the_page_gives_each_operation_are_the_policys_without_agent_and_service() -> None:
    assert sorted(page_roles()) == sorted(BACKEND_OPERATIONS)
    for operation, roles in page_roles().items():
        assert sorted(roles) == sorted(policy_roles(operation)), operation
    # one human actor cannot do all five: no role is in every list
    assert set.intersection(*(set(r) for r in page_roles().values())) == set()
    assert page_roles()["review_decide"] == ["reviewer"]


def test_a_console_whose_actor_has_a_role_the_policy_refuses_answers_403_as_the_page_says(
    as_owner: TestClient, person: TestClient, operating: Any
) -> None:
    served = backend_operations(operating)
    me = as_owner.get("/api/me").json()
    assert me["can_operate"] is True and me["actor_id"] == "owner"
    for name in ("stop", "resume"):
        refused = post(
            as_owner,
            served[name],
            {"request_id": f"y19-owner-{name}-0001", "reason": "the role is not one the policy lets stop"},
        )
        assert refused.status_code == 403 and refused.json()["error"] == "policy_denied", (
            name,
            refused.text[:200],
        )
    # the same request as a model_operator is carried out: it is the role that decided, not the request
    allowed = post(
        person, served["resume"], {"request_id": "y19-operator-resume-0001", "reason": "the role lets resume"}
    )
    assert allowed.status_code == 200, allowed.text[:200]
    # and a model_operator cannot record a review decision (the page: reviewer only)
    review = post(
        person,
        served["review_decide"],
        {
            "request_id": "y19-operator-review-0001",
            "item_id": "ri-" + "0" * 24,
            "expected_revision": 1,
            "action": "hold",
            "reason": "needs_context",
        },
    )
    assert review.status_code == 403, review.text[:300]
    assert review.json()["error"] in {"forbidden", "policy_denied"}
    assert "reviewer" in json.dumps(review.json()["reasons"])


def test_a_registration_that_changed_after_the_start_refuses_writes_with_subject_changed(
    project: e2e.FixtureProject, operating: Any
) -> None:
    assert SUBJECT_CHANGED == "subject_changed" and REMEDIES[SUBJECT_CHANGED]
    page = strip_comments((SRC / "views" / "GettingStarted.tsx").read_text(encoding="utf-8"))
    ja = (SRC / "i18n" / "messages" / "ja" / "gettingStarted.ts").read_text(
        encoding="utf-8"
    )  # the words (ADR-0074)
    assert 'code: code("subject_changed")' in page and "{code}" in ja and "再起動" in ja
    application = create_app(
        project.root, port=PORT, routers=operation_routers(), operate_as="admin", default_static=False
    )
    try:
        with TestClient(application, base_url=BASE, raise_server_exceptions=False) as client:
            assert client.get("/api/me").json()["can_operate"] is True
            register_actor(
                project.paths, "admin", Role.factory_admin
            )  # a rotated token: the registration changed
            refused = post(
                client,
                backend_operations(operating)["resume"],
                {"request_id": "y19-admin-resume-0001", "reason": "the registration changed"},
            )
            assert refused.status_code == 403 and refused.json()["error"] == "subject_changed", refused.text[
                :200
            ]
    finally:
        application.state.console.close()


# ---------------------------------------- the commands the page names are the CLI's


def test_the_permit_commands_and_the_review_port_the_page_names_exist_in_the_cli() -> None:
    group = permit_cli()
    # `factory permit` alone prints its help: it is a group, so the page must not name it as acting
    assert getattr(group, "invoke_without_command", False) is False
    for name in ("issue", "revoke", "serve", "actor-add"):
        assert name in group.commands, name
    issue, revoke = group.commands["issue"], group.commands["revoke"]
    assert {p.name for p in issue.params if p.required} == {"report", "review"}
    assert "operator token" in (issue.help or "") and "operator token" in (revoke.help or "")
    actor_add = group.commands["actor-add"]
    assert {p.name for p in actor_add.params if p.required} == {"actor_id", "role"}
    assert review_default_port() == "8200"
    content = strip_comments((SRC / "gettingStarted" / "content.ts").read_text(encoding="utf-8"))
    for key, command in (
        ("permitIssue", "factory permit issue"),
        ("permitRevoke", "factory permit revoke"),
        ("permitServe", "factory permit serve"),
        ("actorAddArgs", "--actor-id <id> --role <role>"),
    ):
        assert f'{key}: "{command}"' in content, key
    assert 'export const REVIEW_PORT = ":8200";' in content
    # the page names no bare `factory permit` as something to run
    for rel in ("views/GettingStarted.tsx", "gettingStarted/content.ts"):
        text = strip_comments((SRC / rel).read_text(encoding="utf-8"))
        assert not re.search(
            r"factory permit(?! (?:issue|revoke|serve|actor-add))", text.replace("`factory permit`", "")
        ), rel


# ---------------------------------------- the page, rendered from the real answers


def test_the_page_rendered_from_the_real_answers_names_the_backends_operations_and_remedies(
    operating: Any, person: TestClient, nobody: TestClient, tmp_path: Path
) -> None:
    require_toolchain()
    report = run_live(facts_of(operating, person, nobody), tmp_path / "live")
    names = [t["fullName"] for t in report["tests"]]
    failed = [
        (t["fullName"], (t["failureMessages"] or [""])[0][:600])
        for t in report["tests"]
        if t["status"] != "passed"
    ]
    assert failed == [], failed
    assert report["exit_code"] == 0
    for title in LIVE_TESTS:
        hits = [t for t in report["tests"] if title in t["fullName"]]
        assert len(hits) == 1 and hits[0]["status"] == "passed", (title, names)


@pytest.mark.parametrize(
    ("what", "change", "must_fail"),
    [
        (
            "an-operation-the-page-does-not-name",
            lambda f: f | {"operations": [*f["operations"], "approve_permit"]},
            "lists the operations the backend serves",
        ),
        (
            "an-operation-the-backend-lacks",
            lambda f: f | {"operations": [o for o in f["operations"] if o != "cancel_workflow"]},
            "lists the operations the backend serves",
        ),
        (
            "a-remedy-the-page-does-not-name",
            lambda f: (
                f | {"remedies": {**f["remedies"], "serve_as": "factory console serve --operator <id>"}}
            ),
            "names the commands that the backend itself gives",
        ),
        (
            "a-login-route-the-page-denies",
            lambda f: f | {"write_paths": [*f["write_paths"], "/api/session"]},
            "the backend has no login, session or permit write route",
        ),
        (
            "a-permit-write-route-the-page-denies",
            lambda f: f | {"write_paths": [*f["write_paths"], "/api/operations/permit/issue"]},
            "the backend has no login, session or permit write route",
        ),
        (
            "a-permit-command-the-page-does-not-name",
            lambda f: f | {"permit_commands": [*f["permit_commands"], "factory permit approve"]},
            "names the permit sub-commands that exist",
        ),
        (
            "a-review-port-the-page-does-not-name",
            lambda f: f | {"review_port": "9000"},
            "names the permit sub-commands that exist",
        ),
        (
            "a-page-command-the-cli-lacks",
            lambda f: f | {"permit_commands": [c for c in f["permit_commands"] if not c.endswith("serve")]},
            "names the permit sub-commands that exist",
        ),
    ],
    ids=[
        "an-operation-the-page-does-not-name",
        "an-operation-the-backend-lacks",
        "a-remedy-the-page-does-not-name",
        "a-login-route-the-page-denies",
        "a-permit-write-route-the-page-denies",
        "a-permit-command-the-page-does-not-name",
        "a-review-port-the-page-does-not-name",
        "a-page-command-the-cli-lacks",
    ],
)
def test_the_live_run_fails_when_the_backend_and_the_page_disagree(
    operating: Any,
    person: TestClient,
    nobody: TestClient,
    tmp_path: Path,
    what: str,
    change: Any,
    must_fail: str,
) -> None:
    require_toolchain()
    facts = change(facts_of(operating, person, nobody))
    report = run_live(facts, tmp_path / what)
    failed = [t["fullName"] for t in report["tests"] if t["status"] == "failed"]
    assert report["exit_code"] != 0
    assert any(must_fail in name for name in failed), (must_fail, failed)
