"""Y20-S1 / Y20-S2 over HTTP: no login, no permit writes, and the five operations as the console's subject.

ADR-0073 decision 9: the console's login is gone and stop, resume, cancel job, cancel workflow and the review
decision run WITHOUT authentication, as the operating subject the console resolved at its start (`--as`,
or the
one registered human actor); the permit operations left the console (reading permits is unchanged).

S1: there is no way to log in (no `/api/session`, no session cookie, no `--require-login`, no authentication
field in `/api/me`), and there is no permit write (no preview, issue or revoke route, no operation of that
name); the permit READ API answers as before.
S2: the five operations are carried out with no token, through `policy.decide` with the subject's role (a role
the policy does not allow is refused with the policy's answer), idempotently by request id, with an intent row
and an outcome row in the hash-chained audit that name the actor and `via=console_open`. When no subject can
be resolved (no actor, several humans, only agent or service actors) the console starts read-only and every
operation is refused with a coded reason and the remedy; `--as` an agent, a service or an unregistered actor
refuses the start (also on the command line, exit 4).

The project is the review/approval fixture of the labeling and approval kits (real predictions, a real review
queue and desk). Only the Temporal server is scripted (there is none in a test).
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import threading
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient
from typer.testing import CliRunner

from mlops_factory.approval.audit import AuditTrail
from mlops_factory.approval.tokens import register_actor
from mlops_factory.console import actions as act
from mlops_factory.console.app import ConsoleStartupError, create_app, openapi_document
from mlops_factory.console.cli import EXIT_STARTUP, console_app
from mlops_factory.console.routes import operation_routers
from mlops_factory.contracts.base import Role
from mlops_factory.control.budget import STOP_FLAG, Budget
from mlops_factory.control.db import connect, migrate
from mlops_factory.control.ledger import Ledger
from mlops_factory.interfaces.labeling import ReviewRequest
from mlops_factory.paths import FactoryPaths
from mlops_factory.testing.kits import labeling as kit

PORT = 8300
BASE = f"http://127.0.0.1:{PORT}"
ORIGIN = {"Origin": BASE}
CASE = "anomaly_demo"
REPO = Path(__file__).resolve().parents[2]
CSRF_COOKIE = f"fct_csrf_{PORT}"
PATHS = {
    "stop": "/api/operations/kill-switch/stop",
    "resume": "/api/operations/kill-switch/resume",
    "cancel_job": "/api/operations/jobs/cancel",
    "cancel_workflow": "/api/operations/workflows/cancel",
    "review_decide": "/api/operations/review/decide",
}
PERMIT_PATHS = (
    "/api/operations/permits/preview",
    "/api/operations/permits/issue",
    "/api/operations/permits/revoke",
)


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


CLOCK = Clock()


class FakeTemporal:
    """The only scripted part: Temporal. workflow id -> its answer."""

    def __init__(self) -> None:
        self.script: dict[str, Any] = {}
        self.asked: list[str] = []

    def cancel(self, paths: FactoryPaths, workflow_id: str) -> Any:
        self.asked.append(workflow_id)
        answer = self.script.get(workflow_id)
        if answer is None:
            raise act.WorkflowNotFound(workflow_id)
        return answer


@dataclass
class World:
    w: kit.ReviewWorld
    items: list[str]
    temporal: FakeTemporal
    apps: dict[str | None, Any] = field(default_factory=dict)

    @property
    def paths(self) -> FactoryPaths:
        return self.w.paths

    def app_for(self, who: str | None) -> Any:
        """The console started `--as who` (None: no `--as`: several human actors, so no subject)."""
        app = self.apps.get(who)
        if app is None:
            app = create_app(
                self.paths.root, port=PORT, routers=operation_routers(), clock=CLOCK, operate_as=who
            )
            app.state.console_actions = act.ConsoleActions(app.state.console, canceller=self.temporal)
            self.apps[who] = app
        return app


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> Iterator[World]:
    w = kit.world(tmp_path_factory, CASE, tmp_path_factory.mktemp("y20-world"))
    register_actor(w.paths, "owner", Role.business_owner)
    register_actor(w.paths, "admin", Role.factory_admin)
    source, picked = kit.rows(w, 6)
    pids = kit.seed(w, source, picked[:6])
    with w.queue() as q:
        q.request(
            ReviewRequest(
                case=CASE,
                kind="random_audit",
                prediction_ids=tuple(pids),
                reason="label_shortage",
                requested_by="y20-test",
            )
        )
    with w.review_desk() as desk:
        items = [it.item_id for it in desk.store.items(CASE)]
        assert len(items) == 6
        for item in items[:4]:  # the reviewer opened them on the review screen (the console shows no input)
            desk.present(w.tokens["rev1"], item, channel="library")
    out = World(w, items, FakeTemporal())
    yield out
    for app in out.apps.values():
        app.state.console.close()


@pytest.fixture(autouse=True)
def clean_state(world: World) -> Iterator[None]:
    CLOCK.t += 61.0  # a new audit window for the budgeted rows
    yield
    with Ledger(world.paths.control_db) as led:
        Budget(led).set_flag(STOP_FLAG, "0", actor="test", reason="reset")


class Page:
    """A page of one console: the CSRF value it fetched (its cookie stays in the jar) and a way to post."""

    def __init__(self, world: World, who: str | None) -> None:
        self.client = TestClient(world.app_for(who), base_url=BASE, raise_server_exceptions=False)
        r = self.client.get("/api/csrf")
        assert r.status_code == 200, r.text
        self.csrf = r.json()["csrf"]

    def post(self, path: str, body: Any = None, **kw: Any) -> Any:
        headers = {**ORIGIN, "X-CSRF-Token": self.csrf, **kw.pop("headers", {})}
        return self.client.post(path, json=body, headers=headers, **kw)

    def close(self) -> None:
        self.client.close()


@pytest.fixture
def pages(world: World) -> Iterator[Any]:
    opened: list[Page] = []

    def open_page(who: str | None) -> Page:
        page = Page(world, who)
        opened.append(page)
        return page

    yield open_page
    for page in opened:
        page.close()


def rid(tag: str) -> str:
    return f"y20-{tag}-{uuid.uuid4().hex[:12]}"


def wid(n: int = 1) -> str:
    return f"pipeline-anomaly-{n:010d}-{n:010d}-{n:09d}"


def body_of(world: World, op: str, **over: Any) -> dict[str, Any]:
    shapes: dict[str, dict[str, Any]] = {
        "stop": {"reason": "maintenance window"},
        "resume": {"reason": "maintenance is over"},
        "cancel_job": {"reason": "no longer needed", "job_id": "job-0123456789abcdef"},
        "cancel_workflow": {"reason": "the stage is stuck", "workflow_id": wid()},
        "review_decide": {
            "item_id": world.items[0],
            "expected_revision": 0,
            "action": "hold",
            "reason": "needs_context",
        },
    }
    return {"request_id": rid(op), **shapes[op], **over}


def sql(world: World, query: str, args: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
    conn = sqlite3.connect(world.paths.control_db)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(query, args).fetchall()
    finally:
        conn.close()


def state_of(world: World) -> dict[str, Any]:
    return {
        "flag": [tuple(r) for r in sql(world, "SELECT name, value, set_by, reason FROM flags ORDER BY name")],
        "jobs": [tuple(r) for r in sql(world, "SELECT job_id, state FROM jobs ORDER BY job_id")],
        "permits": sql(world, "SELECT COUNT(*) AS n FROM release_permits")[0]["n"],
        "revocations": sql(world, "SELECT COUNT(*) AS n FROM permit_revocations")[0]["n"],
        "decisions": [
            tuple(r)
            for r in sql(world, "SELECT item_id, revision, state_after FROM review_decisions ORDER BY 1, 2")
        ],
        "workflows": list(world.temporal.asked),
    }


def audit_of(world: World) -> list[Any]:
    conn = connect(world.paths.control_db)
    try:
        return list(AuditTrail(conn).entries())
    finally:
        conn.close()


def console_rows(world: World, kind: str = act.AUDIT_KIND) -> list[Any]:
    return [e for e in audit_of(world) if e.kind == kind]


# ============================================================================== Y20-S1: no login, no permit
# writes


def test_there_is_no_login_route_session_cookie_or_me_authentication(world: World, pages: Any) -> None:
    page = pages("operator")
    for method in ("POST", "DELETE", "PUT", "PATCH", "GET"):
        # with the Origin, the cookie and the CSRF value all right: the route does not exist
        r = page.client.request(
            method,
            "/api/session",
            json={"token": world.w.tokens["operator"]},
            headers={**ORIGIN, "X-CSRF-Token": page.csrf},
        )
        assert r.status_code in (404, 405), (method, r.status_code)
        assert "set-cookie" not in r.headers and world.w.tokens["operator"] not in r.text
    doc = page.client.get("/api/openapi.json").json()
    assert not [p for p in doc["paths"] if "session" in p or "login" in p or "logout" in p]
    assert "LoginRequest" not in doc["components"]["schemas"]
    # what `/api/me` says: who the operations run as, and nothing about a session or a sign-in
    me = page.client.get("/api/me").json()
    assert set(me) == {"can_operate", "actor_id", "role", "read_only", "reason", "remedies", "auto_selected"}
    assert not {"authenticated", "expires_in_s", "token", "csrf"} & set(me)
    props = doc["components"]["schemas"]["MeResponse"]["properties"]
    assert set(props) == set(me)
    # the only cookie the console ever sets is the CSRF value's, and only by its own route
    sweep = [p for p, ops in doc["paths"].items() if "get" in ops]
    fresh = TestClient(world.app_for("operator"), base_url=BASE, raise_server_exceptions=False)
    try:
        for path in sweep:
            r = fresh.get(path.replace("{digest}", "sha256:" + "0" * 64))
            assert ("set-cookie" in r.headers) == (path == "/api/csrf"), path
            if "set-cookie" in r.headers:
                assert r.headers["set-cookie"].startswith(f"{CSRF_COOKIE}=")
        assert [c.name for c in fresh.cookies.jar] == [CSRF_COOKIE]
    finally:
        fresh.close()


def test_require_login_is_not_an_option_and_no_session_machinery_is_left() -> None:
    result = CliRunner().invoke(console_app, ["serve", "--port", "18300", "--require-login"])
    assert result.exit_code == 2  # a usage error: no such option
    help_text = CliRunner().invoke(console_app, ["serve", "--help"]).output
    assert "--require-login" not in help_text and "--as" in help_text
    with pytest.raises(TypeError):
        create_app(None, require_login=True)  # type: ignore[call-arg]
    from mlops_factory.console import auth, security

    for module, names in (
        (auth, ("SessionStore", "LoginThrottle", "Session", "anonymous_viewer")),
        (security, ("current_session", "current_viewer", "require_human", "LOGIN_ROUTE", "PUBLIC_ROUTES")),
    ):
        for name in names:
            assert not hasattr(module, name), (module.__name__, name)


def test_there_is_no_permit_write_route_and_nothing_acts_on_a_permit(world: World, pages: Any) -> None:
    page = pages("operator")
    before = state_of(world)
    rows = len(audit_of(world))
    body = {
        "request_id": rid("permit"),
        "candidate": "sha256:" + "a" * 64,
        "evaluation_report": "sha256:" + "b" * 64,
        "case": CASE,
        "review": "sha256:" + "c" * 64,
        "permit_id": "permit-0123456789abcdef",
        "reason": "withdrawn by the test",
    }
    for path in (*PERMIT_PATHS, "/api/permits", "/api/releases/permits"):
        for method in ("POST", "PUT", "PATCH", "DELETE"):
            r = page.client.request(method, path, json=body, headers={**ORIGIN, "X-CSRF-Token": page.csrf})
            assert r.status_code in (404, 405), (method, path, r.status_code)
    assert state_of(world) == before and len(audit_of(world)) == rows
    # not in the published description, not in the operations the actions know, not in the routers
    doc = openapi_document()
    assert not [p for p in doc["paths"] if "permit" in p and set(doc["paths"][p]) - {"get"}], doc["paths"]
    assert set(act.OPERATIONS) == set(PATHS) and "permit" not in " ".join(sorted(act.OPERATIONS))
    for router in operation_routers():
        assert not [r for r in router.routes if "permit" in getattr(r, "path", "")]
    # the CLI and the :8200 screen keep their own authentication: the desk still wants a token to issue/revoke
    import inspect

    from mlops_factory.approval.permits import PermitDesk

    for name in ("issue", "revoke"):
        params = list(inspect.signature(getattr(PermitDesk, name)).parameters)
        assert params[1] == "token", (name, params)


def test_the_permit_read_api_is_unchanged_and_open(world: World, pages: Any) -> None:
    ledger_permits = sql(world, "SELECT COUNT(*) AS n FROM release_permits")[0]["n"]
    readers = {who: pages(who) for who in ("operator", None)}
    answers = {}
    for who, page in readers.items():
        r = page.client.get("/api/releases/permits", params={"limit": 100})
        assert r.status_code == 200, (who, r.text[:200])
        assert r.headers["content-type"].startswith("application/json")
        answers[who] = r.json()
    body = answers["operator"]
    assert set(body) == set(answers[None]) and body["total"] == answers[None]["total"]
    assert body["total"]["value"] == ledger_permits or body["total"]["state"] != "measured"
    # no write capability leaks into the read model: it is rows, counts and codes
    text = json.dumps(body)
    for word in ("issuable", "expiry_hours", "review_digest", "token"):
        assert word not in text, word
    assert page_get_status(readers["operator"], "/api/releases/operations") == 200


def page_get_status(page: Page, path: str) -> int:
    return int(page.client.get(path, params={"limit": 5}).status_code)


# ============================================================================== Y20-S2: the five
# operations, no token


def test_the_five_operations_run_without_a_token_as_the_subject_and_leave_intent_and_outcome_rows(
    world: World, pages: Any
) -> None:
    operator, reviewer = pages("operator"), pages("rev1")
    with Ledger(world.paths.control_db) as led:
        job, _ = led.submit_job("train", f"y20-{uuid.uuid4().hex[:8]}", {"n": 1}, actor="t", case_id=CASE)
    world.temporal.script = {wid(31): "cancel_requested"}
    try:
        sent = [
            (operator, "stop", body_of(world, "stop", reason="stop everything now")),
            (operator, "resume", body_of(world, "resume", reason="we may continue")),
            (operator, "cancel_job", body_of(world, "cancel_job", job_id=job.job_id)),
            (operator, "cancel_workflow", body_of(world, "cancel_workflow", workflow_id=wid(31))),
            (reviewer, "review_decide", body_of(world, "review_decide", item_id=world.items[0])),
        ]
        rows_before = len(audit_of(world))
        for page, op, body in sent:
            assert "token" not in body  # not one of them carries one
            r = page.post(PATHS[op], body)
            assert r.status_code == 200, (op, r.status_code, r.text)
            assert r.json()["operation"] == op and r.json()["outcome"] in ("done", "already_done")
    finally:
        world.temporal.script = {}
    new = audit_of(world)[rows_before:]
    by_kind: dict[str, list[Any]] = {}
    for row in new:
        by_kind.setdefault(row.kind, []).append(row)
    # intent rows come first for everything but the fail-open stop; every outcome row follows its intent
    assert [r.detail["operation"] for r in by_kind[act.INTENT_KIND]] == [
        "resume",
        "cancel_job",
        "cancel_workflow",
        "review_decide",
    ]
    assert [r.detail["operation"] for r in by_kind[act.AUDIT_KIND]] == [op for _, op, _ in sent]
    for kind_rows in by_kind.values():
        for row in kind_rows:
            assert row.detail["via"] == "console_open"
            assert row.actor_id == ("rev1" if row.detail["operation"] == "review_decide" else "operator")
            assert row.actor_role == (
                "reviewer" if row.detail["operation"] == "review_decide" else "model_operator"
            )
    for (_, _op, body), row in zip(sent, by_kind[act.AUDIT_KIND], strict=True):
        assert row.outcome == "allow" and row.detail["request_id"] == body["request_id"]
        assert row.detail["request_digest"].startswith("sha256:")
    positions = {id(r): i for i, r in enumerate(new)}
    for intent, outcome in zip(by_kind[act.INTENT_KIND], by_kind[act.AUDIT_KIND][1:], strict=True):
        assert positions[id(intent)] < positions[id(outcome)]
    # the effects are real: the job is cancelled, the workflow was asked, the item is held, the switch is
    # clear
    with Ledger(world.paths.control_db) as led:
        assert led.get_job(job.job_id).state == "cancelled"
    assert wid(31) in world.temporal.asked
    assert [
        (d["state_after"], d["revision"])
        for d in sql(world, "SELECT * FROM review_decisions WHERE item_id=?", (world.items[0],))
    ][-1] == ("held", 1)
    assert sql(world, "SELECT value FROM flags WHERE name='stop'")[0]["value"] == "0"
    conn = connect(world.paths.control_db)
    try:
        assert AuditTrail(conn).verify() == []
    finally:
        conn.close()


def test_a_role_the_policy_does_not_allow_is_refused_with_the_policys_answer_and_a_row(
    world: World, pages: Any
) -> None:
    owner, reviewer, operator = pages("owner"), pages("rev1"), pages("operator")
    before, rows = state_of(world), len(audit_of(world))
    cases = [
        (owner, "stop", "policy_denied"),
        (owner, "resume", "policy_denied"),
        (owner, "cancel_job", "policy_denied"),
        (owner, "cancel_workflow", "policy_denied"),
        (reviewer, "stop", "policy_denied"),
        (operator, "review_decide", "forbidden"),  # only the reviewer role decides on queue items
    ]
    for page, op, code in cases:
        r = page.post(PATHS[op], body_of(world, op))
        assert (r.status_code, r.json()["error"]) == (403, code), (op, r.text)
    assert state_of(world) == before
    new = audit_of(world)[rows:]
    # a refusal by the policy is one outcome row and no intent row (nothing was about to be done); the review
    # desk decides inside the operation, so its refusal comes after the intent it wrote first
    assert [(e.kind, e.outcome) for e in new] == [(act.AUDIT_KIND, "deny")] * (len(cases) - 1) + [
        (act.INTENT_KIND, "recorded"),
        (act.AUDIT_KIND, "deny"),
    ]
    outcomes = [e for e in new if e.kind == act.AUDIT_KIND]
    assert [(e.detail["operation"], e.detail["code"]) for e in outcomes] == [(op, c) for _, op, c in cases]
    assert all(e.detail["via"] == "console_open" for e in new)
    r = owner.post(PATHS["stop"], body_of(world, "stop"))
    assert any("may not stop" in x for x in r.json()["reasons"])  # the policy's own sentence
    # a request that names another actor or a token is not a way round: the body is closed
    r = owner.post(
        PATHS["stop"], body_of(world, "stop", actor_id="operator", token=world.w.tokens["operator"])
    )
    assert r.status_code == 422 and world.w.tokens["operator"] not in r.text
    assert state_of(world) == before


def test_a_request_id_makes_each_operation_idempotent_and_a_double_submit_does_one_thing(
    world: World, pages: Any
) -> None:
    operator = pages("operator")
    rows = len(console_rows(world))
    stop = body_of(world, "stop", reason="one stop for the whole afternoon")
    first = operator.post(PATHS["stop"], stop)
    assert first.status_code == 200 and first.json()["outcome"] == "done"
    events = sql(world, "SELECT COUNT(*) AS n FROM events")[0]["n"]
    for _ in range(3):
        again = operator.post(PATHS["stop"], stop)
        assert again.status_code == 200 and again.json()["outcome"] == "replayed"
    assert sql(world, "SELECT COUNT(*) AS n FROM events")[0]["n"] == events  # nothing was done twice
    changed = operator.post(PATHS["stop"], {**stop, "reason": "a different reason, same id"})
    assert (changed.status_code, changed.json()["error"]) == (409, "idempotency_conflict")
    outcomes = [e.detail.get("outcome") for e in console_rows(world)[rows:]]
    assert outcomes == ["done", "replayed", "replayed", "replayed", "refused"]
    # a double submit from six pages at once
    clients = [pages("operator") for _ in range(6)]
    cancel = body_of(world, "resume", reason="the button was pressed six times")
    answers: list[Any] = []
    gate = threading.Barrier(len(clients))

    def press(c: Page) -> None:
        gate.wait()
        answers.append(c.post(PATHS["resume"], cancel))

    threads = [threading.Thread(target=press, args=(c,)) for c in clients]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert [a.status_code for a in answers] == [200] * 6
    assert sorted(a.json()["outcome"] for a in answers) == ["done"] + ["replayed"] * 5


def test_the_audit_fails_closed_for_everything_but_the_emergency_stop_over_http(
    world: World, pages: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    operator, reviewer = pages("operator"), pages("rev1")
    with Ledger(world.paths.control_db) as led:
        job, _ = led.submit_job("train", f"y20-{uuid.uuid4().hex[:8]}", {"n": 2}, actor="t", case_id=CASE)
    audit = world.app_for("operator").state.console.audit
    audit_r = world.app_for("rev1").state.console.audit

    def broken(*a: Any, **k: Any) -> None:
        raise sqlite3.OperationalError("database is locked")

    before = state_of(world)
    # (set the switch first, so that `resume` has something to refuse to clear)
    assert (
        operator.post(PATHS["stop"], body_of(world, "stop", reason="set before the audit breaks")).status_code
        == 200
    )
    stopped = state_of(world)
    for a in (audit, audit_r):
        monkeypatch.setattr(a, "record", broken)
        monkeypatch.setattr(a, "record_limited", broken)
    calls = [
        (operator, "cancel_job", body_of(world, "cancel_job", job_id=job.job_id)),
        (operator, "cancel_workflow", body_of(world, "cancel_workflow", workflow_id=wid(41))),
        (operator, "resume", body_of(world, "resume", reason="resume with the audit down")),
        (reviewer, "review_decide", body_of(world, "review_decide", item_id=world.items[1])),
    ]
    for page, op, body in calls:
        r = page.post(PATHS[op], body)
        assert (r.status_code, r.json()["error"]) == (503, "audit_failed"), (op, r.text)
        assert "nothing was done" in r.json()["reasons"][0], op
    after = state_of(world)
    assert after == stopped, "an operation acted although its intent row could not be written"
    assert world.temporal.asked == before["workflows"]  # Temporal was never asked
    # the emergency stop is the exception: it works with the audit down and says what it could not record
    with Ledger(world.paths.control_db) as led:
        Budget(led).set_flag(STOP_FLAG, "0", actor="test", reason="clear for the emergency stop")
    r = operator.post(PATHS["stop"], body_of(world, "stop", reason="the audit database is gone"))
    assert (r.status_code, r.json()["error"]) == (503, "audit_failed")
    assert "was carried out" in r.json()["reasons"][0]
    assert sql(world, "SELECT value FROM flags WHERE name='stop'")[0]["value"] == "1"  # it acted


# ============================================================================== Y20-S2: no subject, bad --as


def make_project(root: Path, actors: dict[str, Role]) -> FactoryPaths:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    policy = root / "contracts" / "policy"
    policy.mkdir(parents=True)
    shutil.copyfile(REPO / "contracts" / "policy" / "operations.yaml", policy / "operations.yaml")
    paths = FactoryPaths(root)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    for actor, role in actors.items():
        register_actor(paths, actor, role)
    return paths


@pytest.mark.parametrize(
    ("actors", "reason", "remedy"),
    [
        ({}, "no_actor_registered", "factory permit actor-add"),
        ({"claude": Role.agent}, "no_human_actor", "factory permit actor-add"),
        ({"claude": Role.agent, "serving": Role.service}, "no_human_actor", "factory permit actor-add"),
        (
            {"alice": Role.reviewer, "olga": Role.model_operator},
            "several_human_actors",
            "factory console serve --as <actor-id>",
        ),
    ],
)
def test_without_a_subject_the_console_starts_read_only_and_refuses_every_operation_with_the_remedy(
    tmp_path: Path, actors: dict[str, Role], reason: str, remedy: str
) -> None:
    paths = make_project(tmp_path / "p", actors)
    app = create_app(paths.root, port=PORT, routers=operation_routers())
    try:
        with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
            me = c.get("/api/me").json()
            assert (me["can_operate"], me["read_only"], me["actor_id"], me["role"]) == (
                False,
                True,
                None,
                None,
            )
            assert me["reason"] == reason and me["remedies"] == [remedy]
            assert c.get("/api/overview").status_code == 200  # it reads
            csrf = c.get("/api/csrf").json()["csrf"]
            bodies = {
                "stop": {"request_id": rid("ro"), "reason": "must not run"},
                "resume": {"request_id": rid("ro"), "reason": "must not run"},
                "cancel_job": {
                    "request_id": rid("ro"),
                    "reason": "must not run",
                    "job_id": "job-0123456789abcdef",
                },
                "cancel_workflow": {"request_id": rid("ro"), "reason": "must not run", "workflow_id": wid()},
                "review_decide": {
                    "request_id": rid("ro"),
                    "item_id": "ri-" + "0" * 24,
                    "expected_revision": 0,
                    "action": "hold",
                    "reason": "unsure",
                },
            }
            for op, body in bodies.items():
                r = c.post(PATHS[op], json=body, headers={**ORIGIN, "X-CSRF-Token": csrf})
                assert (r.status_code, r.json()["error"]) == (403, "no_operating_subject"), (op, r.text)
                assert any(remedy in x for x in r.json()["reasons"]), (op, r.json())
            with Ledger(paths.control_db) as led:
                assert not Budget(led).stopped() and led.jobs() == []
    finally:
        app.state.console.close()
    # the refusals are rows of the console's own, naming no actor and no operation body
    conn = connect(paths.control_db)
    try:
        rows = [e for e in AuditTrail(conn).entries() if e.kind.startswith("console_")]
    finally:
        conn.close()
    assert rows and all(e.actor_id is None and e.detail["via"] == "console_open" for e in rows)
    assert {e.kind for e in rows} <= {"console_refused", "console_audit_summary"}


@pytest.mark.parametrize(
    ("who", "code"),
    [("claude", "subject_not_human"), ("serving", "subject_not_human"), ("ghost", "subject_unknown")],
)
def test_as_an_agent_a_service_or_an_unregistered_actor_refuses_the_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, who: str, code: str
) -> None:
    paths = make_project(
        tmp_path / "p", {"alice": Role.reviewer, "claude": Role.agent, "serving": Role.service}
    )
    with pytest.raises(ConsoleStartupError) as info:
        create_app(paths.root, operate_as=who)
    assert info.value.code == code
    # on the command line: exit 4 with the reason, nothing listens
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(paths.root))
    res = CliRunner().invoke(console_app, ["serve", "--port", "18312", "--as", who])
    assert res.exit_code == EXIT_STARTUP and f"reason={code}" in res.output
    assert "Traceback" not in res.output


def test_one_human_is_the_subject_by_default_and_as_chooses_among_several(tmp_path: Path) -> None:
    paths = make_project(tmp_path / "p", {"olga": Role.model_operator, "claude": Role.agent})
    app = create_app(paths.root, port=PORT, routers=operation_routers())
    try:
        with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
            me = c.get("/api/me").json()
            assert (me["can_operate"], me["actor_id"], me["role"]) == (True, "olga", "model_operator")
            csrf = c.get("/api/csrf").json()["csrf"]
            r = c.post(
                PATHS["stop"],
                json={"request_id": rid("one"), "reason": "the only human operates"},
                headers={**ORIGIN, "X-CSRF-Token": csrf},
            )
            assert r.status_code == 200 and r.json()["outcome"] == "done", r.text
    finally:
        app.state.console.close()
    register_actor(paths, "rita", Role.reviewer)
    app = create_app(paths.root, port=PORT, routers=operation_routers(), operate_as="rita")
    try:
        with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
            assert c.get("/api/me").json()["actor_id"] == "rita"
    finally:
        app.state.console.close()
    conn = connect(paths.control_db)
    try:
        done = [e for e in AuditTrail(conn).entries(kind=act.AUDIT_KIND)]
    finally:
        conn.close()
    assert [(e.actor_id, e.actor_role, e.detail["via"]) for e in done] == [
        ("olga", "model_operator", "console_open")
    ]


def test_two_simultaneous_first_requests_with_one_request_id_do_the_operation_once(tmp_path: Path) -> None:
    """The operations object is built on the first request, in the threadpool. Two first requests at the same
    moment must share ONE object (one lock table, one result cache), or one request id would be done twice."""
    for attempt in range(5):  # the race is narrow: try it on several fresh apps
        paths = make_project(tmp_path / f"p{attempt}", {"olga": Role.model_operator})
        app = create_app(paths.root, port=PORT, routers=operation_routers())
        assert (
            getattr(app.state, "console_actions", None) is None
        )  # nothing built yet: the first request does
        try:
            clients = [TestClient(app, base_url=BASE, raise_server_exceptions=False) for _ in range(6)]
            csrf = [c.get("/api/csrf").json()["csrf"] for c in clients]
            body = {"request_id": f"y20-race-{attempt:04d}-aaaa", "reason": "the first requests race"}
            answers: list[Any] = []
            gate = threading.Barrier(len(clients))

            def press(
                c: TestClient, value: str, gate: Any = gate, answers: Any = answers, body: Any = body
            ) -> None:
                gate.wait()
                answers.append(c.post(PATHS["stop"], json=body, headers={**ORIGIN, "X-CSRF-Token": value}))

            threads = [
                threading.Thread(target=press, args=(c, v)) for c, v in zip(clients, csrf, strict=True)
            ]
            [t.start() for t in threads]
            [t.join() for t in threads]
            assert [a.status_code for a in answers] == [200] * len(clients), [a.text for a in answers]
            assert sorted(a.json()["outcome"] for a in answers) == ["done"] + ["replayed"] * (
                len(clients) - 1
            )
            conn = connect(paths.control_db)
            try:
                flag_events = conn.execute("SELECT COUNT(*) FROM events WHERE entity='flag'").fetchone()[0]
                rows = [e for e in AuditTrail(conn).entries(kind=act.AUDIT_KIND)]
            finally:
                conn.close()
            assert flag_events == 1 and len(rows) == len(
                clients
            )  # the switch was set once; every press is a row
        finally:
            app.state.console.close()
