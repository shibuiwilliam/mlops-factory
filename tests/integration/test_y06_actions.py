"""Y06-S1 and Y06-S2 over HTTP: who may operate the console, the browser guards, idempotency and the audit.

The project is a private copy of the anomaly fixture (the G03 approval template with a review queue of real
predictions; synthetic readings: structure checks only). The app is `create_app(routers=operation_routers())`
on loopback, driven by `TestClient` with real sessions, cookies, Origin and CSRF headers. Only the Temporal
server is scripted (there is none in a test); the permit desk and the review desk are the real ones.

S1: the agent and the service cannot do any operation (each of the eight, over HTTP, with a state check that
nothing changed), a stranger gets 401, a human role the policy does not allow is refused with the policy's
own answer and an audit row, and a token that is not the signed-in actor's is refused (403, not 401).
S2: a missing or wrong CSRF value, a missing or foreign Origin, a cross-site request and a rebinding Host are
refused for every operation and change nothing; a double submit does one thing; a resend is a replay and a
changed resend a 409; every attempt that reaches the operations is one audit row of the hash-chained
approval audit, and a changed row is found; no token and no canary text is in an answer, an audit row or a
log record.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from mlops_factory.approval.audit import AuditTrail
from mlops_factory.approval.permits import PermitDesk
from mlops_factory.approval.review import tracked_model_cards
from mlops_factory.approval.tokens import register_actor
from mlops_factory.console import actions as act
from mlops_factory.console.app import create_app
from mlops_factory.console.auth import AUDIT_FAILURES_PER_WINDOW
from mlops_factory.console.routes import default_routers, operation_routers
from mlops_factory.contracts.base import Role
from mlops_factory.control.budget import STOP_FLAG, Budget
from mlops_factory.control.db import connect
from mlops_factory.control.ledger import Ledger
from mlops_factory.interfaces.labeling import ReviewRequest
from mlops_factory.paths import FactoryPaths
from mlops_factory.runtime.releases import provider
from mlops_factory.testing import anomaly as anomaly_project
from mlops_factory.testing.kits import labeling as kit

PORT = 8300
BASE = f"http://127.0.0.1:{PORT}"
ORIGIN = {"Origin": BASE}
CASE = "anomaly"
CANARIES = {
    "sms": "CANARY-SMS-win-a-free-prize-7f3a9c",
    "label": "CANARY-EVAL-LABEL-5d2e77",
    "history": "CANARY-CUSTOMER-HISTORY-c0ffee12",
}


class Clock:
    """The console's monotonic clock: a test moves it past the audit budget window between tests."""

    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


CLOCK = Clock()


class FakeTemporal:
    """The only scripted part: Temporal (no server in a test). id -> answer or exception."""

    def __init__(self) -> None:
        self.script: dict[str, Any] = {}
        self.asked: list[str] = []

    def cancel(self, paths: FactoryPaths, workflow_id: str) -> Any:
        self.asked.append(workflow_id)
        answer = self.script.get(workflow_id)
        if callable(answer):
            answer = answer()
        if isinstance(answer, Exception):
            raise answer
        if answer is None:
            raise act.WorkflowNotFound(workflow_id)
        return answer


@dataclass
class World:
    w: kit.ReviewWorld
    template: Any
    tokens: dict[str, str]
    items: list[str]
    presented: list[str]  # items the reviewer opened on the review screen first
    app: Any
    temporal: FakeTemporal
    logs: list[str] = field(default_factory=list)

    @property
    def paths(self) -> FactoryPaths:
        return self.w.paths


def wid(n: int = 1) -> str:
    return f"pipeline-anomaly-{n:010d}-{n:010d}-{n:09d}"


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> Iterator[World]:
    from mlops_factory.testing.kits.approval import shared_template

    template = shared_template(tmp_path_factory)
    dest = tmp_path_factory.mktemp("y06-world")
    w = kit.world(tmp_path_factory, CASE, dest)
    tokens = dict(w.tokens)
    tokens["owner"] = register_actor(w.paths, "owner", Role.business_owner)
    tokens["admin"] = register_actor(w.paths, "admin", Role.factory_admin)

    source, picked = kit.rows(w, 6)
    pids = kit.seed(w, source, picked[:6])
    with w.queue() as q:
        q.request(
            ReviewRequest(
                case=CASE,
                kind="random_audit",
                prediction_ids=tuple(pids),
                reason="label_shortage",
                requested_by="y06-test",
            )
        )
    with w.review_desk() as desk:
        items = [it.item_id for it in desk.store.items(CASE)]
        assert len(items) == 6
        presented = items[:3]
        for (
            item
        ) in presented:  # the reviewer opens them on the review screen (the console never shows inputs)
            desk.present(tokens["rev1"], item, channel="library")

    card = tracked_model_cards(w.paths, anomaly_project.local_store(w.paths.root))

    def make_desk(paths: FactoryPaths, hashes: Any) -> PermitDesk:
        return PermitDesk(paths, tokens=hashes, current_release=provider(paths), model_card=card)

    with make_desk(w.paths, w.hashes()) as desk:
        desk.set_settings(tokens["operator"], case=CASE, default_expiry_hours=24, max_expiry_hours=72)

    app = create_app(w.paths.root, port=PORT, routers=operation_routers(), clock=CLOCK)
    temporal = FakeTemporal()
    app.state.console_actions = act.ConsoleActions(
        app.state.console, desk_factory=make_desk, canceller=temporal
    )
    yield World(w, template, tokens, items, presented, app, temporal)
    app.state.console.close()


@pytest.fixture(autouse=True)
def switch_is_clear(world: World) -> Iterator[None]:
    CLOCK.t += 61.0  # a new audit window for the noisy refusals (reauthentication, invalid bodies)
    yield
    with Ledger(world.paths.control_db) as led:
        Budget(led).set_flag(STOP_FLAG, "0", actor="test", reason="reset")


class Human:
    """One signed-in browser: its cookie, its CSRF value and a way to post like the frontend does."""

    def __init__(self, world: World, who: str) -> None:
        self.world, self.who, self.token = world, who, world.tokens[who]
        self.client = TestClient(world.app, base_url=BASE, raise_server_exceptions=False)
        r = self.client.post("/api/session", json={"token": self.token}, headers=ORIGIN)
        assert r.status_code == 200, r.text
        self.csrf = self.client.get("/api/csrf").json()["csrf"]

    def post(self, path: str, body: dict[str, Any] | None = None, **kw: Any) -> Any:
        headers = {**ORIGIN, "X-CSRF-Token": self.csrf, **kw.pop("headers", {})}
        if "content" in kw:
            return self.client.post(path, headers=headers, **kw)
        return self.client.post(path, json=body, headers=headers, **kw)

    def close(self) -> None:
        self.client.close()


@pytest.fixture
def browsers(world: World) -> Iterator[Any]:
    opened: list[Human] = []

    def sign_in(who: str) -> Human:
        h = Human(world, who)
        opened.append(h)
        return h

    yield sign_in
    for h in opened:
        h.close()


def rid(tag: str = "op") -> str:
    return f"y06-{tag}-{uuid.uuid4().hex[:12]}"


def body_for(world: World, op: str, who: str, **over: Any) -> dict[str, Any]:
    """A well-formed request of each operation (the agent's and the service's are well formed too)."""
    token = world.tokens[who]
    digest = world.template.candidates[0]
    base: dict[str, Any] = {"token": token, "request_id": rid(op)}
    shapes: dict[str, dict[str, Any]] = {
        "stop": {"reason": "maintenance window"},
        "resume": {"reason": "maintenance is over"},
        "cancel_job": {"reason": "no longer needed", "job_id": "job-0123456789abcdef"},
        "cancel_workflow": {"reason": "the stage is stuck", "workflow_id": wid()},
        "permit_preview": {"candidate": digest, "evaluation_report": world.template.reports[0]},
        "permit_issue": {
            "candidate": digest,
            "evaluation_report": world.template.reports[0],
            "case": CASE,
            "review": digest,
        },
        "permit_revoke": {"reason": "candidate withdrawn", "permit_id": "permit-0123456789abcdef"},
        "review_decide": {
            "item_id": world.items[0],
            "expected_revision": 0,
            "action": "hold",
            "reason": "unsure",
        },
    }
    out = {**base, **shapes[op], **over}
    if op == "permit_preview":
        out.pop("token")
    return out


PATHS = {
    "stop": "/api/operations/kill-switch/stop",
    "resume": "/api/operations/kill-switch/resume",
    "cancel_job": "/api/operations/jobs/cancel",
    "cancel_workflow": "/api/operations/workflows/cancel",
    "permit_preview": "/api/operations/permits/preview",
    "permit_issue": "/api/operations/permits/issue",
    "permit_revoke": "/api/operations/permits/revoke",
    "review_decide": "/api/operations/review/decide",
}


def test_every_operation_has_a_route() -> None:
    assert set(PATHS) == set(act.OPERATIONS)


# ----------------------------------------------------------------------------- state probes


def sql(world: World, query: str, args: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
    conn = sqlite3.connect(world.paths.control_db)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(query, args).fetchall()
    finally:
        conn.close()


def state_of(world: World) -> dict[str, Any]:
    """Everything an operation could change, as comparable values."""
    return {
        "flag": [tuple(r) for r in sql(world, "SELECT name, value, set_by, reason FROM flags ORDER BY name")],
        "events": sql(world, "SELECT COUNT(*) AS n FROM events")[0]["n"],
        "jobs": [tuple(r) for r in sql(world, "SELECT job_id, state FROM jobs ORDER BY job_id")],
        "permits": sql(world, "SELECT COUNT(*) AS n FROM release_permits")[0]["n"],
        "revocations": sql(world, "SELECT COUNT(*) AS n FROM permit_revocations")[0]["n"],
        "decisions": [
            tuple(r)
            for r in sql(
                world,
                "SELECT item_id, revision, state_after FROM review_decisions ORDER BY item_id, revision",
            )
        ],
        "workflows": list(world.temporal.asked),
    }


def console_rows(world: World) -> list[Any]:
    conn = connect(world.paths.control_db)
    try:
        return AuditTrail(conn).entries(kind=act.AUDIT_KIND)
    finally:
        conn.close()


# ----------------------------------------------------------------------------- S1: who may operate


@pytest.mark.parametrize("who", ["claude", "svc"])
def test_the_agent_and_the_service_cannot_do_any_operation(world: World, browsers: Any, who: str) -> None:
    client = browsers(who)
    before = state_of(world)
    for op, path in PATHS.items():
        r = client.post(path, body_for(world, op, who))
        assert r.status_code == 403, (op, r.text)
        assert r.json() == {
            "error": "read_only_role",
            "reasons": [f"the {'agent' if who == 'claude' else 'service'} role is read-only in the console"],
        }, op
    assert state_of(world) == before
    # the same requests from a human are well formed: the refusal above is about the role, not the shape
    human = browsers("operator")
    assert human.post(PATHS["stop"], body_for(world, "stop", "operator")).status_code == 200


def test_a_stranger_and_a_bearer_token_without_a_session_are_unauthenticated(world: World) -> None:
    before = state_of(world)
    # (no `with`: entering a TestClient runs the app's lifespan, which would close the shared console)
    anonymous = TestClient(world.app, base_url=BASE, raise_server_exceptions=False)
    for op, path in PATHS.items():
        for headers in ({**ORIGIN}, {**ORIGIN, "Authorization": f"Bearer {world.tokens['operator']}"}):
            r = anonymous.post(path, json=body_for(world, op, "operator"), headers=headers)
            assert r.status_code == 401 and r.json()["error"] == "not_authenticated", op
    assert state_of(world) == before


def test_a_human_role_the_policy_does_not_allow_is_refused_and_audited(world: World, browsers: Any) -> None:
    owner, reviewer, operator = browsers("owner"), browsers("rev1"), browsers("operator")
    before_rows = len(console_rows(world))
    before = state_of(world)
    cases = [
        (owner, "stop", 403, "policy_denied"),
        (owner, "resume", 403, "policy_denied"),
        (owner, "cancel_job", 403, "policy_denied"),
        (owner, "cancel_workflow", 403, "policy_denied"),
        (reviewer, "stop", 403, "policy_denied"),
        (reviewer, "permit_issue", 403, "forbidden"),  # a reviewer is no approver of releases
        (operator, "review_decide", 403, "forbidden"),  # only the reviewer role may decide on queue items
    ]
    for client, op, status, code in cases:
        r = client.post(PATHS[op], body_for(world, op, client.who))
        assert (r.status_code, r.json()["error"]) == (status, code), (client.who, op, r.text)
    assert state_of(world) == before
    rows = console_rows(world)[before_rows:]
    assert len(rows) == len(cases)  # one row per attempt, in order
    for row, (client, op, status, code) in zip(rows, cases, strict=True):
        assert row.outcome == "deny" and row.detail["operation"] == op
        assert (row.detail["status"], row.detail["code"]) == (status, code)
        assert row.actor_id == client.who
    # the policy's own reason, not the console's
    r = owner.post(PATHS["stop"], body_for(world, "stop", "owner"))
    assert any("may not stop" in x for x in r.json()["reasons"])
    # and the roles the policy lists succeed with the same shape of request
    assert browsers("admin").post(PATHS["stop"], body_for(world, "stop", "admin")).status_code == 200


def test_a_token_that_is_not_the_signed_in_actors_is_refused_without_ending_the_session(
    world: World, browsers: Any
) -> None:
    operator = browsers("operator")
    before = state_of(world)
    for stranger in ("claude", "admin", "owner"):
        r = operator.post(PATHS["stop"], body_for(world, "stop", stranger))
        assert (r.status_code, r.json()["error"]) == (403, "reauthentication_failed")
    r = operator.post(
        PATHS["stop"], body_for(world, "stop", "operator", token="fct_nope-nope-nope-nope-nope")
    )
    assert (r.status_code, r.json()["error"]) == (403, "reauthentication_failed")
    assert state_of(world) == before
    # a 403, not a 401: the session is alive and the right token works at once
    assert operator.client.get("/api/me").status_code == 200
    assert operator.post(PATHS["stop"], body_for(world, "stop", "operator")).status_code == 200


# ----------------------------------------------------------------------------- S2: browser guards


GUARDED = [
    ("no CSRF header", {"X-CSRF-Token": None}, 403, "csrf_invalid"),
    ("a wrong CSRF value", {"X-CSRF-Token": "x" * 43}, 403, "csrf_invalid"),
    ("an empty CSRF value", {"X-CSRF-Token": ""}, 403, "csrf_invalid"),
    ("no Origin", {"Origin": None}, 403, "origin_required"),
    ("a foreign Origin", {"Origin": "http://evil.example"}, 403, "cross_origin"),
    ("the null Origin", {"Origin": "null"}, 403, "cross_origin"),
    ("another loopback port as Origin", {"Origin": "http://127.0.0.1:9999"}, 403, "cross_origin"),
    ("a cross-site fetch", {"Sec-Fetch-Site": "cross-site"}, 403, "cross_site"),
    ("a same-site (not same-origin) fetch", {"Sec-Fetch-Site": "same-site"}, 403, "cross_site"),
    ("a rebinding Host", {"Host": "evil.example:8300"}, 403, "bad_host"),
    ("the wrong port in Host", {"Host": "127.0.0.1:9999"}, 403, "bad_host"),
]


@pytest.mark.parametrize("op", sorted(PATHS))
def test_csrf_origin_and_host_are_checked_for_every_operation(world: World, browsers: Any, op: str) -> None:
    client = browsers("operator")
    path, good = PATHS[op], body_for(world, op, "operator")
    before = state_of(world)
    rows = len(console_rows(world))
    for name, changes, status, code in GUARDED:
        headers = {**ORIGIN, "X-CSRF-Token": client.csrf}
        for key, value in changes.items():
            if value is None:
                headers.pop(key)
            else:
                headers[key] = value
        r = client.client.post(path, json=good, headers=headers)
        assert (r.status_code, r.json()["error"]) == (status, code), (name, r.text)
        assert not any(h.lower().startswith("access-control-") for h in r.headers), name
    assert state_of(world) == before
    assert len(console_rows(world)) == rows  # these never reach the operations
    # a preflight is never answered with allow headers; a GET of a POST route is not an operation
    pre = client.client.options(
        path,
        headers={
            **ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "x-csrf-token",
        },
    )
    assert pre.status_code in (403, 405) and not any(
        h.lower().startswith("access-control-") for h in pre.headers
    )
    assert client.client.get(path).status_code == 405
    assert state_of(world) == before


def test_a_csrf_value_of_another_session_is_refused(world: World, browsers: Any) -> None:
    a, b = browsers("operator"), browsers("operator")
    before = state_of(world)
    assert a.csrf != b.csrf
    r = a.client.post(
        PATHS["stop"], json=body_for(world, "stop", "operator"), headers={**ORIGIN, "X-CSRF-Token": b.csrf}
    )
    assert r.status_code == 403 and r.json()["error"] == "csrf_invalid"
    assert state_of(world)["flag"] == before["flag"]


def test_a_body_that_is_not_a_clean_request_is_refused_and_recorded_without_its_values(
    world: World, browsers: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    client = browsers("operator")
    before = state_of(world)
    rows = len(console_rows(world))
    good = body_for(world, "stop", "operator")
    probes: list[tuple[dict[str, Any], int]] = [
        # raw data in a field the console does not have: refused by name, never echoed
        ({**good, "text": CANARIES["sms"]}, 422),
        ({**good, "label": CANARIES["label"]}, 422),
        ({**good, "customer_history": CANARIES["history"]}, 422),
        ({**good, "role": "factory_admin"}, 422),  # a client cannot claim a role
        ({**good, "actor_id": "admin"}, 422),
        ({**good, "reason": CANARIES["sms"] * 8}, 422),  # a "reason" over 200 characters
        ({**good, "request_id": CANARIES["sms"]}, 422),
        ({k: v for k, v in good.items() if k != "token"}, 422),
        ({k: v for k, v in good.items() if k != "reason"}, 422),
    ]
    for body, status in probes:
        r = client.post(PATHS["stop"], body)
        assert r.status_code == status, (r.status_code, r.text)
        for needle in (*CANARIES.values(), world.tokens["operator"]):
            assert needle not in r.text
        assert set(r.json()) == {"error", "reasons"} and r.json()["error"] == "invalid_request"
    r = client.post(PATHS["stop"], content=b"{not json", headers={"Content-Type": "application/json"})
    assert (r.status_code, r.json()["error"]) == (400, "invalid_json")
    r = client.post(PATHS["stop"], content=b"[1, 2]", headers={"Content-Type": "application/json"})
    assert (r.status_code, r.json()["error"]) == (422, "invalid_request")
    r = client.post(PATHS["stop"], content=json.dumps(good).encode(), headers={"Content-Type": "text/plain"})
    assert (r.status_code, r.json()["error"]) == (415, "unsupported_media_type")
    r = client.post(PATHS["stop"], content=b"x" * 20000, headers={"Content-Type": "application/json"})
    assert r.status_code == 413
    assert state_of(world) == before
    # each parsed-but-invalid attempt is a row; no value of the body is in any row or log record
    # (the rows of invalid bodies are budgeted per actor and minute: the rest is one summary row)
    new = console_rows(world)[rows:]
    assert len(probes) + 3 > AUDIT_FAILURES_PER_WINDOW
    assert len(new) == AUDIT_FAILURES_PER_WINDOW and {e.outcome for e in new} == {"deny"}
    assert {e.detail["code"] for e in new} == {"invalid_request"}
    world.app.state.console.audit.flush()
    conn = connect(world.paths.control_db)
    try:
        summaries = AuditTrail(conn).entries(kind="console_login_summary")
    finally:
        conn.close()
    assert summaries[-1].detail["suppressed"] == len(probes) + 3 - AUDIT_FAILURES_PER_WINDOW
    everything = json.dumps([e.detail for e in new]) + caplog.text
    for needle in (*CANARIES.values(), world.tokens["operator"]):
        assert needle not in everything


# ----------------------------------------------------------------------------- S2: idempotency


def test_a_resent_stop_is_a_replay_and_a_changed_resend_is_a_conflict(world: World, browsers: Any) -> None:
    client = browsers("operator")
    body = body_for(world, "stop", "operator", reason="one stop for the whole afternoon")
    rows = len(console_rows(world))
    first = client.post(PATHS["stop"], body)
    assert first.status_code == 200 and first.json()["outcome"] == "done" and first.json()["result"] == "set"
    events = state_of(world)["events"]
    for _ in range(3):
        again = client.post(PATHS["stop"], body)
        assert again.status_code == 200 and again.json()["outcome"] == "replayed"
        assert again.json()["target"] == first.json()["target"]
    assert state_of(world)["events"] == events  # nothing was done twice
    changed = client.post(PATHS["stop"], {**body, "reason": "a different reason, same id"})
    assert (changed.status_code, changed.json()["error"]) == (409, "idempotency_conflict")
    outcomes = [e.detail.get("outcome") for e in console_rows(world)[rows:]]
    assert outcomes == ["done", "replayed", "replayed", "replayed", "refused"]
    # the same id from ANOTHER actor is not the first one's replay
    other = browsers("admin")
    r = other.post(PATHS["stop"], {**body, "token": world.tokens["admin"]})
    assert r.status_code == 200 and r.json()["outcome"] == "already_done"


def test_a_double_submit_does_one_thing(world: World, browsers: Any) -> None:
    clients = [browsers("operator") for _ in range(6)]
    body = body_for(world, "stop", "operator", reason="the button was pressed six times")
    rows = len(console_rows(world))
    events = state_of(world)["events"]
    answers: list[Any] = []
    gate = threading.Barrier(len(clients))

    def press(c: Human) -> None:
        gate.wait()
        answers.append(c.post(PATHS["stop"], body))

    threads = [threading.Thread(target=press, args=(c,)) for c in clients]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert [a.status_code for a in answers] == [200] * 6
    assert sorted(a.json()["outcome"] for a in answers) == ["done"] + ["replayed"] * 5
    assert state_of(world)["events"] == events + 1  # the kill switch was set once
    assert len(console_rows(world)) == rows + 6  # and every press is a row


# ----------------------------------------------------------------------------- S2: the audit


def test_every_attempt_is_one_row_with_who_when_why_and_what_and_a_changed_row_is_found(
    world: World, browsers: Any, tmp_path: Path
) -> None:
    operator, owner = browsers("operator"), browsers("owner")
    rows = len(console_rows(world))
    sent = [
        (operator, "stop", body_for(world, "stop", "operator", reason="disk almost full"), 200),
        (owner, "stop", body_for(world, "stop", "owner"), 403),
        (
            operator,
            "stop",
            body_for(world, "stop", "operator", token="fct_wrong-wrong-wrong-wrong-wrong"),
            403,
        ),
        (operator, "resume", body_for(world, "resume", "operator", reason="the disk was cleaned"), 200),
        (operator, "cancel_workflow", body_for(world, "cancel_workflow", "operator"), 404),
    ]
    for client, op, body, status in sent:
        assert client.post(PATHS[op], body).status_code == status
    new = console_rows(world)[rows:]
    assert len(new) == len(sent)
    for row, (client, op, body, status) in zip(new, sent, strict=True):
        assert row.kind == act.AUDIT_KIND and row.detail["operation"] == op
        assert row.detail["request_id"] == body["request_id"]
        assert row.outcome == ("allow" if status == 200 else "deny")
        assert row.actor_role == {"operator": "model_operator", "owner": "business_owner"}[client.who]
        assert row.ts.endswith("Z") and row.detail["request_digest"].startswith("sha256:")
        if "reason" in body:
            assert row.detail["reason"] == body["reason"]
            assert row.detail["reason_digest"].startswith("sha256:")
    assert new[0].detail["target"] == "kill-switch" and new[0].detail["outcome"] == "done"
    assert new[4].detail["workflow_id"] == wid() and new[4].detail["code"] == "unknown_workflow"
    assert sql(world, "SELECT value FROM flags WHERE name='stop'")[0]["value"] == "0"

    # the chain verifies, and the audit is append-only at the application level ...
    conn = connect(world.paths.control_db)
    try:
        assert AuditTrail(conn).verify() == []
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("UPDATE approval_audit SET outcome='allow' WHERE kind='console_action'")
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("DELETE FROM approval_audit WHERE kind='console_action'")
        # ... and a refusal rewritten as an approval (behind the trigger, in a copy) is detected
        copy = tmp_path / "copy.sqlite"
        target = sqlite3.connect(copy)
        conn.backup(target)
    finally:
        conn.close()
    target.row_factory = sqlite3.Row
    target.execute("DROP TRIGGER approval_audit_no_update")
    target.execute("UPDATE approval_audit SET outcome='allow' WHERE kind='console_action' AND outcome='deny'")
    target.commit()
    problems = AuditTrail(target).verify()
    assert problems and all(p.startswith("seq ") for p in problems)
    target.close()


def test_no_token_and_no_canary_reaches_an_answer_a_row_or_a_log(
    world: World, browsers: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    operator = browsers("operator")
    seen: list[str] = []
    for op in (
        "stop",
        "resume",
        "cancel_job",
        "cancel_workflow",
        "permit_revoke",
        "review_decide",
        "permit_issue",
    ):
        r = operator.post(PATHS[op], body_for(world, op, "operator"))
        seen.append(r.text + json.dumps(dict(r.headers)))
    r = operator.post(
        PATHS["stop"], body_for(world, "stop", "operator", reason="a plain reason for the audit")
    )
    seen.append(r.text)
    conn = sqlite3.connect(world.paths.control_db)
    try:
        rows = json.dumps(conn.execute("SELECT * FROM approval_audit").fetchall())
        events = json.dumps(conn.execute("SELECT * FROM events").fetchall())
    finally:
        conn.close()
    text = "\n".join([*seen, rows, events, caplog.text])
    for token in world.tokens.values():
        assert token not in text
    # a reason that is token-shaped is refused before anything is written
    r = operator.post(
        PATHS["stop"], body_for(world, "stop", "operator", reason=f"my token is {world.tokens['operator']}")
    )
    assert r.status_code == 422 and world.tokens["operator"] not in r.text


# ----------------------------------------------------------------------------- the operations themselves


def test_stop_and_resume_over_http_and_the_read_api_sees_the_switch(world: World, browsers: Any) -> None:
    client = browsers("operator")
    with Ledger(world.paths.control_db) as led:
        job, _ = led.submit_job("train", f"y06-{uuid.uuid4().hex[:8]}", {"n": 1}, actor="t", case_id=CASE)
    r = client.post(PATHS["stop"], body_for(world, "stop", "operator", reason="stop everything now"))
    assert (r.status_code, r.json()["outcome"], r.json()["jobs_handled"]) == (200, "done", 1)
    read = client.client.get("/api/kill-switch").json()
    assert read["kill_switch"]["value"] == "set" or "set" in json.dumps(read["kill_switch"])
    with Ledger(world.paths.control_db) as led:
        assert led.get_job(job.job_id).state == "cancelled"
    r = client.post(PATHS["resume"], body_for(world, "resume", "operator", reason="we may continue"))
    assert (r.status_code, r.json()["outcome"], r.json()["result"]) == (200, "done", "clear")
    assert "clear" in json.dumps(client.client.get("/api/kill-switch").json()["kill_switch"])
    again = client.post(PATHS["resume"], body_for(world, "resume", "operator", reason="we may continue"))
    assert again.json()["outcome"] == "already_done"


def test_cancel_a_job_and_a_workflow_over_http(world: World, browsers: Any) -> None:
    client = browsers("operator")
    with Ledger(world.paths.control_db) as led:
        job, _ = led.submit_job("train", f"y06-{uuid.uuid4().hex[:8]}", {"n": 3}, actor="t", case_id=CASE)
    path = PATHS["cancel_job"]
    r = client.post(path, body_for(world, "cancel_job", "operator", job_id=job.job_id))
    assert (r.status_code, r.json()["outcome"], r.json()["result"]) == (200, "done", "cancelled")
    assert (
        client.post(path, body_for(world, "cancel_job", "operator", job_id=job.job_id)).json()["outcome"]
        == "already_done"
    )
    missing = client.post(path, body_for(world, "cancel_job", "operator", job_id="job-ffffffffffffffff"))
    assert (missing.status_code, missing.json()["error"]) == (404, "unknown_job")

    running, finished = wid(11), wid(12)
    world.temporal.script = {
        running: "cancel_requested",
        finished: "already_finished",
        wid(13): act.TemporalUnavailable("down"),
    }
    try:
        p = PATHS["cancel_workflow"]
        a = client.post(p, body_for(world, "cancel_workflow", "operator", workflow_id=running))
        assert (a.status_code, a.json()["outcome"], a.json()["result"]) == (200, "done", "cancel_requested")
        b = client.post(p, body_for(world, "cancel_workflow", "operator", workflow_id=finished))
        assert (b.json()["outcome"], b.json()["result"]) == ("already_done", "already_finished")
        c = client.post(p, body_for(world, "cancel_workflow", "operator", workflow_id=wid(13)))
        assert (c.status_code, c.json()["error"]) == (503, "temporal_unavailable")
        d = client.post(p, body_for(world, "cancel_workflow", "operator", workflow_id=wid(14)))
        assert (d.status_code, d.json()["error"]) == (404, "unknown_workflow")
        # a workflow id that is not one of this system's shapes never reaches Temporal
        before = list(world.temporal.asked)
        e = client.post(p, body_for(world, "cancel_workflow", "operator", workflow_id="../../x"))
        assert e.status_code == 422 and world.temporal.asked == before
    finally:
        world.temporal.script = {}


def test_issue_and_revoke_a_permit_over_http_by_the_same_path_as_the_review_screen(
    world: World, browsers: Any
) -> None:
    client = browsers("operator")
    c, r = world.template.candidates[1], world.template.reports[1]
    pv = client.post(
        PATHS["permit_preview"],
        body_for(world, "permit_preview", "operator", candidate=c, evaluation_report=r),
    )
    assert pv.status_code == 200
    packet = pv.json()
    assert (packet["candidate"], packet["evaluation_report"], packet["verdict"]) == (c, r, "pass")
    assert packet["issuable"] is True and packet["settings_set"] is True and packet["problems"] is None
    anonymous = TestClient(world.app, base_url=BASE)
    assert anonymous.post(PATHS["permit_preview"], json={}, headers=ORIGIN).status_code == 401
    permits = state_of(world)["permits"]
    issue = body_for(
        world, "permit_issue", "operator", candidate=c, evaluation_report=r, review=packet["review"]
    )
    res = client.post(PATHS["permit_issue"], issue)
    assert res.status_code == 200, res.text
    out = res.json()
    assert out["outcome"] == "done" and (out["candidate"], out["evaluation_report"]) == (c, r)
    assert state_of(world)["permits"] == permits + 1
    row = sql(world, "SELECT * FROM release_permits WHERE permit_id=?", (out["permit_id"],))[0]
    assert (row["candidate"], row["evaluation_report"], row["approved_by"]) == (c, r, "operator")
    assert row["review_digest"] == packet["review"]
    # the resend is a replay: no second permit
    assert client.post(PATHS["permit_issue"], issue).json()["outcome"] == "replayed"
    assert state_of(world)["permits"] == permits + 1
    # the read API shows the permit the console issued (one source of truth)
    listed = client.client.get("/api/releases/permits", params={"limit": 100}).json()
    assert out["permit_id"] in json.dumps(listed)
    # a reviewer is no approver: the desk refuses the revocation (and the permit stays valid)
    denied = browsers("rev1").post(
        PATHS["permit_revoke"], body_for(world, "permit_revoke", "rev1", permit_id=out["permit_id"])
    )
    assert (denied.status_code, denied.json()["error"]) == (403, "forbidden")
    assert state_of(world)["revocations"] == 0
    # a revocation is final and idempotent
    rv = client.post(
        PATHS["permit_revoke"], body_for(world, "permit_revoke", "operator", permit_id=out["permit_id"])
    )
    assert (rv.status_code, rv.json()["outcome"], rv.json()["result"]) == (200, "done", "revoked")
    rv2 = client.post(
        PATHS["permit_revoke"], body_for(world, "permit_revoke", "operator", permit_id=out["permit_id"])
    )
    assert rv2.json()["outcome"] == "already_done"
    assert state_of(world)["revocations"] == 1 and out["permit_id"] in json.dumps(
        client.client.get("/api/releases/permits", params={"limit": 100}).json()
    )
    # a refused issue: a report of another candidate; nothing is issued, a row says why
    bad = body_for(
        world,
        "permit_issue",
        "operator",
        candidate=c,
        evaluation_report=world.template.reports[2],
        review=packet["review"],
    )
    refused = client.post(PATHS["permit_issue"], bad)
    assert (refused.status_code, refused.json()["error"]) == (422, "permit_refused")
    assert any("evaluates another candidate" in x for x in refused.json()["reasons"])
    assert state_of(world)["permits"] == permits + 1


def test_hold_and_reject_a_review_item_over_http(world: World, browsers: Any) -> None:
    reviewer = browsers("rev1")
    held, rejected, unopened = world.presented[0], world.presented[1], world.items[5]
    assert sql(world, "SELECT COUNT(*) AS n FROM review_decisions WHERE item_id=?", (held,))[0]["n"] == 0
    body = body_for(world, "review_decide", "rev1", item_id=held, reason="needs_context")
    r = reviewer.post(PATHS["review_decide"], body)
    assert (r.status_code, r.json()["outcome"], r.json()["result"], r.json()["target"]) == (
        200,
        "done",
        "held",
        held,
    )
    now = sql(world, "SELECT state_after, revision FROM review_decisions WHERE item_id=?", (held,))
    assert [(d["state_after"], d["revision"]) for d in now] == [("held", 1)]
    assert reviewer.post(PATHS["review_decide"], body).json()["outcome"] == "replayed"
    # a reject takes a reject reason; a hold's reason is refused on it
    rej = body_for(world, "review_decide", "rev1", item_id=rejected, action="reject", reason="duplicate")
    r = reviewer.post(PATHS["review_decide"], rej)
    assert (r.status_code, r.json()["result"]) == (200, "rejected")
    mismatch = reviewer.post(
        PATHS["review_decide"],
        body_for(world, "review_decide", "rev1", item_id=world.presented[2], reason="duplicate"),
    )
    assert mismatch.status_code == 422
    # the item changed since it was shown: the desk's compare-and-set answers
    stale = reviewer.post(
        PATHS["review_decide"],
        body_for(world, "review_decide", "rev1", item_id=held, expected_revision=0, reason="unsure"),
    )
    assert (stale.status_code, stale.json()["error"]) == (409, "stale_revision")
    # an item the reviewer never opened on the review screen cannot be decided from here
    closed = reviewer.post(PATHS["review_decide"], body_for(world, "review_decide", "rev1", item_id=unopened))
    assert (closed.status_code, closed.json()["error"]) == (409, "not_presented")
    # label-bearing actions are not offered by the console
    for action in ("label", "correct", "second_review"):
        r = reviewer.post(
            PATHS["review_decide"], body_for(world, "review_decide", "rev1", item_id=held, action=action)
        )
        assert r.status_code == 422, action
    # the answers carry no label, input or model output
    assert not any(k in json.dumps(r.json()) for k in ("label_value", "input", "output"))


def test_the_operations_are_documented_and_the_default_app_stays_read_only(
    world: World, browsers: Any
) -> None:
    doc = browsers("operator").client.get("/api/openapi.json").json()
    posts = {p for p, ops in doc["paths"].items() if "post" in ops and p != "/api/session"}
    assert posts == set(PATHS.values())
    for path in posts:
        op = doc["paths"][path]["post"]
        schema = op["requestBody"]["content"]["application/json"]["schema"]
        assert schema["additionalProperties"] is False
        assert set(op["responses"]) >= {"200", "401", "403", "422", "503"}
    # the default routers (and so the read API's published document) have no write route
    assert all(r.prefix == "/api" for r in default_routers())
    from mlops_factory.console.app import openapi_document

    assert not any("/operations/" in p and "post" in ops for p, ops in openapi_document()["paths"].items())


def test_the_audit_of_the_console_still_verifies_after_everything(world: World) -> None:
    conn = connect(world.paths.control_db)
    try:
        assert AuditTrail(conn).verify() == []
    finally:
        conn.close()


# ----------------------------------------------------------------------------- review fixes (Y06 round 2)


def test_an_emergency_stop_over_http_does_not_wait_for_a_slow_cancel(world: World, browsers: Any) -> None:
    import time

    operator, admin = browsers("operator"), browsers("admin")
    entered, release = threading.Event(), threading.Event()

    def slow() -> str:
        entered.set()
        assert release.wait(30)
        return "cancel_requested"

    target = wid(21)
    world.temporal.script = {target: slow}
    answers: list[Any] = []
    t = threading.Thread(
        target=lambda: answers.append(
            operator.post(
                PATHS["cancel_workflow"], body_for(world, "cancel_workflow", "operator", workflow_id=target)
            )
        )
    )
    t.start()
    try:
        assert entered.wait(10)
        began = time.monotonic()
        r = admin.post(PATHS["stop"], body_for(world, "stop", "admin", reason="emergency stop now"))
        took = time.monotonic() - began
        assert r.status_code == 200 and r.json()["result"] == "set"
        assert took < 5.0 and not answers  # well inside the screen's 15 s, and the cancel is still running
    finally:
        release.set()
        t.join(30)
        world.temporal.script = {}
    assert answers and answers[0].status_code == 200 and answers[0].json()["result"] == "cancel_requested"


def test_a_replayed_stop_over_http_says_what_the_switch_is_now(world: World, browsers: Any) -> None:
    operator, admin = browsers("operator"), browsers("admin")
    body = body_for(world, "stop", "operator", reason="a stop to be replayed")
    assert operator.post(PATHS["stop"], body).json()["result"] == "set"
    assert (
        admin.post(
            PATHS["resume"], body_for(world, "resume", "admin", reason="cleared by the admin")
        ).status_code
        == 200
    )
    again = operator.post(PATHS["stop"], body)
    assert again.status_code == 200
    assert (again.json()["outcome"], again.json()["result"]) == ("replayed", "clear")
    assert sql(world, "SELECT value FROM flags WHERE name='stop'")[0]["value"] == "0"


def test_numbers_and_flags_are_not_coerced_over_http(world: World, browsers: Any) -> None:
    operator = browsers("operator")
    c, r = world.template.candidates[2], world.template.reports[2]
    before = state_of(world)
    for bad in (True, "1", "12", 0, -5, 169):
        body = body_for(world, "permit_issue", "operator", candidate=c, evaluation_report=r, expiry_hours=bad)
        res = operator.post(PATHS["permit_issue"], body)
        assert res.status_code == 422 and res.json()["error"] == "invalid_request", bad
    base = json.dumps(body_for(world, "permit_issue", "operator", candidate=c, evaluation_report=r))
    for literal in ("NaN", "Infinity", "1e999"):  # JSON text that Python's encoder would never produce
        raw = base.replace('"review": "', f'"expiry_hours": {literal}, "review": "')
        res = operator.client.post(
            PATHS["permit_issue"],
            content=raw.encode(),
            headers={**ORIGIN, "X-CSRF-Token": operator.csrf, "Content-Type": "application/json"},
        )
        assert res.status_code in (400, 422), literal
    res = operator.post(
        PATHS["review_decide"], body_for(world, "review_decide", "operator", expected_revision=True)
    )
    assert res.status_code == 422
    assert state_of(world) == before


def test_only_the_approving_roles_may_ask_for_a_review_packet_over_http(world: World, browsers: Any) -> None:
    c, r = world.template.candidates[0], world.template.reports[0]

    def presented() -> int:
        return int(
            sql(world, "SELECT COUNT(*) AS n FROM approval_audit WHERE kind='review_presented'")[0]["n"]
        )

    before, rows = presented(), len(console_rows(world))
    for who in ("rev1", "dataown", "admin"):
        res = browsers(who).post(
            PATHS["permit_preview"], body_for(world, "permit_preview", who, candidate=c, evaluation_report=r)
        )
        assert (res.status_code, res.json()["error"]) == (403, "policy_denied"), who
    assert presented() == before
    refused = console_rows(world)[rows:]
    assert [(e.actor_id, e.outcome, e.detail["code"]) for e in refused] == [
        ("rev1", "deny", "policy_denied"),
        ("dataown", "deny", "policy_denied"),
        ("admin", "deny", "policy_denied"),
    ]
    ok = browsers("operator").post(
        PATHS["permit_preview"],
        body_for(world, "permit_preview", "operator", candidate=c, evaluation_report=r),
    )
    assert ok.status_code == 200 and presented() == before + 1


def test_no_absolute_path_reaches_an_answer_or_an_audit_row(world: World, browsers: Any) -> None:
    operator = browsers("operator")
    fake = "sha256:" + "ab" * 32
    c = world.template.candidates[0]
    res = operator.post(
        PATHS["permit_preview"],
        body_for(world, "permit_preview", "operator", candidate=c, evaluation_report=fake),
    )
    assert res.status_code == 200 and res.json()["problem_count"] >= 1
    pv = operator.post(
        PATHS["permit_preview"],
        body_for(
            world, "permit_preview", "operator", candidate=c, evaluation_report=world.template.reports[0]
        ),
    ).json()
    issue = operator.post(
        PATHS["permit_issue"],
        body_for(world, "permit_issue", "operator", candidate=c, evaluation_report=fake, review=pv["review"]),
    )
    assert issue.status_code == 422
    root = str(world.paths.root)
    rows = json.dumps([e.detail for e in console_rows(world)])
    for text in (res.text, issue.text, rows):
        assert root not in text.replace("\\/", "/") and "/private/var" not in text
    assert "[path]" in res.text and "No such file" in res.text
