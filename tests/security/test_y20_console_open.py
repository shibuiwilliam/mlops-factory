"""Y20-S3: the open operations are attacked, and the defences that ADR-0073 keeps are not weakened.

The console has no login, so what stands between a hostile page (or process) and the kill switch is, in
order: the loopback bind, the Host check (DNS rebinding), the Origin check, the fetch metadata, the body
limit, the CSRF double submit (a value of this start in the cookie AND the header), the operating subject,
the human role through `policy.decide`, the audit (intent row first, failing closed; `stop` fails open), and
CORS being absent. Each is attacked below over real routing (`create_app` on loopback behind the real
guard), every refusal is checked together with its absence of effect (the ledger, the audit) and each
control has a positive twin, so removing a check turns a test red.

Also here, because it is part of the same decision: the auxiliary hook that refuses an agent's direct
request to the write API. It is NOT a guarantee (a script file, a built-up string or another client get past
a text match): the last tests state, and check, what remains when it is bypassed: the console's own checks
and the audit, and the fact that a request with a right CSRF value runs AS THE SUBJECT (the limit ADR-0073
accepts).

Temporary project roots and throwaway actor registries are used: never the real `.factory/`.
"""

from __future__ import annotations

import json
import logging
import shutil
import socket
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import typer
from starlette.testclient import TestClient
from typer.testing import CliRunner

from mlops_factory.approval.audit import AuditTrail
from mlops_factory.approval.tokens import register_actor
from mlops_factory.console import actions as act
from mlops_factory.console.app import create_app
from mlops_factory.console.auth import AUDIT_FAILURES_PER_WINDOW, Subject
from mlops_factory.console.cli import EXIT_USAGE, bind_loopback, check_address, console_app
from mlops_factory.console.routes import operation_routers
from mlops_factory.console.security import MAX_BODY_BYTES
from mlops_factory.contracts.base import Role
from mlops_factory.control.budget import STOP_FLAG, Budget
from mlops_factory.control.db import connect, migrate
from mlops_factory.control.ledger import Ledger
from mlops_factory.harness import hooks
from mlops_factory.paths import FactoryPaths

REPO = Path(__file__).resolve().parents[2]
PORT = 8300
BASE = f"http://127.0.0.1:{PORT}"
ORIGIN = {"Origin": BASE}
NOW = datetime(2026, 11, 23, 9, 0, tzinfo=UTC)
CSRF_COOKIE = f"fct_csrf_{PORT}"
STOP = "/api/operations/kill-switch/stop"
PATHS = {
    "stop": STOP,
    "resume": "/api/operations/kill-switch/resume",
    "cancel_job": "/api/operations/jobs/cancel",
    "cancel_workflow": "/api/operations/workflows/cancel",
    "review_decide": "/api/operations/review/decide",
}
BODIES = {
    "stop": {"request_id": "y20-sec-stop-0001", "reason": "maintenance window"},
    "resume": {"request_id": "y20-sec-resume-0001", "reason": "maintenance is over"},
    "cancel_job": {
        "request_id": "y20-sec-cjob-0001",
        "reason": "no longer needed",
        "job_id": "job-0123456789abcdef",
    },
    "cancel_workflow": {
        "request_id": "y20-sec-cwf-0001",
        "reason": "the stage is stuck",
        "workflow_id": "pipeline-anomaly-0000000001-0000000001-000000001",
    },
    "review_decide": {
        "request_id": "y20-sec-review-0001",
        "item_id": "ri-0123456789abcdef01234567",
        "expected_revision": 0,
        "action": "hold",
        "reason": "unsure",
    },
}
GUARD_CODES = {
    "bad_host",
    "origin_required",
    "cross_origin",
    "cross_site",
    "csrf_invalid",
    "no_operating_subject",
    "subject_changed",
    "payload_too_large",
    "request_timeout",
}


# ----------------------------------------------------------------------------- a light project and its
# console


@dataclass
class Stack:
    paths: FactoryPaths
    app: Any
    tokens: dict[str, str]

    def page(self) -> TestClient:
        c = TestClient(self.app, base_url=BASE, raise_server_exceptions=False)
        assert c.get("/api/csrf").status_code == 200
        return c

    def csrf(self, c: TestClient) -> str:
        return str(c.cookies.get(CSRF_COOKIE))

    def write_headers(self, c: TestClient, **extra: str) -> dict[str, str]:
        return {**ORIGIN, "X-CSRF-Token": self.csrf(c), **extra}

    def audit(self) -> list[Any]:
        conn = connect(self.paths.control_db)
        try:
            return list(AuditTrail(conn).entries())
        finally:
            conn.close()

    def state(self) -> dict[str, Any]:
        conn = sqlite3.connect(self.paths.control_db)
        try:
            return {
                "flags": [tuple(r) for r in conn.execute("SELECT name, value FROM flags ORDER BY name")],
                "jobs": [tuple(r) for r in conn.execute("SELECT job_id, state FROM jobs ORDER BY job_id")],
                "events": conn.execute("SELECT COUNT(*) FROM events").fetchone()[0],
            }
        finally:
            conn.close()


def make_stack(root: Path, actors: dict[str, Role]) -> Stack:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    policy = root / "contracts" / "policy"
    policy.mkdir(parents=True)
    shutil.copyfile(REPO / "contracts" / "policy" / "operations.yaml", policy / "operations.yaml")
    paths = FactoryPaths(root)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    tokens = {actor: register_actor(paths, actor, role) for actor, role in actors.items()}
    app = create_app(root, port=PORT, routers=operation_routers(), now=lambda: NOW, operate_as="olga")
    return Stack(paths, app, tokens)


@pytest.fixture
def stack(tmp_path: Path) -> Iterator[Stack]:
    s = make_stack(
        tmp_path / "proj",
        {"olga": Role.model_operator, "rita": Role.reviewer, "claude": Role.agent, "serving": Role.service},
    )
    yield s
    s.app.state.console.close()


def stopped(s: Stack) -> bool:
    with Ledger(s.paths.control_db) as led:
        return Budget(led).stopped()


# ============================================================================== Host: DNS rebinding


REBOUND_HOSTS = (
    "evil.test",
    "evil.test:8300",
    "127.0.0.1",  # no port: that is port 80
    "127.0.0.1:1",
    "localhost:8301",
    "[::1]:99",
    "127.0.0.2:8300",
    "0.0.0.0:8300",
    "127.0.0.1.evil.test:8300",
    "127.0.0.1:8300.evil.test",
    "evil.test@127.0.0.1:8300",
    "127.0.0.1:8300@evil.test",
    "127.0.0.1:8300/x",
    "",
)


@pytest.mark.parametrize("host", REBOUND_HOSTS)
def test_a_rebound_host_cannot_operate_even_with_every_other_header_right(stack: Stack, host: str) -> None:
    """A page on a name that resolves to 127.0.0.1 sends its own name as Host and its own origin as Origin,
    and can hold a cookie (its own): none of it reaches a route."""
    c = stack.page()
    csrf = stack.csrf(c)
    before, rows = stack.state(), len(stack.audit())
    for op, path in PATHS.items():
        for headers in (
            {"Host": host, "Origin": f"http://{host}", "X-CSRF-Token": csrf},
            {"Host": host, **ORIGIN, "X-CSRF-Token": csrf},  # the console's own Origin, a rebound Host
        ):
            r = c.post(path, json=BODIES[op], headers=headers)
            assert r.status_code == 403 and r.json()["error"] == "bad_host", (op, host, r.status_code)
            assert "set-cookie" not in r.headers
    for path in ("/api/me", "/api/csrf", "/api/overview", "/api/openapi.json", "/"):
        r = c.get(path, headers={"Host": host})
        assert r.status_code == 403 and r.json()["error"] == "bad_host", (path, host)
        assert "set-cookie" not in r.headers  # a rebound page is not even given the CSRF value
    assert stack.state() == before and len(stack.audit()) == rows
    assert not stopped(stack)


def test_the_allowed_host_names_work_with_their_own_origin(stack: Stack) -> None:
    """The positive twin of the rebinding attack: the loopback names of the bound port are its own."""
    for host in (f"127.0.0.1:{PORT}", f"localhost:{PORT}", f"LOCALHOST:{PORT}", f"[::1]:{PORT}"):
        c = TestClient(stack.app, base_url=f"http://{host}", raise_server_exceptions=False)
        csrf = c.get("/api/csrf", headers={"Host": host}).json()["csrf"]
        c.cookies.set(CSRF_COOKIE, csrf)
        r = c.post(
            PATHS["cancel_job"],
            json={**BODIES["cancel_job"], "request_id": f"y20-sec-host-{abs(hash(host)) % 10**8:08d}"},
            headers={"Host": host, "Origin": f"http://{host}", "X-CSRF-Token": csrf},
        )
        assert r.json().get("error") not in GUARD_CODES, (
            host,
            r.text,
        )  # it passed the guard (the job is unknown)


# ============================================================================== Origin and fetch metadata


FOREIGN_ORIGINS = (
    "http://evil.test",
    "null",
    "http://127.0.0.1:1",
    "https://127.0.0.1:8300",
    "http://localhost:8300",  # a different string than the Host's: not "own"
    "http://127.0.0.1:8300.evil.test",
    "http://127.0.0.1:8300@evil.test",
    "http://evil.test@127.0.0.1:8300",
    "http://127.0.0.1:8300/",
    "HTTP://127.0.0.1:8300",
    "",
)


@pytest.mark.parametrize("origin", FOREIGN_ORIGINS)
def test_a_cross_origin_page_cannot_operate_even_holding_the_csrf_value(stack: Stack, origin: str) -> None:
    """A foreign page cannot read the value (no CORS) so this is the generous case: it somehow has it."""
    c = stack.page()
    before, rows = stack.state(), len(stack.audit())
    for op, path in PATHS.items():
        r = c.post(path, json=BODIES[op], headers={"Origin": origin, "X-CSRF-Token": stack.csrf(c)})
        assert r.status_code == 403 and r.json()["error"] in ("cross_origin", "origin_required"), (op, origin)
    assert stack.state() == before and len(stack.audit()) == rows


def test_a_missing_origin_and_cross_site_fetch_metadata_are_refused(stack: Stack) -> None:
    c = stack.page()
    before, rows = stack.state(), len(stack.audit())
    for op, path in PATHS.items():
        r = c.post(path, json=BODIES[op], headers={"X-CSRF-Token": stack.csrf(c)})
        assert (r.status_code, r.json()["error"]) == (403, "origin_required"), op
        for site in ("cross-site", "same-site"):
            r = c.post(path, json=BODIES[op], headers=stack.write_headers(c, **{"Sec-Fetch-Site": site}))
            assert (r.status_code, r.json()["error"]) == (403, "cross_site"), (op, site)
    assert stack.state() == before and len(stack.audit()) == rows
    # a browser's own same-origin fetch states `same-origin` (or `none`): that is let through
    ok = c.post(
        PATHS["cancel_job"],
        json=BODIES["cancel_job"],
        headers=stack.write_headers(c, **{"Sec-Fetch-Site": "same-origin"}),
    )
    assert ok.json().get("error") not in GUARD_CODES


# ============================================================================== CSRF: the double submit


def test_the_csrf_double_submit_is_required_for_every_operation(stack: Stack) -> None:
    c = stack.page()
    value = stack.csrf(c)
    before = stack.state()
    cases: list[tuple[str, str | None, str | None]] = [
        ("neither", None, None),
        ("the header alone", None, value),
        ("the cookie alone", value, None),
        ("an empty header", value, ""),
        ("an empty cookie", "", value),
        ("a wrong header", value, "wrong"),
        ("a wrong cookie", "wrong", value),
        ("a header that is a prefix", value, value[:-1]),
        ("a header that is longer", value, value + "x"),
        ("a forged pair (equal, but not this start's)", "f" * 43, "f" * 43),
        ("another start's value", "A" * 43, "A" * 43),
    ]
    for op, path in PATHS.items():
        for name, cookie, header in cases:
            c.cookies.clear()
            if cookie is not None:
                c.cookies.set(CSRF_COOKIE, cookie)
            headers = dict(ORIGIN)
            if header is not None:
                headers["X-CSRF-Token"] = header
            r = c.post(path, json=BODIES[op], headers=headers)
            assert (r.status_code, r.json()["error"]) == (403, "csrf_invalid"), (op, name, r.text)
    # the value is not taken from the query string, the body or another header name
    c.cookies.set(CSRF_COOKIE, value)
    for kw in (
        {"params": {"csrf": value}, "headers": dict(ORIGIN)},
        {"json": {**BODIES["stop"], "csrf": value}, "headers": dict(ORIGIN)},
        {"headers": {**ORIGIN, "X-CSRF": value, "X-XSRF-Token": value, "CSRF-Token": value}},
    ):
        r = c.post(STOP, **({"json": BODIES["stop"]} | kw))
        assert r.status_code in (403, 422), kw
        assert r.status_code == 403 and r.json()["error"] == "csrf_invalid", kw
    assert stack.state() == before and not stopped(stack)
    # the positive twin: both halves right, the same request runs
    r = c.post(STOP, json=BODIES["stop"], headers={**ORIGIN, "X-CSRF-Token": value})
    assert r.status_code == 200 and r.json()["outcome"] == "done" and stopped(stack)


def test_the_csrf_value_is_one_per_start_and_a_restart_makes_every_old_value_useless(
    stack: Stack, tmp_path: Path
) -> None:
    old = stack.page()
    old_value = stack.csrf(old)
    again = stack.page()
    assert stack.csrf(again) == old_value  # the same within one start
    stack.app.state.console.close()
    second = create_app(
        stack.paths.root, port=PORT, routers=operation_routers(), now=lambda: NOW, operate_as="olga"
    )
    try:
        c = TestClient(second, base_url=BASE, raise_server_exceptions=False)
        new_value = c.get("/api/csrf").json()["csrf"]
        assert new_value != old_value and len(new_value) >= 43
        c.cookies.clear()
        c.cookies.set(CSRF_COOKIE, old_value)
        r = c.post(STOP, json=BODIES["stop"], headers={**ORIGIN, "X-CSRF-Token": old_value})
        assert (r.status_code, r.json()["error"]) == (403, "csrf_invalid")  # an old value is a forged one
        assert not stopped(stack)
    finally:
        second.state.console.close()
        stack.app = second  # (the fixture closes it again: closing twice is harmless)


def test_a_flood_of_refused_writes_cannot_grow_the_audit_without_bound(stack: Stack) -> None:
    c = stack.page()
    for i in range(60):
        c.post(
            STOP, json={**BODIES["stop"], "request_id": f"y20-sec-flood-{i:04d}"}, headers=ORIGIN
        )  # no CSRF value
    rows = [e for e in stack.audit() if e.kind == "console_refused"]
    assert 1 <= len(rows) <= AUDIT_FAILURES_PER_WINDOW  # the rest is counted, not written
    assert all(e.outcome == "deny" and e.actor_id is None and e.detail["via"] == "console_open" for e in rows)
    stack.app.state.console.audit.flush()
    summaries = [e for e in stack.audit() if e.kind == "console_audit_summary"]
    assert sum(e.detail["suppressed"] for e in summaries) == 60 - len(rows)
    conn = connect(stack.paths.control_db)
    try:
        assert AuditTrail(conn).verify() == []
    finally:
        conn.close()


# ============================================================================== CORS, body limit, loopback


def test_no_cors_header_is_ever_sent_and_a_preflight_is_refused(stack: Stack) -> None:
    c = stack.page()
    foreign = {"Origin": "http://evil.test"}
    responses = [
        c.options(
            path,
            headers={
                **foreign,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type,x-csrf-token",
            },
        )
        for path in (*PATHS.values(), "/api/me", "/api/csrf")
    ]
    responses += [
        c.get("/api/me", headers=foreign),
        c.get("/api/csrf", headers=foreign),
        c.post(STOP, json=BODIES["stop"], headers=foreign),
        c.post(
            PATHS["cancel_job"], json=BODIES["cancel_job"], headers=stack.write_headers(c)
        ),  # a real answer
        c.get("/api/nowhere", headers=foreign),
    ]
    for r in responses:
        assert not [h for h in r.headers if h.lower().startswith("access-control-")], r.request.url
        assert "allow-origin" not in str(r.headers).lower()
    assert all(
        r.status_code >= 400 for r in responses[: len(PATHS) + 2]
    )  # no preflight is answered with a pass


@pytest.mark.parametrize("op", sorted(PATHS))
def test_an_oversized_body_is_refused_before_anything_reads_it(stack: Stack, op: str) -> None:
    c = stack.page()
    before, rows = stack.state(), len(stack.audit())
    big = json.dumps({**BODIES[op], "reason": "x" * (MAX_BODY_BYTES + 1)}).encode()
    assert len(big) > MAX_BODY_BYTES
    for headers in (stack.write_headers(c), dict(ORIGIN)):  # with the CSRF value and without it
        r = c.post(PATHS[op], content=big, headers={**headers, "Content-Type": "application/json"})
        assert (r.status_code, r.json()["error"]) == (413, "payload_too_large"), (op, r.status_code)

    # chunked (no Content-Length): the limit applies while reading
    def chunks() -> Iterator[bytes]:
        for _ in range(64):
            yield b"z" * 1024

    r = c.post(
        PATHS[op], content=chunks(), headers={**stack.write_headers(c), "Content-Type": "application/json"}
    )
    assert r.status_code == 413
    assert stack.state() == before and len(stack.audit()) == rows
    # just under the limit and invalid is an ordinary 422 (and an attempt: one budgeted row), never a 500
    ok_size = json.dumps({**BODIES[op], "reason": "y" * 5000}).encode()
    r = c.post(
        PATHS[op], content=ok_size, headers={**stack.write_headers(c), "Content-Type": "application/json"}
    )
    assert r.status_code == 422 and r.json()["error"] == "invalid_request"
    assert "y" * 50 not in r.text  # the value is never echoed


def test_the_console_binds_loopback_only() -> None:
    for host in ("0.0.0.0", "::", "192.168.1.5", "10.0.0.1", "example.com", "", "127.0.0.2", "*"):
        with pytest.raises(typer.Exit) as err:
            check_address(host, 18300)
        assert err.value.exit_code == EXIT_USAGE, host
        res = CliRunner().invoke(console_app, ["serve", "--host", host, "--port", "18300"])
        assert res.exit_code == EXIT_USAGE and "reason=host_not_loopback" in res.output
        assert "--as" not in res.output or "operations run as" not in res.output  # nothing was started
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    sock = bind_loopback("127.0.0.1", port)
    try:
        assert sock.getsockname() == ("127.0.0.1", port)  # never a wildcard address
    finally:
        sock.close()


# ============================================================================== the audit: closed, and the
# stop open


def test_a_refused_write_stays_a_refusal_when_the_audit_is_down(
    stack: Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit = stack.app.state.console.audit

    def broken(*a: Any, **k: Any) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(audit, "record", broken)
    monkeypatch.setattr(audit, "record_limited", broken)
    c = stack.page()
    r = c.post(STOP, json=BODIES["stop"], headers=ORIGIN)  # no CSRF value
    assert (r.status_code, r.json()["error"]) == (403, "csrf_invalid")  # not a 500: the refusal is the answer
    r = c.post(PATHS["resume"], json=BODIES["resume"], headers=stack.write_headers(c))
    assert (r.status_code, r.json()["error"]) == (503, "audit_failed")  # fails closed: nothing was done
    assert "nothing was done" in r.json()["reasons"][0] and not stopped(stack)


def test_the_emergency_stop_works_with_the_audit_down_and_resume_does_not(
    stack: Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    c = stack.page()
    audit = stack.app.state.console.audit

    def broken(*a: Any, **k: Any) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(audit, "record", broken)
    monkeypatch.setattr(audit, "record_limited", broken)
    r = c.post(STOP, json=BODIES["stop"], headers=stack.write_headers(c))
    assert (r.status_code, r.json()["error"]) == (503, "audit_failed") and "was carried out" in r.json()[
        "reasons"
    ][0]
    assert stopped(stack)  # fail-open on purpose: an emergency stop must work while the audit is down
    r = c.post(PATHS["resume"], json=BODIES["resume"], headers=stack.write_headers(c))
    assert (r.status_code, r.json()["error"]) == (503, "audit_failed")
    assert stopped(stack)  # lifting a safety fails closed: the switch stays set


def test_every_operation_through_the_guard_leaves_its_intent_and_outcome_in_a_verifying_chain(
    stack: Stack,
) -> None:
    c = stack.page()
    with Ledger(stack.paths.control_db) as led:
        job, _ = led.submit_job("train", "y20-sec-job", {"n": 1}, actor="t", case_id="anomaly_demo")
    sent = [
        (PATHS["stop"], BODIES["stop"]),
        (PATHS["resume"], BODIES["resume"]),
        (PATHS["cancel_job"], {**BODIES["cancel_job"], "job_id": job.job_id}),
    ]
    for path, body in sent:
        r = c.post(path, json=body, headers=stack.write_headers(c))
        assert r.status_code == 200, (path, r.text)
    rows = [e for e in stack.audit() if e.kind.startswith("console_")]
    assert [(e.kind, e.detail["operation"]) for e in rows] == [
        (act.AUDIT_KIND, "stop"),
        (act.INTENT_KIND, "resume"),
        (act.AUDIT_KIND, "resume"),
        (act.INTENT_KIND, "cancel_job"),
        (act.AUDIT_KIND, "cancel_job"),
    ]
    assert all(
        e.actor_id == "olga" and e.actor_role == "model_operator" and e.detail["via"] == "console_open"
        for e in rows
    )
    conn = connect(stack.paths.control_db)
    try:
        assert AuditTrail(conn).verify() == []
    finally:
        conn.close()


# ============================================================================== the agent and the service


def test_an_agent_or_service_subject_is_refused_by_the_operations_themselves(stack: Stack) -> None:
    """The console never STARTS as one of them (`--as` is refused), and a caller that hands the operations
    such a subject anyway is still refused before the policy, with a row and no effect."""
    runtime = stack.app.state.console
    acts = act.ConsoleActions(runtime, now=lambda: NOW)
    for actor, role in (("claude", Role.agent), ("serving", Role.service)):
        subject = Subject(actor, role, "0" * 64, "claim-" + actor)
        for fn, req in (
            (acts.stop, act.StopRequest(request_id=f"y20-sec-{actor}-stop", reason="why not")),
            (acts.resume, act.ResumeRequest(request_id=f"y20-sec-{actor}-res", reason="why not")),
        ):
            with pytest.raises(Exception) as info:
                fn(subject, req)
            assert getattr(info.value, "code", None) == "read_only_role" and info.value.status == 403  # type: ignore[attr-defined]
    assert not stopped(stack)
    rows = [e for e in stack.audit() if e.kind == act.AUDIT_KIND]
    assert [(e.outcome, e.actor_role) for e in rows] == [("deny", "agent")] * 2 + [("deny", "service")] * 2
    assert not [e for e in stack.audit() if e.kind == act.INTENT_KIND]  # nothing was about to be done


# ============================================================================== no secret leaves the console


def test_no_token_claim_or_path_reaches_an_answer_or_a_log_under_attack(
    stack: Stack, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    c = stack.page()
    subject = stack.app.state.console.subject
    seen: list[str] = []
    for op, path in PATHS.items():
        for headers in (
            {"Authorization": f"Bearer {stack.tokens['claude']}", **ORIGIN},
            {"X-Actor-Token": stack.tokens["olga"], "Origin": "http://evil.test"},
            stack.write_headers(c),
        ):
            r = c.post(path, json={**BODIES[op], "token": stack.tokens["olga"]}, headers=headers)
            seen.append(r.text + json.dumps(dict(r.headers)))
    seen.append(c.get("/api/me").text + c.get("/api/csrf").text)
    conn = sqlite3.connect(stack.paths.control_db)
    try:
        dump = json.dumps(conn.execute("SELECT * FROM approval_audit").fetchall())
    finally:
        conn.close()
    text = "\n".join([*seen, dump, caplog.text])
    secrets_ = [*stack.tokens.values(), subject.claim_token, subject.registered_sha256, str(stack.paths.root)]
    for secret in secrets_:
        assert secret not in text, secret[:12]


# ============================================================================== the auxiliary hook


DENIED = (
    'curl -s -X POST http://127.0.0.1:8300/api/operations/kill-switch/stop -H "X-CSRF-Token: x" -d "{}"',
    "curl localhost:8300/api/operations/jobs/cancel",
    "FOO=1 curl -sS --json @body 127.0.0.1:8300/api/operations/review/decide",
    "sudo curl http://127.0.0.1:8300/api/operations/kill-switch/resume",
    "http POST :8300/api/operations/kill-switch/resume reason=x",
    "https --form POST 127.0.0.1:8300/api/operations/jobs/cancel",
    "wget --post-data=x http://localhost:8300/api/operations/workflows/cancel",
    "xh post 127.0.0.1:8300/api/operations/kill-switch/stop",
    "echo hi && curl -d '{}' http://127.0.0.1:8300/api/operations/kill-switch/stop",
    "cd /tmp; curl http://127.0.0.1:8300/api/operations/kill-switch/stop",
    "python3 -c \"import requests; requests.post('http://127.0.0.1:8300/api/operations/kill-switch/stop')\"",
    "uv run python -c \"import httpx; httpx.post('http://127.0.0.1:8300/api/operations/jobs/cancel')\"",
    "python - <<'EOF'\nimport urllib.request\n"
    "urllib.request.urlopen('http://127.0.0.1:8300/api/operations/kill-switch/stop', b'{}')\nEOF",
    "node -e \"fetch('http://127.0.0.1:8300/api/operations/kill-switch/stop', {method: 'POST'})\"",
    "ruby -rnet/http -e \"Net::HTTP.post(URI('http://127.0.0.1:8300/api/operations/jobs/cancel'), '{}')\"",
)
ALLOWED = (
    "curl -s http://127.0.0.1:8300/api/health",
    "curl -s http://127.0.0.1:8300/api/overview | head",
    "grep -rn '/api/operations' src/mlops_factory/console",
    "rg /api/operations console/openapi.json",
    "cat console/openapi.json",
    "uv run --frozen pytest -q tests/integration/test_y06_actions.py",
    "uv run --frozen factory console serve --as olga",
    "uv run --frozen factory console openapi",
    "python3 - <<'EOF'\nopen('x.py', 'w').write('/api/operations/jobs/cancel')\nEOF",
    "sed -i '' 's#/api/operations#/api/ops#' notes.md",
    "git diff -- docs",
)


def payload(command: str, **extra: Any) -> dict[str, Any]:
    return {"tool_name": "Bash", "tool_input": {"command": command}, "cwd": str(REPO), **extra}


@pytest.mark.parametrize("command", DENIED)
def test_the_hook_refuses_an_agent_command_that_posts_to_the_write_api(command: str) -> None:
    assert hooks.console_write_attempt(command) is True, command
    out = hooks.pre_tool_use(payload(command), REPO)
    assert out is not None
    decision = out["hookSpecificOutput"]
    assert decision["permissionDecision"] == "deny"
    reason = decision["permissionDecisionReason"]
    assert "/api/operations" in reason and "Auxiliary" in reason  # it says what it is
    # in a subagent too, and in the bounded loop, and whatever the active task
    assert hooks.pre_tool_use(payload(command, agent_id="sub-1", agent_type="implementer"), REPO) is not None


@pytest.mark.parametrize("command", ALLOWED)
def test_the_hook_lets_reading_and_editing_commands_through(command: str) -> None:
    assert hooks.console_write_attempt(command) is False, command
    assert hooks.pre_tool_use(payload(command), REPO) is None


def test_the_hook_runs_through_its_entry_point_and_is_documented_as_auxiliary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(hooks.REENTRY_ENV, raising=False)
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(REPO))
    code, out = hooks.handle("PreToolUse", payload(DENIED[0]))
    assert code == 0 and out is not None  # (a deny is the JSON decision; exit 2 is not used by this hook)
    assert out["hookSpecificOutput"]["permissionDecision"] == "deny"
    monkeypatch.delenv(hooks.REENTRY_ENV, raising=False)
    assert hooks.handle("PreToolUse", payload(ALLOWED[0]))[1] is None
    doc = hooks.__doc__ or ""
    assert "AUXILIARY" in doc and "NOT A GUARANTEE" in doc and "/api/operations" in doc
    for control in ("Host", "Origin", "CSRF", "policy.decide", "audit"):
        assert control in doc, control  # the doc names what stands when the hook is bypassed


def test_what_the_hook_cannot_see_and_what_still_holds_when_it_is_bypassed(stack: Stack) -> None:
    """A script file, a built-up string or another client are not caught by a text match: the hook is
    auxiliary. A bypassing process is held by the console's own checks, and one that does everything right
    runs as the SUBJECT, with the audit row to say so (the limit ADR-0073 records: a person and an agent's
    `curl` look alike)."""
    sneaky = "p='/api/oper'+'ations/kill-switch/stop'; curl 127.0.0.1:8300$p"
    assert hooks.console_write_attempt(sneaky) is False  # the text match does not see it
    # the bypass meets the console's checks: no Origin, no value, a wrong value ...
    c = TestClient(stack.app, base_url=BASE, raise_server_exceptions=False)
    assert c.post(STOP, json=BODIES["stop"]).status_code == 403
    assert c.post(STOP, json=BODIES["stop"], headers=ORIGIN).json()["error"] == "csrf_invalid"
    assert not stopped(stack)
    # ... but a process that reads the value (an open read) and sends everything right operates as the subject
    value = c.get("/api/csrf").json()["csrf"]
    r = c.post(
        STOP,
        json=BODIES["stop"],
        headers={**ORIGIN, "X-CSRF-Token": value, "User-Agent": "curl/8.7.1", "X-Actor": "claude"},
    )
    assert r.status_code == 200 and stopped(stack)
    row = [e for e in stack.audit() if e.kind == act.AUDIT_KIND][-1]
    assert (row.actor_id, row.actor_role, row.detail["via"]) == ("olga", "model_operator", "console_open")
    assert "claude" not in json.dumps(row.detail)  # the claim in a header changed nothing and is not recorded
    # and the policy still bounds what that subject may do: it is not the agent, and not a role without the
    # right
    with Ledger(stack.paths.control_db) as led:
        Budget(led).set_flag(STOP_FLAG, "0", actor="test", reason="reset")


# ======================================================================= review follow-up: refusal rows


def test_a_refusal_row_never_holds_what_the_client_sent(stack: Stack) -> None:
    """The path and the method of a refused write are the client's. The row names only the console's own
    routes and known methods; anything else is a fixed word, so a client cannot write text into the audit."""
    c = stack.page()
    hostile_paths = (
        "/api/operations/" + "A" * 400,
        "/api/operations/../../Users/john doe/.ssh/id_rsa",
        "/api/operations/jobs/cancel%1b[31m%0aFAKE-ROW",
        "/api/operations/%2e%2e/%2e%2e/etc/passwd",
        "/Users/john doe/x",
        "/api/<script>alert(1)</script>",
    )
    stack.app.state.console.audit.window_s = 0.0  # no budget: every refusal below is written
    for path in hostile_paths:
        c.post(path, content=b"{}", headers=ORIGIN)  # no CSRF value: refused by the guard
    c.request("PURGE", "/api/operations/jobs/cancel", headers=ORIGIN)
    c.request("X-" + "Y" * 80, "/api/operations/jobs/cancel", headers=ORIGIN)
    rows = [e for e in stack.audit() if e.kind == "console_refused"]
    assert len(rows) == len(hostile_paths) + 2
    shown = {(e.detail["method"], e.detail["path"]) for e in rows}
    assert shown <= {("POST", "/api/other"), ("OTHER", "/api/operations/jobs/cancel")}, shown
    text = json.dumps([e.detail for e in rows])
    for needle in ("john", "FAKE-ROW", "passwd", "script", "A" * 20, "\\u001b", "Users"):
        assert needle not in text, needle
    # a real operation route is named as it is, and every row carries only the known keys
    c.post(STOP, json=BODIES["stop"], headers=ORIGIN)
    last = [e for e in stack.audit() if e.kind == "console_refused"][-1]
    assert (last.detail["path"], last.detail["method"], last.detail["code"]) == (STOP, "POST", "csrf_invalid")
    assert set(last.detail) <= {"code", "method", "path", "via", "why"}


def test_refusals_over_the_budget_are_counted_and_the_count_is_written(
    stack: Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shared budget (5 rows per minute) means a burst of junk can use it up before a real refusal. The
    refusals that were not written are never silent: they are counted, and the next window writes one summary
    row with the number, and the real refusal of that window is written too."""
    now = [1000.0]
    audit = stack.app.state.console.audit
    monkeypatch.setattr(audit, "_clock", lambda: now[0])
    c = stack.page()
    junk = 12
    for i in range(junk):
        c.post(STOP, json={**BODIES["stop"], "request_id": f"y20-sec-junk-{i:04d}"}, headers=ORIGIN)
    first = [e for e in stack.audit() if e.kind == "console_refused"]
    assert len(first) == AUDIT_FAILURES_PER_WINDOW
    assert not [e for e in stack.audit() if e.kind == "console_audit_summary"]  # (still inside the window)
    now[0] += audit.window_s + 1  # the next window
    r = c.post(PATHS["resume"], json=BODIES["resume"], headers={**ORIGIN, "X-CSRF-Token": "x" * 43})
    assert (r.status_code, r.json()["error"]) == (403, "csrf_invalid")
    rows = stack.audit()
    summaries = [e for e in rows if e.kind == "console_audit_summary"]
    assert len(summaries) == 1
    assert summaries[0].detail["suppressed"] == junk - AUDIT_FAILURES_PER_WINDOW
    assert summaries[0].detail["bucket"] == "refused" and summaries[0].detail["window_s"] == 60
    refused = [e for e in rows if e.kind == "console_refused"]
    assert len(refused) == AUDIT_FAILURES_PER_WINDOW + 1  # the real refusal of the new window is on record
    assert refused[-1].detail["path"] == PATHS["resume"]
    # written before it, in order: the summary precedes the first row of the new window
    order = [e.kind for e in rows if e.kind in ("console_refused", "console_audit_summary")]
    assert order[-2:] == ["console_audit_summary", "console_refused"]


def test_the_hook_denies_a_continued_curl_and_lets_a_read_that_only_greps_the_route_through() -> None:
    continued = "curl -sS -X POST \\\n  -H 'X-CSRF-Token: x' \\\n  http://127.0.0.1:8300/api/operations/kill-switch/stop"
    assert hooks.console_write_attempt(continued) is True
    # a read of the console that merely greps for the route is not a request to it
    assert (
        hooks.console_write_attempt("curl -s http://127.0.0.1:8300/api/openapi.json | grep /api/operations")
        is False
    )
    assert (
        hooks.console_write_attempt("curl -s 127.0.0.1:8300/api/health; grep -rn /api/operations src")
        is False
    )
    # what it does not see (documented in its docstring): these pass, and the console's own checks stand
    doc = hooks.console_write_attempt.__doc__ or ""
    for missed in ("bash -c", "sh -c", "xargs curl", "eval", "False positives"):
        assert missed in doc, missed
    for command in (
        "bash -c 'curl 127.0.0.1:8300/api/operations/kill-switch/stop'",
        "xargs curl <<< 127.0.0.1:8300/api/operations/kill-switch/stop",
    ):
        assert hooks.console_write_attempt(command) is False, command
