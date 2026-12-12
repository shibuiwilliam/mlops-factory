"""The unit side of Y06 (the console's operations, called directly), under the no-login contract (Y20,
ADR-0073).

The operations run as the console's operating subject (`auth.Subject`) and carry no token. Here, without
HTTP: the
request models cannot carry raw data (a type-aware check of every field) and take no token; every operation is
decided by `policy.decide` as the subject's role (the reasons of a denial equal the policy's own for the same
inputs); a subject with a read-only role (agent, service) is refused by the operations themselves (default
deny,
not only by the guard or at start); every attempt, allowed or refused, is exactly one `console_action` row
of the
hash-chained approval audit that names the actor and `via=console_open`; a replay does nothing twice; a
changed
row is found; the subject's in-process claim is never in an audit row, a log record or an answer. There are no
permit operations (ADR-0073 decision 4).

Temporary project roots and throwaway actor registries (the real tokens module) are used: never `.factory/`.
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
import secrets
import shutil
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

import pytest
from pydantic import ValidationError

from mlops_factory.approval.audit import AuditTrail
from mlops_factory.approval.tokens import load_token_hashes, register_actor
from mlops_factory.console import actions as act
from mlops_factory.console.app import ConsoleStartupError, create_app, preflight
from mlops_factory.console.auth import Subject
from mlops_factory.console.schemas import RequestModel, forbidden_field_reason
from mlops_factory.console.security import ConsoleError
from mlops_factory.contracts.base import Operation, Role
from mlops_factory.control.budget import Budget
from mlops_factory.control.db import connect, migrate
from mlops_factory.control.ledger import Ledger
from mlops_factory.paths import FactoryPaths
from mlops_factory.policy.decide import (
    ActorClaim,
    OperationRequest,
    PolicyContext,
    decide,
    load_policy,
)

PORT = 8300
REPO = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 11, 21, 9, 0, tzinfo=UTC)
RESULT_RX = re.compile(r"^[a-z0-9._:\-]{8,128}$")


# ----------------------------------------------------------------------------- a light project


@dataclass
class Light:
    paths: FactoryPaths
    tokens: dict[str, str]
    app: Any
    acts: act.ConsoleActions

    def session(self, who: str) -> Subject:
        """The operating subject for this actor: registered as in the registry (what `resolve_subject`
        makes)."""
        actor = {"operator": "olga", "admin": "adam", "owner": "olivia", "reviewer": "rita"}.get(who, who)
        hashes = load_token_hashes(self.paths)
        h, role = hashes[{"agent": "claude", "service": "serving"}.get(actor, actor)]
        return Subject(actor, role, h, secrets.token_urlsafe(32))


class FakeCanceller:
    """A scripted Temporal: workflow id -> what it answers (or raises)."""

    def __init__(self) -> None:
        self.script: dict[str, Any] = {}
        self.asked: list[str] = []

    def cancel(self, paths: FactoryPaths, workflow_id: str) -> Any:
        self.asked.append(workflow_id)
        answer = self.script.get(workflow_id)
        if isinstance(answer, Exception):
            raise answer
        if answer is None:
            raise act.WorkflowNotFound(workflow_id)
        return answer


def make_light(root: Path) -> tuple[FactoryPaths, dict[str, str]]:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    policy = root / "contracts" / "policy"
    policy.mkdir(parents=True)
    shutil.copyfile(REPO / "contracts" / "policy" / "operations.yaml", policy / "operations.yaml")
    paths = FactoryPaths(root)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    tokens = {
        "operator": register_actor(paths, "olga", Role.model_operator),
        "admin": register_actor(paths, "adam", Role.factory_admin),
        "owner": register_actor(paths, "olivia", Role.business_owner),
        "reviewer": register_actor(paths, "rita", Role.reviewer),
        "agent": register_actor(paths, "claude", Role.agent),
        "service": register_actor(paths, "serving", Role.service),
    }
    return paths, tokens


@pytest.fixture
def light(tmp_path: Path) -> Iterator[Light]:
    paths, tokens = make_light(tmp_path / "proj")
    app = create_app(paths.root, port=PORT, now=lambda: NOW)
    acts = act.ConsoleActions(app.state.console, canceller=FakeCanceller(), now=lambda: NOW)
    yield Light(paths, tokens, app, acts)
    app.state.console.close()


_COUNTER = iter(range(10**6))


def rid(tag: str = "op") -> str:
    return f"y06-{tag}-{next(_COUNTER):06d}"


def db(paths: FactoryPaths) -> sqlite3.Connection:
    conn = sqlite3.connect(paths.control_db)
    conn.row_factory = sqlite3.Row
    return conn


def console_rows(paths: FactoryPaths) -> list[Any]:
    conn = connect(paths.control_db)
    try:
        return AuditTrail(conn).entries(kind=act.AUDIT_KIND)
    finally:
        conn.close()


def flag_events(paths: FactoryPaths) -> int:
    conn = db(paths)
    try:
        return int(
            conn.execute(
                "SELECT COUNT(*) AS n FROM events WHERE entity='flag' AND entity_id='stop'"
            ).fetchone()["n"]
        )
    finally:
        conn.close()


def stopped(paths: FactoryPaths) -> bool:
    with Ledger(paths.control_db) as led:
        return Budget(led).stopped()


def refusal(fn: Callable[[], Any]) -> ConsoleError:
    with pytest.raises(ConsoleError) as info:
        fn()
    return info.value


def stop_req(light: Light, who: str = "operator", **kw: Any) -> act.StopRequest:
    return act.StopRequest(
        request_id=kw.pop("request_id", rid("stop")),
        reason=kw.pop("reason", "maintenance window"),
    )


# ----------------------------------------------------------------------------- request models


def request_models() -> list[type[RequestModel]]:
    models = [
        m
        for m in vars(act).values()
        if isinstance(m, type) and issubclass(m, RequestModel) and m is not RequestModel
    ]
    assert {m.__name__ for m in models} >= {
        "StopRequest",
        "ResumeRequest",
        "CancelJobRequest",
        "CancelWorkflowRequest",
        "ReviewDecideRequest",
    }
    assert not {m.__name__ for m in models if m.__name__.startswith("Permit")}  # ADR-0073 decision 4
    return models


def string_leaves(annotation: Any, meta: tuple[Any, ...] = ()) -> list[tuple[str | None, int | None]]:
    """(pattern, max_length) of every free-form string a request field can hold."""
    from typing import Annotated, Literal, Union, get_origin

    origin = get_origin(annotation)
    if origin is Annotated:
        inner, *extras = get_args(annotation)
        flat: list[Any] = []
        for e in extras:
            flat += list(getattr(e, "metadata", [e]))
        return string_leaves(inner, (*meta, *flat))
    if origin is Literal:
        return []
    if origin is Union or str(origin) == "<class 'types.UnionType'>":
        return [leaf for a in get_args(annotation) for leaf in string_leaves(a, meta)]
    if annotation is str:
        pattern = next((m.pattern for m in meta if getattr(m, "pattern", None)), None)
        limit = next((m.max_length for m in meta if getattr(m, "max_length", None)), None)
        return [(pattern, limit)]
    if getattr(annotation, "__name__", "") == "SecretStr":
        limit = next((m.max_length for m in meta if getattr(m, "max_length", None)), None)
        return [("secret", limit)]
    return []


def test_no_request_model_can_carry_raw_data() -> None:
    """Type-aware, field by field: a closed vocabulary, never a free string that could hold a message."""
    free_text_allowed = {"reason"}  # the one bounded free text; 200 characters
    secrets_allowed: set[str] = set()  # the console takes no token (ADR-0073): no request field may be one
    for model in request_models():
        assert model.model_config["extra"] == "forbid", model.__name__
        for name, info in model.model_fields.items():
            leaves = string_leaves(info.annotation, tuple(info.metadata))
            hit = forbidden_field_reason(name)
            if hit is not None:
                assert name in secrets_allowed | free_text_allowed, f"{model.__name__}.{name}: {hit}"
            for pattern, limit in leaves:
                if name in secrets_allowed:
                    assert pattern == "secret" and limit is not None and limit <= 512
                elif name in free_text_allowed:
                    assert limit is not None and limit <= act.MAX_REASON_CHARS, (model.__name__, name)
                else:
                    # every other string is an anchored pattern: an id, a digest, a request id
                    assert pattern is not None and pattern.startswith("^") and pattern.endswith("$"), (
                        f"{model.__name__}.{name} is a free string"
                    )
    # nothing a client adds is accepted: raw-data names, a role, an actor, a token
    ok: dict[str, Any] = {"request_id": rid(), "reason": "maintenance window"}
    for extra in (
        "text",
        "sms",
        "label",
        "image",
        "history",
        "payload",
        "role",
        "actor_id",
        "customer",
        "token",
        "password",
    ):
        with pytest.raises(ValidationError):
            act.StopRequest.model_validate({**ok, extra: "x"})
    assert act.StopRequest.model_validate(ok).reason == "maintenance window"


def test_a_reason_is_plain_bounded_text_and_never_a_token() -> None:
    base: dict[str, Any] = {"request_id": rid()}
    for bad in (
        "",
        "ab",
        "x" * 201,
        "line\nbreak here",
        "tab\there now",
        "see fct_AbCdEfGhIjKlMnOpQrStUvWxYz012345 please",
    ):
        with pytest.raises(ValidationError):
            act.StopRequest.model_validate({**base, "reason": bad})
    assert act.StopRequest.model_validate({**base, "reason": "x" * 200}).reason == "x" * 200


def test_a_request_id_and_every_id_follow_a_pattern() -> None:
    ok: dict[str, Any] = {"reason": "cancel for maintenance"}
    for bad in ("short", "UPPER-CASE-ID-123", "has space in it", "../../etc/passwd-x", ""):
        with pytest.raises(ValidationError):
            act.StopRequest.model_validate({**ok, "request_id": bad})
    for model, field, good, bad in (
        (act.CancelJobRequest, "job_id", "job-0123456789abcdef", "job-xyz"),
        (act.CancelWorkflowRequest, "workflow_id", "pipeline-anomaly-0123456789-0123456789-012345678", "x"),
    ):
        body = {**ok, "request_id": rid(), field: good}
        assert model.model_validate(body)
        with pytest.raises(ValidationError):
            model.model_validate({**body, field: bad})


def test_a_review_decision_takes_a_closed_reason_and_never_a_label() -> None:
    base: dict[str, Any] = {
        "request_id": rid(),
        "item_id": "ri-" + "0" * 24,
        "expected_revision": 0,
    }
    assert act.ReviewDecideRequest.model_validate({**base, "action": "hold", "reason": "unsure"})
    assert act.ReviewDecideRequest.model_validate({**base, "action": "reject", "reason": "duplicate"})
    for bad in (
        {"action": "hold", "reason": "duplicate"},  # a reject reason on a hold
        {"action": "reject", "reason": "unsure"},
        {"action": "hold", "reason": "free text from a person"},
        {"action": "label", "reason": "unsure"},  # label-bearing actions stay on the review screen
        {"action": "correct", "reason": "mislabel"},
        {"action": "second_review", "reason": "unsure"},
        {"action": "hold", "reason": "unsure", "label": 1},
        {"action": "hold", "reason": "unsure", "expected_revision": True},
        {"action": "hold", "reason": "unsure", "expected_revision": -1},
    ):
        with pytest.raises(ValidationError):
            act.ReviewDecideRequest.model_validate({**base, **bad})


# ----------------------------------------------------------------------------- audit: one row per attempt


def only(rows: list[Any], n: int) -> Any:
    assert len(rows) == n, [(r.detail.get("operation"), r.outcome) for r in rows]
    return rows[-1]


def test_a_stop_is_one_audit_row_with_who_when_why_and_what(light: Light) -> None:
    sess = light.session("operator")
    assert not stopped(light.paths)
    req = stop_req(light, reason="disk almost full")
    result = light.acts.stop(sess, req)
    assert (result.operation, result.outcome, result.result, result.target) == (
        "stop",
        "done",
        "set",
        "kill-switch",
    )
    assert result.jobs_handled == 0 and stopped(light.paths)
    row = only(console_rows(light.paths), 1)
    assert row.outcome == "allow"
    assert (row.actor_id, row.actor_role) == ("olga", "model_operator")
    assert row.ts.startswith("2026-11-21T09:00:00")
    d = row.detail
    assert d["operation"] == "stop" and d["request_id"] == req.request_id
    assert d["reason"] == "disk almost full" and d["reason_digest"].startswith("sha256:")
    assert d["target"] == "kill-switch" and d["outcome"] == "done" and d["jobs_handled"] == 0
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", d["request_digest"])
    # the kill switch itself kept the actor and the reason in the ledger (the existing module did it)
    with Ledger(light.paths.control_db) as led:
        r = led.conn.execute("SELECT set_by, reason, value FROM flags WHERE name='stop'").fetchone()
    assert (r["set_by"], r["reason"], r["value"]) == ("olga", "disk almost full", "1")
    assert AuditTrail(connect(light.paths.control_db)).verify() == []


def test_resume_clears_the_switch_and_the_same_state_is_already_done(light: Light) -> None:
    sess = light.session("admin")
    assert (
        light.acts.resume(sess, act.ResumeRequest(request_id=rid("res"), reason="all clear now")).outcome
        == "already_done"
    )  # type: ignore[arg-type]
    assert not stopped(light.paths) and flag_events(light.paths) == 0  # nothing was written
    assert light.acts.stop(sess, stop_req(light, "admin")).outcome == "done"
    again = light.acts.stop(sess, stop_req(light, "admin", reason="a second stop"))
    assert again.outcome == "already_done" and stopped(light.paths)
    resumed = light.acts.resume(
        sess,
        act.ResumeRequest(request_id=rid("res"), reason="maintenance over"),  # type: ignore[arg-type]
    )
    assert (resumed.outcome, resumed.result) == ("done", "clear") and not stopped(light.paths)
    rows = console_rows(light.paths)
    assert [(r.detail["operation"], r.detail["outcome"]) for r in rows] == [
        ("resume", "already_done"),
        ("stop", "done"),
        ("stop", "already_done"),
        ("resume", "done"),
    ]


def test_a_resent_request_is_replayed_not_done_twice(light: Light) -> None:
    sess = light.session("operator")
    req = stop_req(light, reason="one stop only")
    first = light.acts.stop(sess, req)
    events = flag_events(light.paths)
    assert first.outcome == "done" and events == 1
    # the same id and content, any number of times: the first answer, no second effect
    for _ in range(3):
        again = light.acts.stop(sess, req)
        assert again.outcome == "replayed" and again.result == "set" and again.target == first.target
    assert flag_events(light.paths) == events
    # even after the switch was cleared by someone else, a replay does not set it again
    light.acts.resume(
        light.session("admin"),
        act.ResumeRequest(request_id=rid("res"), reason="cleared by admin"),  # type: ignore[arg-type]
    )
    assert light.acts.stop(sess, req).outcome == "replayed" and not stopped(light.paths)
    # each attempt is one row: done, three replays, the resume, the replay
    outcomes = [(r.detail["operation"], r.detail["outcome"]) for r in console_rows(light.paths)]
    assert outcomes == [("stop", "done")] + [("stop", "replayed")] * 3 + [
        ("resume", "done"),
        ("stop", "replayed"),
    ]
    # the same id with other content is a conflict, audited, and changes nothing
    changed = stop_req(light, request_id=req.request_id, reason="a different reason")
    err = refusal(lambda: light.acts.stop(sess, changed))
    assert (err.status, err.code) == (409, "idempotency_conflict") and not stopped(light.paths)
    assert console_rows(light.paths)[-1].outcome == "deny"


def test_concurrent_double_submits_do_one_thing(light: Light) -> None:
    sess = light.session("operator")
    req = stop_req(light, reason="double click")
    outcomes: list[str] = []

    def go() -> None:
        outcomes.append(light.acts.stop(sess, req).outcome)

    threads = [threading.Thread(target=go) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(outcomes) == ["done"] + ["replayed"] * 5
    assert flag_events(light.paths) == 1
    assert len(console_rows(light.paths)) == 6  # one row per attempt


def test_every_row_names_the_actor_and_says_the_operation_came_through_the_open_console(light: Light) -> None:
    """There is no login: the actor is the operating subject, and every row (intent, outcome, refusal, invalid
    request) carries `via=console_open` so a person reading the audit can tell this path from the CLI's."""
    op, owner = light.session("operator"), light.session("owner")
    with Ledger(light.paths.control_db) as led:
        job, _ = led.submit_job("train", "y20-via-job", {"n": 1}, actor="t", case_id="anomaly_demo")
    light.acts.cancel_job(
        op, act.CancelJobRequest(request_id=rid("job"), reason="no longer needed", job_id=job.job_id)
    )
    refusal(lambda: light.acts.stop(owner, stop_req(light, "owner")))  # policy denies a business owner
    light.acts.record_invalid(op, "stop", ["invalid_request: reason: missing"])
    rows = console_rows(light.paths) + intent_rows(light.paths)
    assert len(rows) == 4
    assert {r.detail["via"] for r in rows} == {"console_open"} == {act.VIA}
    assert sorted((r.actor_id, r.actor_role) for r in rows) == sorted(
        [("olga", "model_operator")] * 3 + [("olivia", "business_owner")]
    )


def test_the_agent_and_the_service_are_refused_by_every_operation_themselves(light: Light) -> None:
    """The console never starts as an agent or service (`resolve_subject`), and a caller that hands the
    operations such a subject anyway (a bug, a test) is still refused by every one of them, before the policy,
    with a row and no effect."""
    calls: dict[str, Callable[[Subject], Any]] = {
        "stop": lambda s: light.acts.stop(s, stop_req(light)),
        "resume": lambda s: light.acts.resume(s, act.ResumeRequest(request_id=rid(), reason="resume please")),
        "cancel_job": lambda s: light.acts.cancel_job(
            s,
            act.CancelJobRequest(request_id=rid(), reason="cancel it", job_id="job-0123456789abcdef"),
        ),
        "cancel_workflow": lambda s: light.acts.cancel_workflow(
            s,
            act.CancelWorkflowRequest(
                request_id=rid(),
                reason="cancel it",
                workflow_id="pipeline-anomaly-0123456789-0123456789-012345678",
            ),
        ),
        "review_decide": lambda s: light.acts.review_decide(
            s,
            act.ReviewDecideRequest(
                request_id=rid(),
                item_id="ri-" + "0" * 24,
                expected_revision=0,
                action="hold",
                reason="unsure",
            ),
        ),
    }
    assert set(calls) == set(act.OPERATIONS)
    for who, role in (("agent", "agent"), ("service", "service")):
        sess = light.session(who)
        for op, call in calls.items():
            before = len(console_rows(light.paths))
            err = refusal(lambda c=call, s=sess: c(s))  # type: ignore[misc]
            assert (err.status, err.code) == (403, "read_only_role"), (who, op)
            rows = console_rows(light.paths)
            assert len(rows) == before + 1, (who, op)
            last = rows[-1]
            assert (last.outcome, last.actor_role, last.detail["operation"]) == ("deny", role, op)
        assert not stopped(light.paths)
    with Ledger(light.paths.control_db) as led:
        assert led.jobs() == []
    assert intent_rows(light.paths) == []  # nothing was about to be done


def test_a_human_role_the_policy_does_not_allow_is_denied_with_the_policys_own_reasons(light: Light) -> None:
    def policy_says(sess: Subject, op: Operation, evidence: dict[str, Any]) -> tuple[str, ...]:
        """What `policy.decide` itself says for the subject's role (the oracle: it is asked directly here)."""
        ctx = PolicyContext(
            policy=load_policy(light.paths.root),
            autonomy=None,
            now=NOW,
            token_hashes=sess.hashes,
            stopped=False,
        )
        d = decide(
            OperationRequest(
                op.value, ActorClaim(sess.actor_id, sess.role, sess.claim_token), evidence=evidence
            ),
            ctx,
        )
        assert d.outcome == "deny"
        return d.reasons

    # the agent is refused by the policy too (it has no grant here), not only by the console's own rule
    assert any(
        "may not stop" in r for r in policy_says(light.session("agent"), Operation.stop, {"reason": "x"})
    )
    for label in ("owner", "reviewer"):
        sess = light.session(label)
        err = refusal(lambda s=sess, lb=label: light.acts.stop(s, stop_req(light, lb)))  # type: ignore[misc]
        assert (err.status, err.code) == (403, "policy_denied")
        assert err.reasons == list(policy_says(sess, Operation.stop, {"reason": "maintenance window"}))
        assert any("may not stop" in r for r in err.reasons)
        err = refusal(
            lambda s=sess, lb=label: light.acts.cancel_job(  # type: ignore[misc]
                s,
                act.CancelJobRequest(
                    request_id=rid(),
                    reason="cancel it",
                    job_id="job-0123456789abcdef",  # type: ignore[arg-type]
                ),
            )
        )
        assert (err.status, err.code) == (403, "policy_denied")
        assert err.reasons == list(policy_says(sess, Operation.cancel_job, {"reason": "cancel it"}))
        assert not stopped(light.paths)
    rows = console_rows(light.paths)
    assert len(rows) == 4 and {r.outcome for r in rows} == {"deny"}
    assert {r.detail["code"] for r in rows} == {"policy_denied"}
    # the humans the policy lists may: the model operator and the factory admin
    assert light.acts.stop(light.session("admin"), stop_req(light, "admin")).outcome == "done"


def test_a_missing_job_and_a_cancelled_job_are_told_apart_and_cancel_is_idempotent(light: Light) -> None:
    sess = light.session("operator")

    def cancel(job_id: str) -> act.ActionResult:
        return light.acts.cancel_job(
            sess,
            act.CancelJobRequest(
                request_id=rid("job"),
                reason="no longer needed",
                job_id=job_id,  # type: ignore[arg-type]
            ),
        )

    err = refusal(lambda: cancel("job-0000000000000000"))
    assert (err.status, err.code) == (404, "unknown_job")
    with Ledger(light.paths.control_db) as led:
        job, _ = led.submit_job("train", "y06-job-1", {"n": 1}, actor="t", case_id="anomaly_demo")
    first = cancel(job.job_id)
    assert (first.outcome, first.result, first.target) == ("done", "cancelled", job.job_id)
    second = cancel(job.job_id)
    assert (second.outcome, second.result) == ("already_done", "cancelled")
    with Ledger(light.paths.control_db) as led:
        assert led.get_job(job.job_id).state == "cancelled"
    assert [
        (r.outcome, r.detail["outcome"] if r.outcome == "allow" else r.detail["code"])
        for r in console_rows(light.paths)
    ] == [
        ("deny", "unknown_job"),
        ("allow", "done"),
        ("allow", "already_done"),
    ]


def test_a_stop_stops_the_active_jobs_through_the_executor(light: Light) -> None:
    with Ledger(light.paths.control_db) as led:
        job, _ = led.submit_job("train", "y06-job-2", {"n": 2}, actor="t", case_id="anomaly_demo")
    result = light.acts.stop(light.session("operator"), stop_req(light))
    assert result.jobs_handled == 1
    with Ledger(light.paths.control_db) as led:
        assert led.get_job(job.job_id).state == "cancelled"
    assert console_rows(light.paths)[-1].detail["jobs_handled"] == 1


def test_a_workflow_cancel_distinguishes_every_answer_of_temporal(light: Light) -> None:
    fake = light.acts._canceller
    assert isinstance(fake, FakeCanceller)
    running = "pipeline-anomaly-1111111111-2222222222-333333333"
    done = "pipeline-fraud-1111111111-2222222222-333333333"
    down = "pipeline-nlp-1111111111-2222222222-333333333"
    fake.script = {
        running: "cancel_requested",
        done: "already_finished",
        down: act.TemporalUnavailable("no server"),
    }
    sess = light.session("operator")

    def cancel(wid: str) -> act.ActionResult:
        return light.acts.cancel_workflow(
            sess,
            act.CancelWorkflowRequest(
                request_id=rid("wf"),
                reason="stage is stuck",
                workflow_id=wid,  # type: ignore[arg-type]
            ),
        )

    first = cancel(running)
    assert (first.outcome, first.result) == ("done", "cancel_requested")
    second = cancel(done)
    assert (second.outcome, second.result) == ("already_done", "already_finished")
    err = refusal(lambda: cancel("pipeline-vision-1111111111-2222222222-333333333"))
    assert (err.status, err.code) == (404, "unknown_workflow")
    err = refusal(lambda: cancel(down))
    assert (err.status, err.code) == (503, "temporal_unavailable")
    # the decision came first: a role the policy refuses never reaches Temporal
    asked = list(fake.asked)
    owner = light.session("owner")
    err = refusal(
        lambda: light.acts.cancel_workflow(
            owner,
            act.CancelWorkflowRequest(
                request_id=rid("wf"),
                reason="not allowed",
                workflow_id=running,  # type: ignore[arg-type]
            ),
        )
    )
    assert err.code == "policy_denied" and fake.asked == asked
    assert len(console_rows(light.paths)) == 5


# ----------------------------------------------------------------------------- secrets and tampering


def test_the_subjects_claim_and_the_registered_tokens_are_never_in_a_row_a_log_or_an_answer(
    light: Light, caplog: pytest.LogCaptureFixture
) -> None:
    """The console takes no token; the subject has an in-process claim secret that lets the policy run.
    Neither it
    nor any registered token may reach an audit row, an event, a log record or an answer."""
    caplog.set_level(logging.DEBUG)
    outputs: list[str] = []
    sess = light.session("operator")
    outputs.append(repr(light.acts.stop(sess, stop_req(light))))
    owner = light.session("owner")
    err = refusal(lambda: light.acts.stop(owner, stop_req(light, "owner")))
    outputs.append(f"{err.code} {err.reasons}")
    req = stop_req(light)
    assert "token" not in req.model_dump_json()
    conn = db(light.paths)
    try:
        dump = json.dumps([dict(r) for r in conn.execute("SELECT * FROM approval_audit")])
        events = json.dumps([dict(r) for r in conn.execute("SELECT * FROM events")])
    finally:
        conn.close()
    text = "\n".join([dump, events, caplog.text, *outputs])
    for secret in (*light.tokens.values(), sess.claim_token, owner.claim_token):
        assert secret not in text
    assert len(console_rows(light.paths)) == 2


def test_a_desk_that_says_401_is_a_403_never_a_401(light: Light) -> None:
    """The console has no session, so a 401 would mean nothing to the screens: a desk that says 401 (the
    review
    desk authenticates the subject's claim too) is answered as a 403 with the desk's own code."""
    from mlops_factory.labeling.models import ReviewRefused

    class RefusingDesk:
        closed = False

        def decide(self, *a: Any, **k: Any) -> Any:
            raise ReviewRefused(401, "unauthenticated", ["authentication failed: missing or unknown token"])

        def close(self) -> None:
            self.closed = True

    desk = RefusingDesk()
    acts = act.ConsoleActions(light.app.state.console, review_factory=lambda *_: desk, now=lambda: NOW)
    req = act.ReviewDecideRequest(
        request_id=rid(),
        item_id="ri-" + "0" * 24,
        expected_revision=0,
        action="hold",
        reason="unsure",
    )
    err = refusal(lambda: acts.review_decide(light.session("reviewer"), req))
    assert (err.status, err.code) == (403, "unauthenticated") and desk.closed
    assert console_rows(light.paths)[-1].detail["status"] == 403


def test_the_review_desk_is_handed_only_the_subject_and_its_claim(light: Light) -> None:
    """The desk authenticates against a one-entry table for the subject (never the whole registry), and
    the claim
    it is given is the one that table accepts: no other actor's hash is reachable through the console."""
    seen: dict[str, Any] = {}

    class Desk:
        def decide(self, token: str, item_id: str, decision: Any, *, channel: str) -> Any:
            seen.update(token=token, item_id=item_id, channel=channel)
            raise act.ConsoleError(409, "stale_revision", ["stop here"])

        def close(self) -> None:
            pass

    def factory(paths: FactoryPaths, tokens: Any) -> Desk:
        seen["tokens"] = dict(tokens)
        return Desk()

    acts = act.ConsoleActions(light.app.state.console, review_factory=factory, now=lambda: NOW)
    sess = light.session("reviewer")
    refusal(
        lambda: acts.review_decide(
            sess,
            act.ReviewDecideRequest(
                request_id=rid(),
                item_id="ri-" + "0" * 24,
                expected_revision=0,
                action="hold",
                reason="unsure",
            ),
        )
    )
    assert list(seen["tokens"]) == ["rita"] and seen["tokens"] == sess.hashes
    assert seen["token"] == sess.claim_token and seen["channel"] == "api"


def test_the_audit_detail_is_scrubbed_of_token_shaped_text() -> None:
    token = "fct_the-actors-own-token-0123456789"
    detail = {
        "reason": f"typed by mistake: {token}",
        "nested": {"reasons": [f"x {token} y", "see fct_AbCdEfGhIjKlMnOpQrStUvWxYz012345"]},
        "n": 3,
        "when": NOW,
    }
    out = act._redact(detail)
    text = json.dumps(out)
    assert token not in text and "fct_AbCdEf" not in text
    assert out["n"] == 3 and out["when"] == NOW.isoformat() and "[redacted]" in out["reason"]


def test_a_changed_audit_row_is_found_and_the_console_will_not_start_on_it(light: Light) -> None:
    sess = light.session("operator")
    light.acts.stop(sess, stop_req(light, reason="the real reason"))
    refusal(lambda: light.acts.stop(light.session("owner"), stop_req(light, "owner")))  # a denied row too
    conn = connect(light.paths.control_db)
    assert AuditTrail(conn).verify() == []
    # the application-level append-only: an UPDATE is refused by the trigger ...
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute("UPDATE approval_audit SET detail_json='{}' WHERE kind='console_action'")
    # ... and a row changed behind the trigger's back is detected, with its place in the chain
    conn.execute("DROP TRIGGER approval_audit_no_update")
    conn.execute("UPDATE approval_audit SET outcome='allow' WHERE kind='console_action' AND outcome='deny'")
    conn.commit()
    problems = AuditTrail(conn).verify()
    assert problems and all("seq" in p for p in problems)
    conn.close()
    with pytest.raises(ConsoleStartupError) as info:
        preflight(light.paths.root)
    assert info.value.code == "ledger_audit_broken"


@contextlib.contextmanager
def audit_down(light: Light) -> Iterator[None]:
    """Every write of the console's audit fails (the database is locked or gone)."""
    audit = light.app.state.console.audit
    real = (audit.record, audit.record_limited)

    def broken(*a: Any, **k: Any) -> None:
        raise sqlite3.OperationalError("database is locked")

    audit.record = broken
    audit.record_limited = broken
    try:
        yield
    finally:
        audit.record, audit.record_limited = real


def test_a_refusal_stays_a_refusal_and_a_done_operation_is_reported_when_the_audit_is_down(
    light: Light,
) -> None:
    sess = light.session("operator")
    with audit_down(light):
        # refused (the policy): the refusal is the answer, the operation did not run
        err = refusal(lambda: light.acts.stop(light.session("owner"), stop_req(light, "owner")))
        assert (err.status, err.code) == (403, "policy_denied") and not stopped(light.paths)
        # allowed: the operation ran (the ledger has it); the answer says its console row failed
        req = stop_req(light, reason="audit is down")
        err = refusal(lambda: light.acts.stop(sess, req))
        assert (err.status, err.code) == (503, "audit_failed") and stopped(light.paths)
    # the resend is a replay and is recorded now: no second effect, the missing row is written
    again = light.acts.stop(sess, req)
    assert again.outcome == "replayed" and flag_events(light.paths) == 1
    assert [r.detail["outcome"] for r in console_rows(light.paths)] == ["replayed"]


def test_an_invalid_request_is_an_attempt_with_a_row_that_names_no_value(light: Light) -> None:
    sess = light.session("operator")
    light.acts.record_invalid(
        sess, "stop", ["invalid_request: token: missing", "unknown_field: extra_forbidden"]
    )
    row = only(console_rows(light.paths), 1)
    assert row.outcome == "deny" and row.detail["status"] == 422 and row.detail["code"] == "invalid_request"
    assert row.detail["operation"] == "stop" and row.actor_id == "olga"


def test_the_response_models_are_the_documented_ones() -> None:
    from mlops_factory.console.routes import operations as ops

    assert set(get_args(ops.ActionResponse.model_fields["operation"].annotation)) == set(act.OPERATIONS)
    assert ops.ActionResponse.model_config["extra"] == "forbid"
    # the permit answers left with the permit operations (ADR-0073 decision 4)
    assert not [n for n in dir(ops) if "Permit" in n and n != "PermitRef"] and not [
        f for f in ops.ActionResponse.model_fields if "permit" in f or f in ("candidate", "evaluation_report")
    ]


def test_the_frontends_hand_written_shapes_match_the_backends_response_models() -> None:
    """The operations are not in the generated OpenAPI client (the read API stays GET only), so the field
    names the frontend checks (`OPERATION_RESPONSE_FIELDS`) are compared with the backend's models here.
    (The frontend half is Y22's: until `operations.ts` drops the permit shapes this fails, as it should.)"""
    from mlops_factory.console.routes.operations import ActionResponse

    text = (REPO / "console" / "src" / "api" / "operations.ts").read_text(encoding="utf-8")
    block = re.search(r"OPERATION_RESPONSE_FIELDS = \{(.*?)\} as const;", text, re.DOTALL)
    assert block is not None
    declared = {
        name: re.findall(r'"([a-z_]+)"', body)
        for name, body in re.findall(r"(\w+): \[(.*?)\]", block.group(1), re.DOTALL)
    }
    assert declared == {"ActionResponse": list(ActionResponse.model_fields)}
    # the operation names and the closed reason codes agree as well
    names = re.search(r"OPERATION_NAMES = \[(.*?)\] as const", text, re.DOTALL)
    assert names is not None and re.findall(r'"([a-z_]+)"', names.group(1)) == list(act.OPERATIONS)
    patterns = {key: pattern for key, pattern in re.findall(r"^\s+(\w+): /(.*)/,$", text, re.MULTILINE)}
    backend = {
        "requestId": act.REQUEST_ID,
        "jobId": act.JOB_ID,
        "itemId": act.ITEM_ID,
        "workflowId": act.WORKFLOW_ID,
    }
    for key, pattern in backend.items():
        assert patterns[key] == pattern.replace("\\-", "-"), key
    assert set(patterns) == set(backend)  # no permit or release id pattern is left in the frontend
    assert re.findall(
        r'"([a-z_]+)"', re.search(r"HOLD_REASONS = \[(.*?)\]", text, re.DOTALL).group(1)
    ) == list(act.HOLD_REASONS)  # type: ignore[union-attr]
    assert re.findall(
        r'"([a-z_]+)"', re.search(r"REJECT_REASONS = \[(.*?)\]", text, re.DOTALL).group(1)
    ) == list(act.REJECT_REASONS)  # type: ignore[union-attr]


def test_the_operation_routes_and_responses_pass_the_consoles_own_guards(light: Light) -> None:
    """Every write route depends on `require_operator`, every answer is a registered `ConsoleResponse` (codes,
    ids and counts: no field that could carry a message, an image, a history or a label), the app that serves
    them builds (it refuses to build with an unsafe route or schema), and no permit route exists."""
    from mlops_factory.console.routes.operations import ActionResponse, build_operations_router
    from mlops_factory.console.schemas import app_model_problems, model_problems, router_problems

    router = build_operations_router()
    assert router_problems(router) == []
    assert len(router.routes) == len(act.OPERATIONS)
    assert model_problems(ActionResponse) == []
    assert not any(forbidden_field_reason(name) for name in ActionResponse.model_fields)
    from mlops_factory.console.routes import default_routers, operation_routers

    app = create_app(light.paths.root, port=PORT + 1, routers=operation_routers())
    try:
        assert app_model_problems(app) == []
        doc = app.openapi()
        writes = {p for p, ops in doc["paths"].items() if set(ops) - {"get", "head"}}
        assert writes == {
            "/api/operations/kill-switch/stop",
            "/api/operations/kill-switch/resume",
            "/api/operations/jobs/cancel",
            "/api/operations/workflows/cancel",
            "/api/operations/review/decide",
        }
    finally:
        app.state.console.close()
    assert all(
        not any("/operations/" in getattr(r, "path", "") for r in rt.routes) for rt in default_routers()
    )


# ----------------------------------------------------------------------------- review fixes (Y06 round 2)


def intent_rows(paths: FactoryPaths) -> list[Any]:
    conn = connect(paths.control_db)
    try:
        return AuditTrail(conn).entries(kind=act.INTENT_KIND)
    finally:
        conn.close()


def test_the_requests_are_strict_nothing_is_coerced() -> None:
    for field, bad in (("request_id", 12345678), ("reason", 12345), ("reason", True)):
        with pytest.raises(ValidationError):
            act.StopRequest.model_validate({"request_id": rid(), "reason": "maintenance window", field: bad})
    review: dict[str, Any] = {
        "request_id": rid(),
        "item_id": "ri-" + "0" * 24,
        "action": "hold",
        "reason": "unsure",
    }
    for bad in (True, "0", 0.0, 1.5):
        with pytest.raises(ValidationError):
            act.ReviewDecideRequest.model_validate({**review, "expected_revision": bad})
    assert act.ReviewDecideRequest.model_validate({**review, "expected_revision": 3}).expected_revision == 3
    # over HTTP the JSON `Infinity` and `NaN` literals are refused by the strict JSON reader before this
    from mlops_factory.canonical import loads_strict

    for text in ('{"x": NaN}', '{"x": Infinity}', '{"x": 1e999}'):
        try:
            loaded = loads_strict(text)
        except ValueError:
            continue
        with pytest.raises(ValidationError):
            act.ReviewDecideRequest.model_validate({**review, "expected_revision": loaded["x"]})


def test_a_replayed_stop_or_resume_reports_the_state_the_switch_is_in_now(light: Light) -> None:
    op, admin = light.session("operator"), light.session("admin")
    stop = stop_req(light, reason="stop for a replay")
    assert light.acts.stop(op, stop).result == "set"
    resume = act.ResumeRequest(
        request_id=rid("res"),
        reason="resume for a replay",  # type: ignore[arg-type]
    )
    assert light.acts.resume(admin, resume).result == "clear"
    # someone cleared it: the replay of the stop says "clear" and does not set the switch again
    events = flag_events(light.paths)
    again = light.acts.stop(op, stop)
    assert (again.outcome, again.result) == ("replayed", "clear")
    assert not stopped(light.paths) and flag_events(light.paths) == events
    # and the replay of the resume says "set" while someone else has set it, without clearing it
    assert light.acts.stop(op, stop_req(light, reason="a new stop")).result == "set"
    events = flag_events(light.paths)
    back = light.acts.resume(admin, resume)
    assert (back.outcome, back.result) == ("replayed", "set")
    assert stopped(light.paths) and flag_events(light.paths) == events
    # a replay where the effect is final keeps the first answer
    job_req = act.CancelJobRequest(
        request_id=rid("job"),
        reason="no longer needed",
        job_id="job-0123456789abcdef",
    )
    with Ledger(light.paths.control_db) as led:
        job, _ = led.submit_job("train", "y06-replay-job", {"n": 5}, actor="t", case_id="anomaly_demo")
    job_req = job_req.model_copy(update={"job_id": job.job_id})
    first = light.acts.cancel_job(op, job_req)
    assert light.acts.cancel_job(op, job_req).result == first.result == "cancelled"


class BlockingCanceller:
    """Temporal that does not answer until released (a slow `cancel`)."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.asked: list[str] = []

    def cancel(self, paths: FactoryPaths, workflow_id: str) -> Any:
        self.asked.append(workflow_id)
        self.entered.set()
        assert self.release.wait(30)
        return "cancel_requested"


def test_an_emergency_stop_does_not_wait_for_a_slow_cancel(light: Light) -> None:
    slow = BlockingCanceller()
    acts = act.ConsoleActions(light.app.state.console, canceller=slow, now=lambda: NOW)
    op, admin = light.session("operator"), light.session("admin")
    wf = "pipeline-anomaly-1111111111-2222222222-333333333"
    cancel = act.CancelWorkflowRequest(
        request_id=rid("wf"),
        reason="the stage is stuck",
        workflow_id=wf,
    )
    done: list[Any] = []
    t = threading.Thread(target=lambda: done.append(acts.cancel_workflow(op, cancel)))
    t.start()
    try:
        assert slow.entered.wait(10)
        began = time.monotonic()
        result = acts.stop(admin, stop_req(light, "admin", reason="emergency stop now"))
        took = time.monotonic() - began
        assert result.outcome == "done" and stopped(light.paths)
        assert took < 3.0 and not done  # the cancel is still in flight: nothing waited for it
        # a resume and a second cancel of ANOTHER workflow do not wait for it either
        other = cancel.model_copy(
            update={"request_id": rid("wf"), "workflow_id": "pipeline-fraud-1111111111-2222222222-333333333"}
        )
        slow2 = BlockingCanceller()
        slow2.release.set()
        acts2 = act.ConsoleActions(light.app.state.console, canceller=slow2, now=lambda: NOW)
        began = time.monotonic()
        assert acts2.cancel_workflow(op, other).outcome == "done"
        assert time.monotonic() - began < 3.0 and not done
    finally:
        slow.release.set()
        t.join(30)
    assert done and done[0].outcome == "done"


def test_the_same_target_is_serialised_but_another_target_is_not(light: Light) -> None:
    slow = BlockingCanceller()
    acts = act.ConsoleActions(light.app.state.console, canceller=slow, now=lambda: NOW)
    op = light.session("operator")
    wf = "pipeline-anomaly-1111111111-2222222222-333333333"

    def cancel(request_id: str) -> act.ActionResult:
        return acts.cancel_workflow(
            op,
            act.CancelWorkflowRequest(
                request_id=request_id,
                reason="the stage is stuck",
                workflow_id=wf,  # type: ignore[arg-type]
            ),
        )

    first = threading.Thread(target=lambda: cancel(rid("wf")))
    first.start()
    assert slow.entered.wait(10)
    second_done = threading.Event()
    second = threading.Thread(target=lambda: (cancel(rid("wf")), second_done.set()))
    second.start()
    time.sleep(0.5)
    assert not second_done.is_set() and len(slow.asked) == 1  # waits for the first (same workflow)
    slow.release.set()
    first.join(30)
    second.join(30)
    assert second_done.is_set() and len(slow.asked) == 2


_BOOM = "the module must not be reached when the intent row cannot be written"


def test_the_audit_fails_closed_for_everything_but_the_emergency_stop(light: Light) -> None:
    def no_desk(*a: Any) -> Any:
        raise AssertionError(_BOOM)

    fake = FakeCanceller()
    fake.script = {"pipeline-anomaly-1111111111-2222222222-333333333": "cancel_requested"}
    acts = act.ConsoleActions(
        light.app.state.console,
        review_factory=no_desk,
        canceller=fake,
        now=lambda: NOW,
    )
    op, admin = light.session("operator"), light.session("admin")
    reviewer = light.session("reviewer")
    with Ledger(light.paths.control_db) as led:
        job, _ = led.submit_job("train", "y06-closed-job", {"n": 7}, actor="t", case_id="anomaly_demo")
    calls: dict[str, Callable[[], Any]] = {
        "cancel_job": lambda: acts.cancel_job(
            op,
            act.CancelJobRequest(
                request_id=rid(),
                reason="no longer needed",
                job_id=job.job_id,  # type: ignore[arg-type]
            ),
        ),
        "cancel_workflow": lambda: acts.cancel_workflow(
            op,
            act.CancelWorkflowRequest(
                request_id=rid(),
                reason="the stage is stuck",
                workflow_id="pipeline-anomaly-1111111111-2222222222-333333333",
            ),
        ),
        "review_decide": lambda: acts.review_decide(
            reviewer,
            act.ReviewDecideRequest(
                request_id=rid(),
                item_id="ri-" + "0" * 24,
                expected_revision=0,
                action="hold",
                reason="unsure",
            ),
        ),
    }
    with audit_down(light):
        for name, call in calls.items():
            err = refusal(call)
            assert (err.status, err.code) == (503, "audit_failed"), name
            assert "nothing was done" in err.reasons[0], name
        with Ledger(light.paths.control_db) as led:
            assert led.get_job(job.job_id).state == "planned"  # nothing above touched it
        assert fake.asked == []  # Temporal was never asked
        # the emergency stop is the exception: fail-open, it acts (and cancels the planned job)
        refusal(lambda: light.acts.stop(admin, stop_req(light, "admin")))  # fail-open: it acts anyway
    assert stopped(light.paths)
    # resume lifts a safety: it is closed too (and the switch stays set)
    with audit_down(light):
        err = refusal(
            lambda: light.acts.resume(
                admin,
                act.ResumeRequest(request_id=rid("res"), reason="resume with audit down"),  # type: ignore[arg-type]
            )
        )
        assert (err.status, err.code) == (503, "audit_failed") and stopped(light.paths)
    assert console_rows(light.paths) == [] and intent_rows(light.paths) == []


def test_the_emergency_stop_works_with_the_audit_down_and_says_what_it_could_not_record(
    light: Light,
) -> None:
    sess = light.session("operator")
    with audit_down(light):
        err = refusal(lambda: light.acts.stop(sess, stop_req(light, reason="the audit database is gone")))
    assert (err.status, err.code) == (503, "audit_failed")
    assert "was carried out" in err.reasons[0] and stopped(light.paths)  # fail-open on purpose
    assert intent_rows(light.paths) == []  # a stop writes no intent row first


def test_an_operation_writes_its_intent_before_it_acts_and_its_outcome_after(light: Light) -> None:
    sess = light.session("operator")
    with Ledger(light.paths.control_db) as led:
        job, _ = led.submit_job("train", "y06-intent-job", {"n": 8}, actor="t", case_id="anomaly_demo")
    req = act.CancelJobRequest(
        request_id=rid("job"),
        reason="no longer needed",
        job_id=job.job_id,  # type: ignore[arg-type]
    )
    light.acts.cancel_job(sess, req)
    conn = connect(light.paths.control_db)
    try:
        kinds = [(e.kind, e.outcome, e.detail["outcome"]) for e in AuditTrail(conn).entries()]
    finally:
        conn.close()
    kinds = [k for k in kinds if k[0].startswith("console_")]
    assert kinds == [(act.INTENT_KIND, "recorded", "intent"), (act.AUDIT_KIND, "allow", "done")]
    assert intent_rows(light.paths)[0].detail["job_id"] == job.job_id
    # a refused attempt has no intent row (nothing was about to be done)
    owner_req = act.CancelJobRequest(
        request_id=rid("job"),
        reason="not allowed",
        job_id=job.job_id,  # type: ignore[arg-type]
    )
    refusal(lambda: light.acts.cancel_job(light.session("owner"), owner_req))
    assert len(intent_rows(light.paths)) == 1 and len(console_rows(light.paths)) == 2


def test_a_resume_keeps_who_set_the_switch_and_why_in_its_audit_row(light: Light) -> None:
    light.acts.stop(light.session("operator"), stop_req(light, reason="disk almost full"))
    admin = light.session("admin")
    light.acts.resume(
        admin,
        act.ResumeRequest(request_id=rid("res"), reason="the disk was cleaned"),  # type: ignore[arg-type]
    )
    row = console_rows(light.paths)[-1]
    assert row.detail["operation"] == "resume" and row.detail["outcome"] == "done"
    assert (row.detail["previous_set_by"], row.detail["previous_reason"]) == ("olga", "disk almost full")
    assert row.detail["reason"] == "the disk was cleaned"
    # nothing to remember when the switch was already clear
    light.acts.resume(
        admin,
        act.ResumeRequest(request_id=rid("res"), reason="resume again now"),  # type: ignore[arg-type]
    )
    assert "previous_set_by" not in console_rows(light.paths)[-1].detail


def test_cancelling_a_job_gives_its_budget_hold_back_like_a_stop_does(light: Light) -> None:
    op = light.session("operator")
    with Ledger(light.paths.control_db) as led:
        budget = Budget(led)
        job, _ = led.submit_job("train", "y06-hold-job", {"n": 9}, actor="t", case_id="anomaly_demo")
        budget.set_limits("scope:y06", {"cpu_seconds": 1000.0}, source="y06 test")
        hold = budget.reserve(
            ["scope:y06"], {"cpu_seconds": 5.0}, key=f"k-{uuid_hex()}", actor="t", job_id=job.job_id
        )
        led.conn.execute("UPDATE jobs SET reservation_id=? WHERE job_id=?", (hold.reservation_id, job.job_id))
        assert budget.state(hold.reservation_id) == "reserved"
    req = act.CancelJobRequest(
        request_id=rid("job"),
        reason="no longer needed",
        job_id=job.job_id,  # type: ignore[arg-type]
    )
    assert light.acts.cancel_job(op, req).result == "cancelled"
    with Ledger(light.paths.control_db) as led:
        assert Budget(led).state(hold.reservation_id) == "released"  # not left "reserved" for ever
    # a resend (another id) of the same cancel changes nothing more
    again = light.acts.cancel_job(op, req.model_copy(update={"request_id": rid("job")}))
    assert again.outcome == "already_done"


def uuid_hex() -> str:
    import uuid

    return uuid.uuid4().hex


def test_the_messages_never_carry_an_absolute_path() -> None:
    root = "/private/var/folders/x4/T/pytest-1/proj"
    messages = [
        f"[Errno 2] No such file or directory: '{root}/.factory/reports/a.json'",
        f"evaluation report cannot be loaded: {root}/x/y.json",
        "see ~/proj/x/y and C:\\Users\\me\\a.txt and file:///etc/passwd",
    ]
    for text in messages:
        out = act._clip(text)
        assert root not in out and "/etc/passwd" not in out and "Users" not in out and "[path]" in out
    assert (
        act._clip("target anomaly/local differs; $.loss[0].value")
        == "target anomaly/local differs; $.loss[0].value"
    )
    assert act._reasons([messages[0]]) == [act._clip(messages[0])]


def test_the_noisy_refusals_of_one_actor_are_budgeted_but_the_decisions_never_are(light: Light) -> None:
    from mlops_factory.console.auth import AUDIT_FAILURES_PER_WINDOW as LIMIT

    sess = light.session("operator")
    for _ in range(40):
        light.acts.record_invalid(sess, "stop", ["invalid_request: reason: missing"])
    invalid = [r for r in console_rows(light.paths) if r.detail["code"] == "invalid_request"]
    assert len(invalid) == LIMIT  # a loop cannot grow the audit without bound
    light.app.state.console.audit.flush()
    conn = connect(light.paths.control_db)
    try:
        summaries = AuditTrail(conn).entries(kind="console_audit_summary")
    finally:
        conn.close()
    assert [e.detail["suppressed"] for e in summaries] == [40 - LIMIT]
    # another actor has a budget of their own, and decisions are never limited
    owner = light.session("owner")
    for _ in range(12):
        refusal(lambda: light.acts.stop(owner, stop_req(light, "owner")))  # policy denies: always a row
    denied = [r for r in console_rows(light.paths) if r.detail["code"] == "policy_denied"]
    assert len(denied) == 12
    assert light.acts.stop(sess, stop_req(light)).outcome == "done"
    assert console_rows(light.paths)[-1].outcome == "allow"  # an allowed operation is never hidden
    assert AuditTrail(connect(light.paths.control_db)).verify() == []
