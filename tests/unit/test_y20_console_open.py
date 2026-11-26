"""Y20-S2 (unit side): who the console operates as, and what it asks the policy (ADR-0073 decision 9).

There is no login and no token. The operating subject is resolved once, when the console starts:

* `--as <actor-id>`: that registered actor, which must have a HUMAN role (an agent or service actor, and one
  that is not registered, refuse the start with a coded reason);
* no `--as`: the registered human actor, if there is exactly one;
* otherwise (none, several, only agent/service actors) there is no subject: the console is read-only and says
  why and what to do.

Checked here, without HTTP: `resolve_subject` for every case; the subject's in-process claim (a one-entry
token
table; random per start; never in a repr, a response, an audit row or a log); `ConsoleRuntime.operating()`
confirming the subject against the registry at every write (role edited, token rotated, actor removed,
registry unreadable); the operations asking `policy.decide` with the subject's REGISTERED role and the
unchanged
policy table; no request model that can carry a token; and the permit operations being gone from the console's
action code.

Temporary project roots and throwaway actor registries (the real tokens module) are used: never `.factory/`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
import shutil
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.approval.tokens import load_token_hashes, register_actor, registry_path
from mlops_factory.console import actions as act
from mlops_factory.console import auth
from mlops_factory.console.app import ConsoleStartupError, create_app
from mlops_factory.console.auth import (
    REMEDIES,
    RegistryUnavailable,
    Subject,
    SubjectError,
    resolve_subject,
)
from mlops_factory.console.security import ConsoleError
from mlops_factory.contracts.base import Operation, Role
from mlops_factory.control.db import connect, migrate
from mlops_factory.paths import FactoryPaths
from mlops_factory.policy import decide as policy_module

REPO = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 11, 23, 9, 0, tzinfo=UTC)
POLICY = REPO / "contracts" / "policy" / "operations.yaml"


def hashed(token: str) -> str:
    return policy_module.hash_token(token)


def registry(**actors: Role) -> dict[str, tuple[str, Role]]:
    """A registry as `read_actor_registry` returns it: actor -> (hash, role). Hashes differ per actor."""
    return {name: (hashed(f"token-of-{name}"), role) for name, role in actors.items()}


def make_project(root: Path) -> FactoryPaths:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    policy = root / "contracts" / "policy"
    policy.mkdir(parents=True)
    shutil.copyfile(POLICY, policy / "operations.yaml")
    paths = FactoryPaths(root)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    return paths


@pytest.fixture
def paths(tmp_path: Path) -> FactoryPaths:
    return make_project(tmp_path / "proj")


@pytest.fixture
def app_of() -> Iterator[Any]:
    made: list[Any] = []

    def build(root: Path, **kw: Any) -> Any:
        app = create_app(root, port=8300, now=lambda: NOW, **kw)
        made.append(app)
        return app

    yield build
    for app in made:
        app.state.console.close()


# ----------------------------------------------------------------------------- the resolution rule


def test_exactly_one_human_actor_is_the_subject_whatever_else_is_registered() -> None:
    actors = registry(alice=Role.reviewer, claude=Role.agent, serving=Role.service)
    subject, why = resolve_subject(actors, None)
    assert why is None and subject is not None
    assert (subject.actor_id, subject.role, subject.registered_sha256) == (
        "alice",
        Role.reviewer,
        actors["alice"][0],
    )
    assert subject.read_only is False
    # every human role may be the subject; the policy (not this rule) decides what each may do
    for role in (
        Role.business_owner,
        Role.data_owner,
        Role.model_operator,
        Role.factory_admin,
        Role.reviewer,
        Role.evaluation_owner,
    ):
        got, _ = resolve_subject({"h": (hashed("t"), role)}, None)
        assert got is not None and got.role is role


@pytest.mark.parametrize(
    ("actors", "reason"),
    [
        (registry(), "no_actor_registered"),
        (registry(claude=Role.agent), "no_human_actor"),
        (registry(claude=Role.agent, serving=Role.service), "no_human_actor"),
        (registry(alice=Role.reviewer, olga=Role.model_operator), "several_human_actors"),
        (registry(alice=Role.reviewer, olga=Role.model_operator, claude=Role.agent), "several_human_actors"),
    ],
)
def test_without_exactly_one_human_there_is_no_subject_and_a_reason_with_a_remedy(
    actors: dict[str, tuple[str, Role]], reason: str
) -> None:
    subject, why = resolve_subject(actors, None)
    assert subject is None and why == reason
    assert REMEDIES[reason] and all(r.startswith("factory ") for r in REMEDIES[reason])
    # the remedies name the commands that fix it, and no other
    assert set(REMEDIES[reason]) <= {"factory permit actor-add", "factory console serve --as <actor-id>"}


def test_as_chooses_one_of_several_humans_and_it_wins_over_the_default() -> None:
    actors = registry(alice=Role.reviewer, olga=Role.model_operator, claude=Role.agent)
    subject, why = resolve_subject(actors, "olga")
    assert (
        why is None
        and subject is not None
        and (subject.actor_id, subject.role) == ("olga", Role.model_operator)
    )
    # with exactly one human, `--as` naming that human is the same, and `--as` naming another registered
    # human is that one
    two = registry(alice=Role.reviewer, olga=Role.model_operator)
    assert resolve_subject(two, "alice")[0].actor_id == "alice"  # type: ignore[union-attr]


@pytest.mark.parametrize(
    ("actors", "who", "code"),
    [
        (registry(alice=Role.reviewer, claude=Role.agent), "claude", "subject_not_human"),
        (registry(alice=Role.reviewer, serving=Role.service), "serving", "subject_not_human"),
        (registry(alice=Role.reviewer), "bob", "subject_unknown"),
        (registry(), "alice", "subject_unknown"),
        (registry(alice=Role.reviewer), "(anonymous)", "subject_unknown"),
        (registry(alice=Role.reviewer), "", "subject_unknown"),
    ],
)
def test_as_an_agent_a_service_or_an_unregistered_actor_is_refused_with_a_code(
    actors: dict[str, tuple[str, Role]], who: str, code: str
) -> None:
    with pytest.raises(SubjectError) as info:
        resolve_subject(actors, who)
    assert info.value.code == code and info.value.message
    # the message names the role, never a hash or a token
    assert not any(h in info.value.message for h, _ in actors.values())


def test_the_agent_and_the_service_roles_are_exactly_the_read_only_ones() -> None:
    assert set(auth.READ_ONLY_ROLES) == {Role.agent, Role.service}
    for role in Role:
        assert auth.is_read_only(role) == (role in (Role.agent, Role.service))


# ----------------------------------------------------------------------------- the in-process claim


def test_the_claim_is_random_per_subject_a_one_entry_table_and_never_in_a_repr() -> None:
    actors = registry(alice=Role.reviewer)
    one, _ = resolve_subject(actors, None)
    two, _ = resolve_subject(actors, None)
    assert one is not None and two is not None
    assert one.claim_token != two.claim_token and len(one.claim_token) >= 43
    assert one.hashes == {"alice": (hashed(one.claim_token), Role.reviewer)}
    assert list(one.hashes) == ["alice"]  # nobody else's hash is reachable through the subject
    assert one.claim_token not in repr(one) and one.claim_token not in str(one)
    assert one.registered_sha256 != hashed(one.claim_token)  # the registered token's hash is not the claim's
    with pytest.raises(AttributeError):
        one.actor_id = "mallory"  # type: ignore[misc]  # frozen: a subject cannot be edited into another


def test_a_subject_is_checked_against_the_registry_not_taken_from_a_client(
    paths: FactoryPaths, app_of: Any
) -> None:
    register_actor(paths, "alice", Role.model_operator)
    runtime = app_of(paths.root).state.console
    subject, why = runtime.operating()
    assert why is None and subject is runtime.subject and subject.role is Role.model_operator
    # the registered hash and role are the ones the registry holds
    assert (subject.registered_sha256, subject.role) == load_token_hashes(paths)["alice"]


# ----------------------------------------------------------------------------- confirming the subject at a
# write


def test_the_subject_is_confirmed_at_every_write_and_a_change_ends_the_right_to_write(
    paths: FactoryPaths, app_of: Any
) -> None:
    register_actor(paths, "alice", Role.model_operator)
    register_actor(paths, "claude", Role.agent)
    runtime = app_of(paths.root).state.console
    reg = registry_path(paths)
    good = reg.read_text(encoding="utf-8")
    assert runtime.operating()[1] is None

    def bad(edit: Any) -> None:
        data = json.loads(good)
        edit(data)
        reg.write_text(json.dumps(data), encoding="utf-8")

    # the role is edited: an agent registered under the subject's name is not the subject
    bad(lambda d: d["actors"]["alice"].update(role="agent"))
    assert runtime.operating() == (None, "subject_changed")
    # the role is edited to ANOTHER human role: the policy would now decide differently, so it is a change too
    bad(lambda d: d["actors"]["alice"].update(role="factory_admin"))
    assert runtime.operating() == (None, "subject_changed")
    # the actor is removed
    bad(lambda d: d["actors"].pop("alice"))
    assert runtime.operating() == (None, "subject_changed")
    # the token is rotated (the role is the same): the console was not given the new token, so it stays shut
    reg.write_text(good, encoding="utf-8")
    assert runtime.operating()[1] is None
    register_actor(paths, "alice", Role.model_operator)
    assert runtime.operating() == (None, "subject_changed")
    # an unreadable registry is not "no subject": it raises, and the guard answers 503
    reg.write_text("{ not json", encoding="utf-8")
    with pytest.raises(RegistryUnavailable):
        runtime.operating()


def test_a_console_that_started_without_a_subject_never_picks_one_up(
    paths: FactoryPaths, app_of: Any
) -> None:
    runtime = app_of(paths.root).state.console
    assert runtime.subject is None and runtime.operating() == (None, "no_actor_registered")
    register_actor(paths, "alice", Role.model_operator)
    assert runtime.operating() == (None, "no_actor_registered")  # resolved once, at the start


def test_the_start_refuses_a_bad_as_with_the_startup_error_and_never_creates_a_subject(
    paths: FactoryPaths,
) -> None:
    register_actor(paths, "alice", Role.reviewer)
    register_actor(paths, "claude", Role.agent)
    for who, code in (("claude", "subject_not_human"), ("ghost", "subject_unknown")):
        with pytest.raises(ConsoleStartupError) as info:
            create_app(paths.root, operate_as=who)
        assert info.value.code == code and "fct_" not in str(info.value)


# ----------------------------------------------------------------------------- what the policy is asked


def test_the_policy_is_asked_with_the_subjects_registered_role_and_its_table_is_untouched(
    paths: FactoryPaths, app_of: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    register_actor(paths, "olga", Role.model_operator)
    before = hashlib.sha256((paths.root / "contracts/policy/operations.yaml").read_bytes()).hexdigest()
    runtime = app_of(paths.root).state.console
    asked: list[Any] = []
    real = act.decide

    def spy(req: Any, ctx: Any) -> Any:
        asked.append((req, ctx))
        return real(req, ctx)

    monkeypatch.setattr(act, "decide", spy)
    acts = act.ConsoleActions(runtime, now=lambda: NOW)
    result = acts.stop(
        runtime.subject, act.StopRequest(request_id="y20-unit-stop-0001", reason="maintenance")
    )
    assert result.outcome == "done"
    [(req, ctx)] = asked
    assert req.operation == Operation.stop.value and req.actor.actor_id == "olga"
    assert req.actor.role is Role.model_operator  # the REGISTERED role, never one a client sent
    assert req.actor.token == runtime.subject.claim_token
    assert (
        dict(ctx.token_hashes) == runtime.subject.hashes
    )  # the one-entry table: nobody else is authenticated
    assert req.evidence == {"reason": "maintenance"}
    assert ctx.policy.operations[Operation.stop].roles  # the real table, as loaded from the project's file
    after = hashlib.sha256((paths.root / "contracts/policy/operations.yaml").read_bytes()).hexdigest()
    assert before == after  # the console reads the policy; it never writes it


def test_the_policy_decides_the_role_not_the_console(paths: FactoryPaths, app_of: Any) -> None:
    """The same operation is allowed for the roles the policy lists and denied for the others, with the
    policy's own reasons: the console adds neither a role nor an exception."""
    for actor, role in (
        ("olga", Role.model_operator),
        ("rita", Role.reviewer),
        ("olivia", Role.business_owner),
    ):
        register_actor(paths, actor, role)
    runtime = app_of(paths.root).state.console
    acts = act.ConsoleActions(runtime, now=lambda: NOW)

    def subject(actor: str, role: Role) -> Subject:
        h = load_token_hashes(paths)[actor][0]
        return Subject(actor, role, h, secrets.token_urlsafe(32))

    ok = acts.stop(
        subject("olga", Role.model_operator), act.StopRequest(request_id="y20-unit-p-0001", reason="why not")
    )
    assert ok.outcome == "done"
    for actor, role in (("rita", Role.reviewer), ("olivia", Role.business_owner)):
        with pytest.raises(ConsoleError) as info:
            acts.stop(
                subject(actor, role), act.StopRequest(request_id=f"y20-unit-p-{actor}", reason="why not")
            )
        assert (info.value.status, info.value.code) == (403, "policy_denied")
        assert any(f"role {role.value} may not stop" in r for r in info.value.reasons)


# ----------------------------------------------------------------------------- nothing carries a token


def request_models() -> list[type]:
    return [m for m in vars(act).values() if isinstance(m, type) and issubclass(m, act.ActionRequest)]


def test_no_request_model_can_carry_a_token_or_name_an_actor() -> None:
    models = request_models()
    assert {m.__name__ for m in models} >= {
        "StopRequest",
        "ResumeRequest",
        "CancelJobRequest",
        "CancelWorkflowRequest",
        "ReviewDecideRequest",
    }
    for model in models:
        assert model.model_config["extra"] == "forbid", model.__name__
        names = set(model.model_fields)
        assert not names & {"token", "password", "secret", "actor", "actor_id", "role", "as"}, model.__name__
    for extra in ("token", "actor_id", "role", "authorization"):
        with pytest.raises(Exception, match=r"extra_forbidden|Extra inputs"):
            act.StopRequest.model_validate({"request_id": "y20-unit-0001", "reason": "why not", extra: "x"})


def test_the_permit_operations_are_gone_from_the_action_code() -> None:
    assert set(act.OPERATIONS) == {"stop", "resume", "cancel_job", "cancel_workflow", "review_decide"}
    public = {n for n in dir(act) if not n.startswith("_")}
    assert not {n for n in public if "permit" in n.lower() or "Permit" in n}, public
    assert not hasattr(act.ConsoleActions, "permit_issue") and not hasattr(
        act.ConsoleActions, "permit_revoke"
    )
    assert not hasattr(act.ConsoleActions, "permit_preview")
    assert not hasattr(act.ConsoleActions, "_desk") and not hasattr(act.ConsoleActions, "_may_present")


def test_the_session_machinery_is_gone_from_the_auth_code() -> None:
    for name in (
        "Session",
        "SessionStore",
        "LoginThrottle",
        "anonymous_viewer",
        "ANONYMOUS_ACTOR_ID",
        "cookie_name",
    ):
        assert not hasattr(auth, name), name
    runtime = auth.ConsoleRuntime(None, audit=None, clock=lambda: 0.0, port=8300)
    for name in ("sessions", "throttle", "identify", "still_registered", "require_login", "cookie_name"):
        assert not hasattr(runtime, name), name
    assert runtime.csrf_cookie_name == "fct_csrf_8300"
    # one CSRF value per runtime (per start), random, URL-safe and long enough to be unguessable
    other = auth.ConsoleRuntime(None, audit=None, clock=lambda: 0.0, port=8300)
    assert runtime.csrf != other.csrf and len(runtime.csrf) >= 43
    assert all(c.isalnum() or c in "-_" for c in runtime.csrf)


# ----------------------------------------------------------------------------- the claim never leaves the
# process


def test_the_claim_reaches_no_audit_row_log_answer_or_event(
    paths: FactoryPaths, app_of: Any, caplog: pytest.LogCaptureFixture
) -> None:
    token = register_actor(paths, "olga", Role.model_operator)
    runtime = app_of(paths.root).state.console
    subject = runtime.subject
    caplog.set_level(logging.DEBUG)
    acts = act.ConsoleActions(runtime, now=lambda: NOW)
    outputs = [
        repr(acts.stop(subject, act.StopRequest(request_id="y20-unit-c-0001", reason="check the claim"))),
        repr(acts.resume(subject, act.ResumeRequest(request_id="y20-unit-c-0002", reason="check it again"))),
        repr(subject),
        str(runtime.subject),
    ]
    conn = connect(paths.control_db)
    try:
        dump = json.dumps([dict(r) for r in conn.execute("SELECT * FROM approval_audit")])
        events = json.dumps([dict(r) for r in conn.execute("SELECT * FROM events")])
    finally:
        conn.close()
    text = "\n".join([dump, events, caplog.text, *outputs])
    assert subject.claim_token not in text and token not in text and subject.registered_sha256 not in text


# ----------------------------------------------------------------------------- review follow-ups (A, C, D, F)


def test_a_path_with_a_space_or_one_component_is_scrubbed_whole() -> None:
    """`/Users/john doe/x` used to become `[path] doe...` (the rest after the space leaked) and `/Users` alone
    was not scrubbed. The known roots of a machine are scrubbed with whatever follows them in the line."""
    cases = {
        "cannot open /Users/john doe/x.csv": "john",
        "cannot open /Users/john doe/My Documents/x.csv now": "Documents",
        "no such directory: /Users": "/Users",
        "gone: /home/x": "/home",
        "in /home/alice smith/proj": "smith",
        "see ~/proj/x/y": "proj",
        "at /private/var/folders/x4/T/pytest-1/proj/.factory": "folders",
        "file:///etc/passwd": "passwd",
        "C:\\Users\\me\\a.txt": "me\\a",
        "(/tmp/my dir/file)": "my dir",
    }
    for text, leaked in cases.items():
        out = act._scrub(text)
        assert "[path]" in out and leaked not in out, (text, out)
        assert act._clip(text) == out
    # words that are not paths stay readable
    for text in (
        "target anomaly/local differs; $.loss[0].value",
        "the user/admin split is 3/4",
        "the operation was refused",
        "role model_operator may not review items (reviewer only)",
    ):
        assert act._scrub(text) == text, text
    from mlops_factory.console.security import safe_text

    assert safe_text("/api/operations/x\n\x1b[31m/Users/john doe", 80).count("john") == 0
    assert set(safe_text("a b\n\x00;'\"<>$`\\z/ok-1_2.3", 80)) <= set(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/_.-[]"
    )
    assert len(safe_text("x" * 500, 80)) == 80


def test_the_subject_says_whether_the_start_chose_it_or_it_was_named() -> None:
    actors = registry(alice=Role.reviewer, olga=Role.model_operator)
    chosen, _ = resolve_subject(actors, "olga")
    assert chosen is not None and chosen.auto_selected is False
    only, _ = resolve_subject(registry(alice=Role.reviewer, claude=Role.agent), None)
    assert only is not None and only.auto_selected is True
    named_only, _ = resolve_subject(registry(alice=Role.reviewer), "alice")
    assert named_only is not None and named_only.auto_selected is False  # naming it pins it, even if alone


def test_me_and_the_startup_line_show_an_auto_selected_subject_and_how_to_pin_it(
    paths: FactoryPaths, app_of: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import socket

    import uvicorn
    from starlette.testclient import TestClient
    from typer.testing import CliRunner

    from mlops_factory.console.cli import console_app

    register_actor(paths, "olga", Role.model_operator)
    register_actor(paths, "claude", Role.agent)
    for operate_as, auto in ((None, True), ("olga", False)):
        app = app_of(paths.root, operate_as=operate_as)
        with TestClient(app, base_url="http://127.0.0.1:8300") as c:
            me = c.get("/api/me").json()
        assert me["can_operate"] is True and me["actor_id"] == "olga" and me["auto_selected"] is auto

    class _Server:
        def __init__(self, config: Any) -> None:
            pass

        def run(self, sockets: Any = None) -> None:
            return None

    monkeypatch.setattr(uvicorn, "Server", _Server)
    monkeypatch.setattr(uvicorn, "Config", lambda *a, **k: None)
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(paths.root))

    def serve(*flags: str) -> str:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
        res = CliRunner().invoke(console_app, ["serve", "--port", str(port), *flags])
        assert res.exit_code == 0, res.output
        return str(res.output)

    auto = serve()
    assert "AUTO-SELECTED" in auto and "olga (model_operator)" in auto and "--as olga" in auto
    assert "AUTO-SELECTED" not in serve("--as", "olga")  # named: nothing to warn about


def test_the_same_request_id_with_other_content_is_a_conflict_at_the_unit_level(
    paths: FactoryPaths, app_of: Any
) -> None:
    register_actor(paths, "olga", Role.model_operator)
    runtime = app_of(paths.root).state.console
    acts = act.ConsoleActions(runtime, now=lambda: NOW)
    first = acts.stop(
        runtime.subject, act.StopRequest(request_id="y20-unit-idem-0001", reason="the first reason")
    )
    assert first.outcome == "done"
    with pytest.raises(ConsoleError) as info:
        acts.stop(runtime.subject, act.StopRequest(request_id="y20-unit-idem-0001", reason="another reason"))
    assert (info.value.status, info.value.code) == (409, "idempotency_conflict")
    again = acts.stop(
        runtime.subject, act.StopRequest(request_id="y20-unit-idem-0001", reason="the first reason")
    )
    assert again.outcome == "replayed"
    job = "job-0123456789abcdef"
    acts_job = act.CancelJobRequest(request_id="y20-unit-idem-0002", reason="why not", job_id=job)
    with pytest.raises(ConsoleError) as unknown:
        acts.cancel_job(runtime.subject, acts_job)  # an unknown job is refused and so not remembered ...
    assert unknown.value.code == "unknown_job"
    conn = connect(paths.control_db)
    try:
        rows = [e for e in conn.execute("SELECT detail_json FROM approval_audit WHERE kind='console_action'")]
    finally:
        conn.close()
    details = [json.loads(r[0]) for r in rows]
    assert [d["outcome"] for d in details] == ["done", "refused", "replayed", "refused"]
    assert details[1]["code"] == "idempotency_conflict"
