"""G05-S1: a person's operations authenticate a person (ADR-0080).

`permit actor-add`, `resume`, the loop decisions `human-resume` and `abandon`, and `acceptance` refuse, with a
reason, every caller that cannot authenticate a human actor allowed by the approval policy; the first
registration is the only exception, needs a terminal and a confirmation, and is audited; an actor registry
that cannot be read is never "no operator"; no token is printed, logged or taken from the command line.

Everything runs on a temporary project (never this repository's `.factory`). The commands run through the
real command line (some of them in a pseudo-terminal, as a person would type them). The acceptance command
itself is checked in `tests/integration/test_acceptance_cli.py`.
"""

from __future__ import annotations

import fcntl
import getpass
import io
import json
import os
import re
import select
import shutil
import sqlite3
import subprocess
import sys
import termios
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import typer
from typer.testing import CliRunner

from mlops_factory.approval.audit import AuditTrail
from mlops_factory.approval.cli import authorize_acceptance, permit_app, resume_command
from mlops_factory.approval.tokens import (
    HumanActor,
    HumanOperation,
    OperationRefused,
    add_actor,
    authorize_human,
    check_human,
    load_token_hashes,
    read_operator_token,
    register_actor,
    registry_path,
)
from mlops_factory.contracts.base import Role
from mlops_factory.control.budget import STOP_FLAG, Budget
from mlops_factory.control.db import connect, migrate
from mlops_factory.control.ledger import Ledger
from mlops_factory.loops import dev
from mlops_factory.loops.refusals import ENV_REFUSALS, LOOP_ACTORS
from mlops_factory.loops.store import LoopError
from mlops_factory.paths import FactoryPaths
from mlops_factory.policy.decide import hash_token
from mlops_factory.report.casedriver import CaseDriver, CommandRunner

REPO = Path(__file__).resolve().parents[2]
TOKEN_ENV = "FACTORY_OPERATOR_TOKEN"
HUMANS = (
    Role.business_owner,
    Role.data_owner,
    Role.model_operator,
    Role.factory_admin,
    Role.reviewer,
    Role.evaluation_owner,
)
CANDIDATE = "sha256:" + "a" * 64


@pytest.fixture(autouse=True)
def _a_persons_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    """No agent session marker, no token and no terminal, whatever shell runs the tests."""
    for var, _ in ENV_REFUSALS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    monkeypatch.setattr(sys, "stdin", None)  # a test never reads a real terminal


def _project(base: Path) -> FactoryPaths:
    root = base / "proj"
    (root / "contracts" / "policy").mkdir(parents=True)
    (root / "tasks").mkdir()
    (root / "pyproject.toml").write_text('[project]\nname = "p"\n\n[tool.mlops-factory]\nroot = true\n')
    shutil.copy(REPO / "contracts/policy/operations.yaml", root / "contracts/policy/operations.yaml")
    paths = FactoryPaths(root).ensure()
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    return paths


@pytest.fixture
def paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FactoryPaths:
    p = _project(tmp_path)
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(p.root))
    return p


def _people(paths: FactoryPaths) -> dict[str, str]:
    """One actor per role, an agent, a service and a human-role actor that bears a loop's name."""
    actors = {f"p-{r.value}": r for r in HUMANS}
    actors |= {"claude": Role.agent, "serving": Role.service, "ops-loop": Role.factory_admin}
    return {a: register_actor(paths, a, r) for a, r in actors.items()}


def _audit(paths: FactoryPaths) -> list[Any]:
    conn = connect(paths.control_db)
    try:
        trail = AuditTrail(conn)
        assert trail.verify() == []
        return trail.entries()
    finally:
        conn.close()


def _everything_recorded(paths: FactoryPaths) -> str:
    """The whole control ledger as text (approval audit, events, flags, jobs ...)."""
    conn = sqlite3.connect(f"file:{paths.control_db}?mode=ro", uri=True)
    try:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        return "\n".join(repr(row) for t in tables for row in conn.execute(f"SELECT * FROM {t}"))
    finally:
        conn.close()


def _assert_no_token(text: str, tokens: dict[str, str]) -> None:
    for token in tokens.values():
        assert token not in text and hash_token(token) not in text


def _stop(paths: FactoryPaths) -> None:
    with Ledger(paths.control_db) as led:
        Budget(led).set_flag(STOP_FLAG, "1", actor="operator", reason="test stop")


def _flag(paths: FactoryPaths) -> tuple[str, str]:
    conn = sqlite3.connect(f"file:{paths.control_db}?mode=ro", uri=True)
    try:
        value, by = conn.execute("SELECT value, set_by FROM flags WHERE name=?", (STOP_FLAG,)).fetchone()
        return str(value), str(by)
    finally:
        conn.close()


# ------------------------------------------------------------------------------- who may do what

BAD_CALLERS = (
    # (what the caller offers, reason code)
    ("nothing", "unauthenticated"),
    ("fct_" + "0" * 43, "unauthenticated"),
    ("claude", "self_approval"),
    ("serving", "self_approval"),
    ("ops-loop", "self_approval"),
)


@pytest.mark.parametrize("operation", list(HumanOperation))
def test_every_operation_refuses_what_is_not_an_authenticated_person(
    paths: FactoryPaths, operation: HumanOperation
) -> None:
    tokens = _people(paths)
    for offered, code in BAD_CALLERS:
        token = None if offered == "nothing" else tokens.get(offered, offered)
        with pytest.raises(OperationRefused) as refused:
            authorize_human(paths, operation, token, subject="subject-1")
        assert (refused.value.code, refused.value.exit_code) == (code, 1), offered
        _assert_no_token(str(refused.value), tokens)
        last = _audit(paths)[-1]
        assert (last.kind, last.outcome, last.subject) == ("human_operation_refused", "deny", "subject-1")
        assert (last.detail["operation"], last.detail["reason_code"]) == (operation.value, code)
        # a refusal names the identified actor, and nobody when nobody was identified
        assert last.actor_id == (offered if offered in tokens else None)
    # without a terminal and without the variable there is no token to give: a usage error, not a pass
    with pytest.raises(OperationRefused) as none:
        authorize_human(paths, operation, lambda: read_operator_token({}))
    assert (none.value.code, none.value.exit_code) == ("token_unavailable", 64)
    assert not [e for e in _audit(paths) if e.outcome == "allow"]
    _assert_no_token(_everything_recorded(paths), tokens)


@pytest.mark.parametrize(
    ("operation", "allowed"),
    [
        # the approval policy names no role for these: any registered human actor
        (HumanOperation.actor_add, HUMANS),
        (HumanOperation.resume, HUMANS),
        (HumanOperation.loop_resume, HUMANS),
        (HumanOperation.loop_abandon, HUMANS),
        # acceptance is the policy's `evaluate`: its human roles
        (HumanOperation.acceptance, (Role.model_operator, Role.evaluation_owner)),
    ],
)
def test_the_allowed_human_roles_per_operation(
    paths: FactoryPaths, operation: HumanOperation, allowed: tuple[Role, ...]
) -> None:
    tokens = _people(paths)
    for role in HUMANS:
        actor = f"p-{role.value}"
        if role in allowed:
            who = authorize_human(paths, operation, tokens[actor])
            assert (who.actor_id, who.role) == (actor, role)
            last = _audit(paths)[-1]
            assert (last.kind, last.outcome, last.actor_id, last.actor_role) == (
                "human_operation_authorized",
                "allow",
                actor,
                role.value,
            )
        else:
            with pytest.raises(OperationRefused) as refused:
                authorize_human(paths, operation, tokens[actor])
            assert refused.value.code == "role_not_allowed", role
            assert "approval policy" in refused.value.message


def test_a_self_declared_label_cannot_differ_from_the_authenticated_actor(paths: FactoryPaths) -> None:
    tokens = _people(paths)
    alice = tokens["p-model_operator"]
    pasted = tokens["p-factory_admin"]  # a token pasted into the label by mistake
    for claim, code in (
        ({"claimed_actor": "somebody-else"}, "actor_mismatch"),
        ({"claimed_actor": pasted}, "actor_mismatch"),
        ({"claimed_actor": "agent"}, "actor_mismatch"),
        ({"claimed_role": "factory_admin"}, "role_mismatch"),
    ):
        with pytest.raises(OperationRefused) as refused:
            authorize_human(paths, HumanOperation.acceptance, alice, **claim)
        assert refused.value.code == code
        assert pasted not in str(refused.value)
    who = authorize_human(
        paths,
        HumanOperation.acceptance,
        alice,
        claimed_actor="p-model_operator",
        claimed_role="model_operator",
    )
    assert who.actor_id == "p-model_operator"
    _assert_no_token(_everything_recorded(paths), tokens)


def test_without_a_readable_policy_a_role_restricted_operation_is_refused(paths: FactoryPaths) -> None:
    token = register_actor(paths, "alice", Role.model_operator)
    (paths.root / "contracts/policy/operations.yaml").unlink()
    with pytest.raises(OperationRefused) as refused:
        authorize_human(paths, HumanOperation.acceptance, token)
    assert refused.value.code == "policy_unavailable"


def test_nothing_is_allowed_when_the_audit_cannot_be_written(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = register_actor(paths, "alice", Role.model_operator)

    def broken(*args: Any, **kwargs: Any) -> None:
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(AuditTrail, "append", broken)
    with pytest.raises(OperationRefused) as refused:
        authorize_human(paths, HumanOperation.resume, token)
    assert refused.value.code == "audit_unavailable"
    with pytest.raises(OperationRefused) as add:
        add_actor(paths, "bob", Role.reviewer, token=token, confirm=lambda bootstrap: True)
    assert add.value.code == "audit_unavailable" and set(load_token_hashes(paths)) == {"alice"}


# ------------------------------------------------------------------------------- resume and acceptance


def test_resume_clears_the_kill_switch_only_for_an_authenticated_person(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tokens = _people(paths)
    _stop(paths)
    for offered in (None, "claude", "serving", "ops-loop"):
        if offered is None:
            monkeypatch.delenv(TOKEN_ENV, raising=False)
        else:
            monkeypatch.setenv(TOKEN_ENV, tokens[offered])
        with pytest.raises(typer.Exit) as exit_:
            resume_command(paths, actor=None, reason="looked")
        assert exit_.value.exit_code == (64 if offered is None else 1), offered
        assert _flag(paths) == ("1", "operator"), offered
    monkeypatch.setenv(TOKEN_ENV, tokens["p-reviewer"])
    with pytest.raises(typer.Exit):  # the label cannot name somebody else
        resume_command(paths, actor="p-factory_admin", reason="looked")
    monkeypatch.setenv(TOKEN_ENV, tokens["p-reviewer"])
    with pytest.raises(typer.Exit):  # a token pasted into the reason is neither accepted nor recorded
        resume_command(paths, actor=None, reason=f"token {tokens['p-factory_admin']}")
    assert _flag(paths) == ("1", "operator")

    monkeypatch.setenv(TOKEN_ENV, tokens["p-reviewer"])
    resume_command(paths, actor=None, reason="the cause is fixed")
    assert _flag(paths) == ("0", "p-reviewer")  # the ledger names the authenticated actor
    with Ledger(paths.control_db) as led:
        last = led.events(STOP_FLAG)[-1]
        assert (last["actor"], last["detail"]["reason"]) == ("p-reviewer", "the cause is fixed")
    out = capsys.readouterr()
    _assert_no_token(out.out + out.err + _everything_recorded(paths), tokens)


def test_acceptance_authorization_returns_the_authenticated_actor(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokens = _people(paths)
    monkeypatch.setenv(TOKEN_ENV, tokens["p-evaluation_owner"])
    who = authorize_acceptance(paths, actor=None, candidate=CANDIDATE, request_id="req-1")
    assert who == "p-evaluation_owner"
    last = _audit(paths)[-1]
    assert (last.actor_id, last.subject, last.detail["request_id"]) == (who, CANDIDATE, "req-1")
    monkeypatch.setenv(TOKEN_ENV, tokens["p-business_owner"])
    with pytest.raises(typer.Exit) as exit_:
        authorize_acceptance(paths, actor=None, candidate=CANDIDATE, request_id="req-1")
    assert exit_.value.exit_code == 1


def _child_sees_token() -> bool:
    probe = f"import os,sys; sys.exit(0 if {TOKEN_ENV!r} in os.environ else 3)"
    return subprocess.run([sys.executable, "-c", probe], timeout=60).returncode == 0


@pytest.mark.parametrize("operation", ["resume", "acceptance", "refused"])
def test_the_token_leaves_the_environment_once_it_is_used(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    tokens = _people(paths)
    monkeypatch.setenv(TOKEN_ENV, tokens["claude" if operation == "refused" else "p-model_operator"])
    assert _child_sees_token()
    if operation == "resume":
        resume_command(paths, actor=None, reason="fixed")
    elif operation == "acceptance":
        authorize_acceptance(paths, actor=None, candidate=CANDIDATE, request_id="req-1")
    else:
        with pytest.raises(typer.Exit):
            authorize_acceptance(paths, actor=None, candidate=CANDIDATE, request_id="req-1")
    assert TOKEN_ENV not in os.environ and not _child_sees_token()


def test_the_acceptance_command_evaluates_without_the_token_in_its_environment(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real `factory acceptance`, with the evaluation replaced by a look at what it would inherit."""
    from mlops_factory.cli.main import app
    from mlops_factory.evaluation import acceptance
    from mlops_factory.evaluation.intake import EvaluationRefused

    tokens = _people(paths)
    seen: list[tuple[bool, bool, str]] = []

    def evaluation(*args: Any, actor: str, **kwargs: Any) -> Any:
        seen.append((TOKEN_ENV in os.environ, _child_sees_token(), actor))
        raise EvaluationRefused("candidate_unverified", "not a real candidate")

    monkeypatch.setattr(acceptance, "run_acceptance", evaluation)
    monkeypatch.chdir(paths.root)
    res = CliRunner().invoke(
        app,
        ["acceptance", "--candidate", CANDIDATE, "--request-id", "req-1"],
        env={TOKEN_ENV: tokens["p-model_operator"], "FACTORY_PROJECT_ROOT": str(paths.root)},
    )
    assert res.exit_code == 1, res.output
    assert seen == [(False, False, "p-model_operator")]
    _assert_no_token(res.output, tokens)


def test_a_token_is_never_read_with_echo_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """When the input cannot be hidden, the standard library would read it with echo and only warn: refused,
    before anything is read."""

    class Terminal(io.StringIO):
        def isatty(self) -> bool:
            return True

    typed = Terminal("fct_" + "4" * 43 + "\n")
    monkeypatch.setattr(sys, "stdin", typed)
    # the real fallback of `getpass` (what it does when echo cannot be turned off)
    monkeypatch.setattr(getpass, "getpass", lambda prompt="": getpass.fallback_getpass(prompt, io.StringIO()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # whatever the caller's filters are, the read is refused
        with pytest.raises(OperationRefused) as refused:
            read_operator_token({})
    assert (refused.value.code, refused.value.exit_code) == ("token_unavailable", 64)
    assert "hidden input" in refused.value.message and typed.tell() == 0  # nothing was read


def _cli(paths: FactoryPaths, *args: str, token: str | None = None) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != TOKEN_ENV}
    env["FACTORY_PROJECT_ROOT"] = str(paths.root)
    if token is not None:
        env[TOKEN_ENV] = token
    return subprocess.run(
        [sys.executable, "-m", "mlops_factory.cli.main", *args],
        cwd=paths.root,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=300,
    )


@pytest.mark.timeout(600)
def test_factory_resume_command_authenticates(paths: FactoryPaths) -> None:
    """The real `factory resume` (wired in `cli/main.py`)."""
    tokens = _people(paths)
    _stop(paths)
    bare = _cli(paths, "resume", "--reason", "q")
    assert bare.returncode == 64 and TOKEN_ENV in bare.stderr, bare.stdout + bare.stderr
    for args, offered in (
        (("resume",), "claude"),
        (("resume", "--actor", "operator"), "p-model_operator"),  # the old default label
    ):
        out = _cli(paths, *args, token=tokens[offered])
        assert out.returncode == 1, out.stdout + out.stderr
        assert json.loads(out.stderr.strip().splitlines()[-1])["reasons"]
        _assert_no_token(out.stdout + out.stderr, tokens)
    assert _flag(paths)[0] == "1"
    done = _cli(paths, "resume", "--reason", "fixed", token=tokens["p-model_operator"])
    assert done.returncode == 0, done.stdout + done.stderr
    assert "kill switch cleared" in done.stdout
    assert _flag(paths) == ("0", "p-model_operator")
    _assert_no_token(done.stdout + done.stderr + _everything_recorded(paths), tokens)


def test_the_loop_decisions_authenticate_before_they_look_at_the_loop(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`human-resume` / `abandon` on the command line (the loop's own state machine is in test_dev_loop).
    Every refusal prints its reason code."""
    tokens = _people(paths)
    shutil.copy(REPO / "tasks/G05.yaml", paths.root / "tasks/G05.yaml")
    monkeypatch.chdir(paths.root)

    def decide(argv: list[str], token: str | None) -> tuple[int, str]:
        monkeypatch.delenv(TOKEN_ENV, raising=False)
        if token is not None:
            monkeypatch.setenv(TOKEN_ENV, token)
        code = dev.main(argv)
        return code, capsys.readouterr().err

    for command in ("human-resume", "abandon"):
        argv = [command, "G05", "--reason", "decided"]
        for extra, token, exit_code, reason in (
            ([], None, 64, "token_unavailable"),
            ([], tokens["claude"], 1, "self_approval"),
            ([], tokens["serving"], 1, "self_approval"),
            ([], "fct_" + "1" * 43, 1, "unauthenticated"),
            (["--actor", "p-factory_admin"], tokens["p-reviewer"], 1, "actor_mismatch"),
            (["--role", "factory_admin"], tokens["p-reviewer"], 1, "role_mismatch"),
        ):
            code, err = decide([*argv, *extra], token)
            assert code == exit_code and f"refused ({reason}): " in err, (command, reason, err)
        monkeypatch.setenv("CLAUDECODE", "1")
        code, err = decide(argv, tokens["p-reviewer"])
        assert code == 1 and "refused (inside_agent_session): " in err
        monkeypatch.delenv("CLAUDECODE")
        # authenticated: only now is the loop looked at (there is none); the token is gone from the process
        code, err = decide(argv, tokens["p-reviewer"])
        assert code == 1 and "waiting for a human" in err
        assert TOKEN_ENV not in os.environ
    _assert_no_token(_everything_recorded(paths), tokens)
    allowed = [e for e in _audit(paths) if e.outcome == "allow"]
    assert {(e.actor_id, e.detail["operation"], e.subject) for e in allowed} == {
        ("p-reviewer", "loop_human_resume", "G05"),
        ("p-reviewer", "loop_abandon", "G05"),
    }


def test_a_token_in_the_reason_of_a_loop_decision_is_refused_and_never_recorded(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tokens = _people(paths)
    shutil.copy(REPO / "tasks/G05.yaml", paths.root / "tasks/G05.yaml")
    monkeypatch.chdir(paths.root)
    reason = f"resume with {tokens['p-factory_admin']} please"
    for command, decide in (("human-resume", dev.human_resume), ("abandon", dev.abandon)):
        monkeypatch.setenv(TOKEN_ENV, tokens["p-reviewer"])
        assert dev.main([command, "G05", "--reason", reason]) == 1
        out = capsys.readouterr()
        assert "refused (reason_refused): " in out.err
        _assert_no_token(out.out + out.err, tokens)
        with pytest.raises(LoopError, match="reason_refused") as refused:
            decide(paths.root, "G05", token=tokens["p-reviewer"], reason=reason)
        _assert_no_token(str(refused.value), tokens)
    assert not [e for e in _audit(paths) if e.outcome == "allow"]
    _assert_no_token(_everything_recorded(paths), tokens)


def test_the_loop_command_line_never_repeats_a_pasted_token(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    token = register_actor(paths, "alice", Role.reviewer)
    monkeypatch.chdir(paths.root)
    reason = ["--reason", "decided"]
    pasted = (
        [token, "--reason", "decided"],  # as the command
        ["run", token],  # as the task
        ["status", token],
        ["abandon", token, *reason],
        ["human-resume", token, *reason],
        ["abandon", "G05", *reason, "--role", token],
        ["human-resume", "G05", *reason, f"--role={token}"],
        ["abandon", "G05", *reason, "--token", token],  # an option that does not exist
        ["abandon", "G05", *reason, token],  # an argument too many
    )
    for argv in pasted:
        try:
            code: Any = dev.main(argv)
        except SystemExit as exc:  # argparse
            code = exc.code
        out = capsys.readouterr()
        assert code not in (0, None), argv
        assert token not in out.out + out.err and "fct_" not in out.out + out.err, (argv, out.err)
    with pytest.raises(SystemExit):
        dev.main(["abandon", "G05", *reason, "--role", "owner"])
    assert "not a role" in capsys.readouterr().err


def test_no_command_takes_a_token_as_an_argument() -> None:
    from typer.main import get_command

    from mlops_factory.cli.main import app

    root = get_command(app)
    commands = {
        "resume": root.commands["resume"],  # type: ignore[attr-defined]
        "acceptance": root.commands["acceptance"],  # type: ignore[attr-defined]
        "actor-add": root.commands["permit"].commands["actor-add"],  # type: ignore[attr-defined]
    }
    for name, command in commands.items():
        names = {p.name for p in command.params}
        assert not [n for n in names if "token" in str(n)], name
    sub = dev._parser()._subparsers._group_actions[0].choices  # type: ignore[union-attr,index]
    for name in ("human-resume", "abandon"):
        options = [o for a in sub[name]._actions for o in a.option_strings]  # type: ignore[index]
        assert options and not [o for o in options if "token" in o], name
    # the labels are no longer demanded: the token says who decides
    for name in ("resume", "acceptance"):
        (actor,) = [p for p in commands[name].params if p.name == "actor"]
        assert actor.default is None and not actor.required, name


# ------------------------------------------------------------------------------- actor-add


def test_actor_add_needs_a_person_once_anybody_is_registered(paths: FactoryPaths) -> None:
    tokens = _people(paths)
    before = registry_path(paths).read_bytes()
    asked: list[bool] = []

    def confirm(bootstrap: bool) -> bool:
        asked.append(bootstrap)
        return True

    for offered, code in BAD_CALLERS:
        token = None if offered == "nothing" else tokens.get(offered, offered)
        with pytest.raises(OperationRefused) as refused:
            add_actor(paths, "mallory", Role.model_operator, token=token, confirm=confirm)
        assert refused.value.code == code
    assert asked == [] and registry_path(paths).read_bytes() == before

    new = add_actor(paths, "bob", Role.model_operator, token=tokens["p-data_owner"], confirm=confirm)
    assert asked == [False]
    assert load_token_hashes(paths)["bob"] == (hash_token(new), Role.model_operator)
    intent, done = _audit(paths)[-2:]
    assert (intent.kind, done.kind) == ("actor_registration_intent", "actor_registered")
    assert (done.actor_id, done.actor_role, done.subject) == ("p-data_owner", "data_owner", "bob")
    assert done.detail == {
        "target_role": "model_operator",
        "bootstrap": False,
        "rotated": False,
        "previous_role": None,
    }
    # a rotation is recorded as one
    add_actor(paths, "bob", Role.reviewer, token=new, confirm=confirm)
    last = _audit(paths)[-1]
    assert (last.actor_id, last.detail["rotated"], last.detail["previous_role"]) == (
        "bob",
        True,
        "model_operator",
    )
    # not confirmed: nothing changes
    held = registry_path(paths).read_bytes()
    with pytest.raises(OperationRefused) as no:
        add_actor(paths, "carol", Role.reviewer, token=tokens["p-reviewer"], confirm=lambda b: False)
    assert no.value.code == "not_confirmed" and registry_path(paths).read_bytes() == held
    _assert_no_token(_everything_recorded(paths), {**tokens, "bob": new})


def test_the_registry_never_loses_its_last_person(paths: FactoryPaths) -> None:
    alice = register_actor(paths, "alice", Role.model_operator)
    register_actor(paths, "claude", Role.agent)
    with pytest.raises(OperationRefused) as refused:
        add_actor(paths, "alice", Role.agent, token=alice, confirm=lambda b: True)
    assert refused.value.code == "no_person_left"
    assert load_token_hashes(paths)["alice"] == (hash_token(alice), Role.model_operator)


def test_two_people_demoting_themselves_at_once_leave_one_person(paths: FactoryPaths) -> None:
    alice = register_actor(paths, "alice", Role.model_operator)
    register_actor(paths, "bob", Role.model_operator)

    def bob_demotes_himself_meanwhile(bootstrap: bool) -> bool:
        register_actor(paths, "bob", Role.agent)  # what his command writes while alice is asked
        return True

    with pytest.raises(OperationRefused) as refused:
        add_actor(paths, "alice", Role.agent, token=alice, confirm=bob_demotes_himself_meanwhile)
    assert refused.value.code == "no_person_left"
    assert load_token_hashes(paths)["alice"] == (hash_token(alice), Role.model_operator)
    assert _audit(paths)[-1].detail["reason_code"] == "no_person_left"


@pytest.mark.parametrize("change", ["rotated", "demoted", "removed"])
def test_the_callers_record_must_not_change_while_they_are_asked(paths: FactoryPaths, change: str) -> None:
    alice = register_actor(paths, "alice", Role.model_operator)
    register_actor(paths, "bob", Role.reviewer)

    def meanwhile(bootstrap: bool) -> bool:
        if change == "removed":
            reg = registry_path(paths)
            body = json.loads(reg.read_text())
            del body["actors"]["alice"]
            reg.write_text(json.dumps(body))
        else:
            register_actor(paths, "alice", Role.agent if change == "demoted" else Role.model_operator)
        return True

    with pytest.raises(OperationRefused) as refused:
        add_actor(paths, "carol", Role.reviewer, token=alice, confirm=meanwhile)
    assert refused.value.code == "registry_changed" and "carol" not in load_token_hashes(paths)
    assert not [e for e in _audit(paths) if e.kind.startswith("actor_regist")]


def test_the_record_of_a_registration_is_what_the_registry_held_when_it_was_written(
    paths: FactoryPaths,
) -> None:
    alice = register_actor(paths, "alice", Role.model_operator)

    def somebody_registers_carol_meanwhile(bootstrap: bool) -> bool:
        register_actor(paths, "carol", Role.agent)
        return True

    add_actor(paths, "carol", Role.reviewer, token=alice, confirm=somebody_registers_carol_meanwhile)
    done = _audit(paths)[-1]
    assert (done.detail["rotated"], done.detail["previous_role"]) == (True, "agent")


@pytest.mark.parametrize("name", [*LOOP_ACTORS, " dev-loop "])
def test_a_loops_name_is_never_registered_as_a_person(paths: FactoryPaths, name: str) -> None:
    def never(bootstrap: bool) -> bool:
        raise AssertionError("refused before any question")

    with pytest.raises(OperationRefused) as first:  # not even as the first registration
        add_actor(paths, name, Role.model_operator, token=None, confirm=never)
    assert first.value.code == "loop_actor_name" and not registry_path(paths).exists()
    alice = register_actor(paths, "alice", Role.model_operator)
    for role in HUMANS:
        with pytest.raises(OperationRefused) as refused:
            add_actor(paths, name, role, token=alice, confirm=never)
        assert refused.value.code == "loop_actor_name"
    assert set(load_token_hashes(paths)) == {"alice"}
    # a loop's own principal is an agent or a service: allowed
    add_actor(paths, name.strip(), Role.agent, token=alice, confirm=lambda b: True)
    assert load_token_hashes(paths)[name.strip()][1] == Role.agent


def test_an_actor_with_a_loops_name_does_not_count_as_a_person(paths: FactoryPaths) -> None:
    alice = register_actor(paths, "alice", Role.model_operator)
    register_actor(paths, "dev-loop", Role.factory_admin)  # an older registry: it can never authenticate
    with pytest.raises(OperationRefused) as refused:
        add_actor(paths, "alice", Role.service, token=alice, confirm=lambda b: True)
    assert refused.value.code == "no_person_left"
    assert load_token_hashes(paths)["alice"][1] == Role.model_operator


@pytest.mark.parametrize("bootstrap", [True, False])
def test_the_new_token_is_not_lost_when_the_final_audit_entry_fails(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch, bootstrap: bool
) -> None:
    alice = None if bootstrap else register_actor(paths, "alice", Role.model_operator)
    real = AuditTrail.append

    def fails_at_the_end(self: AuditTrail, kind: str, **kwargs: Any) -> Any:
        if kind == "actor_registered":
            raise sqlite3.OperationalError("disk I/O error")
        return real(self, kind, **kwargs)

    monkeypatch.setattr(AuditTrail, "append", fails_at_the_end)
    warned: list[str] = []
    token = add_actor(paths, "bob", Role.reviewer, token=alice, confirm=lambda b: True, warn=warned.append)
    assert load_token_hashes(paths)["bob"] == (hash_token(token), Role.reviewer)  # usable
    assert check_human(paths, HumanOperation.resume, token) == HumanActor("bob", Role.reviewer)
    (warning,) = warned
    assert "actor_registration_intent" in warning and token not in warning
    last = _audit(paths)[-1]
    assert (last.kind, last.subject) == ("actor_registration_intent", "bob")


def test_the_first_registration_is_a_confirmed_and_audited_person(paths: FactoryPaths) -> None:
    def token_must_not_be_asked() -> str:
        raise AssertionError("nobody is registered: there is no token to ask for")

    for role in (Role.agent, Role.service):
        with pytest.raises(OperationRefused) as refused:
            add_actor(paths, "bot", role, token=token_must_not_be_asked, confirm=lambda b: True)
        assert refused.value.code == "bootstrap_needs_a_person"
    with pytest.raises(OperationRefused) as refused:
        add_actor(paths, "alice", Role.model_operator, token=None, confirm=lambda b: False)
    assert refused.value.code == "not_confirmed" and not registry_path(paths).exists()

    asked: list[bool] = []
    token = add_actor(
        paths,
        "alice",
        Role.model_operator,
        token=token_must_not_be_asked,
        confirm=lambda b: asked.append(b) is None,
    )
    assert asked == [True]
    intent, done = _audit(paths)[-2:]
    assert (intent.kind, done.kind) == ("actor_registration_intent", "actor_registered")
    assert (done.actor_id, done.subject, done.detail["bootstrap"]) == (None, "alice", True)
    _assert_no_token(_everything_recorded(paths), {"alice": token})
    # it was the only time: the next registration needs a person's token
    with pytest.raises(OperationRefused) as again:
        add_actor(paths, "mallory", Role.model_operator, token=None, confirm=lambda b: True)
    assert again.value.code == "unauthenticated" and set(load_token_hashes(paths)) == {"alice"}


def test_a_registration_made_meanwhile_closes_the_first_registration(paths: FactoryPaths) -> None:
    def confirm_while_someone_else_registers(bootstrap: bool) -> bool:
        register_actor(paths, "first", Role.reviewer)
        return True

    with pytest.raises(OperationRefused) as refused:
        add_actor(
            paths, "second", Role.model_operator, token=None, confirm=confirm_while_someone_else_registers
        )
    assert refused.value.code == "registry_changed" and set(load_token_hashes(paths)) == {"first"}


def _corrupt(reg: Path, how: str) -> None:
    good = reg.read_text()
    if how == "not_json":
        reg.write_text("{ not json")
    elif how == "truncated":
        reg.write_text("")
    elif how == "other_shape":
        reg.write_text('{"actors": []}')
    elif how == "no_actors_key":
        reg.write_text("{}")
    elif how == "bad_role":
        reg.write_text(good.replace('"model_operator"', '"root"'))
    elif how == "bad_hash":
        reg.write_text('{"actors": {"a": {"role": "reviewer", "sha256": 3}}}')
    elif how == "group_readable":
        os.chmod(reg, 0o640)
    elif how == "unreadable":
        os.chmod(reg, 0o000)
    elif how == "directory":
        reg.unlink()
        reg.mkdir()
    elif how == "link_to_nothing":
        reg.unlink()
        reg.symlink_to(reg.parent / "gone.json")
    elif how == "directory_link_to_nothing":
        shutil.rmtree(reg.parent)
        reg.parent.symlink_to(reg.parent.parent / "gone")
    elif how == "directory_is_a_file":
        shutil.rmtree(reg.parent)
        reg.parent.write_text("x")


@pytest.mark.parametrize(
    "how",
    [
        "not_json",
        "truncated",
        "other_shape",
        "no_actors_key",
        "bad_role",
        "bad_hash",
        "group_readable",
        "unreadable",
        "directory",
        "link_to_nothing",
        "directory_link_to_nothing",
        "directory_is_a_file",
    ],
)
def test_a_registry_that_cannot_be_trusted_is_not_no_operator(paths: FactoryPaths, how: str) -> None:
    token = register_actor(paths, "alice", Role.model_operator)
    reg = registry_path(paths)
    _corrupt(reg, how)

    def state() -> tuple[Any, ...]:
        if reg.is_symlink() or reg.parent.is_symlink():
            return ("link", reg.is_symlink(), reg.parent.is_symlink(), reg.exists())
        if reg.is_file():
            mode = reg.stat().st_mode
            return ("file", mode, reg.read_bytes() if mode & 0o400 else b"")
        return ("other", reg.is_dir(), reg.parent.is_file())

    before = state()
    for attempt in (
        lambda: add_actor(paths, "mallory", Role.model_operator, token=None, confirm=lambda b: True),
        lambda: add_actor(paths, "mallory", Role.model_operator, token=token, confirm=lambda b: True),
        lambda: authorize_human(paths, HumanOperation.resume, token),
        lambda: register_actor(paths, "mallory", Role.model_operator),
    ):
        with pytest.raises(OperationRefused) as refused:
            attempt()
        assert refused.value.code == "actor_registry_unreadable", how
    assert state() == before  # never repaired, replaced or overwritten
    assert not [e for e in _audit(paths) if e.outcome == "allow"]


# --- the real command in a pseudo-terminal, as a person types it


def _in_terminal(
    paths: FactoryPaths,
    args: list[str],
    answers: list[tuple[str, str]],
    env: dict[str, str] | None = None,
    controlling: bool = True,
) -> tuple[int, str]:
    """Run `factory <args>` with a pseudo-terminal as its controlling terminal; for each (prompt, answer),
    wait for the prompt and type the answer. Returns the exit code and everything the terminal showed."""
    main_fd, term_fd = os.openpty()

    def take_terminal() -> None:  # the hidden prompt reads the controlling terminal
        fcntl.ioctl(0, termios.TIOCSCTTY, 0)

    base = {k: v for k, v in os.environ.items() if k != TOKEN_ENV}
    proc = subprocess.Popen(
        [sys.executable, "-m", "mlops_factory.cli.main", *args],
        cwd=paths.root,
        env={**base, "FACTORY_PROJECT_ROOT": str(paths.root), **(env or {})},
        stdin=term_fd,
        stdout=term_fd,
        stderr=term_fd,
        start_new_session=True,
        preexec_fn=take_terminal if controlling else None,
    )
    os.close(term_fd)
    shown = b""
    pending = list(answers)
    seen = 0
    deadline = time.monotonic() + 240
    try:
        while time.monotonic() < deadline:
            ready, _, _ = select.select([main_fd], [], [], 0.2)
            if ready:
                try:
                    chunk = os.read(main_fd, 4096)
                except OSError:
                    chunk = b""
                if not chunk:
                    break
                shown += chunk
            elif proc.poll() is not None:
                break
            if pending and (at := shown.find(pending[0][0].encode(), seen)) >= 0:
                seen = at + len(pending[0][0])
                time.sleep(0.3)  # let the prompt switch echo off before typing
                os.write(main_fd, pending.pop(0)[1].encode() + b"\n")
        code = proc.wait(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=60)
        os.close(main_fd)
    return code, shown.decode(errors="replace")


def _shown_token(text: str) -> str:
    (token,) = re.findall(r"fct_[A-Za-z0-9_\-]{40,}", text)
    return str(token)


@pytest.mark.timeout(900)
def test_actor_add_in_a_terminal(paths: FactoryPaths) -> None:
    add = ["permit", "actor-add", "--actor-id"]
    # the first registration: a confirmation, no token; declining creates nothing
    for answer in ("n", "", "\x04"):  # no, the default, the end of the input
        code, text = _in_terminal(paths, [*add, "alice", "--role", "model_operator"], [("[y/N]", answer)])
        assert code == 1 and "not_confirmed" in text and not registry_path(paths).exists(), (answer, text)
        declined = _audit(paths)[-1]
        assert (declined.kind, declined.outcome, declined.subject) == (
            "human_operation_refused",
            "deny",
            "alice",
        )
        assert declined.detail["reason_code"] == "not_confirmed"
    pasted = "fct_" + "6" * 43
    code, text = _in_terminal(paths, [*add, "alice", "--role", pasted], [])
    assert code == 64 and "unknown role" in text and pasted not in text, text
    code, text = _in_terminal(paths, [*add, "alice", "--role", "model_operator"], [("[y/N]", "y")])
    assert code == 0 and "first registration" in text and "operator token:" not in text, text
    alice = _shown_token(text)
    assert load_token_hashes(paths)["alice"] == (hash_token(alice), Role.model_operator)
    done = _audit(paths)[-1]
    assert (done.kind, done.actor_id, done.detail["bootstrap"]) == ("actor_registered", None, True)

    # the second one asks for a person's token first; a wrong one ends it before any confirmation
    code, text = _in_terminal(
        paths, [*add, "bob", "--role", "reviewer"], [("operator token:", "fct_" + "2" * 43)]
    )
    assert code == 1 and "unauthenticated" in text and "[y/N]" not in text, text
    assert set(load_token_hashes(paths)) == {"alice"}
    code, text = _in_terminal(
        paths, [*add, "bob", "--role", "reviewer"], [("operator token:", alice), ("[y/N]", "y")]
    )
    assert code == 0 and "first registration" not in text, text
    assert alice not in text  # typed with hidden input: never on the screen
    bob = _shown_token(text)
    assert load_token_hashes(paths)["bob"] == (hash_token(bob), Role.reviewer)
    assert _audit(paths)[-1].actor_id == "alice"

    code, text = _in_terminal(
        paths, [*add, "carol", "--role", "reviewer"], [("operator token:", alice), ("[y/N]", "n")]
    )
    assert code == 1 and "not_confirmed" in text and _audit(paths)[-1].actor_id == "alice", text

    # a terminal that is not the controlling one: the input is still hidden, never echoed
    code, text = _in_terminal(
        paths,
        [*add, "carol", "--role", "reviewer"],
        [("operator token:", alice), ("[y/N]", "n")],
        controlling=False,
    )
    assert code == 1 and "not_confirmed" in text and alice not in text, text

    # inside an agent session even a person's terminal and token are refused, before any prompt
    for var, value in ENV_REFUSALS:
        code, text = _in_terminal(
            paths, [*add, "mallory", "--role", "model_operator"], [], env={var: value, TOKEN_ENV: alice}
        )
        assert code == 1 and "inside_agent_session" in text and var in text, (var, text)
        assert "[y/N]" not in text and alice not in text
    assert set(load_token_hashes(paths)) == {"alice", "bob"}
    _assert_no_token(_everything_recorded(paths), {"alice": alice, "bob": bob})


def test_actor_add_without_a_terminal_registers_nothing(paths: FactoryPaths) -> None:
    res = CliRunner().invoke(permit_app, ["actor-add", "--actor-id", "x", "--role", "model_operator"])
    assert res.exit_code == 64 and "interactive terminal" in res.stderr
    assert not registry_path(paths).exists()


# ------------------------------------------------------------------------------- the case driver


def _step_runner(paths: FactoryPaths, seen: Path, env: dict[str, str]) -> CommandRunner:
    """A runner whose `check` and `acceptance` steps write down the token they were given."""
    probe = (
        "import json,os,sys; "
        f"open({str(seen)!r},'a').write(json.dumps([sys.argv[1], os.environ.get({TOKEN_ENV!r})])+chr(10))"
    )
    commands = {
        step: (lambda s: lambda case: [sys.executable, "-c", probe, s])(step)
        for step in ("check", "acceptance")
    }
    return CommandRunner(paths.root, commands, paths.root / "logs", env=env)


def test_the_case_driver_gives_the_token_to_the_acceptance_step_only(
    paths: FactoryPaths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokens = _people(paths)
    token = tokens["p-model_operator"]
    seen = tmp_path / "seen.jsonl"
    path = {"PATH": os.environ["PATH"]}
    with_token = _step_runner(paths, seen, {**path, TOKEN_ENV: token})
    assert with_token("nlp_demo", "check").exit_code == 0
    assert with_token("nlp_demo", "acceptance").exit_code == 0
    assert [json.loads(x) for x in seen.read_text().splitlines()] == [
        ["check", None],
        ["acceptance", token],
    ]
    # called on its own, the runner does not start a human step it cannot start either
    waiting = _step_runner(paths, seen, path)("nlp_demo", "acceptance")
    assert waiting.waiting_human and TOKEN_ENV in waiting.waiting_human and waiting.exit_code == 64
    # inside an agent session it is not started, even with a token, wherever the marker comes from
    for var, value in ENV_REFUSALS:
        for env, own in (({**path, TOKEN_ENV: token, var: value}, False), ({**path, TOKEN_ENV: token}, True)):
            if own:
                monkeypatch.setenv(var, value)
            refused = _step_runner(paths, seen, env)("nlp_demo", "acceptance")
            assert refused.waiting_human and var in refused.waiting_human and refused.exit_code == 1
            assert token not in refused.waiting_human
            monkeypatch.delenv(var, raising=False)
    assert len(seen.read_text().splitlines()) == 2
    assert all(token not in p.read_text(errors="replace") for p in (paths.root / "logs").glob("*.log"))


def test_what_starts_nothing_uses_no_attempt_and_never_blocks_the_step(
    paths: FactoryPaths, tmp_path: Path
) -> None:
    tokens = _people(paths)
    seen = tmp_path / "seen.jsonl"
    path = {"PATH": os.environ["PATH"]}
    person = {**path, TOKEN_ENV: tokens["p-model_operator"]}
    cannot = [
        (path, "token is needed"),
        *[({**person, var: value}, "inside an agent session") for var, value in ENV_REFUSALS],
        ({**path, TOKEN_ENV: "fct_" + "5" * 43}, "unauthenticated"),
        ({**path, TOKEN_ENV: tokens["claude"]}, "self_approval"),
        ({**path, TOKEN_ENV: tokens["p-business_owner"]}, "role_not_allowed"),
    ]
    steps = ("check", "acceptance")
    with Ledger(paths.control_db) as led:
        for _ in range(2):  # far more calls than the cap of attempts
            for env, why in cannot:
                run = CaseDriver(led, _step_runner(paths, seen, env), steps=steps).run(
                    "nlp_demo", retry_failed=True
                )
                assert run.state == "waiting_human" and why in run.reason, (why, run.reason)
                assert "no attempt was used" in run.next_action
        step = run.steps[-1]
        assert (step.step, step.state, step.attempts) == ("acceptance", "pending", 0)
        # the records say what happened: nothing was submitted, nothing waits for an approval
        jobs = led.conn.execute("SELECT idempotency_key FROM jobs").fetchall()
        assert [r[0].rsplit(":", 1)[1] for r in jobs] == ["check#1"]
        kinds = [(e["kind"], e["detail"]["step"]) for e in led.events() if e["entity"] == "case_step"]
        assert kinds == [("not_started", "acceptance")] * (2 * len(cannot))
        # the person runs it straight away: no approval, the first attempt
        done = CaseDriver(led, _step_runner(paths, seen, person), steps=steps).run("nlp_demo")
        assert done.state == "completed" and done.steps[-1].attempts == 1, done
        _assert_no_token(json.dumps(led.events()) + json.dumps(run.as_dict()), tokens)
    assert [json.loads(x)[0] for x in seen.read_text().splitlines()] == ["check", "acceptance"]


@pytest.mark.parametrize(("var", "value"), ENV_REFUSALS)
def test_a_child_of_the_case_driver_keeps_the_agent_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, var: str, value: str
) -> None:
    """`factory report case` filters `CLAUDE*` from its child environment: the marker still arrives."""
    monkeypatch.setenv(var, value)
    probe = f"import os,sys; sys.exit(0 if os.environ.get({var!r}) == {value!r} else 3)"
    run: Callable[[str, str], Any] = CommandRunner(
        tmp_path,
        {"check": lambda case: [sys.executable, "-c", probe]},
        tmp_path / "logs",
        env={"PATH": os.environ["PATH"]},  # filtered: no marker
    )
    assert run("nlp_demo", "check").exit_code == 0


# ------------------------------------------------------------------------------- what the documents say


def test_the_runbook_states_the_procedure_and_the_limits() -> None:
    text = (REPO / "docs/user/runbooks/operations.md").read_text(encoding="utf-8")

    def section(title: str) -> str:
        after = text.split(f"### {title}", 1)
        assert len(after) == 2, title
        return re.split(r"\n##+ ", after[1], maxsplit=1)[0]

    first = section("最初の登録（操作者が 1 人もいないとき）")
    for fact in ("対話端末", "確認", "監査", "actor_registered", "bootstrap", "0600"):
        assert fact in first, fact
    limits = section("この認証の限界")
    sentences = [s for line in limits.splitlines() for s in line.split("。") if s.strip()]
    assert any("コンソール" in s and "認証しません" in s for s in sentences)
    assert any("resume" in limits and "kill switch の解除" in s for s in sentences)
    assert any("同じ macOS のユーザー" in s and "agent" in s and "token を使えます" in s for s in sentences)
    assert any("権限の境界ではありません" in s for s in sentences)
    # who the choice of roles lets do what, said plainly
    assert any(
        "誰でも" in s and "reviewer" in s and "model_operator" in s and "再発行できます" in s
        for s in sentences
    )
    assert any("CLI" in s and "resume" in s and "コンソールの解除より広い" in s for s in sentences)
    assert any("evaluate_isolated" in line and "認証せず" in line for line in limits.splitlines())
    assert "not_started" in text and "not_confirmed" in first and "loop_actor_name" in text
    # the loop's run is not refused; the person's operations are
    assert "開発 loop の実行（`make loop`）は拒否しません" in text
    # no document shows a token on a command line
    for doc in [REPO / "README.md", *sorted((REPO / "docs/user/guides/cases").glob("*.md"))]:
        body = doc.read_text(encoding="utf-8")
        assert "--token" not in body, doc.name
        assert "permit actor-add --actor-id <自分のid> --role business_owner" not in body, doc.name
