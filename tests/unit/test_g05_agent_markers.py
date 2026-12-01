"""G05-S2: with an agent session marker set, a person's operations and decisions refuse (ADR-0080).

The markers are the agent-neutral `FACTORY_AGENT_SESSION` and the two older ones (`FACTORY_CLAUDE_CHILD`,
`CLAUDECODE`), defined once in `loops.refusals`. Every refusal below is made with a valid person's token, so
the marker is the only reason; the token is not even asked for. Running a loop is not refused; a child process
the factory starts for an agent carries the marker and never the person's token, so no person's decision comes
from inside a loop.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.approval.tokens import (
    HumanOperation,
    OperationRefused,
    add_actor,
    authorize_human,
    load_token_hashes,
    register_actor,
)
from mlops_factory.contracts.base import Role
from mlops_factory.harness import claude_adapter as ca
from mlops_factory.loops import dev
from mlops_factory.loops.factory.controller import FactoryLoop, Refused, authenticate_admin
from mlops_factory.loops.operations.loop import ResolveRefused, authenticate_person
from mlops_factory.loops.refusals import (
    AGENT_SESSION_ENV,
    ENV_REFUSALS,
    agent_session_env,
    agent_session_marker,
)
from mlops_factory.loops.store import LoopError
from mlops_factory.paths import FactoryPaths
from mlops_factory.testing.kits import loops as tk

TOKEN_ENV = "FACTORY_OPERATOR_TOKEN"
MARKERS = ("FACTORY_AGENT_SESSION", "FACTORY_CLAUDE_CHILD", "CLAUDECODE")


@pytest.fixture(autouse=True)
def _a_persons_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in MARKERS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    monkeypatch.setattr(sys, "stdin", None)


def test_the_markers_are_one_definition_with_an_agent_neutral_one() -> None:
    assert AGENT_SESSION_ENV == "FACTORY_AGENT_SESSION"
    assert sorted(ENV_REFUSALS) == sorted((var, "1") for var in MARKERS)
    assert dev.ENV_REFUSALS is ENV_REFUSALS
    for var in MARKERS:
        env = {"PATH": "/bin", var: "1"}
        assert agent_session_marker(env) == var and agent_session_env(env) == {var: "1"}
    every = dict.fromkeys(MARKERS, "1")
    assert agent_session_env({**every, "HOME": "/h"}) == every
    # no marker, an empty one or another value: not an agent session
    for env in ({}, {"CLAUDECODE": ""}, {"CLAUDECODE": "0"}, {"CLAUDE_CODE": "1"}):
        assert agent_session_marker(env) is None and agent_session_env(env) == {}


def test_the_process_environment_is_what_is_looked_at_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    assert agent_session_marker() is None
    monkeypatch.setenv("FACTORY_AGENT_SESSION", "1")
    assert agent_session_marker() == "FACTORY_AGENT_SESSION"


@pytest.mark.parametrize("marker", MARKERS)
def test_a_persons_operations_refuse_inside_an_agent_session(
    marker: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = FactoryPaths(tmp_path).ensure()
    admin = register_actor(paths, "alice", Role.factory_admin)
    # outside a session the same token is accepted: the marker is the only reason below
    assert authorize_human(paths, HumanOperation.resume, admin).actor_id == "alice"
    assert authenticate_person(paths, admin) == ("alice", Role.factory_admin)
    assert authenticate_admin(paths, admin) == ("alice", "factory_admin")
    monkeypatch.setenv(marker, "1")
    asked: list[str] = []

    def token() -> str:
        asked.append("asked")
        return admin

    for operation in HumanOperation:
        with pytest.raises(OperationRefused) as refused:
            authorize_human(paths, operation, token)
        assert refused.value.code == "inside_agent_session" and marker in refused.value.message
        assert refused.value.exit_code == 1

    def confirm(bootstrap: bool) -> bool:
        raise AssertionError("nothing is confirmed inside an agent session")

    with pytest.raises(OperationRefused) as add:
        add_actor(paths, "mallory", Role.model_operator, token=token, confirm=confirm)
    assert add.value.code == "inside_agent_session"
    # the first registration is refused too
    empty = FactoryPaths(tmp_path / "empty").ensure()
    with pytest.raises(OperationRefused) as first:
        add_actor(empty, "mallory", Role.model_operator, token=None, confirm=confirm)
    assert first.value.code == "inside_agent_session" and load_token_hashes(empty) == {}
    assert asked == [] and set(load_token_hashes(paths)) == {"alice"}
    # the product loops' decisions read the same definition
    with pytest.raises(ResolveRefused, match=marker):
        authenticate_person(paths, admin)
    with pytest.raises(Refused) as promote:
        authenticate_admin(paths, admin)
    assert promote.value.codes == [f"inside_claude_session:{marker}"]


ASKS = {"report": {"status": "needs_human", "summary": "unclear", "question": "which a?"}}


def _recording_shim(tmp_path: Path, shim: str) -> tuple[str, Path]:
    """The scripted fake Claude behind a wrapper that records the environment of every call it is given."""
    seen = tmp_path / "loop-child-env.jsonl"
    exe = tmp_path / "recording-claude"
    exe.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "if sys.argv[1:] not in (['--version'], ['--help']):\n"
        f"    open({str(seen)!r}, 'a').write(json.dumps(dict(os.environ)) + chr(10))\n"
        f"os.execv({shim!r}, [{shim!r}, *sys.argv[1:]])\n"
    )
    exe.chmod(0o700)
    return str(exe), seen


@pytest.mark.parametrize("marker", MARKERS)
def test_the_loop_runs_inside_an_agent_session_but_its_decisions_are_refused(
    marker: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tk.make_project(tmp_path)
    shim = tk.fake_claude(tmp_path, [ASKS])
    admin = register_actor(FactoryPaths(root), "alice", Role.factory_admin)
    monkeypatch.setenv(marker, "1")
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(root))
    monkeypatch.setenv(TOKEN_ENV, admin)

    res = dev.run_loop(root, "T01", tk.config(shim))

    # it ran, as outside a session: Claude was called and asked its question
    assert (res.state, res.reason) == ("waiting_human", "spec_unclear"), res
    assert len(tk.calls(shim)) == 1
    assert dev.main(["run", "T01", "--claude", shim]) == 1  # the command: the same waiting loop
    said = capsys.readouterr()
    assert "waiting_human (spec_unclear)" in said.out and marker not in said.out + said.err
    decisions: tuple[Callable[[], Any], ...] = (
        lambda: dev.human_resume(root, "T01", token=admin, reason="decided"),
        lambda: dev.abandon(root, "T01", token=admin, reason="decided"),
    )
    for decide in decisions:
        with pytest.raises(LoopError, match=f"inside an agent session .{marker}"):
            decide()
    for command in ("human-resume", "abandon"):
        assert dev.main([command, "T01", "--reason", "decided"]) == 1
        assert marker in capsys.readouterr().err
    assert tk.states(root, res.loop_id)[-1] == "waiting_human"


def test_no_persons_decision_can_come_from_inside_the_loop(tmp_path: Path) -> None:
    """The loop is started from a person's shell (no marker); what it starts for Claude is marked."""
    root = tk.make_project(tmp_path)
    shim, seen = _recording_shim(tmp_path, tk.fake_claude(tmp_path, [ASKS]))
    admin = register_actor(FactoryPaths(root), "alice", Role.factory_admin)
    assert agent_session_marker() is None

    res = dev.run_loop(root, "T01", tk.config(shim))

    assert res.state == "waiting_human", res
    (child,) = [json.loads(line) for line in seen.read_text().splitlines()]
    assert agent_session_env(child) == {"FACTORY_AGENT_SESSION": "1", "FACTORY_CLAUDE_CHILD": "1"}
    assert TOKEN_ENV not in child
    # from that environment, even with a person's token, the commands refuse
    for command in ("human-resume", "abandon"):
        out = subprocess.run(
            [sys.executable, "-m", "mlops_factory.loops.dev", command, "T01", "--reason", "decided"],
            cwd=root,
            env={**child, "PATH": os.environ["PATH"], "FACTORY_PROJECT_ROOT": str(root), TOKEN_ENV: admin},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert out.returncode == 1 and "inside an agent session" in out.stderr, out.stdout + out.stderr
        assert admin not in out.stdout + out.stderr
    assert tk.states(root, res.loop_id)[-1] == "waiting_human"


def test_the_factory_loop_comparison_runs_inside_an_agent_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`factory-loop compare` runs development loops in this process: no run is refused for a marker."""
    main = tmp_path / "main"
    main.mkdir()
    (main / "pyproject.toml").write_text(
        '[project]\nname = "m"\nversion = "0"\n\n[tool.mlops-factory]\nroot = true\n'
    )
    for var in MARKERS:
        monkeypatch.setenv(var, "1")
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(main))

    with FactoryLoop(main) as fl:  # the scripted fake Claude: no service is contacted
        out = fl.compare(
            ["single_shot@h04-default", "dev_loop@h04-default"],
            split="dev",
            tasks=["add-correct"],
            model="claude-test-model-1",
            max_runs=1,
        )
        events = fl.led.events(out["comparison"])

    assert (out["basis"], out["finished"]) == ("scripted", 1), out
    assert "run_finished" in {e["kind"] for e in events}
    assert "run_refused" not in json.dumps([out, events], default=str)


def _fake_agent(tmp_path: Path) -> tuple[ca.CliCapabilities, Path]:
    """A CLI that writes the environment it was started with and answers nothing useful."""
    seen = tmp_path / "child-env.json"
    exe = tmp_path / "agent-cli"
    exe.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        f"open({str(seen)!r}, 'w').write(json.dumps(dict(os.environ)))\n"
        "sys.stdin.read()\n"
        "print('{}')\n"
    )
    exe.chmod(0o700)
    return ca.CliCapabilities(str(exe), "fake", frozenset(ca.REQUIRED_FLAGS)), seen


def test_a_child_agent_process_of_the_factory_carries_the_marker_and_no_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = FactoryPaths(tmp_path).ensure()
    admin = register_actor(paths, "alice", Role.factory_admin)
    monkeypatch.setenv(TOKEN_ENV, admin)  # a person's shell that still holds the token
    cap, seen = _fake_agent(tmp_path)

    ca.run(cap, ca.ClaudeRequest(prompt="x", output_schema={"type": "object"}, cwd=tmp_path))

    child = json.loads(seen.read_text())
    assert child.get(AGENT_SESSION_ENV) == "1"  # the agent-neutral marker, set by the adapter
    assert TOKEN_ENV not in child and admin not in json.dumps(child)
    # whatever token the child got hold of, its environment refuses every operation of a person
    for operation in HumanOperation:
        with pytest.raises(OperationRefused) as refused:
            authorize_human(paths, operation, admin, environ=child)
        assert refused.value.code == "inside_agent_session"
