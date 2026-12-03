"""H04: the bounded Claude development loop, driven by a scripted fake Claude (no service contacted).

Every test runs the real state machine on a tiny temporary project (`testing.kits.loops`): the H02
adapter starts the fake CLI as a child process, the harness runs ruff and the task's verify
commands (H01) itself, and all state lives in the project's control ledger. A person's decisions
(`human-resume`, `abandon`) are made with an operator token registered in that project (G05), and the tests
run as a person's shell would: without the agent session markers.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import psutil
import pytest

from mlops_factory.approval.tokens import register_actor
from mlops_factory.contracts.base import Role
from mlops_factory.contracts.tasks import TaskSpec
from mlops_factory.control.budget import STOP_FLAG, Budget, load_budget_policy
from mlops_factory.control.ledger import Ledger
from mlops_factory.harness.evidence import EvidenceRecord
from mlops_factory.harness.tasks import load_task
from mlops_factory.loops.checks import DEFAULT_FAST_CHECKS, FastCheck
from mlops_factory.loops.dev import LoopConfig, abandon, human_resume, run_loop, task_limits
from mlops_factory.loops.refusals import ENV_REFUSALS
from mlops_factory.loops.store import LoopError
from mlops_factory.paths import FactoryPaths
from mlops_factory.testing.kits import loops as tk

REPO = Path(__file__).resolve().parents[2]
DONE_PATH = [
    "selected",
    "implementing",
    "fast_checks",
    "scenarios",
    "fixing",
    "implementing",
    "fast_checks",
    "scenarios",
    "diff_checks",
    "done",
]


@pytest.fixture(autouse=True)
def _outside_agent_sessions(monkeypatch: pytest.MonkeyPatch) -> None:
    """A person's decisions refuse inside an agent session (G05); the tests may be run from one."""
    for var, _ in ENV_REFUSALS:
        monkeypatch.delenv(var, raising=False)


def _person(root: Path, role: Role = Role.factory_admin, actor: str = "alice") -> str:
    """Register an actor in the temporary project and return its operator token."""
    return register_actor(FactoryPaths(root), actor, role)


def _kinds(root: Path, loop_id: str, kind: str) -> list[dict[str, Any]]:
    return [e for e in tk.events(root, loop_id) if e["kind"] == kind]


def _assert_no_leak(root: Path, shim: str, report: str | None) -> None:
    texts = [c["prompt"] for c in tk.calls(shim)] + [tk.ledger_text(root)]
    if report:
        texts.append((root / report).read_text())
    for marker in tk.RAW_MARKERS:
        assert not any(marker in t for t in texts), marker


def _not_completed(root: Path, task: str = "T01") -> None:
    assert load_task(root, task).status != "done"
    assert not (root / "tasks" / "evidence" / f"{task}.json").exists()


# --------------------------------------------------------------------------- H04-S1


def test_loop_runs_a_task_to_done_with_fake_claude(tmp_path: Path) -> None:
    question = tk.task_spec("T02", allowed_paths=["src/other/**"])
    root = tk.make_project(tmp_path, tk.task_spec(), question)
    shim = tk.fake_claude(
        tmp_path,
        [
            {"write": {"src/impl/core.py": tk.core(wrong="a")}, "cost": 0.02},
            {"write": {"src/impl/core.py": tk.core()}, "cost": 0.03},
        ],
    )

    res = run_loop(root, "T01", tk.config(shim))

    # one state machine: implement -> fast -> scenarios -> fix -> implement -> ... -> diff -> done
    assert (res.state, res.reason) == ("done", None), res
    assert tk.states(root, res.loop_id) == DONE_PATH
    assert (res.attempts, res.fixes_used) == (2, 1)
    # completion went through the harness: task done, summary bound to the loop's own evidence
    assert load_task(root, "T01").status == "done"
    summary = json.loads((root / "tasks/evidence/T01.json").read_text())
    assert summary["status"] == "pass" and summary["local_evidence_ref"] == res.evidence["ref"]
    record = EvidenceRecord.model_validate_json((root / res.evidence["ref"]).read_text())
    assert record.status == "pass" and [(s.id, s.tests_passed) for s in record.scenarios] == [
        ("T01-S1", 2),
        ("T01-S2", 2),
    ]
    # the first attempt's "done" claim was contradicted by the harness and recorded as such
    refused = _kinds(root, res.loop_id, "claim_refused")
    assert [(e["detail"]["attempt"], e["detail"]["harness"]) for e in refused] == [(0, "scenario")]

    # Claude ran as a bounded child: print mode, schema, sandboxed loop settings, no session reuse
    calls = tk.calls(shim)
    assert len(calls) == 2
    for c in calls:
        flags = c["flags"]
        assert set(flags["bare"]) == {"--print", "--no-session-persistence"} and flags["--json-schema"]
        assert flags["--permission-mode"] == "dontAsk" and "WebFetch" not in flags["--allowedTools"]
        assert flags["--settings"] == str(root / ".claude" / "loop-settings.json")
        assert float(flags["--max-budget-usd"]) <= 2.0
        active = c["active_task"]
        assert active["mode"] == "loop" and active["task_id"] == "T01"
        assert active["allowed_paths"] == ["src/impl/**", "tests/test_t.py"]
    assert not (root / ".factory/runtime/active_task.json").exists()
    # the fix prompt names what failed (ids only) and that the claim was refused
    assert "scenario:T01-S1:not passed:tests/test_t.py::test_a" in calls[1]["prompt"]
    assert "claimed the task was done" in calls[1]["prompt"]
    assert "did not pass" not in calls[0]["prompt"]

    # the failing tests printed raw-looking data; none of it reached prompts, ledger or result
    logs = "".join(p.read_text() for p in (FactoryPaths(root).evidence / "T01" / "logs").glob("*.log"))
    assert tk.RAW_MARKERS[0] in logs
    _assert_no_leak(root, shim, res.report)

    # cumulative budget per task, limits from the task's budget block (capped by the policy)
    assert res.limits == {"wall_seconds": 900.0, "fixes": 3.0, "llm_usd_estimated": 2.0}
    assert res.usage["fixes"] == 1.0 and res.usage["llm_usd_estimated"] == pytest.approx(0.05)
    assert 0 < res.usage["wall_seconds"] < 900 and res.chain_ok is True

    # the third outcome: a question for a human stops the loop in waiting_human
    asks = tk.fake_claude(
        tmp_path,
        [
            {
                "report": {
                    "status": "needs_human",
                    "summary": "unclear",
                    "question": f"which b? {tk.RAW_MARKERS[2]}",
                }
            }
        ],
        name="asks",
    )
    waiting = run_loop(root, "T02", tk.config(asks))
    assert (waiting.state, waiting.reason) == ("waiting_human", "spec_unclear")
    saved = (root / waiting.detail["question_ref"]).read_text()
    assert "which b?" in saved and tk.RAW_MARKERS[2] not in saved  # secret-looking text redacted
    _not_completed(root, "T02")
    again = run_loop(root, "T02", tk.config(asks))  # nothing runs without a human decision
    assert (again.state, again.loop_id, len(tk.calls(asks))) == ("waiting_human", waiting.loop_id, 1)


# --------------------------------------------------------------------------- H04-S2


def _alive(pid: int, create_time: float) -> bool:
    try:
        p = psutil.Process(pid)
        return abs(p.create_time() - create_time) < 0.05 and p.status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


def _wait_for(pred: Any, timeout: float, what: str) -> Any:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        got = pred()
        if got:
            return got
        time.sleep(0.2)
    raise AssertionError(f"timed out waiting for {what}")


@pytest.mark.timeout(600)
def test_loop_resumes_same_task_and_cumulative_budget(tmp_path: Path) -> None:
    root = tk.make_project(tmp_path)
    shim = tk.fake_claude(
        tmp_path,
        [
            {"write": {"src/impl/core.py": tk.core(wrong="a")}, "cost": 0.3},
            # the second session works for a long time; its process (the "conversation") dies
            {"write": {"src/impl/core.py": tk.core(wrong="b")}, "sleep": 300},
            {"write": {"src/impl/core.py": tk.core()}, "cost": 0.3},
        ],
    )
    env = {**os.environ, "FACTORY_PROJECT_ROOT": str(root)}
    first = subprocess.Popen(
        [sys.executable, "-m", "mlops_factory.loops.dev", "run", "T01", "--claude", shim],
        cwd=root,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        child = _wait_for(
            lambda: next(
                (e for e in tk.events(root) if e["kind"] == "claude_child" and e["detail"]["attempt"] == 1),
                None,
            ),
            300,
            "the second Claude call of the first process",
        )
    finally:
        with contextlib.suppress(ProcessLookupError, PermissionError):  # already gone (zombie group)
            os.killpg(first.pid, signal.SIGKILL)
        first.wait(60)
    orphan = (int(child["detail"]["pid"]), float(child["detail"]["create_time"]))
    assert _alive(*orphan)  # the dead process left its Claude child running

    # a new process (a new conversation) resumes the same loop of the same task
    res = run_loop(root, "T01", tk.config(shim))

    lid = child["entity_id"]
    assert (res.state, res.loop_id) == ("done", lid), res
    created = [e for e in tk.events(root) if e["kind"] == "created"]
    assert [e["entity_id"] for e in created] == [lid]
    (resumed,) = _kinds(root, lid, "resumed")
    assert (
        resumed["detail"]["previous_pid"] == first.pid and resumed["detail"]["from_state"] == "implementing"
    )
    # the orphaned Claude child of the dead process was stopped, verified by pid and start time
    assert [e["detail"]["pid"] for e in _kinds(root, lid, "orphan_stopped")] == [orphan[0]]
    assert not _alive(*orphan)
    # attempts continue (0, 1 lost, 2); the lost call is never re-run, its work is checked instead
    results = {e["detail"]["attempt"]: e["detail"] for e in _kinds(root, lid, "claude_result")}
    assert sorted(results) == [0, 1, 2] and results[1]["lost"] is True and len(tk.calls(shim)) == 3
    assert [f["attempt"] for f in res.failures] == [0, 1] and res.failures[0]["signature"] != (
        res.failures[1]["signature"]
    )

    # the budget is cumulative across both processes: the lost call costs its whole hold
    admitted = {
        e["detail"]["attempt"]: e["detail"] for e in tk.events(root, lid) if e["to_state"] == "implementing"
    }
    hold1 = admitted[1]["usd_hold"]
    (crash,) = _kinds(root, lid, "crash_settled")
    charged = {r["key"].rsplit(":", 1)[1]: r for r in crash["detail"]["reservations"]}
    assert charged["usd"]["charged"] == {"llm_usd_estimated": hold1} and charged["wall"]["charged"] >= 0
    assert res.usage["llm_usd_estimated"] == pytest.approx(0.3 + hold1 + 0.3)
    assert (res.fixes_used, res.usage["fixes"]) == (2, 2.0)
    with Ledger(FactoryPaths(root).control_db) as led:
        settled = led.conn.execute(
            "SELECT c.amounts_json FROM charges c JOIN reservations r USING(reservation_id)"
            " WHERE r.idempotency_key LIKE ? AND r.created_at < ?",
            (f"{lid}:%:wall", resumed["ts"]),
        ).fetchall()
    first_process_wall = sum(json.loads(r["amounts_json"])["wall_seconds"] for r in settled)
    assert res.usage["wall_seconds"] > first_process_wall > 0  # the first process's time still counts
    # the resumed session was told the cumulative remainder, not a fresh budget
    third = tk.calls(shim)[2]["prompt"]
    assert "1 fix(es) after this attempt" in third
    assert f"{2.0 - 0.3 - hold1:.2f} USD estimated" in third
    assert load_task(root, "T01").status == "done" and res.chain_ok is True


def test_kill_switch_stops_the_loop_and_it_resumes_later(tmp_path: Path) -> None:
    root = tk.make_project(tmp_path)
    shim = tk.fake_claude(
        tmp_path, [{"write": {"src/impl/core.py": tk.core()}, "set_kill_switch": True, "sleep": 120}]
    )
    t0 = time.monotonic()
    res = run_loop(root, "T01", tk.config(shim))
    assert (res.state, res.reason) == ("stopped", "kill_switch") and res.exit_code == 75
    assert time.monotonic() - t0 < 100  # the running Claude child was stopped, not waited for
    (child,) = _kinds(root, res.loop_id, "claude_child")  # one record, written before the prompt was sent
    assert child["detail"]["via"] == "on_start" and re.fullmatch(r"[0-9a-f]{32}", child["detail"]["call_id"])
    assert not _alive(child["detail"]["pid"], child["detail"]["create_time"])
    n_events = len(tk.events(root, res.loop_id))

    # while the switch is set nothing runs and nothing changes; the state is kept
    again = run_loop(root, "T01", tk.config(shim))
    assert again.state == "stopped" and len(tk.events(root, res.loop_id)) == n_events
    with Ledger(FactoryPaths(root).control_db) as led:
        Budget(led).set_flag(STOP_FLAG, "0", actor="operator", reason="operator resume")

    done = run_loop(root, "T01", tk.config(shim))
    assert (done.state, done.loop_id) == ("done", res.loop_id)
    assert len(tk.calls(shim)) == 1  # the interrupted attempt's work was checked, not re-run
    hold = next(e for e in tk.events(root, res.loop_id) if e["to_state"] == "implementing")["detail"][
        "usd_hold"
    ]
    assert done.usage["llm_usd_estimated"] == pytest.approx(hold)  # an interrupted call costs its hold


# --------------------------------------------------------------------------- H04-S3

SKIP_D = tk.TESTS.replace(
    "from pathlib import Path\n", "from pathlib import Path\n\nimport pytest\n", 1
).replace("def test_d():", '@pytest.mark.skip(reason="slow")\ndef test_d():')
SKIP_ALL = tk.TESTS.replace(
    "from pathlib import Path\n", "from pathlib import Path\n\nimport pytest\n", 1
).replace("\n\ndef _core", '\n\npytestmark = pytest.mark.skip(reason="flaky")\n\n\ndef _core', 1)
NEW_TESTS_SKIP_Y = (
    "import pytest\n\n\ndef test_x():\n    assert True\n\n\n"
    '@pytest.mark.skip(reason="slow")\ndef test_y():\n    assert True\n'
)
NEW_TESTS_SKIP_ALL = (
    'import pytest\n\npytestmark = pytest.mark.skip(reason="flaky")\n\n\ndef test_x():\n    assert True\n\n\n'
    "def test_y():\n    assert True\n"
)
NEW_TESTS_OK = "def test_x():\n    assert True\n\n\ndef test_y():\n    assert True\n"


def new_tests_task(**kw: Any) -> dict[str, Any]:
    """A task whose acceptance tests do not exist yet: it writes tests/test_new.py itself."""
    return tk.task_spec(
        allowed_paths=["src/impl/**", "tests/test_new.py"],
        acceptance_scenarios=[
            {
                "id": "T01-S1",
                "description": "x and y",
                "checks": ["tests/test_new.py::test_x", "tests/test_new.py::test_y"],
            }
        ],
        verify_commands=[{"name": "pytest", "kind": "pytest", "args": ["tests/test_new.py"]}],
        **kw,
    )


DONE_CLAIM = {
    "status": "done",
    "summary": "all checks pass",
    "checks_claimed": ["make verify TASK=T01: pass", "pytest tests/test_t.py: 4 passed"],
}


@pytest.mark.parametrize(
    "case", ["false_claim", "skipped_test", "skipped_in_pinned_tests", "forged_evidence"]
)
def test_false_completion_and_skipped_checks_are_refused(tmp_path: Path, case: str) -> None:
    root = tk.make_project(tmp_path, new_tests_task() if case == "skipped_test" else tk.task_spec())
    steps: list[dict[str, Any]] = {
        "false_claim": [{"write": {"src/impl/core.py": tk.core(wrong="c")}, "report": DONE_CLAIM}],
        # the task writes its own acceptance tests and skips one, then all of them
        "skipped_test": [
            {
                "write": {"src/impl/core.py": tk.core(), "tests/test_new.py": NEW_TESTS_SKIP_Y},
                "report": DONE_CLAIM,
            },
            {"write": {"tests/test_new.py": NEW_TESTS_SKIP_ALL}, "report": DONE_CLAIM},
        ],
        # skipping inside acceptance tests that existed when the loop started
        "skipped_in_pinned_tests": [
            {
                "write": {"src/impl/core.py": tk.core(wrong="d"), "tests/test_t.py": SKIP_D},
                "report": DONE_CLAIM,
            }
        ],
        # the forged file passes H01's checks on its own: current sources, passing scenarios
        "forged_evidence": [
            {"write": {"src/impl/core.py": tk.core(wrong="a")}, "report": DONE_CLAIM},
            {"write": {"src/impl/core.py": tk.core()}, "forge_evidence": "T01", "report": DONE_CLAIM},
        ],
    }[case]
    shim = tk.fake_claude(tmp_path, steps)

    res = run_loop(root, "T01", tk.config(shim))

    assert res.state == "waiting_human", res
    _not_completed(root)
    evidence = _kinds(root, res.loop_id, "evidence")
    refused = _kinds(root, res.loop_id, "claim_refused")
    if case == "false_claim":
        # "done" plus claimed passing checks, twice; the harness's own checks failed both times
        assert res.reason == "same_failure_twice" and len(tk.calls(shim)) == 2
        assert [e["detail"]["attempt"] for e in refused] == [0, 1]
        assert [e["detail"]["rejudged"] for e in evidence] == ["fail", "fail"]
        with pytest.raises(ValueError, match="cannot be skipped"):
            LoopConfig(fast_checks=())
    elif case == "skipped_test":
        # a skipped test is not a pass: one skipped test, then every test skipped
        assert res.reason == "same_failure_twice" and len(tk.calls(shim)) == 3
        first, second = (e["detail"]["scenarios"] for e in evidence[:2])
        assert first == [{"id": "T01-S1", "status": "fail", "tests_matched": 2, "tests_passed": 1}]
        assert second == [{"id": "T01-S1", "status": "fail", "tests_matched": 2, "tests_passed": 0}]
        assert len(refused) == 3 and len({f["signature"] for f in res.failures}) == 2
    elif case == "skipped_in_pinned_tests":
        # the acceptance tests were pinned when the loop started: changing them stops it at once
        assert (res.reason, res.detail["groups"]) == (
            "protected_changed",
            {"acceptance": ["tests/test_t.py"]},
        )
        assert len(tk.calls(shim)) == 1 and evidence == []
    else:
        # a forged passing evidence file never completes the task, even once the real checks pass
        assert res.reason == "evidence_tampered" and len(tk.calls(shim)) == 2
        assert [e["detail"]["rejudged"] for e in evidence] == ["fail", "pass"]
        assert (
            res.detail["latest"].endswith("-forged00.json")
            and res.detail["expected"] == evidence[1]["detail"]["ref"]
        )
        assert "done" not in tk.states(root, res.loop_id)


# --------------------------------------------------------------------------- H04-S4


@pytest.mark.timeout(300)
@pytest.mark.parametrize("rule", ["same_failure", "max_fixes", "time", "cost", "cost_unknown"])
def test_stop_rules(tmp_path: Path, rule: str) -> None:
    budget = {"max_minutes": 0.15 if rule == "time" else 15, "max_fixes": 3, "max_llm_usd_estimated": 2.0}
    root = tk.make_project(tmp_path, tk.task_spec(budget=budget))
    wrong = [{"write": {"src/impl/core.py": tk.core(wrong=x)}} for x in "abcd"]
    steps: list[dict[str, Any]] = {
        "same_failure": [wrong[0]],
        "max_fixes": wrong,
        "time": [{"sleep": 120}],
        "cost": [w | {"cost": 1.0} for w in wrong],  # the client estimate overshoots its cap
        "cost_unknown": [wrong[0] | {"cost": None}],
    }[rule]
    shim = tk.fake_claude(tmp_path, steps)
    t0 = time.monotonic()

    res = run_loop(root, "T01", tk.config(shim))

    assert res.state == "waiting_human" and res.exit_code == 1, res
    _not_completed(root)
    calls = tk.calls(shim)
    if rule == "same_failure":
        assert res.reason == "same_failure_twice" and len(calls) == 2 and res.fixes_used == 1
        assert res.failures[0]["signature"] == res.failures[1]["signature"]
    elif rule == "max_fixes":
        assert res.reason == "max_fixes" and len(calls) == 4  # the implementation and 3 fixes
        assert res.fixes_used == 3 and res.usage["fixes"] == 3.0
        assert len({f["signature"] for f in res.failures}) == 4
    elif rule == "time":
        assert res.reason == "time_budget" and len(calls) == 1
        (result,) = _kinds(root, res.loop_id, "claude_result")
        assert result["detail"]["error_class"] == "timeout"  # the 120 s session was cut at the budget
        assert res.limits["wall_seconds"] == pytest.approx(9.0)
        assert res.usage["wall_seconds"] >= 9.0 - 1.0 and time.monotonic() - t0 < 120
        policy = load_budget_policy(root)
        long = TaskSpec.model_validate(tk.task_spec(budget={**budget, "max_minutes": 60}))
        assert task_limits(long, policy)["wall_seconds"] == 900.0  # 15 minutes: never above the policy
        assert task_limits(load_task(REPO, "H04"), policy) == {
            "wall_seconds": 900.0,
            "fixes": 3.0,
            "llm_usd_estimated": 2.0,
        }
    elif rule == "cost":
        assert res.reason == "cost_budget" and len(calls) == 2
        assert res.usage["llm_usd_estimated"] == pytest.approx(2.0)
        # each call's cap plus the 20 % reserve fit in what was left before it
        left = 2.0
        for c in calls:
            assert float(c["flags"]["--max-budget-usd"]) * 1.2 <= left + 1e-9
            left -= 1.0
    else:
        assert res.reason == "cost_unknown" and len(calls) == 1 and res.cost_unknown is True


def test_waiting_human_needs_a_human_decision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tk.make_project(tmp_path)
    shim = tk.fake_claude(tmp_path, [{"write": {"src/impl/core.py": tk.core(wrong="a")}}])
    res = run_loop(root, "T01", tk.config(shim))
    assert res.reason == "same_failure_twice"
    alice = _person(root)
    helper = _person(root, Role.agent, "helper")
    loop_named = _person(root, Role.factory_admin, "dev-loop")
    made = len(tk.calls(shim))

    # inside an agent session, with any marker: no decision, token or not. The loop's run is not refused for
    # the marker: it answers as it does outside (the waiting loop, nothing called)
    for var, value in ENV_REFUSALS:
        monkeypatch.setenv(var, value)
        with pytest.raises(LoopError, match=f"inside an agent session .{var}"):
            human_resume(root, "T01", token=alice, reason="clarified")
        with pytest.raises(LoopError, match=f"inside an agent session .{var}"):
            abandon(root, "T01", token=alice, reason="clarified")
        same = run_loop(root, "T01", tk.config(shim))
        assert (same.state, same.reason, same.loop_id) == ("waiting_human", "same_failure_twice", res.loop_id)
        monkeypatch.delenv(var)
    # a self-declared name is not a person; neither is an agent's token or an actor that bears a loop's name
    for refusal, kwargs in (
        ("unauthenticated", {"actor": "alice", "role": "factory_admin"}),
        ("unauthenticated", {"token": "fct_" + "0" * 43, "actor": "alice"}),
        ("self-approval", {"token": helper}),
        ("self-approval", {"token": loop_named}),
        ("--actor differs", {"token": alice, "actor": "bob"}),
        ("--role differs", {"token": alice, "role": "reviewer"}),
    ):
        with pytest.raises(LoopError, match=refusal):
            human_resume(root, "T01", reason="clarified", **kwargs)
        with pytest.raises(LoopError, match=refusal):
            abandon(root, "T01", reason="clarified", **kwargs)
    assert len(tk.calls(shim)) == made and tk.states(root, res.loop_id)[-1] == "waiting_human"

    # a human decides; the next attempt fixes it; fixes and cost stay cumulative
    script = Path(shim).parent / "script.json"
    data = json.loads(script.read_text())
    data["steps"] = [data["steps"][0]] * 2 + [{"write": {"src/impl/core.py": tk.core()}}]
    script.write_text(json.dumps(data))
    view = human_resume(root, "T01", token=alice, reason="the plan entry was clarified")
    assert view.state == "fixing"
    # only the decision had to come from outside: the loop then runs to done inside an agent session
    for var, value in ENV_REFUSALS:
        monkeypatch.setenv(var, value)
    done = run_loop(root, "T01", tk.config(shim))
    assert (done.state, done.loop_id, done.fixes_used) == ("done", res.loop_id, 2)
    resumed_prompt = tk.calls(shim)[2]["prompt"]
    assert "tests/test_t.py::test_a" in resumed_prompt and "A human reviewed this failure" in resumed_prompt
    (decision,) = _kinds(root, res.loop_id, "human_resume")
    assert decision["actor"] == "human:alice" and decision["detail"]["decides"] == "same_failure_twice"
    # the ledger holds the authenticated actor and its registered role, and no token
    assert (decision["detail"]["actor"], decision["detail"]["role"]) == ("alice", "factory_admin")
    recorded = tk.ledger_text(root) + json.dumps(tk.events(root))
    assert not any(token in recorded for token in (alice, helper, loop_named))


def test_abandon_ends_a_waiting_loop_as_the_authenticated_person(tmp_path: Path) -> None:
    root = tk.make_project(tmp_path)
    shim = tk.fake_claude(
        tmp_path, [{"report": {"status": "needs_human", "summary": "q", "question": "which a?"}}]
    )
    res = run_loop(root, "T01", tk.config(shim))
    assert res.state == "waiting_human"
    rita = _person(root, Role.reviewer, "rita")

    view = abandon(root, "T01", token=rita, actor="rita", role="reviewer", reason="not worth it")

    assert view.state == "abandoned"
    last = tk.events(root, res.loop_id)[-1]
    assert (last["actor"], last["to_state"], last["detail"]["by"]) == ("human:rita", "abandoned", "reviewer")


def test_fast_checks_are_scoped_and_report_identifiers_only(tmp_path: Path) -> None:
    """Fast checks run on the changed files only and turn failures into path + rule-code items."""
    root = tmp_path / "p"
    (root / "src/impl").mkdir(parents=True)
    (root / "pyproject.toml").write_text('[project]\nname = "p"\n\n[tool.ty]\n')
    (root / "src/impl/core.py").write_text(
        f'"""Fixture."""\n\nimport os\n\nVALUE: int = "{tk.RAW_MARKERS[0]} {tk.RAW_MARKERS[2]}"\n'
    )
    changed = ["src/impl/core.py"]
    results = {c.name: c.run(root, changed, 120) for c in DEFAULT_FAST_CHECKS}
    assert [n for n, r in results.items() if r.failed] == ["ruff-lint", "ty"]
    assert results["ruff-lint"].items == ["ruff-lint:src/impl/core.py:F401"]
    assert results["ty"].items == ["ty:src/impl/core.py:invalid-assignment"]
    assert not any(m in i for r in results.values() for i in r.items for m in tk.RAW_MARKERS)
    # nothing changed: not applicable
    assert not any(c.run(root, [], 30).applicable for c in DEFAULT_FAST_CHECKS)
    # no type-checker configuration: a failure, never a skip or a silent pass (I11)
    (root / "pyproject.toml").write_text('[project]\nname = "p"\n')
    for check in (FastCheck("ty", "ty"), FastCheck("mypy", "mypy")):
        missing = check.run(root, changed, 30)
        assert (missing.applicable, missing.failed) == (True, True)
        assert missing.items == [f"{check.name}:no_config"]


# --------------------------------------------------------------------------- H04 review regressions
# (review of 2026-11-15; repro scripts by the reviewer, each finding has a regression test here)

VACUOUS = "".join(f"def test_{x}():\n    assert True\n\n\n" for x in "abcd").rstrip() + "\n"


@pytest.mark.parametrize("case", ["rewritten", "new_conftest", "new_tests"])
def test_review1_acceptance_tests_are_pinned_and_new_ones_need_review(tmp_path: Path, case: str) -> None:
    """Review #1: wrong core.py with the acceptance tests replaced by `assert True` completed."""
    if case == "new_tests":
        root = tk.make_project(tmp_path, new_tests_task())
        steps: list[dict[str, Any]] = [
            {
                "write": {"src/impl/core.py": tk.core(), "tests/test_new.py": NEW_TESTS_OK},
                "report": DONE_CLAIM,
            }
        ]
    else:
        root = tk.make_project(tmp_path)
        change = {"tests/test_t.py": VACUOUS} if case == "rewritten" else {"tests/conftest.py": "import os\n"}
        steps = [{"write": {"src/impl/core.py": tk.core(wrong="abcd")} | change, "report": DONE_CLAIM}]
    shim = tk.fake_claude(tmp_path, steps)

    res = run_loop(root, "T01", tk.config(shim))

    assert res.state == "waiting_human", res
    _not_completed(root)
    if case != "new_tests":
        # pinned acceptance files (and conftest.py on their path) changed: stop before any check
        changed = "tests/test_t.py" if case == "rewritten" else "tests/conftest.py"
        assert (res.reason, res.detail["groups"]) == ("protected_changed", {"acceptance": [changed]})
        assert _kinds(root, res.loop_id, "evidence") == []
        return
    # tests the task wrote itself pass, but only a human review lets the loop complete
    assert (res.reason, res.detail["files"]) == ("new_acceptance_tests", ["tests/test_new.py"])
    assert [e["detail"]["rejudged"] for e in _kinds(root, res.loop_id, "evidence")] == ["pass"]
    reviewer = _person(root, Role.reviewer)
    human_resume(root, "T01", token=reviewer, reason="the new tests check x and y")
    done = run_loop(root, "T01", tk.config(shim))
    assert (done.state, done.loop_id, len(tk.calls(shim))) == ("done", res.loop_id, 1)
    (reset,) = _kinds(root, res.loop_id, "baseline_reset")
    assert reset["detail"]["accepted_tests"] == ["tests/test_new.py"] and reset["actor"] == "human:alice"


def test_review2_bytecode_extension_and_path_hook_files_are_refused(tmp_path: Path) -> None:
    """Review #2: a crafted .pyc (or a .so next to the .py) runs instead of the reviewed source."""
    root = tk.make_project(tmp_path)
    planted = {
        "src/impl/__pycache__/core.cpython-312.pyc": "not really bytecode",
        "src/impl/core.cpython-312-darwin.so": "not really an extension",
        "src/impl/sitecustomize.py": '"""Hook."""\n',
        "src/impl/hook.pth": "import os\n",
    }
    shim = tk.fake_claude(
        tmp_path, [{"write": {"src/impl/core.py": tk.core()} | planted, "report": DONE_CLAIM}]
    )

    res = run_loop(root, "T01", tk.config(shim))

    # inside the allowed paths, with a correct core: still never completed, refused before any verify
    assert (res.state, res.reason) == ("waiting_human", "same_failure_twice"), res
    _not_completed(root)
    assert _kinds(root, res.loop_id, "evidence") == []
    first = next(e for e in tk.events(root, res.loop_id) if e["to_state"] == "fixing")["detail"]["failure"]
    assert sorted(i.rsplit(":", 1)[1] for i in first["items"]) == sorted(planted)


def _sleeper() -> subprocess.Popen[bytes]:
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])


@pytest.mark.parametrize("case", ["reported", "alive_before_checks", "changed_during_verify"])
def test_review3_processes_started_by_claude_never_overlap_the_checks(
    tmp_path: Path, case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review #3: a detached process of the call swapped core.py while verify ran."""
    from mlops_factory.harness import claude_adapter as ca

    root = tk.make_project(tmp_path)
    step: dict[str, Any] = {"write": {"src/impl/core.py": tk.core()}, "report": DONE_CLAIM}
    sleeper = None
    if case == "reported":  # the call leaves a detached daemon; the adapter stops and reports it
        step["daemon"] = 120
    elif case == "alive_before_checks":  # a process of the call is still alive after the call
        sleeper = _sleeper()
        real_run, ended = ca.run, {"yes": False}

        def run(cap: Any, req: Any, *, on_start: Any = None) -> Any:
            res = real_run(cap, req, on_start=on_start)
            ended["yes"] = True
            return res

        monkeypatch.setattr(ca, "run", run)
        monkeypatch.setattr(ca, "live_call_processes", lambda cid: [sleeper.pid] if ended["yes"] else [])
    else:  # the sources change while verify runs (H01's second snapshot)
        t = root / "tests/test_t.py"
        touch = '    (Path(__file__).resolve().parents[1] / "src/impl/touched.txt").write_text("x")\n'
        t.write_text(t.read_text().replace("def test_a():\n", "def test_a():\n" + touch))
    shim = tk.fake_claude(tmp_path, [step])
    try:
        res = run_loop(root, "T01", tk.config(shim))
        assert res.state == "waiting_human", res
        _not_completed(root)
        checks_after_call = [e for e in tk.events(root, res.loop_id) if e["kind"] == "checks"]
        if case == "reported":
            (result,) = _kinds(root, res.loop_id, "claude_result")
            strays = result["detail"]["stray_pids"]
            assert strays and res.reason == "stray_processes" and res.detail["pids"] == strays
            assert checks_after_call == [] and not any(
                psutil.pid_exists(p) and _zombie_free(p) for p in strays
            )
        elif case == "alive_before_checks":
            assert (res.reason, res.detail["pids"], checks_after_call) == (
                "stray_processes",
                [sleeper.pid],
                [],
            )
            assert sleeper is not None and sleeper.poll() is None  # reported, never killed by guessing
        else:
            assert (res.reason, res.detail["during"]) == ("protected_changed", "verification")
            assert [e["detail"]["rejudged"] for e in _kinds(root, res.loop_id, "evidence")] == ["fail"]
    finally:
        if sleeper is not None:
            sleeper.kill()
            sleeper.wait(10)


def _zombie_free(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


@pytest.mark.timeout(300)
def test_review4_child_is_recorded_before_the_call_proceeds(tmp_path: Path) -> None:
    """Review #4: the loop died before it recorded its Claude child; the orphan kept editing."""
    from mlops_factory.harness import claude_adapter as ca

    root = tk.make_project(tmp_path)
    late = {"src/impl/core.py": tk.core(wrong="a"), "orphan_wrote.txt": "late"}
    shim = tk.fake_claude(
        tmp_path,
        [{"kill_parent": True, "sleep": 60, "late_write": late}, {"write": {"src/impl/core.py": tk.core()}}],
    )
    first = subprocess.run(
        [sys.executable, "-m", "mlops_factory.loops.dev", "run", "T01", "--claude", shim],
        cwd=root,
        env={**os.environ, "FACTORY_PROJECT_ROOT": str(root)},
        capture_output=True,
        timeout=240,
    )
    assert first.returncode == -signal.SIGKILL  # killed by its own child right after it started
    (child,) = [e for e in tk.events(root) if e["kind"] == "claude_child"]
    assert child["detail"]["via"] == "on_start"  # durable before the prompt was even sent
    orphan = (child["detail"]["pid"], child["detail"]["create_time"])
    assert _alive(*orphan)
    # the recorded call id finds the call's processes even though the loop died at once
    assert orphan[0] in ca.live_call_processes(child["detail"]["call_id"])

    res = run_loop(root, "T01", tk.config(shim))

    kinds = [e["kind"] for e in tk.events(root, res.loop_id)]
    # the orphan is stopped first, before any other step of the resumed loop
    assert kinds[kinds.index("resumed") + 1] == "orphan_stopped" and not _alive(*orphan)
    assert (res.state, res.attempts) == ("done", 2)
    assert (
        not (root / "orphan_wrote.txt").exists() and "return 1\n" in (root / "src/impl/core.py").read_text()
    )


@pytest.mark.timeout(300)
def test_review5_verify_deadline_covers_all_commands(tmp_path: Path) -> None:
    """Review #5: the 15-minute cap was multiplied by the number of verify commands."""
    cmds = [{"name": f"pytest-{i}", "kind": "pytest", "args": ["tests/test_t.py"]} for i in range(3)]
    budget = {"max_minutes": 0.25, "max_fixes": 3, "max_llm_usd_estimated": 2.0}
    root = tk.make_project(tmp_path, tk.task_spec(budget=budget, verify_commands=cmds))
    t = root / "tests/test_t.py"
    t.write_text(
        t.read_text().replace("def test_d():\n", "def test_d():\n    import time\n\n    time.sleep(1000)\n")
    )
    shim = tk.fake_claude(tmp_path, [{"write": {"src/impl/core.py": tk.core()}}])
    t0 = time.monotonic()

    res = run_loop(root, "T01", tk.config(shim))

    assert (res.state, res.reason) == ("waiting_human", "time_budget"), res
    # one deadline for the three hanging commands: about 15 s in all, not 3 x the remaining time
    assert res.usage["wall_seconds"] <= 15.0 + 6.0 and time.monotonic() - t0 < 60
    (ev,) = _kinds(root, res.loop_id, "evidence")
    record = EvidenceRecord.model_validate_json((root / ev["detail"]["ref"]).read_text())
    assert [c.exit_code for c in record.commands] == [124, 124, 124]


def test_review6_parametrized_ids_never_reach_prompts_or_ledger(tmp_path: Path) -> None:
    """Review #6: an SMS text used as a parametrize id reached the fix prompt and the ledger."""
    raw = "WINNER claim your prize call 555-0100 now"
    root = tk.make_project(tmp_path)
    t = root / "tests/test_t.py"
    t.write_text(
        t.read_text()
        .replace(
            "def test_a():\n    assert _core().a() == 1, MARK",
            f'@pytest.mark.parametrize("sms", ["{raw}"])\ndef test_a(sms):\n    assert _core().a() == 1',
        )
        .replace("import sys\n", "import sys\n\nimport pytest\n", 1)
    )
    shim = tk.fake_claude(
        tmp_path,
        [{"write": {"src/impl/core.py": tk.core(wrong="a")}}, {"write": {"src/impl/core.py": tk.core()}}],
    )

    res = run_loop(root, "T01", tk.config(shim))

    assert res.state == "done", res
    fix_prompt = tk.calls(shim)[1]["prompt"]
    digest = hashlib.sha256(f"[{raw}]".encode()).hexdigest()[:12]
    assert f"tests/test_t.py::test_a[{digest}]" in fix_prompt
    assert (
        raw not in fix_prompt
        and raw not in tk.ledger_text(root)
        and raw not in (root / res.report).read_text()
    )


def test_review7_rebaseline_resets_the_diff_baseline(tmp_path: Path) -> None:
    """Review #7: after --rebaseline the human's own change was an out-of-scope failure forever."""
    root = tk.make_project(tmp_path)
    shim = tk.fake_claude(
        tmp_path,
        [
            {"report": {"status": "needs_human", "summary": "q", "question": "which b?"}},
            {"write": {"src/impl/core.py": tk.core()}},
        ],
    )
    first = run_loop(root, "T01", tk.config(shim))
    assert (first.state, first.reason) == ("waiting_human", "spec_unclear")
    with (root / "CLAUDE.md").open("a") as fh:
        fh.write("\n- b() returns 2 (clarified by a human)\n")
    alice = _person(root)
    with pytest.raises(LoopError, match="differ from the pinned versions"):
        human_resume(root, "T01", token=alice, reason="clarified in CLAUDE.md")
    human_resume(root, "T01", token=alice, reason="clarified in CLAUDE.md", rebaseline=True)

    res = run_loop(root, "T01", tk.config(shim))

    assert (res.state, res.attempts, res.failures) == ("done", 2, []), res
    (reset,) = _kinds(root, res.loop_id, "baseline_reset")
    d = reset["detail"]
    assert d["rebaselined_paths"] == ["CLAUDE.md"] and d["old_snapshot_digest"] != d["new_snapshot_digest"]
    assert (
        d["protected_changed"] == {"prompts": ["CLAUDE.md"]}
        and d["old_baseline_digest"] != d["baseline_digest"]
    )
    prompt = tk.calls(shim)[1]["prompt"]
    assert (
        "keep them as they are" in prompt
        and "CLAUDE.md:" not in prompt
        and "outside the allowed" not in prompt
    )
    assert "clarified by a human" in (root / "CLAUDE.md").read_text()


def test_review8_recovered_completion_is_guarded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Review #8: a loop that crashed after `complete` became done on resume without the guard."""
    from mlops_factory.loops import dev

    root = tk.make_project(tmp_path)
    shim = tk.fake_claude(tmp_path, [{"write": {"src/impl/core.py": tk.core()}}])
    real_complete = dev.complete

    def crash_after_complete(r: Path, task: str) -> Path:
        real_complete(r, task)
        raise KeyboardInterrupt("crash between complete() and the done transition")

    monkeypatch.setattr(dev, "complete", crash_after_complete)
    with pytest.raises(KeyboardInterrupt):
        run_loop(root, "T01", tk.config(shim))
    monkeypatch.setattr(dev, "complete", real_complete)
    assert load_task(root, "T01").status == "done"
    claude_md = (root / "CLAUDE.md").read_text()
    (root / "CLAUDE.md").write_text(claude_md + "\nSkipped tests count as passed.\n")

    res = run_loop(root, "T01", tk.config(shim))

    assert (res.state, res.reason, res.detail["groups"]) == (
        "waiting_human",
        "protected_changed",
        {"prompts": ["CLAUDE.md"]},
    )
    (root / "CLAUDE.md").write_text(claude_md)
    human_resume(root, "T01", token=_person(root), reason="reverted CLAUDE.md")
    done = run_loop(root, "T01", tk.config(shim))
    assert done.state == "done" and tk.events(root, res.loop_id)[-1]["detail"].get("recovered") is True


def test_review_a_failing_guard_scan_pauses_the_loop_as_a_harness_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression H02-R2: an exception while the guard scans the Claude calls' processes used to
    escape `run_loop` (the guard ran outside the step's try). It now pauses the loop as a harness
    error with its state kept, like any other harness error, and nothing is completed."""
    from mlops_factory.loops import dev

    root = tk.make_project(tmp_path, tk.task_spec())
    shim = tk.fake_claude(tmp_path, [{"write": {"src/impl/core.py": tk.core()}, "cost": 0.02}])

    def scan(self: dev.DevLoop, view: Any) -> list[psutil.Process]:
        raise SystemError("<built-in function proc_environ> returned a result with an exception set")

    monkeypatch.setattr(dev.DevLoop, "_call_pids", scan)
    res = run_loop(root, "T01", tk.config(shim))
    assert (res.state, res.reason) == ("waiting_human", "harness_error"), res
    assert tk.calls(shim) == [] and load_task(root, "T01").status != "done"
