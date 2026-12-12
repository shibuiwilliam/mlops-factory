"""ADR-0014: parallel development — plans, exclusive claims, and per-subagent write scopes."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path

import pytest

from mlops_factory.contracts.tasks import TaskSpec
from mlops_factory.harness import hooks
from mlops_factory.harness.parallel import ClaimError, claim, may_overlap, own_paths, plan, release
from mlops_factory.testing.workers import claim_task

MARKER = '[project]\nname = "p"\n[tool.mlops-factory]\nroot = true\n'


def _task(tid: str, paths: list[str], deps: list[str] | None = None, status: str = "todo") -> TaskSpec:
    return TaskSpec.model_validate(
        {
            "schema_version": "factory.task/v1",
            "id": tid,
            "title": tid,
            "milestone": "M1",
            "depends_on": deps or [],
            "status": status,
            "owner_role": "agent",
            "allowed_paths": paths,
            "inputs": [],
            "outputs": ["x"],
            "acceptance_scenarios": [{"id": f"{tid}-S1", "description": "d", "checks": ["tests/x.py"]}],
            "verify_commands": [{"name": "pytest", "kind": "pytest", "args": ["tests/x.py"]}],
            "evidence_refs": ["tasks/evidence/x.json"] if status == "done" else [],
        }
    )


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ("src/mlops_factory/tracking/**", "src/mlops_factory/lineage/**", False),
        ("src/mlops_factory/tracking/**", "src/mlops_factory/**", True),
        ("tests/integration/test_tracking.py", "tests/integration/test_lineage.py", False),
        ("tests/**", "tests/integration/test_lineage.py", True),
        ("docs/dev/adr/0015-*", "docs/dev/adr/0016-*", False),
        ("**/x.py", "src/a.py", True),  # no literal prefix: assume overlap
    ],
)
def test_overlap_is_conservative(a: str, b: str, expected: bool) -> None:
    assert may_overlap(a, b) is expected


def test_shared_integration_files_are_not_task_paths() -> None:
    t = _task(
        "R01",
        ["src/mlops_factory/tracking/**", "src/mlops_factory/cli/main.py", "tasks/**", "pyproject.toml"],
    )
    assert own_paths(t) == ["src/mlops_factory/tracking/**"]


def test_plan_batches_disjoint_tasks_and_pipelines_dependencies() -> None:
    tasks = {
        "A01": _task("A01", ["src/a/**"], status="done"),
        "R01": _task("R01", ["src/mlops_factory/tracking/**", "tests/integration/test_tracking.py"], ["A01"]),
        "R02": _task(
            "R02", ["src/mlops_factory/lineage/**", "tests/integration/test_lineage.py"], ["R01", "A01"]
        ),
        "X01": _task("X01", ["src/mlops_factory/tracking/extra.py"], ["A01"]),  # overlaps R01
        "Z01": _task("Z01", ["src/z/**"], ["Q99"]),  # undefined dependency: never scheduled
    }
    batches = plan(tasks)
    assert batches[0].tasks == ["R01", "R02"] and batches[0].pipelined == {"R02": ["R01"]}
    assert batches[1].tasks == ["X01"]
    assert all("Z01" not in b.tasks for b in batches)


def test_plan_pipelines_a_dependent_that_sorts_before_its_dependency() -> None:
    """H06-R2: G01/S01 depend on U01 but sort before it; they must still join U01's batch."""
    tasks = {
        "U01": _task("U01", ["src/mlops_factory/cases/anomaly_demo/**"]),
        "G01": _task("G01", ["src/mlops_factory/evaluation/**"], ["U01"]),
        "S01": _task("S01", ["src/mlops_factory/serving/**"], ["U01"]),
        "G02": _task("G02", ["src/mlops_factory/evaluation/acceptance.py"], ["G01"]),  # overlaps G01
    }
    batches = plan(tasks)
    assert sorted(batches[0].tasks) == ["G01", "S01", "U01"]
    assert batches[0].pipelined == {"G01": ["U01"], "S01": ["U01"]}
    assert batches[1].tasks == ["G02"]


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "pyproject.toml").write_text(MARKER)
    (tmp_path / ".factory/runtime").mkdir(parents=True)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    return tmp_path


def test_claims_are_exclusive_and_disjoint(root: Path) -> None:
    r01 = _task("R01", ["src/mlops_factory/tracking/**"])
    claim(root, r01, "agent-a")
    with pytest.raises(ClaimError, match="already claimed"):
        claim(root, r01, "agent-b")
    with pytest.raises(ClaimError, match="overlap"):
        claim(root, _task("X01", ["src/mlops_factory/tracking/x.py"]), "agent-c")
    claim(root, _task("R02", ["src/mlops_factory/lineage/**"]), "agent-d")
    assert release(root, "R01") and not release(root, "R01")
    with pytest.raises(ClaimError, match="already done"):
        claim(root, _task("D01", ["src/d/**"], status="done"), "agent-e")


def test_concurrent_claims_have_one_winner(root: Path) -> None:
    with mp.get_context("spawn").Pool(6) as pool:
        results = pool.map(claim_task, [(str(root), f"agent-{i}") for i in range(10)])
    assert results.count("claimed") == 1


def _pre(root: Path, tool: str, agent: str | None, **tin: object) -> dict[str, object] | None:
    os.environ.pop(hooks.REENTRY_ENV, None)
    payload: dict[str, object] = {"tool_name": tool, "tool_input": tin, "cwd": str(root)}
    if agent:
        payload |= {"agent_id": agent, "agent_type": "factory-implementer"}
    return hooks.handle("PreToolUse", payload)[1]


def _post_claim(root: Path, agent: str, command: str) -> None:
    os.environ.pop(hooks.REENTRY_ENV, None)
    hooks.handle(
        "PostToolUse",
        {
            "tool_name": "Bash",
            "tool_input": {"command": command},
            "cwd": str(root),
            "agent_id": agent,
            "agent_type": "factory-implementer",
            "tool_response": {},
        },
    )


def _denied(out: dict[str, object] | None) -> bool:
    return bool(out) and out["hookSpecificOutput"]["permissionDecision"] == "deny"  # type: ignore[index]


def test_subagent_must_claim_before_writing_and_stays_in_scope(root: Path) -> None:
    assert _denied(_pre(root, "Write", "ag1", file_path="src/mlops_factory/tracking/a.py"))  # unclaimed
    claim(root, _task("R01", ["src/mlops_factory/tracking/**", "tests/integration/test_tracking.py"]), "ag1")
    _post_claim(root, "ag1", "uv run --frozen factory task claim R01 --owner ag1")  # binds ag1 -> R01
    assert _pre(root, "Write", "ag1", file_path="src/mlops_factory/tracking/a.py") is None
    assert _pre(root, "Edit", "ag1", file_path="tests/integration/test_tracking.py") is None
    assert _denied(_pre(root, "Write", "ag1", file_path="src/mlops_factory/lineage/b.py"))  # another task
    assert _denied(_pre(root, "Edit", "ag1", file_path="src/mlops_factory/cli/main.py"))  # shared file
    assert _denied(_pre(root, "Edit", "ag1", file_path="tasks/R01.yaml"))
    # the orchestrator (no agent_id) is not restricted by claims
    assert _pre(root, "Edit", None, file_path="src/mlops_factory/cli/main.py") is None


def test_subagents_cannot_verify_or_complete(root: Path) -> None:
    for cmd in (
        "uv run --frozen factory task done R01",
        "uv run --frozen factory verify R01",
        "make verify TASK=R01",
        # review regressions: these spellings used to pass the hook
        "uv run factory task sweep R01",
        "make TASK=R01 verify",
        "make TASK=R01 done",
        "python -m mlops_factory.cli.main task done R01",
        "factory task 'done' R01",
        "uv run --frozen factory task release R02",
    ):
        assert _denied(_pre(root, "Bash", "ag1", command=cmd)), cmd
    assert _pre(root, "Bash", "ag1", command="uv run --frozen factory task claim R01 --owner ag1") is None
    assert _pre(root, "Bash", None, command="uv run --frozen factory verify R01") is None


def test_released_claim_revokes_write_scope(root: Path) -> None:
    claim(root, _task("R02", ["src/mlops_factory/lineage/**"]), "ag2")
    _post_claim(root, "ag2", "factory task claim R02 --owner ag2")
    assert _pre(root, "Write", "ag2", file_path="src/mlops_factory/lineage/x.py") is None
    release(root, "R02")
    assert _denied(_pre(root, "Write", "ag2", file_path="src/mlops_factory/lineage/x.py"))
    assert not list((root / ".factory/runtime/agents").glob("*.json"))


def test_project_agent_definitions_exist() -> None:
    proj = Path(__file__).resolve().parents[2]
    impl = (proj / ".claude/agents/factory-implementer.md").read_text()
    rev = (proj / ".claude/agents/factory-reviewer.md").read_text()
    assert "name: factory-implementer" in impl and "factory task claim" in impl
    assert "name: factory-reviewer" in rev and "tools: Read, Grep, Glob, Bash" in rev
    assert json.loads((proj / ".claude/settings.json").read_text())["hooks"]["PreToolUse"]


def test_regression_cannot_bind_to_someone_elses_claim(root: Path) -> None:
    """Review finding: binding happened before the claim ran and from any matching text."""
    claim(root, _task("T01", ["src/a/**"]), "owner-a")
    _post_claim(root, "agent-b", "echo 'factory task claim T01 --owner intruder'")  # owner mismatch
    assert _denied(_pre(root, "Write", "agent-b", file_path="src/a/x.py"))
    _post_claim(
        root, "agent-a", "uv run --frozen factory task claim T01 --owner owner-a"
    )  # the real claimant
    assert _pre(root, "Write", "agent-a", file_path="src/a/x.py") is None
    _post_claim(root, "agent-b", "echo 'factory task claim T01 --owner owner-a'")  # already bound: first wins
    assert _denied(_pre(root, "Write", "agent-b", file_path="src/a/x.py"))


def test_regression_shell_keywords_are_not_orchestrator_actions(root: Path) -> None:
    """H06-R1: `for ...; do ...; done` and words like 'release' in other commands were refused."""
    for cmd in (
        "for f in a b; do echo $f; done",
        "uv run --frozen pytest -q tests/x.py -k release",
        "git log --oneline | grep done",
        "uv run --frozen factory task claim R01 --owner ag1",
    ):
        assert _pre(root, "Bash", "ag1", command=cmd) is None, cmd
