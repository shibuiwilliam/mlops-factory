"""ADR-0033: a feature task's verify runs only the tests relevant to it; the whole offline suite is a
regression task of its own, which no feature task waits for."""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from mlops_factory.contracts.tasks import TaskSpec
from mlops_factory.harness.parallel import ClaimError, claim, plan, regression_status
from mlops_factory.harness.tasks import TaskError, all_tasks, verify

OK = textwrap.dedent("""
    def test_ok(): assert True
    def test_ok2(): assert 1 + 1 == 2
""")
UNRELATED = textwrap.dedent("""
    def test_other_task_is_broken(): assert False
""")


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "p"
    (root / "tasks").mkdir(parents=True)
    (root / "tests/sub").mkdir(parents=True)
    (root / "pyproject.toml").write_text('[project]\nname="p"\n[tool.mlops-factory]\nroot = true\n')
    (root / "tests/test_t.py").write_text(OK)
    (root / "tests/sub/test_unrelated.py").write_text(UNRELATED)
    return root


def _spec(tid: str, checks: list[str], args: list[str], **extra: Any) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "schema_version": "factory.task/v1",
        "id": tid,
        "title": "t",
        "milestone": "M2",
        "depends_on": [],
        "status": "todo",
        "owner_role": "agent",
        "allowed_paths": ["src/**"],
        "inputs": [],
        "outputs": ["x"],
        "acceptance_scenarios": [{"id": f"{tid}-S1", "description": "d", "checks": checks}],
        "verify_commands": [{"name": "pytest", "kind": "pytest", "args": args}],
    }
    spec.update(extra)
    return spec


def _write(root: Path, spec: dict[str, Any]) -> None:
    (root / "tasks" / f"{spec['id']}.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))


def test_unrelated_failing_tests_do_not_block_a_feature_task(project: Path) -> None:
    # The command names a whole file of another task and a directory with a broken test of another
    # task; only this task's scenario check runs, so the unrelated failure cannot block it.
    _write(project, _spec("A01", ["tests/test_t.py::test_ok"], ["tests/test_t.py", "tests/sub"]))
    rec = verify(project, "A01").record
    assert rec.status == "pass", rec.reasons
    assert rec.resources["tests"] == 1.0
    (sel,) = rec.selection
    assert sel.requested == ["tests/test_t.py", "tests/sub"]
    assert sel.run == ["tests/test_t.py::test_ok"]
    assert sel.narrowed == ["tests/test_t.py"] and sel.dropped == ["tests/sub"]


def test_own_test_files_run_whole(project: Path) -> None:
    # A file the task owns (named in allowed_paths) runs whole: its regression tests count too.
    _write(
        project,
        _spec(
            "A01",
            ["tests/test_t.py::test_ok"],
            ["tests/test_t.py"],
            allowed_paths=["src/**", "tests/test_t.py"],
        ),
    )
    rec = verify(project, "A01").record
    assert rec.status == "pass" and rec.resources["tests"] == 2.0
    assert rec.selection[0].run == ["tests/test_t.py"]

    (project / "tests/test_t.py").write_text(OK + "def test_own_regression(): assert False\n")
    assert verify(project, "A01").record.status == "fail"


def test_directory_targets_are_narrowed_and_broad_globs_own_nothing(project: Path) -> None:
    _write(
        project,
        _spec("A01", ["tests/test_t.py::test_ok2"], ["tests"], allowed_paths=["src/**", "tests/**"]),
    )
    rec = verify(project, "A01").record
    assert rec.status == "pass" and rec.resources["tests"] == 1.0
    assert rec.selection[0].run == ["tests/test_t.py::test_ok2"]


def test_a_command_with_nothing_relevant_is_not_run(project: Path) -> None:
    spec = _spec("A01", ["tests/test_t.py::test_ok"], ["tests/test_t.py"])
    spec["verify_commands"].append(
        {"name": "other", "kind": "pytest", "args": ["tests/sub/test_unrelated.py"]}
    )
    _write(project, spec)
    rec = verify(project, "A01").record
    assert rec.status == "pass", rec.reasons
    assert [c.name for c in rec.commands] == ["pytest"]
    assert rec.selection[1].run == [] and rec.selection[1].dropped == ["tests/sub/test_unrelated.py"]


def test_no_relevant_test_at_all_is_refused(project: Path) -> None:
    _write(project, _spec("A01", ["tests/test_t.py::test_ok"], ["tests/sub/test_unrelated.py"]))
    with pytest.raises(TaskError, match="no verify command has a test relevant"):
        verify(project, "A01")


def test_regression_task_runs_the_whole_suite(project: Path) -> None:
    reg = _spec("Z02", ["tests/"], ["tests"], kind="regression", allowed_paths=[])
    _write(project, reg)
    rec = verify(project, "Z02").record
    assert rec.selection == []  # nothing is narrowed in a regression task
    assert rec.status == "fail" and rec.scenarios[0].tests_matched == 3
    assert rec.scenarios[0].not_passed == ["tests/sub/test_unrelated.py::test_other_task_is_broken"]

    (project / "tests/sub/test_unrelated.py").write_text("def test_fixed(): assert True\n")
    assert verify(project, "Z02").record.status == "pass"


def test_feature_tasks_cannot_run_repo_wide_checks_or_drop_their_paths() -> None:
    bad = _spec("A01", ["tests/test_t.py::test_ok"], ["tests/test_t.py"])
    bad["verify_commands"].append({"name": "check", "kind": "factory", "args": ["check", "--fast"]})
    with pytest.raises(ValidationError, match="repo-wide"):
        TaskSpec.model_validate(bad)
    with pytest.raises(ValidationError, match="must name the paths"):
        TaskSpec.model_validate(_spec("A01", ["tests/x.py"], ["tests/x.py"], allowed_paths=[]))
    reg = _spec("Z02", ["tests/"], ["tests"], kind="regression", allowed_paths=[])
    reg["verify_commands"].append({"name": "check", "kind": "factory", "args": ["check"]})
    assert TaskSpec.model_validate(reg).kind == "regression"


def test_no_feature_task_waits_for_a_regression_task(project: Path) -> None:
    _write(project, _spec("A01", ["tests/test_t.py::test_ok"], ["tests/test_t.py"]))
    _write(
        project, _spec("Z02", ["tests/"], ["tests"], kind="regression", allowed_paths=[], depends_on=["A01"])
    )
    tasks = all_tasks(project)
    assert [b.tasks for b in plan(tasks)] == [["A01"]]  # the regression task is never batched
    assert regression_status(tasks) == [("Z02", ["A01"])]
    with pytest.raises(ClaimError, match="regression task"):
        claim(project, tasks["Z02"], "impl")

    _write(project, _spec("A02", ["tests/test_t.py::test_ok"], ["tests/test_t.py"], depends_on=["Z02"]))
    with pytest.raises(TaskError, match="must not depend on regression tasks"):
        all_tasks(project)
