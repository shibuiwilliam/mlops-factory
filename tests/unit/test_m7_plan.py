"""ADR-0067: the M7 plan is consistent: tasks match the plan document, the graph is sound, inputs exist.

M7 is a plan. These checks keep the plan honest (no dangling dependency, no scenario that verify would
silently drop); they say nothing about whether any M7 task is implemented (that is `tasks/<ID>.yaml`).
"""

from __future__ import annotations

import re
from pathlib import Path

from mlops_factory.harness.tasks import all_tasks

ROOT = Path(__file__).resolve().parents[2]
TASKS = all_tasks(ROOT)
M7 = {i: t for i, t in TASKS.items() if t.milestone == "M7"}
EXPECTED = {
    *("Z01", "H09", "C03", "M01", "M02", "M03", "V01", "V02", "V03", "V04"),
    *("J01", "J02", "J03", "J04", "J05", "N01", "N02", "N03"),
    *("Y01", "Y02", "Y03", "Y04", "Y05", "Y06", "Y07", "Q05", "K05", "T07"),
}


def test_task_files_match_the_plan_document() -> None:
    text = (ROOT / "docs/dev/plan/m7.md").read_text(encoding="utf-8")
    planned = set(re.findall(r"^## ([A-Z][0-9]{2}):", text, re.M))
    assert planned == set(M7) == EXPECTED


def test_dependencies_are_defined_and_acyclic() -> None:
    for t in M7.values():
        assert all(d in TASKS for d in t.depends_on), t.id
    seen: set[str] = set()
    stack: list[str] = []

    def visit(i: str) -> None:
        assert i not in stack, f"dependency cycle through {i}"
        if i in seen:
            return
        stack.append(i)
        for d in TASKS[i].depends_on:
            visit(d)
        stack.pop()
        seen.add(i)

    for i in M7:
        visit(i)


def test_the_regression_task_is_last_and_covers_every_feature_task() -> None:
    regression = [t for t in M7.values() if t.kind == "regression"]
    assert [t.id for t in regression] == ["T07"]
    assert set(regression[0].depends_on) == set(M7) - {"T07"}
    for t in M7.values():
        assert "T07" not in t.depends_on or t.id == "T07"


def test_every_input_exists() -> None:
    for t in M7.values():
        for path in t.inputs:
            assert (ROOT / path).exists(), f"{t.id}: input {path} does not exist"


def test_a_scenario_check_is_a_test_the_task_owns() -> None:
    """A check outside the task's own test files would be narrowed away by verify (ADR-0033)."""
    for t in M7.values():
        if t.kind != "feature":
            continue
        own = {p for p in t.allowed_paths if "**" not in p}
        for s in t.acceptance_scenarios:
            for check in s.checks:
                assert check.split("::", 1)[0] in own, f"{s.id}: {check} is not in {t.id}'s allowed_paths"


def test_no_m7_task_may_use_the_acceptance_data_or_change_the_evaluation() -> None:
    forbidden = ("acceptance", "holdout", "contracts/policy", "contracts/cases/*/evaluation")
    for t in M7.values():
        for p in t.allowed_paths:
            assert not any(f in p for f in forbidden), f"{t.id}: {p}"
