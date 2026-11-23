"""ADR-0072: the M8 plan is consistent: tasks match the plan document, the graph is sound, inputs exist.

These checks keep the plan honest (no dangling dependency, no scenario that verify would silently drop);
they say nothing about whether any M8 task is implemented (that is `tasks/<ID>.yaml`).
"""

from __future__ import annotations

import re
from pathlib import Path

from mlops_factory.harness.tasks import all_tasks

ROOT = Path(__file__).resolve().parents[2]
TASKS = all_tasks(ROOT)
M8 = {i: t for i, t in TASKS.items() if t.milestone == "M8"}
EXPECTED = {"H10", "Y08", "Y09", "Y10", "Y11", "K06", "T08"}


def test_task_files_match_the_plan_document() -> None:
    text = (ROOT / "docs/dev/plan/m8.md").read_text(encoding="utf-8")
    planned = set(re.findall(r"^## ([A-Z][0-9]{2}):", text, re.M))
    assert planned == set(M8) == EXPECTED


def test_dependencies_are_defined_and_acyclic() -> None:
    for t in M8.values():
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

    for i in M8:
        visit(i)


def test_the_regression_task_is_last_and_covers_every_feature_task() -> None:
    regression = [t for t in M8.values() if t.kind == "regression"]
    assert [t.id for t in regression] == ["T08"]
    assert set(regression[0].depends_on) == set(M8) - {"T08"}
    for t in M8.values():
        assert "T08" not in t.depends_on or t.id == "T08"


def test_every_input_exists() -> None:
    for t in M8.values():
        for path in t.inputs:
            assert (ROOT / path).exists(), f"{t.id}: input {path} does not exist"


def test_a_scenario_check_is_a_test_the_task_owns() -> None:
    """A check outside the task's own test files would be narrowed away by verify (ADR-0033)."""
    for t in M8.values():
        if t.kind != "feature":
            continue
        own = {p for p in t.allowed_paths if "**" not in p}
        for s in t.acceptance_scenarios:
            for check in s.checks:
                assert check.split("::", 1)[0] in own, f"{s.id}: {check} is not in {t.id}'s allowed_paths"


def test_no_m8_task_may_use_the_acceptance_data_or_change_the_evaluation() -> None:
    forbidden = ("acceptance", "holdout", "contracts/policy", "contracts/cases/*/evaluation")
    for t in M8.values():
        for p in t.allowed_paths:
            assert not any(f in p for f in forbidden), f"{t.id}: {p}"


def test_the_plan_keeps_writes_behind_authentication() -> None:
    """ADR-0072: only reading is opened. The plan and the ADR say writes keep the session, CSRF and Origin."""
    plan = (ROOT / "docs/dev/plan/m8.md").read_text(encoding="utf-8")
    adr = (ROOT / "docs/dev/adr/0072-console-open-read.md").read_text(encoding="utf-8")
    for text in (plan, adr):
        assert "書込みは従来どおり" in text
        assert "自己承認" in text
