"""ADR-0074: the M10 plan is consistent: tasks match the plan document, the graph is sound, inputs exist.

These checks keep the plan honest (no dangling dependency, no scenario that verify would silently drop);
they say nothing about whether any M10 task is implemented (that is `tasks/<ID>.yaml`).
"""

from __future__ import annotations

import re
from pathlib import Path

from mlops_factory.harness.tasks import all_tasks

ROOT = Path(__file__).resolve().parents[2]
TASKS = all_tasks(ROOT)
M10 = {i: t for i, t in TASKS.items() if t.milestone == "M10"}
EXPECTED = {
    "H12",
    "Y24",
    "Y25",
    "Y26",
    "Y27",
    "Y28",
    "Y29",
    "Y30",
    "K08",
    "K09",
    "H13",
    "K10",
    "K11",
    "K12",
    "T10",
}


def test_task_files_match_the_plan_document() -> None:
    text = (ROOT / "docs/dev/plan/m10.md").read_text(encoding="utf-8")
    planned = set(re.findall(r"^## ([A-Z][0-9]{2}):", text, re.M))
    assert planned == set(M10) == EXPECTED


def test_dependencies_are_defined_and_acyclic() -> None:
    for t in M10.values():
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

    for i in M10:
        visit(i)


def test_the_regression_task_is_last_and_covers_every_feature_task() -> None:
    regression = [t for t in M10.values() if t.kind == "regression"]
    assert [t.id for t in regression] == ["T10"]
    assert set(regression[0].depends_on) == set(M10) - {"T10"}
    for t in M10.values():
        assert "T10" not in t.depends_on or t.id == "T10"


def test_every_input_exists() -> None:
    for t in M10.values():
        for path in t.inputs:
            assert (ROOT / path).exists(), f"{t.id}: input {path} does not exist"


def test_a_scenario_check_is_a_test_the_task_owns() -> None:
    """A check outside the task's own test files would be narrowed away by verify (ADR-0033)."""
    for t in M10.values():
        if t.kind != "feature":
            continue
        own = {p for p in t.allowed_paths if "*" not in p}
        for s in t.acceptance_scenarios:
            for check in s.checks:
                assert check.split("::", 1)[0] in own, f"{s.id}: {check} is not in {t.id}'s allowed_paths"


def test_the_i18n_tasks_have_disjoint_console_areas() -> None:
    """Y25, Y26 and Y27 run in one batch: no path of one may fall under another (ADR-0014)."""
    from mlops_factory.harness.parallel import overlapping

    ids = ("Y25", "Y26", "Y27")
    for a in ids:
        for b in ids:
            if a < b:
                assert not overlapping(M10[a].allowed_paths, M10[b].allowed_paths), (a, b)


def test_the_plan_keeps_the_boundaries() -> None:
    plan = (ROOT / "docs/dev/plan/m10.md").read_text(encoding="utf-8")
    assert "localStorage" in plan and "1つだけ" in plan
    assert "受入評価は実行しない" in plan
