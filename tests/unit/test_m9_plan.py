"""ADR-0073: the M9 plan is consistent: tasks match the plan document, the graph is sound, inputs exist.

These checks keep the plan honest (no dangling dependency, no scenario that verify would silently drop);
they say nothing about whether any M9 task is implemented (that is `tasks/<ID>.yaml`).
"""

from __future__ import annotations

import re
from pathlib import Path

from mlops_factory.harness.tasks import all_tasks

ROOT = Path(__file__).resolve().parents[2]
TASKS = all_tasks(ROOT)
M9 = {i: t for i, t in TASKS.items() if t.milestone == "M9"}
EXPECTED = {"H11", "Y12", "Y13", "Y14", "Y15", "Y16", "Y17", "Y18", "Y19", "Y20", "Y22", "Y23", "K07", "T09"}


def test_task_files_match_the_plan_document() -> None:
    text = (ROOT / "docs/dev/plan/m9.md").read_text(encoding="utf-8")
    planned = set(re.findall(r"^## ([A-Z][0-9]{2}):", text, re.M))
    assert planned == set(M9) == EXPECTED


def test_dependencies_are_defined_and_acyclic() -> None:
    for t in M9.values():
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

    for i in M9:
        visit(i)


def test_the_regression_task_is_last_and_covers_every_feature_task() -> None:
    regression = [t for t in M9.values() if t.kind == "regression"]
    assert [t.id for t in regression] == ["T09"]
    assert set(regression[0].depends_on) == set(M9) - {"T09"}
    for t in M9.values():
        assert "T09" not in t.depends_on or t.id == "T09"


def test_every_input_exists() -> None:
    for t in M9.values():
        for path in t.inputs:
            assert (ROOT / path).exists(), f"{t.id}: input {path} does not exist"


def test_a_scenario_check_is_a_test_the_task_owns() -> None:
    """A check outside the task's own test files would be narrowed away by verify (ADR-0033)."""
    for t in M9.values():
        if t.kind != "feature":
            continue
        own = {p for p in t.allowed_paths if "**" not in p}
        for s in t.acceptance_scenarios:
            for check in s.checks:
                assert check.split("::", 1)[0] in own, f"{s.id}: {check} is not in {t.id}'s allowed_paths"


def test_no_m8_task_may_use_the_acceptance_data_or_change_the_evaluation() -> None:
    forbidden = ("acceptance", "holdout", "contracts/policy", "contracts/cases/*/evaluation")
    for t in M9.values():
        for p in t.allowed_paths:
            assert not any(f in p for f in forbidden), f"{t.id}: {p}"


def test_the_plan_names_the_login_removal_the_permit_removal_and_the_limit() -> None:
    """ADR-0073: the login is removed, so permits leave the console (CLI and :8200 keep their authentication).

    The weakening is named, with its limit (self-approval cannot be stopped over HTTP) and the human's record.
    """
    plan = (ROOT / "docs/dev/plan/m9.md").read_text(encoding="utf-8")
    adr = (ROOT / "docs/dev/adr/0073-console-usability.md").read_text(encoding="utf-8")
    for text in (plan, adr):
        assert "ログインを廃止" in text
        assert "自己承認" in text
        assert "permit" in text and "コンソールから外" in text
    assert "## 人の決定の記録" in adr
    for key in ("D-1", "D-2", "D-3"):
        assert key in adr
    assert "CLAUDE.md §3" in adr


def test_no_m9_task_keeps_a_login_or_a_console_permit_write() -> None:
    """The M9 outputs and scenarios say the login is gone and the console has no permit write."""
    y20 = M9["Y20"]
    text = " ".join([y20.title, *y20.outputs, *(s.description for s in y20.acceptance_scenarios)])
    assert "ログインの廃止" in text and "permit" in text
    y22 = M9["Y22"]
    assert "permit" in " ".join(s.description for s in y22.acceptance_scenarios)


def test_the_permit_stays_behind_a_login_and_its_task_is_withdrawn() -> None:
    """ADR-0073 records D-1: permits are never opened. Y21 was withdrawn and must not come back unrecorded."""
    adr = (ROOT / "docs/dev/adr/0073-console-usability.md").read_text(encoding="utf-8")
    plan = (ROOT / "docs/dev/plan/m9.md").read_text(encoding="utf-8")
    assert "## 人の決定の記録" in adr
    assert "Y21" in adr and "取り下げ" in adr
    assert "Y21" not in M9 and "Y21" not in TASKS
    assert "取り下げ" in plan
    for t in M9.values():
        assert "Y21" not in t.depends_on, t.id


def test_open_operation_does_not_touch_the_policy_or_move_protected_paths() -> None:
    moved = (
        "src/mlops_factory/policy",
        "src/mlops_factory/evaluation",
        "src/mlops_factory/control",
        "tasks/",
        "contracts/",
    )
    for tid in ("Y20", "Y22"):
        for p in M9[tid].allowed_paths:
            assert not p.startswith(moved), f"{tid}: {p}"
