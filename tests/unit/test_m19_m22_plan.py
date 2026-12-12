"""The plans from M19 on are consistent (ADR-0085..0089).

Tasks match the plan documents, the graph is sound, tasks that may run together do not edit the
same files, and every change to a protected path says that a human approves it first. These checks
keep the plan honest; they say nothing about whether any task is implemented (`tasks/<ID>.yaml`).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from mlops_factory.harness.parallel import SHARED_PATHS, overlapping
from mlops_factory.harness.tasks import all_tasks, select_targets
from mlops_factory.pathrules import match_any

ROOT = Path(__file__).resolve().parents[2]
TASKS = all_tasks(ROOT)
# Every milestone planned from M19 on, found from the plan documents: a new plan needs no new test
# (ADR-0089).
MILESTONES = tuple(
    f"M{n}"
    for n in sorted(
        int(f.stem[1:])
        for f in (ROOT / "docs/dev/plan").glob("m[0-9]*.md")
        if re.fullmatch(r"m[0-9]+", f.stem)
    )
    if n >= 19
)
NEW = {i: t for i, t in TASKS.items() if t.milestone in MILESTONES}
PROTECTED = (
    "src/mlops_factory/harness/**",
    "src/mlops_factory/evaluation/**",
    "src/mlops_factory/control/**",
    "src/mlops_factory/policy/**",
    "contracts/**",
    "tasks/**",
    ".claude/**",
    "assets/audit-exceptions.yaml",
)
PROTECTED_NOTE = "保護pathの変更を含む。開始の前に人の承認が要る"


def _plan(milestone: str) -> str:
    return (ROOT / f"docs/dev/plan/{milestone.lower()}.md").read_text(encoding="utf-8")


def _sections(milestone: str) -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    for part in re.split(r"^## (?=[A-Z][0-9]{2}: )", _plan(milestone), flags=re.M)[1:]:
        head, _, body = part.partition("\n")
        tid, _, title = head.partition(": ")
        out[tid] = (title.strip(), body)
    return out


def _ancestors(i: str) -> set[str]:
    found: set[str] = set()
    stack = list(TASKS[i].depends_on)
    while stack:
        d = stack.pop()
        if d not in found:
            found.add(d)
            stack.extend(TASKS[d].depends_on)
    return found


def _own(paths: list[str]) -> list[str]:
    """The patterns only this task's worker writes: shared files are integrated one at a time."""
    return [p for p in paths if p not in SHARED_PATHS and not match_any(p, list(SHARED_PATHS))]


@pytest.mark.parametrize("milestone", MILESTONES)
def test_the_plan_mirrors_the_tasks(milestone: str) -> None:
    mine = {i: t for i, t in NEW.items() if t.milestone == milestone}
    sections = _sections(milestone)
    assert set(sections) == set(mine)
    for tid, t in mine.items():
        title, body = sections[tid]
        assert title == t.title, tid
        dep_line = next(ln for ln in body.splitlines() if ln.startswith("- 依存："))
        listed = set(re.findall(r"\b[A-Z][0-9]{2}\b", dep_line.split("。")[0]))
        assert listed == set(t.depends_on), f"{tid}: {dep_line}"
        for s in t.acceptance_scenarios:
            line = next((ln for ln in body.splitlines() if ln.startswith(f"  - {s.id}：")), None)
            assert line is not None, f"{s.id} is missing from the plan"
            assert line.startswith(f"  - {s.id}：{s.description}（"), f"{s.id}: description differs"
            for check in s.checks:
                assert f"`{check}`" in line, f"{s.id}: {check}"
    planned = set(re.findall(r"^  - ([A-Z][0-9]{2}-S[0-9]+)：", _plan(milestone), re.M))
    assert planned == {s.id for t in mine.values() for s in t.acceptance_scenarios}
    assert "この文書は計画であり、実装済みを主張しない" in _plan(milestone)


def test_dependencies_are_defined_and_acyclic() -> None:
    for t in NEW.values():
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

    for i in NEW:
        visit(i)


@pytest.mark.parametrize("milestone", MILESTONES)
def test_one_regression_task_covers_every_feature_of_its_milestone(milestone: str) -> None:
    mine = {i: t for i, t in NEW.items() if t.milestone == milestone}
    regression = [t for t in mine.values() if t.kind == "regression"]
    assert len(regression) == 1
    assert set(regression[0].depends_on) == set(mine) - {regression[0].id}


def test_no_feature_task_waits_for_a_regression_task() -> None:
    for t in NEW.values():
        if t.kind == "feature":
            assert not [d for d in t.depends_on if TASKS[d].kind == "regression"], t.id


def test_every_input_exists() -> None:
    for t in NEW.values():
        for path in t.inputs:
            # V16 (ADR-0086) renamed `cases/<case>` and `pipelines/<case>` to `<case>_demo`; a task written
            # before names the old path, which stays the record of what the task read
            renamed = re.sub(
                r"^(src/mlops_factory/cases|pipelines)/(anomaly|fraud|forecast|recommendation|vision|nlp)/",
                r"\1/\2_demo/",
                path,
            )
            assert (ROOT / path).exists() or (ROOT / renamed).exists(), f"{t.id}: input {path} does not exist"


def test_a_scenario_check_is_a_test_the_task_owns() -> None:
    """A check outside the task's own test files would be narrowed away by verify (ADR-0033)."""
    for t in NEW.values():
        if t.kind != "feature":
            continue
        for s in t.acceptance_scenarios:
            for check in s.checks:
                path = check.split("::", 1)[0]
                assert match_any(path, t.allowed_paths), f"{s.id}: {check} is not in {t.id}'s allowed_paths"


def test_tasks_that_may_run_together_edit_different_files() -> None:
    ids = sorted(i for i, t in NEW.items() if t.kind == "feature")
    clashes = []
    for x, a in enumerate(ids):
        for b in ids[x + 1 :]:
            if a in _ancestors(b) or b in _ancestors(a):
                continue
            if overlapping(_own(NEW[a].allowed_paths), _own(NEW[b].allowed_paths)):
                clashes.append((a, b))
    assert not clashes


def test_allowed_paths_use_only_the_glob_forms_the_path_rules_know() -> None:
    """`pathrules` knows `*`, `**` and `?`: a character class would match nothing and block the worker."""
    for t in NEW.values():
        for p in t.allowed_paths:
            assert "[" not in p and "{" not in p, f"{t.id}: {p}"


def test_verify_runs_every_test_a_feature_task_names() -> None:
    """Verify silently drops a test file the task neither owns nor checks (ADR-0033)."""
    for t in NEW.values():
        if t.kind != "feature":
            continue
        for cmd in t.verify_commands:
            if cmd.kind != "pytest":
                continue
            for target in (a for a in cmd.args if a.startswith("tests/")):
                checks = {c for s in t.acceptance_scenarios for c in s.checks}
                if target in checks:
                    continue
                if (ROOT / target).is_file():
                    _, selection = select_targets(ROOT, t, cmd.name, [target])
                    assert not selection.dropped, f"{t.id}: verify drops {target}"
                else:
                    assert (ROOT / target).is_dir(), f"{t.id}: {target} is neither a check nor a test file"


def test_a_change_to_a_protected_path_says_a_human_approves_it() -> None:
    for t in NEW.values():
        if overlapping(t.allowed_paths, list(PROTECTED)):
            assert PROTECTED_NOTE in t.notes, t.id


def test_no_task_touches_runtime_state_or_acceptance_data() -> None:
    for t in NEW.values():
        for p in t.allowed_paths:
            assert not p.startswith(".factory") and "holdout" not in p, f"{t.id}: {p}"


def test_the_adrs_and_the_index_state_that_this_is_a_plan() -> None:
    # An ADR is "proposed" until its milestone is implemented; the milestone then rewrites the state.
    index = (ROOT / "docs/dev/PLAN.md").read_text(encoding="utf-8")
    for milestone in MILESTONES:
        assert f"plan/{milestone.lower()}.md" in index, milestone
        linked = re.findall(r"\]\(\.\./(adr/[0-9]{4}[a-z0-9-]*\.md)\)", _plan(milestone))
        assert linked, f"{milestone}: the plan links no ADR"
        for rel in linked:
            text = (ROOT / "docs/dev" / rel).read_text(encoding="utf-8")
            assert "## 状態\n\n提案（実装前）" in text or "## 状態\n\n採用" in text, rel


def test_the_rename_keeps_the_holdout_count_before_it_switches_names() -> None:
    """ADR-0086 decision 2 and 5: the evaluator keeps the holdout identity before any id is switched."""
    assert "V14" in _ancestors("V15") and "V14" in _ancestors("V16")
    scenarios = " ".join(s.description for s in NEW["V14"].acceptance_scenarios)
    assert "上限10は引き継がれる" in scenarios
