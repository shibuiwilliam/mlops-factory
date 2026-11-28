"""ADR-0076: the M11 plan is consistent: tasks match the plan document, the graph is sound, inputs exist.

These checks keep the plan honest (no dangling dependency, no scenario that verify would silently drop,
no two concurrent tasks editing the same file); they say nothing about whether any M11 task is
implemented (that is `tasks/<ID>.yaml`).
"""

from __future__ import annotations

import re
from pathlib import Path

from mlops_factory.harness.parallel import overlapping
from mlops_factory.harness.tasks import all_tasks

ROOT = Path(__file__).resolve().parents[2]
TASKS = all_tasks(ROOT)
M11 = {i: t for i, t in TASKS.items() if t.milestone == "M11"}
EXPECTED = {"H14", "A01", "A02", "A03", "A04", "A05", "A06", "A07", "K13", "T11"}
PLAN = ROOT / "docs/dev/plan/m11.md"
CHAIN = "H14 → A01 → {A02、A03} → A04 → A05 → A06 → A07 → K13 → T11（回帰）。"
QUICK_OR_TESTS = ("src/mlops_factory/quick/", "tests/")


def _sections() -> dict[str, tuple[str, str]]:
    """Task id -> (heading title, section body) from the plan document."""
    text = PLAN.read_text(encoding="utf-8")
    parts = re.split(r"^## (?=[A-Z][0-9]{2}: )", text, flags=re.M)[1:]
    out: dict[str, tuple[str, str]] = {}
    for part in parts:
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


def test_task_files_match_the_plan_document() -> None:
    text = PLAN.read_text(encoding="utf-8")
    planned = set(re.findall(r"^## ([A-Z][0-9]{2}):", text, re.M))
    assert planned == set(M11) == EXPECTED
    assert len(M11) == 10


def test_dependencies_are_defined_and_acyclic() -> None:
    for t in M11.values():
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

    for i in M11:
        visit(i)


def test_the_dependency_graph_has_the_planned_shape() -> None:
    assert {i: set(t.depends_on) for i, t in M11.items()} == {
        "H14": {"K12"},
        "A01": {"H14"},
        "A02": {"A01"},
        "A03": {"A01"},
        "A04": {"A02", "A03"},
        "A05": {"A04"},
        "A06": {"A05"},
        "A07": {"A06"},
        "K13": {"A07"},
        "T11": EXPECTED - {"T11"},
    }


def test_the_regression_task_is_last_and_covers_every_feature_task() -> None:
    regression = [t for t in M11.values() if t.kind == "regression"]
    assert [t.id for t in regression] == ["T11"]
    assert set(regression[0].depends_on) == set(M11) - {"T11"}
    for t in M11.values():
        assert "T11" not in t.depends_on or t.id == "T11"
        if t.id != "T11":
            assert t.id in _ancestors("T11")


def test_every_input_exists() -> None:
    """Inputs under the quick package and tests/ may name files that the A0x tasks create later."""
    for t in M11.values():
        for path in t.inputs:
            if path.startswith(QUICK_OR_TESTS):
                continue
            assert (ROOT / path).exists(), f"{t.id}: input {path} does not exist"


def test_a_scenario_check_is_a_test_the_task_owns() -> None:
    """A check outside the task's own test files would be narrowed away by verify (ADR-0033)."""
    for t in M11.values():
        if t.kind != "feature":
            continue
        own = {p for p in t.allowed_paths if "*" not in p}
        assert t.acceptance_scenarios, t.id
        for s in t.acceptance_scenarios:
            assert s.checks, s.id
            for check in s.checks:
                assert check.split("::", 1)[0] in own, f"{s.id}: {check} is not in {t.id}'s allowed_paths"


def test_concurrent_tasks_have_disjoint_edit_areas() -> None:
    """A02 and A03 run in one batch: no path of one may fall under another."""
    for a, b in (("A02", "A03"),):
        assert not overlapping(M11[a].allowed_paths, M11[b].allowed_paths), (a, b)
    # general rule: any two M11 tasks that are not ordered by dependencies may be batched together
    ids = sorted(i for i in M11 if M11[i].kind != "regression")
    for x, a in enumerate(ids):
        for b in ids[x + 1 :]:
            if a in _ancestors(b) or b in _ancestors(a):
                continue
            assert not overlapping(M11[a].allowed_paths, M11[b].allowed_paths), (a, b)
    # files that two tasks share are edited one after the other (ARCHITECTURE.md: A01 then K13)
    assert "A01" in _ancestors("K13") and "H14" in _ancestors("K13")


def test_the_dependency_line_and_the_index_name_the_same_chain() -> None:
    assert CHAIN in PLAN.read_text(encoding="utf-8")
    index = (ROOT / "docs/dev/PLAN.md").read_text(encoding="utf-8")
    assert "M11: Quick modeling" in index and "plan/m11.md" in index
    # PLAN.md writes a group with the middle dot; m11.md with the ideographic comma: same chain
    assert "M11: H14 → A01 → {A02・A03} → A04 → A05 → A06 → A07 → K13 → T11（ADR-0076）" in index
    assert CHAIN.replace("、", "・").replace("（回帰）。", "") in index.replace("（ADR-0076）", "")


def test_the_plan_mirrors_the_tasks() -> None:
    """Each heading carries the YAML title, each scenario line the YAML description and its check files."""
    sections = _sections()
    assert set(sections) == set(M11)
    for tid, t in M11.items():
        title, body = sections[tid]
        assert title == t.title, tid
        dep_line = next(ln for ln in body.splitlines() if ln.startswith("- 依存："))
        listed = set(re.findall(r"\b[A-Z][0-9]{2}\b", dep_line.split("。")[0]))
        assert listed == set(t.depends_on), f"{tid}: {dep_line}"
        for s in t.acceptance_scenarios:
            line = next((ln for ln in body.splitlines() if ln.startswith(f"  - {s.id}：")), None)
            assert line is not None, f"{s.id} is missing from the plan"
            head = f"  - {s.id}：{s.description}（"
            assert line.startswith(head), f"{s.id}: description differs from the YAML"
            for check in s.checks:
                assert f"`{check}`" in line, f"{s.id}: {check}"


def test_the_plan_keeps_the_boundaries() -> None:
    plan = PLAN.read_text(encoding="utf-8")
    assert "M11でも受入評価は実行しない" in plan
    assert "保護pathは読み取りの再利用だけにする" in plan
    assert "quick は6ケースの受入・permit・配備・Registry・候補の固定に接続しない" in plan
    assert "新しい依存は足さない" in plan
    assert "共有ファイル" in plan and "主セッションが統合する" in plan
    assert "合格" not in plan  # no verdict word in the plan (ADR-0076 decision 5)
