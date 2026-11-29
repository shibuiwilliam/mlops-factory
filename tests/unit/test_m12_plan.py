"""ADR-0077: the M12 plan is consistent: tasks match the plan document, the graph is sound, inputs exist.

These checks keep the plan honest (no dangling dependency, no scenario that verify would silently drop,
no two concurrent tasks editing the same file); they say nothing about whether any M12 task is
implemented (that is `tasks/<ID>.yaml`).
"""

from __future__ import annotations

import re
from pathlib import Path

from mlops_factory.harness.parallel import overlapping
from mlops_factory.harness.tasks import all_tasks
from mlops_factory.pathrules import match_any

ROOT = Path(__file__).resolve().parents[2]
TASKS = all_tasks(ROOT)
M12 = {i: t for i, t in TASKS.items() if t.milestone == "M12"}
EXPECTED = {"H15", "Y31", "Y32", "Y33", "Y34", "Y35", "Y36", "Y37", "Y38", "K14", "T12"}
PLAN = ROOT / "docs/dev/plan/m12.md"
ADR = ROOT / "docs/dev/adr/0077-console-visibility.md"
DESIGN = ROOT / "docs/design/17-management-console.md"
CHAIN = "H15 → Y31 → Y32 → Y33 → Y34 → Y35 → Y36 → Y37 → Y38 → K14 → T12（回帰）。"
SERIAL = ["H15", "Y31", "Y32", "Y33", "Y34", "Y35", "Y36", "Y37", "Y38", "K14"]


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
    assert planned == set(M12) == EXPECTED
    assert len(M12) == 11


def test_dependencies_are_defined_and_acyclic() -> None:
    for t in M12.values():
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

    for i in M12:
        visit(i)


def test_the_dependency_graph_has_the_planned_shape() -> None:
    assert {i: set(t.depends_on) for i, t in M12.items()} == {
        "H15": {"K13"},
        "Y31": {"H15"},
        "Y32": {"Y31"},
        "Y33": {"Y32"},
        "Y34": {"Y33"},
        "Y35": {"Y34"},
        "Y36": {"Y35"},
        "Y37": {"Y36"},
        "Y38": {"Y37"},
        "K14": {"Y38"},
        "T12": EXPECTED - {"T12"},
    }


def test_the_regression_task_is_last_and_covers_every_feature_task() -> None:
    regression = [t for t in M12.values() if t.kind == "regression"]
    assert [t.id for t in regression] == ["T12"]
    assert set(regression[0].depends_on) == set(M12) - {"T12"}
    for t in M12.values():
        assert "T12" not in t.depends_on or t.id == "T12"
        if t.id != "T12":
            assert t.id in _ancestors("T12")


def test_every_input_exists() -> None:
    """Every input of an M12 task is an existing file (none of them is created by an M12 task)."""
    for t in M12.values():
        for path in t.inputs:
            assert (ROOT / path).exists(), f"{t.id}: input {path} does not exist"


def test_a_scenario_check_is_a_test_the_task_owns() -> None:
    """A check outside the task's own test files would be narrowed away by verify (ADR-0033)."""
    for t in M12.values():
        if t.kind != "feature":
            continue
        assert t.acceptance_scenarios, t.id
        for s in t.acceptance_scenarios:
            assert s.checks, s.id
            for check in s.checks:
                path = check.split("::", 1)[0]
                assert match_any(path, t.allowed_paths), f"{s.id}: {check} is not in {t.id}'s allowed_paths"


def test_the_feature_tasks_are_one_serial_chain_so_edit_areas_never_run_concurrently() -> None:
    """The screen tasks share registration files (routes, nav, i18n index...): none may run beside another."""
    for x, a in enumerate(SERIAL):
        for b in SERIAL[x + 1 :]:
            assert a in _ancestors(b), f"{b} does not come after {a}: they could be batched together"
    # the one concurrency rule that still applies: any two M12 tasks not ordered by dependencies are disjoint
    ids = sorted(i for i in M12 if M12[i].kind != "regression")
    for x, a in enumerate(ids):
        for b in ids[x + 1 :]:
            if a in _ancestors(b) or b in _ancestors(a):
                continue
            assert not overlapping(M12[a].allowed_paths, M12[b].allowed_paths), (a, b)
    # the screen tasks do share paths: that is exactly why they must stay serial
    assert overlapping(M12["Y31"].allowed_paths, M12["Y32"].allowed_paths)


def test_the_dependency_line_and_the_index_name_the_same_chain() -> None:
    assert CHAIN in PLAN.read_text(encoding="utf-8")
    index = (ROOT / "docs/dev/PLAN.md").read_text(encoding="utf-8")
    assert "M12: 管理コンソールで全ての開発・実験・推論を表示する" in index and "plan/m12.md" in index
    assert "M12: H15 → Y31 → Y32 → Y33 → Y34 → Y35 → Y36 → Y37 → Y38 → K14 → T12（ADR-0077）" in index
    assert CHAIN.replace("（回帰）。", "") in index.replace("（ADR-0077）", "")


def test_the_plan_mirrors_the_tasks() -> None:
    """Each heading carries the YAML title, each scenario line the YAML description and its check files."""
    sections = _sections()
    assert set(sections) == set(M12)
    for tid, t in M12.items():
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
    # and the plan lists no scenario that the YAML lacks (verify would silently drop it)
    planned = set(re.findall(r"^  - ([A-Z][0-9]{2}-S[0-9]+)：", PLAN.read_text(encoding="utf-8"), re.M))
    assert planned == {s.id for t in M12.values() for s in t.acceptance_scenarios}


def test_the_plan_keeps_the_boundaries() -> None:
    plan = PLAN.read_text(encoding="utf-8")
    assert "M12でも受入評価は実行しない" in plan
    assert "開始する操作は足さない" in plan
    assert "ログインは無い" in plan
    assert "新しい依存は足さない" in plan
    assert "共有ファイル" in plan and "主セッションが統合する" in plan
    assert "`mlflow` を import せず" in plan
    assert "この文書は計画であり、実装済みを主張しない" in plan
    # the plan names the verdict words only to forbid them
    for ln in (ln for ln in plan.splitlines() if "合格" in ln):
        assert any(w in ln for w in ("使わない", "含まない", "語が無く")), ln


def test_the_adr_and_the_design_section_exist_and_state_their_status() -> None:
    adr = ADR.read_text(encoding="utf-8")
    assert adr.startswith("# ADR-0077:")
    assert "## 状態\n\n提案（実装前）" in adr
    assert "tasks/H15.yaml" in adr and "plan/m12.md" in adr
    design = DESIGN.read_text(encoding="utf-8")
    assert "## 8 M12：追加する画面（仕様。2026-11-29）" in design
    section = design.split("## 8 M12：追加する画面", 1)[1]
    assert "この節は仕様であり、実装済みの状態を主張しない" in section
    assert "ADR-0077" in section
    for sub in (
        "### 8.1 Quick",
        "### 8.2 Tracking",
        "### 8.3 Evaluations",
        "### 8.4 Development",
        "### 8.5 Data & Reports",
        "### 8.6 Inference",
        "### 8.7 Activity",
    ):
        assert sub in section, sub
    # the plan, the ADR and the design agree on the screens' routes
    for route in ("/quick", "/tracking", "/evaluations", "/data", "/activity"):
        assert route in section, route
        assert route in PLAN.read_text(encoding="utf-8"), route
