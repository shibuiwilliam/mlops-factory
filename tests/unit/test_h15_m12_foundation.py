"""H15: milestone M12 is accepted wherever a milestone is listed; contract v1 is unchanged (ADR-0077)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, get_args

from mlops_factory.canonical import digest_bytes, digest_file
from mlops_factory.contracts import tasks as task_contract
from mlops_factory.contracts.registry import schema_drift
from mlops_factory.contracts.v1_guard import (
    STRUCTURAL_EXCEPTIONS,
    TASK_MILESTONES_LISTED,
    TASK_MILESTONES_NOW,
    TASK_SCHEMA,
    load_v1_digests,
    verify_v1,
)
from mlops_factory.harness.tasks import all_tasks
from mlops_factory.report.coverage import MILESTONES

ROOT = Path(__file__).resolve().parents[2]
EVERY = tuple(f"M{i}" for i in range(len(task_contract.MILESTONES)))  # one list (ADR-0089)
M12_IDS = {"H15", "Y31", "Y32", "Y33", "Y34", "Y35", "Y36", "Y37", "Y38", "K14", "T12"}
SCREEN_TASKS = ("Y31", "Y32", "Y33", "Y34", "Y35", "Y36", "Y37", "Y38")
SHARED_FILES = (
    "pyproject.toml",
    "uv.lock",
    "tests/conftest.py",
    "src/mlops_factory/cli/main.py",
    "docs/dev/materials.yaml",
    "CLAUDE.md",
    "docs/dev/PLAN.md",
)
# the only places a screen task may write: the console (backend and TypeScript), its docs and its tests
SCREEN_PREFIXES = (
    "src/mlops_factory/console/",
    "console/",
    "docs/design/17-management-console.md",
    "docs/user/guides/console.md",
    "tests/",
)


def _dump(doc: dict[str, Any]) -> str:
    """The way `export_schemas` writes a schema."""
    return json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _m12() -> dict[str, task_contract.TaskSpec]:
    return {i: t for i, t in all_tasks(ROOT).items() if t.milestone == "M12"}


def test_the_task_model_the_schema_the_guard_and_the_coverage_agree_on_the_milestones() -> None:
    assert get_args(task_contract.TaskSpec.model_fields["milestone"].annotation) == EVERY
    assert TASK_MILESTONES_NOW == EVERY
    assert MILESTONES == EVERY
    schema = json.loads((ROOT / TASK_SCHEMA).read_text(encoding="utf-8"))
    assert tuple(schema["properties"]["milestone"]["enum"]) == EVERY
    assert "M12" in EVERY


def test_the_generated_schemas_match_the_models(tmp_path: Path) -> None:
    """`schema check` semantics: each committed schema equals what the models generate."""
    assert not schema_drift(ROOT / "contracts/schemas/v1", tmp_path)


def test_contract_v1_still_verifies_with_the_wider_milestone_list() -> None:
    report = verify_v1(ROOT)
    assert report.ok, report
    assert report.changed == () and report.missing == ()


def test_only_the_task_schema_differs_structurally_from_the_listed_v1_form() -> None:
    """Every listed v1 file keeps its digest, but the task schema differs only in the milestone enum."""
    assert set(STRUCTURAL_EXCEPTIONS) == {TASK_SCHEMA}
    assert EVERY[:6] == TASK_MILESTONES_LISTED
    listed = load_v1_digests()
    assert TASK_SCHEMA in listed
    for rel, digest in listed.items():
        if rel == TASK_SCHEMA:
            continue
        assert digest_file(ROOT / rel) == digest, f"{rel} changed"
    path = ROOT / TASK_SCHEMA
    assert digest_file(path) != listed[TASK_SCHEMA]  # widened in place (M0..M12), so not byte-identical
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert tuple(doc["properties"]["milestone"]["enum"]) == EVERY
    doc["properties"]["milestone"]["enum"] = list(TASK_MILESTONES_LISTED)
    assert digest_bytes(_dump(doc).encode("utf-8")) == listed[TASK_SCHEMA]  # nothing else in the file changed


def test_a_task_schema_with_another_difference_is_still_reported_as_changed(tmp_path: Path) -> None:
    """The structural check is not a blanket pass: an extra change to the task schema is `changed`."""
    listed = load_v1_digests()
    tampered = json.loads((ROOT / TASK_SCHEMA).read_text(encoding="utf-8"))
    tampered["properties"]["id"]["description"] = "tampered"
    target = tmp_path / TASK_SCHEMA
    target.parent.mkdir(parents=True)
    target.write_text(_dump(tampered), encoding="utf-8")
    assert not STRUCTURAL_EXCEPTIONS[TASK_SCHEMA](target, listed[TASK_SCHEMA])
    # and a different enum (M12 dropped) is rejected too
    narrowed = json.loads((ROOT / TASK_SCHEMA).read_text(encoding="utf-8"))
    narrowed["properties"]["milestone"]["enum"] = list(EVERY[:-1])
    target.write_text(_dump(narrowed), encoding="utf-8")
    assert not STRUCTURAL_EXCEPTIONS[TASK_SCHEMA](target, listed[TASK_SCHEMA])


def test_the_m12_tasks_load_with_their_milestone() -> None:
    assert set(_m12()) == M12_IDS
    assert len(_m12()) == 11


def test_no_m12_task_may_use_the_acceptance_data_or_change_the_evaluation() -> None:
    forbidden = ("acceptance", "holdout", "contracts/policy", "contracts/cases/*/evaluation")
    protected = (
        "src/mlops_factory/policy",
        "src/mlops_factory/evaluation",
        "src/mlops_factory/control",
        "src/mlops_factory/harness",
        "tasks/",
        ".claude/",
        "assets/audit-exceptions",
    )
    h15_contract_prefixes = ("contracts/schemas/", "src/mlops_factory/contracts/")
    for t in _m12().values():
        for p in t.allowed_paths:
            assert not any(f in p for f in forbidden), f"{t.id}: {p}"
            assert not p.startswith(protected), f"{t.id}: {p}"
            if t.id == "H15":
                # the milestone enum (as for H12, H14) and its readers: the only contract paths M12 may name
                assert "contracts/" not in p or p.startswith(h15_contract_prefixes), f"{t.id}: {p}"
            else:
                assert "contracts/" not in p, f"{t.id}: {p}"
                assert p not in SHARED_FILES, f"{t.id}: {p} is a shared file (the main session integrates it)"
    h15 = _m12()["H15"]
    assert "src/mlops_factory/report/coverage.py" in h15.allowed_paths


def test_the_screen_tasks_write_only_the_console_its_docs_and_tests() -> None:
    m12 = _m12()
    for tid in SCREEN_TASKS:
        assert m12[tid].allowed_paths, tid
        for p in m12[tid].allowed_paths:
            assert p.startswith(SCREEN_PREFIXES), f"{tid}: {p}"
    # the regression task edits nothing
    assert m12["T12"].allowed_paths == []
    assert m12["T12"].kind == "regression"


def test_the_adr_keeps_the_human_boundaries() -> None:
    """ADR-0077 adds read-only views: no start operation, no mlflow import, no verdict word."""
    adr = (ROOT / "docs/dev/adr/0077-console-visibility.md").read_text(encoding="utf-8")
    for key in (
        "提案（実装前）",
        "開始の操作は足さない",
        "ADR-0073 D-3",
        "`mode=ro`",
        "`mlflow` を import しない",
        "許可リスト",
        "`manifest.json` と `summary.json` だけを読む",
        "`text-sha256` の marker",
        "楽観的",
        "台帳に project の実体は作らない",
        "M12 でも受入評価は実行しない",
        "ログインは無い",
        "人の決定",
    ):
        assert key in adr, key
    # the word for a pass is named only to forbid it: every line that contains it also says it is not used
    lines = [ln for ln in adr.splitlines() if "合格" in ln]
    assert lines
    for ln in lines:
        assert "使わない" in ln, ln
    assert "この ADR は結果を主張しない" in adr
