"""H12: milestone M10 is accepted wherever a milestone is listed; contract v1 is unchanged (ADR-0074)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import get_args

from mlops_factory.contracts import tasks as task_contract
from mlops_factory.contracts.registry import schema_drift
from mlops_factory.contracts.v1_guard import TASK_MILESTONES_NOW, verify_v1
from mlops_factory.harness.tasks import all_tasks
from mlops_factory.report.coverage import MILESTONES

ROOT = Path(__file__).resolve().parents[2]
EVERY = tuple(f"M{i}" for i in range(len(task_contract.MILESTONES)))  # one list (ADR-0089)


def test_the_task_model_the_schema_the_guard_and_the_coverage_agree_on_the_milestones() -> None:
    assert get_args(task_contract.TaskSpec.model_fields["milestone"].annotation) == EVERY
    assert TASK_MILESTONES_NOW == EVERY
    assert MILESTONES == EVERY
    schema = json.loads((ROOT / "contracts/schemas/v1/task.v1.schema.json").read_text(encoding="utf-8"))
    assert tuple(schema["properties"]["milestone"]["enum"]) == EVERY


def test_the_generated_schemas_match_the_models(tmp_path: Path) -> None:
    assert not schema_drift(ROOT / "contracts/schemas/v1", tmp_path)


def test_contract_v1_still_verifies_with_the_wider_milestone_list() -> None:
    report = verify_v1(ROOT)
    assert report.ok, report


def test_the_m10_tasks_load_with_their_milestone() -> None:
    m10 = {i for i, t in all_tasks(ROOT).items() if t.milestone == "M10"}
    assert {"H12", "Y24", "Y25", "Y26", "Y27", "Y28", "K08", "K09", "T10"} <= m10


def test_no_m10_task_may_use_the_acceptance_data_or_change_the_evaluation() -> None:
    forbidden = ("acceptance", "holdout", "contracts/policy", "contracts/cases/*/evaluation")
    protected = (
        "src/mlops_factory/policy",
        "src/mlops_factory/evaluation",
        "src/mlops_factory/control",
        "tasks/",
    )
    for t in all_tasks(ROOT).values():
        if t.milestone != "M10":
            continue
        for p in t.allowed_paths:
            if t.id == "H12" and p.startswith("contracts/schemas/"):
                continue  # the milestone enum: the one contract file this task widens
            assert not any(f in p for f in forbidden), f"{t.id}: {p}"
            assert not p.startswith(protected), f"{t.id}: {p}"


def test_the_adr_keeps_the_human_boundaries() -> None:
    """ADR-0074 changes the main interface and the console language, not who decides."""
    adr = (ROOT / "docs/dev/adr/0074-claude-code-first-and-console-i18n.md").read_text(encoding="utf-8")
    for key in ("自己承認", "permit", "token", "localStorage", "Getting Startedの帯の1つだけ"):
        assert key in adr, key
    assert "lang" in adr and "ja" in adr and "en" in adr
