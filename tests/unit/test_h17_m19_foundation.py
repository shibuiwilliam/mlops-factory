"""H17: milestones M19-M22 are accepted wherever a milestone is listed; contract v1 is unchanged.

Planning only: these checks say nothing about whether any M19-M22 task is implemented
(`tasks/<ID>.yaml` is canonical).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import get_args

from mlops_factory.contracts import tasks as task_contract
from mlops_factory.contracts.registry import schema_drift
from mlops_factory.contracts.v1_guard import TASK_MILESTONES_NOW, TASK_SCHEMA, verify_v1
from mlops_factory.harness.tasks import all_tasks
from mlops_factory.report.coverage import MILESTONES

ROOT = Path(__file__).resolve().parents[2]
EVERY = tuple(f"M{i}" for i in range(len(task_contract.MILESTONES)))  # one list (ADR-0089)
COUNTS = {"M19": 10, "M20": 7, "M21": 5, "M22": 7}


def test_the_task_model_the_schema_the_guard_and_the_coverage_agree_on_the_milestones() -> None:
    assert get_args(task_contract.TaskSpec.model_fields["milestone"].annotation) == EVERY
    assert TASK_MILESTONES_NOW == EVERY
    assert MILESTONES == EVERY
    schema = json.loads((ROOT / TASK_SCHEMA).read_text(encoding="utf-8"))
    assert tuple(schema["properties"]["milestone"]["enum"]) == EVERY


def test_the_generated_schemas_match_the_models(tmp_path: Path) -> None:
    assert not schema_drift(ROOT / "contracts/schemas/v1", tmp_path)


def test_contract_v1_still_verifies_with_the_wider_milestone_list() -> None:
    report = verify_v1(ROOT)
    assert report.ok, report
    assert report.changed == () and report.missing == ()


def test_the_new_tasks_load_with_their_milestones() -> None:
    found = {m: 0 for m in COUNTS}
    for t in all_tasks(ROOT).values():
        if t.milestone in found:
            found[t.milestone] += 1
    assert found == COUNTS
