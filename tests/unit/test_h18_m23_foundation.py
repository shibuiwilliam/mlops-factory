"""H18: one list of milestones, read by everything else (ADR-0089).

Planning only for M23: these checks say nothing about whether any other M23 task is implemented
(`tasks/<ID>.yaml` is canonical).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import get_args

from mlops_factory.contracts import tasks as task_contract
from mlops_factory.contracts import v1_guard
from mlops_factory.contracts.registry import schema_drift
from mlops_factory.harness.tasks import all_tasks
from mlops_factory.report import coverage

ROOT = Path(__file__).resolve().parents[2]


def test_the_list_is_contiguous_and_everything_reads_the_one_in_the_task_model() -> None:
    values = task_contract.MILESTONES
    assert values == tuple(f"M{i}" for i in range(len(values)))
    assert get_args(task_contract.TaskSpec.model_fields["milestone"].annotation) == values
    assert v1_guard.TASK_MILESTONES_NOW is values
    assert coverage.MILESTONES is values
    schema = json.loads((ROOT / v1_guard.TASK_SCHEMA).read_text(encoding="utf-8"))
    assert tuple(schema["properties"]["milestone"]["enum"]) == values


def test_no_other_module_writes_the_list_again() -> None:
    for module in (v1_guard, coverage):
        assert '"M17"' not in Path(str(module.__file__)).read_text(encoding="utf-8"), module.__name__


def test_the_generated_schemas_match_and_contract_v1_still_verifies(tmp_path: Path) -> None:
    assert not schema_drift(ROOT / "contracts/schemas/v1", tmp_path)
    report = v1_guard.verify_v1(ROOT)
    assert report.ok, report


def test_the_m23_tasks_load() -> None:
    found = sorted(i for i, t in all_tasks(ROOT).items() if t.milestone == "M23")
    assert found == ["H18", "H19", "H20", "H21", "H22", "H23", "T23"]
