"""H10: the milestone M8 is accepted everywhere a milestone is listed; contract v1 is unchanged."""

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
# M9: H11 (ADR-0073), M10: H12 (ADR-0074), M11: H14 (ADR-0076), M12: H15 (ADR-0077)
EVERY = tuple(f"M{i}" for i in range(len(task_contract.MILESTONES)))  # one list (ADR-0089)


def test_the_task_model_the_schema_the_guard_and_the_coverage_agree_on_the_milestones() -> None:
    model = get_args(task_contract.TaskSpec.model_fields["milestone"].annotation)
    assert model == EVERY
    assert TASK_MILESTONES_NOW == EVERY
    assert MILESTONES == EVERY
    schema = json.loads((ROOT / "contracts/schemas/v1/task.v1.schema.json").read_text(encoding="utf-8"))
    assert tuple(schema["properties"]["milestone"]["enum"]) == EVERY


def test_the_generated_schemas_match_the_models(tmp_path: Path) -> None:
    drift = schema_drift(ROOT / "contracts/schemas/v1", tmp_path)
    assert not drift


def test_contract_v1_still_verifies_with_the_wider_milestone_list() -> None:
    report = verify_v1(ROOT)
    assert report.ok, report


def test_the_m8_tasks_load_with_their_milestone() -> None:
    m8 = {i for i, t in all_tasks(ROOT).items() if t.milestone == "M8"}
    assert {"H10", "Y08", "Y09", "Y10", "Y11", "K06", "T08"} <= m8
