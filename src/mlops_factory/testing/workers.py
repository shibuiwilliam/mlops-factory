"""Picklable worker functions for multi-process tests (spawn start method)."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def submit_job(args: tuple[str, str, dict[str, Any]]) -> str:
    from mlops_factory.control.ledger import Ledger

    path, key, payload = args
    with Ledger(Path(path)) as led:
        job, _ = led.submit_job("train", key, payload, actor="agent")
        return job.job_id


def cas_reserve(args: tuple[str, str, int]) -> str:
    from mlops_factory.control.ledger import Ledger, StaleVersion

    path, job_id, version = args
    with Ledger(Path(path)) as led:
        try:
            led.transition(job_id, "reserved", expected_version=version, actor="agent")
            return "won"
        except StaleVersion:
            return "stale"


def reserve_one(args: tuple[str, str]) -> str:
    from mlops_factory.control.budget import Budget, BudgetDenied
    from mlops_factory.control.ledger import Ledger

    path, key = args
    with Ledger(Path(path)) as led:
        try:
            Budget(led).reserve(
                ["request:r1", "profile:lite"], {"trials": 1, "wall_seconds": 600}, key=key, actor="agent"
            )
            return "reserved"
        except BudgetDenied:
            return "denied"


def claim_task(args: tuple[str, str]) -> str:
    from mlops_factory.contracts.tasks import TaskSpec
    from mlops_factory.harness.parallel import ClaimError, claim

    root, owner = args
    spec = TaskSpec.model_validate(
        {
            "schema_version": "factory.task/v1",
            "id": "R01",
            "title": "t",
            "milestone": "M1",
            "depends_on": [],
            "status": "todo",
            "owner_role": "agent",
            "allowed_paths": ["src/mlops_factory/tracking/**"],
            "inputs": [],
            "outputs": ["x"],
            "acceptance_scenarios": [{"id": "R01-S1", "description": "d", "checks": ["tests/x.py"]}],
            "verify_commands": [{"name": "pytest", "kind": "pytest", "args": ["tests/x.py"]}],
        }
    )
    try:
        claim(Path(root), spec, owner)
        return "claimed"
    except ClaimError:
        return "refused"
