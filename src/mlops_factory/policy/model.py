"""Operation policy documents (C02): who may do what, and what evidence it needs."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from mlops_factory.contracts.base import FactoryModel, NonEmptyStr, Operation, Role

Evidence = Literal[
    "snapshot_ref",
    "candidate",
    "evaluation_contract",
    "evaluation_report_pass",
    "permit",
    "expected_route_generation",
    "budget_reservation",
    "known_safe_release",
    "reason",
    "prediction_ref",
    "review_item",
    "contract_digest",
    "new_version_and_acceptance",
]


class OperationRule(FactoryModel):
    roles: Annotated[list[Role], Field(min_length=1)]
    requires: list[Evidence] = []
    agent_paths_checked: bool = False
    egress_checked: bool = False
    denies_acceptance_data: bool = False
    allowed_while_stopped: bool = False
    description: NonEmptyStr


class OperationPolicy(FactoryModel):
    schema_version: Literal["factory.policy.operations/v1"]
    version: int
    operations: dict[Operation, OperationRule]
    acceptance_data_globs: list[NonEmptyStr]
    secret_globs: list[NonEmptyStr]
