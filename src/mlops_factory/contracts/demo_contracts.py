"""Contract versions that accept the `<case>_demo` ids (V15, M20, ADR-0086 addendum).

ADR-0086 renames the six built-in cases to `anomaly_demo`, `fraud_demo`, `forecast_demo`,
`recommendation_demo`, `vision_demo` and `nlp_demo`. The contract documents of v1 name the old ids in a
closed enumeration (`contracts.base.CaseId`) and their files and schemas are pinned, so the new ids get NEW
versions next to them, the way candidate.v3 (V08) and experiment.v2 (C03) were added:

| document | old (unchanged)          | new (this module)         |
|----------|--------------------------|---------------------------|
| business   | `factory.contract.business/v1`   | `factory.contract.business/v2`   |
| data       | `factory.contract.data/v1`       | `factory.contract.data/v2`       |
| evaluation | `factory.contract.evaluation/v1` | `factory.contract.evaluation/v2` |
| deployment | `factory.contract.deployment/v1` | `factory.contract.deployment/v2` |
| autonomy   | `factory.contract.autonomy/v1`   | `factory.contract.autonomy/v2`   |
| experiment (v1 shape)     | `factory.contract.experiment/v1` | `factory.contract.experiment/v3` |
| experiment (tuning shape) | `factory.contract.experiment/v2` | `factory.contract.experiment/v4` |

(experiment already had a v2, the tuning version of M7, so the two shapes map to v3 and v4.)

A new version has the fields of the old one and differs in exactly one way: `case` (and, for the autonomy
contract, the `cases` of every grant scope) is one of the six demo ids instead of one of the six old ids.
Each model therefore subclasses the old model and overrides `schema_version` and the case field only: every
value, rule and limit is inherited, so the new contract cannot drift from the old one. An old id in a new
document is refused with a hint naming the new id; a demo id in an old document is refused by the closed
`CaseId` of v1. Candidate v3 already takes an open case id (`OpenCaseId`), so it takes the demo ids too.

Readers name the versions they read (`registry._parse_versions`): an existing reader of the old family
refuses a new version before validating it, so nothing that reads v1 today reads a demo document by
accident. V16 makes the readers that must accept both do so explicitly.

Because of the subclassing, `isinstance(doc, EvaluationContract)` is true for a demo document too: a reader
that must tell the versions apart compares `schema_version` or the exact type, as the registry does.

These models are registered lazily in `registry.LAZY_MODELS`: importing the registry does not import this
module (a stage process that reads a contract does not load it).

Reading old records: the old id of a case stays valid in every record already written (candidates, ledger
rows, lineage documents). `record_case` maps the id of such a record to the case it belongs to under the
new naming at read time, with the table of `mlops_factory.caseids`; nothing is rewritten.
"""

from __future__ import annotations

from typing import Annotated, Any, Final, Literal

from pydantic import BeforeValidator, model_validator

from mlops_factory import caseids
from mlops_factory.contracts.base import FactoryModel
from mlops_factory.contracts.contracts import (
    ITERATIVE_CASES,
    AutonomyContract,
    BusinessContract,
    DataContract,
    DeploymentContract,
    EvaluationContract,
    ExperimentContract,
    ExperimentContractV2,
    Grant,
    Scope,
)

__all__ = [
    "ANY_CASES",
    "DEMO_CASES",
    "DEMO_CONTRACT_MODELS",
    "AnyCaseId",
    "AutonomyContractV2",
    "BusinessContractV2",
    "DataContractV2",
    "DemoCaseId",
    "DeploymentContractV2",
    "EvaluationContractV2",
    "ExperimentContractV3",
    "ExperimentContractV4",
    "GrantV2",
    "ScopeV2",
    "record_case",
]

DemoCaseIdLiteral = Literal[
    "anomaly_demo",
    "fraud_demo",
    "forecast_demo",
    "recommendation_demo",
    "vision_demo",
    "nlp_demo",
]
"""The six ids of the new versions, in the order of `contracts.base.CASES`. A test binds this list to
`caseids` (the one table of the names)."""

DEMO_CASES: Final[tuple[str, ...]] = (
    "anomaly_demo",
    "fraud_demo",
    "forecast_demo",
    "recommendation_demo",
    "vision_demo",
    "nlp_demo",
)

ANY_CASES: Final[tuple[str, ...]] = (*caseids.legacy_names(), *DEMO_CASES)
"""Every id a document of ANY version may carry: the six old ids (v1 and its siblings) and the six demo ids.
Use it to read records of both kinds; a new input names exactly one naming (`caseids.parse_input`)."""

AnyCaseId = Literal[
    "anomaly",
    "fraud",
    "forecast",
    "recommendation",
    "vision",
    "nlp",
    "anomaly_demo",
    "fraud_demo",
    "forecast_demo",
    "recommendation_demo",
    "vision_demo",
    "nlp_demo",
]
"""The twelve names, for a reader that accepts documents of both namings (a typing aid: each document
version still checks its own six)."""


def _refuse_old_id(value: Any) -> Any:
    """Before the enumeration check: an old id gets a hint naming the new one (the enumeration then
    refuses everything that is not a demo id, with its own message)."""
    if isinstance(value, str) and caseids.is_legacy_name(value):
        raise ValueError(
            f"{value!r} is the old id of this case; this version takes {caseids.canonical(value)!r}"
        )
    return value


DemoCaseId = Annotated[DemoCaseIdLiteral, BeforeValidator(_refuse_old_id)]
"""A case id of the demo versions: exactly one of the six `<case>_demo` ids (no trimming, no case
folding; an old id is refused with a hint, anything else by the enumeration)."""


def record_case(case_id: str) -> str:
    """The case an old or new record belongs to, as its new id: `fraud` and `fraud_demo` both give
    `fraud_demo`. For reading records written before the rename; the record is not changed. An unknown id
    raises `caseids.CaseIdError`."""
    return caseids.canonical(case_id)


# ---------------------------------------------------------------- the new versions
#
# Narrowing the type of `case` (and of `schema_version`) in a subclass is the point of these models, so the
# checker's `incompatible-attribute-override` is suppressed on those lines.


class BusinessContractV2(BusinessContract):
    schema_version: Literal["factory.contract.business/v2"]  # ty: ignore[incompatible-attribute-override]
    case: DemoCaseId  # ty: ignore[incompatible-attribute-override]


class DataContractV2(DataContract):
    schema_version: Literal["factory.contract.data/v2"]  # ty: ignore[incompatible-attribute-override]
    case: DemoCaseId  # ty: ignore[incompatible-attribute-override]


class EvaluationContractV2(EvaluationContract):
    """Same thresholds, caps (2 candidates per request, 10 per holdout) and `version` as the old one."""

    schema_version: Literal["factory.contract.evaluation/v2"]  # ty: ignore[incompatible-attribute-override]
    case: DemoCaseId  # ty: ignore[incompatible-attribute-override]


class DeploymentContractV2(DeploymentContract):
    schema_version: Literal["factory.contract.deployment/v2"]  # ty: ignore[incompatible-attribute-override]
    case: DemoCaseId  # ty: ignore[incompatible-attribute-override]


class ScopeV2(Scope):
    cases: list[DemoCaseId] = []  # ty: ignore[incompatible-attribute-override]


class GrantV2(Grant):
    scope: ScopeV2 = ScopeV2()


class AutonomyContractV2(AutonomyContract):
    schema_version: Literal["factory.contract.autonomy/v2"]  # ty: ignore[incompatible-attribute-override]
    case: DemoCaseId  # ty: ignore[incompatible-attribute-override]
    standing_grants: list[GrantV2]  # ty: ignore[incompatible-attribute-override]


class ExperimentContractV3(ExperimentContract):
    """The shape of experiment.v1 (no tuning section) for a demo case."""

    schema_version: Literal["factory.contract.experiment/v3"]  # ty: ignore[incompatible-attribute-override]
    case: DemoCaseId  # ty: ignore[incompatible-attribute-override]


class ExperimentContractV4(ExperimentContractV2):
    """The shape of experiment.v2 (tuning section, booster models) for a demo case."""

    schema_version: Literal["factory.contract.experiment/v4"]  # ty: ignore[incompatible-attribute-override]
    case: DemoCaseId  # ty: ignore[incompatible-attribute-override]

    @model_validator(mode="after")
    def _consistent(self) -> ExperimentContractV4:
        if not any(m.role == "baseline" for m in self.models):
            raise ValueError("experiment contract needs a baseline model")
        if len(set(self.allowed_changes)) != len(self.allowed_changes):
            raise ValueError("allowed_changes has duplicate entries")
        if self.tuning.pruner != "none" and caseids.legacy_name(self.case) not in ITERATIVE_CASES:
            raise ValueError(
                f"case {self.case!r} has no iterative model: "
                f"a pruner is allowed only for {sorted(caseids.canonical(c) for c in ITERATIVE_CASES)}"
            )
        return self


DEMO_CONTRACT_MODELS: dict[str, type[FactoryModel]] = {
    "business": BusinessContractV2,
    "data": DataContractV2,
    "experiment": ExperimentContractV3,
    "experiment_v2": ExperimentContractV4,
    "evaluation": EvaluationContractV2,
    "deployment": DeploymentContractV2,
    "autonomy": AutonomyContractV2,
}
"""Kind (as in `contracts.CONTRACT_MODELS` and `CONTRACT_V2_MODELS`) -> the model of the demo version. The
file of the kind is `contracts/cases/<case>_demo/<kind>.yaml`; the tuning shape is `experiment.v2.yaml`."""
