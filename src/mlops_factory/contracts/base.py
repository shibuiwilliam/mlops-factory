"""Shared types for contracts, manifests and events (C01).

Every document is a frozen pydantic model that forbids unknown fields.
Values that are not yet decided are an explicit `Unknown` with an owner,
the task that resolves them and the operations they block; they are never
filled with plausible guesses (docs/design/05-contracts-evidence.md).
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    WithJsonSchema,
)

from mlops_factory.canonical import digest_json

CaseId = Literal["anomaly", "fraud", "forecast", "recommendation", "vision", "nlp"]
CASES: tuple[str, ...] = ("anomaly", "fraud", "forecast", "recommendation", "vision", "nlp")
RECORD_CASES: tuple[str, ...] = (
    *CASES,
    *(f"{case}_demo" for case in CASES),
)
"""The twelve names of `RecordCaseId`, in order (a test binds the two)."""
RecordCaseId = Annotated[
    Literal[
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
    ],
    # the committed v1 schemas of the record documents (and their pinned digests) still list the six old ids:
    # the exported schema stays as it was, the model accepts both naming (V16, ADR-0086)
    WithJsonSchema({"enum": list(CASES), "type": "string"}),
]
"""The case of a RECORD (a manifest, a candidate, a release, a ledger document): any of the twelve names. The
records written before the `<case>_demo` switch (V16, ADR-0086) keep their old id and stay readable; the ones
written since carry the new id. `CaseId` and `CASES` above stay the closed enumeration of the v1 contracts
(old ids); the ids in use are `mlops_factory.caseids.ACTIVE_CASES`. The JSON Schemas of the v1 record
documents are byte-pinned and still show the six old ids: this type validates the twelve names but exports the
old schema (the models are the authority, the schema file is the v1 record of what was published)."""
OPEN_CASE_ID_PATTERN = r"^[a-z][a-z0-9_]{0,30}[a-z0-9]$"
RESERVED_CASE_IDS: frozenset[str] = frozenset(
    {
        # Python keywords and soft keywords of 3.12 that fit the pattern (a case id names a module
        # `cases/<case>`; a test checks this set covers `keyword.kwlist` and `keyword.softkwlist`)
        *("and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del", "elif"),
        *("else", "except", "finally", "for", "from", "global", "if", "import", "in", "is", "lambda"),
        *("nonlocal", "not", "or", "pass", "raise", "return", "try", "while", "with", "yield"),
        *("case", "match", "type"),
        # fixed names written beside per-case directories: `<drift>/html`, `<case-runs>/replay`, and the
        # report roots of `.factory/reports/` (batch, bench, eda, evaluation, experiment, quick)
        *("html", "replay", "batch", "bench", "eda", "evaluation", "experiment", "quick"),
        # names that read as a shared or test location rather than a case
        *("common", "shared", "test", "tests"),
    }
)


def _open_case_id(value: str) -> str:
    if value in RESERVED_CASE_IDS:
        raise ValueError(f"{value!r} is a reserved name, not a case id")
    return value


OpenCaseId = Annotated[str, StringConstraints(pattern=OPEN_CASE_ID_PATTERN), AfterValidator(_open_case_id)]
"""A case id of the versions added in M17 (V08): any lowercase name of 2..32 characters (letters, digits,
`_`; starts with a letter, ends with a letter or digit) that is not in `RESERVED_CASE_IDS`, so a case added
later (V10) is expressible without editing an enumeration. It is a subset of `Identifier`, a Python
identifier and a safe directory name; the six cases of `CASES` all match. The reserved names are checked by
the model only (a JSON Schema shows the pattern). Documents of v1 (and the M7 v2 versions) keep the closed
`CaseId`."""


NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
Identifier = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_.:\-]{0,127}$")]
Digest = Annotated[str, StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$")]
NonNegFloat = Annotated[float, Field(ge=0, allow_inf_nan=False)]
PosFloat = Annotated[float, Field(gt=0, allow_inf_nan=False)]
NonNegInt = Annotated[int, Field(ge=0)]
PosInt = Annotated[int, Field(gt=0)]
Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


def _to_utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


UtcDateTime = Annotated[AwareDatetime, AfterValidator(_to_utc)]
"""Timezone-aware datetime normalized to UTC. Naive values (timezone unknown) are rejected."""


def _rel_path(value: str) -> str:
    p = PurePosixPath(value)
    if p.is_absolute() or ".." in p.parts or value.startswith("~") or "\\" in value or not value:
        raise ValueError(f"must be a project-relative POSIX path without '..': {value!r}")
    return p.as_posix()


RelPath = Annotated[str, AfterValidator(_rel_path)]


class Role(StrEnum):
    business_owner = "business_owner"
    data_owner = "data_owner"
    model_operator = "model_operator"
    factory_admin = "factory_admin"
    reviewer = "reviewer"
    evaluation_owner = "evaluation_owner"
    agent = "agent"
    service = "service"


class Operation(StrEnum):
    """The closed set of operations. There is no free-form command operation."""

    inspect = "inspect"
    fetch = "fetch"
    submit_trial = "submit_trial"
    get_job = "get_job"
    cancel_job = "cancel_job"
    freeze = "freeze"
    evaluate = "evaluate"
    approve_release = "approve_release"
    revoke_permit = "revoke_permit"
    deploy = "deploy"
    rollback = "rollback"
    submit_batch = "submit_batch"
    append_feedback = "append_feedback"
    review = "review"
    delete_data = "delete_data"
    stop = "stop"
    change_budget = "change_budget"
    change_contract = "change_contract"
    change_evaluator = "change_evaluator"
    edit_source = "edit_source"
    egress = "egress"


class FactoryModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
        validate_default=True,
        use_enum_values=False,
        ser_json_inf_nan="strings",
    )

    def content_digest(self) -> str:
        # python-mode dump keeps datetimes/enums, so canonical.py formats them (ADR-0004)
        return digest_json(self.model_dump(mode="python", by_alias=True))


class Unknown(FactoryModel):
    """An explicitly undecided value. It must say who resolves it and what it blocks."""

    unknown: Literal[True] = True
    owner: Role
    resolution_task: Annotated[str, StringConstraints(pattern=r"^[A-Z][0-9]{2}$")]
    blocks: Annotated[list[Operation], Field(min_length=1)]
    note: NonEmptyStr


class Owner(FactoryModel):
    role: Role
    name: NonEmptyStr


class MetricSpec(FactoryModel):
    name: Identifier
    direction: Literal["maximize", "minimize"]
    unit: NonEmptyStr
    definition: NonEmptyStr


def iter_unknowns(value: Any, path: str = "$") -> Iterator[tuple[str, Unknown]]:
    """Yield (json-path, Unknown) for every unknown value inside a model."""
    if isinstance(value, Unknown):
        yield path, value
    elif isinstance(value, BaseModel):
        for name in type(value).model_fields:
            yield from iter_unknowns(getattr(value, name), f"{path}.{name}")
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from iter_unknowns(v, f"{path}.{k}")
    elif isinstance(value, list | tuple):
        for i, v in enumerate(value):
            yield from iter_unknowns(v, f"{path}[{i}]")


def blocked_operations(value: Any) -> dict[Operation, list[str]]:
    """Operations that must stop because of unknown values, with the paths that block them."""
    out: dict[Operation, list[str]] = {}
    for path, unk in iter_unknowns(value):
        for op in unk.blocks:
            out.setdefault(op, []).append(path)
    return out
