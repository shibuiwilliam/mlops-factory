"""Observations, limits and the improvement case of the operations loop (L02).

An observation is what the loop is told happened at a time on its (virtual) clock. It names evidence
by digest and location, never by content:

- `drift_check`: a stored `DriftReport` (O02) and the label state of its window. The loop reads the
  report (digest verified) and its config version; the label state is declared by a replay rule
  (`replay_rule`) or computed from F01's cohorts (`f01_cohorts`).
- `label_check`: the predictions of a case and model in a time span; the loop reads F01's cohorts at
  `at` (maturity, coverage).
- `service_check`: a release operation of the case; the loop reads the release record and the route
  records (S05's switch outcome).

The identity of an observation is the digest of its document (`observation_id`), so the same
observation given twice (a replay, a restart) is processed once.

`ImprovementCase` is the document the loop records when a degradation is confirmed on mature labels:
it names a W01 improvement request (state `Contracted`), which is what the experiment loop (L01) runs
(`factory experiment run CASE --request ID`). Issuing it starts nothing: `starts_training` is false and
a person decides whether to run it.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter

from mlops_factory.contracts.base import (
    Digest,
    FactoryModel,
    Identifier,
    NonEmptyStr,
    NonNegFloat,
    NonNegInt,
    PosFloat,
    PosInt,
    Probability,
    RecordCaseId,
    RelPath,
    UtcDateTime,
)

LabelStatus = Literal["mature", "partial", "immature", "insufficient_coverage", "unknown", "not_tracked"]
OpsAction = Literal[
    "none", "quarantine", "wait_for_labels", "request_review", "improvement_case", "rollback", "escalate"
]
"""The closed set of actions. None of them trains, freezes, promotes or deploys."""
OPS_ACTIONS: tuple[str, ...] = (
    "none",
    "quarantine",
    "wait_for_labels",
    "request_review",
    "improvement_case",
    "rollback",
    "escalate",
)
SignalFamily = Literal["data_quality", "drift", "performance", "service", "labels", "unknown"]
FAMILY: dict[str, SignalFamily] = {
    "quality": "data_quality",
    "input": "drift",
    "prediction": "drift",
    "label_prior": "drift",
    "concept": "performance",
    "operational": "service",
    "route": "service",
    "labels": "labels",
    "unclassified": "unknown",
}
"""Drift, performance and service failures are separate signals (and separate incidents)."""


class DeclaredLabels(FactoryModel):
    """The label state a replay derived from F01's label rule (frame replays have no F01 records)."""

    source: Literal["replay_rule"] = "replay_rule"
    status: LabelStatus
    mature: NonNegInt = 0
    pending: NonNegInt = 0


class CoverageSpec(FactoryModel):
    """When a due cohort is mature (F01 `CoveragePolicy`): a person's decision, or a replay value."""

    min_coverage: Probability
    min_labels: PosInt = 1
    provenance: Literal["recorded_decision", "replay_value", "test_value"]


class CohortLabels(FactoryModel):
    """Compute the label state from F01's cohorts of the window's predictions at the check time."""

    source: Literal["f01_cohorts"] = "f01_cohorts"
    coverage: CoverageSpec | None = None
    """None: the case's recorded coverage decision (F01); without one the state is `unknown`."""


LabelSource = Annotated[DeclaredLabels | CohortLabels, Field(discriminator="source")]


class DriftCheck(FactoryModel):
    kind: Literal["drift_check"] = "drift_check"
    at: UtcDateTime
    """When the check was made (the window's `as_of` on the loop's clock)."""
    report: Digest
    store: RelPath | None = None
    """Project-relative root of the store the report is in (a replay workspace); None = the project."""
    labels: LabelSource


class LabelCheck(FactoryModel):
    kind: Literal["label_check"] = "label_check"
    at: UtcDateTime
    candidate: Digest | None = None
    release_id: Identifier | None = None
    start: UtcDateTime
    end: UtcDateTime
    coverage: CoverageSpec | None = None


class ServiceCheck(FactoryModel):
    kind: Literal["service_check"] = "service_check"
    at: UtcDateTime
    operation: Identifier | None = None
    """The release operation to judge; None = the latest completed operation of the current release."""


Observation = Annotated[DriftCheck | LabelCheck | ServiceCheck, Field(discriminator="kind")]
_ADAPTER: TypeAdapter[DriftCheck | LabelCheck | ServiceCheck] = TypeAdapter(Observation)


def observation_id(obs: DriftCheck | LabelCheck | ServiceCheck) -> str:
    return obs.content_digest()


def parse_observation(data: object) -> DriftCheck | LabelCheck | ServiceCheck:
    return _ADAPTER.validate_python(data)


def load_observations(path: Path) -> list[DriftCheck | LabelCheck | ServiceCheck]:
    """Observations from a JSON-lines file (one document per line, blank lines ignored)."""
    out: list[DriftCheck | LabelCheck | ServiceCheck] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(parse_observation(json.loads(line)))
    return out


def dump_observations(path: Path, observations: list[DriftCheck | LabelCheck | ServiceCheck]) -> None:
    path.write_text(
        "".join(o.model_dump_json(exclude_none=False) + "\n" for o in observations), encoding="utf-8"
    )


class OpsLimits(FactoryModel):
    """Bounds of the loop (defaults are this task's fixed values, not a person's decision)."""

    max_open_cases: PosInt = 1
    """Improvement cases of the case not closed yet (request not Stopped/Operating/Restored)."""
    max_cases: PosInt = 3
    """Improvement cases of the case, across all its streams of the same provenance, that are open or
    were issued within `case_window_hours` (no retraining storm; a rolling bound, not a lifetime cap)."""
    case_window_hours: PosFloat = 720.0
    """The rolling period of `max_cases` (loop clock)."""
    case_cooldown_hours: NonNegFloat = 168.0
    """After an improvement case, no other one for the case for this long (loop clock)."""
    service_min_requests: PosInt = 5
    """Requests the switched-to release must have answered before its outcome counts."""
    max_review_ids: PosInt = 200
    """Predictions one review request names at most (the queue selects among them)."""


class L01Input(FactoryModel):
    request_state: Literal["Contracted"] = "Contracted"
    command: NonEmptyStr
    """How a person starts the experiment loop on it (never started by the operations loop)."""


class ImprovementCase(FactoryModel):
    schema_version: Literal["factory.ops.improvement_case/v1"] = "factory.ops.improvement_case/v1"
    request_id: Identifier
    case: RecordCaseId
    loop: Identifier
    incident: Digest
    evidence: Digest
    """The concept decision key (window and label cohort): the same evidence never issues two cases,
    in any stream of the case."""
    trigger: Literal["degradation_on_mature_labels"] = "degradation_on_mature_labels"
    rule: Identifier
    report: Digest
    """The DriftReport whose concept signal shows the degradation."""
    store: RelPath | None = None
    window: Digest
    labels: Digest | None
    """The label cohort the degradation was measured on."""
    label_status: LabelStatus
    mature_labels: NonNegInt
    metric: Identifier | None
    metric_delta: float | None
    """Oriented difference to the reference (negative = worse), as the report states it."""
    threshold: float | None
    """The oriented delta below which the concept signal is a degradation (minus the config's margin)."""
    confirmed_by: list[Digest] = []
    """Reports of the earlier windows (or the raised drift windows) that confirm the incident."""
    drift_signals: list[Identifier] = []
    simulated: bool
    requires_human: Literal[True] = True
    starts_training: Literal[False] = False
    effect: Literal["proposal_only"] = "proposal_only"
    l01: L01Input
    issued_at: UtcDateTime


class Resolution(FactoryModel):
    """A person closes an incident the loop handed back (cause found, review done, case decided).
    `by`/`role` come from the person's G03 token, never from the caller's claim."""

    incident: Digest
    by: Identifier
    role: Identifier
    authenticated: Literal["g03_token"] = "g03_token"
    reason: NonEmptyStr
    at: UtcDateTime
    cancelled_effects: list[Digest] = []
    """Pending effects that had not started: cancelled by this resolution."""
    started_effects: list[Digest] = []
    """Effects already started when the person resolved: they stand, their outcome is reconciled."""


def window_span(start: datetime | None, end: datetime | None) -> dict[str, str | None]:
    from mlops_factory.canonical import format_utc

    return {
        "start": None if start is None else format_utc(start),
        "end": None if end is None else format_utc(end),
    }


__all__ = [
    "FAMILY",
    "OPS_ACTIONS",
    "CohortLabels",
    "CoverageSpec",
    "DeclaredLabels",
    "DriftCheck",
    "ImprovementCase",
    "L01Input",
    "LabelCheck",
    "LabelStatus",
    "Observation",
    "OpsAction",
    "OpsLimits",
    "Resolution",
    "ServiceCheck",
    "dump_observations",
    "load_observations",
    "observation_id",
    "parse_observation",
    "window_span",
]
