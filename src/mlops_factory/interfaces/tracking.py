"""Tracking interface shared by R01 (MLflow adapter) and R02 (candidate freeze/lineage).

Fixed by the orchestrator before R01 and R02 were developed in parallel. R01 provides an
MLflow-backed implementation; R02 depends only on this protocol (its tests use
`InMemoryTracking`). Changing this file is an orchestrator decision (ADR-0014).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

RunStatus = Literal["RUNNING", "SCHEDULED", "FINISHED", "FAILED", "KILLED"]


@dataclass(frozen=True)
class RunInfo:
    run_id: str
    experiment: str
    status: RunStatus
    tags: dict[str, str] = field(default_factory=dict)
    params: dict[str, str] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelVersionInfo:
    name: str
    version: int  # numeric registry version (never an alias)
    run_id: str
    source: str
    tags: dict[str, str] = field(default_factory=dict)


class TrackingUnavailable(ConnectionError):
    """The tracking server cannot be reached; callers keep the control ledger as the source of truth."""


@runtime_checkable
class TrackingStore(Protocol):
    """Exception contract (clarified during parallel development, ADR-0014):
    `get_run`, `get_model_version` and `resolve_alias` raise `KeyError` for an unknown run id,
    version or alias, and `TrackingUnavailable` when the store cannot be reached. Run tags use
    `factory.trial_key`; registered versions use `factory.candidate_key`."""

    def get_run(self, run_id: str) -> RunInfo: ...

    def find_runs(self, tag: str, value: str) -> list[RunInfo]: ...

    def get_model_version(self, name: str, version: int) -> ModelVersionInfo: ...

    def resolve_alias(self, name: str, alias: str) -> ModelVersionInfo: ...


class InMemoryTracking:
    """Test double implementing TrackingStore (shared by R02 tests)."""

    def __init__(self) -> None:
        self.runs: dict[str, RunInfo] = {}
        self.versions: dict[tuple[str, int], ModelVersionInfo] = {}
        self.aliases: dict[tuple[str, str], int] = {}
        self.down = False

    def _gate(self) -> None:
        if self.down:
            raise TrackingUnavailable("in-memory tracking is down")

    def add_run(self, run: RunInfo) -> None:
        self.runs[run.run_id] = run

    def add_version(self, mv: ModelVersionInfo, alias: str | None = None) -> None:
        self.versions[(mv.name, mv.version)] = mv
        if alias:
            self.aliases[(mv.name, alias)] = mv.version

    def get_run(self, run_id: str) -> RunInfo:
        self._gate()
        return self.runs[run_id]

    def find_runs(self, tag: str, value: str) -> list[RunInfo]:
        self._gate()
        return [r for r in self.runs.values() if r.tags.get(tag) == value]

    def get_model_version(self, name: str, version: int) -> ModelVersionInfo:
        self._gate()
        return self.versions[(name, version)]

    def resolve_alias(self, name: str, alias: str) -> ModelVersionInfo:
        self._gate()
        return self.versions[(name, self.aliases[(name, alias)])]
