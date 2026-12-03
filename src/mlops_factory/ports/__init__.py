"""Ports: the connection points between the factory and what it runs on (design 19 §2-§3, ADR-0079, P03).

A port is a `typing.Protocol` plus closed value types and the exceptions of `ports.errors`. It holds no
implementation and does no I/O; it depends on the standard library, pydantic and the kernel
(`mlops_factory.contracts`, `mlops_factory.canonical`) only. Adapters (`adapters/local`, later
`adapters/<vendor>` and plugins) implement the ports; only the composition root imports an adapter.

Every port keeps the promises listed in `ports.common` (timeout, duplicate, lost response, cancel, corrupt
bytes) or says in its docstring why one does not apply. The conformance kit in
`mlops_factory.testing.kits.ports` checks them against any adapter. The signatures are a proposal that the
tasks wrapping today's code (P04-P08) adapt.
"""

from __future__ import annotations

from mlops_factory.ports.agent import AgentCapabilities, AgentProvider, AgentRequest, AgentResult
from mlops_factory.ports.common import PROMISES, IdempotencyKey, Promise, TimeoutSeconds
from mlops_factory.ports.compute import (
    ComputeLimits,
    ComputeOutput,
    ComputeRequest,
    ComputeRunner,
    ComputeStatus,
)
from mlops_factory.ports.data_source import AssetDescriptor, AssetFile, DataSource, FetchResult
from mlops_factory.ports.errors import (
    Cancelled,
    Conflict,
    CorruptData,
    IdempotencyConflict,
    IllegalTransition,
    NotFound,
    OutcomeUnknown,
    PortError,
    PortTimeout,
    PortUnavailable,
    Refused,
    StaleVersion,
    Unsupported,
    WorkFailed,
)
from mlops_factory.ports.object_store import ObjectManifest, ObjectStore
from mlops_factory.ports.orchestrator import OrchestrationRun, Orchestrator, RunResult
from mlops_factory.ports.registry import ModelRegistry, ModelVersion
from mlops_factory.ports.secrets import Secret, SecretProvider
from mlops_factory.ports.serving import RetainedRelease, Route, ServingTarget, SlotSpec, SlotStatus
from mlops_factory.ports.state_store import (
    AuditEvent,
    JobFields,
    JobRecord,
    OutboxEntry,
    OutboxItem,
    ReservationRecord,
    StateStore,
    Submitted,
)
from mlops_factory.ports.tracking import DatasetRef, ExperimentTracker, TrackedRun, TrialUpdate

# the ten ports of design 19 §3, in its order
PORTS: tuple[str, ...] = (
    "ObjectStore",
    "StateStore",
    "Orchestrator",
    "ComputeRunner",
    "ExperimentTracker",
    "ModelRegistry",
    "ServingTarget",
    "DataSource",
    "SecretProvider",
    "AgentProvider",
)

__all__ = [
    "PORTS",
    "PROMISES",
    "AgentCapabilities",
    "AgentProvider",
    "AgentRequest",
    "AgentResult",
    "AssetDescriptor",
    "AssetFile",
    "AuditEvent",
    "Cancelled",
    "ComputeLimits",
    "ComputeOutput",
    "ComputeRequest",
    "ComputeRunner",
    "ComputeStatus",
    "Conflict",
    "CorruptData",
    "DataSource",
    "DatasetRef",
    "ExperimentTracker",
    "FetchResult",
    "IdempotencyConflict",
    "IdempotencyKey",
    "IllegalTransition",
    "JobFields",
    "JobRecord",
    "ModelRegistry",
    "ModelVersion",
    "NotFound",
    "ObjectManifest",
    "ObjectStore",
    "OrchestrationRun",
    "Orchestrator",
    "OutboxEntry",
    "OutboxItem",
    "OutcomeUnknown",
    "PortError",
    "PortTimeout",
    "PortUnavailable",
    "Promise",
    "Refused",
    "ReservationRecord",
    "RetainedRelease",
    "Route",
    "RunResult",
    "Secret",
    "SecretProvider",
    "ServingTarget",
    "SlotSpec",
    "SlotStatus",
    "StaleVersion",
    "StateStore",
    "Submitted",
    "TimeoutSeconds",
    "TrackedRun",
    "TrialUpdate",
    "Unsupported",
    "WorkFailed",
]
