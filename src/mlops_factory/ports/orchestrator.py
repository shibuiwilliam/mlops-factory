"""Orchestrator: runs a pipeline plan to its end (design 19 §3; today `pipelines` and `orchestration` on
Temporal).

The orchestrator defines and runs the DAG only. Budgets, approvals and the job state stay in the
StateStore (the ledger is canonical); training is not retried automatically (ADR-0068).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, Protocol, runtime_checkable

from pydantic import JsonValue

from mlops_factory.contracts.base import Digest, FactoryModel
from mlops_factory.ports.common import IdempotencyKey

RunState = Literal["running", "succeeded", "failed", "cancelled"]


class OrchestrationRun(FactoryModel):
    """One run of a plan; `run_id` is the orchestrator's handle for it."""

    run_id: str
    key: IdempotencyKey
    plan_digest: Digest
    state: RunState
    failure_class: str | None = None


class RunResult(FactoryModel):
    """The outputs of a succeeded run, by digest (the bytes are in the ObjectStore)."""

    run_id: str
    outputs: dict[str, Digest]


@runtime_checkable
class Orchestrator(Protocol):
    """Promises:

    - `timeout`: every operation honours `timeout_s` (`PortTimeout`); `result` waits at most `timeout_s`
      for the run to end.
    - `duplicate`: `start` with the same key and the same plan digest returns the existing run and starts
      nothing, also after a restart (the key is the durable run id - today the Temporal workflow id); the
      same key with another plan raises `IdempotencyConflict`.
    - `lost_response`: after `OutcomeUnknown` from `start`, start again with the same key (one run), or
      read with `describe`.
    - `cancel`: `cancel` is idempotent; a cancelled run stays `cancelled`, and `result` raises `Cancelled`
      for it even if a step finishes later. A run that already ended is returned unchanged.
    - `corrupt`: `start` re-computes the canonical digest of `plan` and raises `CorruptData` when it is not
      `plan_digest`; nothing is started then.

    `result` raises `WorkFailed` for a failed run. Unknown run ids raise `NotFound`.
    """

    def start(
        self,
        plan: Mapping[str, JsonValue],
        *,
        plan_digest: Digest,
        key: IdempotencyKey,
        timeout_s: float,
    ) -> OrchestrationRun: ...

    def describe(self, run_id: str, *, timeout_s: float) -> OrchestrationRun: ...

    def cancel(self, run_id: str, *, reason: str, timeout_s: float) -> OrchestrationRun: ...

    def result(self, run_id: str, *, timeout_s: float) -> RunResult: ...
