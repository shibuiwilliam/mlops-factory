"""StateStore: jobs, budget reservations, the audit chain and the outbox (design 19 §3).

Today this is `control/ledger.py` and `control/budget.py` (SQLite). M14 defines the port only; the ledger
stays local and canonical (design 19 §5), and no remote implementation is planned. The job states and
transitions below are those of `control.ledger` (a test keeps the two equal).

Differences from today's code, to be closed by whoever implements the port (none in M14):

- `record` takes an idempotency key; `Ledger.record` has none (a re-sent event is appended twice today).
- `outbox_put` with the same (kind, entity_id) and another payload raises `IdempotencyConflict`; today's
  `Ledger.outbox_put` is `INSERT OR IGNORE` and silently keeps the first payload.
- `transition(..., outbox=...)` writes outbox entries in the same transaction as the state change. Today
  that atomicity exists only inside a caller's `write_tx` (`outbox_put` "inserts inside the caller's
  transaction", W04); a standalone `outbox_put` is atomic with nothing else.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Literal, Protocol, runtime_checkable

from pydantic import Field, JsonValue

from mlops_factory.contracts.base import Digest, FactoryModel, NonNegInt
from mlops_factory.contracts.manifests import FailureClass
from mlops_factory.ports.common import IdempotencyKey

JobState = Literal["planned", "reserved", "running", "succeeded", "failed", "cancelled", "lost"]
TERMINAL_JOB_STATES: frozenset[JobState] = frozenset({"succeeded", "failed", "cancelled"})
JOB_TRANSITIONS: Mapping[JobState, frozenset[JobState]] = {
    "planned": frozenset({"reserved", "cancelled", "failed"}),
    "reserved": frozenset({"running", "cancelled", "failed", "lost"}),
    "running": frozenset({"succeeded", "failed", "cancelled", "lost"}),
    "lost": frozenset({"succeeded", "failed"}),
    "succeeded": frozenset(),
    "failed": frozenset(),
    "cancelled": frozenset(),
}
ReservationState = Literal["reserved", "committed", "released"]
OutboxState = Literal["pending", "done", "failed"]


class JobFields(FactoryModel):
    """Bookkeeping written with a transition (the ledger's `JOB_FIELDS`); None leaves a field as it is."""

    pid: int | None = None
    pid_create_time: float | None = None
    exit_code: int | None = None
    failure_class: FailureClass | None = None
    result: dict[str, JsonValue] | None = None  # the ledger's `result_json`
    external_run_id: str | None = None


class JobRecord(FactoryModel):
    """One job as the store holds it (its payload is referred to by digest only)."""

    job_id: str
    operation: str
    idempotency_key: IdempotencyKey
    payload_digest: Digest
    state: JobState
    version: NonNegInt
    cancel_requested: bool = False
    pid: int | None = None
    exit_code: int | None = None
    failure_class: FailureClass | None = None
    result: dict[str, JsonValue] | None = None


class Submitted(FactoryModel):
    """The result of `submit`: the job, and whether this call created it."""

    job: JobRecord
    created: bool


class ReservationRecord(FactoryModel):
    reservation_id: str
    idempotency_key: IdempotencyKey
    state: ReservationState
    scopes: tuple[str, ...]
    amounts: dict[str, float]


class AuditEvent(FactoryModel):
    """One appended audit event; `event_id` grows by one per event."""

    event_id: int = Field(ge=1)
    entity: str
    entity_id: str
    kind: str
    actor: str


class OutboxEntry(FactoryModel):
    """An outbox entry to write; (kind, entity_id) names it."""

    kind: str
    entity_id: str
    payload: dict[str, JsonValue]


class OutboxItem(FactoryModel):
    item_id: int = Field(ge=1)
    kind: str
    entity_id: str
    payload: dict[str, JsonValue]
    state: OutboxState


@runtime_checkable
class StateStore(Protocol):
    """Promises:

    - `timeout`: every operation honours `timeout_s` (`PortTimeout`).
    - `duplicate`: `submit` with the same (operation, key) and the same payload returns the existing job
      with `created=False`; with another payload it raises `IdempotencyConflict`. The same holds for
      `reserve` (key; amounts and scopes are the request), `record` (key; entity, kind and detail are the
      request) and `outbox_put` ((kind, entity_id); payload is the request). `settle` charges once: a
      second call returns False.
    - `lost_response`: re-send with the same key. A `transition` is a compare-and-swap on
      `expected_version`; after `OutcomeUnknown` read the job with `get`: the transition was applied iff
      the job is at `to_state` with version `expected_version + 1` (its `outbox` entries were then written
      with it, exactly once). A re-sent transition raises `StaleVersion` and applies nothing. The checks run
      in the ledger's order: a terminal job first (`IllegalTransition`, a late result), then the version
      (`StaleVersion`: a loser of a race sees "stale", not "illegal"), then the transition table
      (`IllegalTransition`).
    - `cancel`: `request_cancel` cancels a planned or reserved job at once and marks a running job with
      `cancel_requested` (its runner then records `cancelled` or `lost`); it is idempotent, and a terminal
      job is returned unchanged. A transition out of a terminal state raises `IllegalTransition` (a late
      result after cancel is never accepted).
    - `corrupt`: audit events are hash-chained; `verify_chain` returns the ids of events whose stored
      bytes no longer match the chain (empty when intact).

    Budget (today's `Budget.reserve`, `BudgetDenied` -> `Refused`): a reservation is refused when the kill
    switch is on, when a scope or a dimension has no limit ("information missing"), when it would exceed a
    limit, or when an earlier settlement left a paid dimension's cost `unknown` in that scope (new paid
    work is refused until a person resolves it). Unknown ids raise `NotFound`; a negative amount raises
    `Refused`; settling a released reservation raises `IllegalTransition`.
    """

    def submit(
        self,
        operation: str,
        key: IdempotencyKey,
        payload: Mapping[str, JsonValue],
        *,
        actor: str,
        timeout_s: float,
    ) -> Submitted:
        """Create a `planned` job, or return the existing one for the same key and payload."""
        ...

    def get(self, job_id: str, *, timeout_s: float) -> JobRecord: ...

    def transition(
        self,
        job_id: str,
        to_state: JobState,
        *,
        expected_version: int,
        actor: str,
        reason: str,
        fields: JobFields | None = None,
        outbox: Sequence[OutboxEntry] = (),
        timeout_s: float,
    ) -> JobRecord:
        """Move the job to `to_state` if it is still at `expected_version` (the version grows by one),
        writing `fields` and the `outbox` entries in the same transaction."""
        ...

    def request_cancel(self, job_id: str, *, actor: str, reason: str, timeout_s: float) -> JobRecord: ...

    def reserve(
        self,
        scopes: Iterable[str],
        amounts: Mapping[str, float],
        *,
        key: IdempotencyKey,
        actor: str,
        job_id: str | None = None,
        timeout_s: float,
    ) -> ReservationRecord: ...

    def settle(
        self,
        reservation_id: str,
        actual: Mapping[str, float],
        *,
        unknown: Iterable[str] = (),
        actor: str,
        timeout_s: float,
    ) -> bool:
        """Record the actual usage once; False if it was settled before (no double charge). Dimensions in
        `unknown` had no measurable cost; a paid one among them blocks new paid reservations in the
        reservation's scopes."""
        ...

    def release(self, reservation_id: str, *, actor: str, reason: str, timeout_s: float) -> ReservationState:
        """Release an open reservation; a settled or released one is returned as it is."""
        ...

    def record(
        self,
        entity: str,
        entity_id: str,
        kind: str,
        *,
        key: IdempotencyKey,
        actor: str,
        detail: Mapping[str, JsonValue],
        timeout_s: float,
    ) -> AuditEvent:
        """Append one audit event (once per key)."""
        ...

    def verify_chain(self, *, timeout_s: float) -> list[int]: ...

    def outbox_put(self, entry: OutboxEntry, *, timeout_s: float) -> OutboxItem:
        """Write one outbox entry on its own (atomic with nothing else; use `transition(outbox=...)` to
        tie an entry to a state change)."""
        ...

    def outbox_pending(self, kind: str | None, *, timeout_s: float) -> list[OutboxItem]: ...

    def outbox_done(self, item_id: int, state: OutboxState, *, timeout_s: float) -> OutboxItem: ...
