"""In-memory fakes of the ten ports (P03). Development only; the product never imports them.

Each fake implements its port the way today's implementation behaves (the module named in the port's
docstring), plus the fault hooks of its conformance harness (`stall_next`, `late_next`, `lose_next`,
`restart`, `effects`, and the port's own hooks such as `corrupt`); `port` returns the fake itself. A fake
built with `broken=<mutation>` violates exactly that promise, so the conformance kit can be shown to catch
it (the mutation test of P03-S2). `restart()` models a restart of the adapter over the same durable state:
what today's code keeps durably (ledger rows, MLflow tags, slot records) survives it; the `volatile_keys`
mutation keeps its idempotency names in memory only and loses them.

State lives in memory; the only files a fake touches are the ones its port's signature names (source files
given to `ObjectStore.put` and the `dest` of `materialize`).
"""

from __future__ import annotations

import json
import re
import shutil
import threading
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, NoReturn

from pydantic import JsonValue, SecretStr

from mlops_factory.canonical import canonical_bytes, digest_bytes, digest_json, sha256_hex
from mlops_factory.ports.agent import (
    AgentCapabilities,
    AgentErrorClass,
    AgentFeature,
    AgentProvider,
    AgentRequest,
    AgentResult,
)
from mlops_factory.ports.compute import (
    ComputeOutput,
    ComputeRequest,
    ComputeRunner,
    ComputeState,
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
    PortTimeout,
    Refused,
    StaleVersion,
    Unsupported,
    WorkFailed,
)
from mlops_factory.ports.object_store import ObjectManifest, ObjectStore
from mlops_factory.ports.orchestrator import OrchestrationRun, Orchestrator, RunResult
from mlops_factory.ports.registry import CANDIDATE_KEY_TAG, ModelRegistry, ModelVersion
from mlops_factory.ports.secrets import Secret, SecretProvider
from mlops_factory.ports.serving import (
    RetainedRelease,
    Route,
    ServingTarget,
    SlotName,
    SlotSpec,
    SlotState,
    SlotStatus,
)
from mlops_factory.ports.state_store import (
    JOB_TRANSITIONS,
    TERMINAL_JOB_STATES,
    AuditEvent,
    JobFields,
    JobRecord,
    JobState,
    OutboxEntry,
    OutboxItem,
    OutboxState,
    ReservationRecord,
    ReservationState,
    StateStore,
    Submitted,
)
from mlops_factory.ports.tracking import (
    RESERVED_TAG_PREFIXES,
    RESOURCE_METRICS,
    TERMINAL_TRACKED,
    TRIAL_KEY_TAG,
    ExperimentTracker,
    TrackedRun,
    TrialUpdate,
)
from mlops_factory.testing.kits.ports.conformance import (
    AgentProviderHarness,
    ComputeRunnerHarness,
    DataSourceHarness,
    ExperimentTrackerHarness,
    ModelRegistryHarness,
    ObjectStoreHarness,
    OrchestratorHarness,
    SecretProviderHarness,
    ServingTargetHarness,
    StateStoreHarness,
)
from mlops_factory.testing.kits.ports.faults import STALL_S, Faults, Mutation

GENESIS = "0" * 64
MANIFEST = "OBJECT_MANIFEST.json"  # the reserved member name of objects.py
PAID_DIMENSIONS = frozenset({"llm_usd_estimated"})  # today's Budget default
UPSTREAMS: dict[SlotName, str] = {"blue": "http://127.0.0.1:8101", "green": "http://127.0.0.1:8102"}
_RUN_ID = re.compile(r"^[0-9a-f]{32}$")


def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:16]}"


def _wait_and_time_out(what: str, timeout_s: float) -> NoReturn:
    """A fake cannot wait for work it drives itself: it waits out the limit (bounded) and times out."""
    time.sleep(min(timeout_s, STALL_S))
    raise PortTimeout(f"{what}: not done within {timeout_s} s")


def _publish(dest: Path, files: Mapping[str, bytes]) -> None:
    """Write `files` into a fresh sibling directory and rename it to `dest` (all or nothing)."""
    if dest.exists():
        raise Refused(f"{dest} exists")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.tmp-{uuid.uuid4().hex}"
    try:
        for rel, data in files.items():
            p = tmp / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        tmp.rename(dest)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class _Fake:
    """The fault hooks every harness has."""

    def __init__(self, broken: Mutation | None = None) -> None:
        self.faults = Faults(broken)
        self.broken = broken
        self._lock = threading.RLock()
        self._volatile: list[dict[Any, Any]] = []

    def _names(self, index: dict[Any, Any]) -> dict[Any, Any]:
        """Register an idempotency index that the `volatile_keys` mutation keeps in memory only."""
        self._volatile.append(index)
        return index

    def restart(self) -> None:
        """The adapter restarts over the same durable state."""
        if self.broken == "volatile_keys":
            for index in self._volatile:
                index.clear()

    def stall_next(self, op: str) -> None:
        self.faults.stall_next(op)

    def late_next(self, op: str) -> None:
        self.faults.late_next(op)

    def lose_next(self, op: str) -> None:
        self.faults.lose_next(op)

    def effects(self, kind: str) -> int:
        return self.faults.effects(kind)


# ============================================================================== ObjectStore


class FakeObjectStore(_Fake):
    """Members are held as bytes; the digest scheme is the one of `objects.py`."""

    def __init__(self, broken: Mutation | None = None) -> None:
        super().__init__(broken)
        # digest -> (member bytes, meta, member digests recorded at put)
        self._objects: dict[str, tuple[dict[str, bytes], dict[str, JsonValue], dict[str, str]]] = {}

    @property
    def port(self) -> ObjectStore:
        return self

    def corrupt(self, digest: str) -> None:
        members = self._objects[digest][0]
        first = sorted(members)[0]
        members[first] = members[first] + b"\x00"

    def put(self, files: Mapping[str, Path], *, meta: Mapping[str, JsonValue], timeout_s: float) -> str:
        self.faults.enter("put", timeout_s)
        if not files:
            raise Refused("an object needs at least one file")
        members: dict[str, bytes] = {}
        for rel, src in sorted(files.items()):
            p = PurePosixPath(rel)
            if not rel or p.is_absolute() or ".." in p.parts or rel == MANIFEST:
                raise Refused(f"invalid object member name {rel!r}")
            members[rel] = src.read_bytes()
        body_meta = dict(meta)
        if self.broken == "duplicate":
            body_meta["written"] = uuid.uuid4().hex  # mutation: the address is not the content
        entries = {rel: digest_bytes(data) for rel, data in members.items()}
        digest = digest_json({"files": entries, "meta": body_meta})
        with self._lock:
            if digest in self._objects:
                self._checked(digest)  # as objects.put: the existing object is verified, never repaired
            else:
                self._objects[digest] = (members, body_meta, entries)
                self.faults.effect("object")
        self.faults.leave("put", timeout_s, forget=lambda: self._objects.pop(digest, None))
        return digest

    def exists(self, digest: str, *, timeout_s: float) -> bool:
        self.faults.enter("exists", timeout_s)
        return digest in self._objects

    def _checked(self, digest: str) -> ObjectManifest:
        if digest not in self._objects:
            raise NotFound(f"object {digest} not found")
        members, meta, entries = self._objects[digest]
        if self.broken != "corrupt":
            if digest_json({"files": entries, "meta": meta}) != digest:
                raise CorruptData(f"object {digest}: manifest does not match its digest")
            if set(members) != set(entries):
                raise CorruptData(f"object {digest}: missing or unexpected members")
            bad = sorted(rel for rel, data in members.items() if digest_bytes(data) != entries[rel])
            if bad:
                raise CorruptData(f"object {digest}: {bad} digest mismatch")
        return ObjectManifest(digest=digest, files=dict(entries), meta=dict(meta))

    def verify(self, digest: str, *, timeout_s: float) -> ObjectManifest:
        self.faults.enter("verify", timeout_s)
        return self._checked(digest)

    def materialize(self, digest: str, dest: Path, *, timeout_s: float) -> ObjectManifest:
        self.faults.enter("materialize", timeout_s)
        manifest = self._checked(digest)
        _publish(dest, self._objects[digest][0])
        return manifest


# ============================================================================== StateStore


class FakeStateStore(_Fake):
    """`control.ledger` and `control.budget` in memory (with the port's keyed `record` and checked outbox)."""

    def __init__(self, broken: Mutation | None = None) -> None:
        super().__init__(broken)
        self._jobs: dict[str, JobRecord] = {}
        self._job_keys: dict[tuple[str, str], str] = self._names({})
        self._reservations: dict[str, ReservationRecord] = {}
        self._reservation_keys: dict[str, str] = self._names({})
        self._charges: dict[str, tuple[dict[str, float], frozenset[str]]] = {}
        self._limits: dict[str, dict[str, float]] = {}
        self._stopped = False
        self._events: list[dict[str, Any]] = []
        self._event_keys: dict[str, tuple[int, str]] = self._names({})
        self._outbox: dict[int, OutboxItem] = {}
        self._outbox_keys: dict[tuple[str, str], int] = self._names({})

    @property
    def port(self) -> StateStore:
        return self

    def tamper_event(self, event_id: int) -> None:
        """Change a stored event's bytes without going through the store (as an edit of the file would)."""
        self._events[event_id - 1]["detail"] = {"tampered": True}

    def set_limits(self, scope: str, limits: Mapping[str, float]) -> None:
        """Install a scope's budget (today `Budget.set_limits` from the policy)."""
        self._limits[scope] = dict(limits)

    def set_stop(self, on: bool) -> None:
        """The kill switch (today the `stop` flag)."""
        self._stopped = on

    # ---------------------------------------------------------------- audit chain

    @staticmethod
    def _hash(body: Mapping[str, Any], prev: str) -> str:
        return sha256_hex(canonical_bytes({**body, "prev": prev}))

    def _append(
        self, entity: str, entity_id: str, kind: str, actor: str, detail: Mapping[str, Any]
    ) -> AuditEvent:
        body = {
            "event_id": len(self._events) + 1,
            "entity": entity,
            "entity_id": entity_id,
            "kind": kind,
            "actor": actor,
            "detail": dict(detail),
        }
        prev = self._events[-1]["hash"] if self._events else GENESIS
        self._events.append({**body, "prev": prev, "hash": self._hash(body, prev)})
        self.faults.effect("event")
        return AuditEvent(
            event_id=body["event_id"], entity=entity, entity_id=entity_id, kind=kind, actor=actor
        )

    def verify_chain(self, *, timeout_s: float) -> list[int]:
        self.faults.enter("verify_chain", timeout_s)
        if self.broken == "corrupt":
            return []  # mutation: trusts the stored hashes without re-computing them
        bad: list[int] = []
        prev = GENESIS
        for e in self._events:
            body = {k: e[k] for k in ("event_id", "entity", "entity_id", "kind", "actor", "detail")}
            if e["prev"] != prev or e["hash"] != self._hash(body, prev):
                bad.append(int(e["event_id"]))
            prev = e["hash"]
        return bad

    def record(
        self,
        entity: str,
        entity_id: str,
        kind: str,
        *,
        key: str,
        actor: str,
        detail: Mapping[str, JsonValue],
        timeout_s: float,
    ) -> AuditEvent:
        self.faults.enter("record", timeout_s)
        request = digest_json(
            {"entity": entity, "entity_id": entity_id, "kind": kind, "detail": dict(detail)}
        )
        with self._lock:
            known = self._event_keys.get(key)
            if known is not None and self.broken != "duplicate":
                event_id, digest = known
                if digest != request:
                    raise IdempotencyConflict(f"audit key {key}: a different event")
                e = self._events[event_id - 1]
                return AuditEvent(
                    event_id=event_id, entity=entity, entity_id=entity_id, kind=kind, actor=e["actor"]
                )
            event = self._append(entity, entity_id, kind, actor, detail)
            self._event_keys[key] = (event.event_id, request)
        self.faults.leave("record", timeout_s, forget=lambda: self._event_keys.pop(key, None))
        return event

    # ---------------------------------------------------------------- jobs

    def submit(
        self, operation: str, key: str, payload: Mapping[str, JsonValue], *, actor: str, timeout_s: float
    ) -> Submitted:
        self.faults.enter("submit", timeout_s)
        digest = digest_json(dict(payload))
        with self._lock:
            known = self._job_keys.get((operation, key))
            if known is not None and self.broken != "duplicate":
                job = self._jobs[known]
                if job.payload_digest != digest:
                    raise IdempotencyConflict(f"{operation}/{key}: different payload for the same key")
                return Submitted(job=job, created=False)
            job = JobRecord(
                job_id=_new_id("job"),
                operation=operation,
                idempotency_key=key,
                payload_digest=digest,
                state="planned",
                version=0,
            )
            self._jobs[job.job_id] = job
            self._job_keys[(operation, key)] = job.job_id
            self.faults.effect("job")
            self._append("job", job.job_id, "created", actor, {"payload_digest": digest})
        self.faults.leave("submit", timeout_s, forget=lambda: self._job_keys.pop((operation, key), None))
        return Submitted(job=job, created=True)

    def _job(self, job_id: str) -> JobRecord:
        if job_id not in self._jobs:
            raise NotFound(f"unknown job {job_id}")
        return self._jobs[job_id]

    def get(self, job_id: str, *, timeout_s: float) -> JobRecord:
        self.faults.enter("get", timeout_s)
        return self._job(job_id)

    def _move(
        self, job: JobRecord, to_state: JobState, actor: str, reason: str, update: Mapping[str, Any]
    ) -> JobRecord:
        new = job.model_copy(update={"state": to_state, "version": job.version + 1, **update})
        self._jobs[job.job_id] = new
        self._append("job", job.job_id, "transition", actor, {"to": to_state, "reason": reason})
        return new

    def _outbox_insert(self, entries: Sequence[OutboxEntry]) -> list[OutboxItem]:
        """Insert entries (all checked first, so a conflict writes none of them)."""
        fresh: list[OutboxEntry] = []
        found: list[OutboxItem] = []
        for entry in entries:
            known = self._outbox_keys.get((entry.kind, entry.entity_id))
            if known is not None and self.broken != "duplicate":
                item = self._outbox[known]
                if item.payload != entry.payload:
                    raise IdempotencyConflict(f"outbox {entry.kind}/{entry.entity_id}: a different payload")
                found.append(item)
            else:
                fresh.append(entry)
        for entry in fresh:
            item = OutboxItem(
                item_id=len(self._outbox) + 1,
                kind=entry.kind,
                entity_id=entry.entity_id,
                payload=dict(entry.payload),
                state="pending",
            )
            self._outbox[item.item_id] = item
            self._outbox_keys[(entry.kind, entry.entity_id)] = item.item_id
            self.faults.effect("outbox")
            found.append(item)
        return found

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
        self.faults.enter("transition", timeout_s)
        with self._lock:
            job = self._job(job_id)
            if job.state in TERMINAL_JOB_STATES:
                raise IllegalTransition(f"{job_id} is already {job.state}; refusing {to_state}")
            if job.version != expected_version:
                raise StaleVersion(f"{job_id}: expected version {expected_version}, found {job.version}")
            if to_state not in JOB_TRANSITIONS[job.state]:
                raise IllegalTransition(f"{job_id}: {job.state} -> {to_state} is not allowed")
            update = {} if fields is None else fields.model_dump(exclude_none=True)
            update.pop("pid_create_time", None)
            update.pop("external_run_id", None)
            self._outbox_insert(outbox)
            new = self._move(job, to_state, actor, reason, update)
        self.faults.leave("transition", timeout_s)
        return new

    def request_cancel(self, job_id: str, *, actor: str, reason: str, timeout_s: float) -> JobRecord:
        self.faults.enter("request_cancel", timeout_s)
        with self._lock:
            job = self._job(job_id)
            if job.state in TERMINAL_JOB_STATES or job.cancel_requested:
                return job
            if job.state in ("planned", "reserved") and self.broken != "cancel":
                update = {"cancel_requested": True, "failure_class": "cancelled"}
                return self._move(job, "cancelled", actor, reason, update)
            # running (or the mutation: a planned job is only marked and stays planned)
            new = job.model_copy(update={"cancel_requested": True, "version": job.version + 1})
            self._jobs[job_id] = new
            self._append("job", job_id, "cancel_requested", actor, {"reason": reason})
            return new

    # ---------------------------------------------------------------- budget

    def _usage(self, scope: str) -> tuple[dict[str, float], set[str]]:
        totals: dict[str, float] = {}
        unknown: set[str] = set()
        for r in self._reservations.values():
            if scope not in r.scopes or r.state == "released":
                continue
            actual, unknown_dims = self._charges.get(r.reservation_id, (r.amounts, frozenset()))
            for k, v in actual.items():
                totals[k] = totals.get(k, 0.0) + v
            unknown |= unknown_dims
        return totals, unknown

    def reserve(
        self,
        scopes: Iterable[str],
        amounts: Mapping[str, float],
        *,
        key: str,
        actor: str,
        job_id: str | None = None,
        timeout_s: float,
    ) -> ReservationRecord:
        self.faults.enter("reserve", timeout_s)
        scopes_t = tuple(sorted(set(scopes)))
        amounts_d = {k: float(v) for k, v in amounts.items()}
        if not scopes_t or not amounts_d or any(v < 0 for v in amounts_d.values()):
            raise Refused("a reservation needs a scope and non-negative amounts")
        with self._lock:
            known = self._reservation_keys.get(key)
            if known is not None and self.broken != "duplicate":
                r = self._reservations[known]
                if (r.scopes, r.amounts) != (scopes_t, amounts_d):
                    raise IdempotencyConflict(f"reservation {key}: a different request")
                return r
            if self._stopped:
                raise Refused("kill switch active: no new reservations")
            for scope in scopes_t:
                limits = self._limits.get(scope)
                if limits is None:
                    raise Refused(f"no budget defined for {scope}: refusing (information missing)")
                used, unknown = self._usage(scope)
                for dim, amt in amounts_d.items():
                    if dim not in limits:
                        raise Refused(f"{scope} has no limit for {dim}: refusing (information missing)")
                    if dim in PAID_DIMENSIONS and dim in unknown:
                        raise Refused(f"{scope}: earlier {dim} cost is unknown; new paid work is refused")
                    if used.get(dim, 0.0) + amt > limits[dim] + 1e-12:
                        raise Refused(f"{scope}: {dim} {used.get(dim, 0.0)} + {amt} exceeds {limits[dim]}")
            r = ReservationRecord(
                reservation_id=_new_id("res"),
                idempotency_key=key,
                state="reserved",
                scopes=scopes_t,
                amounts=amounts_d,
            )
            self._reservations[r.reservation_id] = r
            self._reservation_keys[key] = r.reservation_id
            self.faults.effect("reservation")
            self._append("reservation", r.reservation_id, "reserved", actor, {"amounts": dict(amounts_d)})
        self.faults.leave("reserve", timeout_s, forget=lambda: self._reservation_keys.pop(key, None))
        return r

    def _reservation(self, reservation_id: str) -> ReservationRecord:
        if reservation_id not in self._reservations:
            raise NotFound(f"unknown reservation {reservation_id}")
        return self._reservations[reservation_id]

    def settle(
        self,
        reservation_id: str,
        actual: Mapping[str, float],
        *,
        unknown: Iterable[str] = (),
        actor: str,
        timeout_s: float,
    ) -> bool:
        self.faults.enter("settle", timeout_s)
        with self._lock:
            r = self._reservation(reservation_id)
            if r.state == "committed" and self.broken != "duplicate":
                return False
            if r.state == "released":
                raise IllegalTransition(f"{reservation_id} was released; it cannot be settled")
            self._reservations[reservation_id] = r.model_copy(update={"state": "committed"})
            self._charges[reservation_id] = ({k: float(v) for k, v in actual.items()}, frozenset(unknown))
            self.faults.effect("charge")
            self._append("reservation", reservation_id, "settled", actor, {"actual": dict(actual)})
        self.faults.leave("settle", timeout_s)
        return True

    def release(self, reservation_id: str, *, actor: str, reason: str, timeout_s: float) -> ReservationState:
        self.faults.enter("release", timeout_s)
        with self._lock:
            r = self._reservation(reservation_id)
            if r.state != "reserved":
                return r.state
            self._reservations[reservation_id] = r.model_copy(update={"state": "released"})
            self._append("reservation", reservation_id, "released", actor, {"reason": reason})
        return "released"

    # ---------------------------------------------------------------- outbox

    def outbox_put(self, entry: OutboxEntry, *, timeout_s: float) -> OutboxItem:
        self.faults.enter("outbox_put", timeout_s)
        with self._lock:
            (item,) = self._outbox_insert([entry])
        self.faults.leave("outbox_put", timeout_s)
        return item

    def outbox_pending(self, kind: str | None, *, timeout_s: float) -> list[OutboxItem]:
        self.faults.enter("outbox_pending", timeout_s)
        return [i for i in self._outbox.values() if i.state == "pending" and kind in (None, i.kind)]

    def outbox_done(self, item_id: int, state: OutboxState, *, timeout_s: float) -> OutboxItem:
        self.faults.enter("outbox_done", timeout_s)
        if item_id not in self._outbox:
            raise NotFound(f"unknown outbox item {item_id}")
        item = self._outbox[item_id].model_copy(update={"state": state})
        self._outbox[item_id] = item
        return item


# ============================================================================== Orchestrator


class FakeOrchestrator(_Fake):
    def __init__(self, broken: Mutation | None = None) -> None:
        super().__init__(broken)
        self._runs: dict[str, OrchestrationRun] = {}
        self._keys: dict[str, str] = self._names({})
        self._outputs: dict[str, dict[str, str]] = {}

    @property
    def port(self) -> Orchestrator:
        return self

    def finish(self, run_id: str, outputs: Mapping[str, str]) -> None:
        """The engine reports success (possibly late, after a cancel)."""
        with self._lock:
            run = self._runs[run_id]
            if run.state != "running" and self.broken != "cancel":
                return  # a late result of an ended run is dropped
            self._runs[run_id] = run.model_copy(update={"state": "succeeded"})
            self._outputs[run_id] = dict(outputs)

    def fail(self, run_id: str, failure_class: str) -> None:
        with self._lock:
            run = self._runs[run_id]
            if run.state == "running":
                self._runs[run_id] = run.model_copy(
                    update={"state": "failed", "failure_class": failure_class}
                )

    def start(
        self, plan: Mapping[str, JsonValue], *, plan_digest: str, key: str, timeout_s: float
    ) -> OrchestrationRun:
        self.faults.enter("start", timeout_s)
        if self.broken != "corrupt" and digest_json(dict(plan)) != plan_digest:
            raise CorruptData("the plan does not match its digest")
        with self._lock:
            known = self._keys.get(key)
            if known is not None and self.broken != "duplicate":
                run = self._runs[known]
                if run.plan_digest != plan_digest:
                    raise IdempotencyConflict(f"run key {key}: a different plan")
                return run
            run = OrchestrationRun(run_id=_new_id("run"), key=key, plan_digest=plan_digest, state="running")
            self._runs[run.run_id] = run
            self._keys[key] = run.run_id
            self.faults.effect("run")
        self.faults.leave("start", timeout_s, forget=lambda: self._keys.pop(key, None))
        return run

    def _run(self, run_id: str) -> OrchestrationRun:
        if run_id not in self._runs:
            raise NotFound(f"unknown run {run_id}")
        return self._runs[run_id]

    def describe(self, run_id: str, *, timeout_s: float) -> OrchestrationRun:
        self.faults.enter("describe", timeout_s)
        return self._run(run_id)

    def cancel(self, run_id: str, *, reason: str, timeout_s: float) -> OrchestrationRun:
        self.faults.enter("cancel", timeout_s)
        with self._lock:
            run = self._run(run_id)
            if run.state != "running":
                return run
            run = run.model_copy(update={"state": "cancelled", "failure_class": "cancelled"})
            self._runs[run_id] = run
            self.faults.effect("cancel")
        return run

    def result(self, run_id: str, *, timeout_s: float) -> RunResult:
        self.faults.enter("result", timeout_s)
        run = self._run(run_id)
        if run.state == "running":
            _wait_and_time_out(f"run {run_id}", timeout_s)
        if run.state == "cancelled":
            raise Cancelled(f"run {run_id} was cancelled")
        if run.state == "failed":
            raise WorkFailed(f"run {run_id} failed: {run.failure_class}")
        return RunResult(run_id=run_id, outputs=dict(self._outputs[run_id]))


# ============================================================================== ComputeRunner


class _Work:
    """A ledger job as the runner sees it (durable: the ledger's row)."""

    def __init__(
        self, operation: str, args: Mapping[str, str | int | float], positional: Sequence[str]
    ) -> None:
        self.request = (operation, dict(args), tuple(positional))
        self.state: ComputeState = "reserved"
        self.planned = False
        self.exit_code: int | None = None
        self.failure_class: Any = None
        self.cancel_requested = False
        self.owned = True
        self.abandoned = False
        self.outputs: dict[str, bytes] = {}
        self.digests: dict[str, str] = {}

    def status(self, job_id: str) -> ComputeStatus:
        return ComputeStatus(
            job_id=job_id, state=self.state, exit_code=self.exit_code, failure_class=self.failure_class
        )


class FakeComputeRunner(_Fake):
    """`Executor` over ledger jobs: starts only `reserved` jobs, makes its own token, stops as `stop_job`."""

    def __init__(self, broken: Mutation | None = None) -> None:
        super().__init__(broken)
        self._jobs: dict[str, _Work] = {}
        self._started: dict[str, bool] = self._names({})  # used only by the volatile_keys mutation
        self._stopped = False

    @property
    def port(self) -> ComputeRunner:
        return self

    def add_job(
        self,
        job_id: str,
        operation: str,
        *,
        args: Mapping[str, str | int | float] | None = None,
        positional: Sequence[str] = (),
        reserved: bool = True,
    ) -> None:
        """A ledger job with this payload, `reserved` (or still `planned`)."""
        work = _Work(operation, args or {}, positional)
        work.planned = not reserved
        self._jobs[job_id] = work

    def set_stop(self, on: bool) -> None:
        self._stopped = on

    def complete(self, job_id: str, outputs: Mapping[str, bytes]) -> None:
        """The work exits 0 with these outputs and a matching result manifest (possibly late)."""
        with self._lock:
            work = self._jobs[job_id]
            if work.state != "running" and self.broken != "cancel":
                return  # a late exit after the end (or the cancel) is not adopted
            if work.cancel_requested and self.broken != "cancel":
                return
            work.state, work.exit_code, work.failure_class = "succeeded", 0, None
            work.outputs = dict(outputs)
            work.digests = {k: digest_bytes(v) for k, v in outputs.items()}

    def corrupt_output(self, job_id: str) -> None:
        outputs = self._jobs[job_id].outputs
        first = sorted(outputs)[0]
        outputs[first] = outputs[first] + b"\x00"

    def disown(self, job_id: str) -> None:
        """Its process can no longer be proven to be ours (pid reused, token gone)."""
        self._jobs[job_id].owned = False

    def abandon(self, job_id: str) -> None:
        """The owner of the work went away (its supervisor died)."""
        self._jobs[job_id].abandoned = True

    def _work(self, job_id: str) -> _Work:
        if job_id not in self._jobs:
            raise NotFound(f"unknown job {job_id}")
        return self._jobs[job_id]

    def submit(self, request: ComputeRequest, *, timeout_s: float) -> ComputeStatus:
        self.faults.enter("submit", timeout_s)
        with self._lock:
            work = self._work(request.job_id)
            if (request.operation, dict(request.args), tuple(request.positional)) != work.request:
                raise IdempotencyConflict(f"{request.job_id}: the request differs from the job's payload")
            if work.planned:
                raise IllegalTransition(f"{request.job_id} must be reserved before start (is planned)")
            if self.broken == "volatile_keys":
                started = request.job_id in self._started  # mutation: remembers starts in memory only
            else:
                started = work.state != "reserved"
            if started and self.broken != "duplicate":
                return work.status(request.job_id)
            if self._stopped:
                raise Refused("kill switch active: refusing to start new jobs")
            work.state = "running"
            self._started[request.job_id] = True
            self.faults.effect("launch")

        def forget() -> None:  # the mutation spawns before it records the start
            work.state = "reserved"
            self._started.pop(request.job_id, None)

        self.faults.leave("submit", timeout_s, forget=forget)
        return work.status(request.job_id)

    def poll(self, job_id: str, *, timeout_s: float) -> ComputeStatus:
        self.faults.enter("poll", timeout_s)
        return self._work(job_id).status(job_id)

    def cancel(self, job_id: str, *, grace_s: float, timeout_s: float) -> ComputeStatus:
        self.faults.enter("cancel", timeout_s)
        with self._lock:
            work = self._work(job_id)
            if work.state in ("succeeded", "failed", "cancelled", "lost"):
                return work.status(job_id)
            work.cancel_requested = True  # written before any signal
            if self.broken == "cancel":
                return work.status(job_id)  # mutation: acknowledges and lets the work run on
            if work.state == "running" and not work.owned:
                work.state, work.failure_class = "lost", "lost"  # not provably ours: never signalled
            else:
                work.state, work.failure_class = "cancelled", "cancelled"
            self.faults.effect("cancel")
            return work.status(job_id)

    def collect(self, job_id: str, *, timeout_s: float) -> ComputeOutput:
        self.faults.enter("collect", timeout_s)
        work = self._work(job_id)
        if work.state in ("reserved", "running"):
            _wait_and_time_out(f"job {job_id}", timeout_s)
        if work.state == "cancelled":
            raise Cancelled(f"job {job_id} was cancelled")
        if work.state in ("failed", "lost"):
            raise WorkFailed(f"job {job_id} ended {work.state}: {work.failure_class}")
        if self.broken != "corrupt":
            bad = sorted(k for k, v in work.outputs.items() if digest_bytes(v) != work.digests[k])
            if bad or set(work.outputs) != set(work.digests):
                raise CorruptData(f"job {job_id}: outputs {bad} do not match the result manifest")
        return ComputeOutput(job_id=job_id, outputs=dict(work.digests))

    def reap(self, *, timeout_s: float) -> list[str]:
        self.faults.enter("reap", timeout_s)
        reaped = []
        with self._lock:
            for job_id, work in sorted(self._jobs.items()):
                if work.abandoned and work.state == "running":
                    work.state, work.failure_class = "lost", "lost"
                    reaped.append(job_id)
                work.abandoned = False
        return reaped


# ============================================================================== ExperimentTracker


def _param_str(value: str | int | float | bool) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return repr(value) if isinstance(value, float) else str(value)


class FakeExperimentTracker(_Fake):
    """`MlflowTracking` in memory: runs are found by their trial-key tag; a terminal run is frozen."""

    def __init__(self, broken: Mutation | None = None) -> None:
        super().__init__(broken)
        self._experiments: dict[str, str] = {}
        self._deleted: set[str] = set()
        self._runs: dict[str, TrackedRun] = {}
        self._keys: dict[str, str] = self._names({})  # used only by the volatile_keys mutation

    @property
    def port(self) -> ExperimentTracker:
        return self

    def delete_experiment(self, name: str) -> None:
        self._deleted.add(name)

    def ensure_experiment(self, name: str, *, timeout_s: float) -> str:
        self.faults.enter("ensure_experiment", timeout_s)
        with self._lock:
            if name in self._deleted:
                raise Conflict(f"experiment {name!r} is deleted; restore it or use another name")
            if name not in self._experiments or self.broken == "duplicate":
                self._experiments[name] = _new_id("exp")
                self.faults.effect("experiment")
        self.faults.leave("ensure_experiment", timeout_s, forget=lambda: self._experiments.pop(name, None))
        return self._experiments[name]

    def _find(self, trial_key: str) -> TrackedRun | None:
        if self.broken == "volatile_keys":
            known = self._keys.get(trial_key)
            return None if known is None else self._runs[known]
        runs = [r for r in self._runs.values() if r.tags.get(TRIAL_KEY_TAG) == trial_key]
        return runs[0] if runs else None

    def _ensure_run(self, trial_key: str, experiment: str, tags: Mapping[str, str]) -> TrackedRun:
        if experiment in self._deleted:
            raise Conflict(f"experiment {experiment!r} is deleted")
        self._experiments.setdefault(experiment, _new_id("exp"))
        run = None if self.broken == "duplicate" else self._find(trial_key)
        if run is None:
            run = TrackedRun(
                run_id=uuid.uuid4().hex,
                experiment=experiment,
                trial_key=trial_key,
                status="RUNNING",
                tags={**tags, TRIAL_KEY_TAG: trial_key},
            )
            self._runs[run.run_id] = run
            self._keys[trial_key] = run.run_id
            self.faults.effect("run")
        if run.experiment != experiment:
            raise Conflict(
                f"trial {trial_key} is recorded in experiment {run.experiment!r}, not {experiment!r}"
            )
        return run

    def ensure_run(
        self, trial_key: str, experiment: str, *, tags: dict[str, str], timeout_s: float
    ) -> TrackedRun:
        self.faults.enter("ensure_run", timeout_s)
        with self._lock:
            run = self._ensure_run(trial_key, experiment, tags)

        def forget() -> None:  # the mutation drops the run's trial-key tag when the answer fails
            self._runs[run.run_id] = run.model_copy(update={"tags": {}})
            self._keys.pop(trial_key, None)

        self.faults.leave("ensure_run", timeout_s, forget=forget)
        return run

    @staticmethod
    def _refusal(update: TrialUpdate) -> str | None:
        if update.status in ("RUNNING", "FINISHED") and update.failure_class is not None:
            return f"a {update.status} run cannot carry a failure class"
        if update.status in ("FAILED", "KILLED") and update.failure_class is None:
            return f"a {update.status} run needs a failure class"
        if any(k.startswith(RESERVED_TAG_PREFIXES) for k in update.tags):
            return "tags use a reserved prefix"
        if set(update.metrics) & set(RESOURCE_METRICS):
            return "metrics use a reserved resource name"
        if update.signature is not None and not set(update.signature) <= {"inputs", "outputs", "params"}:
            return "signature must be ModelSignature.to_dict() output"
        return None

    def record(self, update: TrialUpdate, *, timeout_s: float) -> TrackedRun:
        self.faults.enter("record", timeout_s)
        refusal = self._refusal(update)
        if refusal is not None:
            raise Refused(refusal)
        identity = {"factory.baseline": "true" if update.baseline else "false", **update.tags}
        for tag, value in (
            ("factory.job_id", update.job_id),
            ("factory.case_id", update.case_id),
            ("factory.request_id", update.request_id),
            ("factory.failure_class", update.failure_class),
        ):
            if value is not None:
                identity[tag] = value
        for ds in update.datasets:
            identity[f"factory.dataset.{ds.name}"] = ds.digest
        if update.signature is not None:
            identity["factory.signature_digest"] = digest_json(update.signature)
        metrics = dict(update.metrics)
        if update.resources is not None:
            for name in RESOURCE_METRICS:
                value = getattr(update.resources, name.removeprefix("resource."))
                if value is not None:
                    metrics[name] = float(value)
        with self._lock:
            run = self._ensure_run(update.trial_key, update.experiment, identity)
            terminal = run.status in TERMINAL_TRACKED
            if terminal and update.status == "RUNNING":
                return run  # a stale progress snapshot; the terminal record already won
            if terminal and update.status != run.status:
                raise Conflict(f"run of {update.trial_key} is {run.status}; refusing {update.status}")
            params = {k: _param_str(v) for k, v in update.params.items()}
            clash = sorted(k for k, v in params.items() if run.params.get(k, v) != v)
            if clash:
                raise Conflict(f"params {clash} of {update.trial_key} are immutable")
            new = run.model_copy(
                update={
                    "status": update.status,
                    "params": {**run.params, **params},
                    "metrics": {**run.metrics, **metrics},
                    "tags": {**run.tags, **identity},
                }
            )
            if new != run:
                if terminal:
                    raise Conflict(
                        f"run of {update.trial_key} is already {run.status} with different content"
                    )
                self._runs[run.run_id] = new
                self.faults.effect("write")
        self.faults.leave("record", timeout_s)
        return new

    def get_run(self, run_id: str, *, timeout_s: float) -> TrackedRun:
        self.faults.enter("get_run", timeout_s)
        if run_id not in self._runs:
            raise NotFound(f"unknown run {run_id}")
        return self._runs[run_id]

    def find_runs(self, tag: str, value: str, *, timeout_s: float) -> list[TrackedRun]:
        self.faults.enter("find_runs", timeout_s)
        return [r for r in self._runs.values() if r.tags.get(tag) == value]


# ============================================================================== ModelRegistry


class FakeModelRegistry(_Fake):
    """The MLflow registry of `MlflowTracking` in memory: versions are found by their candidate-key tag."""

    def __init__(self, broken: Mutation | None = None) -> None:
        super().__init__(broken)
        self._runs: dict[str, tuple[str, str]] = {}  # run id -> (status, artifact uri)
        self._versions: dict[str, list[ModelVersion]] = {}
        self._keys: dict[tuple[str, str], int] = self._names({})  # used only by the volatile_keys mutation
        self._aliases: dict[tuple[str, str], int] = {}

    @property
    def port(self) -> ModelRegistry:
        return self

    def _make_run(self, status: str) -> tuple[str, str]:
        run_id = uuid.uuid4().hex
        uri = f"file:///artifacts/{run_id}/artifacts"
        self._runs[run_id] = (status, uri)
        return run_id, f"{uri}/model"

    def make_finished_run(self) -> tuple[str, str]:
        """A FINISHED tracking run and a model source under its artifact location."""
        return self._make_run("FINISHED")

    def make_running_run(self) -> tuple[str, str]:
        return self._make_run("RUNNING")

    def _find(self, name: str, candidate_key: str) -> ModelVersion | None:
        if self.broken == "volatile_keys":
            known = self._keys.get((name, candidate_key))
            return None if known is None else self._versions[name][known - 1]
        found = [v for v in self._versions.get(name, []) if v.tags.get(CANDIDATE_KEY_TAG) == candidate_key]
        return found[0] if found else None

    def ensure_version(
        self,
        name: str,
        *,
        candidate_key: str,
        run_id: str,
        source: str,
        tags: Mapping[str, str] | None = None,
        timeout_s: float,
    ) -> ModelVersion:
        self.faults.enter("ensure_version", timeout_s)
        extra = dict(tags or {})
        if any(k == CANDIDATE_KEY_TAG or k.startswith("mlflow.") for k in extra):
            raise Refused("version tags use a reserved name")
        if not _RUN_ID.match(run_id) or run_id not in self._runs:
            raise NotFound(f"run {run_id!r} not found")
        status, uri = self._runs[run_id]
        if status != "FINISHED":
            raise Conflict(f"run {run_id} is {status}; only a FINISHED run can be registered")
        if not source.startswith(uri.rstrip("/") + "/"):
            raise Conflict(f"source {source!r} is not an artifact of run {run_id}")
        with self._lock:
            mv = None if self.broken == "duplicate" else self._find(name, candidate_key)
            if mv is None:
                versions = self._versions.setdefault(name, [])
                mv = ModelVersion(
                    name=name,
                    version=len(versions) + 1,
                    candidate_key=candidate_key,
                    run_id=run_id,
                    source=source,
                    tags={**extra, CANDIDATE_KEY_TAG: candidate_key},
                )
                versions.append(mv)
                self._keys[(name, candidate_key)] = mv.version
                self.faults.effect("version")
            elif (mv.run_id, mv.source) != (run_id, source):
                raise Conflict(f"candidate {candidate_key} is already version {mv.version} of {name}")
        created = mv

        def forget() -> None:  # the mutation loses the candidate tag when the answer fails
            self._versions[name][created.version - 1] = created.model_copy(update={"tags": {}})
            self._keys.pop((name, candidate_key), None)

        self.faults.leave("ensure_version", timeout_s, forget=forget)
        return mv

    def _get(self, name: str, version: int) -> ModelVersion:
        versions = self._versions.get(name, [])
        if not 1 <= version <= len(versions):
            raise NotFound(f"{name} has no version {version}")
        return versions[version - 1]

    def get(self, name: str, version: int, *, timeout_s: float) -> ModelVersion:
        self.faults.enter("get", timeout_s)
        return self._get(name, version)

    def set_alias(self, name: str, alias: str, version: int, *, timeout_s: float) -> ModelVersion:
        self.faults.enter("set_alias", timeout_s)
        with self._lock:
            mv = self._get(name, version)
            self._aliases[(name, alias)] = version  # written on every call, as today
            self.faults.effect("alias")
        self.faults.leave("set_alias", timeout_s)
        return mv

    def resolve_alias(self, name: str, alias: str, *, timeout_s: float) -> ModelVersion:
        self.faults.enter("resolve_alias", timeout_s)
        if (name, alias) not in self._aliases:
            raise NotFound(f"{name} has no alias {alias}")
        return self._get(name, self._aliases[(name, alias)])


# ============================================================================== ServingTarget


class FakeServingTarget(_Fake):
    """Slots with a durable record per (case, slot) (today `SlotRecord`), and the route as `publish_route`."""

    def __init__(self, broken: Mutation | None = None) -> None:
        super().__init__(broken)
        self._records: dict[tuple[str, SlotName], SlotStatus] = {}
        self._started: dict[tuple[str, SlotName], bool] = self._names({})  # in memory, like `.started`
        self._routes: dict[str, Route] = {}
        self._corrupt: set[str] = set()

    @property
    def port(self) -> ServingTarget:
        return self

    def corrupt_candidate(self, candidate: str) -> None:
        """The candidate's bytes no longer match its digest (the worker finds out when it loads them)."""
        self._corrupt.add(candidate)

    def disown(self, case: str, slot: SlotName) -> None:
        """The slot's worker can no longer be proven ours (a reused pid, another project)."""
        record = self._records[(case, slot)]
        self._records[(case, slot)] = record.model_copy(update={"state": "not_owned"})

    def start(self, spec: SlotSpec, *, timeout_s: float) -> SlotStatus:
        self.faults.enter("start", timeout_s)
        where = (spec.case, spec.slot)
        with self._lock:
            record = self._records.get(where)
            if self.broken == "volatile_keys":
                held = where in self._started  # mutation: trusts its in-memory list, not the record
            else:
                held = record is not None and record.state in ("starting", "ready", "failed", "not_owned")
            if held and record is not None and self.broken != "duplicate":
                if record.state == "not_owned" or record.candidate != spec.candidate:
                    raise Refused(f"slot {spec.case}/{spec.slot} is busy; whatever holds it was not touched")
                if record.state != "failed":
                    return record
            state: SlotState = "failed" if spec.candidate in self._corrupt else "ready"
            if self.broken == "corrupt":
                state = "ready"  # mutation: serves bytes it did not check
            record = SlotStatus(
                case=spec.case,
                slot=spec.slot,
                candidate=spec.candidate,
                upstream=UPSTREAMS[spec.slot],
                state=state,
            )
            self._records[where] = record
            self._started[where] = True
            self.faults.effect("launch")

        def forget() -> None:  # the mutation spawns before it writes the record
            self._records.pop(where, None)
            self._started.pop(where, None)

        self.faults.leave("start", timeout_s, forget=forget)
        return record

    def find(self, case: str, slot: SlotName, *, timeout_s: float) -> SlotStatus | None:
        self.faults.enter("find", timeout_s)
        return self._records.get((case, slot))

    def ready(self, case: str, slot: SlotName, *, timeout_s: float) -> bool:
        self.faults.enter("ready", timeout_s)
        record = self._records.get((case, slot))
        if record is not None and record.state == "starting":
            time.sleep(min(timeout_s, STALL_S))
        return record is not None and record.state == "ready"

    def stop(self, case: str, slot: SlotName, *, grace_s: float, timeout_s: float) -> SlotState:
        self.faults.enter("stop", timeout_s)
        with self._lock:
            record = self._records.get((case, slot))
            if record is None:
                return "stopped"  # nothing recorded: nothing to stop
            if record.state == "not_owned":
                return "not_owned"  # never signalled; its record is left as it is
            if self.broken == "cancel":
                return "stopped"  # mutation: reports a stop and leaves the worker serving
            del self._records[(case, slot)]  # as `stop_slot`: marked, stopped, record removed
            self._started.pop((case, slot), None)
            self.faults.effect("stop")
        return "stopped"

    def switch_route(
        self,
        case: str,
        *,
        slot: SlotName,
        release_id: str,
        candidate: str,
        generation: int,
        expected_generation: int | None,
        retained: Sequence[RetainedRelease] = (),
        timeout_s: float,
    ) -> Route:
        self.faults.enter("switch_route", timeout_s)
        with self._lock:
            record = self._records.get((case, slot))
            if record is None or record.state != "ready" or record.candidate != candidate:
                raise Refused(f"slot {case}/{slot} does not serve {candidate}")
            current = self._routes.get(case)
            have = None if current is None else current.generation
            if have != expected_generation or (have is not None and generation <= have):
                raise StaleVersion(f"route {case} is at generation {have}, not {expected_generation}")
            route = Route(
                case=case,
                generation=generation,
                release_id=release_id,
                candidate=candidate,
                upstream=record.upstream,
                retained=tuple(r for r in retained if r.release_id != release_id),
            )
            self._routes[case] = route
            self.faults.effect("route")
        self.faults.leave("switch_route", timeout_s)
        return route

    def route(self, case: str, *, timeout_s: float) -> Route | None:
        self.faults.enter("route", timeout_s)
        return self._routes.get(case)


# ============================================================================== DataSource


class FakeDataSource(_Fake):
    """`fetch_asset` in memory: per-file publish after verification, the lock, and the manifest last."""

    def __init__(self, broken: Mutation | None = None) -> None:
        super().__init__(broken)
        self._served: dict[str, dict[str, bytes]] = {}
        self._max_bytes: dict[str, int] = {}
        self._lock_file: dict[str, dict[str, str]] = {}  # asset -> name -> pinned digest
        self._local: dict[str, dict[str, bytes]] = {}  # the asset directory
        self._manifests: dict[str, dict[str, str]] = {}  # written last

    @property
    def port(self) -> DataSource:
        return self

    def register(
        self, asset_id: str, files: Mapping[str, bytes], *, max_bytes: int = 1 << 20, pinned: bool = True
    ) -> None:
        """Register an asset served with `files`; `pinned`: the lock already holds their digests."""
        self._served[asset_id] = dict(files)
        self._max_bytes[asset_id] = max_bytes
        self._lock_file[asset_id] = {n: digest_bytes(b) for n, b in files.items()} if pinned else {}

    def corrupt(self, asset_id: str, name: str) -> None:
        """The source now serves other bytes for `name` than the locked ones."""
        self._served[asset_id][name] = self._served[asset_id][name] + b"\x00"

    def damage_local(self, asset_id: str, name: str) -> None:
        """A local file changed after it was fetched (the cache must not be trusted then)."""
        self._local[asset_id][name] = self._local[asset_id][name] + b"\x00"

    def published(self, asset_id: str) -> dict[str, bytes] | None:
        """The local copy of an asset whose manifest was written, else None."""
        if asset_id not in self._manifests:
            return None
        return dict(self._local[asset_id])

    def resolve(self, asset_id: str, *, timeout_s: float) -> AssetDescriptor:
        self.faults.enter("resolve", timeout_s)
        if asset_id not in self._served:
            raise NotFound(f"unknown asset {asset_id!r}")
        pins = self._lock_file[asset_id]
        files = tuple(
            AssetFile(name=n, max_bytes=self._max_bytes[asset_id], digest=pins.get(n))
            for n in sorted(self._served[asset_id])
        )
        return AssetDescriptor(asset_id=asset_id, files=files)

    def _cached(self, asset_id: str) -> bool:
        manifest = self._manifests.get(asset_id)
        local = self._local.get(asset_id, {})
        pins = self._lock_file[asset_id]
        return manifest is not None and all(
            n in local and digest_bytes(local[n]) == d and pins.get(n) in (None, d)
            for n, d in manifest.items()
        )

    def fetch(self, asset_id: str, *, offline: bool = False, timeout_s: float) -> FetchResult:
        self.faults.enter("fetch", timeout_s)
        if asset_id not in self._served:
            raise NotFound(f"unknown asset {asset_id!r}")
        location = f".factory/data/raw/{asset_id}"
        with self._lock:
            if self._cached(asset_id) and self.broken != "duplicate":
                return FetchResult(
                    asset_id=asset_id,
                    files=dict(self._manifests[asset_id]),
                    fetched="cached",
                    location=location,
                )
            if offline:
                raise Refused(f"{asset_id}: no verified local copy and offline mode is on")
            pins = self._lock_file[asset_id]
            got: dict[str, str] = {}
            for name, data in sorted(self._served[asset_id].items()):
                if len(data) > self._max_bytes[asset_id]:
                    raise Refused(f"{asset_id}/{name}: download exceeds cap {self._max_bytes[asset_id]}")
                digest = digest_bytes(data)
                if pins.get(name) not in (None, digest) and self.broken != "corrupt":
                    raise CorruptData(f"{asset_id}/{name}: checksum mismatch with the pinned digest")
                self._local.setdefault(asset_id, {})[name] = data  # published by rename, one file at a time
                pins[name] = digest
                got[name] = digest
            self._manifests[asset_id] = got  # the manifest last
            self.faults.effect("download")
        self.faults.leave("fetch", timeout_s, forget=lambda: self._manifests.pop(asset_id, None))
        return FetchResult(asset_id=asset_id, files=dict(got), fetched="downloaded", location=location)


# ============================================================================== SecretProvider


class FakeSecretProvider(_Fake):
    def __init__(self, broken: Mutation | None = None) -> None:
        super().__init__(broken)
        self._secrets: dict[str, tuple[frozenset[str], str]] = {}

    @property
    def port(self) -> SecretProvider:
        return self

    def put(self, ref: str, value: str, *, purposes: Iterable[str]) -> None:
        self._secrets[ref] = (frozenset(purposes), value)

    def get(self, ref: str, *, purpose: str, timeout_s: float) -> Secret:
        self.faults.enter("get", timeout_s)
        with self._lock:
            if ref not in self._secrets:
                raise NotFound(f"unknown secret {ref}")
            purposes, value = self._secrets[ref]
            if purpose not in purposes:
                raise Refused(f"secret {ref} may not be used for {purpose}")
            if self.broken == "duplicate":
                self._secrets[ref] = (purposes, value + "~")  # mutation: a read rotates the secret
        # the lost-response mutation hands out one-shot secrets: a lost read has consumed it
        self.faults.leave("get", timeout_s, forget=lambda: self._secrets.pop(ref, None))
        return Secret(ref=ref, purpose=purpose, value=SecretStr(value))


# ============================================================================== AgentProvider

ALL_AGENT_FEATURES: frozenset[AgentFeature] = frozenset({"structured_output", "cancel", "replay"})


class FakeAgentProvider(_Fake):
    """Answers every request with `answer` (JSON), unless `garble_next` or `hold_next` say otherwise.

    With all features (the default) it keeps a durable record per call id (`replay`) and stops a call by
    id (`cancel`); `FakeAgentProviderToday` has neither, like today's `claude_adapter`."""

    answer: dict[str, JsonValue] = {"answer": "ok"}
    features: frozenset[AgentFeature] = ALL_AGENT_FEATURES

    def __init__(self, broken: Mutation | None = None) -> None:
        super().__init__(broken)
        self._records: dict[str, tuple[str, AgentResult | None]] = self._names({})  # None: cancelled
        self._running: dict[str, threading.Event] = {}
        self._hold = False
        self._garble: str | None = None
        self._cli: str | None = None

    @property
    def port(self) -> AgentProvider:
        return self

    def hold_next(self) -> None:
        """The next call keeps running until it is cancelled or its time limit passes."""
        self._hold = True

    def garble_next(self, raw: str) -> None:
        """The next call answers `raw` instead of the JSON answer."""
        self._garble = raw

    def break_cli(self, kind: str) -> None:
        """`missing` or `incompatible`: what `probe` finds."""
        self._cli = kind

    def running(self, call_id: str) -> bool:
        with self._lock:
            return call_id in self._running

    def probe(self, *, timeout_s: float) -> AgentCapabilities:
        self.faults.enter("probe", timeout_s)
        if self._cli == "missing":
            raise NotFound("cli_missing: the agent command was not found")
        if self._cli == "incompatible":
            raise Unsupported("cli_incompatible: --version/--help failed")
        return AgentCapabilities(name="fake-agent", version="0", features=self.features)

    def _parse(self, call_id: str, raw: str, schema: Mapping[str, JsonValue]) -> AgentResult:
        def failed(error_class: AgentErrorClass) -> AgentResult:
            return AgentResult(call_id=call_id, ok=False, cost_usd=0.01, error_class=error_class)

        try:
            value = json.loads(raw)
        except ValueError:
            return failed("invalid_json")
        required = schema.get("required", [])
        keys = required if isinstance(required, list) else []
        if not isinstance(value, dict) or (
            self.broken != "corrupt" and any(not isinstance(k, str) or k not in value for k in keys)
        ):
            return failed("schema_violation")
        return AgentResult(call_id=call_id, ok=True, structured=value, cost_usd=0.01)

    def _remember(self, call_id: str, digest: str, result: AgentResult | None) -> None:
        if "replay" in self.features:
            with self._lock:
                self._records[call_id] = (digest, result)

    def run(self, request: AgentRequest, *, call_id: str, timeout_s: float) -> AgentResult:
        self.faults.enter("run", timeout_s)
        digest = request.content_digest()
        with self._lock:
            known = self._records.get(call_id)
            if known is not None and self.broken != "duplicate":
                if known[0] != digest:
                    raise IdempotencyConflict(f"call {call_id}: a different request")
                if known[1] is None:
                    raise Cancelled(f"call {call_id} was cancelled")
                return known[1]
            hold, self._hold = self._hold, False
            raw, self._garble = self._garble, None
            stop = threading.Event()
            self._running[call_id] = stop
            self.faults.effect("call")
        try:
            if hold:
                stopped = stop.wait(STALL_S if self.broken == "timeout" else timeout_s)
                if stopped:
                    self._remember(call_id, digest, None)
                    raise Cancelled(f"call {call_id} was cancelled")
                if self.broken != "timeout":  # the mutation answers late instead of stopping the call
                    timed_out = AgentResult(
                        call_id=call_id, ok=False, cost_unknown=True, error_class="timeout"
                    )
                    self._remember(call_id, digest, timed_out)
                    return timed_out
        finally:
            with self._lock:
                self._running.pop(call_id, None)
        result = self._parse(call_id, json.dumps(self.answer) if raw is None else raw, request.output_schema)
        self._remember(call_id, digest, result)
        self.faults.leave("run", timeout_s, forget=lambda: self._records.pop(call_id, None))
        return result

    def cancel(self, call_id: str, *, timeout_s: float) -> bool:
        self.faults.enter("cancel", timeout_s)
        if "cancel" not in self.features:
            raise Unsupported("this provider cannot stop a call by its id")
        with self._lock:
            stop = self._running.get(call_id)
            if stop is None:
                return False
            if self.broken != "cancel":  # the mutation acknowledges the cancel and lets the call run
                stop.set()
            return True


class FakeAgentProviderToday(FakeAgentProvider):
    """Like today's `claude_adapter`: structured output only, no replay by call id, no cancel by id."""

    features: frozenset[AgentFeature] = frozenset({"structured_output"})


FAKES: dict[str, type[_Fake]] = {
    "ObjectStore": FakeObjectStore,
    "StateStore": FakeStateStore,
    "Orchestrator": FakeOrchestrator,
    "ComputeRunner": FakeComputeRunner,
    "ExperimentTracker": FakeExperimentTracker,
    "ModelRegistry": FakeModelRegistry,
    "ServingTarget": FakeServingTarget,
    "DataSource": FakeDataSource,
    "SecretProvider": FakeSecretProvider,
    "AgentProvider": FakeAgentProvider,
}

# checked by mypy and ty: every fake is a harness of its port's conformance suite (and, through `port`, an
# implementation of its port)
_HARNESSES: tuple[
    type[ObjectStoreHarness],
    type[StateStoreHarness],
    type[OrchestratorHarness],
    type[ComputeRunnerHarness],
    type[ExperimentTrackerHarness],
    type[ModelRegistryHarness],
    type[ServingTargetHarness],
    type[DataSourceHarness],
    type[SecretProviderHarness],
    type[AgentProviderHarness],
    type[AgentProviderHarness],
] = (
    FakeObjectStore,
    FakeStateStore,
    FakeOrchestrator,
    FakeComputeRunner,
    FakeExperimentTracker,
    FakeModelRegistry,
    FakeServingTarget,
    FakeDataSource,
    FakeSecretProvider,
    FakeAgentProvider,
    FakeAgentProviderToday,
)
