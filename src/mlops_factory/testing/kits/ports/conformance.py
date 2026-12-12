"""The conformance kit of the ports (design 19 §6, P03). Development only.

One suite per port. A suite maps each promise of `ports.common.PROMISES` to a check, or to
`NotApplicable(reason)` when the port's docstring says the promise does not apply; `basics` checks the
plain contract of today's implementation (refusals, conflicts, mappings of today's errors). A check is
`check(harness, tmp)`: it takes a fresh harness and an empty directory. Run it with `run_check`, which turns
a broken promise into an `AssertionError` (a port exception escaping a check counts as a broken promise);
`run_suite` runs a whole suite and reports failures and declared-missing capabilities separately. A check
raises `CapabilityMissing` when the adapter declares (and shows) that it lacks an optional capability the
promise needs - that is reported, never counted as a pass.

A harness is the adapter under test (`port`) plus the fault hooks the checks need (`Harness` and the
per-port protocols below):

- `stall_next(op)`: the next call of `op` misses its time limit before it is applied;
- `late_next(op)`: the next call of `op` is applied, but answers after its time limit (so a re-send after
  `PortTimeout` is really a re-send of an applied request);
- `lose_next(op)`: the response of the next applied call of `op` is lost;
- `restart()`: the adapter restarts over the same durable state (idempotency names kept only in memory are
  lost, which the duplicate checks detect);
- `effects(kind)`: counts side effects (an object written, a job created, a process launched, an agent
  called).

The fakes in `fakes.py` are their own harness; a local or vendor adapter provides a harness that injects
the same faults into its transport and counts the same effects (P04-P08, M16). A check names operations by
the port's method names.
"""

from __future__ import annotations

import threading
import time
import traceback
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pydantic import JsonValue

from mlops_factory.canonical import digest_bytes, digest_json
from mlops_factory.contracts.manifests import Resources
from mlops_factory.ports.agent import AgentFeature, AgentProvider, AgentRequest
from mlops_factory.ports.common import Promise
from mlops_factory.ports.compute import ComputeLimits, ComputeRequest, ComputeRunner
from mlops_factory.ports.data_source import DataSource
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
    Refused,
    StaleVersion,
    Unsupported,
    WorkFailed,
)
from mlops_factory.ports.object_store import ObjectStore
from mlops_factory.ports.orchestrator import Orchestrator
from mlops_factory.ports.registry import ModelRegistry
from mlops_factory.ports.secrets import SecretProvider
from mlops_factory.ports.serving import RetainedRelease, ServingTarget, SlotName, SlotSpec
from mlops_factory.ports.state_store import JobFields, OutboxEntry, StateStore
from mlops_factory.ports.tracking import TRIAL_KEY_TAG, DatasetRef, ExperimentTracker, TrialUpdate

SHORT_S = 0.05  # the time limit a stalled call gets
LONG_S = 5.0  # the time limit of every other call
TIMEOUT_BOUND_S = max(10 * SHORT_S, 0.5)  # how long a call with the short limit may take to give up
ACTOR = "conformance"


# ============================================================================== harnesses


class Harness(Protocol):
    def stall_next(self, op: str) -> None: ...

    def late_next(self, op: str) -> None: ...

    def lose_next(self, op: str) -> None: ...

    def restart(self) -> None: ...

    def effects(self, kind: str) -> int: ...


class ObjectStoreHarness(Harness, Protocol):
    @property
    def port(self) -> ObjectStore: ...

    def corrupt(self, digest: str) -> None: ...


class StateStoreHarness(Harness, Protocol):
    @property
    def port(self) -> StateStore: ...

    def tamper_event(self, event_id: int) -> None: ...

    def set_limits(self, scope: str, limits: Mapping[str, float]) -> None: ...

    def set_stop(self, on: bool) -> None: ...


class OrchestratorHarness(Harness, Protocol):
    @property
    def port(self) -> Orchestrator: ...

    def finish(self, run_id: str, outputs: Mapping[str, str]) -> None: ...

    def fail(self, run_id: str, failure_class: str) -> None: ...


class ComputeRunnerHarness(Harness, Protocol):
    @property
    def port(self) -> ComputeRunner: ...

    def add_job(
        self,
        job_id: str,
        operation: str,
        *,
        args: Mapping[str, str | int | float] | None = ...,
        positional: Sequence[str] = ...,
        reserved: bool = ...,
    ) -> None: ...

    def set_stop(self, on: bool) -> None: ...

    def complete(self, job_id: str, outputs: Mapping[str, bytes]) -> None: ...

    def corrupt_output(self, job_id: str) -> None: ...

    def disown(self, job_id: str) -> None: ...

    def abandon(self, job_id: str) -> None: ...


class ExperimentTrackerHarness(Harness, Protocol):
    @property
    def port(self) -> ExperimentTracker: ...

    def delete_experiment(self, name: str) -> None: ...


class ModelRegistryHarness(Harness, Protocol):
    @property
    def port(self) -> ModelRegistry: ...

    def make_finished_run(self) -> tuple[str, str]:
        """A FINISHED tracking run: (run id, a model source under its artifact location)."""
        ...

    def make_running_run(self) -> tuple[str, str]: ...


class ServingTargetHarness(Harness, Protocol):
    @property
    def port(self) -> ServingTarget: ...

    def corrupt_candidate(self, candidate: str) -> None: ...

    def disown(self, case: str, slot: SlotName) -> None: ...


class DataSourceHarness(Harness, Protocol):
    @property
    def port(self) -> DataSource: ...

    def register(
        self, asset_id: str, files: Mapping[str, bytes], *, max_bytes: int = ..., pinned: bool = ...
    ) -> None: ...

    def corrupt(self, asset_id: str, name: str) -> None: ...

    def damage_local(self, asset_id: str, name: str) -> None: ...

    def published(self, asset_id: str) -> dict[str, bytes] | None: ...


class SecretProviderHarness(Harness, Protocol):
    @property
    def port(self) -> SecretProvider: ...

    def put(self, ref: str, value: str, *, purposes: list[str]) -> None: ...


class AgentProviderHarness(Harness, Protocol):
    @property
    def port(self) -> AgentProvider: ...

    def hold_next(self) -> None: ...

    def garble_next(self, raw: str) -> None: ...

    def break_cli(self, kind: str) -> None: ...

    def running(self, call_id: str) -> bool: ...


# ============================================================================== suites


@dataclass(frozen=True)
class NotApplicable:
    """A promise that does not apply to a port; `reason` repeats the port's docstring."""

    reason: str


@dataclass(frozen=True)
class Suite[H]:
    port: str
    promises: Mapping[Promise, Callable[[H, Path], None] | NotApplicable]
    basics: Callable[[H, Path], None]


class CapabilityMissing(Exception):
    """The adapter declares that it lacks an optional capability the promise needs (and the check saw it
    behave accordingly). Reported separately; it is neither a pass nor a failure."""


@dataclass
class SuiteReport:
    failures: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)


# ============================================================================== helpers


def raises[E: BaseException](exc: type[E], fn: Callable[[], object], what: str) -> E:
    """Run `fn` and return the `exc` it raised; anything else fails the check."""
    try:
        fn()
    except exc as err:
        return err
    except Exception as err:
        raise AssertionError(f"{what}: raised {type(err).__name__} ({err}), expected {exc.__name__}") from err
    raise AssertionError(f"{what}: returned, expected {exc.__name__}")


_FIXTURE_WORK = threading.local()


def fixture_work(seconds: float) -> None:
    """Called by a harness that does an injected fault's work in the CALLER's thread before the adapter's
    limit runs (a "late" answer applied synchronously, e.g. launching a stand-in worker): that time is the
    fixture's, not the adapter's, and `times_out` leaves it out of the bound (T17 prep, 2026-12-05: a slot
    start took over 0.5 s on a loaded machine before the adapter's 0.05 s limit even began).

    Limit: the excused time is the applied operation itself, so the "late" check does not bound how long
    the operation's own work takes; the "stalled" check and the held answer after it still fail an adapter
    that ignores its limit (the `bounded=False` mutations)."""
    _FIXTURE_WORK.seconds = getattr(_FIXTURE_WORK, "seconds", 0.0) + seconds


def times_out(fn: Callable[[], object], what: str) -> None:
    """`fn` must raise `PortTimeout` within `TIMEOUT_BOUND_S`, not counting `fixture_work`."""
    _FIXTURE_WORK.seconds = 0.0
    t0 = time.monotonic()
    raises(PortTimeout, fn, what)
    elapsed = time.monotonic() - t0 - _FIXTURE_WORK.seconds
    assert elapsed <= TIMEOUT_BOUND_S, f"{what}: timed out after {elapsed:.2f} s, bound {TIMEOUT_BOUND_S} s"


def _write(tmp: Path, contents: Mapping[str, bytes]) -> dict[str, Path]:
    src = tmp / f"src-{uuid.uuid4().hex[:8]}"
    out = {}
    for rel, data in contents.items():
        p = src / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        out[rel] = p
    return out


# ============================================================================== ObjectStore

OBJECT = {"a.txt": b"alpha", "dir/b.bin": b"\x00\x01beta"}
OBJECT_META: dict[str, JsonValue] = {"kind": "model", "n": 2}


def object_digest(contents: Mapping[str, bytes], meta: Mapping[str, JsonValue]) -> str:
    """The digest scheme of `objects.py` (the conformance kit's own statement of it)."""
    return digest_json({"files": {k: digest_bytes(v) for k, v in contents.items()}, "meta": dict(meta)})


def object_store_timeout(h: ObjectStoreHarness, tmp: Path) -> None:
    files = _write(tmp, OBJECT)
    expected = object_digest(OBJECT, OBJECT_META)
    h.stall_next("put")
    times_out(lambda: h.port.put(files, meta=OBJECT_META, timeout_s=SHORT_S), "stalled put")
    h.late_next("put")
    times_out(lambda: h.port.put(files, meta=OBJECT_META, timeout_s=SHORT_S), "put that answers late")
    assert h.port.exists(expected, timeout_s=LONG_S), "the late put was not applied"
    assert h.port.put(files, meta=OBJECT_META, timeout_s=LONG_S) == expected, "re-sent put: another digest"
    assert h.effects("object") == 1, "a re-sent put after a timeout must leave one object"


def object_store_duplicate(h: ObjectStoreHarness, tmp: Path) -> None:
    first = h.port.put(_write(tmp, OBJECT), meta=OBJECT_META, timeout_s=LONG_S)
    h.restart()
    again = h.port.put(_write(tmp, OBJECT), meta=OBJECT_META, timeout_s=LONG_S)
    assert first == again == object_digest(OBJECT, OBJECT_META), "put is not addressed by its content"
    assert h.effects("object") == 1, "putting the same content twice wrote two objects"
    other = h.port.put(_write(tmp, OBJECT), meta={"kind": "other"}, timeout_s=LONG_S)
    assert other != first and h.effects("object") == 2, "other meta must make another object"


def object_store_lost_response(h: ObjectStoreHarness, tmp: Path) -> None:
    files = _write(tmp, OBJECT)
    expected = object_digest(OBJECT, OBJECT_META)
    h.lose_next("put")
    raises(
        OutcomeUnknown, lambda: h.port.put(files, meta=OBJECT_META, timeout_s=LONG_S), "put, response lost"
    )
    assert h.port.exists(expected, timeout_s=LONG_S), "an applied put cannot be confirmed with exists"
    assert h.port.put(files, meta=OBJECT_META, timeout_s=LONG_S) == expected, "re-sent put: another digest"
    assert h.effects("object") == 1, "re-sending a put whose response was lost wrote it twice"


def object_store_corrupt(h: ObjectStoreHarness, tmp: Path) -> None:
    files = _write(tmp, OBJECT)
    digest = h.port.put(files, meta=OBJECT_META, timeout_s=LONG_S)
    manifest = h.port.verify(digest, timeout_s=LONG_S)
    assert manifest.files == {k: digest_bytes(v) for k, v in OBJECT.items()}, "verify: other member digests"
    h.corrupt(digest)
    raises(CorruptData, lambda: h.port.verify(digest, timeout_s=LONG_S), "verify of corrupt bytes")
    dest = tmp / "out"
    raises(CorruptData, lambda: h.port.materialize(digest, dest, timeout_s=LONG_S), "materialize corrupt")
    assert not dest.exists(), "materialize wrote corrupt bytes"
    raises(
        CorruptData,
        lambda: h.port.put(files, meta=OBJECT_META, timeout_s=LONG_S),
        "put over a corrupt object",
    )
    raises(
        CorruptData, lambda: h.port.verify(digest, timeout_s=LONG_S), "a re-put must not hide the corruption"
    )


def object_store_basics(h: ObjectStoreHarness, tmp: Path) -> None:
    digest = h.port.put(_write(tmp, OBJECT), meta=OBJECT_META, timeout_s=LONG_S)
    manifest = h.port.materialize(digest, tmp / "out", timeout_s=LONG_S)
    assert manifest.digest == digest and manifest.meta == OBJECT_META, f"materialize returned {manifest}"
    assert {k: (tmp / "out" / k).read_bytes() for k in OBJECT} == OBJECT, "materialize wrote other bytes"
    unknown = digest_bytes(b"no such object")
    assert not h.port.exists(unknown, timeout_s=LONG_S), "exists of an unknown digest"
    raises(NotFound, lambda: h.port.verify(unknown, timeout_s=LONG_S), "verify of an unknown digest")
    bad = {"../escape.txt": _write(tmp, {"x": b"x"})["x"]}
    raises(Refused, lambda: h.port.put(bad, meta={}, timeout_s=LONG_S), "put with '..'")
    raises(Refused, lambda: h.port.put({}, meta={}, timeout_s=LONG_S), "put of nothing")


# ============================================================================== StateStore

SCOPE = "case:fraud"
LIMITS = {"cpu_minutes": 10.0, "llm_usd_estimated": 1.0}


def _submit(h: StateStoreHarness, key: str = "k-1", x: int = 1, timeout_s: float = LONG_S) -> Any:
    return h.port.submit("train", key, {"x": x}, actor=ACTOR, timeout_s=timeout_s)


def _move(h: StateStoreHarness, job: Any, to: Any, **kw: Any) -> Any:
    return h.port.transition(
        job.job_id, to, expected_version=job.version, actor=ACTOR, reason="r", timeout_s=LONG_S, **kw
    )


def state_store_timeout(h: StateStoreHarness, tmp: Path) -> None:
    h.stall_next("submit")
    times_out(lambda: _submit(h, timeout_s=SHORT_S), "stalled submit")
    h.late_next("submit")
    times_out(lambda: _submit(h, timeout_s=SHORT_S), "submit that answers late")
    again = _submit(h)
    assert not again.created and h.effects("job") == 1, "a re-sent submit after a timeout created a job"


def state_store_duplicate(h: StateStoreHarness, tmp: Path) -> None:
    port = h.port
    h.set_limits(SCOPE, LIMITS)
    a = _submit(h)
    h.restart()
    b = _submit(h)
    assert a.job == b.job and a.created and not b.created, "submit is not idempotent"
    assert h.effects("job") == 1, "submit created the job twice"
    raises(IdempotencyConflict, lambda: _submit(h, x=2), "same key, other payload")
    r1 = port.reserve([SCOPE], {"cpu_minutes": 2.0}, key="r-1", actor=ACTOR, timeout_s=LONG_S)
    h.restart()
    r2 = port.reserve([SCOPE], {"cpu_minutes": 2.0}, key="r-1", actor=ACTOR, timeout_s=LONG_S)
    assert r1 == r2 and h.effects("reservation") == 1, "reserve is not idempotent"
    raises(
        IdempotencyConflict,
        lambda: port.reserve([SCOPE], {"cpu_minutes": 3.0}, key="r-1", actor=ACTOR, timeout_s=LONG_S),
        "same reservation key, other amounts",
    )
    assert port.settle(r1.reservation_id, {"cpu_minutes": 1.5}, actor=ACTOR, timeout_s=LONG_S) is True
    assert port.settle(r1.reservation_id, {"cpu_minutes": 1.5}, actor=ACTOR, timeout_s=LONG_S) is False
    assert h.effects("charge") == 1, "settle charged twice"
    e1 = port.record("job", a.job.job_id, "note", key="ev-1", actor=ACTOR, detail={"n": 1}, timeout_s=LONG_S)
    events = h.effects("event")
    h.restart()
    e2 = port.record("job", a.job.job_id, "note", key="ev-1", actor=ACTOR, detail={"n": 1}, timeout_s=LONG_S)
    assert e1 == e2 and h.effects("event") == events, "record appended the same keyed event twice"
    raises(
        IdempotencyConflict,
        lambda: port.record(
            "job", a.job.job_id, "note", key="ev-1", actor=ACTOR, detail={"n": 2}, timeout_s=LONG_S
        ),
        "same event key, other detail",
    )
    entry = OutboxEntry(kind="tracking.record", entity_id="job-1", payload={"a": 1})
    o1 = port.outbox_put(entry, timeout_s=LONG_S)
    h.restart()
    o2 = port.outbox_put(entry, timeout_s=LONG_S)
    assert o1 == o2 and len(port.outbox_pending("tracking.record", timeout_s=LONG_S)) == 1, "outbox twice"
    other = entry.model_copy(update={"payload": {"a": 2}})
    raises(
        IdempotencyConflict,
        lambda: port.outbox_put(other, timeout_s=LONG_S),
        "same outbox entry, other payload",
    )


def state_store_lost_response(h: StateStoreHarness, tmp: Path) -> None:
    port = h.port
    h.lose_next("submit")
    raises(OutcomeUnknown, lambda: _submit(h), "submit, response lost")
    job = _submit(h).job
    assert h.effects("job") == 1, "re-sending a submit whose response was lost created a second job"
    entry = OutboxEntry(kind="tracking.record", entity_id=job.job_id, payload={"state": "reserved"})
    h.lose_next("transition")
    raises(OutcomeUnknown, lambda: _move(h, job, "reserved", outbox=[entry]), "transition, response lost")
    seen = port.get(job.job_id, timeout_s=LONG_S)
    assert (seen.state, seen.version) == ("reserved", job.version + 1), "get does not confirm the transition"
    pending = port.outbox_pending("tracking.record", timeout_s=LONG_S)
    assert [i.entity_id for i in pending] == [job.job_id], "the transition's outbox entry is not there once"
    raises(StaleVersion, lambda: _move(h, job, "reserved", outbox=[entry]), "re-sent transition")
    assert port.get(job.job_id, timeout_s=LONG_S) == seen, "a re-sent transition changed the job"
    assert len(port.outbox_pending("tracking.record", timeout_s=LONG_S)) == 1, (
        "a re-sent transition wrote again"
    )


def state_store_cancel(h: StateStoreHarness, tmp: Path) -> None:
    port = h.port
    planned = _submit(h).job
    cancelled = port.request_cancel(planned.job_id, actor=ACTOR, reason="stop", timeout_s=LONG_S)
    assert cancelled.state == "cancelled", f"a planned job was not cancelled at once: {cancelled.state}"
    again = port.request_cancel(planned.job_id, actor=ACTOR, reason="stop", timeout_s=LONG_S)
    assert again == cancelled, "a repeated cancel changed the job"
    raises(IllegalTransition, lambda: _move(h, cancelled, "succeeded"), "late result after cancel")
    job = _submit(h, key="k-2").job
    for state in ("reserved", "running"):
        job = _move(h, job, state)
    marked = port.request_cancel(job.job_id, actor=ACTOR, reason="stop", timeout_s=LONG_S)
    assert marked.state == "running" and marked.cancel_requested, "a running job was not marked for cancel"
    done = _move(h, marked, "cancelled", fields=JobFields(exit_code=-15, failure_class="cancelled"))
    assert (done.state, done.exit_code, done.failure_class) == ("cancelled", -15, "cancelled"), f"{done}"


def state_store_corrupt(h: StateStoreHarness, tmp: Path) -> None:
    port = h.port
    job = _submit(h).job
    event = port.record("job", job.job_id, "note", key="ev-1", actor=ACTOR, detail={"n": 1}, timeout_s=LONG_S)
    port.record("job", job.job_id, "note", key="ev-2", actor=ACTOR, detail={"n": 2}, timeout_s=LONG_S)
    assert port.verify_chain(timeout_s=LONG_S) == [], "an intact chain was reported broken"
    h.tamper_event(event.event_id)
    assert event.event_id in port.verify_chain(timeout_s=LONG_S), "a tampered audit event was not detected"


def state_store_basics(h: StateStoreHarness, tmp: Path) -> None:
    port = h.port
    job = _submit(h).job
    assert (job.state, job.version) == ("planned", 0), f"a new job is {job.state} v{job.version}"
    stale = job.model_copy(update={"version": job.version + 5})
    raises(StaleVersion, lambda: _move(h, stale, "reserved"), "transition at a wrong version")
    raises(IllegalTransition, lambda: _move(h, job, "succeeded"), "planned -> succeeded")
    raises(NotFound, lambda: port.get("job-missing", timeout_s=LONG_S), "get of an unknown job")
    job = _move(h, job, "reserved")
    job = _move(h, job, "running", fields=JobFields(pid=4242, pid_create_time=1.5))
    done = _move(
        h, job, "succeeded", fields=JobFields(exit_code=0, result={"resources": {"wall_seconds": 1.0}})
    )
    assert (done.pid, done.exit_code, done.result) == (4242, 0, {"resources": {"wall_seconds": 1.0}}), (
        f"{done}"
    )

    def reserve(key: str, amounts: Mapping[str, float], scope: str = SCOPE) -> Any:
        return port.reserve([scope], amounts, key=key, actor=ACTOR, timeout_s=LONG_S)

    raises(Refused, lambda: reserve("r-0", {"cpu_minutes": 1.0}), "a scope without a budget")
    h.set_limits(SCOPE, LIMITS)
    raises(Refused, lambda: reserve("r-neg", {"cpu_minutes": -1.0}), "negative reservation")
    raises(Refused, lambda: reserve("r-dim", {"gpu_minutes": 1.0}), "a dimension without a limit")
    raises(Refused, lambda: reserve("r-big", {"cpu_minutes": 11.0}), "beyond the limit")
    paid = reserve("r-paid", {"llm_usd_estimated": 0.2})
    port.settle(paid.reservation_id, {}, unknown=["llm_usd_estimated"], actor=ACTOR, timeout_s=LONG_S)
    raises(
        Refused, lambda: reserve("r-paid-2", {"llm_usd_estimated": 0.1}), "paid work after an unknown cost"
    )
    r = reserve("r-1", {"cpu_minutes": 1.0})  # an unpaid dimension is still allowed
    assert port.release(r.reservation_id, actor=ACTOR, reason="unused", timeout_s=LONG_S) == "released"
    raises(
        IllegalTransition,
        lambda: port.settle(r.reservation_id, {"cpu_minutes": 1.0}, actor=ACTOR, timeout_s=LONG_S),
        "settle after release",
    )
    h.set_stop(True)
    raises(Refused, lambda: reserve("r-stop", {"cpu_minutes": 1.0}), "a reservation under the kill switch")
    item = port.outbox_put(OutboxEntry(kind="k", entity_id="e", payload={}), timeout_s=LONG_S)
    assert port.outbox_done(item.item_id, "done", timeout_s=LONG_S).state == "done", "outbox_done"
    assert port.outbox_pending(None, timeout_s=LONG_S) == [], "a done outbox item is still pending"


# ============================================================================== Orchestrator

PLAN: dict[str, JsonValue] = {"name": "train-fraud", "steps": ["split", "train", "score"]}
PLAN_DIGEST = digest_json(PLAN)
OUTPUTS = {"model": digest_bytes(b"model bytes")}


def _start(h: OrchestratorHarness, key: str = "p-1", timeout_s: float = LONG_S) -> Any:
    return h.port.start(PLAN, plan_digest=PLAN_DIGEST, key=key, timeout_s=timeout_s)


def orchestrator_timeout(h: OrchestratorHarness, tmp: Path) -> None:
    h.stall_next("start")
    times_out(lambda: _start(h, timeout_s=SHORT_S), "stalled start")
    h.late_next("start")
    times_out(lambda: _start(h, timeout_s=SHORT_S), "start that answers late")
    run = _start(h)
    times_out(lambda: h.port.result(run.run_id, timeout_s=SHORT_S), "result of a running plan")
    assert h.effects("run") == 1, "a re-sent start after a timeout started a second run"


def orchestrator_duplicate(h: OrchestratorHarness, tmp: Path) -> None:
    a = _start(h)
    h.restart()
    b = _start(h)
    assert a == b and h.effects("run") == 1, "start with the same key started a second run"
    other: dict[str, JsonValue] = {"name": "other"}
    raises(
        IdempotencyConflict,
        lambda: h.port.start(other, plan_digest=digest_json(other), key="p-1", timeout_s=LONG_S),
        "same key, other plan",
    )


def orchestrator_lost_response(h: OrchestratorHarness, tmp: Path) -> None:
    h.lose_next("start")
    raises(OutcomeUnknown, lambda: _start(h), "start, response lost")
    run = _start(h)
    assert h.effects("run") == 1, "re-sending a start whose response was lost started a second run"
    assert h.port.describe(run.run_id, timeout_s=LONG_S).state == "running", "describe after a lost response"


def orchestrator_cancel(h: OrchestratorHarness, tmp: Path) -> None:
    run = _start(h)
    cancelled = h.port.cancel(run.run_id, reason="stop", timeout_s=LONG_S)
    assert cancelled.state == "cancelled", f"cancel left it {cancelled.state}"
    assert h.port.cancel(run.run_id, reason="stop", timeout_s=LONG_S) == cancelled, (
        "a repeated cancel changed it"
    )
    h.finish(run.run_id, OUTPUTS)  # a step finishes late
    assert h.port.describe(run.run_id, timeout_s=LONG_S).state == "cancelled", "a late result was accepted"
    raises(Cancelled, lambda: h.port.result(run.run_id, timeout_s=LONG_S), "result of a cancelled run")
    done = _start(h, key="p-2")
    h.finish(done.run_id, OUTPUTS)
    assert h.port.cancel(done.run_id, reason="too late", timeout_s=LONG_S).state == "succeeded", (
        "cancel of ended"
    )
    assert h.port.result(done.run_id, timeout_s=LONG_S).outputs == OUTPUTS, "result outputs"


def orchestrator_corrupt(h: OrchestratorHarness, tmp: Path) -> None:
    wrong = digest_json({"name": "another plan"})
    raises(
        CorruptData,
        lambda: h.port.start(PLAN, plan_digest=wrong, key="p-1", timeout_s=LONG_S),
        "start of a plan that does not match its digest",
    )
    assert h.effects("run") == 0, "a corrupt plan was started"


def orchestrator_basics(h: OrchestratorHarness, tmp: Path) -> None:
    run = _start(h)
    h.fail(run.run_id, "oom")
    assert h.port.describe(run.run_id, timeout_s=LONG_S).failure_class == "oom", "describe of a failed run"
    raises(WorkFailed, lambda: h.port.result(run.run_id, timeout_s=LONG_S), "result of a failed run")
    raises(NotFound, lambda: h.port.describe("run-missing", timeout_s=LONG_S), "describe of an unknown run")


# ============================================================================== ComputeRunner

JOB_ARGS: dict[str, str | int | float] = {"trial": "t-1", "seed": 7}
LIMITS_C = ComputeLimits(wall_seconds=60, rss_bytes=1 << 30)
OUTPUT_BYTES = {"model.bin": b"weights", "metrics.json": b'{"auc": 0.8}'}


def _request(job_id: str = "job-1", **update: Any) -> ComputeRequest:
    request = ComputeRequest(
        job_id=job_id, operation="train", args=JOB_ARGS, positional=("fraud_demo",), limits=LIMITS_C
    )
    return request.model_copy(update=update)


def _job(h: ComputeRunnerHarness, job_id: str = "job-1", *, reserved: bool = True) -> ComputeRequest:
    h.add_job(job_id, "train", args=JOB_ARGS, positional=("fraud_demo",), reserved=reserved)
    return _request(job_id)


def compute_runner_timeout(h: ComputeRunnerHarness, tmp: Path) -> None:
    request = _job(h)
    h.stall_next("submit")
    times_out(lambda: h.port.submit(request, timeout_s=SHORT_S), "stalled submit")
    h.late_next("submit")
    times_out(lambda: h.port.submit(request, timeout_s=SHORT_S), "submit that answers late")
    assert h.port.poll("job-1", timeout_s=LONG_S).state == "running", "the late submit was not applied"
    assert h.port.submit(request, timeout_s=LONG_S).state == "running", "re-sent submit"
    assert h.effects("launch") == 1, "a re-sent submit after a timeout launched twice"
    times_out(lambda: h.port.collect("job-1", timeout_s=SHORT_S), "collect of running work")


def compute_runner_duplicate(h: ComputeRunnerHarness, tmp: Path) -> None:
    request = _job(h)
    a = h.port.submit(request, timeout_s=LONG_S)
    h.restart()
    b = h.port.submit(request, timeout_s=LONG_S)
    assert a == b and h.effects("launch") == 1, "submit of a started job launched twice"
    other = _request(args={"trial": "t-2"})
    raises(IdempotencyConflict, lambda: h.port.submit(other, timeout_s=LONG_S), "a request unlike the job")
    planned = _job(h, "job-2", reserved=False)
    raises(IllegalTransition, lambda: h.port.submit(planned, timeout_s=LONG_S), "submit of a planned job")


def compute_runner_lost_response(h: ComputeRunnerHarness, tmp: Path) -> None:
    request = _job(h)
    h.lose_next("submit")
    raises(OutcomeUnknown, lambda: h.port.submit(request, timeout_s=LONG_S), "submit, response lost")
    assert h.port.poll("job-1", timeout_s=LONG_S).state == "running", "poll does not confirm the start"
    h.port.submit(request, timeout_s=LONG_S)
    assert h.effects("launch") == 1, "re-sending a submit whose response was lost launched twice"


def compute_runner_cancel(h: ComputeRunnerHarness, tmp: Path) -> None:
    h.port.submit(_job(h), timeout_s=LONG_S)
    cancelled = h.port.cancel("job-1", grace_s=0.1, timeout_s=LONG_S)
    assert cancelled.state == "cancelled", f"cancel left it {cancelled.state}"
    assert h.port.cancel("job-1", grace_s=0.1, timeout_s=LONG_S) == cancelled, "a repeated cancel changed it"
    h.complete("job-1", OUTPUT_BYTES)  # the work exits 0 late
    assert h.port.poll("job-1", timeout_s=LONG_S).state == "cancelled", "a late result was accepted"
    raises(Cancelled, lambda: h.port.collect("job-1", timeout_s=LONG_S), "collect of cancelled work")
    h.port.submit(_job(h, "job-2"), timeout_s=LONG_S)
    h.disown("job-2")
    lost = h.port.cancel("job-2", grace_s=0.1, timeout_s=LONG_S)
    assert lost.state == "lost", f"work that is not provably ours ended {lost.state}, not lost"
    raises(WorkFailed, lambda: h.port.collect("job-2", timeout_s=LONG_S), "collect of lost work")


def compute_runner_corrupt(h: ComputeRunnerHarness, tmp: Path) -> None:
    h.port.submit(_job(h), timeout_s=LONG_S)
    h.complete("job-1", OUTPUT_BYTES)
    out = h.port.collect("job-1", timeout_s=LONG_S)
    assert out.outputs == {k: digest_bytes(v) for k, v in OUTPUT_BYTES.items()}, "collect: other digests"
    h.corrupt_output("job-1")
    raises(CorruptData, lambda: h.port.collect("job-1", timeout_s=LONG_S), "collect of corrupt outputs")


def compute_runner_basics(h: ComputeRunnerHarness, tmp: Path) -> None:
    h.port.submit(_job(h), timeout_s=LONG_S)
    h.abandon("job-1")
    assert h.port.reap(timeout_s=LONG_S) == ["job-1"], "reap did not mark the abandoned work"
    assert h.port.poll("job-1", timeout_s=LONG_S).state == "lost", "reaped work is not lost"
    raises(WorkFailed, lambda: h.port.collect("job-1", timeout_s=LONG_S), "collect of lost work")
    assert h.port.reap(timeout_s=LONG_S) == [], "reap reaped twice"
    raises(NotFound, lambda: h.port.poll("job-missing", timeout_s=LONG_S), "poll of an unknown job")
    h.set_stop(True)
    raises(Refused, lambda: h.port.submit(_job(h, "job-2"), timeout_s=LONG_S), "submit under the kill switch")


# ============================================================================== ExperimentTracker

UPDATE = TrialUpdate(trial_key="trial-1", experiment="exp-a", params={"lr": 0.1}, metrics={"auc": 0.8})


def _ensure_run(h: ExperimentTrackerHarness, experiment: str = "exp-a", timeout_s: float = LONG_S) -> Any:
    return h.port.ensure_run("trial-1", experiment, tags={}, timeout_s=timeout_s)


def experiment_tracker_timeout(h: ExperimentTrackerHarness, tmp: Path) -> None:
    h.stall_next("ensure_run")
    times_out(lambda: _ensure_run(h, timeout_s=SHORT_S), "stalled ensure_run")
    h.late_next("ensure_run")
    times_out(lambda: _ensure_run(h, timeout_s=SHORT_S), "ensure_run that answers late")
    found = h.port.find_runs(TRIAL_KEY_TAG, "trial-1", timeout_s=LONG_S)
    assert len(found) == 1, f"the late ensure_run left {len(found)} runs"
    assert _ensure_run(h).run_id == found[0].run_id and h.effects("run") == 1, "a second run was created"


def experiment_tracker_duplicate(h: ExperimentTrackerHarness, tmp: Path) -> None:
    port = h.port
    first_id = port.ensure_experiment("exp-a", timeout_s=LONG_S)
    h.restart()
    assert port.ensure_experiment("exp-a", timeout_s=LONG_S) == first_id, (
        "ensure_experiment made a second one"
    )
    assert h.effects("experiment") == 1, "ensure_experiment created the experiment twice"
    a = _ensure_run(h)
    h.restart()
    b = _ensure_run(h)
    assert a.run_id == b.run_id and h.effects("run") == 1, "ensure_run created a second run"
    first = port.record(UPDATE, timeout_s=LONG_S)
    assert port.record(UPDATE, timeout_s=LONG_S) == first, "a re-sent record changed the run"
    assert h.effects("write") == 1, "a re-sent record wrote again"
    raises(
        Conflict,
        lambda: port.record(UPDATE.model_copy(update={"params": {"lr": 0.2}}), timeout_s=LONG_S),
        "param",
    )
    final = port.record(UPDATE.model_copy(update={"status": "FINISHED"}), timeout_s=LONG_S)
    stale = port.record(UPDATE, timeout_s=LONG_S)  # a progress snapshot re-sent after the end
    assert stale == final and stale.status == "FINISHED", "a RUNNING update after the end must be a no-op"


def experiment_tracker_lost_response(h: ExperimentTrackerHarness, tmp: Path) -> None:
    h.lose_next("ensure_run")
    raises(OutcomeUnknown, lambda: _ensure_run(h), "ensure_run, response lost")
    found = h.port.find_runs(TRIAL_KEY_TAG, "trial-1", timeout_s=LONG_S)
    assert len(found) == 1, "find_runs does not confirm the run"
    run = _ensure_run(h)
    assert run.run_id == found[0].run_id and h.effects("run") == 1, "a second run was created"


def experiment_tracker_basics(h: ExperimentTrackerHarness, tmp: Path) -> None:
    port = h.port
    full = UPDATE.model_copy(
        update={
            "job_id": "job-1",
            "datasets": [
                DatasetRef(name="train", digest=digest_bytes(b"d"), context="train", source="m.json")
            ],
            "resources": Resources(wall_seconds=2.0),
        }
    )
    run = port.record(full, timeout_s=LONG_S)
    got = port.get_run(run.run_id, timeout_s=LONG_S)
    assert got == run and got.params == {"lr": "0.1"}, f"params are recorded as strings: {got.params}"
    assert got.metrics.get("auc") == 0.8 and got.metrics.get("resource.wall_seconds") == 2.0, f"{got.metrics}"
    assert got.tags.get(TRIAL_KEY_TAG) == "trial-1", "the run does not carry its trial key tag"
    raises(Conflict, lambda: _ensure_run(h, experiment="exp-b"), "the trial key in another experiment")
    raises(
        Refused,
        lambda: port.record(UPDATE.model_copy(update={"status": "FAILED"}), timeout_s=LONG_S),
        "FAILED",
    )
    raises(
        Refused,
        lambda: port.record(UPDATE.model_copy(update={"tags": {"factory.x": "y"}}), timeout_s=LONG_S),
        "tag",
    )
    killed = UPDATE.model_copy(update={"status": "KILLED", "failure_class": "cancelled"})
    assert port.record(killed, timeout_s=LONG_S).status == "KILLED", "a cancelled trial is recorded KILLED"
    finished = UPDATE.model_copy(update={"status": "FINISHED"})
    raises(Conflict, lambda: port.record(finished, timeout_s=LONG_S), "another terminal status")
    more = killed.model_copy(update={"metrics": {"auc": 0.9}})
    raises(Conflict, lambda: port.record(more, timeout_s=LONG_S), "other content for an ended run")
    raises(NotFound, lambda: port.get_run("0" * 32, timeout_s=LONG_S), "get_run of an unknown run")
    h.delete_experiment("exp-gone")
    raises(Conflict, lambda: port.ensure_experiment("exp-gone", timeout_s=LONG_S), "a deleted experiment")


# ============================================================================== ModelRegistry


def _ensure(
    h: ModelRegistryHarness, run: tuple[str, str], key: str = "cand-1", timeout_s: float = LONG_S
) -> Any:
    return h.port.ensure_version(
        "fraud_demo", candidate_key=key, run_id=run[0], source=run[1], timeout_s=timeout_s
    )


def model_registry_timeout(h: ModelRegistryHarness, tmp: Path) -> None:
    run = h.make_finished_run()
    h.stall_next("ensure_version")
    times_out(lambda: _ensure(h, run, timeout_s=SHORT_S), "stalled ensure_version")
    h.late_next("ensure_version")
    times_out(lambda: _ensure(h, run, timeout_s=SHORT_S), "ensure_version that answers late")
    assert _ensure(h, run).version == 1 and h.effects("version") == 1, "a re-send created a second version"


def model_registry_duplicate(h: ModelRegistryHarness, tmp: Path) -> None:
    run = h.make_finished_run()
    a = _ensure(h, run)
    h.restart()
    b = _ensure(h, run)
    assert a == b and h.effects("version") == 1, "ensure_version created a second version"
    raises(Conflict, lambda: _ensure(h, h.make_finished_run()), "same candidate key, other run")
    assert _ensure(h, h.make_finished_run(), key="cand-2").version == 2, "a new candidate is version 2"
    h.port.set_alias("fraud_demo", "live", 1, timeout_s=LONG_S)
    h.port.set_alias("fraud_demo", "live", 1, timeout_s=LONG_S)
    assert h.port.resolve_alias("fraud_demo", "live", timeout_s=LONG_S) == a, (
        "a re-sent set_alias moved the alias"
    )


def model_registry_lost_response(h: ModelRegistryHarness, tmp: Path) -> None:
    run = h.make_finished_run()
    h.lose_next("ensure_version")
    raises(OutcomeUnknown, lambda: _ensure(h, run), "ensure_version, response lost")
    version = _ensure(h, run)
    assert version.version == 1 and h.effects("version") == 1, "a second version was created"
    h.lose_next("set_alias")
    raises(
        OutcomeUnknown, lambda: h.port.set_alias("fraud_demo", "live", 1, timeout_s=LONG_S), "set_alias lost"
    )
    assert h.port.resolve_alias("fraud_demo", "live", timeout_s=LONG_S) == version, (
        "resolve_alias does not confirm"
    )


def model_registry_basics(h: ModelRegistryHarness, tmp: Path) -> None:
    run = h.make_finished_run()
    version = _ensure(h, run)
    assert h.port.get("fraud_demo", 1, timeout_s=LONG_S) == version, "get of the version"
    raises(Conflict, lambda: _ensure(h, h.make_running_run(), key="cand-r"), "a run that is not FINISHED")
    raises(
        Conflict, lambda: _ensure(h, (run[0], "file:///elsewhere/model"), key="cand-s"), "a foreign source"
    )
    raises(NotFound, lambda: _ensure(h, ("not-a-run-id", "x"), key="cand-n"), "a malformed run id")
    raises(NotFound, lambda: _ensure(h, ("0" * 32, "x"), key="cand-u"), "an unknown run")
    raises(
        Refused,
        lambda: h.port.ensure_version(
            "fraud_demo",
            candidate_key="cand-t",
            run_id=run[0],
            source=run[1],
            tags={"mlflow.x": "y"},
            timeout_s=LONG_S,
        ),
        "a reserved version tag",
    )
    raises(NotFound, lambda: h.port.get("fraud_demo", 9, timeout_s=LONG_S), "get of an unknown version")
    raises(NotFound, lambda: h.port.resolve_alias("fraud_demo", "live", timeout_s=LONG_S), "an unknown alias")
    raises(
        NotFound, lambda: h.port.set_alias("fraud_demo", "live", 9, timeout_s=LONG_S), "alias to no version"
    )


# ============================================================================== ServingTarget

CANDIDATE = digest_bytes(b"candidate 1")
SLOT = SlotSpec(case="fraud_demo", slot="blue", candidate=CANDIDATE)


def _switch(
    h: ServingTargetHarness,
    generation: int,
    expected: int | None,
    retained: Sequence[RetainedRelease] = (),
    release_id: str = "rel-1",
) -> Any:
    return h.port.switch_route(
        "fraud_demo",
        slot="blue",
        release_id=release_id,
        candidate=CANDIDATE,
        generation=generation,
        expected_generation=expected,
        retained=retained,
        timeout_s=LONG_S,
    )


def _same_slot(a: Any, b: Any) -> bool:
    """The same slot: case, name, candidate and upstream. `state` is a live probe (starting or ready) that may
    differ between two reads of one slot on a loaded machine (T15, 2026-12-05); the launch count is checked
    on its own."""
    keys = ("case", "slot", "candidate", "upstream")
    return a is not None and b is not None and all(getattr(a, k) == getattr(b, k) for k in keys)


def serving_target_timeout(h: ServingTargetHarness, tmp: Path) -> None:
    h.stall_next("start")
    times_out(lambda: h.port.start(SLOT, timeout_s=SHORT_S), "stalled start")
    h.late_next("start")
    times_out(lambda: h.port.start(SLOT, timeout_s=SHORT_S), "start that answers late")
    found = h.port.find("fraud_demo", "blue", timeout_s=LONG_S)
    assert found is not None and found.candidate == CANDIDATE, "the late start was not applied"
    assert _same_slot(h.port.start(SLOT, timeout_s=LONG_S), found), "a re-sent start returned another slot"
    assert h.port.ready("fraud_demo", "blue", timeout_s=LONG_S) and h.effects("launch") == 1, (
        "one ready launch expected"
    )


def serving_target_duplicate(h: ServingTargetHarness, tmp: Path) -> None:
    a = h.port.start(SLOT, timeout_s=LONG_S)
    h.restart()
    b = h.port.start(SLOT, timeout_s=LONG_S)
    assert a == b and h.effects("launch") == 1, "start of a running slot launched twice"
    other = SLOT.model_copy(update={"candidate": digest_bytes(b"candidate 2")})
    raises(
        Refused, lambda: h.port.start(other, timeout_s=LONG_S), "start on a slot busy with another candidate"
    )
    route = _switch(h, 1, None)
    raises(StaleVersion, lambda: _switch(h, 1, None), "re-sent switch_route")
    assert h.effects("route") == 1 and h.port.route("fraud_demo", timeout_s=LONG_S) == route, (
        "one route expected"
    )


def serving_target_lost_response(h: ServingTargetHarness, tmp: Path) -> None:
    h.lose_next("start")
    raises(OutcomeUnknown, lambda: h.port.start(SLOT, timeout_s=LONG_S), "start, response lost")
    found = h.port.find("fraud_demo", "blue", timeout_s=LONG_S)
    assert found is not None and found.candidate == CANDIDATE, "find does not confirm the start"
    assert _same_slot(h.port.start(SLOT, timeout_s=LONG_S), found), "a re-sent start returned another slot"
    assert h.effects("launch") == 1, "re-sending a start whose response was lost launched twice"
    h.lose_next("switch_route")
    raises(OutcomeUnknown, lambda: _switch(h, 1, None), "switch_route, response lost")
    route = h.port.route("fraud_demo", timeout_s=LONG_S)
    assert route is not None and route.generation == 1, "route does not confirm the switch"
    raises(StaleVersion, lambda: _switch(h, 1, None), "re-sent switch_route")


def serving_target_cancel(h: ServingTargetHarness, tmp: Path) -> None:
    h.port.start(SLOT, timeout_s=LONG_S)
    assert h.port.stop("fraud_demo", "blue", grace_s=0.1, timeout_s=LONG_S) == "stopped", "stop did not stop"
    assert not h.port.ready("fraud_demo", "blue", timeout_s=LONG_S), "a stopped slot is still ready"
    assert h.port.find("fraud_demo", "blue", timeout_s=LONG_S) is None, "a stopped slot is still recorded"
    assert h.port.stop("fraud_demo", "blue", grace_s=0.1, timeout_s=LONG_S) == "stopped", "a repeated stop"
    raises(Refused, lambda: _switch(h, 1, None), "route to a stopped slot")
    assert h.port.start(SLOT, timeout_s=LONG_S).state == "ready" and h.effects("launch") == 2, (
        "restart after stop"
    )
    green = SLOT.model_copy(update={"slot": "green"})
    h.port.start(green, timeout_s=LONG_S)
    h.disown("fraud_demo", "green")
    assert h.port.stop("fraud_demo", "green", grace_s=0.1, timeout_s=LONG_S) == "not_owned", (
        "stopped a foreign worker"
    )
    assert h.port.find("fraud_demo", "green", timeout_s=LONG_S) is not None, (
        "a foreign worker's record was removed"
    )


def serving_target_corrupt(h: ServingTargetHarness, tmp: Path) -> None:
    h.corrupt_candidate(CANDIDATE)
    try:
        status = h.port.start(SLOT, timeout_s=LONG_S)
    except CorruptData:
        status = None
    assert status is None or status.state == "failed", f"a corrupt candidate started {status}"
    assert not h.port.ready("fraud_demo", "blue", timeout_s=SHORT_S), "a corrupt candidate became ready"
    raises(Refused, lambda: _switch(h, 1, None), "route to a corrupt candidate")


def serving_target_basics(h: ServingTargetHarness, tmp: Path) -> None:
    assert not h.port.ready("fraud_demo", "green", timeout_s=SHORT_S), "a slot without a record is ready"
    assert h.port.route("fraud_demo", timeout_s=LONG_S) is None, "a route before any switch"
    status = h.port.start(SLOT, timeout_s=LONG_S)
    first = _switch(h, 1, None)
    assert first.generation == 1 and first.upstream == status.upstream, f"route {first} for {status}"
    raises(StaleVersion, lambda: _switch(h, 1, 1), "a generation that does not grow")
    retained = [
        RetainedRelease(release_id="rel-1", candidate=CANDIDATE, upstream=status.upstream),
        RetainedRelease(release_id="rel-2", candidate=CANDIDATE, upstream=status.upstream),
    ]
    second = _switch(h, 2, 1, retained, release_id="rel-2")
    assert [r.release_id for r in second.retained] == ["rel-1"], "retained keeps the switched-to release"


# ============================================================================== DataSource

ASSET = {"train.csv": b"a,b\n1,2\n", "test.csv": b"a,b\n3,4\n"}
ASSET_DIGESTS = {k: digest_bytes(v) for k, v in ASSET.items()}


def _fetch(h: DataSourceHarness, timeout_s: float = LONG_S, offline: bool = False, asset: str = "toy") -> Any:
    return h.port.fetch(asset, offline=offline, timeout_s=timeout_s)


def data_source_timeout(h: DataSourceHarness, tmp: Path) -> None:
    h.register("toy", ASSET)
    h.stall_next("fetch")
    times_out(lambda: _fetch(h, SHORT_S), "stalled fetch")
    assert h.published("toy") is None, "a stopped fetch wrote its manifest"
    h.late_next("fetch")
    times_out(lambda: _fetch(h, SHORT_S), "fetch that answers late")
    assert _fetch(h).fetched == "cached" and h.effects("download") == 1, "a re-sent fetch downloaded again"


def data_source_duplicate(h: DataSourceHarness, tmp: Path) -> None:
    h.register("toy", ASSET)
    first = _fetch(h)
    h.restart()
    again = _fetch(h)
    assert (first.fetched, again.fetched) == ("downloaded", "cached"), "a held copy was downloaded again"
    assert first.files == again.files == ASSET_DIGESTS, f"fetch digests {first.files}"
    assert h.effects("download") == 1, "one download expected"
    assert h.published("toy") == ASSET, "fetch published other bytes"


def data_source_lost_response(h: DataSourceHarness, tmp: Path) -> None:
    h.register("toy", ASSET)
    h.lose_next("fetch")
    raises(OutcomeUnknown, lambda: _fetch(h), "fetch, response lost")
    assert _fetch(h).fetched == "cached" and h.effects("download") == 1, "fetched twice"


def data_source_corrupt(h: DataSourceHarness, tmp: Path) -> None:
    h.register("toy", ASSET)
    h.corrupt("toy", "train.csv")
    raises(CorruptData, lambda: _fetch(h), "fetch of bytes that differ from the lock")
    assert h.published("toy") is None and h.effects("download") == 0, "corrupt bytes were published"


def data_source_basics(h: DataSourceHarness, tmp: Path) -> None:
    h.register("toy", ASSET)
    raises(NotFound, lambda: h.port.resolve("unknown", timeout_s=LONG_S), "resolve of an unregistered asset")
    raises(NotFound, lambda: _fetch(h, asset="unknown"), "fetch of an unregistered asset")
    raises(Refused, lambda: _fetch(h, offline=True), "offline without a local copy")
    assert _fetch(h).fetched == "downloaded" and _fetch(h, offline=True).fetched == "cached", (
        "offline with a copy"
    )
    h.damage_local("toy", "test.csv")
    assert _fetch(h).fetched == "downloaded", "a changed local copy was trusted"
    h.register("fresh", ASSET, pinned=False)
    assert {f.digest for f in h.port.resolve("fresh", timeout_s=LONG_S).files} == {None}, "unpinned digests"
    _fetch(h, asset="fresh")
    pinned = {f.name: f.digest for f in h.port.resolve("fresh", timeout_s=LONG_S).files}
    assert pinned == ASSET_DIGESTS, "the first fetch did not pin the lock"
    h.register("big", ASSET, max_bytes=4)
    raises(Refused, lambda: _fetch(h, asset="big"), "a file beyond its max_bytes")


# ============================================================================== SecretProvider

SECRET_VALUE = "conformance-secret-7f3a"  # noqa: S105 - a synthetic value the leak check looks for


def _secret(h: SecretProviderHarness, timeout_s: float = LONG_S) -> str:
    return h.port.get("tracking-token", purpose="tracking", timeout_s=timeout_s).value.get_secret_value()


def secret_provider_timeout(h: SecretProviderHarness, tmp: Path) -> None:
    h.put("tracking-token", SECRET_VALUE, purposes=["tracking"])
    h.stall_next("get")
    times_out(lambda: _secret(h, SHORT_S), "stalled get")
    h.late_next("get")
    times_out(lambda: _secret(h, SHORT_S), "get that answers late")
    assert _secret(h) == SECRET_VALUE, "the secret changed after a timeout"


def secret_provider_duplicate(h: SecretProviderHarness, tmp: Path) -> None:
    h.put("tracking-token", SECRET_VALUE, purposes=["tracking"])
    first = _secret(h)
    h.restart()
    assert first == _secret(h) == SECRET_VALUE, "asking twice changed the secret"


def secret_provider_lost_response(h: SecretProviderHarness, tmp: Path) -> None:
    h.put("tracking-token", SECRET_VALUE, purposes=["tracking"])
    h.lose_next("get")
    raises(OutcomeUnknown, lambda: _secret(h), "get, response lost")
    assert _secret(h) == SECRET_VALUE, "asking again after a lost response did not return the secret"


def secret_provider_basics(h: SecretProviderHarness, tmp: Path) -> None:
    h.put("tracking-token", SECRET_VALUE, purposes=["tracking"])
    secret = h.port.get("tracking-token", purpose="tracking", timeout_s=LONG_S)
    for shown in (repr(secret), str(secret), secret.model_dump_json(), str(secret.model_dump())):
        assert SECRET_VALUE not in shown, "the secret leaks into a repr or a serialised form"
    raises(
        Refused,
        lambda: h.port.get("tracking-token", purpose="permit", timeout_s=LONG_S),
        "a secret used for another purpose",
    )
    raises(NotFound, lambda: h.port.get("missing", purpose="tracking", timeout_s=LONG_S), "an unknown secret")


# ============================================================================== AgentProvider

AGENT_REQUEST = AgentRequest(
    prompt="Summarise the trial record.",
    output_schema={"type": "object", "required": ["answer"]},
    max_budget_usd=0.1,
)


def _run(h: AgentProviderHarness, call_id: str = "c-1", timeout_s: float = LONG_S) -> Any:
    return h.port.run(AGENT_REQUEST, call_id=call_id, timeout_s=timeout_s)


def _features(h: AgentProviderHarness) -> frozenset[AgentFeature]:
    return h.port.probe(timeout_s=LONG_S).features


def _require(h: AgentProviderHarness, feature: AgentFeature) -> None:
    if feature not in _features(h):
        raise CapabilityMissing(f"the provider declares no `{feature}`")


def agent_provider_timeout(h: AgentProviderHarness, tmp: Path) -> None:
    h.stall_next("probe")
    times_out(lambda: h.port.probe(timeout_s=SHORT_S), "stalled probe")
    h.hold_next()
    t0 = time.monotonic()
    result = _run(h, timeout_s=SHORT_S)
    elapsed = time.monotonic() - t0
    assert elapsed <= TIMEOUT_BOUND_S, f"a call over its limit returned after {elapsed:.2f} s"
    assert (result.ok, result.error_class, result.cost_unknown) == (False, "timeout", True), f"{result}"
    assert not h.running("c-1"), "the timed-out call is still running"
    if "replay" in _features(h):
        assert _run(h) == result and h.effects("call") == 1, "re-running a timed-out call called again"


def agent_provider_duplicate(h: AgentProviderHarness, tmp: Path) -> None:
    _require(h, "replay")
    a = _run(h)
    h.restart()
    b = _run(h)
    assert a == b and a.ok and h.effects("call") == 1, "the same call_id called the agent twice"
    other = AGENT_REQUEST.model_copy(update={"prompt": "Another prompt."})
    raises(
        IdempotencyConflict,
        lambda: h.port.run(other, call_id="c-1", timeout_s=LONG_S),
        "same call, other request",
    )


def agent_provider_lost_response(h: AgentProviderHarness, tmp: Path) -> None:
    _require(h, "replay")
    h.lose_next("run")
    raises(OutcomeUnknown, lambda: _run(h), "run, response lost")
    assert _run(h).ok and h.effects("call") == 1, "re-running after a lost response called the agent again"


def agent_provider_cancel(h: AgentProviderHarness, tmp: Path) -> None:
    if "cancel" not in _features(h):
        raises(Unsupported, lambda: h.port.cancel("c-1", timeout_s=LONG_S), "cancel without the capability")
        raise CapabilityMissing("the provider declares no `cancel` (and refuses it)")
    h.hold_next()
    outcome: list[BaseException | object] = []

    def call() -> None:
        try:
            outcome.append(_run(h, timeout_s=1.0))
        except Exception as err:  # noqa: BLE001 - the outcome is asserted by the calling thread
            outcome.append(err)

    worker = threading.Thread(target=call, daemon=True)
    worker.start()
    deadline = time.monotonic() + LONG_S
    while not h.running("c-1") and time.monotonic() < deadline:
        time.sleep(0.005)
    assert h.port.cancel("c-1", timeout_s=LONG_S) is True, "cancel did not find the running call"
    worker.join(LONG_S)
    assert len(outcome) == 1 and isinstance(outcome[0], Cancelled), f"the cancelled call ended with {outcome}"
    if "replay" in _features(h):
        raises(Cancelled, lambda: _run(h), "re-running a cancelled call")
    assert h.port.cancel("c-1", timeout_s=LONG_S) is False, "cancel of an ended call"
    assert h.effects("call") == 1, "the cancelled call was called again"


def agent_provider_corrupt(h: AgentProviderHarness, tmp: Path) -> None:
    h.garble_next('{"answer": ')
    bad_json = _run(h, "c-1")
    assert (bad_json.ok, bad_json.error_class, bad_json.structured) == (False, "invalid_json", None), (
        f"{bad_json}"
    )
    h.garble_next('{"other": 1}')
    off_schema = _run(h, "c-2")
    assert (off_schema.ok, off_schema.structured) == (False, None), "an answer off the schema was passed on"
    assert off_schema.error_class == "schema_violation", f"error class {off_schema.error_class}"


def agent_provider_basics(h: AgentProviderHarness, tmp: Path) -> None:
    capabilities = h.port.probe(timeout_s=LONG_S)
    assert capabilities.name and "structured_output" in capabilities.features, f"probe: {capabilities}"
    result = _run(h)
    assert result.ok and result.structured is not None and "answer" in result.structured, f"run: {result}"
    if "cancel" in capabilities.features:
        assert h.port.cancel("c-unknown", timeout_s=LONG_S) is False, "cancel of an unknown call"
    h.break_cli("missing")
    raises(NotFound, lambda: h.port.probe(timeout_s=LONG_S), "probe without the agent command")
    h.break_cli("incompatible")
    raises(Unsupported, lambda: h.port.probe(timeout_s=LONG_S), "probe of an incompatible agent command")


# ============================================================================== the suites

_NO_WORK = "no operation starts long-running work"

SUITES: dict[str, Suite[Any]] = {
    "ObjectStore": Suite(
        "ObjectStore",
        {
            "timeout": object_store_timeout,
            "duplicate": object_store_duplicate,
            "lost_response": object_store_lost_response,
            "cancel": NotApplicable("no operation leaves work running; objects are published atomically"),
            "corrupt": object_store_corrupt,
        },
        object_store_basics,
    ),
    "StateStore": Suite(
        "StateStore",
        {
            "timeout": state_store_timeout,
            "duplicate": state_store_duplicate,
            "lost_response": state_store_lost_response,
            "cancel": state_store_cancel,
            "corrupt": state_store_corrupt,
        },
        state_store_basics,
    ),
    "Orchestrator": Suite(
        "Orchestrator",
        {
            "timeout": orchestrator_timeout,
            "duplicate": orchestrator_duplicate,
            "lost_response": orchestrator_lost_response,
            "cancel": orchestrator_cancel,
            "corrupt": orchestrator_corrupt,
        },
        orchestrator_basics,
    ),
    "ComputeRunner": Suite(
        "ComputeRunner",
        {
            "timeout": compute_runner_timeout,
            "duplicate": compute_runner_duplicate,
            "lost_response": compute_runner_lost_response,
            "cancel": compute_runner_cancel,
            "corrupt": compute_runner_corrupt,
        },
        compute_runner_basics,
    ),
    "ExperimentTracker": Suite(
        "ExperimentTracker",
        {
            "timeout": experiment_tracker_timeout,
            "duplicate": experiment_tracker_duplicate,
            "lost_response": experiment_tracker_lost_response,
            "cancel": NotApplicable(_NO_WORK),
            "corrupt": NotApplicable("the tracker holds no bytes"),
        },
        experiment_tracker_basics,
    ),
    "ModelRegistry": Suite(
        "ModelRegistry",
        {
            "timeout": model_registry_timeout,
            "duplicate": model_registry_duplicate,
            "lost_response": model_registry_lost_response,
            "cancel": NotApplicable(_NO_WORK),
            "corrupt": NotApplicable("the registry holds references; the ObjectStore checks the bytes"),
        },
        model_registry_basics,
    ),
    "ServingTarget": Suite(
        "ServingTarget",
        {
            "timeout": serving_target_timeout,
            "duplicate": serving_target_duplicate,
            "lost_response": serving_target_lost_response,
            "cancel": serving_target_cancel,
            "corrupt": serving_target_corrupt,
        },
        serving_target_basics,
    ),
    "DataSource": Suite(
        "DataSource",
        {
            "timeout": data_source_timeout,
            "duplicate": data_source_duplicate,
            "lost_response": data_source_lost_response,
            "cancel": NotApplicable("a fetch is bounded by its time limit and each file by its max_bytes"),
            "corrupt": data_source_corrupt,
        },
        data_source_basics,
    ),
    "SecretProvider": Suite(
        "SecretProvider",
        {
            "timeout": secret_provider_timeout,
            "duplicate": secret_provider_duplicate,
            "lost_response": secret_provider_lost_response,
            "cancel": NotApplicable("get starts no work"),
            "corrupt": NotApplicable("a secret is opaque; its consumer decides whether it is valid"),
        },
        secret_provider_basics,
    ),
    "AgentProvider": Suite(
        "AgentProvider",
        {
            "timeout": agent_provider_timeout,
            "duplicate": agent_provider_duplicate,
            "lost_response": agent_provider_lost_response,
            "cancel": agent_provider_cancel,
            "corrupt": agent_provider_corrupt,
        },
        agent_provider_basics,
    ),
}


def run_check[H](check: Callable[[H, Path], None], harness: H, tmp: Path) -> None:
    """Run one check. A port exception that escapes the check is a conformance failure (the adapter raised
    where the promise says it answers), so it becomes an `AssertionError`; `CapabilityMissing` and any other
    exception propagate (a declared missing capability, a vendor exception the adapter did not convert, or
    a fault of the kit itself)."""
    try:
        check(harness, tmp)
    except PortError as err:
        raise AssertionError(f"unexpected {type(err).__name__}: {err}") from err
    except AssertionError as err:
        if str(err):
            raise
        frame = traceback.extract_tb(err.__traceback__)[-1]  # a bare assert: name the line that failed
        name = getattr(check, "__name__", repr(check))
        raise AssertionError(f"{name}, line {frame.lineno}: {frame.line}") from err


def run_suite[H](suite: Suite[H], make: Callable[[], H], tmp: Path) -> SuiteReport:
    """Run every applicable check of `suite` on a fresh harness each. For adapters outside pytest; the P03
    tests parametrise the checks instead."""
    report = SuiteReport()
    checks: list[tuple[str, Callable[[H, Path], None]]] = [("basics", suite.basics)]
    checks += [(p, c) for p, c in suite.promises.items() if not isinstance(c, NotApplicable)]
    for name, check in checks:
        work = tmp / f"{suite.port}-{name}"
        work.mkdir(parents=True, exist_ok=True)
        try:
            run_check(check, make(), work)
        except AssertionError as err:
            report.failures.append(f"{suite.port}.{name}: {err}")
        except CapabilityMissing as err:
            report.unsupported.append(f"{suite.port}.{name}: {err}")
    return report
