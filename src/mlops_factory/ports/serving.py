"""ServingTarget: the Blue and Green slots that serve a candidate, and the route between them (design 19
§3; today `release/slots.py` and `runtime/router.py`).

At most two models are up per case (Blue and Green). A slot is named by (case, slot); today its durable
record is `runtime.manifest.SlotRecord` (case, port, candidate, an ownership token the launcher makes), so
a start is recognised by what it asks for - the candidate on that slot - not by a caller's key. A route
generation names exactly one route and is never rewritten; switching is a compare-and-swap on the expected
generation (`router.publish_route`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Protocol, runtime_checkable

from mlops_factory.contracts.base import Digest, FactoryModel, NonNegInt

SlotName = Literal["blue", "green"]  # today the ports 8101 and 8102
# `not_owned`: a worker holds the slot but cannot be proven to be ours; it is never signalled
SlotState = Literal["starting", "ready", "stopped", "failed", "not_owned"]


class SlotSpec(FactoryModel):
    case: str
    slot: SlotName
    candidate: Digest


class SlotStatus(FactoryModel):
    case: str
    slot: SlotName
    candidate: Digest
    upstream: str  # where the slot answers (today http://127.0.0.1:<port>)
    state: SlotState


class RetainedRelease(FactoryModel):
    """A release replaced by a switch whose worker still runs: re-sends of its unfinished request keys go
    there (today `router.RetainedRelease`)."""

    release_id: str
    candidate: Digest
    upstream: str


class Route(FactoryModel):
    case: str
    generation: NonNegInt
    release_id: str
    candidate: Digest
    upstream: str
    retained: tuple[RetainedRelease, ...] = ()


@runtime_checkable
class ServingTarget(Protocol):
    """Promises:

    - `timeout`: every operation honours `timeout_s` (`PortTimeout`); `ready` waits at most `timeout_s`
      and then answers False.
    - `duplicate`: `start` of a spec whose slot already runs that candidate and is the target's own returns
      the slot and launches nothing - also after a restart, since the slot record is durable and `find`
      recovers a worker whose record is only an intent (a crash between spawn and record). A slot held by
      another candidate, by a worker that is not ours, or a port in use raises `Refused` (`SlotBusy`), and
      nothing held is touched. `switch_route` is a compare-and-swap: a re-send raises `StaleVersion` and
      writes nothing.
    - `lost_response`: read with `find` (or start again: same slot, no second launch); after `switch_route`
      read with `route` (applied iff the route is at `generation`).
    - `cancel`: `stop` marks the slot record first, stops the worker (after `grace_s`, by force) and
      removes the record (today `stop_slot`); it returns `stopped`, or `not_owned` for a worker that cannot
      be proven ours (left running, its record untouched). It is idempotent: a slot without a record stops
      as `stopped`. A stopped slot is not `ready` and `find` returns None; a later `start` of the same spec
      launches a new worker.
    - `corrupt`: the worker checks the candidate's bytes against `candidate` when it loads them, after it
      was spawned (as today). A mismatch makes `start` raise `CorruptData` or leaves the slot `failed`;
      either way the slot never becomes `ready` and `switch_route` to it raises `Refused`.

    `switch_route` routes the case to the slot's `upstream`; it requires a ready slot serving `candidate`
    (`Refused` otherwise) and a generation greater than the current one (`StaleVersion`). `retained` lists
    replaced releases still running (the switched-to release is dropped from it). A slot without a record
    is not `ready`.
    """

    def start(self, spec: SlotSpec, *, timeout_s: float) -> SlotStatus: ...

    def find(self, case: str, slot: SlotName, *, timeout_s: float) -> SlotStatus | None: ...

    def ready(self, case: str, slot: SlotName, *, timeout_s: float) -> bool: ...

    def stop(self, case: str, slot: SlotName, *, grace_s: float, timeout_s: float) -> SlotState: ...

    def switch_route(
        self,
        case: str,
        *,
        slot: SlotName,
        release_id: str,
        candidate: Digest,
        generation: int,
        expected_generation: int | None,
        retained: Sequence[RetainedRelease] = (),
        timeout_s: float,
    ) -> Route:
        """Route the case to `slot` if the current route is at `expected_generation` (None: no route)."""
        ...

    def route(self, case: str, *, timeout_s: float) -> Route | None: ...
