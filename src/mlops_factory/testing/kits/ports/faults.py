"""Fault injection shared by the fake ports (P03).

A fake consults its `Faults` at the start (`enter`) and the end (`leave`) of every operation:

- `stall_next(op)`: the next call of `op` gets no answer within its time limit and is *not* applied. A
  correct fake waits up to `timeout_s` (at most `STALL_S`) and raises `PortTimeout`.
- `late_next(op)`: the next call of `op` *is* applied, but its answer comes after the time limit: the
  caller sees `PortTimeout` and must be able to re-send safely.
- `lose_next(op)`: the next call of `op` is applied, but its response is lost (`PortUnavailable`).
- `effects`: how many times each kind of side effect happened (an object written, a job created, a run
  launched, ...), so a check can tell one execution from two.

`broken` names the one mutation a deliberately broken fake carries, so the conformance kit can be shown to
catch it: one per promise, plus `volatile_keys` (the fake keeps its idempotency names in memory only, so a
restart forgets them). `None` is the correct fake.
"""

from __future__ import annotations

import threading
import time
from collections import Counter
from collections.abc import Callable
from typing import Literal

from mlops_factory.ports.common import Promise
from mlops_factory.ports.errors import PortTimeout, PortUnavailable

# how long a stalled call would take; longer than the conformance kit's short time limit
STALL_S = 0.3

Mutation = Promise | Literal["volatile_keys"]
MUTATIONS: tuple[Mutation, ...] = (
    "timeout",
    "duplicate",
    "lost_response",
    "cancel",
    "corrupt",
    "volatile_keys",
)


class Faults:
    def __init__(self, broken: Mutation | None = None) -> None:
        self.broken = broken
        self._stall: set[str] = set()
        self._late: set[str] = set()
        self._lose: set[str] = set()
        self._effects: Counter[str] = Counter()
        self._lock = threading.Lock()

    def stall_next(self, op: str) -> None:
        with self._lock:
            self._stall.add(op)

    def late_next(self, op: str) -> None:
        with self._lock:
            self._late.add(op)

    def lose_next(self, op: str) -> None:
        with self._lock:
            self._lose.add(op)

    def effect(self, kind: str) -> None:
        with self._lock:
            self._effects[kind] += 1

    def effects(self, kind: str) -> int:
        with self._lock:
            return self._effects[kind]

    def _take(self, faults: set[str], op: str) -> bool:
        with self._lock:
            found = op in faults
            faults.discard(op)
            return found

    def enter(self, op: str, timeout_s: float) -> None:
        """Start an operation: check the limit and play a stall (nothing applied)."""
        if not timeout_s > 0:
            raise ValueError(f"{op}: timeout_s must be > 0, got {timeout_s}")
        if not self._take(self._stall, op):
            return
        if self.broken == "timeout":
            time.sleep(STALL_S)  # mutation: blocks past its limit and then carries on
            return
        time.sleep(min(timeout_s, STALL_S))
        raise PortTimeout(f"{op}: no answer within {timeout_s} s")

    def leave(self, op: str, timeout_s: float, *, forget: Callable[[], object] | None = None) -> None:
        """End an applied operation: play a late or a lost response. `forget` undoes the record of the
        request's name (not its effect); the `lost_response` mutation calls it, so a re-send executes
        again."""
        late = self._take(self._late, op)
        lost = self._take(self._lose, op)
        if not (late or lost):
            return
        if self.broken == "lost_response" and forget is not None:
            forget()
        if late:
            if self.broken == "timeout":
                time.sleep(STALL_S)  # mutation: answers late instead of timing out
                return
            time.sleep(min(timeout_s, STALL_S))
            raise PortTimeout(f"{op}: applied, but no answer within {timeout_s} s")
        raise PortUnavailable(f"{op}: the response was lost")
