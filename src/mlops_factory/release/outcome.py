"""Explaining a switch from request-level records (S05).

`switch_outcome(paths, case, op_id)` joins, for the requests the router answered since the operation
started (`route_requests`: generation, release, status, error code, reserved routing), the
prediction records of the same keys (`prediction_requests` / `prediction_events`, S02). Per phase
(routed under a generation before the switch, or at/after it) and per release it counts:

- requests, 2xx, 4xx, 5xx and the 5xx error codes (the worker's, e.g. `inference_failed`,
  `record_unavailable`, or the router's own `upstream_unavailable` / `upstream_timeout`);
- requests sent to the release their key was reserved for (unfinished resends, S05-S8);
- **replays**: a resend of a finished key, answered with the stored body of the release that
  answered it first (the router names that release). A replay is counted apart, per that release:
  it is not a new request, never a misattribution and never part of the 5xx rate;
- **misattributed**: a 200 whose prediction record names another release than the one the router
  sent it to, and **unrecorded**: a 200 without a completed prediction record (both must be 0);
- **wrong answers**, when a `judge(event) -> True (wrong) | False (right) | None (unknown)` is given
  (e.g. mature labels looked up by the event's input digest): judged once per key.

The verdict is about the release switched to, after the switch: `rollback` if any answer is
misattributed or unrecorded, or its 5xx rate exceeds the deployment contract's `max_error_rate`;
`inconclusive` with fewer than `min_requests` requests; else `keep`. Wrong-answer counts are
reported, never decided on here (the contract has no threshold for them; quality was decided by the
acceptance evaluation and is followed up by monitoring). Only counts, codes and latencies leave this
module: no record, output value or label.

`SwitchTracker` keeps the counts and reads only the request records after the last one it saw, at
most `batch` per `update()` (the guard polls it); `switch_outcome` reads everything at once.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from mlops_factory.paths import FactoryPaths

from .checks import deployment_contract
from .store import ReleaseStore

Judge = Callable[[Mapping[str, Any]], bool | None]
Verdict = Literal["keep", "rollback", "inconclusive"]


@dataclass
class ReleaseCounts:
    requests: int = 0
    ok: int = 0
    client_errors: int = 0
    server_errors: int = 0
    errors: Counter[str] = field(default_factory=Counter)
    reserved: int = 0
    replayed: int = 0
    unrecorded: int = 0
    misattributed: int = 0
    judged: int = 0
    wrong: int = 0
    unjudged: int = 0
    latencies: list[float] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        lat = sorted(self.latencies)
        p95 = lat[max(0, math.ceil(0.95 * len(lat)) - 1)] if lat else None
        return {
            "requests": self.requests,
            "ok": self.ok,
            "client_errors": self.client_errors,
            "server_errors": self.server_errors,
            "errors": dict(sorted(self.errors.items())),
            "reserved": self.reserved,
            "replayed": self.replayed,
            "unrecorded": self.unrecorded,
            "misattributed": self.misattributed,
            "judged": self.judged,
            "wrong": self.wrong,
            "unjudged": self.unjudged,
            "p95_latency_ms": None if p95 is None else round(p95, 3),
        }


@dataclass(frozen=True)
class SwitchOutcome:
    op_id: str
    kind: str
    state: str
    from_release: str | None
    to_release: str
    switched_generation: int | None
    since: float
    until: float
    before: dict[str, dict[str, Any]]
    after: dict[str, dict[str, Any]]
    verdict: Verdict
    reasons: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "reasons": list(self.reasons)}


class SwitchTracker:
    """The outcome of one operation, updated from the request records it has not read yet."""

    def __init__(
        self,
        paths: FactoryPaths,
        case: str,
        op_id: str,
        *,
        judge: Judge | None = None,
        min_requests: int = 1,
        max_error_rate: float | None = None,
        batch: int = 2000,
    ) -> None:
        with ReleaseStore(paths) as store:
            op = store.operation(op_id)
        if op is None or op.case != case:
            raise KeyError(f"no release operation {op_id} for {case}")
        self.paths, self.case, self.op = paths, case, op
        self.judge, self.min_requests, self.batch = judge, min_requests, max(1, int(batch))
        self.rate = (
            float(deployment_contract(paths, case).slo.max_error_rate)
            if max_error_rate is None
            else max_error_rate
        )
        self.phases: dict[str, dict[str, ReleaseCounts]] = {"before": {}, "after": {}}
        self.last_seq = 0
        self.until = op.started_epoch
        self._judged: set[str] = set()

    def update(self, *, until: float | None = None) -> SwitchOutcome:
        """Read at most `batch` new request records (up to `until`, default now) and return the outcome."""
        end = time.time() if until is None else until
        with ReleaseStore(self.paths) as store:
            rows = store.route_requests(
                self.case, since=self.op.started_epoch, until=end, after_seq=self.last_seq, limit=self.batch
            )
            preds = store.predictions([r.key for r in rows], with_events=self.judge is not None)
        self.until = end
        switch = self.op.to_generation
        for r in rows:
            self.last_seq = r.seq
            phase = "after" if switch is not None and r.generation >= switch else "before"
            c = self.phases[phase].setdefault(r.release_id, ReleaseCounts())
            if r.replayed:  # the stored answer of a finished key: not a new request of this release
                c.replayed += 1
                continue
            c.requests += 1
            c.latencies.append(r.latency_ms)
            c.reserved += int(r.reserved)
            if 400 <= r.status < 500:
                c.client_errors += 1
            elif r.status >= 500 or r.status < 200:
                c.server_errors += 1
                c.errors[r.error or str(r.status)] += 1
            if r.status != 200:
                continue
            c.ok += 1
            p = preds.get(r.key)
            if p is None or p.state != "ok":
                c.unrecorded += 1
                continue
            if p.release_id != r.release_id:
                c.misattributed += 1
                continue
            if self.judge is None or r.key in self._judged:
                continue
            self._judged.add(r.key)
            for ev in p.events:
                if ev.get("status") != "ok":
                    continue
                wrong = self.judge(ev)
                if wrong is None:
                    c.unjudged += 1
                else:
                    c.judged += 1
                    c.wrong += int(bool(wrong))
        return self.outcome()

    def drained(self) -> bool:
        """True when the last update read fewer records than its batch (nothing is left to read)."""
        with ReleaseStore(self.paths) as store:
            more = store.route_requests(
                self.case, since=self.op.started_epoch, until=self.until, after_seq=self.last_seq, limit=1
            )
        return not more

    def outcome(self) -> SwitchOutcome:
        op, rate = self.op, self.rate
        reasons: list[str] = []
        every = [c for ph in self.phases.values() for c in ph.values()]
        bad = sum(c.misattributed + c.unrecorded for c in every)
        target = self.phases["after"].get(op.to_release, ReleaseCounts())
        if bad:
            reasons.append(f"{bad} answer(s) were not recorded for the release that was routed")
        if target.requests and target.server_errors / target.requests > rate:
            reasons.append(
                f"{op.to_release} answered {target.server_errors} of {target.requests} request(s) with 5xx "
                f"({dict(target.errors)}), above the contract's max_error_rate {rate:g}"
            )
        verdict: Verdict
        if reasons:
            verdict = "rollback"
        elif target.requests < self.min_requests:
            verdict = "inconclusive"
            reasons.append(
                f"{target.requests} request(s) reached {op.to_release} after the switch"
                f" (< {self.min_requests})"
            )
        else:
            verdict = "keep"
        return SwitchOutcome(
            op_id=op.op_id,
            kind=op.kind,
            state=op.state,
            from_release=op.from_release,
            to_release=op.to_release,
            switched_generation=op.to_generation,
            since=op.started_epoch,
            until=self.until,
            before={k: v.as_dict() for k, v in self.phases["before"].items()},
            after={k: v.as_dict() for k, v in self.phases["after"].items()},
            verdict=verdict,
            reasons=tuple(reasons),
        )


def switch_outcome(
    paths: FactoryPaths,
    case: str,
    op_id: str,
    *,
    judge: Judge | None = None,
    until: float | None = None,
    min_requests: int = 1,
    max_error_rate: float | None = None,
) -> SwitchOutcome:
    """The whole outcome of an operation (every request record since it started, up to `until`)."""
    tracker = SwitchTracker(
        paths, case, op_id, judge=judge, min_requests=min_requests, max_error_rate=max_error_rate
    )
    end = time.time() if until is None else until
    out = tracker.update(until=end)
    while not tracker.drained():
        out = tracker.update(until=end)
    return out
