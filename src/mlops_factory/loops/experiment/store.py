"""Durable experiment-loop state in the control ledger (L01; the same scheme as `loops.store`, H04).

A loop is an event-sourced entity of the W01 ledger: entity `experiment_loop`, id
`exploop-<request>-<generation>`. Its state is the fold of its events (append-only, hash-chained);
nothing about it lives in a conversation or a process. Every append is a compare-and-swap inside
one IMMEDIATE transaction on the last event seq the caller has seen (`StaleLoop` otherwise), and a
`transition` must be in `TRANSITIONS`. One request has at most one open loop. No new table.

States

    observing -> proposing -> checking -> running -> comparing -> proposing ...
                     ^            |                       (decision recorded)
                     +------------+  (proposal refused before any trial)
    proposing/checking -> frozen | kept | halted          (stop rules, final)
    every working state -> stopped                         (kill switch; resumes where it was)

A search loop (N02) adds events, no state: `range_admitted` (a hypothesis's ranges passed the scope
check; `checking -> proposing`), a `proposal` with `source: optuna` (one point of the study, drawn
inside an admitted range, which then runs as a one-point hypothesis), `range_closed` and
`tuning_trial` (the study's typed record of a trial that ended: complete, failed or cancelled).

One experiment loop runs per project at a time: the `experiment_loop` row of the `leases` table
holds the running process (pid + start time) and its heartbeat; a live holder keeps it, a dead one
is taken over by the next run, which resumes the open loop of the request.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

import psutil

from mlops_factory.control.db import write_tx
from mlops_factory.control.ledger import IllegalTransition, Ledger

ENTITY = "experiment_loop"
LEASE = "experiment_loop"
LEASE_SECONDS = 30.0

WORKING = ("observing", "proposing", "checking", "running", "comparing")
PAUSED = ("stopped",)
FINAL = ("frozen", "kept", "halted")
STATES = (*WORKING, *PAUSED, *FINAL)
_END = frozenset({"frozen", "kept", "halted", "stopped"})
TRANSITIONS: dict[str, frozenset[str]] = {
    "observing": frozenset({"proposing", "halted", "stopped"}),
    # proposing/checking -> running: an admitted trial left open by a crash runs before anything else
    "proposing": frozenset({"checking", "running"}) | _END,
    "checking": frozenset({"running", "proposing"}) | _END,
    "running": frozenset({"comparing", "proposing"}) | _END,
    "comparing": frozenset({"proposing"}) | _END,
    "stopped": frozenset({*WORKING, "halted"}),
    "frozen": frozenset(),
    "kept": frozenset(),
    "halted": frozenset(),
}


class LoopError(RuntimeError):
    pass


class StaleLoop(LoopError):
    """Someone appended to this loop after the caller read it."""


class LoopBusy(LoopError):
    """Another live process runs an experiment loop in this project."""


@dataclass
class Trial:
    n: int
    proposal: int
    admitted: dict[str, Any]
    attempts: dict[int, dict[str, Any]] = field(default_factory=dict)  # attempt -> started/result/...
    result: dict[str, Any] | None = None  # the successful attempt's result
    decision: dict[str, Any] | None = None
    failed: dict[str, Any] | None = None  # a non-transient failure (or transient retries exhausted)

    @property
    def attempt(self) -> int:
        return max(self.attempts) if self.attempts else 0


@dataclass
class ExpView:
    loop_id: str
    request: str
    case: str
    generation: int
    seq: int
    state: str = "observing"
    reason: str | None = None
    resume_to: str | None = None
    state_detail: dict[str, Any] = field(default_factory=dict)  # detail of the latest transition
    created: dict[str, Any] = field(default_factory=dict)
    observation: dict[str, Any] | None = None  # the incumbent's measurement (trial 0)
    proposals: list[dict[str, Any]] = field(default_factory=list)  # stored proposals, in order
    checked: set[int] = field(default_factory=set)  # proposal indexes already checked
    refusals: list[dict[str, Any]] = field(default_factory=list)
    calls: dict[int, dict[str, Any]] = field(default_factory=dict)  # proposer call -> started/child/result
    trials: dict[int, Trial] = field(default_factory=dict)
    incumbent: dict[str, Any] | None = None  # {"trial": n, "outputs": {...}, "metric": {...}}
    stagnation: int = 0
    refused_in_row: int = 0
    claims: list[dict[str, Any]] = field(default_factory=list)
    ranges: dict[int, dict[str, Any]] = field(default_factory=dict)
    """Search ranges admitted by a search loop (N02), by the proposal that named them: the admission
    event, `points` (indexes of the point proposals the study drew from it) and whether it is closed."""
    tuned: dict[int, dict[str, Any]] = field(default_factory=dict)
    """Point proposal index -> the `tuning_trial` event: the study's typed record of that trial."""
    sync_failed: dict[int, dict[str, Any]] = field(default_factory=dict)
    """Point proposals whose study trial could not be found (`tuning_sync_failed`): an explicit record."""
    resumes: int = 0
    events: int = 0
    final: dict[str, Any] | None = None

    @property
    def pending_proposal(self) -> int | None:
        """The latest stored proposal that has not been checked yet (replayed, never regenerated)."""
        for i in range(len(self.proposals) - 1, -1, -1):
            if i not in self.checked:
                return i
        return None

    @property
    def current_trial(self) -> Trial | None:
        open_ = [t for t in self.trials.values() if t.decision is None and t.failed is None]
        return open_[-1] if open_ else None

    @property
    def trial_count(self) -> int:
        return len([n for n in self.trials if n >= 1])


def loop_id(request: str, generation: int) -> str:
    return f"exploop-{request}-{generation}"


def _rows(led: Ledger, lid: str) -> list[dict[str, Any]]:
    rows = led.conn.execute(
        "SELECT seq, ts, kind, from_state, to_state, actor, detail_json FROM events"
        " WHERE entity=? AND entity_id=? ORDER BY seq",
        (ENTITY, lid),
    ).fetchall()
    return [dict(r) | {"detail": json.loads(r["detail_json"])} for r in rows]


def fold(led: Ledger, lid: str) -> ExpView:
    rows = _rows(led, lid)
    if not rows or rows[0]["kind"] != "created":
        raise LoopError(f"unknown experiment loop {lid}")
    first = rows[0]["detail"]
    v = ExpView(lid, str(first["request"]), str(first["case"]), int(first["generation"]), 0)
    for r in rows:
        d, kind = r["detail"], r["kind"]
        v.seq, v.events = int(r["seq"]), v.events + 1
        if kind == "created":
            v.created = dict(d)
        elif kind == "transition":
            frm, to = r["from_state"], r["to_state"]
            v.state, v.state_detail = to, dict(d)
            if to in PAUSED:
                v.reason, v.resume_to = d.get("reason"), d.get("resume_to")
            elif frm in PAUSED:
                v.reason, v.resume_to = None, None
            if to in FINAL:
                v.reason, v.final = d.get("reason"), dict(d)
        elif kind == "observed":
            v.observation = dict(d)
            v.incumbent = {"trial": 0, "outputs": d["outputs"], "metric": d["metric"], "params": d["params"]}
            if 0 in v.trials:
                v.trials[0].decision = {"outcome": "observed", "metric": d["metric"]}
        elif kind in ("claude_started", "claude_child", "claude_result"):
            v.calls.setdefault(int(d["call"]), {})[kind] = d
        elif kind == "proposal":
            v.proposals.append(dict(d))
            tu = d.get("tuning")
            if isinstance(tu, dict) and int(tu.get("range", -1)) in v.ranges:
                v.ranges[int(tu["range"])]["points"].append(len(v.proposals) - 1)
        elif kind == "range_admitted":
            v.checked.add(int(d["proposal"]))
            v.refused_in_row = 0
            v.ranges[int(d["proposal"])] = {**d, "points": [], "closed": False}
        elif kind == "range_closed":
            if int(d["proposal"]) in v.ranges:
                v.ranges[int(d["proposal"])]["closed"] = True
        elif kind == "tuning_trial":
            v.tuned[int(d["proposal"])] = dict(d)
        elif kind == "tuning_sync_failed" and "proposal" in d:
            v.sync_failed[int(d["proposal"])] = dict(d)
        elif kind == "proposal_refused":
            v.checked.add(int(d["proposal"]))
            v.refusals.append(dict(d))
            v.refused_in_row += 1
        elif kind == "claim_refused":
            v.claims.append(dict(d))
        elif kind == "trial_admitted":
            n = int(d["trial"])
            v.checked.add(int(d["proposal"]))
            v.refused_in_row = 0
            v.trials[n] = Trial(n=n, proposal=int(d["proposal"]), admitted=dict(d))
        elif kind in ("attempt_reserved", "trial_started", "trial_result", "orphan_stopped"):
            t = v.trials[int(d["trial"])]
            t.attempts.setdefault(int(d["attempt"]), {})[kind] = d
            if kind == "trial_result" and d.get("ok"):
                t.result = dict(d)
        elif kind == "trial_failed":
            t = v.trials[int(d["trial"])]
            t.failed = dict(d)
            if t.n >= 1:
                v.stagnation += 1
        elif kind == "decision":
            t = v.trials[int(d["trial"])]
            t.decision = dict(d)
            if d["outcome"] == "adopted":
                v.stagnation = 0
                v.incumbent = {
                    "trial": t.n,
                    "outputs": t.result["outputs"] if t.result else {},
                    "metric": d["metric"],
                    "params": t.admitted["params"],
                }
            else:
                v.stagnation += 1
        elif kind == "resumed":
            v.resumes += 1
    return v


def holdout_uses(led: Ledger, case: str) -> dict[str, int]:
    """The evaluations admitted per holdout for `case`, counting the records of both names of a built-in case.

    A holdout keeps its identity across the rename (`caseids.holdout_case`), so the rows written before the
    switch (case `fraud`) and since (`fraud_demo`) are uses of the same holdout and count together."""
    from mlops_factory import caseids

    names = caseids.record_names(case)
    marks = ",".join("?" for _ in names)
    rows = led.conn.execute(
        f"SELECT holdout, COUNT(*) AS n FROM evaluation_intake WHERE case_id IN ({marks})"  # noqa: S608
        " GROUP BY holdout ORDER BY holdout",
        names,
    ).fetchall()
    return {str(r["holdout"]): int(r["n"]) for r in rows}


def loops_for(led: Ledger, request: str) -> list[str]:
    rows = led.conn.execute(
        "SELECT entity_id FROM events WHERE entity=? AND kind='created' AND entity_id LIKE ? ORDER BY seq",
        (ENTITY, f"exploop-{request}-%"),
    ).fetchall()
    return [
        str(r["entity_id"]) for r in rows if str(r["entity_id"]).rsplit("-", 1)[0] == f"exploop-{request}"
    ]


def all_loops(led: Ledger) -> list[str]:
    rows = led.conn.execute(
        "SELECT entity_id FROM events WHERE entity=? AND kind='created' ORDER BY seq", (ENTITY,)
    ).fetchall()
    return [str(r["entity_id"]) for r in rows]


def latest(led: Ledger, request: str) -> ExpView | None:
    ids = loops_for(led, request)
    return fold(led, ids[-1]) if ids else None


def _last_seq(led: Ledger, lid: str) -> int:
    r = led.conn.execute(
        "SELECT MAX(seq) AS s FROM events WHERE entity=? AND entity_id=?", (ENTITY, lid)
    ).fetchone()
    return int(r["s"] or 0)


def _state_of(led: Ledger, lid: str) -> str:
    row = led.conn.execute(
        "SELECT to_state FROM events WHERE entity=? AND entity_id=? AND kind='transition'"
        " ORDER BY seq DESC LIMIT 1",
        (ENTITY, lid),
    ).fetchone()
    return "observing" if row is None else str(row["to_state"])


def create(led: Ledger, request: str, *, actor: str, generation: int, detail: dict[str, Any]) -> ExpView:
    lid = loop_id(request, generation)
    with write_tx(led.conn):
        ids = loops_for(led, request)
        if lid in ids:
            raise StaleLoop(f"{lid} already exists")
        for prev in ids:
            if _state_of(led, prev) not in FINAL:
                raise LoopError(f"{prev} is still open; resume it instead of starting a new loop")
        led._append_event(
            ENTITY,
            lid,
            "created",
            actor,
            to_state="observing",
            detail={**detail, "request": request, "generation": generation},
        )
    return fold(led, lid)


def append(
    led: Ledger,
    view: ExpView,
    kind: str,
    actor: str,
    *,
    to_state: str | None = None,
    detail: dict[str, Any] | None = None,
) -> ExpView:
    """CAS append on top of `view.seq`. A `transition` must be legal from the current state."""
    with write_tx(led.conn):
        if _last_seq(led, view.loop_id) != view.seq:
            raise StaleLoop(f"{view.loop_id} changed since seq {view.seq}")
        if kind == "transition":
            if to_state not in TRANSITIONS.get(view.state, frozenset()):
                raise IllegalTransition(f"{view.loop_id}: {view.state} -> {to_state} is not allowed")
            led._append_event(
                ENTITY, view.loop_id, kind, actor, from_state=view.state, to_state=to_state, detail=detail
            )
        else:
            led._append_event(ENTITY, view.loop_id, kind, actor, detail=detail)
    return fold(led, view.loop_id)


def events(led: Ledger, lid: str | None = None) -> list[dict[str, Any]]:
    if lid is not None:
        return _rows(led, lid)
    rows = led.conn.execute(
        "SELECT seq, ts, entity_id, kind, from_state, to_state, actor, detail_json FROM events"
        " WHERE entity=? ORDER BY seq",
        (ENTITY,),
    ).fetchall()
    return [dict(r) | {"detail": json.loads(r["detail_json"])} for r in rows]


# ---------------------------------------------------------------------------- lease


def alive(pid: int, create_time: float) -> bool:
    try:
        return abs(psutil.Process(pid).create_time() - create_time) < 0.05
    except psutil.Error:
        return False


def acquire_lease(led: Ledger, owner: str) -> dict[str, Any] | None:
    """Take the project's experiment-loop lease. Returns the previous (dead) holder's row, if any."""
    me = psutil.Process(os.getpid())
    with write_tx(led.conn):
        row = led.conn.execute("SELECT * FROM leases WHERE name=?", (LEASE,)).fetchone()
        prev = dict(row) if row is not None else None
        if prev is not None and prev["pid"] != me.pid and alive(prev["pid"], prev["pid_create_time"]):
            raise LoopBusy(f"an experiment loop runs in pid {prev['pid']} ({prev['owner']})")
        led.conn.execute(
            "INSERT INTO leases(name, owner, pid, pid_create_time, expires_at, updated_at)"
            " VALUES (?,?,?,?,?,?)"
            " ON CONFLICT(name) DO UPDATE SET owner=excluded.owner, pid=excluded.pid,"
            " pid_create_time=excluded.pid_create_time, expires_at=excluded.expires_at,"
            " updated_at=excluded.updated_at",
            (LEASE, owner, me.pid, me.create_time(), time.time() + LEASE_SECONDS, led.now()),
        )
    return prev


def heartbeat(led: Ledger, owner: str) -> bool:
    with write_tx(led.conn):
        cur = led.conn.execute(
            "UPDATE leases SET expires_at=?, updated_at=? WHERE name=? AND pid=? AND owner=?",
            (time.time() + LEASE_SECONDS, led.now(), LEASE, os.getpid(), owner),
        )
        return cur.rowcount == 1


def release_lease(led: Ledger) -> None:
    with write_tx(led.conn):
        led.conn.execute("DELETE FROM leases WHERE name=? AND pid=?", (LEASE, os.getpid()))
