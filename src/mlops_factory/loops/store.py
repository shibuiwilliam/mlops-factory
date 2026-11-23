"""Durable development-loop state in the control ledger (H04).

A loop is an event-sourced entity in the W01 ledger: entity `dev_loop`, id `devloop-<TASK>-<gen>`.
Its state is the fold of its events (append-only, hash-chained); nothing about it lives in a
conversation. Every append is a compare-and-swap inside one IMMEDIATE transaction: the caller
names the last event seq it has seen, and an append on top of a newer event is refused
(`StaleLoop`), so two processes can never interleave transitions of one loop.

One loop runs per project at a time: the `dev_loop` row of the `leases` table holds the running
process (pid + process start time) and its heartbeat. A live holder keeps the lease; a dead one is
taken over by the next run, which resumes the same loop (see `loops.dev`).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

import psutil

from mlops_factory.control.db import write_tx
from mlops_factory.control.ledger import IllegalTransition, Ledger, LedgerError

ENTITY = "dev_loop"
LEASE = "dev_loop"
LEASE_SECONDS = 30.0

WORKING = ("selected", "implementing", "fast_checks", "scenarios", "diff_checks", "fixing")
PAUSED = ("waiting_human", "stopped")
FINAL = ("done", "abandoned")
STATES = (*WORKING, *PAUSED, *FINAL)
_FROM_WORK = frozenset({"waiting_human", "stopped"})
TRANSITIONS: dict[str, frozenset[str]] = {
    "selected": frozenset({"implementing"}) | _FROM_WORK,
    "implementing": frozenset({"fast_checks", "fixing"}) | _FROM_WORK,
    "fast_checks": frozenset({"scenarios", "fixing"}) | _FROM_WORK,
    "scenarios": frozenset({"diff_checks", "fixing"}) | _FROM_WORK,
    "diff_checks": frozenset({"done", "fixing"}) | _FROM_WORK,
    "fixing": frozenset({"implementing"}) | _FROM_WORK,
    # a paused loop returns to the working state it recorded (`resume_to`)
    "stopped": frozenset(WORKING),
    "waiting_human": frozenset({*WORKING, "abandoned"}),
    "done": frozenset(),
    "abandoned": frozenset(),
}


class LoopError(RuntimeError):
    pass


class StaleLoop(LoopError):
    """Someone appended to this loop after the caller read it."""


class LoopBusy(LoopError):
    """Another live process runs a development loop in this project."""


@dataclass
class LoopView:
    loop_id: str
    task_id: str
    generation: int
    seq: int
    state: str = "selected"
    reason: str | None = None
    resume_to: str | None = None
    pause_detail: dict[str, Any] = field(default_factory=dict)
    baseline: dict[str, Any] = field(default_factory=dict)
    attempts: int = 0  # Claude calls admitted (the current attempt is attempts - 1)
    fixes: int = 0
    failures: list[dict[str, Any]] = field(default_factory=list)  # all, in order
    epoch_start: int = 0  # failures before this index were judged by a human
    calls: dict[int, dict[str, Any]] = field(default_factory=dict)  # attempt -> started/result/child
    evidence: dict[str, Any] | None = None  # the loop's latest own verify run
    claims: list[dict[str, Any]] = field(default_factory=list)
    resumes: int = 0
    events: int = 0
    rebaselined: bool = False  # the latest human decision re-pinned reviewed changes
    forbidden: dict[str, Any] | None = None  # checkpoint of the forbidden-file scan after the last verify

    @property
    def attempt(self) -> int:
        return self.attempts - 1

    @property
    def recent_failures(self) -> list[dict[str, Any]]:
        return self.failures[self.epoch_start :]


def loop_id(task_id: str, generation: int) -> str:
    return f"devloop-{task_id}-{generation}"


def _rows(led: Ledger, lid: str) -> list[dict[str, Any]]:
    import json

    rows = led.conn.execute(
        "SELECT seq, ts, kind, from_state, to_state, actor, detail_json FROM events"
        " WHERE entity=? AND entity_id=? ORDER BY seq",
        (ENTITY, lid),
    ).fetchall()
    return [dict(r) | {"detail": json.loads(r["detail_json"])} for r in rows]


def fold(led: Ledger, lid: str) -> LoopView:
    rows = _rows(led, lid)
    if not rows or rows[0]["kind"] != "created":
        raise LoopError(f"unknown loop {lid}")
    first = rows[0]["detail"]
    v = LoopView(loop_id=lid, task_id=first["task"], generation=int(first["generation"]), seq=0)
    for r in rows:
        d, kind = r["detail"], r["kind"]
        v.seq, v.events = int(r["seq"]), v.events + 1
        if kind == "created":
            v.baseline = dict(d)
        elif kind == "transition":
            frm, to = r["from_state"], r["to_state"]
            v.state = to
            if to == "implementing":
                v.attempts += 1
                if frm == "fixing":
                    v.fixes += 1
                v.calls[v.attempts - 1] = {"admitted": d}
            if to == "fixing" and d.get("failure"):
                v.failures.append(dict(d["failure"]))
            if to in PAUSED:
                v.reason, v.resume_to = d.get("reason"), d.get("resume_to")
                v.pause_detail = {k: x for k, x in d.items() if k not in ("reason", "resume_to")}
            elif frm in PAUSED:
                v.reason, v.resume_to, v.pause_detail = None, None, {}
        elif kind in ("claude_started", "claude_child", "claude_result"):
            v.calls.setdefault(int(d["attempt"]), {})[kind] = d
        elif kind == "evidence":
            v.evidence = dict(d)
            if d.get("forbidden_ref"):
                v.forbidden = {"ref": d["forbidden_ref"], "digest": d["forbidden_digest"]}
        elif kind == "claim_refused":
            v.claims.append(dict(d))
        elif kind == "baseline_reset":  # a human re-pinned reviewed versions (new checkpoint)
            v.baseline = {
                **v.baseline,
                "protected": d["protected"],
                "baseline_ref": d["baseline_ref"],
                "baseline_digest": d["baseline_digest"],
            }
        elif kind == "human_resume":
            v.epoch_start = len(v.failures)
            v.rebaselined = bool(d.get("rebaseline"))
        elif kind == "resumed":
            v.resumes += 1
    return v


def loops_for(led: Ledger, task_id: str) -> list[str]:
    rows = led.conn.execute(
        "SELECT entity_id FROM events WHERE entity=? AND kind='created' AND entity_id LIKE ? ORDER BY seq",
        (ENTITY, f"devloop-{task_id}-%"),
    ).fetchall()
    return [str(r["entity_id"]) for r in rows]


def active(led: Ledger, task_id: str) -> LoopView | None:
    """The task's latest loop unless it is final (done/abandoned)."""
    ids = loops_for(led, task_id)
    if not ids:
        return None
    v = fold(led, ids[-1])
    return None if v.state in FINAL else v


def latest(led: Ledger, task_id: str) -> LoopView | None:
    ids = loops_for(led, task_id)
    return fold(led, ids[-1]) if ids else None


def _last_seq(led: Ledger, lid: str) -> int:
    r = led.conn.execute(
        "SELECT MAX(seq) AS s FROM events WHERE entity=? AND entity_id=?", (ENTITY, lid)
    ).fetchone()
    return int(r["s"] or 0)


def create(led: Ledger, task_id: str, *, actor: str, generation: int, detail: dict[str, Any]) -> LoopView:
    """Append the `created` event of loop `generation`; refused while another loop of the task is open."""
    lid = loop_id(task_id, generation)
    with write_tx(led.conn):
        ids = [
            r["entity_id"]
            for r in led.conn.execute(
                "SELECT entity_id FROM events WHERE entity=? AND kind='created' AND entity_id LIKE ?",
                (ENTITY, f"devloop-{task_id}-%"),
            )
        ]
        if lid in ids:
            raise StaleLoop(f"{lid} already exists")
        for prev in ids:  # never two open loops for one task
            state = led.conn.execute(
                "SELECT to_state FROM events WHERE entity=? AND entity_id=? AND kind='transition'"
                " ORDER BY seq DESC LIMIT 1",
                (ENTITY, prev),
            ).fetchone()
            if state is None or state["to_state"] not in FINAL:
                raise LoopError(f"{prev} is still open; resume it instead of starting a new loop")
        led._append_event(
            ENTITY,
            lid,
            "created",
            actor,
            to_state="selected",
            detail={**detail, "task": task_id, "generation": generation},
        )
    return fold(led, lid)


def append(
    led: Ledger,
    view: LoopView,
    kind: str,
    actor: str,
    *,
    to_state: str | None = None,
    detail: dict[str, Any] | None = None,
) -> LoopView:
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


# ---------------------------------------------------------------------------- lease


def _alive(pid: int, create_time: float) -> bool:
    try:
        return abs(psutil.Process(pid).create_time() - create_time) < 0.05
    except psutil.Error:
        return False


def acquire_lease(led: Ledger, owner: str, *, now: float | None = None) -> dict[str, Any] | None:
    """Take the project's loop lease for `owner`. Returns the previous (dead) holder's row, if any."""
    me = psutil.Process(os.getpid())
    t = time.time() if now is None else now
    with write_tx(led.conn):
        row = led.conn.execute("SELECT * FROM leases WHERE name=?", (LEASE,)).fetchone()
        prev = dict(row) if row is not None else None
        if prev is not None and prev["pid"] != me.pid and _alive(prev["pid"], prev["pid_create_time"]):
            raise LoopBusy(f"a development loop runs in pid {prev['pid']} ({prev['owner']})")
        led.conn.execute(
            "INSERT INTO leases(name, owner, pid, pid_create_time, expires_at, updated_at)"
            " VALUES (?,?,?,?,?,?)"
            " ON CONFLICT(name) DO UPDATE SET owner=excluded.owner, pid=excluded.pid,"
            " pid_create_time=excluded.pid_create_time, expires_at=excluded.expires_at,"
            " updated_at=excluded.updated_at",
            (LEASE, owner, me.pid, me.create_time(), t + LEASE_SECONDS, led.now()),
        )
    return prev


def heartbeat(led: Ledger, owner: str) -> bool:
    """Refresh the lease; False if this process no longer holds it."""
    with write_tx(led.conn):
        cur = led.conn.execute(
            "UPDATE leases SET expires_at=?, updated_at=? WHERE name=? AND pid=? AND owner=?",
            (time.time() + LEASE_SECONDS, led.now(), LEASE, os.getpid(), owner),
        )
        return cur.rowcount == 1


def release_lease(led: Ledger) -> None:
    with write_tx(led.conn):
        led.conn.execute("DELETE FROM leases WHERE name=? AND pid=?", (LEASE, os.getpid()))


def last_beat(prev: dict[str, Any] | None) -> float | None:
    """Epoch of the previous holder's last heartbeat (from its lease row)."""
    if not prev:
        return None
    return float(prev["expires_at"]) - LEASE_SECONDS


__all__ = [
    "FINAL",
    "PAUSED",
    "STATES",
    "TRANSITIONS",
    "WORKING",
    "LedgerError",
    "LoopBusy",
    "LoopError",
    "LoopView",
    "StaleLoop",
    "acquire_lease",
    "active",
    "append",
    "create",
    "fold",
    "heartbeat",
    "last_beat",
    "latest",
    "loops_for",
    "release_lease",
]
