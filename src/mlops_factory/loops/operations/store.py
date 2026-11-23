"""The operations loop's state in the control ledger (L02): entity `ops_loop`, id `opsloop-<case>-<stream>`.

Like the development and experiment loops (H04, L01), the state is the fold of the loop's events in the
W01 `events` table (append-only, hash-chained); there is no table of its own. Every append is a
compare-and-swap inside one IMMEDIATE transaction: the caller names the last seq it has seen and an
append on top of a newer event is refused (`StaleLoop`).

| event | detail |
|---|---|
| `created` | case, stream, simulated, on_drift, limits, the pinned baseline/config (when given) |
| `pinned` | the baseline and monitoring config every later drift check must name (the reference period) |
| `observed` | one observation: id, time, signal decisions, diagnosis, action (taken/held/pending) |
| `effect_started` | an outside effect is about to be called (written before the call, durably) |
| `effect` | the result of a pending action with an outside effect (review request, rollback) |
| `improvement_case` | the improvement case document; written in the same transaction as its W01 request |
| `escalated` | an incident handed back to people after an effect could not be done |
| `refused_observation` | an observation the loop does not use (another case, baseline or provenance) |
| `resolved` | a person closed an incident (its pending effects are cancelled in the same append) |
| `offline_report` | an Evidently page rendered for an incident (path, digest, simulated) |
| `resumed` | a new process took the loop over |

An incident is `open` from the action that hands it to people or to an outside effect (escalate,
review request, improvement case, rollback) until a person resolves it; while it is open, later raises
of the same incident are held (`open_incident`), never acted on again.

One process works on a loop at a time: the `leases` row `ops_loop:<loop id>` holds it (pid + start
time); a dead holder is taken over.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import psutil

from mlops_factory.control.db import write_tx
from mlops_factory.control.ledger import Ledger
from mlops_factory.monitoring.drift.alerts import PriorDecision

ENTITY = "ops_loop"
LEASE_SECONDS = 30.0
OPENING_ACTIONS = frozenset({"escalate", "request_review", "improvement_case", "rollback"})


class OpsError(RuntimeError):
    pass


class StaleLoop(OpsError):
    """Someone appended to this loop after the caller read it."""


class LoopBusy(OpsError):
    """Another live process works on this operations loop."""


@dataclass
class Incident:
    key: str
    signal: str
    family: str
    target: str
    open: bool = False
    action: str | None = None
    opened_at: str | None = None
    resolved: int = 0
    raised_at: str | None = None
    """The latest decision `raise` of the incident."""
    acted_at: str | None = None
    """The latest action that handed the incident on (escalate, review, case, rollback)."""

    @property
    def unacted_raise(self) -> bool:
        """Raised (confirmed) after its last action: a later flagged window may act on that raise."""
        return self.raised_at is not None and (self.acted_at is None or self.acted_at < self.raised_at)


@dataclass
class OpsView:
    loop_id: str
    case: str
    stream: str
    seq: int = 0
    created: dict[str, Any] = field(default_factory=dict)
    pinned: dict[str, Any] | None = None
    processed: dict[str, dict[str, Any]] = field(default_factory=dict)
    prior: dict[str, list[PriorDecision]] = field(default_factory=dict)
    decided: set[tuple[str, str]] = field(default_factory=set)
    incidents: dict[str, Incident] = field(default_factory=dict)
    quarantined: set[str] = field(default_factory=set)
    waits: int = 0
    cases: list[dict[str, Any]] = field(default_factory=list)
    pending: dict[str, dict[str, Any]] = field(default_factory=dict)
    started: dict[str, dict[str, Any]] = field(default_factory=dict)
    """Effects whose call began (`effect_started`); a pending one that started is reconciled, never
    assumed cancelled."""
    effects: dict[str, dict[str, Any]] = field(default_factory=dict)
    escalations: list[dict[str, Any]] = field(default_factory=list)
    refused: dict[str, dict[str, Any]] = field(default_factory=dict)
    reports: list[dict[str, Any]] = field(default_factory=list)
    clock: str | None = None
    resumes: int = 0
    events: int = 0

    @property
    def simulated(self) -> bool:
        return bool(self.created.get("simulated"))

    def actions(self) -> list[dict[str, Any]]:
        """Every observation's action, in order."""
        return [dict(o["action"], obs=o["obs"], at=o["at"]) for o in self.processed.values()]


def loop_id(case: str, stream: str) -> str:
    return f"opsloop-{case}-{stream}"


def lease_name(lid: str) -> str:
    return f"ops_loop:{lid}"


def _rows(led: Ledger, lid: str) -> list[dict[str, Any]]:
    rows = led.conn.execute(
        "SELECT seq, kind, detail_json FROM events WHERE entity=? AND entity_id=? ORDER BY seq",
        (ENTITY, lid),
    ).fetchall()
    return [{"seq": int(r["seq"]), "kind": r["kind"], "detail": json.loads(r["detail_json"])} for r in rows]


def _open(v: OpsView, key: str, action: str, at: str) -> None:
    inc = v.incidents.get(key)
    if inc is None:
        return
    inc.open, inc.action, inc.opened_at, inc.acted_at = True, action, at, at


def _incident(v: OpsView, d: dict[str, Any]) -> None:
    key = d["incident"]
    if key not in v.incidents:
        v.incidents[key] = Incident(key, d["signal"], d.get("family", ""), d.get("target", ""))


def fold(led: Ledger, lid: str) -> OpsView:
    rows = _rows(led, lid)
    if not rows or rows[0]["kind"] != "created":
        raise OpsError(f"unknown operations loop {lid}")
    first = rows[0]["detail"]
    v = OpsView(loop_id=lid, case=first["case"], stream=first["stream"])
    for r in rows:
        d, kind = r["detail"], r["kind"]
        v.seq, v.events = r["seq"], v.events + 1
        if kind == "created":
            v.created = dict(d)
            if d.get("pin"):
                v.pinned = dict(d["pin"])
        elif kind == "pinned":
            v.pinned = dict(d)
        elif kind == "observed":
            v.processed[d["obs"]] = d
            if v.clock is None or d["now"] > v.clock:
                v.clock = d["now"]
            for dec in d.get("decisions", []):
                _incident(v, dec)
                v.decided.add((dec["incident"], dec["key"]))
                if dec["action"] == "raise":
                    v.incidents[dec["incident"]].raised_at = d["now"]
                v.prior.setdefault(dec["incident"], []).append(
                    PriorDecision(
                        window=dec["window"],
                        start=dec.get("start"),
                        end=dec.get("end"),
                        flagged=bool(dec["counts"]),
                        action=dec["action"],
                        decided_at=d["now"],
                        seq=r["seq"],
                    )
                )
            act = d["action"]
            if act.get("incident") and act.get("incident_signal"):
                _incident(
                    v,
                    {
                        "incident": act["incident"],
                        "signal": act["incident_signal"],
                        "family": act.get("family", ""),
                        "target": act.get("target", ""),
                    },
                )
            if (
                act["status"] in ("taken", "pending")
                and act["kind"] in OPENING_ACTIONS
                and act.get("incident")
            ):
                _open(v, act["incident"], act["kind"], d["now"])
            if act["status"] == "taken" and act["kind"] == "quarantine":
                v.quarantined.add(act["window"])
            if act["status"] == "taken" and act["kind"] == "wait_for_labels":
                v.waits += 1
            if act["status"] == "taken" and act["kind"] == "escalate":
                v.escalations.append(
                    {"incident": act.get("incident"), "reason": act.get("reason"), "at": d["now"]}
                )
            if act["status"] == "pending":
                v.pending[act["effect"]] = dict(act, obs=d["obs"], now=d["now"])
        elif kind == "effect_started":
            v.started[d["effect"]] = d
            if d["effect"] in v.pending:
                v.pending[d["effect"]]["started"] = d
        elif kind in ("effect", "improvement_case"):
            v.effects[d["effect"]] = d
            v.pending.pop(d["effect"], None)
            if kind == "improvement_case":
                v.cases.append(dict(d["case"]))
        elif kind == "escalated":
            v.escalations.append(dict(d))
            if d.get("incident"):
                _open(v, d["incident"], "escalate", d.get("at", ""))
        elif kind == "refused_observation":
            v.refused[d["obs"]] = d
        elif kind == "resolved":
            inc = v.incidents.get(d["incident"])
            if inc is not None:
                inc.open, inc.resolved = False, inc.resolved + 1
        elif kind == "offline_report":
            v.reports.append(dict(d))
        elif kind == "resumed":
            v.resumes += 1
    return v


def exists(led: Ledger, lid: str) -> bool:
    row = led.conn.execute(
        "SELECT 1 FROM events WHERE entity=? AND entity_id=? AND kind='created'", (ENTITY, lid)
    ).fetchone()
    return row is not None


def _last_seq(led: Ledger, lid: str) -> int:
    r = led.conn.execute(
        "SELECT MAX(seq) AS s FROM events WHERE entity=? AND entity_id=?", (ENTITY, lid)
    ).fetchone()
    return int(r["s"] or 0)


def create(led: Ledger, lid: str, *, actor: str, detail: dict[str, Any]) -> OpsView:
    with write_tx(led.conn):
        if _last_seq(led, lid):
            raise StaleLoop(f"{lid} already exists")
        led._append_event(ENTITY, lid, "created", actor, to_state="monitoring", detail=detail)
    return fold(led, lid)


def append(
    led: Ledger,
    view: OpsView,
    events: Sequence[tuple[str, dict[str, Any]]],
    actor: str,
    *,
    extra: Any = None,
) -> OpsView:
    """CAS append of one or more events in one transaction. `extra(conn)` runs inside the same
    transaction first (e.g. the W01 request of an improvement case), so both commit or neither."""
    with write_tx(led.conn):
        if _last_seq(led, view.loop_id) != view.seq:
            raise StaleLoop(f"{view.loop_id} changed since seq {view.seq}")
        if extra is not None:
            extra(led)
        for kind, detail in events:
            led._append_event(ENTITY, view.loop_id, kind, actor, detail=detail)
    return fold(led, view.loop_id)


def others(led: Ledger, case: str, lid: str, *, simulated: bool) -> list[OpsView]:
    """The other operations loops (streams) of the same case with the same provenance: improvement
    cases, open incidents and pending effects are bounded per case across streams, never per stream
    alone; a simulated (replay) loop never holds or counts against a live one, nor the reverse."""
    out = []
    for other in loops(led, case):
        if other == lid:
            continue
        v = fold(led, other)
        if v.simulated == simulated:
            out.append(v)
    return out


def open_elsewhere(views: Sequence[OpsView], incident: str | None, family: str, target: str) -> str | None:
    """The loop in which this incident, or another incident of the same family and model, is open."""
    for v in views:
        for inc in v.incidents.values():
            if inc.open and (inc.key == incident or (inc.family == family and inc.target == target)):
                return v.loop_id
    return None


def loops(led: Ledger, case: str | None = None) -> list[str]:
    q = "SELECT entity_id FROM events WHERE entity=? AND kind='created'"
    args: tuple[Any, ...] = (ENTITY,)
    if case is not None:
        q += " AND entity_id LIKE ?"
        args = (ENTITY, f"opsloop-{case}-%")
    return [str(r["entity_id"]) for r in led.conn.execute(q + " ORDER BY seq", args)]


# ---------------------------------------------------------------------------- lease


def _alive(pid: int, create_time: float) -> bool:
    try:
        return abs(psutil.Process(pid).create_time() - create_time) < 0.05
    except psutil.Error:
        return False


def acquire_lease(led: Ledger, lid: str, owner: str) -> dict[str, Any] | None:
    """Take the loop's lease. Returns the previous (dead) holder's row, if any; LoopBusy if alive."""
    me = psutil.Process(os.getpid())
    name = lease_name(lid)
    with write_tx(led.conn):
        row = led.conn.execute("SELECT * FROM leases WHERE name=?", (name,)).fetchone()
        prev = dict(row) if row is not None else None
        if prev is not None and prev["pid"] != me.pid and _alive(prev["pid"], prev["pid_create_time"]):
            raise LoopBusy(f"operations loop {lid} runs in pid {prev['pid']} ({prev['owner']})")
        led.conn.execute(
            "INSERT INTO leases(name, owner, pid, pid_create_time, expires_at, updated_at)"
            " VALUES (?,?,?,?,?,?)"
            " ON CONFLICT(name) DO UPDATE SET owner=excluded.owner, pid=excluded.pid,"
            " pid_create_time=excluded.pid_create_time, expires_at=excluded.expires_at,"
            " updated_at=excluded.updated_at",
            (name, owner, me.pid, me.create_time(), time.time() + LEASE_SECONDS, led.now()),
        )
    return prev


def release_lease(led: Ledger, lid: str) -> None:
    with write_tx(led.conn):
        led.conn.execute("DELETE FROM leases WHERE name=? AND pid=?", (lease_name(lid), os.getpid()))


__all__ = [
    "ENTITY",
    "Incident",
    "LoopBusy",
    "OpsError",
    "OpsView",
    "StaleLoop",
    "acquire_lease",
    "append",
    "create",
    "exists",
    "fold",
    "loop_id",
    "loops",
    "open_elsewhere",
    "others",
    "release_lease",
]
