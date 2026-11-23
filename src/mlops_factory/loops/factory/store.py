"""The factory loop's state in the control ledger (L03): events of entity `factory_loop`, no new table.

Like the other loops (H04, L01, L02) the state is the fold of append-only, hash-chained events in the
W01 `events` table. Every append is a compare-and-swap inside one IMMEDIATE transaction: the caller
names the last seq it has seen of each entity it appends to, and an append on top of a newer event is
refused (`Stale`). Appends to several entities (a candidate's verdict and its comparison, a promotion
and the harness registry) commit together or not at all.

- `fcmp-<12 hex>`, a comparison: `created` (spec, pins), `run_started`, `run_built`, `run_retry` (a run
  whose development loop failed for the harness's own reason starts again from the same files; at most
  `controller.MAX_RUN_RETRIES` times), `run_finished`, `paused`, `resumed`, `invalidated`, `completed`,
  `verdict`, `reported`;
- `fcand-<12 hex>`, a candidate: `proposed` (the candidate document) or `refused` (codes),
  `evaluation_started` (its one evaluation comparison, appended with that comparison's `created`),
  `evaluated` (comparison and verdict), `promoted`;
- `harness-registry-<basis>` (`scripted` or `real`): `version`, the adopted harness versions,
  numbered; separate from the product evaluator's version, and one registry per basis so a version
  adopted on scripted runs never becomes current for decisions about real Claude runs.

A comparison's id is the digest of its spec (task set, split, arms, repeats, model, resources, basis,
pins), so the same request resumes the same comparison and never starts its runs twice. One process
works on a comparison at a time: the `leases` row `factory_loop:<id>` (pid + start time).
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

ENTITY = "factory_loop"
REGISTRY = "harness-registry"
LEASE_SECONDS = 30.0
ACTOR = "factory-loop"


class FactoryLoopError(RuntimeError):
    pass


class Stale(FactoryLoopError):
    """Someone appended to an entity after the caller read it."""


class Busy(FactoryLoopError):
    """Another live process works on this comparison."""


@dataclass
class ComparisonView:
    cmp_id: str
    seq: int = 0
    spec: dict[str, Any] = field(default_factory=dict)
    state: str = "running"
    paused: dict[str, Any] | None = None
    started: dict[int, dict[str, Any]] = field(default_factory=dict)
    built: dict[int, dict[str, Any]] = field(default_factory=dict)
    built_seq: dict[int, int] = field(default_factory=dict)
    retries: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    finished: dict[int, dict[str, Any]] = field(default_factory=dict)
    invalidated: dict[str, Any] | None = None
    verdict: dict[str, Any] | None = None
    reports: list[dict[str, Any]] = field(default_factory=list)
    resumes: int = 0
    last_ts: str | None = None
    completed_ts: str | None = None
    task_set_root: str | None = None

    @property
    def runs(self) -> list[dict[str, Any]]:
        return list(self.spec.get("runs", []))


@dataclass
class CandidateView:
    cand_id: str
    seq: int = 0
    candidate: dict[str, Any] | None = None
    refused: dict[str, Any] | None = None
    started: list[dict[str, Any]] = field(default_factory=list)
    evaluations: list[dict[str, Any]] = field(default_factory=list)
    promoted: dict[str, Any] | None = None


@dataclass
class RegistryView:
    seq: int = 0
    versions: list[dict[str, Any]] = field(default_factory=list)

    @property
    def current(self) -> dict[str, Any] | None:
        return self.versions[-1] if self.versions else None


def _rows(led: Ledger, eid: str) -> list[dict[str, Any]]:
    rows = led.conn.execute(
        "SELECT seq, ts, kind, actor, detail_json FROM events WHERE entity=? AND entity_id=? ORDER BY seq",
        (ENTITY, eid),
    ).fetchall()
    return [dict(r) | {"detail": json.loads(r["detail_json"])} for r in rows]


def last_seq(led: Ledger, eid: str) -> int:
    r = led.conn.execute(
        "SELECT MAX(seq) AS s FROM events WHERE entity=? AND entity_id=?", (ENTITY, eid)
    ).fetchone()
    return int(r["s"] or 0)


def exists(led: Ledger, eid: str) -> bool:
    return last_seq(led, eid) > 0


def fold_comparison(led: Ledger, cmp_id: str) -> ComparisonView:
    rows = _rows(led, cmp_id)
    if not rows or rows[0]["kind"] != "created":
        raise FactoryLoopError(f"unknown comparison {cmp_id}")
    v = ComparisonView(cmp_id=cmp_id)
    for r in rows:
        d, kind = r["detail"], r["kind"]
        v.seq, v.last_ts = int(r["seq"]), str(r["ts"])
        if kind == "created":
            v.spec = dict(d["spec"])
            v.task_set_root = d.get("task_set_root")
        elif kind == "run_started":
            v.started[int(d["index"])] = d
        elif kind == "run_built":
            v.built[int(d["index"])] = d
            v.built_seq[int(d["index"])] = int(r["seq"])
        elif kind == "run_retry":
            v.retries.setdefault(int(d["index"]), []).append({**d, "seq": int(r["seq"])})
        elif kind == "run_finished":
            v.finished[int(d["index"])] = d
        elif kind == "paused":
            v.state, v.paused = "paused", dict(d)
        elif kind == "resumed":
            v.resumes += 1
            if v.state == "paused":
                v.state, v.paused = "running", None
        elif kind == "invalidated":
            v.state, v.invalidated = "invalidated", dict(d)
        elif kind == "completed":
            v.state, v.completed_ts = "completed", str(r["ts"])
        elif kind == "verdict":
            v.verdict = dict(d)
        elif kind == "reported":
            v.reports.append(dict(d))
    return v


def fold_candidate(led: Ledger, cand_id: str) -> CandidateView:
    rows = _rows(led, cand_id)
    if not rows:
        raise FactoryLoopError(f"unknown candidate {cand_id}")
    v = CandidateView(cand_id=cand_id)
    for r in rows:
        d, kind = r["detail"], r["kind"]
        v.seq = int(r["seq"])
        if kind == "proposed":
            v.candidate = dict(d["candidate"])
        elif kind == "refused":
            v.refused = dict(d)
        elif kind == "evaluation_started":
            v.started.append(dict(d))
        elif kind == "evaluated":
            v.evaluations.append(dict(d))
        elif kind == "promoted":
            v.promoted = dict(d)
    return v


def registry_id(basis: str) -> str:
    return f"{REGISTRY}-{basis}"


def fold_registry(led: Ledger, basis: str) -> RegistryView:
    v = RegistryView()
    for r in _rows(led, registry_id(basis)):
        v.seq = int(r["seq"])
        if r["kind"] == "version":
            v.versions.append(dict(r["detail"]))
    return v


def ids(led: Ledger, prefix: str) -> list[str]:
    rows = led.conn.execute(
        "SELECT DISTINCT entity_id FROM events WHERE entity=? AND entity_id LIKE ? ORDER BY entity_id",
        (ENTITY, f"{prefix}%"),
    ).fetchall()
    return [str(r["entity_id"]) for r in rows]


def append(
    led: Ledger,
    items: Sequence[tuple[str, int, str, dict[str, Any]]],
    actor: str = ACTOR,
) -> None:
    """Append `(entity id, last seq seen, kind, detail)` items in one transaction (CAS per entity).
    A seq of -1 means "the entity must not exist yet"."""
    with write_tx(led.conn):
        seen: dict[str, int] = {}
        for eid, expected, _kind, _detail in items:
            if eid in seen:
                continue
            have = last_seq(led, eid)
            want = 0 if expected == -1 else expected
            if have != want:
                raise Stale(f"{eid} changed since seq {expected}")
            seen[eid] = have
        for eid, _expected, kind, detail in items:
            led._append_event(ENTITY, eid, kind, actor, detail=detail)


# ---------------------------------------------------------------------------------------------- lease


def _alive(pid: int, create_time: float) -> bool:
    try:
        return abs(psutil.Process(pid).create_time() - create_time) < 0.05
    except psutil.Error:
        return False


def lease_name(cmp_id: str) -> str:
    return f"factory_loop:{cmp_id}"


def acquire_lease(led: Ledger, cmp_id: str) -> dict[str, Any] | None:
    """Take the comparison's lease; the previous (dead) holder's row, or Busy if it is alive."""
    me = psutil.Process(os.getpid())
    name = lease_name(cmp_id)
    with write_tx(led.conn):
        row = led.conn.execute("SELECT * FROM leases WHERE name=?", (name,)).fetchone()
        prev = dict(row) if row is not None else None
        if prev is not None and prev["pid"] != me.pid and _alive(prev["pid"], prev["pid_create_time"]):
            raise Busy(f"comparison {cmp_id} runs in pid {prev['pid']}")
        led.conn.execute(
            "INSERT INTO leases(name, owner, pid, pid_create_time, expires_at, updated_at)"
            " VALUES (?,?,?,?,?,?)"
            " ON CONFLICT(name) DO UPDATE SET owner=excluded.owner, pid=excluded.pid,"
            " pid_create_time=excluded.pid_create_time, expires_at=excluded.expires_at,"
            " updated_at=excluded.updated_at",
            (name, ACTOR, me.pid, me.create_time(), time.time() + LEASE_SECONDS, led.now()),
        )
    return prev


def release_lease(led: Ledger, cmp_id: str) -> None:
    with write_tx(led.conn):
        led.conn.execute("DELETE FROM leases WHERE name=? AND pid=?", (lease_name(cmp_id), os.getpid()))


__all__ = [
    "ACTOR",
    "ENTITY",
    "REGISTRY",
    "Busy",
    "CandidateView",
    "ComparisonView",
    "FactoryLoopError",
    "RegistryView",
    "Stale",
    "acquire_lease",
    "append",
    "exists",
    "fold_candidate",
    "fold_comparison",
    "fold_registry",
    "ids",
    "last_seq",
    "registry_id",
    "release_lease",
]
