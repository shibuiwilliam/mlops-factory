"""Release operations, single-use permits and request records in the control ledger (S05).

Migration 0008 (`control/migrations/0008_releases.sql`):

- `release_operations`: one row per deploy or rollback with its state, the releases and route
  generations it moves between, the permit, the slot (port, upstream), the alias follow-up state and
  its owner (pid, process start time, a per-controller token). At most one operation per case is
  active (a partial unique index): a concurrent deploy is refused, never interleaved.
- `release_op_events`: every state an operation passed through, with what was observed then
  (append-only).
- `permit_uses`: a permit is used once. The row is written in the same transaction that moves a
  deploy to `switching` (just before its route is published) and is never removed: an aborted or
  rolled-back switch does not give the permit back, and a deploy after a rollback needs a new permit.
  A permit named by any release record (also the supervisor's first release) counts as used too.
- `route_requests`: what the router answered per request (written by `runtime.router`).

The owner of an active operation is alive while its lease is not over (`lease_expires_epoch`, renewed
by the owner as it makes progress), its process runs with the recorded start time and, in this
process, the controller that holds the token is running it (`running`). An operation whose owner is
gone or stalled is abandoned: `ReleaseController.reconcile` takes it over. A controller that cannot
finish an operation releases its lease at once (`release_lease`), so the next reconcile - in any
process - takes it over without waiting.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

import psutil

from mlops_factory.canonical import canonical_bytes
from mlops_factory.control.db import connect, migrate, write_tx
from mlops_factory.paths import FactoryPaths

Kind = Literal["deploy", "rollback", "reconcile"]
State = Literal[
    "started",
    "green_ready",
    "checked",
    "shadowed",
    "admitted",
    "switching",
    "routed",
    "recorded",
    "completed",
    "aborted",
    "rolled_back",
]
TERMINAL: tuple[str, ...] = ("completed", "aborted", "rolled_back")
AliasState = Literal["none", "pending", "done", "failed", "skipped"]
CREATE_TIME_TOLERANCE_S = 0.05
DEFAULT_LEASE_S = 60.0

_LIVE: set[str] = set()  # tokens of controllers of this process that are running an operation
_LIVE_LOCK = threading.Lock()


class ReleaseBusy(RuntimeError):
    """Another release operation of the case is active (a concurrent deploy or rollback)."""


class PermitAlreadyUsed(RuntimeError):
    """The permit was already used for a deploy (also when that deploy was rolled back)."""


class LostOwnership(RuntimeError):
    """The operation is no longer owned by this controller (it was taken over or ended)."""


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, UTC).isoformat().replace("+00:00", "Z")


@contextmanager
def running(token: str) -> Generator[None]:
    """Mark the controller holding `token` as running an operation in this process. Leaving the
    block - normally, by an exception or by a simulated crash - ends the mark, so an operation left
    unfinished is seen as abandoned, as after a real crash."""
    with _LIVE_LOCK:
        _LIVE.add(token)
    try:
        yield
    finally:
        with _LIVE_LOCK:
            _LIVE.discard(token)


def _alive(pid: int, create_time: float) -> bool:
    try:
        p = psutil.Process(pid)
        if p.status() == psutil.STATUS_ZOMBIE:
            return False
        return abs(p.create_time() - create_time) <= CREATE_TIME_TOLERANCE_S
    except psutil.Error:
        return False


@dataclass(frozen=True)
class Operation:
    op_id: str
    case: str
    kind: str
    state: str
    from_release: str | None
    to_release: str
    candidate: str
    permit_id: str | None
    permit_digest: str | None
    from_generation: int | None
    to_generation: int | None
    port: int | None
    upstream: str | None
    alias_state: str
    reason: str | None
    detail: dict[str, Any]
    owner_pid: int
    owner_create_time: float
    owner_token: str
    version: int
    started_epoch: float
    ended_epoch: float | None
    lease_expires_epoch: float = 0.0

    @property
    def active(self) -> bool:
        return self.ended_epoch is None

    def owner_alive(self, now: float | None = None) -> bool:
        if (time.time() if now is None else now) > self.lease_expires_epoch:
            return False  # stalled or gone: its lease is over
        if self.owner_pid == os.getpid():
            with _LIVE_LOCK:
                return self.owner_token in _LIVE
        return _alive(self.owner_pid, self.owner_create_time)

    def public(self) -> dict[str, Any]:
        """Without the owner token."""
        d = {k: v for k, v in self.__dict__.items() if k != "owner_token"}
        d["started_at"] = _iso(self.started_epoch)
        d["ended_at"] = _iso(self.ended_epoch) if self.ended_epoch is not None else None
        return d


def _op(row: sqlite3.Row) -> Operation:
    return Operation(
        op_id=row["op_id"],
        case=row["case_id"],
        kind=row["kind"],
        state=row["state"],
        from_release=row["from_release"],
        to_release=row["to_release"],
        candidate=row["candidate"],
        permit_id=row["permit_id"],
        permit_digest=row["permit_digest"],
        from_generation=row["from_generation"],
        to_generation=row["to_generation"],
        port=row["port"],
        upstream=row["upstream"],
        alias_state=row["alias_state"],
        reason=row["reason"],
        detail=json.loads(row["detail_json"]),
        owner_pid=int(row["owner_pid"]),
        owner_create_time=float(row["owner_create_time"]),
        owner_token=row["owner_token"],
        version=int(row["version"]),
        started_epoch=float(row["started_epoch"]),
        ended_epoch=None if row["ended_epoch"] is None else float(row["ended_epoch"]),
        lease_expires_epoch=float(row["lease_expires_epoch"]),
    )


@dataclass(frozen=True)
class RouteRequest:
    """A row of `route_requests` (diagnostics, outcome explanation)."""

    seq: int
    epoch: float
    generation: int
    release_id: str
    upstream: str
    key: str
    client_key: bool
    reserved: bool
    replayed: bool
    status: int
    error: str | None
    prediction_id: str | None
    latency_ms: float


@dataclass(frozen=True)
class PredictionRow:
    key: str
    state: str
    release_id: str
    candidate: str
    events: tuple[dict[str, Any], ...] = field(default=())


class ReleaseStore:
    """The S05 tables of `.factory/control.sqlite` (one connection, short IMMEDIATE transactions)."""

    def __init__(self, paths: FactoryPaths) -> None:
        self.paths = paths
        self.conn = connect(paths.control_db)
        for attempt in range(3):  # two processes migrating a fresh database at once
            try:
                migrate(self.conn)
                break
            except sqlite3.OperationalError:
                if attempt == 2:
                    self.conn.close()
                    raise
                time.sleep(0.05 * (attempt + 1))
        self._lock = threading.Lock()

    def close(self) -> None:
        with suppress(sqlite3.Error):
            self.conn.close()

    def __enter__(self) -> ReleaseStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def _tx(self) -> Generator[sqlite3.Connection]:
        with self._lock, write_tx(self.conn) as conn:
            yield conn

    # ------------------------------------------------------------------ operations

    def begin(
        self,
        *,
        case: str,
        kind: Kind,
        candidate: str,
        to_release: str,
        from_release: str | None,
        from_generation: int | None,
        permit_id: str | None,
        token: str,
        detail: Mapping[str, Any] | None = None,
        lease_s: float = DEFAULT_LEASE_S,
    ) -> Operation:
        """A new active operation, or ReleaseBusy (naming the active one) if the case has one."""
        op_id = "op-" + uuid.uuid4().hex
        epoch = time.time()
        iso = _iso(epoch)
        me = psutil.Process(os.getpid())
        try:
            with self._tx() as conn:
                conn.execute(
                    "INSERT INTO release_operations(op_id, case_id, kind, state, from_release, to_release,"
                    " candidate, permit_id, from_generation, detail_json, owner_pid, owner_create_time,"
                    " owner_token, lease_s, lease_expires_epoch, created_at, updated_at, started_epoch)"
                    " VALUES (?,?,?,'started',?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        op_id,
                        case,
                        kind,
                        from_release,
                        to_release,
                        candidate,
                        permit_id,
                        from_generation,
                        canonical_bytes(dict(detail or {})).decode(),
                        me.pid,
                        me.create_time(),
                        token,
                        lease_s,
                        epoch + lease_s,
                        iso,
                        iso,
                        epoch,
                    ),
                )
                self._event(conn, op_id, case, "started", dict(detail or {}), epoch)
        except sqlite3.IntegrityError as exc:
            active = self.active(case)
            what = f"{active.kind} {active.op_id} ({active.state})" if active else "another operation"
            raise ReleaseBusy(f"{case} has an active release operation: {what}") from exc
        op = self.operation(op_id)
        assert op is not None
        return op

    def _event(
        self,
        conn: sqlite3.Connection,
        op_id: str,
        case: str,
        state: str,
        detail: Mapping[str, Any],
        epoch: float,
    ) -> None:
        conn.execute(
            "INSERT INTO release_op_events(op_id, case_id, state, detail_json, at, epoch)"
            " VALUES (?,?,?,?,?,?)",
            (op_id, case, state, canonical_bytes(dict(detail)).decode(), _iso(epoch), epoch),
        )

    def _owned(self, conn: sqlite3.Connection, op_id: str, token: str) -> sqlite3.Row:
        row: sqlite3.Row | None = conn.execute(
            "SELECT * FROM release_operations WHERE op_id=?", (op_id,)
        ).fetchone()
        if row is None or row["owner_token"] != token or row["ended_epoch"] is not None:
            raise LostOwnership(f"release operation {op_id} is not active under this controller")
        return row

    def advance(
        self,
        op_id: str,
        token: str,
        state: State,
        *,
        detail: Mapping[str, Any] | None = None,
        reason: str | None = None,
        **columns: Any,
    ) -> Operation:
        """Move an owned, active operation to `state` (terminal states end it), merge `detail` into
        its detail and append the event. Columns: permit_digest, to_generation, port, upstream,
        alias_state, from_generation."""
        allowed = {"permit_digest", "to_generation", "port", "upstream", "alias_state", "from_generation"}
        bad = set(columns) - allowed
        if bad:
            raise ValueError(f"not an operation column: {sorted(bad)}")
        epoch = time.time()
        with self._tx() as conn:
            row = self._owned(conn, op_id, token)
            merged = {**json.loads(row["detail_json"]), **dict(detail or {})}
            sets = ["state=?", "detail_json=?", "updated_at=?", "version=version+1"]
            sets.append("lease_expires_epoch=lease_s+?")  # progress renews the lease
            args: list[Any] = [state, canonical_bytes(merged).decode(), _iso(epoch), epoch]
            if reason is not None:
                sets.append("reason=?")
                args.append(reason[:600])
            for name, value in columns.items():
                sets.append(f"{name}=?")
                args.append(value)
            if state in TERMINAL:
                sets.append("ended_epoch=?")
                args.append(epoch)
            # the column names are the fixed set above, never caller text
            sql = "UPDATE release_operations SET " + ", ".join(sets) + " WHERE op_id=?"  # noqa: S608
            conn.execute(sql, (*args, op_id))
            event = dict(detail or {})
            if reason is not None:
                event["reason"] = reason[:600]
            self._event(conn, op_id, row["case_id"], state, event, epoch)
        op = self.operation(op_id)
        assert op is not None
        return op

    def renew(self, op_id: str, token: str) -> bool:
        """Extend the owner's lease (it is making progress); False if it is not the owner any more."""
        epoch = time.time()
        with self._tx() as conn:
            cur = conn.execute(
                "UPDATE release_operations SET lease_expires_epoch=lease_s+? WHERE op_id=? AND owner_token=?"
                " AND ended_epoch IS NULL",
                (epoch, op_id, token),
            )
        return cur.rowcount == 1

    def release_lease(self, op_id: str, token: str, reason: str) -> None:
        """Give up an operation this controller cannot finish: its lease ends now, so the next
        reconcile (in any process) takes it over. The operation itself stays as it is."""
        epoch = time.time()
        with self._tx() as conn:
            row = conn.execute("SELECT case_id FROM release_operations WHERE op_id=?", (op_id,)).fetchone()
            cur = conn.execute(
                "UPDATE release_operations SET lease_expires_epoch=0, updated_at=?, version=version+1"
                " WHERE op_id=? AND owner_token=? AND ended_epoch IS NULL",
                (_iso(epoch), op_id, token),
            )
            if cur.rowcount == 1 and row is not None:
                self._event(conn, op_id, row["case_id"], "lease_released", {"reason": reason[:600]}, epoch)

    def annotate(self, op_id: str, detail: Mapping[str, Any], *, event: str = "followup") -> Operation:
        """Add what a follow-up observed (also after the operation ended; no ownership needed)."""
        epoch = time.time()
        with self._tx() as conn:
            row = conn.execute("SELECT * FROM release_operations WHERE op_id=?", (op_id,)).fetchone()
            if row is None:
                raise KeyError(op_id)
            merged = {**json.loads(row["detail_json"]), **dict(detail)}
            conn.execute(
                "UPDATE release_operations SET detail_json=?, updated_at=?, version=version+1 WHERE op_id=?",
                (canonical_bytes(merged).decode(), _iso(epoch), op_id),
            )
            self._event(conn, op_id, row["case_id"], event, dict(detail), epoch)
        op = self.operation(op_id)
        assert op is not None
        return op

    def set_alias_state(self, op_id: str, alias_state: AliasState, detail: Mapping[str, Any]) -> None:
        """The alias follow-up of an operation (also of an ended one: it is retried later)."""
        epoch = time.time()
        with self._tx() as conn:
            row = conn.execute("SELECT * FROM release_operations WHERE op_id=?", (op_id,)).fetchone()
            if row is None:
                raise KeyError(op_id)
            merged = {**json.loads(row["detail_json"]), "alias": dict(detail)}
            conn.execute(
                "UPDATE release_operations SET alias_state=?, detail_json=?, updated_at=?, version=version+1"
                " WHERE op_id=?",
                (alias_state, canonical_bytes(merged).decode(), _iso(epoch), op_id),
            )
            self._event(conn, op_id, row["case_id"], f"alias_{alias_state}", dict(detail), epoch)

    def take_over(self, op: Operation, token: str, lease_s: float = DEFAULT_LEASE_S) -> Operation | None:
        """Become the owner of an abandoned active operation (CAS on its version), else None."""
        if not op.active or op.owner_alive():
            return None
        me = psutil.Process(os.getpid())
        epoch = time.time()
        with self._tx() as conn:
            cur = conn.execute(
                "UPDATE release_operations SET owner_pid=?, owner_create_time=?, owner_token=?, lease_s=?,"
                " lease_expires_epoch=?, updated_at=?, version=version+1"
                " WHERE op_id=? AND version=? AND ended_epoch IS NULL",
                (
                    me.pid,
                    me.create_time(),
                    token,
                    lease_s,
                    epoch + lease_s,
                    _iso(epoch),
                    op.op_id,
                    op.version,
                ),
            )
            if cur.rowcount != 1:
                return None
            self._event(
                conn,
                op.op_id,
                op.case,
                "taken_over",
                {"state": op.state, "previous_owner_pid": op.owner_pid},
                epoch,
            )
        return self.operation(op.op_id)

    # ------------------------------------------------------------------ permits

    def permit_use_reason(self, permit_id: str) -> str | None:
        """Why the permit can no longer be used for a deploy (None: unused)."""
        with self._lock:
            return self._permit_use_reason(self.conn, permit_id)

    def _permit_use_reason(self, conn: sqlite3.Connection, permit_id: str) -> str | None:
        row = conn.execute("SELECT * FROM permit_uses WHERE permit_id=?", (permit_id,)).fetchone()
        if row is not None:
            return (
                f"permit {permit_id} was already used at {row['used_at']} by release operation "
                f"{row['op_id']} ({row['release_id']}); a new deploy needs a new permit"
            )
        rows = conn.execute(
            "SELECT detail_json FROM events WHERE entity='release' AND kind='release_recorded'"
        ).fetchall()
        for r in rows:
            if json.loads(r["detail_json"]).get("permit_id") == permit_id:
                return (
                    f"permit {permit_id} already admitted a recorded release; a new deploy needs a new permit"
                )
        return None

    def use_permit(
        self,
        op_id: str,
        token: str,
        *,
        permit_id: str,
        candidate: str,
        release_id: str,
        to_generation: int,
        detail: Mapping[str, Any],
    ) -> Operation:
        """Record the use of the permit and move the deploy to `switching` (with the generation it
        will publish), in one transaction."""
        epoch = time.time()
        with self._tx() as conn:
            row = self._owned(conn, op_id, token)
            if row["state"] != "admitted":
                raise LostOwnership(f"release operation {op_id} is {row['state']}, not admitted")
            why = self._permit_use_reason(conn, permit_id)
            if why is not None:
                raise PermitAlreadyUsed(why)
            conn.execute(
                "INSERT INTO permit_uses(permit_id, case_id, candidate, release_id, op_id, used_at)"
                " VALUES (?,?,?,?,?,?)",
                (permit_id, row["case_id"], candidate, release_id, op_id, _iso(epoch)),
            )
            merged = {**json.loads(row["detail_json"]), **dict(detail)}
            conn.execute(
                "UPDATE release_operations SET state='switching', to_generation=?, detail_json=?,"
                " updated_at=?, version=version+1 WHERE op_id=?",
                (to_generation, canonical_bytes(merged).decode(), _iso(epoch), op_id),
            )
            self._event(
                conn, op_id, row["case_id"], "switching", {"permit_used": permit_id, **dict(detail)}, epoch
            )
        op = self.operation(op_id)
        assert op is not None
        return op

    def permit_uses(self, case: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if case is None:
                rows = self.conn.execute("SELECT * FROM permit_uses ORDER BY rowid").fetchall()
            else:
                rows = self.conn.execute(
                    "SELECT * FROM permit_uses WHERE case_id=? ORDER BY rowid", (case,)
                ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ reads

    def kill_switch(self) -> bool:
        """The W03 kill switch (`factory stop`): no new deploy starts while it is set."""
        with self._lock:
            try:
                row = self.conn.execute("SELECT value FROM flags WHERE name='stop'").fetchone()
            except sqlite3.OperationalError:
                return False
        stopped: bool = row is not None and row["value"] == "1"
        return stopped

    def operation(self, op_id: str) -> Operation | None:
        with self._lock:
            row = self.conn.execute("SELECT * FROM release_operations WHERE op_id=?", (op_id,)).fetchone()
        return None if row is None else _op(row)

    def active(self, case: str) -> Operation | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM release_operations WHERE case_id=? AND ended_epoch IS NULL", (case,)
            ).fetchone()
        return None if row is None else _op(row)

    def operations(self, case: str) -> list[Operation]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM release_operations WHERE case_id=? ORDER BY started_epoch, rowid", (case,)
            ).fetchall()
        return [_op(r) for r in rows]

    def events(self, op_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT state, detail_json, at, epoch FROM release_op_events WHERE op_id=? ORDER BY seq",
                (op_id,),
            ).fetchall()
        return [
            {"state": r["state"], "detail": json.loads(r["detail_json"]), "at": r["at"], "epoch": r["epoch"]}
            for r in rows
        ]

    def route_requests(
        self,
        case: str,
        *,
        since: float | None = None,
        until: float | None = None,
        after_seq: int = 0,
        limit: int | None = None,
    ) -> list[RouteRequest]:
        q = "SELECT * FROM route_requests WHERE case_id=? AND seq > ?"
        args: list[Any] = [case, after_seq]
        if since is not None:
            q += " AND epoch >= ?"
            args.append(since)
        if until is not None:
            q += " AND epoch <= ?"
            args.append(until)
        q += " ORDER BY seq"
        if limit is not None:
            q += " LIMIT ?"
            args.append(int(limit))
        with self._lock:
            rows = self.conn.execute(q, args).fetchall()
        return [
            RouteRequest(
                seq=int(r["seq"]),
                epoch=float(r["epoch"]),
                generation=int(r["generation"]),
                release_id=r["release_id"],
                upstream=r["upstream"],
                key=r["idempotency_key"],
                client_key=bool(r["client_key"]),
                reserved=bool(r["reserved"]),
                replayed=bool(r["replayed"]),
                status=int(r["status"]),
                error=r["error"],
                prediction_id=r["prediction_id"],
                latency_ms=float(r["latency_ms"]),
            )
            for r in rows
        ]

    def prune_route_requests(self, case: str, *, older_than_s: float) -> int:
        """Drop request records older than `older_than_s` (the recovery window), but none newer than
        the start of an active operation of the case (its outcome still needs them)."""
        cutoff = time.time() - older_than_s
        with self._tx() as conn:
            row = conn.execute(
                "SELECT min(started_epoch) AS t FROM release_operations"
                " WHERE case_id=? AND ended_epoch IS NULL",
                (case,),
            ).fetchone()
            if row is not None and row["t"] is not None:
                cutoff = min(cutoff, float(row["t"]))
            cur = conn.execute("DELETE FROM route_requests WHERE case_id=? AND epoch < ?", (case, cutoff))
        return int(cur.rowcount)

    def predictions(self, keys: Sequence[str], *, with_events: bool = False) -> dict[str, PredictionRow]:
        """The prediction reservations (and optionally their events) of these keys."""
        out: dict[str, PredictionRow] = {}
        with self._lock:
            for key in dict.fromkeys(keys):
                row = self.conn.execute(
                    "SELECT state, release_id, candidate FROM prediction_requests WHERE idempotency_key=?",
                    (key,),
                ).fetchone()
                if row is None:
                    continue
                events: tuple[dict[str, Any], ...] = ()
                if with_events:
                    events = tuple(
                        json.loads(e["event_json"])
                        for e in self.conn.execute(
                            "SELECT event_json FROM prediction_events WHERE idempotency_key=? ORDER BY seq",
                            (key,),
                        )
                    )
                out[key] = PredictionRow(key, row["state"], row["release_id"], row["candidate"], events)
        return out
