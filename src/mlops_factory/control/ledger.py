"""Persistent control ledger: jobs, trials, improvement requests, events (W01).

Invariants
- Every state change is a compare-and-swap on (state, version) and inserts its
  audit event in the same transaction: state and audit never diverge.
- Job state (`planned → reserved → running → succeeded/failed/cancelled/lost`)
  is separate from the product state of an improvement request.
- An operation's idempotency key with the same payload returns the same job;
  a different payload under the same key is a conflict (HTTP 409 semantics).
- Terminal states are final. A late success after cancel is recorded as a
  rejected late result; its artifacts must be quarantined by the caller.
- Events are append-only (SQLite triggers) and hash-chained, so an edit that
  bypasses the triggers is detectable. This is an application property, not a
  WORM store (docs/design/10-security.md).
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mlops_factory.canonical import canonical_bytes, digest_json, sha256_hex
from mlops_factory.control.db import connect, migrate, write_tx

JOB_STATES = ("planned", "reserved", "running", "succeeded", "failed", "cancelled", "lost")
TERMINAL = frozenset({"succeeded", "failed", "cancelled"})
JOB_TRANSITIONS: dict[str, frozenset[str]] = {
    "planned": frozenset({"reserved", "cancelled", "failed"}),
    "reserved": frozenset({"running", "cancelled", "failed", "lost"}),
    "running": frozenset({"succeeded", "failed", "cancelled", "lost"}),
    # `lost` is resolved only by reconciliation with evidence (W04)
    "lost": frozenset({"succeeded", "failed"}),
    "succeeded": frozenset(),
    "failed": frozenset(),
    "cancelled": frozenset(),
}
REQUEST_TRANSITIONS: dict[str, frozenset[str]] = {
    "Contracted": frozenset({"Exploring", "Stopped"}),
    "Exploring": frozenset({"Exploring", "Frozen", "Stopped"}),
    "Frozen": frozenset({"Evaluating", "Stopped"}),
    "Evaluating": frozenset({"Rejected", "Inconclusive", "WaitingHuman", "Stopped"}),
    # retries become new trials/candidates inside the same request (history kept)
    "Rejected": frozenset({"Exploring", "Stopped"}),
    "Inconclusive": frozenset({"Exploring", "Stopped"}),
    "WaitingHuman": frozenset({"Deploying", "Stopped"}),
    "Deploying": frozenset({"Operating", "Restored", "Stopped"}),
    "Operating": frozenset({"Restored", "Contracted", "Stopped"}),
    "Restored": frozenset({"Contracted", "Stopped"}),
    # restarting a stopped request needs a new contract/budget
    "Stopped": frozenset({"Contracted"}),
}
GENESIS = "0" * 64


class LedgerError(RuntimeError):
    pass


class IdempotencyConflict(LedgerError):
    """Same idempotency key, different payload (409)."""


class StaleVersion(LedgerError):
    """Compare-and-swap failed: someone else changed the row first."""


class IllegalTransition(LedgerError):
    pass


class LateResultRejected(LedgerError):
    """A result arrived for a job that is already terminal (e.g. cancelled)."""

    def __init__(self, message: str, state: str) -> None:
        super().__init__(message)
        self.state = state


@dataclass(frozen=True)
class Job:
    job_id: str
    operation: str
    state: str
    version: int
    idempotency_key: str
    payload: dict[str, Any]
    payload_digest: str
    attempt: int
    case_id: str | None
    request_id: str | None
    trial_key: str | None
    reservation_id: str | None
    job_token: str | None
    pid: int | None
    pid_create_time: float | None
    heartbeat_at: str | None
    exit_code: int | None
    failure_class: str | None
    result: dict[str, Any] | None
    external_run_id: str | None
    cancel_requested: bool
    created_at: str
    updated_at: str
    ended_at: str | None

    @staticmethod
    def from_row(r: sqlite3.Row) -> Job:
        return Job(
            job_id=r["job_id"],
            operation=r["operation"],
            state=r["state"],
            version=r["version"],
            idempotency_key=r["idempotency_key"],
            payload=json.loads(r["payload_json"]),
            payload_digest=r["payload_digest"],
            attempt=r["attempt"],
            case_id=r["case_id"],
            request_id=r["request_id"],
            trial_key=r["trial_key"],
            reservation_id=r["reservation_id"],
            job_token=r["job_token"],
            pid=r["pid"],
            pid_create_time=r["pid_create_time"],
            heartbeat_at=r["heartbeat_at"],
            exit_code=r["exit_code"],
            failure_class=r["failure_class"],
            result=json.loads(r["result_json"]) if r["result_json"] else None,
            external_run_id=r["external_run_id"],
            cancel_requested=bool(r["cancel_requested"]),
            created_at=r["created_at"],
            updated_at=r["updated_at"],
            ended_at=r["ended_at"],
        )


JOB_FIELDS = frozenset(
    {
        "reservation_id",
        "job_token",
        "pid",
        "pid_create_time",
        "heartbeat_at",
        "exit_code",
        "failure_class",
        "result_json",
        "external_run_id",
        "cancel_requested",
        "ended_at",
    }
)


class Ledger:
    def __init__(self, path: Path, *, clock: Callable[[], datetime] | None = None) -> None:
        self.path = path
        self.clock = clock or (lambda: datetime.now(UTC))
        self.conn = connect(path)
        migrate(self.conn)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Ledger:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def now(self) -> str:
        return self.clock().astimezone(UTC).isoformat().replace("+00:00", "Z")

    # ------------------------------------------------------------------ events

    def _append_event(
        self,
        entity: str,
        entity_id: str,
        kind: str,
        actor: str,
        *,
        from_state: str | None = None,
        to_state: str | None = None,
        detail: Mapping[str, Any] | None = None,
    ) -> int:
        row = self.conn.execute("SELECT hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()
        prev = row["hash"] if row else GENESIS
        ts = self.now()
        body = {
            "ts": ts,
            "entity": entity,
            "entity_id": entity_id,
            "kind": kind,
            "from": from_state,
            "to": to_state,
            "actor": actor,
            "detail": dict(detail or {}),
        }
        h = sha256_hex(prev.encode() + canonical_bytes(body))
        cur = self.conn.execute(
            "INSERT INTO events(ts, entity, entity_id, kind, from_state, to_state, actor, detail_json,"
            " prev_hash, hash) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                ts,
                entity,
                entity_id,
                kind,
                from_state,
                to_state,
                actor,
                canonical_bytes(body["detail"]).decode(),
                prev,
                h,
            ),
        )
        return int(cur.lastrowid or 0)

    def events(self, entity_id: str | None = None) -> list[dict[str, Any]]:
        q = "SELECT * FROM events" + (" WHERE entity_id=?" if entity_id else "") + " ORDER BY seq"
        rows = self.conn.execute(q, (entity_id,) if entity_id else ()).fetchall()
        return [dict(r) | {"detail": json.loads(r["detail_json"])} for r in rows]

    def verify_chain(self) -> list[int]:
        """Return seq numbers whose hash does not match the recomputed chain."""
        bad, prev = [], GENESIS
        for r in self.conn.execute("SELECT * FROM events ORDER BY seq"):
            body = {
                "ts": r["ts"],
                "entity": r["entity"],
                "entity_id": r["entity_id"],
                "kind": r["kind"],
                "from": r["from_state"],
                "to": r["to_state"],
                "actor": r["actor"],
                "detail": json.loads(r["detail_json"]),
            }
            if r["prev_hash"] != prev or sha256_hex(prev.encode() + canonical_bytes(body)) != r["hash"]:
                bad.append(int(r["seq"]))
            prev = r["hash"]
        return bad

    def record(self, entity: str, entity_id: str, kind: str, actor: str, **detail: Any) -> int:
        """Append a standalone audit event (its own short transaction)."""
        with write_tx(self.conn):
            return self._append_event(entity, entity_id, kind, actor, detail=detail)

    # ------------------------------------------------------------------ jobs

    def submit_job(
        self,
        operation: str,
        idempotency_key: str,
        payload: Mapping[str, Any],
        *,
        actor: str,
        case_id: str | None = None,
        request_id: str | None = None,
        trial_key: str | None = None,
    ) -> tuple[Job, bool]:
        """Create a `planned` job, or return the existing one for the same key and payload."""
        digest = digest_json(dict(payload))
        with write_tx(self.conn):
            row = self.conn.execute(
                "SELECT * FROM jobs WHERE operation=? AND idempotency_key=?", (operation, idempotency_key)
            ).fetchone()
            if row is not None:
                if row["payload_digest"] != digest:
                    raise IdempotencyConflict(
                        f"{operation}/{idempotency_key}: different payload for the same key"
                    )
                return Job.from_row(row), False
            job_id = "job-" + uuid.uuid4().hex[:16]
            now = self.now()
            self.conn.execute(
                "INSERT INTO jobs(job_id, operation, case_id, request_id, trial_key, state, version,"
                " idempotency_key, payload_json, payload_digest, created_at, updated_at)"
                " VALUES (?,?,?,?,?, 'planned', 0, ?,?,?,?,?)",
                (
                    job_id,
                    operation,
                    case_id,
                    request_id,
                    trial_key,
                    idempotency_key,
                    canonical_bytes(dict(payload)).decode(),
                    digest,
                    now,
                    now,
                ),
            )
            self._append_event(
                "job",
                job_id,
                "created",
                actor,
                to_state="planned",
                detail={"operation": operation, "idempotency_key": idempotency_key, "payload_digest": digest},
            )
        return self.get_job(job_id), True

    def get_job(self, job_id: str) -> Job:
        row = self.conn.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if row is None:
            raise LedgerError(f"unknown job {job_id}")
        return Job.from_row(row)

    def jobs(self, states: Iterable[str] | None = None) -> list[Job]:
        if states is None:
            rows = self.conn.execute("SELECT * FROM jobs ORDER BY created_at").fetchall()
        else:
            st = list(states)
            q = f"SELECT * FROM jobs WHERE state IN ({','.join('?' * len(st))}) ORDER BY created_at"
            rows = self.conn.execute(q, st).fetchall()
        return [Job.from_row(r) for r in rows]

    def transition(
        self,
        job_id: str,
        to_state: str,
        *,
        expected_version: int,
        actor: str,
        reason: str | None = None,
        **fields: Any,
    ) -> Job:
        try:
            with write_tx(self.conn):
                return self._transition_in_tx(
                    job_id, to_state, expected_version=expected_version, actor=actor, reason=reason, **fields
                )
        except LateResultRejected as exc:
            # the rejected transaction rolled back; keep the audit fact in its own transaction
            with write_tx(self.conn):
                self._append_event(
                    "job",
                    job_id,
                    "late_result_rejected",
                    actor,
                    from_state=exc.state,
                    to_state=to_state,
                    detail={"reason": reason or ""},
                )
            raise

    def _transition_in_tx(
        self,
        job_id: str,
        to_state: str,
        *,
        expected_version: int,
        actor: str,
        reason: str | None = None,
        **fields: Any,
    ) -> Job:
        row = self.conn.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if row is None:
            raise LedgerError(f"unknown job {job_id}")
        cur_state = row["state"]
        if cur_state in TERMINAL and to_state in JOB_STATES:
            raise LateResultRejected(f"{job_id} is already {cur_state}; refusing {to_state}", cur_state)
        if row["version"] != expected_version:
            # check the version before legality: a loser of a race must see "stale", not "illegal"
            raise StaleVersion(f"{job_id}: expected version {expected_version}, found {row['version']}")
        if to_state not in JOB_TRANSITIONS.get(cur_state, frozenset()):
            raise IllegalTransition(f"{job_id}: {cur_state} -> {to_state} is not allowed")
        unknown = set(fields) - JOB_FIELDS
        if unknown:
            raise LedgerError(f"unknown job fields {sorted(unknown)}")
        sets = ["state=?", "version=version+1", "updated_at=?"]
        vals: list[Any] = [to_state, self.now()]
        if to_state in TERMINAL and "ended_at" not in fields:
            fields["ended_at"] = self.now()
        for k, v in fields.items():
            sets.append(f"{k}=?")
            vals.append(json.dumps(v) if k == "result_json" and not isinstance(v, str) else v)
        vals += [job_id, expected_version, cur_state]
        cur = self.conn.execute(
            f"UPDATE jobs SET {', '.join(sets)} WHERE job_id=? AND version=? AND state=?",
            vals,
        )
        if cur.rowcount != 1:
            raise StaleVersion(f"{job_id}: expected version {expected_version}, found {row['version']}")
        self._append_event(
            "job",
            job_id,
            "transition",
            actor,
            from_state=cur_state,
            to_state=to_state,
            detail={"reason": reason or "", **{k: v for k, v in fields.items() if k not in ("result_json",)}},
        )
        return Job.from_row(self.conn.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone())

    def update_fields(self, job_id: str, *, expected_version: int, actor: str, **fields: Any) -> Job:
        """CAS update of bookkeeping fields (pid, heartbeat, ...) without a state change."""
        unknown = set(fields) - JOB_FIELDS
        if unknown or not fields:
            raise LedgerError(f"invalid fields {sorted(unknown) or 'none'}")
        with write_tx(self.conn):
            sets = ", ".join(f"{k}=?" for k in fields) + ", version=version+1, updated_at=?"
            cur = self.conn.execute(
                f"UPDATE jobs SET {sets} WHERE job_id=? AND version=?",
                [*fields.values(), self.now(), job_id, expected_version],
            )
            if cur.rowcount != 1:
                raise StaleVersion(f"{job_id}: stale version {expected_version}")
            if set(fields) - {"heartbeat_at"}:
                self._append_event("job", job_id, "fields", actor, detail=dict(fields))
        return self.get_job(job_id)

    def request_cancel(self, job_id: str, *, actor: str, reason: str) -> Job:
        """Mark a job for cancellation. Planned/reserved jobs are cancelled at once;
        running jobs are stopped by the executor, which then records `cancelled`."""
        for _ in range(5):
            job = self.get_job(job_id)
            if job.state in TERMINAL:
                return job
            try:
                if job.state in ("planned", "reserved"):
                    return self.transition(
                        job_id,
                        "cancelled",
                        expected_version=job.version,
                        actor=actor,
                        reason=reason,
                        cancel_requested=1,
                        failure_class="cancelled",
                    )
                return self.update_fields(
                    job_id, expected_version=job.version, actor=actor, cancel_requested=1
                )
            except StaleVersion:
                continue
        raise StaleVersion(f"{job_id}: could not request cancel under contention")

    # ------------------------------------------------------------------ trials & requests

    def put_trial(
        self, trial_key: str, request_id: str, case_id: str, spec: Mapping[str, Any], *, actor: str
    ) -> bool:
        digest = digest_json(dict(spec))
        with write_tx(self.conn):
            row = self.conn.execute(
                "SELECT spec_digest FROM trials WHERE trial_key=?", (trial_key,)
            ).fetchone()
            if row is not None:
                if row["spec_digest"] != digest:
                    raise IdempotencyConflict(f"trial {trial_key} exists with a different spec")
                return False
            self.conn.execute(
                "INSERT INTO trials VALUES (?,?,?,?,?,?)",
                (trial_key, request_id, case_id, canonical_bytes(dict(spec)).decode(), digest, self.now()),
            )
            self._append_event("trial", trial_key, "created", actor, detail={"spec_digest": digest})
        return True

    def create_request(self, request_id: str, case_id: str, *, actor: str) -> None:
        with write_tx(self.conn):
            now = self.now()
            self.conn.execute(
                "INSERT INTO requests VALUES (?,?, 'Contracted', 0, ?, ?)", (request_id, case_id, now, now)
            )
            self._append_event("request", request_id, "created", actor, to_state="Contracted")

    def request_state(self, request_id: str) -> tuple[str, int]:
        r = self.conn.execute(
            "SELECT state, version FROM requests WHERE request_id=?", (request_id,)
        ).fetchone()
        if r is None:
            raise LedgerError(f"unknown request {request_id}")
        return str(r["state"]), int(r["version"])

    def transition_request(
        self, request_id: str, to_state: str, *, expected_version: int, actor: str, reason: str
    ) -> int:
        with write_tx(self.conn):
            state, version = self.request_state(request_id)
            if to_state not in REQUEST_TRANSITIONS[state]:
                raise IllegalTransition(f"request {request_id}: {state} -> {to_state} is not allowed")
            cur = self.conn.execute(
                "UPDATE requests SET state=?, version=version+1, updated_at=?"
                " WHERE request_id=? AND version=?",
                (to_state, self.now(), request_id, expected_version),
            )
            if cur.rowcount != 1:
                raise StaleVersion(
                    f"request {request_id}: expected version {expected_version}, found {version}"
                )
            self._append_event(
                "request",
                request_id,
                "transition",
                actor,
                from_state=state,
                to_state=to_state,
                detail={"reason": reason},
            )
        return expected_version + 1

    # ------------------------------------------------------------------ outbox

    def outbox_put(self, kind: str, entity_id: str, payload: Mapping[str, Any]) -> None:
        """Insert inside the caller's transaction (see W04)."""
        now = self.now()
        self.conn.execute(
            "INSERT OR IGNORE INTO outbox(kind, entity_id, payload_json, created_at, updated_at)"
            " VALUES (?,?,?,?,?)",
            (kind, entity_id, canonical_bytes(dict(payload)).decode(), now, now),
        )

    def outbox_pending(self, kind: str | None = None) -> list[dict[str, Any]]:
        q = "SELECT * FROM outbox WHERE state='pending'" + (" AND kind=?" if kind else "") + " ORDER BY id"
        return [
            dict(r) | {"payload": json.loads(r["payload_json"])}
            for r in self.conn.execute(q, (kind,) if kind else ())
        ]

    def outbox_done(self, outbox_id: int, state: str = "done") -> None:
        with write_tx(self.conn):
            self.conn.execute(
                "UPDATE outbox SET state=?, attempts=attempts+1, updated_at=? WHERE id=?",
                (state, self.now(), outbox_id),
            )


def open_ledger(path: Path, clock: Callable[[], datetime] | None = None) -> Ledger:
    return Ledger(path, clock=clock)
