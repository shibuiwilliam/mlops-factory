"""Append-only, hash-chained approval audit (G03).

Every entry hashes `prev_hash || canonical(body)`, like the W01 event chain, and SQLite triggers
refuse UPDATE/DELETE. Permit, revocation and settings rows carry the hash of the audit entry
written in the same transaction, so `verify()` also finds a row whose audit record was removed
(including a truncated tail) and an audit entry that no longer matches its row.

This is an application property, not a WORM store: a process of the same OS user that rewrites
the whole chain consistently is not detected (docs/design/10-security.md).

Entries never contain tokens or raw data: callers pass digests, identifiers, verdicts and reasons.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from mlops_factory.canonical import canonical_bytes, format_utc, sha256_hex

GENESIS = "0" * 64
MAX_TEXT = 600
Outcome = Literal["allow", "deny", "recorded"]

# rows that must have a matching audit entry: (query, audit kind, label); the query returns the
# row's permit id (or None), the subject the entry must name (or None) and the entry's hash
BOUND_ROWS: tuple[tuple[str, str], ...] = (
    (
        "SELECT permit_id AS pid, permit_digest AS subject, audit_hash, permit_id AS label"
        " FROM release_permits",
        "permit_issued",
    ),
    (
        "SELECT permit_id AS pid, NULL AS subject, audit_hash, permit_id AS label FROM permit_revocations",
        "permit_revoked",
    ),
    (
        "SELECT NULL AS pid, settings_digest AS subject, audit_hash, case_id || ' v' || version AS label"
        " FROM approval_settings",
        "settings_changed",
    ),
)


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    ts: str
    kind: str
    outcome: str
    actor_id: str | None
    actor_role: str | None
    case: str | None
    permit_id: str | None
    subject: str | None
    detail: dict[str, Any]
    prev_hash: str
    hash: str

    @staticmethod
    def from_row(r: sqlite3.Row) -> AuditEntry:
        return AuditEntry(
            seq=int(r["seq"]),
            ts=r["ts"],
            kind=r["kind"],
            outcome=r["outcome"],
            actor_id=r["actor_id"],
            actor_role=r["actor_role"],
            case=r["case_id"],
            permit_id=r["permit_id"],
            subject=r["subject"],
            detail=json.loads(r["detail_json"]),
            prev_hash=r["prev_hash"],
            hash=r["hash"],
        )

    def body(self) -> dict[str, Any]:
        return _body(
            self.ts,
            self.kind,
            self.outcome,
            self.actor_id,
            self.actor_role,
            self.case,
            self.permit_id,
            self.subject,
            self.detail,
        )

    def self_consistent(self) -> bool:
        return sha256_hex(self.prev_hash.encode() + canonical_bytes(self.body())) == self.hash


def _body(
    ts: str,
    kind: str,
    outcome: str,
    actor_id: str | None,
    actor_role: str | None,
    case: str | None,
    permit_id: str | None,
    subject: str | None,
    detail: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "ts": ts,
        "kind": kind,
        "outcome": outcome,
        "actor_id": actor_id,
        "actor_role": actor_role,
        "case": case,
        "permit_id": permit_id,
        "subject": subject,
        "detail": dict(detail),
    }


def clip(text: str) -> str:
    return text if len(text) <= MAX_TEXT else text[: MAX_TEXT - 3] + "..."


class AuditTrail:
    """The approval audit inside `.factory/control.sqlite` (table `approval_audit`, migration 0006)."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def append(
        self,
        kind: str,
        *,
        outcome: Outcome,
        at: datetime,
        actor_id: str | None = None,
        actor_role: str | None = None,
        case: str | None = None,
        permit_id: str | None = None,
        subject: str | None = None,
        detail: Mapping[str, Any] | None = None,
    ) -> AuditEntry:
        """Append one entry. Call inside the caller's write transaction (or wrap it in one)."""
        row = self.conn.execute("SELECT hash FROM approval_audit ORDER BY seq DESC LIMIT 1").fetchone()
        prev = row["hash"] if row else GENESIS
        ts = format_utc(at.astimezone(UTC))
        body = _body(ts, kind, outcome, actor_id, actor_role, case, permit_id, subject, detail or {})
        h = sha256_hex(prev.encode() + canonical_bytes(body))
        cur = self.conn.execute(
            "INSERT INTO approval_audit(ts, kind, outcome, actor_id, actor_role, case_id, permit_id,"
            " subject, detail_json, prev_hash, hash) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                ts,
                kind,
                outcome,
                actor_id,
                actor_role,
                case,
                permit_id,
                subject,
                canonical_bytes(body["detail"]).decode(),
                prev,
                h,
            ),
        )
        return AuditEntry(
            seq=int(cur.lastrowid or 0),
            ts=ts,
            kind=kind,
            outcome=outcome,
            actor_id=actor_id,
            actor_role=actor_role,
            case=case,
            permit_id=permit_id,
            subject=subject,
            detail=json.loads(canonical_bytes(body["detail"])),
            prev_hash=prev,
            hash=h,
        )

    def entries(self, *, permit_id: str | None = None, kind: str | None = None) -> list[AuditEntry]:
        where, args = [], []
        if permit_id is not None:
            where.append("permit_id=?")
            args.append(permit_id)
        if kind is not None:
            where.append("kind=?")
            args.append(kind)
        # only fixed column names are joined; every value is a bound parameter
        q = "SELECT * FROM approval_audit" + (" WHERE " + " AND ".join(where) if where else "")  # noqa: S608
        return [AuditEntry.from_row(r) for r in self.conn.execute(q + " ORDER BY seq", args)]

    def by_hash(self, h: str) -> AuditEntry | None:
        r = self.conn.execute("SELECT * FROM approval_audit WHERE hash=?", (h,)).fetchone()
        return None if r is None else AuditEntry.from_row(r)

    def has(self, kind: str, *, subject: str | None = None, permit_id: str | None = None) -> bool:
        q, args = "SELECT 1 FROM approval_audit WHERE kind=?", [kind]
        if subject is not None:
            q += " AND subject=?"
            args.append(subject)
        if permit_id is not None:
            q += " AND permit_id=?"
            args.append(permit_id)
        return self.conn.execute(q + " LIMIT 1", args).fetchone() is not None

    def verify(self) -> list[str]:
        """Problems found: a broken chain link, an altered entry, a bound row without its entry."""
        problems: list[str] = []
        prev = GENESIS
        by_hash: dict[str, AuditEntry] = {}
        for r in self.conn.execute("SELECT * FROM approval_audit ORDER BY seq"):
            e = AuditEntry.from_row(r)
            if e.prev_hash != prev:
                problems.append(
                    f"seq {e.seq}: chain link broken (an entry before it was removed or replaced)"
                )
            if not e.self_consistent():
                problems.append(f"seq {e.seq}: entry content does not match its hash")
            by_hash[e.hash] = e
            prev = e.hash
        for query, kind in BOUND_ROWS:
            for r in self.conn.execute(query):
                bound = by_hash.get(r["audit_hash"])
                ok = (
                    bound is not None
                    and bound.kind == kind
                    and (r["pid"] is None or bound.permit_id == r["pid"])
                    and (r["subject"] is None or bound.subject == r["subject"])
                )
                if not ok:
                    problems.append(f"{kind} {r['label']}: the row has no matching audit entry")
        return problems
