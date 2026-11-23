"""The review audit (`review_audit`, migration 0012): an append-only hash chain (F02).

Each entry hashes `prev_hash || canonical(body)` (the W01 / G03 scheme). Requests, decisions and
exports carry the hash of the entry written in the same transaction, so `verify()` also finds a row
whose entry was removed and an entry that no longer matches. Entries hold identifiers, positions,
codes and digests only: never an input, a label value, a token or a body.

Kinds: `request_received`, `request_replayed`, `request_refused`, `item_presented`, `decision`,
`decision_replayed`, `decision_refused`, `access_refused`, `export`.

An application property, not a WORM store: a same-user process that rewrites the whole chain
consistently is not detected (docs/design/10-security.md).
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from mlops_factory.canonical import canonical_bytes, format_utc, sha256_hex

GENESIS = "0" * 64
Outcome = Literal["allow", "deny", "recorded"]
BOUND_ROWS: tuple[tuple[str, str], ...] = (
    ("SELECT request_id AS label, audit_hash FROM review_requests", "request_received"),
    ("SELECT item_id || ' r' || revision AS label, audit_hash FROM review_decisions", "decision"),
    ("SELECT export_digest AS label, audit_hash FROM review_exports", "export"),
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
    item_id: str | None
    subject: str | None
    detail: dict[str, Any]
    prev_hash: str
    hash: str

    def body(self) -> dict[str, Any]:
        return _body(
            self.ts,
            self.kind,
            self.outcome,
            self.actor_id,
            self.actor_role,
            self.case,
            self.item_id,
            self.subject,
            self.detail,
        )


def _body(
    ts: str,
    kind: str,
    outcome: str,
    actor_id: str | None,
    actor_role: str | None,
    case: str | None,
    item_id: str | None,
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
        "item_id": item_id,
        "subject": subject,
        "detail": dict(detail),
    }


def _entry(r: sqlite3.Row) -> AuditEntry:
    return AuditEntry(
        seq=int(r["seq"]),
        ts=r["ts"],
        kind=r["kind"],
        outcome=r["outcome"],
        actor_id=r["actor_id"],
        actor_role=r["actor_role"],
        case=r["case_id"],
        item_id=r["item_id"],
        subject=r["subject"],
        detail=json.loads(r["detail_json"]),
        prev_hash=r["prev_hash"],
        hash=r["hash"],
    )


def append(
    conn: sqlite3.Connection,
    kind: str,
    *,
    outcome: Outcome,
    at: datetime,
    actor_id: str | None = None,
    actor_role: str | None = None,
    case: str | None = None,
    item_id: str | None = None,
    subject: str | None = None,
    detail: Mapping[str, Any] | None = None,
) -> AuditEntry:
    """Append one entry. The caller holds a write transaction on `conn`."""
    last = conn.execute("SELECT hash FROM review_audit ORDER BY seq DESC LIMIT 1").fetchone()
    prev = last["hash"] if last is not None else GENESIS
    ts = format_utc(at)
    body = _body(ts, kind, outcome, actor_id, actor_role, case, item_id, subject, detail or {})
    h = sha256_hex(prev.encode() + canonical_bytes(body))
    cur = conn.execute(
        "INSERT INTO review_audit(ts, kind, outcome, actor_id, actor_role, case_id, item_id, subject,"
        " detail_json, prev_hash, hash) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (
            ts,
            kind,
            outcome,
            actor_id,
            actor_role,
            case,
            item_id,
            subject,
            canonical_bytes(body["detail"]).decode(),
            prev,
            h,
        ),
    )
    return AuditEntry(
        int(cur.lastrowid or 0),
        ts,
        kind,
        outcome,
        actor_id,
        actor_role,
        case,
        item_id,
        subject,
        dict(body["detail"]),
        prev,
        h,
    )


def entries(
    conn: sqlite3.Connection, *, kind: str | None = None, item_id: str | None = None
) -> list[AuditEntry]:
    rows = conn.execute(
        "SELECT * FROM review_audit WHERE (? IS NULL OR kind=?) AND (? IS NULL OR item_id=?) ORDER BY seq",
        (kind, kind, item_id, item_id),
    ).fetchall()
    return [_entry(r) for r in rows]


def verify(conn: sqlite3.Connection) -> list[str]:
    """Problems of the chain (empty when intact): a broken link, an entry whose hash does not match
    its content, and a request / decision / export row whose audit entry is missing or of another kind."""
    problems: list[str] = []
    prev = GENESIS
    by_hash: dict[str, AuditEntry] = {}
    for e in entries(conn):
        if e.prev_hash != prev:
            problems.append(f"entry {e.seq}: the chain is broken before it")
        if sha256_hex(e.prev_hash.encode() + canonical_bytes(e.body())) != e.hash:
            problems.append(f"entry {e.seq}: its hash does not match its content")
        by_hash[e.hash] = e
        prev = e.hash
    for query, kind in BOUND_ROWS:
        for r in conn.execute(query).fetchall():
            bound = by_hash.get(r["audit_hash"])
            if bound is None or bound.kind != kind:
                problems.append(f"{kind} {r['label']}: its audit entry is missing")
    return problems
