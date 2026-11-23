"""Tombstones: the record that a subject was deleted, and why (Q02, X20).

A tombstone names a subject by kind and reference (a prediction id, an idempotency record, a file
path relative to `.factory/`) and carries identifiers and digests only, never the deleted data.
Every tombstone is written twice, the log first:

1. `.factory/lifecycle/tombstones.jsonl`: one JSON line each, hash-chained (`prev` is the digest of
   the previous line, the first points at a zero digest), appended under an exclusive lock and
   fsynced. It lives outside `.factory/control.sqlite`, so restoring a backup of the ledger does not
   take the log back in time. A broken chain is `TombstoneLogBroken`: nothing is guessed and the
   restore stops.
2. `lifecycle_tombstones` in the control ledger (migration 0017), which also authorises the deletion
   of rows that the append-only feedback tables otherwise refuse.

A subject has one tombstone (`(kind, ref)` is unique); writing it again returns the existing one.
"""

from __future__ import annotations

import fcntl
import json
import os
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mlops_factory.canonical import CanonicalError, canonical_bytes, digest_json, loads_strict
from mlops_factory.paths import FactoryPaths

GENESIS = "sha256:" + "0" * 64
KINDS = ("prediction", "request", "file")
LOG_NAME = "tombstones.jsonl"


class TombstoneLogBroken(RuntimeError):
    """The tombstone log does not verify (an edited, reordered, truncated-in-the-middle line)."""


@dataclass(frozen=True)
class Tombstone:
    tombstone_id: str
    kind: str
    ref: str
    rule: str
    expired_at: str
    recorded_at: str
    actor: str
    detail: Mapping[str, Any]
    prev: str
    digest: str

    def body(self) -> dict[str, Any]:
        return {
            "tombstone_id": self.tombstone_id,
            "kind": self.kind,
            "ref": self.ref,
            "rule": self.rule,
            "expired_at": self.expired_at,
            "recorded_at": self.recorded_at,
            "actor": self.actor,
            "detail": dict(self.detail),
            "prev": self.prev,
        }

    def line(self) -> bytes:
        return canonical_bytes({**self.body(), "digest": self.digest}) + b"\n"


def tombstone_id(kind: str, ref: str) -> str:
    return "ts-" + digest_json({"kind": kind, "ref": ref}).removeprefix("sha256:")[:24]


def log_path(paths: FactoryPaths) -> Path:
    return paths.factory / "lifecycle" / LOG_NAME


def _lock_path(paths: FactoryPaths) -> Path:
    return paths.locks / "lifecycle.lock"


@contextmanager
def _exclusive(paths: FactoryPaths) -> Iterator[None]:
    lock = _lock_path(paths)
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _parse(line: bytes) -> Tombstone:
    try:
        doc = loads_strict(line.decode("utf-8"))
        return Tombstone(
            tombstone_id=str(doc["tombstone_id"]),
            kind=str(doc["kind"]),
            ref=str(doc["ref"]),
            rule=str(doc["rule"]),
            expired_at=str(doc["expired_at"]),
            recorded_at=str(doc["recorded_at"]),
            actor=str(doc["actor"]),
            detail=dict(doc["detail"]),
            prev=str(doc["prev"]),
            digest=str(doc["digest"]),
        )
    except (CanonicalError, UnicodeDecodeError, KeyError, TypeError, ValueError) as exc:
        raise TombstoneLogBroken("a tombstone line is not valid") from exc


def read_log(paths: FactoryPaths) -> list[Tombstone]:
    """Every tombstone, in order, after the chain was verified."""
    path = log_path(paths)
    if not path.exists():
        return []
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise TombstoneLogBroken("the last tombstone line is incomplete")
    out: list[Tombstone] = []
    prev = GENESIS
    seen: set[tuple[str, str]] = set()
    for n, line in enumerate(raw.splitlines(), 1):
        ts = _parse(line)
        if ts.kind not in KINDS or ts.prev != prev or ts.digest != digest_json(ts.body()):
            raise TombstoneLogBroken(f"tombstone line {n} does not continue the chain")
        if ts.tombstone_id != tombstone_id(ts.kind, ts.ref) or (ts.kind, ts.ref) in seen:
            raise TombstoneLogBroken(f"tombstone line {n} repeats or misnames its subject")
        seen.add((ts.kind, ts.ref))
        out.append(ts)
        prev = ts.digest
    return out


def append(
    paths: FactoryPaths,
    kind: str,
    ref: str,
    *,
    rule: str,
    expired_at: datetime,
    actor: str,
    detail: Mapping[str, Any],
    now: datetime | None = None,
) -> Tombstone:
    """Add the subject's tombstone to the log (fsynced) unless it has one; return it either way."""
    if kind not in KINDS:
        raise ValueError(f"unknown tombstone kind {kind!r}")
    with _exclusive(paths):
        existing = read_log(paths)
        for ts in existing:
            if (ts.kind, ts.ref) == (kind, ref):
                return ts
        prev = existing[-1].digest if existing else GENESIS
        draft = Tombstone(
            tombstone_id=tombstone_id(kind, ref),
            kind=kind,
            ref=ref,
            rule=rule,
            expired_at=expired_at.astimezone(UTC).isoformat(),
            recorded_at=(now or datetime.now(UTC)).astimezone(UTC).isoformat(),
            actor=actor,
            detail=dict(detail),
            prev=prev,
            digest="",
        )
        ts = Tombstone(**{**draft.__dict__, "digest": digest_json(draft.body())})
        path = log_path(paths)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, ts.line())
            os.fsync(fd)
        finally:
            os.close(fd)
        return ts


def sync_ledger(conn: sqlite3.Connection, tombstones: Sequence[Tombstone]) -> int:
    """Make the ledger's table hold every tombstone of the log (a restored ledger may hold fewer).
    Returns how many rows were added."""
    added = 0
    for ts in tombstones:
        cur = conn.execute(
            "INSERT INTO lifecycle_tombstones(tombstone_id, subject_kind, subject_ref, rule, expired_at,"
            " recorded_at, actor, detail_json, prev, digest) VALUES (?,?,?,?,?,?,?,?,?,?)"
            " ON CONFLICT DO NOTHING",
            (
                ts.tombstone_id,
                ts.kind,
                ts.ref,
                ts.rule,
                ts.expired_at,
                ts.recorded_at,
                ts.actor,
                json.dumps(ts.detail, sort_keys=True, separators=(",", ":")),
                ts.prev,
                ts.digest,
            ),
        )
        added += cur.rowcount
    return added
