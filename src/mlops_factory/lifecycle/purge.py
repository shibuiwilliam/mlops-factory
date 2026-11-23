"""TTL deletion, the restore of a control-ledger backup, and the residual audit (Q02, X20, ADR-0062).

`run_ttl(paths, now=..., policy=...)`
  1. finds what expired: finished prediction records older than `event_days` (state `ok` or
     `expired`; reserved and failed ones are never touched, a resend may still resume them), feedback
     threads whose newest version is older than `event_days`, regenerable input payloads in
     `.factory/work/payloads/` older than `payload_days`;
  2. writes a tombstone for each (log first, then the ledger), then deletes: the ledger rows, the
     events in the exported JSONL files (rewritten without them), every derived Parquet snapshot that
     contains an expired prediction (the whole file: a partial file would be another artifact), the DVC
     cache and MLflow artifact copies of every deleted or rewritten file (found by content), and the
     rows in every ledger backup (`scrub`: migrated, deleted from, VACUUMed with secure_delete);
  3. records each action in `lifecycle_deletions` and invalidates the evaluations and candidates that
     were trained on a deleted snapshot (`lifecycle_invalidations`). The evaluation report is evidence
     and is not edited; the invalidation says it can no longer be reproduced from its inputs.

`restore_control_db(paths, backup)` puts a backup in place of the control ledger and replays the
tombstone log over it, so data that was deleted after the backup was taken does not come back; the
result lists what is still reachable (`audit_residual`, empty when the restore is clean).

Tombstones keep identifiers (prediction ids, paths) and digests, never the deleted content; an
identifier is what lets a restore find the rows again. Limits: deleting a file does not overwrite its
blocks (APFS and SSD wear levelling give no such guarantee); Time Machine or other copies outside
`.factory/` are not reachable; the exporter's file names keep their sequence ranges although a file
may now hold fewer events.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mlops_factory.canonical import digest_file
from mlops_factory.control.db import connect, migrate, write_tx
from mlops_factory.lineage.docs import LineageError
from mlops_factory.lineage.freeze import load_candidate
from mlops_factory.paths import FactoryPaths
from mlops_factory.serving.events import events_dir

from . import tombstones as ts_mod
from .copies import Fingerprint, find_copies, fingerprint_bytes, fingerprint_file
from .policy import DEFAULT_POLICY, RetentionPolicy, payload_dir
from .tombstones import Tombstone

EVENT_RULE = "event_ttl"
PAYLOAD_RULE = "payload_ttl"
DERIVED_RULE = "derived_copy_of_expired_data"
FEEDBACK_TABLES = ("feedback_events", "feedback_inputs", "feedback_quarantine")


@dataclass(frozen=True)
class Action:
    asset_kind: str
    asset_ref: str
    digest_before: str | None
    digest_after: str | None
    action: str  # deleted | rewritten | scrubbed | rows_deleted
    rows: int = 0

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class PurgeResult:
    now: str
    policy: RetentionPolicy
    tombstones: tuple[str, ...]
    actions: tuple[Action, ...]
    invalidations: tuple[tuple[str, str], ...]  # (kind, digest) newly invalidated

    def facts(self) -> dict[str, Any]:
        kinds: dict[str, int] = {}
        for a in self.actions:
            kinds[f"{a.asset_kind}:{a.action}"] = kinds.get(f"{a.asset_kind}:{a.action}", 0) + 1
        return {
            "now": self.now,
            "tombstones": len(self.tombstones),
            "actions": dict(sorted(kinds.items())),
            "invalidated": [list(i) for i in self.invalidations],
        }


@dataclass(frozen=True)
class RestoreResult:
    source_digest: str
    replayed: int
    residual: tuple[str, ...]
    actions: tuple[Action, ...] = field(default=())

    @property
    def clean(self) -> bool:
        return not self.residual


def _parse_time(text: str) -> datetime:
    value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def open_ledger(paths: FactoryPaths) -> sqlite3.Connection:
    from mlops_factory.serving.records import migrate_control

    conn = connect(paths.control_db)
    try:
        migrate_control(conn)
        conn.execute("PRAGMA secure_delete=ON")
    except BaseException:
        conn.close()
        raise
    return conn


def _rel(paths: FactoryPaths, path: Path) -> str:
    return path.relative_to(paths.factory).as_posix()


def _inside(paths: FactoryPaths, rel: str) -> Path:
    """`.factory/<rel>`, refusing anything that leaves `.factory/` (a tombstone is never a path oracle)."""
    base = paths.factory.resolve()
    target = (base / rel).resolve()
    if not target.is_relative_to(base) or rel.startswith("/") or ".." in Path(rel).parts:
        raise ValueError("a tombstone path leaves .factory/")
    return base / rel


# ----------------------------------------------------------------------------- ledger rows


def _count(conn: sqlite3.Connection, sql: str, args: Iterable[Any] = ()) -> int:
    row = conn.execute(sql, tuple(args)).fetchone()
    return int(row[0]) if row is not None else 0


def purge_rows(conn: sqlite3.Connection, ts: Tombstone) -> dict[str, int]:
    """Delete the ledger rows of one `request` or `prediction` tombstone; the rows deleted per table.
    The caller has the tombstone in `lifecycle_tombstones` (it authorises the feedback deletes)."""
    out: dict[str, int] = {}
    if ts.kind == "request":
        ids = [str(i) for i in ts.detail.get("prediction_ids", [])]
        key, attempt = str(ts.detail["key"]), str(ts.detail["attempt_id"])
        cur = conn.executemany(
            "DELETE FROM prediction_events WHERE idempotency_key=? AND prediction_id=?",
            [(key, i) for i in ids],
        )
        out["prediction_events"] = max(cur.rowcount, 0)
        cur = conn.execute(
            "DELETE FROM prediction_requests WHERE idempotency_key=? AND attempt_id=?"
            " AND state IN ('ok','expired')",
            (key, attempt),
        )
        out["prediction_requests"] = cur.rowcount
    elif ts.kind == "prediction":
        for table in FEEDBACK_TABLES:
            out[table] = conn.execute(f"DELETE FROM {table} WHERE prediction_id=?", (ts.ref,)).rowcount  # noqa: S608
    return {k: v for k, v in out.items() if v}


def rows_present(conn: sqlite3.Connection, ts: Tombstone) -> int:
    """How many ledger rows of this tombstone exist (0 when the tables do not exist: an old backup)."""
    try:
        if ts.kind == "request":
            ids = [str(i) for i in ts.detail.get("prediction_ids", [])]
            key, attempt = str(ts.detail["key"]), str(ts.detail["attempt_id"])
            n = sum(
                _count(
                    conn,
                    "SELECT COUNT(*) FROM prediction_events WHERE idempotency_key=? AND prediction_id=?",
                    (key, i),
                )
                for i in ids
            )
            return n + _count(
                conn,
                "SELECT COUNT(*) FROM prediction_requests WHERE idempotency_key=? AND attempt_id=?",
                (key, attempt),
            )
        if ts.kind == "prediction":
            return sum(
                _count(conn, f"SELECT COUNT(*) FROM {t} WHERE prediction_id=?", (ts.ref,))  # noqa: S608
                for t in FEEDBACK_TABLES
            )
    except sqlite3.OperationalError:
        return 0
    return 0


def _record(conn: sqlite3.Connection, ts: Tombstone, a: Action, at: str) -> None:
    conn.execute(
        "INSERT INTO lifecycle_deletions(tombstone_id, asset_kind, asset_ref, digest_before, digest_after,"
        " action, rows_affected, at) VALUES (?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING",
        (ts.tombstone_id, a.asset_kind, a.asset_ref, a.digest_before, a.digest_after, a.action, a.rows, at),
    )


# ----------------------------------------------------------------------------- files


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _delete_copies(paths: FactoryPaths, fp: Fingerprint, *, keep: Path | None = None) -> list[Action]:
    out: list[Action] = []
    for kind, p in find_copies(paths, fp):
        if keep is not None and p == keep:
            continue
        p.unlink()
        out.append(Action(kind, _rel(paths, p), "sha256:" + fp.sha256, None, "deleted"))
    return out


def rewrite_exports(paths: FactoryPaths, ids: set[str]) -> list[Action]:
    """Drop the events of `ids` from the exported JSONL files (a file left empty is deleted); the
    DVC/MLflow copies of the old bytes go too."""
    out: list[Action] = []
    root = events_dir(paths)
    if not root.is_dir() or not ids:
        return out
    for path in sorted(root.glob("*.jsonl")):
        if path.is_symlink() or not path.is_file():
            continue
        raw = path.read_bytes()
        kept: list[bytes] = []
        dropped = 0
        for line in raw.splitlines():
            try:
                pid = json.loads(line).get("prediction_id")
            except (ValueError, AttributeError):
                pid = None
            if pid in ids:
                dropped += 1
            else:
                kept.append(line)
        if not dropped:
            continue
        before = fingerprint_bytes(raw)
        if kept:
            new = b"\n".join(kept) + b"\n"
            _atomic_write(path, new)
            after: str | None = "sha256:" + fingerprint_bytes(new).sha256
            action = "rewritten"
        else:
            path.unlink()
            after, action = None, "deleted"
        out.append(
            Action("event_export", _rel(paths, path), "sha256:" + before.sha256, after, action, dropped)
        )
        out.extend(_delete_copies(paths, before))
    return out


def _file_fp(detail: Any) -> Fingerprint:
    return Fingerprint(str(detail["sha256"]), str(detail["md5"]), int(detail["size"]))


def apply_file(paths: FactoryPaths, ts: Tombstone) -> list[Action]:
    """Delete the file (only while it still holds the recorded bytes: a regenerated file at the same
    path is not this subject) and every copy of those bytes."""
    fp = _file_fp(ts.detail)
    out: list[Action] = []
    path = _inside(paths, str(ts.detail["path"]))
    if path.is_file() and not path.is_symlink() and fingerprint_file(path).sha256 == fp.sha256:
        path.unlink()
        out.append(
            Action(
                str(ts.detail.get("asset_kind", "file")),
                _rel(paths, path),
                "sha256:" + fp.sha256,
                None,
                "deleted",
            )
        )
    out.extend(_delete_copies(paths, fp))
    return out


def apply_tombstone(paths: FactoryPaths, conn: sqlite3.Connection, ts: Tombstone) -> list[Action]:
    """Carry out one tombstone (idempotent): delete rows and files that are still there."""
    actions: list[Action] = []
    if ts.kind in ("request", "prediction"):
        with write_tx(conn):
            ts_mod.sync_ledger(conn, [ts])
            for table, n in purge_rows(conn, ts).items():
                actions.append(Action("ledger_rows", table, None, None, "rows_deleted", n))
        if ts.kind == "request":
            actions.extend(rewrite_exports(paths, {str(i) for i in ts.detail.get("prediction_ids", [])}))
    else:
        actions.extend(apply_file(paths, ts))
    return actions


# ----------------------------------------------------------------------------- backups


def backup_files(paths: FactoryPaths) -> list[Path]:
    root = paths.backups
    if not root.is_dir():
        return []
    return sorted(p for p in root.glob("*.sqlite") if p.is_file() and not p.is_symlink())


def _is_ledger(path: Path) -> bool:
    try:
        c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            return (
                c.execute("SELECT 1 FROM sqlite_master WHERE name='schema_migrations'").fetchone() is not None
            )
        finally:
            c.close()
    except sqlite3.Error:
        return False


def scrub_backups(paths: FactoryPaths, tombs: Sequence[Tombstone]) -> list[Action]:
    """Delete the rows of `tombs` from every ledger backup (migrated to the current schema first, so
    the append-only guards of the backup are the current ones), then VACUUM with secure_delete."""
    out: list[Action] = []
    wanted = [t for t in tombs if t.kind in ("request", "prediction")]
    if not wanted:
        return out
    for path in backup_files(paths):
        if not _is_ledger(path):
            continue
        probe = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            present = sum(rows_present(probe, t) for t in wanted)
        finally:
            probe.close()
        if not present:
            continue
        before = digest_file(path)
        conn = sqlite3.connect(path, isolation_level=None)
        conn.row_factory = sqlite3.Row
        total = 0
        try:
            conn.execute("PRAGMA secure_delete=ON")
            migrate(conn)
            with write_tx(conn):
                ts_mod.sync_ledger(conn, wanted)
                for t in wanted:
                    total += sum(purge_rows(conn, t).values())
            conn.execute("VACUUM")
            conn.execute("PRAGMA journal_mode=DELETE")
        finally:
            conn.close()
        out.append(Action("backup", _rel(paths, path), before, digest_file(path), "scrubbed", total))
    return out


# ----------------------------------------------------------------------------- invalidation


def invalidate_for(
    paths: FactoryPaths, conn: sqlite3.Connection, ts: Tombstone, at: str
) -> list[tuple[str, str]]:
    """Invalidate the candidates trained on a deleted snapshot and the completed evaluations of them."""
    snapshot = ts.detail.get("snapshot")
    if ts.kind != "file" or not snapshot:
        return []
    out: list[tuple[str, str]] = []
    reason = (
        f"training data {snapshot} was deleted by retention ({ts.rule}); not reproducible from its inputs"
    )
    rows = conn.execute("SELECT candidate, report, state FROM evaluation_intake").fetchall()
    for candidate in sorted({str(r["candidate"]) for r in rows}):
        try:
            if load_candidate(paths, candidate).data_manifest != snapshot:
                continue
        except (LineageError, OSError, ValueError):
            continue
        subjects = [("candidate", candidate)]
        subjects += [
            ("evaluation", str(r["report"])) for r in rows if r["candidate"] == candidate and r["report"]
        ]
        with write_tx(conn):
            for kind, ref in subjects:
                cur = conn.execute(
                    "INSERT INTO lifecycle_invalidations(subject_kind, subject_ref, tombstone_id, reason, at)"
                    " VALUES (?,?,?,?,?) ON CONFLICT DO NOTHING",
                    (kind, ref, ts.tombstone_id, reason, at),
                )
                if cur.rowcount:
                    out.append((kind, ref))
    return out


def invalidations(paths: FactoryPaths, kind: str, ref: str) -> list[dict[str, str]]:
    """The recorded invalidations of an evaluation report or a candidate (empty: none)."""
    conn = open_ledger(paths)
    try:
        rows = conn.execute(
            "SELECT tombstone_id, reason, at FROM lifecycle_invalidations"
            " WHERE subject_kind=? AND subject_ref=? ORDER BY seq",
            (kind, ref),
        ).fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]


# ----------------------------------------------------------------------------- TTL run


def _file_tombstone(
    paths: FactoryPaths,
    path: Path,
    *,
    rule: str,
    asset_kind: str,
    expired_at: datetime,
    actor: str,
    now: datetime,
    extra: dict[str, Any] | None = None,
) -> Tombstone:
    fp = fingerprint_file(path)
    detail = {
        "path": _rel(paths, path),
        "asset_kind": asset_kind,
        "sha256": fp.sha256,
        "md5": fp.md5,
        "size": fp.size,
        **(extra or {}),
    }
    return ts_mod.append(
        paths,
        "file",
        f"{detail['path']}#{fp.sha256}",
        rule=rule,
        expired_at=expired_at,
        actor=actor,
        detail=detail,
        now=now,
    )


def _expired_requests(conn: sqlite3.Connection, cutoff: datetime) -> list[sqlite3.Row]:
    rows = conn.execute(
        "SELECT idempotency_key, attempt_id, state, completed_at, updated_at FROM prediction_requests"
        " WHERE state IN ('ok','expired')"
    ).fetchall()
    return [r for r in rows if _parse_time(str(r["completed_at"] or r["updated_at"])) < cutoff]


def _expired_feedback(conn: sqlite3.Connection, cutoff: datetime) -> list[str]:
    rows = conn.execute(
        "SELECT pid FROM (SELECT prediction_id AS pid, recorded_epoch AS e FROM feedback_events"
        " UNION ALL SELECT prediction_id, recorded_epoch FROM feedback_quarantine)"
        " GROUP BY pid HAVING MAX(e) < ? ORDER BY pid",
        (cutoff.timestamp(),),
    ).fetchall()
    return [str(r["pid"]) for r in rows]


def _snapshot_files(
    paths: FactoryPaths, conn: sqlite3.Connection, ids: set[str]
) -> list[tuple[Path, str, int]]:
    """Derived Parquet snapshots that contain a deleted prediction: (file, snapshot digest, how many)."""
    import pandas as pd

    out: list[tuple[Path, str, int]] = []
    if not ids:
        return out
    for row in conn.execute(
        "SELECT snapshot, file_path FROM feedback_snapshots ORDER BY snapshot"
    ).fetchall():
        try:
            path = _inside(paths, str(row["file_path"]))
        except ValueError:
            continue
        if path.is_symlink() or not path.is_file():
            continue
        try:
            column = pd.read_parquet(path, columns=["prediction_id"])["prediction_id"]
        except (OSError, ValueError, KeyError):
            continue
        hit = int(column.isin(list(ids)).sum())
        if hit:
            out.append((path, str(row["snapshot"]), hit))
    return out


def _payloads(paths: FactoryPaths, cutoff: datetime) -> list[tuple[Path, datetime]]:
    root = payload_dir(paths)
    out: list[tuple[Path, datetime]] = []
    if not root.is_dir():
        return out
    for dirpath, _dirs, files in os.walk(root, followlinks=False):
        for name in sorted(files):
            p = Path(dirpath, name)
            if p.is_symlink() or not p.is_file():
                continue
            mtime = datetime.fromtimestamp(p.stat().st_mtime, UTC)
            if mtime < cutoff:
                out.append((p, mtime))
    return sorted(out)


def run_ttl(
    paths: FactoryPaths,
    *,
    now: datetime | None = None,
    policy: RetentionPolicy = DEFAULT_POLICY,
    actor: str = "retention",
) -> PurgeResult:
    """Delete what expired as of `now`, with derived copies, and record it (see the module docstring)."""
    now = (now or datetime.now(UTC)).astimezone(UTC)
    at = now.isoformat()
    event_cutoff, payload_cutoff = policy.event_cutoff(now), policy.payload_cutoff(now)
    conn = open_ledger(paths)
    created: list[Tombstone] = []
    actions: list[Action] = []
    invalid: list[tuple[str, str]] = []
    try:
        deleted_ids: set[str] = set()
        for r in _expired_requests(conn, event_cutoff):
            key, attempt = str(r["idempotency_key"]), str(r["attempt_id"])
            ids = [
                str(x["prediction_id"])
                for x in conn.execute(
                    "SELECT prediction_id FROM prediction_events WHERE idempotency_key=? ORDER BY seq", (key,)
                )
            ]
            deleted_ids.update(ids)
            created.append(
                ts_mod.append(
                    paths,
                    "request",
                    f"{key}#{attempt}",
                    rule=EVENT_RULE,
                    expired_at=_parse_time(str(r["completed_at"] or r["updated_at"])),
                    actor=actor,
                    detail={
                        "key": key,
                        "attempt_id": attempt,
                        "prediction_ids": ids,
                        "older_than_days": policy.event_days,
                    },
                    now=now,
                )
            )
        for pid in _expired_feedback(conn, event_cutoff):
            deleted_ids.add(pid)
            created.append(
                ts_mod.append(
                    paths,
                    "prediction",
                    pid,
                    rule=EVENT_RULE,
                    expired_at=event_cutoff,
                    actor=actor,
                    detail={"older_than_days": policy.event_days},
                    now=now,
                )
            )
        for path, mtime in _payloads(paths, payload_cutoff):
            created.append(
                _file_tombstone(
                    paths,
                    path,
                    rule=PAYLOAD_RULE,
                    asset_kind="input_payload",
                    expired_at=mtime,
                    actor=actor,
                    now=now,
                    extra={"older_than_days": policy.payload_days},
                )
            )
        for path, snapshot, hit in _snapshot_files(paths, conn, deleted_ids):
            created.append(
                _file_tombstone(
                    paths,
                    path,
                    rule=DERIVED_RULE,
                    asset_kind="derived_parquet",
                    expired_at=now,
                    actor=actor,
                    now=now,
                    extra={"snapshot": snapshot, "expired_predictions": hit},
                )
            )
        with write_tx(conn):
            ts_mod.sync_ledger(conn, created)
        for ts in created:
            done = apply_tombstone(paths, conn, ts)
            actions.extend(done)
            with write_tx(conn):
                for a in done:
                    _record(conn, ts, a, at)
        for a in scrub_backups(paths, created):
            actions.append(a)
            with write_tx(conn):
                _record(conn, _owner(created, a), a, at)
        for ts in created:
            invalid.extend(invalidate_for(paths, conn, ts, at))
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()
    return PurgeResult(at, policy, tuple(t.tombstone_id for t in created), tuple(actions), tuple(invalid))


def _owner(created: Sequence[Tombstone], a: Action) -> Tombstone:
    """A scrub covers every request/prediction tombstone of the run; it is recorded under the first."""
    return next(t for t in created if t.kind in ("request", "prediction"))


# ----------------------------------------------------------------------------- audit and restore


def audit_residual(paths: FactoryPaths, conn: sqlite3.Connection | None = None) -> list[str]:
    """Everything of a tombstoned subject that is still reachable: identifiers only, never content."""
    own = conn is None
    c = conn or open_ledger(paths)
    problems: list[str] = []
    try:
        tombs = ts_mod.read_log(paths)
        for ts in tombs:
            tag = ts.tombstone_id
            if ts.kind in ("request", "prediction") and rows_present(c, ts):
                problems.append(f"{tag}: ledger rows present")
            if ts.kind == "request":
                ids = {str(i) for i in ts.detail.get("prediction_ids", [])}
                for p in sorted(events_dir(paths).glob("*.jsonl")) if events_dir(paths).is_dir() else []:
                    for line in p.read_bytes().splitlines():
                        try:
                            pid = json.loads(line).get("prediction_id")
                        except (ValueError, AttributeError):
                            continue
                        if pid in ids:
                            problems.append(f"{tag}: event export {_rel(paths, p)} holds an event")
                            break
            if ts.kind == "file":
                fp = _file_fp(ts.detail)
                p = _inside(paths, str(ts.detail["path"]))
                if p.is_file() and not p.is_symlink() and fingerprint_file(p).sha256 == fp.sha256:
                    problems.append(f"{tag}: file {ts.detail['path']} exists")
                for kind, q in find_copies(paths, fp):
                    problems.append(f"{tag}: {kind} copy {_rel(paths, q)} exists")
        wanted = [t for t in tombs if t.kind in ("request", "prediction")]
        for b in backup_files(paths):
            if not _is_ledger(b):
                continue
            probe = sqlite3.connect(f"file:{b}?mode=ro", uri=True)
            try:
                if any(rows_present(probe, t) for t in wanted):
                    problems.append(f"backup {_rel(paths, b)} holds deleted rows")
            finally:
                probe.close()
    finally:
        if own:
            c.close()
    return problems


def restore_control_db(paths: FactoryPaths, backup: Path) -> RestoreResult:
    """Replace `.factory/control.sqlite` with `backup` and replay the tombstone log over it.

    Nothing else may have the ledger open (stop the services first, docs/user/runbooks/retention.md). The
    ledger it replaces is kept as `.factory/backups/pre-restore-<time>.sqlite` (and is scrubbed like any
    backup afterwards). A log that does not verify stops the restore before anything is replaced."""
    tombs = ts_mod.read_log(paths)
    src = sqlite3.connect(f"file:{backup}?mode=ro", uri=True)
    try:
        if src.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("the backup does not pass the integrity check")
        source_digest = digest_file(backup)
        staging = paths.control_db.with_name("control.sqlite.restoring")
        staging.unlink(missing_ok=True)
        dst = sqlite3.connect(staging)
        try:
            src.backup(dst)
        finally:
            dst.close()
    finally:
        src.close()
    if paths.control_db.exists():
        paths.backups.mkdir(parents=True, exist_ok=True)
        keep = paths.backups / f"pre-restore-{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')}.sqlite"
        cur = sqlite3.connect(paths.control_db)
        try:
            out = sqlite3.connect(keep)
            try:
                cur.backup(out)
            finally:
                out.close()
        finally:
            cur.close()
    for suffix in ("-wal", "-shm"):
        Path(str(paths.control_db) + suffix).unlink(missing_ok=True)
    os.replace(staging, paths.control_db)
    conn = open_ledger(paths)
    actions: list[Action] = []
    try:
        with write_tx(conn):
            ts_mod.sync_ledger(conn, tombs)
        at = datetime.now(UTC).isoformat()
        for ts in tombs:
            done = apply_tombstone(paths, conn, ts)
            actions.extend(done)
            with write_tx(conn):
                for a in done:
                    _record(conn, ts, a, at)
        actions.extend(scrub_backups(paths, tombs))
        for ts in tombs:
            invalidate_for(paths, conn, ts, at)
        residual = audit_residual(paths, conn)
        with write_tx(conn):
            conn.execute(
                "INSERT INTO lifecycle_restores(source_digest, tombstones_replayed, residual, at)"
                " VALUES (?,?,?,?)",
                (source_digest, len(tombs), len(residual), at),
            )
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()
    return RestoreResult(source_digest, len(tombs), tuple(residual), tuple(actions))
