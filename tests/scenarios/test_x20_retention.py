"""X20 (Q02-S5): TTL deletion follows the derived copies, records what it deleted and which evaluations
it invalidated, and a restored backup does not bring deleted data back.

The project is a synthetic anomaly fixture (structure checks only). Ledger rows are written with the
columns S02 and F01 define; the snapshot is a Parquet file whose `prediction_id` column names its
source predictions, bound to a real frozen candidate's training manifest digest (so that the
invalidation of the candidate and its real evaluation report is exercised, not simulated). Every
deleted record carries a marker string; the assertions look for the marker's bytes in the raw files
(ledger and WAL, the export, the backups, the DVC cache and the MLflow artifacts), with a marker of a
young record as the control that the search finds what is there.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from mlops_factory.canonical import digest_bytes, digest_file
from mlops_factory.cases.anomaly_demo.candidate import freeze_candidate
from mlops_factory.control.db import backup as db_backup
from mlops_factory.evaluation import acceptance
from mlops_factory.interfaces.evaluation import report_path
from mlops_factory.lifecycle import purge, tombstones
from mlops_factory.lifecycle.copies import fingerprint_bytes
from mlops_factory.lifecycle.policy import RetentionPolicy, payload_dir
from mlops_factory.lineage.freeze import load_candidate
from mlops_factory.paths import FactoryPaths
from mlops_factory.testing import anomaly_demo as anomaly_project

NOW = datetime(2026, 11, 19, 12, 0, tzinfo=UTC)
OLD = NOW - timedelta(days=31)
YOUNG = NOW - timedelta(days=29)
POLICY = RetentionPolicy(event_days=30, payload_days=7)
CASE = "anomaly_demo"


def pid(n: int, idx: int = 0) -> str:
    return f"pa-{n:032x}.{idx}"


@dataclass(frozen=True)
class Template:
    root: Path
    candidate: str
    report: str
    manifest: str  # the candidate's training manifest digest


@dataclass
class Project:
    root: Path
    paths: FactoryPaths
    candidate: str
    report: str
    manifest: str
    marker_old: str
    marker_young: str


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> Template:
    root = anomaly_project.make_project(tmp_path_factory.mktemp("x20"))
    anomaly_project.stage_inputs(root)
    store = anomaly_project.local_store(root)
    anomaly_project.train(root, store)
    cand = freeze_candidate(
        root, "iforest", store, request_id="req-freeze", budget_reservation_id="res-freeze"
    )
    paths = FactoryPaths(root)
    result = acceptance.run_acceptance(paths, cand.digest, request_id="req-x20")
    return Template(root, cand.digest, result.report_digest, load_candidate(paths, cand.digest).data_manifest)


def _stamp(t: datetime) -> str:
    return t.isoformat().replace("+00:00", "Z")


def insert(conn: sqlite3.Connection, table: str, row: dict[str, Any]) -> None:
    cols = ", ".join(row)
    marks = ", ".join("?" for _ in row)
    conn.execute(f"INSERT INTO {table}({cols}) VALUES ({marks})", tuple(row.values()))


def insert_request(
    conn: sqlite3.Connection, key: str, when: datetime, ids: list[str], marker: str, *, state: str = "ok"
) -> str:
    """A `prediction_requests` row and one `prediction_events` row per id, as S02 records them."""
    attempt_id = f"att-{uuid.uuid4().hex[:16]}"
    insert(
        conn,
        "prediction_requests",
        {
            "idempotency_key": key,
            "input_digest": "hmac:" + marker,
            "n_records": max(len(ids), 1),
            "case_id": CASE,
            "release_id": "rel-1",
            "candidate": "sha256:" + "a" * 64,
            "bundle": None,
            "model_name": "m",
            "model_version": 1,
            "artifact_digest": "sha256:" + "b" * 64,
            "route_generation": 0,
            "assignment_json": "{}",
            "state": state,
            "attempt_id": attempt_id,
            "request_id": "req-" + key,
            "owner_token": "tok",
            "owner_pid": 1,
            "owner_create_time": 0.0,
            "lease_expires_at": 0.0,
            "reserved_at": _stamp(when),
            "created_at": _stamp(when),
            "updated_at": _stamp(when),
            "touched_epoch": when.timestamp(),
            "completed_at": _stamp(when) if state == "ok" else None,
            "response_body": json.dumps({"marker": marker}).encode() if state == "ok" else None,
        },
    )
    for i, p in enumerate(ids):
        insert(
            conn,
            "prediction_events",
            {
                "prediction_id": p,
                "idempotency_key": key,
                "attempt": 1,
                "record_index": i,
                "status": "ok",
                "event_json": json.dumps({"prediction_id": p, "feature_summary": {"note": marker}}),
                "recorded_at": _stamp(when),
            },
        )
    return attempt_id


def insert_feedback(conn: sqlite3.Connection, prediction_id: str, when: datetime, marker: str) -> None:
    """One label version and the input binding of the prediction, as F01 records them."""
    insert(
        conn,
        "feedback_events",
        {
            "feedback_id": f"fb-{uuid.uuid4().hex[:16]}",
            "prediction_id": prediction_id,
            "prediction_kind": "online",
            "case_id": CASE,
            "release_id": "rel-1",
            "candidate": "sha256:" + "a" * 64,
            "prediction_at": _stamp(when),
            "prediction_epoch": when.timestamp(),
            "version": 1,
            "corrects": None,
            "source": "human",
            "label_json": json.dumps({"label": marker}),
            "unobserved_reason": None,
            "observed_at": _stamp(when),
            "observed_epoch": when.timestamp(),
            "recorded_at": _stamp(when),
            "recorded_epoch": when.timestamp(),
            "maturity": "mature",
            "input_expired": 0,
            "actor_id": "reviewer",
            "actor_role": "data_owner",
            "channel": "api",
            "content_digest": "sha256:" + "c" * 64,
            "event_digest": "sha256:" + "d" * 64,
            "event_json": json.dumps({"label": marker}),
        },
    )
    insert(
        conn,
        "feedback_inputs",
        {
            "prediction_id": prediction_id,
            "case_id": CASE,
            "split": "train",
            "row_id": "row-" + prediction_id[-6:],
            "split_manifest": "sha256:" + "e" * 64,
            "record_digest": "hmac:" + marker,
            "bound_by": "replay",
            "bound_at": _stamp(when),
        },
    )


def insert_snapshot(conn: sqlite3.Connection, digest: str, rel: str, file_digest: str, rows: int) -> None:
    insert(
        conn,
        "feedback_snapshots",
        {
            "snapshot": digest,
            "case_id": CASE,
            "as_of": _stamp(NOW),
            "file_path": rel,
            "file_digest": file_digest,
            "n_rows": rows,
            "approved": 1,
            "policy_json": "{}",
            "cohorts_json": "[]",
            "created_at": _stamp(NOW),
        },
    )


def write(path: Path, data: bytes, when: datetime | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    if when is not None:
        os.utime(path, (when.timestamp(), when.timestamp()))
    return path


def raw_hits(root: Path, needle: bytes) -> list[str]:
    hits = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.is_symlink():
            try:
                if needle in p.read_bytes():
                    hits.append(p.relative_to(root).as_posix())
            except OSError:
                continue
    return hits


@pytest.fixture()
def project(template: Template, tmp_path: Path) -> Project:
    root = tmp_path / "proj"
    shutil.copytree(template.root, root, symlinks=True)
    paths = FactoryPaths(root).ensure()
    marker_old, marker_young = "q02-old-" + uuid.uuid4().hex, "q02-young-" + uuid.uuid4().hex
    conn = purge.open_ledger(paths)
    try:
        # two expired requests (31 days), one young (29 days), one still reserved (never touched)
        insert_request(conn, "key-old-1", OLD, [pid(1, 0), pid(1, 1)], marker_old)
        insert_request(conn, "key-old-2", OLD, [pid(2)], marker_old)
        insert_request(conn, "key-young", YOUNG, [pid(3)], marker_young)
        insert_request(conn, "key-reserved", OLD, [], marker_young, state="reserved")
        # feedback: one thread expired, one young
        insert_feedback(conn, pid(1, 0), OLD, marker_old)
        insert_feedback(conn, pid(3), YOUNG, marker_young)
        # the snapshot derived from the expired predictions is bound to the candidate's training manifest
        frame = pd.DataFrame({"prediction_id": [pid(1, 0), pid(3)], "label": [marker_old, marker_young]})
        snap = paths.factory / "data" / "feedback-snapshots" / CASE / "snap-expired.parquet"
        snap.parent.mkdir(parents=True)
        frame.to_parquet(snap, index=False)
        insert_snapshot(
            conn, template.manifest, snap.relative_to(paths.factory).as_posix(), digest_file(snap), 2
        )
        young_snap = snap.with_name("snap-young.parquet")
        pd.DataFrame({"prediction_id": [pid(3)], "label": [marker_young]}).to_parquet(young_snap, index=False)
        insert_snapshot(
            conn,
            "sha256:" + "9" * 64,
            young_snap.relative_to(paths.factory).as_posix(),
            digest_file(young_snap),
            1,
        )
    finally:
        conn.close()
    return Project(
        root, paths, template.candidate, template.report, template.manifest, marker_old, marker_young
    )


def export_line(prediction_id: str, marker: str) -> bytes:
    return json.dumps({"prediction_id": prediction_id, "feature_summary": {"note": marker}}).encode()


def count(paths: FactoryPaths, sql: str, *args: Any, db: Path | None = None) -> int:
    conn = sqlite3.connect(db or paths.control_db)
    try:
        return int(conn.execute(sql, args).fetchone()[0])
    finally:
        conn.close()


def test_ttl_follows_derived_copies_and_a_restored_backup_does_not_bring_data_back(
    project: Project, tmp_path: Path
) -> None:
    paths, root = project.paths, project.root
    old, young = project.marker_old.encode(), project.marker_young.encode()

    # derived copies of the expired data, and of data that must stay
    exports = paths.events / "predictions"
    export = write(
        exports / "000000000000-000000000004.jsonl",
        b"\n".join([export_line(pid(1, 0), project.marker_old), export_line(pid(3), project.marker_young)])
        + b"\n",
    )
    export_before = export.read_bytes()
    snap = paths.factory / "data" / "feedback-snapshots" / CASE / "snap-expired.parquet"
    snap_bytes = snap.read_bytes()
    snap_fp = fingerprint_bytes(snap_bytes)
    dvc_copy = write(paths.dvc_cache / "files" / "md5" / snap_fp.md5[:2] / snap_fp.md5[2:], snap_bytes)
    mlflow_copy = write(
        paths.mlflow / "artifacts" / "1" / "run-1" / "artifacts" / "snapshot.parquet", snap_bytes
    )
    mlflow_export_copy = write(
        paths.mlflow / "artifacts" / "1" / "run-1" / "artifacts" / "events.jsonl", export_before
    )
    unrelated = write(
        paths.mlflow / "artifacts" / "1" / "run-1" / "artifacts" / "metrics.json", b'{"ap": 0.5}'
    )
    same_size_other = write(
        paths.mlflow / "artifacts" / "1" / "run-2" / "other.parquet", b"x" * len(snap_bytes)
    )
    young_snap = snap.with_name("snap-young.parquet")
    payloads = payload_dir(paths)
    payload_old = write(payloads / "replay-old.json", old + b" input payload", NOW - timedelta(days=8))
    payload_young = write(payloads / "replay-young.json", young + b" input payload", NOW - timedelta(days=6))
    payload_old_bytes = payload_old.read_bytes()
    dvc_payload = write(
        paths.dvc_cache
        / "files"
        / "md5"
        / fingerprint_bytes(payload_old_bytes).md5[:2]
        / fingerprint_bytes(payload_old_bytes).md5[2:],
        payload_old_bytes,
    )

    # a backup in the project (taken before the TTL run) and one outside it (an operator's copy)
    conn = purge.open_ledger(paths)
    try:
        in_project = db_backup(conn, paths.backups / "control-20261118T000000Z.sqlite")
        external = db_backup(conn, tmp_path / "external-backup.sqlite")
    finally:
        conn.close()
    report_file = report_path(paths, project.report)
    evidence_before = digest_file(report_file)
    assert raw_hits(root, old), "control: the search finds the marker where it is"
    assert count(paths, "SELECT COUNT(*) FROM prediction_events") == 4

    result = purge.run_ttl(paths, now=NOW, policy=POLICY)

    # ledger: expired rows are gone, young ones and the unfinished reservation stay
    keys = {
        r
        for (r,) in sqlite3.connect(paths.control_db).execute(
            "SELECT idempotency_key FROM prediction_requests"
        )
    }
    assert keys == {"key-young", "key-reserved"}
    assert (
        count(
            paths,
            "SELECT COUNT(*) FROM prediction_events WHERE prediction_id IN (?,?,?)",
            pid(1, 0),
            pid(1, 1),
            pid(2),
        )
        == 0
    )
    assert count(paths, "SELECT COUNT(*) FROM prediction_events WHERE prediction_id=?", pid(3)) == 1
    assert count(paths, "SELECT COUNT(*) FROM feedback_events WHERE prediction_id=?", pid(1, 0)) == 0
    assert count(paths, "SELECT COUNT(*) FROM feedback_inputs WHERE prediction_id=?", pid(1, 0)) == 0
    assert count(paths, "SELECT COUNT(*) FROM feedback_events WHERE prediction_id=?", pid(3)) == 1
    # derived copies: the export keeps only the young event, the expired snapshot and every copy are gone
    assert export.read_bytes() == export_line(pid(3), project.marker_young) + b"\n"
    assert not snap.exists() and not dvc_copy.exists() and not mlflow_copy.exists()
    assert not mlflow_export_copy.exists(), "the copy of the export's old bytes is deleted too"
    assert young_snap.exists() and unrelated.exists() and same_size_other.exists()
    assert not payload_old.exists() and not dvc_payload.exists()
    assert payload_young.exists()
    # no byte of any expired record remains in the ledger, its WAL, the export, the backup or the caches
    leftovers = [h for h in raw_hits(root, old) if not h.startswith("data/feedback-snapshots")]
    assert leftovers == []
    assert raw_hits(root, young), "control: the young marker is still found"
    assert not any(old in p.read_bytes() for p in (in_project,)), "the in-project backup was scrubbed"
    assert count(paths, "SELECT COUNT(*) FROM prediction_events", db=in_project) == 1  # only the young event
    # the record of what was deleted
    kinds = {(a.asset_kind, a.action) for a in result.actions}
    assert {
        ("ledger_rows", "rows_deleted"),
        ("event_export", "rewritten"),
        ("derived_parquet", "deleted"),
        ("dvc_cache", "deleted"),
        ("mlflow_artifact", "deleted"),
        ("backup", "scrubbed"),
        ("input_payload", "deleted"),
    } <= kinds
    assert count(paths, "SELECT COUNT(*) FROM lifecycle_deletions WHERE asset_kind='backup'") == 1
    row = (
        sqlite3.connect(paths.control_db)
        .execute(
            "SELECT digest_before, digest_after, rows_affected FROM lifecycle_deletions"
            " WHERE asset_kind='event_export'"
        )
        .fetchone()
    )
    assert row == (digest_bytes(export_before), digest_bytes(export.read_bytes()), 1)
    log = tombstones.read_log(paths)
    assert (
        len(log) == count(paths, "SELECT COUNT(*) FROM lifecycle_tombstones") == len(result.tombstones) == 5
    )
    assert {t.kind for t in log} == {"request", "prediction", "file"}
    assert pid(1, 0) in json.dumps([t.detail for t in log])  # ids are kept so that a restore can find rows
    # the evaluation of a candidate trained on the deleted snapshot is invalidated, and not edited
    assert ("candidate", project.candidate) in result.invalidations
    assert ("evaluation", project.report) in result.invalidations
    assert purge.invalidations(paths, "evaluation", project.report)[0]["reason"].startswith("training data")
    assert purge.invalidations(paths, "candidate", project.manifest) == []
    assert load_candidate(paths, project.candidate).data_manifest == project.manifest  # evidence intact
    assert digest_file(report_file) == evidence_before
    assert purge.audit_residual(paths) == []
    # a second run finds nothing new
    again = purge.run_ttl(paths, now=NOW, policy=POLICY)
    assert again.tombstones == () and again.actions == () and again.invalidations == ()
    # the feedback tables still refuse a delete that has no tombstone
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn = purge.open_ledger(paths)
        try:
            conn.execute("DELETE FROM feedback_events WHERE prediction_id=?", (pid(3),))
        finally:
            conn.close()

    # ---- the backup taken before the TTL run holds the deleted data (control), restoring it replays the log
    ext = sqlite3.connect(external)
    assert (
        ext.execute("SELECT COUNT(*) FROM prediction_events WHERE prediction_id=?", (pid(1, 0),)).fetchone()[
            0
        ]
        == 1
    )
    ext.close()
    stale = tmp_path / "stale-copy.sqlite"
    shutil.copy(external, stale)
    # a file copy of the expired data comes back with the backup of the files (an operator restores it)
    write(snap, snap_bytes)
    write(dvc_copy, snap_bytes)
    write(payloads / "replay-old.json", payload_old_bytes, NOW - timedelta(days=8))
    # a payload regenerated at the same path with other content is not the deleted subject
    regenerated = write(payloads / "replay-regen.json", b"regenerated input", NOW - timedelta(days=1))
    before_log = log_path_bytes(paths)
    restored = purge.restore_control_db(paths, external)
    assert restored.clean and restored.residual == ()
    assert restored.replayed == len(log)
    assert (
        count(
            paths,
            "SELECT COUNT(*) FROM prediction_events WHERE prediction_id IN (?,?,?)",
            pid(1, 0),
            pid(1, 1),
            pid(2),
        )
        == 0
    )
    assert count(paths, "SELECT COUNT(*) FROM prediction_events WHERE prediction_id=?", pid(3)) == 1
    assert count(paths, "SELECT COUNT(*) FROM feedback_events WHERE prediction_id=?", pid(1, 0)) == 0
    assert count(paths, "SELECT COUNT(*) FROM lifecycle_tombstones") == len(log)
    assert count(paths, "SELECT COUNT(*) FROM lifecycle_restores WHERE residual=0") == 1
    assert purge.audit_residual(paths) == []
    assert not snap.exists() and not dvc_copy.exists() and not payload_old.exists()
    assert regenerated.exists() and payload_young.exists()
    assert log_path_bytes(paths) == before_log, "a restore never rewrites the tombstone log"
    pre = next(paths.backups.glob("pre-restore-*.sqlite"))
    assert (
        count(paths, "SELECT COUNT(*) FROM prediction_events WHERE prediction_id=?", pid(1, 0), db=pre) == 0
    )
    assert old not in pre.read_bytes()
    assert [h for h in raw_hits(root, old) if not h.startswith("data/feedback-snapshots")] == []
    assert purge.invalidations(paths, "evaluation", project.report), "the invalidation survives the restore"

    # ---- a damaged tombstone log stops the restore before anything is replaced
    lp = tombstones.log_path(paths)
    lines = lp.read_bytes().splitlines(keepends=True)
    lp.write_bytes(b"".join(lines[1:]))  # the first line is gone: the chain no longer starts at the genesis
    digest_before = digest_file(paths.control_db)
    with pytest.raises(tombstones.TombstoneLogBroken):
        purge.restore_control_db(paths, stale)
    assert digest_file(paths.control_db) == digest_before
    assert not paths.control_db.with_name("control.sqlite.restoring").exists()


def log_path_bytes(paths: FactoryPaths) -> bytes:
    return tombstones.log_path(paths).read_bytes()


def test_ttl_edges_reserved_records_and_paths(project: Project) -> None:
    """Unfinished reservations are never deleted; a tombstone cannot point outside .factory/; the
    policy refuses a period below a day; a file regenerated after its tombstone is not deleted."""
    paths = project.paths
    with pytest.raises(ValueError):
        RetentionPolicy(event_days=0)
    purge.run_ttl(paths, now=NOW + timedelta(days=100), policy=POLICY)
    assert count(paths, "SELECT COUNT(*) FROM prediction_requests WHERE state='reserved'") == 1
    with pytest.raises(ValueError, match="leaves"):
        purge.apply_file(
            paths,
            tombstones.Tombstone(
                "ts-x",
                "file",
                "x",
                "r",
                "t",
                "t",
                "a",
                {"path": "../../etc/passwd", "sha256": "0" * 64, "md5": "0" * 32, "size": 1},
                tombstones.GENESIS,
                "sha256:" + "0" * 64,
            ),
        )


def test_lifecycle_command_line_reports_counts_and_the_audit_exit_code(
    project: Project, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`python -m mlops_factory.lifecycle`: ttl prints counts only (no ids, no content), audit exits 1
    while a tombstoned subject is still reachable, restore exits 0 when the replay left nothing."""
    from mlops_factory.lifecycle.__main__ import main

    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(project.root))
    conn = purge.open_ledger(project.paths)
    try:
        before = db_backup(conn, tmp_path / "before.sqlite")
    finally:
        conn.close()
    assert main(["audit"]) == 0
    capsys.readouterr()
    # a one-day period makes every row of the project expire against the real clock
    assert main(["ttl", "--event-days", "1"]) == 0
    out = capsys.readouterr().out
    facts = json.loads(out)
    assert facts["tombstones"] >= 4 and "pa-" not in out and project.marker_old not in out
    assert main(["audit"]) == 0
    capsys.readouterr()
    # an old ledger put back by hand (a plain file copy, no replay) brings the deleted rows back: the
    # audit exits 1 naming the tombstones; the restore command replays the log and heals it
    for suffix in ("", "-wal", "-shm"):
        Path(str(project.paths.control_db) + suffix).unlink(missing_ok=True)
    shutil.copy(before, project.paths.control_db)
    assert main(["audit"]) == 1
    audit = json.loads(capsys.readouterr().out)["residual"]
    assert audit and all("ledger rows present" in p for p in audit)
    assert main(["restore", str(before)]) == 0
    assert json.loads(capsys.readouterr().out)["residual"] == []
    assert main(["audit"]) == 0
    capsys.readouterr()
    assert main(["restore", str(tmp_path / "missing.sqlite")]) == 2
