"""W01: the control ledger keeps state and audit consistent under concurrency and restarts."""

from __future__ import annotations

import multiprocessing as mp
import sqlite3
from pathlib import Path

import pytest

from mlops_factory.control.db import MigrationError, connect, migrate
from mlops_factory.control.ledger import (
    IdempotencyConflict,
    IllegalTransition,
    LateResultRejected,
    Ledger,
    StaleVersion,
)
from mlops_factory.testing.workers import cas_reserve, submit_job

PAYLOAD = {"case": "anomaly_demo", "model": "iforest", "seed": 0}


@pytest.fixture
def ledger(tmp_path: Path) -> Ledger:
    led = Ledger(tmp_path / "control.sqlite")
    yield led  # type: ignore[misc]
    led.close()


def test_concurrent_submissions_create_one_job(tmp_path: Path) -> None:
    path = str(tmp_path / "c.sqlite")
    Ledger(Path(path)).close()
    with mp.get_context("spawn").Pool(6) as pool:
        ids = pool.map(submit_job, [(path, "trial-1", PAYLOAD)] * 12)
    assert len(set(ids)) == 1
    with Ledger(Path(path)) as led:
        assert len(led.jobs()) == 1
        assert [e["kind"] for e in led.events(ids[0])] == ["created"]


def test_same_key_different_payload_is_conflict(ledger: Ledger) -> None:
    ledger.submit_job("train", "k", PAYLOAD, actor="agent")
    again, created = ledger.submit_job("train", "k", dict(PAYLOAD), actor="agent")
    assert not created
    with pytest.raises(IdempotencyConflict):
        ledger.submit_job("train", "k", {**PAYLOAD, "seed": 1}, actor="agent")
    # the same key under another operation is independent
    other, created2 = ledger.submit_job("evaluate", "k", PAYLOAD, actor="agent")
    assert created2 and other.job_id != again.job_id


def test_compare_and_swap_has_one_winner(tmp_path: Path) -> None:
    path = tmp_path / "cas.sqlite"
    with Ledger(path) as led:
        job, _ = led.submit_job("train", "k", PAYLOAD, actor="agent")
    with mp.get_context("spawn").Pool(4) as pool:
        results = pool.map(cas_reserve, [(str(path), job.job_id, job.version)] * 8)
    assert results.count("won") == 1 and results.count("stale") == 7
    with Ledger(path) as led:
        assert led.get_job(job.job_id).state == "reserved"


def test_illegal_transitions_rejected(ledger: Ledger) -> None:
    job, _ = ledger.submit_job("train", "k", PAYLOAD, actor="agent")
    with pytest.raises(IllegalTransition):
        ledger.transition(job.job_id, "succeeded", expected_version=job.version, actor="agent")
    assert ledger.get_job(job.job_id).state == "planned"


def test_late_success_after_cancel_is_rejected_and_audited(ledger: Ledger) -> None:
    job, _ = ledger.submit_job("train", "k", PAYLOAD, actor="agent")
    j = ledger.transition(job.job_id, "reserved", expected_version=0, actor="controller")
    j = ledger.transition(job.job_id, "running", expected_version=j.version, actor="executor", pid=123)
    ledger.request_cancel(job.job_id, actor="operator", reason="stop")
    j = ledger.get_job(job.job_id)
    assert j.cancel_requested and j.state == "running"
    j = ledger.transition(
        job.job_id, "cancelled", expected_version=j.version, actor="executor", failure_class="cancelled"
    )
    with pytest.raises(LateResultRejected):
        ledger.transition(job.job_id, "succeeded", expected_version=j.version, actor="executor")
    assert ledger.get_job(job.job_id).state == "cancelled"
    kinds = [e["kind"] for e in ledger.events(job.job_id)]
    assert kinds[-1] == "late_result_rejected"


def test_cancel_of_planned_job_is_immediate(ledger: Ledger) -> None:
    job, _ = ledger.submit_job("train", "k", PAYLOAD, actor="agent")
    assert ledger.request_cancel(job.job_id, actor="operator", reason="no longer needed").state == "cancelled"


def test_state_and_audit_never_diverge(ledger: Ledger, monkeypatch: pytest.MonkeyPatch) -> None:
    job, _ = ledger.submit_job("train", "k", PAYLOAD, actor="agent")
    n_events = len(ledger.events())

    def boom(*a: object, **k: object) -> int:
        raise RuntimeError("crash between state update and audit insert")

    monkeypatch.setattr(ledger, "_append_event", boom)
    with pytest.raises(RuntimeError):
        ledger.transition(job.job_id, "reserved", expected_version=0, actor="controller")
    monkeypatch.undo()
    assert ledger.get_job(job.job_id).state == "planned"  # rolled back together
    assert len(ledger.events()) == n_events


def test_restart_keeps_state_and_migrations_are_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "r.sqlite"
    with Ledger(path) as led:
        job, _ = led.submit_job("train", "k", PAYLOAD, actor="agent")
        led.transition(job.job_id, "reserved", expected_version=0, actor="controller")
    with Ledger(path) as led2:  # "DB restart"
        assert led2.get_job(job.job_id).state == "reserved"
        assert migrate(led2.conn) == []
        assert led2.verify_chain() == []


def test_changed_migration_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "m.sqlite"
    Ledger(path).close()
    conn = connect(path)
    conn.execute("UPDATE schema_migrations SET checksum='tampered'")
    with pytest.raises(MigrationError):
        migrate(conn)


def test_events_are_append_only_and_chain_detects_bypass(ledger: Ledger) -> None:
    job, _ = ledger.submit_job("train", "k", PAYLOAD, actor="agent")
    ledger.transition(job.job_id, "reserved", expected_version=0, actor="controller")
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        ledger.conn.execute("UPDATE events SET actor='someone-else'")
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        ledger.conn.execute("DELETE FROM events")
    # a same-user edit that drops the trigger is not prevented (no WORM), but it is detected
    ledger.conn.execute("DROP TRIGGER events_no_update")
    ledger.conn.execute("UPDATE events SET actor='forged' WHERE seq=1")
    assert ledger.verify_chain() == [1]


def test_request_state_is_separate_from_job_state(ledger: Ledger) -> None:
    ledger.create_request("req-1", "anomaly_demo", actor="operator")
    v = ledger.transition_request(
        "req-1", "Exploring", expected_version=0, actor="controller", reason="budget"
    )
    with pytest.raises(IllegalTransition):
        ledger.transition_request(
            "req-1", "Deploying", expected_version=v, actor="agent", reason="skip ahead"
        )
    with pytest.raises(StaleVersion):
        ledger.transition_request("req-1", "Frozen", expected_version=0, actor="agent", reason="stale")
    v = ledger.transition_request(
        "req-1", "Stopped", expected_version=v, actor="operator", reason="kill switch"
    )
    assert ledger.request_state("req-1") == ("Stopped", v)
    assert ledger.jobs() == []


def test_trial_spec_is_immutable(ledger: Ledger) -> None:
    assert ledger.put_trial("t1", "req-1", "anomaly_demo", {"seed": 0}, actor="agent")
    assert not ledger.put_trial("t1", "req-1", "anomaly_demo", {"seed": 0}, actor="agent")
    with pytest.raises(IdempotencyConflict):
        ledger.put_trial("t1", "req-1", "anomaly_demo", {"seed": 1}, actor="agent")


_MIGRATE_RACER = """
import sys, time
from pathlib import Path
from mlops_factory.control.db import connect, migrate
db, start = Path(sys.argv[1]), Path(sys.argv[2])
while not start.exists():
    time.sleep(0.001)
conn = connect(db)
try:
    migrate(conn)
finally:
    conn.close()
"""


def test_concurrent_migrations_of_a_fresh_ledger_succeed(tmp_path: Path) -> None:
    """W01-R1 (found by S02): migrate() read the applied versions before BEGIN IMMEDIATE, so a second
    process opening a fresh ledger at the same time re-applied 0001 ('table jobs already exists')."""
    import subprocess
    import sys

    from mlops_factory.control.db import _migrations, connect

    db, start = tmp_path / "control.sqlite", tmp_path / "start"
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _MIGRATE_RACER, str(db), str(start)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(8)
    ]
    start.write_text("go")
    results = [(p.wait(120), p.stderr.read() if p.stderr else "") for p in procs]
    assert all(code == 0 for code, _err in results), [err[-500:] for code, err in results if code]
    conn = connect(db)
    try:
        applied = [
            r["version"] for r in conn.execute("SELECT version FROM schema_migrations ORDER BY version")
        ]
    finally:
        conn.close()
    assert applied == [v for v, _n, _s in _migrations()]  # each applied exactly once
