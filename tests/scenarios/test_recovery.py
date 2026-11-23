"""W04 / X01–X03, X17: crash at each boundary, restart, and converge to one logical result."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from mlops_factory.control.budget import Budget
from mlops_factory.control.db import backup
from mlops_factory.control.dispatch import Controller, LeaseHeld
from mlops_factory.control.executor import Executor, proc_operations
from mlops_factory.control.ledger import Ledger
from mlops_factory.paths import FactoryPaths


def _run(
    root: Path, mode: str, crash: str | None = None, child_crash: str | None = None, seconds: float = 1.0
) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("FACTORY_CRASH")}
    if crash:
        env["FACTORY_CRASH_AT"] = crash
    if child_crash:
        env["FACTORY_CRASH_AT_CHILD"] = child_crash
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "mlops_factory.testing.run_dispatcher",
            str(root),
            mode,
            "--seconds",
            str(seconds),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def _state(root: Path) -> dict[str, object]:
    paths = FactoryPaths(root)
    with Ledger(paths.control_db) as led:
        jobs = led.jobs()
        assert len(jobs) == 1, "exactly one logical job"
        job = jobs[0]
        b = Budget(led)
        charges = led.conn.execute("SELECT COUNT(*) AS n FROM charges").fetchone()["n"]
        reservations = led.conn.execute("SELECT COUNT(*) AS n FROM reservations").fetchone()["n"]
        used, _ = b.usage("request:r1")
        starts_file = paths.jobs / job.job_id / "starts.log"
        starts = len(starts_file.read_text().splitlines()) if starts_file.exists() else 0
        return {
            "state": job.state,
            "charges": charges,
            "reservations": reservations,
            "trials": used.get("trials"),
            "starts": starts,
            "res_state": b.state(job.reservation_id) if job.reservation_id else None,
            "chain_ok": led.verify_chain() == [],
            "job_id": job.job_id,
        }


def _wait_quiet(root: Path) -> None:
    """Wait until no orphaned child of this test root is alive."""
    deadline = time.time() + 30
    while time.time() < deadline:
        alive = [
            p
            for p in psutil.process_iter(["cmdline"])
            if str(root) in " ".join(p.info["cmdline"] or [])
            and "mlops_factory.testing.procs" in " ".join(p.info["cmdline"] or [])
        ]
        if not alive:
            return
        time.sleep(0.2)


@pytest.mark.parametrize("point", ["after_reserve", "after_token"])
def test_crash_before_the_child_starts(tmp_path: Path, point: str) -> None:
    """X01: budget reserved (and token written) but no child yet: recovery spawns exactly once."""
    first = _run(tmp_path, "submit", crash=point)
    assert first.returncode == 137
    mid = _state(tmp_path)
    assert mid["state"] == "reserved" and mid["res_state"] == "reserved" and mid["starts"] == 0
    rec = _run(tmp_path, "recover")
    assert rec.returncode == 0, rec.stderr
    end = _state(tmp_path)
    assert end["state"] == "succeeded" and end["starts"] == 1
    assert end["reservations"] == 1 and end["charges"] == 1 and end["trials"] == 1 and end["chain_ok"]


def test_crash_right_after_spawn_adopts_instead_of_rerunning(tmp_path: Path) -> None:
    """X02: the child runs but the DB never learned its pid: match by token, adopt, no duplicate."""
    first = _run(tmp_path, "submit", crash="after_spawn", seconds=2.0)
    assert first.returncode == 137
    assert _state(tmp_path)["state"] == "reserved"
    rec = _run(tmp_path, "recover")
    assert rec.returncode == 0, rec.stderr
    assert "adopted" in rec.stdout
    end = _state(tmp_path)
    assert end["state"] == "succeeded" and end["starts"] == 1 and end["charges"] == 1


def test_crash_after_artifact_before_db_completion(tmp_path: Path) -> None:
    """X03: outputs and manifest are final, the supervisor died: verify digests and complete."""
    first = _run(tmp_path, "submit", child_crash="after_result")
    assert first.returncode != 0
    _wait_quiet(tmp_path)
    assert _state(tmp_path)["state"] == "running"
    rec = _run(tmp_path, "recover")
    assert rec.returncode == 0, rec.stderr
    end = _state(tmp_path)
    assert end["state"] == "succeeded" and end["starts"] == 1 and end["charges"] == 1


def test_partial_output_is_never_adopted(tmp_path: Path) -> None:
    """X03 (negative): a corrupted artifact makes the job `lost`, quarantined, not re-run."""
    first = _run(tmp_path, "submit", child_crash="after_result")
    assert first.returncode != 0
    _wait_quiet(tmp_path)
    st = _state(tmp_path)
    out = FactoryPaths(tmp_path).jobs / str(st["job_id"]) / "out"
    (out / "model.bin").write_bytes(b"tampered")  # one changed byte range: digest no longer matches
    rec = _run(tmp_path, "recover")
    end = _state(tmp_path)
    assert end["state"] == "lost" and end["starts"] == 1
    assert (FactoryPaths(tmp_path).quarantine / str(st["job_id"]) / "QUARANTINE.json").exists()
    assert "lost" in rec.stdout


def test_crash_after_finish_settles_once(tmp_path: Path) -> None:
    first = _run(tmp_path, "submit", crash="after_finish")
    assert first.returncode == 137
    mid = _state(tmp_path)
    assert mid["state"] == "succeeded" and mid["res_state"] == "reserved"
    _run(tmp_path, "recover")
    _run(tmp_path, "recover")  # a second recovery changes nothing
    end = _state(tmp_path)
    assert end["res_state"] == "committed" and end["charges"] == 1 and end["starts"] == 1


def test_reused_pid_after_reboot_is_not_ours(tmp_path: Path) -> None:
    """X17: after an OS restart the recorded pid may belong to another process: never signal it."""
    paths = FactoryPaths(tmp_path).ensure()
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        with Ledger(paths.control_db) as led:
            b = Budget(led)
            b.set_limits("request:r1", {"trials": 5, "wall_seconds": 1000}, source="test")
            ctl = Controller(led, b, Executor(led, paths, proc_operations()))
            job = ctl.submit(
                "testing.work",
                "t",
                {"positional": ["work"]},
                scopes=["request:r1"],
                amounts={"trials": 1},
                actor="agent",
            )
            j = led.update_fields(
                job.job_id, expected_version=job.version, actor="test", job_token="tok-before-reboot"
            )
            led.transition(
                job.job_id,
                "running",
                expected_version=j.version,
                actor="test",
                pid=other.pid,
                pid_create_time=psutil.Process(other.pid).create_time() - 3600,
            )  # different process
            rep = ctl.reconcile()
            assert led.get_job(job.job_id).state == "lost"
            assert (f"{job.job_id}", "lost") in rep.actions
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()


def test_single_dispatcher_lease(tmp_path: Path) -> None:
    paths = FactoryPaths(tmp_path).ensure()
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import sys, time; from pathlib import Path\n"
                "from mlops_factory.control.ledger import Ledger\n"
                "from mlops_factory.control.budget import Budget\n"
                "from mlops_factory.control.executor import Executor\n"
                "from mlops_factory.control.dispatch import Controller\n"
                "from mlops_factory.paths import FactoryPaths\n"
                f"p = FactoryPaths(Path({str(tmp_path)!r})); led = Ledger(p.control_db)\n"
                "c = Controller(led, Budget(led), Executor(led, p, {}))\n"
                "c.acquire_lease(); print('HELD', flush=True)\n"
                "time.sleep(60)"
            ),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "HELD"
        with Ledger(paths.control_db) as led:
            ctl = Controller(led, Budget(led), Executor(led, paths, {}))
            with pytest.raises(LeaseHeld):
                ctl.acquire_lease()
            holder.kill()
            holder.wait()
            ctl.acquire_lease()  # the holder died: its lease is not honoured
    finally:
        if holder.poll() is None:
            holder.kill()


def test_backup_and_restore(tmp_path: Path) -> None:
    paths = FactoryPaths(tmp_path).ensure()
    with Ledger(paths.control_db) as led:
        job, _ = led.submit_job("train", "k", {"seed": 0}, actor="agent")
        dest = backup(led.conn, paths.backups / "control-test.sqlite")
        led.transition(job.job_id, "reserved", expected_version=0, actor="controller")  # after the backup
    # restore = stop everything, replace the DB (and its WAL), reopen, reconcile
    for suffix in ("", "-wal", "-shm"):
        Path(str(paths.control_db) + suffix).unlink(missing_ok=True)
    paths.control_db.write_bytes(dest.read_bytes())
    with Ledger(paths.control_db) as led2:
        assert led2.get_job(job.job_id).state == "planned"
        assert led2.verify_chain() == []
