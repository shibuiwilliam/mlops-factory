"""W02: the executor bounds, stops and classifies child processes it owns, and only those."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from mlops_factory.control.executor import EXIT_DEVICE_ERROR, Executor, Limits, is_owned, proc_operations
from mlops_factory.control.ledger import Ledger
from mlops_factory.paths import FactoryPaths

FAST = Limits(wall_seconds=60, grace_seconds=1.0, poll_seconds=0.1)


@pytest.fixture
def env(tmp_path: Path) -> tuple[Ledger, Executor, FactoryPaths]:
    paths = FactoryPaths(tmp_path).ensure()
    led = Ledger(paths.control_db)
    ex = Executor(led, paths, proc_operations())
    yield led, ex, paths  # type: ignore[misc]
    led.close()


def _job(led: Ledger, behaviour: str, key: str | None = None, **args: object) -> str:
    job, _ = led.submit_job(
        "testing.proc", key or behaviour, {"positional": [behaviour], "args": args}, actor="test"
    )
    led.transition(job.job_id, "reserved", expected_version=job.version, actor="test")
    return job.job_id


def test_success_keeps_outputs(env: tuple[Ledger, Executor, FactoryPaths]) -> None:
    led, ex, _paths = env
    out = ex.run(_job(led, "ok"), FAST)
    job = led.jobs()[0]
    assert out.state == "succeeded" and job.state == "succeeded" and job.exit_code == 0
    assert (ex.job_dir(job.job_id) / "out" / "result.txt").exists()


def test_failure_quarantines_partial_outputs(env: tuple[Ledger, Executor, FactoryPaths]) -> None:
    led, ex, paths = env
    jid = _job(led, "partial_then_fail")
    out = ex.run(jid, FAST)
    assert out.state == "failed" and out.failure_class == "implementation_bug"
    assert out.quarantined and (paths.root / out.quarantined / "model.partial").exists()
    assert not (ex.job_dir(jid) / "out").exists()


def test_wall_timeout(env: tuple[Ledger, Executor, FactoryPaths]) -> None:
    led, ex, _ = env
    out = ex.run(_job(led, "sleep", seconds=60), Limits(wall_seconds=1.5, grace_seconds=1, poll_seconds=0.1))
    assert out.state == "failed" and out.failure_class == "timeout"
    # regression: psutil must not reap our child, or a killed process reads as exit 0
    assert out.exit_code is not None and out.exit_code < 0


def test_hang_without_heartbeat_is_stopped(env: tuple[Ledger, Executor, FactoryPaths]) -> None:
    led, ex, _ = env
    out = ex.run(
        _job(led, "hang", seconds=60),
        Limits(wall_seconds=60, heartbeat_timeout=1.5, grace_seconds=1, poll_seconds=0.1),
    )
    assert out.state == "failed" and out.failure_class == "timeout" and "heartbeat" in out.reason


def test_grandchildren_are_stopped(env: tuple[Ledger, Executor, FactoryPaths]) -> None:
    led, ex, _ = env
    jid = _job(led, "spawn_grandchild", seconds=60)
    _job_rec, proc = ex.start(jid)
    time.sleep(1.0)
    family = [p.pid for p in psutil.Process(proc.pid).children(recursive=True)]
    assert family, "grandchild should exist"
    led.request_cancel(jid, actor="operator", reason="test")
    out = ex.supervise(jid, proc, FAST)
    assert out.state == "cancelled"
    time.sleep(0.3)
    assert not [
        p for p in family if psutil.pid_exists(p) and psutil.Process(p).status() != psutil.STATUS_ZOMBIE
    ]


def test_log_flood_is_capped(env: tuple[Ledger, Executor, FactoryPaths]) -> None:
    led, ex, _ = env
    out = ex.run(
        _job(led, "log_flood", seconds=60),
        Limits(wall_seconds=60, log_bytes=200_000, grace_seconds=1, poll_seconds=0.05),
    )
    assert out.failure_class == "compute_resource" and "log" in out.reason
    assert out.resources["log_bytes"] < 50_000_000


def test_rss_cap(env: tuple[Ledger, Executor, FactoryPaths]) -> None:
    led, ex, _ = env
    out = ex.run(
        _job(led, "alloc", seconds=60, mib=600),
        Limits(wall_seconds=60, rss_bytes=200 * 2**20, grace_seconds=1, poll_seconds=0.1),
    )
    assert out.failure_class == "compute_resource" and "RSS" in out.reason


def test_term_ignoring_child_is_killed_after_grace(env: tuple[Ledger, Executor, FactoryPaths]) -> None:
    led, ex, _ = env
    jid = _job(led, "ignore_term", seconds=60)
    _job_rec, proc = ex.start(jid)
    time.sleep(0.5)
    led.request_cancel(jid, actor="operator", reason="test")
    t0 = time.monotonic()
    out = ex.supervise(jid, proc, Limits(wall_seconds=60, grace_seconds=1.0, poll_seconds=0.1))
    assert out.state == "cancelled" and time.monotonic() - t0 < 30 and proc.returncode == -signal.SIGKILL


def test_device_error_is_a_failure_not_a_silent_cpu_retry(env: tuple[Ledger, Executor, FactoryPaths]) -> None:
    led, ex, _ = env
    out = ex.run(_job(led, "device_error"), FAST)
    assert out.failure_class == "device_error" and out.exit_code == EXIT_DEVICE_ERROR
    assert len(led.jobs()) == 1  # no automatic follow-up job on another device


def test_external_sigkill_is_oom_like(env: tuple[Ledger, Executor, FactoryPaths]) -> None:
    led, ex, _ = env
    out = ex.run(_job(led, "self_kill"), FAST)
    assert out.failure_class == "compute_resource" and "OOM" in out.reason


def test_child_environment_is_allowlisted(
    env: tuple[Ledger, Executor, FactoryPaths], monkeypatch: pytest.MonkeyPatch
) -> None:
    led, ex, _ = env
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "x")
    monkeypatch.setenv("SSH_AUTH_SOCK", "/tmp/agent")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    jid = _job(led, "dump_env")
    assert ex.run(jid, FAST).state == "succeeded"
    data = json.loads((ex.job_dir(jid) / "out" / "env.json").read_text())
    assert not {"AWS_SECRET_ACCESS_KEY", "SSH_AUTH_SOCK", "ANTHROPIC_API_KEY"} & set(data["keys"])
    assert data["home"] == str(ex.job_dir(jid) / "home")
    assert "OMP_NUM_THREADS" in data["keys"]


def test_unregistered_operation_and_shell_like_args_refused(
    env: tuple[Ledger, Executor, FactoryPaths],
) -> None:
    led, ex, _ = env
    job, _ = led.submit_job("shell", "x", {"positional": ["rm -rf /"]}, actor="test")
    led.transition(job.job_id, "reserved", expected_version=job.version, actor="test")
    with pytest.raises(RuntimeError, match="not registered"):
        ex.start(job.job_id)
    bad, _ = led.submit_job("testing.proc", "y", {"positional": ["--evil"]}, actor="test")
    led.transition(bad.job_id, "reserved", expected_version=bad.version, actor="test")
    with pytest.raises(ValueError, match="looks like an option"):
        ex.start(bad.job_id)


def _supervisor(tmp_path: Path, behaviour: str) -> tuple[subprocess.Popen[str], str, int]:
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "mlops_factory.testing.run_supervisor",
            str(tmp_path / ".factory/control.sqlite"),
            str(tmp_path),
            behaviour,
            "--seconds",
            "60",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    line = proc.stdout.readline().split()
    assert line[0] == "JOB", line
    return proc, line[1], int(line[2])


def test_sigint_to_supervisor_cancels_owned_jobs_and_saves_state(tmp_path: Path) -> None:
    sup, job_id, child = _supervisor(tmp_path, "spawn_grandchild")
    time.sleep(1.0)
    family = [child, *[p.pid for p in psutil.Process(child).children(recursive=True)]]
    sup.send_signal(signal.SIGINT)
    out, _ = sup.communicate(timeout=60)
    assert '"state": "cancelled"' in out
    with Ledger(tmp_path / ".factory/control.sqlite") as led:
        job = led.get_job(job_id)
        assert job.state == "cancelled" and "interrupted" in json.dumps(led.events(job_id))
    time.sleep(0.3)
    assert not [
        p for p in family if psutil.pid_exists(p) and psutil.Process(p).status() != psutil.STATUS_ZOMBIE
    ]


def test_parent_death_leaves_state_for_recovery_and_ownership_is_checked(tmp_path: Path) -> None:
    sup, job_id, child = _supervisor(tmp_path, "heartbeat")
    time.sleep(0.5)
    sup.kill()  # the supervisor dies without cleanup
    sup.wait(timeout=30)
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        paths = FactoryPaths(tmp_path)
        with Ledger(paths.control_db) as led:
            job = led.get_job(job_id)
            assert job.state == "running" and job.pid == child and job.job_token  # state survived
            assert is_owned(child, job.pid_create_time, job.job_token)
            assert not is_owned(unrelated.pid, job.pid_create_time, job.job_token)
            # a forged record pointing at someone else's process: never signalled, marked lost
            forged, _ = led.submit_job("testing.proc", "forged", {"positional": ["sleep"]}, actor="test")
            f = led.transition(forged.job_id, "reserved", expected_version=0, actor="test")
            led.transition(
                forged.job_id,
                "running",
                expected_version=f.version,
                actor="test",
                pid=unrelated.pid,
                pid_create_time=psutil.Process(unrelated.pid).create_time(),
                job_token="not-its-token",
            )
            ex = Executor(led, paths, proc_operations())
            assert ex.stop_job(forged.job_id, reason="cleanup") == "lost"
            assert unrelated.poll() is None  # untouched
            # the orphan that *is* ours is stopped after verification
            assert ex.stop_job(job_id, reason="recovered after supervisor crash", grace=1) == "cancelled"
        time.sleep(0.3)
        assert not psutil.pid_exists(child) or psutil.Process(child).status() == psutil.STATUS_ZOMBIE
    finally:
        unrelated.kill()
        os.waitpid(unrelated.pid, 0)
