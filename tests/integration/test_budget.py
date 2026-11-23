"""W03: budget admission is atomic, idempotent, fails closed on missing information,
and the kill switch stops owned jobs."""

from __future__ import annotations

import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from mlops_factory.control.budget import Budget, BudgetDenied, install_policy_budgets, load_budget_policy
from mlops_factory.control.ledger import IdempotencyConflict, Ledger
from mlops_factory.testing.workers import reserve_one

ROOT = Path(__file__).resolve().parents[2]
MARKER = '[project]\nname = "p"\n[tool.mlops-factory]\nroot = true\n'


@pytest.fixture
def budget(tmp_path: Path) -> Budget:
    led = Ledger(tmp_path / "b.sqlite")
    b = Budget(led)
    b.set_limits("request:r1", {"trials": 3, "wall_seconds": 1800, "llm_usd_estimated": 2.0}, source="test")
    b.set_limits("profile:lite", {"trials": 5, "wall_seconds": 3600, "cpu_seconds": 3600}, source="test")
    yield b  # type: ignore[misc]
    led.close()


def test_concurrent_reservations_never_exceed_quota(tmp_path: Path) -> None:
    path = tmp_path / "c.sqlite"
    with Ledger(path) as led:
        Budget(led).set_limits("request:r1", {"trials": 3, "wall_seconds": 100_000}, source="test")
        Budget(led).set_limits("profile:lite", {"trials": 50, "wall_seconds": 100_000}, source="test")
    with mp.get_context("spawn").Pool(6) as pool:
        results = pool.map(reserve_one, [(str(path), f"k{i}") for i in range(12)])
    assert results.count("reserved") == 3 and results.count("denied") == 9
    with Ledger(path) as led:
        used, _ = Budget(led).usage("request:r1")
        assert used["trials"] == 3


def test_failed_spawn_releases_the_hold(budget: Budget) -> None:
    holds = [budget.reserve(["request:r1"], {"trials": 1}, key=f"t{i}", actor="agent") for i in range(3)]
    with pytest.raises(BudgetDenied):
        budget.reserve(["request:r1"], {"trials": 1}, key="t3", actor="agent")
    assert budget.release(holds[0].reservation_id, actor="controller", reason="spawn failed") == "released"
    assert budget.release(holds[0].reservation_id, actor="controller", reason="again") == "released"
    assert budget.reserve(["request:r1"], {"trials": 1}, key="t3", actor="agent").state == "reserved"


def test_lost_response_does_not_double_reserve_or_charge(budget: Budget) -> None:
    a = budget.reserve(["request:r1"], {"trials": 1, "wall_seconds": 600}, key="same", actor="agent")
    b = budget.reserve(["request:r1"], {"trials": 1, "wall_seconds": 600}, key="same", actor="agent")
    assert a.reservation_id == b.reservation_id
    with pytest.raises(IdempotencyConflict):
        budget.reserve(["request:r1"], {"trials": 2}, key="same", actor="agent")
    assert budget.settle(a.reservation_id, {"trials": 1, "wall_seconds": 412}, actor="executor")
    assert not budget.settle(a.reservation_id, {"trials": 1, "wall_seconds": 412}, actor="executor")
    used, _ = budget.usage("request:r1")
    assert used == {"trials": 1.0, "wall_seconds": 412.0}  # actual replaces the hold, counted once


def test_missing_budget_information_refuses(budget: Budget) -> None:
    with pytest.raises(BudgetDenied, match="no budget defined"):
        budget.reserve(["request:unknown"], {"trials": 1}, key="x", actor="agent")
    with pytest.raises(BudgetDenied, match="no limit for"):
        budget.reserve(["profile:lite"], {"llm_usd_estimated": 0.1}, key="y", actor="agent")


def test_unknown_llm_cost_blocks_new_paid_work_only(budget: Budget) -> None:
    r = budget.reserve(["request:r1"], {"llm_usd_estimated": 0.5}, key="call1", actor="agent")
    budget.settle(r.reservation_id, {}, actor="adapter", unknown=["llm_usd_estimated"])  # CLI gave no cost
    with pytest.raises(BudgetDenied, match="unknown"):
        budget.reserve(["request:r1"], {"llm_usd_estimated": 0.1}, key="call2", actor="agent")
    assert budget.reserve(["request:r1"], {"trials": 1}, key="train", actor="agent").state == "reserved"


def test_usage_carries_over_restarts(tmp_path: Path) -> None:
    path = tmp_path / "r.sqlite"
    with Ledger(path) as led:
        b = Budget(led)
        b.set_limits("session:claude", {"llm_usd_estimated": 10.0}, source="test")
        r = b.reserve(["session:claude"], {"llm_usd_estimated": 2.0}, key="loop-1", actor="loop")
        b.settle(r.reservation_id, {"llm_usd_estimated": 1.7}, actor="adapter")
    with Ledger(path) as led2:
        used, _ = Budget(led2).usage("session:claude")
        assert used["llm_usd_estimated"] == pytest.approx(1.7)


def test_policy_caps_match_the_plan() -> None:
    pol = load_budget_policy(ROOT)
    assert pol["dev_loop"]["per_task"] == {"wall_seconds": 900, "fixes": 3, "llm_usd_estimated": 2.0}
    assert pol["dev_loop"]["session"] == {"llm_usd_estimated": 10.0}
    assert pol["profiles"]["lite"]["trials"] == 3 and pol["profiles"]["standard"]["trials"] == 8


def test_policy_install(tmp_path: Path) -> None:
    with Ledger(tmp_path / "p.sqlite") as led:
        b = Budget(led)
        install_policy_budgets(b, ROOT, profile="lite")
        assert b.limits("profile:lite") == {"trials": 3.0, "wall_seconds": 1800.0, "cpu_seconds": 3600.0}


def test_kill_switch_refuses_new_reservations(budget: Budget) -> None:
    budget.set_flag("stop", "1", actor="operator", reason="test")
    with pytest.raises(BudgetDenied, match="kill switch"):
        budget.reserve(["request:r1"], {"trials": 1}, key="z", actor="agent")


def test_factory_stop_cli_stops_owned_jobs(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(MARKER)
    sup = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "mlops_factory.testing.run_supervisor",
            str(tmp_path / ".factory/control.sqlite"),
            str(tmp_path),
            "heartbeat",
            "--seconds",
            "60",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert sup.stdout is not None
    _tag, job_id, child = sup.stdout.readline().split()
    time.sleep(0.5)
    env = dict(os.environ, FACTORY_PROJECT_ROOT=str(tmp_path))
    out = subprocess.run(
        [sys.executable, "-m", "mlops_factory.cli.main", "stop", "--reason", "test"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr
    sup.communicate(timeout=60)
    with Ledger(tmp_path / ".factory/control.sqlite") as led:
        assert led.get_job(job_id).state == "cancelled"
        assert Budget(led).stopped()
    time.sleep(0.3)
    assert not psutil.pid_exists(int(child)) or psutil.Process(int(child)).status() == psutil.STATUS_ZOMBIE
