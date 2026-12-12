"""Regression tests for the M1 independent review (ADR-0017). Each test reproduces a finding."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd
import psutil
import pytest

from mlops_factory.control.budget import Budget, stop_all
from mlops_factory.control.dispatch import Controller, LeaseHeld
from mlops_factory.control.executor import Executor, Limits, proc_operations, verify_result
from mlops_factory.control.ledger import IdempotencyConflict, Ledger
from mlops_factory.data import split as sp
from mlops_factory.data import validate as va
from mlops_factory.data.fetch import FetchError, safe_extract
from mlops_factory.paths import FactoryPaths
from mlops_factory.policy.decide import load_case_contracts

ROOT = Path(__file__).resolve().parents[2]
FAST = Limits(wall_seconds=60, grace_seconds=1.0, poll_seconds=0.05)


@pytest.fixture
def ctl(tmp_path: Path) -> tuple[Ledger, Budget, Executor, Controller]:
    paths = FactoryPaths(tmp_path).ensure()
    led = Ledger(paths.control_db)
    budget = Budget(led)
    budget.set_limits("request:r1", {"trials": 10, "wall_seconds": 10_000}, source="test")
    ex = Executor(led, paths, proc_operations(), stop_flag=budget.stopped)
    yield led, budget, ex, Controller(led, budget, ex)  # type: ignore[misc]
    led.close()


def test_live_lease_holder_keeps_the_lease_past_expiry(tmp_path: Path) -> None:
    """#3: a 30 s lease expired while the holder still supervised a long job."""
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import time; from pathlib import Path\n"
                "from mlops_factory.control.ledger import Ledger\n"
                "from mlops_factory.control.budget import Budget\n"
                "from mlops_factory.control.executor import Executor\n"
                "from mlops_factory.control.dispatch import Controller\n"
                "from mlops_factory.paths import FactoryPaths\n"
                f"p = FactoryPaths(Path({str(tmp_path)!r})).ensure(); led = Ledger(p.control_db)\n"
                "Controller(led, Budget(led), Executor(led, p, {}), lease_seconds=0.1).acquire_lease()\n"
                "print('HELD', flush=True); time.sleep(60)"
            ),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "HELD"
        time.sleep(0.5)  # the lease is long expired, the holder is alive
        paths = FactoryPaths(tmp_path)
        with Ledger(paths.control_db) as led, pytest.raises(LeaseHeld):
            Controller(led, Budget(led), Executor(led, paths, {})).acquire_lease()
    finally:
        holder.kill()
        holder.wait()


def test_failed_pipeline_publishes_no_result_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#4: repro_job wrote a valid result.json even when the pipeline run failed."""
    from mlops_factory.pipelines import repro_job

    monkeypatch.setattr(
        repro_job, "run", lambda root, case: {"exit_code": 255, "ran": [], "stderr_tail": "x"}
    )
    code = repro_job.main(["--case", "anomaly_demo", "--workdir", str(tmp_path)])
    assert code == 3 and not (tmp_path / "out/result.json").exists()
    assert verify_result(tmp_path / "out")[0] is False


def test_bad_payload_is_refused_at_submit_and_cannot_block_the_queue(
    ctl: tuple[Ledger, Budget, Executor, Controller],
) -> None:
    """#5: argument validation happened only at spawn and a bad head-of-queue job blocked the rest."""
    led, budget, _ex, c = ctl
    with pytest.raises(ValueError, match="looks like an option"):
        c.submit(
            "testing.proc",
            "bad",
            {"positional": ["--evil"]},
            scopes=["request:r1"],
            amounts={"trials": 1},
            actor="agent",
        )
    assert led.jobs() == []
    # a malformed job that got in some other way: fail it, free the hold, keep going
    bad, _ = led.submit_job("testing.proc", "bad2", {"positional": ["ok"], "args": {"nope": 1}}, actor="test")
    res = budget.reserve(["request:r1"], {"trials": 1}, key=f"job:{bad.job_id}", actor="test")
    led.transition(
        bad.job_id, "reserved", expected_version=0, actor="test", reservation_id=res.reservation_id
    )
    with led.conn:
        led.outbox_put("spawn", bad.job_id, {})
    good = c.submit(
        "testing.proc",
        "good",
        {"positional": ["ok"]},
        scopes=["request:r1"],
        amounts={"trials": 1},
        actor="agent",
    )
    rep = c.dispatch_pending(FAST)
    assert led.get_job(bad.job_id).state == "failed" and budget.state(res.reservation_id) == "released"
    assert led.get_job(good.job_id).state == "succeeded"
    assert any("failed to start" in a for _j, a in rep.actions)


@pytest.mark.parametrize(
    "manifest",
    [
        {"files": {"/etc/hosts": "sha256:" + "0" * 64}},
        {"files": {"../escape": "sha256:" + "0" * 64}},
        {"files": {}},
        ["not", "a", "dict"],
    ],
)
def test_result_manifest_must_stay_inside_and_be_non_empty(tmp_path: Path, manifest: object) -> None:
    """#6: absolute paths, `..`, empty maps and non-dict manifests used to pass or crash."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "result.json").write_text(json.dumps(manifest))
    ok, _why = verify_result(out)
    assert ok is False


def test_adopted_job_wall_time_counts_from_process_start(tmp_path: Path) -> None:
    """#7: the wall clock restarted at adoption, giving each restart a fresh budget."""
    import os

    env = {k: v for k, v in os.environ.items() if not k.startswith("FACTORY_CRASH")} | {
        "FACTORY_CRASH_AT": "after_spawn"
    }
    first = subprocess.run(
        [
            sys.executable,
            "-m",
            "mlops_factory.testing.run_dispatcher",
            str(tmp_path),
            "submit",
            "--seconds",
            "60",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert first.returncode == 137
    time.sleep(1.5)
    paths = FactoryPaths(tmp_path)
    with Ledger(paths.control_db) as led:
        budget = Budget(led)
        c = Controller(led, budget, Executor(led, paths, proc_operations(), stop_flag=budget.stopped))
        c.reconcile(Limits(wall_seconds=1.0, grace_seconds=1.0, poll_seconds=0.05))
        job = led.jobs()[0]
        assert job.state == "cancelled", job.state  # stopped at once: it had already run > 1 s
    time.sleep(0.3)
    assert not [
        p
        for p in psutil.process_iter(["cmdline"])
        if str(tmp_path) in " ".join(p.info["cmdline"] or [])
        and "mlops_factory.testing.procs" in " ".join(p.info["cmdline"] or [])
    ]


def test_reservation_key_reuse_with_other_scopes_conflicts(
    ctl: tuple[Ledger, Budget, Executor, Controller],
) -> None:
    """#8: a reused key with a different scope returned the old reservation unchecked."""
    _led, budget, _ex, _c = ctl
    budget.set_limits("request:zero", {"trials": 0}, source="test")
    budget.reserve(["request:r1"], {"trials": 1}, key="k", actor="agent")
    with pytest.raises(IdempotencyConflict):
        budget.reserve(["request:zero"], {"trials": 1}, key="k", actor="agent")


def test_kill_switch_holds_spawns_and_stop_all_charges_what_ran(
    ctl: tuple[Ledger, Budget, Executor, Controller],
) -> None:
    """#9: dispatch/start ignored the kill switch; stop_all decided settle/release on stale state."""
    led, budget, ex, c = ctl
    queued = c.submit(
        "testing.proc",
        "q",
        {"positional": ["ok"]},
        scopes=["request:r1"],
        amounts={"trials": 1},
        actor="agent",
    )
    budget.set_flag("stop", "1", actor="operator", reason="test")
    rep = c.dispatch_pending(FAST)
    assert (f"{queued.job_id}", "held: kill switch active") in [(j, a) for j, a in rep.actions]
    with pytest.raises(RuntimeError, match="kill switch"):
        ex.start(queued.job_id)
    budget.set_flag("stop", "0", actor="operator", reason="test")
    running = c.submit(
        "testing.proc",
        "r",
        {"positional": ["sleep"], "args": {"seconds": 30}},
        scopes=["request:r1"],
        amounts={"trials": 1},
        actor="agent",
    )
    _job, proc = ex.start(running.job_id)
    stop_all(led, budget, ex, actor="operator", reason="test")
    proc.wait(timeout=30)
    r = led.get_job(running.job_id)
    assert r.state == "cancelled" and budget.state(r.reservation_id or "") == "committed"  # it ran: charged
    q = led.get_job(queued.job_id)
    assert budget.state(q.reservation_id or "") == "released"  # it never ran: released


def test_exit_zero_after_cancel_request_is_cancelled(
    ctl: tuple[Ledger, Budget, Executor, Controller],
) -> None:
    """#10: a child that exited 0 after a cancel request was recorded as succeeded."""
    led, _budget, ex, c = ctl
    job = c.submit(
        "testing.proc",
        "z",
        {"positional": ["ok"]},
        scopes=["request:r1"],
        amounts={"trials": 1},
        actor="agent",
    )
    _j, proc = ex.start(job.job_id)
    led.request_cancel(job.job_id, actor="operator", reason="no longer wanted")
    proc.wait(timeout=60)
    out = ex.supervise(job.job_id, proc, FAST)
    assert out.state == "cancelled" and led.get_job(job.job_id).state == "cancelled"


def test_same_interval_weather_is_a_leak() -> None:
    """#11: weather of the target hour passed both the feature gate and the point-in-time check."""
    contract = load_case_contracts(ROOT, "forecast_demo")["data"]
    with pytest.raises(va.LeakageError, match="lag"):
        va.check_feature_columns(["hr", "temp"], contract)  # type: ignore[arg-type]
    df = pd.read_csv(ROOT / "fixtures/forecast/clean.csv")
    df["ts"] = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")

    def same_hour_weather(data: pd.DataFrame, at: pd.Timestamp) -> pd.DataFrame:
        row = data[data["ts"] == at]
        return pd.DataFrame({"temp_now": [row["temp"].iloc[0] if len(row) else None]})

    def lagged_weather(data: pd.DataFrame, at: pd.Timestamp) -> pd.DataFrame:
        row = data[data["ts"] == at - pd.Timedelta(hours=1)]
        return pd.DataFrame({"temp_prev": [row["temp"].iloc[0] if len(row) else None]})

    probes = list(df["ts"].iloc[[40, 120, 300]])
    va.check_point_in_time(lagged_weather, df, "ts", probes, available_after=pd.Timedelta(hours=1))
    with pytest.raises(va.LeakageError):
        va.check_point_in_time(same_hour_weather, df, "ts", probes, available_after=pd.Timedelta(hours=1))


def test_mismatching_extracted_member_is_not_published(tmp_path: Path) -> None:
    """#12: extracted members were renamed into place before the pin check."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("data.csv", b"a\n1\n")
    archive = tmp_path / "a.zip"
    archive.write_bytes(buf.getvalue())
    with pytest.raises(FetchError, match="pinned"):
        safe_extract(archive, ("data.csv",), tmp_path / "out", {"data.csv": "sha256:" + "0" * 64})
    assert not (tmp_path / "out/data.csv").exists()


def test_grouped_split_does_not_depend_on_row_order() -> None:
    """#13: a group's stratum came from its first member, so reversing the file moved rows."""
    keys = pd.Series([str(i) for i in range(400)])
    groups = pd.Series([f"g{i // 2}" for i in range(400)])
    strata = pd.Series(["spam" if i % 7 == 0 else "ham" for i in range(400)])  # mixed groups exist
    fr = {"train": 0.6, "dev": 0.2, "acceptance": 0.2}
    a = sp.grouped(keys, groups, strata, fr, 3)
    rev = keys.index[::-1]
    b = sp.grouped(keys.loc[rev], groups.loc[rev], strata.loc[rev], fr, 3)
    assert (a == b.loc[a.index]).all()
