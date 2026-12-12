"""Q03: load, phase, SLO and reproduction measuring tools (mechanism only, never performance evidence).

Servers are the real serving app behind a scripted Predictor (`testing.kits.bench`) whose latency and
failures are chosen per record, so every expectation here is known independently of the bench. The
phase and reproduction scenarios also use a small trained anomaly project (synthetic fixture rows).
Nothing here measures a real model's speed: the 120 s loads and the six-case retrainings are made by
the main session on a quiet machine, not by this file.
"""

from __future__ import annotations

import copy
import json
import math
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from mlops_factory.bench import measure, phases, repro, slo, stats
from mlops_factory.bench.cli import bench_app
from mlops_factory.bench.inputs import bodies as make_bodies
from mlops_factory.bench.load import BenchRefused, LoadSpec, Sample, run_load, summarize_run
from mlops_factory.bench.machine import machine_info
from mlops_factory.bench.report import build_report, load_report, render_markdown, save_report
from mlops_factory.canonical import canonical_bytes, digest_json
from mlops_factory.paths import FactoryPaths
from mlops_factory.profiles import get_profile
from mlops_factory.testing.kits import bench as testkit

ROOT = Path(__file__).resolve().parents[2]
CASES = ("anomaly_demo", "fraud_demo", "forecast_demo", "recommendation_demo", "vision_demo", "nlp_demo")
LITE = get_profile("lite")


# ----------------------------------------------------------------------------- helpers


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def bare_project(base: Path, *cases: str) -> FactoryPaths:
    """A project root with only the deployment contracts of `cases` (and the marker pyproject)."""
    root = base / "bare"
    root.mkdir(parents=True)
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    for case in cases or ("anomaly_demo",):
        shutil.copytree(ROOT / "contracts" / "cases" / case, root / "contracts" / "cases" / case)
    return FactoryPaths(root).ensure()


def serve_argv(port: int, *extra: str) -> list[str]:
    return [
        sys.executable,
        "-I",
        "-m",
        "mlops_factory.testing.kits.bench",
        "serve",
        "--port",
        str(port),
        *extra,
    ]


@contextmanager
def stub_server(base: Path, paths: FactoryPaths, *extra: str) -> Iterator[tuple[str, dict[str, Any]]]:
    """The scripted worker, started the way the cold-load phase starts a worker (and timed by it)."""
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    sp, cold = phases.cold_load(
        serve_argv(port, *extra),
        env=phases.child_env(paths, LITE),
        cwd=base,
        base_url=url,
        expect_candidate=testkit.STUB_CANDIDATE,
        log=base / f"stub-{port}.log",
        timeout_s=90.0,
    )
    try:
        assert cold["state"] == "ready", cold
        yield url, cold
    finally:
        sp.stop()


def stub_bodies(n: int = 10, *, delay_ms: float = 0.0, fail_every: int = 0) -> list[bytes]:
    recs = [
        testkit.record(i, delay_ms=delay_ms, fail=bool(fail_every) and i % fail_every == fail_every - 1)
        for i in range(n)
    ]
    return [json.dumps({"records": [r]}, separators=(",", ":")).encode() for r in recs]


def sample(i: int, ms: float, outcome: str = "ok", *, scheduled: float | None = None) -> Sample:
    sched = i * 0.2 if scheduled is None else scheduled
    status = {"ok": 200, "http_5xx": 500, "http_4xx": 422, "timeout": None, "transport_error": None}[outcome]
    return Sample(i, sched, sched, sched + ms / 1000.0, status, outcome, 100)


def synthetic_load(
    case_slo: dict[str, Any], values_ms: Sequence[float], outcomes: Sequence[str] | None = None, **spec: Any
) -> dict[str, Any]:
    """A load result (as `run_load` summarizes it) over scripted samples at the contract's load."""
    fields = {
        "rate_rps": float(case_slo["load_rps"]),
        "duration_s": float(case_slo["load_seconds"]),
        "warmup_s": 0.0,
        "concurrency": 4,
        **spec,
    }
    ls = LoadSpec(**fields)
    n = len(values_ms)
    assert n == ls.n_measured
    samples = [sample(i, v, (outcomes or ["ok"] * n)[i]) for i, v in enumerate(values_ms)]
    return summarize_run(
        samples,
        ls,
        n_warmup=0,
        scheduler_lag_s=[0.0] * n,
        wall_s=ls.duration_s,
        started_at=datetime.now(UTC),
        url="http://127.0.0.1:1/v1/predict",
    )


def at_p95(n: int, p95_ms: float, base_ms: float = 50.0) -> list[float]:
    """`n` latencies whose nearest-rank p95 is exactly `p95_ms`."""
    rank = math.ceil(0.95 * n)
    return [base_ms] * (rank - 1) + [p95_ms] * (n - rank + 1)


def spawn_holder(mib: int, seconds: float = 40.0) -> subprocess.Popen[str]:
    proc = subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-m",
            "mlops_factory.testing.kits.bench",
            "hold",
            "--mib",
            str(mib),
            "--seconds",
            str(seconds),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    assert proc.stdout.readline().strip() == "held"
    return proc


def trained_anomaly(base: Path) -> tuple[Path, str]:
    """A small trained anomaly project (synthetic fixture rows) and its frozen iforest candidate."""
    from mlops_factory.cases.anomaly_demo.candidate import freeze_candidate
    from mlops_factory.testing import anomaly_demo as ap

    root = ap.make_project(base)
    ap.stage_inputs(root)
    store = ap.local_store(root)
    ap.train(root, store)
    cand = freeze_candidate(root, "iforest", store, request_id="req-q03", budget_reservation_id="res-q03")
    return root, cand.digest


def add_rollback(
    paths: FactoryPaths, case: str, *, recovery_s: float | None, confirmed: bool, state: str = "completed"
) -> str:
    """A rollback operation as the release controller records it (S05 store API)."""
    from mlops_factory.release.store import ReleaseStore

    with ReleaseStore(paths) as store:
        op = store.begin(
            case=case,
            kind="rollback",
            candidate="sha256:" + "cd" * 32,
            to_release="rel-prev",
            from_release="rel-cur",
            from_generation=2,
            permit_id=None,
            token="tok-q03",
        )
        detail: dict[str, Any] = {"router_confirmed": confirmed}
        if recovery_s is not None:
            detail["recovery_s"] = recovery_s
        store.advance(op.op_id, "tok-q03", state, detail=detail)  # type: ignore[arg-type]
        return op.op_id


# ----------------------------------------------------------------------------- Q03-S1


def test_load_run_records_latency_errors_and_conditions(tmp_path: Path) -> None:
    paths = bare_project(tmp_path, "anomaly_demo")
    with stub_server(tmp_path, paths) as (base_url, _cold):
        # 1. a fixed rate with scripted failures: every 10th body makes the worker answer 500
        bodies = stub_bodies(10, delay_ms=20, fail_every=10)
        digest, rep = measure.measure_load(
            paths,
            "anomaly_demo",
            base_url=base_url,
            mode="worker",
            profile=LITE,
            bodies=bodies,
            input_info={"records_per_request": 1},
            rate_rps=20,
            duration_s=2,
            warmup_s=1,
            concurrency=4,
            timeout_s=10,
            rss=False,
        )
        load = rep["results"]["load"]
        c = load["counts"]
        # requests 20..59 of the schedule are measured; every 10th (4 of 40) fails: known in advance
        assert (c["requests"], c["ok"], c["http_5xx"], c["timeout"], c["transport_error"]) == (
            40,
            36,
            4,
            0,
            0,
        )
        assert c["http_4xx"] == 0 and c["timeouts_not_sent"] == 0
        assert load["server_error_rate"] == pytest.approx(0.1) and load["error_rate"] == pytest.approx(0.1)
        assert load["status_counts"] == {"200": 36, "500": 4}
        # the 20 warm-up requests (2 of them failing) are excluded from every result and counted
        assert load["warmup"] == {"requests": 20, "ok": 18, "excluded_from_results": True}
        assert load["schedule"]["n_warmup"] == 20 and load["schedule"]["n_measured"] == 40
        assert load["schedule"]["open_loop"] is True
        assert load["schedule"]["latency_from"] == "scheduled_send_time"
        # the conditions: rate, time, warm-up, concurrency, timeout, input sizes
        assert load["spec"] == {
            "rate_rps": 20,
            "duration_s": 2,
            "warmup_s": 1,
            "concurrency": 4,
            "timeout_s": 10,
        }
        sizes = [len(b) for b in bodies]
        assert load["input"]["body"] == {
            "n": 40,
            "min_bytes": min(sizes),
            "median_bytes": sorted(sizes * 4)[19],
            "max_bytes": max(sizes),
        }
        assert load["achieved_send_rate_rps"] == pytest.approx(20, abs=3)
        # latency: nearest-rank percentiles of the 40 measured requests, at least the scripted 20 ms
        lat = load["latency_ms"]
        assert lat["n"] == 40 and lat["method"] == "nearest-rank"
        assert lat["p95_rank"] == 38 and lat["p95_is_max"] is False
        assert 20.0 <= lat["min_ms"] <= lat["p50_ms"] <= lat["p95_ms"] <= lat["max_ms"] < 5000.0
        assert load["latency_ok_ms"]["n"] == 36
        # the machine and the conditions are part of the report
        m = rep["machine"]
        assert m["arch"] == platform.machine() and m["cores_logical"] == os.cpu_count()
        assert m["python"] == platform.python_version()
        assert {"model", "cpu", "ram_bytes", "os", "cores_physical"} <= set(m)
        cond = rep["conditions"]
        assert cond["profile"] == "lite" and cond["thread_caps"] == LITE.thread_env["OMP_NUM_THREADS"]
        assert set(cond["quiet"]) == {"quiet", "limit_load1", "load_before", "load_after"}
        assert rep["results"]["rss"]["measured"] is False  # nothing of this project runs: said, not guessed
        # stored under its own digest and read back verified; no request content in the report
        assert load_report(paths, digest) == rep
        text = canonical_bytes(rep).decode()
        assert "delay_ms" not in text and "scripted failure" not in text

        # 2. latency is taken from the scheduled send time (no coordinated omission): one client and a
        #    service time of 250 ms behind an offered 8 req/s cannot keep up, and the queueing shows
        slow = run_load(
            base_url + "/v1/predict",
            stub_bodies(10, delay_ms=250),
            LoadSpec(rate_rps=8, duration_s=2, warmup_s=0, concurrency=1, timeout_s=20),
        )
        assert slow["counts"]["ok"] == 16
        assert slow["latency_ms"]["p50_ms"] > 700 and slow["latency_ms"]["max_ms"] > 1500
        assert slow["send_lag_ms"]["p95_ms"] > 500  # the requests waited for the single client

        # 3. a timeout is a failure with the time the client gave up, never a success
        t = run_load(
            base_url + "/v1/predict",
            stub_bodies(4, delay_ms=3000),
            LoadSpec(rate_rps=4, duration_s=1, warmup_s=0, concurrency=4, timeout_s=0.5),
        )
        assert (t["counts"]["timeout"], t["counts"]["ok"], t["counts"]["requests"]) == (4, 0, 4)
        assert t["server_error_rate"] == 1.0 and t["latency_censored"] == 4
        assert t["latency_ms"]["min_ms"] >= 490 and t["latency_ms"]["max_ms"] < 2500

    # 4. a worker that is gone: transport errors count as server errors; nothing is sent elsewhere
    gone = run_load(
        f"http://127.0.0.1:{free_port()}/v1/predict",
        stub_bodies(2),
        LoadSpec(rate_rps=4, duration_s=1, warmup_s=0, concurrency=2, timeout_s=2),
    )
    assert gone["counts"]["transport_error"] == 4 and gone["server_error_rate"] == 1.0
    for target in (
        "http://example.com:80/v1/predict",
        "http://10.0.0.1:8000/v1/predict",
        "https://127.0.0.1:1/x",
    ):
        with pytest.raises(BenchRefused):
            run_load(target, stub_bodies(1), LoadSpec(rate_rps=1, duration_s=1))
    with pytest.raises(BenchRefused):
        LoadSpec(rate_rps=0, duration_s=1).check()
    with pytest.raises(BenchRefused):
        LoadSpec(rate_rps=1, duration_s=1, concurrency=1000).check()
    # percentiles: the n < 20 p95 is the maximum, and the summary says so
    few = stats.summarize([5.0, 1.0, 3.0])
    assert few["p95_ms"] == few["max_ms"] == 5.0 and few["p95_is_max"] is True
    assert stats.percentile(list(range(1, 101)), 95) == 95.0


# ----------------------------------------------------------------------------- Q03-S2


def test_phases_and_resources_are_measured_separately(tmp_path: Path) -> None:
    paths = bare_project(tmp_path, "anomaly_demo")

    # cold load: the worker's start to /readyz (the scripted warm-up 1.5 s), reported apart from /livez
    with stub_server(tmp_path, paths, "--warmup-ms", "1500", "--cold-calls", "3", "--cold-ms", "1000") as (
        url,
        cold,
    ):
        assert cold["cold_load_s"] >= 1.4 and cold["candidate"] == testkit.STUB_CANDIDATE
        assert cold["first_livez_s"] is not None and cold["first_livez_s"] < cold["cold_load_s"] - 1.0
        assert "Popen" in cold["definition"]
        bodies = stub_bodies(5, delay_ms=10)
        predict = url + "/v1/predict"
        # the first three predictions of the process are slow (a cold cache): a run that does not
        # exclude them sees it ...
        raw = phases.warm_predict(predict, bodies, n=4, warmup=0)
        assert raw["latency_ok_ms"]["max_ms"] >= 1000
        # ... the warm phase is what follows, one request at a time, and is not mixed with the cold one
        warm = phases.warm_predict(predict, bodies, n=15, warmup=5)
        assert warm["requests"] == 15 and warm["warmup_excluded"] == 5
        assert warm["outcomes"] == {"ok": 15} and warm["latency_ok_ms"]["n"] == 15
        assert 10.0 <= warm["latency_ok_ms"]["p50_ms"] < 900.0 and warm["latency_ok_ms"]["max_ms"] < 900.0
        assert warm["latency_ok_ms"]["p50_ms"] * 10 < cold["cold_load_s"] * 1000  # separate magnitudes
        assert warm["served_by"] == {testkit.STUB_CANDIDATE: 15}  # the worker names what served

    # RSS: the summed resident memory of an explicit process set; the peak of the sum, per role too
    big, small = spawn_holder(160), spawn_holder(80)
    try:
        sampler = phases.RssSampler(
            [phases.Proc.of("big", big.pid), phases.Proc.of("small", small.pid)], interval_s=0.05
        )
        with sampler:
            time.sleep(0.3)
        mib = 1024 * 1024
        res = sampler.result(LITE)
        assert res["samples"] >= 3
        assert res["peak_by_role_bytes"]["big"] >= 150 * mib
        assert 70 * mib <= res["peak_by_role_bytes"]["small"] < res["peak_by_role_bytes"]["big"]
        assert (
            res["peak_total_bytes"] >= res["peak_by_role_bytes"]["big"] + res["peak_by_role_bytes"]["small"]
        )
        assert res["peak_total_bytes"] < 4096 * mib
        assert res["rss_target_bytes"] == int(LITE.rss_target_gib * 1024**3)
        assert res["within_target"] is (res["peak_total_bytes"] <= res["rss_target_bytes"])
        assert {p["role"] for p in res["processes"]} == {"big", "small"}
        # a pid with another start time is a reused pid: skipped, never counted
        stale = phases.Proc("stale", big.pid, phases.Proc.of("x", big.pid).create_time - 1000)
        again = phases.RssSampler([stale], interval_s=0.05)
        with again:
            pass
        assert again.peak_total == 0 and again.skipped[big.pid].startswith("pid reused")
        # the bench never measures itself as part of the set
        with pytest.raises(BenchRefused):
            phases.RssSampler([phases.Proc.of("me", os.getpid())]).sample()
    finally:
        big.kill()
        small.kill()
        big.wait()
        small.wait()

    # storage: apparent bytes below .factory per top-level directory (symlinks are not followed)
    st_paths = bare_project(tmp_path / "st", "anomaly_demo")
    (st_paths.factory / "alpha").mkdir()
    (st_paths.factory / "alpha" / "f.bin").write_bytes(b"x" * 1000)
    (st_paths.factory / "alpha" / "g.bin").write_bytes(b"y" * 24)
    (st_paths.factory / "beta").mkdir()
    (st_paths.factory / "beta" / "h.bin").write_bytes(b"z" * 500)
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"w" * 9999)
    (st_paths.factory / "beta" / "link.bin").symlink_to(outside)
    stor = phases.storage(st_paths, LITE)
    assert stor["by_dir_bytes"]["alpha"] == 1024 and stor["by_dir_bytes"]["beta"] == 500
    assert stor["factory_bytes"] == sum(stor["by_dir_bytes"].values())
    assert stor["cap_bytes"] == int(LITE.storage_cap_gib * 1024**3) and stor["within_cap"] is True

    # rollback: the release controller's own record, never estimated from anything else
    rb_paths = bare_project(tmp_path / "rb", "anomaly_demo")
    op_ok = add_rollback(rb_paths, "anomaly_demo", recovery_s=4.25, confirmed=True)
    op_unconfirmed = add_rollback(rb_paths, "anomaly_demo", recovery_s=1.0, confirmed=False)
    recs = {r["op_id"]: r for r in phases.rollback_records(rb_paths, "anomaly_demo")}
    assert recs[op_ok]["recovery_s"] == 4.25 and recs[op_ok]["router_confirmed"] is True
    assert recs[op_unconfirmed]["recovery_s"] is None and recs[op_unconfirmed]["router_confirmed"] is False
    assert recs[op_unconfirmed]["unconfirmed"]
    with pytest.raises(BenchRefused):
        phases.rollback_records(rb_paths, "anomaly_demo", op_ids=["op-nope"])
    assert phases.rollback_records(bare_project(tmp_path / "none", "anomaly_demo"), "anomaly_demo") == []

    # all phases on a real (small, synthetic) project: a real worker, the S03 batch job, storage
    root, candidate = trained_anomaly(tmp_path / "real")
    paths_real = FactoryPaths(root)
    op = add_rollback(paths_real, "anomaly_demo", recovery_s=3.5, confirmed=True)
    digest, rep = measure.measure_phases(
        paths_real,
        "anomaly_demo",
        candidate=candidate,
        port=free_port(),
        profile=LITE,
        warm_requests=8,
        warm_warmup=2,
        batch_rows=96,
        chunk_rows=48,
        ready_timeout_s=120,
    )
    r = rep["results"]
    assert r["inputs"]["split"] == "dev" and r["inputs"]["rows_used"] >= 64
    assert r["cold_load"]["state"] == "ready" and r["cold_load"]["cold_load_s"] > 0
    assert r["cold_load"]["exit_code_after_stop"] is not None  # the worker the bench started was stopped
    assert r["warm_predict"]["outcomes"] == {"ok": 8}
    assert r["warm_predict"]["latency_ok_ms"]["p95_ms"] < r["cold_load"]["cold_load_s"] * 1000
    assert r["worker_rss"]["peak_total_bytes"] > 20 * 1024 * 1024
    assert r["batch"]["state"] == "completed" and r["batch"]["rows"] == 96 and r["batch"]["scored_rows"] == 96
    assert r["batch"]["failed_rows"] == 0 and r["batch"]["rows_per_s"] > 0
    assert r["batch"]["rss"]["peak_total_bytes"] > 20 * 1024 * 1024
    assert r["rollback_judged"]["op_id"] == op and r["rollback_judged"]["recovery_s"] == 3.5
    assert r["storage"]["factory_bytes"] > 0 and r["storage"]["profile"] == "lite"
    # the phases are separate entries; none of them is derived from another
    assert {"cold_load", "warm_predict", "batch", "rollback", "storage", "worker_rss"} <= set(r)
    assert rep["slo"]["verdicts"]["rollback"]["verdict"] == "met"
    assert rep["slo"]["verdicts"]["p95_latency"]["verdict"] == "not_measured"
    assert load_report(paths_real, digest) == rep
    # the benchmark inputs came from the dev split; the report holds sizes, never a record
    assert "Air temperature" not in canonical_bytes(rep).decode()
    # a worker the bench did not start is never touched, and a busy port refuses the cold phase
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        with pytest.raises(BenchRefused):
            measure.measure_phases(
                paths_real,
                "anomaly_demo",
                candidate=candidate,
                port=busy.getsockname()[1],
                profile=LITE,
                batch=False,
            )
    # the load from the dev rows of the candidate against a real worker (inputs path + report)
    port = free_port()
    sp, cl = phases.cold_load(
        phases.worker_argv(candidate, port),
        env=phases.child_env(paths_real, LITE),
        cwd=root,
        base_url=f"http://127.0.0.1:{port}",
        expect_candidate=candidate,
        log=tmp_path / "w.log",
        timeout_s=120,
    )
    try:
        assert cl["state"] == "ready"
        _d, lrep = measure.measure_load(
            paths_real,
            "anomaly_demo",
            base_url=f"http://127.0.0.1:{port}",
            mode="worker",
            profile=LITE,
            candidate=candidate,
            rate_rps=4,
            duration_s=2,
            warmup_s=1,
            concurrency=2,
            rows=16,
            records_per_request=2,
            rss=False,
        )
    finally:
        sp.stop()
    real_load = lrep["results"]["load"]
    assert real_load["counts"]["ok"] == 8 and real_load["server_error_rate"] == 0.0
    assert real_load["input"]["records_per_request"] == 2 and real_load["input"]["source"]["split"] == "dev"
    assert real_load["served_by"] == {candidate: 8}


# ----------------------------------------------------------------------------- Q03-S3


def test_slo_verdicts_come_from_the_contract_and_misses_are_recorded(tmp_path: Path) -> None:
    # the SLOs are fixed in the contracts and in the code: tabular 300 ms, vision/NLP 2 s, 1%, 30 s
    for case in CASES:
        ref = slo.contract_ref(ROOT, case)
        want = slo.INITIAL_SLO[case]
        assert {k: float(v) for k, v in ref.slo.items()} == want
        assert want["p95_latency_ms"] == (2000.0 if case in ("vision_demo", "nlp_demo") else 300.0)
        assert (want["max_error_rate"], want["rollback_seconds"]) == (0.01, 30.0)
        assert ref.digest.startswith("sha256:") and ref.path == f"contracts/cases/{case}/deployment.yaml"
    tab, vis = slo.contract_ref(ROOT, "anomaly_demo"), slo.contract_ref(ROOT, "vision_demo")

    # p95: a value above the limit is missed, equal to it is not; the limit is the contract's
    n = 600  # 5 req/s x 120 s

    def verdict(ref: slo.SloRef, vals: Sequence[float], outs: Sequence[str] | None = None) -> dict[str, Any]:
        return slo.judge(ref, load=synthetic_load(ref.slo, vals, outs), rollback=None)

    def p95(j: dict[str, Any]) -> dict[str, Any]:
        return dict(j["verdicts"]["p95_latency"])

    def err(j: dict[str, Any]) -> dict[str, Any]:
        return dict(j["verdicts"]["error_rate"])

    assert p95(verdict(tab, at_p95(n, 300.0)))["verdict"] == "met"
    missed = p95(verdict(tab, at_p95(n, 300.5)))
    assert missed["verdict"] == "missed" and missed["value_ms"] == 300.5 and missed["limit_ms"] == 300.0
    j = verdict(tab, at_p95(n, 300.5))
    assert j["missed"] == ["p95_latency"] and j["contract"]["digest"] == tab.digest
    vision_vals = at_p95(120, 1000.0, base_ms=500.0)  # 1 req/s x 120 s: 1 s is within 2 s, over 300 ms
    assert p95(verdict(vis, vision_vals))["verdict"] == "met"
    assert (
        p95(slo.judge(tab, load=synthetic_load(tab.slo, at_p95(n, 1000.0)), rollback=None))["verdict"]
        == "missed"
    )

    # 5xx / timeouts / transport errors count against the error limit: 6/600 = 1% is not above it
    def outs(k: int, kind: str) -> list[str]:
        return ["ok"] * (n - k) + [kind] * k

    flat = [10.0] * n
    assert err(verdict(tab, flat, outs(6, "http_5xx")))["verdict"] == "met"
    assert err(verdict(tab, flat, outs(7, "http_5xx")))["verdict"] == "missed"
    assert err(verdict(tab, flat, outs(7, "timeout")))["verdict"] == "missed"
    assert err(verdict(tab, flat, outs(7, "transport_error")))["verdict"] == "missed"
    four = err(verdict(tab, flat, outs(3, "http_4xx")))  # the bench sent inputs the server refused
    assert four["verdict"] == "inconclusive" and any("4xx" in r for r in four["reasons"])
    # only a pass needs the contract's load: a lighter or shorter run cannot pass, but a miss stays a miss
    light = LoadSpec(rate_rps=5, duration_s=10, warmup_s=0)
    short = synthetic_load(tab.slo, [20.0] * light.n_measured, duration_s=10)
    assert p95(slo.judge(tab, load=short, rollback=None))["verdict"] == "inconclusive"
    assert err(slo.judge(tab, load=short, rollback=None))["verdict"] == "inconclusive"
    slow_short = synthetic_load(tab.slo, [900.0] * light.n_measured, duration_s=10)
    assert p95(slo.judge(tab, load=slow_short, rollback=None))["verdict"] == "missed"
    thin = synthetic_load(tab.slo, [20.0] * 10, rate_rps=5, duration_s=2)
    assert p95(slo.judge(tab, load=thin, rollback=None))["verdict"] == "inconclusive"  # n < 20: p95 = max
    # rollback: from the controller's record; > limit, or not completed, is missed; unconfirmed is open

    def rb(**kw: Any) -> dict[str, Any]:
        return dict(slo.judge(tab, load=None, rollback=kw)["verdicts"]["rollback"])

    base_rb = {"op_id": "op-1", "state": "completed", "router_confirmed": True}
    assert rb(**base_rb, recovery_s=4.0)["verdict"] == "met"
    assert rb(**base_rb, recovery_s=30.0)["verdict"] == "met"
    assert rb(**base_rb, recovery_s=30.01)["verdict"] == "missed"
    assert rb(op_id="op-2", state="aborted", router_confirmed=False, recovery_s=None)["verdict"] == "missed"
    assert (
        rb(op_id="op-3", state="completed", router_confirmed=False, recovery_s=None)["verdict"]
        == "inconclusive"
    )
    assert slo.judge(tab, load=None, rollback=None)["verdicts"]["rollback"]["verdict"] == "not_measured"

    # a measured miss is recorded as a miss in the stored report, with the contract it was judged under
    paths = bare_project(tmp_path, "anomaly_demo")
    with stub_server(tmp_path, paths) as (url, _):
        digest, rep = measure.measure_load(
            paths,
            "anomaly_demo",
            base_url=url,
            mode="worker",
            profile=LITE,
            bodies=stub_bodies(10, delay_ms=400),
            rate_rps=5,
            duration_s=2,
            warmup_s=0,
            concurrency=4,
            rss=False,
        )
    assert rep["slo"]["missed"] == ["p95_latency"]
    assert rep["slo"]["verdicts"]["p95_latency"]["verdict"] == "missed"
    assert rep["slo"]["verdicts"]["error_rate"]["verdict"] == "inconclusive"  # 0 errors, but under-loaded
    assert (
        rep["slo"]["contract"]["digest"] == tab.digest
        and rep["slo"]["contract"]["slo"]["p95_latency_ms"] == 300
    )
    assert "**missed**" in render_markdown([(digest, rep)])

    # the verdicts re-derive from the contract the report names, and only from that one
    assert slo.rejudge(rep, paths.root)["missed"] == ["p95_latency"]
    cpath = paths.root / "contracts" / "cases" / "anomaly_demo" / "deployment.yaml"
    original = cpath.read_text(encoding="utf-8")

    def edit(**slo_values: Any) -> None:
        doc = yaml.safe_load(original)
        doc["slo"].update(slo_values)
        cpath.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")

    edit(p95_latency_ms=500)  # relaxed after the miss: the contract itself is refused
    with pytest.raises(slo.SloLoosened):
        slo.contract_ref(paths.root, "anomaly_demo")
    with pytest.raises(slo.SloLoosened):
        slo.rejudge(rep, paths.root)
    for loosened in (
        {"max_error_rate": 0.05},
        {"rollback_seconds": 60},
        {"load_rps": 1},
        {"load_seconds": 10},
    ):
        edit(**loosened)
        with pytest.raises(slo.SloLoosened):
            slo.contract_ref(paths.root, "anomaly_demo")
    edit(p95_latency_ms=250)  # stricter is allowed, but it is another contract version: not this report's
    assert slo.contract_ref(paths.root, "anomaly_demo").digest != tab.digest
    with pytest.raises(slo.SloContractMismatch):
        slo.rejudge(rep, paths.root)
    cpath.write_text(original, encoding="utf-8")
    assert slo.rejudge(rep, paths.root)["missed"] == ["p95_latency"]
    # a report whose recorded verdict was flipped (or whose limits were) is inconsistent
    flipped = copy.deepcopy(rep)
    flipped["slo"]["verdicts"]["p95_latency"]["verdict"] = "met"
    flipped["slo"]["missed"] = []
    with pytest.raises(slo.ReportInconsistent):
        slo.rejudge(flipped, paths.root)
    relaxed = copy.deepcopy(rep)
    relaxed["slo"]["contract"]["slo"]["p95_latency_ms"] = 5000
    with pytest.raises(slo.ReportInconsistent):
        slo.rejudge(relaxed, paths.root)
    # a stored report edited on disk no longer matches its digest
    stored = paths.reports / "bench" / f"{digest.removeprefix('sha256:')}.json"
    doc = json.loads(stored.read_text(encoding="utf-8"))
    doc["slo"]["verdicts"]["p95_latency"]["verdict"] = "met"
    stored.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(slo.ReportInconsistent):
        load_report(paths, digest)
    # a report is never overwritten with other content under its name
    other = copy.deepcopy(rep)
    other["notes"] = ["x"]
    shutil.copy(stored, stored.with_suffix(".bak"))
    stored.write_bytes(canonical_bytes(rep))
    assert digest_json(rep) == digest
    assert save_report(paths, rep)[0] == digest
    stored.write_bytes(b"{}")
    with pytest.raises(slo.ReportInconsistent):
        save_report(paths, rep)

    # the CLI judges under the named contract: a relaxed contract exits 64, the original is consistent
    stored.write_bytes(canonical_bytes(rep))
    env = {"FACTORY_PROJECT_ROOT": str(paths.root)}
    runner = CliRunner()
    ok = runner.invoke(bench_app, ["judge", "--report", digest], env=env)
    assert ok.exit_code == 0, ok.output
    assert json.loads(ok.output)["verdicts"]["p95_latency"] == "missed"
    edit(p95_latency_ms=5000)
    refused = runner.invoke(bench_app, ["judge", "--report", digest], env=env)
    assert refused.exit_code == 64 and json.loads(refused.output)["state"] == "refused"
    cpath.write_text(original, encoding="utf-8")


# ----------------------------------------------------------------------------- Q03-S4


def synthetic_reference(root: Path, metrics: dict[str, float], *, seed: int = 0) -> None:
    """A train record as the pipeline writes it, for a model `m` of a synthetic project."""
    d = FactoryPaths(root).work / "anomaly_demo" / "model" / "m"
    d.mkdir(parents=True)
    (d / "train.json").write_text(json.dumps(record_doc(metrics, seed=seed)), encoding="utf-8")


def record_doc(
    metrics: dict[str, float], *, seed: int = 0, started: str = "2026-01-01T00:00:00+00:00"
) -> dict[str, Any]:
    return {
        "model_id": "m",
        "trial_key": "tk-1",
        "seed": seed,
        "params": {"a": 1},
        "code_digest": "sha256:" + "11" * 32,
        "preprocess_digest": "sha256:" + "22" * 32,
        "inputs": {"train": "sha256:" + "33" * 32},
        "artifacts": {"model": "sha256:" + "44" * 32},
        "mlflow_run_reused": False,
        "started_at": started,
        "dev_metrics": {k: {"value": v, "status": "ok"} for k, v in metrics.items()},
    }


def fake_run(
    metrics: dict[str, float], *, art: str = "44", seed: int = 0, ran: bool = True
) -> dict[str, Any]:
    doc = record_doc(metrics, seed=seed, started=(datetime.now(UTC) + timedelta(seconds=1)).isoformat())
    doc["artifacts"] = {"model": "sha256:" + art * 32}
    return {
        "executor": "inprocess",
        "stages": [{"stage": s, "ran": ran, "cached": False, "exit_code": 0} for s in repro.STAGES],
        "all_ran": ran,
        "wall_s": 0.1,
        "started_at": datetime.now(UTC).isoformat(),
        "ended_at": datetime.now(UTC).isoformat(),
        "records": {"m": {"digest": digest_json(doc), "summary": repro.record_summary(doc)}},
        "files": {"uv_lock": "L", "params": "P", "device": "cpu", "contracts": {}},
        "executed_code": {"files": 3, "differing": [], "equal": True},
    }


def test_reproduction_separates_provenance_execution_and_conclusions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # ---- the tolerance is calibrated from repeated runs (a scripted pipeline: known numbers)
    syn = tmp_path / "syn"
    synthetic_reference(syn, {"auc": 0.80})
    scripted = iter(
        [
            fake_run({"auc": 0.81}),  # same seed, repeat 1
            fake_run({"auc": 0.805}),  # same seed, repeat 2
            fake_run({"auc": 0.70}, seed=1),  # extra seeds: the seed-to-seed variation
            fake_run({"auc": 0.90}, seed=2),
        ]
    )
    monkeypatch.setattr(repro, "project_copy", lambda src, dest, case: dest)
    monkeypatch.setattr(repro, "run_pipeline", lambda copy_root, case, **kw: next(scripted))
    cal = repro.calibrate(
        syn, "anomaly_demo", work_dir=tmp_path / "w", repeats=2, seeds=[1, 2], executor="inprocess"
    )
    assert cal["spread"]["m"]["auc"] == pytest.approx(0.01)  # max - min of the reference and same-seed runs
    assert cal["tolerance"]["m"]["auc"] == pytest.approx(0.02)  # TOL_FACTOR x spread, fixed beforehand
    assert cal["deterministic"] is False and cal["extra_seeds"] == [1, 2] and cal["reference_seed"] == 0
    var = cal["seed_variation"]["m"]["auc"]  # the reference and the extra seeds: 0.80, 0.70, 0.90
    assert var["n"] == 3 and var["mean"] == pytest.approx(0.80) and var["sd"] == pytest.approx(0.1)
    lo, hi = var["prediction95"]
    assert lo < 0.5 and hi > 1.1  # t(0.975, 2) = 4.30: wide with three seeds, honestly so
    with pytest.raises(BenchRefused):
        repro.calibrate(syn, "anomaly_demo", work_dir=tmp_path / "w2", repeats=0)

    # ---- the comparison: four separate parts of a pure function over recorded documents
    this_machine = machine_info()
    reference = {
        "m": {"digest": "sha256:" + "aa" * 32, "summary": repro.record_summary(record_doc({"auc": 0.80}))}
    }
    files = {"uv_lock": "L", "params": "P", "device": "cpu", "contracts": {}}

    def compare(run: dict[str, Any], calibration: dict[str, Any] | None = None, **kw: Any) -> dict[str, Any]:
        calib = copy.deepcopy(calibration or cal)
        calib["calibrated_on"] = {k: this_machine.get(k) for k in repro.MACHINE_KEYS}
        return repro.compare(
            case="anomaly_demo",
            model="m",
            reference=reference,
            original_files=files,
            run=run,
            calibration=calib,
            machine=this_machine,
            contracts_root=tmp_path / "no-contracts",
            **kw,
        )

    exact = compare(fake_run({"auc": 0.80}))
    assert {k: v["verdict"] for k, v in exact["parts"].items()} == {
        "provenance": "same",
        "execution": "same",
        "metrics": "reproduced",
        "conclusions": "inconclusive",  # no evaluation contract to rank by: said, not assumed
    }
    assert exact["summary"] == "inconclusive"
    # within the calibrated tolerance: reproduced (here the primary-metric conclusion is unknown, so
    # the summary stays inconclusive); one metric part never decides the whole
    near = compare(fake_run({"auc": 0.815}))
    assert near["parts"]["metrics"]["verdict"] == "reproduced"
    # outside the tolerance but inside what seeds do to a run: a PyTorch-like nondeterminism case
    seedy = compare(fake_run({"auc": 0.95}))
    item = seedy["parts"]["metrics"]["items"][0]
    assert item["verdict"] == "within_seed_variation" and item["abs_diff"] > item["tolerance"]
    # outside both: not reproduced, and said per metric
    far = compare(fake_run({"auc": 1.5}))
    assert far["parts"]["metrics"]["verdict"] == "not_reproduced" and far["summary"] == "not_reproduced"
    assert "m.auc: not_reproduced" in far["parts"]["metrics"]["differences"]
    # a metric with no calibrated tolerance is inconclusive, never reproduced
    no_tol = copy.deepcopy(cal)
    no_tol["tolerance"]["m"]["auc"] = None
    assert compare(fake_run({"auc": 0.80}), no_tol)["parts"]["metrics"]["verdict"] == "inconclusive"
    # a tolerance calibrated on another machine cannot confirm a reproduction
    other_machine = copy.deepcopy(cal)
    out = repro.compare(
        case="anomaly_demo",
        model="m",
        reference=reference,
        original_files=files,
        run=fake_run({"auc": 0.80}),
        calibration={**other_machine, "calibrated_on": {"model": "Other1,1", "cpu": "other"}},
        machine=this_machine,
        contracts_root=tmp_path / "no-contracts",
    )
    assert out["parts"]["metrics"]["verdict"] == "inconclusive"
    assert out["parts"]["metrics"]["calibrated_on_same_machine"] is False
    # provenance differs (other lock, other code): not a reproduction, whatever the metrics are
    changed_lock = fake_run({"auc": 0.80})
    changed_lock["files"] = {**files, "uv_lock": "L2"}
    prov = compare(changed_lock)
    assert (
        prov["parts"]["provenance"]["verdict"] == "differs"
        and "uv_lock" in prov["parts"]["provenance"]["differences"]
    )
    assert prov["parts"]["metrics"]["verdict"] == "reproduced" and prov["summary"] == "not_a_reproduction"
    other_code = fake_run({"auc": 0.80})
    other_code["executed_code"] = {"files": 3, "differing": ["src/mlops_factory/x.py"], "equal": False}
    assert compare(other_code)["summary"] == "not_a_reproduction"
    # execution: a stage that did not run (cached or skipped) is not a retraining
    skipped = fake_run({"auc": 0.80}, ran=False)
    ex = compare(skipped)["parts"]["execution"]
    assert ex["verdict"] == "not_executed" and any("did not run" in d for d in ex["differences"])
    assert compare(skipped)["summary"] == "not_a_reproduction"
    reused = fake_run({"auc": 0.80})
    reused["records"]["m"]["summary"]["mlflow_run_reused"] = True
    assert compare(reused)["parts"]["execution"]["verdict"] == "not_executed"
    stale = fake_run({"auc": 0.80})
    stale["records"]["m"]["summary"]["started_at"] = "2001-01-01T00:00:00+00:00"
    assert any("predates" in p for p in compare(stale)["parts"]["execution"]["fresh_problems"])
    # a frozen candidate adds its own lock, contracts and trial key to the provenance and execution
    cand = {"uv_lock": "L", "contracts": {}, "trial_key": "tk-OTHER"}
    wc = compare(fake_run({"auc": 0.80}), candidate=cand)
    assert wc["parts"]["execution"]["verdict"] == "differs"
    assert "candidate_trial_key" in wc["parts"]["execution"]["differences"]

    # ---- the real thing on a small trained project: calibrate, then reproduce in a fresh copy
    root, candidate = trained_anomaly(tmp_path / "real")
    monkeypatch.undo()
    paths = FactoryPaths(root)
    cal_digest, cal_rep = measure.run_calibration(
        paths, "anomaly_demo", profile=LITE, repeats=2, seeds=[1, 2], executor="inprocess"
    )
    cr = cal_rep["results"]
    assert cr["rule"].startswith("tolerance = max(") and cr["reference_seed"] == 0
    assert all(isinstance(v, float) and v > 0 for m in cr["tolerance"].values() for v in m.values())
    assert cr["deterministic"] is True  # CPU, same lock and data: identical artifacts and metrics
    assert all(cr["artifacts_identical_same_seed"].values())
    assert [r["kind"] for r in cr["runs"]] == ["same_seed", "same_seed", "seed", "seed"]
    assert load_report(paths, cal_digest) == cal_rep
    rep_digest, rep = measure.run_reproduction(
        paths,
        "anomaly_demo",
        "iforest",
        calibration=cal_digest,
        profile=LITE,
        executor="inprocess",
        candidate=candidate,
        keep=True,
    )
    res = rep["results"]
    parts = {k: v["verdict"] for k, v in res["parts"].items()}
    assert parts == {
        "provenance": "same",
        "execution": "same",
        "metrics": "reproduced",
        "conclusions": "same",
    }
    assert res["summary"] == "reproduced" and res["calibration"]["digest"] == cal_digest
    names = {i["name"] for i in res["parts"]["provenance"]["items"]}
    assert {"code_digest", "uv_lock", "device", "executed_code", "candidate_uv_lock"} <= names
    assert res["parts"]["execution"]["fresh"] is True and res["parts"]["execution"]["all_ran"] is True
    assert any(
        k["name"] == "candidate_trial_key" and k["equal"] for k in res["parts"]["execution"]["trial_keys"]
    )
    # the retraining is a new run: other record, same metrics; the original was only read
    for m, old in res["reference"].items():
        assert res["run"]["records"][m]["digest"] != old["digest"]
    # the copy never held the holdout: only symlinks stood in for the digest check, and they are gone
    kept = Path(res["run"]["copy_kept"])
    assert kept.is_dir() and kept.resolve() != root.resolve()
    assert not any(p.is_symlink() for p in kept.rglob("*")) and not list(kept.rglob("acceptance*.parquet"))
    assert not (kept / ".factory" / "operator").exists() or not any(
        (kept / ".factory" / "operator").rglob("*.*")
    )
    shutil.rmtree(kept, ignore_errors=True)
    assert "Air temperature" not in canonical_bytes(rep).decode()
    # a reproduction is refused unless its calibration was made for this reference run, beforehand
    with pytest.raises(repro.ReproductionRefused):
        measure.run_reproduction(
            paths, "anomaly_demo", "nope", calibration=cal_digest, profile=LITE, executor="inprocess"
        )
    forged = copy.deepcopy(cal_rep)
    forged["results"]["reference"]["iforest"]["digest"] = "sha256:" + "00" * 32
    with pytest.raises(repro.ReproductionRefused):
        repro.reproduce(
            root,
            "anomaly_demo",
            "iforest",
            calibration=("sha256:" + "01" * 32, forged),
            work_dir=tmp_path / "x",
        )
    late = copy.deepcopy(cal_rep)
    late["created_at"] = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    with pytest.raises(repro.ReproductionRefused):
        repro.reproduce(
            root,
            "anomaly_demo",
            "iforest",
            calibration=("sha256:" + "02" * 32, late),
            work_dir=tmp_path / "y",
        )
    # a copy may not be the project, contain it, or sit inside it outside .factory/bench
    with pytest.raises(repro.ReproductionRefused):
        repro.project_copy(root, root, "anomaly_demo")
    with pytest.raises(repro.ReproductionRefused):
        repro.project_copy(root, root / "inside", "anomaly_demo")
    # the Markdown rendering says the same as the reports (parts, verdicts, calibration digest)
    md = render_markdown([(rep_digest, rep)])
    assert "**reproduced**" in md and cal_digest in md and "provenance" in md and "conclusions" in md
    with_bodies = make_bodies([{"a": 1}, {"a": 2}], records_per_request=2)
    assert with_bodies[1] == {"records_per_request": 2, "distinct_bodies": 1}
    assert (
        build_report("load", case="anomaly_demo", candidate=None, machine={}, conditions={}, results={})[
            "kind"
        ]
        == "load"
    )
    assert datetime.fromisoformat(rep["created_at"]) > datetime.fromisoformat(cal_rep["created_at"])
