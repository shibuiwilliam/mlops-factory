"""Measurements as reports: load, phases, calibration, reproduction (Q03). The CLI calls these.

Every function returns `(digest, report)` after `report.save_report` stored the report under
`.factory/reports/bench/`. The machine, the profile and the load average before and after are part of
every report; SLO verdicts (load, phases) name the deployment contract version they were judged under.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from mlops_factory.bench import machine as mach
from mlops_factory.bench.load import BenchRefused, LoadSpec, predict_url, run_load
from mlops_factory.bench.report import build_report, save_report
from mlops_factory.bench.slo import contract_ref, judge
from mlops_factory.paths import FactoryPaths
from mlops_factory.profiles import Profile


def _conditions(
    profile: Profile, before: list[float] | None, info: dict[str, Any], **extra: Any
) -> dict[str, Any]:
    return {
        "profile": profile.name,
        "thread_caps": profile.thread_env.get("OMP_NUM_THREADS"),
        "quiet": mach.quiet(before, mach.load_avg(), info.get("cores_logical")),
        **extra,
    }


def current_candidate(paths: FactoryPaths, case: str) -> str:
    from mlops_factory.runtime import releases

    rec = releases.current_record(paths, case)
    if rec is None:
        raise BenchRefused(f"{case} has no recorded release; name the candidate")
    return str(rec.candidate)


def measure_load(
    paths: FactoryPaths,
    case: str,
    *,
    base_url: str,
    mode: str,
    profile: Profile,
    candidate: str | None = None,
    bodies: Sequence[bytes] | None = None,
    input_info: dict[str, Any] | None = None,
    rate_rps: float | None = None,
    duration_s: float | None = None,
    warmup_s: float = 10.0,
    concurrency: int = 4,
    timeout_s: float = 10.0,
    rows: int = 256,
    records_per_request: int = 1,
    rss: bool = True,
    notes: Sequence[str] = (),
) -> tuple[str, dict[str, Any]]:
    """Open-loop load (rate and duration default to the contract's `load_rps` / `load_seconds`)."""
    from mlops_factory.bench.inputs import bodies as make_bodies
    from mlops_factory.bench.inputs import dev_requests
    from mlops_factory.bench.phases import RssSampler, factory_processes

    ref = contract_ref(paths.root, case)
    spec = LoadSpec(
        rate_rps=float(rate_rps if rate_rps is not None else ref.slo["load_rps"]),
        duration_s=float(duration_s if duration_s is not None else ref.slo["load_seconds"]),
        warmup_s=warmup_s,
        concurrency=concurrency,
        timeout_s=timeout_s,
    )
    spec.check()
    url = predict_url(base_url, mode=mode, case=case)
    if bodies is None:
        if candidate is None:
            candidate = current_candidate(paths, case)
        records, source = dev_requests(paths, candidate, limit=rows)
        body_list, shape = make_bodies(records, records_per_request=records_per_request)
        del records
        input_info = {"source": source, **shape}
    else:
        body_list = list(bodies)
        input_info = {"source": "caller-supplied bodies", **dict(input_info or {})}
    info = mach.machine_info()
    before = mach.load_avg()
    procs = factory_processes(paths) if rss else []
    sampler = RssSampler(procs) if procs else None
    if sampler is not None:
        with sampler:
            result = run_load(url, body_list, spec)
    else:
        result = run_load(url, body_list, spec)
    result["target"]["mode"] = mode
    result["input"].update(input_info)
    results: dict[str, Any] = {"load": result}
    if sampler is not None:
        results["rss"] = sampler.result(profile)
    else:
        results["rss"] = {
            "measured": False,
            "why": "no runtime process of this project is running" if rss else "disabled",
        }
    report = build_report(
        "load",
        case=case,
        candidate=candidate,
        machine=info,
        conditions=_conditions(profile, before, info),
        results=results,
        slo=judge(ref, load=result, rollback=None),
        notes=list(notes),
    )
    digest, _ = save_report(paths, report)
    return digest, report


def measure_phases(
    paths: FactoryPaths,
    case: str,
    *,
    candidate: str,
    port: int,
    profile: Profile,
    warm_requests: int = 50,
    warm_warmup: int = 5,
    batch_rows: int = 1000,
    chunk_rows: int = 1000,
    rollback_ops: Sequence[str] | None = None,
    cold: bool = True,
    batch: bool = True,
    ready_timeout_s: float = 300.0,
    notes: Sequence[str] = (),
) -> tuple[str, dict[str, Any]]:
    """Cold load, warm predict (with the worker's RSS), batch, rollback records and storage."""
    from mlops_factory.bench.inputs import bodies as make_bodies
    from mlops_factory.bench.inputs import dev_requests
    from mlops_factory.bench.phases import (
        RssSampler,
        batch_throughput,
        bench_dir,
        child_env,
        cold_load,
        rollback_records,
        storage,
        warm_predict,
        worker_argv,
    )
    from mlops_factory.tracking.server import port_in_use

    ref = contract_ref(paths.root, case)
    info = mach.machine_info()
    before = mach.load_avg()
    records, source = dev_requests(paths, candidate, limit=max(batch_rows, 64))
    results: dict[str, Any] = {"inputs": source}
    if cold:
        if port_in_use("127.0.0.1", port):
            raise BenchRefused(f"port {port} is in use; whatever holds it was not touched")
        base = f"http://127.0.0.1:{port}"
        sp, cl = cold_load(
            worker_argv(candidate, port),
            env=child_env(paths, profile),
            cwd=paths.root,
            base_url=base,
            expect_candidate=candidate,
            log=bench_dir(paths) / "logs" / f"worker-{port}.log",
            timeout_s=ready_timeout_s,
        )
        try:
            results["cold_load"] = cl
            if cl.get("state") == "ready":
                body_list, shape = make_bodies(records[:64])
                sampler = RssSampler([sp.as_proc("bench-worker")])
                with sampler:
                    wp = warm_predict(base + "/v1/predict", body_list, n=warm_requests, warmup=warm_warmup)
                wp["input"] = shape
                results["warm_predict"] = wp
                results["worker_rss"] = sampler.result(profile)
        finally:
            results.setdefault("cold_load", {})["exit_code_after_stop"] = sp.stop()
    if batch:
        results["batch"] = batch_throughput(
            paths,
            case=case,
            candidate=candidate,
            records=records[:batch_rows],
            profile=profile,
            chunk_rows=chunk_rows,
        )
    del records
    rbs = rollback_records(paths, case, op_ids=rollback_ops)
    results["rollback"] = rbs
    results["rollback_judged"] = rbs[-1] if rbs else None
    results["storage"] = storage(paths, profile)
    report = build_report(
        "phases",
        case=case,
        candidate=candidate,
        machine=info,
        conditions=_conditions(profile, before, info),
        results=results,
        slo=judge(ref, load=None, rollback=results["rollback_judged"]),
        notes=list(notes),
    )
    digest, _ = save_report(paths, report)
    return digest, report


def run_calibration(
    paths: FactoryPaths,
    case: str,
    *,
    profile: Profile,
    work_dir: Path | None = None,
    repeats: int = 2,
    seeds: Sequence[int] | None = None,
    executor: str = "temporal",
    keep: bool = False,
    notes: Sequence[str] = (),
) -> tuple[str, dict[str, Any]]:
    from mlops_factory.bench.repro import calibrate

    info = mach.machine_info()
    before = mach.load_avg()
    wd = work_dir or _work_dir(paths)
    res = calibrate(paths.root, case, work_dir=wd, repeats=repeats, seeds=seeds, executor=executor, keep=keep)
    report = build_report(
        "calibration",
        case=case,
        candidate=None,
        machine=info,
        conditions=_conditions(profile, before, info, executor=executor),
        results=res,
        notes=list(notes),
    )
    digest, _ = save_report(paths, report)
    return digest, report


def run_reproduction(
    paths: FactoryPaths,
    case: str,
    model: str,
    *,
    calibration: str,
    profile: Profile,
    work_dir: Path | None = None,
    executor: str = "temporal",
    candidate: str | None = None,
    keep: bool = False,
    notes: Sequence[str] = (),
) -> tuple[str, dict[str, Any]]:
    from mlops_factory.bench.report import load_report
    from mlops_factory.bench.repro import reproduce

    cal = load_report(paths, calibration)
    info = mach.machine_info()
    before = mach.load_avg()
    wd = work_dir or _work_dir(paths)
    res = reproduce(
        paths.root,
        case,
        model,
        calibration=(calibration, cal),
        work_dir=wd,
        executor=executor,
        candidate=candidate,
        keep=keep,
    )
    report = build_report(
        "reproduction",
        case=case,
        candidate=candidate,
        machine=info,
        conditions=_conditions(profile, before, info, executor=executor),
        results=res,
        notes=list(notes),
    )
    digest, _ = save_report(paths, report)
    return digest, report


def _work_dir(paths: FactoryPaths) -> Path:
    import secrets

    return paths.factory / "bench" / "repro" / secrets.token_hex(6)
