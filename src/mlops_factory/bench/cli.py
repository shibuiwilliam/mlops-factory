"""`factory bench ...` commands (Q03). `cli/main.py` mounts them: `app.add_typer(bench_app, name="bench")`.

    factory bench load --case anomaly_demo [--target router|worker] [--url http://127.0.0.1:8000]
        [--candidate sha256:...] [--rate R] [--duration S] [--warmup 10] [--concurrency 4]
        [--timeout-s 10] [--rows 256] [--records-per-request 1] [--profile lite] [--no-rss]
    factory bench phases --case anomaly_demo --candidate sha256:... [--port 8150] [--warm-requests 50]
        [--batch-rows 1000] [--chunk-rows 1000] [--rollback-op OP]... [--no-cold] [--no-batch]
    factory bench calibrate --case anomaly_demo [--repeats 2] [--seed 1 --seed 2]
        [--executor temporal|inprocess] [--keep]
    factory bench reproduce --case anomaly_demo --model iforest --calibration sha256:...
        [--candidate sha256:...]
        [--executor temporal|inprocess] [--keep]
    factory bench judge --report sha256:... [--contract contracts/cases/<case>/history/deployment.vN.yaml]
    factory bench show --report sha256:...
    factory bench render --report sha256:... [--report ...] --out docs/dev/report/q03-<name>.md [--title T]

Also runnable as `python -m mlops_factory.bench.cli ...`. The project root is resolved like every other
command. `--rate`/`--duration` default to the case's deployment contract (`slo.load_rps`,
`slo.load_seconds`); the profile defaults to the one `make setup` recorded. Every command prints one
JSON object (digests, paths, verdicts; never a record). Heavy imports happen inside the commands.

Exit codes: 0 report written (load/phases: no SLO missed; reproduce: reproduced), 1 the measurement
could not be made (a worker that never became ready, a failed run), 3 project boundary error,
4 report written with a missed SLO (or a reproduction that is not `reproduced`), 64 refused (non-loopback
target, impossible spec, a report judged under another contract version, an inconsistent report).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer

from mlops_factory.cli.case_args import case_callback
from mlops_factory.paths import FactoryPaths, ProjectRootError, find_project_root

EXIT_OK, EXIT_FAIL, EXIT_BOUNDARY, EXIT_MISSED, EXIT_REFUSED = 0, 1, 3, 4, 64

bench_app = typer.Typer(no_args_is_help=True, help="load, phase and reproduction measurements (Q03)")

CaseOpt = Annotated[str, typer.Option("--case", "-c", help="case id (<case>_demo)", callback=case_callback())]
ProfileOpt = Annotated[
    str | None, typer.Option("--profile", help="lite|standard|extended (default: recorded)")
]
ExecOpt = Annotated[str, typer.Option("--executor", help="temporal (as `factory pipeline run`) or inprocess")]


@bench_app.callback()
def _bench() -> None:
    """Benchmarks and reproducibility (Q03): open-loop load, phases, SLO verdicts, retraining."""


def _paths() -> FactoryPaths:
    try:
        return FactoryPaths(find_project_root())
    except ProjectRootError as exc:
        typer.echo(f"project boundary error: {exc}", err=True)
        raise typer.Exit(EXIT_BOUNDARY) from exc


def _emit(obj: Any) -> None:
    typer.echo(json.dumps(obj, indent=1, ensure_ascii=False, sort_keys=True))


def _profile(paths: FactoryPaths, name: str | None) -> Any:
    from mlops_factory.obs.dashboard.snapshot import resolve_profile
    from mlops_factory.profiles import get_profile

    chosen, _source = resolve_profile(paths, name)
    try:
        return get_profile(chosen)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(EXIT_REFUSED) from exc


def _rel(paths: FactoryPaths, digest: str) -> str:
    from .report import report_path

    return report_path(paths, digest).relative_to(paths.root).as_posix()


def _verdicts(report: dict[str, Any]) -> dict[str, str]:
    return {k: v["verdict"] for k, v in report.get("slo", {}).get("verdicts", {}).items()}


def _refused(exc: Exception) -> typer.Exit:
    _emit({"state": "refused", "reason": str(exc)})
    return typer.Exit(EXIT_REFUSED)


@bench_app.command("load")
def load_cmd(
    case: CaseOpt,
    target: Annotated[str, typer.Option("--target", help="router or worker")] = "router",
    url: Annotated[str | None, typer.Option("--url", help="base URL (loopback only)")] = None,
    candidate: Annotated[str | None, typer.Option("--candidate", help="default: the current release")] = None,
    rate: Annotated[float | None, typer.Option("--rate", help="req/s (default: contract load_rps)")] = None,
    duration: Annotated[
        float | None, typer.Option("--duration", help="s (default: contract load_seconds)")
    ] = None,
    warmup: Annotated[float, typer.Option("--warmup", help="warm-up seconds (excluded)")] = 10.0,
    concurrency: Annotated[int, typer.Option("--concurrency")] = 4,
    timeout_s: Annotated[float, typer.Option("--timeout-s")] = 10.0,
    rows: Annotated[int, typer.Option("--rows", help="dev rows to cycle through")] = 256,
    records_per_request: Annotated[int, typer.Option("--records-per-request")] = 1,
    profile: ProfileOpt = None,
    no_rss: Annotated[bool, typer.Option("--no-rss")] = False,
) -> None:
    """Open-loop load against the router or a worker, judged under the deployment contract."""
    from .load import BenchRefused
    from .measure import measure_load

    paths = _paths()
    prof = _profile(paths, profile)
    base = url or ("http://127.0.0.1:8000" if target == "router" else "http://127.0.0.1:8101")
    try:
        digest, rep = measure_load(
            paths,
            case,
            base_url=base,
            mode=target,
            profile=prof,
            candidate=candidate,
            rate_rps=rate,
            duration_s=duration,
            warmup_s=warmup,
            concurrency=concurrency,
            timeout_s=timeout_s,
            rows=rows,
            records_per_request=records_per_request,
            rss=not no_rss,
        )
    except BenchRefused as exc:
        raise _refused(exc) from exc
    lat = rep["results"]["load"]["latency_ms"]
    _emit(
        {
            "report": digest,
            "path": _rel(paths, digest),
            "n": lat.get("n"),
            "p50_ms": lat.get("p50_ms"),
            "p95_ms": lat.get("p95_ms"),
            "server_error_rate": rep["results"]["load"]["server_error_rate"],
            "verdicts": _verdicts(rep),
            "contract": rep["slo"]["contract"]["digest"],
        }
    )
    raise typer.Exit(EXIT_MISSED if rep["slo"]["missed"] else EXIT_OK)


@bench_app.command("phases")
def phases_cmd(
    case: CaseOpt,
    candidate: Annotated[str, typer.Option("--candidate", help="frozen candidate digest")],
    port: Annotated[int, typer.Option("--port", help="a free loopback port for the cold-load worker")] = 8150,
    warm_requests: Annotated[int, typer.Option("--warm-requests")] = 50,
    batch_rows: Annotated[int, typer.Option("--batch-rows")] = 1000,
    chunk_rows: Annotated[int, typer.Option("--chunk-rows")] = 1000,
    rollback_op: Annotated[
        list[str] | None, typer.Option("--rollback-op", help="judge this rollback")
    ] = None,
    no_cold: Annotated[bool, typer.Option("--no-cold")] = False,
    no_batch: Annotated[bool, typer.Option("--no-batch")] = False,
    profile: ProfileOpt = None,
) -> None:
    """Cold load, warm predict, batch, rollback (controller records), RSS and storage, separately."""
    from .load import BenchRefused
    from .measure import measure_phases

    paths = _paths()
    prof = _profile(paths, profile)
    try:
        digest, rep = measure_phases(
            paths,
            case,
            candidate=candidate,
            port=port,
            profile=prof,
            warm_requests=warm_requests,
            batch_rows=batch_rows,
            chunk_rows=chunk_rows,
            rollback_ops=rollback_op or None,
            cold=not no_cold,
            batch=not no_batch,
        )
    except BenchRefused as exc:
        raise _refused(exc) from exc
    res = rep["results"]
    _emit(
        {
            "report": digest,
            "path": _rel(paths, digest),
            "cold_load": {
                k: res.get("cold_load", {}).get(k) for k in ("state", "cold_load_s", "first_livez_s")
            },
            "warm_p95_ms": res.get("warm_predict", {}).get("latency_ok_ms", {}).get("p95_ms"),
            "batch": {k: res.get("batch", {}).get(k) for k in ("state", "rows", "wall_s", "rows_per_s")},
            "rollbacks": len(res["rollback"]),
            "storage_bytes": res["storage"]["factory_bytes"],
            "verdicts": _verdicts(rep),
        }
    )
    failed = (not no_cold and res.get("cold_load", {}).get("state") != "ready") or (
        not no_batch and res.get("batch", {}).get("state") != "completed"
    )
    raise typer.Exit(EXIT_FAIL if failed else EXIT_MISSED if rep["slo"]["missed"] else EXIT_OK)


@bench_app.command("calibrate")
def calibrate_cmd(
    case: CaseOpt,
    repeats: Annotated[int, typer.Option("--repeats", help="same-seed retrainings")] = 2,
    seed: Annotated[
        list[int] | None, typer.Option("--seed", help="extra seed (default: the contract's)")
    ] = None,
    executor: ExecOpt = "temporal",
    keep: Annotated[bool, typer.Option("--keep", help="keep the project copies")] = False,
    profile: ProfileOpt = None,
) -> None:
    """Calibrate the reproduction tolerance from repeated runs and extra seeds (before reproducing)."""
    from .load import BenchRefused
    from .measure import run_calibration

    paths = _paths()
    prof = _profile(paths, profile)
    try:
        digest, rep = run_calibration(
            paths, case, profile=prof, repeats=repeats, seeds=seed or None, executor=executor, keep=keep
        )
    except BenchRefused as exc:
        raise _refused(exc) from exc
    res = rep["results"]
    _emit(
        {
            "report": digest,
            "path": _rel(paths, digest),
            "deterministic": res["deterministic"],
            "tolerance": res["tolerance"],
            "runs": len(res["runs"]),
        }
    )


@bench_app.command("reproduce")
def reproduce_cmd(
    case: CaseOpt,
    model: Annotated[str, typer.Option("--model", help="model directory, e.g. iforest")],
    calibration: Annotated[str, typer.Option("--calibration", help="calibration report digest")],
    candidate: Annotated[
        str | None, typer.Option("--candidate", help="frozen candidate to compare too")
    ] = None,
    executor: ExecOpt = "temporal",
    keep: Annotated[bool, typer.Option("--keep")] = False,
    profile: ProfileOpt = None,
) -> None:
    """Retrain in a fresh copy and compare provenance, execution, metrics and conclusions."""
    from .load import BenchRefused
    from .measure import run_reproduction

    paths = _paths()
    prof = _profile(paths, profile)
    try:
        digest, rep = run_reproduction(
            paths,
            case,
            model,
            calibration=calibration,
            profile=prof,
            executor=executor,
            candidate=candidate,
            keep=keep,
        )
    except BenchRefused as exc:
        raise _refused(exc) from exc
    res = rep["results"]
    _emit(
        {
            "report": digest,
            "path": _rel(paths, digest),
            "summary": res["summary"],
            "parts": {k: v["verdict"] for k, v in res["parts"].items()},
        }
    )
    raise typer.Exit(EXIT_OK if res["summary"] == "reproduced" else EXIT_MISSED)


@bench_app.command("judge")
def judge_cmd(
    report: Annotated[str, typer.Option("--report", help="report digest")],
    contract: Annotated[
        Path | None, typer.Option("--contract", help="contract file (default: current)")
    ] = None,
) -> None:
    """Re-check a report's verdicts under the contract version it names (another version is refused)."""
    from .load import BenchRefused
    from .report import load_report
    from .slo import rejudge

    paths = _paths()
    try:
        rep = load_report(paths, report)
        again = rejudge(rep, paths.root, path=None if contract is None else contract.resolve())
    except BenchRefused as exc:
        raise _refused(exc) from exc
    _emit(
        {
            "report": report,
            "contract": again["contract"]["digest"],
            "verdicts": {k: v["verdict"] for k, v in again["verdicts"].items()},
            "consistent": True,
        }
    )


@bench_app.command("show")
def show_cmd(report: Annotated[str, typer.Option("--report", help="report digest")]) -> None:
    """Print a stored report (verified against its digest)."""
    from .load import BenchRefused
    from .report import load_report

    paths = _paths()
    try:
        _emit(load_report(paths, report))
    except BenchRefused as exc:
        raise _refused(exc) from exc


@bench_app.command("render")
def render_cmd(
    report: Annotated[list[str], typer.Option("--report", help="report digest (repeatable)")],
    out: Annotated[Path, typer.Option("--out", help="Markdown file to write")],
    title: Annotated[str, typer.Option("--title")] = "Q03 measurements",
) -> None:
    """Render stored reports as a short Markdown section (e.g. for docs/dev/report/)."""
    from .load import BenchRefused
    from .report import load_report, render_markdown

    paths = _paths()
    try:
        reps = [(d, load_report(paths, d)) for d in report]
    except BenchRefused as exc:
        raise _refused(exc) from exc
    target = out if out.is_absolute() else Path.cwd() / out
    try:
        target.resolve().relative_to(paths.root.resolve())
    except ValueError as exc:
        raise _refused(BenchRefused(f"{out} is outside the project")) from exc
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_markdown(reps, title=title), encoding="utf-8")
    _emit({"written": target.resolve().relative_to(paths.root.resolve()).as_posix(), "reports": report})


def main() -> None:
    bench_app(prog_name="factory bench")


if __name__ == "__main__":
    main()
