"""`factory` CLI (H01). Makefile targets are thin wrappers around these commands.

Every command runs from the project root. Entry points that later tasks
implement exit with code 69 and name the task, instead of pretending to work.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from mlops_factory.bench.cli import bench_app
from mlops_factory.caseargs import case_callback
from mlops_factory.cli import panels
from mlops_factory.cli.discovery import register_commands
from mlops_factory.harness.crash_matrix import matrix_cmd
from mlops_factory.layout import STATUS_DOC
from mlops_factory.paths import FactoryPaths, ProjectRootError, find_project_root
from mlops_factory.profiles import PROFILES, get_profile
from mlops_factory.report.cli import report_app

EXIT_FAIL, EXIT_USAGE, EXIT_NOT_IMPLEMENTED = 1, 64, 69
ASSET_FETCH_TIMEOUT_S = 3600.0  # `factory fetch`: time limit of one registered asset (DataSource, P04)

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    help="MLOps Factory control CLI",
)
task_app = typer.Typer(no_args_is_help=True, help="task definitions, verification and status")
schema_app = typer.Typer(no_args_is_help=True, help="JSON Schema export and drift check")
app.add_typer(task_app, name="task")
app.add_typer(schema_app, name="schema")
fixtures_app = typer.Typer(no_args_is_help=True, help="seed-fixed small fixtures (H03)")
scenarios_app = typer.Typer(no_args_is_help=True, help="failure-injection scenario catalog (H03)")
app.add_typer(fixtures_app, name="fixtures")
app.add_typer(scenarios_app, name="scenarios")
scenarios_app.command("matrix")(matrix_cmd)  # Q01
app.add_typer(bench_app, name="bench")  # Q03
app.add_typer(report_app, name="report")  # Q04
data_app = typer.Typer(no_args_is_help=True, help="data splits and EDA (D02/D03)")
app.add_typer(data_app, name="data")


@data_app.command("split")
def data_split(case: Case = "all", profile: Profile = "lite") -> None:
    """Validate the raw data, apply the fixed split rules, run leakage gates, write manifests (D02)."""
    from mlops_factory.data.build import build_case
    from mlops_factory.data.cases import BUILDERS

    root = _root()
    cases = list(BUILDERS) if case == "all" else [case]
    if any(c not in BUILDERS for c in cases):
        typer.echo(f"unknown case {case!r}", err=True)
        raise typer.Exit(EXIT_USAGE)
    for c in cases:
        out = build_case(root, c, profile=_profile(profile))
        typer.echo(
            f"{c:<15} {json.dumps(out['counts'], sort_keys=True)} excl={json.dumps(out['exclusions'])}"
        )


@data_app.command("eda")
def data_eda(case: Case = "all") -> None:
    """Profile train/dev (never acceptance) into JSON/HTML/PNG and the data card (D03)."""
    from mlops_factory.data.cases import BUILDERS
    from mlops_factory.data.eda import run_eda

    root = _root()
    cases = list(BUILDERS) if case == "all" else [case]
    for c in cases:
        rep = run_eda(root, c)
        typer.echo(f"{c:<15} splits={','.join(rep['splits'])} -> .factory/reports/eda/{c}/report.html")


pipe_app = typer.Typer(no_args_is_help=True, help="case pipelines: Temporal workflows (J04; DVC is retired)")
app.add_typer(pipe_app, name="pipeline")


@pipe_app.command("init")
def pipeline_init() -> None:
    """Render pipelines/<case>/{params.yaml,pipeline.yaml} for the six cases (no DVC)."""
    from mlops_factory.pipelines.runner import CASE_PARAMS, render

    root = _root()
    for c in CASE_PARAMS:
        typer.echo(f"rendered {render(root, c).relative_to(root)}")


@pipe_app.command("run")
def pipeline_run(
    case: Case = "anomaly_demo",
    profile: Profile = "lite",
    retry_failed: Annotated[
        bool, typer.Option("--retry-failed", help="new attempt of a failed run (cause classified)")
    ] = False,
) -> None:
    """Run one case's pipeline workflow (Temporal); report ran stages and cache hits.

    Without `factory temporal start` and `factory temporal worker`, a dev server and a worker are started
    for this run and stopped again."""
    from mlops_factory.pipelines.runner import PipelineBusy, run

    root = _root()
    try:
        rec = run(
            root, case, profile=_profile(profile), retry_failed=retry_failed, install_signal_handlers=True
        )
    except PipelineBusy as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(EXIT_FAIL) from exc
    keys = ("exit_code", "workflow_id", "disposition", "state", "ran", "cache_hits", "wall_seconds")
    typer.echo(json.dumps({k: rec[k] for k in keys}))
    if rec["exit_code"] != 0:
        typer.echo(rec["stderr_tail"], err=True)
    raise typer.Exit(rec["exit_code"])  # 0, 75 (stopped by the kill switch) or 1


candidate_app = typer.Typer(no_args_is_help=True, help="frozen candidates (R02)")
lineage_app = typer.Typer(no_args_is_help=True, help="lineage queries (R02)")
app.add_typer(candidate_app, name="candidate")
app.add_typer(lineage_app, name="lineage")


@candidate_app.command("verify")
def candidate_verify(digest: str, data: Annotated[bool, typer.Option("--data")] = False) -> None:
    """Re-hash a frozen candidate's bundle (with --data also its data lineage)."""
    from mlops_factory.lineage.freeze import verify_candidate_any

    check = verify_candidate_any(FactoryPaths(_root()), digest, data=data)  # v1 (M5) and v2 (M7) candidates
    out = {
        "candidate": check.digest,
        "object": check.object_digest,
        "ok": check.ok,
        "problems": list(check.problems),
        "data": [
            {
                "asset_id": c.asset_id,
                "verified": len(c.verified),
                "skipped": list(c.skipped),
                "problems": list(c.problems),
            }
            for c in check.data_checks
        ],
    }
    typer.echo(json.dumps(out, indent=2))
    raise typer.Exit(0 if check.ok else EXIT_FAIL)


@candidate_app.command("freeze")
def candidate_freeze(
    request_id: Annotated[str, typer.Option("--request-id")],
    reservation_id: Annotated[str, typer.Option("--reservation-id")],
    case: Case = "anomaly_demo",
    model: Annotated[
        str | None, typer.Option("--model", help="model directory (default: the case's DEFAULT_MODEL)")
    ] = None,
    profile: Profile = "lite",
) -> None:
    """Freeze one model of the last pipeline run into a candidate (any case with an adapter, ADR-0034)."""
    from mlops_factory.cases import CaseNotImplemented, case_module
    from mlops_factory.lineage.freeze import FreezeRefused

    try:
        pkg = case_module(case)
        candidate_mod = case_module(case, "candidate")
        pipeline_mod = case_module(case, "pipeline")
    except CaseNotImplemented:
        _not_implemented(f"candidate freeze --case {case}", "U02–U06")
    chosen = model or str(getattr(pkg, "DEFAULT_MODEL", "iforest" if case == "anomaly_demo" else ""))
    root = _root()
    try:
        fc = candidate_mod.freeze_candidate(
            root,
            chosen,
            pipeline_mod.open_tracking(root),
            request_id=request_id,
            budget_reservation_id=reservation_id,
            profile=_profile(profile),
        )
    except FreezeRefused as exc:
        typer.echo(json.dumps({"refused": exc.reason, "detail": exc.detail}), err=True)
        raise typer.Exit(EXIT_FAIL) from exc
    out = {
        "candidate": fc.digest,
        "object": fc.object_digest,
        "created": fc.created,
        "model_id": fc.manifest.model_id,
        "model_version": fc.manifest.run.mlflow_model_version,
        "inference_config": fc.manifest.inference_config,
    }
    typer.echo(json.dumps(out, indent=2))


@lineage_app.command("trace")
def lineage_trace(digest: str) -> None:
    """Upstream provenance of a candidate/evaluation/prediction/feedback digest down to raw data."""
    from mlops_factory.lineage.graph import build_graph, trace_to_raw

    g = build_graph(FactoryPaths(_root()))
    if digest not in g.nodes:
        typer.echo(f"{digest} is not in the lineage store", err=True)
        raise typer.Exit(EXIT_FAIL)
    prov = trace_to_raw(g, digest)
    typer.echo(json.dumps(prov.as_dict(), indent=2, ensure_ascii=False))
    raise typer.Exit(0 if prov.complete else EXIT_FAIL)


@lineage_app.command("dependents")
def lineage_dependents(digest: str, kind: Annotated[str, typer.Option()] = "candidate") -> None:
    """Documents of a kind that depend on a digest (e.g. candidates built on a raw asset)."""
    from mlops_factory.lineage.graph import build_graph, dependents

    g = build_graph(FactoryPaths(_root()))
    if digest not in g.nodes:
        typer.echo(f"{digest} is not in the lineage store", err=True)
        raise typer.Exit(EXIT_FAIL)
    typer.echo(json.dumps([n.as_dict() for n in dependents(g, digest, kind)], indent=2, ensure_ascii=False))


from mlops_factory.approval.cli import permit_app  # noqa: E402  (heavy imports are deferred inside)

app.add_typer(permit_app, name="permit")
agents_app = typer.Typer(
    no_args_is_help=True, help="instruction files for each coding agent from one source (G11)"
)
app.add_typer(agents_app, name="agents")


@agents_app.command("render")
def agents_render(
    check: Annotated[
        bool, typer.Option("--check", help="fail if a generated file differs; write nothing")
    ] = False,
    force: Annotated[bool, typer.Option("--force", help="overwrite a generated file edited by hand")] = False,
) -> None:
    """Write CLAUDE.md, AGENTS.md (and the agents' generated settings) from the one source (ADR-0080)."""
    from mlops_factory.agents import render

    root = _root()
    if check:
        try:
            problems = render.check(root)
        except (render.RenderError, OSError) as exc:
            problems = [f"the canon cannot be rendered: {exc}"]
        for line in problems:
            typer.echo(f"[FAIL] {line}")
        if problems:
            raise typer.Exit(EXIT_FAIL)
        typer.echo(f"[ok  ] generated files match {render.SOURCE}")
        return
    try:
        written = render.write(root, force=force)
    except (render.RenderError, OSError) as exc:
        typer.echo(f"render refused: {exc}", err=True)
        raise typer.Exit(EXIT_FAIL) from exc
    typer.echo("written: " + (", ".join(written) if written else "nothing (all current)"))


@agents_app.command("broker")
def agents_broker(
    agent: Annotated[str, typer.Option(help="the agent's name, recorded with its notes")] = "unknown",
) -> None:
    """Serve the broker's typed operations as MCP tools on stdio (G15). No person's operation is offered."""
    from mlops_factory.agents.mcp_broker import serve

    serve(_root(), agent=agent)


from mlops_factory.batch.cli import batch_app  # noqa: E402  (heavy imports are deferred inside)

app.add_typer(batch_app, name="batch")

from mlops_factory.release.cli import release_app  # noqa: E402  (heavy imports are deferred inside)

app.add_typer(release_app, name="release")

failures_app = typer.Typer(help="Recorded failures and their regressions (H05)", no_args_is_help=True)
app.add_typer(failures_app, name="failures")


@failures_app.command("check")
def failures_check() -> None:
    """Check the registry statically, then run every registered regression (each must pass)."""
    from mlops_factory.harness.failures import main as failures_main

    _root()
    raise typer.Exit(failures_main(["check"]))


@failures_app.command("list")
def failures_list() -> None:
    """List the recorded failures with their class and regression tests."""
    from mlops_factory.harness.failures import main as failures_main

    _root()
    raise typer.Exit(failures_main(["list"]))


@app.command()
def trace(task: str) -> None:
    """Write the bounded trace of a task's latest development loop (H05)."""
    from mlops_factory.harness.trace import main as trace_main

    _root()
    raise typer.Exit(trace_main(["loop", task]))


from mlops_factory.monitoring.drift.cli import drift_app  # noqa: E402  (heavy imports are deferred inside)

app.add_typer(drift_app, name="drift")

eval_app = typer.Typer(no_args_is_help=True, help="dev evaluation and threshold drafts (G01)")
app.add_typer(eval_app, name="eval")


@eval_app.command("propose-thresholds")
def eval_propose_thresholds(
    case: Case = "anomaly_demo",
    model: Annotated[
        str, typer.Option(help="the baseline model whose dev predictions are used")
    ] = "baseline",
    seed: Annotated[int, typer.Option()] = 0,
) -> None:
    """Draft absolute_floor / min_improvement / non-inferiority margins from DEV predictions only.

    Writes `.factory/reports/evaluation/<case>/threshold-proposal-v<N>.json` (aggregates only). The
    evaluation_owner decides the values and records them as a new contract version; this command
    never writes contracts/."""
    from mlops_factory.cases import CaseNotImplemented, case_module

    try:
        dev_inputs = case_module(case, "evaldata").dev_inputs
    except (CaseNotImplemented, AttributeError):
        _not_implemented(f"eval propose-thresholds --case {case}", "U02–U06")
    from mlops_factory.contracts.contracts import EvaluationContract
    from mlops_factory.contracts.registry import load_document
    from mlops_factory.evaluation.thresholds import (
        dev_row_ids_from_assignment,
        propose_thresholds,
        write_threshold_draft,
    )

    root = _root()
    paths = FactoryPaths(root)
    contract = load_document(root / f"contracts/cases/{case}/evaluation.yaml", expect=EvaluationContract)
    assert isinstance(contract, EvaluationContract)
    d = dev_inputs(root, model, contract)
    if case == "anomaly_demo":  # U01's DevInputs carries the frozen cut as two fields
        params = {"recall_at_alert_rate": {"alert_rate": d.alert_rate_cap, "threshold": d.threshold}}
    else:
        params = dict(getattr(d, "metric_params", None) or {})
    dev_ids = getattr(d, "dev_row_ids", None)
    proposal = propose_thresholds(
        contract,
        d.y_true,
        d.scores,
        split="dev",
        source=d.source,
        row_ids=d.row_ids,
        dev_row_ids=dev_ids
        if dev_ids is not None
        else dev_row_ids_from_assignment(paths.data / "splits" / case / "assignment.parquet"),
        paths=paths,
        slices=d.slices,
        clusters=getattr(d, "clusters", None),
        blocks=getattr(d, "blocks", None),
        days=getattr(d, "days", None),
        metric_params=params,
        seed=seed,
    )
    dest = write_threshold_draft(proposal, paths)
    typer.echo(json.dumps({"draft": str(dest.relative_to(root)), **proposal.to_document()}, indent=2))


mlflow_app = typer.Typer(no_args_is_help=True, help="loopback MLflow tracking server (R01)")
app.add_typer(mlflow_app, name="mlflow")


@mlflow_app.command("start")
def mlflow_start(
    port: Annotated[int, typer.Option()] = 5001,
    timeout: Annotated[float, typer.Option(help="readiness wait in seconds")] = 300.0,
) -> None:
    """Start the loopback-only MLflow server on .factory/mlflow/mlflow.db (idempotent)."""
    from mlops_factory.tracking.server import NotLoopback, ServerError, start_server

    paths = FactoryPaths(_root()).ensure()
    try:
        handle = start_server(paths.mlflow, port=port, ready_timeout_s=timeout)
    except (NotLoopback, ServerError) as exc:  # PortInUse/AlreadyRunning/StartTimeout are ServerError
        typer.echo(f"mlflow: {exc}", err=True)
        raise typer.Exit(EXIT_FAIL) from exc
    typer.echo(json.dumps(handle.describe(), sort_keys=True))


@mlflow_app.command("status")
def mlflow_status() -> None:
    from mlops_factory.tracking.server import server_status

    typer.echo(json.dumps(server_status(FactoryPaths(_root()).mlflow), sort_keys=True))


@mlflow_app.command("stop")
def mlflow_stop() -> None:
    """Stop the server only if pid, start time and ownership token match."""
    from mlops_factory.tracking.server import stop_server

    typer.echo(
        "stopped" if stop_server(FactoryPaths(_root()).mlflow) else "no factory MLflow server was running"
    )


@mlflow_app.command("reconcile")
def mlflow_reconcile(url: Annotated[str, typer.Option()] = "http://127.0.0.1:5001") -> None:
    """Replay queued tracking records and attach MLflow run ids to ledger jobs (X05)."""
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.tracking.mlflow_adapter import MlflowTracking

    paths = FactoryPaths(_root()).ensure()
    store = MlflowTracking.for_server(url, lock_dir=paths.locks / "tracking")
    with Ledger(paths.control_db) as led:
        rep = store.reconcile(led)
    typer.echo(json.dumps(rep.to_json(), sort_keys=True))
    raise typer.Exit(EXIT_FAIL if rep.unavailable or rep.conflicts else 0)


db_app = typer.Typer(no_args_is_help=True, help="control ledger maintenance (W04)")
app.add_typer(db_app, name="db")


@db_app.command("backup")
def db_backup() -> None:
    """Consistent online copy of .factory/control.sqlite into .factory/backups/."""
    from datetime import UTC, datetime

    from mlops_factory.control.db import backup
    from mlops_factory.control.ledger import Ledger

    root = _root()
    paths = FactoryPaths(root).ensure()
    with Ledger(paths.control_db) as led:
        dest = backup(
            led.conn, paths.backups / f"control-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.sqlite"
        )
        bad = led.verify_chain()
    typer.echo(
        f"backup: {dest.relative_to(root)} (audit chain {'ok' if not bad else f'BROKEN at {bad[:5]}'})"
    )
    raise typer.Exit(0 if not bad else EXIT_FAIL)


@db_app.command("verify")
def db_verify() -> None:
    """Check the append-only audit chain."""
    from mlops_factory.control.ledger import Ledger

    root = _root()
    with Ledger(FactoryPaths(root).ensure().control_db) as led:
        bad = led.verify_chain()
    typer.echo("audit chain ok" if not bad else f"audit chain broken at seq {bad[:20]}")
    raise typer.Exit(0 if not bad else EXIT_FAIL)


@app.command()
def reconcile() -> None:
    """Reconcile jobs, processes, artifacts and budget holds after a crash or restart (W04)."""
    from mlops_factory.control.budget import Budget
    from mlops_factory.control.dispatch import Controller
    from mlops_factory.control.executor import Executor
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.control.operations import registry

    root = _root()
    paths = FactoryPaths(root).ensure()
    with Ledger(paths.control_db) as led:
        budget = Budget(led)
        ctl = Controller(led, budget, Executor(led, paths, registry(), stop_flag=budget.stopped), owner="cli")
        ctl.acquire_lease()
        try:
            rep = ctl.reconcile()
        finally:
            ctl.release_lease()
    for job_id, action in rep.actions:
        typer.echo(f"{job_id}: {action}")
    typer.echo(f"{len(rep.actions)} action(s)")
    # J03 (ADR-0068): report-only ledger vs Temporal comparison; never restarts anything
    from mlops_factory.orchestration.reconcile import reconcile_for_cli

    for line in reconcile_for_cli(root):
        typer.echo(line)


@app.command()
def serve(
    candidate: Annotated[str, typer.Option(help="candidate digest sha256:<64 hex> (no aliases)")],
    port: Annotated[int, typer.Option(help="explicit 127.0.0.1 port, e.g. 8101 (Blue) / 8102 (Green)")],
    timeout_s: Annotated[float, typer.Option("--timeout-s")] = 10.0,
    max_concurrency: Annotated[int, typer.Option()] = 2,
    max_body_bytes: Annotated[int, typer.Option()] = 1 << 20,
    record_timeout_s: Annotated[
        float, typer.Option("--record-timeout-s", help="bound of one prediction record write (S02)")
    ] = 2.0,
) -> None:
    """Serve one frozen candidate on 127.0.0.1 (S01); every prediction is reserved and recorded in
    .factory/control.sqlite before its 200 (S02). Refuses tampered bundles and busy ports."""
    from mlops_factory.serving.worker import main as serve_main

    _root()
    argv = ["--candidate", candidate, "--port", str(port), "--timeout-s", str(timeout_s)]
    argv += ["--max-concurrency", str(max_concurrency), "--max-body-bytes", str(max_body_bytes)]
    argv += ["--record-timeout-s", str(record_timeout_s)]
    raise typer.Exit(serve_main(argv))


events_app = typer.Typer(no_args_is_help=True, help="prediction events (S02)")
app.add_typer(events_app, name="events")


@events_app.command("export")
def events_export(batch_size: Annotated[int, typer.Option()] = 5000) -> None:
    """Export recorded predictions as PredictionEvent JSONL under .factory/events/predictions/.

    Idempotent: a high-water mark in the ledger means a re-run exports nothing twice."""
    from mlops_factory.serving.events import main as events_main

    _root()
    raise typer.Exit(events_main(["--batch-size", str(batch_size)]))


@events_app.command("rotate-digest-key")
def events_rotate_digest_key(
    old_key_lost: Annotated[
        bool, typer.Option("--old-key-lost", help="the key file is gone for good (writes the lost marker)")
    ] = False,
) -> None:
    """Retire the record-digest key and create a new one (operator; restart the workers afterwards, S07)."""
    from mlops_factory.serving.records import main as records_main

    _root()
    raise typer.Exit(records_main(["rotate-digest-key", *(["--old-key-lost"] if old_key_lost else [])]))


def _root() -> Path:
    try:
        root = find_project_root()
    except ProjectRootError as exc:
        typer.echo(f"project boundary error: {exc}", err=True)
        raise typer.Exit(3) from exc
    os.chdir(root)
    return root


def _not_implemented(command: str, task: str) -> NoReturn:
    typer.echo(
        f"`factory {command}` is not implemented yet (planned in task {task}); see {STATUS_DOC}",
        err=True,
    )
    raise typer.Exit(EXIT_NOT_IMPLEMENTED)


def _profile(name: str) -> str:
    if name not in PROFILES:
        typer.echo(f"unknown profile {name!r}; choose from {sorted(PROFILES)}", err=True)
        raise typer.Exit(EXIT_USAGE)
    return name


Profile = Annotated[str, typer.Option("--profile", "-p", help="lite | standard | extended")]


# `--case`: `all` or a case id in use; an old name is refused with a hint, exit 64 (V17, ADR-0086).
# `caseargs.py` is the one helper every command line that takes a case uses.
_case_option = case_callback(allow_all=True)


Case = Annotated[
    str, typer.Option("--case", "-c", help="case id (<case>_demo) or 'all'", callback=_case_option)
]


@app.command()
def doctor(
    profile: Profile = "lite",
    json_out: Annotated[bool, typer.Option("--json")] = False,
    write_evidence: bool = False,
) -> None:
    """Diagnose the Mac, project boundary, ports, devices and toolchain."""
    from mlops_factory import doctor as doc

    _root()
    args = ["--profile", _profile(profile)] + (["--json"] if json_out else [])
    args += ["--write-evidence"] if write_evidence else []
    raise typer.Exit(doc.main(args))


@app.command()
def setup(profile: Profile = "lite") -> None:
    """Post-sync setup: runtime layout, environment record.

    `make setup` runs `uv sync --frozen` first (network: PyPI)."""
    root = _root()
    prof = get_profile(_profile(profile))
    paths = FactoryPaths(root).ensure()
    (paths.runtime / "profile.json").write_text(json.dumps(prof.as_dict(), indent=2))
    typer.echo(f"runtime layout ready under {paths.factory.relative_to(root)}/ (profile {prof.name})")


def _run_check(name: str, argv: list[str], root: Path) -> tuple[str, int, float, str]:
    from contextlib import nullcontext

    from mlops_factory.harness.tasks import NOT_STARTED_EXIT, child_env, ty_env

    t0 = time.perf_counter()
    try:
        # the type check never reads a user-level ty or git configuration (I11 review: it could switch ty off)
        with ty_env() if name == TYPE_CHECK_STEP else nullcontext(child_env()) as env:
            proc = subprocess.run(argv, cwd=root, env=env, capture_output=True, text=True)
    except OSError as exc:  # the tool could not be started: a failed step, not a crash of the gate
        return name, NOT_STARTED_EXIT, time.perf_counter() - t0, f"not started: {Path(argv[0]).name}: {exc}"
    return name, proc.returncode, time.perf_counter() - t0, (proc.stdout + proc.stderr)[-3000:]


TYPE_CHECK_STEP = "ty"


@app.command()
def check(
    workers: Annotated[str, typer.Option(help="pytest-xdist workers")] = "auto",
    fast: Annotated[bool, typer.Option(help="skip the type check (ty)")] = False,
    static: Annotated[
        bool,
        typer.Option("--static", help="format, lint, types, schema only; no pytest (--workers is ignored)"),
    ] = False,
) -> None:
    """format/lint/type/schema/docs + fast unit/property tests. No network."""
    from mlops_factory.contracts.tasks import OFFLINE_MARKER_EXPR
    from mlops_factory.loops.checks import has_type_check_config

    root = _root()
    py = sys.executable
    ruff = shutil.which("ruff", path=str(Path(py).parent)) or "ruff"
    ty = shutil.which("ty", path=str(Path(py).parent)) or "ty"
    with tempfile.TemporaryDirectory() as tmp:
        steps: list[tuple[str, list[str]]] = [
            ("ruff-format", [ruff, "format", "--check", "src", "tests"]),
            ("ruff-lint", [ruff, "check", "src", "tests"]),
            ("schema-drift", [py, "-m", "mlops_factory.cli.main", "schema", "check", "--tmp", tmp]),
            (
                "pytest-fast",
                [
                    py,
                    "-m",
                    "pytest",
                    "-q",
                    "-n",
                    workers,
                    "-m",
                    OFFLINE_MARKER_EXPR,
                    "tests/unit",
                    "tests/property",
                ],
            ),
        ]
        if static:
            steps = [step for step in steps if step[0] != "pytest-fast"]
        if not fast:
            # ty with the project's [tool.ty] (I11, ADR-0078); ruff-lint carries the annotation rules
            steps.insert(2, (TYPE_CHECK_STEP, [ty, "check", "--output-format", "concise"]))
        no_config = "no type-check configuration ([tool.ty] in pyproject.toml or ty.toml): not skipped"
        results = [
            (n, EXIT_FAIL, 0.0, no_config)
            if n == TYPE_CHECK_STEP and not has_type_check_config(root)
            else _run_check(n, a, root)
            for n, a in steps
        ]
    failed = [r for r in results if r[1] != 0]
    for name, code, secs, out in results:
        typer.echo(f"[{'ok  ' if code == 0 else 'FAIL'}] {name:<13} {secs:6.1f}s")
        if code != 0:
            typer.echo("      " + out.strip().replace("\n", "\n      ")[-2500:])
    if static:
        typer.echo("pytest was not run (--static): this is not a test result")
    raise typer.Exit(EXIT_FAIL if failed else 0)


@app.command()
def verify(
    task: str,
    lane: Annotated[
        bool,
        typer.Option(
            "--lane", help="verify a commit in its own work tree; this tree can be edited meanwhile"
        ),
    ] = False,
    rev: Annotated[
        str | None, typer.Option("--rev", help="with --lane: the commit to verify (default HEAD)")
    ] = None,
    keep: Annotated[bool, typer.Option("--keep", help="with --lane: keep the lane's directory")] = False,
) -> None:
    """Run a task's verification and write an evidence record."""
    from mlops_factory.harness.tasks import TaskError
    from mlops_factory.harness.tasks import verify as run_verify

    if not lane and (rev is not None or keep):
        typer.echo("--rev and --keep need --lane", err=True)
        raise typer.Exit(EXIT_USAGE)
    root = _root()
    try:
        if lane:
            from mlops_factory.harness.lanes import verify_in_lane

            out = verify_in_lane(root, task, "HEAD" if rev is None else rev, keep, log=typer.echo)
        else:
            out = run_verify(root, task)
    except TaskError as exc:
        typer.echo(f"verify error: {exc}", err=True)
        raise typer.Exit(EXIT_FAIL) from exc
    rec = out.record
    for c in rec.commands:
        mark = "ok  " if c.exit_code == 0 else "FAIL"
        typer.echo(f"[{mark}] {c.name:<24} exit={c.exit_code} {c.duration_seconds:.1f}s")
    for s in rec.scenarios:
        typer.echo(
            f"[{'ok  ' if s.status == 'pass' else 'FAIL'}] {s.id:<8} {s.tests_passed}/{s.tests_matched} tests"
        )
    for t in rec.flaky_rerun:
        typer.echo(f"[flaky] {t} (failed, then passed in the one serial re-run)")
    for r in rec.reasons:
        typer.echo(f"  - {r}")
    typer.echo(f"evidence: {out.path.relative_to(root)}  status={rec.status}")
    raise typer.Exit(0 if rec.status == "pass" else EXIT_FAIL)


@task_app.command("done")
def task_done(
    task: str,
    acknowledge_outside: Annotated[
        bool,
        typer.Option(
            "--acknowledge-outside",
            help="complete although files outside the task's claim changed; the list is recorded (G15)",
        ),
    ] = False,
    at: Annotated[
        str | None,
        typer.Option(
            "--at", help="complete from the evidence of a clean tree at this commit (verify --lane)"
        ),
    ] = None,
) -> None:
    """Mark a task done from its latest passing evidence (refuses otherwise)."""
    from mlops_factory.harness.tasks import TaskError, complete, status_markdown

    root = _root()
    try:
        summary = complete(root, task, acknowledge_outside=acknowledge_outside, at=at)
    except TaskError as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(EXIT_FAIL) from exc
    (root / STATUS_DOC).write_text(status_markdown(root))
    typer.echo(f"{task} done; evidence summary {summary.relative_to(root)}")


@task_app.command("start")
def task_start(task: str) -> None:
    """Mark a task in_progress."""
    from mlops_factory.harness.tasks import set_in_progress, status_markdown

    root = _root()
    set_in_progress(root, task)
    (root / STATUS_DOC).write_text(status_markdown(root))


@task_app.command("status")
def task_status(write: bool = False) -> None:
    """Show (and optionally regenerate docs/dev/plan/status.md) task status."""
    from mlops_factory.harness.tasks import status_markdown

    root = _root()
    md = status_markdown(root)
    if write:
        (root / STATUS_DOC).write_text(md)
    typer.echo(md)


@task_app.command("sweep")
def task_sweep(ids: Annotated[list[str], typer.Argument(help="task ids, e.g. B01 B02 ...")]) -> None:
    """Re-verify and complete tasks in dependency order (orchestrator only, nobody editing)."""
    from mlops_factory.harness.tasks import status_markdown, sweep

    root = _root()
    results = sweep(root, ids, log=typer.echo)
    (root / STATUS_DOC).write_text(status_markdown(root))
    raise typer.Exit(
        0 if all(r == "done" for _t, r in results) and len(results) == len(set(ids)) else EXIT_FAIL
    )


@task_app.command("plan")
def task_plan(max_parallel: Annotated[int, typer.Option()] = 3) -> None:
    """Batches of tasks that can be developed in parallel by subagents (ADR-0014)."""
    from mlops_factory.harness.parallel import own_paths, plan, regression_status
    from mlops_factory.harness.tasks import all_tasks

    root = _root()
    tasks = all_tasks(root)
    for i, b in enumerate(plan(tasks, max_parallel=max_parallel), 1):
        typer.echo(f"batch {i}:")
        for t in b.tasks:
            pipe = f"  (pipelined after {', '.join(b.pipelined[t])})" if t in b.pipelined else ""
            typer.echo(f"  {t} {tasks[t].title}{pipe}\n      paths: {', '.join(own_paths(tasks[t]))}")
    for tid, waiting in regression_status(tasks):
        state = f"waiting for {', '.join(waiting)}" if waiting else "ready: run alone on a quiet tree"
        typer.echo(f"regression {tid} {tasks[tid].title}: {state}")


@task_app.command("claim")
def task_claim(task: str, owner: Annotated[str, typer.Option()] = "subagent") -> None:
    """Exclusively claim a task's paths for one implementer (run this first in a subagent)."""
    from mlops_factory.harness.parallel import ClaimError, claim
    from mlops_factory.harness.tasks import load_task

    root = _root()
    try:
        rec = claim(root, load_task(root, task), owner)
    except ClaimError as exc:
        typer.echo(f"claim refused: {exc}", err=True)
        raise typer.Exit(EXIT_FAIL) from exc
    typer.echo(f"{task} claimed by {owner}; writable paths: {', '.join(rec['paths'])}")


@task_app.command("release")
def task_release(task: str) -> None:
    """Release a claim (orchestrator, after integration)."""
    from mlops_factory.harness.parallel import release

    root = _root()
    typer.echo(f"{task}: {'released' if release(root, task) else 'was not claimed'}")


@task_app.command("claims")
def task_claims() -> None:
    from mlops_factory.harness.parallel import list_claims

    root = _root()
    for tid, rec in list_claims(root).items():
        typer.echo(f"{tid} {rec['owner']} {rec['claimed_at']} paths={rec['paths']}")


@task_app.command("show")
def task_show(task: str) -> None:
    from mlops_factory.harness.tasks import load_task

    root = _root()
    typer.echo(json.dumps(load_task(root, task).model_dump(mode="json"), indent=2, ensure_ascii=False))


@schema_app.command("export")
def schema_export() -> None:
    """Regenerate contracts/schemas/v1/*.schema.json from the models."""
    from mlops_factory.contracts.registry import export_schemas

    root = _root()
    written = export_schemas(root / "contracts/schemas/v1")
    typer.echo(f"wrote {len(written)} schemas")


@schema_app.command("check")
def schema_check(tmp: Annotated[str | None, typer.Option()] = None) -> None:
    """Fail if committed schemas differ from the models."""
    from mlops_factory.contracts.registry import schema_drift

    root = _root()
    with tempfile.TemporaryDirectory() as t:
        drift = schema_drift(root / "contracts/schemas/v1", Path(tmp or t))
    if drift:
        typer.echo(f"schema drift: {drift}; run `uv run factory schema export`", err=True)
        raise typer.Exit(EXIT_FAIL)
    typer.echo("schemas match")


@app.command()
def snapshot(json_out: Annotated[bool, typer.Option("--json")] = False) -> None:
    """Print the source snapshot digest (and excluded files with reasons)."""
    from mlops_factory.snapshot import take_snapshot

    snap = take_snapshot(_root())
    if json_out:
        typer.echo(json.dumps(snap.as_dict(), indent=2))
    else:
        typer.echo(
            f"{snap.digest} files={len(snap.files)} excluded={len(snap.excluded)} "
            f"git={snap.git_head and snap.git_head[:12]} dirty={snap.git_dirty}"
        )
        for e in snap.excluded:
            typer.echo(f"  excluded {e['reason']:<13} {e['path']}")


@fixtures_app.command("generate")
def fixtures_generate() -> None:
    """Regenerate fixtures/ from the seed (deterministic)."""
    from mlops_factory.testing.fixtures import write_fixtures

    root = _root()
    man = write_fixtures(root / "fixtures")
    typer.echo(f"wrote {len(man['files'])} fixture files")


@fixtures_app.command("check")
def fixtures_check() -> None:
    """Fail if committed fixtures differ from a fresh regeneration."""
    from mlops_factory.canonical import digest_file
    from mlops_factory.testing.fixtures import build_all, manifest

    root = _root()
    fresh = manifest(build_all())["files"]
    bad = [
        p
        for p, m in fresh.items()
        if not (root / "fixtures" / p).is_file() or digest_file(root / "fixtures" / p) != m["digest"]
    ]
    if bad:
        typer.echo(f"fixture drift: {bad}; run `uv run factory fixtures generate`", err=True)
        raise typer.Exit(EXIT_FAIL)
    typer.echo(f"{len(fresh)} fixtures match the seed")


def _catalog(root: Path) -> dict[str, dict[str, object]]:
    import yaml

    data = yaml.safe_load((root / "tests/scenarios/catalog.yaml").read_text())
    return dict(data["scenarios"])


@scenarios_app.command("list")
def scenarios_list() -> None:
    """Show which failure scenarios are implemented and by which task.

    An entry with `remaining` has some checks but is not complete: it is shown as partial."""
    root = _root()
    for sid, s in _catalog(root).items():
        tests = s.get("tests") or []
        if not tests:
            state = f"pending ({s['owner_task']})"
        elif s.get("remaining"):
            state = f"partial {len(tests)} ({s['remaining']})"  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
        else:
            state = f"{len(tests)} check(s)"  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
        typer.echo(f"{sid}  {state:<22} {s['title']}")


@scenarios_app.command("run")
def scenarios_run(scenario: str) -> None:
    """Run the tests mapped to one scenario ID (e.g. X01)."""
    root = _root()
    entry = _catalog(root).get(scenario)
    if entry is None:
        typer.echo(f"unknown scenario {scenario}", err=True)
        raise typer.Exit(EXIT_USAGE)
    tests = list(entry.get("tests") or [])  # type: ignore[call-overload]  # ty: ignore[invalid-argument-type]
    if not tests:
        typer.echo(f"{scenario} is pending (owner {entry['owner_task']}); nothing to run", err=True)
        raise typer.Exit(EXIT_NOT_IMPLEMENTED)
    from mlops_factory.harness.tasks import child_env

    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", *tests], cwd=root, env=child_env())
    raise typer.Exit(proc.returncode)


@app.command()
def fetch(
    case: Case = "all",
    offline: bool = False,
    profile: Profile = "lite",
    asset: Annotated[
        str | None,
        typer.Option("--asset", help="an entry of contracts/hf/allow-list.yaml: hf:<id> (D05)"),
    ] = None,
) -> None:
    """Download allow-listed public assets, pinned models and generate the synthetic data (D01).

    Uses the network unless --offline (then only verifies local copies). `--asset hf:<id>` fetches one
    Hugging Face dataset or model that a person registered (repo, commit SHA, files; D05, ADR-0087)."""
    if asset is not None:
        if case != "all":
            typer.echo("--asset and --case are exclusive", err=True)
            raise typer.Exit(EXIT_USAGE)
        from mlops_factory.data.hf_cli import fetch_command

        raise typer.Exit(fetch_command(asset, offline=offline))
    from mlops_factory import composition
    from mlops_factory.data.fetch import FetchError
    from mlops_factory.data.materialize import CASE_ASSETS, fetch_case
    from mlops_factory.ports.errors import PortError

    root = _root()
    cases = list(CASE_ASSETS) if case == "all" else [case]
    if any(c not in CASE_ASSETS for c in cases):
        typer.echo(f"unknown case {case!r}; choose from {sorted(CASE_ASSETS)} or all", err=True)
        raise typer.Exit(EXIT_USAGE)
    failed = False
    data_source = composition.data_source(FactoryPaths(root))  # registered assets go through the port (P04)

    def fetch_registered(asset_id: str, offline: bool) -> str:
        return data_source.fetch(asset_id, offline=offline, timeout_s=ASSET_FETCH_TIMEOUT_S).fetched

    for c in cases:
        try:
            for item, how in fetch_case(
                root, c, offline=offline, profile=_profile(profile), fetch_registered=fetch_registered
            ):
                typer.echo(f"{c:<15} {item:<32} {how}")
        except (FetchError, PortError) as exc:
            failed = True
            typer.echo(f"{c:<15} FAILED: {exc}", err=True)
    raise typer.Exit(EXIT_FAIL if failed else 0)


@app.command()
def smoke(case: Case = "anomaly_demo", profile: Profile = "lite") -> None:
    """Small-fixture end-to-end check of one case (`mlops_factory.testing.<case>.run_smoke`, ADR-0034)."""
    _root()
    _profile(profile)
    import tempfile

    from mlops_factory.cases import CaseNotImplemented, case_module

    try:
        run_smoke = case_module(case, package="mlops_factory.testing").run_smoke
    except (CaseNotImplemented, AttributeError):
        _not_implemented(f"smoke --case {case}", "U02–U06")

    # Outside the project: `.factory/**` is excluded from source snapshots, so a nested project
    # could not freeze. Removed afterwards (the same pattern as the tests' tmp_path).
    with tempfile.TemporaryDirectory(prefix="mlops-factory-smoke-") as base:
        typer.echo(json.dumps(run_smoke(Path(base)), indent=2))


@app.command()
def demo(
    case: Case = "anomaly_demo",
    profile: Profile = "lite",
    no_mlflow: Annotated[bool, typer.Option("--no-mlflow", help="do not start the MLflow server")] = False,
    mlflow_port: Annotated[int, typer.Option(help="127.0.0.1 port of MLflow")] = 5001,
    review_port: Annotated[int, typer.Option(help="127.0.0.1 port of the review page")] = 8200,
    worker_port: Annotated[int, typer.Option(help="127.0.0.1 port of the worker (Blue)")] = 8101,
    router_port: Annotated[int, typer.Option(help="127.0.0.1 port of the router")] = 8000,
    green_port: Annotated[int, typer.Option(help="127.0.0.1 port of the Green slot (S05/S08)")] = 8102,
    ready_timeout_s: Annotated[float, typer.Option("--ready-timeout-s")] = 300.0,
) -> None:
    """Serve a case locally (S04): MLflow -> review -> worker -> router, each after the previous is ready.

    Serves the case's recorded release, else the newest permitted candidate. Without a permit it waits
    for a human (`waiting_human`; review page up; exit 75 when stopped, never a deploy). Stop with
    Ctrl-C or `make stop`. Training and evaluation are separate (`pipeline run`, `candidate freeze`,
    `acceptance`)."""
    from mlops_factory.caseids import ACTIVE_CASES as CASES
    from mlops_factory.runtime.supervisor import main as runtime_main

    _root()
    _profile(profile)
    if case not in CASES:
        typer.echo(f"demo serves one case; choose from {list(CASES)}", err=True)
        raise typer.Exit(EXIT_USAGE)
    argv = ["start", "--case", case, "--profile", profile, "--ready-timeout-s", str(ready_timeout_s)]
    argv += ["--mlflow-port", str(mlflow_port), "--review-port", str(review_port)]
    argv += ["--worker-port", str(worker_port), "--router-port", str(router_port)]
    argv += ["--green-port", str(green_port)]
    if no_mlflow:
        argv.append("--no-mlflow")
    raise typer.Exit(runtime_main(argv))


@app.command()
def loop(
    task: str,
    claude: Annotated[str, typer.Option(help="Claude CLI executable")] = "claude",
    agent: Annotated[
        str, typer.Option(help="claude | codex | opencode (another than claude needs --isolation worktree)")
    ] = "claude",
    isolation: Annotated[str, typer.Option(help="none | worktree (G10)")] = "none",
) -> None:
    """Run or resume one bounded development loop (H04; the agent and the isolation: G10, G14).

    Status, human decisions and abandoning: `python -m mlops_factory.loops.dev
    status|human-resume|abandon TASK ...`; the decisions need a person's operator token and are
    refused inside an agent session (G05)."""
    from mlops_factory.loops.dev import main as loop_main

    _root()
    raise typer.Exit(loop_main(["run", task, "--claude", claude, "--agent", agent, "--isolation", isolation]))


@app.command()
def stop(
    reason: Annotated[str, typer.Option()] = "operator stop",
    actor: Annotated[str, typer.Option()] = "operator",
) -> None:
    """Kill switch: stop Factory-owned processes and keep state (W03, S04).

    Sets the kill switch and stops active jobs (only processes whose start time and job token match
    the ledger; anything else is marked `lost` and left running), then stops the local runtime
    (`make demo`): its supervisor, then each recorded service whose pid, start time and run token
    match; a pid that now belongs to another process is reported `not_owned` and left alone."""
    from mlops_factory.control.budget import Budget, stop_all
    from mlops_factory.control.executor import Executor
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.runtime.manifest import ManifestError
    from mlops_factory.runtime.supervisor import stop_runtime

    root = _root()
    paths = FactoryPaths(root).ensure()
    with Ledger(paths.control_db) as led:
        results = stop_all(led, Budget(led), Executor(led, paths, {}), actor=actor, reason=reason)
    for job_id, state in results.items():
        typer.echo(f"{job_id}: {state}")
    try:
        report = stop_runtime(paths)
    except ManifestError as exc:
        typer.echo(f"runtime: {exc}; nothing of the runtime was touched", err=True)
        raise typer.Exit(EXIT_FAIL) from exc
    for line in report.lines():
        typer.echo(line)
    typer.echo(
        f"kill switch set; {len(results)} active job(s) handled. Clear with `factory resume` (operator)."
    )


@app.command()
def resume(
    actor: Annotated[
        str | None, typer.Option(help="optional label; must equal the authenticated actor")
    ] = None,
    reason: Annotated[str, typer.Option()] = "operator resume",
) -> None:
    """Clear the kill switch: a person's operation (audited).

    The person's operator token (FACTORY_OPERATOR_TOKEN, or typed with hidden input; never an argument)
    authenticates a registered human actor, which is what the ledger records. Refused inside an agent
    session (G05). The console's resume is not authenticated (ADR-0073)."""
    from mlops_factory.approval.cli import resume_command

    resume_command(FactoryPaths(_root()).ensure(), actor=actor, reason=reason)


@app.command()
def acceptance(
    candidate: Annotated[str, typer.Option("--candidate", help="frozen candidate digest (sha256:...)")],
    request_id: Annotated[str, typer.Option("--request-id", help="improvement request id")],
    baseline: Annotated[
        str | None,
        typer.Option("--baseline", help="current model's candidate digest; omit for an initial baseline"),
    ] = None,
    case: Case = "anomaly_demo",
    actor: Annotated[
        str | None, typer.Option(help="optional label; must equal the authenticated actor")
    ] = None,
) -> None:
    """Acceptance evaluation of a frozen candidate (G02): a person's operation.

    The person's operator token (FACTORY_OPERATOR_TOKEN, or typed with hidden input; never an argument)
    authenticates a human actor whose role may `evaluate` by the approval policy; that actor is what
    the ledger records. Refused inside an agent session (G05).

    Prints the development-loop view only (verdict, reason codes, aggregate metrics; no rows or
    labels). The full report is stored under .factory/reports/evaluation/reports/. A pass is not a
    release permit (G03). Refusals exit 1 with the reason code; exit 64 when no token can be given."""
    from mlops_factory.approval.cli import authorize_acceptance
    from mlops_factory.evaluation.acceptance import evidence_problems, run_acceptance
    from mlops_factory.evaluation.intake import EvaluationRefused
    from mlops_factory.evaluation.report import refusal_view
    from mlops_factory.lineage.docs import LineageError
    from mlops_factory.lineage.freeze import load_candidate

    paths = FactoryPaths(_root()).ensure()
    person = authorize_acceptance(paths, actor=actor, candidate=candidate, request_id=request_id)
    try:
        frozen_case = load_candidate(paths, candidate).case
    except (LineageError, ValueError):
        frozen_case = None  # run_acceptance refuses it with a reason code
    if frozen_case is not None and frozen_case != case:
        typer.echo(f"candidate {candidate} is for case {frozen_case}, not {case}", err=True)
        raise typer.Exit(EXIT_USAGE)
    try:
        result = run_acceptance(paths, candidate, request_id=request_id, baseline=baseline, actor=person)
    except EvaluationRefused as exc:
        typer.echo(json.dumps(refusal_view(exc.reason, candidate=candidate), indent=2))
        typer.echo(f"acceptance refused ({exc.reason})", err=True)
        raise typer.Exit(EXIT_FAIL) from exc
    view = result.development_view(evidence_problems(paths, result.report_digest))
    typer.echo(json.dumps(view, indent=2))


from mlops_factory.abtest.cli import abtest_app  # noqa: E402  (heavy imports are deferred inside)

app.add_typer(abtest_app, name="abtest")

from mlops_factory.loops.experiment.cli import experiment_app  # noqa: E402  (heavy imports are deferred inside)

app.add_typer(experiment_app, name="experiment")

from mlops_factory.tuning.cli import tune_app  # noqa: E402  (heavy imports are deferred inside)

app.add_typer(tune_app, name="tune")

from mlops_factory.feedback.cli import feedback_app  # noqa: E402  (heavy imports are deferred inside)

app.add_typer(feedback_app, name="feedback")

from mlops_factory.labeling.cli import review_app  # noqa: E402  (heavy imports are deferred inside)

app.add_typer(review_app, name="review")

from mlops_factory.loops.operations.cli import ops_app  # noqa: E402  (heavy imports are deferred inside)

app.add_typer(ops_app, name="ops")

from mlops_factory.obs.dashboard.cli import dashboard_app  # noqa: E402  (heavy imports are deferred inside)

app.add_typer(dashboard_app, name="dashboard")

from mlops_factory.orchestration.cli import temporal_app  # noqa: E402  (J01, ADR-0068; heavy imports are deferred inside)

app.add_typer(temporal_app, name="temporal")

from mlops_factory.console.cli import console_app  # noqa: E402  (Y01, ADR-0071; heavy imports are deferred inside)

app.add_typer(console_app, name="console")

from mlops_factory.console.webcheck import console_check  # noqa: E402  (Y03: tsc, eslint, vitest, build; offline)

app.command("console-check")(console_check)

from mlops_factory.console.e2echeck import console_e2e  # noqa: E402  (Y07: the console in a real browser; offline)

app.command("console-e2e")(console_e2e)

from mlops_factory.loops.factory.cli import factory_loop_app  # noqa: E402  (heavy imports are deferred inside)

app.add_typer(factory_loop_app, name="factory-loop")

explain_app = typer.Typer(no_args_is_help=True, help="explanations of frozen candidates (E01-E03)")
app.add_typer(explain_app, name="explain")


@explain_app.command("report")
def explain_report(
    candidate: Annotated[str, typer.Option("--candidate", help="frozen candidate digest (sha256:...)")],
    profile: Profile = "lite",
    seed: Annotated[int, typer.Option("--seed", min=0)] = 0,
) -> None:
    """Build the global explanation report of a frozen candidate (dev sample) and attach it.

    A diagnostic, not a causal claim, an acceptance criterion or a basis for actions about
    individuals (docs/design/13-explainability.md)."""
    from mlops_factory.approval.review import ExplainCommandError, explain_report_command

    profile = _profile(profile)
    try:
        out = explain_report_command(FactoryPaths(_root()), candidate, profile=profile, seed=seed)
    except ExplainCommandError as exc:
        typer.echo(json.dumps(exc.as_dict(), ensure_ascii=False), err=True)
        raise typer.Exit(EXIT_USAGE if exc.code == "usage" else EXIT_FAIL) from exc
    typer.echo(json.dumps(out, indent=2, ensure_ascii=False))


@explain_app.command("local")
def explain_local_records(
    candidate: Annotated[str, typer.Option("--candidate", help="frozen candidate digest (sha256:...)")],
    input_file: Annotated[
        Path, typer.Option("--input", help="records: .json (an object or an array of objects) or .parquet")
    ],
    seed: Annotated[int, typer.Option("--seed", min=0)] = 0,
) -> None:
    """Local explanations of the given records (returned here, not stored; the payload is not copied)."""
    from mlops_factory.approval.review import ExplainCommandError, explain_local_command

    # before _root() changes the working directory; symlinks are not resolved here (they are refused)
    source = Path(os.path.abspath(input_file))
    try:
        out = explain_local_command(FactoryPaths(_root()), candidate, source, seed=seed)
    except ExplainCommandError as exc:
        typer.echo(json.dumps(exc.as_dict(), ensure_ascii=False), err=True)
        raise typer.Exit(EXIT_USAGE if exc.code == "usage" else EXIT_FAIL) from exc
    typer.echo(json.dumps(out, indent=2, ensure_ascii=False))


from mlops_factory.quick.cli import quick_app  # noqa: E402  (M11: light import, heavy work is deferred inside)

app.add_typer(quick_app, name="quick")

panels.assign(app, register_commands(app))  # K04: use/dev panels (ADR-0066); H22: cli/commands/


def main(argv: list[str] | None = None) -> int:
    """Console entry point. Usage errors exit 64 (Click's default 2 means "blocking" in doctor)."""
    try:
        rv = app(args=argv, standalone_mode=False)
    except typer.Exit as exc:
        return int(exc.exit_code)
    except typer.Abort:
        return 130
    except Exception as exc:
        # typer vendors click (typer._click); match its UsageError family by type name
        if any(c.__name__ == "UsageError" for c in type(exc).__mro__):
            show = getattr(exc, "show", None)
            if callable(show):
                show()
            return EXIT_USAGE
        raise
    return int(rv or 0)


if __name__ == "__main__":
    raise SystemExit(main())
