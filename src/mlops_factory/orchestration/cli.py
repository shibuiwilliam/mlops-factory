"""`factory temporal start|stop|status` (J01) and `worker|run|reconcile|workflow status|cancel` (J03).
Registered by the CLI as `app.add_typer(temporal_app, name="temporal")`.

Output is JSON by default (`--text` for one readable line). A refusal prints its reason code on stderr
(`temporal: [reason_code] message`) and exits nonzero; in JSON mode the same is also a JSON object on
stdout, so a caller never has to parse prose. Exit codes: 0 ok, 1 refused/failed/abnormal state,
3 project boundary, 64 usage.

`stop` exits 1 when ownership is unknown or the server is still alive after SIGKILL.
`status` exits 0 for `running` and serving, and for `stopped` (a normal state); it exits 1 for `stale`
(a record whose process is gone, run `factory temporal start` to recover), for `unknown` ownership,
for a running server whose gRPC endpoint does not answer, and when the measured RSS exceeds the target.

J03 commands (reason-coded like the J01 ones; every refusal prints `temporal: [code] message` on stderr):
- `worker` runs the pipeline worker in the foreground, `--detach` in its own session, `--status` reports
  pid and RSS (server plus worker against the profile), `--stop` stops only the recorded worker;
- `run CASE` starts the case's pipeline workflow (same request, same workflow; a different request under
  the same id is refused with `request_conflict`, the 409 of this CLI), waits and prints the stage states.
  Exit 0 succeeded, 75 stopped by the kill switch, 1 failed/cancelled/refused;
- `reconcile` classifies ledger/workflow discrepancies (report only); exit 1 when any is found;
- `workflow status|cancel ID`.
"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
from pathlib import Path
from typing import Annotated, Any

import typer

from mlops_factory.cli.case_args import case_callback
from mlops_factory.orchestration import runtime as rt
from mlops_factory.paths import FactoryPaths, ProjectRootError, find_project_root
from mlops_factory.profiles import PROFILES, Profile, get_profile

EXIT_FAIL, EXIT_BOUNDARY, EXIT_USAGE = 1, 3, 64

temporal_app = typer.Typer(
    no_args_is_help=True,
    help="local Temporal dev server on loopback (J01); a development store, not for production",
)

ProfileOpt = Annotated[str, typer.Option("--profile", "-p", help="lite | standard | extended")]
TextOpt = Annotated[bool, typer.Option("--text", help="one readable line instead of JSON")]


def _factory_dir() -> Path:
    try:
        root = find_project_root()
    except ProjectRootError as exc:
        typer.echo(f"project boundary error: {exc}", err=True)
        raise typer.Exit(EXIT_BOUNDARY) from exc
    os.chdir(root)
    return FactoryPaths(root).factory


def _profile(name: str) -> Profile:
    if name not in PROFILES:
        typer.echo(f"unknown profile {name!r}; choose from {sorted(PROFILES)}", err=True)
        raise typer.Exit(EXIT_USAGE)
    return get_profile(name)


def _fail(exc: rt.TemporalRuntimeError, text: bool, base: Path) -> typer.Exit:
    """Print the reason code (paths scrubbed to the project root / `~`) and return the nonzero exit."""
    detail = rt.scrub_text(exc.detail, base)
    typer.echo(f"temporal: [{exc.code}] {detail}", err=True)
    if not text:
        typer.echo(json.dumps({"ok": False, "reason": exc.code, "message": detail}, sort_keys=True))
    return typer.Exit(EXIT_FAIL)


def _emit(doc: dict[str, Any], text: bool) -> None:
    if not text:
        typer.echo(json.dumps(doc, sort_keys=True))
        return
    parts = [f"{k}={doc[k]}" for k in ("state", "pid", "address", "ui_port", "serving") if k in doc]
    if doc.get("rss_bytes") is not None:
        parts.append(f"rss={doc['rss_bytes'] / 1024**2:.0f}MiB")
    typer.echo("temporal " + " ".join(parts))


@temporal_app.command("start")
def start(
    port: Annotated[
        int | None, typer.Option(help=f"gRPC port (default {rt.DEFAULT_GRPC_PORT}; env {rt.PORT_ENV})")
    ] = None,
    ui_port: Annotated[
        int | None, typer.Option(help=f"UI port (default {rt.DEFAULT_UI_PORT}; env {rt.UI_PORT_ENV})")
    ] = None,
    profile: ProfileOpt = "lite",
    timeout: Annotated[float, typer.Option(help="readiness wait in seconds")] = rt.DEFAULT_READY_TIMEOUT_S,
    allow_default_ports: Annotated[
        bool,
        typer.Option(
            "--allow-default-ports", help="allow Temporal's own 7233/8233 (Docker often holds them)"
        ),
    ] = False,
    text: TextOpt = False,
) -> None:
    """Start the loopback-only dev server on .factory/temporal/temporal.db (idempotent)."""
    prof = _profile(profile)
    factory = _factory_dir()
    try:
        handle = rt.start_server(
            factory,
            grpc_port=port,
            ui_port=ui_port,
            profile=prof,
            ready_timeout_s=timeout,
            allow_default_ports=allow_default_ports,
        )
    except rt.TemporalRuntimeError as exc:
        raise _fail(exc, text, factory.parent) from exc
    doc = {"state": "running", "ok": True, **handle.describe(factory.parent)}
    _emit(doc, text)


@temporal_app.command("stop")
def stop(
    grace: Annotated[float, typer.Option(help="seconds between SIGTERM and SIGKILL")] = rt.DEFAULT_GRACE_S,
    text: TextOpt = False,
) -> None:
    """Stop the server only if pid, start time and ownership token match (the DB is kept).

    Exits 1 with a reason code when ownership cannot be established or the server survives SIGKILL."""
    factory = _factory_dir()
    try:
        stopped = rt.stop_server(factory, grace_s=grace)
    except rt.TemporalRuntimeError as exc:
        raise _fail(exc, text, factory.parent) from exc
    if text:
        typer.echo("stopped" if stopped else "no factory Temporal server was running")
    else:
        typer.echo(json.dumps({"ok": True, "stopped": stopped}, sort_keys=True))


@temporal_app.command("status")
def status(profile: ProfileOpt = "lite", text: TextOpt = False) -> None:
    """Report running | stopped | stale | unknown, pid, ports, listeners, RSS and whether gRPC answers."""
    prof = _profile(profile)
    factory = _factory_dir()
    doc = rt.server_status(factory, profile=prof)
    _emit(doc, text)
    verdict = doc.get("rss_verdict")
    if doc["state"] == "stale":
        typer.echo(
            "temporal: [stale_record] recorded process is gone; `factory temporal start` recovers", err=True
        )
        raise typer.Exit(EXIT_FAIL)
    if doc["state"] == "unknown":
        typer.echo(f"temporal: [{rt.OWNERSHIP_UNKNOWN}] {doc['reason']}; the record was kept", err=True)
        raise typer.Exit(EXIT_FAIL)
    if doc["state"] == "running" and doc.get("serving") is False:
        typer.echo("temporal: [not_serving] the gRPC endpoint did not answer", err=True)
        raise typer.Exit(EXIT_FAIL)
    if isinstance(verdict, dict) and verdict.get("fits") is False:
        typer.echo(f"temporal: [{rt.RSS_EXCEEDS_PROFILE}] {verdict['reason']}", err=True)
        raise typer.Exit(EXIT_FAIL)


# ------------------------------------------------------------------ J03: worker, run, reconcile, workflow

EXIT_STOPPED = 75
workflow_app = typer.Typer(no_args_is_help=True, help="inspect or cancel one pipeline workflow (J03)")
temporal_app.add_typer(workflow_app, name="workflow")


def _refuse(code: str, message: str, text: bool, *, exit_code: int = EXIT_FAIL) -> typer.Exit:
    typer.echo(f"temporal: [{code}] {message}", err=True)
    if not text:
        typer.echo(json.dumps({"ok": False, "reason": code, "message": message}, sort_keys=True))
    return typer.Exit(exit_code)


def _root(factory: Path) -> Path:
    return factory.parent


def _address(factory: Path, text: bool) -> str:
    from mlops_factory.orchestration import worker as wk

    try:
        return wk.server_address(factory)
    except wk.WorkerError as exc:
        raise _refuse(exc.code, exc.detail, text) from exc


@temporal_app.command("worker")
def worker(
    detach: Annotated[
        bool, typer.Option("--detach", help="run in its own session; log to worker.log")
    ] = False,
    status: Annotated[bool, typer.Option("--status", help="report the recorded worker")] = False,
    stop: Annotated[bool, typer.Option("--stop", help="stop only the recorded worker")] = False,
    profile: ProfileOpt = "lite",
    grace: Annotated[float, typer.Option(help="--stop: seconds between SIGTERM and SIGKILL")] = 90.0,
    text: TextOpt = False,
) -> None:
    """Run the pipeline worker (one stage at a time) for the supervised dev server."""
    from mlops_factory.orchestration import worker as wk

    prof = _profile(profile)
    factory = _factory_dir()
    if status:
        doc = wk.worker_status(factory)
        verdict = wk.combined_rss_verdict(factory, prof)
        if verdict is not None:
            doc["rss_verdict"] = verdict.as_dict()
        typer.echo(json.dumps(doc, sort_keys=True))
        if doc["state"] == "stale":
            raise _refuse(wk.WORKER_STALE, "the recorded worker process is gone", True)
        if verdict is not None and not verdict.fits:
            raise _refuse(rt.RSS_EXCEEDS_PROFILE, "server plus worker exceed the profile target", True)
        return
    try:
        if stop:
            stopped = wk.stop_worker(factory, grace_s=grace)
            typer.echo(json.dumps({"ok": True, "stopped": stopped}, sort_keys=True))
            return
        address = wk.server_address(factory)
        if detach:
            rec = wk.start_detached(_root(factory), address)
            typer.echo(json.dumps({"ok": True, "state": "running", "pid": rec.pid, "address": address}))
            return
    except wk.WorkerError as exc:
        raise _refuse(exc.code, exc.detail, text) from exc
    if wk.worker_alive(factory):
        raise _refuse(wk.WORKER_START_FAILED, "a worker of this project is already running", text)
    try:
        asyncio.run(wk.serve(_root(factory), address, install_signal_handlers=True))
    except wk.WorkerError as exc:
        raise _refuse(exc.code, exc.detail, text) from exc


@temporal_app.command("run")
def run(
    case: Annotated[
        str, typer.Argument(help="case id, e.g. anomaly_demo", callback=case_callback(lenient=True))
    ],
    profile: ProfileOpt = "lite",
    attempt: Annotated[int, typer.Option(help="attempt number (the controller owns it)")] = 1,
    scope: Annotated[
        list[str] | None, typer.Option(help="budget scope, e.g. profile:lite (repeatable)")
    ] = None,
    request_id: Annotated[str | None, typer.Option(help="improvement request id")] = None,
    wait: Annotated[bool, typer.Option(help="wait for the end and print the stage states")] = True,
    timeout: Annotated[float, typer.Option(help="seconds to wait for the end")] = 3600.0,
    retry_failed: Annotated[bool, typer.Option(help="start a new attempt of a workflow that failed")] = False,
    text: TextOpt = False,
) -> None:
    """Start (or find) the pipeline workflow of CASE and wait for it. Needs a running worker."""
    from temporalio.client import WorkflowFailureError

    from mlops_factory.contracts.pipeline_spec import PipelineSpecError
    from mlops_factory.orchestration import worker as wk
    from mlops_factory.orchestration.ledger import request_for_case
    from mlops_factory.orchestration.workflows import (
        PipelineConflict,
        PipelineResult,
        start_pipeline,
    )

    _profile(profile)
    factory = _factory_dir()
    address = _address(factory, text)
    if not wk.worker_alive(factory):
        raise _refuse(wk.WORKER_MISSING, "no worker is running; `factory temporal worker --detach`", text)
    try:
        request = request_for_case(
            _root(factory), case, profile=profile, attempt=attempt, budget_scopes=scope, request_id=request_id
        )
    except (PipelineSpecError, ValueError) as exc:
        raise _refuse("request_invalid", str(exc)[:160], text) from exc

    async def go() -> tuple[Any, PipelineResult | None]:
        client = await wk.connect(address)
        outcome = await start_pipeline(client, request, retry_failed=retry_failed)
        if not wait or outcome.disposition == "existing_failed":
            return outcome, None
        handle = client.get_workflow_handle(outcome.workflow_id, result_type=PipelineResult)
        return outcome, await asyncio.wait_for(handle.result(), timeout)

    try:
        outcome, result = asyncio.run(go())
    except PipelineConflict as exc:
        raise _refuse(PipelineConflict.code, str(exc), text) from exc
    except WorkflowFailureError as exc:  # the run itself failed (not a typed result): a code, no traceback
        raise _refuse("workflow_failed", type(exc.cause).__name__ if exc.cause else "failed", text) from exc
    except TimeoutError as exc:
        raise _refuse("wait_timeout", "the workflow is still running; see `workflow status`", text) from exc
    if outcome.disposition == "existing_failed":
        raise _refuse(
            "previous_run_failed",
            f"workflow {outcome.workflow_id} ended {outcome.state} ({outcome.reason}); "
            "`--retry-failed` starts a new attempt after the cause was classified",
            text,
        )
    doc: dict[str, Any] = {
        "ok": True,
        "workflow_id": outcome.workflow_id,
        "disposition": outcome.disposition,
        "attempt": outcome.attempt,
    }
    if result is not None:
        doc.update(
            state=result.state,
            reason=result.reason,
            stages=dict(result.stages),
            training_runs=result.training_runs,
            cache_hits=result.cache_hits,
        )
    typer.echo(json.dumps(doc, sort_keys=True))
    if result is not None and result.state == "stopped":
        raise typer.Exit(EXIT_STOPPED)
    if result is not None and result.state != "succeeded":
        raise typer.Exit(EXIT_FAIL)


@temporal_app.command("reconcile")
def reconcile_cmd(text: TextOpt = False) -> None:
    """Compare the ledger with the pipeline workflows and classify every discrepancy (report only).

    Never restarts a stage or cancels anything. Exit 1 when a discrepancy is found."""
    from mlops_factory.orchestration import worker as wk
    from mlops_factory.orchestration.ledger import LedgerNotMigrated
    from mlops_factory.orchestration.reconcile import reconcile_workflows

    factory = _factory_dir()
    address = _address(factory, text)

    async def go() -> Any:
        return await reconcile_workflows(_root(factory), await wk.connect(address))

    try:
        report = asyncio.run(go())
    except LedgerNotMigrated as exc:
        raise _refuse("ledger_not_migrated", "reconcile never migrates the control database", text) from exc
    except sqlite3.Error as exc:
        raise _refuse("ledger_unreadable", type(exc).__name__, text) from exc
    if text:
        for line in report.lines():
            typer.echo(line)
    else:
        typer.echo(json.dumps(report.as_dict(), sort_keys=True))
    if report.discrepancies:
        raise typer.Exit(EXIT_FAIL)


@workflow_app.command("status")
def workflow_status(workflow_id: Annotated[str, typer.Argument()], text: TextOpt = False) -> None:
    """Status of one workflow: Temporal status, request digest, attempt, stage states."""
    from mlops_factory.orchestration import worker as wk
    from mlops_factory.orchestration.workflows import MEMO_ATTEMPT, MEMO_DIGEST, PipelineResult

    factory = _factory_dir()
    address = _address(factory, text)

    async def go() -> dict[str, Any] | None:
        client = await wk.connect(address)
        handle = client.get_workflow_handle(workflow_id, result_type=PipelineResult)
        try:
            desc = await handle.describe()
        except Exception as exc:
            if "not found" in str(exc).lower() or "NOT_FOUND" in str(exc):
                return None
            raise
        memo = await desc.memo()
        doc: dict[str, Any] = {
            "workflow_id": workflow_id,
            "status": desc.status.name if desc.status else "UNKNOWN",
            "request_digest": memo.get(MEMO_DIGEST),
            "attempt": memo.get(MEMO_ATTEMPT),
        }
        if desc.status is not None and desc.status.name == "COMPLETED":
            res = await handle.result(follow_runs=False)
            doc.update(state=res.state, reason=res.reason, stages=dict(res.stages))
        elif desc.status is not None and desc.status.name == "RUNNING" and wk.worker_alive(factory):
            doc["stages"] = await asyncio.wait_for(handle.query("stage_states", result_type=dict), 20)
        return doc

    doc = asyncio.run(go())
    if doc is None:
        raise _refuse("workflow_not_found", "no workflow with this id", text)
    typer.echo(json.dumps(doc, sort_keys=True))


@workflow_app.command("cancel")
def workflow_cancel(workflow_id: Annotated[str, typer.Argument()], text: TextOpt = False) -> None:
    """Request cancellation: the running stage gets SIGTERM, a grace period, then SIGKILL; outputs are
    quarantined and the hold settled. The workflow returns `cancelled`, or `stopped` under the kill switch."""
    from mlops_factory.orchestration import worker as wk

    factory = _factory_dir()
    address = _address(factory, text)

    async def go() -> None:
        client = await wk.connect(address)
        await client.get_workflow_handle(workflow_id).cancel()

    try:
        asyncio.run(go())
    except Exception as exc:
        raise _refuse("cancel_failed", type(exc).__name__, text) from exc
    typer.echo(json.dumps({"ok": True, "cancel_requested": workflow_id}, sort_keys=True))
