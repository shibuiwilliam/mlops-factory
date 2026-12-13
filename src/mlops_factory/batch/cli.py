"""`factory batch ...` commands (S03). `cli/main.py` mounts them: `app.add_typer(batch_app, name="batch")`.

    factory batch run --case anomaly_demo --candidate sha256:<64 hex> --input <parquet> \
        [--release-id <id>] [--chunk-rows 1000]
    factory batch status <job_key>
    factory batch cancel <job_key>
    factory batch purge-inputs [--older-than DAYS] [--dry-run]
    factory batch submit --case anomaly_demo --candidate sha256:<64 hex> --input <parquet> \
        [--release-id <id>] [--chunk-rows 1000] [--profile lite] [--wait]

Also runnable as `python -m mlops_factory.batch.cli ...` (the crash scenarios start it this way).
The project root is resolved like every other command (`FACTORY_PROJECT_ROOT` or the nearest
marked pyproject); `--input` is resolved against the current directory.

`run` prints one JSON object (job key, state, rows, failed rows, resumed, the project-relative
manifest paths) and exits with: 0 completed, 1 failed (resumable: run the same command again)
or published output no longer matching the ledger, 3 project boundary error, 4 tolerance
exceeded (nothing published as complete), 5 cancelled, 64 invalid request or input, 65 candidate
refused by the loader, 75 the job is running in another live process.

`submit` (J05) runs the same job as a Temporal workflow (`batch.workflow`): the input is staged as a
snapshot, the job is planned with the same rule as `run` (so both name the same job), and the workflow is
started, resumed or found by its id (derived from the job key). It needs the local Temporal server and a
worker that registers the batch workflow (`factory temporal start`, then the pipeline worker). Without
`--wait` it prints how the request was received and exits 0; with `--wait` it waits for the result and
exits like `run` (0 completed, 1 failed or stopped, 4 tolerance exceeded, 5 cancelled). Also 69 no
Temporal server, 64 invalid request or a chunk above the profile limit, 65 candidate refused, 66 the same
workflow id with another identity (HTTP 409 semantics), 67 the workflow needs a decision (`--retry-failed`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer

from mlops_factory.cli.case_args import case_callback
from mlops_factory.paths import FactoryPaths, ProjectRootError, find_project_root

EXIT_OK, EXIT_FAIL, EXIT_BOUNDARY, EXIT_TOLERANCE, EXIT_CANCELLED = 0, 1, 3, 4, 5
EXIT_USAGE, EXIT_LOAD, EXIT_BUSY = 64, 65, 75
EXIT_CONFLICT, EXIT_DECISION, EXIT_NO_SERVER = 66, 67, 69
STATE_EXIT = {"completed": EXIT_OK, "failed": EXIT_FAIL, "tolerance_exceeded": EXIT_TOLERANCE}

batch_app = typer.Typer(no_args_is_help=True, help="batch inference with chunk checkpoints (S03)")


@batch_app.callback()
def _batch() -> None:
    """Batch inference with the same verified Predictor as online serving (S03)."""


def _paths() -> FactoryPaths:
    try:
        return FactoryPaths(find_project_root())
    except ProjectRootError as exc:
        typer.echo(f"project boundary error: {exc}", err=True)
        raise typer.Exit(EXIT_BOUNDARY) from exc


def _rel(paths: FactoryPaths, p: Path | None) -> str | None:
    if p is None:
        return None
    try:
        return p.relative_to(paths.root).as_posix()
    except ValueError:
        return str(p)


@batch_app.command("run")
def run_cmd(
    case: Annotated[
        str, typer.Option("--case", "-c", help="case id (<case>_demo)", callback=case_callback())
    ],
    candidate: Annotated[str, typer.Option("--candidate", help="frozen candidate digest sha256:<64 hex>")],
    input_path: Annotated[Path, typer.Option("--input", help="Parquet with row_id + input columns")],
    release_id: Annotated[
        str | None, typer.Option("--release-id", help="release the job is attributed to")
    ] = None,
    chunk_rows: Annotated[int, typer.Option("--chunk-rows", help="rows per checkpointed chunk")] = 1000,
) -> None:
    """Run (or resume) a batch job; prints its result as JSON."""
    from mlops_factory.interfaces.batch import BatchRequest
    from mlops_factory.interfaces.predictor import PredictorLoadError

    from .job import BatchError, BatchInProgress, BatchIntegrityError, BatchRequestError
    from .run import run_batch

    paths = _paths()
    request = BatchRequest(
        case=case,
        candidate=candidate,
        input_path=input_path.resolve(),
        release_id=release_id,
        chunk_rows=chunk_rows,
    )
    try:
        result = run_batch(paths, request)
    except BatchRequestError as exc:
        typer.echo(f"batch: invalid request: {exc}", err=True)
        raise typer.Exit(EXIT_USAGE) from exc
    except PredictorLoadError as exc:
        typer.echo(f"batch: candidate refused: {exc}", err=True)
        raise typer.Exit(EXIT_LOAD) from exc
    except BatchInProgress as exc:
        typer.echo(f"batch: {exc}", err=True)
        raise typer.Exit(EXIT_BUSY) from exc
    except BatchIntegrityError as exc:
        typer.echo(f"batch: integrity error: {exc}", err=True)
        raise typer.Exit(EXIT_FAIL) from exc
    except BatchError as exc:  # e.g. the job was taken over or cancelled while this run held it
        typer.echo(f"batch: {exc}", err=True)
        raise typer.Exit(EXIT_FAIL) from exc
    out: dict[str, Any] = {
        "job_key": result.job_key,
        "state": result.state,
        "rows": result.rows,
        "failed_rows": result.failed_rows,
        "resumed": result.resumed,
        "output_manifest": _rel(paths, result.output_manifest),
        "failed_manifest": _rel(paths, result.failed_manifest),
    }
    typer.echo(json.dumps(out, sort_keys=True))
    raise typer.Exit(STATE_EXIT.get(result.state, EXIT_CANCELLED))


@batch_app.command("status")
def status_cmd(job_key: Annotated[str, typer.Argument(help="bj-<64 hex>")]) -> None:
    """Show a job, its chunk states and its history (no row values)."""
    from .job import BatchRequestError
    from .run import describe_job

    paths = _paths()
    try:
        doc = describe_job(paths, job_key)
    except BatchRequestError as exc:
        typer.echo(f"batch: {exc}", err=True)
        raise typer.Exit(EXIT_USAGE) from exc
    if doc is None:
        typer.echo(f"batch: no job {job_key}", err=True)
        raise typer.Exit(EXIT_FAIL)
    typer.echo(json.dumps(doc, indent=2, sort_keys=True))


@batch_app.command("cancel")
def cancel_cmd(job_key: Annotated[str, typer.Argument(help="bj-<64 hex>")]) -> None:
    """Cancel a job. `cancelled`: done; `cancel_requested`: the running owner ends it cancelled
    and publishes nothing; a job that already ended is unchanged (exit 1, "too late")."""
    from .job import BatchRequestError
    from .run import cancel_batch

    paths = _paths()
    try:
        state = cancel_batch(paths, job_key)
    except BatchRequestError as exc:
        typer.echo(f"batch: {exc}", err=True)
        raise typer.Exit(EXIT_USAGE) from exc
    if state is None:
        typer.echo(f"batch: no job {job_key}", err=True)
        raise typer.Exit(EXIT_FAIL)
    typer.echo(json.dumps({"job_key": job_key, "state": state}))
    if state not in ("cancelled", "cancel_requested"):
        typer.echo(f"batch: too late: the job already ended {state}", err=True)
        raise typer.Exit(EXIT_FAIL)


@batch_app.command("submit")
def submit_cmd(
    case: Annotated[
        str, typer.Option("--case", "-c", help="case id (<case>_demo)", callback=case_callback())
    ],
    candidate: Annotated[str, typer.Option("--candidate", help="frozen candidate digest sha256:<64 hex>")],
    input_path: Annotated[Path, typer.Option("--input", help="Parquet with row_id + input columns")],
    release_id: Annotated[
        str | None, typer.Option("--release-id", help="release the job is attributed to")
    ] = None,
    chunk_rows: Annotated[int, typer.Option("--chunk-rows", help="rows per checkpointed chunk")] = 1000,
    profile: Annotated[
        str, typer.Option("--profile", help="lite | standard | extended (the limits)")
    ] = "lite",
    wait: Annotated[bool, typer.Option("--wait", help="wait for the result")] = False,
    timeout: Annotated[float, typer.Option("--timeout", help="seconds to wait with --wait")] = 3600.0,
    retry_failed: Annotated[
        bool, typer.Option("--retry-failed", help="start a new attempt of a run that needs a decision")
    ] = False,
    address: Annotated[
        str | None, typer.Option("--address", help="Temporal host:port (default: the supervised server)")
    ] = None,
    task_queue: Annotated[
        str | None, typer.Option("--task-queue", help="default: the pipeline queue")
    ] = None,
) -> None:
    """Run (or resume) the batch job as a Temporal workflow; prints how it was received (and, with
    --wait, its result) as JSON."""
    import asyncio

    from mlops_factory.interfaces.predictor import PredictorLoadError
    from mlops_factory.orchestration import batch as ob
    from mlops_factory.orchestration import worker as wk

    from .job import BatchRequestError
    from .limits import BatchLimitError, limits_for
    from .workflow import TASK_QUEUE, BatchConflict

    paths = _paths()
    try:  # the limits first: a request above them needs neither a server nor a read of the input
        from .steps import effective_profile

        limits_for(effective_profile(profile)).check_chunk_rows(chunk_rows)
    except BatchLimitError as exc:
        typer.echo(f"batch: invalid request: {exc}", err=True)
        raise typer.Exit(EXIT_USAGE) from exc
    try:
        host = address or wk.server_address(paths.factory)
    except wk.WorkerError as exc:
        typer.echo(f"batch: {exc.detail}", err=True)
        raise typer.Exit(EXIT_NO_SERVER) from exc

    async def go() -> dict[str, Any]:
        client = await wk.connect(host)
        request, outcome = await ob.submit_batch(
            client,
            paths,
            case=case,
            candidate=candidate,
            source=input_path.resolve(),
            chunk_rows=chunk_rows,
            release_id=release_id,
            profile=profile,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
            task_queue=task_queue or TASK_QUEUE,
            retry_failed=retry_failed,
        )
        doc: dict[str, Any] = {
            "workflow_id": outcome.workflow_id,
            "job_key": "bj-" + request.job.removeprefix("sha256:"),
            "disposition": outcome.disposition,
            "attempt": outcome.attempt,
        }
        if outcome.disposition == "existing_failed":
            doc.update(state=outcome.state, reason=outcome.reason)
        elif wait or outcome.disposition == "existing_finished":
            result = await ob.wait_result(client, outcome.workflow_id, timeout=timeout)
            f = result.facts
            doc.update(
                state=result.state,
                reason=result.reason,
                rows=f.n_input if f else None,
                failed_rows=f.n_failed if f else None,
                coverage=result.coverage,
                chunks_run=result.chunks_run,
                chunks_reused=result.chunks_reused,
                output_digest=f.output_digest if f else None,
                manifest_digest=f.manifest_digest if f else None,
            )
        return doc

    try:
        out = asyncio.run(go())
    except (BatchRequestError, BatchLimitError) as exc:
        typer.echo(f"batch: invalid request: {exc}", err=True)
        raise typer.Exit(EXIT_USAGE) from exc
    except PredictorLoadError as exc:
        typer.echo(f"batch: candidate refused: {exc}", err=True)
        raise typer.Exit(EXIT_LOAD) from exc
    except BatchConflict as exc:
        typer.echo(f"batch: {exc}", err=True)
        raise typer.Exit(EXIT_CONFLICT) from exc
    typer.echo(json.dumps(out, sort_keys=True))
    if out["disposition"] == "existing_failed":
        typer.echo("batch: the run needs a decision; look at it, then --retry-failed", err=True)
        raise typer.Exit(EXIT_DECISION)
    state = out.get("state")
    if state is not None:
        raise typer.Exit(STATE_EXIT.get(state, EXIT_CANCELLED if state == "cancelled" else EXIT_FAIL))


@batch_app.command("purge-inputs")
def purge_inputs_cmd(
    older_than: Annotated[
        float, typer.Option("--older-than", help="only snapshots older than this many days")
    ] = 0.0,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="list what would be removed")] = False,
) -> None:
    """Delete the input snapshots of `submit` (`.factory/batch-inputs/`) that no unfinished job needs.

    A snapshot is a copy of the raw input and persists until purged. The snapshot of a job that is running
    or failed (resumable) is kept; so is any snapshot younger than a minute. Prints digests and counts."""
    from .steps import purge_inputs

    paths = _paths()
    report = purge_inputs(paths, older_than_days=older_than, dry_run=dry_run)
    typer.echo(
        json.dumps(
            {
                "dry_run": dry_run,
                "removed": list(report.removed),
                "kept_unfinished": list(report.kept_unfinished),
                "kept_recent": list(report.kept_recent),
            },
            sort_keys=True,
        )
    )


def main() -> None:
    batch_app(prog_name="factory batch")


if __name__ == "__main__":
    main()
