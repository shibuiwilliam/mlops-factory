"""`factory quick run|list|show|report` (design 18 section 3; task A06). `cli/main.py` mounts the app:
`app.add_typer(quick_app, name="quick")`.

- `factory quick run --data FILE --target COLUMN [--task auto|classification|regression]
  [--time-column C] [--group-column C] [--exclude C]... [--metric M] [--trials N] [--minutes N] [--seed N]
  [--profile lite|standard|extended]`: checks the request, the input path and the header, the kill switch and
  the exclusive training lease, then runs the ten checkpointed steps (intake, profile, split, screen,
  features, baseline, tune, final, record, report). `--resume RUN_ID` continues a stopped or crashed run
  (alone: no other option) or returns the stored result of a succeeded one.
- `factory quick list [--limit N]`: the runs, newest first. `factory quick show RUN_ID`: one run's summary
  (read only). `factory quick report RUN_ID`: rebuild the report from the stored results (idempotent, under
  the per-run lock `quick-<run id>.lock`).

Output: ONE line of JSON on stdout (sorted keys, `allow_nan=False`, undefined values `null`): run id, whether
the run directory was created, state, task, primary metric, the test values of the final model and of the two
baselines, the verdict words, the report and summary locations (project-relative), the steps, the number of
warnings, the exit code and the reason code. stderr carries one short line with a reason code, nothing else.
No data value, row, column value or data path is ever printed; an unexpected exception is reported by its
class name only (`internal_error`).

Exit codes: 0 succeeded (also the stored result of a succeeded run), 1 an input was refused or the run
failed (`reason`), 3 outside a project, 64 a usage error, 73 another training (or this run) holds the lease,
75 stopped by the kill switch (resumable).

Importing this module stays light: it imports typer and the stdlib and the reason codes. The table, model,
tracking, plotting and ledger libraries are imported inside the commands (design 18 section 10).
"""

import json
import os
import sys
from collections.abc import Callable
from typing import Annotated, Any, NoReturn

import typer

from mlops_factory.quick.errors import QuickError, Reason
from mlops_factory.quick.ids import is_run_id, new_run_id

quick_app = typer.Typer(
    no_args_is_help=True,
    help="Quick modeling: check how well a target column can be predicted from a local table (dev only)",
)

EXIT_ROOT = 3
OUTSIDE_PROJECT = "outside_project"
# the `why` of a refusal that the one stderr line shows (a code that names a rule, never a value)
_SHOWN_WHY_PREFIXES = ("asset_", "encoder_", "plugin_", "text_")
OUTPUT_KEYS: tuple[str, ...] = (
    "run_id",
    "run_created",
    "state",
    "task",
    "primary_metric",
    "test_value",
    "dummy_value",
    "linear_value",
    "best_family",
    "verdict_vs_dummy",
    "verdict_vs_linear",
    "report",
    "summary",
    "steps",
    "warnings",
    "exit_code",
    "reason",
)


# ----------------------------------------------------------------------------- output


def _print(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
    sys.stdout.flush()


def _reason_line(reason: str | None, exception: str | None = None) -> None:
    if reason is None:
        return
    suffix = f" {exception}" if exception else ""
    sys.stderr.write(f"quick: {reason}{suffix}\n")


def _payload(**fields: Any) -> dict[str, Any]:
    out: dict[str, Any] = dict.fromkeys(OUTPUT_KEYS)
    out.update(fields)
    if out.get("exception") is None:
        out.pop("exception", None)
    return out


def _shown_id(run_id: str | None) -> str | None:
    """A run id as it may be printed: only a well-formed one (an argument can be anything)."""
    return run_id if is_run_id(run_id) else None


def _stored_state(run_id: str | None) -> str | None:
    """The manifest state of an existing run (`running`, `stopped`, ...), or None if unreadable."""
    if run_id is None:
        return None
    try:
        from mlops_factory.paths import FactoryPaths, find_project_root
        from mlops_factory.quick.ids import QuickPaths
        from mlops_factory.quick.manifest import RunStore

        return str(RunStore(QuickPaths(FactoryPaths(find_project_root()), run_id)).read_manifest().state)
    except Exception:  # noqa: BLE001 - an unreadable run is reported by the refusal's own reason
        return None


def _refusal(err: QuickError, run_id: str | None = None) -> int:
    code = err.exit_code
    shown = _shown_id(err.run_id or run_id)
    # a run that exists is reported in the state it is in (a busy `running` run is not "failed")
    state = _stored_state(shown) if err.run_created else None
    _print(
        _payload(
            run_id=shown,
            run_created=err.run_created,
            state=state or ("stopped" if code == 75 else "failed"),
            reason=err.reason.value,
            exit_code=code,
        )
    )
    # an asset, encoder, plugin or text refusal names the rule in the one stderr line (`why` is
    # `asset_<rule>`, `encoder_<rule>`, `plugin_<rule>` or `text_<rule>`: a code, never a value)
    why = err.detail.get("why")
    shown = (
        why if isinstance(why, str) and why.startswith(_SHOWN_WHY_PREFIXES) and why.isidentifier() else None
    )
    _reason_line(err.reason.value, shown)
    return code


def _internal(exc: BaseException, run_id: str | None = None) -> int:
    name = type(exc).__name__  # the message can hold a value: only the class name leaves
    _print(
        _payload(
            run_id=_shown_id(run_id),
            run_created=False if run_id is None else None,
            state="failed",
            reason=Reason.internal_error.value,
            exit_code=1,
            exception=name,
        )
    )
    _reason_line(Reason.internal_error.value, name)
    return 1


def _handled(body: Callable[[], int], run_id: str | None = None) -> NoReturn:
    """Run a command body that prints its payload and returns the exit code; any error becomes the contract's
    JSON line and exit code (a `QuickError` by its reason, any other exception by its class name)."""
    try:
        code = body()
    except typer.Exit:
        raise
    except QuickError as err:
        code = _refusal(err, run_id)
    except Exception as exc:  # noqa: BLE001 - never print a library's message: it can quote a value
        code = _internal(exc, run_id)
    raise typer.Exit(code)


def _fpaths(run_id: str | None = None) -> Any:
    """The factory paths of the project that holds the working directory, or exit 3 (outside a project).
    `run_id`: the id drawn for a new run, shown with the refusal (design 18 section 4.1)."""
    from mlops_factory.paths import FactoryPaths, ProjectRootError, find_project_root

    try:
        return FactoryPaths(find_project_root())
    except ProjectRootError:
        _print(
            _payload(
                run_id=run_id, run_created=False, state="failed", reason=OUTSIDE_PROJECT, exit_code=EXIT_ROOT
            )
        )
        _reason_line(OUTSIDE_PROJECT)
        raise typer.Exit(EXIT_ROOT) from None


def _run_payload(qr: Any) -> dict[str, Any]:
    from mlops_factory.quick import pipeline

    outcome = qr.outcome
    state = outcome.state if outcome.state in ("succeeded", "stopped", "failed") else "failed"
    out = pipeline.summarize(qr.store)
    out.update(
        run_created=True,
        state=state,
        reason=outcome.reason if outcome.state != "succeeded" else None,
        exit_code=outcome.exit_code,
        exception=outcome.exception,
    )
    return _payload(**out)


# ----------------------------------------------------------------------------- run


def _build_request(
    data: str | None,
    asset: str | None,
    target: str | None,
    task: str | None,
    time_column: str | None,
    group_column: str | None,
    exclude: list[str] | None,
    metric: str | None,
    trials: int | None,
    minutes: int | None,
    seed: int | None,
    profile: str | None,
    text_column: str | None = None,
    encoder: str | None = None,
) -> Any:
    from mlops_factory.quick.request import QuickRequest

    missing = [n for n, v in (("target", target),) if v is None]
    if missing:
        raise QuickError(Reason.invalid_argument, fields=missing, why="required")
    if (data is None) == (asset is None):
        # exactly one input: a file (`--data`) or a fetched, registered dataset (`--asset hf:<id>`; D06)
        raise QuickError(
            Reason.invalid_argument,
            fields=["asset", "data"],
            why="exclusive" if data is not None else "required",
        )
    given: dict[str, Any] = {
        "task": task,
        "time_column": time_column,
        "group_column": group_column,
        "text_column": text_column,
        "encoder": encoder,
        "exclude": tuple(exclude) if exclude else None,
        "metric": metric,
        "trials": trials,
        "minutes": minutes,
        "seed": seed,
        "profile": profile,
    }
    options = {k: v for k, v in given.items() if v is not None}
    assert target is not None
    # an absolute path (NOT the real path: a symlink must still be refused by the intake) so that the stored
    # request does not depend on the working directory of a later resume
    return QuickRequest(data=os.path.abspath(data) if data else data, asset=asset, target=target, **options)


def _do_run(
    data: str | None,
    asset: str | None,
    target: str | None,
    task: str | None,
    time_column: str | None,
    group_column: str | None,
    exclude: list[str] | None,
    metric: str | None,
    trials: int | None,
    minutes: int | None,
    seed: int | None,
    profile: str | None,
    resume: str | None,
    new_id: str,
    text_column: str | None = None,
    encoder: str | None = None,
) -> int:
    from mlops_factory.quick import pipeline
    from mlops_factory.quick.request import ResumeRequest

    others = (
        data,
        asset,
        target,
        task,
        time_column,
        group_column,
        text_column,
        encoder,
        metric,
        trials,
        minutes,
        seed,
        profile,
    )
    if resume is not None:
        if any(v is not None for v in others) or exclude:
            raise QuickError(Reason.resume_with_args)
        ResumeRequest(run_id=resume)  # a malformed id is run_not_found (64)
        return _finish(pipeline.resume_quick(_fpaths(), resume))
    request = _build_request(
        data,
        asset,
        target,
        task,
        time_column,
        group_column,
        exclude,
        metric,
        trials,
        minutes,
        seed,
        profile,
        text_column,
        encoder,
    )
    return _finish(pipeline.run_quick(_fpaths(new_id), request, run_id=new_id))


def _finish(qr: Any) -> int:
    payload = _run_payload(qr)
    _print(payload)
    code = int(payload["exit_code"])
    _reason_line(payload["reason"], payload.get("exception"))
    return code


@quick_app.command("run")
def run(
    data: Annotated[
        str | None, typer.Option("--data", help="CSV, TSV or Parquet file (not under .factory)")
    ] = None,
    asset: Annotated[
        str | None,
        typer.Option(
            "--asset",
            help="a fetched, registered Hugging Face dataset hf:<id> (instead of --data; never fetches)",
        ),
    ] = None,
    target: Annotated[str | None, typer.Option("--target", help="the column to predict")] = None,
    task: Annotated[str | None, typer.Option("--task", help="auto | classification | regression")] = None,
    time_column: Annotated[
        str | None, typer.Option("--time-column", help="split by time order on this column")
    ] = None,
    group_column: Annotated[
        str | None, typer.Option("--group-column", help="keep each group of this column in one split")
    ] = None,
    text_column: Annotated[
        str | None,
        typer.Option(
            "--text-column",
            help="a text column to embed with --encoder (one column; needs the text-embed plugin approved)",
        ),
    ] = None,
    encoder: Annotated[
        str | None,
        typer.Option(
            "--encoder",
            help="a fetched, registered Hugging Face encoder hf:<id> for --text-column (never fetches)",
        ),
    ] = None,
    exclude: Annotated[
        list[str] | None, typer.Option("--exclude", help="a column not to use (repeatable)")
    ] = None,
    metric: Annotated[str | None, typer.Option("--metric", help="the primary metric of the task")] = None,
    trials: Annotated[
        int | None, typer.Option("--trials", help="search trials in total (1-200, default 20)")
    ] = None,
    minutes: Annotated[
        int | None, typer.Option("--minutes", help="time limit of the whole run (default 10)")
    ] = None,
    seed: Annotated[int | None, typer.Option("--seed", help="seed (default 42)")] = None,
    profile: Annotated[
        str | None, typer.Option("--profile", help="lite | standard | extended (default lite)")
    ] = None,
    resume: Annotated[
        str | None, typer.Option("--resume", help="continue a stopped or crashed run (no other option)")
    ] = None,
) -> None:
    """Run the ten steps on a table and report how well the target can be predicted (a dev result)."""
    new_id = (
        new_run_id()
    )  # drawn first: a run that stops before it starts still has its id (design 18 section 4.1)
    _handled(
        lambda: _do_run(
            data,
            asset,
            target,
            task,
            time_column,
            group_column,
            exclude,
            metric,
            trials,
            minutes,
            seed,
            profile,
            resume,
            new_id,
            text_column,
            encoder,
        ),
        resume or new_id,
    )


# ----------------------------------------------------------------------------- list, show, report


def _do_list(limit: int) -> int:
    from mlops_factory.quick import pipeline

    rows = pipeline.list_runs(_fpaths(), limit)
    _print({"runs": rows, "count": len(rows), "limit": limit, "exit_code": 0})
    return 0


@quick_app.command("list")
def list_runs(
    limit: Annotated[int, typer.Option("--limit", help="how many runs to show, newest first")] = 20,
) -> None:
    """The runs under .factory/quick, newest first."""
    _handled(lambda: _do_list(limit))


def _do_show(run_id: str) -> int:
    from mlops_factory.quick import pipeline
    from mlops_factory.quick.request import ResumeRequest

    ResumeRequest(run_id=run_id)
    out = pipeline.show_run(_fpaths(), run_id)
    _print(_payload(**{**out, "run_created": True, "exit_code": 0}))
    return 0


@quick_app.command("show")
def show(run_id: Annotated[str, typer.Argument(help="a run id: YYYYMMDD-uuid")]) -> None:
    """The summary of one run (read only)."""
    _handled(lambda: _do_show(run_id), run_id)


def _do_report(run_id: str) -> int:
    from mlops_factory.quick import pipeline
    from mlops_factory.quick.request import ResumeRequest

    ResumeRequest(run_id=run_id)
    fpaths = _fpaths()
    try:
        out = pipeline.regenerate_report(fpaths, run_id)
    except pipeline.ReportNotReady:
        # nothing to report yet: the run is shown in the state it is in (it may be resumable), not as failed
        shown = pipeline.show_run(fpaths, run_id)
        _print(_payload(**{**shown, "run_created": True, "reason": pipeline.NOT_READY, "exit_code": 1}))
        _reason_line(pipeline.NOT_READY)
        return 1
    _print(_payload(**{**out, "run_created": True, "exit_code": 0}))
    return 0


@quick_app.command("report")
def report(run_id: Annotated[str, typer.Argument(help="a run id: YYYYMMDD-uuid")]) -> None:
    """Rebuild the report of a run from its stored results (idempotent)."""
    _handled(lambda: _do_report(run_id), run_id)
