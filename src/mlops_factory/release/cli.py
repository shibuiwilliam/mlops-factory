"""`factory release ...` commands (S05).

`cli/main.py` mounts them: `app.add_typer(release_app, name="release")`.

    factory release deploy --case anomaly_demo --candidate sha256:<64 hex> --permit <permit id> \
        --shadow-input <parquet> [--expected-generation N] [--router-url http://127.0.0.1:8000] \
        [--blue-port 8101] [--green-port 8102] [--no-registry]
    factory release rollback --case anomaly_demo --reason "<why>" [--expected-generation N]
    factory release reconcile --case anomaly_demo
    factory release guard --case anomaly_demo --op <op id> [--window-s 60] [--poll-s 0.5]
    factory release status --case anomaly_demo
    factory release outcome --case anomaly_demo --op <op id>
    factory release retention --case anomaly_demo

Also runnable as `python -m mlops_factory.release.cli ...`. Green workers are started as processes of
this project (`slots.ProcessLauncher`); the Registry alias follow-up uses the factory MLflow server
when it runs, else its SQLite store (`--no-registry` skips it). The shadow input is a Parquet table
of the case's input columns (a `row_id` column is dropped); its rows are sent to Blue and Green and
never printed or stored.

Every command prints one JSON object. Exit codes: 0 completed (or the state was read; `reconcile`:
the route names the recorded release and no operation is left active; `guard`: no rollback was
needed), 1 aborted or rolled back (the route is the known previous one; `reconcile`: still
inconsistent or an operation still active), 3 project boundary error, 64 refused before anything
started, 73 another release operation is active.

`guard` watches a completed deploy only while the command runs (it is not a daemon): run it right
after `deploy` for the recovery window you want covered.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer

from mlops_factory.cli.case_args import case_callback
from mlops_factory.paths import FactoryPaths, ProjectRootError, find_project_root

EXIT_OK, EXIT_FAIL, EXIT_BOUNDARY, EXIT_REFUSED, EXIT_BUSY = 0, 1, 3, 64, 73

release_app = typer.Typer(no_args_is_help=True, help="Blue-Green release, rollback and recovery (S05)")


@release_app.callback()
def _release() -> None:
    """Blue-Green releases: Green checks, route switch, drain, rollback, reconcile (S05)."""


def _paths() -> FactoryPaths:
    try:
        return FactoryPaths(find_project_root())
    except ProjectRootError as exc:
        typer.echo(f"project boundary error: {exc}", err=True)
        raise typer.Exit(EXIT_BOUNDARY) from exc


def _emit(obj: Any) -> None:
    typer.echo(json.dumps(obj, indent=1, ensure_ascii=False, default=str))


def _controller(
    paths: FactoryPaths,
    case: str,
    *,
    router_url: str | None,
    blue_port: int,
    green_port: int,
    registry: bool,
) -> Any:
    from .controller import ControllerConfig, ReleaseController

    tracking = None
    if registry:
        try:
            from mlops_factory.cases.anomaly_demo.pipeline import open_tracking

            tracking = open_tracking(paths.root)
        except Exception as exc:  # noqa: BLE001 - the alias is a follow-up; the release goes on
            typer.echo(
                f"registry unavailable ({type(exc).__name__}); the alias follow-up is skipped", err=True
            )
    cfg = ControllerConfig(case=case, ports=(blue_port, green_port), router_url=router_url)
    return ReleaseController(paths, cfg, registry=tracking)


def _shadow_records(path: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    if "row_id" in table.column_names:
        table = table.drop_columns(["row_id"])
    return list(table.to_pylist())


def _finish(result: Any) -> None:
    _emit(result.as_dict())
    raise typer.Exit(EXIT_OK if result.ok else EXIT_FAIL)


CaseOpt = Annotated[str, typer.Option("--case", "-c", help="case id (<case>_demo)", callback=case_callback())]
RouterOpt = Annotated[str | None, typer.Option("--router-url", help="the router, for drain and confirmation")]
BlueOpt = Annotated[int, typer.Option("--blue-port")]
GreenOpt = Annotated[int, typer.Option("--green-port")]
GenOpt = Annotated[int | None, typer.Option("--expected-generation", help="refuse unless the route is at it")]


@release_app.command("deploy")
def deploy_cmd(
    case: CaseOpt,
    candidate: Annotated[str, typer.Option("--candidate", help="frozen candidate digest")],
    permit: Annotated[str, typer.Option("--permit", help="the human's release permit id")],
    shadow_input: Annotated[Path, typer.Option("--shadow-input", help="Parquet of input records")],
    expected_generation: GenOpt = None,
    router_url: RouterOpt = "http://127.0.0.1:8000",
    blue_port: BlueOpt = 8101,
    green_port: GreenOpt = 8102,
    no_registry: Annotated[bool, typer.Option("--no-registry")] = False,
) -> None:
    """Start Green, check it, switch the route under the permit, drain Blue."""
    from .controller import ReleaseRefused
    from .store import ReleaseBusy

    paths = _paths()
    ctl = _controller(
        paths,
        case,
        router_url=router_url,
        blue_port=blue_port,
        green_port=green_port,
        registry=not no_registry,
    )
    try:
        records = _shadow_records(shadow_input)
        result = ctl.deploy(
            candidate, permit, shadow_records=records, expected_generation=expected_generation
        )
    except ReleaseRefused as exc:
        _emit({"state": "refused", "reasons": list(exc.reasons)})
        raise typer.Exit(EXIT_REFUSED) from exc
    except ReleaseBusy as exc:
        _emit({"state": "busy", "reasons": [str(exc)]})
        raise typer.Exit(EXIT_BUSY) from exc
    except OSError as exc:
        _emit({"state": "refused", "reasons": [f"shadow input unreadable ({type(exc).__name__})"]})
        raise typer.Exit(EXIT_REFUSED) from exc
    _finish(result)


@release_app.command("rollback")
def rollback_cmd(
    case: CaseOpt,
    reason: Annotated[str, typer.Option("--reason", help="why (kept in the operation record)")],
    expected_generation: GenOpt = None,
    router_url: RouterOpt = "http://127.0.0.1:8000",
    blue_port: BlueOpt = 8101,
    green_port: GreenOpt = 8102,
    no_registry: Annotated[bool, typer.Option("--no-registry")] = False,
) -> None:
    """Back to the release the current one replaced."""
    from .controller import ReleaseRefused
    from .store import ReleaseBusy

    paths = _paths()
    ctl = _controller(
        paths,
        case,
        router_url=router_url,
        blue_port=blue_port,
        green_port=green_port,
        registry=not no_registry,
    )
    try:
        result = ctl.rollback(reason=reason, expected_generation=expected_generation)
    except ReleaseRefused as exc:
        _emit({"state": "refused", "reasons": list(exc.reasons)})
        raise typer.Exit(EXIT_REFUSED) from exc
    except ReleaseBusy as exc:
        _emit({"state": "busy", "reasons": [str(exc)]})
        raise typer.Exit(EXIT_BUSY) from exc
    _finish(result)


@release_app.command("reconcile")
def reconcile_cmd(
    case: CaseOpt,
    router_url: RouterOpt = "http://127.0.0.1:8000",
    blue_port: BlueOpt = 8101,
    green_port: GreenOpt = 8102,
    no_registry: Annotated[bool, typer.Option("--no-registry")] = False,
) -> None:
    """Finish abandoned operations; make the route name the recorded release."""
    paths = _paths()
    ctl = _controller(
        paths,
        case,
        router_url=router_url,
        blue_port=blue_port,
        green_port=green_port,
        registry=not no_registry,
    )
    results = ctl.reconcile()
    status = ctl.status()
    _emit({"results": [r.as_dict() for r in results], "status": status})
    if not status["consistent"] or status["active_operation"] is not None:
        raise typer.Exit(EXIT_FAIL)


@release_app.command("guard")
def guard_cmd(
    case: CaseOpt,
    op: Annotated[str, typer.Option("--op", help="the completed deploy to watch")],
    window_s: Annotated[float, typer.Option("--window-s", help="how long to watch")] = 60.0,
    poll_s: Annotated[float, typer.Option("--poll-s")] = 0.5,
    router_url: RouterOpt = "http://127.0.0.1:8000",
    blue_port: BlueOpt = 8101,
    green_port: GreenOpt = 8102,
    no_registry: Annotated[bool, typer.Option("--no-registry")] = False,
) -> None:
    """Watch a deploy; roll back at once if its worker fails or its 5xx rate breaks the contract."""
    from .controller import ReleaseRefused
    from .store import ReleaseBusy

    paths = _paths()
    ctl = _controller(
        paths,
        case,
        router_url=router_url,
        blue_port=blue_port,
        green_port=green_port,
        registry=not no_registry,
    )
    try:
        result = ctl.guard(op, window_s=window_s, poll_s=poll_s)
    except ReleaseRefused as exc:
        _emit({"state": "refused", "reasons": list(exc.reasons)})
        raise typer.Exit(EXIT_REFUSED) from exc
    except ReleaseBusy as exc:
        _emit({"state": "busy", "reasons": [str(exc)]})
        raise typer.Exit(EXIT_BUSY) from exc
    _emit(result.as_dict())
    raise typer.Exit(EXIT_FAIL if result.rolled_back else EXIT_OK)


@release_app.command("status")
def status_cmd(
    case: CaseOpt,
    no_registry: Annotated[bool, typer.Option("--no-registry")] = False,
) -> None:
    """What is deployed (release record and route); the alias only as a follow-up."""
    paths = _paths()
    ctl = _controller(paths, case, router_url=None, blue_port=8101, green_port=8102, registry=not no_registry)
    _emit(ctl.status())


@release_app.command("outcome")
def outcome_cmd(case: CaseOpt, op: Annotated[str, typer.Option("--op", help="release operation id")]) -> None:
    """The switch explained from the request records (counts and codes only)."""
    from .outcome import switch_outcome

    paths = _paths()
    try:
        out = switch_outcome(paths, case, op)
    except KeyError as exc:
        _emit({"state": "unknown_operation", "op": op})
        raise typer.Exit(EXIT_REFUSED) from exc
    _emit(out.as_dict())


@release_app.command("retention")
def retention_cmd(case: CaseOpt) -> None:
    """Which recorded releases are kept, and why."""
    from .retention import retention

    _emit([r.as_dict() for r in retention(_paths(), case)])


if __name__ == "__main__":
    release_app()
