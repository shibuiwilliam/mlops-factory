"""`factory ops ...` commands (L02). `cli/main.py` mounts them:
`app.add_typer(ops_app, name="ops")`. Also runnable as `python -m mlops_factory.loops.operations.cli`.

- `factory ops run --case C --stream S --observations FILE.jsonl [--simulated] [--ports BLUE,GREEN]
  [--router-url URL]`: creates or resumes the operations loop of (case, stream) and processes the
  observations (JSON lines: drift checks, label checks, service checks); an observation processed before
  is skipped. Review requests go to the project's review queue (F02, through `interfaces.labeling`); a
  known failure is rolled back through a release controller for the given ports and router (without
  them the loop hands the failure to people), only when the operation policy allows the loop's own
  registered actor `ops-loop` (token in `FACTORY_OPS_TOKEN`) to roll back.
- `factory ops status --case C --stream S`: incidents, actions, improvement cases (ids, digests, counts).
- `factory ops resolve --case C --stream S --incident D --reason TEXT`: a person closes an incident the
  loop handed back. The person is the owner of a G03 token (`FACTORY_OPERATOR_TOKEN`, or typed at a
  terminal), never a claimed name or role; agent/service roles, the loops' own actor names and calls
  from inside a Claude session are refused. Pending effects of the incident are cancelled.
- `factory ops report --case C --stream S --report D --reference FILE --current FILE`: the Evidently
  offline page of a drift check the loop processed (reference: a train/dev Parquet that passes O02's
  reference-file guard; current: the window's inputs). Simulated loops get a simulated banner.

Output is one JSON object (ids, digests, counts, reason codes; never inputs, texts or labels).
Exit codes: 0 done, 1 the command could not run, 3 outside the project boundary, 64 refused (e.g. a
broken ledger chain, a non-human resolver), 75 another process works on the loop.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Annotated, Any

import typer

from mlops_factory.cli.case_args import case_callback

EXIT_FAIL, EXIT_BOUNDARY, EXIT_REFUSED, EXIT_BUSY = 1, 3, 64, 75
OPERATOR_TOKEN_ENV = "FACTORY_OPERATOR_TOKEN"  # noqa: S105 - the variable's name (the G03 apps' name)
OPS_TOKEN_ENV = "FACTORY_OPS_TOKEN"  # noqa: S105 - the variable's name, not a token

ops_app = typer.Typer(no_args_is_help=True, help="The operations and diagnosis loop (L02)")

CaseOpt = Annotated[str, typer.Option(help="case id (<case>_demo)", callback=case_callback())]
StreamOpt = Annotated[str, typer.Option(help="observation stream (one loop per case and stream)")]


def _root() -> Path:
    from mlops_factory.paths import ProjectRootError, find_project_root

    try:
        return find_project_root()
    except ProjectRootError as exc:
        print(f"ops: project boundary error: {exc}", file=sys.stderr)
        raise typer.Exit(EXIT_BOUNDARY) from exc


def _operator_token() -> str | None:
    if token := os.environ.get(OPERATOR_TOKEN_ENV):
        return token
    if not sys.stdin.isatty():
        print(f"ops: set {OPERATOR_TOKEN_ENV} or run in a terminal to type the token", file=sys.stderr)
        raise typer.Exit(EXIT_REFUSED)
    value: str = typer.prompt("token", hide_input=True)
    return value


def _print(data: Any) -> None:
    print(json.dumps(data, sort_keys=True, ensure_ascii=False, default=str))


def _fail(cmd: str, exc: Exception, code: int = EXIT_FAIL) -> typer.Exit:
    print(f"ops {cmd}: {type(exc).__name__}: {exc}"[:600], file=sys.stderr)
    return typer.Exit(code)


@ops_app.command("run")
def run_cmd(
    case: CaseOpt,
    stream: StreamOpt,
    observations: Annotated[Path, typer.Option(help="JSON-lines file of observations")],
    simulated: Annotated[bool, typer.Option(help="the stream is a replay (simulated evidence)")] = False,
    ports: Annotated[
        str | None, typer.Option(help="Blue,Green worker ports of the release controller")
    ] = None,
    router_url: Annotated[str | None, typer.Option(help="router URL for the release controller")] = None,
) -> None:
    """Process observations (idempotent per observation)."""
    from pydantic import ValidationError

    from .loop import OperationsLoop, OpsConfig
    from .model import load_observations
    from .store import LoopBusy, OpsError

    root = _root()
    controller = None
    if ports is not None:
        try:
            blue, green = (int(p) for p in ports.split(","))
        except ValueError as exc:
            raise typer.BadParameter("--ports is BLUE,GREEN") from exc

        def controller(c: str) -> Any:
            from mlops_factory.paths import FactoryPaths
            from mlops_factory.release.controller import ControllerConfig, ReleaseController

            return ReleaseController(
                FactoryPaths(root), ControllerConfig(case=c, ports=(blue, green), router_url=router_url)
            )

    try:
        obs = load_observations(observations)
        cfg = OpsConfig(case=case, stream=stream, simulated=simulated, token=os.environ.get(OPS_TOKEN_ENV))
        loop = OperationsLoop(root, cfg, controller=controller)
        out = loop.run(obs)
    except LoopBusy as exc:
        raise _fail("run", exc, EXIT_BUSY) from exc
    except (OpsError, ValidationError, OSError, ValueError) as exc:
        raise _fail("run", exc) from exc
    _print(out)
    if out.get("state") == "refused":
        raise typer.Exit(EXIT_REFUSED)


@ops_app.command("status")
def status_cmd(case: CaseOpt, stream: StreamOpt) -> None:
    """The loop's incidents, actions and improvement cases."""
    from .loop import OperationsLoop, OpsConfig
    from .store import OpsError

    root = _root()
    try:
        from mlops_factory.control.ledger import Ledger
        from mlops_factory.paths import FactoryPaths

        from . import store

        with Ledger(FactoryPaths(root).control_db) as led:
            lid = store.loop_id(case, stream)
            if not store.exists(led, lid):
                raise OpsError(f"no operations loop {lid}")
            simulated = store.fold(led, lid).simulated
        out = OperationsLoop(root, OpsConfig(case=case, stream=stream, simulated=simulated)).status()
    except (OpsError, OSError, ValueError) as exc:
        raise _fail("status", exc) from exc
    _print(out)


@ops_app.command("resolve")
def resolve_cmd(
    case: CaseOpt,
    stream: StreamOpt,
    incident: Annotated[str, typer.Option(help="incident digest")],
    reason: Annotated[str, typer.Option(help="why it is closed")],
) -> None:
    """A person (G03 token in FACTORY_OPERATOR_TOKEN, or typed) closes an incident the loop handed back."""
    from .loop import resolve
    from .store import OpsError

    root = _root()
    token = _operator_token()
    try:
        out = resolve(root, case, stream, incident, token=token, reason=reason)
    except OpsError as exc:
        raise _fail("resolve", exc, EXIT_REFUSED) from exc
    _print(out)


@ops_app.command("report")
def report_cmd(
    case: CaseOpt,
    stream: StreamOpt,
    report: Annotated[str, typer.Option(help="DriftReport digest the loop processed")],
    reference: Annotated[Path, typer.Option(help="train/dev Parquet of the monitored inputs")],
    current: Annotated[Path, typer.Option(help="Parquet of the window's monitored inputs")],
) -> None:
    """Render the Evidently offline page of a drift check (O02's renderer)."""
    import pandas as pd

    from mlops_factory.monitoring.drift.guard import AcceptanceRefused, check_reference_file
    from mlops_factory.paths import FactoryPaths

    from .offline import offline_report
    from .store import OpsError

    root = _root()
    try:
        ref = check_reference_file(reference, paths=FactoryPaths(root))
        out = offline_report(
            root,
            case,
            stream,
            report=report,
            reference=pd.read_parquet(ref),
            current=pd.read_parquet(current),
        )
    except (AcceptanceRefused, OpsError, OSError, ValueError) as exc:
        raise _fail("report", exc) from exc
    _print(out)


if __name__ == "__main__":  # pragma: no cover - `python -m mlops_factory.loops.operations.cli`
    ops_app()
