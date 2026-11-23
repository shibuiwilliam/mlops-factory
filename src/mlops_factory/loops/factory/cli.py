"""`factory factory-loop ...` (L03). `cli/main.py` mounts `factory_loop_app` as `factory-loop`. Also
runnable as `python -m mlops_factory.loops.factory.cli`.

- `compare --arm MODE@HARNESS --arm ... [--split dev] [--repeats N] [--task NAME ...] [--model ID]
  [--claude scripted|PATH] [--max-runs N] [--tasks DIR]`: create or resume the identical comparison
  (same spec, same id) and run it. MODE is `single_shot` or `dev_loop`; HARNESS a harness version of the
  task set. The regression split is refused here (held out for candidates).
- `resume COMPARISON [--max-runs N]`, `status COMPARISON`, `report COMPARISON` (writes the report:
  every run's eight measures, per-arm aggregates with intervals, pairs of arms; exploratory).
- `propose --failure ID --base HARNESS [--change FILE.json] [--revision N]`: a candidate from a failure
  registered in `harness/failures.py`; without `--change` the rule for the failure's signal derives it.
  Refusals are recorded and printed with their codes. A new `--revision` is a new candidate.
- `evaluate CANDIDATE`: the candidate against its base on the regression split; records the verdict.
  One evaluation per candidate (a later call resumes it; another model is refused).
- `promote CANDIDATE --reason TEXT`: a factory admin (G03 token in `FACTORY_OPERATOR_TOKEN`, or typed
  at a terminal) adopts a candidate that passed: a new harness version in the registry.
- `versions [--basis scripted|real]`: the harness registries (one per basis, separate from the product
  evaluator's version).

`--claude scripted` (the default) plays each task's scripted steps with the fake CLI, which contacts no
service. A real CLI is admitted only when the H08 hardening is present (otherwise it is refused as
`real_cli_blocked:<item>`, ADR-0060); it still needs an explicit `--model` and is pinned (path and
`--version`). Output is one JSON object (ids, digests, counts, codes). Exit codes: 0 done, 1 could
not run, 3 outside the project boundary, 64 refused, 75 another process works on the comparison.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Annotated, Any

import typer

EXIT_FAIL, EXIT_BOUNDARY, EXIT_REFUSED, EXIT_BUSY = 1, 3, 64, 75
OPERATOR_TOKEN_ENV = "FACTORY_OPERATOR_TOKEN"  # noqa: S105 - the variable's name (the G03 apps' name)

factory_loop_app = typer.Typer(
    no_args_is_help=True, help="The factory-improvement loop: fixed tasks, harness comparisons (L03)"
)

TasksOpt = Annotated[Path | None, typer.Option("--tasks", help="task set directory (default: fixtures)")]
ClaudeOpt = Annotated[str, typer.Option(help="'scripted' (fake CLI, no service) or a Claude CLI path")]
MaxRunsOpt = Annotated[int | None, typer.Option(help="stop after this many runs (resume later)")]


def _root() -> Path:
    from mlops_factory.paths import ProjectRootError, find_project_root

    try:
        return find_project_root()
    except ProjectRootError as exc:
        print(f"factory-loop: project boundary error: {exc}", file=sys.stderr)
        raise typer.Exit(EXIT_BOUNDARY) from exc


def _print(data: Any) -> None:
    print(json.dumps(data, sort_keys=True, ensure_ascii=False, default=str))


def _loop(tasks: Path | None, claude: str = "scripted") -> Any:
    from .controller import FactoryLoop, Refused
    from .taskset import TaskSetError

    try:
        return FactoryLoop(_root(), tasks_dir=tasks, claude=claude)
    except Refused as exc:
        _print({"command": "factory-loop", "state": "refused", "codes": exc.codes})
        raise typer.Exit(EXIT_REFUSED) from exc
    except TaskSetError as exc:
        print(f"factory-loop: {exc}"[:600], file=sys.stderr)
        raise typer.Exit(EXIT_FAIL) from exc


def _guarded(cmd: str, fn: Any) -> Any:
    from .controller import Refused
    from .store import Busy, FactoryLoopError

    try:
        return fn()
    except Refused as exc:
        _print({"command": cmd, "state": "refused", "codes": exc.codes})
        raise typer.Exit(EXIT_REFUSED) from exc
    except Busy as exc:
        print(f"factory-loop {cmd}: {exc}"[:600], file=sys.stderr)
        raise typer.Exit(EXIT_BUSY) from exc
    except (FactoryLoopError, OSError, ValueError) as exc:
        print(f"factory-loop {cmd}: {type(exc).__name__}: {exc}"[:600], file=sys.stderr)
        raise typer.Exit(EXIT_FAIL) from exc


@factory_loop_app.command("compare")
def compare_cmd(
    arm: Annotated[list[str], typer.Option(help="MODE@HARNESS, at least two")],
    split: Annotated[str, typer.Option(help="dev (the regression split is held out)")] = "dev",
    repeats: Annotated[int, typer.Option(help="runs per task and arm")] = 1,
    task: Annotated[list[str] | None, typer.Option(help="task names (default: the whole split)")] = None,
    model: Annotated[str, typer.Option(help="Claude model id passed to every call")] = "scripted-claude",
    claude: ClaudeOpt = "scripted",
    max_runs: MaxRunsOpt = None,
    tasks: TasksOpt = None,
) -> None:
    """Compare harness versions and modes under the same snapshot, resources and model id."""
    loop = _loop(tasks, claude)
    with loop:
        _print(
            _guarded(
                "compare",
                lambda: loop.compare(
                    arm, split=split, repeats=repeats, model=model, tasks=task, max_runs=max_runs
                ),
            )
        )


@factory_loop_app.command("resume")
def resume_cmd(
    comparison: str, claude: ClaudeOpt = "scripted", max_runs: MaxRunsOpt = None, tasks: TasksOpt = None
) -> None:
    """Continue a comparison from where its events end."""
    loop = _loop(tasks, claude)
    with loop:
        _print(_guarded("resume", lambda: loop.run(comparison, max_runs=max_runs)))


@factory_loop_app.command("status")
def status_cmd(comparison: str, tasks: TasksOpt = None) -> None:
    """A comparison's state, runs, pause, invalidation and verdict."""
    loop = _loop(tasks)
    with loop:
        _print(_guarded("status", lambda: loop.status(comparison)))


@factory_loop_app.command("report")
def report_cmd(comparison: str, tasks: TasksOpt = None) -> None:
    """Write the report of a completed comparison (exploratory; every run counts)."""
    loop = _loop(tasks)
    with loop:
        report, path = _guarded("report", lambda: loop.report(comparison))
        _print(
            {
                "comparison": comparison,
                "report": path.relative_to(loop.root).as_posix(),
                "analysis": report.analysis,
                "notice": report.notice,
                "arms": [
                    {"arm": a.arm, "runs": a.runs, "completed": a.completed.model_dump(mode="json")}
                    for a in report.arms
                ],
                "verdict": report.verdict.model_dump(mode="json") if report.verdict else None,
            }
        )


@factory_loop_app.command("propose")
def propose_cmd(
    failure: Annotated[str, typer.Option(help="a failure id registered in harness/failures.py")],
    base: Annotated[str, typer.Option(help="the base harness version (name or digest)")],
    change: Annotated[
        Path | None, typer.Option(help="a submitted change (JSON) instead of the rule's")
    ] = None,
    revision: Annotated[int, typer.Option(help="a new candidate for the same change")] = 1,
    tasks: TasksOpt = None,
) -> None:
    """Build a harness candidate from a recorded failure (refusals are recorded)."""
    body = None
    if change is not None:
        try:
            body = json.loads(change.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"factory-loop propose: cannot read the change: {type(exc).__name__}", file=sys.stderr)
            raise typer.Exit(EXIT_FAIL) from exc
    loop = _loop(tasks)
    with loop:
        _print(_guarded("propose", lambda: loop.propose(failure, base, change=body, revision=revision)))


@factory_loop_app.command("evaluate")
def evaluate_cmd(
    candidate: str,
    model: Annotated[str, typer.Option(help="Claude model id passed to every call")] = "scripted-claude",
    claude: ClaudeOpt = "scripted",
    max_runs: MaxRunsOpt = None,
    tasks: TasksOpt = None,
) -> None:
    """Run a candidate and its base on the held-out regression split; record the verdict."""
    loop = _loop(tasks, claude)
    with loop:
        _print(_guarded("evaluate", lambda: loop.evaluate(candidate, model=model, max_runs=max_runs)))


@factory_loop_app.command("promote")
def promote_cmd(
    candidate: str,
    reason: Annotated[str, typer.Option(help="why it is adopted")],
    tasks: TasksOpt = None,
) -> None:
    """A factory admin adopts a candidate that passed (a new harness version)."""
    token = os.environ.get(OPERATOR_TOKEN_ENV)
    if not token:
        if not sys.stdin.isatty():
            print(f"factory-loop: set {OPERATOR_TOKEN_ENV} or run in a terminal", file=sys.stderr)
            raise typer.Exit(EXIT_REFUSED)
        token = typer.prompt("token", hide_input=True)
    loop = _loop(tasks)
    with loop:
        _print(_guarded("promote", lambda: loop.promote(candidate, token=token, reason=reason)))


@factory_loop_app.command("versions")
def versions_cmd(
    basis: Annotated[str | None, typer.Option(help="scripted or real (default: both)")] = None,
    tasks: TasksOpt = None,
) -> None:
    """The harness registry: adopted versions per basis (separate from the product evaluator)."""
    if basis not in (None, "scripted", "real"):
        raise typer.BadParameter("--basis is scripted or real")
    loop = _loop(tasks)
    with loop:
        _print({"versions": loop.versions(basis)})


if __name__ == "__main__":  # pragma: no cover - `python -m mlops_factory.loops.factory.cli`
    factory_loop_app()
