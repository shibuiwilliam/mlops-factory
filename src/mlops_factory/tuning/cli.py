"""`factory tune ...` commands (N02, ADR-0069). `cli/main.py` mounts them:
`app.add_typer(tune_app, name="tune")`.

- `factory tune run CASE --request REQ [--profile lite] [--model M] [--proposer deterministic|claude]
  [--hypotheses FILE.json] [--claude PATH] [--claude-model ID] [--max-trials N] [--trials-per-range N]`:
  runs, or resumes, the SEARCH loop of the improvement request: the experiment loop in which a hypothesis
  proposes search RANGES inside the case's TUNABLES and an expectation, and an Optuna study picks the points
  (one trial = one pipeline workflow). The deterministic proposer (no Claude) searches the whole tunable
  range of the model with the same study, so the two paths are compared on the same machinery. The stop
  rules (3 stalled improvements, the profile's trial cap, wall / CPU / USD limits, the kill switch) are the
  experiment loop's, unchanged. The loop ends at freezing ONE candidate: nothing here evaluates acceptance
  data or submits to the acceptance intake. Prints the result summary (JSON).
- `factory tune status --request REQ`: the latest loop's summary (with its search) and whether the study
  database passes the no-pickle check.
- `factory tune records --request REQ`: the typed trial records the ledger holds (one JSON line per
  trial: state, params, the dev value recomputed by the evaluator, the study and space ids). The dev values
  are the best of a search: optimistic, never an acceptance result.
- `factory tune report --request REQ [--loop ID] [--format json|text] [--study] [--reproduce] [--write]`
  (N03): the search report (counts, adopted chain, optimistic dev values, stop reason, seeds and digests).
  With --reproduce the exit code is 0 for a match, 1 for a mismatch, 2 when the history cannot be reproduced
  (a truncated history, an unverified space digest or a broken ledger chain are 2, never a success).

Output is JSON with ids, params, aggregate metrics and digests only (never rows, texts or labels).
Exit codes are the experiment loop's: 0 frozen or kept, 1 halted, 75 stopped (kill switch / another loop
runs), 64 the start was refused, 3 outside the project boundary.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, Any

import typer

from mlops_factory.cli.case_args import case_callback

EXIT_BOUNDARY = 3

tune_app = typer.Typer(no_args_is_help=True, help="Parameter search (Optuna) under the experiment loop (N02)")


def _root() -> Path:
    from mlops_factory.paths import ProjectRootError, find_project_root

    try:
        return find_project_root()
    except ProjectRootError as exc:
        print(f"tune: project boundary error: {exc}", file=sys.stderr)
        raise typer.Exit(EXIT_BOUNDARY) from exc


def _print(data: Any) -> None:
    print(json.dumps(data, sort_keys=True, ensure_ascii=False, default=str))


@tune_app.command("run")
def run(
    case: Annotated[str, typer.Argument(help="anomaly_demo | forecast_demo", callback=case_callback())],
    request: Annotated[str, typer.Option(help="improvement request id (an Identifier)")],
    profile: Annotated[str, typer.Option(help="lite | standard | extended")] = "lite",
    model: Annotated[
        str | None, typer.Option(help="model under study (default: the contract's comparison model)")
    ] = None,
    proposer: Annotated[str, typer.Option(help="deterministic | claude")] = "deterministic",
    hypotheses: Annotated[
        Path | None, typer.Option(help="JSON list of range hypotheses (deterministic proposer)")
    ] = None,
    claude: Annotated[str, typer.Option(help="Claude CLI executable")] = "claude",
    claude_model: Annotated[str | None, typer.Option(help="Claude model id")] = None,
    max_trials: Annotated[int | None, typer.Option(help="lower the trial cap of the request")] = None,
    trials_per_range: Annotated[
        int, typer.Option(help="points drawn from one admitted range before the proposer is asked again")
    ] = 3,
) -> None:
    """Run or resume the search loop of one improvement request."""
    from mlops_factory.loops.experiment.controller import ExperimentConfig, ExperimentLoop
    from mlops_factory.loops.experiment.proposers import ClaudeProposer, DeterministicProposer

    if profile not in ("lite", "standard", "extended"):
        raise typer.BadParameter("profile must be lite, standard or extended")
    root = _root()
    p: DeterministicProposer | ClaudeProposer
    if proposer == "claude":
        p = ClaudeProposer(claude, model=claude_model)
    elif proposer == "deterministic":
        p = DeterministicProposer.from_file(hypotheses) if hypotheses else DeterministicProposer()
    else:
        raise typer.BadParameter("proposer must be deterministic or claude")
    cfg = ExperimentConfig(
        case=case,
        request=request,
        profile=profile,  # type: ignore[arg-type]
        model=model,
        max_trials=max_trials,
        tuning=True,
        trials_per_range=trials_per_range,
    )
    out = ExperimentLoop(root, cfg, p).run()
    _print(out)
    raise typer.Exit(int(out.get("exit_code", 1)))


@tune_app.command()
def status(request: Annotated[str, typer.Option(help="improvement request id")]) -> None:
    """The request's latest loop with its search, and the study database check."""
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.loops.experiment import store
    from mlops_factory.loops.experiment.controller import summary
    from mlops_factory.paths import FactoryPaths
    from mlops_factory.tuning.study import pickle_free, study_db_path

    paths = FactoryPaths(_root())
    with Ledger(paths.control_db) as led:
        view = store.latest(led, request)
        if view is None:
            print(f"tune: no loop for request {request}", file=sys.stderr)
            raise typer.Exit(1)
        out = summary(view, led)
    db = study_db_path(paths, view.case)
    out["study_db"] = {
        "path": db.relative_to(paths.root).as_posix(),
        "exists": db.is_file(),
        "pickle_free": pickle_free(db) if db.is_file() else None,
    }
    _print(out)


@tune_app.command()
def records(request: Annotated[str, typer.Option(help="improvement request id")]) -> None:
    """The typed trial records of the request's loops (from the ledger: the study is only a working store)."""
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.loops.experiment import store
    from mlops_factory.paths import FactoryPaths

    with Ledger(FactoryPaths(_root()).control_db) as led:
        for lid in store.loops_for(led, request):
            for e in store.events(led, lid):
                if e["kind"] == "tuning_trial":
                    _print({"loop": lid, **e["detail"]})


@tune_app.command()
def report(
    request: Annotated[str, typer.Option(help="improvement request id")],
    loop: Annotated[
        str | None, typer.Option(help="a search loop id (default: the request's latest search loop)")
    ] = None,
    fmt: Annotated[str, typer.Option("--format", help="json | text")] = "json",
    study: Annotated[
        bool,
        typer.Option(
            "--study", help="also compare the ledger's records with the study DB (does not modify the study)"
        ),
    ] = False,
    reproduce: Annotated[
        bool, typer.Option("--reproduce", help="re-ask the recorded points from a fresh in-memory study")
    ] = False,
    write: Annotated[
        bool, typer.Option("--write", help="also write .factory/reports/tuning/<loop>.json")
    ] = False,
) -> None:
    """The search report of a request: counts, adopted chain, dev values (optimistic), stop reason, seeds and
    digests, and how to reproduce. With --reproduce the exit code is 0 for a match, 1 for a mismatch and 2
    when the history cannot be reproduced (never a success)."""
    from mlops_factory.tuning.report import report_command

    if fmt not in ("json", "text"):
        raise typer.BadParameter("format must be json or text")
    text, code = report_command(
        _root(),
        request,
        loop=loop,
        fmt=fmt,  # type: ignore[arg-type]
        study=study,
        reproduce_it=reproduce,
        write=write,
    )
    print(text, end="")
    raise typer.Exit(code)


if __name__ == "__main__":
    tune_app()
