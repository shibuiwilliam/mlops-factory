"""`factory experiment ...` commands (L01). `cli/main.py` mounts them:
`app.add_typer(experiment_app, name="experiment")`.

- `factory experiment run CASE --request REQ [--profile lite] [--model M] [--proposer deterministic|claude]
  [--hypotheses FILE.json] [--claude PATH] [--claude-model ID] [--max-trials N]`: runs, or resumes, the
  experiment loop of the improvement request (one per project at a time). Prints the result summary.
- `factory experiment status --request REQ`: the request's latest loop (state, trials, budget).
- `factory experiment search [--case C] [--hypothesis TEXT] [--outcome O] [--request REQ] [--kind K]`:
  the memory index (decisions, reasons, hypotheses, evidence runs) as JSON lines.
- `factory experiment clean [--request REQ]`: deletes the workspaces of finished loops and every per-code
  DVC cache no open loop needs (the stored outputs, logs, frozen specs, ledger events and tracking runs
  stay). Refused (75) while a loop runs.

`--code-root` (a package tree standing in for the installed one) exists only when the environment has
`FACTORY_EXPERIMENT_TEST_HOOKS=1`; a loop that ran it is never frozen.

Output is JSON with ids, params, aggregate metrics and digests only (never rows, texts or labels).
Exit codes: 0 frozen or kept (keeping the incumbent is a normal outcome), 1 halted, 75 stopped by the
kill switch or another loop holds the lease, 64 the start was refused, 3 outside the project boundary.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Annotated, Any

import typer

from mlops_factory.cli.case_args import case_callback

EXIT_BOUNDARY = 3
TEST_HOOKS_ENV = (
    "FACTORY_EXPERIMENT_TEST_HOOKS"  # the same name as controller.TEST_HOOKS_ENV (no heavy import)
)

experiment_app = typer.Typer(no_args_is_help=True, help="The bounded experiment loop (L01)")


def _root() -> Path:
    from mlops_factory.paths import ProjectRootError, find_project_root

    try:
        return find_project_root()
    except ProjectRootError as exc:
        print(f"experiment: project boundary error: {exc}", file=sys.stderr)
        raise typer.Exit(EXIT_BOUNDARY) from exc


def _print(data: Any) -> None:
    print(json.dumps(data, sort_keys=True, ensure_ascii=False, default=str))


CaseArg = Annotated[str, typer.Argument(help="anomaly_demo | forecast_demo", callback=case_callback())]
RequestOpt = Annotated[str, typer.Option(help="improvement request id (an Identifier)")]
ProfileOpt = Annotated[str, typer.Option(help="lite | standard | extended")]
ModelOpt = Annotated[
    str | None, typer.Option(help="model under study (default: the contract's comparison model)")
]
ProposerOpt = Annotated[str, typer.Option(help="deterministic | claude | codex | opencode")]
HypothesesOpt = Annotated[Path | None, typer.Option(help="JSON list of hypotheses (deterministic proposer)")]
ClaudeOpt = Annotated[str, typer.Option(help="Claude CLI executable")]
ClaudeModelOpt = Annotated[str | None, typer.Option(help="Claude model id")]
MaxTrialsOpt = Annotated[int | None, typer.Option(help="lower the trial cap of the request")]


def proposer_refusal(agent: str) -> str:
    """Why another agent cannot be the proposer (G14, ADR-0080): a proposal is tier T1 (no tools, a per-call
    cost cap), and the adapter's own capabilities say what it lacks. Read from the code, not assumed."""
    from mlops_factory.agents.adapter import TIER_REQUIRES

    if agent == "codex":
        from mlops_factory.agents.codex import REQUIRED_FLAGS, capabilities_of

        caps = capabilities_of(agent, "any", frozenset(REQUIRED_FLAGS) | {"--output-schema"}, hook_ok=True)
    else:
        from mlops_factory.agents.opencode import capabilities_of as oc_caps

        caps = oc_caps(agent, "any", frozenset({"--format"}), hook_ok=True)
    missing = caps.missing(TIER_REQUIRES["T1"])
    return (
        f"{agent} cannot be the proposer: a proposal is tier T1 and {agent} lacks {', '.join(missing)} "
        "(docs/user/guides/agents/)"
    )


def _run(
    case: str,
    request: str,
    profile: str,
    model: str | None,
    proposer: str,
    hypotheses: Path | None,
    claude: str,
    claude_model: str | None,
    max_trials: int | None,
    code_root: Path | None = None,
) -> None:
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
    elif proposer in ("codex", "opencode"):
        raise typer.BadParameter(proposer_refusal(proposer))
    else:
        raise typer.BadParameter("proposer must be deterministic, claude, codex or opencode")
    cfg = ExperimentConfig(
        case=case,
        request=request,
        profile=profile,  # type: ignore[arg-type]
        model=model,
        max_trials=max_trials,
        code_root=code_root,
    )
    out = ExperimentLoop(root, cfg, p).run()
    _print(out)
    raise typer.Exit(int(out.get("exit_code", 1)))


if os.environ.get(TEST_HOOKS_ENV) == "1":  # the test hook exists only in a test environment

    @experiment_app.command("run")
    def run_with_test_hook(
        case: CaseArg,
        request: RequestOpt,
        profile: ProfileOpt = "lite",
        model: ModelOpt = None,
        proposer: ProposerOpt = "deterministic",
        hypotheses: HypothesesOpt = None,
        claude: ClaudeOpt = "claude",
        claude_model: ClaudeModelOpt = None,
        max_trials: MaxTrialsOpt = None,
        code_root: Annotated[
            Path | None,
            typer.Option(hidden=True, help="test hook: a package tree standing in for the installed one"),
        ] = None,
    ) -> None:
        """Run or resume the experiment loop of one improvement request (test hooks enabled)."""
        _run(case, request, profile, model, proposer, hypotheses, claude, claude_model, max_trials, code_root)

else:

    @experiment_app.command("run")
    def run(
        case: CaseArg,
        request: RequestOpt,
        profile: ProfileOpt = "lite",
        model: ModelOpt = None,
        proposer: ProposerOpt = "deterministic",
        hypotheses: HypothesesOpt = None,
        claude: ClaudeOpt = "claude",
        claude_model: ClaudeModelOpt = None,
        max_trials: MaxTrialsOpt = None,
    ) -> None:
        """Run or resume the experiment loop of one improvement request."""
        _run(case, request, profile, model, proposer, hypotheses, claude, claude_model, max_trials)


@experiment_app.command()
def status(request: Annotated[str, typer.Option(help="improvement request id")]) -> None:
    """The request's latest experiment loop."""
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.loops.experiment import store
    from mlops_factory.loops.experiment.controller import summary
    from mlops_factory.paths import FactoryPaths

    with Ledger(FactoryPaths(_root()).control_db) as led:
        view = store.latest(led, request)
        if view is None:
            print(f"experiment: no loop for request {request}", file=sys.stderr)
            raise typer.Exit(1)
        _print(summary(view, led))


@experiment_app.command()
def search(
    case: Annotated[str | None, typer.Option()] = None,
    hypothesis: Annotated[str | None, typer.Option(help="text in the hypothesis or a param path")] = None,
    outcome: Annotated[
        str | None, typer.Option(help="adopted, kept, failed, refused, frozen, halted, ...")
    ] = None,
    request: Annotated[str | None, typer.Option()] = None,
    kind: Annotated[str | None, typer.Option(help="observation, trial, proposal, claim, loop")] = None,
) -> None:
    """Search the memory index of the experiment loops."""
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.loops.experiment.memory import search as find
    from mlops_factory.paths import FactoryPaths

    with Ledger(FactoryPaths(_root()).control_db) as led:
        for entry in find(led, case=case, hypothesis=hypothesis, outcome=outcome, request=request, kind=kind):
            _print(entry)


@experiment_app.command()
def clean(
    request: Annotated[str | None, typer.Option(help="only this request's finished loops")] = None,
) -> None:
    """Delete finished loops' workspaces and the DVC caches no open loop needs (outputs, logs, frozen
    specs, ledger events and tracking runs stay)."""
    from mlops_factory.loops.experiment.controller import clean as do_clean
    from mlops_factory.loops.experiment.store import LoopBusy

    try:
        _print(do_clean(_root(), request))
    except LoopBusy as exc:
        print(f"experiment: {exc}", file=sys.stderr)
        raise typer.Exit(75) from exc


if __name__ == "__main__":
    experiment_app()
