"""`factory feedback ...` commands (F01). `cli/main.py` mounts them:
`app.add_typer(feedback_app, name="feedback")`.

- `submit --file <json>`: one label (the same intake as `POST /feedback`); the token comes from
  `FACTORY_OPERATOR_TOKEN` or a hidden prompt in a terminal, never from argv;
- `decide-coverage --case <case> --min-coverage <x> [--min-labels n] --reason <text>`: records the
  minimum label coverage as a human decision (data owner or evaluation owner token);
- `cohorts --case <case> [--min-coverage <x> [--min-labels n]] [--as-of <iso>]`: the label watermark,
  the cohorts (per model) and their maturity, and the primary metric per candidate on mature cohorts
  only (counts, no labels);
- `snapshot --case <case> ...`: an immutable snapshot of the mature cohorts.

Without `--min-coverage` the case's recorded decision is used (none recorded: exit 1). A value given
on the command line is the caller's own: the output says whether it equals the recorded decision
(`policy_provenance.approved`); a snapshot built with an unapproved value is no training input unless
the run is marked simulated. `--as-of` may not be after now. Output is JSON with identifiers, counts
and digests; no label or input is printed. Exit codes: 0 done, 1 refused / nothing to snapshot,
3 project boundary, 64 usage.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer

from mlops_factory.cli.case_args import case_callback
from mlops_factory.paths import FactoryPaths, ProjectRootError, find_project_root

if TYPE_CHECKING:
    from .ledger import FeedbackLedger
    from .rules import CoveragePolicy

TOKEN_ENV = "FACTORY_OPERATOR_TOKEN"  # noqa: S105 - the variable's name, not a token
EXIT_FAIL, EXIT_BOUNDARY, EXIT_USAGE = 1, 3, 64

feedback_app = typer.Typer(no_args_is_help=True, help="delayed labels: intake, cohorts, snapshots (F01)")
Case = Annotated[
    str,
    typer.Option(
        "--case",
        help="anomaly_demo | fraud_demo | forecast_demo | recommendation_demo | vision_demo | nlp_demo",
        callback=case_callback(),
    ),
]
MinCoverage = Annotated[
    float | None,
    typer.Option(
        "--min-coverage",
        help="share of a cohort's predictions that need a label (default: the recorded human decision)",
    ),
]
MinLabels = Annotated[int, typer.Option("--min-labels", help="labels a mature cohort needs at least")]
AsOf = Annotated[str | None, typer.Option("--as-of", help="ISO time with a timezone, not after now")]


def _paths() -> FactoryPaths:
    try:
        return FactoryPaths(find_project_root())
    except ProjectRootError as exc:
        typer.echo(f"project boundary error: {exc}", err=True)
        raise typer.Exit(EXIT_BOUNDARY) from exc


def _out(value: Any) -> None:
    typer.echo(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=str))


def _as_of(text: str | None) -> datetime:
    now = datetime.now(UTC)
    if text is None:
        return now
    try:
        value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        typer.echo("--as-of must be an ISO time", err=True)
        raise typer.Exit(EXIT_USAGE) from exc
    if value.tzinfo is None:
        typer.echo("--as-of needs a timezone (e.g. Z)", err=True)
        raise typer.Exit(EXIT_USAGE)
    if value > now:
        typer.echo("--as-of may not be after now (cohorts not due yet would count as due)", err=True)
        raise typer.Exit(EXIT_USAGE)
    return value.astimezone(UTC)


def _policy(min_coverage: float, min_labels: int) -> CoveragePolicy:
    from .rules import CoveragePolicy

    try:
        return CoveragePolicy(min_coverage, min_labels)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(EXIT_USAGE) from exc


def _policy_for(
    ledger: FeedbackLedger, case: str, min_coverage: float | None, min_labels: int
) -> CoveragePolicy:
    """The caller's value, or the case's recorded decision."""
    if min_coverage is not None:
        return _policy(min_coverage, min_labels)
    decision = ledger.coverage_decision(case)
    if decision is None:
        typer.echo(
            f"no coverage decision is recorded for {case}: "
            "record one (decide-coverage) or pass --min-coverage",
            err=True,
        )
        raise typer.Exit(EXIT_FAIL)
    return _policy(decision.min_coverage, decision.min_labels)


def _token() -> str | None:
    if token := os.environ.get(TOKEN_ENV):
        return token
    if not sys.stdin.isatty():
        typer.echo(f"set {TOKEN_ENV} or run in a terminal to type the token", err=True)
        raise typer.Exit(EXIT_USAGE)
    value: str = typer.prompt("token", hide_input=True)
    return value


def _refused(exc: Any) -> typer.Exit:
    typer.echo(json.dumps({"error": exc.code, "reasons": exc.reasons}, ensure_ascii=False), err=True)
    return typer.Exit(EXIT_FAIL)


@feedback_app.command("submit")
def submit(
    file: Annotated[Path, typer.Option("--file", help="the submission as a JSON object")],
) -> None:
    """Submit one label for a recorded prediction (authenticated like the operations API)."""
    from mlops_factory.approval.tokens import load_token_hashes
    from mlops_factory.canonical import CanonicalError, loads_strict

    from .intake import FeedbackIntake
    from .models import FeedbackRefused

    paths = _paths()
    try:
        body = loads_strict(file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, CanonicalError, RecursionError) as exc:
        typer.echo("the file is not readable strict JSON", err=True)
        raise typer.Exit(EXIT_USAGE) from exc
    token = _token()
    with FeedbackIntake(paths, tokens=load_token_hashes(paths)) as intake:
        try:
            result = intake.submit(token, body, channel="cli")
        except FeedbackRefused as exc:
            raise _refused(exc) from exc
    _out(result.body())


@feedback_app.command("decide-coverage")
def decide_coverage(
    case: Case,
    min_coverage: Annotated[float, typer.Option("--min-coverage", help="the decided minimum coverage")],
    reason: Annotated[str, typer.Option("--reason", help="why (kept with the decision)")],
    min_labels: MinLabels = 1,
) -> None:
    """Record the case's minimum label coverage as a human decision (data / evaluation owner)."""
    from mlops_factory.approval.tokens import load_token_hashes

    from .intake import FeedbackIntake
    from .models import FeedbackRefused

    paths = _paths()
    policy = _policy(min_coverage, min_labels)
    token = _token()
    with FeedbackIntake(paths, tokens=load_token_hashes(paths)) as intake:
        try:
            decision = intake.decide_coverage(token, case, policy, reason=reason)
        except FeedbackRefused as exc:
            raise _refused(exc) from exc
        except ValueError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(EXIT_USAGE) from exc
    _out(decision.as_dict())


@feedback_app.command("cohorts")
def cohorts_cmd(
    case: Case, min_coverage: MinCoverage = None, min_labels: MinLabels = 1, as_of: AsOf = None
) -> None:
    """The label watermark and cohorts of a case, and quality per candidate on mature cohorts only."""
    from .cohorts import cohorts, qualities
    from .ledger import FeedbackLedger

    paths = _paths()
    when = _as_of(as_of)
    with FeedbackLedger.open(paths) as ledger:
        view = cohorts(ledger, case, when, _policy_for(ledger, case, min_coverage, min_labels))
        _out({**view.as_dict(), "quality": [q.as_dict() for q in qualities(view, ledger)]})


@feedback_app.command("snapshot")
def snapshot_cmd(
    case: Case, min_coverage: MinCoverage = None, min_labels: MinLabels = 1, as_of: AsOf = None
) -> None:
    """Build the immutable snapshot of the case's mature cohorts (digest, counts, policy provenance)."""
    from .ledger import FeedbackLedger
    from .snapshot import SnapshotError, build_snapshot

    paths = _paths()
    when = _as_of(as_of)
    with FeedbackLedger.open(paths) as ledger:
        policy = _policy_for(ledger, case, min_coverage, min_labels)
        try:
            snap = build_snapshot(ledger, case, when, policy)
        except SnapshotError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(EXIT_FAIL) from exc
    _out(snap.as_dict())


if __name__ == "__main__":
    feedback_app()
