"""`factory review ...` commands (F02). `cli/main.py` mounts them:
`app.add_typer(review_app, name="review")`.

- `request --case <case> --kind <kind> --ids <file> --reason <code> [--requested-by <id>]
  [--incident <id>] [--key <id>]`: ask the queue to consider the predictions listed in the file
  (one canonical prediction id per line); prints the request id and counts;
- `status [--case <case>]`: items per case, kind and state (no input, no label);
- `estimate --case <case>`: the population estimate from the random-audit sample (inverse-probability
  weighted) and the selected samples described as not representative (a token of a human role that
  reads quality);
- `export --case <case>`: the label dataset (a reviewer or data owner token from
  `FACTORY_OPERATOR_TOKEN` or a hidden prompt, never from argv); prints its digest, path and counts;
- `verify`: checks the review audit chain.

Reviewing an item (seeing its input, deciding) happens on the operations page only
(`factory permit serve`, `/labeling`): the CLI never prints an input or a label. Exit codes: 0 done,
1 refused / audit broken, 3 project boundary, 64 usage.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Annotated, Any

import typer

from mlops_factory.cli.case_args import case_callback
from mlops_factory.paths import FactoryPaths, ProjectRootError, find_project_root

TOKEN_ENV = "FACTORY_OPERATOR_TOKEN"  # noqa: S105 - the variable's name, not a token
EXIT_FAIL, EXIT_BOUNDARY, EXIT_USAGE = 1, 3, 64

review_app = typer.Typer(no_args_is_help=True, help="human review queue: requests, status, estimates (F02)")
Case = Annotated[
    str,
    typer.Option(
        "--case",
        help="anomaly_demo | fraud_demo | forecast_demo | recommendation_demo | vision_demo | nlp_demo",
        callback=case_callback(),
    ),
]


def _paths() -> FactoryPaths:
    try:
        return FactoryPaths(find_project_root())
    except ProjectRootError as exc:
        typer.echo(f"project boundary error: {exc}", err=True)
        raise typer.Exit(EXIT_BOUNDARY) from exc


def _out(value: Any) -> None:
    typer.echo(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=str))


def _token() -> str | None:
    if token := os.environ.get(TOKEN_ENV):
        return token
    if not sys.stdin.isatty():
        typer.echo(f"set {TOKEN_ENV} or run in a terminal to type the token", err=True)
        raise typer.Exit(EXIT_USAGE)
    value: str = typer.prompt("token", hide_input=True)
    return value


@review_app.command("request")
def request_cmd(
    case: Case,
    kind: Annotated[str, typer.Option("--kind", help="uncertainty | high_risk | random_audit")],
    ids: Annotated[Path, typer.Option("--ids", help="a file with one prediction id per line")],
    reason: Annotated[str, typer.Option("--reason", help="a reason code, e.g. label_shortage")],
    requested_by: Annotated[str, typer.Option("--requested-by", help="who asks (an identifier)")] = "cli",
    incident: Annotated[str | None, typer.Option("--incident", help="the incident id")] = None,
    key: Annotated[str | None, typer.Option("--key", help="idempotency key")] = None,
) -> None:
    """Ask the queue to consider predictions for one queue kind (counts and the request id only)."""
    from mlops_factory.interfaces.labeling import ReviewRequest, ReviewRequestRefused

    from .store import open_queue

    paths = _paths()
    try:
        listed = tuple(x.strip() for x in ids.read_text(encoding="utf-8").splitlines() if x.strip())
    except (OSError, UnicodeDecodeError) as exc:
        typer.echo("the ids file is not readable", err=True)
        raise typer.Exit(EXIT_USAGE) from exc
    req = ReviewRequest(
        case=case,
        kind=kind,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]  # checked by the queue
        prediction_ids=listed,
        reason=reason,
        requested_by=requested_by,
        incident_id=incident,
        request_key=key,
    )
    with open_queue(paths) as queue:
        try:
            result = queue.request(req)
        except ReviewRequestRefused as exc:
            typer.echo(json.dumps({"error": "request_refused", "reasons": [str(exc)]}), err=True)
            raise typer.Exit(EXIT_FAIL) from exc
    _out(
        {
            "request_id": result.request_id,
            "enqueued": result.enqueued,
            "skipped": dict(result.skipped),
            "replayed": result.replayed,
        }
    )


@review_app.command("status")
def status_cmd(
    case: Annotated[
        str | None, typer.Option("--case", help="one case (default: all)", callback=case_callback())
    ] = None,
) -> None:
    """Items per case, queue kind and state."""
    from .store import open_queue

    paths = _paths()
    with open_queue(paths) as queue:
        counts = queue.counts()
        waiting = {c: queue.open_items(c) for c in counts}
    if case is not None:
        counts = {case: counts.get(case, {})}
        waiting = {case: waiting.get(case, 0)}
    _out({"items": counts, "waiting": waiting})


@review_app.command("estimate")
def estimate_cmd(case: Case) -> None:
    """The population estimate from the random-audit sample only (values and counts, no labels); a
    token of a human role that reads quality (reviewer, owners, model operator)."""
    from mlops_factory.approval.tokens import load_token_hashes
    from mlops_factory.caseids import ACTIVE_CASES as CASES

    from .desk import ReviewDesk
    from .models import ReviewRefused

    if case not in CASES:
        typer.echo("unknown case", err=True)
        raise typer.Exit(EXIT_USAGE)
    paths = _paths()
    token = _token()
    with ReviewDesk(paths, tokens=load_token_hashes(paths)) as desk:
        try:
            out = desk.estimate(token, case)
        except ReviewRefused as exc:
            typer.echo(json.dumps({"error": exc.code, "reasons": exc.reasons}), err=True)
            raise typer.Exit(EXIT_FAIL) from exc
    _out(out)


@review_app.command("export")
def export_cmd(case: Case) -> None:
    """Write the case's label dataset (content-addressed; positions and digests, never inputs)."""
    from mlops_factory.approval.tokens import load_token_hashes
    from mlops_factory.caseids import ACTIVE_CASES as CASES

    from .desk import ReviewDesk
    from .models import ReviewRefused

    if case not in CASES:
        typer.echo("unknown case", err=True)
        raise typer.Exit(EXIT_USAGE)
    paths = _paths()
    token = _token()
    with ReviewDesk(paths, tokens=load_token_hashes(paths)) as desk:
        try:
            out = desk.export(token, case, channel="cli")
        except ReviewRefused as exc:
            typer.echo(json.dumps({"error": exc.code, "reasons": exc.reasons}), err=True)
            raise typer.Exit(EXIT_FAIL) from exc
    _out(out)


@review_app.command("verify")
def verify_cmd() -> None:
    """Check the review audit chain (exit 1 when it is broken)."""
    from .store import open_queue

    paths = _paths()
    with open_queue(paths) as queue:
        problems = queue.verify_audit()
    _out({"intact": not problems, "problems": problems})
    if problems:
        raise typer.Exit(EXIT_FAIL)


if __name__ == "__main__":
    review_app()
