"""`factory permit ...` commands (G03). `cli/main.py` mounts them: `app.add_typer(permit_app, name="permit")`.

Tokens are never command-line arguments (argv is visible to other processes and kept in shell
history): an operation reads `FACTORY_OPERATOR_TOKEN` or asks for it with hidden input in a
terminal. `actor-add` shows a new token once and only in an interactive terminal.

The current release comes from the release records in the control ledger
(`runtime.releases.provider`, S04); before a case's first release it is None, so permits are for a
first release. `check_permit` compares with the real current release at deploy time, so a stale
value here can only lead to a refusal, never to a deploy.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer

from mlops_factory.paths import FactoryPaths, ProjectRootError, find_project_root

if TYPE_CHECKING:  # the desk pulls in numpy and the lineage code: import it only when a command runs
    from .permits import PermitDesk

TOKEN_ENV = "FACTORY_OPERATOR_TOKEN"  # noqa: S105 - the variable's name, not a token
EXIT_FAIL, EXIT_BOUNDARY, EXIT_USAGE = 1, 3, 64

permit_app = typer.Typer(no_args_is_help=True, help="human release permits and their revocation (G03)")
Tracking = Annotated[
    str | None,
    typer.Option(
        "--tracking-uri", help="loopback MLflow server (default: the running factory server or its file)"
    ),
]


def _paths() -> FactoryPaths:
    try:
        return FactoryPaths(find_project_root())
    except ProjectRootError as exc:
        typer.echo(f"project boundary error: {exc}", err=True)
        raise typer.Exit(EXIT_BOUNDARY) from exc


def _desk(paths: FactoryPaths, tracking_uri: str | None = None) -> PermitDesk:
    """The desk; Model Cards read the tracking run from the factory MLflow server when it runs,
    else from its SQLite file (`open_tracking`), or from an explicit loopback server URL."""
    from mlops_factory.runtime.releases import provider
    from mlops_factory.tracking.mlflow_adapter import MlflowTracking

    from .permits import PermitDesk
    from .review import tracked_model_cards
    from .tokens import load_token_hashes

    if tracking_uri is None:
        from mlops_factory.cases.anomaly.pipeline import open_tracking

        tracking = open_tracking(paths.root)
    else:
        tracking = MlflowTracking.for_server(tracking_uri, lock_dir=paths.locks / "tracking")
    return PermitDesk(
        paths,
        tokens=load_token_hashes(paths),
        current_release=provider(paths),
        model_card=tracked_model_cards(paths, tracking),
    )


def _token() -> str | None:
    if token := os.environ.get(TOKEN_ENV):
        return token
    if not sys.stdin.isatty():
        typer.echo(f"set {TOKEN_ENV} or run in a terminal to type the operator token", err=True)
        raise typer.Exit(EXIT_USAGE)
    value: str = typer.prompt("operator token", hide_input=True)
    return value


@contextmanager
def _approval_errors() -> Iterator[None]:
    """A refused operation prints its reasons (never a token) and exits 1."""
    from .permits import ApprovalError

    try:
        yield
    except ApprovalError as exc:
        typer.echo(
            json.dumps({"error": exc.code, "reasons": list(exc.reasons)}, ensure_ascii=False), err=True
        )
        raise typer.Exit(EXIT_FAIL) from exc


def _out(value: Any) -> None:
    typer.echo(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True))


@permit_app.command("actor-add")
def actor_add(
    actor_id: Annotated[str, typer.Option("--actor-id")],
    role: Annotated[
        str, typer.Option("--role", help="model_operator | business_owner | ... | agent | service")
    ],
) -> None:
    """Create or rotate one actor's token (shown once, interactive terminal only)."""
    from mlops_factory.contracts.base import Role

    from .tokens import register_actor

    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        typer.echo("actor-add shows a token once and needs an interactive terminal", err=True)
        raise typer.Exit(EXIT_USAGE)
    try:
        r = Role(role)
    except ValueError as exc:
        typer.echo(f"unknown role {role!r}", err=True)
        raise typer.Exit(EXIT_USAGE) from exc
    paths = _paths()
    typer.confirm(f"create a new token for {actor_id} ({r.value})? an existing one stops working", abort=True)
    token = register_actor(paths, actor_id, r)
    typer.echo(f"token for {actor_id} ({r.value}), shown once; keep it outside the project:\n{token}")


@permit_app.command("settings")
def settings(
    case: Annotated[str, typer.Option("--case")],
    default_expiry_hours: Annotated[float | None, typer.Option("--default-expiry-hours")] = None,
    max_expiry_hours: Annotated[float | None, typer.Option("--max-expiry-hours")] = None,
) -> None:
    """Show the standing settings of a case, or set them (both hours given; operator token)."""
    paths = _paths()
    with _desk(paths) as desk:
        if default_expiry_hours is None and max_expiry_hours is None:
            s = desk.settings(case)
            _out(s.model_dump(mode="json") if s else {"case": case, "settings": None})
            raise typer.Exit(0 if s else EXIT_FAIL)
        if default_expiry_hours is None or max_expiry_hours is None:
            typer.echo("give both --default-expiry-hours and --max-expiry-hours", err=True)
            raise typer.Exit(EXIT_USAGE)
        with _approval_errors():
            res = desk.set_settings(
                _token(),
                case=case,
                default_expiry_hours=default_expiry_hours,
                max_expiry_hours=max_expiry_hours,
            )
        _out({"changed": res.changed, "version": res.version, **res.settings.model_dump(mode="json")})


@permit_app.command("show")
def show(
    report: Annotated[str, typer.Option("--report", help="evaluation report digest")],
    card: Annotated[
        Path | None, typer.Option("--card", help="also write the Model Card to this file")
    ] = None,
    tracking_uri: Tracking = None,
) -> None:
    """Present the review packet (recorded as presented); prints its digest for `issue --review`."""
    paths = _paths()
    with _desk(paths, tracking_uri) as desk:
        with _approval_errors():
            packet = desk.review(evaluation_report=report)
        if card is not None and packet.model_card is not None:
            card.write_text(packet.model_card, encoding="utf-8")
        _out(packet.summary())
        raise typer.Exit(0 if not packet.problems else EXIT_FAIL)


@permit_app.command("issue")
def issue(
    report: Annotated[str, typer.Option("--report")],
    review: Annotated[str, typer.Option("--review", help="the digest printed by `factory permit show`")],
    expected_current_release: Annotated[str | None, typer.Option("--expected-current-release")] = None,
    expiry_hours: Annotated[float | None, typer.Option("--expiry-hours")] = None,
    key: Annotated[
        str | None, typer.Option("--key", help="idempotency key (default: from the review)")
    ] = None,
    tracking_uri: Tracking = None,
) -> None:
    """Issue a permit for the reviewed candidate (operator token). Resending returns the same permit."""
    from mlops_factory.contracts.manifests import ReleaseTarget

    from .permits import PermitRequest

    paths = _paths()
    with _desk(paths, tracking_uri) as desk:
        with _approval_errors():
            packet = desk.review(evaluation_report=report, record=False)
            req = PermitRequest(
                idempotency_key=key or "review-" + review.removeprefix("sha256:")[:32],
                candidate=packet.candidate,
                evaluation_report=report,
                target=ReleaseTarget(case=packet.case),  # type: ignore[arg-type]
                expected_current_release=expected_current_release,
                review=review,
                expiry_hours=expiry_hours,
            )
            res = desk.issue(_token(), req)
        _out({"created": res.created, **res.record.as_dict()})


@permit_app.command("revoke")
def revoke(permit_id: str, reason: Annotated[str, typer.Option("--reason")]) -> None:
    """Revoke a permit for good (operator token)."""
    paths = _paths()
    with _desk(paths) as desk:
        with _approval_errors():
            res = desk.revoke(_token(), permit_id, reason=reason)
        _out({"created": res.created, "revocation": res.revocation.__dict__})


@permit_app.command("get")
def get(permit_id: str) -> None:
    """Show one permit and whether it was revoked."""
    paths = _paths()
    with _desk(paths) as desk, _approval_errors():
        _out(desk.get(permit_id).as_dict())


@permit_app.command("verify")
def verify() -> None:
    """Check the approval audit chain and every permit against its issue record."""
    paths = _paths()
    with _desk(paths) as desk:
        problems = desk.verify()
    typer.echo("approval audit ok" if not problems else "\n".join(problems[:50]))
    raise typer.Exit(0 if not problems else EXIT_FAIL)


@permit_app.command("serve")
def serve_cmd(
    port: Annotated[int, typer.Option(help="127.0.0.1 port of the review page")] = 8200,
    tracking_uri: Tracking = None,
) -> None:
    """Run the loopback review page and permit API."""
    from .app import serve

    paths = _paths()
    with _desk(paths, tracking_uri) as desk:
        serve(desk, port=port)
