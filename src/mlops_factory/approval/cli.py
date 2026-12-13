"""`factory permit ...` commands (G03). `cli/main.py` mounts them: `app.add_typer(permit_app, name="permit")`.

Tokens are never command-line arguments (argv is visible to other processes and kept in shell
history): an operation reads `FACTORY_OPERATOR_TOKEN` or asks for it with hidden input in a
terminal. `actor-add` shows a new token once and only in an interactive terminal.

`factory resume` and `factory acceptance` (`cli/main.py`) authenticate a person through
`resume_command` and `authorize_acceptance` here (G05); the rules are in `approval.tokens`.
`factory evaluation refreeze` (V14, the group `evaluation_app`; `cli/commands/evaluation.py` mounts it) is the
evaluation_owner's re-pin of a renamed case's holdout (`approval.refreeze`).

The current release comes from the release records in the control ledger
(`runtime.releases.provider`, S04); before a case's first release it is None, so permits are for a
first release. `check_permit` compares with the real current release at deploy time, so a stale
value here can only lead to a refusal, never to a deploy.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer

from mlops_factory.cli.case_args import case_callback
from mlops_factory.paths import FactoryPaths, ProjectRootError, find_project_root

if TYPE_CHECKING:  # the desk pulls in numpy and the lineage code: import it only when a command runs
    from .permits import PermitDesk

EXIT_FAIL, EXIT_BOUNDARY, EXIT_USAGE = 1, 3, 64

permit_app = typer.Typer(no_args_is_help=True, help="human release permits and their revocation (G03)")
evaluation_app = typer.Typer(
    no_args_is_help=True, help="a person's decisions about the evaluator and its holdouts (V14)"
)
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
        from mlops_factory.cases.anomaly_demo.pipeline import open_tracking

        tracking = open_tracking(paths.root)
    else:
        tracking = MlflowTracking.for_server(tracking_uri, lock_dir=paths.locks / "tracking")
    return PermitDesk(
        paths,
        tokens=load_token_hashes(paths),
        current_release=provider(paths),
        model_card=tracked_model_cards(paths, tracking),
    )


def _token() -> str:
    from .tokens import OperationRefused, read_operator_token

    try:
        return read_operator_token()
    except OperationRefused as exc:
        typer.echo(exc.message, err=True)
        raise typer.Exit(exc.exit_code) from exc


@contextmanager
def _operation_errors() -> Generator[None]:
    """A refused operation of a person prints its reason (never a token); exit 1, or 64 without a token."""
    from .tokens import OperationRefused

    try:
        yield
    except OperationRefused as exc:
        typer.echo(json.dumps({"error": exc.code, "reasons": [exc.message]}, ensure_ascii=False), err=True)
        raise typer.Exit(exc.exit_code) from exc


def resume_command(paths: FactoryPaths, *, actor: str | None, reason: str) -> None:
    """`factory resume`: a person clears the kill switch; the ledger records the authenticated actor."""
    from mlops_factory.control.budget import STOP_FLAG, Budget
    from mlops_factory.control.ledger import Ledger

    from .tokens import TOKEN_LIKE, HumanOperation, OperationRefused, authorize_human, read_operator_token

    with _operation_errors():
        if TOKEN_LIKE.search(reason):
            raise OperationRefused("reason_refused", "the reason looks like a token; it was not recorded")
        who = authorize_human(
            paths,
            HumanOperation.resume,
            read_operator_token,
            claimed_actor=actor,
            subject=STOP_FLAG,
            detail={"reason": reason},
        )
    with Ledger(paths.control_db) as led:
        Budget(led).set_flag(STOP_FLAG, "0", actor=who.actor_id, reason=reason)
    typer.echo(f"kill switch cleared by {who.actor_id} ({who.role.value})")


def authorize_acceptance(paths: FactoryPaths, *, actor: str | None, candidate: str, request_id: str) -> str:
    """`factory acceptance`: the id of the authenticated person, to be recorded as the evaluation's actor."""
    from .tokens import HumanOperation, authorize_human, read_operator_token

    with _operation_errors():
        who = authorize_human(
            paths,
            HumanOperation.acceptance,
            read_operator_token,
            claimed_actor=actor,
            subject=candidate,
            detail={"request_id": request_id},
        )
    return who.actor_id


@contextmanager
def _approval_errors() -> Generator[None]:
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
    """Create or rotate one actor's token (shown once, interactive terminal only).

    Needs a registered person's operator token. Only when no token is registered at all, a confirmation in
    the terminal is enough and the actor must be a person. Refused inside an agent session; audited."""
    from mlops_factory.contracts.base import Role

    from .tokens import HumanOperation, add_actor, read_operator_token, refuse_agent_session

    paths = _paths()
    with _operation_errors():
        refuse_agent_session(paths, HumanOperation.actor_add, subject=actor_id)
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        typer.echo("actor-add shows a token once and needs an interactive terminal", err=True)
        raise typer.Exit(EXIT_USAGE)
    try:
        r = Role(role)
    except ValueError as exc:  # the value is not repeated: it may be a token pasted into the wrong option
        typer.echo(f"unknown role; one of {', '.join(x.value for x in Role)}", err=True)
        raise typer.Exit(EXIT_USAGE) from exc

    def confirm(bootstrap: bool) -> bool:
        first = "no operator token is registered yet; this is the first registration. " if bootstrap else ""
        question = f"{first}create a new token for {actor_id} ({r.value})? an existing one stops working"
        try:
            return typer.confirm(question, abort=False)  # a "no" is refused and recorded by `add_actor`
        except typer.Abort:  # Ctrl-C or the end of the input at the question: not confirmed
            return False

    with _operation_errors():
        token = add_actor(
            paths,
            actor_id,
            r,
            token=read_operator_token,
            confirm=confirm,
            warn=lambda message: typer.echo(message, err=True),
        )
    typer.echo(f"token for {actor_id} ({r.value}), shown once; keep it outside the project:\n{token}")


@permit_app.command("settings")
def settings(
    case: Annotated[str, typer.Option("--case", callback=case_callback())],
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
                target=ReleaseTarget(case=packet.case),  # ty: ignore[invalid-argument-type]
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


@evaluation_app.command("refreeze")
def refreeze(
    case: Annotated[str, typer.Option("--case", help="the case, by its old or its <case>_demo name")],
    holdout: Annotated[
        str | None,
        typer.Option("--holdout", help="the holdout's identity (sha256:...); needed when a case has several"),
    ] = None,
    actor: Annotated[
        str | None, typer.Option(help="optional label; must equal the authenticated actor")
    ] = None,
) -> None:
    """Re-pin a case's holdout to the live evaluator after an independent recomputation matches (V14).

    A person's operation for an evaluation_owner: the operator token (FACTORY_OPERATOR_TOKEN, or typed with
    hidden input; never an argument) authenticates the actor; refused inside an agent session. The holdout's
    identity, row count and acceptance file are recomputed from the data and must equal what was recorded:
    otherwise nothing is frozen and the exit is 1 with the reasons. Append-only; no acceptance evaluation
    runs; candidates are not re-frozen. Prints digests and counts only. Exit 64 when no token can be given."""
    from .refreeze import run_refreeze
    from .tokens import read_operator_token

    paths = _paths()
    with _operation_errors():
        result = run_refreeze(paths, case=case, holdout=holdout, actor=actor, token=read_operator_token)
    _out(result.view())
    if not result.changed:
        typer.echo("the holdout is already pinned to the live evaluator; nothing was written", err=True)
