"""Actor registry: one token per actor, stored only as a SHA-256 hash with the actor's role (G03).

The agent, the service and each human role get their own token, so a request is attributed to
exactly one actor and role; the policy (`policy.decide`) re-authenticates every claim. The
registry lives under `.factory/operator/tokens/` (a secret path the agent's hooks refuse) with
mode 0600. A token is shown once, when it is created, and is never written anywhere.

A person's operations (G05, ADR-0080): `permit actor-add`, `resume` (kill switch release), the loop
decisions `human-resume` and `abandon`, `acceptance` and `evaluation refreeze` (V14: re-pinning a
renamed case's holdout to the live evaluator; the policy's `change_evaluator`, evaluation_owner only) and
`discover decide` (A09, ADR-0088: a person chooses one of the options of a discovery; any registered human
actor, as the policy names no operation for it) go through `authorize_human`, which refuses an agent
session, authenticates the token against this registry, requires a human role (and, where the
approval policy names the roles of the operation, one of those) and records the decision in the
approval audit. The first registration, when no token is registered at all, needs only a
confirmation (`add_actor`); a registry that cannot be read is never taken for an empty one.

Limits (docs/design/10-security.md, docs/user/runbooks/operations.md): in the `native` profile the agent
runs as the same OS user, so file modes, path rules, environment markers and these checks are logical
separation, not a security boundary: an agent that can read a person's token can use it.
"""

from __future__ import annotations

import contextlib
import fcntl
import getpass
import hmac
import json
import os
import re
import secrets
import stat
import sys
import warnings
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from mlops_factory.contracts.base import Operation, Role
from mlops_factory.loops.refusals import LOOP_ACTORS, agent_session_marker
from mlops_factory.paths import FactoryPaths
from mlops_factory.policy.decide import hash_token, load_policy

TokenHashes = Mapping[str, tuple[str, Role]]
TOKEN_PREFIX = "fct_"  # noqa: S105 - a marker prefix, not a secret
TOKEN_ENV = "FACTORY_OPERATOR_TOKEN"  # noqa: S105 - the variable's name, not a token
TOKEN_LIKE = re.compile(r"fct_[A-Za-z0-9_\-]{16,}")
HUMAN_ROLES: tuple[Role, ...] = tuple(r for r in Role if r not in (Role.agent, Role.service))

AUDIT_AUTHORIZED = "human_operation_authorized"
AUDIT_REFUSED = "human_operation_refused"
AUDIT_REGISTRATION_INTENT = "actor_registration_intent"
AUDIT_REGISTERED = "actor_registered"
EXIT_REFUSED, EXIT_USAGE = 1, 64


class HumanOperation(StrEnum):
    """The operations of a person that authenticate here (names used in the approval audit)."""

    actor_add = "permit_actor_add"
    resume = "kill_switch_resume"
    loop_resume = "loop_human_resume"
    loop_abandon = "loop_abandon"
    acceptance = "acceptance"
    refreeze = "evaluation_refreeze"
    discover_decide = "discovery_decide"


# The approval policy's operation whose roles say who may do it. None: the policy names no operation for it,
# so any registered human actor may (G05). `acceptance` is the policy's `evaluate`; `refreeze` is the policy's
# `change_evaluator`, narrowed further by `ONLY_ROLES`.
POLICY_OPERATIONS: Mapping[HumanOperation, Operation | None] = {
    HumanOperation.actor_add: None,
    HumanOperation.resume: None,
    HumanOperation.loop_resume: None,
    HumanOperation.loop_abandon: None,
    HumanOperation.acceptance: Operation.evaluate,
    HumanOperation.refreeze: Operation.change_evaluator,
    HumanOperation.discover_decide: None,
}

# Roles an operation is further narrowed to, whatever the policy lists: a re-freeze is the evaluation_owner's
# decision alone (V14-S2). The policy's values are not changed; the policy still has to allow the role.
ONLY_ROLES: Mapping[HumanOperation, tuple[Role, ...]] = {
    HumanOperation.refreeze: (Role.evaluation_owner,),
}


class OperationRefused(RuntimeError):
    """A person's operation is refused: a reason code and a message (neither ever carries a token)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"refused: {message}")
        self.code, self.message = code, message

    @property
    def exit_code(self) -> int:
        """64 when no token could be given (a usage error, as for `permit issue`), else 1."""
        return EXIT_USAGE if self.code == "token_unavailable" else EXIT_REFUSED


@dataclass(frozen=True)
class HumanActor:
    """The authenticated person: what is written to the ledger and the audit for the operation."""

    actor_id: str
    role: Role


def registry_path(paths: FactoryPaths) -> Path:
    return paths.operator / "tokens" / "actors.json"


def load_token_hashes(paths: FactoryPaths) -> dict[str, tuple[str, Role]]:
    """actor_id -> (sha256 hex of the token, role). A missing registry has no actors."""
    p = registry_path(paths)
    if not p.is_file():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    return {actor: (rec["sha256"], Role(rec["role"])) for actor, rec in data["actors"].items()}


def read_registry(paths: FactoryPaths) -> dict[str, tuple[str, Role]]:
    """The registry, strictly: `{}` only when there is no registry at all (or it lists no actor).

    A registry that exists but cannot be trusted (not a regular file, readable or writable by others, not
    readable, not of the known shape, a link to nothing) is refused: it is never read as "no actor"."""
    p = registry_path(paths)

    def refuse(why: str) -> OperationRefused:
        return OperationRefused(
            "actor_registry_unreadable",
            f"the actor registry cannot be trusted ({why}); nobody can be authenticated and nothing is "
            "registered until a person repairs it",
        )

    try:
        st = os.stat(p)
    except FileNotFoundError:
        # a link to nothing, at the file or at a directory above it, is a broken registry, not a missing one
        for part in (p, p.parent, p.parent.parent, p.parent.parent.parent):
            if part.is_symlink() and not part.exists():
                raise refuse("a link to nothing") from None
        return {}
    except OSError as exc:
        raise refuse(type(exc).__name__) from exc
    if not stat.S_ISREG(st.st_mode):
        raise refuse("not a regular file")
    if stat.S_IMODE(st.st_mode) & 0o077:
        raise refuse(f"mode {stat.S_IMODE(st.st_mode):04o}, it must be 0600")
    try:
        actors = load_token_hashes(paths)
        if not all(isinstance(h, str) and h for h, _ in actors.values()):
            raise TypeError("hash")
    except Exception as exc:  # any unexpected shape (bad JSON, a missing key, an unknown role ...)
        raise refuse(type(exc).__name__) from exc
    return actors


def register_actor(paths: FactoryPaths, actor_id: str, role: Role) -> str:
    """Create (or rotate) the token of one actor and return it. Only its hash is stored.

    The registry write only: it authenticates nobody. The command line goes through `add_actor`."""
    token = TOKEN_PREFIX + secrets.token_urlsafe(32)
    p = registry_path(paths)
    current = read_registry(paths)  # a registry that cannot be trusted is never overwritten
    p.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(p.parent, 0o700)
    current[actor_id] = (hash_token(token), role)
    body = {
        "schema_version": "factory.approval.actors/v1",
        "actors": {a: {"role": r.value, "sha256": h} for a, (h, r) in sorted(current.items())},
    }
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(body, fh, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)
    return token


def identify(token: str | None, hashes: TokenHashes) -> tuple[str, Role] | None:
    """The (actor_id, role) whose token this is, comparing every hash in constant time."""
    if not token:
        return None
    digest = hash_token(token)
    found: tuple[str, Role] | None = None
    for actor, (expected, role) in hashes.items():
        if hmac.compare_digest(expected, digest):
            found = (actor, role)
    return found


# ----------------------------------------------------------------------------- a person's operations


def is_loop_name(actor_id: str) -> bool:
    """Whether the actor bears the name a loop records itself under: it is never a person."""
    return actor_id.strip() in LOOP_ACTORS


def _has_person(actors: TokenHashes) -> bool:
    """Whether anybody in the registry could authenticate as a person."""
    return any(role in HUMAN_ROLES and not is_loop_name(a) for a, (_, role) in actors.items())


def read_operator_token(environ: Mapping[str, str] | None = None) -> str:
    """`FACTORY_OPERATOR_TOKEN`, else typed at a terminal with hidden input. Never from the command line.

    Refused (`token_unavailable`) without a terminal, and when the input cannot be hidden."""
    env = os.environ if environ is None else environ
    if token := env.get(TOKEN_ENV):
        return token
    if sys.stdin is None or not sys.stdin.isatty():
        raise OperationRefused(
            "token_unavailable", f"set {TOKEN_ENV} or run in a terminal to type the operator token"
        )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)  # never read a token with echo on
            value = getpass.getpass("operator token: ")
    except (EOFError, getpass.GetPassWarning) as exc:
        raise OperationRefused(
            "token_unavailable", "the operator token could not be read with hidden input"
        ) from exc
    if not value.strip():
        raise OperationRefused("token_unavailable", "no operator token was typed")
    return value.strip()


def _audit(
    paths: FactoryPaths,
    kind: str,
    *,
    allow: bool,
    who: HumanActor | None,
    subject: str | None,
    detail: Mapping[str, Any],
) -> None:
    """One entry of the approval audit. Free text is redacted and capped (`obs.log.redact`)."""
    from mlops_factory.control.db import connect, migrate, write_tx
    from mlops_factory.obs.log import redact

    from .audit import AuditTrail

    conn = connect(paths.control_db)
    try:
        migrate(conn)
        with write_tx(conn):
            AuditTrail(conn).append(
                kind,
                outcome="allow" if allow else "deny",
                at=datetime.now(UTC),
                actor_id=None if who is None else who.actor_id,
                actor_role=None if who is None else who.role.value,
                subject=None if subject is None else str(redact(subject)),
                detail=redact(dict(detail)),
            )
    finally:
        conn.close()


def _refused(
    paths: FactoryPaths,
    operation: HumanOperation,
    exc: OperationRefused,
    *,
    who: HumanActor | None = None,
    subject: str | None = None,
    detail: Mapping[str, Any] | None = None,
) -> OperationRefused:
    """Record the refusal and return it. A refusal stands even when it cannot be recorded."""
    with contextlib.suppress(Exception):
        _audit(
            paths,
            AUDIT_REFUSED,
            allow=False,
            who=who,
            subject=subject,
            detail={**(detail or {}), "operation": operation.value, "reason_code": exc.code},
        )
    return exc


def refusal_recorded(
    paths: FactoryPaths,
    operation: HumanOperation,
    exc: OperationRefused,
    *,
    who: HumanActor | None = None,
    subject: str | None = None,
    detail: Mapping[str, Any] | None = None,
) -> OperationRefused:
    """A refusal of a person's operation after authentication (a precondition failed): record it in the
    approval audit and return it. The same as the refusals `authorize_human` records."""
    return _refused(paths, operation, exc, who=who, subject=subject, detail=detail)


def _record(
    paths: FactoryPaths,
    kind: str,
    *,
    who: HumanActor | None,
    subject: str | None,
    detail: Mapping[str, Any],
) -> None:
    """Record an allowed step. Nothing goes on when it cannot be recorded."""
    try:
        _audit(paths, kind, allow=True, who=who, subject=subject, detail=detail)
    except Exception as exc:
        raise OperationRefused(
            "audit_unavailable", f"the approval audit cannot be written ({type(exc).__name__})"
        ) from exc


def record_human_step(
    paths: FactoryPaths,
    kind: str,
    *,
    who: HumanActor,
    subject: str | None,
    detail: Mapping[str, Any],
) -> None:
    """Record a step of a person's operation done after `authorize_human` (an allow entry of `kind` in the
    approval audit): the operation says what it wrote (a digest), so the authorization is bound to it.
    Raises `OperationRefused("audit_unavailable")` when it cannot be recorded: the caller must not go on."""
    _record(paths, kind, who=who, subject=subject, detail=detail)


def refuse_agent_session(
    paths: FactoryPaths,
    operation: HumanOperation,
    *,
    subject: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> None:
    """Refuse (and record) a person's operation inside an agent session, before anything else happens."""
    if (marker := agent_session_marker(environ)) is not None:
        raise _refused(
            paths,
            operation,
            OperationRefused(
                "inside_agent_session",
                f"a person's decision cannot come from inside an agent session ({marker})",
            ),
            subject=subject,
        )


def _role_problem(paths: FactoryPaths, operation: HumanOperation, role: Role) -> OperationRefused | None:
    only = ONLY_ROLES.get(operation)
    if only is not None and role not in only:
        return OperationRefused(
            "role_not_allowed",
            f"role {role.value} may not do {operation.value}: only {', '.join(r.value for r in only)}",
        )
    policy_op = POLICY_OPERATIONS[operation]
    if policy_op is None:
        return None  # the policy names no role for it: any registered human actor
    try:
        policy = load_policy(paths.root)
        rule = policy.operations.get(policy_op)
    except Exception as exc:  # noqa: BLE001 - no readable policy: nobody is allowed
        return OperationRefused(
            "policy_unavailable", f"the approval policy cannot be read ({type(exc).__name__})"
        )
    if rule is None or role not in rule.roles:
        return OperationRefused(
            "role_not_allowed",
            f"role {role.value} may not {policy_op.value} (approval policy v{policy.version})",
        )
    return None


def _person(paths: FactoryPaths, token: str | None) -> HumanActor:
    """The registered actor whose token this is (any role; `_person_problem` judges it)."""
    actors = read_registry(paths)
    found = identify(token, actors)
    if found is None:
        hint = "" if actors else "; no actor is registered (a person runs `factory permit actor-add` first)"
        raise OperationRefused(
            "unauthenticated", f"unauthenticated: a registered person's operator token is required{hint}"
        )
    return HumanActor(*found)


def _person_problem(
    paths: FactoryPaths,
    operation: HumanOperation,
    who: HumanActor,
    claimed_actor: str | None = None,
    claimed_role: str | None = None,
) -> OperationRefused | None:
    """Why the authenticated actor may not do `operation`, or None."""
    if who.role not in HUMAN_ROLES:
        return OperationRefused(
            "self_approval", f"role {who.role.value} cannot decide for a person (self-approval)"
        )
    if is_loop_name(who.actor_id):
        return OperationRefused("self_approval", f"{who.actor_id!r} is a loop, not a person (self-approval)")
    # the claimed values are not echoed: a token pasted into the wrong option must not be printed
    if claimed_actor is not None and claimed_actor.strip() != who.actor_id:
        return OperationRefused(
            "actor_mismatch", f"--actor differs from the authenticated actor {who.actor_id!r}"
        )
    if claimed_role is not None and claimed_role.strip() != who.role.value:
        return OperationRefused(
            "role_mismatch", f"--role differs from the authenticated actor's role {who.role.value}"
        )
    return _role_problem(paths, operation, who.role)


def check_human(paths: FactoryPaths, operation: HumanOperation, token: str | None) -> HumanActor:
    """Whether `token` would be accepted for `operation`, without doing or recording anything: for a caller
    that must know before it starts something. It decides nothing: the operation authorizes again. Raises
    `OperationRefused`. (The agent session markers are the caller's to look at.)"""
    who = _person(paths, token)
    if (problem := _person_problem(paths, operation, who)) is not None:
        raise problem
    return who


def authorize_human(
    paths: FactoryPaths,
    operation: HumanOperation,
    token: str | Callable[[], str] | None,
    *,
    claimed_actor: str | None = None,
    claimed_role: str | None = None,
    subject: str | None = None,
    detail: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
) -> HumanActor:
    """The person behind `token`, allowed to do `operation`; recorded in the approval audit either way.

    `token` is the token or a function that obtains it (`read_operator_token`); it is only called outside an
    agent session. `claimed_actor` / `claimed_role` are the command line's self-declared labels: when given
    they must equal the authenticated actor and role. Refusals raise `OperationRefused`.

    Once the token is in hand, `FACTORY_OPERATOR_TOKEN` is removed from this process's environment, so
    nothing it runs or starts afterwards (an evaluation, a candidate, a child process) inherits it."""
    refuse_agent_session(paths, operation, subject=subject, environ=environ)
    who: HumanActor | None = None
    try:
        value = token if token is None or isinstance(token, str) else token()
        os.environ.pop(TOKEN_ENV, None)
        who = _person(paths, value)
        if (problem := _person_problem(paths, operation, who, claimed_actor, claimed_role)) is not None:
            raise problem
    except OperationRefused as exc:
        raise _refused(paths, operation, exc, who=who, subject=subject, detail=detail) from exc.__cause__
    _record(
        paths,
        AUDIT_AUTHORIZED,
        who=who,
        subject=subject,
        detail={**(detail or {}), "operation": operation.value},
    )
    return who


@contextlib.contextmanager
def _registry_lock(paths: FactoryPaths) -> Generator[None]:
    directory = registry_path(paths).parent
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory / ".actors.lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _warn(message: str) -> None:
    print(message, file=sys.stderr)


def add_actor(
    paths: FactoryPaths,
    actor_id: str,
    role: Role,
    *,
    token: str | Callable[[], str] | None,
    confirm: Callable[[bool], bool],
    environ: Mapping[str, str] | None = None,
    warn: Callable[[str], None] = _warn,
) -> str:
    """Create or rotate one actor's token as a person, and return the new token (G05).

    With actors registered, the caller authenticates as a registered person (`token`). With no token
    registered at all (the first registration, "bootstrap") nobody can authenticate: the new actor must
    have a human role and `token` is not used. A loop's name is never registered with a human role, and the
    registry never loses its last person. In both cases `confirm(bootstrap)` must return True, and the
    registration is recorded in the approval audit (its intent before the registry is written). Refusals
    raise `OperationRefused`. When only the final audit entry cannot be written, the registration stands:
    the token is returned and `warn` is told."""
    operation = HumanOperation.actor_add
    refuse_agent_session(paths, operation, subject=actor_id, environ=environ)
    detail: dict[str, Any] = {"target_role": role.value}
    who: HumanActor | None = None

    def refuse(code: str, message: str) -> OperationRefused:
        exc = OperationRefused(code, message)
        return _refused(paths, operation, exc, who=who, subject=actor_id, detail=detail)

    def keeps_a_person(actors: TokenHashes) -> None:
        if not _has_person({**actors, actor_id: ("", role)}):
            raise refuse(
                "no_person_left", "this would leave no human actor, so nobody could register one again"
            )

    if role in HUMAN_ROLES and is_loop_name(actor_id):
        raise refuse("loop_actor_name", "this is the name of a loop: it cannot be registered as a person")
    try:
        before = read_registry(paths)
    except OperationRefused as exc:
        raise _refused(paths, operation, exc, subject=actor_id, detail=detail) from exc.__cause__
    bootstrap = not before
    if bootstrap:
        if role not in HUMAN_ROLES:
            raise refuse(
                "bootstrap_needs_a_person",
                f"the first registration must be a person; role {role.value} could never register anyone",
            )
    else:
        who = authorize_human(paths, operation, token, subject=actor_id, detail=detail, environ=environ)
        keeps_a_person(before)
    if not confirm(bootstrap):
        raise refuse("not_confirmed", "the registration was not confirmed")
    with _registry_lock(paths):
        # what was decided on must still hold, as read under the lock: nobody registered meanwhile
        # (bootstrap), the person who authenticated has the same token and role, and a person remains
        now = read_registry(paths)
        changed = bool(now) if who is None else now.get(who.actor_id) != before.get(who.actor_id)
        if changed:
            raise refuse("registry_changed", "the actor registry changed meanwhile; run the command again")
        keeps_a_person(now)
        previous = now.get(actor_id)
        detail = {
            **detail,
            "bootstrap": bootstrap,
            "rotated": previous is not None,
            "previous_role": None if previous is None else previous[1].value,
        }
        _record(paths, AUDIT_REGISTRATION_INTENT, who=who, subject=actor_id, detail=detail)
        new_token = register_actor(paths, actor_id, role)
        try:
            _audit(paths, AUDIT_REGISTERED, allow=True, who=who, subject=actor_id, detail=detail)
        except Exception as exc:  # noqa: BLE001 - the registry has changed: losing the token now helps nobody
            warn(
                f"warning: {actor_id} is registered, but the final audit entry could not be written "
                f"({type(exc).__name__}); the entry {AUDIT_REGISTRATION_INTENT} is recorded"
            )
    return new_token
