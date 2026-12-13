"""The person's gate between the options and the scaffold (ADR-0088 decision 4, A09).

`decide` records which option a PERSON chose as `decision.json`: the digests of the goal, the profile and the
options it was made on, the chosen option, and the operator. It is a person's operation like `resume` and
`acceptance`: `approval.tokens.authorize_human` refuses inside an agent session (the markers of
`loops.refusals`) BEFORE anything is read, authenticates the operator token against the actor registry
(`FACTORY_OPERATOR_TOKEN` or hidden input, never an argument), requires a human role, and records the
authorization in the approval audit with the digests it covers. Nothing here reads, creates or changes a
token or an actor.

Order: agent-session refusal; load goal, profile and options and work out the chosen option (a fault is
refused and recorded, no token is asked for); authenticate the person; then, under an exclusive lock on the
discovery's decisions, load them again and require the same digests (the token may be typed slowly) and
that no decision stands, write `decision.json`, record the `decided` event and the approval-audit entry that
binds the authorization to the digest of THIS decision, and rename the file into place. Two decides at once
cannot both succeed: the second one gets `already_decided` and its authorization is recorded as refused.
`--options-digest` is required: the person confirms the digest of the options they looked at (at a terminal
it can be typed after the option's title and kind are shown; without a terminal the command refuses).

`require_decision(where, goal, profile, options)` is the gate of the later stages (`scaffold`, A10): it
returns the decision only when `decision.json` loads, is about exactly these three documents, names an
option that is in the options, and the approval audit, whose hash chain is checked, holds the person's
authorization for these digests and, after it, the entry that `decide` wrote for the digest of THIS
decision; the operator must still be a registered human actor. A decision file that a process wrote by hand
has no such entry and is refused, and so is an authorization that was given to a decide that was then
refused.

A proposal needs the profile (`profile_missing` otherwise): a "collect data first" flow that has no table
needs a design decision by the user; it is not decided here.

LIMITS: the digest of `decision.json` detects an accident, not a forgery, and the approval audit is an
application property (hash chained, no trigger against a rewrite of the whole chain): a process of the same
OS user that can write the ledger can forge both. The agent-session markers are a cooperative signal. What
this gate keeps out is the agent that follows the contract, not one that attacks it (ADR-0080, design 10).
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import sqlite3
from collections.abc import Callable, Generator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr, ValidationError, model_validator

from mlops_factory.canonical import CanonicalError, digest_json, format_utc, loads_strict
from mlops_factory.discovery import profile as profile_mod
from mlops_factory.discovery import store
from mlops_factory.discovery.errors import DiscoveryError, Reason
from mlops_factory.discovery.goal import GoalDocument
from mlops_factory.discovery.ids import DiscoveryPaths, is_discovery_id
from mlops_factory.discovery.options import OptionsDocument, load_options
from mlops_factory.paths import FactoryPaths

SCHEMA_VERSION = "factory.discovery.decision/v1"
UNTRUSTED_NOTE = (
    "This file records which option a person chose, from the digests of the goal, the profile and the "
    "options it was made on. It says nothing about whether the KPI will improve."
)
DECISION_MAX_BYTES = 64 * 1024
_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_ACTOR = re.compile(r"^[A-Za-z0-9_.@\-]{1,64}$")
_OPTION_KEY = re.compile(r"^(?:[1-5]|opt-[1-5])$")
OPERATION = "discovery_decide"  # `HumanOperation.discover_decide.value`, asserted by the tests
AUDIT_DECISION_RECORDED = "discovery_decision_recorded"  # the approval audit entry that binds a decision

__all__ = [
    "DecisionDocument",
    "Documents",
    "decide",
    "describe_option",
    "load_decision",
    "load_documents",
    "require_decision",
    "require_decision_for",
]


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class ChosenOption(_Strict):
    id: StrictStr
    index: StrictInt
    kind: Literal[
        "do_nothing", "non_ml", "collect_data_first", "ml_tabular", "ml_recommendation", "ml_search"
    ]


class Operator(_Strict):
    actor_id: StrictStr
    role: StrictStr


class DecisionDocument(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    schema_version: Literal["factory.discovery.decision/v1"]
    untrusted_data: Literal[True]
    note: StrictStr
    discovery_id: StrictStr
    decided_at: StrictStr
    goal_digest: StrictStr
    profile_digest: StrictStr
    options_digest: StrictStr
    option: ChosenOption
    operator: Operator
    digest: StrictStr

    @model_validator(mode="after")
    def _consistent(self) -> DecisionDocument:
        if not is_discovery_id(self.discovery_id):
            raise ValueError("discovery_id")
        if self.note != UNTRUSTED_NOTE:
            raise ValueError("note")
        for value in (self.goal_digest, self.profile_digest, self.options_digest):
            if _DIGEST.fullmatch(value) is None:
                raise ValueError("digest_shape")
        if self.option.id != f"opt-{self.option.index}" or not 1 <= self.option.index <= 5:
            raise ValueError("option")
        if _ACTOR.fullmatch(self.operator.actor_id) is None:
            raise ValueError("operator")
        body = {k: v for k, v in self.model_dump(mode="json").items() if k != "digest"}
        if digest_json(body) != self.digest:
            raise ValueError("digest")
        return self

    def to_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, ensure_ascii=False, indent=2) + "\n"


class Documents:
    """The goal, the profile and the options of one discovery as the gate reads them (validated)."""

    def __init__(
        self, where: DiscoveryPaths, goal: GoalDocument, profile: dict[str, Any], options: OptionsDocument
    ) -> None:
        self.where, self.goal, self.profile, self.options = where, goal, profile, options

    @property
    def profile_digest(self) -> str:
        return str(self.profile["digest"])

    def digests(self) -> dict[str, str]:
        return {
            "goal_digest": self.goal.digest,
            "profile_digest": self.profile_digest,
            "options_digest": self.options.digest,
        }


def load_documents(paths: FactoryPaths, discovery_id: str) -> Documents:
    """The three documents, each validated; the options must have been made on exactly this goal and profile
    (`digest_changed` otherwise). Faults are `DiscoveryError`s: `options_missing`, `profile_missing`, ..."""
    where, goal = store.open_discovery(paths, discovery_id)
    profile = profile_mod.load_profile(where.profile_path, discovery_id)
    options = load_options(where.options_path, discovery_id)
    if options.goal_digest != goal.digest:
        raise DiscoveryError(Reason.digest_changed, which="goal")
    if options.profile_digest != profile["digest"]:
        raise DiscoveryError(Reason.digest_changed, which="profile")
    return Documents(where, goal, profile, options)


# ----------------------------------------------------------------------------- the decision file


def load_decision(path: Path, discovery_id: str) -> DecisionDocument:
    """Read and re-validate `decision.json`. A missing file is `decision_missing`, any other fault
    `decision_invalid` (exit 1)."""
    try:
        if path.is_symlink():
            raise DiscoveryError(Reason.decision_invalid, why="symlink")
        if path.stat().st_size > DECISION_MAX_BYTES:
            raise DiscoveryError(Reason.decision_invalid, why="too_large")
        doc = DecisionDocument.model_validate(loads_strict(path.read_text(encoding="utf-8")))
    except DiscoveryError:
        raise
    except FileNotFoundError:
        raise DiscoveryError(Reason.decision_missing) from None
    except ValidationError:
        raise DiscoveryError(Reason.decision_invalid, why="schema") from None
    except (OSError, ValueError, CanonicalError, RecursionError):
        raise DiscoveryError(Reason.decision_invalid, why="unreadable") from None
    if doc.discovery_id != discovery_id:
        raise DiscoveryError(Reason.decision_invalid, why="id_mismatch")
    return doc


def _authorization_detail(
    docs_digests: Mapping[str, str], option_id: str, discovery_id: str
) -> dict[str, Any]:
    return {"discovery_id": discovery_id, "option_id": option_id, **docs_digests}


def _bad(why: str) -> DiscoveryError:
    return DiscoveryError(Reason.decision_invalid, why=why)


def _approval_entries(paths: FactoryPaths) -> list[Any]:
    """All entries of the approval audit, after the chain of the whole audit was checked (each entry hashes
    its predecessor and is consistent with its own hash). Any fault is `decision_invalid`."""
    from mlops_factory.approval.audit import GENESIS, AuditTrail
    from mlops_factory.control.db import connect

    if not paths.control_db.is_file():
        raise _bad("no_authorization")
    try:
        conn = connect(paths.control_db)
        try:
            entries = AuditTrail(conn).entries()
        finally:
            conn.close()
    except (sqlite3.Error, OSError, ValueError):
        raise _bad("audit_unreadable") from None
    previous = GENESIS
    for entry in entries:
        if entry.prev_hash != previous or not entry.self_consistent():
            raise _bad("audit_chain")
        previous = entry.hash
    return entries


def _require_registered_human(paths: FactoryPaths, decision: DecisionDocument) -> None:
    """The operator named in the decision is, now, a registered actor with a human role (not a loop's
    name)."""
    from mlops_factory.approval.tokens import HUMAN_ROLES, OperationRefused, is_loop_name, read_registry

    try:
        registry = read_registry(paths)
    except OperationRefused:
        raise _bad("registry_unreadable") from None
    found = registry.get(decision.operator.actor_id)
    if found is None or found[1] not in HUMAN_ROLES or is_loop_name(decision.operator.actor_id):
        raise _bad("operator_not_registered")


def _require_authorized(paths: FactoryPaths, decision: DecisionDocument) -> None:
    """The approval audit holds, in an intact chain, (1) the person's authorization for these digests and
    this option and (2) AFTER it, the entry that `decide` wrote when it published THIS decision (its
    digest), both by the operator named in the decision, who must still be a registered human actor. An
    authorization that was given for a decide that was then refused has no second entry and cannot be
    reused."""
    from mlops_factory.approval.tokens import AUDIT_AUTHORIZED

    entries = _approval_entries(paths)
    covered = {
        "goal_digest": decision.goal_digest,
        "profile_digest": decision.profile_digest,
        "options_digest": decision.options_digest,
    }
    want = _authorization_detail(covered, decision.option.id, decision.discovery_id)

    def by_operator(e: Any, kind: str, detail: Mapping[str, Any]) -> bool:
        return bool(
            e.kind == kind
            and e.outcome == "allow"
            and e.subject == decision.discovery_id
            and e.actor_id == decision.operator.actor_id
            and e.actor_role == decision.operator.role
            and e.detail.get("operation") == OPERATION
            and all(e.detail.get(k) == v for k, v in detail.items())
        )

    authorized = [e for e in entries if by_operator(e, AUDIT_AUTHORIZED, want)]
    recorded = [
        e
        for e in entries
        if by_operator(e, AUDIT_DECISION_RECORDED, {**want, "decision_digest": decision.digest})
    ]
    if not authorized or not recorded or max(e.seq for e in recorded) < min(e.seq for e in authorized):
        raise _bad("no_authorization")
    _require_registered_human(paths, decision)


def require_decision(
    where: DiscoveryPaths, goal: GoalDocument, profile: Mapping[str, Any], options: OptionsDocument
) -> DecisionDocument:
    """The decision of a person about exactly `goal`, `profile` and `options`, or a `DiscoveryError`.

    Refused: no `decision.json` (`decision_missing`), a file that does not load (`decision_invalid`), a
    decision made on other documents or naming an option that is not in `options` (`decision_stale`), a
    decision without the person's authorization and the entry of its own digest in an intact approval audit,
    or by an operator that is no longer a registered human actor (`decision_invalid`). The documents must be
    the ones the loaders returned (`load_documents`); the digest of `profile` is recomputed here."""
    try:
        recomputed = digest_json({k: v for k, v in profile.items() if k != "digest"})
    except (CanonicalError, TypeError, ValueError):
        raise DiscoveryError(Reason.profile_corrupt, why="digest") from None
    if recomputed != profile.get("digest"):
        raise DiscoveryError(Reason.profile_corrupt, why="digest")
    decision = load_decision(where.decision_path, where.discovery_id)
    if goal.discovery_id != where.discovery_id or options.discovery_id != where.discovery_id:
        raise DiscoveryError(Reason.decision_stale, which="discovery")
    if (
        options.goal_digest != goal.digest
        or options.profile_digest != profile["digest"]
        or decision.goal_digest != goal.digest
        or decision.profile_digest != profile["digest"]
        or decision.options_digest != options.digest
    ):
        raise DiscoveryError(Reason.decision_stale, which="digests")
    chosen = options.option(decision.option.id)
    if chosen is None or chosen.kind != decision.option.kind:
        raise DiscoveryError(Reason.decision_stale, which="option")
    _require_authorized(where.factory_paths, decision)
    return decision


def require_decision_for(paths: FactoryPaths, discovery_id: str) -> tuple[Documents, DecisionDocument]:
    """Load the documents of `discovery_id` and require their decision (for a stage such as `scaffold`)."""
    docs = load_documents(paths, discovery_id)
    return docs, require_decision(docs.where, docs.goal, docs.profile, docs.options)


# ----------------------------------------------------------------------------- the person's operation


def describe_option(paths: FactoryPaths, discovery_id: str, option_key: str) -> dict[str, str]:
    """What a person is shown before they type the digest: the id, the kind and the title of the option and
    the digest of the options file (the title is the caller's text: show it, do not act on it)."""
    if _OPTION_KEY.fullmatch(option_key) is None:
        raise DiscoveryError(Reason.invalid_argument, why="option")
    docs = load_documents(paths, discovery_id)
    chosen = docs.options.option(option_key)
    if chosen is None:
        raise DiscoveryError(Reason.option_not_found)
    return {
        "option_id": chosen.id,
        "kind": chosen.kind,
        "title": chosen.title,
        "options_digest": docs.options.digest,
    }


def _refused_after_load(
    paths: FactoryPaths, discovery_id: str, err: DiscoveryError, who: Any = None
) -> DiscoveryError:
    """Record a refusal of the person's operation in the approval audit (never a token) and return `err`."""
    from mlops_factory.approval.tokens import HumanOperation, OperationRefused, refusal_recorded

    refusal_recorded(
        paths,
        HumanOperation.discover_decide,
        OperationRefused(err.reason, "a precondition of the decision failed"),
        who=who,
        subject=discovery_id,
    )
    return err


@contextlib.contextmanager
def _decision_lock(where: DiscoveryPaths) -> Generator[None]:
    """An exclusive lock on the discovery's decisions: what is checked under it (no decision stands yet) is
    still true when the decision is published, so two decides cannot both succeed."""
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(where.directory / ".decide.lock", flags, 0o600)
    except OSError:
        raise DiscoveryError(Reason.internal_error, exception="LockUnavailable") from None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)  # closing the descriptor releases the lock


def decide(
    paths: FactoryPaths,
    discovery_id: str,
    option_key: str,
    *,
    options_digest: str,
    token: str | Callable[[], str] | None,
    claimed_actor: str | None = None,
    now: datetime | None = None,
    environ: Mapping[str, str] | None = None,
) -> DecisionDocument:
    """A person chooses option `option_key` (`2` or `opt-2`) of the options of `discovery_id`.

    `options_digest` is REQUIRED: the digest of the options file the person looked at (`discover propose`
    prints it); the decision is refused when the options are others. Raises `OperationRefused` (an agent
    session, no or a wrong token, an actor that is not a person, a loop's name) and `DiscoveryError` (see
    the module docstring). Two decides at once: the second one finds the first one's decision under the
    lock and gets `already_decided` (its authorization is recorded as refused, and it wrote nothing)."""
    from mlops_factory.approval.tokens import (
        HumanOperation,
        OperationRefused,
        authorize_human,
        record_human_step,
        refuse_agent_session,
    )

    if _OPTION_KEY.fullmatch(option_key) is None:
        raise DiscoveryError(Reason.invalid_argument, why="option")
    if not isinstance(options_digest, str) or _DIGEST.fullmatch(options_digest) is None:
        raise DiscoveryError(Reason.invalid_argument, why="options_digest")
    operation = HumanOperation.discover_decide
    refuse_agent_session(paths, operation, subject=discovery_id, environ=environ)
    try:
        docs = load_documents(paths, discovery_id)
        chosen = docs.options.option(option_key)
        if chosen is None:
            raise DiscoveryError(Reason.option_not_found)
        if options_digest != docs.options.digest:
            raise DiscoveryError(Reason.digest_changed, which="options")
        _require_not_decided(docs)
    except DiscoveryError as err:
        raise _refused_after_load(paths, discovery_id, err) from None
    covered = docs.digests()
    who = authorize_human(
        paths,
        operation,
        token,
        claimed_actor=claimed_actor,
        subject=discovery_id,
        detail=_authorization_detail(covered, chosen.id, discovery_id),
        environ=environ,
    )
    tmp: Path | None = None
    try:
        with _decision_lock(docs.where):
            try:
                again = load_documents(paths, discovery_id)  # the person may have taken a while
                if again.digests() != covered:
                    raise DiscoveryError(Reason.digest_changed, which="during_decision")
                _require_not_decided(again)  # under the lock: nobody else publishes between here and below
            except DiscoveryError as err:
                raise _refused_after_load(paths, discovery_id, err, who) from None
            body: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "untrusted_data": True,
                "note": UNTRUSTED_NOTE,
                "discovery_id": discovery_id,
                "decided_at": format_utc(now or datetime.now(UTC)),
                **covered,
                "option": {
                    "id": chosen.id,
                    "index": int(chosen.id.removeprefix("opt-")),
                    "kind": chosen.kind,
                },
                "operator": {"actor_id": who.actor_id, "role": who.role.value},
            }
            try:
                doc = DecisionDocument.model_validate({**body, "digest": digest_json(body)})
            except (ValidationError, CanonicalError):
                raise _refused_after_load(
                    paths,
                    discovery_id,
                    DiscoveryError(Reason.internal_error, exception="DecisionDocument"),
                    who,
                ) from None
            tmp = store._stage(docs.where.directory, "decision.json", doc.to_json())
            store.audit(
                paths,
                discovery_id,
                "decided",
                decision_digest=doc.digest,
                option_id=doc.option.id,
                option_kind=doc.option.kind,
                operator=doc.operator.actor_id,
                operator_role=doc.operator.role,
                **covered,
            )
            try:  # binds the authorization above to THIS decision; before the rename, like the event
                record_human_step(
                    paths,
                    AUDIT_DECISION_RECORDED,
                    who=who,
                    subject=discovery_id,
                    detail={
                        **_authorization_detail(covered, chosen.id, discovery_id),
                        "operation": operation.value,
                        "decision_digest": doc.digest,
                    },
                )
            except OperationRefused:
                raise DiscoveryError(Reason.ledger_unavailable) from None
            store._publish(tmp, docs.where.decision_path)  # after the events: no file without its events
            tmp = None
    finally:
        store._discard(tmp)
    return doc


def _require_not_decided(docs: Documents) -> None:
    """A decision that still matches the documents stands: choosing again needs new options (a person who
    changes their mind asks for `propose` again). A decision that is stale or broken is replaced."""
    try:
        require_decision(docs.where, docs.goal, docs.profile, docs.options)
    except DiscoveryError:
        return
    raise DiscoveryError(Reason.already_decided)
