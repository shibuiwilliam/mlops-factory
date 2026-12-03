"""The operating subject, the CSRF value and the audit of the console (Y20, ADR-0073 decision 9).

There is no login (ADR-0073 replaces the actor-token login of ADR-0071): the console accepts no token. Who an
operation is done *as* is decided once, when the console starts, from the actor registry
(`approval/tokens.py`, `.factory/operator/tokens/actors.json`, SHA-256 hashes only):

* `--as <actor-id>`: that actor, which must be registered with a HUMAN role (an agent or service actor, or
  one that is not registered, refuses the start: `subject_not_human`, `subject_unknown`);
* no `--as`: the registered human actor, if there is EXACTLY ONE;
* otherwise (none, several, or only agent/service actors) the console starts READ-ONLY: every write is a 403
  `no_operating_subject` with the reason and what to do (`factory permit actor-add`, `--as`).

An operation runs through `policy.decide` as that subject with its registered role (the policy table is
unchanged). `policy.decide` authenticates a claim against a token hash; the console has no token to offer, so
the subject carries a random in-process claim secret (`Subject.claim_token`, made at start, never shown,
stored, logged or audited) and a one-entry hash table made from it. That is not an authentication of a
person: it only lets the decision function and the desks run unchanged with the subject's role. The subject
is checked against the registry again at every write (the actor removed, its role changed or its token
rotated since the start refuses writes with `subject_changed` until the console is restarted).

CSRF has no session to bind to: one random value is made per start. A page gets it from `GET /api/csrf` (which
also sets it as a SameSite=Strict cookie) and every write must send the cookie and the `X-CSRF-Token` header
with that same value (double submit). It defends against a browser being made to write; it is not
authentication, and any process on this Mac can fetch it (ADR-0073's limit: the console cannot tell a person
from an agent's `curl`).

Limits (docs/design/10-security.md): loopback is not authentication; in the `native` profile the agent runs as
the same OS user. The role comes from the registry; a client cannot claim one.
"""

from __future__ import annotations

import contextlib
import os
import secrets
import sqlite3
import stat
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from mlops_factory.approval.audit import AuditTrail
from mlops_factory.approval.tokens import load_token_hashes, registry_path
from mlops_factory.contracts.base import Role
from mlops_factory.control.db import write_tx
from mlops_factory.paths import FactoryPaths
from mlops_factory.policy.decide import hash_token

AUDIT_WINDOW_S = 60.0
AUDIT_FAILURES_PER_WINDOW = 5
BODY_TIMEOUT_S = 10.0
READ_ONLY_ROLES = (Role.agent, Role.service)
VIA = "console_open"  # how every console operation is attributed in the audit (ADR-0073 decision 9)

# why the console cannot operate, and what the person is told to do about it (fixed texts: never an input)
NO_ACTOR = "no_actor_registered"
NO_HUMAN_ACTOR = "no_human_actor"
SEVERAL_HUMAN_ACTORS = "several_human_actors"
SUBJECT_CHANGED = "subject_changed"
SUBJECT_NOT_HUMAN = "subject_not_human"
SUBJECT_UNKNOWN = "subject_unknown"
REMEDY_ACTOR_ADD = "factory permit actor-add"
REMEDY_AS = "factory console serve --as <actor-id>"
REMEDY_RESTART = "restart the console"
REMEDIES: dict[str, tuple[str, ...]] = {
    NO_ACTOR: (REMEDY_ACTOR_ADD,),
    NO_HUMAN_ACTOR: (REMEDY_ACTOR_ADD,),
    SEVERAL_HUMAN_ACTORS: (REMEDY_AS,),
    SUBJECT_CHANGED: (REMEDY_RESTART,),
}
REASON_TEXTS: dict[str, str] = {
    NO_ACTOR: "no actor is registered, so the console has nobody to operate as",
    NO_HUMAN_ACTOR: "only agent or service actors are registered, and they never operate the console",
    SEVERAL_HUMAN_ACTORS: "several human actors are registered, so the console cannot choose one",
    SUBJECT_CHANGED: "the operating actor changed in the registry since the console started",
}


class RegistryUnavailable(Exception):
    """The actor registry cannot be read or has an unexpected shape: nobody can be authenticated."""


class RegistryProblem(RegistryUnavailable):
    """A registry that exists but is suspect, with the reason code the start-up check reports."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code, self.message = code, message


def read_actor_registry(paths: FactoryPaths) -> dict[str, tuple[str, Role]]:
    """The actor registry as `actor id -> (token hash, role)`, checked alike at the start and on every use.

    A registry that does not exist has no actor (`{}`: a fresh environment, nothing to sign in with). One that
    exists must be a regular file of mode 0600 (it holds token hashes), readable, of the known shape with text
    hashes and known roles: otherwise `RegistryProblem` (`actor_registry_permissions` / `_invalid`).
    A file that exists but is suspect is never read as "no actor"."""
    reg = registry_path(paths)
    try:
        st = os.stat(reg)
    except FileNotFoundError:
        try:
            os.lstat(reg)  # a dangling link is a registry that cannot be read, not a missing one
        except FileNotFoundError:
            return {}
        raise RegistryProblem("actor_registry_invalid", "the actor registry is a link to nothing") from None
    except OSError as exc:
        raise RegistryProblem(
            "actor_registry_invalid", f"the actor registry cannot be read ({type(exc).__name__})"
        ) from exc
    if not stat.S_ISREG(st.st_mode):
        raise RegistryProblem("actor_registry_invalid", "the actor registry is not a regular file")
    mode = stat.S_IMODE(st.st_mode)
    if mode & 0o077:
        raise RegistryProblem(
            "actor_registry_permissions", f"the actor registry is mode {mode:04o}; it must be 0600"
        )
    try:
        actors = load_token_hashes(paths)
        if not all(isinstance(h, str) for h, _ in actors.values()):
            raise TypeError("hash")
    except Exception as exc:  # any shape (AttributeError, TypeError, bad role ...) is an invalid registry
        raise RegistryProblem(
            "actor_registry_invalid", f"the actor registry cannot be read ({type(exc).__name__})"
        ) from exc
    return actors


def is_read_only(role: Role) -> bool:
    """Only a human role may write; the agent (and the inference service) never does."""
    return role in READ_ONLY_ROLES


@dataclass(frozen=True)
class Subject:
    """Who the console's operations are done as (resolved once at start; see the module docstring)."""

    actor_id: str
    role: Role
    registered_sha256: str = field(repr=False)  # registered hash at start: a rotation ends the right to write
    claim_token: str = field(repr=False)  # random, in-process: what the policy and the desks authenticate
    auto_selected: bool = False  # True: chosen by the start (the one human registered), not named with `--as`

    @property
    def read_only(self) -> bool:
        return is_read_only(self.role)

    @property
    def hashes(self) -> dict[str, tuple[str, Role]]:
        """The one-entry token table `policy.decide` and the desks are given for this subject."""
        return {self.actor_id: (hash_token(self.claim_token), self.role)}


class SubjectError(Exception):
    """`--as` names an actor that cannot operate (reason code for the start-up refusal)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code, self.message = code, message


def resolve_subject(
    actors: dict[str, tuple[str, Role]], operate_as: str | None
) -> tuple[Subject | None, str | None]:
    """(subject, None), or (None, why the console is read-only). Raises `SubjectError` for a bad `--as`."""
    if operate_as is not None:
        rec = actors.get(operate_as)
        if rec is None:
            raise SubjectError(
                SUBJECT_UNKNOWN,
                f"--as names an actor that is not registered; register one with `{REMEDY_ACTOR_ADD}`",
            )
        if is_read_only(rec[1]):
            raise SubjectError(
                SUBJECT_NOT_HUMAN,
                f"--as names a {rec[1].value} actor; only a human role may operate the console",
            )
        return Subject(operate_as, rec[1], rec[0], secrets.token_urlsafe(32)), None
    humans = sorted(a for a, (_, r) in actors.items() if not is_read_only(r))
    if len(humans) == 1:
        rec = actors[humans[0]]
        return Subject(humans[0], rec[1], rec[0], secrets.token_urlsafe(32), auto_selected=True), None
    if not actors:
        return None, NO_ACTOR
    return None, NO_HUMAN_ACTOR if not humans else SEVERAL_HUMAN_ACTORS


class ConsoleAudit:
    """Appends to the approval audit through one connection (serialised by a lock)."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        now: Callable[[], datetime],
        clock: Callable[[], float] = time.monotonic,
        window_s: float = AUDIT_WINDOW_S,
    ) -> None:
        self._conn = conn
        self._trail = AuditTrail(conn)
        self._now = now
        self._clock = clock
        self.window_s = window_s
        self._lock = threading.Lock()
        self._windows: dict[str, list[float]] = {}  # bucket -> [window start, rows written, suppressed]

    def _append(
        self,
        kind: str,
        outcome: str,
        actor_id: str | None,
        actor_role: Role | None,
        detail: dict[str, Any],
    ) -> None:
        with write_tx(self._conn):
            self._trail.append(
                kind,
                outcome=outcome,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
                at=self._now().astimezone(UTC),
                actor_id=actor_id,
                actor_role=actor_role.value if actor_role is not None else None,
                detail=detail,
            )

    def record(
        self,
        kind: str,
        outcome: str,
        *,
        actor_id: str | None = None,
        actor_role: Role | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        """One entry. `detail` carries reason codes and counts only: never a token or a body."""
        with self._lock:
            self._append(kind, outcome, actor_id, actor_role, detail or {})

    def record_limited(
        self,
        bucket: str,
        limit: int,
        kind: str,
        outcome: str,
        *,
        actor_id: str | None = None,
        actor_role: Role | None = None,
        detail: dict[str, Any] | None = None,
    ) -> bool:
        """Like `record`, at most `limit` rows per `window_s` for this bucket (one per actor, or one
        for all failures). The rows over the budget are counted; the next window writes one
        `console_audit_summary` row with the count. Returns whether this entry was written."""
        now = self._clock()
        with self._lock:
            win = self._windows.get(bucket)
            if win is None or now - win[0] >= self.window_s:
                if win is not None and win[2] > 0:
                    self._summary(bucket, win)
                win = [now, 0.0, 0.0]
                self._windows[bucket] = win
            if win[1] >= limit:
                win[2] += 1
                return False
            win[1] += 1
            self._append(kind, outcome, actor_id, actor_role, detail or {})
            return True

    def _summary(self, bucket: str, win: list[float]) -> None:
        self._append(
            "console_audit_summary",
            "recorded",
            None,
            None,
            {"bucket": bucket, "suppressed": int(win[2]), "window_s": int(self.window_s)},
        )

    def flush(self) -> None:
        """Write the summary rows of windows that still hold suppressed entries."""
        with self._lock:
            for bucket, win in self._windows.items():
                if win[2] > 0:
                    self._summary(bucket, win)
                    win[2] = 0.0

    def close(self) -> None:
        with contextlib.suppress(Exception):  # closing must not fail because the audit is down
            self.flush()
        with self._lock:
            self._conn.close()


class ConsoleRuntime:
    """Everything one console process holds: paths, the operating subject, the CSRF value, the audit."""

    def __init__(
        self,
        paths: FactoryPaths | None,
        *,
        audit: ConsoleAudit | None,
        clock: Callable[[], float],
        port: int,
        public_static: bool = False,
        actors_at_start: int | None = None,
        subject: Subject | None = None,
        subject_reason: str | None = None,
    ) -> None:
        self.paths = paths
        # how many actors the registry held when the console started (None: not checked): a fact of the
        # start-up line only
        self.actors_at_start = actors_at_start
        self.audit = audit
        self.clock = clock
        self.port = port
        self.csrf_cookie_name = f"fct_csrf_{port}"
        self.csrf = secrets.token_urlsafe(32)  # one per start (ADR-0073): cookie + header must both equal it
        self.public_static = public_static  # the frontend shell may be fetched
        self.subject = subject
        self.subject_reason = subject_reason if subject is None else None
        self.body_timeout_s = BODY_TIMEOUT_S

    def _registry(self) -> dict[str, tuple[str, Role]]:
        if self.paths is None:
            raise RegistryUnavailable("no project")
        try:
            return read_actor_registry(self.paths)
        except (
            RegistryProblem
        ) as exc:  # loose, not a file, corrupt: fails closed (a missing file has no actor)
            raise RegistryUnavailable(exc.code) from None
        except Exception as exc:  # noqa: BLE001 - anything else fails closed too
            raise RegistryUnavailable(type(exc).__name__) from None

    def operating(self) -> tuple[Subject | None, str | None]:
        """(the subject, None) when a write may be done as the subject now, else (None, reason code).

        The registry is read again: a subject that left, changed role or rotated its token since the start
        refuses writes (`subject_changed`); an unreadable registry raises `RegistryUnavailable`."""
        if self.subject is None:
            return None, self.subject_reason or NO_ACTOR
        rec = self._registry().get(self.subject.actor_id)
        try:
            same = (
                rec is not None
                and secrets.compare_digest(rec[0], self.subject.registered_sha256)
                and rec[1] == self.subject.role
            )
        except Exception:  # noqa: BLE001 - a non-text hash in the registry
            raise RegistryUnavailable("entry") from None
        return (self.subject, None) if same else (None, SUBJECT_CHANGED)

    def close(self) -> None:
        if self.audit is not None:
            self.audit.close()
