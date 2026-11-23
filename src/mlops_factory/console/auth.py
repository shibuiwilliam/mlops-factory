"""Sessions, login throttle and audit of the console (Y01, ADR-0071; the anonymous viewer: Y08, ADR-0072).

An actor signs in once with the token of the existing actor registry (`approval/tokens.py`,
`.factory/operator/tokens/actors.json`, SHA-256 hashes only). The token is checked against every
registered hash in constant time and is never stored, echoed, logged or audited. A successful login
gives a random 256-bit session id, sent as an HttpOnly, SameSite=Strict cookie; only the SHA-256
of the id is kept, in memory (a restart signs everybody out). A session ends at an absolute
lifetime or after an idle period, and also when its actor's registry entry changes (token
rotated, role changed, actor removed): the registry is read again on every request. If the
registry cannot be read (corrupt, replaced by another shape) nobody is authenticated: the answer
is a uniform 503 `registry_unavailable`.

Availability under a valid token: sessions are capped per actor (`MAX_SESSIONS_PER_ACTOR`; the
oldest session of *that actor* is signed out), so one actor's logins never sign another actor out.
Failed logins are slowed, never refused: the delay of a *failed* verification grows with the
recent failures (up to `THROTTLE_CAP_S`) and decays with time (half-life `THROTTLE_HALF_LIFE_S`); a
correct token is verified at once and never delayed, whatever the failures before it, and a success
does not reset the failure count. At most `THROTTLE_MAX_SLEEPERS` failures sleep at once; beyond that
a failure is answered without a delay (the answer is the same 401). Login audit rows are budgeted per
minute (`ConsoleAudit.record_limited`): the rows over the budget are counted and written as one
`console_login_summary` row for the window, so a loop cannot grow the approval audit without bound.

The session cookie is named after the bound port (`fct_console_<port>`). Cookies are not isolated by
port (RFC 6265): another service on another localhost port can read or overwrite a cookie named the
same, and this console can receive theirs. The name only keeps two consoles on one host apart; the
cookie holds a random id (no token, no role), is HttpOnly and host-only, an id this console did not
issue is no session, and Origin/CSRF/Host checks do not rely on the cookie.

Reading needs no session by default (ADR-0072): a GET (or HEAD) without a live session is passed to the
anonymous viewer (`anonymous_viewer()`), which is not in the store, has no cookie or CSRF value and is
never recorded as an actor. Writes are unchanged. `ConsoleRuntime(require_login=True)` restores the
default deny for reads.

Limits (docs/design/10-security.md): loopback is not authentication; in the `native` profile the
agent runs as the same OS user and could read `actors.json` (hashes only) or the process memory.
The roles come from the registry; a client cannot claim one.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import secrets
import sqlite3
import stat
import threading
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from mlops_factory.approval.audit import AuditTrail
from mlops_factory.approval.tokens import identify, load_token_hashes, registry_path
from mlops_factory.contracts.base import Role
from mlops_factory.control.db import write_tx
from mlops_factory.paths import FactoryPaths
from mlops_factory.policy.decide import hash_token

SESSION_TTL_S = 3600.0  # absolute lifetime
SESSION_IDLE_S = 900.0  # without a request
MAX_SESSIONS_PER_ACTOR = 8
THROTTLE_BASE_S = 0.1
THROTTLE_CAP_S = 2.0
THROTTLE_HALF_LIFE_S = 60.0
THROTTLE_MAX_SLEEPERS = 32
AUDIT_WINDOW_S = 60.0
AUDIT_FAILURES_PER_WINDOW = 5
AUDIT_LOGINS_PER_WINDOW = 10
BODY_TIMEOUT_S = 10.0
READ_ONLY_ROLES = (Role.agent, Role.service)


def cookie_name(port: int) -> str:
    return f"fct_console_{port}"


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


def session_key(session_id: str) -> str:
    return hashlib.sha256(session_id.encode("utf-8")).hexdigest()


@dataclass
class Session:
    key: str  # sha256 of the session id (the id itself is never kept)
    actor_id: str
    role: Role
    token_sha256: str  # the hash registered for this actor when the session began
    csrf: str
    created: float
    last_seen: float
    anonymous: bool = False  # the viewer without a session (ADR-0072): never stored, never an actor

    @property
    def read_only(self) -> bool:
        return self.anonymous or is_read_only(self.role)


# Not a name a person would give an actor (the registry has no rule for actor ids, so this cannot be made
# unregistrable): `ConsoleRuntime.identify` refuses to sign anyone in under it, so no real session ever has it
# and a `(anonymous)` in any record can only be the viewer.
ANONYMOUS_ACTOR_ID = "(anonymous)"


def anonymous_viewer() -> Session:
    """The identity of a request without a session (ADR-0072): a fixed, read-only viewer.

    It is not in the session store, owns no cookie and no CSRF value (`csrf` is empty, so it can never
    match a header), and is not a registered actor. Its `role` is the least-trusted read-only one only
    because a role is required; the viewer is told apart by `anonymous`. It is never written to the
    audit or the ledger as an actor."""
    return Session(
        key="",
        actor_id=ANONYMOUS_ACTOR_ID,
        role=Role.agent,
        token_sha256="",
        csrf="",
        created=0.0,
        last_seen=0.0,
        anonymous=True,
    )


class SessionStore:
    """In-memory sessions with an absolute lifetime and an idle timeout (monotonic clock)."""

    def __init__(
        self,
        *,
        clock: Callable[[], float],
        ttl_s: float = SESSION_TTL_S,
        idle_s: float = SESSION_IDLE_S,
        max_per_actor: int = MAX_SESSIONS_PER_ACTOR,
    ) -> None:
        self._clock = clock
        self.ttl_s, self.idle_s, self.max_per_actor = ttl_s, idle_s, max_per_actor
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()

    def create(self, actor_id: str, role: Role, token_sha256: str) -> tuple[str, Session]:
        """A new session; returns (session id for the cookie, session). The id is not recoverable later."""
        sid = secrets.token_urlsafe(32)
        now = self._clock()
        sess = Session(
            key=session_key(sid),
            actor_id=actor_id,
            role=role,
            token_sha256=token_sha256,
            csrf=secrets.token_urlsafe(32),
            created=now,
            last_seen=now,
        )
        with self._lock:
            self._purge(now)
            mine = [k for k, v in self._sessions.items() if v.actor_id == actor_id]
            for k in mine[: max(0, len(mine) - self.max_per_actor + 1)]:
                del self._sessions[k]  # this actor's oldest sessions only: never another actor's
            self._sessions[sess.key] = sess
        return sid, sess

    def lookup(self, session_id: str | None) -> Session | None:
        """The live session of this id (and mark it used), or None."""
        if not session_id or len(session_id) > 128:
            return None
        key = session_key(session_id)
        now = self._clock()
        with self._lock:
            sess = self._sessions.get(key)
            if sess is None:
                return None
            if now - sess.created >= self.ttl_s or now - sess.last_seen >= self.idle_s:
                del self._sessions[key]
                return None
            sess.last_seen = now
            self._sessions.move_to_end(key)
            return sess

    def destroy(self, session_id: str | None) -> bool:
        if not session_id:
            return False
        with self._lock:
            return self._sessions.pop(session_key(session_id), None) is not None

    def destroy_key(self, key: str) -> None:
        with self._lock:
            self._sessions.pop(key, None)

    def expires_in(self, sess: Session) -> int:
        """Seconds until the session ends if it stays idle or not (the nearer limit)."""
        now = self._clock()
        left = min(sess.created + self.ttl_s - now, sess.last_seen + self.idle_s - now)
        return max(0, int(left))

    def count(self, actor_id: str | None = None) -> int:
        with self._lock:
            self._purge(self._clock())
            return sum(1 for v in self._sessions.values() if actor_id is None or v.actor_id == actor_id)

    def _purge(self, now: float) -> None:
        dead = [
            k
            for k, s in self._sessions.items()
            if now - s.created >= self.ttl_s or now - s.last_seen >= self.idle_s
        ]
        for k in dead:
            del self._sessions[k]


class LoginThrottle:
    """Slows failed verifications; never refuses or delays a correct token.

    The score is the number of recent failures, halved every `half_life_s`. A failure's delay is
    `base * 2**(score - 1)` for a score of at least 1, up to `cap_s`. A success does not change the
    score (a valid token must not be able to wash out an attacker's failures); time does.
    """

    def __init__(
        self,
        *,
        clock: Callable[[], float],
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        base_s: float = THROTTLE_BASE_S,
        cap_s: float = THROTTLE_CAP_S,
        half_life_s: float = THROTTLE_HALF_LIFE_S,
        max_sleepers: int = THROTTLE_MAX_SLEEPERS,
    ) -> None:
        self._clock = clock
        self.sleep = sleep
        self.base_s, self.cap_s, self.half_life_s, self.max_sleepers = (
            base_s,
            cap_s,
            half_life_s,
            max_sleepers,
        )
        self._score = 0.0
        self._at = clock()
        self._sleepers = 0
        self._lock = threading.Lock()

    def _decayed(self, now: float) -> float:
        return float(self._score * 0.5 ** (max(0.0, now - self._at) / self.half_life_s))

    def score(self) -> float:
        with self._lock:
            return self._decayed(self._clock())

    def record_failure(self) -> float:
        """Count one failed verification; the delay (seconds) its answer should wait."""
        now = self._clock()
        with self._lock:
            score = self._decayed(now)
            self._score, self._at = score + 1.0, now
            if score < 1.0:
                return 0.0
            return float(min(self.cap_s, self.base_s * 2 ** (int(score) - 1)))

    async def wait(self, delay: float) -> None:
        """Sleep `delay` seconds unless too many failures already sleep (then the answer is immediate)."""
        if delay <= 0:
            return
        with self._lock:
            if self._sleepers >= self.max_sleepers:
                return
            self._sleepers += 1
        try:
            await self.sleep(delay)
        finally:
            with self._lock:
                self._sleepers -= 1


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
                outcome=outcome,  # type: ignore[arg-type]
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
        `console_login_summary` row with the count. Returns whether this entry was written."""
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
            "console_login_summary",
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
    """Everything one console process holds: paths, registry access, sessions, throttle, audit."""

    def __init__(
        self,
        paths: FactoryPaths | None,
        *,
        audit: ConsoleAudit | None,
        clock: Callable[[], float],
        port: int,
        sessions: SessionStore | None = None,
        throttle: LoginThrottle | None = None,
        public_static: bool = False,
        require_login: bool = False,
        actors_at_start: int | None = None,
    ) -> None:
        self.paths = paths
        # how many actors the registry held when the console started (None: not checked): a fact of the
        # start-up line only; the registry is read again on every use (an actor registered later can sign in)
        self.actors_at_start = actors_at_start
        self.audit = audit
        self.clock = clock
        self.port = port
        self.cookie_name = cookie_name(port)
        self.sessions = sessions or SessionStore(clock=clock)
        self.throttle = throttle or LoginThrottle(clock=clock)
        self.public_static = public_static  # the frontend shell may be fetched without a session
        # False (default, ADR-0072): a GET (or HEAD) of /api needs no session. True: every path but the public
        # allowlist needs one (the default deny of ADR-0071)
        self.require_login = require_login
        self.body_timeout_s = BODY_TIMEOUT_S

    # -- the actor registry (read on every use, so a rotation or removal takes effect at once)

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

    def identify(self, token: str | None) -> tuple[str, Role, str] | None:
        """(actor id, role, registered hash) of this token, compared in constant time, or None.

        A token that cannot be encoded (a lone surrogate) is no registered token: it is compared
        as a placeholder so the work done is the same, and fails like any wrong token."""
        hashes = self._registry()
        if token is None:
            return None
        try:
            token.encode("utf-8")
        except UnicodeEncodeError:
            identify("\x00unencodable", hashes)
            return None
        try:
            found = identify(token, hashes)
        except Exception:  # noqa: BLE001 - a malformed registry entry (a non-text hash) fails closed
            raise RegistryUnavailable("entry") from None
        if found is None or found[0] == ANONYMOUS_ACTOR_ID:
            return None  # (a registered actor named like the viewer cannot sign in: the two stay apart)
        return found[0], found[1], hash_token(token)

    def still_registered(self, sess: Session) -> bool:
        """The actor still has the same token and role as when the session began (raises
        `RegistryUnavailable` when the registry cannot be read)."""
        rec = self._registry().get(sess.actor_id)
        try:
            return (
                rec is not None and secrets.compare_digest(rec[0], sess.token_sha256) and rec[1] == sess.role
            )
        except Exception:  # noqa: BLE001 - a non-text hash in the registry
            raise RegistryUnavailable("entry") from None

    def close(self) -> None:
        if self.audit is not None:
            self.audit.close()
