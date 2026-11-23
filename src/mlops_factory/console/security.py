"""Browser and request security of the console (Y01, ADR-0071, docs/design/10-security.md).

`ConsoleGuard` is an ASGI middleware around the whole app, so a route added later is covered
without remembering a dependency. For every request, in this order (the first failing step answers):

| step | answer |
|---|---|
| not an HTTP request (WebSocket) | refused |
| `Host` is not 127.0.0.1 / localhost / [::1] with the bound port (DNS rebinding) | 403 `bad_host` |
| unsafe method (not GET/HEAD): no `Origin`, or not our own | 403 `origin_required` / `cross_origin` |
| unsafe method with `Sec-Fetch-Site` other than same-origin/none | 403 `cross_site` |
| body over `MAX_BODY_BYTES` (Content-Length, then while reading) | 413 `payload_too_large` |
| body not complete within `runtime.body_timeout_s` (before any authentication) | 408 `request_timeout` |
| GET/HEAD (default; not `require_login`) | passed on: the live session if any, else the anonymous viewer |
| no live session (deny: every unsafe method; every path if `require_login`) | 401 `not_authenticated` |
| the actor registry cannot be read | 503 `registry_unavailable` |
| the session's actor changed or left the registry | 401 `session_revoked` |
| unsafe method (except logout) from a read-only role (agent, service) | 403 `read_only_role` |
| unsafe method without the session's `X-CSRF-Token` | 403 `csrf_invalid` |

Reading is open (ADR-0072): a GET or HEAD is passed on without a session, as the live session's actor when the
cookie has one and otherwise as the anonymous viewer (`auth.anonymous_viewer()`: read-only, not stored, no
cookie issued, never recorded as an actor). Nothing about a write changes: an unsafe method still needs
Origin, a live session, a human role and the CSRF value, and the anonymous viewer never reaches a write
handler (the guard answers 401 first). The Host check runs before all of it. `require_login=True` (CLI
`--require-login`) restores the default deny of ADR-0071: the public allowlist is `GET|HEAD /api/health`,
`POST /api/session` (login) and, only when a frontend bundle is mounted, GET/HEAD of paths outside `/api`;
everything else needs a session. `schemas.router_problems` still refuses routers outside `/api`.
What answers is the route table, not the guard: the read routes are GET only (a HEAD of one is the same 405 a
signed-in actor gets), and only `/api/health` answers HEAD. Every GET route is therefore readable by anyone
who reaches the console, so a GET route must have no side effect (the allowlist test of
`tests/integration/test_y08_console_open_read.py` fails when one is added without that review).

Every response, including these refusals, carries the security headers (CSP `default-src 'self'`
and `frame-ancestors 'none'`, nosniff, no referrer; `no-store` for everything except the hashed files
under `/assets/`, and for every error) and never an `Access-Control-*` header: there is no CORS, a
preflight is never answered with allow headers.
An unhandled exception becomes a generic 500 with the same headers and no message.

`current_viewer` (a read route: the session or the anonymous viewer), `current_session` (a real session only:
CSRF value, logout) and `require_human` are the route dependencies. `require_human` refuses the
agent (and the inference service) with 403 for every write, whatever else is true. The guard enforces the
same rule for every unsafe method, so a write route without the dependency is still closed to
them. Whether a human's operation is allowed is `policy.decide`'s decision (it re-authenticates
the token; later tasks call it per action, the console does not copy it).
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
from collections.abc import MutableMapping
from typing import Any

from fastapi import Depends, Request
from starlette.requests import cookie_parser
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .auth import (
    AUDIT_FAILURES_PER_WINDOW,
    ConsoleRuntime,
    RegistryUnavailable,
    Session,
    anonymous_viewer,
    is_read_only,
)

LOG = logging.getLogger("mlops_factory.console")

ALLOWED_HOSTNAMES = ("127.0.0.1", "localhost", "[::1]")
MAX_BODY_BYTES = 16 * 1024
SAFE_METHODS = ("GET", "HEAD")
CSRF_HEADER = "x-csrf-token"
# reachable without a session; everything else needs one (default deny)
PUBLIC_ROUTES = frozenset({("GET", "/api/health"), ("HEAD", "/api/health"), ("POST", "/api/session")})
LOGIN_ROUTE = ("POST", "/api/session")
LOGOUT_ROUTE = ("DELETE", "/api/session")  # the one write a read-only role may make: ending its own session
CSP = "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'; object-src 'none'"
SECURITY_HEADERS: dict[str, str] = {
    "Content-Security-Policy": CSP,
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}
NO_STORE = "no-store"
# the frontend build names these files by content hash (`/assets/index-<hash>.js`), so only they may be
# cached; /api, index.html, every other path and every error is `no-store`
HASHED_ASSET_PREFIX = "/assets/"


def hashed_asset(path: str) -> bool:
    return path.startswith(HASHED_ASSET_PREFIX)


SESSION_SCOPE_KEY = "console_session"  # a real, live session (never the anonymous viewer)
VIEWER_SCOPE_KEY = "console_viewer"  # the real session, or else the anonymous viewer (reads only)


def split_host(host: str) -> tuple[str, int | None] | None:
    """(hostname, port) of a Host header value, or None when it is malformed."""
    host = host.strip()
    if not host or any(c in host for c in "/\\@ \t"):
        return None
    if host.startswith("["):
        end = host.find("]")
        if end < 0:
            return None
        name, rest = host[: end + 1], host[end + 1 :]
        if rest == "":
            return name.lower(), None
        if not rest.startswith(":"):
            return None
        port_s = rest[1:]
    else:
        name, sep, port_s = host.partition(":")
        if ":" in port_s:
            return None
        if not sep:
            return name.lower(), None
    if not (port_s.isascii() and port_s.isdigit()) or not 0 < int(port_s) < 65536:
        return None
    return name.lower(), int(port_s)


def host_allowed(host: str | None, port: int) -> bool:
    """Loopback name and the bound port (a missing port means 80, which is never ours)."""
    if host is None:
        return False
    parsed = split_host(host)
    if parsed is None:
        return False
    name, got = parsed
    return name in ALLOWED_HOSTNAMES and (80 if got is None else got) == port


def json_error(status: int, code: str, reasons: list[str]) -> tuple[int, bytes]:
    body = json.dumps({"error": code, "reasons": reasons}, sort_keys=True, ensure_ascii=True)
    return status, body.encode("ascii")


class ConsoleError(Exception):
    """A refusal with a status, a code and reasons the console produced (never an input value)."""

    def __init__(
        self, status: int, code: str, reasons: list[str], headers: dict[str, str] | None = None
    ) -> None:
        super().__init__(code)
        self.status, self.code, self.reasons, self.headers = status, code, reasons, headers or {}


def _headers_of(scope: Scope) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in scope.get("headers", []):
        name = k.decode("latin-1").lower()
        if name in out:
            # a repeated Host/Origin/Cookie header is ambiguous: keep a marker that never matches
            out[name] = out[name] + "\x00" + v.decode("latin-1")
        else:
            out[name] = v.decode("latin-1")
    return out


class ConsoleGuard:
    """The ASGI middleware described in the module docstring."""

    def __init__(self, app: ASGIApp, *, runtime: ConsoleRuntime) -> None:
        self.app = app
        self.runtime = runtime

    # -- helpers

    async def _respond(
        self, send: Send, status: int, code: str, reasons: list[str], extra: dict[str, str] | None = None
    ) -> None:
        status, body = json_error(status, code, reasons)
        headers = [(k.lower().encode(), v.encode()) for k, v in {**SECURITY_HEADERS, **(extra or {})}.items()]
        headers += [
            (b"cache-control", NO_STORE.encode()),
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})

    def _wrap_send(self, send: Send, path: str) -> Send:
        async def wrapped(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = [
                    (k, v)
                    for k, v in message.get("headers", [])
                    if not k.lower().startswith(b"access-control-")
                ]
                present = {k.lower() for k, _ in headers}
                for name, value in SECURITY_HEADERS.items():
                    if name.lower().encode() not in present:
                        headers.append((name.lower().encode(), value.encode()))
                if (not hashed_asset(path) or message["status"] >= 400) and b"cache-control" not in present:
                    headers.append((b"cache-control", NO_STORE.encode()))
                message = {**message, "headers": headers}
            await send(message)

        return wrapped

    async def _read_body(self, receive: Receive, declared: str | None) -> bytes | None:
        """The request body, or None when it is over the limit."""
        if declared is not None and (not declared.isdigit() or int(declared) > MAX_BODY_BYTES):
            return None
        chunks: list[bytes] = []
        size = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return b"".join(chunks)
            body = message.get("body", b"")
            size += len(body)
            if size > MAX_BODY_BYTES:
                return None
            chunks.append(body)
            if not message.get("more_body", False):
                return b"".join(chunks)

    # -- the middleware

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self.app(scope, receive, send)
            return
        if scope["type"] != "http":
            # no WebSocket: polling only (ADR-0071)
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            return
        method: str = scope["method"].upper()
        path: str = scope["path"]
        headers = _headers_of(scope)
        unsafe = method not in SAFE_METHODS

        if not host_allowed(headers.get("host"), self.runtime.port):
            await self._respond(
                send, 403, "bad_host", ["the Host header is not this console's loopback address"]
            )
            return
        origin_own = f"http://{headers['host']}"
        if unsafe:
            origin = headers.get("origin")
            if origin is None:
                await self._respond(send, 403, "origin_required", ["an unsafe request must carry its Origin"])
                return
            if origin != origin_own:
                await self._respond(send, 403, "cross_origin", ["cross-origin requests are refused"])
                return
            if headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none"):
                await self._respond(send, 403, "cross_site", ["cross-site requests are refused"])
                return

        try:
            body = await asyncio.wait_for(
                self._read_body(receive, headers.get("content-length")), self.runtime.body_timeout_s
            )
        except TimeoutError:
            await self._respond(send, 408, "request_timeout", ["the request body did not arrive in time"])
            return
        if body is None:
            await self._respond(
                send, 413, "payload_too_large", [f"bodies are limited to {MAX_BODY_BYTES} bytes"]
            )
            return

        is_api = path == "/api" or path.startswith("/api/")
        public = (method, path) in PUBLIC_ROUTES or (self.runtime.public_static and not unsafe and not is_api)
        if public:
            pass
        elif not unsafe and not self.runtime.require_login:
            # ADR-0072: a read needs no session. Never refuses: a live session is attached when there
            # is one, else the anonymous viewer. An unsafe method never takes this branch.
            self._attach_viewer(scope, headers)
        else:
            try:
                refusal = self._authenticate(scope, headers, unsafe)
            except RegistryUnavailable:
                refusal = (503, "registry_unavailable", ["the actor registry cannot be read"])
            except Exception as exc:  # noqa: BLE001 - fail closed, say nothing about the cause
                LOG.error("authentication failed with %s", type(exc).__name__)
                refusal = (500, "internal_error", ["the console could not complete the request"])
            if refusal is not None:
                status, code, reasons = refusal
                await self._respond(send, status, code, reasons)
                return

        sent = False
        wrapped = self._wrap_send(send, path)

        async def tracked_send(message: Message) -> None:
            nonlocal sent
            sent = True
            await wrapped(message)

        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        try:
            await self.app(scope, replay, tracked_send)
        except Exception as exc:  # noqa: BLE001 - one generic 500, never the message (it may quote input)
            LOG.error("unhandled %s on %s %s", type(exc).__name__, method, path)
            if not sent:
                await self._respond(
                    send, 500, "internal_error", ["the console could not complete the request"]
                )

    def _session_id(self, headers: dict[str, str]) -> str | None:
        cookie = headers.get("cookie")
        if cookie is None or "\x00" in cookie:
            return None
        try:
            return cookie_parser(cookie).get(self.runtime.cookie_name)
        except Exception:  # noqa: BLE001 - a malformed cookie header is no session
            return None

    def _attach_viewer(self, scope: Scope, headers: dict[str, str]) -> None:
        """A read: the live session of the cookie if it is still valid, else the anonymous viewer.

        Whatever is wrong with the cookie (unknown, expired, revoked, a registry that cannot be read)
        the answer is the viewer, which has less than any session: a read is never refused for it and
        nothing is escalated. A revoked session is ended. Nothing is written, audited or logged here."""
        state: MutableMapping[str, Any] = scope.setdefault("state", {})
        sid = self._session_id(headers)
        sess: Session | None = None
        if sid is not None:
            try:
                found = self.runtime.sessions.lookup(sid)
                if found is not None:
                    if self.runtime.still_registered(found):
                        sess = found
                    else:
                        self.runtime.sessions.destroy_key(found.key)
            except Exception:  # noqa: BLE001 - fail to the viewer, say nothing about the cause
                sess = None
        if sess is not None:
            state[SESSION_SCOPE_KEY] = sess
            state["console_session_id"] = sid
            state[VIEWER_SCOPE_KEY] = sess
        else:
            state.pop(SESSION_SCOPE_KEY, None)
            state[VIEWER_SCOPE_KEY] = anonymous_viewer()

    def _authenticate(
        self, scope: Scope, headers: dict[str, str], unsafe: bool
    ) -> tuple[int, str, list[str]] | None:
        sid = self._session_id(headers)
        sess = self.runtime.sessions.lookup(sid)
        if sess is None:
            return 401, "not_authenticated", ["sign in first (no live session)"]
        if not self.runtime.still_registered(sess):
            self.runtime.sessions.destroy_key(sess.key)
            if unsafe:
                self._audit_refusal(sess, scope, "session_revoked")
            return 401, "session_revoked", ["the actor's registration changed; sign in again"]
        if unsafe and sess.read_only and (scope["method"], scope["path"]) != LOGOUT_ROUTE:
            self._audit_refusal(sess, scope, "read_only_role")
            return 403, "read_only_role", [f"the {sess.role.value} role is read-only in the console"]
        if unsafe:
            given = headers.get(CSRF_HEADER)
            if given is None or not secrets.compare_digest(given.encode(), sess.csrf.encode()):
                self._audit_refusal(sess, scope, "csrf_invalid")
                return 403, "csrf_invalid", ["a missing or wrong CSRF token (send X-CSRF-Token)"]
        state: MutableMapping[str, Any] = scope.setdefault("state", {})
        state[SESSION_SCOPE_KEY] = sess
        state[VIEWER_SCOPE_KEY] = sess
        state["console_session_id"] = sid
        return None

    def _audit_refusal(self, sess: Session, scope: Scope, code: str) -> None:
        """Y06: an authenticated write the guard refuses leaves one (rate-limited) audit row."""
        audit = self.runtime.audit
        if audit is None:
            return
        path = scope["path"] if scope["path"].startswith("/api/operations/") else "/api/other"
        try:
            audit.record_limited(
                f"refused:{sess.actor_id}",
                AUDIT_FAILURES_PER_WINDOW,
                "console_refused",
                "deny",
                actor_id=sess.actor_id,
                actor_role=sess.role,
                detail={"code": code, "method": str(scope["method"])[:16], "path": path[:80]},
            )
        except Exception:  # noqa: BLE001 - a refusal stays a refusal when the audit is down
            LOG.error("console audit failed for a refused write")


# ----------------------------------------------------------------------------- dependencies


def current_session(request: Request) -> Session:
    """The live session the guard attached. The anonymous viewer is not one: without a session this is
    a 401 (the strict dependency: CSRF value, logout, every write)."""
    sess = request.scope.get("state", {}).get(SESSION_SCOPE_KEY)
    if not isinstance(sess, Session) or sess.anonymous:
        raise ConsoleError(401, "not_authenticated", ["sign in first (no live session)"])
    return sess


def current_viewer(request: Request) -> Session:
    """Who is reading: the live session, or the anonymous read-only viewer (ADR-0072). Only read routes use
    it. A request the guard attached nobody to (it never happens for a route under /api) is a 401."""
    sess = request.scope.get("state", {}).get(VIEWER_SCOPE_KEY)
    if not isinstance(sess, Session):
        raise ConsoleError(401, "not_authenticated", ["sign in first (no live session)"])
    return sess


def require_human(actor: Session = Depends(current_session)) -> Session:
    """Write endpoints depend on this: the agent and the service are read-only, always."""
    if is_read_only(actor.role):
        raise ConsoleError(
            403, "read_only_role", [f"the {actor.role.value} role is read-only in the console"]
        )
    return actor
