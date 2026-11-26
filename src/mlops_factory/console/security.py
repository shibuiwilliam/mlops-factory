"""Browser and request security of the console (Y01, ADR-0071; no login: Y20, ADR-0073 decision 9).

`ConsoleGuard` is an ASGI middleware around the whole app, so a route added later is covered
without remembering a dependency. For every request, in this order (the first failing step answers):

| step | answer |
|---|---|
| not an HTTP request (WebSocket) | refused |
| `Host` is not 127.0.0.1 / localhost / [::1] with the bound port (DNS rebinding) | 403 `bad_host` |
| unsafe method (not GET/HEAD): no `Origin`, or not our own | 403 `origin_required` / `cross_origin` |
| unsafe method with `Sec-Fetch-Site` other than same-origin/none | 403 `cross_site` |
| body over `MAX_BODY_BYTES` (Content-Length, then while reading) | 413 `payload_too_large` |
| body not complete within `runtime.body_timeout_s` | 408 `request_timeout` |
| GET/HEAD | passed on (reading is open: ADR-0072) |
| unsafe method without the CSRF value in the cookie AND `X-CSRF-Token` (double submit) | 403 `csrf_invalid` |
| the actor registry cannot be read | 503 `registry_unavailable` |
| unsafe method, no operating subject (or changed) | 403 `no_operating_subject` / `subject_changed` |

There is no login and no session (ADR-0073): a write is done as the operating subject the console resolved at
start (`auth.resolve_subject`), whose human role `policy.decide` checks again per operation. The CSRF value
is one random value per start (`ConsoleRuntime.csrf`): it defends against a browser being made to write, not
against a process that can reach the port (ADR-0073's limit: the console cannot tell a person from an agent's
`curl`; the hook in `harness/hooks.py` is an auxiliary refusal only). The Host check runs before all of it.
`schemas.router_problems` still refuses routers outside `/api`. What answers is the route table: the read
routes are GET only (a HEAD of one is a 405), and only `/api/health` answers HEAD. Every GET route is readable
by anyone who reaches the console, so a GET route must have no side effect (the allowlist test of
`tests/integration/test_y08_console_open_read.py` fails when one is added without that review).

Every response, including these refusals, carries the security headers (CSP `default-src 'self'`
and `frame-ancestors 'none'`, nosniff, no referrer; `no-store` for everything except the hashed files
under `/assets/`, and for every error) and never an `Access-Control-*` header: there is no CORS, a
preflight is never answered with allow headers.
An unhandled exception becomes a generic 500 with the same headers and no message.

`require_operator` is the route dependency of every write: it hands the route the subject the guard attached
and refuses (403) when there is none, so a write route is closed even if the guard were bypassed. Whether a
subject's operation is allowed is `policy.decide`'s decision (per action; the console does not copy it).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import secrets
from collections.abc import MutableMapping
from typing import Any

from fastapi import Request
from starlette.requests import cookie_parser
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .auth import (
    AUDIT_FAILURES_PER_WINDOW,
    REASON_TEXTS,
    REMEDIES,
    SUBJECT_CHANGED,
    VIA,
    ConsoleRuntime,
    RegistryUnavailable,
    Subject,
)

LOG = logging.getLogger("mlops_factory.console")

ALLOWED_HOSTNAMES = ("127.0.0.1", "localhost", "[::1]")
MAX_BODY_BYTES = 16 * 1024
SAFE_METHODS = ("GET", "HEAD")
CSRF_HEADER = "x-csrf-token"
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


SUBJECT_SCOPE_KEY = "console_subject"  # the operating subject the guard attached to a write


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

        if unsafe:
            try:
                refusal = self._authorize_write(scope, headers)
            except RegistryUnavailable:
                refusal = (503, "registry_unavailable", ["the actor registry cannot be read"])
            except Exception as exc:  # noqa: BLE001 - fail closed, say nothing about the cause
                LOG.error("write check failed with %s", type(exc).__name__)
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

    def _csrf_cookie(self, headers: dict[str, str]) -> str | None:
        cookie = headers.get("cookie")
        if cookie is None or "\x00" in cookie:
            return None
        try:
            return cookie_parser(cookie).get(self.runtime.csrf_cookie_name)
        except Exception:  # noqa: BLE001 - a malformed cookie header carries no value
            return None

    def _csrf_ok(self, headers: dict[str, str]) -> bool:
        """Double submit: the cookie and the header both carry this start's value."""
        want = self.runtime.csrf.encode()
        cookie, given = self._csrf_cookie(headers), headers.get(CSRF_HEADER)
        if cookie is None or given is None:
            return False
        # both comparisons always run (no early exit on which one failed)
        return secrets.compare_digest(cookie.encode(), want) & secrets.compare_digest(given.encode(), want)

    def _authorize_write(self, scope: Scope, headers: dict[str, str]) -> tuple[int, str, list[str]] | None:
        if not self._csrf_ok(headers):
            self._audit_refusal(scope, "csrf_invalid")
            return 403, "csrf_invalid", ["a missing or wrong CSRF value (cookie and X-CSRF-Token must match)"]
        subject, why = self.runtime.operating()
        if subject is None:
            code = SUBJECT_CHANGED if why == SUBJECT_CHANGED else "no_operating_subject"
            self._audit_refusal(scope, code, why)
            return 403, code, refusal_reasons(why)
        state: MutableMapping[str, Any] = scope.setdefault("state", {})
        state[SUBJECT_SCOPE_KEY] = subject
        return None

    def _audit_refusal(self, scope: Scope, code: str, why: str | None = None) -> None:
        """A write the guard refuses leaves one (rate-limited) audit row: there is no actor to name, so it is
        budgeted for all of them together and carries `via` only."""
        audit = self.runtime.audit
        if audit is None:
            return
        # what the client sent is never written as given: the path only if it is one of the console's own
        # operation routes (else a fixed word), the method only if it is a known one, everything through the
        # closed charset (and a length cap)
        path = scope["path"] if scope["path"] in KNOWN_WRITE_PATHS else "/api/other"
        method = str(scope["method"]).upper()
        method = method if method in KNOWN_METHODS else "OTHER"
        detail = {
            "code": code,
            "method": safe_text(method, 16, scrub=False),
            "path": safe_text(path, 80, scrub=False),
            "via": VIA,
        }
        if why is not None:
            detail["why"] = why
        try:
            audit.record_limited(
                "refused", AUDIT_FAILURES_PER_WINDOW, "console_refused", "deny", detail=detail
            )
        except Exception:  # noqa: BLE001 - a refusal stays a refusal when the audit is down
            LOG.error("console audit failed for a refused write")


KNOWN_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE", "OPTIONS", "TRACE", "CONNECT"})
KNOWN_WRITE_PATHS = frozenset(
    {
        "/api/operations/kill-switch/stop",
        "/api/operations/kill-switch/resume",
        "/api/operations/jobs/cancel",
        "/api/operations/workflows/cancel",
        "/api/operations/review/decide",
    }
)
_PATH_LIKE = re.compile(
    # a known root of the machine, one component or more; the components of such a path may hold spaces
    # (`/Users/john doe/x`), so the rest of the line is taken
    r"(?<![\w.\-])/(?:Users|home|root|private|var|tmp|Volumes|opt|etc|usr|mnt|Library|srv|proc|dev|System"
    r"|Applications)(?![\w.\-])(?:/[^/\n'\"`<>]*)*"
    r"|(?:(?<![\w.\-])~)?(?:/[\w.\-@+~]+){2,}/?|[A-Za-z]:\\(?:[^\\\s]+\\?)+|file://\S+"
)


def scrub_paths(text: str) -> str:
    """A text without absolute paths: they name the machine and the project."""
    return _PATH_LIKE.sub("[path]", text)


def safe_text(text: str, cap: int, *, scrub: bool = True) -> str:
    """Client text made fit for the audit: paths scrubbed, a closed charset, a length cap. (`scrub=False`
    for a value that is already one of the console's own fixed words, which a path scrub would only hide.)"""
    return re.sub(r"[^A-Za-z0-9/_.\-\[\]]", "_", scrub_paths(text) if scrub else text)[:cap]


def refusal_reasons(why: str | None) -> list[str]:
    """The sentences of a refusal for lack of an operating subject: the reason, then what to do."""
    key = why or "no_actor_registered"
    return [
        REASON_TEXTS.get(key, "the console has no operating subject"),
        *(f"run: {r}" for r in REMEDIES.get(key, ())),
    ]


# ----------------------------------------------------------------------------- dependencies


def require_operator(request: Request) -> Subject:
    """Write endpoints depend on this: the subject the guard attached, else a 403. (A route that is reached
    without the guard's check still finds no subject here.)"""
    subject = request.scope.get("state", {}).get(SUBJECT_SCOPE_KEY)
    if not isinstance(subject, Subject) or subject.read_only:
        raise ConsoleError(403, "no_operating_subject", refusal_reasons(None))
    return subject
