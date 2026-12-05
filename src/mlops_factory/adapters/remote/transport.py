"""The HTTP transport of the remote ComputeRunner (M17 V12), over the Python standard library only.

`Transport` is the seam: the runner sends one request through it and gets (status, lower-cased headers,
body). Tests pass an in-memory remote service; the product uses `HttpTransport` (`http.client`, TLS verified
by the default context, no proxy from the environment, no redirect, a cap on the response size). Plain
`http` is allowed to a loopback host only.

One deadline per request (`timeout_s`): the socket's time limit is set to the time that is left before the
connection, the request, the status line and each chunk of the body, and a watchdog timer shuts the socket
down at the deadline, so a peer that drips bytes cannot extend it. The name resolution (DNS) before the
connection is not bounded (the standard library offers no limit for it). The watchdog is one timer thread per
request, cancelled and joined before `send` returns.

The transport of the S3 ObjectStore (`adapters.s3.object_store.HttpTransport`, V07) has the same behaviour; it
is restated here rather than imported so that one vendor adapter does not depend on another (the S3 package
says only the composition root imports it). A shared module for both is a later refactor.

`BearerToken` holds the remote's token: its repr masks it, and it refuses to be pickled or copied. No message
or exception of this module contains a header value or a response body; transport exceptions are replaced,
never chained.
"""

from __future__ import annotations

import contextlib
import http.client
import ipaddress
import re
import socket
import ssl
import threading
import time
from collections.abc import Mapping
from typing import NoReturn, Protocol, SupportsIndex, runtime_checkable
from urllib.parse import urlsplit

from pydantic import SecretStr

_LOOPBACK_NAMES = frozenset({"localhost"})
# a bearer token is sent in a header: visible ASCII only (no space, no CR or LF that would split the header)
_TOKEN = re.compile(r"^[\x21-\x7e]{1,4096}$")
# an endpoint's path: segments of letters, digits, '.', '_', '-' and '~' (no query, no fragment)
_PATH = re.compile(r"^(/[A-Za-z0-9._~\-]+)*/?$")


def is_loopback(host: str) -> bool:
    if host.lower() in _LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def endpoint_problem(endpoint: object) -> str | None:
    """Why `endpoint` cannot be the base URL of a remote service (None: it can). The message names the rule,
    never the value given (a value pasted into the wrong field may be a secret)."""
    if not isinstance(endpoint, str) or not endpoint or len(endpoint) > 2048:
        return "endpoint: not a URL"
    try:
        parts = urlsplit(endpoint)
        host = parts.hostname or ""
        _ = parts.port
    except ValueError:  # its message may quote the value: not kept
        return "endpoint: not a URL"
    if not host or parts.username is not None or parts.password is not None:
        return "endpoint: a URL with a host and without user information"
    if parts.query or parts.fragment or "?" in endpoint or "#" in endpoint:
        return "endpoint: a URL without a query or fragment"
    if not _PATH.fullmatch(parts.path or ""):
        return "endpoint: a path of plain segments (letters, digits, '.', '_', '~', '-')"
    if not (parts.scheme == "https" or (parts.scheme == "http" and is_loopback(host))):
        return "endpoint: https, or http to a loopback host only"
    return None


class BearerToken:
    """The remote service's bearer token. The repr masks it, and the object refuses to be pickled or copied
    (it is not sent to another process)."""

    __slots__ = ("_value",)

    def __init__(self, value: SecretStr | str) -> None:
        secret = value if isinstance(value, SecretStr) else SecretStr(value)
        if not _TOKEN.fullmatch(secret.get_secret_value()):
            raise ValueError("the remote token is empty or not a header value (visible ASCII only)")
        self._value: SecretStr = secret

    def header(self) -> str:
        """The `Authorization` header value; call it at the point of use only."""
        return "Bearer " + self._value.get_secret_value()

    def __repr__(self) -> str:
        return "BearerToken('**********')"

    __str__ = __repr__

    def __reduce_ex__(self, protocol: SupportsIndex) -> NoReturn:
        raise TypeError("a token cannot be serialised; read it at the point of use only")


@runtime_checkable
class Transport(Protocol):
    """Sends one HTTP request and returns (status, lower-cased headers, body). Raises `TimeoutError` when no
    answer came within `timeout_s`, `ValueError` when the response is larger than `max_bytes`, and another
    exception when the request failed in transit. It follows no redirect and logs nothing."""

    def send(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes,
        timeout_s: float,
        max_bytes: int,
    ) -> tuple[int, Mapping[str, str], bytes]: ...


class HttpTransport:
    """The real transport: one `http.client` connection per request. Tested over loopback only, never
    against a real service."""

    def __init__(self, *, context: ssl.SSLContext | None = None) -> None:
        self._context = context or ssl.create_default_context()

    def __repr__(self) -> str:
        return "HttpTransport()"

    def send(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes,
        timeout_s: float,
        max_bytes: int,
    ) -> tuple[int, Mapping[str, str], bytes]:
        deadline = time.monotonic() + timeout_s

        def left() -> float:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("no answer within the time limit")
            return remaining

        parts = urlsplit(url)
        host = parts.hostname or ""
        if parts.scheme == "https":
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                host, parts.port, timeout=left(), context=self._context
            )
        elif parts.scheme == "http" and is_loopback(host):
            conn = http.client.HTTPConnection(host, parts.port, timeout=left())
        else:
            raise ValueError("only https, or http to a loopback host")
        target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        expired = threading.Event()
        held: list[socket.socket] = []

        def expire() -> None:
            expired.set()
            sock = held[0] if held else conn.sock
            if sock is not None:
                with contextlib.suppress(OSError):  # wakes a blocked read or write in the caller's thread
                    sock.shutdown(socket.SHUT_RDWR)

        def arm() -> None:
            limit = left()
            if held:
                with contextlib.suppress(OSError):
                    held[0].settimeout(limit)

        watchdog = threading.Timer(left(), expire)
        watchdog.daemon = True
        watchdog.start()
        try:
            conn.connect()
            if conn.sock is not None:
                held.append(conn.sock)  # kept: http.client drops its reference when the response closes
            arm()
            conn.request(method, target, body=body if (body or method in ("PUT", "POST")) else None,
                         headers=dict(headers))  # fmt: skip
            arm()
            response = conn.getresponse()
            length = response.getheader("content-length")
            if length is not None and length.isdigit() and int(length) > max_bytes:
                raise ValueError("the response is larger than the limit")
            chunks: list[bytes] = []
            size = 0
            while True:
                arm()
                chunk = response.read(1 << 16)
                if not chunk:
                    break
                size += len(chunk)
                if size > max_bytes:
                    raise ValueError("the response is larger than the limit")
                chunks.append(chunk)
            if expired.is_set():  # the watchdog cut the socket: what was read may be short
                raise TimeoutError("no answer within the time limit")
            return response.status, {k.lower(): v for k, v in response.getheaders()}, b"".join(chunks)
        except Exception:
            if expired.is_set():
                raise TimeoutError("no answer within the time limit") from None
            raise
        finally:
            watchdog.cancel()
            watchdog.join()
            conn.close()


__all__ = ["BearerToken", "HttpTransport", "Transport", "endpoint_problem", "is_loopback"]
