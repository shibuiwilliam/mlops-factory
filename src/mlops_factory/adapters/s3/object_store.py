"""An S3-compatible ObjectStore over the Python standard library (M16 V07, design 19 §3, §5, §6).

No SDK (the user's decision of 2026-12-05): requests are signed here with AWS Signature Version 4 and sent
through a small `Transport` (`HttpTransport`: `http.client`, TLS verified, no proxy, no redirect). Tests use
an in-memory transport, and `HttpTransport` over a loopback HTTP server in front of it; nothing in this
module has run against real S3 or MinIO (a person runs the `network`-marked test for that).

Layout (the digest scheme of `objects.py`, unchanged: the address of an object is
`canonical.digest_json({"files": {member: "sha256:<hex>"}, "meta": meta})`):

    <prefix>/sha256/<hex>/files/<member>     one S3 object per member: its bytes
    <prefix>/sha256/<hex>/manifest.json      the canonical JSON of {"files": ..., "meta": ...}

The manifest is written LAST and is the publication: an object exists when its manifest does. Members left
without a manifest (an interrupted `put`) are not an object (`exists` is False, `verify` is `NotFound`), and
the next `put` of the same content reuses them after checking their bytes.

Immutability: every `PUT` carries `If-None-Match: *`, so the store refuses to overwrite a key (HTTP 412).
`put` first asks whether the manifest exists; if it does, it verifies the published object and returns its
digest (nothing written), or raises `CorruptData` and leaves it as it is (never repaired; repairing is an
operator's step, as in `objects.put`). A member that already exists under the address (412) is downloaded
and re-hashed: the same bytes are accepted, other bytes are `CorruptData` and stay.

Every byte fetched is re-hashed here: `verify` and `materialize` read the manifest (it must hash to the
address and name its members in the form `put` accepts), list the members' keys (a missing member or an
extra key is `CorruptData`), download each member and compare its SHA-256 with the manifest.
`materialize` creates nothing before the manifest and the listing are checked, writes into a sibling
temporary directory, re-hashes each file as it is written and then the whole directory again (it must hold
exactly the members, each with its digest), and renames it to `dest` only then; on any failure it removes
the temporary directory and the parent directories it created, so `dest` is never created on corruption.

Member names: besides the rules of the local store, two names that are equal after Unicode NFC
normalization and case folding (`Model.bin` and `model.bin`, or `café` composed and decomposed, also as
directories) are refused by `put` and are `CorruptData` in a stored manifest: macOS (APFS) treats them as
one file, so one member would be written over the other.

Promises (the port's docstring):

- `timeout`: an operation has one deadline (`timeout_s`); each request gets the time that is left, no new
  request starts after the deadline, and `materialize` does not rename after it. A transport timeout is
  `PortTimeout` (the request may still have been applied: re-send it).
- `duplicate`: content addressing plus conditional writes: the same content gives the same keys, and an
  existing key is never written again.
- `lost_response`: a lost or late answer (`PortUnavailable`, `PortTimeout`) is confirmed with `exists` or by
  putting again (same digest, still one object).
- `cancel`: no operation leaves work running after it returns (one request at a time, in the caller's
  thread; the adapter starts no process, and the real transport's watchdog timer thread is cancelled and
  joined before the request returns).
- `corrupt`: as above; nothing corrupt leaves the adapter.

Error mapping: HTTP 404 on a read is `NotFound` (manifest) or `CorruptData` (a member of a published object),
except an error `Code` NoSuchBucket, which is `Refused` (the settings); a 404 on a write is `Refused`;
3xx (wrong region or endpoint), 400, 401, 403, 405, 411, 413 are `Refused`; 501 is `Unsupported` (an
S3-compatible store without conditional writes); 5xx, 429 and any other status are `PortUnavailable`; a
transport timeout is `PortTimeout`; any other transport failure is `PortUnavailable`. An unreadable or
malformed manifest is `CorruptData`; an unreadable list response (not UTF-8, a NUL, a document type) is
`PortUnavailable`. `exists` GETs the manifest (not HEAD), so that a 404's error body tells a missing key
from a missing bucket.

Settings: `store_problem` (used by the constructor and by `S3Settings`) names the field and the rule of a
bad setting and never quotes the value (a value pasted into the wrong field may be a secret). The key
prefix is lower-case segments only (a secret access key holds upper-case letters), and virtual-host
addressing is refused for an IP address or localhost endpoint (`<bucket>.<ip>` cannot resolve).

Credentials: `credentials()` is called once per operation (so a rotated secret is picked up) and returns
`Credentials`, whose repr masks every field and which refuses to be pickled. No message, log record or
exception of this module contains a credential, a signature or a response body (an S3 error body can echo
the access key id and the string to sign): an error names the operation, the HTTP status and the S3 error
`Code` only, and transport exceptions are replaced, not chained. The module logs nothing and starts no
process. It imports only the standard library, pydantic, `canonical`, `contracts.base` and `ports` (no
ledger, budget, permit or acceptance code).

Limits: each member is read into memory once to upload it and once to verify it (no multipart upload; a
member above 5 GiB is refused); `exists` and `verify` need `s3:ListBucket` on the prefix (without it S3
answers 403 for a missing key, which is `Refused`); a store that ignores `If-None-Match` would let a
concurrent writer overwrite a key (with the same bytes, since keys are addressed by content, except a
leftover member that is corrupt). The real transport has one deadline per request: the socket's limit is
set to the time left before each step and each body chunk, and a watchdog shuts the socket down at the
deadline (a peer that drips bytes cannot extend it); the name resolution (DNS) before connecting is not
bounded by it.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import http.client
import ipaddress
import json
import math
import os
import re
import shutil
import socket
import ssl
import threading
import time
import unicodedata
import uuid
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal, NoReturn, Protocol, SupportsIndex, runtime_checkable
from urllib.parse import unquote_plus, urlsplit

from pydantic import BaseModel, ConfigDict, Field, JsonValue, SecretStr, model_validator

from mlops_factory.canonical import canonical_bytes, digest_bytes, digest_file, digest_json, is_digest
from mlops_factory.contracts.base import Digest, Identifier
from mlops_factory.ports.errors import (
    CorruptData,
    NotFound,
    OutcomeUnknown,
    PortError,
    PortTimeout,
    PortUnavailable,
    Refused,
    Unsupported,
)
from mlops_factory.ports.object_store import ObjectManifest
from mlops_factory.ports.secrets import SecretProvider

MANIFEST_KEY = "manifest.json"
FILES_DIR = "files"
SECRET_PURPOSE = "object_store"  # noqa: S105 - the purpose a secret is read for, not a secret
SECRET_TIMEOUT_S = 5.0  # the time limit of one SecretProvider.get (the provider reads a local file)
MAX_MEMBER_BYTES = 5 * 1024**3  # one S3 PUT; no multipart upload
MAX_KEY_BYTES = 1024
_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_BUCKET = re.compile(r"^[a-z0-9][a-z0-9.\-]{1,61}[a-z0-9]$")
_REGION = re.compile(r"^[a-z0-9][a-z0-9\-]{0,62}$")
# a key prefix: lower-case segments only, so that a value pasted by mistake (a secret access key holds upper
# case letters and often '+') is refused, and the prefix is never quoted in a message
_PREFIX = re.compile(r"^[a-z0-9][a-z0-9._\-]*(/[a-z0-9][a-z0-9._\-]*)*$")
MAX_PREFIX_BYTES = 256
_ERROR_CODE = re.compile(rb"<Code>([A-Za-z0-9.]{1,64})</Code>")
_LOOPBACK_NAMES = frozenset({"localhost"})
_IF_NONE_MATCH: dict[str, str] = {"if-none-match": "*"}  # every write: never overwrite a key


# ============================================================================== AWS Signature Version 4

ALGORITHM = "AWS4-HMAC-SHA256"
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
_UNRESERVED = frozenset(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_.~")


def uri_encode(text: str, *, keep_slash: bool) -> str:
    """SigV4 URI encoding: every byte of the UTF-8 form except the unreserved characters is `%XX`
    (upper-case hex); `/` is kept in an S3 object key (S3 encodes the path once, not twice)."""
    out = []
    for byte in text.encode("utf-8"):
        if byte in _UNRESERVED or (keep_slash and byte == 0x2F):
            out.append(chr(byte))
        else:
            out.append(f"%{byte:02X}")
    return "".join(out)


def canonical_query(params: Iterable[tuple[str, str]]) -> str:
    """The canonical query string: encoded names and values, sorted by name then value."""
    pairs = sorted((uri_encode(k, keep_slash=False), uri_encode(v, keep_slash=False)) for k, v in params)
    return "&".join(f"{k}={v}" for k, v in pairs)


def _header_value(value: str) -> str:
    return " ".join(value.strip().split())


def canonical_request(
    method: str,
    canonical_uri: str,
    query: Iterable[tuple[str, str]],
    headers: Mapping[str, str],
    payload_hash: str,
) -> tuple[str, str]:
    """(the canonical request, the signed header names). Every header given is signed."""
    lowered = {name.lower(): _header_value(value) for name, value in headers.items()}
    names = sorted(lowered)
    canonical_headers = "".join(f"{name}:{lowered[name]}\n" for name in names)
    signed = ";".join(names)
    text = "\n".join([method, canonical_uri, canonical_query(query), canonical_headers, signed, payload_hash])
    return text, signed


def credential_scope(date: str, region: str, service: str) -> str:
    return f"{date}/{region}/{service}/aws4_request"


def string_to_sign(amz_date: str, scope: str, request: str) -> str:
    return "\n".join([ALGORITHM, amz_date, scope, hashlib.sha256(request.encode("utf-8")).hexdigest()])


def _hmac(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def signing_key(secret_access_key: SecretStr, date: str, region: str, service: str) -> bytes:
    """The derived key: HMAC chain over the date, region, service and `aws4_request`."""
    k_date = _hmac(("AWS4" + secret_access_key.get_secret_value()).encode("utf-8"), date)
    return _hmac(_hmac(_hmac(k_date, region), service), "aws4_request")


def signature(
    secret_access_key: SecretStr,
    *,
    amz_date: str,
    region: str,
    service: str,
    method: str,
    canonical_uri: str,
    query: Iterable[tuple[str, str]],
    headers: Mapping[str, str],
    payload_hash: str,
) -> tuple[str, str]:
    """(the hex signature, the signed header names) of one request."""
    request, signed = canonical_request(method, canonical_uri, query, headers, payload_hash)
    scope = credential_scope(amz_date[:8], region, service)
    key = signing_key(secret_access_key, amz_date[:8], region, service)
    return hmac.new(
        key, string_to_sign(amz_date, scope, request).encode("utf-8"), hashlib.sha256
    ).hexdigest(), signed


def authorization(
    access_key_id: SecretStr,
    secret_access_key: SecretStr,
    *,
    amz_date: str,
    region: str,
    service: str,
    method: str,
    canonical_uri: str,
    query: Iterable[tuple[str, str]],
    headers: Mapping[str, str],
    payload_hash: str,
) -> str:
    """The `Authorization` header value."""
    sig, signed = signature(
        secret_access_key,
        amz_date=amz_date,
        region=region,
        service=service,
        method=method,
        canonical_uri=canonical_uri,
        query=query,
        headers=headers,
        payload_hash=payload_hash,
    )
    scope = credential_scope(amz_date[:8], region, service)
    return (
        f"{ALGORITHM} Credential={access_key_id.get_secret_value()}/{scope}, "
        f"SignedHeaders={signed}, Signature={sig}"
    )


# ============================================================================== credentials


class Credentials:
    """An access key pair (and an optional session token). Every field is a `SecretStr`; the repr masks them
    and the object refuses to be pickled or copied (it is not sent to another process)."""

    __slots__ = ("access_key_id", "secret_access_key", "session_token")

    def __init__(
        self,
        access_key_id: SecretStr | str,
        secret_access_key: SecretStr | str,
        session_token: SecretStr | str | None = None,
    ) -> None:
        akid = access_key_id if isinstance(access_key_id, SecretStr) else SecretStr(access_key_id)
        secret = (
            secret_access_key if isinstance(secret_access_key, SecretStr) else SecretStr(secret_access_key)
        )
        token = session_token if isinstance(session_token, SecretStr | None) else SecretStr(session_token)
        if not akid.get_secret_value() or not secret.get_secret_value():
            raise ValueError("credentials: an empty access key id or secret access key")
        if token is not None and not token.get_secret_value():
            token = None
        self.access_key_id: SecretStr = akid
        self.secret_access_key: SecretStr = secret
        self.session_token: SecretStr | None = token

    def __repr__(self) -> str:
        return "Credentials(access_key_id='**********', secret_access_key='**********')"

    __str__ = __repr__

    def __reduce_ex__(self, protocol: SupportsIndex) -> NoReturn:
        raise TypeError("credentials cannot be serialised; read them at the point of use only")


def secret_credentials(
    provider: SecretProvider,
    *,
    access_key_id: str,
    secret_access_key: str,
    session_token: str | None = None,
    purpose: str = SECRET_PURPOSE,
) -> Callable[[], Credentials]:
    """`credentials()` for `S3ObjectStore`: reads the named secrets from the SecretProvider at every call
    (nothing is cached here). The provider's errors (`NotFound`, `Refused`, `PortTimeout`) pass through."""

    def read() -> Credentials:
        akid = provider.get(access_key_id, purpose=purpose, timeout_s=SECRET_TIMEOUT_S).value
        secret = provider.get(secret_access_key, purpose=purpose, timeout_s=SECRET_TIMEOUT_S).value
        token = (
            provider.get(session_token, purpose=purpose, timeout_s=SECRET_TIMEOUT_S).value
            if session_token is not None
            else None
        )
        return Credentials(akid, secret, token)

    return read


# ============================================================================== settings


class S3CredentialRefs(BaseModel):
    """The names of the secrets (SecretProvider refs), never their values."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    access_key_id: Identifier = "s3.access-key-id"
    secret_access_key: Identifier = "s3.secret-access-key"  # noqa: S105 - a secret's name, not a secret
    session_token: Identifier | None = None


class S3Settings(BaseModel):
    """The `kind: s3` form of the object store settings (`.factory/operator/object_store.yaml`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["factory.object-store/v1"]
    kind: Literal["s3"]
    bucket: str
    prefix: str = ""
    region: str
    endpoint: str | None = None
    addressing: Literal["virtual", "path"] = "virtual"
    credentials: S3CredentialRefs = Field(default_factory=S3CredentialRefs)

    @model_validator(mode="after")
    def _store(self) -> S3Settings:
        if (
            why := store_problem(self.bucket, self.prefix, self.region, self.endpoint, self.addressing)
        ) is not None:
            raise ValueError(why)  # names the field, never its value
        return self


# ============================================================================== transport


@runtime_checkable
class Transport(Protocol):
    """Sends one HTTP request and returns (status, lower-cased headers, body). Raises `TimeoutError` when no
    answer came within `timeout_s`, and another exception when the request failed in transit. It follows no
    redirect and logs nothing."""

    def send(
        self, method: str, url: str, headers: Mapping[str, str], body: bytes, timeout_s: float
    ) -> tuple[int, Mapping[str, str], bytes]: ...


def _is_loopback(host: str) -> bool:
    if host.lower() in _LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def store_problem(
    bucket: object, prefix: object, region: object, endpoint: object, addressing: object
) -> str | None:
    """Why these settings cannot address a bucket (None: they can). The message names the field and the
    rule, never the value given (a value pasted by mistake may be a secret)."""
    if not isinstance(bucket, str) or not _BUCKET.fullmatch(bucket) or ".." in bucket:
        return "bucket: not an S3 bucket name (3-63 lower-case letters, digits, '.' and '-')"
    if not isinstance(region, str) or not _REGION.fullmatch(region):
        return "region: not a region name (lower-case letters, digits and '-')"
    if not isinstance(prefix, str) or (
        prefix and (not _PREFIX.fullmatch(prefix) or len(prefix.encode("utf-8")) > MAX_PREFIX_BYTES)
    ):
        return (
            f"prefix: not a key prefix (lower-case segments of letters, digits, '.', '_' and '-' joined by "
            f"'/', no '/' at either end, at most {MAX_PREFIX_BYTES} bytes)"
        )
    if addressing not in ("virtual", "path"):
        return "addressing: must be 'virtual' or 'path'"
    if endpoint is not None and not isinstance(endpoint, str):
        return "endpoint: not a URL"
    url = endpoint if endpoint is not None else f"https://s3.{region}.amazonaws.com"
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        _ = parts.port
    except ValueError:  # its message may quote the value: not kept
        return "endpoint: not a URL"
    if not host or parts.username is not None or parts.password is not None:
        return "endpoint: a URL with a host and without user information"
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        return "endpoint: a URL without a path, query or fragment"
    if not (parts.scheme == "https" or (parts.scheme == "http" and _is_loopback(host))):
        return "endpoint: https, or http to a loopback host only"
    if addressing == "virtual" and (_is_ip(host) or _is_loopback(host) or host.endswith(".localhost")):
        return (
            "addressing: 'virtual' needs a DNS host name (<bucket>.<host>); use 'path' for an IP or localhost"
        )
    if addressing == "virtual" and "." in bucket and parts.scheme == "https":
        return "addressing: a bucket name with '.' needs 'path' over https (TLS host names)"
    return None


class HttpTransport:
    """The real transport: one `http.client` connection per request, TLS verified by the default context,
    no proxy from the environment, no redirect, a cap on the response size. Plain `http` only to a
    loopback host (a local MinIO). Tested over loopback only, never against a real service.

    One deadline per request (`timeout_s`): the socket's time limit is set to the time that is left before
    the connection, the request, the status line and each chunk of the body, and a watchdog timer shuts the
    socket down at the deadline, so a peer that drips bytes cannot extend it. The name resolution (DNS)
    before the connection is not bounded (the standard library offers no limit for it). The watchdog is one
    timer thread per request, cancelled and joined before `send` returns."""

    def __init__(
        self, *, max_response_bytes: int = MAX_MEMBER_BYTES, context: ssl.SSLContext | None = None
    ) -> None:
        self._max = max_response_bytes
        self._context = context or ssl.create_default_context()

    def __repr__(self) -> str:
        return "HttpTransport()"

    def send(
        self, method: str, url: str, headers: Mapping[str, str], body: bytes, timeout_s: float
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
        elif parts.scheme == "http" and _is_loopback(host):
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
            if held:  # closed already when http.client has read the whole response (Content-Length: 0)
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
            conn.request(
                method, target, body=body if (body or method == "PUT") else None, headers=dict(headers)
            )
            arm()
            response = conn.getresponse()
            length = response.getheader("content-length")
            if length is not None and length.isdigit() and int(length) > self._max:
                raise ValueError("the response is larger than the limit")
            chunks: list[bytes] = []
            size = 0
            while True:
                arm()
                chunk = response.read(1 << 16)
                if not chunk:
                    break
                size += len(chunk)
                if size > self._max:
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


# ============================================================================== member names


def name_problem(rel: object) -> str | None:
    """Why `rel` is not a member name an object can hold (None: it can). The rule of the local store
    (`adapters.local.object_store.name_problem`), restated here so that this module does not import
    `adapters.local` (whose package imports the ledger's executor)."""
    if not isinstance(rel, str) or not rel:
        return "empty or not a string"
    path = PurePosixPath(rel)
    if rel.startswith("/") or path.is_absolute():
        return "absolute"
    if path.as_posix() != rel or not path.parts or any(p in (".", "..") for p in rel.split("/")):
        return "not a relative path in normal form"
    if rel == "OBJECT_MANIFEST.json":
        return "the manifest's own name"
    return None


def names_problem(names: list[str]) -> str | None:
    for rel in names:
        if (why := name_problem(rel)) is not None:
            return f"invalid object member name {rel!r} ({why})"
    every = set(names)
    for rel in names:
        for parent in PurePosixPath(rel).parents:
            if parent.as_posix() in every:
                return f"invalid object member name {parent.as_posix()!r} (a directory of {rel!r})"
    # macOS (APFS) compares names without case and Unicode normalization: two names that differ only so are
    # one file there, and `materialize` would write one over the other
    seen: dict[str, str] = {}
    for rel in names:
        for path in (rel, *(p.as_posix() for p in PurePosixPath(rel).parents if p.as_posix() != ".")):
            other = seen.setdefault(fold_name(path), path)
            if other != path:
                return (
                    f"object member names {other!a} and {path!a} name one file on a file system that ignores "
                    "case and Unicode normalization (macOS)"
                )
    return None


def fold_name(name: str) -> str:
    """A name as a case- and normalization-insensitive file system compares it (NFC, then case folded)."""
    return unicodedata.normalize("NFC", name).casefold()


# ============================================================================== the store


def _check_timeout(op: str, timeout_s: float) -> None:
    if not (isinstance(timeout_s, int | float) and math.isfinite(timeout_s) and timeout_s > 0):
        raise ValueError(f"{op}: timeout_s must be a finite number > 0, got {timeout_s!r}")


def _check_digest(digest: object) -> None:
    if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
        raise Refused(f"not an object digest: {digest!r}")


class _Deadline:
    """One operation's time limit."""

    def __init__(self, op: str, timeout_s: float) -> None:
        self.op = op
        self.timeout_s = timeout_s
        self.end = time.monotonic() + timeout_s

    def remaining(self) -> float:
        left = self.end - time.monotonic()
        if left <= 0:
            raise PortTimeout(
                f"{self.op}: no answer within {self.timeout_s} s; it may still finish (re-send it)"
            )
        return left


def _error_code(body: bytes) -> str:
    found = _ERROR_CODE.search(body[:4096])
    return str(found.group(1).decode("ascii")) if found else ""


def _status_error(what: str, status: int, body: bytes, *, write: bool = False) -> PortError:
    """The port error of an HTTP status. A 404 on a write (or NoSuchBucket on any request) is `Refused`: the
    bucket is missing, a problem of the settings, not an object that is not there."""
    code = _error_code(body)
    text = f"{what}: HTTP {status}" + (f" ({code})" if code else "")
    if 300 <= status < 400:
        return Refused(f"{text}: redirected (a wrong region or endpoint?)")
    if status == 404 and (write or code == "NoSuchBucket"):
        return Refused(f"{text}: the bucket does not exist (the settings?)")
    if status == 404:
        return NotFound(text)
    if status == 501:
        return Unsupported(f"{text}: the store does not offer this request (conditional writes?)")
    if status in (400, 401, 403, 405, 411, 413):
        return Refused(text)
    return PortUnavailable(text)  # 5xx, 429 and anything else: the outcome is unknown


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _parse_list(body: bytes) -> tuple[list[str], str | None]:
    """(the keys, the continuation token or None) of a ListObjectsV2 page (`encoding-type=url`)."""
    if body.startswith((b"\xff\xfe", b"\xfe\xff", b"\x00\x00\xfe\xff")):
        raise ValueError("a list response that is not UTF-8")
    text = body.removeprefix(b"\xef\xbb\xbf").decode("utf-8")  # strict: UnicodeDecodeError is a ValueError
    if "\x00" in text:
        raise ValueError("a list response with a NUL character (UTF-16 without a byte order mark?)")
    if "<!DOCTYPE" in text.upper() or "<!ENTITY" in text.upper():
        raise ValueError("a list response with a document type")
    # parsed from the decoded text (its encoding declaration is ignored), after a document type (entities) was
    # refused above; defusedxml is not a dependency (no new dependency, V07)
    root = ET.fromstring(text)  # noqa: S314
    if _local(root.tag) != "ListBucketResult":
        raise ValueError("not a ListBucketResult")
    keys: list[str] = []
    truncated = False
    token: str | None = None
    for child in root:
        name = _local(child.tag)
        if name == "Contents":
            for leaf in child:
                if _local(leaf.tag) == "Key":
                    keys.append(unquote_plus(leaf.text or ""))
        elif name == "IsTruncated":
            truncated = (child.text or "").strip() == "true"
        elif name == "NextContinuationToken":
            token = child.text or None
    if truncated and not token:
        raise ValueError("a truncated list without a continuation token")
    return keys, token if truncated else None


class S3ObjectStore:
    """The ObjectStore port over one bucket and key prefix of an S3-compatible store."""

    def __init__(
        self,
        *,
        bucket: str,
        prefix: str,
        region: str,
        endpoint: str | None,
        credentials: Callable[[], Credentials],
        transport: Transport | None = None,
        addressing: str = "virtual",
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if (why := store_problem(bucket, prefix, region, endpoint, addressing)) is not None:
            raise ValueError(why)  # names the field, never its value
        parts = urlsplit(endpoint if endpoint is not None else f"https://s3.{region}.amazonaws.com")
        self.bucket = bucket
        self.prefix = prefix
        self.region = region
        self.addressing: Literal["virtual", "path"] = "path" if addressing == "path" else "virtual"
        self.endpoint = f"{parts.scheme}://{parts.netloc.lower()}"
        self._scheme = parts.scheme
        self._netloc = parts.netloc.lower()
        self._credentials = credentials
        self._transport: Transport = transport if transport is not None else HttpTransport()
        self._clock = clock or (lambda: datetime.now(UTC))

    def __repr__(self) -> str:
        return (
            f"S3ObjectStore(bucket={self.bucket!r}, prefix={self.prefix!r}, region={self.region!r}, "
            f"endpoint={self.endpoint!r}, addressing={self.addressing!r})"
        )

    def __reduce_ex__(self, protocol: SupportsIndex) -> NoReturn:
        raise TypeError("an object store with credentials is not passed to another process")

    # ------------------------------------------------------------------ the port

    def put(self, files: Mapping[str, Path], *, meta: Mapping[str, JsonValue], timeout_s: float) -> Digest:
        """Copy `files` ({member name: source file}) into the store and return the object digest."""
        _check_timeout("put", timeout_s)
        deadline = _Deadline("put", timeout_s)
        if not files:
            raise Refused("an object needs at least one file")
        if (why := names_problem(list(files))) is not None:
            raise Refused(why)
        sources = {rel: Path(src) for rel, src in files.items()}
        body_meta = dict(meta)
        problem = None
        try:
            digest_json({"meta": body_meta})
        except (TypeError, ValueError) as exc:
            problem = type(exc).__name__
        if problem is not None:
            raise Refused(f"put: meta has no canonical JSON form ({problem})")
        entries: dict[str, str] = {}
        for rel, src in sorted(sources.items()):
            failure = None
            try:
                if not src.is_file():
                    failure = "the source is not a file"
                elif src.stat().st_size > MAX_MEMBER_BYTES:
                    failure = f"larger than {MAX_MEMBER_BYTES} bytes (no multipart upload)"
                else:
                    entries[rel] = digest_file(src)
            except OSError as exc:
                failure = f"the source cannot be read ({type(exc).__name__})"
            if failure is not None:
                raise Refused(f"object member {rel!r}: {failure}")
        body = {"files": entries, "meta": body_meta}
        digest = digest_json(body)
        base = self._base(digest)
        for rel in entries:
            if len(self._member_key(base, rel).encode("utf-8")) > MAX_KEY_BYTES:
                raise Refused(f"object member {rel!r}: the key would be longer than {MAX_KEY_BYTES} bytes")
        creds = self._creds("put")
        if self._published("put", base, deadline, creds):
            self._verify("put", digest, deadline, creds)  # never repaired: CorruptData leaves it as it is
            return digest
        for rel, src in sorted(sources.items()):
            deadline.remaining()
            failure = None
            data = b""
            try:
                data = src.read_bytes()
            except OSError as exc:
                failure = f"the source cannot be read ({type(exc).__name__})"
            if failure is not None:
                raise Refused(f"object member {rel!r}: {failure}")
            if digest_bytes(data) != entries[rel]:
                raise Refused(
                    f"object member {rel!r}: the source changed while it was put; nothing published"
                )
            key = self._member_key(base, rel)
            status, _, rbody = self._request(
                "put", "PUT", key, deadline, creds, body=data, extra=_IF_NONE_MATCH
            )
            del data
            if status in (412, 409):  # the key exists (an earlier put, or a concurrent one): check its bytes
                self._check_member("put", digest, rel, entries[rel], deadline, creds)
            elif not 200 <= status < 300:
                raise _status_error(f"put {rel}", status, rbody, write=True)
        status, _, rbody = self._request(
            "put",
            "PUT",
            f"{base}/{MANIFEST_KEY}",
            deadline,
            creds,
            body=canonical_bytes(body),
            extra=_IF_NONE_MATCH,
        )
        if status in (412, 409):  # published meanwhile by another writer: it must verify
            self._verify("put", digest, deadline, creds)
        elif not 200 <= status < 300:
            raise _status_error("put (manifest)", status, rbody, write=True)
        return digest

    def exists(self, digest: Digest, *, timeout_s: float) -> bool:
        """Whether an object with this digest is published (its manifest exists; no bytes are checked)."""
        _check_timeout("exists", timeout_s)
        _check_digest(digest)
        deadline = _Deadline("exists", timeout_s)
        return self._published("exists", self._base(digest), deadline, self._creds("exists"))

    def verify(self, digest: Digest, *, timeout_s: float) -> ObjectManifest:
        """Download and re-hash every member and return the manifest, or raise `CorruptData`."""
        _check_timeout("verify", timeout_s)
        _check_digest(digest)
        deadline = _Deadline("verify", timeout_s)
        return self._verify("verify", digest, deadline, self._creds("verify"))

    def materialize(self, digest: Digest, dest: Path, *, timeout_s: float) -> ObjectManifest:
        """Write the verified members under the new directory `dest` (which must not exist). Nothing is
        created on disk before the manifest and the listing of the members have been checked, and every
        directory this call created is removed again when it fails."""
        _check_timeout("materialize", timeout_s)
        _check_digest(digest)
        deadline = _Deadline("materialize", timeout_s)
        dest = Path(dest)
        if dest.exists() or dest.is_symlink():
            raise Refused(f"materialize: {dest} exists")
        creds = self._creds("materialize")
        tmp = dest.parent / f".{dest.name}.tmp-{uuid.uuid4().hex}"
        created: list[Path] = []  # the ancestors of `dest` made here (removed on failure)
        inside: list[Path] = []

        def prepare() -> None:
            missing = []
            for parent in (dest.parent, *dest.parent.parents):
                if parent.exists() or parent.is_symlink():
                    break
                missing.append(parent)
            for parent in reversed(missing):
                parent.mkdir()
                created.append(parent)
            tmp.mkdir()
            inside.append(tmp.resolve())

        def write(rel: str, data: bytes, want: str) -> None:
            out = tmp / rel
            if not out.resolve().is_relative_to(inside[0]):  # names were checked; this is the backstop
                raise CorruptData(f"object {digest}: member {rel!r} leaves the destination")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            if digest_file(out) != want:
                raise CorruptData(f"object {digest}: {rel} changed after it was verified")

        problem = None
        manifest: ObjectManifest | None = None
        done = False
        try:
            manifest = self._verify("materialize", digest, deadline, creds, sink=write, prepare=prepare)
            # every member again, from the directory as a whole: a later write may have landed on an
            # earlier member (a file system that folds names); the directory holds the members and no more
            self._check_tree(digest, tmp, manifest.files)
            deadline.remaining()  # past the limit the caller is told PortTimeout: publish nothing
            if dest.exists() or dest.is_symlink():
                raise Refused(f"materialize: {dest} exists")
            os.rename(tmp, dest)
            done = True
        except OSError as exc:
            problem = type(exc).__name__
        finally:
            if not done:
                shutil.rmtree(tmp, ignore_errors=True)
                for parent in reversed(created):
                    with contextlib.suppress(OSError):
                        parent.rmdir()
        if problem is not None or manifest is None:
            raise PortUnavailable(f"materialize: {problem}")
        return manifest

    @staticmethod
    def _check_tree(digest: str, root: Path, files: Mapping[str, str]) -> None:
        """`root` holds exactly the members (regular files, no link) and each hashes to its digest."""
        found: set[str] = set()
        for top, dirs, names in os.walk(root):
            for name in [*dirs, *names]:
                path = Path(top) / name
                if path.is_symlink():
                    raise CorruptData(f"object {digest}: a link in the destination")
                if path.is_file():
                    found.add(path.relative_to(root).as_posix())
        if found != set(files):
            raise CorruptData(f"object {digest}: the destination does not hold exactly the members")
        for rel, want in files.items():
            if digest_file(root / rel) != want:
                raise CorruptData(f"object {digest}: {rel} does not match its digest after it was written")

    # ------------------------------------------------------------------ keys and requests

    def _base(self, digest: str) -> str:
        hexd = digest.removeprefix("sha256:")
        return f"{self.prefix}/sha256/{hexd}" if self.prefix else f"sha256/{hexd}"

    @staticmethod
    def _member_key(base: str, rel: str) -> str:
        return f"{base}/{FILES_DIR}/{rel}"

    def _target(self, key: str) -> tuple[str, str]:
        """(the host, the canonical URI) of a key; the empty key is the bucket (for a list)."""
        encoded = uri_encode(key, keep_slash=True)
        if self.addressing == "path":
            return self._netloc, f"/{self.bucket}/{encoded}" if key else f"/{self.bucket}"
        return f"{self.bucket}.{self._netloc}", f"/{encoded}"

    def _creds(self, op: str) -> Credentials:
        failure: PortError | None = None
        creds: object = None
        try:
            creds = self._credentials()
        except OutcomeUnknown as exc:
            failure = type(exc)(f"{op}: the credentials did not arrive ({type(exc).__name__})")
        except PortError as exc:
            failure = Refused(f"{op}: no credentials ({type(exc).__name__})")
        except Exception as exc:  # noqa: BLE001 - a provider's own error: named, never quoted
            failure = Refused(f"{op}: no credentials ({type(exc).__name__})")
        if failure is not None:
            raise failure
        if not isinstance(creds, Credentials):
            raise Refused(f"{op}: the credentials provider returned no Credentials")
        return creds

    def _request(
        self,
        op: str,
        method: str,
        key: str,
        deadline: _Deadline,
        creds: Credentials,
        *,
        body: bytes = b"",
        query: tuple[tuple[str, str], ...] = (),
        extra: Mapping[str, str] | None = None,
    ) -> tuple[int, Mapping[str, str], bytes]:
        remaining = deadline.remaining()
        host, path = self._target(key)
        payload_hash = hashlib.sha256(body).hexdigest()
        headers = {
            "host": host,
            "x-amz-content-sha256": payload_hash,
            "x-amz-date": self._clock().astimezone(UTC).strftime("%Y%m%dT%H%M%SZ"),
        }
        if creds.session_token is not None:
            headers["x-amz-security-token"] = creds.session_token.get_secret_value()
        headers.update(extra or {})
        headers["authorization"] = authorization(
            creds.access_key_id,
            creds.secret_access_key,
            amz_date=headers["x-amz-date"],
            region=self.region,
            service="s3",
            method=method,
            canonical_uri=path,
            query=query,
            headers=headers,
            payload_hash=payload_hash,
        )
        url = f"{self._scheme}://{host}{path}" + (f"?{canonical_query(query)}" if query else "")
        failure: str | None = None
        status: object = None
        rheaders: Mapping[str, str] = dict[str, str]()
        rbody: object = None
        try:
            status, rheaders, rbody = self._transport.send(method, url, headers, body, remaining)
        except TimeoutError:
            failure = "timeout"
        except Exception as exc:  # noqa: BLE001 - converted below; never chained (it may quote the request)
            failure = type(exc).__name__
        finally:
            headers.clear()
        # raised outside the handler, so no transport exception is chained to the port's exception
        if failure == "timeout":
            raise PortTimeout(f"{op}: no answer within the time limit; it may still finish (re-send it)")
        if failure is not None:
            raise PortUnavailable(f"{op}: the request failed in transit ({failure})")
        if not isinstance(status, int) or not isinstance(rbody, bytes):
            raise PortUnavailable(f"{op}: the transport returned no HTTP response")
        return status, rheaders, rbody

    def _published(self, op: str, base: str, deadline: _Deadline, creds: Credentials) -> bool:
        """Whether the manifest exists. A GET, not a HEAD: the error body of a 404 tells a missing key
        (NoSuchKey: False) from a missing bucket (NoSuchBucket: `Refused`)."""
        status, _, rbody = self._request(op, "GET", f"{base}/{MANIFEST_KEY}", deadline, creds)
        if 200 <= status < 300:
            return True
        if status == 404 and _error_code(rbody) != "NoSuchBucket":
            return False
        raise _status_error(f"{op} (manifest)", status, rbody)

    def _check_member(
        self, op: str, digest: str, rel: str, want: str, deadline: _Deadline, creds: Credentials
    ) -> None:
        """A member key that already exists must hold the bytes its name in the manifest says."""
        status, _, data = self._request(op, "GET", self._member_key(self._base(digest), rel), deadline, creds)
        if status == 404:  # it existed a moment ago (409 or 412): the store changes under us
            raise PortUnavailable(f"{op}: object {digest}: member {rel} vanished")
        if not 200 <= status < 300:
            raise _status_error(f"{op} {rel}", status, data)
        if digest_bytes(data) != want:
            raise CorruptData(f"object {digest}: an existing {rel} does not match its digest (left as it is)")

    def _manifest(self, op: str, digest: str, deadline: _Deadline, creds: Credentials) -> dict[str, Any]:
        """The manifest at the address, checked before any member is read: it hashes to the address and names
        its members in the form `put` accepts (a forged name would make `materialize` leave `dest`)."""
        status, _, raw = self._request(op, "GET", f"{self._base(digest)}/{MANIFEST_KEY}", deadline, creds)
        if status == 404 and _error_code(raw) != "NoSuchBucket":
            raise NotFound(f"object {digest} not found (no manifest at its address)")
        if not 200 <= status < 300:
            raise _status_error(f"{op} (manifest)", status, raw)
        problem = None
        body: Any = None
        try:
            body = json.loads(raw.decode("utf-8"))
        except ValueError as exc:  # its `doc` holds the manifest: not kept as the context
            problem = type(exc).__name__
        if problem is not None:
            raise CorruptData(f"object {digest}: unreadable manifest ({problem})")
        if not (
            isinstance(body, dict)
            and set(body) == {"files", "meta"}
            and isinstance(body["files"], dict)
            and isinstance(body["meta"], dict)
        ):
            raise CorruptData(f"object {digest}: the manifest is not a {{files, meta}} document")
        if not body["files"]:
            raise CorruptData(f"object {digest}: the manifest names no member")
        if (why := names_problem(list(body["files"]))) is not None:
            raise CorruptData(f"object {digest}: {why}")
        if not all(is_digest(v) for v in body["files"].values()):
            raise CorruptData(f"object {digest}: a member digest is not sha256:<hex>")
        matches = False
        try:
            matches = digest_json(body) == digest
        except (TypeError, ValueError) as exc:
            problem = type(exc).__name__
        if problem is not None:
            raise CorruptData(f"object {digest}: malformed manifest ({problem})")
        if not matches:
            raise CorruptData(f"object {digest}: manifest does not match its digest")
        return body

    def _list(self, op: str, prefix: str, deadline: _Deadline, creds: Credentials, limit: int) -> set[str]:
        keys: set[str] = set()
        token: str | None = None
        while True:
            query: tuple[tuple[str, str], ...] = (
                ("encoding-type", "url"),
                ("list-type", "2"),
                ("prefix", prefix),
            )
            if token is not None:
                query += (("continuation-token", token),)
            status, _, raw = self._request(op, "GET", "", deadline, creds, query=query)
            if not 200 <= status < 300:
                raise _status_error(f"{op} (list)", status, raw)
            problem = None
            page: list[str] = []
            try:
                page, token = _parse_list(raw)
            except (ValueError, ET.ParseError) as exc:
                problem = type(exc).__name__
            if problem is not None:
                raise PortUnavailable(f"{op}: unreadable list response ({problem})")
            if any(not k.startswith(prefix) for k in page):
                raise PortUnavailable(f"{op}: the list response names keys outside {prefix}")
            keys.update(page)
            if len(keys) > limit:
                raise CorruptData(f"{op}: more keys under {prefix} than the manifest names")
            if token is None:
                return keys

    def _verify(
        self,
        op: str,
        digest: str,
        deadline: _Deadline,
        creds: Credentials,
        *,
        sink: Callable[[str, bytes, str], None] | None = None,
        prepare: Callable[[], None] | None = None,
    ) -> ObjectManifest:
        """Check the manifest and the listing, then (after `prepare`) download and re-hash every member and
        pass it to `sink`."""
        body = self._manifest(op, digest, deadline, creds)
        base = self._base(digest)
        files: dict[str, str] = body["files"]
        expected = {self._member_key(base, rel): rel for rel in files}
        listed = self._list(op, f"{base}/{FILES_DIR}/", deadline, creds, limit=len(files) + 1000)
        if extra := sorted(listed - set(expected)):
            names = [k.removeprefix(f"{base}/{FILES_DIR}/") for k in extra[:5]]
            raise CorruptData(f"object {digest}: unexpected files {names}")
        if missing := sorted(set(expected) - listed):
            raise CorruptData(f"object {digest}: missing members {[expected[k] for k in missing[:5]]}")
        if prepare is not None:
            prepare()
        for key, rel in sorted(expected.items()):
            status, _, data = self._request(op, "GET", key, deadline, creds)
            if status == 404:
                raise CorruptData(f"object {digest}: member {rel} is missing")
            if not 200 <= status < 300:
                raise _status_error(f"{op} {rel}", status, data)
            if digest_bytes(data) != files[rel]:
                raise CorruptData(f"object {digest}: {rel} digest mismatch")
            if sink is not None:
                sink(rel, data, files[rel])
            del data
        problem = None
        try:
            return ObjectManifest.model_validate({"digest": digest, "files": files, "meta": body["meta"]})
        except ValueError as exc:  # a member digest that is not sha256:<hex>, or meta that is not JSON
            problem = type(exc).__name__
        raise CorruptData(f"object {digest}: malformed manifest ({problem})")
