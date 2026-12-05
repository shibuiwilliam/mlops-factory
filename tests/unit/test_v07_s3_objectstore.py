"""V07: the S3-compatible ObjectStore (`adapters.s3.object_store`) over an in-memory S3 (no network).

`FakeS3` is a `Transport`: one bucket kept in memory, addressed path-style or virtual-host, that checks every
request's SigV4 `Authorization` (format, scope, signed headers, payload hash, and the signature recomputed
with the module's own functions; the published AWS vector checks those functions independently), honours
`If-None-Match: *` (HTTP 412 on an existing key), lists keys with ListObjectsV2 (small pages, so the adapter
pages), echoes the access key id and the string to sign in a `SignatureDoesNotMatch` body as S3 does, and
plays the conformance kit's transport faults (stall, late answer, lost answer).

- V07-S1: the ObjectStore conformance suite (`testing.kits.ports.conformance`) passes on the S3 store, both
  addressing styles; mutated stores fail it; bytes fetched are re-hashed and corrupt bytes are refused.
- V07-S2: credentials never appear in a repr, an exception, a log record or the environment; no child
  process is started; the module imports no ledger, budget, permit or acceptance code.
- V07-S3: the composition root selects the S3 store by the operator's settings (default unchanged), reads the
  credentials through the SecretProvider, and a put -> exists -> verify -> materialize round trip works.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import logging
import os
import pickle
import re
import socket
import stat
import subprocess
import sys
import threading
import time
import traceback
import unicodedata
import uuid
from collections.abc import Callable, Iterator, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qsl, quote_plus, unquote, urlsplit

import pytest
import yaml
from pydantic import SecretStr

import mlops_factory.adapters.s3.object_store as s3
from mlops_factory import composition
from mlops_factory.adapters.local import LocalObjectStore, LocalSecretProvider
from mlops_factory.canonical import digest_bytes, digest_json
from mlops_factory.paths import FactoryPaths
from mlops_factory.ports import ObjectStore
from mlops_factory.ports.common import Promise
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
from mlops_factory.testing.kits.ports.conformance import (
    LONG_S,
    OBJECT,
    OBJECT_META,
    SUITES,
    NotApplicable,
    ObjectStoreHarness,
    object_digest,
    run_check,
    run_suite,
)

# ============================================================================== the modules under test

ADAPTER = "mlops_factory.adapters.s3.object_store"

S3ObjectStore = s3.S3ObjectStore
Credentials = s3.Credentials

REGION = "us-east-1"
BUCKET = "factory-bucket"
PREFIX = "factory/objects"
AKID = "AKIDV07EXAMPLEKEYID"
SECRET = "v07+Very/Secret-Access-KEY-value"
TOKEN = "v07-session-token-VALUE"
SECRETS = (AKID, SECRET, TOKEN)
HOLD_S = 1.5  # how long a stalled request waits when the adapter gives it no limit (> TIMEOUT_BOUND_S)
_AUTH = re.compile(
    r"^AWS4-HMAC-SHA256 Credential=(?P<akid>[^/,\s]+)/(?P<date>\d{8})/(?P<region>[a-z0-9-]+)"
    r"/s3/aws4_request, "
    r"SignedHeaders=(?P<signed>[a-z0-9;-]+), Signature=(?P<sig>[0-9a-f]{64})$"
)


def creds(akid: str = AKID, secret: str = SECRET, token: str | None = TOKEN) -> Credentials:
    return Credentials(akid, secret, token)


# ============================================================================== the in-memory S3


class FakeS3:
    """One bucket in memory behind the `Transport` protocol."""

    def __init__(
        self,
        *,
        endpoint: str,
        addressing: str,
        akid: str = AKID,
        secret: str = SECRET,
        page_size: int = 2,
    ) -> None:
        parts = urlsplit(endpoint)
        self.scheme = parts.scheme
        self.netloc = parts.netloc
        self.addressing = addressing
        self.akid = akid
        self.secret = SecretStr(secret)
        self.page_size = page_size
        self.objects: dict[str, bytes] = {}
        self.requests: list[tuple[str, str]] = []  # (method, key or "?list")
        self.bad_signatures = 0
        self._faults: list[tuple[str, Callable[[str, str], bool]]] = []
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        return "FakeS3()"

    # ------------------------------------------------------------------ faults

    def arm(self, fault: str, match: Callable[[str, str], bool]) -> None:
        with self._lock:
            self._faults.append((fault, match))

    def _take(self, method: str, key: str) -> str | None:
        with self._lock:
            for i, (fault, match) in enumerate(self._faults):
                if match(method, key):
                    del self._faults[i]
                    return fault
        return None

    # ------------------------------------------------------------------ the protocol

    def _key(self, url: str) -> tuple[str, str, list[tuple[str, str]]]:
        """(the canonical URI, the key, the query) of a request URL in this bucket's addressing."""
        parts = urlsplit(url)
        assert parts.scheme == self.scheme, url
        if self.addressing == "path":
            assert parts.netloc == self.netloc, url
            assert parts.path == f"/{BUCKET}" or parts.path.startswith(f"/{BUCKET}/"), url
            key = unquote(parts.path[len(f"/{BUCKET}/") :]) if parts.path != f"/{BUCKET}" else ""
        else:
            assert parts.netloc == f"{BUCKET}.{self.netloc}", url
            key = unquote(parts.path[1:])
        return parts.path, key, parse_qsl(parts.query, keep_blank_values=True)

    def _authorized(
        self, method: str, path: str, query: list[tuple[str, str]], headers: Mapping[str, str], body: bytes
    ) -> bool:
        found = _AUTH.fullmatch(headers.get("authorization", ""))
        if found is None or found["akid"] != self.akid or found["region"] != REGION:
            return False
        amz_date = headers.get("x-amz-date", "")
        if not re.fullmatch(r"\d{8}T\d{6}Z", amz_date) or found["date"] != amz_date[:8]:
            return False
        if headers.get("x-amz-content-sha256") != hashlib.sha256(body).hexdigest():
            return False
        signed = found["signed"].split(";")
        unsigned = {k for k in headers if k != "authorization"} - set(signed)
        if unsigned or not {"host", "x-amz-date", "x-amz-content-sha256"} <= set(signed):
            return False
        want, _ = s3.signature(
            self.secret,
            amz_date=amz_date,
            region=REGION,
            service="s3",
            method=method,
            canonical_uri=path,
            query=query,
            headers={k: headers[k] for k in signed},
            payload_hash=headers["x-amz-content-sha256"],
        )
        return bool(want == found["sig"])

    def send(
        self, method: str, url: str, headers: Mapping[str, str], body: bytes, timeout_s: float
    ) -> tuple[int, Mapping[str, str], bytes]:
        assert timeout_s > 0
        path, key, query = self._key(url)
        self.requests.append((method, key if not query else "?list"))
        fault = self._take(method, key)
        if fault == "stall":  # no answer, nothing applied
            time.sleep(min(timeout_s, HOLD_S))
            raise TimeoutError("stalled")
        if not self._authorized(method, path, query, headers, body):
            self.bad_signatures += 1
            return 403, {}, self._signature_error(headers)
        status, rheaders, rbody = self._serve(method, key, dict(query), headers, body)
        if fault == "late":  # applied, then the answer comes too late
            time.sleep(min(timeout_s, HOLD_S))
            raise TimeoutError("late")
        if fault == "lose":  # applied, then the connection breaks
            raise ConnectionResetError("lost")
        return status, rheaders, rbody

    def _signature_error(self, headers: Mapping[str, str]) -> bytes:
        found = _AUTH.fullmatch(headers.get("authorization", ""))
        akid = found["akid"] if found else ""
        return (
            "<?xml version='1.0' encoding='UTF-8'?><Error><Code>SignatureDoesNotMatch</Code>"
            f"<AWSAccessKeyId>{akid}</AWSAccessKeyId><StringToSign>AWS4-HMAC-SHA256 "
            f"{headers.get('x-amz-date', '')}</StringToSign><SignatureProvided>"
            f"{headers.get('authorization', '')}</SignatureProvided></Error>"
        ).encode()

    def _serve(
        self, method: str, key: str, query: dict[str, str], headers: Mapping[str, str], body: bytes
    ) -> tuple[int, Mapping[str, str], bytes]:
        with self._lock:
            if method == "GET" and key == "" and query.get("list-type") == "2":
                return self._list(query)
            if method == "HEAD":
                return (200, {}, b"") if key in self.objects else (404, {}, b"")
            if method == "GET":
                if key not in self.objects:
                    return 404, {}, b"<Error><Code>NoSuchKey</Code></Error>"
                return 200, {}, self.objects[key]
            if method == "PUT":
                if headers.get("if-none-match") == "*" and key in self.objects:
                    return 412, {}, b"<Error><Code>PreconditionFailed</Code></Error>"
                self.objects[key] = bytes(body)
                return 200, {}, b""
        return 405, {}, b"<Error><Code>MethodNotAllowed</Code></Error>"

    def _list(self, query: dict[str, str]) -> tuple[int, Mapping[str, str], bytes]:
        assert query.get("encoding-type") == "url"
        prefix = query.get("prefix", "")
        keys = sorted(k for k in self.objects if k.startswith(prefix))
        start = int(query.get("continuation-token", "0") or 0)
        page = keys[start : start + self.page_size]
        more = start + self.page_size < len(keys)
        contents = "".join(f"<Contents><Key>{quote_plus(k, safe='/')}</Key></Contents>" for k in page)
        tail = f"<NextContinuationToken>{start + self.page_size}</NextContinuationToken>" if more else ""
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
            f"<Name>{BUCKET}</Name><KeyCount>{len(page)}</KeyCount>"
            f"<IsTruncated>{'true' if more else 'false'}</IsTruncated>{contents}{tail}</ListBucketResult>"
        )
        return 200, {}, xml.encode()

    # ------------------------------------------------------------------ inspection

    def manifests(self) -> int:
        return sum(1 for k in self.objects if k.endswith("/" + s3.MANIFEST_KEY))


ENDPOINTS = {"path": "http://127.0.0.1:9000", "virtual": "https://s3.us-east-1.amazonaws.com"}


def make_store(fake: FakeS3, *, adapter: type[Any] | None = None, **kw: Any) -> Any:
    cls = adapter or S3ObjectStore
    return cls(
        bucket=BUCKET,
        prefix=kw.pop("prefix", PREFIX),
        region=REGION,
        endpoint=ENDPOINTS[fake.addressing],
        addressing=fake.addressing,
        credentials=kw.pop("credentials", creds),
        transport=kw.pop("transport", fake),
        **kw,
    )


def _is_manifest_put(method: str, key: str) -> bool:
    return method == "PUT" and key.endswith("/" + s3.MANIFEST_KEY)


class S3H:
    """The conformance harness: faults are injected into the transport (the publication request of a put is
    the one a late or lost answer hits), effects are published manifests, `restart` builds a new adapter
    over the same bucket."""

    def __init__(self, fake: FakeS3, *, adapter: type[Any] | None = None) -> None:
        self.fake = fake
        self._adapter = adapter
        self._port = make_store(fake, adapter=adapter)

    @property
    def port(self) -> ObjectStore:
        return cast(ObjectStore, self._port)

    def stall_next(self, op: str) -> None:
        self.fake.arm("stall", lambda method, key: True)

    def late_next(self, op: str) -> None:
        self.fake.arm("late", _is_manifest_put if op == "put" else (lambda method, key: True))

    def lose_next(self, op: str) -> None:
        self.fake.arm("lose", _is_manifest_put if op == "put" else (lambda method, key: True))

    def restart(self) -> None:
        self._port = make_store(self.fake, adapter=self._adapter)

    def effects(self, kind: str) -> int:
        return self.fake.manifests() if kind == "object" else 0

    def corrupt(self, digest: str) -> None:
        base = f"{PREFIX}/sha256/{digest.removeprefix('sha256:')}/{s3.FILES_DIR}/"
        first = sorted(k for k in self.fake.objects if k.startswith(base))[0]
        self.fake.objects[first] += b"\x00"


_TYPED: type[ObjectStoreHarness] = S3H  # checked by the type checkers: a harness of the ObjectStore suite


def _checks() -> Iterator[tuple[str, str]]:
    for addressing in ("path", "virtual"):
        yield addressing, "basics"
        for promise, check in SUITES["ObjectStore"].promises.items():
            if not isinstance(check, NotApplicable):
                yield addressing, promise


def _write(base: Path, contents: Mapping[str, bytes]) -> dict[str, Path]:
    out = {}
    for rel, data in contents.items():
        p = base / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        out[rel] = p
    return out


# ============================================================================== SigV4: the published vector


def test_v07_s1_sigv4_reproduces_the_published_aws_example() -> None:
    """AWS Signature Version 4 example: GET https://iam.amazonaws.com/?Action=ListUsers&Version=2010-05-08."""
    secret = SecretStr("wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY")
    headers = {
        "content-type": "application/x-www-form-urlencoded; charset=utf-8",
        "host": "iam.amazonaws.com",
        "x-amz-date": "20150830T123600Z",
    }
    query = [("Action", "ListUsers"), ("Version", "2010-05-08")]
    sig, signed = s3.signature(
        secret,
        amz_date="20150830T123600Z",
        region="us-east-1",
        service="iam",
        method="GET",
        canonical_uri="/",
        query=query,
        headers=headers,
        payload_hash=s3.EMPTY_SHA256,
    )
    assert signed == "content-type;host;x-amz-date"
    assert sig == "5d672d79c15b13162d9279b0855cfba6789a8edb4c82c400e06b5924a6f2b5d7"
    request, _ = s3.canonical_request("GET", "/", query, headers, s3.EMPTY_SHA256)
    assert request.splitlines()[:3] == ["GET", "/", "Action=ListUsers&Version=2010-05-08"]
    header = s3.authorization(
        SecretStr("AKIDEXAMPLE"),
        secret,
        amz_date="20150830T123600Z",
        region="us-east-1",
        service="iam",
        method="GET",
        canonical_uri="/",
        query=query,
        headers=headers,
        payload_hash=s3.EMPTY_SHA256,
    )
    assert header == (
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/iam/aws4_request, "
        "SignedHeaders=content-type;host;x-amz-date, "
        "Signature=5d672d79c15b13162d9279b0855cfba6789a8edb4c82c400e06b5924a6f2b5d7"
    )


def test_v07_s1_uri_encoding_keeps_slashes_in_keys_and_encodes_the_rest() -> None:
    assert s3.uri_encode("a b/ü~-_.", keep_slash=True) == "a%20b/%C3%BC~-_."
    assert s3.uri_encode("a/b", keep_slash=False) == "a%2Fb"
    assert s3.canonical_query([("prefix", "p/q r"), ("list-type", "2")]) == "list-type=2&prefix=p%2Fq%20r"


# ============================================================================== V07-S1: conformance


@pytest.mark.parametrize(("addressing", "check"), list(_checks()))
def test_v07_s1_the_s3_store_passes_each_check_of_the_objectstore_suite(
    addressing: str, check: str, tmp_path: Path
) -> None:
    suite = SUITES["ObjectStore"]
    fn = suite.basics if check == "basics" else suite.promises[cast(Promise, check)]
    assert not isinstance(fn, NotApplicable)
    fake = FakeS3(endpoint=ENDPOINTS[addressing], addressing=addressing)
    run_check(fn, S3H(fake), tmp_path)
    assert fake.bad_signatures == 0, "every request carried a valid SigV4 signature"


def test_v07_s1_run_suite_reports_no_failure_and_no_unsupported_capability(tmp_path: Path) -> None:
    def make() -> S3H:
        return S3H(FakeS3(endpoint=ENDPOINTS["path"], addressing="path"))

    report = run_suite(SUITES["ObjectStore"], make, tmp_path)
    assert (report.failures, report.unsupported) == ([], [])


class _TrustingStore(S3ObjectStore):  # type: ignore[misc, valid-type]
    """Mutation: verify trusts the manifest and never downloads or re-hashes a member."""

    def verify(self, digest: str, *, timeout_s: float) -> ObjectManifest:
        deadline = s3._Deadline("verify", timeout_s)
        body = self._manifest("verify", digest, deadline, self._creds("verify"))
        return ObjectManifest(digest=digest, files=body["files"], meta=body["meta"])


class _NoDeadline:
    """Mutation (patched into the module): the adapter gives each request a long limit, not what is left."""

    def __init__(self, op: str, timeout_s: float) -> None:
        self.op = op

    def remaining(self) -> float:
        return 60.0


class _OverwritingStore(S3ObjectStore):  # type: ignore[misc, valid-type]
    """Mutation (with unconditional writes patched in): put never asks whether the object is published."""

    def _published(self, op: str, base: str, deadline: Any, creds: Any) -> bool:
        if op == "put":
            return False
        return bool(super()._published(op, base, deadline, creds))


@pytest.mark.parametrize(
    ("check", "mutation", "expected"),
    [
        ("corrupt", "trusting", "verify of corrupt bytes: returned"),
        ("timeout", "no_deadline", "stalled put: timed out after"),
        ("corrupt", "overwriting", "put over a corrupt object: returned"),
    ],
)
def test_v07_s1_the_checks_reach_the_s3_store_and_catch_a_broken_one(
    check: str, mutation: str, expected: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter: type[Any] | None = None
    if mutation == "trusting":
        adapter = _TrustingStore
    elif mutation == "no_deadline":
        monkeypatch.setattr(s3, "_Deadline", _NoDeadline)
    else:
        adapter = _OverwritingStore
        monkeypatch.setattr(s3, "_IF_NONE_MATCH", {})
    fn = SUITES["ObjectStore"].promises[cast(Promise, check)]
    assert not isinstance(fn, NotApplicable)
    harness = S3H(FakeS3(endpoint=ENDPOINTS["path"], addressing="path"), adapter=adapter)
    with pytest.raises(AssertionError, match=expected):
        run_check(fn, harness, tmp_path)


# ============================================================================== V07-S1: bytes are re-verified


class _Flipping:
    """A transport that corrupts the body of every member it downloads (the store itself holds good bytes)."""

    def __init__(self, inner: FakeS3) -> None:
        self.inner = inner

    def send(
        self, method: str, url: str, headers: Mapping[str, str], body: bytes, timeout_s: float
    ) -> tuple[int, Mapping[str, str], bytes]:
        status, rheaders, rbody = self.inner.send(method, url, headers, body, timeout_s)
        if method == "GET" and f"/{s3.FILES_DIR}/" in url and status == 200:
            rbody = bytes([rbody[0] ^ 0xFF]) + rbody[1:]
        return status, rheaders, rbody


@pytest.fixture
def fake() -> FakeS3:
    return FakeS3(endpoint=ENDPOINTS["path"], addressing="path")


def _put(store: Any, tmp_path: Path, contents: Mapping[str, bytes] = OBJECT) -> str:
    return str(store.put(_write(tmp_path / "src", contents), meta=OBJECT_META, timeout_s=LONG_S))


def _leftovers(parent: Path) -> list[str]:
    return sorted(p.name for p in parent.iterdir()) if parent.exists() else []


def test_v07_s1_bytes_corrupted_in_transit_are_refused_and_nothing_is_written(
    fake: FakeS3, tmp_path: Path
) -> None:
    digest = _put(make_store(fake), tmp_path)
    reader = make_store(fake, transport=_Flipping(fake))
    with pytest.raises(CorruptData, match="digest mismatch"):
        reader.verify(digest, timeout_s=LONG_S)
    out = tmp_path / "out" / "obj"
    with pytest.raises(CorruptData):
        reader.materialize(digest, out, timeout_s=LONG_S)
    assert not out.exists() and _leftovers(out.parent) == [], "materialize left something behind"
    assert make_store(fake).verify(digest, timeout_s=LONG_S).digest == digest, "the stored bytes are good"


def test_v07_s1_a_missing_member_an_extra_key_and_a_bad_manifest_are_corrupt(
    fake: FakeS3, tmp_path: Path
) -> None:
    store = make_store(fake)
    digest = _put(store, tmp_path)
    base = f"{PREFIX}/sha256/{digest.removeprefix('sha256:')}"
    extra = f"{base}/files/unexpected.bin"
    fake.objects[extra] = b"x"
    with pytest.raises(CorruptData, match="unexpected files"):
        store.verify(digest, timeout_s=LONG_S)
    del fake.objects[extra]
    member = f"{base}/files/a.txt"
    held = fake.objects.pop(member)
    with pytest.raises(CorruptData, match="missing"):
        store.verify(digest, timeout_s=LONG_S)
    with pytest.raises(CorruptData):
        store.materialize(digest, tmp_path / "out", timeout_s=LONG_S)
    assert not (tmp_path / "out").exists()
    fake.objects[member] = held
    manifest = f"{base}/{s3.MANIFEST_KEY}"
    good = fake.objects[manifest]
    fake.objects[manifest] = good.replace(b'"n":2', b'"n":3')
    with pytest.raises(CorruptData, match="does not match its digest"):
        store.verify(digest, timeout_s=LONG_S)
    fake.objects[manifest] = b"{not json"
    with pytest.raises(CorruptData, match="unreadable manifest"):
        store.verify(digest, timeout_s=LONG_S)
    fake.objects[manifest] = good
    assert store.verify(digest, timeout_s=LONG_S).files == {k: digest_bytes(v) for k, v in OBJECT.items()}


def test_v07_s1_a_forged_manifest_cannot_make_materialize_leave_dest(fake: FakeS3, tmp_path: Path) -> None:
    body = {"files": {"../escape.txt": digest_bytes(b"evil")}, "meta": {}}
    digest = digest_json(body)
    base = f"{PREFIX}/sha256/{digest.removeprefix('sha256:')}"
    fake.objects[f"{base}/{s3.MANIFEST_KEY}"] = json.dumps(body).encode()
    fake.objects[f"{PREFIX}/sha256/{digest.removeprefix('sha256:')}/escape.txt"] = b"evil"
    store = make_store(fake)
    dest = tmp_path / "deep" / "out"
    with pytest.raises(CorruptData, match="invalid object member name"):
        store.materialize(digest, dest, timeout_s=LONG_S)
    assert not (tmp_path / "deep" / "escape.txt").exists() and not dest.exists()
    assert not any(p.name == "escape.txt" for p in tmp_path.rglob("*"))


def test_v07_s1_members_without_a_manifest_are_no_object_and_a_corrupt_leftover_is_never_repaired(
    fake: FakeS3, tmp_path: Path
) -> None:
    store = make_store(fake)
    expected = object_digest(OBJECT, OBJECT_META)
    base = f"{PREFIX}/sha256/{expected.removeprefix('sha256:')}"
    fake.objects[f"{base}/files/a.txt"] = b"alpha"  # an interrupted put of the same content: good bytes
    assert not store.exists(expected, timeout_s=LONG_S)
    with pytest.raises(NotFound):
        store.verify(expected, timeout_s=LONG_S)
    assert _put(store, tmp_path / "1") == expected, "a put reuses a good leftover member"
    assert fake.manifests() == 1
    other = {"c.txt": b"gamma"}
    other_digest = object_digest(other, OBJECT_META)
    leftover = f"{PREFIX}/sha256/{other_digest.removeprefix('sha256:')}/files/c.txt"
    fake.objects[leftover] = b"tampered"
    with pytest.raises(CorruptData, match="left as it is"):
        _put(store, tmp_path / "2", other)
    assert fake.objects[leftover] == b"tampered", "a corrupt leftover was overwritten"
    assert not store.exists(other_digest, timeout_s=LONG_S), "an object was published over a corrupt member"


def test_v07_s1_every_write_is_conditional_and_a_second_put_writes_nothing(
    fake: FakeS3, tmp_path: Path
) -> None:
    seen: list[Mapping[str, str]] = []

    class Spy:
        def send(
            self, method: str, url: str, headers: Mapping[str, str], body: bytes, timeout_s: float
        ) -> Any:
            if method == "PUT":
                seen.append(dict(headers))
            return fake.send(method, url, headers, body, timeout_s)

    store = make_store(fake, transport=Spy())
    _put(store, tmp_path / "1")
    assert len(seen) == len(OBJECT) + 1 and all(h.get("if-none-match") == "*" for h in seen)
    before = len(fake.requests)
    _put(store, tmp_path / "2")
    assert len(seen) == len(OBJECT) + 1, "a second put of the same content wrote again"
    assert all(m != "PUT" for m, _ in fake.requests[before:])


@pytest.mark.parametrize(
    ("status", "exc"),
    [
        (500, PortUnavailable),
        (503, PortUnavailable),
        (429, PortUnavailable),
        (403, Refused),
        (400, Refused),
        (301, Refused),
        (501, Unsupported),
        (404, Refused),  # a PUT answered 404: the bucket is missing (the settings), not a missing object
    ],
)
def test_v07_s1_http_statuses_map_to_the_port_errors(
    status: int, exc: type[PortError], fake: FakeS3, tmp_path: Path
) -> None:
    class Status:
        def send(
            self, method: str, url: str, headers: Mapping[str, str], body: bytes, timeout_s: float
        ) -> Any:
            if method == "PUT":
                return status, {}, b"<Error><Code>Some.Code</Code><Message>m</Message></Error>"
            return fake.send(method, url, headers, body, timeout_s)

    with pytest.raises(exc) as info:
        _put(make_store(fake, transport=Status()), tmp_path)
    assert f"HTTP {status} (Some.Code)" in str(info.value)
    # a refusal says nothing was applied; a server error or throttling leaves the outcome unknown
    assert isinstance(info.value, OutcomeUnknown) == (status in (500, 503, 429))


@pytest.mark.parametrize(
    ("raised", "exc"),
    [
        (TimeoutError("t"), PortTimeout),
        (ConnectionResetError("c"), PortUnavailable),
        (OSError("o"), PortUnavailable),
    ],
)
def test_v07_s1_transport_failures_map_to_outcome_unknown(
    raised: Exception, exc: type[PortError], fake: FakeS3, tmp_path: Path
) -> None:
    class Failing:
        def send(self, *args: Any) -> Any:
            raise raised

    with pytest.raises(exc) as info:
        make_store(fake, transport=Failing()).exists(digest_bytes(b"x"), timeout_s=LONG_S)
    assert info.value.__cause__ is None and info.value.__context__ is None


class _Recording:
    """A transport that records the URLs it sends to an in-memory S3."""

    def __init__(self, inner: FakeS3) -> None:
        self.inner = inner
        self.urls: list[str] = []

    def send(
        self, method: str, url: str, headers: Mapping[str, str], body: bytes, timeout_s: float
    ) -> tuple[int, Mapping[str, str], bytes]:
        self.urls.append(url)
        return self.inner.send(method, url, headers, body, timeout_s)


def test_v07_s1_urls_are_path_style_or_virtual_host_and_keys_are_encoded(tmp_path: Path) -> None:
    contents = {"dir/a b ü.txt": b"spaced"}
    for addressing, prefix in (
        ("path", "http://127.0.0.1:9000/factory-bucket/"),
        ("virtual", "https://factory-bucket.s3.us-east-1.amazonaws.com/"),
    ):
        inner = FakeS3(endpoint=ENDPOINTS[addressing], addressing=addressing)
        spy = _Recording(inner)
        urls = spy.urls
        store = make_store(inner, transport=spy)
        digest = str(store.put(_write(tmp_path / addressing, contents), meta={}, timeout_s=LONG_S))
        store.materialize(digest, tmp_path / f"out-{addressing}", timeout_s=LONG_S)
        assert (tmp_path / f"out-{addressing}" / "dir" / "a b ü.txt").read_bytes() == b"spaced"
        assert all(u.startswith(prefix) for u in urls if "list-type" not in u), urls
        assert any(u.endswith("/files/dir/a%20b%20%C3%BC.txt") for u in urls), urls
        assert inner.bad_signatures == 0


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"endpoint": "http://s3.example.com"}, "loopback"),
        ({"endpoint": "https://user:pw@s3.example.com"}, "user information"),
        ({"endpoint": "https://s3.example.com/base"}, "without a path"),
        ({"bucket": "Bad_Bucket"}, "bucket"),
        ({"bucket": "dotted.bucket"}, "needs 'path' over https"),
        ({"prefix": "/leading"}, "key prefix"),
        ({"prefix": "a/../b"}, "key prefix"),
        ({"region": "US East"}, "region"),
        ({"addressing": "dns"}, "addressing"),
    ],
)
def test_v07_s1_unsafe_or_malformed_settings_are_refused_at_construction(
    kw: dict[str, Any], match: str
) -> None:
    args: dict[str, Any] = {
        "bucket": BUCKET,
        "prefix": PREFIX,
        "region": REGION,
        "endpoint": None,
        "credentials": creds,
        "addressing": "virtual",
    }
    args.update(kw)
    with pytest.raises(ValueError, match=match):
        S3ObjectStore(**args)


# ============================================================================== V07-S2: credentials


def _texts(exc: BaseException) -> Iterator[str]:
    seen: set[int] = set()
    todo: list[BaseException | None] = [exc]
    while todo:
        e = todo.pop()
        if e is None or id(e) in seen:
            continue
        seen.add(id(e))
        yield str(e)
        yield repr(e)
        yield repr(e.args)
        yield "".join(traceback.format_exception(e))
        todo += [e.__cause__, e.__context__]


def _no_secret(text: str, what: str) -> None:
    for value in SECRETS:
        assert value not in text, f"{what} contains a credential"


def test_v07_s2_credentials_never_appear_in_reprs_exceptions_or_log_records(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    fake = FakeS3(endpoint=ENDPOINTS["path"], addressing="path")
    store = make_store(fake)
    c = creds()
    for text in (repr(store), str(store), repr(c), str(c), repr(fake)):
        _no_secret(text, "a repr")
    with pytest.raises(TypeError):
        pickle.dumps(c)
    with pytest.raises(TypeError):
        pickle.dumps(store)

    digest = _put(store, tmp_path / "ok")
    store.materialize(digest, tmp_path / "out", timeout_s=LONG_S)
    failures: list[BaseException] = []

    def expect(fn: Callable[[], object]) -> None:
        try:
            fn()
        except PortError as exc:
            failures.append(exc)
        else:
            raise AssertionError("expected a port error")

    # a wrong secret: S3 answers SignatureDoesNotMatch and echoes the access key id and the string to sign
    wrong = make_store(fake, credentials=lambda: Credentials(AKID, "not-" + SECRET, TOKEN))
    expect(lambda: wrong.verify(digest, timeout_s=LONG_S))
    expect(lambda: _put(wrong, tmp_path / "w", {"z": b"z"}))
    assert fake.bad_signatures >= 2

    class Broken:
        def __init__(self, raised: Exception) -> None:
            self.raised = raised

        def send(
            self, method: str, url: str, headers: Mapping[str, str], body: bytes, timeout_s: float
        ) -> Any:
            # a transport whose exception quotes the whole request, headers included
            raise type(self.raised)(f"{self.raised} {method} {url} {dict(headers)}")

    for raised in (TimeoutError("slow"), ConnectionResetError("reset"), ValueError("bad")):
        expect(lambda r=raised: make_store(fake, transport=Broken(r)).exists(digest, timeout_s=LONG_S))
    fake.arm("late", lambda m, k: True)
    expect(lambda: store.verify(digest, timeout_s=0.05))
    fake.objects[sorted(k for k in fake.objects if "/files/" in k)[0]] += b"!"
    expect(lambda: store.verify(digest, timeout_s=LONG_S))

    def leaking_provider() -> Credentials:
        raise RuntimeError(f"cannot read {SECRET}")

    expect(lambda: make_store(fake, credentials=leaking_provider).exists(digest, timeout_s=LONG_S))
    assert len(failures) == 8
    for exc in failures:
        for text in _texts(exc):
            _no_secret(text, f"{type(exc).__name__}")
    for record in caplog.records:
        _no_secret(record.getMessage(), "a log record")
        _no_secret(repr(record.args), "a log record's arguments")
    _no_secret(repr(dict(os.environ)), "the environment")


def test_v07_s2_the_adapter_starts_no_process_and_leaves_the_environment_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: Any, **kw: Any) -> Any:
        raise AssertionError("the S3 adapter started a process")

    for module, name in (
        (subprocess, "Popen"),
        (os, "fork"),
        (os, "posix_spawn"),
        (os, "posix_spawnp"),
        (os, "system"),
        (os, "execv"),
        (os, "execve"),
        (os, "spawnv"),
    ):
        if hasattr(module, name):
            monkeypatch.setattr(module, name, refuse)
    before = dict(os.environ)
    threads = threading.active_count()
    fake = FakeS3(endpoint=ENDPOINTS["virtual"], addressing="virtual")
    store = make_store(fake)
    digest = _put(store, tmp_path)
    assert store.exists(digest, timeout_s=LONG_S)
    store.verify(digest, timeout_s=LONG_S)
    store.materialize(digest, tmp_path / "out", timeout_s=LONG_S)
    assert dict(os.environ) == before
    assert threading.active_count() == threads, "the adapter left a thread running"


FORBIDDEN = (
    "mlops_factory.control",  # the ledger, budgets, the executor
    "mlops_factory.approval",  # permits and the approval desk
    "mlops_factory.evaluation",  # acceptance
    "mlops_factory.policy",
    "mlops_factory.harness",
    "mlops_factory.release",
    "mlops_factory.lineage",
    "mlops_factory.adapters.local",  # its package imports the ledger's executor
)


def _module_imports(path: Path, name: str) -> set[str]:
    """The `mlops_factory` modules a module imports (every import statement, any scope), with their parent
    packages (whose `__init__` runs first)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                pkg = name.rsplit(".", node.level)[0]
                base = f"{pkg}.{node.module}" if node.module else pkg
            else:
                base = node.module or ""
            found.add(base)
            found |= {f"{base}.{a.name}" for a in node.names}
    out: set[str] = set()
    for mod in found:
        if mod == "mlops_factory" or mod.startswith("mlops_factory."):
            parts = mod.split(".")
            out |= {".".join(parts[:i]) for i in range(1, len(parts) + 1)}
    return out


def _closure(start: str, start_path: Path) -> set[str]:
    seen: set[str] = set()
    todo: list[tuple[str, Path | None]] = [(start, start_path)]
    while todo:
        name, path = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        if path is None:
            try:
                spec = importlib.util.find_spec(name)
            except (ImportError, ValueError):  # `module.Name`: a class or function, not a module
                spec = None
            if spec is None or spec.origin is None or not spec.origin.endswith(".py"):
                continue  # a name imported from a module (a class or a function), not a module
            path = Path(spec.origin)
        todo += [(m, None) for m in _module_imports(path, name) if m not in seen]
    return seen


def test_v07_s2_the_store_imports_no_ledger_budget_permit_or_acceptance_code() -> None:
    path = Path(cast(str, s3.__file__))
    tree = ast.parse(path.read_text(encoding="utf-8"))
    top = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    top |= {
        (n.module or "").split(".")[0]
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom) and n.level == 0
    }
    assert top - set(sys.stdlib_module_names) - {"__future__"} == {"mlops_factory", "pydantic"}
    assert not {"boto3", "botocore", "requests", "httpx", "urllib3"} & top, "an HTTP client or SDK"
    closure = _closure(ADAPTER, path)
    bad = sorted(m for m in closure if any(m == f or m.startswith(f + ".") for f in FORBIDDEN))
    assert bad == [], f"the S3 store reaches {bad}"
    assert {"mlops_factory.ports.object_store", "mlops_factory.canonical"} <= closure


def test_v07_s2_importing_the_store_loads_no_ledger_module(tmp_path: Path) -> None:
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location({ADAPTER!r}, {str(s3.__file__)!r})\n"
        "m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m)\n"
        "print(sorted(n for n in sys.modules if n.startswith('mlops_factory')))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env={"FACTORY_NO_NETWORK": "1", "PATH": "/usr/bin:/bin"},
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    loaded = ast.literal_eval(proc.stdout.strip().splitlines()[-1])
    bad = sorted(m for m in loaded if any(m == f or m.startswith(f + ".") for f in FORBIDDEN))
    assert bad == [], f"importing the S3 store loads {bad}"


# ============================================================================== V07-S3: the composition root


def _secret_file(directory: Path, ref: str, value: str, purposes: list[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    directory.chmod(0o700)
    path = directory / f"{ref}.json"
    path.write_text(
        json.dumps({"schema_version": "factory.operator-secret/v1", "purposes": purposes, "value": value})
    )
    path.chmod(0o600)


def _settings(**update: Any) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "schema_version": "factory.object-store/v1",
        "kind": "s3",
        "bucket": BUCKET,
        "prefix": PREFIX,
        "region": REGION,
        "endpoint": ENDPOINTS["path"],
        "addressing": "path",
        "credentials": {
            "access_key_id": "s3.access-key-id",
            "secret_access_key": "s3.secret-access-key",
            "session_token": "s3.session-token",
        },
    }
    doc.update(update)
    return doc


def _project(tmp_path: Path, *, purposes: list[str] | None = None) -> FactoryPaths:
    paths = FactoryPaths(tmp_path / "project")
    secrets = paths.operator / "secrets"
    for ref, value in (
        ("s3.access-key-id", AKID),
        ("s3.secret-access-key", SECRET),
        ("s3.session-token", TOKEN),
    ):
        _secret_file(secrets, ref, value, purposes or ["object_store"])
    return paths


def _settings_file(paths: FactoryPaths, doc: Mapping[str, Any], mode: int = 0o600) -> Path:
    path = paths.operator / composition.OBJECT_STORE_SETTINGS
    path.write_text(yaml.safe_dump(dict(doc)))
    path.chmod(mode)
    return path


def test_v07_s3_without_settings_the_object_store_is_todays_local_store(tmp_path: Path) -> None:
    paths = FactoryPaths(tmp_path)
    store = composition.object_store(paths)
    assert type(store) is LocalObjectStore and store.store == paths.objects
    assert type(composition.build(paths).objects) is LocalObjectStore
    local = composition.object_store(paths, {"schema_version": "factory.object-store/v1", "kind": "local"})
    assert type(local) is LocalObjectStore and local.store == paths.objects


def test_v07_s3_the_settings_file_selects_the_s3_store_and_a_round_trip_works(tmp_path: Path) -> None:
    paths = _project(tmp_path)
    _settings_file(paths, _settings())
    fake = FakeS3(endpoint=ENDPOINTS["path"], addressing="path")
    store = composition.object_store(paths, transport=fake)
    assert isinstance(store, S3ObjectStore) and isinstance(store, ObjectStore)
    assert (store.bucket, store.prefix, store.region, store.addressing) == (BUCKET, PREFIX, REGION, "path")
    assert isinstance(composition.build(paths).objects, S3ObjectStore), "build() follows the settings"

    files = _write(tmp_path / "src", OBJECT)
    digest = store.put(files, meta=OBJECT_META, timeout_s=LONG_S)
    assert digest == object_digest(OBJECT, OBJECT_META)
    local_digest = LocalObjectStore(tmp_path / "local").put(files, meta=OBJECT_META, timeout_s=LONG_S)
    assert digest == local_digest, "the S3 store addresses an object as objects.py does"
    assert store.exists(digest, timeout_s=LONG_S)
    manifest = store.verify(digest, timeout_s=LONG_S)
    assert manifest.meta == OBJECT_META and manifest.files == {k: digest_bytes(v) for k, v in OBJECT.items()}
    out = tmp_path / "materialized"
    assert store.materialize(digest, out, timeout_s=LONG_S) == manifest
    assert {k: (out / k).read_bytes() for k in OBJECT} == OBJECT
    hexd = digest.removeprefix("sha256:")
    assert set(fake.objects) == {
        f"{PREFIX}/sha256/{hexd}/files/a.txt",
        f"{PREFIX}/sha256/{hexd}/files/dir/b.bin",
        f"{PREFIX}/sha256/{hexd}/manifest.json",
    }
    assert fake.objects[f"{PREFIX}/sha256/{hexd}/manifest.json"] == s3.canonical_bytes(
        {"files": manifest.files, "meta": OBJECT_META}
    )
    assert digest_bytes(fake.objects[f"{PREFIX}/sha256/{hexd}/manifest.json"]) == digest
    puts = [k for m, k in fake.requests if m == "PUT"]
    assert puts[-1].endswith("/manifest.json") and len(puts) == 3, "the manifest is written last"
    assert fake.bad_signatures == 0
    with pytest.raises(Refused):
        store.materialize(digest, out, timeout_s=LONG_S)  # dest exists


def test_v07_s3_an_explicit_settings_document_overrides_the_file_and_virtual_hosts_work(
    tmp_path: Path,
) -> None:
    paths = _project(tmp_path)
    _settings_file(paths, {"schema_version": "factory.object-store/v1", "kind": "local"})
    fake = FakeS3(endpoint=ENDPOINTS["virtual"], addressing="virtual")
    doc = _settings(endpoint=None, addressing="virtual")
    store = composition.object_store(paths, doc, transport=fake)
    assert isinstance(store, S3ObjectStore) and store.endpoint == "https://s3.us-east-1.amazonaws.com"
    digest = store.put(_write(tmp_path / "src", OBJECT), meta=OBJECT_META, timeout_s=LONG_S)
    assert store.verify(digest, timeout_s=LONG_S).digest == digest
    assert type(composition.object_store(paths)) is LocalObjectStore


def test_v07_s3_credentials_come_from_the_secret_provider_for_their_purpose_only(tmp_path: Path) -> None:
    paths = _project(tmp_path, purposes=["tracking"])
    fake = FakeS3(endpoint=ENDPOINTS["path"], addressing="path")
    store = composition.object_store(paths, _settings(), transport=fake)
    with pytest.raises(Refused, match="no credentials") as info:
        store.exists(digest_bytes(b"x"), timeout_s=LONG_S)
    assert fake.requests == [], "a request was sent without credentials"
    for text in _texts(info.value):
        _no_secret(text, "the refusal")
    missing = composition.object_store(FactoryPaths(tmp_path / "empty"), _settings(), transport=fake)
    with pytest.raises(Refused, match="NotFound"):
        missing.exists(digest_bytes(b"x"), timeout_s=LONG_S)
    provider = LocalSecretProvider(_project(tmp_path / "ok").operator / "secrets")
    read = s3.secret_credentials(
        provider, access_key_id="s3.access-key-id", secret_access_key="s3.secret-access-key"
    )
    got = read()
    assert got.access_key_id.get_secret_value() == AKID and got.session_token is None
    with pytest.raises(TypeError):
        pickle.dumps(got)


@pytest.mark.parametrize(
    ("doc", "match"),
    [
        (_settings(kind="gcs"), "kind must be local or s3"),
        (_settings(schema_version="factory.object-store/v0"), "schema_version"),
        (_settings(secret_access_key=SECRET), "secret_access_key: extra_forbidden"),
        (
            _settings(credentials={"secret_access_key": SECRET}),
            "credentials.secret_access_key: string_pattern",
        ),
        ({"schema_version": "factory.object-store/v1", "kind": "local", "bucket": "b"}, "kind local"),
    ],
)
def test_v07_s3_invalid_settings_are_refused_without_quoting_a_value(
    doc: dict[str, Any], match: str, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match=match) as info:
        composition.object_store(FactoryPaths(tmp_path), doc)
    for text in _texts(info.value):
        _no_secret(text, "a settings error")


def test_v07_s3_a_settings_file_writable_by_others_is_refused(tmp_path: Path) -> None:
    paths = _project(tmp_path)
    path = _settings_file(paths, _settings(), mode=0o622)
    with pytest.raises(ValueError, match="not writable by group or others"):
        composition.object_store(paths)
    path.chmod(stat.S_IRUSR | stat.S_IWUSR)
    assert isinstance(composition.object_store(paths), S3ObjectStore)


# ============================================================================== review regressions (V07)


def _forge(fake: FakeS3, members: Mapping[str, bytes]) -> str:
    """Store an object directly in the fake (as another writer could), bypassing `put`'s checks."""
    body = {"files": {rel: digest_bytes(data) for rel, data in members.items()}, "meta": {}}
    digest = digest_json(body)
    base = f"{PREFIX}/sha256/{digest.removeprefix('sha256:')}"
    fake.objects[f"{base}/{s3.MANIFEST_KEY}"] = json.dumps(body).encode()
    for rel, data in members.items():
        fake.objects[f"{base}/files/{rel}"] = data
    return digest


COLLIDING = [
    {"Model.bin": b"upper", "model.bin": b"lower"},  # case
    {unicodedata.normalize("NFC", "café"): b"nfc", unicodedata.normalize("NFD", "café"): b"nfd"},
    {"Dir/a": b"one", "dir/b": b"two"},  # two spellings of one directory
    {"A": b"file", "a/x": b"under"},  # a file and a directory of one name
]


@pytest.mark.parametrize("members", COLLIDING, ids=["case", "nfc-nfd", "dir-case", "file-dir"])
def test_v07_r1_member_names_that_fold_together_are_refused_and_nothing_is_written(
    members: dict[str, bytes], fake: FakeS3, tmp_path: Path
) -> None:
    """On macOS (APFS) such names are one file: materialize would leave one file with the wrong bytes."""
    store = make_store(fake)
    sources = {rel: tmp_path / f"source-{i}" for i, rel in enumerate(members)}  # distinct on any disk
    for rel, src in sources.items():
        src.write_bytes(members[rel])
    with pytest.raises(Refused, match="name one file"):
        store.put(sources, meta={}, timeout_s=LONG_S)
    assert fake.objects == {}, "a refused put wrote"
    digest = _forge(fake, members)
    with pytest.raises(CorruptData, match="name one file"):
        store.verify(digest, timeout_s=LONG_S)
    dest = tmp_path / "deep" / "er" / "out"
    with pytest.raises(CorruptData, match="name one file"):
        store.materialize(digest, dest, timeout_s=LONG_S)
    assert not (tmp_path / "deep").exists(), "materialize created directories before it failed"


def test_v07_r1_the_written_tree_is_re_hashed_as_a_whole_before_the_rename(tmp_path: Path) -> None:
    files = {"a": digest_bytes(b"a"), "d/b": digest_bytes(b"b")}
    root = tmp_path / "t"
    _write(root, {"a": b"a", "d/b": b"b"})
    S3ObjectStore._check_tree("sha256:" + "0" * 64, root, files)  # exactly the members: accepted
    (root / "a").write_bytes(b"overwritten by a later member")
    with pytest.raises(CorruptData, match="does not match its digest"):
        S3ObjectStore._check_tree("sha256:" + "0" * 64, root, files)
    (root / "a").write_bytes(b"a")
    (root / "extra").write_bytes(b"x")
    with pytest.raises(CorruptData, match="exactly the members"):
        S3ObjectStore._check_tree("sha256:" + "0" * 64, root, files)
    (root / "extra").unlink()
    (root / "d" / "b").unlink()  # one member landed on another: one file fewer
    with pytest.raises(CorruptData, match="exactly the members"):
        S3ObjectStore._check_tree("sha256:" + "0" * 64, root, files)


def test_v07_r1_a_member_landing_on_another_is_caught_before_the_rename(
    fake: FakeS3, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file system that folds names, simulated: every write of `b` lands on `a`."""
    digest = _put(make_store(fake), tmp_path, {"a": b"one", "b": b"two"})
    real = Path.write_bytes

    def folding(self: Path, data: bytes) -> int:  # type: ignore[override]
        return real(self.with_name("a") if self.name == "b" else self, data)

    monkeypatch.setattr(Path, "write_bytes", folding)
    monkeypatch.setattr(
        s3, "digest_file", lambda p: digest_bytes(b"two" if p.name == "b" else p.read_bytes())
    )
    dest = tmp_path / "out"
    with pytest.raises(CorruptData, match="exactly the members"):  # each write alone looked right
        make_store(fake).materialize(digest, dest, timeout_s=LONG_S)
    assert not dest.exists() and _leftovers(tmp_path) == ["src"]


@pytest.mark.parametrize("field", ["bucket", "region", "prefix"])
def test_v07_r2_settings_errors_name_the_field_and_never_quote_the_value(field: str, tmp_path: Path) -> None:
    pasted = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"  # a secret access key pasted into the wrong field
    with pytest.raises(ValueError, match=field) as info:
        composition.object_store(_project(tmp_path), _settings(**{field: pasted}))
    for text in _texts(info.value):
        assert pasted not in text and "wJalr" not in text, "a settings error quoted the value"
    args: dict[str, Any] = {"bucket": BUCKET, "prefix": PREFIX, "region": REGION, "endpoint": None}
    args[field] = pasted
    with pytest.raises(ValueError, match=field) as info:
        S3ObjectStore(**args, credentials=creds)
    for text in _texts(info.value):
        assert "wJalr" not in text, "a constructor error quoted the value"


@pytest.mark.parametrize("endpoint", ["http://127.0.0.1:9000", "http://localhost:9000", "https://10.0.0.5"])
def test_v07_r5_virtual_hosts_on_an_ip_or_localhost_are_refused(endpoint: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="addressing: 'virtual' needs a DNS host name"):
        S3ObjectStore(
            bucket=BUCKET,
            prefix="",
            region=REGION,
            endpoint=endpoint,
            addressing="virtual",
            credentials=creds,
        )
    with pytest.raises(ValueError, match="addressing: 'virtual' needs a DNS host name"):
        composition.object_store(_project(tmp_path), _settings(endpoint=endpoint, addressing="virtual"))
    path = S3ObjectStore(
        bucket=BUCKET, prefix="", region=REGION, endpoint=endpoint, addressing="path", credentials=creds
    )
    assert path.addressing == "path"


def test_v07_r4_a_list_response_must_be_utf8_without_a_document_type() -> None:
    xml = (
        '<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE r [<!ENTITY e "sha256/FROM-ENTITY">]>'
        "<ListBucketResult><Contents><Key>&e;</Key></Contents><IsTruncated>false</IsTruncated>"
        "</ListBucketResult>"
    )
    for body in (
        xml.encode("utf-16"),
        xml.encode("utf-16-be"),
        xml.encode("utf-8"),
        b"\xef\xbb\xbf" + xml.encode(),
    ):
        with pytest.raises(ValueError):
            s3._parse_list(body)
    good = "<ListBucketResult><Contents><Key>a%C3%BC</Key></Contents><IsTruncated>false</IsTruncated>"
    assert s3._parse_list((good + "</ListBucketResult>").encode()) == (["aü"], None)
    assert s3._parse_list(b"\xef\xbb\xbf" + (good + "</ListBucketResult>").encode()) == (["aü"], None)
    with pytest.raises(ValueError):
        s3._parse_list(b"<ListBucketResult>\xff</ListBucketResult>")  # not UTF-8


def test_v07_r4_an_unreadable_list_response_is_outcome_unknown(fake: FakeS3, tmp_path: Path) -> None:
    digest = _put(make_store(fake), tmp_path)

    class Utf16List:
        def send(
            self, method: str, url: str, headers: Mapping[str, str], body: bytes, timeout_s: float
        ) -> Any:
            status, rh, rb = fake.send(method, url, headers, body, timeout_s)
            return (status, rh, rb.decode().encode("utf-16")) if "list-type" in url else (status, rh, rb)

    with pytest.raises(PortUnavailable, match="unreadable list response"):
        make_store(fake, transport=Utf16List()).verify(digest, timeout_s=LONG_S)


def test_v07_r6_a_missing_bucket_is_refused_and_a_missing_key_is_false(fake: FakeS3, tmp_path: Path) -> None:
    class NoBucket:
        def send(
            self, method: str, url: str, headers: Mapping[str, str], body: bytes, timeout_s: float
        ) -> Any:
            return 404, {}, b"<Error><Code>NoSuchBucket</Code></Error>"

    store = make_store(fake, transport=NoBucket())
    missing = "sha256:" + "0" * 64
    with pytest.raises(Refused, match="bucket does not exist"):
        store.exists(missing, timeout_s=LONG_S)
    with pytest.raises(Refused, match="bucket does not exist"):
        store.verify(missing, timeout_s=LONG_S)
    with pytest.raises(Refused):
        _put(store, tmp_path)
    assert make_store(fake).exists(missing, timeout_s=LONG_S) is False  # NoSuchKey


def test_v07_r6_materialize_creates_nothing_when_it_fails(fake: FakeS3, tmp_path: Path) -> None:
    store = make_store(fake)
    with pytest.raises(NotFound):
        store.materialize("sha256:" + "0" * 64, tmp_path / "a" / "b" / "out", timeout_s=LONG_S)
    digest = _put(store, tmp_path / "x")
    fake.objects[sorted(k for k in fake.objects if "/files/" in k)[-1]] += b"!"
    with pytest.raises(CorruptData):
        store.materialize(digest, tmp_path / "c" / "d" / "out", timeout_s=LONG_S)
    assert _leftovers(tmp_path) == ["x"], "a failed materialize left directories behind"


def test_v07_r6_a_settings_link_is_refused_without_reading_its_target(tmp_path: Path) -> None:
    paths = _project(tmp_path)
    target = tmp_path / "elsewhere.yaml"
    target.write_text(yaml.safe_dump(_settings()))
    target.chmod(0o600)
    (paths.operator / composition.OBJECT_STORE_SETTINGS).symlink_to(target)
    with pytest.raises(ValueError, match="not a link"):
        composition.object_store(paths)


# -------------------------------------------------------------- the real HttpTransport, over loopback only


class _LoopbackS3:
    """A loopback HTTP server (127.0.0.1, an ephemeral port) in front of a `FakeS3`."""

    def __init__(self) -> None:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
        self.endpoint = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.fake = FakeS3(endpoint=self.endpoint, addressing="path")
        fake, endpoint = self.fake, self.endpoint

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return None

            def _serve(self) -> None:
                n = int(self.headers.get("content-length") or 0)
                body = self.rfile.read(n) if n else b""
                sent = {k.lower(): v for k, v in self.headers.items()}
                signed = {k: v for k, v in sent.items() if k not in ("content-length", "accept-encoding")}
                status, _, rbody = fake.send(self.command, endpoint + self.path, signed, body, LONG_S)
                self.send_response(status)
                self.send_header("Content-Length", str(len(rbody)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(rbody)

            do_GET = do_PUT = do_HEAD = _serve

        self.server.RequestHandlerClass = Handler
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> _LoopbackS3:
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def test_v07_r7_the_real_transport_round_trips_over_loopback(tmp_path: Path) -> None:
    contents = {"dir/a b+~%ü.txt": b"x" * 70_000, "plain": b"", "c=d&e": b"amp"}
    with _LoopbackS3() as server:
        store = S3ObjectStore(
            bucket=BUCKET,
            prefix=PREFIX,
            region=REGION,
            endpoint=server.endpoint,
            addressing="path",
            credentials=creds,
        )
        assert isinstance(store._transport, s3.HttpTransport)
        digest = str(store.put(_write(tmp_path / "src", contents), meta=OBJECT_META, timeout_s=LONG_S))
        assert store.exists(digest, timeout_s=LONG_S)
        assert not store.exists("sha256:" + "0" * 64, timeout_s=LONG_S)
        manifest = store.materialize(digest, tmp_path / "out", timeout_s=LONG_S)
        assert set(manifest.files) == set(contents)
        assert {r: (tmp_path / "out" / r).read_bytes() for r in contents} == contents
        assert server.fake.bad_signatures == 0
        assert store.put(_write(tmp_path / "again", contents), meta=OBJECT_META, timeout_s=LONG_S) == digest


def test_v07_r3_a_dripping_server_cannot_extend_the_deadline() -> None:
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(5)
    stop = threading.Event()

    def drip() -> None:  # a status line and headers, one byte every 0.1 s (each byte resets a socket timeout)
        try:
            conn, _ = listener.accept()
        except OSError:
            return
        with conn:
            conn.recv(65536)
            for byte in b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nX-Pad: " + b"a" * 40 + b"\r\n\r\n":
                if stop.is_set():
                    return
                try:
                    conn.send(bytes([byte]))
                except OSError:
                    return
                time.sleep(0.1)

    thread = threading.Thread(target=drip, daemon=True)
    thread.start()
    store = S3ObjectStore(
        bucket=BUCKET,
        prefix="",
        region=REGION,
        endpoint=f"http://127.0.0.1:{listener.getsockname()[1]}",
        addressing="path",
        credentials=creds,
    )
    threads = threading.active_count()
    started = time.monotonic()
    try:
        with pytest.raises(PortTimeout):
            store.exists("sha256:" + "0" * 64, timeout_s=0.5)
        elapsed = time.monotonic() - started
    finally:
        stop.set()
        thread.join(timeout=5)
        listener.close()
    assert elapsed < 1.5, f"one deadline of 0.5 s took {elapsed:.1f} s"
    assert threading.active_count() == threads - 1, "the transport left its watchdog running"


# ========================================================================= a real store (a person runs it)

# A person who has decided to send objects off the Mac runs this against a real S3 or MinIO bucket:
#   FACTORY_S3_TEST_ENDPOINT=https://... FACTORY_S3_TEST_BUCKET=... FACTORY_S3_TEST_REGION=... \
#   FACTORY_S3_TEST_ACCESS_KEY_ID_SECRET=<secret name> \
#   FACTORY_S3_TEST_SECRET_ACCESS_KEY_SECRET=<secret name> \
#   uv run pytest -m network tests/unit/test_v07_s3_objectstore.py
# The variables hold an endpoint, a bucket and the NAMES of secrets under <project>/.factory/operator/secrets
# (FACTORY_S3_TEST_PROJECT, default this checkout), never a credential. Optional: FACTORY_S3_TEST_ADDRESSING
# (path, the default, or virtual). It writes one small object under `factory-v07-network-test/<random>/` and
# deletes nothing (the adapter has no delete). Never selected by the offline expression (`not network ...`).
NETWORK_ENV = (
    "FACTORY_S3_TEST_ENDPOINT",
    "FACTORY_S3_TEST_BUCKET",
    "FACTORY_S3_TEST_REGION",
    "FACTORY_S3_TEST_ACCESS_KEY_ID_SECRET",
    "FACTORY_S3_TEST_SECRET_ACCESS_KEY_SECRET",
)


@pytest.mark.network
@pytest.mark.skipif(
    bool(os.environ.get("FACTORY_NO_NETWORK")) or not all(os.environ.get(n) for n in NETWORK_ENV),
    reason="a real S3 store: a person sets " + ", ".join(NETWORK_ENV) + " and selects -m network",
)
def test_v07_network_round_trip_on_a_real_store(tmp_path: Path) -> None:
    env = os.environ
    project = Path(env.get("FACTORY_S3_TEST_PROJECT") or Path(__file__).resolve().parents[2])
    doc = {
        "schema_version": "factory.object-store/v1",
        "kind": "s3",
        "bucket": env["FACTORY_S3_TEST_BUCKET"],
        "prefix": f"factory-v07-network-test/{uuid.uuid4().hex}",
        "region": env["FACTORY_S3_TEST_REGION"],
        "endpoint": env["FACTORY_S3_TEST_ENDPOINT"],
        "addressing": env.get("FACTORY_S3_TEST_ADDRESSING", "path"),
        "credentials": {
            "access_key_id": env["FACTORY_S3_TEST_ACCESS_KEY_ID_SECRET"],
            "secret_access_key": env["FACTORY_S3_TEST_SECRET_ACCESS_KEY_SECRET"],
        },
    }
    store = composition.object_store(FactoryPaths(project), doc)
    assert isinstance(store, S3ObjectStore)
    contents = {"a.txt": uuid.uuid4().bytes, "dir/b.bin": b"v07"}
    digest = str(store.put(_write(tmp_path / "src", contents), meta={"v07": "network"}, timeout_s=60))
    assert store.exists(digest, timeout_s=30)
    assert store.verify(digest, timeout_s=60).files == {r: digest_bytes(b) for r, b in contents.items()}
    store.materialize(digest, tmp_path / "out", timeout_s=60)
    assert {r: (tmp_path / "out" / r).read_bytes() for r in contents} == contents
    missing = "sha256:" + "0" * 64
    assert not store.exists(missing, timeout_s=30), "a missing key (needs s3:ListBucket, else Refused)"
