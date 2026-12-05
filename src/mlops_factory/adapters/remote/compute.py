"""A ComputeRunner that runs ledger jobs on a remote HTTP JSON service (M17 V12, design 19 §3, §5, §6).

No SDK (the user's decision of 2026-12-05): the runner speaks a small documented JSON protocol through a
`Transport` (`transport.HttpTransport`: `http.client`, TLS verified, no proxy, no redirect). Tests use an
in-memory remote service, and `HttpTransport` over a loopback HTTP server in front of it; nothing here has
run against a real cloud (a person runs the `network`-marked test for that).

What stays local (design 19 §5). The remote is an executor only:

- the job's state is the LOCAL ledger's (`control/ledger.py`), with the same transitions as the local
  runner: `reserved -> running -> succeeded | failed | cancelled | lost`, compare-and-swap on the version;
- the budget reservation stays in the ledger (the runner never reads or writes a reservation, and never sends
  its id; `factory reconcile` settles it as for a local job); the kill switch is the ledger's
  (`Budget.stopped`): `submit` refuses under it, and running remote work is asked to stop at the next look;
- permits, the operator's keys, the holdout and the acceptance code are not imported and nothing of them is
  sent. The remote receives the job id, the operation and its arguments, input digests, the limits, the
  execution target and an owner digest; never a ledger path, a reservation, a permit or a local token. The
  only credential it sees is its own bearer token, read from the SecretProvider (purpose `remote_compute`) at
  every operation;
- outputs are content-addressed: the runner downloads each output by digest, re-hashes it here, writes the
  job's `out/` with a result manifest, checks it with `executor.verify_result`, and only then records
  `succeeded`; `collect` re-hashes `out/` at every call.

The protocol (version 1; the guide documents it for the service's implementer). Paths are below the
endpoint; every request carries `Authorization: Bearer <token>`; bodies are JSON:

    PUT  /v1/jobs/{job_id}             submit (idempotent by job id); 200 or 201 with the job's status
    GET  /v1/jobs/{job_id}             the job's status
    POST /v1/jobs/{job_id}/cancel      stop the job (grace, then by force); an unknown id becomes a
                                       tombstone, and a later PUT of that id is refused (409)
    GET  /v1/jobs/{job_id}/result      the result manifest of a succeeded job: {"files": {name: digest}}
    GET  /v1/blobs/sha256/{hex}        the bytes of one output, addressed by their SHA-256

"Not here" is a typed answer: HTTP 404 with `{"error": "unknown_job", "job_id": ...}` (or `unknown_blob`).
A bare 404 (a proxy, a wrong path) proves nothing and is `PortUnavailable`: a job is never concluded on it.

The job's remote record. When a job is first sent, the runner writes into the ledger, before anything is
sent, the job's ownership token (`job_token`, as the local runner does) and the remote record
`result_json["remote"]`: the endpoint id, the request digest and the owner digest (the digest of the token;
the remote never sees the token). The record, not `job_token`, is what makes a job this endpoint's and a
remote job provably ours (its status carries the recorded owner and request digests), so a token cleared by
`factory reconcile` changes nothing and a re-send carries the same owner. `external_run_id` (the MLflow run
id) is never touched. The record is kept through every end the runner records.

`factory reconcile` (`control/dispatch.Controller.reconcile`, protected) sees no local process for remote
work: it records a running remote job `lost`, and clears the token of a job whose submit answer was lost.
The runner recovers both: a `lost` job of this endpoint is asked about at the next look; its real end is
adopted (`lost -> succeeded | failed`, the moves the ledger allows), work still running is left to end (or
asked to stop when a cancel was requested or the kill switch is on), and an end without a result is
remembered as `final` in the record. The in-transit job is re-sent with the recorded owner.

Promises (the port's docstring):

- `timeout`: one deadline per operation; each request gets the time that is left, no request starts after
  it, and each ledger statement waits at most the time left when the operation opened the ledger (SQLite's
  busy timeout). `collect` and `cancel` wait for the end by polling the remote within the deadline.
- `duplicate`: `submit` starts only a `reserved` job; the job id is the remote's idempotency key, so a
  re-send (also from a new runner object, since the record is in the ledger) is the same remote job. A
  request unlike the job (operation, args, positional; or inputs, limits, env digest: the recorded request
  digest) is `IdempotencyConflict`; `planned` is `IllegalTransition`; the kill switch is `Refused`; a job
  sent to another endpoint is `Refused`.
- `lost_response`: a lost or late answer leaves the job `reserved` with its record: `poll` asks the remote
  and records `running` when the remote knows the job; `submit` again sends the same request.
- `cancel`: writes the cancel request in the ledger first, then asks the remote to stop the job (grace, then
  by force) and waits until the remote reports the end; it records `cancelled`. A remote job that the remote
  answers it does not know, or that is not provably ours, is not asked to stop and the job becomes `lost`.
  Idempotent; ended work is returned unchanged (a `lost` job of this endpoint is asked about, since its work
  may still run); an end the remote reports after the cancel request (even a success) is recorded as
  `cancelled` and its outputs are not fetched.
- `corrupt`: a success counts only when every output re-hashes to the result manifest's digest here; a
  mismatch (at the remote or in transit), an unsafe name, a missing output or more than `output_bytes` makes
  the job `failed` (`implementation_bug`, or `compute_resource` for the size), and nothing is written to
  `out/`. `collect` re-hashes `out/` and raises `CorruptData` if it changed since.

`poll` answers from the ledger after asking the remote to bring it up to date (an unreachable remote leaves
the ledger's answer). `reap` asks the remote about every running, in-transit or recoverable `lost` job of
this endpoint and records what it reports; it returns the jobs it marked `lost`.

Error mapping: an unknown job is `NotFound`; a transport timeout is `PortTimeout`; any other transport
failure, HTTP 429, 5xx, a bare 404 and any status not listed is `PortUnavailable`; 3xx (no redirect is
followed), 400, 401, 403, 405, 413 and 422 are `Refused`; 409 on a submit is `IdempotencyConflict`; 501 is
`Unsupported`; a malformed status document is `PortUnavailable`; a token that cannot be read is `Refused`
(`PortTimeout` when its read timed out), and no request is sent; a local file error that is not the outputs'
names is `PortUnavailable`. Messages name the operation and the HTTP status only: never a header, a token, a
response body or a name the remote chose. Transport exceptions are replaced, not chained.

Limits:

- Nothing local watches remote work between calls: the end is recorded when a caller looks (`poll`,
  `collect`, `cancel`, `reap`), and a kill switch reaches running remote work at the next look. The wall-time,
  memory, log and output limits are the remote's to enforce (they are sent with the job); the runner checks
  only the total size of the outputs it downloads.
- A runner looks only at the jobs of its own endpoint id: changing `endpoint_id` in the settings leaves the
  jobs of the old endpoint as they are until the settings name it again.
- A cancel of a job whose submit is still in transit records `cancelled` and leaves a tombstone at the remote;
  a remote that does not keep tombstones could still start that late request.
- Outputs are held in memory one at a time while they are re-hashed.
"""

from __future__ import annotations

import contextlib
import errno
import json
import math
import os
import re
import secrets
import shutil
import sqlite3
import threading
import time
import unicodedata
import uuid
from collections.abc import Callable, Generator, Mapping
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal, NoReturn, SupportsIndex, cast
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from mlops_factory.adapters.remote.transport import BearerToken, HttpTransport, Transport, endpoint_problem
from mlops_factory.canonical import canonical_bytes, digest_bytes, digest_json
from mlops_factory.contracts.base import Digest, Identifier
from mlops_factory.contracts.manifests import DeviceKind, ExecutionTarget, FailureClass, TargetArch, TargetOS
from mlops_factory.control.budget import Budget
from mlops_factory.control.executor import Operation, verify_result
from mlops_factory.control.ledger import TERMINAL, Job, LateResultRejected, Ledger, LedgerError
from mlops_factory.control.ledger import IllegalTransition as LedgerIllegal
from mlops_factory.control.ledger import StaleVersion as LedgerStale
from mlops_factory.paths import FactoryPaths
from mlops_factory.ports.compute import ComputeOutput, ComputeRequest, ComputeState, ComputeStatus
from mlops_factory.ports.errors import (
    Cancelled,
    CorruptData,
    IdempotencyConflict,
    IllegalTransition,
    NotFound,
    OutcomeUnknown,
    PortError,
    PortTimeout,
    PortUnavailable,
    Refused,
    Unsupported,
    WorkFailed,
)
from mlops_factory.ports.secrets import SecretProvider

ACTOR = "remote-compute-runner"
SECRET_PURPOSE = "remote_compute"  # noqa: S105 - the purpose a secret is read for, not a secret
SECRET_TIMEOUT_S = 5.0  # the time limit of one SecretProvider.get (the provider reads a local file)
SETTINGS_SCHEMA = "factory.compute-runner/v1"
SUBMIT_SCHEMA = "factory.remote-job/v1"
STATUS_SCHEMA = "factory.remote-job-status/v1"
CANCEL_SCHEMA = "factory.remote-cancel/v1"
RESULT_SCHEMA = "factory.remote-result/v1"
UNKNOWN_JOB = "unknown_job"  # the typed 404 answer: the remote does not know the job
UNKNOWN_BLOB = "unknown_blob"  # the typed 404 answer: the remote has no such output
MAX_SEGMENT_BYTES = 255  # one path segment (APFS and most Linux file systems)
# errors an output's NAME causes on this file system: the outputs are refused (the job fails); any other
# OSError is this machine's state (a full disk, permissions) and the next look tries again
NAME_ERRNOS = frozenset({errno.ENAMETOOLONG, errno.EILSEQ, errno.EINVAL, errno.ENOTDIR, errno.EISDIR,
                         errno.EEXIST, errno.ELOOP})  # fmt: skip
OWNER_CONTEXT = b"factory.remote-owner/v1\x00"
CANCEL_REASON = "cancelled through the ComputeRunner port"
KILL_REASON = "kill switch"
MAX_DOC_BYTES = 1024 * 1024  # a status or result document
MAX_OUTPUTS = 10_000
_REMOTE_RUNNING = frozenset({"queued", "running"})
_ENDED = frozenset({*TERMINAL, "lost"})
# the failure classes a remote may report for a failed job; any other is recorded as implementation_bug
REMOTE_FAILURES: frozenset[str] = frozenset(
    {
        "implementation_bug",
        "dependency_environment",
        "compute_resource",
        "device_error",
        "timeout",
        "data_violation",
        "infrastructure_transient",
    }
)
_JOB_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:\-]{0,127}$")
_REMOTE_ID = r"^[A-Za-z0-9][A-Za-z0-9._:\-]{0,127}$"
_MAX_EXIT = 2**31


# ============================================================================== settings


class RemoteTarget(BaseModel):
    """The operating system and architecture of the remote executor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    os: TargetOS = "linux"
    arch: TargetArch


class RemoteCredentialRefs(BaseModel):
    """The name of the bearer token's secret (a SecretProvider ref), never its value."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    token: Identifier = "remote.compute-token"  # noqa: S105 - a secret's name, not a secret


class RemoteSettings(BaseModel):
    """The `kind: remote` form of the compute runner settings (`.factory/operator/compute_runner.yaml`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["factory.compute-runner/v1"]
    kind: Literal["remote"]
    endpoint_id: Identifier
    endpoint: str
    target: RemoteTarget
    device: DeviceKind = "cpu"
    operations: list[Identifier] = Field(min_length=1)
    credentials: RemoteCredentialRefs = Field(default_factory=RemoteCredentialRefs)

    @model_validator(mode="after")
    def _checked(self) -> RemoteSettings:
        if (why := endpoint_problem(self.endpoint)) is not None:
            raise ValueError(why)  # names the rule, never the value
        if len(set(self.operations)) != len(self.operations):
            raise ValueError("operations: a name is listed twice")
        return self


def secret_token(
    provider: SecretProvider, ref: str, *, purpose: str = SECRET_PURPOSE
) -> Callable[[], BearerToken]:
    """`token()` for `RemoteComputeRunner`: reads the named secret from the SecretProvider at every call
    (nothing is cached here). The provider's errors (`NotFound`, `Refused`, `PortTimeout`) pass through."""

    def read() -> BearerToken:
        return BearerToken(provider.get(ref, purpose=purpose, timeout_s=SECRET_TIMEOUT_S).value)

    return read


# ============================================================================== protocol documents


class RemoteStatus(BaseModel):
    """A job's status as the remote reports it (unknown fields are ignored)."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    schema_version: Literal["factory.remote-job-status/v1"]
    job_id: str
    state: Literal["queued", "running", "succeeded", "failed", "cancelled", "lost"]
    owner: Digest
    request_digest: Digest
    remote_job_id: str | None = Field(default=None, pattern=_REMOTE_ID)
    exit_code: int | None = Field(default=None, gt=-_MAX_EXIT, lt=_MAX_EXIT, strict=True)
    failure_class: str | None = Field(default=None, max_length=64)


class RemoteResult(BaseModel):
    """The result manifest of a succeeded remote job: output name -> digest."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    schema_version: Literal["factory.remote-result/v1"]
    job_id: str
    files: dict[str, Digest]


# ============================================================================== helpers


class _Deadline:
    """One operation's time limit."""

    def __init__(self, op: str, timeout_s: float) -> None:
        if not (isinstance(timeout_s, int | float) and math.isfinite(timeout_s) and timeout_s > 0):
            raise ValueError(f"{op}: timeout_s must be a finite number > 0, got {timeout_s!r}")
        self.op = op
        self.timeout_s = timeout_s
        self.end = time.monotonic() + timeout_s

    def expired(self) -> bool:
        return time.monotonic() >= self.end

    def remaining(self) -> float:
        left = self.end - time.monotonic()
        if left <= 0:
            raise PortTimeout(
                f"{self.op}: no answer within {self.timeout_s} s; it may still finish (re-send it)"
            )
        return left

    def wait(self, seconds: float) -> None:
        """Sleep `seconds`, or until the deadline, which then raises `PortTimeout`."""
        time.sleep(max(0.0, min(seconds, self.remaining())))
        self.remaining()


def owner_digest(token: str) -> str:
    """What the remote sees of a job's ownership token (never the token itself)."""
    return digest_bytes(OWNER_CONTEXT + token.encode("ascii"))


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _status(job: Job) -> ComputeStatus:
    """The port's status of a ledger job (a `planned` job reads as `reserved`)."""
    state = cast(ComputeState, "reserved" if job.state == "planned" else job.state)
    return ComputeStatus(
        job_id=job.job_id,
        state=state,
        exit_code=job.exit_code,
        failure_class=cast(FailureClass | None, job.failure_class),
    )


def _same_request(request: ComputeRequest, job: Job) -> bool:
    """The request names the job's operation, args and positional exactly (as JSON: `7` is not `7.0`)."""
    mine = [request.operation, dict(request.args), list(request.positional)]
    theirs = [job.operation, job.payload.get("args", {}), job.payload.get("positional", [])]
    return json.dumps(mine, sort_keys=True) == json.dumps(theirs, sort_keys=True)


def _status_error(what: str, status: int) -> PortError:
    """The port error of an HTTP status (the body is never quoted: it may echo the request)."""
    text = f"{what}: HTTP {status}"
    if 300 <= status < 400:
        return Refused(f"{text}: redirected (no redirect is followed; the endpoint?)")
    if status == 404:  # without the protocol's typed answer: a proxy or a wrong path, not proof of absence
        return PortUnavailable(f"{text} without the protocol's typed answer (a proxy or a wrong path?)")
    if status == 409:
        return IdempotencyConflict(f"{text}: the remote holds another request under this job id")
    if status == 501:
        return Unsupported(f"{text}: the remote does not offer this request")
    if status in (400, 401, 403, 405, 413, 422):
        return Refused(text)
    return PortUnavailable(text)  # 5xx, 429 and anything else: the outcome is unknown


def output_name_problem(names: list[str]) -> str | None:
    """Why these output names cannot be written into a job's `out/` (None: they can). The rules of
    `executor.verify_result` (relative, no `..`), plus a normal form, no manifest name, no hidden first
    segment, no control character, segments of at most 255 bytes, and no two names that are one file on macOS
    (case and Unicode normalization). The messages never quote a name."""
    if len(names) > MAX_OUTPUTS:
        return f"more than {MAX_OUTPUTS} outputs"
    seen: dict[str, str] = {}
    every = set(names)
    for rel in names:
        if not rel or len(rel.encode("utf-8")) > 1024 or "\\" in rel:
            return "an empty or over-long output name, or one with a backslash"
        if any(unicodedata.category(c).startswith("C") for c in rel):
            return "an output name with a control, format or unassigned character"
        if any(len(part.encode("utf-8")) > MAX_SEGMENT_BYTES for part in rel.split("/")):
            return f"an output name with a segment longer than {MAX_SEGMENT_BYTES} bytes"
        path = PurePosixPath(rel)
        if rel.startswith("/") or path.as_posix() != rel or any(p in (".", "..") for p in rel.split("/")):
            return "an output name that is not a relative path in normal form"
        if rel == "result.json" or path.parts[0].startswith("."):
            return "an output name the runner reserves (result.json, or a hidden first segment)"
        for parent in path.parents:
            if parent.as_posix() in every:
                return "an output name that is also a directory of another"
        for part in (rel, *(p.as_posix() for p in path.parents if p.as_posix() != ".")):
            folded = unicodedata.normalize("NFC", part).casefold()
            other = seen.setdefault(folded, part)
            if other != part:
                return "two output names that are one file on a case-insensitive file system"
    return None


_LOCKS: dict[tuple[str, str], threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


# ============================================================================== the runner


class RemoteComputeRunner:
    """The ComputeRunner over a remote HTTP JSON service, with the local ledger, budget and kill switch."""

    def __init__(
        self,
        paths: FactoryPaths,
        operations: Mapping[str, Operation],
        *,
        endpoint_id: str,
        endpoint: str,
        target: ExecutionTarget,
        token: Callable[[], BearerToken],
        device: DeviceKind = "cpu",
        transport: Transport | None = None,
        actor: str = ACTOR,
        poll_seconds: float = 0.2,
    ) -> None:
        if (why := endpoint_problem(endpoint)) is not None:
            raise ValueError(why)
        if target.kind != "remote" or target.endpoint_id != endpoint_id:
            raise ValueError("target: a remote execution target with this endpoint_id")
        if not operations:
            raise ValueError("operations: at least one operation runs remotely")
        self.paths = paths
        self.operations = dict(operations)
        self.endpoint_id = endpoint_id
        self.endpoint = endpoint.rstrip("/")
        self.target = target
        self.device = device
        self.actor = actor
        self.poll_seconds = poll_seconds
        self._token = token
        self._transport: Transport = transport if transport is not None else HttpTransport()

    @classmethod
    def from_settings(
        cls,
        paths: FactoryPaths,
        settings: RemoteSettings,
        operations: Mapping[str, Operation],
        token: Callable[[], BearerToken],
        *,
        transport: Transport | None = None,
    ) -> RemoteComputeRunner:
        return cls(
            paths,
            operations,
            endpoint_id=settings.endpoint_id,
            endpoint=settings.endpoint,
            target=ExecutionTarget(
                kind="remote",
                os=settings.target.os,
                arch=settings.target.arch,
                endpoint_id=settings.endpoint_id,
            ),
            token=token,
            device=settings.device,
            transport=transport,
        )

    def __repr__(self) -> str:
        return f"RemoteComputeRunner(endpoint_id={self.endpoint_id!r})"

    def __reduce_ex__(self, protocol: SupportsIndex) -> NoReturn:
        raise TypeError("a runner with a token provider is not passed to another process")

    # ------------------------------------------------------------------ seams

    def _call[T](self, op: str, timeout_s: float, fn: Callable[[_Deadline], T]) -> T:
        """Run one port operation within its deadline; ledger and local file errors become port errors
        (named, not chained)."""
        deadline = _Deadline(op, timeout_s)
        failure: PortError | None = None
        try:
            return fn(deadline)
        except PortError:
            raise
        except (sqlite3.Error, LedgerError) as exc:
            kind = PortTimeout if deadline.expired() else PortUnavailable
            failure = kind(f"{op}: the ledger did not answer ({type(exc).__name__})")
        except (
            OSError
        ) as exc:  # this machine's file system (full, read-only, not permitted): look again later
            failure = PortUnavailable(f"{op}: a local file operation failed ({_errno_name(exc)})")
        raise failure

    @contextlib.contextmanager
    def _ledger(self, deadline: _Deadline) -> Generator[Ledger]:
        ledger = Ledger(self.paths.control_db)
        try:
            ms = max(1, int(deadline.remaining() * 1000))
            ledger.conn.execute(f"PRAGMA busy_timeout={ms}")
            yield ledger
        finally:
            ledger.close()

    @contextlib.contextmanager
    def _job_lock(self, job_id: str, deadline: _Deadline) -> Generator[None]:
        """One look at a job at a time in this process (two looks would download the outputs twice)."""
        key = (str(self.paths.control_db.resolve()), job_id)
        with _LOCKS_GUARD:
            lock = _LOCKS.setdefault(key, threading.Lock())
        if not lock.acquire(timeout=deadline.remaining()):
            raise PortTimeout(f"{deadline.op}: another call is looking at {job_id}; re-send it")
        try:
            yield
        finally:
            lock.release()

    @staticmethod
    def _get(ledger: Ledger, job_id: str) -> Job:
        try:
            return ledger.get_job(job_id)
        except LedgerError:
            raise NotFound(f"unknown job {job_id}") from None

    def _mine(self, job: Job) -> bool:
        """The job's remote record names this endpoint and holds an owner digest."""
        record = remote_record(job.result)
        return bool(record.get("endpoint_id") == self.endpoint_id) and isinstance(record.get("owner"), str)

    def _ours(self, job: Job, status: RemoteStatus) -> bool:
        """The remote job carries the owner digest and the request digest of the job's remote record."""
        record = remote_record(job.result)
        return (
            isinstance(record.get("owner"), str)
            and status.owner == record.get("owner")
            and status.request_digest == record.get("request_digest")
        )

    def _bearer(self, op: str) -> BearerToken:
        failure: PortError | None = None
        token: object = None
        try:
            token = self._token()
        except OutcomeUnknown as exc:
            failure = type(exc)(f"{op}: the remote token did not arrive ({type(exc).__name__})")
        except PortError as exc:
            failure = Refused(f"{op}: no remote token ({type(exc).__name__})")
        except Exception as exc:  # noqa: BLE001 - a provider's own error: named, never quoted
            failure = Refused(f"{op}: no remote token ({type(exc).__name__})")
        if failure is not None:
            raise failure
        if not isinstance(token, BearerToken):
            raise Refused(f"{op}: the token provider returned no BearerToken")
        return token

    def _send(
        self,
        op: str,
        method: str,
        path: str,
        deadline: _Deadline,
        *,
        doc: Mapping[str, Any] | None = None,
        max_bytes: int = MAX_DOC_BYTES,
        blob: bool = False,
    ) -> tuple[int, bytes]:
        """One request. Raises `PortTimeout` or `PortUnavailable` for a transport failure; an answer larger
        than `max_bytes` is `PortUnavailable`, or `_TooLarge` for a `blob` (the outputs exceed their limit);
        returns (status, body) otherwise."""
        token = self._bearer(op)
        remaining = deadline.remaining()
        body = canonical_bytes(dict(doc)) if doc is not None else b""
        headers = {"accept": "application/json", "authorization": token.header()}
        if doc is not None:
            headers["content-type"] = "application/json"
        failure: str | None = None
        status: object = None
        rbody: object = None
        try:
            status, _, rbody = self._transport.send(
                method, self.endpoint + path, headers, body, remaining, max_bytes
            )
        except TimeoutError:
            failure = "timeout"
        except ValueError:
            failure = "too_large"
        except Exception as exc:  # noqa: BLE001 - converted below; never chained (it may quote the request)
            failure = type(exc).__name__
        finally:
            headers.clear()
        # raised outside the handler, so no transport exception is chained to the port's exception
        if failure == "timeout":
            raise PortTimeout(f"{op}: no answer within the time limit; it may still finish (re-send it)")
        if failure == "too_large" and blob:
            raise _TooLarge(f"{op}: the answer is larger than {max_bytes} bytes or malformed")
        if failure is not None:
            raise PortUnavailable(f"{op}: the request failed in transit ({failure})")
        if not isinstance(status, int) or not isinstance(rbody, bytes):
            raise PortUnavailable(f"{op}: the transport returned no HTTP response")
        return status, rbody

    def _job_path(self, job_id: str) -> str:
        if not _JOB_ID.fullmatch(job_id):
            raise Refused("job id: not a job id the remote protocol carries")
        return "/v1/jobs/" + quote(job_id, safe="")

    @staticmethod
    def _parse_status(op: str, job_id: str, body: bytes) -> RemoteStatus:
        parsed: RemoteStatus | None = None
        try:
            parsed = RemoteStatus.model_validate(json.loads(body))
        except (ValueError, ValidationError):  # their messages may quote the body: not kept
            parsed = None
        if parsed is None:
            raise PortUnavailable(f"{op}: the remote answered a malformed status document")
        if parsed.job_id != job_id:
            raise PortUnavailable(f"{op}: the remote answered the status of another job")
        return parsed

    # ------------------------------------------------------------------ remote requests

    def _remote_status(self, job: Job, deadline: _Deadline) -> RemoteStatus | None:
        """The remote's status of the job, or None when the remote answers that it does not know the job
        (HTTP 404 with the protocol's `unknown_job` body; a bare 404 is `PortUnavailable`)."""
        op = deadline.op
        status, body = self._send(op, "GET", self._job_path(job.job_id), deadline)
        if status == 404 and is_unknown(body, UNKNOWN_JOB, job.job_id):
            return None
        if not 200 <= status < 300:
            raise _status_error(f"{op} (status)", status)
        return self._parse_status(op, job.job_id, body)

    def _remote_cancel(self, job: Job, grace_s: float, deadline: _Deadline) -> RemoteStatus | None:
        """Ask the remote to stop the job; None when it answers that it does not know it (it then keeps a
        tombstone)."""
        op = deadline.op
        doc = {
            "schema_version": CANCEL_SCHEMA,
            "job_id": job.job_id,
            "owner": remote_record(job.result).get("owner"),
            "grace_seconds": float(grace_s),
        }
        status, body = self._send(op, "POST", self._job_path(job.job_id) + "/cancel", deadline, doc=doc)
        if status == 404 and is_unknown(body, UNKNOWN_JOB, job.job_id):
            return None
        if not 200 <= status < 300:
            raise _status_error(f"{op} (cancel)", status)
        return self._parse_status(op, job.job_id, body)

    def _submission(self, request: ComputeRequest) -> tuple[dict[str, Any], str]:
        """(the submission without its owner, its digest). The digest is the remote's idempotency check."""
        doc: dict[str, Any] = {
            "schema_version": SUBMIT_SCHEMA,
            "job_id": request.job_id,
            "operation": request.operation,
            "args": dict(request.args),
            "positional": list(request.positional),
            "inputs": dict(request.inputs),
            "env_digest": request.env_digest,
            "limits": request.limits.model_dump(mode="json"),
            "target": self.target.model_dump(mode="json"),
            "device": self.device,
        }
        return doc, digest_json(doc)

    # ------------------------------------------------------------------ submit

    def submit(self, request: ComputeRequest, *, timeout_s: float) -> ComputeStatus:
        return self._call("submit", timeout_s, lambda d: self._submit(request, d))

    def _submit(self, request: ComputeRequest, deadline: _Deadline) -> ComputeStatus:
        submission, request_digest = self._submission(request)
        with self._ledger(deadline) as ledger, self._job_lock(request.job_id, deadline):
            job = self._get(ledger, request.job_id)
            if not _same_request(request, job):
                raise IdempotencyConflict(f"{request.job_id}: the request differs from the job's payload")
            if job.state == "planned":
                raise IllegalTransition(f"{request.job_id} must be reserved before start (is planned)")
            mine = self._mine(job)
            record = remote_record(job.result)
            if mine and record.get("request_digest") != request_digest:
                raise IdempotencyConflict(f"{request.job_id}: the request differs from the one sent")
            if job.state != "reserved" or (job.job_token is not None and not mine):
                return _status(job)  # started (or being started by another runner): nothing is sent
            if record and not mine:
                raise Refused(
                    f"{request.job_id}: the job was sent to another remote endpoint; switch the settings "
                    "back to it, or cancel the job there"
                )
            if job.cancel_requested:
                raise Refused(f"{request.job_id}: a cancel of this job was requested; nothing is sent")
            if Budget(ledger).stopped():
                raise Refused("kill switch active: refusing to start new jobs")
            if job.operation not in self.operations:
                raise Unsupported(f"operation {job.operation!r} does not run on this remote endpoint")
            try:
                self.operations[job.operation].argv(job.payload, "0" * 32, self.paths.jobs / job.job_id)
            except ValueError as exc:
                raise Refused(f"{request.job_id}: {exc}") from None
            first = not mine
            if first:  # the token and the remote record (owner, request digest) are written before sending
                token = secrets.token_hex(16)
                record = {
                    "endpoint_id": self.endpoint_id,
                    "request_digest": request_digest,
                    "owner": owner_digest(token),
                    "output_bytes": request.limits.output_bytes,
                    "grace_seconds": request.limits.grace_seconds,
                }
                try:
                    job = ledger.update_fields(
                        job.job_id,
                        expected_version=job.version,
                        actor=self.actor,
                        job_token=token,
                        result_json=canonical_bytes({"remote": record}).decode(),
                    )
                except LedgerStale:
                    raise PortUnavailable(f"{request.job_id}: the job changed meanwhile (re-send)") from None
            # a re-send uses the recorded owner (also when `factory reconcile` cleared the job's token)
            doc = {**submission, "owner": record["owner"], "request_digest": request_digest}
            try:
                accepted = self._put(job, doc, deadline)
            except (Refused, IdempotencyConflict):
                if first:  # a definite refusal of the first request: nothing runs, a corrected re-send may
                    self._clear_start(ledger, job.job_id)
                raise
            if not self._ours(job, accepted):
                if first:
                    self._clear_start(ledger, job.job_id)
                raise IdempotencyConflict(f"{request.job_id}: the remote holds another request under this id")
            return _status(self._adopt(ledger, job))

    def _put(self, job: Job, doc: Mapping[str, Any], deadline: _Deadline) -> RemoteStatus:
        status, body = self._send("submit", "PUT", self._job_path(job.job_id), deadline, doc=doc)
        if not 200 <= status < 300:
            raise _status_error("submit", status)
        return self._parse_status("submit", job.job_id, body)

    def _clear_start(self, ledger: Ledger, job_id: str) -> None:
        with contextlib.suppress(LedgerError):
            job = ledger.get_job(job_id)
            if job.state == "reserved":
                ledger.update_fields(
                    job_id, expected_version=job.version, actor=self.actor, job_token=None, result_json=None
                )

    def _adopt(self, ledger: Ledger, job: Job) -> Job:
        """`reserved -> running`: the remote knows the job and it is ours. A concurrent field update (a
        tracking run attached, a cancel request) is read and the move retried while the job is reserved."""
        for _ in range(5):
            try:
                return ledger.transition(
                    job.job_id,
                    "running",
                    expected_version=job.version,
                    actor=self.actor,
                    reason=f"accepted by the remote endpoint {self.endpoint_id}",
                    heartbeat_at=_now(),
                )
            except LedgerStale:
                job = ledger.get_job(job.job_id)
                if job.state != "reserved":
                    return job
            except (LedgerIllegal, LateResultRejected):
                break
        return ledger.get_job(job.job_id)

    def _remember(self, ledger: Ledger, job: Job, **update: Any) -> Job:
        """Add to the job's remote record (no state change); a concurrent change keeps the job as it is."""
        record = {**remote_record(job.result), **update}
        try:
            return ledger.update_fields(
                job.job_id,
                expected_version=job.version,
                actor=self.actor,
                result_json=canonical_bytes({**(job.result or {}), "remote": record}).decode(),
            )
        except LedgerStale:
            return ledger.get_job(job.job_id)

    # ------------------------------------------------------------------ looking at a job

    def _sync(self, ledger: Ledger, job: Job, deadline: _Deadline) -> Job:
        """Bring the ledger up to date with what the remote reports about one of this endpoint's jobs."""
        if job.state in TERMINAL or not self._mine(job):
            return job
        if job.state == "lost":
            return self._sync_lost(ledger, job, deadline)
        if job.state == "reserved":
            status = self._remote_status(job, deadline)
            if status is None or not self._ours(job, status):
                return job  # the submit has not arrived: a re-send of the submit sends it again
            job = self._adopt(ledger, job)
            if job.state != "running":
                return job
        if job.state != "running":
            return job
        if Budget(ledger).stopped() and not job.cancel_requested:
            job = ledger.request_cancel(job.job_id, actor=self.actor, reason=KILL_REASON)
            if job.state != "running":
                return job
        status = self._remote_status(job, deadline)
        if status is None:
            return self._end(ledger, job, "lost", reason="the remote answers that it does not know the job",
                             failure_class="lost")  # fmt: skip
        if not self._ours(job, status):
            return self._end(ledger, job, "lost", reason="the remote job is not provably ours",
                             failure_class="lost")  # fmt: skip
        if job.cancel_requested:
            if status.state in _REMOTE_RUNNING:
                grace = float(remote_record(job.result).get("grace_seconds") or 5.0)
                status = self._remote_cancel(job, grace, deadline)
                if status is None or not self._ours(job, status):
                    return self._end(ledger, job, "lost", reason="the remote job vanished during the cancel",
                                     failure_class="lost")  # fmt: skip
            why = KILL_REASON if Budget(ledger).stopped() else CANCEL_REASON
            return self._after_cancel(ledger, job, status, why)
        if status.state in _REMOTE_RUNNING:
            return job
        if status.state == "succeeded":
            return self._succeed(ledger, job, status, deadline)
        if status.state == "failed":
            return self._failed(ledger, job, status)
        if status.state == "cancelled":
            return self._end(ledger, job, "cancelled", reason="cancelled at the remote",
                             failure_class="cancelled", exit_code=status.exit_code)  # fmt: skip
        return self._end(ledger, job, "lost", reason="the remote reports the job lost", failure_class="lost")

    def _sync_lost(self, ledger: Ledger, job: Job, deadline: _Deadline) -> Job:
        """A job of this endpoint that the ledger records `lost` (for example by `factory reconcile`, which
        sees no local process): ask the remote. Work still running is left to end (or asked to stop when a
        cancel was requested); a real end is adopted (`lost -> succeeded | failed`, the moves the ledger
        allows); an end that is no result (cancelled, lost, unknown, not ours) is remembered as `final` in the
        job's remote record, so later looks do not ask again."""
        if remote_record(job.result).get("final"):
            return job
        status = self._remote_status(job, deadline)
        if status is None:
            return self._remember(ledger, job, final="unknown")
        if not self._ours(job, status):
            return self._remember(ledger, job, final="not_ours")
        if status.state in _REMOTE_RUNNING:
            if job.cancel_requested or Budget(ledger).stopped():
                grace = float(remote_record(job.result).get("grace_seconds") or 5.0)
                self._remote_cancel(job, grace, deadline)
            return job
        if job.cancel_requested or status.state in ("cancelled", "lost"):
            return self._remember(ledger, job, final=status.state)
        if status.state == "succeeded":
            return self._succeed(ledger, job, status, deadline)
        return self._failed(ledger, job, status)

    def _failed(self, ledger: Ledger, job: Job, status: RemoteStatus) -> Job:
        failure = status.failure_class if status.failure_class in REMOTE_FAILURES else "implementation_bug"
        return self._end(ledger, job, "failed", reason="the remote reported a failure",
                         failure_class=failure, exit_code=status.exit_code)  # fmt: skip

    def _after_cancel(self, ledger: Ledger, job: Job, status: RemoteStatus, why: str = CANCEL_REASON) -> Job:
        """The record of a job whose cancel was requested (`why`), once the remote reports where it is."""
        if status.state in _REMOTE_RUNNING:
            return job  # not stopped yet: the next look records the end
        if status.state == "lost":
            return self._end(
                ledger, job, "lost", reason="the remote reports the job lost", failure_class="lost"
            )
        if status.state != "cancelled":
            why = f"{why}; the remote reported {status.state} after the cancel request, not adopted"
        return self._end(ledger, job, "cancelled", reason=why, failure_class="cancelled",
                         exit_code=status.exit_code)  # fmt: skip

    def _end(
        self,
        ledger: Ledger,
        job: Job,
        state: str,
        *,
        reason: str,
        failure_class: str | None = None,
        exit_code: int | None = None,
        result: Mapping[str, Any] | None = None,
    ) -> Job:
        """Record the end (compare-and-swap). A concurrent field update (a tracking run attached) is read and
        the end retried; a change of state, or a cancel request that arrived before a success, stands."""
        for _ in range(5):
            try:
                return ledger.transition(
                    job.job_id,
                    state,
                    expected_version=job.version,
                    actor=self.actor,
                    reason=reason,
                    failure_class=failure_class,
                    exit_code=exit_code,
                    result_json={"remote": remote_record(job.result), **(result or {})},
                )
            except LedgerStale:
                fresh = ledger.get_job(job.job_id)
                if fresh.state != job.state or (
                    state == "succeeded" and fresh.cancel_requested and not job.cancel_requested
                ):
                    return fresh
                job = fresh
            except (LedgerIllegal, LateResultRejected):
                break
        return ledger.get_job(job.job_id)

    # ------------------------------------------------------------------ outputs

    def _succeed(self, ledger: Ledger, job: Job, status: RemoteStatus, deadline: _Deadline) -> Job:
        if status.exit_code not in (None, 0):
            return self._end(ledger, job, "failed", reason="the remote reported success with a nonzero exit",
                             failure_class="implementation_bug", exit_code=status.exit_code)  # fmt: skip
        outcome = self._download(job, deadline)
        if isinstance(outcome, _Refusal):
            return self._end(ledger, job, "failed", reason=f"the remote reported success but {outcome.why}",
                             failure_class=outcome.failure_class, exit_code=status.exit_code)  # fmt: skip
        files, verification = outcome
        was = " (the ledger had recorded it lost)" if job.state == "lost" else ""
        after = self._end(
            ledger,
            job,
            "succeeded",
            reason=f"the remote reported success{was}; {verification}",
            exit_code=0,
            result={"files": files, "verification": verification},
        )
        if after.state != "succeeded":  # a cancel (or another end) was recorded first: not adopted
            self._set_aside(job.job_id, "not-adopted")
        return after

    def _job_dir(self, job_id: str) -> Path:
        return self.paths.jobs / job_id

    def _set_aside(self, job_id: str, why: str) -> None:
        out = self._job_dir(job_id) / "out"
        if out.exists():
            with contextlib.suppress(OSError):
                out.rename(self._job_dir(job_id) / f"out.{why}-{uuid.uuid4().hex[:8]}")

    def _download(self, job: Job, deadline: _Deadline) -> tuple[dict[str, str], str] | _Refusal:
        """Fetch the result manifest and every output by digest, re-hash each here, and publish `out/`
        (written into a sibling temporary directory, checked with `verify_result`, then renamed). A
        transport failure raises (the job stays as it is; the next look fetches again); a refusal of the
        outputs is returned. Ledger reasons name an output by its index in the sorted manifest, never by the
        remote's text.

        File errors: an error that the output names cause on this file system (`NAME_ERRNOS`: a name or a
        segment too long, an invalid byte sequence, a file where a directory must be) is a refusal: the job
        fails and a later look does not download again. Any other `OSError` (a full disk, a read-only or
        not permitted directory, I/O) is this machine's state: it raises (`PortUnavailable` at the port), the
        job stays as it is and the next look tries again."""
        op = deadline.op
        status, body = self._send(op, "GET", self._job_path(job.job_id) + "/result", deadline)
        if status == 409 or (status == 404 and is_unknown(body, UNKNOWN_JOB, job.job_id)):
            return _Refusal("it has no result manifest", "implementation_bug")
        if not 200 <= status < 300:
            raise _status_error(f"{op} (result)", status)
        result: RemoteResult | None = None
        try:
            result = RemoteResult.model_validate(json.loads(body))
        except (ValueError, ValidationError):  # their messages may quote the body: not kept
            result = None
        if result is None or result.job_id != job.job_id:
            return _Refusal("its result manifest is malformed", "implementation_bug")
        files = dict(result.files)
        op_spec = self.operations.get(job.operation)
        if not files:
            if op_spec is not None and not op_spec.result_manifest:
                return {}, "the operation declares no outputs"
            return _Refusal("its result manifest lists no files", "implementation_bug")
        if (why := output_name_problem(list(files))) is not None:
            return _Refusal(f"its result manifest is refused ({why})", "implementation_bug")
        allowance = int(remote_record(job.result).get("output_bytes") or 1024**3)
        job_dir = self._job_dir(job.job_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        tmp = job_dir / f".out-{uuid.uuid4().hex}"
        tmp.mkdir()
        try:
            for index, (name, digest) in enumerate(sorted(files.items())):
                what = f"output {index}"
                try:
                    status, data = self._send(
                        op, "GET", "/v1/blobs/sha256/" + digest.removeprefix("sha256:"), deadline,
                        max_bytes=max(allowance, 0), blob=True,
                    )  # fmt: skip
                except _TooLarge:
                    return _Refusal(f"its outputs exceed output_bytes (at {what})", "compute_resource")
                if status == 404 and is_unknown(body=data, code=UNKNOWN_BLOB):
                    return _Refusal(f"{what} is missing at the remote", "implementation_bug")
                if not 200 <= status < 300:
                    raise _status_error(f"{op} (output)", status)
                if digest_bytes(data) != digest:
                    return _Refusal(f"{what} does not match its digest", "implementation_bug")
                allowance -= len(data)
                try:
                    _write_new(tmp / name, data)
                except OSError as exc:
                    if exc.errno in NAME_ERRNOS:
                        return _Refusal(
                            f"{what} cannot be written on this file system ({_errno_name(exc)})",
                            "implementation_bug",
                        )
                    raise
                del data
            (tmp / "result.json").write_text(json.dumps({"files": files}, sort_keys=True))
            ok, _ = verify_result(tmp)
            if not ok:
                return _Refusal("the written outputs do not verify", "implementation_bug")
            written = sorted(
                p.relative_to(tmp).as_posix()
                for p in tmp.rglob("*")
                if p.is_file() and p.name != "result.json"
            )
            if written != sorted(files):
                return _Refusal("the written outputs are not exactly the manifest's", "implementation_bug")
            self._publish(job.job_id, tmp, files)
            return files, f"{len(files)} output(s) re-hashed locally"
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def _publish(self, job_id: str, tmp: Path, files: Mapping[str, str]) -> None:
        """Rename the checked outputs to `out/`. An `out/` that holds exactly these outputs is kept (a look
        that stopped between the rename and the ledger record); any other `out/` is set aside first."""
        out = self._job_dir(job_id) / "out"
        if out.exists():
            ok, _ = verify_result(out)
            same = False
            if ok:
                with contextlib.suppress(OSError, ValueError):
                    same = json.loads((out / "result.json").read_text())["files"] == dict(files)
            if same:
                return
            self._set_aside(job_id, "stale")
        tmp.rename(out)

    # ------------------------------------------------------------------ poll, cancel, collect, reap

    def poll(self, job_id: str, *, timeout_s: float) -> ComputeStatus:
        return self._call("poll", timeout_s, lambda d: self._poll(job_id, d))

    def _poll(self, job_id: str, deadline: _Deadline) -> ComputeStatus:
        with self._ledger(deadline) as ledger, self._job_lock(job_id, deadline):
            job = self._get(ledger, job_id)
            with contextlib.suppress(OutcomeUnknown):  # an unreachable remote leaves the ledger's answer
                job = self._sync(ledger, job, deadline)
            return _status(self._get(ledger, job_id))

    def cancel(self, job_id: str, *, grace_s: float, timeout_s: float) -> ComputeStatus:
        return self._call("cancel", timeout_s, lambda d: self._cancel(job_id, grace_s, d))

    def _request_cancel_field(self, ledger: Ledger, job: Job) -> Job:
        """Write the cancel request without a state change (a job in transit, or one recorded `lost`)."""
        if job.cancel_requested:
            return job
        try:
            return ledger.update_fields(
                job.job_id, expected_version=job.version, actor=self.actor, cancel_requested=1
            )
        except LedgerStale:
            raise PortUnavailable(f"{job.job_id}: the job changed meanwhile (re-send)") from None

    def _cancel(self, job_id: str, grace_s: float, deadline: _Deadline) -> ComputeStatus:
        with self._ledger(deadline) as ledger, self._job_lock(job_id, deadline):
            job = self._get(ledger, job_id)
            mine = self._mine(job)
            if job.state == "lost" and mine:
                return _status(self._cancel_lost(ledger, job, grace_s, deadline))
            if job.state in _ENDED:
                if mine and job.state == "cancelled" and job.heartbeat_at is None:
                    with contextlib.suppress(OutcomeUnknown):  # the tombstone of a submit still in transit
                        self._remote_cancel(job, grace_s, deadline)
                return _status(job)
            if not mine:
                if job.state in ("planned", "reserved") and job.job_token is None and not job.result:
                    return _status(ledger.request_cancel(job_id, actor=self.actor, reason=CANCEL_REASON))
                raise Refused(
                    f"{job_id} is not run by the remote endpoint {self.endpoint_id}; cancel it there"
                )
            if job.state == "reserved":
                # a submit in transit: the cancel request first, then ask whether the remote knows the job
                job = self._request_cancel_field(ledger, job)
                status = self._remote_status(job, deadline)
                if status is not None and self._ours(job, status):
                    job = self._adopt(ledger, job)
                else:
                    job = ledger.request_cancel(job_id, actor=self.actor, reason=CANCEL_REASON)
                    with contextlib.suppress(OutcomeUnknown):  # a re-sent cancel tries again
                        self._remote_cancel(job, grace_s, deadline)
                    return _status(job)
                if job.state != "running":
                    return _status(job)
            job = ledger.request_cancel(job_id, actor=self.actor, reason=CANCEL_REASON)  # the request first
            if job.state != "running":
                return _status(job)
            status = self._remote_status(job, deadline)
            if status is None or not self._ours(job, status):
                why = "the remote job is unknown there or not provably ours; it was not asked to stop"
                return _status(self._end(ledger, job, "lost", reason=why, failure_class="lost"))
            status = self._stop(job, status, grace_s, deadline)
            if status is None or not self._ours(job, status):
                why = "the remote job vanished during the cancel"
                return _status(self._end(ledger, job, "lost", reason=why, failure_class="lost"))
            return _status(self._after_cancel(ledger, job, status))

    def _stop(
        self, job: Job, status: RemoteStatus, grace_s: float, deadline: _Deadline
    ) -> RemoteStatus | None:
        """Ask the remote to stop work that is running and wait until it reports an end (or the deadline)."""
        current: RemoteStatus | None = status
        if status.state in _REMOTE_RUNNING:
            current = self._remote_cancel(job, grace_s, deadline)
        while current is not None and self._ours(job, current) and current.state in _REMOTE_RUNNING:
            deadline.wait(self.poll_seconds)
            current = self._remote_status(job, deadline)
        return current

    def _cancel_lost(self, ledger: Ledger, job: Job, grace_s: float, deadline: _Deadline) -> Job:
        """A job of this endpoint the ledger records `lost`: its remote work may still run (`factory
        reconcile` sees no local process). The cancel request is written first; provably ours work is asked to
        stop and waited for. The ledger keeps `lost` (no move to `cancelled` exists from it) and remembers the
        remote's end as `final`."""
        job = self._request_cancel_field(ledger, job)
        status = self._remote_status(job, deadline)
        if status is None:
            return self._remember(ledger, job, final="unknown")
        if not self._ours(job, status):
            return self._remember(ledger, job, final="not_ours")
        status = self._stop(job, status, grace_s, deadline)
        if status is None:
            return self._remember(ledger, job, final="unknown")
        return self._remember(ledger, job, final=status.state)

    def collect(self, job_id: str, *, timeout_s: float) -> ComputeOutput:
        return self._call("collect", timeout_s, lambda d: self._collect(job_id, d))

    def _collect(self, job_id: str, deadline: _Deadline) -> ComputeOutput:
        with self._ledger(deadline) as ledger:
            while True:
                with self._job_lock(job_id, deadline):
                    job = self._sync(ledger, self._get(ledger, job_id), deadline)
                if job.state in _ENDED:
                    break
                try:
                    deadline.wait(self.poll_seconds)
                except PortTimeout:
                    raise PortTimeout(f"job {job_id} has not ended") from None
        if job.state == "cancelled":
            raise Cancelled(f"job {job_id} was cancelled")
        if job.state != "succeeded":
            raise WorkFailed(f"job {job_id} ended {job.state}: {job.failure_class}")
        out_dir = self._job_dir(job_id) / "out"
        manifest = out_dir / "result.json"
        op = self.operations.get(job.operation)
        if not manifest.is_file() and op is not None and not op.result_manifest:
            return ComputeOutput(job_id=job_id, outputs={})  # the operation declares no result manifest
        ok, why = verify_result(out_dir)
        if not ok:
            raise CorruptData(f"job {job_id}: {why}")
        try:
            files = json.loads(manifest.read_text())["files"]
            return ComputeOutput(job_id=job_id, outputs=files)
        except (OSError, ValueError, KeyError, TypeError):
            raise CorruptData(f"job {job_id}: unreadable result manifest") from None

    def reap(self, *, timeout_s: float) -> list[str]:
        return self._call("reap", timeout_s, self._reap)

    def _reap(self, deadline: _Deadline) -> list[str]:
        """Ask the remote about every job of this endpoint that is running, whose submit is in transit, or
        that the ledger records `lost` without a known remote end; record what it reports. Returns the jobs
        this call marked `lost`. A job the remote could not be asked about stays as it is (unknown is not
        gone)."""
        reaped: list[str] = []
        with self._ledger(deadline) as ledger:
            candidates = [
                j.job_id
                for j in ledger.jobs(states=("reserved", "running", "lost"))
                if self._mine(j) and not remote_record(j.result).get("final")
            ]
            for job_id in candidates:
                with self._job_lock(job_id, deadline):
                    before = ledger.get_job(job_id)
                    try:
                        after = self._sync(ledger, before, deadline)
                    except OutcomeUnknown:
                        deadline.remaining()  # past the deadline: PortTimeout
                        continue
                if after.state == "lost" and before.state != "lost":
                    reaped.append(job_id)
        return sorted(reaped)


class _TooLarge(Exception):
    """The answer is larger than the request allowed (internal; never leaves the module)."""


class _Refusal:
    """Why a reported success is not adopted, and the failure class it is recorded with."""

    def __init__(self, why: str, failure_class: str) -> None:
        self.why = why
        self.failure_class = failure_class


def _write_new(path: Path, data: bytes) -> None:
    """Write a new file (never through a link, never over an existing file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)


def _errno_name(exc: OSError) -> str:
    return errno.errorcode.get(exc.errno or 0, type(exc).__name__)


def remote_record(result: Mapping[str, Any] | None) -> dict[str, Any]:
    """The remote record of a ledger job's result (`result_json["remote"]`), or {} when it has none."""
    record = (result or {}).get("remote")
    return dict(record) if isinstance(record, Mapping) else {}


def is_unknown(body: bytes, code: str, job_id: str | None = None) -> bool:
    """The protocol's typed "not here" answer: a JSON object whose `error` is `code` (and whose `job_id` is
    `job_id`, when given). A 404 without it (a proxy, a wrong path) is not proof that the remote lacks it."""
    if len(body) > MAX_DOC_BYTES:
        return False
    try:
        doc = json.loads(body)
    except ValueError:
        return False
    if not isinstance(doc, dict) or doc.get("error") != code:
        return False
    return job_id is None or bool(doc.get("job_id") == job_id)


__all__ = [
    "ACTOR",
    "SECRET_PURPOSE",
    "UNKNOWN_BLOB",
    "UNKNOWN_JOB",
    "BearerToken",
    "RemoteComputeRunner",
    "RemoteResult",
    "RemoteSettings",
    "RemoteStatus",
    "is_unknown",
    "output_name_problem",
    "owner_digest",
    "remote_record",
    "secret_token",
]
