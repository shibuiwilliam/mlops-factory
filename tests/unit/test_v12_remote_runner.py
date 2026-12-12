"""V12: the remote ComputeRunner (`adapters.remote.compute`) over an in-memory remote service (no network).

`FakeRemote` is a `Transport`: a remote executor kept in memory that speaks the documented protocol (submit
by job id, status, cancel with tombstones, result manifest, outputs by digest), checks the bearer token,
refuses a submit that differs from the one it holds (409), and plays the conformance kit's transport faults
(stall, late answer, lost answer). The ledger is a real `.factory/control.db` in a tmp project.

- V12-S1: the ComputeRunner conformance suite (`testing.kits.ports.conformance`) passes on the remote runner;
  mutated runners fail it; outputs fetched from the remote are re-hashed locally (corrupt at the remote, in
  transit, unsafe names, over the size limit: the job fails and nothing is written); the ledger, the budget
  and the kill switch stay local and nothing of the ledger, a reservation or a permit is sent; the token never
  appears in a repr, an exception or a log record; no process is started; the composition root selects the
  runner by the operator's settings (default unchanged); `HttpTransport` round-trips over loopback.
- V12-S2: the guide says that real cloud execution is unverified until a person records a run made with the
  explicit `network` marker, and documents the protocol the module implements.
"""

from __future__ import annotations

import ast
import contextlib
import errno
import importlib.util
import json
import logging
import os
import pickle
import re
import secrets
import socket
import stat
import subprocess
import sys
import threading
import time
import traceback
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast
from urllib.parse import unquote, urlsplit

import pytest
import yaml

import mlops_factory.adapters.remote.compute as rc
from mlops_factory import composition
from mlops_factory.adapters.local import LocalComputeRunner
from mlops_factory.adapters.remote.transport import BearerToken, HttpTransport
from mlops_factory.canonical import digest_bytes, digest_json
from mlops_factory.contracts.manifests import ExecutionTarget
from mlops_factory.control.budget import STOP_FLAG, Budget
from mlops_factory.control.executor import Operation
from mlops_factory.control.ledger import Ledger
from mlops_factory.paths import FactoryPaths
from mlops_factory.ports import ComputeRunner
from mlops_factory.ports.common import Promise
from mlops_factory.ports.compute import ComputeLimits, ComputeRequest
from mlops_factory.ports.errors import (
    Cancelled,
    IdempotencyConflict,
    OutcomeUnknown,
    PortError,
    PortTimeout,
    PortUnavailable,
    Refused,
    Unsupported,
    WorkFailed,
)
from mlops_factory.testing.kits.ports.conformance import (
    JOB_ARGS,
    LIMITS_C,
    LONG_S,
    OUTPUT_BYTES,
    SUITES,
    ComputeRunnerHarness,
    NotApplicable,
    fixture_work,
    run_check,
    run_suite,
)

ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "docs" / "user" / "guides" / "plugins" / "remote-runner.md"
ADAPTER = "mlops_factory.adapters.remote.compute"
RemoteComputeRunner = rc.RemoteComputeRunner

ENDPOINT = "https://compute.example.test/api"
ENDPOINT_ID = "lab-1"
TOKEN = "v12-Bearer-TOKEN-value.0123456789"
TARGET = ExecutionTarget(kind="remote", os="linux", arch="x86_64", endpoint_id=ENDPOINT_ID)
HOLD_S = 1.5  # how long a stalled request waits when the runner gives it no limit (> TIMEOUT_BOUND_S)
HARNESS = "v12-harness"
OPERATIONS: dict[str, Operation] = {
    "train": Operation("v12.train", frozenset({"trial", "seed"}), result_manifest=True),
    "work": Operation("v12.work", frozenset(), result_manifest=True),
}
SUBMISSION_KEYS = {
    "schema_version",
    "job_id",
    "operation",
    "args",
    "positional",
    "inputs",
    "env_digest",
    "limits",
    "target",
    "device",
    "owner",
    "request_digest",
}


# ============================================================================== the in-memory remote


@dataclass
class FakeJob:
    doc: dict[str, Any]
    state: str = "running"
    exit_code: int | None = None
    failure_class: str | None = None
    files: dict[str, str] = field(default_factory=dict)


def _route(method: str, path: str) -> str:
    """The protocol route of a request path below the endpoint."""
    if path.startswith("/v1/blobs/sha256/") and method == "GET":
        return "blob"
    if path.endswith("/cancel") and method == "POST":
        return "cancel"
    if path.endswith("/result") and method == "GET":
        return "result"
    if path.startswith("/v1/jobs/"):
        return {"PUT": "submit", "GET": "status"}.get(method, "?")
    return "?"


# the port operation a kit fault hits -> the protocol route it is injected into
FAULT_ROUTES = {"submit": "submit", "poll": "status", "cancel": "cancel", "collect": "result"}


class FakeRemote:
    """A remote executor in memory behind the `Transport` protocol."""

    def __init__(self, *, endpoint: str = ENDPOINT, token: str = TOKEN) -> None:
        self.endpoint = endpoint
        self.base = urlsplit(endpoint).path.rstrip("/")
        self.token = token
        self.jobs: dict[str, FakeJob] = {}
        self.blobs: dict[str, bytes] = {}
        self.tombstones: set[str] = set()
        self.launches = 0
        self.unauthorized = 0
        self.requests: list[tuple[str, str, dict[str, str], bytes]] = []
        self.cancel_mode = "stop"  # "stop", "ignore" (keeps running), "succeed" (exits 0 late)
        self.check_cancel_owner = True
        self.statuses: dict[str, int] = {}  # route -> forced HTTP status
        self._faults: list[tuple[str, str]] = []
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        return "FakeRemote()"

    # ------------------------------------------------------------------ faults and the work

    def arm(self, fault: str, route: str) -> None:
        with self._lock:
            self._faults.append((fault, route))

    def disarm(self, fault: str, route: str) -> None:
        with self._lock:
            self._faults = [(f, r) for f, r in self._faults if (f, r) != (fault, route)]

    def _take(self, route: str) -> str | None:
        with self._lock:
            for i, (fault, r) in enumerate(self._faults):
                if r == route:
                    del self._faults[i]
                    return fault
        return None

    def complete(self, job_id: str, outputs: Mapping[str, bytes]) -> None:
        """The work exits 0 with these outputs (also after a cancel: a remote that reports a late success)."""
        job = self.jobs[job_id]
        for data in outputs.values():
            self.blobs[digest_bytes(data)] = bytes(data)
        job.files = {name: digest_bytes(data) for name, data in outputs.items()}
        job.state, job.exit_code = "succeeded", 0

    def fail(self, job_id: str, failure_class: str, exit_code: int = 3) -> None:
        job = self.jobs[job_id]
        job.state, job.failure_class, job.exit_code = "failed", failure_class, exit_code

    def forget(self, job_id: str) -> None:
        """The remote loses the job (its host died): it answers 404 from now on."""
        del self.jobs[job_id]

    # ------------------------------------------------------------------ the protocol

    def send(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes,
        timeout_s: float,
        max_bytes: int,
    ) -> tuple[int, Mapping[str, str], bytes]:
        assert timeout_s > 0
        assert url.startswith(self.endpoint + "/"), url
        parts = urlsplit(url)
        path = parts.path[len(self.base) :]
        route = _route(method, path)
        self.requests.append((method, path, dict(headers), bytes(body)))
        fault = self._take(route)
        if fault == "stall":  # no answer, nothing applied
            time.sleep(min(timeout_s, HOLD_S))
            raise TimeoutError("stalled")
        if headers.get("authorization") != f"Bearer {self.token}":
            self.unauthorized += 1
            status, rbody = 401, json.dumps({"error": "unauthorized", "got": headers.get("authorization")})
            return status, {}, rbody.encode()
        if route in self.statuses:
            return self.statuses[route], {}, b'{"error": "forced"}'
        with self._lock:
            status, data = self._serve(route, method, path, body)
        if fault == "late":  # applied, then the answer comes too late
            time.sleep(min(timeout_s, HOLD_S))
            raise TimeoutError("late")
        if fault == "lose":  # applied, then the connection breaks
            raise ConnectionResetError("lost")
        if len(data) > max_bytes:
            raise ValueError("the response is larger than the limit")
        return status, {"content-type": "application/json"}, data

    def _status(self, job_id: str) -> bytes:
        job = self.jobs[job_id]
        return json.dumps(
            {
                "schema_version": "factory.remote-job-status/v1",
                "job_id": job_id,
                "remote_job_id": f"r-{job_id}",
                "state": job.state,
                "owner": job.doc["owner"],
                "request_digest": job.doc["request_digest"],
                "exit_code": job.exit_code,
                "failure_class": job.failure_class,
                "extra": "ignored by the runner",
            }
        ).encode()

    @staticmethod
    def _unknown(job_id: str) -> bytes:
        """The protocol's typed "not here" answer."""
        return json.dumps({"error": "unknown_job", "job_id": job_id}).encode()

    def _serve(self, route: str, method: str, path: str, body: bytes) -> tuple[int, bytes]:
        if route == "blob":
            digest = "sha256:" + path.rsplit("/", 1)[1]
            return (200, self.blobs[digest]) if digest in self.blobs else (404, b'{"error": "unknown_blob"}')
        job_id = unquote(path.split("/")[3])
        if route == "submit":
            doc = json.loads(body)
            if job_id in self.tombstones:
                return 409, b'{"error": "cancelled before it arrived"}'
            held = self.jobs.get(job_id)
            if held is None:
                self.jobs[job_id] = FakeJob(doc=doc)
                self.launches += 1
                return 201, self._status(job_id)
            same = (held.doc["owner"], held.doc["request_digest"]) == (doc["owner"], doc["request_digest"])
            return (200, self._status(job_id)) if same else (409, b'{"error": "another request"}')
        if route == "cancel":
            doc = json.loads(body)
            held = self.jobs.get(job_id)
            if held is None:
                self.tombstones.add(job_id)
                return 404, self._unknown(job_id)
            if self.check_cancel_owner and doc.get("owner") != held.doc["owner"]:
                return 409, b'{"error": "not your job"}'
            if held.state in ("queued", "running"):
                if self.cancel_mode == "stop":
                    held.state, held.exit_code, held.failure_class = "cancelled", -15, "cancelled"
                elif self.cancel_mode == "succeed":
                    self.complete(job_id, {"late.bin": b"late result"})
            return 200, self._status(job_id)
        if job_id not in self.jobs:
            return 404, self._unknown(job_id)
        if route == "status":
            return 200, self._status(job_id)
        if route == "result":
            held = self.jobs[job_id]
            if held.state != "succeeded":
                return 409, b'{"error": "not succeeded"}'
            doc = {"schema_version": "factory.remote-result/v1", "job_id": job_id, "files": held.files}
            return 200, json.dumps(doc).encode()
        return 405, b"{}"

    # ------------------------------------------------------------------ inspection

    def submissions(self) -> list[dict[str, Any]]:
        return [json.loads(b) for m, p, _, b in self.requests if m == "PUT"]


def make_runner(
    paths: FactoryPaths,
    fake: Any,
    *,
    runner: type[Any] = RemoteComputeRunner,
    token: Callable[[], BearerToken] | None = None,
    operations: Mapping[str, Operation] = OPERATIONS,
) -> Any:
    return runner(
        paths,
        operations,
        endpoint_id=ENDPOINT_ID,
        endpoint=ENDPOINT,
        target=TARGET,
        token=token or (lambda: BearerToken(TOKEN)),
        transport=fake,
        poll_seconds=0.02,
    )


class _LateCalls:
    """The harness's call seam for a late answer (as P06's `FaultyCalls`): the call is applied in full (with a
    long limit), then its answer is held until the caller's limit has passed. The applied work is the
    fixture's (`fixture_work`), not the runner's: on a loaded machine the runner's ledger work before the PUT
    can take longer than the kit's short limit, which would then stop the request before it is sent."""

    late: set[str]
    stalled: set[str]
    disarm: Callable[[str], None]

    def _call(self, op: str, timeout_s: float, fn: Callable[[Any], Any]) -> Any:
        if op in self.stalled:  # the stall is in the transport; a call that timed out before it sent the
            self.stalled.discard(op)  # request (a loaded machine) must not leave it armed for the next call
            try:
                return super()._call(op, timeout_s, fn)  # type: ignore[misc]
            finally:
                self.disarm(op)
        if op not in self.late:
            return super()._call(op, timeout_s, fn)  # type: ignore[misc]
        self.late.discard(op)
        started = time.monotonic()
        with contextlib.suppress(PortError):
            super()._call(op, LONG_S, fn)  # type: ignore[misc]
        fixture_work(time.monotonic() - started)
        time.sleep(timeout_s)
        raise PortTimeout(f"{op}: the answer came after the limit")


class RemoteH:
    """The conformance harness: a tmp project with its own ledger and a `FakeRemote`. Faults are injected
    into the transport (into the protocol route of the port operation; a late answer at the call seam,
    `_LateCalls`), effects are the jobs the remote
    launched, `restart` builds a new runner over the same ledger and remote."""

    def __init__(
        self, root: Path, *, runner: type[Any] = RemoteComputeRunner, fake: FakeRemote | None = None
    ):
        self.paths = FactoryPaths(root)
        self.fake = fake or FakeRemote()
        self._runner = runner
        self.late: set[str] = set()
        self.stalled: set[str] = set()
        self._port = self._new()

    def _new(self) -> Any:
        cls = type(f"Late{self._runner.__name__}", (_LateCalls, self._runner), {})
        port = make_runner(self.paths, self.fake, runner=cls)
        port.late = self.late
        port.stalled = self.stalled
        port.disarm = lambda op: self.fake.disarm("stall", FAULT_ROUTES[op])
        return port

    @property
    def port(self) -> ComputeRunner:
        return cast(ComputeRunner, self._port)

    def ledger(self) -> Ledger:
        return Ledger(self.paths.control_db)

    def job(self, job_id: str) -> Any:
        with contextlib.closing(self.ledger()) as led:
            return led.get_job(job_id)

    def stall_next(self, op: str) -> None:
        self.fake.arm("stall", FAULT_ROUTES[op])
        self.stalled.add(op)

    def late_next(self, op: str) -> None:
        self.late.add(op)

    def lose_next(self, op: str) -> None:
        self.fake.arm("lose", FAULT_ROUTES[op])

    def restart(self) -> None:
        self._port = self._new()

    def effects(self, kind: str) -> int:
        return self.fake.launches if kind == "launch" else 0

    def add_job(
        self,
        job_id: str,
        operation: str,
        *,
        args: Mapping[str, str | int | float] | None = None,
        positional: Sequence[str] = (),
        reserved: bool = True,
    ) -> None:
        payload = {"args": dict(args or {}), "positional": list(positional)}
        with contextlib.closing(self.ledger()) as led:
            job, _ = led.submit_job(operation, f"conformance-{job_id}", payload, actor=HARNESS)
            led.conn.execute("UPDATE jobs SET job_id=? WHERE job_id=?", (job_id, job.job_id))
            if reserved:
                led.transition(job_id, "reserved", expected_version=0, actor=HARNESS, reason="harness")

    def set_stop(self, on: bool) -> None:
        with contextlib.closing(self.ledger()) as led:
            Budget(led).set_flag(STOP_FLAG, "1" if on else "0", actor=HARNESS, reason="harness")

    def complete(self, job_id: str, outputs: Mapping[str, bytes]) -> None:
        self.fake.complete(job_id, outputs)

    def corrupt_output(self, job_id: str) -> None:
        out = self.paths.jobs / job_id / "out"
        first = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "result.json")[0]
        first.write_bytes(first.read_bytes() + b"\x00")

    def disown(self, job_id: str) -> None:
        """Nothing proves the remote job ours any more: the owner in the job's remote record no longer
        matches the one the remote holds."""
        with contextlib.closing(self.ledger()) as led:
            job = led.get_job(job_id)
            result = dict(job.result or {})
            result["remote"] = {**result["remote"], "owner": rc.owner_digest(secrets.token_hex(16))}
            led.update_fields(
                job_id, expected_version=job.version, actor=HARNESS, result_json=json.dumps(result)
            )

    def abandon(self, job_id: str) -> None:
        """The remote loses the work (its host died): nobody will report its end."""
        self.fake.forget(job_id)


_TYPED: type[ComputeRunnerHarness] = RemoteH  # checked by the type checkers: a harness of the suite


def _checks() -> Iterator[str]:
    yield "basics"
    for promise, check in SUITES["ComputeRunner"].promises.items():
        if not isinstance(check, NotApplicable):
            yield promise


def _request(job_id: str = "job-1", **update: Any) -> ComputeRequest:
    request = ComputeRequest(
        job_id=job_id, operation="train", args=JOB_ARGS, positional=("fraud_demo",), limits=LIMITS_C
    )
    return request.model_copy(update=update)


def _started(h: RemoteH, job_id: str = "job-1", **update: Any) -> ComputeRequest:
    h.add_job(job_id, "train", args=JOB_ARGS, positional=("fraud_demo",))
    request = _request(job_id, **update)
    assert h.port.submit(request, timeout_s=LONG_S).state == "running"
    return request


def _events(h: RemoteH, job_id: str) -> list[dict[str, Any]]:
    with contextlib.closing(h.ledger()) as led:
        return led.events(job_id)


# ============================================================================== V12-S1: the conformance suite


@pytest.mark.parametrize("check", list(_checks()))
def test_v12_s1_the_remote_runner_passes_each_check_of_the_computerunner_suite(
    check: str, tmp_path: Path
) -> None:
    suite = SUITES["ComputeRunner"]
    fn = suite.basics if check == "basics" else suite.promises[cast(Promise, check)]
    assert not isinstance(fn, NotApplicable)
    h = RemoteH(tmp_path / "project")
    run_check(fn, h, tmp_path)
    assert h.fake.unauthorized == 0, "every request carried the bearer token"


def test_v12_s1_run_suite_reports_no_failure_and_no_unsupported_capability(tmp_path: Path) -> None:
    def make() -> RemoteH:
        return RemoteH(tmp_path / f"project-{uuid.uuid4().hex[:8]}")

    report = run_suite(SUITES["ComputeRunner"], make, tmp_path)
    assert (report.failures, report.unsupported) == ([], [])


class _TrustingCollect(RemoteComputeRunner):  # type: ignore[misc, valid-type]
    """Mutation: collect returns the digests the ledger recorded and never re-hashes `out/`."""

    def _collect(self, job_id: str, deadline: Any) -> Any:
        with self._ledger(deadline) as ledger:
            while True:
                job = self._sync(ledger, self._get(ledger, job_id), deadline)
                if job.state in ("succeeded", "failed", "cancelled", "lost"):
                    break
                deadline.wait(self.poll_seconds)
        return rc.ComputeOutput(job_id=job_id, outputs=job.result["files"])


class _ForgetfulSubmit(RemoteComputeRunner):  # type: ignore[misc, valid-type]
    """Mutation: a submit whose answer was lost forgets that it was sent (clears the token and the marker)."""

    def _submit(self, request: ComputeRequest, deadline: Any) -> Any:
        try:
            return super()._submit(request, deadline)
        except OutcomeUnknown:
            with contextlib.closing(Ledger(self.paths.control_db)) as ledger:
                self._clear_start(ledger, request.job_id)
            raise


class _TrustingOwner(RemoteComputeRunner):  # type: ignore[misc, valid-type]
    """Mutation: every remote job counts as ours (the owner digest is not compared)."""

    def _ours(self, job: Any, status: Any) -> bool:
        return True


class _NoDeadline(rc._Deadline):
    """Mutation (patched into the module): each request gets a long limit, not the time that is left."""

    def remaining(self) -> float:
        return 60.0


@pytest.mark.parametrize(
    ("check", "mutation", "expected"),
    [
        ("corrupt", "trusting_collect", "collect of corrupt outputs: returned"),
        ("lost_response", "forgetful_submit", "poll does not confirm the start"),
        ("cancel", "trusting_owner", "not provably ours ended cancelled, not lost"),
        ("timeout", "no_deadline", "stalled submit: timed out after"),
    ],
)
def test_v12_s1_the_checks_reach_the_remote_runner_and_catch_a_broken_one(
    check: str, mutation: str, expected: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner: type[Any] = RemoteComputeRunner
    fake = FakeRemote()
    if mutation == "trusting_collect":
        runner = _TrustingCollect
    elif mutation == "forgetful_submit":
        runner = _ForgetfulSubmit
    elif mutation == "trusting_owner":
        runner = _TrustingOwner
        fake.check_cancel_owner = False  # a lax remote: only the runner's own check protects the work
    else:
        monkeypatch.setattr(rc, "_Deadline", _NoDeadline)
    fn = SUITES["ComputeRunner"].promises[cast(Promise, check)]
    assert not isinstance(fn, NotApplicable)
    with pytest.raises(AssertionError, match=expected):
        run_check(fn, RemoteH(tmp_path / "project", runner=runner, fake=fake), tmp_path)


# ========================================================================= V12-S1: outputs are re-verified


def _no_out(h: RemoteH, job_id: str = "job-1") -> None:
    job_dir = h.paths.jobs / job_id
    assert not (job_dir / "out").exists(), "outputs of a refused success were published"
    leftovers = sorted(p.name for p in job_dir.iterdir()) if job_dir.is_dir() else []
    assert leftovers == [], f"the job directory keeps {leftovers}"


def test_v12_s1_outputs_corrupted_at_the_remote_fail_the_job_and_nothing_is_written(tmp_path: Path) -> None:
    h = RemoteH(tmp_path)
    _started(h)
    h.fake.complete("job-1", OUTPUT_BYTES)
    h.fake.blobs[digest_bytes(OUTPUT_BYTES["model.bin"])] = b"tampered weights"
    with pytest.raises(WorkFailed, match="implementation_bug"):
        h.port.collect("job-1", timeout_s=LONG_S)
    job = h.job("job-1")
    assert (job.state, job.failure_class) == ("failed", "implementation_bug")
    assert any("does not match its digest" in r for r in _reasons(h, "job-1"))
    _no_out(h)


def _reasons(h: RemoteH, job_id: str) -> list[str]:
    return [str(e["detail"].get("reason", "")) for e in _events(h, job_id)]


class _Flipping:
    """A transport that flips one byte of every output it downloads (the remote holds good bytes)."""

    def __init__(self, inner: FakeRemote) -> None:
        self.inner = inner

    def send(self, method: str, url: str, headers: Mapping[str, str], body: bytes, timeout_s: float,
             max_bytes: int) -> tuple[int, Mapping[str, str], bytes]:  # fmt: skip
        status, rheaders, rbody = self.inner.send(method, url, headers, body, timeout_s, max_bytes)
        if "/v1/blobs/" in url and rbody:
            rbody = bytes([rbody[0] ^ 0x01]) + rbody[1:]
        return status, rheaders, rbody


def test_v12_s1_outputs_corrupted_in_transit_fail_the_job_and_nothing_is_written(tmp_path: Path) -> None:
    fake = FakeRemote()
    h = RemoteH(tmp_path, fake=fake)
    _started(h)
    fake.complete("job-1", OUTPUT_BYTES)
    flipping = make_runner(h.paths, _Flipping(fake))
    with pytest.raises(WorkFailed):
        flipping.collect("job-1", timeout_s=LONG_S)
    assert h.job("job-1").failure_class == "implementation_bug"
    assert h.port.poll("job-1", timeout_s=LONG_S).state == "failed", "a later look does not revive it"
    _no_out(h)


@pytest.mark.parametrize(
    "names",
    [
        {"../escape.bin": b"x"},
        {"/abs.bin": b"x"},
        {"a/../b.bin": b"x"},
        {"result.json": b"{}"},
        {".hidden/x": b"x"},
        {"Model.bin": b"upper", "model.bin": b"lower"},
        {"a": b"file", "a/b": b"under"},
        {"dir\\x": b"backslash"},
    ],
    ids=["dotdot", "absolute", "inner-dotdot", "manifest", "hidden", "case", "file-dir", "backslash"],
)
def test_v12_s1_unsafe_output_names_are_refused_and_nothing_is_written(
    names: dict[str, bytes], tmp_path: Path
) -> None:
    h = RemoteH(tmp_path / "project")
    _started(h)
    h.fake.complete("job-1", names)
    with pytest.raises(WorkFailed):
        h.port.collect("job-1", timeout_s=LONG_S)
    assert h.job("job-1").failure_class == "implementation_bug"
    _no_out(h)
    assert not (tmp_path / "escape.bin").exists() and not (tmp_path / "project" / "escape.bin").exists()


def test_v12_s1_outputs_over_the_output_limit_fail_with_compute_resource(tmp_path: Path) -> None:
    h = RemoteH(tmp_path)
    limits = ComputeLimits(wall_seconds=60, rss_bytes=1 << 30, output_bytes=10)
    _started(h, limits=limits)
    h.fake.complete("job-1", {"a.bin": b"123456", "b.bin": b"7890123"})  # 13 bytes > 10
    with pytest.raises(WorkFailed, match="compute_resource"):
        h.port.collect("job-1", timeout_s=LONG_S)
    _no_out(h)


def test_v12_s1_a_remote_failure_is_recorded_with_its_class_and_an_unknown_class_is_a_bug(
    tmp_path: Path,
) -> None:
    h = RemoteH(tmp_path)
    _started(h, "job-1")
    _started(h, "job-2")
    h.fake.fail("job-1", "compute_resource", exit_code=137)
    h.fake.fail("job-2", "approved_by_the_remote", exit_code=1)
    for job_id in ("job-1", "job-2"):
        with pytest.raises(WorkFailed):
            h.port.collect(job_id, timeout_s=LONG_S)
    assert (h.job("job-1").failure_class, h.job("job-1").exit_code) == ("compute_resource", 137)
    assert h.job("job-2").failure_class == "implementation_bug"


def test_v12_s1_a_success_reported_after_the_cancel_request_is_not_adopted(tmp_path: Path) -> None:
    h = RemoteH(tmp_path)
    _started(h)
    h.fake.cancel_mode = "succeed"  # the work exits 0 with a result when it is asked to stop
    status = h.port.cancel("job-1", grace_s=0.1, timeout_s=LONG_S)
    assert status.state == "cancelled"
    assert h.fake.jobs["job-1"].state == "succeeded", "the remote did report a success"
    with pytest.raises(Cancelled):
        h.port.collect("job-1", timeout_s=LONG_S)
    assert not any(m == "GET" and p.endswith("/result") for m, p, _, _ in h.fake.requests)
    _no_out(h)


def test_v12_s1_a_cancel_waits_for_the_remote_and_times_out_while_it_runs(tmp_path: Path) -> None:
    h = RemoteH(tmp_path)
    _started(h)
    h.fake.cancel_mode = "ignore"
    with pytest.raises(PortTimeout):
        h.port.cancel("job-1", grace_s=0.1, timeout_s=0.3)
    job = h.job("job-1")
    assert (job.state, job.cancel_requested) == ("running", True), "the cancel request was written first"
    h.fake.jobs["job-1"].state = "cancelled"
    assert h.port.cancel("job-1", grace_s=0.1, timeout_s=LONG_S).state == "cancelled"


def test_v12_s1_a_cancel_of_a_submit_in_transit_leaves_a_tombstone(tmp_path: Path) -> None:
    h = RemoteH(tmp_path)
    h.add_job("job-1", "train", args=JOB_ARGS, positional=("fraud_demo",))
    h.fake.arm("stall", "submit")
    with pytest.raises(PortTimeout):
        h.port.submit(_request(), timeout_s=0.05)
    assert h.job("job-1").state == "reserved" and h.job("job-1").job_token is not None
    h.fake.statuses["status"] = 503  # the remote cannot be asked: the cancel request is recorded first
    with pytest.raises(PortUnavailable):
        h.port.cancel("job-1", grace_s=0.1, timeout_s=LONG_S)
    assert (h.job("job-1").state, h.job("job-1").cancel_requested) == ("reserved", True)
    with pytest.raises(Refused, match="cancel of this job was requested"):
        h.port.submit(_request(), timeout_s=LONG_S)
    del h.fake.statuses["status"]
    assert h.port.cancel("job-1", grace_s=0.1, timeout_s=LONG_S).state == "cancelled"
    assert "job-1" in h.fake.tombstones
    late = h.fake.submissions()[-1]  # the stalled request arrives late at the remote
    status, _, _ = h.fake.send(
        "PUT", ENDPOINT + "/v1/jobs/job-1", {"authorization": f"Bearer {TOKEN}"},
        json.dumps(late).encode(), LONG_S, 1 << 20,
    )  # fmt: skip
    assert status == 409 and h.fake.launches == 0
    assert h.port.submit(_request(), timeout_s=LONG_S).state == "cancelled"


# ============================================================================== V12-S1: what stays local


def test_v12_s1_the_ledger_budget_and_permits_stay_local(tmp_path: Path) -> None:
    h = RemoteH(tmp_path)
    h.add_job("job-1", "train", args=JOB_ARGS, positional=("fraud_demo",))
    with contextlib.closing(h.ledger()) as led:
        job = led.get_job("job-1")
        led.update_fields("job-1", expected_version=job.version, actor=HARNESS, reservation_id="res-v12-7f3a")
        budget_before = _budget_rows(led)
    inputs = {"train.parquet": digest_bytes(b"train rows")}
    env = digest_bytes(b"linux image facts")
    request = _request(inputs=inputs, env_digest=env)
    assert h.port.submit(request, timeout_s=LONG_S).state == "running"
    h.fake.complete("job-1", OUTPUT_BYTES)
    out = h.port.collect("job-1", timeout_s=LONG_S)
    assert out.outputs == {k: digest_bytes(v) for k, v in OUTPUT_BYTES.items()}
    assert {k: (h.paths.jobs / "job-1" / "out" / k).read_bytes() for k in OUTPUT_BYTES} == OUTPUT_BYTES

    job = h.job("job-1")
    token = job.job_token
    assert token is not None
    sent = h.fake.submissions()
    assert len(sent) == 1 and set(sent[0]) == SUBMISSION_KEYS
    doc = sent[0]
    assert doc["inputs"] == inputs and doc["env_digest"] == env
    assert doc["target"] == TARGET.model_dump(mode="json") and doc["device"] == "cpu"
    assert doc["owner"] == rc.owner_digest(token) == rc.remote_record(job.result)["owner"] != token
    assert doc["request_digest"] == digest_json(
        {k: v for k, v in doc.items() if k not in ("owner", "request_digest")}
    )
    for method, path, headers, body in h.fake.requests:
        text = body.decode() + path + json.dumps({k: v for k, v in headers.items() if k != "authorization"})
        for local in (
            str(h.paths.root),
            "control.db",
            ".factory",
            "res-v12-7f3a",
            token,
            "permit",
            "holdout",
        ):
            assert local not in text, f"{method} {path} carries {local!r}"
        assert set(headers) <= {"accept", "authorization", "content-type"}
        assert headers["authorization"] == f"Bearer {TOKEN}"

    assert job.reservation_id == "res-v12-7f3a", "the runner left the reservation alone"
    assert job.external_run_id is None, "the runner never touches external_run_id (the MLflow run id)"
    assert rc.remote_record(job.result)["endpoint_id"] == ENDPOINT_ID
    with contextlib.closing(h.ledger()) as led:
        assert _budget_rows(led) == budget_before, "the runner wrote a budget, reservation, charge or flag"
        assert led.verify_chain() == [], "the ledger's hash chain is intact"
    moves = [
        (e["from_state"], e["to_state"], e["actor"]) for e in _events(h, "job-1") if e["kind"] == "transition"
    ]
    assert moves[-2:] == [("reserved", "running", rc.ACTOR), ("running", "succeeded", rc.ACTOR)]


def _budget_rows(led: Ledger) -> dict[str, list[tuple[Any, ...]]]:
    """Every row of the ledger's budget tables (budgets, reservations, charges, flags)."""
    return {
        table: [tuple(r) for r in led.conn.execute(f"SELECT * FROM {table}").fetchall()]
        for table in ("budgets", "reservations", "charges", "flags")
    }


def test_v12_s1_the_kill_switch_reaches_running_remote_work_at_the_next_look(tmp_path: Path) -> None:
    h = RemoteH(tmp_path)
    _started(h)
    h.set_stop(True)
    assert h.port.poll("job-1", timeout_s=LONG_S).state == "cancelled"
    assert any(m == "POST" and p.endswith("/cancel") for m, p, _, _ in h.fake.requests)
    assert h.fake.jobs["job-1"].state == "cancelled"
    assert any("kill switch" in r for r in _reasons(h, "job-1"))


def test_v12_s1_a_resubmit_that_differs_in_inputs_or_limits_is_an_idempotency_conflict(
    tmp_path: Path,
) -> None:
    h = RemoteH(tmp_path)
    _started(h)
    other_limits = ComputeLimits(wall_seconds=61, rss_bytes=1 << 30)
    for changed in (_request(inputs={"x": digest_bytes(b"x")}), _request(limits=other_limits)):
        with pytest.raises(IdempotencyConflict):
            h.port.submit(changed, timeout_s=LONG_S)
    assert h.fake.launches == 1 and len(h.fake.submissions()) == 1


def test_v12_s1_the_local_runner_leaves_remote_jobs_to_the_remote_runner(tmp_path: Path) -> None:
    h = RemoteH(tmp_path)
    _started(h)
    local = LocalComputeRunner(h.paths, OPERATIONS, reap_settle_s=0.05)
    assert local.reap(timeout_s=LONG_S) == []
    assert h.job("job-1").state == "running", "the local reap concluded a remote job"
    h.fake.forget("job-1")
    assert h.port.reap(timeout_s=LONG_S) == ["job-1"]


def test_v12_s1_a_remote_runner_of_another_endpoint_leaves_the_job_alone(tmp_path: Path) -> None:
    h = RemoteH(tmp_path)
    _started(h)
    other = RemoteComputeRunner(
        h.paths, OPERATIONS, endpoint_id="lab-2", endpoint=ENDPOINT,
        target=ExecutionTarget(kind="remote", os="linux", arch="x86_64", endpoint_id="lab-2"),
        token=lambda: BearerToken(TOKEN), transport=FakeRemote(), poll_seconds=0.02,
    )  # fmt: skip
    assert other.reap(timeout_s=LONG_S) == []
    assert other.submit(_request(), timeout_s=LONG_S).state == "running"
    with pytest.raises(Refused):
        other.cancel("job-1", grace_s=0.1, timeout_s=LONG_S)
    assert h.job("job-1").state == "running"
    # a submit in transit to lab-1 (its token cleared, as `factory reconcile` does) is not re-sent to lab-2
    h.add_job("job-2", "train", args=JOB_ARGS, positional=("fraud_demo",))
    h.fake.arm("lose", "submit")
    with pytest.raises(PortUnavailable):
        h.port.submit(_request("job-2"), timeout_s=LONG_S)
    _clear_token(h, "job-2")
    with pytest.raises(Refused, match="sent to another remote endpoint"):
        other.submit(_request("job-2"), timeout_s=LONG_S)
    assert other._transport.requests == [], "lab-2 was never asked"


def _clear_token(h: RemoteH, job_id: str) -> None:
    with contextlib.closing(h.ledger()) as led:
        job = led.get_job(job_id)
        led.update_fields(job_id, expected_version=job.version, actor=HARNESS, job_token=None)


def _reconcile(h: RemoteH) -> None:
    """Today's `factory reconcile` (W04's `Controller.reconcile`, unchanged) over the harness's ledger."""
    from mlops_factory.control.dispatch import Controller
    from mlops_factory.control.executor import Executor
    from mlops_factory.control.operations import registry

    h.paths.ensure()
    with contextlib.closing(h.ledger()) as led:
        budget = Budget(led)
        ctl = Controller(
            led, budget, Executor(led, h.paths, registry(), stop_flag=budget.stopped), owner="cli"
        )
        ctl.reconcile()


def test_v12_s1_factory_reconcile_leaves_remote_jobs_recoverable(tmp_path: Path) -> None:
    h = RemoteH(tmp_path)
    _started(h, "job-1")  # will succeed after reconcile marked it lost
    _started(h, "job-3")  # will be cancelled after reconcile marked it lost
    h.add_job("job-2", "train", args=JOB_ARGS, positional=("fraud_demo",))
    h.fake.arm("lose", "submit")  # applied at the remote, the answer lost: reserved with its token
    with pytest.raises(PortUnavailable):
        h.port.submit(_request("job-2"), timeout_s=LONG_S)
    owner_before = rc.remote_record(h.job("job-2").result)["owner"]
    _reconcile(h)
    assert (h.job("job-1").state, h.job("job-3").state) == ("lost", "lost"), "reconcile sees no process"
    assert h.job("job-2").job_token is None, "reconcile requeued the in-transit job"

    # the in-transit job: re-sent with the recorded owner, the same remote job
    assert h.port.submit(_request("job-2"), timeout_s=LONG_S).state == "running"
    assert h.fake.submissions()[-1]["owner"] == owner_before and h.fake.launches == 3

    # a lost job whose remote work is still running stays lost; its real end is adopted
    assert h.port.poll("job-1", timeout_s=LONG_S).state == "lost"
    h.fake.complete("job-1", OUTPUT_BYTES)
    assert h.port.poll("job-1", timeout_s=LONG_S).state == "succeeded"
    out = h.port.collect("job-1", timeout_s=LONG_S)
    assert out.outputs == {k: digest_bytes(v) for k, v in OUTPUT_BYTES.items()}

    # a cancel of a lost job reaches the remote work; the ledger keeps lost and remembers the end
    assert h.port.cancel("job-3", grace_s=0.1, timeout_s=LONG_S).state == "lost"
    assert h.fake.jobs["job-3"].state == "cancelled", "the remote work was not stopped"
    assert rc.remote_record(h.job("job-3").result)["final"] == "cancelled"

    def asked() -> int:
        return sum(1 for _, path, _, _ in h.fake.requests if path.startswith("/v1/jobs/job-3"))

    before = asked()
    assert h.port.reap(timeout_s=LONG_S) == [] and asked() == before, "a final job is not asked again"
    h.fake.complete("job-3", {"late.bin": b"late"})
    assert h.port.poll("job-3", timeout_s=LONG_S).state == "lost", "a success after the cancel is not adopted"

    # the kill switch reaches the remote work of a lost job
    _started(h, "job-4")
    _reconcile(h)
    h.set_stop(True)
    assert h.port.poll("job-4", timeout_s=LONG_S).state == "lost"
    assert h.fake.jobs["job-4"].state == "cancelled"
    # reconcile settles nothing of a lost job; the remote's record survives every end
    for job_id in ("job-1", "job-3", "job-4"):
        assert rc.remote_record(h.job(job_id).result)["endpoint_id"] == ENDPOINT_ID


def test_v12_s1_the_mlflow_run_id_in_external_run_id_survives_the_remote_run(tmp_path: Path) -> None:
    from mlops_factory.tracking.mlflow_adapter import attach_run

    h = RemoteH(tmp_path)
    h.add_job("job-1", "train", args=JOB_ARGS, positional=("fraud_demo",))
    h.add_job("job-2", "train", args=JOB_ARGS, positional=("fraud_demo",))
    with contextlib.closing(h.ledger()) as led:
        assert attach_run(led, "job-1", "run-before", actor=HARNESS)
    for job_id in ("job-1", "job-2"):
        assert h.port.submit(_request(job_id), timeout_s=LONG_S).state == "running"
    with contextlib.closing(h.ledger()) as led:
        assert attach_run(led, "job-2", "run-after", actor=HARNESS), "attach after the submit works"
        assert not attach_run(led, "job-1", "run-before", actor=HARNESS)
    for job_id in ("job-1", "job-2"):
        assert h.port.poll(job_id, timeout_s=LONG_S).state == "running"
        h.fake.complete(job_id, OUTPUT_BYTES)
        h.port.collect(job_id, timeout_s=LONG_S)
    assert (h.job("job-1").external_run_id, h.job("job-2").external_run_id) == ("run-before", "run-after")
    assert h.job("job-2").state == "succeeded"


def test_v12_s1_a_bare_404_is_no_proof_that_the_remote_lost_the_job(tmp_path: Path) -> None:
    h = RemoteH(tmp_path)
    _started(h)
    h.fake.statuses["status"] = 404  # a misrouted proxy: 404 without the typed answer
    assert h.port.poll("job-1", timeout_s=LONG_S).state == "running"
    assert h.port.reap(timeout_s=LONG_S) == []
    with pytest.raises(PortUnavailable, match="typed answer"):
        h.port.collect("job-1", timeout_s=LONG_S)
    with pytest.raises(PortUnavailable):
        h.port.cancel("job-1", grace_s=0.1, timeout_s=LONG_S)
    job = h.job("job-1")
    assert (job.state, job.cancel_requested) == ("running", True), "the cancel request stays for a re-send"
    assert h.fake.jobs["job-1"].state == "running"
    del h.fake.statuses["status"]
    assert h.port.cancel("job-1", grace_s=0.1, timeout_s=LONG_S).state == "cancelled"
    assert rc.is_unknown(b'{"error": "unknown_job", "job_id": "job-1"}', rc.UNKNOWN_JOB, "job-1")
    assert not rc.is_unknown(b'{"error": "unknown_job", "job_id": "job-2"}', rc.UNKNOWN_JOB, "job-1")
    assert not rc.is_unknown(b"<html>Not Found</html>", rc.UNKNOWN_JOB, "job-1")


@pytest.mark.parametrize(
    "name",
    ["a" * 256, "dir/" + "b" * 256, "line\nbreak.bin", "esc\x1b[31m.bin", "nul\x00.bin", "rtl\u202e.bin"],
    ids=["long", "long-segment", "newline", "escape", "nul", "bidi"],
)
def test_v12_s1_long_segments_and_control_characters_fail_the_job_once(name: str, tmp_path: Path) -> None:
    h = RemoteH(tmp_path)
    _started(h)
    h.fake.complete("job-1", {name: b"x"})
    with pytest.raises(WorkFailed):
        h.port.collect("job-1", timeout_s=LONG_S)
    assert h.job("job-1").failure_class == "implementation_bug"
    _no_out(h)
    blobs = sum(1 for m, p, _, _ in h.fake.requests if "/v1/blobs/" in p)
    h.port.poll("job-1", timeout_s=LONG_S)
    assert blobs == 0 and not any("/v1/blobs/" in p for _, p, _, _ in h.fake.requests), (
        "nothing re-downloaded"
    )


@pytest.mark.parametrize(
    ("code", "ends"),
    [(errno.ENAMETOOLONG, True), (errno.EILSEQ, True), (errno.ENOSPC, False), (errno.EACCES, False)],
)
def test_v12_s1_file_errors_of_the_names_end_the_job_and_this_machines_errors_retry(
    code: int, ends: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = RemoteH(tmp_path)
    _started(h)
    h.fake.complete("job-1", OUTPUT_BYTES)

    def refuse(path: Path, data: bytes) -> None:
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(rc, "_write_new", refuse)
    if ends:
        with pytest.raises(WorkFailed):
            h.port.collect("job-1", timeout_s=LONG_S)
        assert h.job("job-1").failure_class == "implementation_bug"
        assert any(errno.errorcode[code] in r for r in _reasons(h, "job-1"))
    else:
        with pytest.raises(PortUnavailable, match=errno.errorcode[code]):
            h.port.collect("job-1", timeout_s=LONG_S)
        assert h.job("job-1").state == "running", "this machine's error leaves the job for the next look"
        monkeypatch.undo()
        assert h.port.collect("job-1", timeout_s=LONG_S).outputs
    _leftovers = [p.name for p in (h.paths.jobs / "job-1").iterdir() if p.name.startswith(".out-")]
    assert _leftovers == [], "the temporary directory was removed"


def test_v12_s1_ledger_reasons_never_carry_a_name_the_remote_chose(tmp_path: Path) -> None:
    h = RemoteH(tmp_path)
    canary = "canary-remote-name-7f1c"
    for job_id, outputs in (
        ("job-1", {f"{canary}.bin": b"x"}),
        ("job-2", {"a.bin": b"1", f"{canary}/b": b"22"}),
    ):
        _started(h, job_id, limits=ComputeLimits(wall_seconds=60, rss_bytes=1 << 30, output_bytes=2))
        h.fake.complete(job_id, outputs)
    h.fake.blobs[digest_bytes(b"x")] = b"tampered"  # job-1: a digest mismatch; job-2: over output_bytes
    for job_id in ("job-1", "job-2"):
        with pytest.raises(WorkFailed):
            h.port.collect(job_id, timeout_s=LONG_S)
        events = json.dumps(_events(h, job_id))
        assert canary not in events and canary not in json.dumps(h.job(job_id).result)
    assert any("output 0" in r for r in _reasons(h, "job-1"))


# ============================================================================== V12-S1: HTTP and the token


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (301, Refused),
        (400, Refused),
        (401, Refused),
        (403, Refused),
        (404, PortUnavailable),
        (409, IdempotencyConflict),
        (422, Refused),
        (429, PortUnavailable),
        (500, PortUnavailable),
        (503, PortUnavailable),
        (501, Unsupported),
    ],
)
def test_v12_s1_http_statuses_of_a_submit_map_to_the_port_errors(
    status: int, error: type[PortError], tmp_path: Path
) -> None:
    h = RemoteH(tmp_path)
    h.add_job("job-1", "train", args=JOB_ARGS, positional=("fraud_demo",))
    h.fake.statuses["submit"] = status
    with pytest.raises(error) as info:
        h.port.submit(_request(), timeout_s=LONG_S)
    assert f"HTTP {status}" in str(info.value) and "forced" not in str(info.value), "the body is not quoted"
    job = h.job("job-1")
    if isinstance(info.value, OutcomeUnknown):
        assert job.job_token is not None, "an unknown outcome keeps the token for the re-send"
    else:
        assert (job.job_token, job.result) == (None, None), "a definite refusal clears the start"
    del h.fake.statuses["submit"]
    assert h.port.submit(_request(), timeout_s=LONG_S).state == "running"
    assert h.fake.launches == 1


def test_v12_s1_a_malformed_status_document_is_outcome_unknown(tmp_path: Path) -> None:
    class Garbled(FakeRemote):
        def _status(self, job_id: str) -> bytes:
            return b'{"schema_version": "factory.remote-job-status/v1", "job_id": 7, "state": "done"}'

    h = RemoteH(tmp_path, fake=Garbled())
    h.add_job("job-1", "train", args=JOB_ARGS, positional=("fraud_demo",))
    with pytest.raises(PortUnavailable, match="malformed status"):
        h.port.submit(_request(), timeout_s=LONG_S)
    assert h.job("job-1").state == "reserved"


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


def test_v12_s1_the_token_never_appears_in_reprs_exceptions_or_log_records(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    h = RemoteH(tmp_path)
    token = BearerToken(TOKEN)
    for text in (repr(h.port), str(h.port), repr(token), str(token), repr(HttpTransport())):
        assert TOKEN not in text
    with pytest.raises(TypeError):
        pickle.dumps(token)
    with pytest.raises(TypeError):
        pickle.dumps(h.port)
    failures: list[BaseException] = []

    def expect(fn: Callable[[], object]) -> None:
        try:
            fn()
        except PortError as exc:
            failures.append(exc)
        else:
            raise AssertionError("expected a port error")

    for i in range(1, 6):
        h.add_job(f"job-{i}", "train", args=JOB_ARGS, positional=("fraud_demo",))
    wrong = make_runner(h.paths, h.fake, token=lambda: BearerToken("not-" + TOKEN))  # 401 echoes the header
    expect(lambda: wrong.submit(_request("job-1"), timeout_s=LONG_S))

    class Broken:
        def send(self, method: str, url: str, headers: Mapping[str, str], body: bytes, timeout_s: float,
                 max_bytes: int) -> Any:  # fmt: skip
            raise ConnectionResetError(f"reset {method} {url} {dict(headers)}")  # quotes the whole request

    expect(lambda: make_runner(h.paths, Broken()).submit(_request("job-2"), timeout_s=LONG_S))

    def leaking() -> BearerToken:
        raise RuntimeError(f"cannot read {TOKEN}")

    expect(lambda: make_runner(h.paths, h.fake, token=leaking).submit(_request("job-3"), timeout_s=LONG_S))
    h.fake.arm("late", "submit")
    expect(lambda: h.port.submit(_request("job-4"), timeout_s=0.05))
    with pytest.raises(ValueError, match="not a header value") as bad:
        BearerToken("line\r\nX-Injected: 1")
    failures.append(bad.value)
    assert len(failures) == 5
    for exc in failures:
        for text in _texts(exc):
            assert TOKEN not in text, f"{type(exc).__name__} carries the token"
    for record in caplog.records:
        assert TOKEN not in record.getMessage() and TOKEN not in repr(record.args)
    assert TOKEN not in repr(dict(os.environ))


def test_v12_s1_the_runner_starts_no_process_and_leaves_the_environment_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = RemoteH(tmp_path)
    h.add_job("job-1", "train", args=JOB_ARGS, positional=("fraud_demo",))
    h.add_job("job-2", "train", args=JOB_ARGS, positional=("fraud_demo",))

    def refuse(*args: Any, **kw: Any) -> Any:
        raise AssertionError("the remote runner started a process")

    for module, name in ((subprocess, "Popen"), (os, "fork"), (os, "posix_spawn"), (os, "posix_spawnp"),
                         (os, "system"), (os, "execv"), (os, "execve")):  # fmt: skip
        if hasattr(module, name):
            monkeypatch.setattr(module, name, refuse)
    before = dict(os.environ)
    threads = threading.active_count()
    h.port.submit(_request("job-1"), timeout_s=LONG_S)
    h.fake.complete("job-1", OUTPUT_BYTES)
    h.port.collect("job-1", timeout_s=LONG_S)
    h.port.submit(_request("job-2"), timeout_s=LONG_S)
    h.port.cancel("job-2", grace_s=0.1, timeout_s=LONG_S)
    h.port.reap(timeout_s=LONG_S)
    assert dict(os.environ) == before
    assert threading.active_count() == threads, "the runner left a thread running"


FORBIDDEN = (
    "mlops_factory.approval",  # permits and the approval desk
    "mlops_factory.evaluation",  # acceptance and the holdout
    "mlops_factory.policy",
    "mlops_factory.harness",
    "mlops_factory.release",
    "mlops_factory.lineage",
    "mlops_factory.adapters.local",  # the local adapters (their package imports MLflow and Temporal wrappers)
    "mlops_factory.adapters.s3",  # another vendor adapter
)


def _module_imports(path: Path, name: str) -> set[str]:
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
            except (ImportError, ValueError):
                spec = None
            if spec is None or spec.origin is None or not spec.origin.endswith(".py"):
                continue
            path = Path(spec.origin)
        todo += [(m, None) for m in _module_imports(path, name) if m not in seen]
    return seen


def test_v12_s1_the_runner_imports_no_permit_acceptance_or_other_adapter_code() -> None:
    for module in (rc, sys.modules["mlops_factory.adapters.remote.transport"]):
        path = Path(cast(str, module.__file__))
        tree = ast.parse(path.read_text(encoding="utf-8"))
        top = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        top |= {
            (n.module or "").split(".")[0]
            for n in ast.walk(tree)
            if isinstance(n, ast.ImportFrom) and n.level == 0
        }
        assert top - set(sys.stdlib_module_names) - {"__future__"} <= {"mlops_factory", "pydantic"}
        assert not {"boto3", "botocore", "requests", "httpx", "urllib3", "google", "azure"} & top
    closure = _closure(ADAPTER, Path(cast(str, rc.__file__)))
    bad = sorted(m for m in closure if any(m == f or m.startswith(f + ".") for f in FORBIDDEN))
    assert bad == [], f"the remote runner reaches {bad}"
    assert {
        "mlops_factory.control.ledger",
        "mlops_factory.control.budget",
        "mlops_factory.ports.compute",
    } <= closure


def test_v12_s1_only_the_composition_root_imports_the_remote_adapter() -> None:
    importers = []
    for path in sorted((ROOT / "src" / "mlops_factory").rglob("*.py")):
        if "adapters/remote" in path.as_posix():
            continue
        if re.search(r"adapters\.remote|adapters import remote", path.read_text(encoding="utf-8")):
            importers.append(path.relative_to(ROOT).as_posix())
    assert importers == ["src/mlops_factory/composition.py"]


# ============================================================================== V12-S1: the composition root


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
        "schema_version": "factory.compute-runner/v1",
        "kind": "remote",
        "endpoint_id": ENDPOINT_ID,
        "endpoint": ENDPOINT,
        "target": {"os": "linux", "arch": "x86_64"},
        "operations": ["pipeline.repro"],
        "credentials": {"token": "remote.compute-token"},
    }
    doc.update(update)
    return doc


def _project(tmp_path: Path, *, purposes: list[str] | None = None) -> FactoryPaths:
    paths = FactoryPaths(tmp_path / "project")
    _secret_file(paths.operator / "secrets", "remote.compute-token", TOKEN, purposes or ["remote_compute"])
    return paths


def _settings_file(paths: FactoryPaths, doc: Mapping[str, Any], mode: int = 0o600) -> Path:
    path = paths.operator / composition.COMPUTE_RUNNER_SETTINGS
    path.write_text(yaml.safe_dump(dict(doc)))
    path.chmod(mode)
    return path


def test_v12_s1_without_settings_the_compute_runner_is_todays_local_runner(tmp_path: Path) -> None:
    paths = FactoryPaths(tmp_path)
    runner = composition.compute_runner(paths)
    assert type(runner) is LocalComputeRunner and set(runner.operations) == {"pipeline.repro"}
    assert type(composition.build(paths).compute) is LocalComputeRunner
    local = composition.compute_runner(
        paths, {"schema_version": "factory.compute-runner/v1", "kind": "local"}
    )
    assert type(local) is LocalComputeRunner


def test_v12_s1_the_settings_file_selects_the_remote_runner_and_a_job_round_trips(tmp_path: Path) -> None:
    paths = _project(tmp_path)
    _settings_file(paths, _settings())
    fake = FakeRemote()
    runner = composition.compute_runner(paths, transport=fake)
    assert isinstance(runner, RemoteComputeRunner) and isinstance(runner, ComputeRunner)
    assert (runner.endpoint_id, set(runner.operations), runner.target) == (
        ENDPOINT_ID,
        {"pipeline.repro"},
        TARGET,
    )
    assert isinstance(composition.build(paths).compute, RemoteComputeRunner), "build() follows the settings"

    payload = {"args": {"case": "fraud_demo", "profile": "lite"}, "positional": []}
    with contextlib.closing(Ledger(paths.control_db)) as led:
        job, _ = led.submit_job("pipeline.repro", "v12-round-trip", payload, actor=HARNESS)
        led.transition(job.job_id, "reserved", expected_version=0, actor=HARNESS, reason="test")
    request = ComputeRequest(
        job_id=job.job_id, operation="pipeline.repro", args=payload["args"], limits=LIMITS_C
    )
    assert runner.submit(request, timeout_s=LONG_S).state == "running"
    fake.complete(job.job_id, {"report.json": b'{"ok": true}'})
    assert runner.collect(job.job_id, timeout_s=LONG_S).outputs == {
        "report.json": digest_bytes(b'{"ok": true}')
    }
    assert fake.unauthorized == 0

    with contextlib.closing(Ledger(paths.control_db)) as led:
        other, _ = led.submit_job(
            "not.registered", "v12-other", {"args": {}, "positional": []}, actor=HARNESS
        )
        led.transition(other.job_id, "reserved", expected_version=0, actor=HARNESS, reason="test")
    with pytest.raises(Unsupported):
        runner.submit(ComputeRequest(job_id=other.job_id, operation="not.registered", limits=LIMITS_C),
                      timeout_s=LONG_S)  # fmt: skip


def test_v12_s1_the_token_comes_from_the_secret_provider_for_its_purpose_only(tmp_path: Path) -> None:
    paths = _project(tmp_path, purposes=["object_store"])
    fake = FakeRemote()
    runner = composition.compute_runner(paths, _settings(operations=["pipeline.repro"]), transport=fake)
    payload = {"args": {"case": "fraud_demo"}, "positional": []}
    with contextlib.closing(Ledger(paths.control_db)) as led:
        job, _ = led.submit_job("pipeline.repro", "v12-purpose", payload, actor=HARNESS)
        led.transition(job.job_id, "reserved", expected_version=0, actor=HARNESS, reason="test")
    request = ComputeRequest(
        job_id=job.job_id, operation="pipeline.repro", args=payload["args"], limits=LIMITS_C
    )
    with pytest.raises(Refused, match="no remote token") as info:
        runner.submit(request, timeout_s=LONG_S)
    assert fake.requests == [], "a request was sent without a token"
    for text in _texts(info.value):
        assert TOKEN not in text
    assert Ledger(paths.control_db).get_job(job.job_id).job_token is None, "nothing was started"


@pytest.mark.parametrize(
    ("doc", "match"),
    [
        (_settings(kind="kubernetes"), "kind must be local, container or remote"),
        (_settings(schema_version="factory.compute-runner/v0"), "schema_version"),
        (_settings(token=TOKEN), "token: extra_forbidden"),
        (_settings(credentials={"token": TOKEN}), "credentials.token: string_pattern"),
        (_settings(endpoint=f"https://user:{TOKEN}@compute.example.test"), "without user information"),
        (_settings(endpoint=f"http://compute.example.test/{TOKEN}"), "http to a loopback host only"),
        (_settings(endpoint=f"https://compute.example.test/?t={TOKEN}"), "without a query"),
        (_settings(operations=[]), "operations: too_short"),
        (_settings(operations=["pipeline.repro", "pipeline.repro"]), "listed twice"),
        (_settings(operations=["v12.unknown"]), "1 name\\(s\\) are not registered"),
        (_settings(target={"os": "windows", "arch": "x86_64"}), "target.os: literal_error"),
        ({"schema_version": "factory.compute-runner/v1", "kind": "local", "endpoint": "x"}, "kind local"),
    ],
)
def test_v12_s1_invalid_settings_are_refused_without_quoting_a_value(
    doc: dict[str, Any], match: str, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match=match) as info:
        composition.compute_runner(FactoryPaths(tmp_path), doc)
    for text in _texts(info.value):
        assert TOKEN not in text, "a settings error quotes a value"


def test_v12_s1_a_settings_file_writable_by_others_or_a_link_is_refused(tmp_path: Path) -> None:
    paths = _project(tmp_path)
    path = _settings_file(paths, _settings(), mode=0o622)
    with pytest.raises(ValueError, match="compute runner settings must be a regular file"):
        composition.compute_runner(paths)
    path.chmod(stat.S_IRUSR | stat.S_IWUSR)
    assert isinstance(composition.compute_runner(paths, transport=FakeRemote()), RemoteComputeRunner)
    target = tmp_path / "elsewhere.yaml"
    path.rename(target)
    path.symlink_to(target)
    with pytest.raises(ValueError, match="not a link"):
        composition.compute_runner(paths)


def test_v12_s1_the_object_store_settings_keep_their_messages(tmp_path: Path) -> None:
    paths = FactoryPaths(tmp_path)
    paths.operator.mkdir(parents=True)
    path = paths.operator / composition.OBJECT_STORE_SETTINGS
    path.write_text("- a list\n")
    path.chmod(0o600)
    with pytest.raises(ValueError, match="the object store settings are not a mapping"):
        composition.object_store(paths)


# ===================================================================== V12-S1: the real transport (loopback)


class _LoopbackRemote:
    """A loopback HTTP server (127.0.0.1, an ephemeral port) in front of a `FakeRemote`."""

    def __init__(self) -> None:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
        self.endpoint = f"http://127.0.0.1:{self.server.server_address[1]}/api"
        self.fake = FakeRemote(endpoint=self.endpoint)
        fake, endpoint = self.fake, self.endpoint

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return None

            def _serve(self) -> None:
                n = int(self.headers.get("content-length") or 0)
                body = self.rfile.read(n) if n else b""
                sent = {k.lower(): v for k, v in self.headers.items()}
                url = endpoint.removesuffix("/api") + self.path
                status, _, rbody = fake.send(self.command, url, sent, body, LONG_S, 1 << 30)
                self.send_response(status)
                self.send_header("Content-Length", str(len(rbody)))
                self.end_headers()
                self.wfile.write(rbody)

            do_GET = do_PUT = do_POST = _serve

        self.server.RequestHandlerClass = Handler
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> _LoopbackRemote:
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def test_v12_s1_the_real_transport_round_trips_over_loopback(tmp_path: Path) -> None:
    with _LoopbackRemote() as server:
        h = RemoteH(tmp_path, fake=server.fake)
        runner = RemoteComputeRunner(
            h.paths, OPERATIONS, endpoint_id=ENDPOINT_ID, endpoint=server.endpoint, target=TARGET,
            token=lambda: BearerToken(TOKEN), poll_seconds=0.02,
        )  # fmt: skip
        assert isinstance(runner._transport, HttpTransport)
        h.add_job("job-1", "train", args=JOB_ARGS, positional=("fraud_demo",))
        assert runner.submit(_request(), timeout_s=LONG_S).state == "running"
        assert runner.submit(_request(), timeout_s=LONG_S).state == "running"
        outputs = {"dir/model.bin": os.urandom(70_000), "metrics.json": b'{"auc": 0.8}'}
        server.fake.complete("job-1", outputs)
        out = runner.collect("job-1", timeout_s=LONG_S)
        assert out.outputs == {k: digest_bytes(v) for k, v in outputs.items()}
        assert (h.paths.jobs / "job-1" / "out" / "dir" / "model.bin").read_bytes() == outputs["dir/model.bin"]
        h.add_job("job-2", "train", args=JOB_ARGS, positional=("fraud_demo",))
        runner.submit(_request("job-2"), timeout_s=LONG_S)
        assert runner.cancel("job-2", grace_s=0.1, timeout_s=LONG_S).state == "cancelled"
        assert (server.fake.launches, server.fake.unauthorized) == (2, 0)


def test_v12_s1_a_dripping_server_cannot_extend_the_deadline(tmp_path: Path) -> None:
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
            for byte in b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nX-Pad: " + b"a" * 40 + b"\r\n\r\n":
                if stop.is_set():
                    return
                try:
                    conn.send(bytes([byte]))
                except OSError:
                    return
                time.sleep(0.1)

    thread = threading.Thread(target=drip, daemon=True)
    thread.start()
    paths = FactoryPaths(tmp_path)
    runner = RemoteComputeRunner(
        paths, OPERATIONS, endpoint_id=ENDPOINT_ID, endpoint=f"http://127.0.0.1:{listener.getsockname()[1]}",
        target=TARGET, token=lambda: BearerToken(TOKEN),
    )  # fmt: skip
    with contextlib.closing(Ledger(paths.control_db)) as led:
        job, _ = led.submit_job(
            "train", "v12-drip", {"args": dict(JOB_ARGS), "positional": ["fraud_demo"]}, actor=HARNESS
        )
        led.transition(job.job_id, "reserved", expected_version=0, actor=HARNESS, reason="test")
    threads = threading.active_count()
    started = time.monotonic()
    try:
        with pytest.raises(PortTimeout):
            runner.submit(_request(job.job_id), timeout_s=0.5)
        elapsed = time.monotonic() - started
    finally:
        stop.set()
        thread.join(timeout=5)
        listener.close()
    assert elapsed < 1.5, f"one deadline of 0.5 s took {elapsed:.1f} s"
    assert threading.active_count() == threads - 1, "the transport left its watchdog running"


# ========================================================================= a real remote (a person runs it)

# A person who has decided to run work off the Mac runs this against a real remote service that implements
# the protocol of the guide:
#   FACTORY_REMOTE_TEST_ENDPOINT=https://... FACTORY_REMOTE_TEST_ENDPOINT_ID=<id> \
#   FACTORY_REMOTE_TEST_TOKEN_SECRET=<secret name> FACTORY_REMOTE_TEST_OPERATION=<operation> \
#   FACTORY_REMOTE_TEST_OS=linux FACTORY_REMOTE_TEST_ARCH=x86_64 \
#   uv run pytest -m network tests/unit/test_v12_remote_runner.py
# The variables hold an endpoint, ids and the NAME of a secret under <project>/.factory/operator/secrets
# (FACTORY_REMOTE_TEST_PROJECT, default this checkout; purpose remote_compute), never a token. The job runs
# the named operation with no arguments in a tmp ledger and must produce at least one output. Never selected
# by the offline expression (`not network ...`).
NETWORK_ENV = (
    "FACTORY_REMOTE_TEST_ENDPOINT",
    "FACTORY_REMOTE_TEST_ENDPOINT_ID",
    "FACTORY_REMOTE_TEST_TOKEN_SECRET",
    "FACTORY_REMOTE_TEST_OPERATION",
    "FACTORY_REMOTE_TEST_OS",
    "FACTORY_REMOTE_TEST_ARCH",
)


@pytest.mark.network
@pytest.mark.skipif(
    bool(os.environ.get("FACTORY_NO_NETWORK")) or not all(os.environ.get(n) for n in NETWORK_ENV),
    reason="a real remote: a person sets " + ", ".join(NETWORK_ENV) + " and selects -m network",
)
def test_v12_network_a_job_round_trips_on_a_real_remote(tmp_path: Path) -> None:
    env = os.environ
    project = Path(env.get("FACTORY_REMOTE_TEST_PROJECT") or ROOT)
    operation = env["FACTORY_REMOTE_TEST_OPERATION"]
    settings = rc.RemoteSettings.model_validate(
        {
            "schema_version": "factory.compute-runner/v1",
            "kind": "remote",
            "endpoint_id": env["FACTORY_REMOTE_TEST_ENDPOINT_ID"],
            "endpoint": env["FACTORY_REMOTE_TEST_ENDPOINT"],
            "target": {"os": env["FACTORY_REMOTE_TEST_OS"], "arch": env["FACTORY_REMOTE_TEST_ARCH"]},
            "operations": [operation],
            "credentials": {"token": env["FACTORY_REMOTE_TEST_TOKEN_SECRET"]},
        }
    )
    paths = FactoryPaths(tmp_path / "ledger")
    token = rc.secret_token(composition.secret_provider(FactoryPaths(project)), settings.credentials.token)
    ops = {operation: Operation(operation, frozenset(), result_manifest=True)}
    runner = RemoteComputeRunner.from_settings(paths, settings, ops, token)
    with contextlib.closing(Ledger(paths.control_db)) as led:
        job, _ = led.submit_job(operation, f"v12-network-{uuid.uuid4().hex}", {"args": {}, "positional": []},
                                actor=HARNESS)  # fmt: skip
        led.transition(job.job_id, "reserved", expected_version=0, actor=HARNESS, reason="network test")
    limits = ComputeLimits(wall_seconds=600, rss_bytes=1 << 30)
    assert runner.submit(
        ComputeRequest(job_id=job.job_id, operation=operation, limits=limits), timeout_s=60
    ).state
    out = runner.collect(job.job_id, timeout_s=900)
    assert out.outputs, "the remote job produced no output"
    for name, digest in out.outputs.items():
        assert digest_bytes((paths.jobs / job.job_id / "out" / name).read_bytes()) == digest


# ============================================================================== V12-S2: the guide


def _guide() -> str:
    return GUIDE.read_text(encoding="utf-8")


def _section(text: str, heading: str) -> str:
    """The body of the section whose heading line starts with `heading` (up to the next heading)."""
    lines = text.splitlines()
    starts = [
        i
        for i, line in enumerate(lines)
        if line.startswith("#") and line.lstrip("#").strip().startswith(heading)
    ]
    assert len(starts) == 1, f"the guide has no single section {heading!r}"
    body = []
    for line in lines[starts[0] + 1 :]:
        if line.startswith("#"):
            break
        body.append(line)
    return "\n".join(body)


NO_RECORD = "- （記録なし）"
STATUS_ROW = "| 実際の cloud での実行 | **未確認**（実接続の試験は書いたが、人が実行して記録していない） |"
INTRO_STATEMENT = "**実際の cloud では動作を確かめていません（未確認）。**"
# words that claim a verification; the guide may not use them at all (this test is the rule that defines them)
CLAIM = re.compile(r"確認済|動作確認|検証済|実証済|(?<![A-Za-z])verified", re.IGNORECASE)
HUMAN_RULE = (
    "a real cloud record is added by a person together with a reviewed change to this test (the guide says "
    "so); until then the record list is exactly the no-record line and the status cell exactly the "
    "unverified text"
)


def _list_items(body: str) -> list[str]:
    """The list items of a section body, outside fenced code blocks."""
    items, fenced = [], False
    for line in body.splitlines():
        if line.startswith("```"):
            fenced = not fenced
        elif not fenced and line.startswith("- "):
            items.append(line)
    return items


def unverified_problems(text: str) -> list[str]:
    """Why the guide breaks the V12-S2 rule (strict, human-reviewed): the record list is exactly the
    no-record line (no example, no other item), the status row is exactly the fixed unverified text, the first
    lines carry the fixed statement, and no word claims a verification anywhere."""
    problems = []
    records = _section(text, "実 cloud での実行の記録")
    if _list_items(records) != [NO_RECORD] or "```" in records:
        problems.append(f"the record section is not exactly {NO_RECORD!r}: {HUMAN_RULE}")
    rows = [
        line
        for line in _section(text, "8. 確認状況").splitlines()
        if line.startswith("| 実際の cloud での実行")
    ]
    if rows != [STATUS_ROW]:
        problems.append(
            f"the status row of real cloud execution is not exactly the unverified text: {HUMAN_RULE}"
        )
    if INTRO_STATEMENT not in text.split("\n## ", 1)[0]:
        problems.append("the first lines do not state that real cloud execution is unverified")
    problems += [f"claims a verification: {m.group(0)!r}" for m in CLAIM.finditer(text)]
    return problems


def test_v12_s2_the_guide_says_unverified_until_a_network_run_is_recorded() -> None:
    text = _guide()
    assert unverified_problems(text) == []
    assert "人が見直して" in _section(text, "実 cloud での実行の記録"), (
        "the guide states the human-reviewed rule"
    )
    # the network test exists, is marked, and is skipped unless a person sets explicit variables
    marks = {m.name for m in getattr(test_v12_network_a_job_round_trips_on_a_real_remote, "pytestmark", [])}
    assert {"network", "skipif"} <= marks
    for name in NETWORK_ENV:
        assert f"`{name}`" in text, f"the guide does not name {name}"
    assert "トークンの値" in text and "名前" in text


@pytest.mark.parametrize(
    "doctor",
    [
        lambda t: t.replace(STATUS_ROW, "| 実際の cloud での実行 | 確認（記録を参照） |"),
        lambda t: t.replace(STATUS_ROW, STATUS_ROW[:-2] + "。AWS では動いた |"),
        lambda t: t + "\n実際の cloud で動作確認しました。\n",
        lambda t: t + "\nThe runner was verified on a real cloud.\n",
        lambda t: t + "\n実 cloud で確認済みです。\n",
        lambda t: t.replace(NO_RECORD + "\n", ""),
        lambda t: t.replace(
            NO_RECORD,
            "- 2027-01-15：endpoint_id `lab-gpu-1`、`-m network` の試験 "
            "`test_v12_network_a_job_round_trips_on_a_real_remote`、1 passed、記録した人 someone",
        ),
        lambda t: t.replace(NO_RECORD, NO_RECORD + "\n\n```text\n- 例\n```"),
        lambda t: t.replace(INTRO_STATEMENT, "実際の cloud での状況は8章を見てください。"),
    ],
    ids=[
        "status-flipped",
        "status-extra",
        "paraphrase",
        "english",
        "claim",
        "empty",
        "record",
        "example",
        "intro",
    ],
)
def test_v12_s2_the_unverified_rule_fails_on_doctored_guides(doctor: Callable[[str], str]) -> None:
    text = _guide()
    doctored = doctor(text)
    assert doctored != text, "the doctoring changed nothing"
    assert unverified_problems(doctored)


def test_v12_s2_the_guide_documents_the_protocol_the_module_implements() -> None:
    text = _guide()
    protocol = _section(text, "4. remote の service の約束")
    for route in (
        "PUT /v1/jobs/{job_id}",
        "GET /v1/jobs/{job_id}",
        "POST /v1/jobs/{job_id}/cancel",
        "GET /v1/jobs/{job_id}/result",
        "GET /v1/blobs/sha256/{hex}",
    ):
        assert route in protocol, f"the guide does not document {route}"
        assert route in " ".join((rc.__doc__ or "").split()), f"the module does not document {route}"
    for schema in (
        rc.SUBMIT_SCHEMA,
        rc.STATUS_SCHEMA,
        rc.CANCEL_SCHEMA,
        rc.RESULT_SCHEMA,
        rc.SETTINGS_SCHEMA,
    ):
        assert schema in text, f"the guide does not name {schema}"
    for key in sorted(SUBMISSION_KEYS):
        assert f"`{key}`" in protocol, f"the guide does not document the submission field {key}"
    assert rc.SECRET_PURPOSE in text and composition.COMPUTE_RUNNER_SETTINGS in text
    for line in text.splitlines():
        if "tests/" in line:
            assert "開発者向け" in line, f"a user line names a test file: {line}"
