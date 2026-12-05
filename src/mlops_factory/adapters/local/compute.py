"""The local ComputeRunner: `control/executor.py` behind the ComputeRunner port (design 19 §3, P06).

`control/executor.py` is not edited (protected). This adapter calls it as today's callers do:

- `submit` checks the ledger job against the request, then calls `Executor.start` (the token is made and
  written into the job before the spawn, the child runs `python -I -m <module>` from the closed operation
  registry in its own session and process group, with the environment allowlist) and hands the child to a
  supervisor thread that runs `Executor.supervise` with the request's limits (wall time, process-tree RSS,
  log and output size, heartbeat, cancel request, kill switch; TERM, grace, KILL of the group). The end state
  and the quarantine of partial outputs are the executor's.
- `cancel` of work a supervisor thread of this process watches writes the cancel request and lets that
  supervisor stop the work and record the end; when the executor does not stop it (its ledger identity no
  longer proves the process ours) the runner signals the group itself, because it holds the child's `Popen`
  and an unreaped child's pid cannot be reused. Work nobody in this process watches is stopped by
  `Executor.stop_job` (cancel request first, then TERM/grace/KILL of a process that is provably ours; a
  process that is not provably ours is not signalled and the job becomes `lost`). A cancel of a `reserved`
  job waits for an in-process start of that job to finish first.
- `collect` waits for the end and re-verifies `out/result.json` with `executor.verify_result`.
- `reap` is the part of W04's reconciliation (`control/dispatch.Controller.reconcile`) that concludes work
  nobody watches any more, with W04's rules. It leaves alone the jobs a remote runner sent (V12: a remote
  record in the job's result), which have no local process.

Every call opens its own `Ledger` (SQLite connection) in the thread that uses it and runs through
`BoundedCalls`, which bounds the caller's wait by `timeout_s`. The kill switch is the ledger's
(`Budget.stopped`).

Ownership of the work in this process: a supervisor thread (with the child's `Popen`) is registered per
(ledger, job) for this Python process, so a new runner object over the same ledger (a restart of the adapter,
not of the process) knows which jobs are still watched.

A start that loses a race with another ledger write (a cancel, or any field update, between the spawn and the
`running` transition) makes `Executor.start` raise after the child was spawned. The runner then finds that
child (a direct child of this process whose command line names the job's directory), stops its process group,
quarantines the job's outputs and records `orphan_stopped`; a job still `reserved` gets its token cleared and
the call raises `PortUnavailable` (re-send to start it), a cancelled job returns its status.

When this process exits normally (`atexit`), it writes a cancel request for every job its supervisor threads
still watch and waits for them to stop the work and record the end (`cancelled`). Limit: a crash, SIGKILL, an
unhandled SIGTERM or `os._exit` runs no `atexit` handler; the child keeps running in its own session with no
limits and the row stays `running` until W04's `Controller.reconcile` adopts the live process (or `reap`
concludes it once it is gone).

Errors a supervisor thread cannot hand to a caller (an exception of `Executor.supervise`, such as the
illegal `lost -> cancelled` of a job another process made `lost`) are recorded as a `supervisor_error` ledger
event and logged; they are never dropped silently.

Error mapping (the port's docstring): an unknown job is `NotFound`; a request whose operation, args or
positional differ from the job's payload is `IdempotencyConflict`; a `planned` job is `IllegalTransition`;
the kill switch is `Refused`; an operation this runner does not register is `Unsupported`; arguments the
operation refuses (`Operation.argv`: an unknown option, a positional that looks like an option) are
`Refused`; a request with `env_digest` is `Refused` (the digest is for runs outside this machine; a local
run's cache key has none); a request with `inputs` is `Refused` (a local job reads its inputs from the
project tree its payload names; the ledger payload holds no input digests to compare a re-send with); a
failed spawn (`OSError`) is `PortUnavailable`, after the token is cleared so a re-send starts the job; any
other ledger error is `PortUnavailable`.

Limits (reported, P06):

- A `planned` job reads as `reserved` (the port has no `planned` state; `submit` refuses it).
- A job that is `reserved` with a token was being started by another process, or that start crashed
  between the token and the spawn; `submit` does not start it again and returns `reserved`. `reap` resolves
  it as W04 does (a process with the token alive: left for W04 to adopt; a `started` marker: `lost`;
  otherwise the token is cleared and the job can be submitted again).
- `reap` never marks a process that is provably ours as `lost`: such work is alive, and adopting it
  (supervising a process we are not the parent of) is `Controller.reconcile`'s. It concludes only work
  whose process is gone. A supervisor in another process may be about to record such an end: `reap` waits
  `reap_settle_s` and concludes only a job whose ledger row did not change meanwhile (compare-and-swap on
  the version read before the wait). Run it, as W04, when no other supervisor of these operations runs. A
  quarantine that fails (`OSError`) is recorded as `quarantine_failed` and the loop goes on.
- A timed-out call keeps running in its worker thread (`BoundedCalls`): a `submit` checks its stop event
  right before the spawn and starts nothing once stopped; a `cancel` that times out still completes its
  stop; a `collect` stops waiting.
- A job made `lost` by another process (`Executor.stop_job` there, with an identity that did not match)
  while a supervisor thread of this process still watches it: the executor's supervisor does not signal a
  process it cannot prove its own and waits for the child to end; the end it then computes cannot be
  recorded (`lost -> cancelled` is illegal) and is recorded as `supervisor_error`. A `cancel` through this
  runner does not take that path (it signals through the `Popen`).
- Between the check that the child is unreaped and the group signal, the supervisor thread may reap the
  child; the window is the one `Popen.send_signal` has.
"""

from __future__ import annotations

import atexit
import contextlib
import itertools
import json
import logging
import os
import signal
import subprocess
import threading
import time
from collections.abc import Generator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import psutil

from mlops_factory.adapters.local._calls import BoundedCalls
from mlops_factory.contracts.manifests import FailureClass
from mlops_factory.control.budget import Budget
from mlops_factory.control.executor import Executor, Limits, Operation, is_owned, verify_result
from mlops_factory.control.ledger import TERMINAL, Job, Ledger, LedgerError
from mlops_factory.control.ledger import StaleVersion as LedgerStale
from mlops_factory.paths import FactoryPaths
from mlops_factory.ports.compute import (
    ComputeLimits,
    ComputeOutput,
    ComputeRequest,
    ComputeState,
    ComputeStatus,
)
from mlops_factory.ports.errors import (
    Cancelled,
    CorruptData,
    IdempotencyConflict,
    IllegalTransition,
    NotFound,
    PortTimeout,
    PortUnavailable,
    Refused,
    Unsupported,
    WorkFailed,
)
from mlops_factory.profiles import Profile, get_profile

ACTOR = "compute-runner"
CANCEL_REASON = "cancelled through the ComputeRunner port"
EXIT_REASON = "the process that supervises the job is exiting"
_ENDED = frozenset({*TERMINAL, "lost"})
_JOIN_SLICE_S = 0.05
_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Watch:
    """A supervisor thread of this process and the child it supervises."""

    thread: threading.Thread
    proc: subprocess.Popen[bytes]
    grace_seconds: float
    poll_seconds: float


# the supervisor threads of this process: (control database, job id) -> watch
_SUPERVISED: dict[tuple[str, str], _Watch] = {}
_REGISTRY_LOCK = threading.Lock()
# held while a job is checked and started, while a `reserved` job is cancelled, and while `reap` decides, so
# they do not interleave in this process
_START_LOCK = threading.Lock()
_ATEXIT: list[bool] = []


def executor_limits(limits: ComputeLimits, *, poll_seconds: float = 0.2) -> Limits:
    """The executor's limits for the port's limits (the same fields; the poll interval is the runner's)."""
    return Limits(
        wall_seconds=limits.wall_seconds,
        rss_bytes=limits.rss_bytes,
        log_bytes=limits.log_bytes,
        output_bytes=limits.output_bytes,
        heartbeat_timeout=limits.heartbeat_timeout_s,
        grace_seconds=limits.grace_seconds,
        poll_seconds=poll_seconds,
    )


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
    """The request names the job's operation, args and positional exactly (as JSON: `7` is not `7.0`, which
    `Operation.argv` would pass on as another string)."""
    mine = [request.operation, dict(request.args), list(request.positional)]
    theirs = [job.operation, job.payload.get("args", {}), job.payload.get("positional", [])]
    return json.dumps(mine, sort_keys=True) == json.dumps(theirs, sort_keys=True)


def _record(ledger: Ledger, job_id: str, kind: str, actor: str, **detail: str | int | list[int]) -> None:
    """An audit event about the job, and a log line; never raises (it is the report of a failure)."""
    _log.warning("compute job %s: %s %s", job_id, kind, detail)
    with contextlib.suppress(Exception):
        ledger.record("job", job_id, kind, actor, **detail)


def _signal_group(proc: subprocess.Popen[bytes], sig: int) -> bool:
    """Signal the child's process group while the child is unreaped (its pid cannot have been reused)."""
    if proc.poll() is not None:
        return False
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, sig)
    return True


def _stop_supervised_at_exit() -> None:
    """`atexit`: cancel the jobs this process supervises and wait for their supervisors to record the end."""
    with _REGISTRY_LOCK:
        watches = [(key, w) for key, w in _SUPERVISED.items() if w.thread.is_alive()]
    for (db, job_id), _w in watches:
        try:
            with contextlib.closing(Ledger(Path(db))) as ledger:
                ledger.request_cancel(job_id, actor=ACTOR, reason=EXIT_REASON)
        except Exception as exc:  # noqa: BLE001 - one job must not keep the others running
            _log.warning("compute job %s: cancel at exit failed (%s)", job_id, type(exc).__name__)
    for _key, w in watches:
        w.thread.join(w.grace_seconds + w.poll_seconds + 2.0)
        if w.thread.is_alive() and _signal_group(w.proc, signal.SIGKILL):
            w.thread.join(w.grace_seconds + 2.0)


class LocalComputeRunner:
    """The ComputeRunner over today's `Executor`, ledger and kill switch."""

    def __init__(
        self,
        paths: FactoryPaths,
        operations: Mapping[str, Operation],
        *,
        profile: Profile | None = None,
        actor: str = ACTOR,
        calls: BoundedCalls | None = None,
        poll_seconds: float = 0.2,
        reap_settle_s: float = 1.0,
    ) -> None:
        self.paths = paths
        self.operations = dict(operations)
        self.profile = profile or get_profile("lite")
        self.actor = actor
        self.calls = calls or BoundedCalls()
        self.poll_seconds = poll_seconds
        self.reap_settle_s = reap_settle_s

    # ------------------------------------------------------------------ seams

    @contextlib.contextmanager
    def _ledger(self) -> Generator[Ledger]:
        ledger = Ledger(self.paths.control_db)
        try:
            yield ledger
        finally:
            ledger.close()

    def _executor(self, ledger: Ledger) -> Executor:
        """Today's executor over this ledger, with the ledger's kill switch."""
        return Executor(
            ledger,
            self.paths,
            self.operations,
            profile=self.profile,
            actor=self.actor,
            stop_flag=Budget(ledger).stopped,
        )

    def _key(self, job_id: str) -> tuple[str, str]:
        return (str(self.paths.control_db.resolve()), job_id)

    def _watch_of(self, job_id: str) -> _Watch | None:
        with _REGISTRY_LOCK:
            w = _SUPERVISED.get(self._key(job_id))
        return w if w is not None and w.thread.is_alive() else None

    def supervised(self) -> list[str]:
        """The jobs of this ledger that a supervisor thread of this process is watching."""
        db = str(self.paths.control_db.resolve())
        with _REGISTRY_LOCK:
            return sorted(j for (d, j), w in _SUPERVISED.items() if d == db and w.thread.is_alive())

    @staticmethod
    def _get(ledger: Ledger, job_id: str) -> Job:
        try:
            return ledger.get_job(job_id)
        except LedgerError:
            raise NotFound(f"unknown job {job_id}") from None

    # ------------------------------------------------------------------ submit

    def submit(self, request: ComputeRequest, *, timeout_s: float) -> ComputeStatus:
        return self.calls.run("submit", lambda stop: self._submit(request, stop), timeout_s)

    def _submit(self, request: ComputeRequest, stop: threading.Event) -> ComputeStatus:
        if request.env_digest is not None:
            raise Refused(
                f"{request.job_id}: env_digest is for runs outside this machine; the local runner takes none"
            )
        if request.inputs:
            raise Refused(
                f"{request.job_id}: the local runner takes no input digests; the payload names them"
            )
        with self._ledger() as ledger, _START_LOCK:
            job = self._get(ledger, request.job_id)
            if not _same_request(request, job):
                raise IdempotencyConflict(f"{request.job_id}: the request differs from the job's payload")
            if job.state == "planned":
                raise IllegalTransition(f"{request.job_id} must be reserved before start (is planned)")
            if job.state != "reserved" or job.job_token is not None:
                return _status(job)  # started (or being started) already: nothing is launched again
            if Budget(ledger).stopped():
                raise Refused("kill switch active: refusing to start new jobs")
            if job.operation not in self.operations:
                raise Unsupported(f"operation {job.operation!r} is not registered with this runner")
            try:
                self.operations[job.operation].argv(job.payload, "0" * 32, self.paths.jobs / job.job_id)
            except ValueError as exc:
                raise Refused(f"{request.job_id}: {exc}") from None
            if stop.is_set():
                raise PortTimeout(f"{request.job_id}: the caller stopped waiting; nothing was started")
            executor = self._executor(ledger)
            try:
                job, proc = executor.start(request.job_id)
            except RuntimeError as exc:  # ledger races (LedgerError) and the executor's own refusals
                return self._after_failed_start(ledger, executor, request.job_id, exc)
            except OSError as exc:
                self._clear_token(ledger, request.job_id)
                raise PortUnavailable(f"{request.job_id}: the spawn failed ({type(exc).__name__})") from None
            self._watch(job.job_id, proc, executor_limits(request.limits, poll_seconds=self.poll_seconds))
            return _status(job)

    def _after_failed_start(
        self, ledger: Ledger, executor: Executor, job_id: str, exc: RuntimeError
    ) -> ComputeStatus:
        """`Executor.start` raised. If it had spawned the child (the ledger changed between the spawn and the
        `running` transition), stop that child: nothing would supervise it."""
        orphans = _own_children_in(executor.job_dir(job_id))
        if orphans:
            pids = [p.pid for p in orphans]
            _stop_orphans(orphans, grace=1.0)
            why = f"spawned while the job changed in the ledger ({type(exc).__name__}); stopped unsupervised"
            _record(ledger, job_id, "orphan_stopped", self.actor, pids=pids, reason=why)
            try:
                executor.quarantine(job_id, why)
            except OSError as qexc:
                _record(ledger, job_id, "quarantine_failed", self.actor, error=type(qexc).__name__)
            now = self._get(ledger, job_id)
            if now.state == "reserved":
                self._clear_token(ledger, job_id)
                raise PortUnavailable(
                    f"{job_id}: the job changed in the ledger while it was started; its child was stopped "
                    "(re-send to start it)"
                ) from None
            return _status(now)
        now = self._get(ledger, job_id)
        if now.state != "reserved" or now.job_token is not None:
            return _status(now)  # cancelled, or started by someone else meanwhile; we spawned nothing
        if Budget(ledger).stopped():
            raise Refused(str(exc)) from None
        raise PortUnavailable(f"{job_id}: {type(exc).__name__}: {exc}") from None

    def _clear_token(self, ledger: Ledger, job_id: str) -> None:
        with contextlib.suppress(LedgerError):
            job = ledger.get_job(job_id)
            if job.state == "reserved" and job.job_token is not None:
                ledger.update_fields(job_id, expected_version=job.version, actor=self.actor, job_token=None)

    def _watch(self, job_id: str, proc: subprocess.Popen[bytes], limits: Limits) -> None:
        thread = threading.Thread(
            target=self._supervise, args=(job_id, proc, limits), name=f"compute-{job_id}", daemon=True
        )
        with _REGISTRY_LOCK:
            _SUPERVISED[self._key(job_id)] = _Watch(thread, proc, limits.grace_seconds, limits.poll_seconds)
            if not _ATEXIT:
                atexit.register(_stop_supervised_at_exit)
                _ATEXIT.append(True)
        thread.start()

    def _supervise(self, job_id: str, proc: subprocess.Popen[bytes], limits: Limits) -> None:
        """`Executor.supervise` in this thread. An exception is recorded (`supervisor_error`) and leaves the
        ledger row to `reap`; the child is stopped first if it is still running (best effort)."""
        try:
            with self._ledger() as ledger:
                executor = self._executor(ledger)
                try:
                    executor.supervise(job_id, proc, limits)
                except Exception as exc:  # noqa: BLE001 - recorded; the ledger is the record
                    _record(
                        ledger, job_id, "supervisor_error", self.actor,
                        error=type(exc).__name__, message=str(exc)[:200],
                    )  # fmt: skip
                    if _signal_group(proc, signal.SIGTERM):
                        with contextlib.suppress(subprocess.TimeoutExpired):
                            proc.wait(limits.grace_seconds)
                        _signal_group(proc, signal.SIGKILL)
                        with contextlib.suppress(Exception):
                            proc.wait(30)
        except Exception as exc:  # noqa: BLE001 - the ledger could not be opened; reap concludes the job
            _log.warning("compute job %s: supervisor failed (%s)", job_id, type(exc).__name__)
        finally:
            with _REGISTRY_LOCK:
                w = _SUPERVISED.get(self._key(job_id))
                if w is not None and w.thread is threading.current_thread():
                    del _SUPERVISED[self._key(job_id)]

    # ------------------------------------------------------------------ poll, cancel

    def poll(self, job_id: str, *, timeout_s: float) -> ComputeStatus:
        def read(_stop: threading.Event) -> ComputeStatus:
            with self._ledger() as ledger:
                return _status(self._get(ledger, job_id))

        return self.calls.run("poll", read, timeout_s)

    def cancel(self, job_id: str, *, grace_s: float, timeout_s: float) -> ComputeStatus:
        return self.calls.run("cancel", lambda stop: self._cancel(job_id, grace_s, stop), timeout_s)

    def _cancel(self, job_id: str, grace_s: float, stop: threading.Event) -> ComputeStatus:
        with self._ledger() as ledger:
            job = self._get(ledger, job_id)
            if job.state in _ENDED:
                return _status(job)
            if job.state in ("planned", "reserved"):
                with _START_LOCK:  # an in-process start of this job finishes first
                    job = self._get(ledger, job_id)
                    if job.state in ("planned", "reserved"):
                        self._stop_job(ledger, job_id, grace_s)
                        return _status(self._get(ledger, job_id))
            watch = self._watch_of(job_id)
            if watch is not None:
                self._cancel_supervised(ledger, job_id, watch, grace_s, stop)
            else:
                self._stop_job(ledger, job_id, grace_s)
            return _status(self._get(ledger, job_id))

    def _stop_job(self, ledger: Ledger, job_id: str, grace_s: float) -> None:
        try:
            self._executor(ledger).stop_job(job_id, reason=CANCEL_REASON, grace=grace_s)
        except LedgerError as exc:
            raise PortUnavailable(f"{job_id}: {type(exc).__name__}") from None

    def _cancel_supervised(
        self, ledger: Ledger, job_id: str, watch: _Watch, grace_s: float, stop: threading.Event
    ) -> None:
        """Cancel work a supervisor thread of this process watches: write the request, let the supervisor
        stop the work and record the end; if it has not stopped it (the executor did not prove the process
        ours from the ledger), signal the group through the `Popen`, which does."""
        try:
            ledger.request_cancel(job_id, actor=self.actor, reason=CANCEL_REASON)
        except LedgerError as exc:
            raise PortUnavailable(f"{job_id}: {type(exc).__name__}") from None
        self._join(watch, grace_s + 2 * watch.poll_seconds + 1.0, stop)
        if watch.thread.is_alive() and _signal_group(watch.proc, signal.SIGTERM):
            _record(ledger, job_id, "cancel_signalled", self.actor, reason="the supervisor did not stop it")
            self._join(watch, grace_s, stop)
            if watch.thread.is_alive():
                _signal_group(watch.proc, signal.SIGKILL)
        self._join(watch, None, stop)

    @staticmethod
    def _join(watch: _Watch, seconds: float | None, stop: threading.Event) -> None:
        deadline = None if seconds is None else time.monotonic() + seconds
        while watch.thread.is_alive() and (deadline is None or time.monotonic() < deadline):
            if stop.is_set():
                raise PortTimeout("cancel: the caller stopped waiting; the stop goes on")
            watch.thread.join(_JOIN_SLICE_S)

    # ------------------------------------------------------------------ collect

    def collect(self, job_id: str, *, timeout_s: float) -> ComputeOutput:
        return self.calls.run("collect", lambda stop: self._collect(job_id, stop), timeout_s)

    def _collect(self, job_id: str, stop: threading.Event) -> ComputeOutput:
        with self._ledger() as ledger:
            job = self._get(ledger, job_id)
            while job.state not in _ENDED:
                if stop.wait(min(self.poll_seconds, 0.05)):
                    raise PortTimeout(f"job {job_id} has not ended")
                job = self._get(ledger, job_id)
        if job.state == "cancelled":
            raise Cancelled(f"job {job_id} was cancelled")
        if job.state != "succeeded":
            raise WorkFailed(f"job {job_id} ended {job.state}: {job.failure_class}")
        out_dir = self.paths.jobs / job_id / "out"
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

    # ------------------------------------------------------------------ reap

    def reap(self, *, timeout_s: float) -> list[str]:
        return self.calls.run("reap", self._reap, timeout_s)

    def _reap(self, stop: threading.Event) -> list[str]:
        watched = set(self.supervised())
        with self._ledger() as ledger:
            candidates = [
                j
                for j in ledger.jobs(states=("reserved", "running"))
                if j.operation in self.operations
                and j.job_id not in watched
                and not _remote(j)
                and self._unwatched(j)
            ]
            if not candidates:
                return []
            if stop.wait(self.reap_settle_s):
                raise PortTimeout("reap: the caller stopped waiting; nothing was concluded")
            executor = self._executor(ledger)
            reaped = []
            with _START_LOCK:
                watched = set(self.supervised())
                for before in candidates:
                    job = ledger.get_job(before.job_id)
                    if job.version != before.version or job.job_id in watched or not self._unwatched(job):
                        continue  # someone recorded something meanwhile: not ours to conclude
                    with contextlib.suppress(LedgerStale, LedgerError):
                        if self._conclude(ledger, executor, job):
                            reaped.append(job.job_id)
            return sorted(reaped)

    def _unwatched(self, job: Job) -> bool:
        """Work whose process is gone (running), or a start that never recorded its spawn (reserved with a
        token and no process carrying it)."""
        if job.state == "running":
            return not (job.pid is not None and is_owned(job.pid, job.pid_create_time, job.job_token))
        return job.job_token is not None and _process_with_token(job.job_token) is None

    def _conclude(self, ledger: Ledger, executor: Executor, job: Job) -> bool:
        """W04's rules for work nobody watches; True when the job was marked `lost`."""
        job_dir = executor.job_dir(job.job_id)
        if job.state == "reserved":
            if not (job_dir / "started").exists():
                ledger.update_fields(
                    job.job_id, expected_version=job.version, actor=self.actor, job_token=None
                )
                return False  # the spawn never happened: the job can be submitted again
            why = "started but no process and no record of the end"
        else:
            ok, verification = verify_result(job_dir / "out")
            if ok:
                ledger.transition(
                    job.job_id,
                    "succeeded",
                    expected_version=job.version,
                    actor=self.actor,
                    reason=f"completed while unobserved; {verification}",
                    result_json={"recovered": True, "verification": verification},
                )
                return False
            why = f"process gone, {verification}; not re-run automatically"
        ledger.transition(
            job.job_id,
            "lost",
            expected_version=job.version,
            actor=self.actor,
            reason=why,
            failure_class="lost",
        )
        try:
            executor.quarantine(job.job_id, f"lost: {why}")
        except OSError as exc:  # the job is lost either way; the outputs stay where they are
            _record(ledger, job.job_id, "quarantine_failed", self.actor, error=type(exc).__name__)
        return True


def _remote(job: Job) -> bool:
    """A job a remote runner sent (V12: its result holds a remote record, `result_json["remote"]` with the
    endpoint id): it has no local process, so `reap` leaves it to that runner. A container runner's job (V09)
    has its local supervising process and is concluded here like any local job."""
    record = (job.result or {}).get("remote")
    return isinstance(record, Mapping) and isinstance(record.get("endpoint_id"), str)


def _process_with_token(token: str) -> psutil.Process | None:
    """A process whose command line carries the job token (W04's `_find_by_token`)."""
    for p in psutil.process_iter(["cmdline"]):
        with contextlib.suppress(psutil.Error):
            if token in (p.info["cmdline"] or []):
                return p
    return None


def _own_children_in(job_dir: Path) -> list[psutil.Process]:
    """Direct children of this process started for `job_dir` (`--workdir <job_dir>` on the command line)
    that no supervisor thread watches: a child of ours cannot be another process's."""
    with _REGISTRY_LOCK:
        watched = {w.proc.pid for w in _SUPERVISED.values()}
    found = []
    for p in psutil.Process().children(recursive=False):
        with contextlib.suppress(psutil.Error):
            cmd = p.cmdline()
            if p.pid not in watched and any(
                a == "--workdir" and b == str(job_dir) for a, b in itertools.pairwise(cmd)
            ):
                found.append(p)
    return found


def _stop_orphans(procs: list[psutil.Process], *, grace: float) -> None:
    """TERM each child's group (each is a session leader), wait, KILL what is left; reap them."""
    for p in procs:
        with contextlib.suppress(ProcessLookupError, PermissionError, psutil.Error):
            if os.getpgid(p.pid) == p.pid:
                os.killpg(p.pid, signal.SIGTERM)
            else:
                p.terminate()
    _gone, alive = psutil.wait_procs(procs, timeout=grace)
    for p in alive:
        with contextlib.suppress(ProcessLookupError, PermissionError, psutil.Error):
            if os.getpgid(p.pid) == p.pid:
                os.killpg(p.pid, signal.SIGKILL)
            p.kill()
    psutil.wait_procs(alive, timeout=grace)


__all__ = ["LocalComputeRunner", "executor_limits"]
