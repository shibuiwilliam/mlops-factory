"""P06-S1: the local ComputeRunner passes the ComputeRunner conformance suite over REAL executor jobs, and the
stage cache keys of local runs are those before P06 (golden).

The harness drives `adapters.local.LocalComputeRunner` over a real ledger (`.factory/control.db` in a tmp
project) and real children: each job is `python -I -c <CHILD>` started by today's `Executor` (its own session
and process group, the job token on its command line, the environment allowlist). The child announces itself
in `<job>/launches/<pid>` and then waits for a control file that tells it to write outputs and a result
manifest and exit 0 (`complete`), so every state the checks see was produced by the executor and the ledger.

Faults are injected where a local adapter's transport is: the call seam `BoundedCalls` (stall, late answer,
lost answer), as P04 does. The other hooks act on the real state:

- `restart`: a new runner object over the same ledger (supervisor threads of this process stay);
- `effects("launch")`: children that really started (launch files), after waiting for every token the runner
  wrote (one token per `Executor.start`) to show up as a child;
- a supervisor thread "dies" as its process would: the kill switch callable the harness gives the executor
  raises a `BaseException` in that thread (the only harness code inside the executor's loop), so nothing is
  recorded, signalled or reaped by it;
- `disown`: the supervisor dies (the child keeps running) and the job's recorded process start time is
  changed, so nothing proves the process ours: `cancel` must not signal it and ends the job `lost`;
- `abandon`: the supervisor dies and the work is killed, so nobody records its end; `reap` must conclude it;
- `complete` after a cancel: the process is gone (SIGTERM, grace, SIGKILL), so the late exit 0 cannot happen
  through this hook; `test_p06_s1_a_late_exit_0_after_the_cancel_is_not_adopted` makes it happen for real
  (a child that exits 0 with a result on SIGTERM).

Mutated runners show that the checks reach the real adapter.

Golden keys: the stage cache key of every stage of every case is computed from the real pipeline specs and
params, over a tmp project whose code and input files are fixed placeholder bytes and whose interpreter
facts are fixed, and compared with the literal keys computed before P06 changed `stagecache.py`. A second
test copies the real code into the tmp project and compares with the v2 formula as it was before P06. No
stage is run.
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NoReturn, cast

import psutil
import pytest

from mlops_factory import composition
from mlops_factory.adapters.local import BoundedCalls, LocalComputeRunner
from mlops_factory.adapters.local.compute import executor_limits
from mlops_factory.canonical import digest_bytes, digest_file, digest_json
from mlops_factory.contracts.pipeline_spec import stage_cache_key_from_files
from mlops_factory.control import executor as exmod
from mlops_factory.control.budget import STOP_FLAG, Budget
from mlops_factory.control.executor import Executor, Operation
from mlops_factory.control.ledger import Ledger
from mlops_factory.control.operations import registry
from mlops_factory.orchestration import stagecache as sc
from mlops_factory.orchestration.spec import load_params_doc, load_spec, normalise_params
from mlops_factory.paths import FactoryPaths
from mlops_factory.ports import ComputeRunner
from mlops_factory.ports.common import Promise
from mlops_factory.ports.compute import ComputeLimits, ComputeOutput, ComputeRequest
from mlops_factory.ports.errors import (
    Cancelled,
    IdempotencyConflict,
    NotFound,
    PortUnavailable,
    Refused,
    Unsupported,
    WorkFailed,
)
from mlops_factory.profiles import get_profile
from mlops_factory.testing.kits.ports.conformance import (
    SUITES,
    ComputeRunnerHarness,
    NotApplicable,
    run_check,
    run_suite,
)
from mlops_factory.testing.kits.ports.fakes import FakeComputeRunner

ROOT = Path(__file__).resolve().parents[2]
HARNESS = "p06-harness"
HOLD_S = 1.5  # how long a held call waits when nobody stops it: longer than the kit's TIMEOUT_BOUND_S
WAIT_S = 10.0
MARK = "p06-compute-child"
CASES = ("anomaly_demo", "forecast_demo", "fraud_demo", "nlp_demo", "recommendation_demo", "vision_demo")

# The child: `python -I -c CHILD <mode> [--opt v ...] --workdir <job dir> --job-token <token>`.
CHILD = f"""# {MARK}
import hashlib, json, os, signal, subprocess, sys, time
a = sys.argv[1:]
work = a[a.index("--workdir") + 1]
mode = a[0]
os.makedirs(os.path.join(work, "launches"), exist_ok=True)
with open(os.path.join(work, "launches", str(os.getpid())), "w") as fh:
    fh.write("{MARK}")
out = os.path.join(work, "out")

def finish(files):
    os.makedirs(out, exist_ok=True)
    digests = {{}}
    for name, data in files.items():
        with open(os.path.join(out, name), "wb") as fh:
            fh.write(data)
        digests[name] = "sha256:" + hashlib.sha256(data).hexdigest()
    with open(os.path.join(out, ".result.tmp"), "w") as fh:
        json.dump({{"files": digests}}, fh)
    os.replace(os.path.join(out, ".result.tmp"), os.path.join(out, "result.json"))
    os._exit(0)

if mode == "term_ok":
    signal.signal(signal.SIGTERM, lambda *_: finish({{"late.bin": b"late result"}}))
if mode == "group":
    g = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(60)  # {MARK}"])
    with open(os.path.join(work, "grandchild"), "w") as fh:
        fh.write(str(g.pid))
control = os.path.join(work, "control.json")
deadline = time.time() + 60
while time.time() < deadline:
    if os.path.exists(control):
        with open(control) as fh:
            doc = json.load(fh)
        finish({{k: bytes.fromhex(v) for k, v in doc["files"].items()}})
    time.sleep(0.02)
sys.exit(5)
"""


class PyOperation(Operation):
    """A registered operation whose child is `python -I -c CHILD` (the payload checks are `Operation`'s)."""

    def argv(self, payload: Mapping[str, Any], token: str, job_dir: Path) -> list[str]:
        out = super().argv(payload, token, job_dir)
        assert out[1:3] == ["-I", "-m"]
        return [out[0], "-I", "-c", CHILD, *out[4:]]


OPERATIONS: dict[str, Operation] = {
    "train": PyOperation("p06.train", frozenset({"trial", "seed"}), result_manifest=True),
    "work": PyOperation("p06.work", frozenset(), result_manifest=True),
}


# ============================================================================== the fault seam


class _Held(Exception):
    """A held call ended without being applied (its caller should have timed out long before)."""


class FaultyCalls(BoundedCalls):
    """`BoundedCalls` with the kit's transport faults (stall: held, not applied; late: applied, then the
    answer is held past the limit; lose: applied, then the response is lost). `bounded=False` is the
    mutation of an adapter that ignores its limit."""

    def __init__(self, *, bounded: bool = True) -> None:
        self._faults: dict[str, set[str]] = {"stall": set(), "late": set(), "lose": set()}
        self._bounded = bounded

    def arm(self, fault: str, op: str) -> None:
        self._faults[fault].add(op)

    def _take(self, fault: str, op: str) -> bool:
        found = op in self._faults[fault]
        self._faults[fault].discard(op)
        return found

    @staticmethod
    def _hold(stop: threading.Event) -> NoReturn:
        stop.wait(HOLD_S)
        raise _Held("held call released without being applied")

    def _bounded_run[T](self, op: str, fn: Callable[[threading.Event], T], timeout_s: float) -> T:
        if self._bounded:
            return super().run(op, fn, timeout_s)
        return fn(threading.Event())

    def run[T](self, op: str, fn: Callable[[threading.Event], T], timeout_s: float) -> T:
        if self._take("stall", op):
            return self._bounded_run(op, self._hold, timeout_s)
        if self._take("late", op):
            fn(threading.Event())
            return self._bounded_run(op, self._hold, timeout_s)
        if self._take("lose", op):
            fn(threading.Event())
            raise PortUnavailable(f"{op}: the response was lost")
        return self._bounded_run(op, fn, timeout_s)


# ============================================================================== the harness


class _SupervisorDied(BaseException):
    """Ends a supervisor thread as the death of its process would: past every `except Exception`, so neither
    the executor nor the runner records anything, signals the child or reaps it."""


_CURRENT = threading.local()  # the job a supervisor thread watches


class HarnessRunner(LocalComputeRunner):
    """The local runner, with today's executor; the supervisor of a job in `dead` dies (the executor's kill
    switch callable raises `_SupervisorDied` in that supervisor's thread, at its next poll or before it
    records the end)."""

    dead: set[str] = set()
    held: dict[str, tuple[threading.Event, threading.Event]] = {}  # job -> (entered, release)

    def _executor(self, ledger: Ledger) -> Executor:
        budget = Budget(ledger)

        def stop_flag() -> bool:
            job = getattr(_CURRENT, "job", None)
            if job in self.held:  # the supervisor pauses here (between two polls of its loop)
                entered, release = self.held[job]
                entered.set()
                release.wait(WAIT_S)
            if job in self.dead:
                raise _SupervisorDied(job)
            return budget.stopped()

        return Executor(
            ledger, self.paths, self.operations, profile=self.profile, actor=self.actor, stop_flag=stop_flag
        )

    def _supervise(self, job_id: str, proc: Any, limits: Any) -> None:
        _CURRENT.job = job_id
        with contextlib.suppress(_SupervisorDied):
            super()._supervise(job_id, proc, limits)


def _wait(pred: Callable[[], bool], what: str, timeout: float = WAIT_S) -> None:
    deadline = time.monotonic() + timeout
    while not pred():
        if time.monotonic() > deadline:
            raise AssertionError(f"harness: {what} did not happen within {timeout} s")
        time.sleep(0.02)


def _alive(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


class ComputeH:
    """A tmp project with its own ledger; the port is a real `LocalComputeRunner` (or a mutation of it)."""

    def __init__(
        self,
        root: Path,
        *,
        runner: type[HarnessRunner] = HarnessRunner,
        bounded: bool = True,
        poll_seconds: float = 0.05,
    ) -> None:
        self.root = root
        self.paths = FactoryPaths(root)
        self.calls = FaultyCalls(bounded=bounded)
        self.dead: set[str] = set()
        self.held: dict[str, tuple[threading.Event, threading.Event]] = {}
        self._runner = runner
        self._poll = poll_seconds
        self._port = self._new()

    def _new(self) -> HarnessRunner:
        port = self._runner(
            self.paths, OPERATIONS, calls=self.calls, poll_seconds=self._poll, reap_settle_s=0.3
        )
        port.dead = self.dead
        port.held = self.held
        return port

    @property
    def port(self) -> ComputeRunner:
        return self._port

    @property
    def runner(self) -> HarnessRunner:
        return self._port

    def ledger(self) -> Ledger:
        return Ledger(self.paths.control_db)

    def job(self, job_id: str) -> Any:
        with contextlib.closing(self.ledger()) as led:
            return led.get_job(job_id)

    # -------------------------------------------------------------- faults

    def stall_next(self, op: str) -> None:
        self.calls.arm("stall", op)

    def late_next(self, op: str) -> None:
        self.calls.arm("late", op)

    def lose_next(self, op: str) -> None:
        self.calls.arm("lose", op)

    def restart(self) -> None:
        self._port = self._new()

    def _launch_files(self) -> list[Path]:
        return sorted(self.paths.jobs.glob("*/launches/*")) if self.paths.jobs.is_dir() else []

    def _tokens_written(self) -> int:
        with contextlib.closing(self.ledger()) as led:
            rows = led.conn.execute(
                "SELECT detail_json FROM events WHERE entity='job' AND kind='fields' AND actor=?",
                (self._port.actor,),
            ).fetchall()
        return sum(1 for r in rows if json.loads(r["detail_json"]).get("job_token"))

    def effects(self, kind: str) -> int:
        if kind != "launch":
            return 0
        expected = self._tokens_written()
        with contextlib.suppress(AssertionError):
            _wait(lambda: len(self._launch_files()) >= expected, "every started child announcing itself", 5)
        return len(self._launch_files())

    # -------------------------------------------------------------- jobs

    def add_job(
        self,
        job_id: str,
        operation: str,
        *,
        args: Mapping[str, str | int | float] | None = None,
        positional: Sequence[str] = (),
        reserved: bool = True,
    ) -> None:
        """A ledger job with this payload under the kit's job id, `reserved` (or still `planned`)."""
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
        """Tell the child to write `outputs` and a matching result manifest and exit 0; wait until the
        ledger records an end (at once when the job had ended already: a dead child cannot exit late)."""
        job_dir = self.paths.jobs / job_id
        tmp = job_dir / ".control.tmp"
        tmp.write_text(json.dumps({"files": {k: v.hex() for k, v in outputs.items()}}))
        os.replace(tmp, job_dir / "control.json")
        _wait(lambda: self.job(job_id).state not in ("reserved", "running"), f"the end of {job_id}")

    def corrupt_output(self, job_id: str) -> None:
        out = self.paths.jobs / job_id / "out"
        first = sorted(p for p in out.iterdir() if p.is_file() and p.name != "result.json")[0]
        first.write_bytes(first.read_bytes() + b"\x00")

    def _kill_supervisor(self, job_id: str) -> None:
        self.dead.add(job_id)
        _wait(lambda: job_id not in self.runner.supervised(), f"the supervisor of {job_id} to die")

    def _wait_started(self, job_id: str) -> None:
        launches = self.paths.jobs / job_id / "launches"
        _wait(lambda: launches.is_dir() and any(launches.iterdir()), f"the child of {job_id} to start")

    def change_identity(self, job_id: str) -> None:
        """The recorded process start time no longer matches, so `is_owned` cannot prove the process ours."""
        with contextlib.closing(self.ledger()) as led:
            job = led.get_job(job_id)
            assert job.pid_create_time is not None
            led.update_fields(
                job_id,
                expected_version=job.version,
                actor=HARNESS,
                pid_create_time=job.pid_create_time - 1000.0,
            )

    def disown(self, job_id: str) -> None:
        """Nothing proves the process ours any more: the process that supervised it is gone (its supervisor
        thread dies; the child keeps running) and the recorded identity no longer matches."""
        self._wait_started(job_id)
        self._kill_supervisor(job_id)
        self.change_identity(job_id)

    def abandon(self, job_id: str) -> None:
        """The supervisor of the job dies, and the work is killed: nobody records its end."""
        self._wait_started(job_id)
        self._kill_supervisor(job_id)
        job = self.job(job_id)
        assert job.pid is not None
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(job.pid, signal.SIGKILL)
        _wait(lambda: not _alive(job.pid), f"the child of {job_id} to die")

    # -------------------------------------------------------------- teardown

    def close(self) -> None:
        """Kill every child (and grandchild) this harness started that is still alive."""
        pids = [int(p.name) for p in self._launch_files()]
        pids += (
            [int(p.read_text()) for p in self.paths.jobs.glob("*/grandchild")]
            if self.paths.jobs.is_dir()
            else []
        )
        for pid in pids:
            with contextlib.suppress(psutil.Error, ProcessLookupError, PermissionError, OSError):
                if any(MARK in part for part in psutil.Process(pid).cmdline()):
                    with contextlib.suppress(ProcessLookupError, PermissionError):
                        os.killpg(pid, signal.SIGKILL)
                    os.kill(pid, signal.SIGKILL)


_TYPED: type[ComputeRunnerHarness] = ComputeH  # checked by ty: the harness is a harness of the suite


@pytest.fixture
def harnesses() -> Iterator[list[ComputeH]]:
    made: list[ComputeH] = []
    yield made
    for h in made:
        h.close()


def _maker(base: Path, made: list[ComputeH], **kw: Any) -> Callable[[], ComputeH]:
    counter = iter(range(1_000_000))

    def make() -> ComputeH:
        state = base / f"compute-{next(counter)}"
        state.mkdir(parents=True)
        h = ComputeH(state, **kw)
        made.append(h)
        return h

    return make


def _checks() -> Iterator[str]:
    yield "basics"
    for promise, check in SUITES["ComputeRunner"].promises.items():
        if not isinstance(check, NotApplicable):
            yield promise


# ============================================================================== P06-S1: conformance


@pytest.mark.parametrize("check", list(_checks()))
def test_p06_s1_the_local_runner_passes_each_check_of_the_suite_over_real_jobs(
    check: str, tmp_path: Path, harnesses: list[ComputeH]
) -> None:
    suite = SUITES["ComputeRunner"]
    fn = suite.basics if check == "basics" else suite.promises[cast(Promise, check)]
    assert not isinstance(fn, NotApplicable)
    work = tmp_path / "work"
    work.mkdir()
    h = _maker(tmp_path / "state", harnesses)()
    run_check(fn, h, work)
    assert h.effects("launch") >= 1, "the check ran no real child"


def test_p06_s1_run_suite_reports_no_failure_and_no_unsupported_capability(
    tmp_path: Path, harnesses: list[ComputeH]
) -> None:
    suite = SUITES["ComputeRunner"]
    report = run_suite(suite, _maker(tmp_path / "state", harnesses), tmp_path / "work")
    assert (report.failures, report.unsupported) == ([], [])
    assert not [p for p, c in suite.promises.items() if isinstance(c, NotApplicable)]  # all five apply


class _ArgsBlindRunner(HarnessRunner):
    """Mutation: takes the job's own payload instead of comparing the request with it."""

    def _submit(self, request: ComputeRequest, stop: threading.Event) -> Any:
        with contextlib.closing(Ledger(self.paths.control_db)) as led:
            job = led.get_job(request.job_id)
        same = {"args": job.payload["args"], "positional": tuple(job.payload["positional"])}
        return super()._submit(request.model_copy(update=same), stop)


class _TrustingRunner(HarnessRunner):
    """Mutation: collect returns the manifest's digests without re-hashing the outputs."""

    def _collect(self, job_id: str, stop: threading.Event) -> ComputeOutput:
        manifest = self.paths.jobs / job_id / "out" / "result.json"
        _wait(manifest.is_file, "the manifest")
        return ComputeOutput(job_id=job_id, outputs=json.loads(manifest.read_text())["files"])


class _NoReapRunner(HarnessRunner):
    """Mutation: reap concludes nothing."""

    def _reap(self, stop: threading.Event) -> list[str]:
        return []


@pytest.mark.parametrize(
    ("check", "kw", "expected"),
    [
        ("duplicate", {"runner": _ArgsBlindRunner}, "a request unlike the job: returned"),
        ("corrupt", {"runner": _TrustingRunner}, "collect of corrupt outputs: returned"),
        ("basics", {"runner": _NoReapRunner}, "reap did not mark the abandoned work"),
        ("timeout", {"bounded": False}, "stalled submit: raised _Held"),
    ],
)
def test_p06_s1_the_checks_reach_the_real_runner_and_catch_a_broken_one(
    check: str, kw: dict[str, Any], expected: str, tmp_path: Path, harnesses: list[ComputeH]
) -> None:
    suite = SUITES["ComputeRunner"]
    fn = suite.basics if check == "basics" else suite.promises[cast(Promise, check)]
    assert not isinstance(fn, NotApplicable)
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(AssertionError, match=expected):
        run_check(fn, _maker(tmp_path / "state", harnesses, **kw)(), work)


# ========================================================================= P06-S1: real executor behaviour


def _request(job_id: str, mode: str, limits: ComputeLimits | None = None) -> ComputeRequest:
    return ComputeRequest(
        job_id=job_id,
        operation="work",
        positional=(mode,),
        limits=limits or ComputeLimits(wall_seconds=60, rss_bytes=1 << 30, grace_seconds=1.0),
    )


@pytest.fixture
def h(tmp_path: Path, harnesses: list[ComputeH]) -> ComputeH:
    return _maker(tmp_path / "state", harnesses)()


def test_p06_s1_the_wall_time_limit_ends_a_real_slow_job_as_timeout(h: ComputeH) -> None:
    h.add_job("slow", "work", positional=["wait"])
    limits = ComputeLimits(wall_seconds=0.5, rss_bytes=1 << 30, grace_seconds=0.5)
    started = h.port.submit(_request("slow", "wait", limits), timeout_s=5)
    assert started.state == "running"
    pid = h.job("slow").pid
    t0 = time.monotonic()
    with pytest.raises(WorkFailed, match="timeout"):
        h.port.collect("slow", timeout_s=10)
    assert time.monotonic() - t0 < 5
    status = h.port.poll("slow", timeout_s=5)
    assert (status.state, status.failure_class) == ("failed", "timeout")
    assert not _alive(pid)


def test_p06_s1_cancel_stops_the_whole_process_group(h: ComputeH) -> None:
    h.add_job("grp", "work", positional=["group"])
    h.port.submit(_request("grp", "group"), timeout_s=5)
    marker = h.paths.jobs / "grp" / "grandchild"
    _wait(marker.is_file, "the grandchild")
    grandchild = int(marker.read_text())
    leader = h.job("grp").pid
    assert _alive(grandchild) and _alive(leader)
    status = h.port.cancel("grp", grace_s=0.5, timeout_s=10)
    assert (status.state, status.failure_class) == ("cancelled", "cancelled")
    _wait(lambda: not _alive(grandchild) and not _alive(leader), "the group to be gone", 5)
    with pytest.raises(Cancelled):
        h.port.collect("grp", timeout_s=5)


def test_p06_s1_a_late_exit_0_after_the_cancel_is_not_adopted(h: ComputeH) -> None:
    h.add_job("late", "work", positional=["term_ok"])
    h.port.submit(_request("late", "term_ok"), timeout_s=5)
    _wait(lambda: bool(h._launch_files()), "the child to start")
    status = h.port.cancel("late", grace_s=2.0, timeout_s=15)
    assert status.state == "cancelled"
    job = h.job("late")
    assert job.exit_code == 0  # the child did exit 0 with a verifiable result ...
    with pytest.raises(Cancelled):  # ... after the cancel request, so it is not adopted
        h.port.collect("late", timeout_s=5)
    assert not (h.paths.jobs / "late" / "out" / "result.json").exists()
    quarantined = h.paths.quarantine / "late"
    assert (quarantined / "late.bin").read_bytes() == b"late result"
    assert json.loads((quarantined / "QUARANTINE.json").read_text())["job_id"] == "late"


def test_p06_s1_a_succeeded_job_returns_its_verified_outputs(h: ComputeH) -> None:
    h.add_job("ok", "work", positional=["wait"])
    h.port.submit(_request("ok", "wait"), timeout_s=5)
    h.complete("ok", {"model.bin": b"weights"})
    out = h.port.collect("ok", timeout_s=5)
    assert out.outputs == {"model.bin": digest_bytes(b"weights")}
    assert h.port.poll("ok", timeout_s=5).state == "succeeded"
    assert h.port.cancel("ok", grace_s=0.1, timeout_s=5).state == "succeeded"  # ended work is unchanged
    assert h.effects("launch") == 1


def test_p06_s1_errors_map_to_port_errors_and_launch_nothing(h: ComputeH) -> None:
    for call in (
        lambda: h.port.submit(_request("missing", "wait"), timeout_s=5),
        lambda: h.port.poll("missing", timeout_s=5),
        lambda: h.port.cancel("missing", grace_s=0.1, timeout_s=5),
        lambda: h.port.collect("missing", timeout_s=5),
    ):
        with pytest.raises(NotFound):
            call()
    h.add_job("unknown-op", "elsewhere", positional=["wait"])
    with pytest.raises(Unsupported):
        h.port.submit(
            _request("unknown-op", "wait").model_copy(update={"operation": "elsewhere"}), timeout_s=5
        )
    h.add_job("optlike", "work", positional=["-x"])
    with pytest.raises(Refused, match="looks like an option"):
        h.port.submit(_request("optlike", "-x"), timeout_s=5)
    h.add_job("remote", "work", positional=["wait"])
    with pytest.raises(Refused, match="env_digest"):
        h.port.submit(
            _request("remote", "wait").model_copy(update={"env_digest": digest_bytes(b"env")}), timeout_s=5
        )
    with pytest.raises(ValueError, match="timeout_s"):
        h.port.poll("remote", timeout_s=0)
    # `7.0` is not the job's `7`: `Operation.argv` would pass another string to the child
    h.add_job("typed", "train", args={"trial": "t", "seed": 7}, positional=["wait"])
    typed = ComputeRequest(
        job_id="typed",
        operation="train",
        args={"trial": "t", "seed": 7.0},
        positional=("wait",),
        limits=ComputeLimits(wall_seconds=60, rss_bytes=1 << 30),
    )
    assert typed.args["seed"] == 7 and isinstance(typed.args["seed"], float)
    with pytest.raises(IdempotencyConflict):
        h.port.submit(typed, timeout_s=5)
    # input digests: a local job reads its inputs from the tree its payload names; refused, not ignored
    with pytest.raises(Refused, match="input digests"):
        h.port.submit(
            _request("remote", "wait").model_copy(update={"inputs": {"data": digest_bytes(b"d")}}),
            timeout_s=5,
        )
    for job_id in ("unknown-op", "optlike", "remote", "typed"):
        job = h.job(job_id)
        assert (job.state, job.job_token, job.pid) == ("reserved", None, None)
    assert h.effects("launch") == 0


def test_p06_s1_reap_leaves_live_work_alone_and_requeues_a_spawn_that_never_happened(h: ComputeH) -> None:
    h.add_job("live", "work", positional=["wait"])
    h.port.submit(_request("live", "wait"), timeout_s=5)
    h.restart()  # a new runner object: the supervisor thread of this process still watches the job
    assert h.port.reap(timeout_s=5) == []
    assert h.port.poll("live", timeout_s=5).state == "running"
    # a crash between the token and the spawn (W04's `after_token`): reserved, token set, no process
    h.add_job("crashed", "work", positional=["wait"])
    with contextlib.closing(h.ledger()) as led:
        job = led.get_job("crashed")
        led.update_fields("crashed", expected_version=job.version, actor=HARNESS, job_token="f" * 32)
    assert h.port.submit(_request("crashed", "wait"), timeout_s=5).state == "reserved"  # not started twice
    assert h.port.reap(timeout_s=5) == []  # never started: requeued, not lost
    assert h.job("crashed").job_token is None
    assert h.port.submit(_request("crashed", "wait"), timeout_s=5).state == "running"
    h.complete("crashed", {"a.bin": b"a"})
    h.complete("live", {"b.bin": b"b"})
    assert h.effects("launch") == 2


# ========================================================================= P06-S1: review regressions


def _events(h: ComputeH, job_id: str, kind: str) -> list[dict[str, Any]]:
    with contextlib.closing(h.ledger()) as led:
        rows = led.conn.execute(
            "SELECT detail_json FROM events WHERE entity='job' AND entity_id=? AND kind=?", (job_id, kind)
        ).fetchall()
    return [json.loads(r["detail_json"]) for r in rows]


def _carrying(token: str) -> list[int]:
    """Live (not zombie) processes whose command line carries the token."""
    out = []
    for p in psutil.process_iter(["cmdline"]):
        with contextlib.suppress(psutil.Error):
            if token in (p.info["cmdline"] or []) and p.status() != psutil.STATUS_ZOMBIE:
                out.append(p.pid)
    return out


def _racing_popen(h: ComputeH, write: Callable[[Ledger], object], tokens: list[str]) -> type[Any]:
    """A `Popen` that lets another ledger write land between the spawn and the `running` transition."""

    class RacingPopen(subprocess.Popen[bytes]):
        def __init__(self, args: list[str], *a: Any, **kw: Any) -> None:
            super().__init__(args, *a, **kw)
            tokens.append(args[args.index("--job-token") + 1])
            with contextlib.closing(h.ledger()) as led:
                write(led)

    return RacingPopen


def test_p06_s1_a_cancel_between_spawn_and_running_leaves_no_unsupervised_child(
    h: ComputeH, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review repro `orphan.py`: the start loses to a cancel; the spawned child must not run on."""
    h.add_job("j", "work", positional=["wait"])
    tokens: list[str] = []
    cancel = _racing_popen(
        h, lambda led: led.request_cancel("j", actor="other-thread", reason="user cancel"), tokens
    )
    monkeypatch.setattr(exmod.subprocess, "Popen", cancel)
    status = h.port.submit(_request("j", "wait"), timeout_s=10)
    monkeypatch.undo()
    assert status.state == "cancelled" and len(tokens) == 1
    assert _carrying(tokens[0]) == []
    assert [e["pids"] for e in _events(h, "j", "orphan_stopped")] != []
    assert h.runner.supervised() == [] and h.port.reap(timeout_s=10) == []
    assert h.port.cancel("j", grace_s=0.2, timeout_s=10).state == "cancelled"


def test_p06_s1_a_field_update_between_spawn_and_running_stops_the_child_and_a_resend_starts_once(
    h: ComputeH, monkeypatch: pytest.MonkeyPatch
) -> None:
    h.add_job("j", "work", positional=["wait"])
    tokens: list[str] = []

    def touch(led: Ledger) -> None:
        job = led.get_job("j")
        led.update_fields(
            "j", expected_version=job.version, actor="other", heartbeat_at="2026-12-04T00:00:00"
        )

    monkeypatch.setattr(exmod.subprocess, "Popen", _racing_popen(h, touch, tokens))
    with pytest.raises(PortUnavailable, match="re-send"):
        h.port.submit(_request("j", "wait"), timeout_s=10)
    monkeypatch.undo()
    assert _carrying(tokens[0]) == []
    job = h.job("j")
    assert (job.state, job.job_token) == ("reserved", None)
    assert len(_events(h, "j", "orphan_stopped")) == 1
    assert h.port.submit(_request("j", "wait"), timeout_s=10).state == "running"
    assert h.runner.supervised() == ["j"]
    h.complete("j", {"m.bin": b"m"})
    assert h.port.collect("j", timeout_s=5).outputs == {"m.bin": digest_bytes(b"m")}


_EXITING = """
import os, signal, sys
sys.path.insert(0, {tests!r})
import test_p06_compute_runner as t
h = t.ComputeH(t.Path({root!r}))
h.add_job("j", "work", positional=["wait"])
limits = t.ComputeLimits(wall_seconds=60, rss_bytes=1 << 30, grace_seconds=0.5)
print(h.port.submit(t._request("j", "wait", limits), timeout_s=10).state, flush=True)
h._wait_started("j")
if {kill}:
    os.kill(os.getpid(), signal.SIGKILL)
"""


def _exiting(tmp_path: Path, *, kill: bool) -> ComputeH:
    root = tmp_path / ("killed" if kill else "exited")
    code = _EXITING.format(tests=str(Path(__file__).parent), root=str(root), kill=kill)
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False
    )
    assert done.stdout.strip() == "running", done.stderr[-2000:]
    assert done.returncode == (-signal.SIGKILL if kill else 0), done.stderr[-2000:]
    return ComputeH(root)


def test_p06_s1_a_process_that_exits_cancels_the_jobs_it_supervises(
    tmp_path: Path, harnesses: list[ComputeH]
) -> None:
    """Review repro `exit1.py`/`exit2.py`: the submitting process exits; its child must not run on."""
    h = _exiting(tmp_path, kill=False)
    harnesses.append(h)
    job = h.job("j")
    assert (job.state, job.failure_class) == ("cancelled", "cancelled")  # recorded before the process ended
    assert job.pid is not None and not _alive(job.pid)
    assert _events(h, "j", "fields")[-1].get("cancel_requested") == 1


def test_p06_s1_after_a_sigkill_of_the_supervising_process_the_work_is_left_to_reconciliation(
    tmp_path: Path, harnesses: list[ComputeH]
) -> None:
    """The stated limit: SIGKILL runs no `atexit`; the row stays `running`, reap leaves the live process
    alone (W04's `Controller.reconcile` adopts it) and concludes it once it is gone."""
    h = _exiting(tmp_path, kill=True)
    harnesses.append(h)
    job = h.job("j")
    assert job.state == "running" and job.pid is not None and _alive(job.pid)
    assert h.port.reap(timeout_s=10) == []
    os.killpg(job.pid, signal.SIGKILL)
    _wait(lambda: not _alive(job.pid), "the child to die")
    assert h.port.reap(timeout_s=10) == ["j"]
    assert h.port.poll("j", timeout_s=5).state == "lost"


def test_p06_s1_cancel_of_our_own_exited_child_records_its_exit_not_lost(h: ComputeH) -> None:
    """Review issue 3: the child has exited but is not reaped yet (a zombie: `is_owned` cannot read it).
    A cancel through the supervising process must let the supervisor record the exit, not mark it `lost`."""
    h.add_job("j", "work", positional=["wait"])
    h.port.submit(_request("j", "wait"), timeout_s=5)
    h._wait_started("j")
    entered, release = threading.Event(), threading.Event()
    h.held["j"] = (entered, release)
    assert entered.wait(WAIT_S)  # the supervisor pauses between two polls
    (h.paths.jobs / "j" / "control.json").write_text(json.dumps({"files": {"m.bin": b"m".hex()}}))
    pid = h.job("j").pid
    _wait(lambda: psutil.Process(pid).status() == psutil.STATUS_ZOMBIE, "the child to exit (unreaped)")
    statuses: list[Any] = []
    canceller = threading.Thread(
        target=lambda: statuses.append(h.port.cancel("j", grace_s=0.5, timeout_s=20))
    )
    canceller.start()
    _wait(lambda: h.job("j").cancel_requested, "the cancel request")
    del h.held["j"]
    release.set()
    canceller.join(30)
    assert len(statuses) == 1
    assert (statuses[0].state, statuses[0].exit_code, statuses[0].failure_class) == (
        "cancelled",
        0,
        "cancelled",
    )
    assert _events(h, "j", "supervisor_error") == []


def test_p06_s1_cancel_signals_our_child_through_its_popen_when_the_ledger_identity_does_not_match(
    h: ComputeH,
) -> None:
    """Review repro `lost.py` with a live supervisor: the recorded start time no longer matches, but this
    process holds the child's `Popen`, so the child is ours: it is stopped and the job is `cancelled`."""
    h.add_job("j", "work", positional=["wait"])
    h.port.submit(_request("j", "wait"), timeout_s=5)
    h._wait_started("j")
    h.change_identity("j")
    pid = h.job("j").pid
    status = h.port.cancel("j", grace_s=0.3, timeout_s=20)
    assert (status.state, status.failure_class) == ("cancelled", "cancelled")
    assert not _alive(pid) and h.runner.supervised() == []
    assert len(_events(h, "j", "cancel_signalled")) == 1
    assert _events(h, "j", "supervisor_error") == []


def test_p06_s1_a_supervisor_error_is_recorded_not_swallowed(h: ComputeH) -> None:
    """The remaining limit: another process (its own executor) makes the job `lost` without signalling it;
    the end this process's supervisor then computes cannot be recorded, and that is recorded."""
    h.add_job("j", "work", positional=["wait"])
    h.port.submit(_request("j", "wait"), timeout_s=5)
    h._wait_started("j")
    h.change_identity("j")
    with contextlib.closing(h.ledger()) as led:
        other = Executor(led, h.paths, OPERATIONS, actor="another-process")
        assert other.stop_job("j", reason="stop from elsewhere", grace=0.2) == "lost"
    pid = h.job("j").pid
    assert _alive(pid)  # not provably ours there: not signalled
    os.killpg(pid, signal.SIGKILL)
    _wait(lambda: h.runner.supervised() == [], "the supervisor to end")
    errors = _events(h, "j", "supervisor_error")
    assert [e["error"] for e in errors] == ["IllegalTransition"]
    assert h.job("j").state == "lost"


def test_p06_s1_reap_records_a_failed_quarantine_and_goes_on(h: ComputeH) -> None:
    for job_id in ("a", "b"):
        h.add_job(job_id, "work", positional=["wait"])
        h.port.submit(_request(job_id, "wait"), timeout_s=5)
        h.abandon(job_id)
        (h.paths.jobs / job_id / "out" / "partial.bin").write_bytes(b"partial")
    h.paths.quarantine.parent.mkdir(parents=True, exist_ok=True)
    h.paths.quarantine.write_bytes(b"not a directory")  # every quarantine move fails (OSError)
    assert h.port.reap(timeout_s=10) == ["a", "b"]
    for job_id in ("a", "b"):
        assert h.job(job_id).state == "lost"
        assert [e["error"] for e in _events(h, job_id, "quarantine_failed")] == ["FileExistsError"]


def test_p06_s1_limits_and_composition(tmp_path: Path) -> None:
    limits = ComputeLimits(
        wall_seconds=12.5,
        rss_bytes=3 << 20,
        log_bytes=7,
        output_bytes=11,
        heartbeat_timeout_s=2.0,
        grace_seconds=0.25,
    )
    ex = executor_limits(limits, poll_seconds=0.1)
    assert (ex.wall_seconds, ex.rss_bytes, ex.log_bytes, ex.output_bytes) == (12.5, 3 << 20, 7, 11)
    assert (ex.heartbeat_timeout, ex.grace_seconds, ex.poll_seconds) == (2.0, 0.25, 0.1)
    paths = FactoryPaths(tmp_path)
    runner = composition.compute_runner(paths)
    assert isinstance(runner, ComputeRunner) and isinstance(runner, LocalComputeRunner)
    assert runner.paths == paths and runner.operations == registry()
    assert isinstance(composition.build(paths).compute, LocalComputeRunner)


# ========================================================================= P06-S1: golden stage cache keys

# Computed before P06 edited `orchestration/stagecache.py` (2026-12-03), over `_project(..., real_code=False)`
# with `_FIXED_INTERPRETER` and the lite profile's thread caps. Recomputed for V09 (2026-12-05: key schema v3,
# whose environment facts name the OS and architecture; every earlier record misses, accepted), with the
# fixture's fixed host (Darwin, arm64). P06 itself left the local key unchanged; V09 changed it. Recomputed
# again for V16 (2026-12-12: the case ids are `<case>_demo`; the key covers the case id and the code paths, so
# every earlier record misses, accepted: ADR-0086).
GOLDEN_KEYS: dict[str, dict[str, str]] = {
    "anomaly_demo": {
        "features": "sha256:e8279fd4a723493c65cf8a6031ce9b2ab3f58d27b7432f2e14b03d15228e66ab",
        "predict_dev": "sha256:ba55e33a89086305e5650b4a189a4c99690b482ccf7d8e787efb60540ed889d2",
        "split": "sha256:5efd8e9e1675d91b065c3fe835522d825504327db2950e5c1ce68354c6fbb1f7",
        "train": "sha256:4f215d2461de7270c64009c6449bafb79568b5f3bd46e869a680ae3abfebe335",
        "validate": "sha256:ca900256f22b7fa6fc9022e447060b060d0a6ffb3bde6c5fe342ec83452ca50e",
    },
    "forecast_demo": {
        "features": "sha256:7f5829ada5091a4e6355a80f8c3d4332f2b56aced1f8184a09461542614faa33",
        "predict_dev": "sha256:bdbc65d9a912bf840179ab21108675a43c195cdfcf7d8effac307cc9d1dac36b",
        "split": "sha256:2f5173b38703431e96029a9080f0fc99f4f753786eff2ddc04ee27eb7f5cf7d8",
        "train": "sha256:4dce7f6a8b0c4bac732bd119c95d1540ace97c37fa769a5d654437a37afa3877",
        "validate": "sha256:278e8937ddfbe266d0d08d92e5ee35224c19ff3d54b00e7356b2d76384d2bd4b",
    },
    "fraud_demo": {
        "features": "sha256:1bbc180e7d5fa7e5555f67805b3e1a0a371eff6797c7146da38b00b2ada71586",
        "predict_dev": "sha256:88b26081ae32834a8690389c358675029cb419df1e7f460854773c01c4352189",
        "split": "sha256:bab99a6b5fc98bd11e75f8fc16e5cf06d10ab05304dd66320aa95a550f323248",
        "train": "sha256:29ab18fe423a22563230681eba75777526d5b308e48a485bb2be8679742fc420",
        "validate": "sha256:578e098ad51815ecc2295e10fa9f0e93619bf6223f926973234da113cf81b080",
    },
    "nlp_demo": {
        "features": "sha256:cc7f9800dcdef8403ba60a39b6e89e0001f9f7e0718a6bfeef6e0fb293eb5cef",
        "predict_dev": "sha256:7482dfc87a661c3693bf7f5c30d714379fca692300364add6c145e0399a3acaf",
        "split": "sha256:1687cfc80df79ead6911c101ca28ece83849d70f41ae89ea6bbf70154e5830f5",
        "train": "sha256:f94112fb2b7e6ac47d67aaf15db0a7986e3428ad5b4d9710168bb9b48291463a",
        "validate": "sha256:f5079bf161f7b65110c65fc69b05374c2ba35d789b5c0065fbdeaf8f7ff32be2",
    },
    "recommendation_demo": {
        "features": "sha256:b53c57bf1c7d1e250f99254a1cbe22a478d165a09655a7c07f7000949a7daf19",
        "predict_dev": "sha256:ee4214af42fd7ecac43d5fb2e042db7f37f1759c6f8511a0f4b3f10cd5fdee3d",
        "split": "sha256:5988635e14d001d72738e82517d8c7ba679535bc9a1f182e285949d7dd2d51b3",
        "train": "sha256:10f2076338e9d87918dbf8fee4be9813f27d167a68b7e68acaa71b9c2679c9af",
        "validate": "sha256:624f0f65862dc4d5bf2ca59a5f19220bc840f51b93e2f013ba64e88158d6c558",
    },
    "vision_demo": {
        "features": "sha256:3d569ed4658d8a6e0482efd94c96ba396a135dc4df2ad058a8896546efd4af88",
        "predict_dev": "sha256:c5100241772dede76be9b44b5a76b90e8cffbba338360ac5066917af1db49660",
        "split": "sha256:aa3c3b528d15600a355dd20857aa00c7a1323210432afeb93082364fc548e385",
        "train": "sha256:67e040c210b443cb3e4dc5a7a1125cc2ff99650191ee5dc7928170088bacebac",
        "validate": "sha256:39b876d28d016bd27ebc5cb518c3a9498086e567db8a6876e8729e38049aec77",
    },
}


@pytest.fixture
def _fixed_interpreter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "python_version", lambda: "3.12.0")
    monkeypatch.setattr(platform, "python_implementation", lambda: "CPython")
    monkeypatch.setattr(platform, "system", lambda: "Darwin")  # V09: the OS and architecture are facts
    monkeypatch.setattr(platform, "machine", lambda: "arm64")


def _project(dest: Path, case: str, *, real_code: bool) -> None:
    """A tmp project with the case's real pipeline spec and params. Every code path and input is a
    placeholder file (or, with `real_code`, the repository's code and contracts; data stays placeholder)."""
    for name in ("pipeline.yaml", "params.yaml"):
        (dest / "pipelines" / case).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "pipelines" / case / name, dest / "pipelines" / case / name)
    spec = load_spec(dest, case)
    code = {p for st in spec.stages for p in spec.code_paths(st.name)}
    paths = code | {i for st in spec.stages for i in st.inputs if not i.startswith("sha256:")}
    for rel in sorted(paths):
        if any(other.startswith(rel + "/") for other in paths):
            (dest / rel).mkdir(parents=True, exist_ok=True)
            continue
        p = dest / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if real_code and (rel in code or rel.startswith("contracts/")):
            shutil.copyfile(ROOT / rel, p)
        else:
            p.write_bytes(b"p06-placeholder:" + rel.encode())
    (dest / ".python-version").write_text("3.12\n")


def _keys(root: Path, case: str, **kw: Any) -> dict[str, str]:
    spec = load_spec(root, case)
    doc = load_params_doc(root, case)
    threads = dict(get_profile("lite").thread_env)
    cache = sc.StageCache(root, case)
    return {st.name: cache.key(spec, st.name, doc, threads=threads, **kw) for st in spec.stages}


def _v2_key_before_p06(root: Path, case: str, stage: str) -> str:
    """The stage cache key as `StageCache.key` computed it before P06 (the v2 formula, restated), with V09's
    change: schema v3 and the OS and architecture of this machine in the environment facts."""
    spec = load_spec(root, case)
    threads = dict(get_profile("lite").thread_env)
    pv = root / ".python-version"
    return digest_json(
        {
            "schema": "factory.stage-cache.key/v3",
            "stage_key": stage_cache_key_from_files(
                spec, stage, root, normalise_params(spec, stage, load_params_doc(root, case))
            ),
            "outputs": sorted(spec.stage(stage).outputs),
            "environment": {
                "python": platform.python_version(),
                "implementation": platform.python_implementation(),
                "python_version_file": digest_file(pv) if pv.is_file() else None,
                "threads": dict(sorted(threads.items())),
                "os": platform.system().lower(),
                "arch": {"aarch64": "arm64", "amd64": "x86_64"}.get(platform.machine(), platform.machine()),
            },
        }
    )


@pytest.mark.usefixtures("_fixed_interpreter")
def test_p06_s1_local_stage_cache_keys_equal_the_golden_keys_of_every_case(tmp_path: Path) -> None:
    got = {}
    for case in CASES:
        _project(tmp_path / case, case, real_code=False)
        got[case] = _keys(tmp_path / case, case)
        assert _keys(tmp_path / case, case, env_digest=None) == got[case]  # a local run passes none
    assert got == GOLDEN_KEYS
    assert sum(len(v) for v in got.values()) == 30


def test_p06_s1_local_keys_over_the_real_code_follow_the_v2_formula_unchanged(tmp_path: Path) -> None:
    for case in CASES:
        root = tmp_path / case
        _project(root, case, real_code=True)
        keys = _keys(root, case)
        assert keys == {stage: _v2_key_before_p06(root, case, stage) for stage in keys}, case


class _RemoteRunner(FakeComputeRunner):
    """A non-local runner (M16/M17, design only): the environment it runs in is named by a digest that
    every request it is given carries."""

    def __init__(self, env_digest: str) -> None:
        super().__init__()
        self.env_digest = env_digest

    def request(self, job_id: str) -> ComputeRequest:
        return ComputeRequest(
            job_id=job_id,
            operation="pipeline.stage",
            positional=("train",),
            args={"case": "fraud_demo"},
            env_digest=self.env_digest,
            limits=ComputeLimits(wall_seconds=60, rss_bytes=1 << 30),
        )


@pytest.mark.usefixtures("_fixed_interpreter")
def test_p06_s1_only_a_non_local_runner_adds_its_environment_digest_to_the_key(
    tmp_path: Path, h: ComputeH
) -> None:
    root = tmp_path / "fraud_demo"
    _project(root, "fraud_demo", real_code=False)
    spec, doc = load_spec(root, "fraud_demo"), load_params_doc(root, "fraud_demo")
    threads = dict(get_profile("lite").thread_env)
    cache = sc.StageCache(root, "fraud_demo")
    local = _request("j", "wait")
    assert local.env_digest is None
    assert (
        cache.key(spec, "train", doc, threads=threads, env_digest=local.env_digest)
        == GOLDEN_KEYS["fraud_demo"]["train"]
    )
    remote_a = _RemoteRunner(digest_bytes(b"linux-x86_64 image a")).request("j")
    remote_b = _RemoteRunner(digest_bytes(b"linux-x86_64 image b")).request("j")
    key_a = cache.key(spec, "train", doc, threads=threads, env_digest=remote_a.env_digest)
    key_b = cache.key(spec, "train", doc, threads=threads, env_digest=remote_b.env_digest)
    assert len({GOLDEN_KEYS["fraud_demo"]["train"], key_a, key_b}) == 3
    assert key_a == cache.key(spec, "train", doc, threads=threads, env_digest=remote_a.env_digest)  # stable
    with pytest.raises(sc.StageCacheError):
        cache.key(spec, "train", doc, threads=threads, env_digest="not-a-digest")
    # the local runner refuses a request that carries an environment digest: a local key never has one
    h.add_job("remote-shaped", "work", positional=["wait"])
    with pytest.raises(Refused, match="env_digest"):
        h.port.submit(
            _request("remote-shaped", "wait").model_copy(update={"env_digest": remote_a.env_digest}),
            timeout_s=5,
        )
    assert h.effects("launch") == 0
