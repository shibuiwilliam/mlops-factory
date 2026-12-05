"""V09-S2 (`-m isolated`, Docker Desktop): the container ComputeRunner passes the ComputeRunner conformance
suite over REAL containers, and its limits hold.

The image is the one `adapters/container/image.py` builds from this repository's uv.lock (its linux/aarch64
resolution, installed with `pip --require-hashes`); the module fixture builds it when Docker does not have it
yet (the pull of the pinned base image and pip's downloads are its only network use). Without Docker, or
when the image cannot be built (for example a uv.lock without the Linux environment), every test here FAILS:
it never skips.

The harness drives `ContainerComputeRunner` over a real ledger in a tmp project. Each job is started by
today's `Executor` as a local supervising process (`container/supervise.py`), which runs a real container
from that image: `python3 -I -c <CHILD>` (the operation's argv with the image's interpreter and `/job` as its
work directory). The child announces itself in `/job/out/launches/` (`/job/out` is the job's only writable
host directory, the host's `out/payload/`) and waits for a control file (`/job/in/control.json`, which the
host writes into the read-only `in/`) that tells it to write outputs and a result manifest and exit 0
(`complete`), so every state the checks see was produced by the executor, the supervisor, Docker and the
ledger.

Faults are injected where the adapter's transport is, the call seam `BoundedCalls` (stall: held, not
applied; late: applied in the caller's thread - that time is excused with `fixture_work` - then held past
the limit; lose: applied, then the answer is lost), as P06 does. The other hooks act on the real state, as in
P06: a supervisor THREAD dies as its process would (the executor's kill switch callable raises in it);
`disown` makes the recorded identity of the supervising process wrong (nothing proves it ours; the container
keeps running); `abandon` kills the supervising process by SIGKILL (its container is then an orphan that
`reap` removes). Mutated runners show that the checks reach the real adapter.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import stat
import threading
import time
import tomllib
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NoReturn, cast

import psutil
import pytest

from mlops_factory.adapters.container import image as cimage
from mlops_factory.adapters.container import supervise as sv
from mlops_factory.adapters.container.compute import (
    SUPERVISOR_MODULE,
    ContainerComputeRunner,
    container_name,
    ledger_id,
)
from mlops_factory.adapters.container.docker import LEDGER_LABEL, Docker, DockerUnavailable
from mlops_factory.adapters.local import BoundedCalls
from mlops_factory.canonical import digest_bytes
from mlops_factory.control.budget import STOP_FLAG, Budget, stop_all
from mlops_factory.control.executor import Executor, Operation
from mlops_factory.control.ledger import Ledger
from mlops_factory.paths import FactoryPaths
from mlops_factory.ports import ComputeRunner
from mlops_factory.ports.common import Promise
from mlops_factory.ports.compute import ComputeLimits, ComputeOutput, ComputeRequest
from mlops_factory.ports.errors import Cancelled, PortUnavailable, WorkFailed
from mlops_factory.testing.kits.ports.conformance import (
    SUITES,
    ComputeRunnerHarness,
    NotApplicable,
    fixture_work,
    run_check,
    run_suite,
)

pytestmark = pytest.mark.isolated

ROOT = Path(__file__).resolve().parents[2]
HARNESS = "v09-harness"
HOLD_S = 1.5  # how long a held call waits when nobody stops it: longer than the kit's TIMEOUT_BOUND_S
WAIT_S = 30.0
MARK = "v09-container-child"

# The child: `python3 -I -c CHILD <mode> [--opt v ...] --workdir /job --job-token <token>`.
CHILD = f"""# {MARK}
import hashlib, json, os, signal, sys, time
a = sys.argv[1:]
work = a[a.index("--workdir") + 1]
mode = a[0]
out = os.path.join(work, "out")
os.makedirs(os.path.join(out, "launches"), exist_ok=True)
with open(os.path.join(out, "launches", os.urandom(8).hex()), "w") as fh:
    fh.write("{MARK}")

def finish(files):
    digests = {{}}
    for name, data in files.items():
        os.makedirs(os.path.dirname(os.path.join(out, name)), exist_ok=True)
        with open(os.path.join(out, name), "wb") as fh:
            fh.write(data)
        digests[name] = "sha256:" + hashlib.sha256(data).hexdigest()
    with open(os.path.join(out, ".result.tmp"), "w") as fh:
        json.dump({{"files": digests}}, fh)
    os.replace(os.path.join(out, ".result.tmp"), os.path.join(out, "result.json"))
    os._exit(0)

def denied(fn):
    try:
        fn()
        return False
    except OSError:
        return True

if mode == "term_ok":
    signal.signal(signal.SIGTERM, lambda *_: finish({{"late.bin": b"late result"}}))
if mode == "facts":
    import platform
    facts = {{"system": platform.system(), "machine": platform.machine(), "uid": os.getuid(),
             "ipv4_routes": open("/proc/net/route").read().splitlines()[1:],
             "python": platform.python_version(),
             "root_denied": denied(lambda: open("/usr/v09-probe", "w").close()),
             "job_denied": denied(lambda: open(os.path.join(work, "junk.bin"), "wb").write(b"x" * 1024)),
             "job_entries": sorted(os.listdir(work)),
             "signal_denied": denied(lambda: os.kill(os.getppid(), signal.SIGSTOP))
                              and denied(lambda: os.kill(1, signal.SIGSTOP)),
             "out_rename_denied": denied(lambda: os.rename(out, os.path.join(work, "out2"))),
             "tmp_bounded": denied(lambda: open("/tmp/big", "wb").write(b"x" * (300 * 1024 * 1024)))}}
    finish({{"facts.json": json.dumps(facts, sort_keys=True).encode()}})
if mode == "source":
    from mlops_factory.canonical import digest_bytes
    finish({{"digest.txt": digest_bytes(b"v09 source").encode()}})
if mode == "memory":
    hog = bytearray(512 * 1024 * 1024)
    for i in range(0, len(hog), 4096):
        hog[i] = 1
    finish({{"never.bin": b"x"}})
if mode == "symlink":
    target = open(os.path.join(work, "in", "canary.txt")).read().strip()
    os.symlink(target, os.path.join(out, "link"))
    os.symlink(os.path.join(target, "q.json"), os.path.join(out, "QUARANTINE.json"))
    finish({{"x.bin": b"x"}})
if mode == "plant":
    target = open(os.path.join(work, "in", "canary.txt")).read().strip()
    os.symlink(os.path.join(target, "q.json"), os.path.join(out, "QUARANTINE.json"))
    os.symlink(target, os.path.join(out, "dirlink"))
    open(os.path.join(out, "partial.bin"), "wb").write(b"p")
    time.sleep(120)
if mode == "sleep5":
    time.sleep(5)
    finish({{"x.bin": b"x"}})
if mode == "loud":
    sys.stdout.write("x" * (2 * 1024 * 1024))
    sys.stdout.flush()
    time.sleep(30)
if mode == "hostile":
    import signal as s
    tried = {{}}
    for pid in (os.getppid(), 1):
        try:
            os.kill(pid, s.SIGSTOP)
            tried[str(pid)] = "stopped"
        except OSError as e:
            tried[str(pid)] = e.errno
    open(os.path.join(out, "tried.json"), "w").write(json.dumps(tried))
    time.sleep(300)
def opt(key, default=None):
    return a[a.index("--" + key) + 1] if "--" + key in a else default
if mode == "deeptree":
    os.chdir(out); os.mkdir("deep"); os.chdir("deep")
    for _ in range(int(opt("levels"))):
        os.mkdir("d" * 40); os.chdir("d" * 40)
    os.symlink("/etc", "evil"); os.mkfifo("pipe")
    finish({{"model.bin": b"weights"}})
if mode == "deepwrite":
    os.mkdir(os.path.join(out, "x"))
    fh = open(os.path.join(out, "x", "big.bin"), "wb")
    os.chdir(out); os.mkdir("deep"); os.chdir("deep")
    for _ in range(int(opt("levels"))):
        os.mkdir("d" * 40); os.chdir("d" * 40)
    os.rename(os.path.join(out, "x"), "x")
    for _ in range(20):
        fh.write(b"x" * (1024 * 1024)); fh.flush()
    time.sleep(30)
if mode == "exitwith":
    sys.exit(int(opt("code")))
if mode == "reserved":
    target = os.path.join(out, opt("name"))
    if opt("kind") == "dir":
        os.mkdir(target)
        open(os.path.join(target, "x"), "w").write("job")
    else:
        open(target, "w").write("job")
    sys.exit(3)
if mode == "collide":
    finish({{"A.bin": b"upper", "a.bin": b"lower"}})
if mode == "exit124":
    sys.exit(124)
if mode == "bigout":
    with open(os.path.join(out, "big.bin"), "wb") as fh:
        fh.write(b"x" * (4 * 1024 * 1024))
    time.sleep(30)
control = os.path.join(work, "in", "control.json")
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
    "train": PyOperation("v09.train", frozenset({"trial", "seed"}), result_manifest=True),
    "work": PyOperation("v09.work", frozenset(), result_manifest=True),
    "named": PyOperation("v09.named", frozenset({"levels", "code", "name", "kind"}), result_manifest=True),
}


# ============================================================================== the image


@pytest.fixture(scope="module")
def image_info(tmp_path_factory: pytest.TempPathFactory) -> cimage.ImageInfo:
    if not Docker().available():
        pytest.fail("Docker is not available: the container runner cannot be verified (fails, never skips)")
    try:
        return cimage.ensure_image(ROOT, lock_dir=tmp_path_factory.getbasetemp().parent)
    except DockerUnavailable as exc:
        pytest.fail(f"the compute image is unavailable: {exc}")


# ============================================================================== the fault seam


class _Held(Exception):
    """A held call ended without being applied (its caller should have timed out long before)."""


class FaultyCalls(BoundedCalls):
    """`BoundedCalls` with the kit's transport faults; `bounded=False`: an adapter that ignores its limit."""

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
            t0 = time.monotonic()
            fn(
                threading.Event()
            )  # applied here, in the caller's thread: the fixture's time, not the adapter's
            fixture_work(time.monotonic() - t0)
            return self._bounded_run(op, self._hold, timeout_s)
        if self._take("lose", op):
            fn(threading.Event())
            raise PortUnavailable(f"{op}: the response was lost")
        return self._bounded_run(op, fn, timeout_s)


# ============================================================================== the harness


class _SupervisorDied(BaseException):
    """Ends a supervisor THREAD as the death of its process would (past every `except Exception`)."""


_CURRENT = threading.local()


class HarnessRunner(ContainerComputeRunner):
    """The container runner; the supervisor thread of a job in `dead` dies at its next poll."""

    dead: set[str] = set()

    def _executor(self, ledger: Ledger) -> Executor:
        budget = Budget(ledger)

        def stop_flag() -> bool:
            if getattr(_CURRENT, "job", None) in self.dead:
                raise _SupervisorDied(_CURRENT.job)
            return budget.stopped()

        return self.new_executor(ledger, stop_flag)

    def _supervise(self, job_id: str, proc: Any, limits: Any) -> None:
        _CURRENT.job = job_id
        with contextlib.suppress(_SupervisorDied):
            super()._supervise(job_id, proc, limits)


def _wait(pred: Callable[[], bool], what: str, timeout: float = WAIT_S) -> None:
    deadline = time.monotonic() + timeout
    while not pred():
        if time.monotonic() > deadline:
            raise AssertionError(f"harness: {what} did not happen within {timeout} s")
        time.sleep(0.05)


def _alive(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


class ContainerH:
    """A tmp project with its own ledger; the port is a real `ContainerComputeRunner` (or a mutation)."""

    def __init__(
        self,
        root: Path,
        info: cimage.ImageInfo,
        *,
        runner: type[HarnessRunner] = HarnessRunner,
        bounded: bool = True,
        source: Path | None = None,
    ) -> None:
        self.root = root
        self.paths = FactoryPaths(root)
        self.info = info
        self.calls = FaultyCalls(bounded=bounded)
        self.docker = Docker()
        self.dead: set[str] = set()
        self._runner = runner
        self._source = source
        self._port = self._new()

    def _new(self) -> HarnessRunner:
        port = self._runner(
            self.paths,
            OPERATIONS,
            image=self.info.container_image(),
            source=self._source,
            calls=self.calls,
            poll_seconds=0.05,
            reap_settle_s=0.3,
        )
        port.dead = self.dead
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

    def container(self, job_id: str) -> Any:
        return self.docker.inspect_container(container_name(self.paths, job_id))

    # -------------------------------------------------------------- faults

    def stall_next(self, op: str) -> None:
        self.calls.arm("stall", op)

    def late_next(self, op: str) -> None:
        self.calls.arm("late", op)

    def lose_next(self, op: str) -> None:
        self.calls.arm("lose", op)

    def restart(self) -> None:
        self._port = self._new()

    def launch_files(self, job_id: str = "*") -> list[Path]:
        found = list(self.paths.jobs.glob(f"{job_id}/out/**/launches/*")) if self.paths.jobs.is_dir() else []
        if self.paths.quarantine.is_dir():
            found += list(self.paths.quarantine.glob(f"{job_id}*/**/launches/*"))
        return sorted(found)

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
            _wait(lambda: len(self.launch_files()) >= expected, "every started job announcing itself", 10)
        return len(self.launch_files())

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
        """Tell the child to write `outputs` and a matching manifest and exit 0; wait until the ledger records
        an end (at once when the job had ended already: a stopped container cannot exit late)."""
        job_dir = self.paths.jobs / job_id
        (job_dir / "in").mkdir(parents=True, exist_ok=True)
        tmp = job_dir / "in" / ".control.tmp"
        tmp.write_text(json.dumps({"files": {k: v.hex() for k, v in outputs.items()}}))
        os.replace(tmp, job_dir / "in" / "control.json")
        try:
            _wait(lambda: self.job(job_id).state not in ("reserved", "running"), f"the end of {job_id}")
        except AssertionError as exc:
            raise AssertionError(f"{exc}; {self.diagnosis(job_id)}") from None

    def diagnosis(self, job_id: str) -> str:
        """What the ledger, the supervising process, its log and the container say (for a failure message)."""
        job = self.job(job_id)
        log = self.paths.jobs / job_id / "job.log"
        tail = log.read_text(errors="replace")[-600:] if log.is_file() else "<no job.log>"
        c = self.container(job_id)
        alive = job.pid is not None and _alive(job.pid)
        watched = job_id in self.runner.supervised()
        container = f"{c.status} exit={c.exit_code}" if c is not None else "none"
        return (
            f"ledger={job.state} supervisor_alive={alive} watched={watched} container={container} "
            f"out={sorted(p.name for p in (self.paths.jobs / job_id / 'out').glob('*'))} log={tail!r}"
        )

    def corrupt_output(self, job_id: str) -> None:
        out = self.paths.jobs / job_id / "out"
        first = sorted(p for p in out.iterdir() if p.is_file() and p.name != "result.json")[0]
        first.write_bytes(first.read_bytes() + b"\x00")

    def wait_started(self, job_id: str) -> None:
        _wait(lambda: bool(self.launch_files(job_id)), f"the container of {job_id} to start")

    def _kill_supervisor_thread(self, job_id: str) -> None:
        self.dead.add(job_id)
        _wait(lambda: job_id not in self.runner.supervised(), f"the supervisor thread of {job_id} to die")

    def disown(self, job_id: str) -> None:
        """Nothing proves the supervising process ours any more: the thread that watched it dies (the
        process and its container keep running) and its recorded start time no longer matches."""
        self.wait_started(job_id)
        self._kill_supervisor_thread(job_id)
        with contextlib.closing(self.ledger()) as led:
            job = led.get_job(job_id)
            assert job.pid_create_time is not None
            led.update_fields(
                job_id,
                expected_version=job.version,
                actor=HARNESS,
                pid_create_time=job.pid_create_time - 1000.0,
            )

    def abandon(self, job_id: str) -> None:
        """The supervising process dies by SIGKILL (its thread too): nobody records the end, and its
        container is an orphan until `reap` (or the watchdog's lease) ends it."""
        self.wait_started(job_id)
        self._kill_supervisor_thread(job_id)
        job = self.job(job_id)
        assert job.pid is not None
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(job.pid, signal.SIGKILL)
        _wait(lambda: not _alive(job.pid), f"the supervisor of {job_id} to die")

    # -------------------------------------------------------------- teardown

    def own_containers(self) -> list[str]:
        return self.docker.containers({LEDGER_LABEL: ledger_id(self.paths)})

    def close(self) -> None:
        for p in psutil.process_iter(["cmdline"]):
            with contextlib.suppress(psutil.Error, ProcessLookupError, PermissionError, OSError):
                cmd = p.info["cmdline"] or []
                if SUPERVISOR_MODULE in cmd and any(a.startswith(str(self.paths.jobs)) for a in cmd):
                    os.killpg(p.pid, signal.SIGKILL)
        for name in self.own_containers():
            with contextlib.suppress(DockerUnavailable):
                self.docker.remove_container(name)


_TYPED: type[ComputeRunnerHarness] = ContainerH  # checked by ty: the harness is a harness of the suite


@pytest.fixture
def harnesses() -> Iterator[list[ContainerH]]:
    made: list[ContainerH] = []
    yield made
    for h in made:
        h.close()


def _maker(base: Path, made: list[ContainerH], info: cimage.ImageInfo, **kw: Any) -> Callable[[], ContainerH]:
    counter = iter(range(1_000_000))

    def make() -> ContainerH:
        state = base / f"compute-{next(counter)}"
        state.mkdir(parents=True)
        h = ContainerH(state, info, **kw)
        made.append(h)
        return h

    return make


def _checks() -> Iterator[str]:
    yield "basics"
    for promise, check in SUITES["ComputeRunner"].promises.items():
        if not isinstance(check, NotApplicable):
            yield promise


# ============================================================================== V09-S2: conformance


@pytest.mark.parametrize("check", list(_checks()))
def test_v09_s2_the_container_runner_passes_each_check_of_the_suite_over_real_containers(
    check: str, tmp_path: Path, harnesses: list[ContainerH], image_info: cimage.ImageInfo
) -> None:
    suite = SUITES["ComputeRunner"]
    fn = suite.basics if check == "basics" else suite.promises[cast(Promise, check)]
    assert not isinstance(fn, NotApplicable)
    work = tmp_path / "work"
    work.mkdir()
    h = _maker(tmp_path / "state", harnesses, image_info)()
    run_check(fn, h, work)
    assert h.effects("launch") >= 1, "the check ran no real container"


def test_v09_s2_run_suite_reports_no_failure_and_no_unsupported_capability(
    tmp_path: Path, harnesses: list[ContainerH], image_info: cimage.ImageInfo
) -> None:
    suite = SUITES["ComputeRunner"]
    report = run_suite(suite, _maker(tmp_path / "state", harnesses, image_info), tmp_path / "work")
    assert (report.failures, report.unsupported) == ([], [])
    assert not [p for p, c in suite.promises.items() if isinstance(c, NotApplicable)]  # all five apply


class _ArgsBlindRunner(HarnessRunner):
    """Mutation: takes the job's own payload instead of comparing the request with it."""

    def _submit(self, request: ComputeRequest, stop: threading.Event) -> Any:
        with contextlib.closing(Ledger(self.paths.control_db)) as led:
            job = led.get_job(request.job_id)
        same = {"args": job.payload["args"], "positional": tuple(job.payload["positional"])}
        return super()._submit(request.model_copy(update=same), stop)


class _SignalAnywayRunner(HarnessRunner):
    """Mutation: a cancel of work nobody watches signals the recorded group without proving it ours."""

    def _stop_job(self, ledger: Ledger, job_id: str, grace_s: float) -> None:
        job = ledger.request_cancel(job_id, actor=self.actor, reason="mutation")
        if job.pid is not None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(job.pid, signal.SIGTERM)
        job = ledger.get_job(job_id)
        ledger.transition(
            job_id, "cancelled", expected_version=job.version, actor=self.actor, reason="mutation"
        )


class _NoRehashRunner(HarnessRunner):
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
        ("cancel", {"runner": _SignalAnywayRunner}, "not provably ours ended cancelled, not lost"),
        ("corrupt", {"runner": _NoRehashRunner}, "collect of corrupt outputs: returned"),
        ("basics", {"runner": _NoReapRunner}, "reap did not mark the abandoned work"),
        ("timeout", {"bounded": False}, "stalled submit: raised _Held"),
    ],
)
def test_v09_s2_the_checks_reach_the_real_runner_and_catch_a_broken_one(
    check: str,
    kw: dict[str, Any],
    expected: str,
    tmp_path: Path,
    harnesses: list[ContainerH],
    image_info: cimage.ImageInfo,
) -> None:
    suite = SUITES["ComputeRunner"]
    fn = suite.basics if check == "basics" else suite.promises[cast(Promise, check)]
    assert not isinstance(fn, NotApplicable)
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(AssertionError, match=expected):
        run_check(fn, _maker(tmp_path / "state", harnesses, image_info, **kw)(), work)


# ========================================================================= V09-S2: real container behaviour

LIMITS = ComputeLimits(wall_seconds=60, rss_bytes=1 << 30, grace_seconds=1.0)


def _request(job_id: str, mode: str, limits: ComputeLimits | None = None) -> ComputeRequest:
    return ComputeRequest(job_id=job_id, operation="work", positional=(mode,), limits=limits or LIMITS)


@pytest.fixture
def h(tmp_path: Path, harnesses: list[ContainerH], image_info: cimage.ImageInfo) -> ContainerH:
    return _maker(tmp_path / "state", harnesses, image_info)()


def _start(h: ContainerH, job_id: str, mode: str, limits: ComputeLimits | None = None) -> None:
    h.add_job(job_id, "work", positional=[mode])
    assert h.port.submit(_request(job_id, mode, limits), timeout_s=30).state == "running"


def _run(h: ContainerH, job_id: str, mode: str, limits: ComputeLimits | None = None) -> Any:
    _start(h, job_id, mode, limits)
    _wait(lambda: h.job(job_id).state not in ("reserved", "running"), f"the end of {job_id}", 90)
    return h.job(job_id)


def _reason(h: ContainerH, job_id: str) -> str:
    with contextlib.closing(h.ledger()) as led:
        row = led.conn.execute(
            "SELECT detail_json FROM events WHERE entity='job' AND entity_id=? AND kind='transition' "
            "ORDER BY seq DESC LIMIT 1",
            (job_id,),
        ).fetchone()
    return str(json.loads(row["detail_json"]).get("reason", ""))


def test_v09_s2_the_image_is_installed_from_the_linux_lock(image_info: cimage.ImageInfo) -> None:
    target = image_info.target()
    assert (target.kind, target.os, target.arch) == ("container", "linux", "arm64")
    assert (
        target.image is not None and target.image.digest == image_info.id and image_info.user == "65534:65534"
    )
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    assert cimage.LOCK_ENVIRONMENT in lock["resolution-markers"]
    installed = dict(d.split("==", 1) for d in cimage.image_record(image_info.id)["distributions"])
    locked = {p["name"]: p["version"] for p in lock["package"]}
    for name in ("numpy", "pandas", "pydantic", "scikit-learn", "mlflow", "temporalio"):
        assert installed[name] == locked[name], name
    assert "torch" not in installed  # the default image has the main dependencies only


def test_v09_s2_a_job_runs_as_nobody_on_linux_with_only_out_writable_and_no_network(h: ContainerH) -> None:
    job = _run(h, "facts", "facts")
    assert (job.state, job.exit_code) == ("succeeded", 0), _reason(h, "facts")
    out = h.runner.collect("facts", timeout_s=30)
    data = (h.paths.jobs / "facts" / "out" / "facts.json").read_bytes()
    assert out.outputs == {"facts.json": digest_bytes(data)}
    facts = json.loads(data)
    assert (facts["system"], facts["machine"], facts["uid"]) == ("Linux", "aarch64", 65534)
    assert facts["ipv4_routes"] == []  # no route out
    assert (
        facts["root_denied"] and facts["job_denied"] and facts["out_rename_denied"] and facts["tmp_bounded"]
    )
    assert facts["signal_denied"]  # the job cannot signal its watchdog or tini
    assert facts["job_entries"] == ["in", "out"]  # no spec, no lease, no host path below /job
    assert not (h.paths.jobs / "facts" / "junk.bin").exists()
    assert h.container("facts") is None and job.external_run_id is None
    assert job.pid is not None  # the local supervising process the executor started


def test_v09_s2_the_project_source_is_mounted_read_only_and_importable(
    tmp_path: Path, harnesses: list[ContainerH], image_info: cimage.ImageInfo
) -> None:
    h = _maker(tmp_path / "state", harnesses, image_info, source=ROOT / "src")()
    job = _run(h, "src", "source")
    assert job.state == "succeeded", _reason(h, "src")
    assert (h.paths.jobs / "src" / "out" / "digest.txt").read_text() == digest_bytes(b"v09 source")
    plain = _maker(tmp_path / "state2", harnesses, image_info)()
    job = _run(plain, "nosrc", "source")
    assert (job.state, job.failure_class) == ("failed", "implementation_bug")  # no source mounted: no import


def test_v09_s2_the_wall_time_limit_is_the_executors_and_an_own_exit_124_is_not_a_timeout(
    h: ContainerH,
) -> None:
    job = _run(h, "slow", "wait", ComputeLimits(wall_seconds=1.0, rss_bytes=1 << 30, grace_seconds=1.0))
    assert (job.state, job.failure_class) == ("failed", "timeout"), _reason(h, "slow")
    assert "wall time" in _reason(h, "slow")
    assert h.container("slow") is None
    with pytest.raises(WorkFailed):
        h.port.collect("slow", timeout_s=10)
    job = _run(h, "own124", "exit124")
    assert (job.state, job.failure_class, job.exit_code) == ("failed", "implementation_bug", 124)


def test_v09_s2_the_memory_limit_ends_a_real_job_as_compute_resource(h: ContainerH) -> None:
    job = _run(
        h, "hog", "memory", ComputeLimits(wall_seconds=60, rss_bytes=64 * 1024 * 1024, grace_seconds=1.0)
    )
    assert (job.state, job.failure_class) == ("failed", "compute_resource"), _reason(h, "hog")
    assert "signal 9" in _reason(h, "hog")  # the container's OOM kill, passed on by its supervisor
    assert not (h.paths.jobs / "hog" / "out").exists()


def test_v09_s2_outputs_over_the_limit_stop_the_job_while_it_runs(h: ContainerH) -> None:
    limits = ComputeLimits(wall_seconds=60, rss_bytes=1 << 30, grace_seconds=1.0, output_bytes=1024 * 1024)
    t0 = time.monotonic()
    job = _run(h, "big", "bigout", limits)
    assert (job.state, job.failure_class) == ("failed", "compute_resource"), _reason(h, "big")
    assert "output exceeded" in _reason(h, "big") and time.monotonic() - t0 < 20  # not the 30 s sleep
    assert h.container("big") is None


def test_v09_s2_links_in_the_outputs_are_unlinked_never_followed(h: ContainerH, tmp_path: Path) -> None:
    canary = tmp_path / "host-canary"
    canary.mkdir()
    (h.paths.jobs / "link" / "in").mkdir(parents=True)
    (h.paths.jobs / "link" / "in" / "canary.txt").write_text(str(canary))
    job = _run(h, "link", "symlink")
    assert (job.state, job.failure_class, job.exit_code) == ("failed", "implementation_bug", sv.EXIT_OUTPUTS)
    assert list(canary.iterdir()) == []  # nothing was written through a link
    quarantined = [p for d in h.paths.quarantine.glob("link*") for p in d.rglob("*")]
    assert quarantined and not [p for p in quarantined if p.is_symlink()]


def test_v09_s2_output_names_that_are_one_file_on_this_mac_fail_the_job(h: ContainerH) -> None:
    job = _run(h, "case", "collide")
    assert (job.state, job.failure_class, job.exit_code) == ("failed", "implementation_bug", sv.EXIT_OUTPUTS)


def test_v09_s2_a_late_exit_0_after_the_cancel_is_not_adopted(h: ContainerH) -> None:
    _start(h, "late", "term_ok")
    h.wait_started("late")
    status = h.port.cancel("late", grace_s=5.0, timeout_s=30)
    assert status.state == "cancelled"
    assert h.port.poll("late", timeout_s=10).state == "cancelled"
    with pytest.raises(Cancelled):
        h.port.collect("late", timeout_s=10)
    assert not (h.paths.jobs / "late" / "out").exists() and h.container("late") is None


def test_v09_s2_a_disowned_job_is_not_signalled_and_reap_leaves_its_container_alone(h: ContainerH) -> None:
    _start(h, "own", "wait")
    h.disown("own")
    assert h.port.cancel("own", grace_s=0.1, timeout_s=30).state == "lost"
    assert h.port.reap(timeout_s=30) == []
    c = h.container("own")
    assert c is not None and c.running, "a container whose supervisor is alive was stopped"
    fmt = "{{.HostConfig.NetworkMode}} {{.HostConfig.ReadonlyRootfs}} {{json .HostConfig.CapDrop}} "
    fmt += "{{.Config.User}} {{json .HostConfig.CapAdd}} {{json .HostConfig.SecurityOpt}}"
    seen = h.docker.run(["container", "inspect", "--format", fmt, c.name]).stdout.decode().split()
    # as the host sees the container: the watchdog is root with only KILL/SETUID/SETGID; the job is 65534
    assert seen[:4] == ["none", "true", '["ALL"]', "0:0"]
    assert {x.removeprefix("CAP_") for x in json.loads(seen[4])} == {"KILL", "SETUID", "SETGID"}
    assert json.loads(seen[5]) == ["no-new-privileges"]


def test_v09_s2_factory_stop_stops_the_container_before_it_returns(h: ContainerH) -> None:
    _start(h, "ks", "wait")
    h.wait_started("ks")
    with contextlib.closing(h.ledger()) as led:  # what `factory stop` does: a plain executor, stop_all
        budget = Budget(led)
        t0 = time.monotonic()
        results = stop_all(led, budget, Executor(led, h.paths, {}, actor="cli"), actor="human", reason="v09")
        took = time.monotonic() - t0
    assert results == {"ks": "cancelled"} and took < 5.0 + 3.0
    assert h.container("ks") is None and h.own_containers() == []
    assert h.job("ks").state == "cancelled"


def test_v09_s2_the_kill_switch_reaches_running_work_through_its_supervisor(h: ContainerH) -> None:
    _start(h, "ks2", "wait")
    h.wait_started("ks2")
    h.set_stop(True)
    _wait(lambda: h.job("ks2").state == "cancelled", "the kill switch to stop ks2", 20)
    assert h.container("ks2") is None


def test_v09_s2_reconcile_adopts_a_running_container_job_instead_of_losing_it(h: ContainerH) -> None:
    from mlops_factory.control.dispatch import Controller
    from mlops_factory.control.operations import registry

    _start(h, "rec", "wait")
    h.wait_started("rec")
    h.paths.ensure()
    errors: list[BaseException] = []

    def reconcile() -> None:
        try:
            with contextlib.closing(h.ledger()) as led:
                budget = Budget(led)
                ex = Executor(led, h.paths, registry(), stop_flag=budget.stopped)
                Controller(led, budget, ex, owner="cli").reconcile()
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    t = threading.Thread(target=reconcile, daemon=True)
    t.start()
    time.sleep(2.0)
    assert h.job("rec").state == "running", "reconcile recorded a running container job lost"
    c = h.container("rec")
    assert c is not None and c.running
    h.complete("rec", {"model.bin": b"weights"})
    t.join(60)
    assert not t.is_alive() and errors == []
    assert h.job("rec").state == "succeeded" and h.container("rec") is None


def test_v09_s2_the_mlflow_run_id_in_external_run_id_survives_the_container_run(h: ContainerH) -> None:
    from mlops_factory.tracking.mlflow_adapter import attach_run

    h.add_job("job-1", "work", positional=["wait"])
    h.add_job("job-2", "work", positional=["wait"])
    with contextlib.closing(h.ledger()) as led:
        assert attach_run(led, "job-1", "run-before", actor=HARNESS)
    for job_id in ("job-1", "job-2"):
        assert h.port.submit(_request(job_id, "wait"), timeout_s=30).state == "running"
    with contextlib.closing(h.ledger()) as led:
        assert attach_run(led, "job-2", "run-after", actor=HARNESS), "attach after the submit works"
        assert not attach_run(led, "job-1", "run-before", actor=HARNESS)
    for job_id in ("job-1", "job-2"):
        assert h.port.poll(job_id, timeout_s=10).state == "running"
        h.complete(job_id, {"model.bin": b"weights"})
        assert h.port.collect(job_id, timeout_s=30).outputs == {"model.bin": digest_bytes(b"weights")}
    assert (h.job("job-1").external_run_id, h.job("job-2").external_run_id) == ("run-before", "run-after")


def test_v09_s2_reap_removes_the_orphan_of_a_killed_supervisor_also_a_created_one(h: ContainerH) -> None:
    _start(h, "orph", "wait")
    h.abandon("orph")
    name = container_name(h.paths, "orph")
    c = h.container("orph")
    assert c is not None and c.running  # an orphan until the lease runs out or reap removes it
    # replace it by a CREATED (never started) container with the same name and labels
    labels = [a for k, v in c.labels.items() for a in ("--label", f"{k}={v}")]
    h.docker.run(["rm", "-f", name])
    h.docker.run(["create", "--name", name, *labels, "--network", "none", c.image, "-c", "pass"])
    assert h.container("orph").status == "created"
    assert h.port.reap(timeout_s=30) == ["orph"]
    assert h.container("orph") is None and h.port.poll("orph", timeout_s=10).state == "lost"


def test_v09_s2_the_supervisor_starts_its_own_created_container_and_never_takes_another(
    tmp_path: Path, image_info: cimage.ImageInfo
) -> None:
    """A `docker run` that timed out between create and start leaves a `created` container: the supervisor
    starts it (it is never taken for running work); a container of the name with another owner is a
    conflict and is not touched."""
    job_dir = tmp_path / "job"
    (job_dir / "in").mkdir(parents=True)
    sv.payload_dir(job_dir).mkdir(parents=True)
    (job_dir / sv.SPEC_DIR / sv.LEASE_DIR).mkdir(parents=True)
    sv.renew(job_dir / sv.SPEC_DIR / sv.LEASE_DIR / sv.LEASE_FILE, 1)
    docker = Docker()
    spec = {
        "schema": sv.SPEC_SCHEMA,
        "job_id": "created-1",
        "ledger_id": "v09test" + uuid.uuid4().hex[:9],
        "name": f"mlops-factory-compute-job-v09test{uuid.uuid4().hex[:12]}",
        "image": image_info.id,
        "platform": "linux/arm64",
        "docker": docker.binary(),
        "docker_host": None,
        "argv": ["/usr/local/bin/python3", "-I", "-c", "import time; time.sleep(30)"],
        "wall_seconds": 60.0,
        "grace_seconds": 1.0,
        "rss_bytes": 1 << 28,
        "log_bytes": 1 << 20,
        "pids_limit": 64,
        "tmpfs_bytes": 1 << 20,
        "source": None,
        "source_mount": cimage.SOURCE_MOUNT,
        "lease_seconds": 10.0,
        "request_digest": digest_bytes(b"v09 created"),
    }
    try:
        token = "a" * 32
        args = sv.run_args(spec, job_dir, token)
        assert args[:2] == ["run", "--detach"]
        docker.run(["create", *args[2:]])
        before = docker.inspect_container(spec["name"])
        assert before is not None and before.status == "created"
        c = sv.launch(docker, spec, job_dir, token)
        assert c.id == before.id and c.running, "the created container was not started (or was replaced)"
        with pytest.raises(sv.Conflict):
            sv.launch(docker, spec, job_dir, "b" * 32)
        after = docker.inspect_container(spec["name"])
        assert after is not None and after.id == before.id and after.running
    finally:
        with contextlib.suppress(DockerUnavailable):
            docker.remove_container(spec["name"])


class ShortLease(HarnessRunner):
    def __init__(self, *a: Any, **kw: Any) -> None:
        super().__init__(*a, lease_seconds=2.0, **kw)


def test_v09_s2_a_hostile_job_cannot_keep_its_container_past_the_lease_after_a_supervisor_crash(
    tmp_path: Path, harnesses: list[ContainerH], image_info: cimage.ImageInfo
) -> None:
    """The job tries to SIGSTOP its watchdog (its parent) and tini; both are another uid, so it cannot. The
    supervising process then dies by SIGKILL: the watchdog ends the container when the lease (2 s) runs out,
    with exit 75; the exited container stays until a `reap` (nobody removed it here)."""
    h = _maker(tmp_path / "state", harnesses, image_info, runner=ShortLease)()
    _start(h, "dog", "hostile")
    tried = h.paths.jobs / "dog" / "out" / "payload" / "tried.json"
    _wait(lambda: tried.is_file() and tried.stat().st_size > 0, "the hostile job to try")
    assert set(json.loads(tried.read_text()).values()) == {1}  # EPERM for both
    h.abandon("dog")
    t0 = time.monotonic()
    _wait(lambda: not h.container("dog").running, "the watchdog to end the orphan", 15)
    c = h.container("dog")
    assert c is not None and c.status == "exited" and c.exit_code == sv.EXIT_LEASE
    assert time.monotonic() - t0 < 2.0 + 5.0


def test_v09_s2_a_healthy_job_outlives_its_lease_and_a_stopped_supervisor_loses_it(
    tmp_path: Path, harnesses: list[ContainerH], image_info: cimage.ImageInfo
) -> None:
    h = _maker(tmp_path / "state", harnesses, image_info, runner=ShortLease)()
    job = _run(h, "long", "sleep5")  # 2.5 x the lease: renewed from its own thread
    assert (job.state, job.exit_code) == ("succeeded", 0), _reason(h, "long")
    _start(h, "paused", "wait")
    h.wait_started("paused")
    pid = h.job("paused").pid
    os.kill(pid, signal.SIGSTOP)  # the supervising process stops renewing its lease
    try:
        _wait(lambda: not h.container("paused").running, "the watchdog to end the job", 15)
    finally:
        os.kill(pid, signal.SIGCONT)
    _wait(lambda: h.job("paused").state not in ("reserved", "running"), "the end of paused")
    job = h.job("paused")
    assert (job.state, job.failure_class, job.exit_code) == ("failed", "infrastructure_transient", 75)
    assert "lease ran out" in _reason(h, "paused")


def _plant(h: ContainerH, tmp_path: Path, job_id: str) -> Path:
    canary = tmp_path / f"canary-{job_id}"
    canary.mkdir()
    (h.paths.jobs / job_id / "in").mkdir(parents=True)
    (h.paths.jobs / job_id / "in" / "canary.txt").write_text(str(canary))
    _start(h, job_id, "plant")
    partial = h.paths.jobs / job_id / "out" / "payload" / "partial.bin"
    _wait(partial.is_file, f"{job_id} to plant its links")
    return canary


def _nothing_written_outside(h: ContainerH, canary: Path, job_id: str) -> None:
    assert list(canary.iterdir()) == [], "the host wrote through a link the job made"
    dests = list(h.paths.quarantine.glob(f"{job_id}*"))
    assert dests, "the outputs were not quarantined"
    for dest in dests:
        note = dest / "QUARANTINE.json"
        assert note.is_file() and not note.is_symlink()
        assert not [p for p in dest.iterdir() if p.is_symlink()]  # the top holds nothing the job made


def test_v09_s2_a_planted_link_is_not_followed_by_factory_stop(h: ContainerH, tmp_path: Path) -> None:
    canary = _plant(h, tmp_path, "plant-stop")
    with contextlib.closing(h.ledger()) as led:  # `factory stop`: a plain executor
        budget = Budget(led)
        results = stop_all(led, budget, Executor(led, h.paths, {}, actor="cli"), actor="human", reason="v09")
    assert results == {"plant-stop": "cancelled"}
    _nothing_written_outside(h, canary, "plant-stop")
    assert h.own_containers() == []


def test_v09_s2_a_planted_link_is_not_followed_after_a_supervisor_crash_and_reconcile(
    h: ContainerH, tmp_path: Path
) -> None:
    from mlops_factory.control.dispatch import Controller
    from mlops_factory.control.operations import registry

    canary = _plant(h, tmp_path, "plant-rec")
    h.abandon("plant-rec")  # the supervising process dies by SIGKILL; the container runs on (lease)
    h.paths.ensure()
    with contextlib.closing(h.ledger()) as led:  # `factory reconcile`: a plain executor
        budget = Budget(led)
        executor = Executor(led, h.paths, registry(), stop_flag=budget.stopped)
        Controller(led, budget, executor, owner="cli").reconcile()
    assert h.job("plant-rec").state == "lost"
    _nothing_written_outside(h, canary, "plant-rec")


def test_v09_s2_a_log_over_its_limit_stops_the_job_as_for_a_local_job(h: ContainerH) -> None:
    limits = ComputeLimits(wall_seconds=60, rss_bytes=1 << 30, grace_seconds=1.0, log_bytes=1024 * 1024)
    t0 = time.monotonic()
    job = _run(h, "loud", "loud", limits)
    assert (job.state, job.failure_class) == ("failed", "compute_resource"), _reason(h, "loud")
    assert "log exceeded" in _reason(h, "loud") and time.monotonic() - t0 < 25


def test_v09_s2_the_supervisor_process_is_started_through_the_executor(h: ContainerH) -> None:
    _start(h, "proc", "wait")
    job = h.job("proc")
    assert job.pid is not None and job.job_token is not None
    cmd = psutil.Process(job.pid).cmdline()
    assert SUPERVISOR_MODULE in cmd and job.job_token in cmd
    assert os.getpgid(job.pid) == job.pid  # its own process group: `factory stop` signals the group


# ================================================================ V09-S2: output trees, exit codes and names


def _start_named(
    h: ContainerH, job_id: str, mode: str, args: dict[str, str | int | float], **lim: Any
) -> None:
    h.add_job(job_id, "named", args=args, positional=[mode])
    limits = ComputeLimits(wall_seconds=60, rss_bytes=1 << 30, grace_seconds=1.0, **lim)
    request = ComputeRequest(job_id=job_id, operation="named", positional=(mode,), args=args, limits=limits)
    assert h.port.submit(request, timeout_s=30).state == "running"


def _ended(h: ContainerH, job_id: str) -> Any:
    _wait(lambda: h.job(job_id).state not in ("reserved", "running"), f"the end of {job_id}", 90)
    return h.job(job_id)


def _no_link_or_special(root: Path) -> None:
    """Walk `root` by directory descriptors (any depth): no symbolic link, no special file."""

    def walk(fd: int) -> None:
        for name in os.listdir(fd):
            mode = os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode
            assert stat.S_ISDIR(mode) or stat.S_ISREG(mode), f"{name!a} is a link or a special file"
            if stat.S_ISDIR(mode):
                child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                try:
                    walk(child)
                finally:
                    os.close(child)

    top = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        walk(top)
    finally:
        os.close(top)


def test_v09_s2_a_link_and_a_fifo_at_the_bottom_of_a_deep_tree_are_found_and_the_job_fails(
    h: ContainerH,
) -> None:
    """60 levels of 40-character directories (a path longer than macOS's 1024 bytes) with a link and a FIFO
    at the bottom, and a valid manifest: the job fails (`implementation_bug`, 70), and the quarantined tree
    holds neither (the supervisor walks by file descriptors and moves deep directories up)."""
    _start_named(h, "deep", "deeptree", {"levels": 60})
    job = _ended(h, "deep")
    assert (job.state, job.failure_class, job.exit_code) == ("failed", "implementation_bug", sv.EXIT_OUTPUTS)
    assert "nest deeper" in (h.paths.jobs / "deep" / "job.log").read_text()
    dests = list(h.paths.quarantine.glob("deep*"))
    assert len(dests) == 1
    for dest in dests:
        _no_link_or_special(dest)


def test_v09_s2_bytes_written_below_a_path_the_host_cannot_name_count_against_output_bytes(
    h: ContainerH,
) -> None:
    """The p6 scenario: the job opens a file, moves its directory to the bottom of a chain whose host path is
    longer than macOS's 1024 bytes, and writes 20 MiB through the open descriptor. The executor's own size
    look cannot see it; the supervisor's descriptor walk does and stops the job (`compute_resource`)."""
    levels = 22
    assert len(str(h.paths.jobs / "big" / "out" / "payload")) + levels * 41 > 1024  # the host cannot name it
    _start_named(h, "big", "deepwrite", {"levels": levels}, output_bytes=1024 * 1024)
    job = _ended(h, "big")
    assert (job.state, job.failure_class) == ("failed", "compute_resource"), _reason(h, "big")
    assert "output size exceeded" in _reason(h, "big")


@pytest.mark.parametrize("code", sorted(sv.RESERVED_EXITS))
def test_v09_s2_a_jobs_own_exit_with_a_reserved_code_is_an_implementation_bug(
    h: ContainerH, code: int
) -> None:
    job_id = f"exit{code}"
    _start_named(h, job_id, "exitwith", {"code": code})
    job = _ended(h, job_id)
    assert (job.state, job.failure_class, job.exit_code) == ("failed", "implementation_bug", sv.EXIT_NEUTRAL)
    assert (
        f"the job exited {code} (reserved by the runner)" in (h.paths.jobs / job_id / "job.log").read_text()
    )


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("Payload", "dir"),
        ("PAYLOAD", "file"),
        ("quarantine.json", "dir"),
        ("Quarantine.JSON", "file"),
        ("Result.json", "dir"),
        ("RESULT.JSON", "file"),
    ],
)
def test_v09_s2_reserved_names_are_refused_in_every_case_variant(h: ContainerH, name: str, kind: str) -> None:
    """APFS folds case: `quarantine.json` is `QUARANTINE.json`. A reserved top-level name in any case variant
    (file or directory) fails the job (70) and is never published, so the quarantine is not disturbed."""
    job_id = f"name-{name.lower().replace('.', '-')}-{kind}"
    _start_named(h, job_id, "reserved", {"name": name, "kind": kind})
    job = _ended(h, job_id)
    assert (job.state, job.failure_class, job.exit_code) == ("failed", "implementation_bug", sv.EXIT_OUTPUTS)
    dests = list(h.paths.quarantine.glob(f"{job_id}*"))
    assert len(dests) == 1
    note = dests[0] / "QUARANTINE.json"
    assert note.is_file() and not note.is_symlink() and json.loads(note.read_text())["job_id"] == job_id
    assert sorted(p.name for p in dests[0].iterdir()) == ["QUARANTINE.json", "payload"]  # nothing published


def test_v09_s2_a_published_payload_leaves_no_payload_directory(h: ContainerH) -> None:
    h.add_job("pub", "work", positional=["wait"])
    assert h.port.submit(_request("pub", "wait"), timeout_s=30).state == "running"
    h.complete("pub", {"model.bin": b"weights", "sub/metrics.json": b"{}"})
    out = h.paths.jobs / "pub" / "out"
    assert h.job("pub").state == "succeeded"
    assert not (out / "payload").exists()
    assert {"model.bin", "result.json", "sub"} <= {p.name for p in out.iterdir()}
    assert h.port.collect("pub", timeout_s=30).outputs == {
        "model.bin": digest_bytes(b"weights"),
        "sub/metrics.json": digest_bytes(b"{}"),
    }
