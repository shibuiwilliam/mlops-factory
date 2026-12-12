"""P08-S1: the local Orchestrator and ServingTarget pass their ports' conformance suites; the switch keeps its
generation check and the loopback restriction; what the ports start and switch is what today's direct path
does.

Orchestrator: a real Temporal dev server (`orchestration.runtime.start_server`, the `temporal` CLI, on free
loopback ports under `tmp_path`, never 7233/8233; no network) and workers in background threads. The kit's
plans are generic, so the conformance harness runs them with a test binding (a small workflow that ends when
the harness signals `finish` or `fail`) through the real `LocalOrchestrator`: start, memo, conflict, describe,
cancel request, result. The product binding (`PipelineBinding`) is checked on the real `CasePipelineWorkflow`
with stub activities (as J03's unit tests): golden against `start_pipeline` (same workflow type, queue, input,
memo and typed result; each recognises the other's runs), failure and cancel mapping. Runs are counted from
the server's answers to `start_workflow` (distinct run ids, through a client interceptor).

ServingTarget: the real `LocalServingTarget` with today's `ProcessLauncher`, slot records, ownership checks,
`stop_slot`, `publish_route` and `read_route`, in a temporary project on free loopback ports. Only the worker
program is a stand-in (the kit's candidates are not frozen candidates): `ProcessLauncher(executable=...)` runs
the interpreter of a temporary virtual environment whose site-packages put a stand-in `mlops_factory.serving.
worker` first; it answers `/readyz` for its candidate (and exits when the harness marks the candidate
corrupt). Its command line (`python -I -m mlops_factory.serving.worker --candidate .. --port ..`), session,
token and project are the real launcher's, so `slot_process` judges it as a real worker. Launches are counted
by the stand-in (one line per process), route writes by the route file's bytes.

Mutated adapters show that the checks reach the real adapters. The pinned files are compared with the commit
P08 started from.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal, NoReturn, cast

import psutil
import pytest
import yaml
from pydantic import JsonValue
from temporalio import activity, workflow
from temporalio.client import (
    Client,
    Interceptor,
    OutboundInterceptor,
    StartWorkflowInput,
    WorkflowHandle,
)
from temporalio.service import RPCError, RPCStatusCode
from temporalio.worker import UnsandboxedWorkflowRunner, Worker

from mlops_factory import composition
from mlops_factory.adapters.local import (
    BoundedCalls,
    LocalOrchestrator,
    LocalServingTarget,
    PipelineBinding,
    pipeline_plan,
)
from mlops_factory.adapters.local import orchestrator as orch_adapter
from mlops_factory.adapters.local import serving as serving_adapter
from mlops_factory.adapters.local.orchestrator import RunEnd
from mlops_factory.canonical import digest_bytes, digest_json
from mlops_factory.contracts.base import Digest
from mlops_factory.contracts.payload_base import PayloadModel
from mlops_factory.orchestration import activities as act
from mlops_factory.orchestration import runtime as temporal_runtime
from mlops_factory.orchestration.payloads import (
    PayloadRefused,
    StageRequest,
    StageResult,
    guarded_data_converter,
)
from mlops_factory.orchestration.worker import WorkerError
from mlops_factory.orchestration.workflows import (
    CHECK_KILL_SWITCH,
    LOAD_PLAN,
    RECORD_OUTCOME,
    CasePipelineWorkflow,
    OutcomeRecord,
    PipelineConflict,
    PipelinePlan,
    PipelineRequest,
    PipelineResult,
    request_digest,
    start_pipeline,
    workflow_id_of,
)
from mlops_factory.paths import FactoryPaths
from mlops_factory.ports import Orchestrator, ServingTarget
from mlops_factory.ports.common import Promise
from mlops_factory.ports.errors import (
    Cancelled,
    CorruptData,
    IdempotencyConflict,
    NotFound,
    PortError,
    PortTimeout,
    PortUnavailable,
    Refused,
    StaleVersion,
    WorkFailed,
)
from mlops_factory.ports.serving import RetainedRelease, SlotName, SlotSpec
from mlops_factory.release.checks import wait_ready
from mlops_factory.release.controller import ControllerConfig
from mlops_factory.release.slots import ProcessLauncher, SlotBusy
from mlops_factory.runtime import router as rt
from mlops_factory.runtime.manifest import ROOT_ENV, read_slot, remove_slot, slot_path, write_slot
from mlops_factory.testing import accepted_pins
from mlops_factory.testing.kits.ports.conformance import (
    SUITES,
    NotApplicable,
    OrchestratorHarness,
    ServingTargetHarness,
    fixture_work,
    run_check,
    run_suite,
)
from mlops_factory.tracking.env import merge_no_proxy

pytestmark = [pytest.mark.timeout(600)]

ROOT = Path(__file__).resolve().parents[2]
HOLD_S = 1.5  # how long a held call waits when nobody stops it: longer than the kit's TIMEOUT_BOUND_S
PORTS = ("Orchestrator", "ServingTarget")
# the commit P08 started from: the pinned files must equal it; M17's re-pin changes them and updates this pin
START_COMMIT = "fdc0263"
LONG = 60.0
TOY_WORKFLOW = "p08.toy"
TOY_QUEUE = "p08-toy"
PIPELINE_QUEUE = "p08-pipeline"


def _digest(text: str) -> str:
    return digest_bytes(text.encode())


def _free_ports(n: int) -> list[int]:
    socks: list[socket.socket] = []
    ports: list[int] = []
    try:
        while len(ports) < n:
            s = socket.socket()
            s.bind(("127.0.0.1", 0))
            p = int(s.getsockname()[1])
            if p in temporal_runtime.TEMPORAL_DEFAULT_PORTS or p in ports:
                s.close()
                continue
            socks.append(s)
            ports.append(p)
    finally:
        for s in socks:
            s.close()
    return ports


# ============================================================================== the fault seam


class _Held(Exception):
    """A held call ended without being applied (its caller should have timed out long before)."""


class FaultyCalls(BoundedCalls):
    """`BoundedCalls` with the conformance kit's transport faults (as P04 and P07), and observed writes.

    - stall: the call is replaced by one that holds (not applied) until the adapter gives up;
    - late: the call is applied in the caller's thread, then its answer is held past the limit;
    - lose: the call is applied, then its response is lost (`PortUnavailable`);
    `observed[op] = (snapshot, kind)`: a call of `op` that changes the snapshot counts one `kind` effect.
    `bounded=False` is the mutation of an adapter that ignores its limit (it waits for the call)."""

    def __init__(
        self,
        observed: dict[str, tuple[Callable[[], object], str]] | None = None,
        *,
        bounded: bool = True,
    ) -> None:
        self._faults: dict[str, set[str]] = {"stall": set(), "late": set(), "lose": set()}
        self._observed = observed or {}
        self._bounded = bounded
        self.counts: Counter[str] = Counter()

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

    def _observe[T](self, op: str, fn: Callable[[threading.Event], T]) -> Callable[[threading.Event], T]:
        if op not in self._observed:
            return fn
        snapshot, kind = self._observed[op]

        def wrapped(stop: threading.Event) -> T:
            before = snapshot()
            try:
                return fn(stop)
            finally:
                if snapshot() != before:
                    self.counts[kind] += 1

        return wrapped

    def _bounded_run[T](self, op: str, fn: Callable[[threading.Event], T], timeout_s: float) -> T:
        if self._bounded:
            return super().run(op, fn, timeout_s)
        return fn(threading.Event())  # mutation: waits for the call, however long it takes

    def run[T](self, op: str, fn: Callable[[threading.Event], T], timeout_s: float) -> T:
        fn = self._observe(op, fn)
        if self._take("stall", op):
            return self._bounded_run(op, self._hold, timeout_s)
        if self._take("late", op):
            t0 = time.monotonic()
            fn(threading.Event())  # the fixture's work in the caller's thread: not the adapter's time
            fixture_work(time.monotonic() - t0)
            return self._bounded_run(op, self._hold, timeout_s)
        if self._take("lose", op):
            fn(threading.Event())
            raise PortUnavailable(f"{op}: the response was lost")
        return self._bounded_run(op, fn, timeout_s)


class _Hooks:
    calls: FaultyCalls

    def stall_next(self, op: str) -> None:
        self.calls.arm("stall", op)

    def late_next(self, op: str) -> None:
        self.calls.arm("late", op)

    def lose_next(self, op: str) -> None:
        self.calls.arm("lose", op)


# ============================================================================== Temporal: server and workers


@pytest.fixture(scope="module")
def temporal(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """A dev server of a temporary project on free loopback ports (a missing `temporal` CLI FAILS)."""
    try:
        temporal_runtime.resolve_binary(temporal_runtime.layout_for(ROOT / ".factory").tools)
    except temporal_runtime.TemporalRuntimeError as exc:
        pytest.fail(f"P08 needs the `temporal` CLI (Homebrew) on PATH: {exc}", pytrace=False)
    mp = pytest.MonkeyPatch()
    mp.setenv("no_proxy", merge_no_proxy(None))
    mp.setenv("NO_PROXY", merge_no_proxy(None))
    factory = tmp_path_factory.mktemp("p08-temporal") / ".factory"
    factory.mkdir(parents=True)
    grpc_port, ui_port = _free_ports(2)
    try:
        yield temporal_runtime.start_server(factory, grpc_port=grpc_port, ui_port=ui_port).address
    finally:
        with contextlib.suppress(Exception):
            temporal_runtime.stop_server(factory, grace_s=5)
        handle = temporal_runtime.read_state(temporal_runtime.layout_for(factory))
        if handle is not None:
            for p in temporal_runtime._owned_processes(handle):
                with contextlib.suppress(psutil.Error):
                    p.kill()
        mp.undo()


class WorkerThread:
    """A Temporal worker in a thread with its own event loop (guarded data converter, as the product)."""

    def __init__(
        self,
        address: str,
        queue: str,
        *,
        workflows: Sequence[type],
        activities: Sequence[Callable[..., Any]] = (),
        sandboxed: bool = True,
    ) -> None:
        self._ready = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Event | None = None
        self.error: BaseException | None = None
        self._args = (address, queue, list(workflows), list(activities), sandboxed)
        self.thread = threading.Thread(target=self._main, name=f"p08-worker-{queue}", daemon=True)
        self.thread.start()
        assert self._ready.wait(60), f"the worker did not start: {self.error!r}"

    def _main(self) -> None:
        try:
            asyncio.run(self._serve())
        except BaseException as exc:  # noqa: BLE001 - reported by the test that waits for it
            self.error = exc
            self._ready.set()

    async def _serve(self) -> None:
        address, queue, workflows, activities, sandboxed = self._args
        client = await Client.connect(address, data_converter=guarded_data_converter())
        kw: dict[str, Any] = {} if sandboxed else {"workflow_runner": UnsandboxedWorkflowRunner()}
        worker = Worker(
            client,
            task_queue=queue,
            workflows=workflows,
            activities=activities,
            max_concurrent_activities=4,
            max_heartbeat_throttle_interval=timedelta(seconds=1),
            default_heartbeat_throttle_interval=timedelta(seconds=1),
            **kw,
        )
        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        async with worker:
            self._ready.set()
            await self._stop.wait()

    def close(self) -> None:
        if self._loop is not None and self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
        self.thread.join(60)


# ---------------------------------------------------------------- the test binding of the kit's generic plans


class ToyPlan(PayloadModel):
    plan_digest: Digest


class ToyEnd(PayloadModel):
    state: Literal["succeeded", "failed"]
    failure_class: str | None = None
    outputs: dict[str, Digest] = {}


@workflow.defn(name=TOY_WORKFLOW)
class ToyWorkflow:
    """Runs until the harness signals its end (`finish` with outputs, `fail` with a failure class)."""

    def __init__(self) -> None:
        self._end: ToyEnd | None = None

    @workflow.signal(name="finish")
    def finish(self, outputs: dict[str, str]) -> None:
        if self._end is None:
            self._end = ToyEnd(state="succeeded", outputs=outputs)

    @workflow.signal(name="fail")
    def fail(self, failure_class: str) -> None:
        if self._end is None:
            self._end = ToyEnd(state="failed", failure_class=failure_class)

    @workflow.run
    async def run(self, plan: ToyPlan) -> ToyEnd:
        await workflow.wait_condition(lambda: self._end is not None)
        assert self._end is not None
        return self._end


class ToyBinding:
    """The kit's plans as `ToyWorkflow` runs: any JSON plan; the memo holds the plan digest."""

    @property
    def workflow(self) -> str:
        return TOY_WORKFLOW

    @property
    def task_queue(self) -> str:
        return TOY_QUEUE

    @property
    def identity_memo(self) -> str:
        return "plan_digest"

    @property
    def result_type(self) -> type:
        return ToyEnd

    def input_of(self, plan: Mapping[str, JsonValue], workflow_id: str) -> Any:
        return ToyPlan(plan_digest=digest_json(dict(plan)))

    def memo_of(self, argument: Any, plan_digest: str) -> dict[str, Any]:
        return {"plan_digest": plan_digest}

    def end_of(self, result: Any) -> RunEnd:
        end = cast(ToyEnd, result)
        return RunEnd(end.state, end.failure_class, end.outputs if end.state == "succeeded" else None)


_BINDING: orch_adapter.WorkflowBinding = ToyBinding()  # checked by ty: the test binding is a binding


@pytest.fixture(scope="module")
def toy_worker(temporal: str) -> Iterator[WorkerThread]:
    w = WorkerThread(temporal, TOY_QUEUE, workflows=[ToyWorkflow], sandboxed=False)
    try:
        yield w
    finally:
        w.close()


class _CountStarts(Interceptor):
    """Counts the runs the server says it started (distinct workflow and run ids of `start_workflow`), and
    records every workflow id a start was SENT for: a start whose response never arrived (the adapter's own
    deadline cancelled it on a loaded machine, T15 2026-12-05) may still have started a run on the server,
    which `OrchestratorH.effects` then reads from the server."""

    def __init__(self, runs: set[tuple[str, str | None]], sent: set[str]) -> None:
        self.runs = runs
        self.sent = sent

    def intercept_client(self, next: OutboundInterceptor) -> OutboundInterceptor:
        return _StartOut(next, self.runs, self.sent)


class _StartOut(OutboundInterceptor):
    def __init__(self, next: OutboundInterceptor, runs: set[tuple[str, str | None]], sent: set[str]) -> None:
        super().__init__(next)
        self._runs = runs
        self._sent = sent

    async def start_workflow(self, input: StartWorkflowInput) -> WorkflowHandle[Any, Any]:
        self._sent.add(input.id)
        handle = await super().start_workflow(input)
        self._runs.add((handle.id, handle.result_run_id))
        return handle


_PREFIXES = iter(range(1_000_000))


class OrchestratorH(_Hooks):
    """The real `LocalOrchestrator` on the dev server, with the test binding and its own id prefix."""

    def __init__(
        self,
        address: str,
        root: Path,
        *,
        adapter: type[LocalOrchestrator] = LocalOrchestrator,
        bounded: bool = True,
    ) -> None:
        self.address = address
        self.paths = FactoryPaths(root)
        self.prefix = f"h{os.getpid()}-{next(_PREFIXES)}-{secrets.token_hex(3)}-"
        self.runs: set[tuple[str, str | None]] = set()
        self.sent: set[str] = set()
        self.calls = FaultyCalls(bounded=bounded)
        self._adapter = adapter
        self._port = self._new()

    async def _connect(self, address: str) -> Client:
        return await Client.connect(
            address,
            data_converter=guarded_data_converter(),
            interceptors=[_CountStarts(self.runs, self.sent)],
        )

    def _new(self) -> LocalOrchestrator:
        return self._adapter(
            self.paths,
            address=self.address,
            binding=ToyBinding(),
            id_prefix=self.prefix,
            calls=self.calls,
            connect=self._connect,
        )

    @property
    def port(self) -> Orchestrator:
        return self._port

    def restart(self) -> None:
        self._port = self._new()  # a new adapter (nothing in memory) over the same server

    def effects(self, kind: str) -> int:
        """The runs started: those whose start answered, plus the run the server holds for every workflow id
        a start was sent for (its answer may have been cut off). A second run of one id is still counted."""
        if kind != "run":
            return 0

        async def held() -> set[tuple[str, str | None]]:
            client = await Client.connect(self.address, data_converter=guarded_data_converter())
            found: set[tuple[str, str | None]] = set()
            for wid in sorted(self.sent):
                try:
                    desc = await client.get_workflow_handle(wid).describe()
                except RPCError as exc:
                    if exc.status != RPCStatusCode.NOT_FOUND:
                        raise
                    continue
                found.add((wid, desc.run_id))
            return found

        return len(self.runs | asyncio.run(held()))

    def _signal(self, run_id: str, name: str, arg: Any) -> None:
        async def go() -> None:
            client = await Client.connect(self.address, data_converter=guarded_data_converter())
            handle = client.get_workflow_handle(self.prefix + run_id)
            try:
                await handle.signal(name, arg)
            except RPCError as exc:  # it ended already (e.g. cancelled): a late result is dropped
                if exc.status != RPCStatusCode.NOT_FOUND:
                    raise
                return
            with contextlib.suppress(Exception):  # wait for its end (it may end cancelled instead)
                await asyncio.wait_for(handle.result(), 30)

        asyncio.run(go())

    def finish(self, run_id: str, outputs: Mapping[str, str]) -> None:
        self._signal(run_id, "finish", dict(outputs))

    def fail(self, run_id: str, failure_class: str) -> None:
        self._signal(run_id, "fail", failure_class)


# ======================================================================= ServingTarget: the stand-in worker

FAKE_WORKER = r"""
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]
candidate = args[args.index("--candidate") + 1]
port = int(args[args.index("--port") + 1])
root = os.environ["FACTORY_PROJECT_ROOT"]
with open(os.path.join(root, "p08-launches.log"), "a", encoding="utf-8") as fh:
    fh.write(f"{os.getpid()}\n")
if os.path.exists(os.path.join(root, "p08-corrupt", candidate.split(":")[1])):
    time.sleep(0.3)  # the bytes do not match the digest: the worker refuses to serve them
    sys.exit(70)
with open(os.path.join(root, "p08-case"), encoding="utf-8") as fh:
    case = fh.read().strip()


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/readyz":
            body = {"status": "ready", "case": case, "candidate": candidate, "in_flight": 0}
        else:
            body = {"status": "alive"}
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
"""


@pytest.fixture(scope="module")
def stand_in_python(tmp_path_factory: pytest.TempPathFactory) -> str:
    """The interpreter of a virtual environment (standard library only, no network) whose site-packages put
    the stand-in package first: `python -I -m mlops_factory.serving.worker` runs the stand-in."""
    base = tmp_path_factory.mktemp("p08-stand-in")
    package = base / "pkg"
    serving = package / "mlops_factory" / "serving"
    serving.mkdir(parents=True)
    (package / "mlops_factory" / "__init__.py").write_text("")
    (serving / "__init__.py").write_text("")
    (serving / "worker.py").write_text(FAKE_WORKER)
    venv = base / "venv"
    made = subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(venv)],
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert made.returncode == 0, made.stderr.decode()[-2000:]
    [site] = list(venv.glob("lib/python*/site-packages"))
    (site / "p08_stand_in.pth").write_text(f"{package}\n")
    return str(venv / "bin" / "python")


class StandIn:
    """The stand-in worker of one project: its case, its corrupt marks and its launch log."""

    def __init__(self, root: Path, case: str, python: str) -> None:
        self.root = root
        self.python = python
        (root / "p08-case").write_text(case)
        self.launches = root / "p08-launches.log"

    def launcher(self, paths: FactoryPaths) -> ProcessLauncher:
        return ProcessLauncher(paths, executable=self.python)

    def corrupt(self, candidate: str) -> None:
        marks = self.root / "p08-corrupt"
        marks.mkdir(exist_ok=True)
        (marks / candidate.split(":")[1]).write_text("")

    def pids(self) -> list[int]:
        if not self.launches.exists():
            return []
        return [int(x) for x in self.launches.read_text().split()]

    def launched(self) -> int:
        return len(self.pids())

    def kill_all(self) -> None:
        for pid in self.pids():
            with contextlib.suppress(ProcessLookupError, PermissionError, psutil.Error):
                p = psutil.Process(pid)
                mine = Path(p.environ().get(ROOT_ENV, "/nonexistent")).resolve() == self.root.resolve()
                if mine and "mlops_factory.serving.worker" in p.cmdline():
                    os.kill(pid, signal.SIGKILL)
        for pid in self.pids():
            with contextlib.suppress(Exception):
                psutil.Process(pid).wait(10)


_STAND_INS: list[StandIn] = []


@pytest.fixture(autouse=True)
def _kill_stand_ins() -> Iterator[None]:
    yield
    while _STAND_INS:
        _STAND_INS.pop().kill_all()


class ServingH(_Hooks):
    """The real `LocalServingTarget` and `ProcessLauncher` over a temporary project."""

    def __init__(
        self,
        root: Path,
        python: str,
        *,
        case: str = "fraud_demo",
        adapter: type[LocalServingTarget] = LocalServingTarget,
        bounded: bool = True,
    ) -> None:
        root.mkdir(parents=True, exist_ok=True)
        self.paths = FactoryPaths(root)
        self.stand_in = StandIn(root, case, python)
        _STAND_INS.append(self.stand_in)
        blue, green = _free_ports(2)
        self.slot_ports: dict[SlotName, int] = {"blue": blue, "green": green}
        self.case = case
        self.calls = FaultyCalls({"switch_route": (self._route_bytes, "route")}, bounded=bounded)
        self._adapter = adapter
        self._port = self._new()

    def _route_bytes(self) -> bytes | None:
        path = rt.route_path(self.paths, self.case)
        return path.read_bytes() if path.exists() else None

    def _new(self) -> LocalServingTarget:
        return self._adapter(
            self.paths,
            ports=self.slot_ports,
            launcher=self.stand_in.launcher(self.paths),
            calls=self.calls,
            ready_poll_s=0.05,
        )

    @property
    def port(self) -> ServingTarget:
        return self._port

    def restart(self) -> None:
        self._port = self._new()  # a new adapter and launcher (nothing in memory) over the same project

    def effects(self, kind: str) -> int:
        if kind == "launch":
            return self.stand_in.launched()
        return self.calls.counts[kind]

    def corrupt_candidate(self, candidate: str) -> None:
        self.stand_in.corrupt(candidate)

    def disown(self, case: str, slot: SlotName) -> None:
        """The slot's record now names another token: its worker cannot be proven ours (as a reused pid)."""
        record = read_slot(self.paths, case, self.slot_ports[slot])
        assert record is not None and record.process is not None
        token = secrets.token_hex(16)
        process = record.process.model_copy(update={"token": token})
        write_slot(self.paths, record.model_copy(update={"token": token, "process": process}))


# checked by ty: each harness is a harness of its port's suite
_TYPED: tuple[type[OrchestratorHarness], type[ServingTargetHarness]] = (OrchestratorH, ServingH)


@pytest.fixture
def make_harness(request: pytest.FixtureRequest, tmp_path: Path) -> Callable[..., Any]:
    counter = iter(range(1_000_000))

    def make(port: str, **kw: Any) -> Any:
        root = tmp_path / f"{port}-{next(counter)}"
        root.mkdir(parents=True)
        if port == "Orchestrator":
            request.getfixturevalue("toy_worker")
            return OrchestratorH(request.getfixturevalue("temporal"), root, **kw)
        return ServingH(root, request.getfixturevalue("stand_in_python"), **kw)

    return make


def _checks() -> Iterator[tuple[str, str]]:
    for port in PORTS:
        yield port, "basics"
        for promise, check in SUITES[port].promises.items():
            if not isinstance(check, NotApplicable):
                yield port, promise


def _check_fn(port: str, check: str) -> Callable[[Any, Path], None]:
    suite = SUITES[port]
    fn = suite.basics if check == "basics" else suite.promises[cast(Promise, check)]
    assert not isinstance(fn, NotApplicable)
    return fn


# ============================================================================== P08-S1: conformance


@pytest.mark.parametrize(("port", "check"), list(_checks()))
def test_p08_s1_each_local_adapter_passes_each_check_of_its_suite(
    port: str, check: str, tmp_path: Path, make_harness: Callable[..., Any]
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    run_check(_check_fn(port, check), make_harness(port), work)


def test_p08_s1_run_suite_reports_no_failure_and_no_promise_left_out(
    tmp_path: Path, make_harness: Callable[..., Any]
) -> None:
    results = {}
    for port in PORTS:
        report = run_suite(SUITES[port], lambda p=port: make_harness(p), tmp_path / "work")
        results[port] = (report.failures, report.unsupported)
    assert results == {p: ([], []) for p in PORTS}
    # both ports keep all five promises (none is declared not applicable)
    assert not [(p, x) for p in PORTS for x, c in SUITES[p].promises.items() if isinstance(c, NotApplicable)]


class _AcceptsAnyMemo(LocalOrchestrator):
    """Mutation: a key that names another plan is taken for the same run (the memo is not compared)."""

    def _same_run(self, stored: str, plan_digest: str) -> bool:
        return True


class _NoDigestCheck(LocalOrchestrator):
    """Mutation: starts a plan without re-computing its digest."""

    def _check_plan(self, plan: Mapping[str, JsonValue], plan_digest: str) -> None:
        return None


class _IgnoresTheBinding(LocalOrchestrator):
    """Mutation: takes every completed run for a success (the binding's typed end is not read)."""

    async def _end(self, client: Client, wid: str, desc: Any) -> RunEnd:
        end = await super()._end(client, wid, desc)
        return RunEnd("succeeded", None, {}) if end.state == "failed" else end


class _AlwaysLaunches(LocalServingTarget):
    """Mutation: launches on every start (the slot record and its worker are not looked up)."""

    def start(self, spec: SlotSpec, *, timeout_s: float) -> Any:
        def call(stop: threading.Event) -> Any:
            slot = self.launcher.start(spec.case, spec.candidate, self.ports[spec.slot])
            return self._await_ready(spec, slot, time.monotonic() + timeout_s, stop)

        return self._run("start", call, timeout_s)


class _NoGenerationCheck(LocalServingTarget):
    """Mutation: writes the route document without the compare-and-swap on the generation."""

    def switch_route(self, case: str, **kw: Any) -> Any:
        def call(_stop: threading.Event) -> Any:
            from mlops_factory.runtime.manifest import atomic_write_text, now

            doc = rt.RouteDoc(
                case=case,  # ty: ignore[invalid-argument-type]
                generation=kw["generation"],
                release_id=kw["release_id"],
                candidate=kw["candidate"],
                upstream=f"http://127.0.0.1:{self.ports[kw['slot']]}",
                written_at=now(),
            )
            atomic_write_text(rt.route_path(self.paths, case), json.dumps(doc.model_dump(mode="json")))
            return serving_adapter.route_of(doc)

        return self._run("switch_route", call, kw["timeout_s"])


class _StopsForeign(LocalServingTarget):
    """Mutation: a stop removes the slot's record without proving its worker is ours (and signals nothing)."""

    def stop(self, case: str, slot: SlotName, *, grace_s: float, timeout_s: float) -> Any:
        record = read_slot(self.paths, case, self.ports[slot])
        if record is not None:
            remove_slot(self.paths, record)
        return "stopped"


@pytest.mark.parametrize(
    ("port", "check", "kw", "expected"),
    [
        ("Orchestrator", "timeout", {"bounded": False}, "stalled start: raised _Held"),
        ("Orchestrator", "duplicate", {"adapter": _AcceptsAnyMemo}, "same key, other plan: returned"),
        ("Orchestrator", "corrupt", {"adapter": _NoDigestCheck}, "does not match its digest: returned"),
        ("Orchestrator", "basics", {"adapter": _IgnoresTheBinding}, "describe of a failed run"),
        ("ServingTarget", "timeout", {"bounded": False}, "stalled start: raised _Held"),
        ("ServingTarget", "duplicate", {"adapter": _AlwaysLaunches}, "unexpected Refused"),
        ("ServingTarget", "duplicate", {"adapter": _NoGenerationCheck}, "re-sent switch_route: returned"),
        (
            "ServingTarget",
            "cancel",
            {"adapter": _StopsForeign},
            "unexpected Refused|stopped a foreign worker",
        ),
    ],
)
def test_p08_s1_the_checks_reach_the_real_adapters_and_catch_a_broken_one(
    port: str,
    check: str,
    kw: dict[str, Any],
    expected: str,
    tmp_path: Path,
    make_harness: Callable[..., Any],
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(AssertionError, match=expected):
        run_check(_check_fn(port, check), make_harness(port, **kw), work)


# ======================================================================= P08-S1: the switch's two guards


def test_p08_s1_switch_route_keeps_the_generation_compare_and_swap(
    tmp_path: Path, stand_in_python: str
) -> None:
    h = ServingH(tmp_path / "p", stand_in_python)
    spec = SlotSpec(case="fraud_demo", slot="blue", candidate=_digest("c1"))
    status = h.port.start(spec, timeout_s=LONG)
    assert status.state == "ready"

    def switch(generation: int, expected: int | None, release_id: str = "rel-1") -> Any:
        return h.port.switch_route(
            "fraud_demo",
            slot="blue",
            release_id=release_id,
            candidate=spec.candidate,
            generation=generation,
            expected_generation=expected,
            timeout_s=LONG,
        )

    first = switch(1, None)
    on_disk = h._route_bytes()
    # a stale expected generation, a generation that does not grow, a first switch over an existing route:
    # each is StaleVersion with today's RouteConflict as the cause, and the document is not rewritten
    for generation, expected in ((3, 0), (1, 1), (0, 1), (2, None)):
        with pytest.raises(StaleVersion) as info:
            switch(generation, expected, release_id="rel-2")
        assert isinstance(info.value.__cause__, rt.RouteConflict)
        assert h._route_bytes() == on_disk
    second = switch(2, 1, release_id="rel-2")
    assert (first.generation, second.generation) == (1, 2)
    # the router's own view of the file is the route the port returned
    table = rt.RouteTable(rt.route_path(h.paths, "fraud_demo"), "fraud_demo").get()
    assert table is not None and serving_adapter.route_of(table) == second == h.port.route(
        "fraud_demo", timeout_s=LONG
    )


def test_p08_s1_the_route_never_leaves_loopback(tmp_path: Path, stand_in_python: str) -> None:
    h = ServingH(tmp_path / "p", stand_in_python)
    spec = SlotSpec(case="fraud_demo", slot="green", candidate=_digest("c1"))
    status = h.port.start(spec, timeout_s=LONG)
    assert status.upstream == f"http://127.0.0.1:{h.slot_ports['green']}"
    for upstream in (
        "http://10.0.0.7:8101",
        "http://localhost:8101",
        "https://127.0.0.1:8101",
        "http://127.0.0.1:8101/v1",
        "http://user:pw@127.0.0.1:8101",
    ):
        retained = [RetainedRelease(release_id="rel-0", candidate=_digest("c0"), upstream=upstream)]
        with pytest.raises(Refused, match=r"upstream must be http://127\.0\.0\.1"):
            h.port.switch_route(
                "fraud_demo",
                slot="green",
                release_id="rel-1",
                candidate=spec.candidate,
                generation=1,
                expected_generation=None,
                retained=retained,
                timeout_s=LONG,
            )
        assert h._route_bytes() is None, "a refused switch wrote the route"
    # a route document on disk that names another host is not served through the port (nor by the router)
    path = rt.route_path(h.paths, "fraud_demo")
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema_version": rt.ROUTE_SCHEMA,
        "case": "fraud_demo",
        "generation": 1,
        "release_id": "rel-1",
        "candidate": spec.candidate,
        "upstream": "http://192.168.1.5:8101",
        "written_at": "2026-12-04T00:00:00Z",
        "retained": [],
    }
    path.write_text(json.dumps(doc))
    with pytest.raises(CorruptData) as info:
        h.port.route("fraud_demo", timeout_s=LONG)
    assert isinstance(info.value.__cause__, rt.RouteError)
    assert rt.RouteTable(path, "fraud_demo").get() is None
    # an unknown case or slot is refused before anything is read or written
    with pytest.raises(Refused):
        h.port.route("bank", timeout_s=LONG)
    with pytest.raises(Refused):
        h.port.find("fraud_demo", cast(SlotName, "red"), timeout_s=LONG)


# ======================================================================= P08-S1: golden slots and routes


def _record_view(paths: FactoryPaths, case: str, port: int) -> dict[str, Any] | None:
    """A slot record without what differs per spawn (token, pid, times)."""
    rec = read_slot(paths, case, port)
    if rec is None:
        return None
    doc = rec.model_dump(mode="json")
    for k in ("token", "intended_at"):
        doc.pop(k)
    process = doc.pop("process")
    for k in ("pid", "create_time", "token", "started_at"):
        process.pop(k)
    return {**doc, "process": process}


def _route_view(paths: FactoryPaths, case: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """The route document, and the router's loaded route (`RouteTable`), without the write time."""

    def view(doc: rt.RouteDoc | None) -> dict[str, Any] | None:
        if doc is None:
            return None
        out = doc.model_dump(mode="json")
        out.pop("written_at")
        return out

    return view(rt.read_route(paths, case)), view(rt.RouteTable(rt.route_path(paths, case), case).get())


def test_p08_s1_slots_and_routes_through_the_port_equal_the_direct_path(
    tmp_path: Path, stand_in_python: str
) -> None:
    """The release controller's path (`ProcessLauncher.start`, `wait_ready`, `publish_route`,
    `ProcessSlot.stop`) and the port's, on two projects with the same ports one after the other: the same slot
    records, route documents and router state."""
    case, blue_c, green_c = "anomaly_demo", _digest("blue"), _digest("green")
    blue, green = _free_ports(2)
    views: dict[str, list[Any]] = {}

    # today's path
    direct = tmp_path / "direct"
    direct.mkdir()
    paths = FactoryPaths(direct)
    stand_in = StandIn(direct, case, stand_in_python)
    _STAND_INS.append(stand_in)
    launcher = stand_in.launcher(paths)
    seen: list[Any] = []
    b = launcher.start(case, blue_c, blue)
    wait_ready(b, case=case, timeout_s=LONG)
    seen.append(_record_view(paths, case, blue))
    rt.publish_route(
        paths,
        case=case,
        generation=1,
        release_id="rel-blue",
        candidate=blue_c,
        upstream=b.upstream,
        expected_generation=None,
    )
    seen.append(_route_view(paths, case))
    g = launcher.start(case, green_c, green)
    wait_ready(g, case=case, timeout_s=LONG)
    seen.append(_record_view(paths, case, green))
    kept = [rt.RetainedRelease(release_id="rel-blue", candidate=blue_c, upstream=b.upstream)]
    rt.publish_route(
        paths,
        case=case,
        generation=2,
        release_id="rel-green",
        candidate=green_c,
        upstream=g.upstream,
        expected_generation=1,
        retained=kept,
    )
    seen.append(_route_view(paths, case))
    seen.append((b.stop(2.0), g.stop(2.0), _record_view(paths, case, blue), _record_view(paths, case, green)))
    views["direct"] = seen

    # through the port, on the same ports
    ported = tmp_path / "port"
    ported.mkdir()
    paths = FactoryPaths(ported)
    stand_in = StandIn(ported, case, stand_in_python)
    _STAND_INS.append(stand_in)
    target = LocalServingTarget(
        paths, ports={"blue": blue, "green": green}, launcher=stand_in.launcher(paths), ready_poll_s=0.05
    )
    seen = []
    sb = target.start(SlotSpec(case=case, slot="blue", candidate=blue_c), timeout_s=LONG)
    seen.append(_record_view(paths, case, blue))
    target.switch_route(
        case,
        slot="blue",
        release_id="rel-blue",
        candidate=blue_c,
        generation=1,
        expected_generation=None,
        timeout_s=LONG,
    )
    seen.append(_route_view(paths, case))
    target.start(SlotSpec(case=case, slot="green", candidate=green_c), timeout_s=LONG)
    seen.append(_record_view(paths, case, green))
    route = target.switch_route(
        case,
        slot="green",
        release_id="rel-green",
        candidate=green_c,
        generation=2,
        expected_generation=1,
        retained=[RetainedRelease(release_id="rel-blue", candidate=blue_c, upstream=sb.upstream)],
        timeout_s=LONG,
    )
    seen.append(_route_view(paths, case))
    stops = (
        target.stop(case, "blue", grace_s=2.0, timeout_s=LONG),
        target.stop(case, "green", grace_s=2.0, timeout_s=LONG),
    )
    seen.append((*stops, _record_view(paths, case, blue), _record_view(paths, case, green)))
    views["port"] = seen

    assert views["port"] == views["direct"]
    assert (
        views["direct"][0]["started_by"] == "release-controller" and views["direct"][0]["candidate"] == blue_c
    )
    assert views["direct"][3][0]["retained"] == [
        {"release_id": "rel-blue", "candidate": blue_c, "upstream": f"http://127.0.0.1:{blue}"}
    ]
    assert views["direct"][4] == ("stopped", "stopped", None, None)
    assert route.retained == (RetainedRelease(release_id="rel-blue", candidate=blue_c, upstream=sb.upstream),)
    # one worker per start on each path; every one of them has ended
    assert [s.launched() for s in _STAND_INS[-2:]] == [2, 2]
    for s in _STAND_INS[-2:]:
        for pid in s.pids():
            assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE


def test_p08_s1_a_slot_held_by_something_not_ours_is_refused_and_left_alone(
    tmp_path: Path, stand_in_python: str
) -> None:
    h = ServingH(tmp_path / "p", stand_in_python)
    holder = socket.socket()
    holder.bind(("127.0.0.1", h.slot_ports["blue"]))
    holder.listen(1)
    try:
        with pytest.raises(Refused) as info:
            h.port.start(SlotSpec(case="fraud_demo", slot="blue", candidate=_digest("c1")), timeout_s=LONG)
        assert isinstance(info.value.__cause__, SlotBusy)
        assert h.effects("launch") == 0 and read_slot(h.paths, "fraud_demo", h.slot_ports["blue"]) is None
    finally:
        holder.close()
    # a worker that fails its start leaves the slot failed and never ready
    h.corrupt_candidate(_digest("c2"))
    failed = h.port.start(SlotSpec(case="fraud_demo", slot="green", candidate=_digest("c2")), timeout_s=LONG)
    assert failed.state == "failed" and not h.port.ready("fraud_demo", "green", timeout_s=1.0)
    found = h.port.find("fraud_demo", "green", timeout_s=LONG)
    if found is not None and found.state == "not_owned":
        # the free port picked for green was taken by another process of the parallel run after the failed
        # start (T15, 2026-12-05): a correct answer about something not ours, only if something listens there
        with socket.create_connection(("127.0.0.1", h.slot_ports["green"]), timeout=5):
            pass
    else:
        assert found in (None, failed)


def test_p08_s1_the_default_ports_are_the_release_controllers() -> None:
    assert ControllerConfig(case="anomaly_demo").ports == (
        serving_adapter.DEFAULT_PORTS["blue"],
        serving_adapter.DEFAULT_PORTS["green"],
    )


# ======================================================================= P08-S1: the pipeline binding


STAGES = ["validate", "split", "features", "train", "predict_dev"]
DEPENDS = {
    "validate": [],
    "split": ["validate"],
    "features": ["split"],
    "train": ["features"],
    "predict_dev": ["train"],
}


HANGING: dict[str, threading.Event] = {}  # workflow id -> set once its train stage runs


class _Stub:
    """The pipeline's activities without a project: the train stage fails for a workflow id with `fail` in
    it and runs until cancelled for one with `hang`; every other stage is a hit or ran."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    @activity.defn(name=LOAD_PLAN)
    async def load_plan(self, req: PipelineRequest) -> PipelinePlan:
        return PipelinePlan(
            order=STAGES,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
            depends_on=DEPENDS,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
            spec_digest=_digest("spec"),
            request_current=True,
        )

    @activity.defn(name=CHECK_KILL_SWITCH)
    async def check_kill_switch(self) -> bool:
        return False

    @activity.defn(name=RECORD_OUTCOME)
    async def record_outcome(self, rec: OutcomeRecord) -> bool:
        self.calls.append(f"record:{rec.workflow_id}:{rec.event}")
        return True

    @activity.defn(name=act.RUN_STAGE_ACTIVITY)
    async def run_stage(self, req: StageRequest) -> StageResult:
        wid = req.workflow_id or ""
        if req.stage == "train" and "fail" in wid:
            return StageResult(case=req.case, stage=req.stage, status="failed", reason="stage_failed")
        if req.stage == "train" and "hang" in wid:
            HANGING.setdefault(wid, threading.Event()).set()
            while True:
                await asyncio.sleep(0.1)
                activity.heartbeat()
        hit = req.stage in ("validate", "split")
        return StageResult(
            case=req.case,
            stage=req.stage,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
            status="hit" if hit else "ran",
            reason="cache_hit" if hit else "executed",
            cache_key=_digest(req.stage),
            cache="hit" if hit else "recorded",
            output_digests={f".factory/work/{req.case}/{req.stage}.json": _digest("o" + req.stage)},
            trained=req.stage == "train",
        )


@pytest.fixture(scope="module")
def pipeline_worker(temporal: str) -> Iterator[WorkerThread]:
    stub = _Stub()
    w = WorkerThread(
        temporal,
        PIPELINE_QUEUE,
        workflows=[CasePipelineWorkflow],
        activities=[stub.load_plan, stub.check_kill_switch, stub.record_outcome, stub.run_stage],
    )
    try:
        yield w
    finally:
        w.close()


def _request(tag: str) -> PipelineRequest:
    return PipelineRequest(
        case="fixture",
        input_digest=_digest("input"),
        params_digest=_digest(f"params-{tag}-{secrets.token_hex(4)}"),
        code_digest=_digest("code"),
        budget_scopes=["profile:lite"],
    )


def _pipeline_port(temporal: str, tmp_path: Path) -> LocalOrchestrator:
    """The product's adapter and binding (today's `orchestration.worker.connect`), on the test queue."""
    return LocalOrchestrator(
        FactoryPaths(tmp_path), address=temporal, binding=PipelineBinding(task_queue=PIPELINE_QUEUE)
    )


async def _workflow_facts(address: str, wid: str) -> dict[str, Any]:
    """What Temporal holds for the newest run of `wid`: type, queue, memo, decoded input and typed end."""
    client = await Client.connect(address, data_converter=guarded_data_converter())
    handle = client.get_workflow_handle(wid, result_type=PipelineResult)
    result = await asyncio.wait_for(handle.result(), 60)
    desc = await handle.describe()
    history = await handle.fetch_history()
    started = history.events[0].workflow_execution_started_event_attributes
    [argument] = client.data_converter.payload_converter.from_payloads(
        list(started.input.payloads), [PipelineRequest]
    )
    return {
        "type": desc.workflow_type,
        "queue": desc.task_queue,
        "memo": await desc.memo(),
        "input": argument,
        "result": result,
        "run_id": desc.run_id,
    }


def test_p08_s1_a_pipeline_started_through_the_port_is_the_one_start_pipeline_starts(
    temporal: str, pipeline_worker: WorkerThread, tmp_path: Path
) -> None:
    request = _request("golden")
    plan = pipeline_plan(request)
    assert digest_json(plan) == request_digest(request)  # the plan digest is today's request digest
    port = _pipeline_port(temporal, tmp_path)
    direct_id, port_id = f"p08-direct-{secrets.token_hex(3)}", f"p08-port-{secrets.token_hex(3)}"

    async def direct() -> Any:
        client = await Client.connect(temporal, data_converter=guarded_data_converter())
        return await start_pipeline(client, request, workflow_id=direct_id, task_queue=PIPELINE_QUEUE)

    started = asyncio.run(direct())
    assert started.disposition == "started"
    run = port.start(plan, plan_digest=digest_json(plan), key=port_id, timeout_s=LONG)
    assert (run.run_id, run.key, run.plan_digest) == (port_id, port_id, request_digest(request))
    out = port.result(port_id, timeout_s=LONG)
    want, got = (
        asyncio.run(_workflow_facts(temporal, direct_id)),
        asyncio.run(_workflow_facts(temporal, port_id)),
    )
    assert (got["type"], got["queue"], got["memo"], got["input"]) == (
        want["type"],
        want["queue"],
        want["memo"],
        want["input"],
    )
    assert got["memo"] == {"request_digest": request_digest(request), "attempt": 1, "case": "fixture"}
    assert got["result"] == want["result"].model_copy(update={"workflow_id": port_id})
    assert (got["result"].state, got["result"].training_runs, got["result"].cache_hits) == ("succeeded", 1, 2)
    outputs = {p: d for s in want["result"].stage_results.values() for p, d in s.output_digests.items()}
    assert out.outputs == outputs and len(outputs) == 5
    assert port.describe(port_id, timeout_s=LONG).state == "succeeded"

    # each recognises the other's runs: the port takes the direct run (nothing new starts) ...
    again = port.start(plan, plan_digest=digest_json(plan), key=direct_id, timeout_s=LONG)
    assert again.state == "succeeded" and again.plan_digest == request_digest(request)
    assert asyncio.run(_workflow_facts(temporal, direct_id))["run_id"] == want["run_id"]

    # ... and today's start finds the port's run finished (no second run)
    async def direct_again() -> Any:
        client = await Client.connect(temporal, data_converter=guarded_data_converter())
        return await start_pipeline(client, request, workflow_id=port_id, task_queue=PIPELINE_QUEUE)

    assert asyncio.run(direct_again()).disposition == "existing_finished"
    assert asyncio.run(_workflow_facts(temporal, port_id))["run_id"] == got["run_id"]

    # another request under a used key is refused by both (409 semantics), nothing starts
    other = pipeline_plan(_request("other"))
    with pytest.raises(IdempotencyConflict):
        port.start(other, plan_digest=digest_json(other), key=port_id, timeout_s=LONG)

    async def conflict() -> None:
        client = await Client.connect(temporal, data_converter=guarded_data_converter())
        await start_pipeline(client, _request("other"), workflow_id=port_id, task_queue=PIPELINE_QUEUE)

    with pytest.raises(PipelineConflict):
        asyncio.run(conflict())
    # the default key is today's workflow id
    assert workflow_id_of(request).startswith("pipeline-fixture-")


def test_p08_s1_pipeline_failure_and_cancel_through_the_port(
    temporal: str, pipeline_worker: WorkerThread, tmp_path: Path
) -> None:
    port = _pipeline_port(temporal, tmp_path)
    failing = pipeline_plan(_request("fail"))
    key = f"p08-fail-{secrets.token_hex(3)}"
    port.start(failing, plan_digest=digest_json(failing), key=key, timeout_s=LONG)
    with pytest.raises(WorkFailed, match="stage_failed"):
        port.result(key, timeout_s=LONG)
    failed = port.describe(key, timeout_s=LONG)
    assert (failed.state, failed.failure_class) == ("failed", "stage_failed")

    hanging = pipeline_plan(_request("hang"))
    key = f"p08-hang-{secrets.token_hex(3)}"
    assert port.start(hanging, plan_digest=digest_json(hanging), key=key, timeout_s=LONG).state == "running"
    assert HANGING.setdefault(key, threading.Event()).wait(60), "the train stage did not start"
    with pytest.raises(PortTimeout):
        port.result(key, timeout_s=0.5)
    cancelled = port.cancel(key, reason="operator_stop", timeout_s=LONG)
    assert (cancelled.state, cancelled.failure_class) == ("cancelled", "cancelled")
    with pytest.raises(Cancelled):
        port.result(key, timeout_s=LONG)  # the cancel request is decisive (the stage may still be stopping)
    # the workflow ran its own cancel path to its typed end; the port still says cancelled
    end = asyncio.run(_workflow_facts(temporal, key))["result"]
    assert (end.state, end.reason, end.stages["train"]) == ("cancelled", "cancelled", "cancelled")
    assert port.cancel(key, reason="operator_stop", timeout_s=LONG) == cancelled


def test_p08_s1_the_pipeline_binding_refuses_plans_it_cannot_run_before_temporal_is_asked(
    tmp_path: Path,
) -> None:
    calls: list[str] = []

    async def connect(address: str) -> Client:
        calls.append(address)
        raise AssertionError("Temporal must not be asked")

    port = LocalOrchestrator(FactoryPaths(tmp_path), address="127.0.0.1:1", connect=connect)
    request = _request("refused")
    plan = pipeline_plan(request)
    bad: list[tuple[dict[str, JsonValue], str]] = [
        ({**plan, "attempt": 2}, "p08-x"),  # the attempt is the controller's, not the plan's
        ({k: v for k, v in plan.items() if k != "profile"}, "p08-x"),  # not the canonical identity
        ({**plan, "budget_scopes": ["profile:lite", "case:fixture"]}, "p08-x"),  # unsorted scopes
        ({**plan, "case": "Fraud"}, "p08-x"),
        (plan, "P08_Upper"),  # not a workflow id the pipeline accepts
        (plan, "bad key with spaces"),
    ]
    for p, key in bad:
        with pytest.raises(Refused):
            port.start(p, plan_digest=digest_json(p), key=key, timeout_s=LONG)
    with pytest.raises(CorruptData):
        port.start(plan, plan_digest=_digest("not the plan"), key="p08-x", timeout_s=LONG)
    with pytest.raises(Refused):  # free text is never written to the workflow's history
        port.cancel("p08-x", reason="the operator said: stop this run now please", timeout_s=LONG)
    assert calls == []


# ================================================================ P08-S1: errors and the composition root


def _rpc(status: RPCStatusCode) -> RPCError:
    return RPCError("x", status, b"")


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (_rpc(RPCStatusCode.NOT_FOUND), NotFound),
        (_rpc(RPCStatusCode.INVALID_ARGUMENT), Refused),
        (_rpc(RPCStatusCode.UNAVAILABLE), PortUnavailable),
        (_rpc(RPCStatusCode.DEADLINE_EXCEEDED), PortUnavailable),
        (WorkerError("temporal_not_running", "no server"), PortUnavailable),
        (PayloadRefused("free_text", "$.x"), PortUnavailable),
        (TimeoutError("wait"), PortTimeout),
        (OSError("disk"), PortUnavailable),
    ],
)
def test_p08_s1_temporal_errors_become_port_errors(exc: Exception, expected: type[PortError]) -> None:
    assert type(orch_adapter.port_error(exc)) is expected
    assert orch_adapter.port_error(RuntimeError("a bug")) is None


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (SlotBusy("port in use"), Refused),
        (rt.RouteConflict("generation"), StaleVersion),
        (rt.RouteError("unreadable"), CorruptData),
        (TimeoutError("lock"), PortTimeout),
        (OSError("disk"), PortUnavailable),
    ],
)
def test_p08_s1_slot_and_route_errors_become_port_errors(exc: Exception, expected: type[PortError]) -> None:
    assert type(serving_adapter.port_error(exc)) is expected
    assert serving_adapter.port_error(RuntimeError("a bug")) is None


def test_p08_s1_an_unreachable_orchestrator_is_outcome_unknown_with_the_cause_kept(tmp_path: Path) -> None:
    paths = FactoryPaths(tmp_path)
    with pytest.raises(PortUnavailable) as info:
        LocalOrchestrator(paths).describe("p08-x", timeout_s=LONG)  # no supervised server in this project
    assert isinstance(info.value.__cause__, WorkerError)
    [closed] = _free_ports(1)
    with pytest.raises(PortUnavailable) as info:
        LocalOrchestrator(paths, address=f"127.0.0.1:{closed}").describe("p08-x", timeout_s=LONG)
    assert info.value.__cause__ is not None
    with pytest.raises(ValueError, match="timeout_s"):
        LocalOrchestrator(paths).describe("p08-x", timeout_s=0)


def test_p08_s1_the_composition_root_builds_both_at_todays_places(tmp_path: Path) -> None:
    paths = FactoryPaths(tmp_path)
    ports = composition.build(paths)
    assert isinstance(ports.orchestrator, Orchestrator) and isinstance(ports.orchestrator, LocalOrchestrator)
    assert isinstance(ports.serving, ServingTarget) and isinstance(ports.serving, LocalServingTarget)
    assert ports.orchestrator.address is None and isinstance(ports.orchestrator.binding, PipelineBinding)
    assert ports.orchestrator.binding.task_queue == "factory-pipelines" and ports.orchestrator.id_prefix == ""
    assert ports.serving.ports == {"blue": 8101, "green": 8102}
    assert list(tmp_path.iterdir()) == []  # building wrote nothing


def test_p08_s1_building_the_ports_imports_no_temporal_and_starts_nothing(tmp_path: Path) -> None:
    code = (
        "import sys, psutil\n"
        "from pathlib import Path\n"
        "from mlops_factory import composition\n"
        "from mlops_factory.paths import FactoryPaths\n"
        f"ports = composition.build(FactoryPaths(Path({str(tmp_path)!r})))\n"
        "assert ports.orchestrator is not None and ports.serving is not None\n"
        "heavy = ('temporalio', 'mlflow', 'uvicorn', 'mlops_factory.runtime.router',"
        " 'mlops_factory.release.slots', 'mlops_factory.orchestration.worker',"
        " 'mlops_factory.orchestration.workflows')\n"
        "print(sorted(m for m in sys.modules if m in heavy or m.split('.')[0] in heavy))\n"
        "print(len(psutil.Process().children(recursive=True)))\n"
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
    assert proc.stdout.strip().splitlines()[-2:] == ["[]", "0"]
    assert list(tmp_path.iterdir()) == []


def test_p08_s2_the_ledger_readers_load_no_temporal_module() -> None:
    """`quick.guard` and `lineage.freeze` read the ledger through `orchestration.ledger`, which no longer
    holds the Temporal activities (now `orchestration.worker.PipelineActivities`): importing them, the
    ledger, the spec and the stage cache in a fresh process loads no `temporalio` module; the worker does."""
    readers = (
        "mlops_factory.quick.guard",
        "mlops_factory.lineage.freeze",
        "mlops_factory.orchestration.ledger",
        "mlops_factory.orchestration.spec",
        "mlops_factory.orchestration.stagecache",
    )
    code = (
        "import importlib, sys\n"
        f"for m in {readers!r}:\n"
        "    importlib.import_module(m)\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] == 'temporalio'))\n"
        "importlib.import_module('mlops_factory.orchestration.worker')\n"
        "print('temporalio' in sys.modules)\n"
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
    assert proc.stdout.strip().splitlines()[-2:] == ["[]", "True"]
    # the activities keep their names and the worker registers them from their new module
    from mlops_factory.orchestration import ledger
    from mlops_factory.orchestration import worker as wk

    assert not hasattr(ledger, "PipelineActivities")
    names = {
        activity._Definition.must_from_callable(getattr(wk.PipelineActivities, f)).name
        for f in ("load_plan", "check_kill_switch", "record_outcome")
    }
    assert names == {LOAD_PLAN, CHECK_KILL_SWITCH, RECORD_OUTCOME}


# ======================================================================= P08-S1: pinned files untouched


# V16 (ADR-0086): the case packages and pipeline directories were renamed `<case>` -> `<case>_demo`. A renamed
# file is compared with the bytes of its predecessor at the baseline commit (a moved file with the same bytes
# is no change); the changed files are recorded in contracts/pins/accepted-changes.yaml under the new path.
_CASE_DIR = r"(src/mlops_factory/cases|pipelines)/(anomaly|fraud|forecast|recommendation|vision|nlp)"


def _predecessor(path: str) -> str:
    """The path a file had before the V16 rename (the path itself when it was not renamed)."""
    return re.sub(rf"^{_CASE_DIR}_demo/", r"\1/\2/", path)


def _successor(path: str) -> str:
    """The path a file of the baseline commit has since the V16 rename."""
    return re.sub(rf"^{_CASE_DIR}/", r"\1/\2_demo/", path)


def _blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def _pinned_paths() -> set[str]:
    """The files P08 must not edit: the case packages, the shared case and evaluation interfaces, the stage
    runner, the tracking interface and module, the evaluator bundle, the executor, and every code dep of a
    pipeline spec (read from the YAML)."""
    out = {
        "src/mlops_factory/tracking/mlflow_adapter.py",
        "src/mlops_factory/interfaces/tracking.py",
        "src/mlops_factory/interfaces/cases.py",
        "src/mlops_factory/interfaces/evaluation.py",
        "src/mlops_factory/pipelines/stage.py",
        "src/mlops_factory/evaluation/bundle.py",
        "src/mlops_factory/control/executor.py",
    }
    for spec in sorted((ROOT / "pipelines").glob("*/pipeline.yaml")):
        doc = yaml.safe_load(spec.read_text(encoding="utf-8"))
        out.update(str(p) for p in doc.get("common_code_deps") or [])
        for stage in doc.get("stages") or []:
            out.update(str(p) for p in stage.get("code_deps") or [])
    out.update(
        p.relative_to(ROOT).as_posix()
        for p in (ROOT / "src" / "mlops_factory" / "cases").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    )
    return out


def test_p08_s1_the_pinned_files_are_not_edited() -> None:
    """The pinned files equal START_COMMIT (the commit P08 started from). M17's re-pin edits these files on
    purpose and moves this pin to its own commit."""
    pinned = _pinned_paths()
    assert "uv.lock" in pinned and "src/mlops_factory/pipelines/stage.py" in pinned
    assert len(pinned) > 80, f"the pipeline specs name too few code deps: {len(pinned)}"
    git = shutil.which("git")
    assert git is not None, "git is needed to compare the pinned files (no skip)"
    listed = subprocess.run(
        [git, "ls-tree", "-r", "-z", START_COMMIT, "--", *sorted(_predecessor(p) for p in pinned)],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    assert listed.returncode == 0, listed.stderr.decode()[-500:]
    blobs = {}
    for entry in listed.stdout.split(b"\0"):
        if entry:
            meta, _, name = entry.partition(b"\t")
            blobs[_successor(name.decode())] = meta.split()[2].decode()
    added = sorted(pinned - set(blobs))
    assert not added, f"pinned files that did not exist at {START_COMMIT}: {added}"
    changed = sorted(p for p in pinned if _blob((ROOT / p).read_bytes()) != blobs[p])
    # uv.lock: the one accepted change since, mcp for the agent broker (M15 G15, the user's decision of
    # 2026-12-05; what it invalidates is recorded in tasks/G15.yaml), pinned to that exact digest
    lock = hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest()
    if lock in (
        "a61d9fdd0171f7e46304133c9ea88f482c4a50bfafe142b740d42a49dc1a8ac6",
        "27750f715a7ec6043e267dadb81eb2543904e9430fb4384ef2bba879635ed8a2",
    ):  # G15, then V09 (Linux arm64, M17)
        changed = [p for p in changed if p != "uv.lock"]
    # the changes recorded with their exact digest as a human decision (M17)
    changed = [p for p in changed if not accepted_pins.accepted(p, (ROOT / p).read_bytes())]
    assert not changed, f"P08 must not edit these files: {changed}"
    # the slot path the adapter reads is today's
    assert slot_path(FactoryPaths(ROOT), "fraud_demo", 8101).name == "fraud_demo-8101.json"
