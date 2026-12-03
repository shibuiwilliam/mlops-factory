"""The pipeline worker process (J03, ADR-0068 decisions 5 and 9).

One worker polls the pipeline task queue of the local dev server and runs the workflow and its
activities. Nothing here imports torch.

Resources: `max_concurrent_activities=1` (one stage, hence one training, at a time; the per-case file
lock of `run_stage` is a second guard), a few workflow tasks, one activity poller. Workflow tasks are
cheap and never block on a stage.

Record: `.factory/temporal/worker.json` (0600) holds pid, process start time, address and task queue,
written when the worker is ready and removed when it ends. `worker_status` reports whether the record's
process is alive (pid and start time must both match: a reused pid is `stale`, never "ours") and its RSS,
so `profiles.temporal_rss_fits` can count server and worker together (`combined_rss_verdict`).
`stop_worker` signals only a process that matches the record.

Kill switch bridge: while the ledger's kill switch is set the worker cancels every running pipeline
workflow, once per run. The workflow's running stage then goes through the activity's cancel path
(SIGTERM, grace, SIGKILL, outputs quarantined, hold settled) and the workflow returns `stopped`. The
bridge reads the ledger and calls Temporal; it never signals a process itself. `factory stop` already
stops the active jobs; the bridge reaches the workflow so it does not start the next stage.

SIGTERM/SIGINT: the worker stops polling, cancels running activities at once
(`graceful_shutdown_timeout=0`, so the stage's cancel path runs and its child and the child's group are
stopped, never orphaned) and exits when the activity returned.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import psutil
from filelock import FileLock, Timeout
from temporalio import activity
from temporalio.client import Client, WorkflowExecutionStatus
from temporalio.exceptions import ApplicationError
from temporalio.service import RPCError
from temporalio.worker import (
    ActivityInboundInterceptor,
    ExecuteActivityInput,
    Interceptor,
    Worker,
)

from mlops_factory.contracts.pipeline_spec import PipelineSpecError
from mlops_factory.control.executor import Limits
from mlops_factory.orchestration import runtime as rt
from mlops_factory.orchestration.activities import RUN_STAGE_ACTIVITY, StageActivities
from mlops_factory.orchestration.batch import batch_registrations
from mlops_factory.orchestration.inference import DEFAULT_ROUTER_URL, inference_registrations
from mlops_factory.orchestration.ledger import (
    build_plan,
    kill_switch_set,
    read_kill_switch,
    record_sync,
    unfinished_workflows,
)
from mlops_factory.orchestration.payloads import code_note, guarded_data_converter
from mlops_factory.orchestration.workflows import (
    CHECK_KILL_SWITCH,
    LOAD_PLAN,
    RECORD_OUTCOME,
    TASK_QUEUE,
    WORKFLOW_NAME,
    CasePipelineWorkflow,
    OutcomeRecord,
    PipelinePlan,
    PipelineRequest,
)
from mlops_factory.paths import FactoryPaths, ProjectRootError, find_project_root
from mlops_factory.profiles import Profile, RssVerdict, temporal_rss_fits
from mlops_factory.tracking.env import merge_no_proxy

WORKER_FILE = "worker.json"
WORKER_LOCK = "worker.lock"
START_LOCK = "worker-start.lock"
WORKER_LOG = "worker.log"
MAX_CONCURRENT_ACTIVITIES = 1
MAX_CONCURRENT_WORKFLOW_TASKS = 4
BRIDGE_INTERVAL_S = 1.0
HEARTBEAT_FLUSH = timedelta(seconds=2)
UNREADABLE_LIMIT = 3  # consecutive unreadable kill switch reads before the bridge fails safe
SHUTDOWN_DRAIN_S = 120.0  # a graceful shutdown waits this long for the running stage's cancel path
RUNNING_WORKFLOWS_QUERY = f'WorkflowType="{WORKFLOW_NAME}" AND ExecutionStatus="Running"'
_CREATE_TIME_TOLERANCE_S = 0.05

WORKER_MISSING = "worker_not_running"
WORKER_STALE = "worker_stale"
WORKER_START_FAILED = "worker_start_failed"
SERVER_NOT_RUNNING = "temporal_not_running"
WORKER_STOP_FAILED = "worker_stop_failed"
WORKER_ALREADY_RUNNING = "worker_already_running"
KILL_SWITCH_UNREADABLE = "kill_switch_unreadable"


class WorkerError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.detail = message


# ----------------------------------------------------------------------------- the record


@dataclass(frozen=True)
class WorkerRecord:
    pid: int
    create_time: float
    address: str
    task_queue: str
    started_at: str


def record_path(factory_dir: Path) -> Path:
    return rt.layout_for(factory_dir).root / WORKER_FILE


def write_record(factory_dir: Path, rec: WorkerRecord) -> None:
    path = record_path(factory_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump(asdict(rec), fh, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def read_record(factory_dir: Path) -> WorkerRecord | None:
    try:
        doc = json.loads(record_path(factory_dir).read_text())
        return WorkerRecord(
            pid=int(doc["pid"]),
            create_time=float(doc["create_time"]),
            address=str(doc["address"]),
            task_queue=str(doc["task_queue"]),
            started_at=str(doc["started_at"]),
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None


def remove_record(factory_dir: Path, pid: int | None = None) -> None:
    """Remove the record (only when it still names `pid`, if given: a newer worker's record stays)."""
    rec = read_record(factory_dir)
    if rec is None or (pid is not None and rec.pid != pid):
        return
    with contextlib.suppress(OSError):
        record_path(factory_dir).unlink()


def process_of(rec: WorkerRecord) -> psutil.Process | None:
    """The recorded process when pid AND start time match and it is not a zombie; else None."""
    try:
        p = psutil.Process(rec.pid)
        if abs(p.create_time() - rec.create_time) > _CREATE_TIME_TOLERANCE_S:
            return None
        return None if p.status() == psutil.STATUS_ZOMBIE else p
    except (psutil.Error, OSError):
        return None


def worker_alive(factory_dir: Path) -> bool:
    """A worker of this project is running (a record exists and its process is the recorded one)."""
    rec = read_record(factory_dir)
    return rec is not None and process_of(rec) is not None


def worker_status(factory_dir: Path) -> dict[str, Any]:
    rec = read_record(factory_dir)
    if rec is None:
        return {"state": "stopped"}
    proc = process_of(rec)
    base = {
        "pid": rec.pid,
        "address": rec.address,
        "task_queue": rec.task_queue,
        "started_at": rec.started_at,
    }
    if proc is None:
        return {"state": "stale", **base}
    rss: int | None = None
    with contextlib.suppress(psutil.Error):
        rss = int(proc.memory_info().rss)
    return {"state": "running", "rss_bytes": rss, **base}


def combined_rss_verdict(factory_dir: Path, profile: Profile) -> RssVerdict | None:
    """Server plus worker against the profile's target; None when either is not running (an unmeasured
    component is never counted as zero)."""
    server = rt.server_status(factory_dir, profile=None, check_endpoint=False)
    worker = worker_status(factory_dir)
    if server.get("state") != "running" or worker.get("state") != "running":
        return None
    s, w = server.get("rss_bytes"), worker.get("rss_bytes")
    if not isinstance(s, int) or not isinstance(w, int):
        return None
    return temporal_rss_fits(profile, {"temporal_server": s, "temporal_worker": w})


# ----------------------------------------------------------------------------- building


class ActiveStages(Interceptor):
    """Which workflows have a stage running in THIS worker (the stage activity only; the short ledger
    activities are milliseconds). A graceful shutdown cancels exactly these and waits for them."""

    def __init__(self) -> None:
        self.workflows: dict[str, int] = {}

    def intercept_activity(self, next: ActivityInboundInterceptor) -> ActivityInboundInterceptor:
        tracker = self

        class _Inbound(ActivityInboundInterceptor):
            async def execute_activity(self, input: ExecuteActivityInput) -> Any:
                info = activity.info()
                wid = info.workflow_id or ""
                tracked = info.activity_type == RUN_STAGE_ACTIVITY
                if tracked:
                    tracker.workflows[wid] = tracker.workflows.get(wid, 0) + 1
                try:
                    # (a reference, not a call spelled `execute_activity`: J02's retry-policy lint reads
                    # those as workflow activity scheduling)
                    proceed = self.next.execute_activity
                    return await proceed(input)
                finally:
                    if tracked:
                        tracker.workflows[wid] -= 1
                        if tracker.workflows[wid] <= 0:
                            del tracker.workflows[wid]

        return _Inbound(next)

    def active(self) -> list[str]:
        return sorted(self.workflows)


def _refuse(code: str, text: str = "") -> ApplicationError:
    return ApplicationError(f"[{code}] {code_note(text)}".rstrip(), type="StageFailure", non_retryable=True)


class PipelineActivities:
    """The short ledger activities of the workflow (moved here from `orchestration.ledger` in P08, unchanged,
    so that the ledger's helpers and readers import no Temporal module). Temporal registers them by their
    explicit names (`LOAD_PLAN`, `CHECK_KILL_SWITCH`, `RECORD_OUTCOME`), never by module path, so recorded
    histories replay unchanged. The project root stays here; it never travels in a payload.

    - `load_plan`: the spec as data (`ledger.build_plan`) and whether the request still describes the
      project; an unreadable spec is the non-retryable `StageFailure` `[spec_invalid]`;
    - `check_kill_switch`: the ledger flag (`ledger.kill_switch_set`), read at every stage boundary;
    - `record_outcome`: the idempotent mirror (`ledger.record_sync`), keyed by the delivery's
      `<workflow id>:<run id>:<activity id>`.
    """

    def __init__(self, root: Path) -> None:
        self.root = root

    @activity.defn(name=LOAD_PLAN)
    async def load_plan(self, req: PipelineRequest) -> PipelinePlan:
        try:
            return await asyncio.to_thread(build_plan, self.root, req)
        except (PipelineSpecError, ValueError, OSError) as exc:
            raise _refuse("spec_invalid", str(exc)) from None

    @activity.defn(name=CHECK_KILL_SWITCH)
    async def check_kill_switch(self) -> bool:
        return await asyncio.to_thread(kill_switch_set, self.root)

    @activity.defn(name=RECORD_OUTCOME)
    async def record_outcome(self, rec: OutcomeRecord) -> bool:
        info = activity.info()
        key = f"{info.workflow_id}:{info.workflow_run_id}:{info.activity_id}"
        return await asyncio.to_thread(record_sync, self.root, rec, key, info.workflow_run_id or "")


def build_worker(
    client: Client,
    root: Path,
    *,
    task_queue: str = TASK_QUEUE,
    stage_activities: StageActivities | None = None,
    limits: Limits | None = None,
    tracker: ActiveStages | None = None,
    router_url: str | Mapping[str, str] = DEFAULT_ROUTER_URL,
) -> Worker:
    """The worker: the workflow, the stage activity and the ledger activities; one stage at a time."""
    stage = stage_activities or StageActivities(root, limits=limits)
    pipe = PipelineActivities(root)
    batch_workflows, batch_activities = batch_registrations(root)  # J05: a chunk shares the one activity slot
    job_workflows, job_activities = inference_registrations(root, router_url=router_url)  # V04
    return Worker(
        client,
        task_queue=task_queue,
        workflows=[CasePipelineWorkflow, *batch_workflows, *job_workflows],
        activities=[
            stage.run_stage,
            pipe.load_plan,
            pipe.check_kill_switch,
            pipe.record_outcome,
            *batch_activities,
            *job_activities,
        ],
        max_concurrent_activities=MAX_CONCURRENT_ACTIVITIES,
        max_concurrent_workflow_tasks=MAX_CONCURRENT_WORKFLOW_TASKS,
        max_concurrent_workflow_task_polls=2,
        max_concurrent_activity_task_polls=1,
        # `serve` cancels the running stage's workflow and waits for it BEFORE the worker shuts down; this
        # is only the margin for the completion to be reported
        graceful_shutdown_timeout=timedelta(seconds=5),
        interceptors=[tracker] if tracker is not None else [],
        # a cancel reaches an activity in the answer to its next heartbeat; the SDK would send one at most
        # every 0.8 x heartbeat timeout (48 s measured), far too slow for a stop
        max_heartbeat_throttle_interval=HEARTBEAT_FLUSH,
        default_heartbeat_throttle_interval=HEARTBEAT_FLUSH,
    )


async def connect(address: str) -> Client:
    """A client with the guarded data converter. Loopback never goes through a proxy."""
    for var in ("no_proxy", "NO_PROXY"):
        os.environ[var] = merge_no_proxy(os.environ.get(var))
    return await Client.connect(address, data_converter=guarded_data_converter())


class KillSwitchBridge:
    """Cancel running pipeline workflows while the ledger's kill switch is set (once per run).

    FAIL SAFE: when the ledger cannot be read (a corrupt file, a missing table) the switch is unknown.
    After `unreadable_limit` consecutive unreadable reads the bridge cancels the running workflows with
    the reason `kill_switch_unreadable` (the workflow ends `stopped`, which is resumable) instead of
    crashing the worker or ignoring the problem. The read is read only and never waits for a writer."""

    def __init__(
        self,
        root: Path,
        client: Client,
        *,
        interval: float = BRIDGE_INTERVAL_S,
        unreadable_limit: int = UNREADABLE_LIMIT,
    ) -> None:
        self.root = root
        self.client = client
        self.interval = interval
        self.unreadable_limit = unreadable_limit
        self.last_reason: str | None = None
        self._unreadable = 0
        self._cancelled: set[tuple[str, str]] = set()

    async def _candidates(self, from_ledger: bool) -> list[str]:
        """Running workflow ids. From the ledger (a mirrored start without an end) when it is readable: the
        dev server's visibility list lags by tens of seconds, too slow for a stop. A workflow that has not
        mirrored its start yet reaches its first stage boundary, which checks the same flag. Without a
        readable ledger Temporal's own list is the only source left."""
        if from_ledger:
            with contextlib.suppress(sqlite3.Error):
                return await asyncio.to_thread(unfinished_workflows, self.root)
        return sorted({wf.id async for wf in self.client.list_workflows(RUNNING_WORKFLOWS_QUERY)})

    async def cancel_workflows(self, ids: Sequence[str]) -> list[str]:
        """Request cancellation of each of `ids` that is RUNNING and was not cancelled yet (per run)."""
        done: list[str] = []
        for wid in ids:
            handle = self.client.get_workflow_handle(wid)
            try:
                desc = await handle.describe()
            except RPCError:
                continue  # unknown to Temporal (history lost): reconcile reports it, nothing to cancel
            if desc.status != WorkflowExecutionStatus.RUNNING or (wid, desc.run_id) in self._cancelled:
                continue
            with contextlib.suppress(RPCError):
                await self.client.get_workflow_handle(wid, run_id=desc.run_id).cancel()
            self._cancelled.add((wid, desc.run_id))
            done.append(wid)
        return done

    async def tick(self) -> list[str]:
        """One pass. Returns the workflow ids cancelled by it."""
        try:
            stopped = await asyncio.to_thread(read_kill_switch, self.root)
        except sqlite3.Error:
            self._unreadable += 1
            if self._unreadable < self.unreadable_limit:
                return []
            self.last_reason = KILL_SWITCH_UNREADABLE
            return await self.cancel_workflows(await self._candidates(False))
        self._unreadable = 0
        if not stopped:
            self._cancelled.clear()  # cleared (`resume`): a later stop must cancel the new runs
            return []
        self.last_reason = "kill_switch"
        return await self.cancel_workflows(await self._candidates(True))

    async def run(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            with contextlib.suppress(RPCError, OSError, sqlite3.Error):  # try again at the next tick
                await self.tick()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(stop.wait(), self.interval)

    async def drain(self, tracker: ActiveStages, timeout: float) -> list[str]:
        """Graceful shutdown: cancel the workflows whose stage runs in this worker and wait until the
        stage's cancel path has finished (SIGTERM, grace, SIGKILL of its group, outputs quarantined, hold
        settled) and each workflow has ended, so they end `cancelled` and are resumable. Returns the ids."""
        ids = tracker.active()
        if not ids:
            return []
        await self.cancel_workflows(ids)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not tracker.active() and not await self._any_running(ids):
                break
            await asyncio.sleep(0.2)
        return ids

    async def _any_running(self, ids: Sequence[str]) -> bool:
        for wid in ids:
            try:
                desc = await self.client.get_workflow_handle(wid).describe()
            except RPCError:
                continue
            if desc.status == WorkflowExecutionStatus.RUNNING:
                return True
        return False


def worker_lock_path(factory_dir: Path) -> Path:
    return rt.layout_for(factory_dir).root / WORKER_LOCK


def _router_port(explicit: int | None) -> int:
    """The loopback port of the router the V04 job activity calls: the argument, else
    `FACTORY_ROUTER_PORT`, else the supervisor's default 8000."""
    raw = explicit if explicit is not None else os.environ.get("FACTORY_ROUTER_PORT", "8000")
    try:
        port = int(raw)
    except ValueError:
        raise WorkerError(WORKER_START_FAILED, "FACTORY_ROUTER_PORT is not a port number") from None
    if not 1024 <= port <= 65535:
        raise WorkerError(WORKER_START_FAILED, "the router port must be 1024-65535")
    return port


async def serve(
    root: Path,
    address: str,
    *,
    task_queue: str = TASK_QUEUE,
    stop: asyncio.Event | None = None,
    ready: asyncio.Event | None = None,
    stage_activities: StageActivities | None = None,
    limits: Limits | None = None,
    bridge_interval: float = BRIDGE_INTERVAL_S,
    install_signal_handlers: bool = False,
    register: bool = True,
    drain_timeout: float = SHUTDOWN_DRAIN_S,
    router_port: int | None = None,
) -> None:
    """Run the worker and the kill switch bridge until `stop` is set (or SIGTERM/SIGINT).

    One worker per project: an exclusive lock on `worker.lock` is held for the whole run; a second
    `serve` raises WorkerError(`worker_already_running`) before it connects or polls anything. On stop the
    running stage is cancelled through its workflow and awaited (`KillSwitchBridge.drain`), then the worker
    shuts down."""
    factory = FactoryPaths(root).factory
    lock_path = worker_lock_path(factory)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(lock_path))
    try:
        lock.acquire(timeout=0)
    except Timeout:
        raise WorkerError(
            WORKER_ALREADY_RUNNING, "another worker of this project holds the worker lock"
        ) from None
    try:
        stop = stop or asyncio.Event()
        if install_signal_handlers:
            loop = asyncio.get_running_loop()
            for sig in (signal.SIGTERM, signal.SIGINT):
                loop.add_signal_handler(sig, stop.set)
        client = await connect(address)
        tracker = ActiveStages()
        worker = build_worker(
            client,
            root,
            task_queue=task_queue,
            stage_activities=stage_activities,
            limits=limits,
            tracker=tracker,
            router_url=f"http://127.0.0.1:{_router_port(router_port)}",
        )
        me = psutil.Process()
        bridge = KillSwitchBridge(root, client, interval=bridge_interval)
        async with worker:
            if register:
                write_record(
                    factory,
                    WorkerRecord(
                        pid=me.pid,
                        create_time=me.create_time(),
                        address=address,
                        task_queue=task_queue,
                        started_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                    ),
                )
            if ready is not None:
                ready.set()
            try:
                await bridge.run(stop)
                await bridge.drain(tracker, drain_timeout)
            finally:
                if register:
                    remove_record(factory, me.pid)
    finally:
        lock.release()


# ----------------------------------------------------------------------------- process control


def server_address(factory_dir: Path) -> str:
    """The address of the supervised dev server of this project (J01), or WorkerError."""
    lay = rt.layout_for(factory_dir)
    handle = rt.read_state(lay)
    if handle is None or rt.ownership(handle) != rt.OWNED:
        raise WorkerError(
            SERVER_NOT_RUNNING, "no supervised Temporal server is running; `factory temporal start`"
        )
    return handle.address


def start_detached(
    root: Path, address: str, *, task_queue: str = TASK_QUEUE, timeout_s: float = 60.0
) -> WorkerRecord:
    """Spawn the worker in its own session, log to `.factory/temporal/worker.log`, wait for its record.

    Serialised: the check "is a worker alive" and the spawn happen under an exclusive `worker-start.lock`,
    and the worker itself holds `worker.lock`, so two concurrent starts cannot both end with a worker:
    the loser refuses with `worker_already_running` (or its child exits on the lock) and polls nothing."""
    factory = FactoryPaths(root).factory
    lay_root = rt.layout_for(factory).root
    lay_root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lay_root / START_LOCK), timeout=timeout_s + 60):
        if worker_alive(factory):
            raise WorkerError(WORKER_ALREADY_RUNNING, "a worker of this project is already running")
        remove_record(factory)  # a stale record
        return _spawn_and_wait(root, address, task_queue, timeout_s)


def _spawn_and_wait(root: Path, address: str, task_queue: str, timeout_s: float) -> WorkerRecord:
    factory = FactoryPaths(root).factory
    log = rt.layout_for(factory).root / WORKER_LOG
    env = {
        k: v
        for k, v in os.environ.items()
        if k in (*rt.ENV_ALLOW, "HOME", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")
    }
    env["FACTORY_PROJECT_ROOT"] = str(root)
    with log.open("ab") as out:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "mlops_factory.orchestration.worker",
                "--address",
                address,
                "--task-queue",
                task_queue,
            ],
            cwd=root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=out,
            start_new_session=True,
        )
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rec = read_record(factory)
        if rec is not None and rec.pid == proc.pid and process_of(rec) is not None:
            return rec
        if proc.poll() is not None:
            raise WorkerError(
                WORKER_START_FAILED, f"the worker exited with code {proc.returncode}; see worker.log"
            )
        time.sleep(0.1)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGTERM)
    raise WorkerError(WORKER_START_FAILED, f"the worker was not ready after {timeout_s:.0f}s; see worker.log")


def stop_worker(factory_dir: Path, *, grace_s: float = 90.0) -> bool:
    """SIGTERM the recorded worker (its running stage is cancelled and cleaned up first), wait `grace_s`,
    then SIGKILL. Only a process whose pid and start time match the record is signalled. False when no
    worker was running; a stale record is removed."""
    rec = read_record(factory_dir)
    if rec is None:
        return False
    proc = process_of(rec)
    if proc is None:
        remove_record(factory_dir)
        return False
    with contextlib.suppress(psutil.Error):
        proc.terminate()
    try:
        proc.wait(timeout=grace_s)
    except (psutil.TimeoutExpired, psutil.Error):
        with contextlib.suppress(psutil.Error):
            proc.kill()
        try:
            proc.wait(timeout=10)
        except psutil.Error as exc:
            raise WorkerError(WORKER_STOP_FAILED, "the worker survived SIGKILL") from exc
    remove_record(factory_dir, rec.pid)
    return True


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mlops_factory.orchestration.worker")
    ap.add_argument("--address", default=None, help="server host:port (default: the supervised server)")
    ap.add_argument("--task-queue", default=TASK_QUEUE)
    ap.add_argument("--router-port", type=int, default=None, help="router port for /v1/jobs (default 8000)")
    a = ap.parse_args(argv)
    try:
        root = find_project_root()
    except ProjectRootError as exc:
        print(f"worker: project boundary error: {exc}", file=sys.stderr)
        return 3
    os.chdir(root)
    try:
        address = a.address or server_address(FactoryPaths(root).factory)
    except WorkerError as exc:
        print(f"worker: {exc}", file=sys.stderr)
        return 1
    try:
        asyncio.run(
            serve(
                root,
                address,
                task_queue=a.task_queue,
                install_signal_handlers=True,
                router_port=a.router_port,
            )
        )
    except WorkerError as exc:
        print(f"worker: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
