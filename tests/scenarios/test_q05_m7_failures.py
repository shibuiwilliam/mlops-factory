"""Q05-S1 (scenario): fault injection X23-X30 of the M7 foundation, on a REAL local Temporal dev server.

Each fault is injected into real processes (the `temporal` dev server, a pipeline worker, the console), on a
private project under a tmp dir, with a supervised server of its own on free high ports (never 7233/8233,
never the real `.factory`). For every fault the test checks the same four things:

* STATE: the control ledger passes its integrity check and its audit chain verifies, the stage cache is
  readable, nothing claims a success that did not happen;
* NO SECOND TRAINING: the ledger's jobs for the `train` stage (and the workflow result's `training_runs`)
  show that a training ran at most once, whatever was killed or re-delivered;
* RECOVERY: `factory reconcile` (the real CLI, report only) classifies the fault by cause, and `resume` /
  a new attempt (a decision of the controller or a human, never automatic) completes the run from the first
  stage that is not a cache hit;
* HUMAN HAND-OFF: a fault that cannot be recovered by itself stops with a reason code (`owner_dead`,
  `temporal_not_running`, `previous_run_failed`, `corrupt_db`, ...) and leaves what a human needs.

X23 server stopped (before the start, and killed -9 during a stage) / X24 worker killed during a stage /
X25 worker AND the stage's child killed -9 / X26 the response after a finished activity is lost (stage and
ledger mirror) / X27 the same workflow id sent twice (same content, different content) / X28 the Temporal
database or the Optuna study database corrupted or missing / X29 raw data or a huge payload handed to a
workflow / X30 the console given CSRF/Origin violations, a body that names a token and script text.

Process hygiene (a Temporal dev server leaked once from a test): every process the tests start lives under
the test's own tmp dir (its command line or working directory names it); a WATCHDOG process (own session)
kills everything under that dir if the pytest process dies, even by SIGKILL; every finalizer terminates the
workers and the server and then FAILS the test if any process under the tmp dir is left. A missing
`temporal` binary FAILS these tests (never a skip). Nothing here imports xgboost, lightgbm or torch.

Limits (stated, not hidden): one machine (Apple silicon, local dev server, SQLite); the dev server's
persistence is the only one tested; a fault is injected at the process level, not by corrupting packets;
"response lost" is simulated by the worker raising after the work was durably done; the worker-death
heartbeat timeout (60 s) is not waited for (the run is ended by a human decision instead).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import psutil
import pytest
from temporalio.client import Client, WorkflowExecutionStatus, WorkflowHandle
from temporalio.service import RPCError

from mlops_factory.canonical import digest_file
from mlops_factory.contracts.manifests import DataManifest, FileEntry, SourceRef
from mlops_factory.contracts.pipeline_spec import digest_path
from mlops_factory.control.budget import STOP_FLAG, Budget
from mlops_factory.control.ledger import Ledger
from mlops_factory.loops.refusals import ENV_REFUSALS
from mlops_factory.orchestration import activities as act
from mlops_factory.orchestration import runtime as rt
from mlops_factory.orchestration import worker as wk
from mlops_factory.orchestration.ledger import (
    request_for_case,
    workflow_events,
)
from mlops_factory.orchestration.reconcile import (
    CONSISTENT,
    LEDGER_AHEAD,
    WORKER_LOST,
    reconcile_workflows,
)
from mlops_factory.orchestration.stagecache import StageCache, processes_with_token
from mlops_factory.orchestration.workflows import (
    TASK_QUEUE,
    PipelineConflict,
    PipelineRequest,
    PipelineResult,
    start_pipeline,
    workflow_id_of,
)
from mlops_factory.paths import FactoryPaths
from mlops_factory.pipelines.runner import render
from mlops_factory.tracking.env import merge_no_proxy

pytestmark = [pytest.mark.timeout(900)]

ROOT = Path(__file__).resolve().parents[2]
FEATS = ["Type", "Air temperature [K]", "Torque [Nm]"]
STAGES = ["validate", "split", "features", "train", "predict_dev"]
CANARY_SMS = "CANARY-SMS-win-a-free-prize-7f3a9c"

# ----------------------------------------------------------------------------- a worker as a process

# The pipeline worker as the tests start it: its own session, a parent-death watch (it ends itself if the
# test process is gone), and ONE injected behaviour chosen by `Q05_MODE`:
#   real        the stock stage activity;
#   gate        the `train` stage waits (heartbeating) until the file `Q05_GATE` exists, then trains for real;
#   sleep       the `train` stage's child only sleeps (a long stage to kill);
#   lost_stage  the stage activity finishes the work durably and then fails once (its result is lost);
#   lost_mirror the ledger mirror writes the fact and then fails on its first delivery (`Q05_LOSE`: the
#               event, e.g. `stage:train` or `finished`); the retry is a second delivery of the same fact.
WORKER_SCRIPT = r"""
import asyncio
import os
import sys
import threading
import time
from pathlib import Path

_parent = os.getppid()


def _watch():
    while True:
        if os.getppid() != _parent:
            os._exit(3)
        time.sleep(0.5)


threading.Thread(target=_watch, daemon=True).start()

from temporalio import activity
from temporalio.exceptions import ApplicationError

from mlops_factory.control.executor import Limits, Operation
from mlops_factory.orchestration import activities as act
from mlops_factory.orchestration import ledger as led
from mlops_factory.orchestration import worker as wk
from mlops_factory.orchestration.payloads import StageHeartbeat, StageRequest, StageResult
from mlops_factory.orchestration.workflows import OutcomeRecord, RECORD_OUTCOME

MODE = os.environ.get("Q05_MODE", "real")
GATE = Path(os.environ.get("Q05_GATE", "/nonexistent-gate"))
FLAG = Path(os.environ.get("Q05_FLAG", "/nonexistent-flag"))
LOG = Path(os.environ.get("Q05_LOG", "/dev/null"))
LOSE = os.environ.get("Q05_LOSE", "")
FAST = Limits(wall_seconds=300, grace_seconds=1.0, poll_seconds=0.1)
SLEEP = act.ChildOverride(
    Operation("mlops_factory.testing.procs", frozenset({"seconds", "mib"}), needs_heartbeat=True),
    {"positional": ["sleep"], "args": {"seconds": int(os.environ.get("Q05_SLEEP_S", "300"))}},
)


class Staged(act.StageActivities):
    @activity.defn(name=act.RUN_STAGE_ACTIVITY)
    async def run_stage(self, req: StageRequest) -> StageResult:
        if MODE == "gate" and req.stage == "train":
            while not GATE.exists():
                activity.heartbeat(StageHeartbeat(stage=req.stage, elapsed_seconds=0))
                await asyncio.sleep(0.3)
        self.child = SLEEP if (MODE == "sleep" and req.stage == "train") else None
        result = await super().run_stage(req)
        if MODE == "lost_stage" and req.stage == "train" and not FLAG.exists():
            FLAG.write_text("lost")
            raise ApplicationError("[internal_error] result lost", type="StageFailure", non_retryable=True)
        return result


class Lossy(wk.PipelineActivities):
    @activity.defn(name=RECORD_OUTCOME)
    async def record_outcome(self, rec: OutcomeRecord) -> bool:
        info = activity.info()
        name = rec.event if rec.stage is None else f"{rec.event}:{rec.stage}"
        with LOG.open("a") as fh:
            fh.write(f"{name} attempt={info.attempt} activity={info.activity_id}\n")
        wrote = await super().record_outcome(rec)
        if MODE == "lost_mirror" and name == LOSE and info.attempt == 1:
            raise RuntimeError("the answer was lost")
        return wrote


def make(root):
    return Staged(Path(root), limits=FAST, heartbeat_seconds=0.5)


if __name__ == "__main__":
    root, address, queue = sys.argv[1:4]
    wk.PipelineActivities = Lossy
    asyncio.run(
        wk.serve(
            Path(root), address, task_queue=queue, stage_activities=make(root), install_signal_handlers=True
        )
    )
"""

# Kills everything under `needle` when the process `parent` (pid + start time) is gone, however it died.
WATCHDOG = r"""
import os
import sys
import time

import psutil

parent, created, needle = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
me = os.getpid()
while True:
    try:
        if abs(psutil.Process(parent).create_time() - created) > 0.05:
            break
    except psutil.NoSuchProcess:
        break
    time.sleep(0.5)
for _ in range(3):
    for p in psutil.process_iter():
        if p.pid == me:
            continue
        try:
            if needle in " ".join(p.cmdline()) or p.cwd().startswith(needle):
                p.kill()
        except Exception:
            pass
    time.sleep(0.3)
"""


def free_ports(n: int) -> list[int]:
    socks: list[socket.socket] = []
    ports: list[int] = []
    try:
        while len(ports) < n:
            s = socket.socket()
            s.bind(("127.0.0.1", 0))
            p = s.getsockname()[1]
            if p in rt.TEMPORAL_DEFAULT_PORTS:
                s.close()
                continue
            socks.append(s)
            ports.append(p)
    finally:
        for s in socks:
            s.close()
    return ports


def processes_under(base: Path, *, ignore: set[int] | None = None) -> list[psutil.Process]:
    """Live processes whose command line names `base` or whose working directory is inside it."""
    needle = str(base)
    me = os.getpid()
    found: list[psutil.Process] = []
    for p in psutil.process_iter():
        if p.pid == me or (ignore and p.pid in ignore):
            continue
        try:
            if p.status() == psutil.STATUS_ZOMBIE:
                continue
            if needle in " ".join(p.cmdline()) or p.cwd().startswith(needle):
                found.append(p)
        except (psutil.Error, OSError):
            continue
    return found


def kill_all(procs: list[psutil.Process]) -> None:
    for p in procs:
        with contextlib.suppress(psutil.Error):
            p.kill()
    psutil.wait_procs(procs, timeout=10)


def temporal_binary_or_fail() -> None:
    """A missing, too old or unusable `temporal` FAILS (never a skip). `temporal --version` has a 20 s limit
    in the runtime; on a machine loaded far beyond normal it can time out for the first (cold) start of the
    binary, which says nothing about the binary: that one reason code (`temporal_version_unreadable`) is
    retried a few times, every other reason fails at once."""
    last: rt.TemporalRuntimeError | None = None
    for _ in range(6):
        try:
            rt.resolve_binary(rt.layout_for(ROOT / ".factory").tools)
            return
        except rt.TemporalRuntimeError as exc:
            last = exc
            if exc.code != rt.VERSION_UNREADABLE:
                break
            time.sleep(5)
    pytest.fail(f"Q05 needs the `temporal` CLI (Homebrew) on PATH: {last}", pytrace=False)


# ----------------------------------------------------------------------------- the world of one test


def _anomaly_frame() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "fixtures/anomaly/clean.csv")
    df.insert(0, "row_id", df["UDI"].astype(str))
    return df


def _split_files(root: Path, df: pd.DataFrame) -> None:
    paths = FactoryPaths(root).ensure()
    d = paths.data / "splits" / "fixture"
    d.mkdir(parents=True, exist_ok=True)
    entries = []
    for name, part in (("train", df.iloc[:200]), ("dev", df.iloc[200:])):
        f = d / f"{name}.parquet"
        part.to_parquet(f, index=False)
        entries.append(
            FileEntry(
                path=f.relative_to(paths.factory).as_posix(), digest=digest_file(f), bytes=f.stat().st_size
            )
        )
    man = DataManifest(
        schema_version="factory.manifest.data/v1",
        asset_id="fixture-split",
        kind="split",
        source=SourceRef(url="fixture://anomaly", license="synthetic", publisher="test"),
        files=entries,
        created_at="2026-11-14T00:00:00Z",
    )  # type: ignore[arg-type]
    (paths.data / "manifests").mkdir(parents=True, exist_ok=True)
    (paths.data / "manifests" / "fixture-split.manifest.json").write_text(man.model_dump_json(indent=1))


def make_project(base: Path) -> Path:
    """A private project with the tiny `fixture` anomaly pipeline (five real stages, a few seconds)."""
    root = base / "proj"
    root.mkdir(parents=True)
    for rel in (
        "pyproject.toml",
        "uv.lock",
        "src/mlops_factory/pipelines/stage.py",
        "src/mlops_factory/data/validate.py",
    ):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, root / rel)
    shutil.copytree(ROOT / "contracts", root / "contracts")
    _split_files(root, _anomaly_frame())
    render(
        root,
        "fixture",
        {"assets": ["fixture-split"], "features": FEATS, "train": {"scale": 1.0}, "device": "cpu"},
        contract_case="anomaly_demo",
    )
    with Ledger(FactoryPaths(root).control_db) as led:
        Budget(led).set_limits("profile:lite", {"wall_seconds": 1800}, source="test")
    return root


@dataclass
class World:
    base: Path
    root: Path
    paths: FactoryPaths
    queue: str
    handle: rt.ServerHandle | None = None
    workers: list[subprocess.Popen[bytes]] = field(default_factory=list)
    script: Path | None = None

    @property
    def factory(self) -> Path:
        return self.paths.factory

    @property
    def address(self) -> str:
        assert self.handle is not None
        return self.handle.address

    # ---- the server
    def start_server(self) -> rt.ServerHandle:
        ports = (
            (self.handle.grpc_port, self.handle.ui_port) if self.handle is not None else tuple(free_ports(2))
        )
        for attempt in range(4):  # (a cold `temporal --version` can time out on an overloaded machine)
            try:
                self.handle = rt.start_server(
                    self.factory, grpc_port=ports[0], ui_port=ports[1], ready_timeout_s=180
                )
                return self.handle
            except rt.TemporalRuntimeError as exc:
                if exc.code != rt.VERSION_UNREADABLE or attempt == 3:
                    raise
                time.sleep(5)
        raise AssertionError("unreachable")

    def kill_server(self) -> int:
        """SIGKILL the recorded server (it is ours: checked) and wait until it is gone."""
        assert self.handle is not None and rt.is_owned(self.handle)
        pid = self.handle.pid
        os.kill(pid, signal.SIGKILL)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and psutil.pid_exists(pid):
            with contextlib.suppress(psutil.Error):
                if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                    break
            time.sleep(0.05)
        assert not rt.endpoint_serving(self.handle.binary, self.handle.address, self.handle.home, timeout=3)
        return pid

    # ---- workers
    def spawn_worker(self, mode: str = "real", **extra: str) -> subprocess.Popen[bytes]:
        if self.script is None:
            self.script = self.base / "q05_worker.py"
            self.script.write_text(WORKER_SCRIPT)
        env = {
            **os.environ,
            "FACTORY_PROJECT_ROOT": str(self.root),
            "Q05_MODE": mode,
            "Q05_GATE": str(self.base / "gate"),
            "Q05_FLAG": str(self.base / "flag"),
            "Q05_LOG": str(self.base / "mirror.log"),
            **extra,
        }
        proc = subprocess.Popen(
            [sys.executable, str(self.script), str(self.root), self.address, self.queue],
            cwd=self.root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=(self.base / f"worker-{len(self.workers)}.log").open("wb"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self.workers.append(proc)
        self.wait_worker(proc)
        return proc

    def wait_worker(self, proc: subprocess.Popen[bytes], timeout: float = 180.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            rec = wk.read_record(self.factory)
            if rec is not None and rec.pid == proc.pid and wk.worker_alive(self.factory):
                return
            assert proc.poll() is None, f"the worker exited early ({proc.returncode})"
            time.sleep(0.1)
        raise AssertionError("the worker did not register in time")

    def open_gate(self) -> None:
        (self.base / "gate").write_text("open")

    def mirror_log(self) -> list[str]:
        f = self.base / "mirror.log"
        return f.read_text().splitlines() if f.exists() else []

    # ---- the real CLI
    def cli(self, *args: str, timeout: float = 300.0) -> subprocess.CompletedProcess[str]:
        env = {**os.environ, "FACTORY_PROJECT_ROOT": str(self.root)}
        return subprocess.run(
            [sys.executable, "-m", "mlops_factory.cli.main", *args],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    # ---- ledger facts
    def jobs(self) -> list[Any]:
        with Ledger(self.paths.control_db) as led:
            return list(led.jobs())

    def stage_jobs(self, stage: str) -> list[Any]:
        """Ledger jobs of one stage, from the idempotency key `case:stage:key:attempt`."""
        return [j for j in self.jobs() if j.idempotency_key.split(":")[1] == stage]

    def request(self, **kw: Any) -> PipelineRequest:
        return request_for_case(self.root, "fixture", budget_scopes=["profile:lite"], **kw)


def _reap_jobs(root: Path) -> None:
    with contextlib.suppress(Exception), Ledger(FactoryPaths(root).control_db) as led:
        tokens = [j.job_token for j in led.jobs() if j.job_token]
        for token in tokens:
            act.reap_token_processes(token, 1.0)


def start_watchdog(base: Path) -> subprocess.Popen[bytes]:
    me = psutil.Process()
    return subprocess.Popen(
        [sys.executable, "-I", "-c", WATCHDOG, str(me.pid), str(me.create_time()), str(base)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def finish_watchdog(base: Path, watchdog: subprocess.Popen[bytes]) -> None:
    """The last step of a finalizer: the watchdog is stopped, then any process under `base` FAILS the test."""
    watchdog.kill()
    watchdog.wait(10)
    left = processes_under(base)
    names = [" ".join(p.cmdline())[:100] for p in left if _alive(p)]
    kill_all(left)
    assert not names, f"the test left processes under its tmp dir: {names}"


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    temporal_binary_or_fail()
    monkeypatch.setenv("no_proxy", merge_no_proxy(None))
    monkeypatch.setenv("NO_PROXY", merge_no_proxy(None))
    base = tmp_path.resolve()
    watchdog = start_watchdog(base)
    root = make_project(base)
    w = World(base, root, FactoryPaths(root), queue=TASK_QUEUE)
    try:
        yield w
    finally:
        for proc in w.workers:  # a worker still alive is stopped gracefully, then hard
            if proc.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(15)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(15)
        _reap_jobs(root)
        with contextlib.suppress(Exception):
            rt.stop_server(w.factory, grace_s=5)
        with contextlib.suppress(Exception):
            wk.stop_worker(w.factory, grace_s=5)
        finish_watchdog(base, watchdog)


def _alive(p: psutil.Process) -> bool:
    try:
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


# ----------------------------------------------------------------------------- shared assertions


async def until(pred: Callable[[], bool], timeout: float = 180.0, what: str = "the condition") -> None:
    end = time.monotonic() + timeout
    while not pred():
        if time.monotonic() > end:
            raise AssertionError(f"{what} was not reached in {timeout:.0f}s")
        await asyncio.sleep(0.1)


def handle_of(client: Client, workflow_id: str) -> WorkflowHandle[Any, PipelineResult]:
    return client.get_workflow_handle(workflow_id, result_type=PipelineResult)


def train_running(w: World) -> list[Any]:
    return [j for j in w.jobs() if j.state == "running" and j.payload.get("positional") == ["sleep"]]


def assert_state_sound(w: World) -> None:
    """STATE: the ledger is not corrupted (integrity check, audit chain) and its jobs are well formed."""
    conn = sqlite3.connect(f"file:{w.paths.control_db}?mode=ro", uri=True)
    try:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        conn.close()
    with Ledger(w.paths.control_db) as led:
        assert led.verify_chain() == []
        for job in led.jobs():  # every job is in a state of the job state machine
            assert job.state in {"planned", "reserved", "running", "succeeded", "failed", "cancelled", "lost"}
    cache = StageCache(w.root, "fixture")
    for stage in STAGES:
        cache.read(stage)  # a readable record or None; never an exception


def assert_one_training_at_most(w: World, *, expected: int | None = None) -> None:
    """NO SECOND TRAINING: at most one `train` job ever SUCCEEDED, and (when given) the exact job count."""
    train = w.stage_jobs("train")
    assert sum(1 for j in train if j.state == "succeeded") <= 1, [j.state for j in train]
    if expected is not None:
        assert len(train) == expected, [(j.idempotency_key, j.state) for j in train]


def reconcile_cli(w: World) -> subprocess.CompletedProcess[str]:
    """`factory reconcile` (the real CLI): the controller's reconcile plus the report-only workflow check."""
    out = w.cli("reconcile")
    assert out.returncode == 0, out.stdout + out.stderr
    assert "Traceback" not in out.stdout + out.stderr
    return out


def temporal_reconcile_cli(w: World) -> tuple[int, dict[str, Any]]:
    out = w.cli("temporal", "reconcile")
    assert "Traceback" not in out.stdout + out.stderr
    return out.returncode, json.loads(out.stdout) if out.stdout.strip().startswith("{") else {}


# ============================================================================= X24


def test_x24_worker_killed_during_a_stage_is_classified_never_restarted_and_a_human_resolves_it(
    world: World,
) -> None:
    """X24: SIGKILL of the worker while `train` runs. Temporal does not retry the stage; reconcile says
    `worker_lost` with the orphan; a replacement worker does not train again (the marker is `owner_dead`:
    the run returns to a human with that reason code); after the orphan is gone and the human clears the
    marker (audited), the same request completes from the first stage that is not a hit."""
    w = world
    w.start_server()
    worker = w.spawn_worker("sleep", Q05_SLEEP_S="14")

    async def scenario() -> None:
        client = await wk.connect(w.address)
        request = w.request()
        started = await start_pipeline(client, request, task_queue=w.queue)
        await until(lambda: bool(train_running(w)), what="the train stage running")
        job = train_running(w)[0]
        token = job.job_token
        assert token and processes_with_token(token)
        before = len(w.jobs())

        os.kill(worker.pid, signal.SIGKILL)
        worker.wait(timeout=60)
        await until(lambda: not wk.worker_alive(w.factory), 60, "the dead worker being noticed")
        await asyncio.sleep(3.0)  # time for anything that would (wrongly) restart the stage

        desc = await client.get_workflow_handle(started.workflow_id).describe()
        assert desc.status == WorkflowExecutionStatus.RUNNING  # Temporal neither ended nor retried it
        report = await reconcile_workflows(w.root, client)
        mine = [f for f in report.findings if f.subject_id == started.workflow_id]
        assert [f.kind for f in mine] == [WORKER_LOST]
        assert "worker_not_alive" in mine[0].causes and "orphan_subprocess" in mine[0].causes
        # the real CLI says the same, report only (a controller reconcile + the workflow comparison)
        text = (await asyncio.to_thread(reconcile_cli, w)).stdout
        print("RECONCILE_OUT", text, [(j.state, j.failure_class) for j in w.stage_jobs("train")])
        assert f"{job.job_id}: adopted" in text and f"{job.job_id}: lost" in text
        assert WORKER_LOST in text and started.workflow_id in text and "report only" in text
        assert len(w.jobs()) == before and len(w.stage_jobs("train")) == 1  # nothing started
        assert_state_sound(w)

        # a replacement worker does not run the stage again: the run is ended by a HUMAN decision
        # (terminate), and a retry is refused with a reason code until the owner_dead marker is cleared
        await client.get_workflow_handle(started.workflow_id).terminate(reason="q05 human decision")
        assert StageCache(w.root, "fixture").marker_status("train").state == "owner_dead"
        w.spawn_worker("real")
        refused = w.cli("temporal", "run", "fixture", "--scope", "profile:lite", "--timeout", "60")
        assert refused.returncode == 1 and json.loads(refused.stdout)["reason"] == "previous_run_failed"
        assert len(w.stage_jobs("train")) == 1  # still the one lost job
        again = await start_pipeline(client, request, task_queue=w.queue, retry_failed=True)
        assert again.disposition == "resumed" and again.attempt == 2
        second = await asyncio.wait_for(handle_of(client, again.workflow_id).result(), 120)
        assert second.state == "failed" and second.stage_results["train"].reason == "owner_dead"
        assert [second.stages[s] for s in STAGES[:3]] == ["hit", "hit", "hit"]
        assert second.training_runs == 0 and len(w.stage_jobs("train")) == 1

        # the human classifies it: the orphan is stopped, the marker cleared (audited) ...
        act.reap_token_processes(token, 2.0)
        assert not processes_with_token(token)
        assert StageCache(w.root, "fixture").clear_marker("train", "q05_orphan_stopped") is True
        third = await start_pipeline(client, request, task_queue=w.queue, retry_failed=True)
        done = await asyncio.wait_for(handle_of(client, third.workflow_id).result(), 120)
        assert done.state == "succeeded" and [done.stages[s] for s in STAGES] == [
            "hit",
            "hit",
            "hit",
            "ran",
            "ran",
        ]
        assert done.training_runs == 1

    asyncio.run(scenario())
    train = w.stage_jobs("train")
    assert [j.state for j in train] == ["lost", "succeeded"]  # (oldest first) the orphaned one, the new one
    assert_one_training_at_most(w, expected=2)
    # the recorded transition of the orphan: `factory reconcile` adopted it (the CLI line), supervised it to
    # its end and wrote running -> lost, by the controller's actor (no result was verified)
    with Ledger(w.paths.control_db) as led:
        rows = led.conn.execute(
            "SELECT from_state, to_state, actor, detail_json FROM events WHERE entity='job' AND entity_id=?"
            " ORDER BY seq",
            (train[0].job_id,),
        ).fetchall()
    moves = [(r["from_state"], r["to_state"]) for r in rows if r["to_state"]]
    assert moves[-1] == ("running", "lost"), moves
    last = rows[-1]
    assert last["actor"] == "cli" and "not re-run automatically" in json.loads(last["detail_json"])["reason"]
    assert [j.state for j in train if j.state == "lost"] == ["lost"] and train[0].failure_class == "lost"
    assert_state_sound(w)


# ============================================================================= X25


def test_x25_kill_nine_of_the_worker_and_the_stage_child_is_lost_and_resumes_without_rerunning_hits(
    world: World,
) -> None:
    """X25: SIGKILL of the worker AND of every process of the running stage (its child tree). `factory
    reconcile` finds no process and marks the job `lost`; the budget hold of a lost job is KEPT (its usage is
    unknown: W04) until the human who classified the loss releases it; the stage cache still says
    `owner_dead` (a human clears it, audited); the resumed run does not run validate, split or features
    again and trains exactly once more.

    Stale half-written files: the SIGKILLed stage cannot isolate its outputs, so they are NOT quarantined
    (asserted). What the next run does with them is measured, not assumed: a stale file named like the
    stage's own temporary file is consumed by its atomic rename; a FOREIGN stale file stays in the model
    directory and therefore becomes part of the recorded directory digest (finding F8, report only)."""
    w = world
    w.start_server()
    worker = w.spawn_worker("sleep")
    # two stale half-written files in the model directory: one named like the stage's own temporary file,
    # one foreign (what a crashed earlier attempt of other code could leave)
    partial = w.paths.work / "fixture/model/model.json.partial"
    foreign = w.paths.work / "fixture/model/leftover.q05.partial"
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.write_text("half-written")
    foreign.write_text("half-written, foreign")

    async def scenario() -> None:
        client = await wk.connect(w.address)
        request = w.request()
        started = await start_pipeline(client, request, task_queue=w.queue)
        await until(lambda: bool(train_running(w)), what="the train stage running")
        job = train_running(w)[0]
        token = job.job_token
        assert token and job.reservation_id
        hits_before = {s: len(w.stage_jobs(s)) for s in STAGES[:3]}

        # the whole tree: the child (and its group) carrying the job token, then the worker
        children = processes_with_token(token)
        assert children
        for p in children:
            with contextlib.suppress(psutil.Error):
                p.kill()
        os.kill(worker.pid, signal.SIGKILL)
        worker.wait(timeout=60)
        await until(lambda: not processes_with_token(token), 60, "the child tree being gone")
        await until(lambda: not wk.worker_alive(w.factory), 60, "the dead worker being noticed")
        with Ledger(w.paths.control_db) as led:
            assert Budget(led).state(job.reservation_id) == "reserved"  # nothing settled it yet

        text = (await asyncio.to_thread(reconcile_cli, w)).stdout
        # (the controller's reconcile, then the report-only workflow comparison)
        assert f"{job.job_id}: lost" in text
        lost = next(j for j in w.stage_jobs("train") if j.job_id == job.job_id)
        assert lost.state == "lost" and lost.failure_class == "lost"
        # a lost job's usage is UNKNOWN: its hold is kept (never silently released, never charged as zero);
        # the human who classified the loss releases it with a reason (audited)
        with Ledger(w.paths.control_db) as led:
            assert Budget(led).state(job.reservation_id) == "reserved"
            Budget(led).release(job.reservation_id, actor="operator", reason="q05 lost job classified")
            assert Budget(led).state(job.reservation_id) == "released"
        assert WORKER_LOST in text and started.workflow_id in text
        assert_state_sound(w)
        assert partial.exists() and foreign.exists()  # the SIGKILLed stage could not isolate them ...
        assert not list(w.paths.quarantine.glob("**/*.partial"))  # ... and nothing quarantined them

        # the run is ended by a human decision; the marker is the stage cache's, and only a human clears it
        await client.get_workflow_handle(started.workflow_id).terminate(reason="q05 human decision")
        marker = StageCache(w.root, "fixture").marker_status("train")
        assert marker.state == "owner_dead"
        assert StageCache(w.root, "fixture").clear_marker("train", "q05_child_tree_killed") is True
        w.spawn_worker("real")
        again = await start_pipeline(client, request, task_queue=w.queue, retry_failed=True)
        assert again.disposition == "resumed" and again.attempt == 2
        done = await asyncio.wait_for(handle_of(client, again.workflow_id).result(), 120)
        assert done.state == "succeeded"
        assert [done.stages[s] for s in STAGES] == ["hit", "hit", "hit", "ran", "ran"]
        assert done.cache_hits == 3 and done.training_runs == 1
        record = StageCache(w.root, "fixture").read("train")
        assert record is not None and record.outputs  # a recorded, digest-checked output set ...
        model_rel = next(o.path for o in record.outputs if o.path.endswith("model"))
        model_dir = w.root / model_rel
        assert not partial.exists()  # a stale file of the stage's own tmp name was consumed by its rename
        assert (model_dir / "model.json").is_file()
        assert foreign.exists()  # a foreign stale file is neither removed nor quarantined by the next run
        assert not list(w.paths.quarantine.glob("**/leftover.q05.partial"))
        recorded = {o.path: o.digest for o in record.outputs}[model_rel]
        with_it = digest_path(w.root, model_rel)
        hidden = foreign.with_name("leftover.hidden")
        foreign.rename(hidden)
        try:
            without_it = digest_path(w.root, model_rel)
        finally:
            hidden.rename(foreign)
        assert with_it == recorded  # the recorded (verified) digest covers the foreign stale file ...
        assert without_it != recorded  # ... so the digest is not that of the stage's own output alone
        for stage, n in hits_before.items():  # the finished stages ran once, in the first run only
            assert len(w.stage_jobs(stage)) == n == 1

    asyncio.run(scenario())
    train = w.stage_jobs("train")
    assert sorted(j.state for j in train) == ["lost", "succeeded"]
    assert_one_training_at_most(w, expected=2)
    assert_state_sound(w)


# ============================================================================= X23


def test_x23_server_stopped_before_the_start_is_refused_with_a_reason_and_a_restart_recovers(
    world: World,
) -> None:
    """X23 (before the start): the supervised Temporal server is stopped. `temporal run` is refused with the
    reason `temporal_not_running` (never a hang, never a success), `factory reconcile` says the workflows
    were NOT checked (it does not call them consistent), a client cannot connect within the bound, and the
    ledger holds no job and no pipeline event. After a restart on the same database the run completes."""
    w = world
    first = w.start_server()
    assert rt.layout_for(w.factory).db.exists()
    assert rt.stop_server(w.factory, grace_s=10) is True

    out = w.cli("temporal", "run", "fixture", "--scope", "profile:lite", "--timeout", "30")
    assert out.returncode == 1 and "Traceback" not in out.stdout + out.stderr
    refusal = json.loads(out.stdout)
    assert refusal["ok"] is False and refusal["reason"] == wk.SERVER_NOT_RUNNING
    code, _ = temporal_reconcile_cli(w)
    assert code == 1  # refused (no server), not "no discrepancy"
    text = reconcile_cli(w).stdout  # the controller part works; the workflow part says what it did not do
    assert "not checked" in text and "consistent=" not in text
    with pytest.raises(
        (RuntimeError, OSError, RPCError)
    ):  # nothing answers: an explicit error within the bound
        asyncio.run(asyncio.wait_for(wk.connect(first.address), 30))

    with Ledger(w.paths.control_db) as led:
        assert list(led.jobs()) == [] and workflow_events(led) == []
    assert_state_sound(w)
    assert processes_under(w.root, ignore={os.getpid()}) == []  # no worker, no stage, no server

    # recovery: the same database, the same ports; a worker; the same request runs once
    again = w.start_server()
    assert (again.grpc_port, again.ui_port) == (first.grpc_port, first.ui_port)
    w.spawn_worker("real")
    run = w.cli("temporal", "run", "fixture", "--scope", "profile:lite", "--timeout", "240", timeout=300)
    assert run.returncode == 0, run.stdout + run.stderr
    doc = json.loads(run.stdout)
    assert (
        doc["state"] == "succeeded"
        and doc["training_runs"] == 1
        and doc["stages"] == dict.fromkeys(STAGES, "ran")
    )
    assert_one_training_at_most(w, expected=1)
    code, report = temporal_reconcile_cli(w)
    assert code == 0 and report["ok"] is True
    assert_state_sound(w)


async def wait_train_stage_waiting_at_the_gate(client: Client, w: World, wid: str) -> None:
    """Wait on OBSERVABLE facts until the run is in the state this scenario injects the fault into: every
    earlier stage's outcome is mirrored into the ledger (so its activity completion reached the server),
    and the `train` stage activity has been picked up by the worker (Temporal shows it as a started pending
    activity) and is waiting at the gate. Only then is nothing in flight but the worker's heartbeats.
    (Waiting for the stage JOB to finish in the ledger is not enough: the worker may still be delivering
    that activity's completion, and a server killed in that window loses it, see the second test.)"""

    def mirrored() -> bool:
        with Ledger(w.paths.control_db) as led:
            return sum(1 for e in workflow_events(led, wid) if e["kind"] == "stage_recorded") >= 3

    await until(mirrored, 120, "validate, split and features mirrored into the ledger")
    handle = client.get_workflow_handle(wid)
    end = time.monotonic() + 120
    while True:
        desc = await handle.describe()
        started = [
            p
            for p in desc.raw_description.pending_activities
            if p.activity_type.name == act.RUN_STAGE_ACTIVITY and p.HasField("last_started_time")
        ]
        if started:
            break
        assert time.monotonic() < end, "the train stage activity was never started by the worker"
        await asyncio.sleep(0.2)
    assert w.stage_jobs("train") == []  # waiting at the gate: no training yet


def test_x23_server_killed_during_a_stage_the_run_finishes_after_the_restart_with_one_training(
    world: World,
) -> None:
    """X23 (during a run): SIGKILL of the server while the train stage waits in the worker (nothing else in
    flight: see `wait_train_stage_waiting_at_the_gate`). While it is down: a start is an explicit error,
    `factory reconcile` does not claim consistency, nothing trains and the ledger is intact. After the
    restart on the same database the workflow (its history survived) and the worker (reconnected by itself)
    finish: ONE training, a succeeded run, a consistent reconcile.

    History: a first version waited only for the `features` JOB to be `succeeded` in the ledger and failed
    once under load: the server was killed while the worker was still delivering the features activity's
    completion, the worker's client gave up after its bounded retries, and the run ended
    `failed/worker_lost` a minute later (the genuine behaviour is the second test)."""
    w = world
    w.start_server()
    w.spawn_worker("gate")

    async def scenario() -> None:
        client = await wk.connect(w.address)
        request = w.request()
        started = await start_pipeline(client, request, task_queue=w.queue)
        await wait_train_stage_waiting_at_the_gate(client, w, started.workflow_id)

        down_since = time.monotonic()
        w.kill_server()
        # down: an explicit error, no claim of consistency, no training, an intact ledger
        with pytest.raises((RuntimeError, OSError, RPCError, TimeoutError)):
            await asyncio.wait_for(start_pipeline(client, request, task_queue=w.queue), 10)
        text = (await asyncio.to_thread(reconcile_cli, w)).stdout
        assert "not checked" in text and "consistent=" not in text
        assert w.stage_jobs("train") == []
        assert_state_sound(w)

        restarted = w.start_server()  # a stale record (kill -9) is replaced; the database is the same
        outage = time.monotonic() - down_since
        # the scenario is "a short outage" (the activity's heartbeat timeout is 60 s): say so, not a mystery
        assert outage < 40, f"the outage lasted {outage:.0f}s, longer than this scenario allows"
        assert restarted.recovered_from_pid is not None
        client = await wk.connect(w.address)
        desc = await client.get_workflow_handle(started.workflow_id).describe()
        assert desc.status == WorkflowExecutionStatus.RUNNING  # the history survived the kill
        w.open_gate()
        result = await asyncio.wait_for(handle_of(client, started.workflow_id).result(), 200)
        assert result.state == "succeeded" and result.reason == "completed", (result.state, result.reason)
        assert result.stages == dict.fromkeys(STAGES, "ran") and result.training_runs == 1
        report = await reconcile_workflows(w.root, client)
        assert [f.kind for f in report.findings if f.subject_id == started.workflow_id] == [CONSISTENT]

    asyncio.run(scenario())
    assert_one_training_at_most(w, expected=1)
    with Ledger(w.paths.control_db) as led:
        kinds = [e["kind"] for e in workflow_events(led)]
    assert kinds == ["workflow_started", *["stage_recorded"] * 5, "workflow_finished"]  # recorded once each
    assert_state_sound(w)


def test_x23_an_outage_that_outlasts_the_workers_retries_loses_the_completion_and_the_run_resumes(
    world: World,
) -> None:
    """X23 (the other outcome, which is genuine behaviour and is asserted as such): the server is killed
    while the train stage waits, the gate opens and the training FINISHES while the server is still down,
    and the server stays down until the worker's client has given up delivering the activity's completion
    (observed in the worker's log, not guessed). The stage activity is never retried (`maximum_attempts=1`),
    so the workflow cannot learn the result: after the server is back it stays RUNNING until the heartbeat
    timeout and ends typed `failed/worker_lost`; `reconcile` says `worker_lost`. Nothing trains twice: the
    ledger holds ONE succeeded training and the stage cache a record, so the resume (a new attempt, which a
    `worker_lost` end allows without `retry_failed`) finds `train` a cache hit."""
    w = world
    w.start_server()
    w.spawn_worker("gate")

    async def scenario() -> None:
        client = await wk.connect(w.address)
        request = w.request()
        started = await start_pipeline(client, request, task_queue=w.queue)
        await wait_train_stage_waiting_at_the_gate(client, w, started.workflow_id)

        w.kill_server()
        w.open_gate()  # the training runs to its end with the server down
        await until(
            lambda: any(j.state == "succeeded" for j in w.stage_jobs("train")), 120, "the training finishing"
        )
        log = w.base / "worker-0.log"
        await until(
            lambda: "Network error while completing activity" in log.read_text(errors="replace"),
            180,
            "the worker's client giving up on delivering the completion",
        )
        assert [j.state for j in w.stage_jobs("train")] == ["succeeded"]

        w.start_server()
        client = await wk.connect(w.address)
        desc = await client.get_workflow_handle(started.workflow_id).describe()
        assert desc.status == WorkflowExecutionStatus.RUNNING  # the server does not know the stage ended
        lost = await asyncio.wait_for(handle_of(client, started.workflow_id).result(), 240)
        assert (lost.state, lost.reason) == ("failed", "worker_lost")  # typed: not success, not a crash
        assert lost.failed_stage == "train" and lost.stages["train"] == "failed"
        report = await reconcile_workflows(w.root, client)
        mine = [f for f in report.findings if f.subject_id == started.workflow_id]
        assert [f.kind for f in mine] == [WORKER_LOST]
        assert mine[0].causes == ("heartbeat_timeout_after_worker_loss",)
        assert_one_training_at_most(w, expected=1)  # the lost completion did not start a second training

        resumed = await start_pipeline(client, request, task_queue=w.queue)  # no `retry_failed` needed
        assert resumed.disposition == "resumed" and resumed.attempt == 2
        done = await asyncio.wait_for(handle_of(client, resumed.workflow_id).result(), 200)
        assert done.state == "succeeded"
        assert [done.stages[s] for s in STAGES] == ["hit", "hit", "hit", "hit", "ran"]
        assert done.training_runs == 0 and done.cache_hits == 4

    asyncio.run(scenario())
    assert_one_training_at_most(w, expected=1)
    assert_state_sound(w)


# ============================================================================= X26


def test_x26_a_stage_result_lost_after_the_training_is_not_a_second_training(world: World) -> None:
    """X26 (stage): the stage activity finished its work (the training is durable: ledger job, stage cache
    record) and its result never arrives (here the worker raises once). The run ends typed as failed, not as
    success; `reconcile` is report only; a new attempt (a controller decision) finds `train` a CACHE HIT:
    one training in the ledger, none in the second run."""
    w = world
    w.start_server()
    w.spawn_worker("lost_stage")

    async def scenario() -> None:
        client = await wk.connect(w.address)
        request = w.request()
        started = await start_pipeline(client, request, task_queue=w.queue)
        first = await asyncio.wait_for(handle_of(client, started.workflow_id).result(), 150)
        assert first.state == "failed" and first.state != "succeeded"
        assert first.failed_stage == "train" and first.stages["train"] == "failed"
        assert first.training_runs == 0  # the result that would have said `trained` never arrived
        assert (w.base / "flag").exists()  # the loss was injected
        # but the work is durable and recorded where the workflow cannot lose it
        train = w.stage_jobs("train")
        assert len(train) == 1 and train[0].state == "succeeded"
        record = StageCache(w.root, "fixture").read("train")
        assert record is not None and StageCache(w.root, "fixture").marker("train") is None
        assert_state_sound(w)
        text = reconcile_cli(w).stdout
        assert "report only" in text and "worker_lost=0" in text and "consistent=1" in text

        refused = await start_pipeline(client, request, task_queue=w.queue)  # no blind retry
        assert refused.disposition == "existing_failed"
        again = await start_pipeline(client, request, task_queue=w.queue, retry_failed=True)
        assert again.disposition == "resumed" and again.attempt == 2
        second = await asyncio.wait_for(handle_of(client, again.workflow_id).result(), 150)
        assert second.state == "succeeded"
        assert [second.stages[s] for s in STAGES] == ["hit", "hit", "hit", "hit", "ran"]
        assert second.training_runs == 0 and second.cache_hits == 4
        assert second.stage_results["train"].cache == "hit" and not second.stage_results["train"].trained

    asyncio.run(scenario())
    assert_one_training_at_most(w, expected=1)
    assert_state_sound(w)


@pytest.mark.parametrize("lose", ["stage:train", "finished"])
def test_x26_a_lost_answer_of_the_ledger_mirror_is_recorded_once(world: World, lose: str) -> None:
    """X26 (mirror): the idempotent outbox. The mirror writes the fact and its answer is lost on the first
    delivery; Temporal delivers it again (same workflow, run and activity id). The ledger holds the fact ONCE
    (seven events in all), the workflow succeeds, and the only training is the first."""
    w = world
    w.start_server()
    w.spawn_worker("lost_mirror", Q05_LOSE=lose)

    async def scenario() -> str:
        client = await wk.connect(w.address)
        started = await start_pipeline(client, w.request(), task_queue=w.queue)
        result = await asyncio.wait_for(handle_of(client, started.workflow_id).result(), 150)
        assert result.state == "succeeded" and result.training_runs == 1
        report = await reconcile_workflows(w.root, client)
        assert [f.kind for f in report.findings if f.subject_id == started.workflow_id] == [CONSISTENT]
        return started.workflow_id

    wid = asyncio.run(scenario())
    lines = [ln for ln in w.mirror_log() if ln.startswith(f"{lose} ")]
    attempts = sorted(int(ln.split("attempt=")[1].split()[0]) for ln in lines)
    ids = {ln.split("activity=")[1] for ln in lines}
    assert attempts == [1, 2] and len(ids) == 1  # delivered twice: the same activity, a second attempt
    with Ledger(w.paths.control_db) as led:
        events = workflow_events(led, wid)
        assert [e["kind"] for e in events] == [
            "workflow_started",
            *["stage_recorded"] * 5,
            "workflow_finished",
        ]
        keys = [e["detail"]["idempotency_key"] for e in events]
        assert len(set(keys)) == len(keys) == 7  # one fact, one key; the duplicate delivery added nothing
        rows = led.conn.execute(
            "SELECT COUNT(*) FROM outbox WHERE entity_id LIKE ?", (f"{wid}:%",)
        ).fetchone()
        assert rows[0] == 7
    assert_one_training_at_most(w, expected=1)
    assert_state_sound(w)


# ============================================================================= X27


def test_x27_the_same_workflow_id_sent_twice_is_one_workflow_and_a_different_content_is_refused(
    world: World,
) -> None:
    """X27: two deliveries of the same request at once (and again while it runs) are the SAME workflow and
    run; the request id and the attempt are metadata, not identity. Another identity under the same id is
    refused with 409 semantics and starts nothing. One training, whatever was sent."""
    w = world
    w.start_server()
    w.spawn_worker("gate")

    async def scenario() -> None:
        client = await wk.connect(w.address)
        request = w.request()
        wid = workflow_id_of(request)
        a, b = await asyncio.gather(
            start_pipeline(client, request, task_queue=w.queue),
            start_pipeline(client, request, task_queue=w.queue),
        )
        assert a.workflow_id == b.workflow_id == wid and a.run_id == b.run_id  # one run, not two
        meta = request.model_copy(update={"request_id": "req-resend", "attempt": 4})
        c = await start_pipeline(client, meta, task_queue=w.queue)
        assert c.run_id == a.run_id and c.disposition == "existing_running"

        # a different content under the same id: refused, nothing starts
        forged = PipelineRequest.model_validate({**request.model_dump(), "profile": "standard"})
        assert workflow_id_of(forged) != wid  # (a real different request gets its own id)
        with pytest.raises(PipelineConflict) as err:
            await start_pipeline(client, forged, workflow_id=wid, task_queue=w.queue)
        assert err.value.http_status == 409 and err.value.code == "request_conflict"
        assert "standard" not in str(err.value)  # the refusal does not echo the content

        w.open_gate()
        result = await asyncio.wait_for(handle_of(client, wid).result(), 150)
        assert result.state == "succeeded" and result.training_runs == 1
        runs = [x async for x in client.list_workflows(f'WorkflowId="{wid}"')]
        assert len(runs) == 1  # one workflow execution for all the deliveries
        history = await handle_of(client, wid).fetch_history()
        started_events = [
            e for e in history.events if e.HasField("workflow_execution_started_event_attributes")
        ]
        assert len(started_events) == 1
        late = await start_pipeline(client, request, task_queue=w.queue)  # a resend after the end
        assert late.disposition == "existing_finished" and late.run_id == a.run_id

    asyncio.run(scenario())
    assert_one_training_at_most(w, expected=1)
    assert len(w.jobs()) == 5  # one job per stage: the duplicates started nothing
    assert_state_sound(w)


# ============================================================================= X28


def test_x28_temporal_database_corrupt_or_missing_is_detected_and_the_ledger_bounds_the_loss(
    world: World,
) -> None:
    """X28 (Temporal): the dev server's persistent database is damaged. CORRUPT: the server does not start
    (a reason code, nothing left running), the damaged file is not replaced by an empty one, and the
    workflows are reported as not checked, never as consistent; restoring a backup (a human's act) brings
    the history back. MISSING: the server starts empty, and reconcile says what only the ledger still
    knows (`ledger_ahead: workflow_missing`); the ledger plus the stage cache then finish the same request
    WITHOUT a second training (every stage a hit), while the lost Temporal history itself stays lost."""
    w = world
    w.start_server()
    w.spawn_worker("real")
    run = w.cli("temporal", "run", "fixture", "--scope", "profile:lite", "--timeout", "240", timeout=300)
    assert run.returncode == 0, run.stdout + run.stderr
    wid = json.loads(run.stdout)["workflow_id"]
    assert wk.stop_worker(w.factory, grace_s=30) is True
    assert rt.stop_server(w.factory, grace_s=10) is True
    db = rt.layout_for(w.factory).db
    backup = w.base / "temporal.db.backup"
    shutil.copy(db, backup)
    with Ledger(w.paths.control_db) as led:
        events_before = [e["seq"] for e in workflow_events(led, wid)]
    assert len(events_before) == 7

    # ---- CORRUPT: the header is overwritten
    data = bytearray(db.read_bytes())
    data[:100] = b"NOT-A-SQLITE-DATABASE-" * 5
    db.write_bytes(bytes(data))
    with pytest.raises(rt.TemporalRuntimeError) as err:
        rt.start_server(w.factory, grpc_port=w.handle.grpc_port, ui_port=w.handle.ui_port, ready_timeout_s=25)
    assert err.value.code in (rt.SERVER_EXITED, rt.START_TIMEOUT)  # a reason code, not a hang or a crash
    assert rt.read_state(rt.layout_for(w.factory)) is None  # no record of a server that is not there
    assert not [p for p in processes_under(w.base) if p.name() == "temporal"]
    assert db.read_bytes()[:20] == b"NOT-A-SQLITE-DATABAS"  # the damaged file was not replaced or repaired
    text = reconcile_cli(w).stdout
    assert "not checked" in text and "consistent=" not in text
    with Ledger(w.paths.control_db) as led:  # what the ledger holds is untouched
        assert [e["seq"] for e in workflow_events(led, wid)] == events_before
    assert_state_sound(w)

    # ---- restore from the human's backup: the history is back and agrees with the ledger
    shutil.copy(backup, db)
    w.start_server()
    code, report = temporal_reconcile_cli(w)
    assert code == 0 and report["ok"] is True
    assert report["counts"]["consistent"] == 1
    assert rt.stop_server(w.factory, grace_s=10) is True

    # ---- MISSING (finished in the ledger): the database is gone; the server starts empty
    db.unlink()
    w.start_server()
    status = w.cli("temporal", "workflow", "status", wid)
    assert status.returncode == 1 and json.loads(status.stdout)["reason"] == "workflow_not_found"
    # (the ledger recorded this run's end, so reconcile has nothing to compare: the finding is the explicit
    # not-found above, not a `ledger_ahead`; see the report, finding F-RECON-1)
    code, report = temporal_reconcile_cli(w)
    assert code == 0 and report["counts"]["ledger_ahead"] == 0

    # ---- MISSING (in flight): the same request runs again, and the database is lost while it is running
    assert rt.stop_server(w.factory, grace_s=10) is True
    db.unlink(missing_ok=True)
    w.start_server()
    w.spawn_worker("gate")
    inflight = w.cli("temporal", "run", "fixture", "--scope", "profile:lite", "--timeout", "2", timeout=300)
    assert inflight.returncode == 1 and json.loads(inflight.stdout)["reason"] == "wait_timeout"  # in flight

    assert rt.stop_server(w.factory, grace_s=10) is True
    db.unlink()
    w.start_server()
    code, report = temporal_reconcile_cli(w)
    assert code == 1 and report["ok"] is False  # a discrepancy is reported, not hidden
    missing = [f for f in report["findings"] if f["kind"] == LEDGER_AHEAD]
    assert [f["id"] for f in missing] == [wid] and missing[0]["causes"] == ["workflow_missing"]
    w.open_gate()
    time.sleep(4.0)  # the worker finishes its stage; its answer has no workflow to go to
    final = w.cli("temporal", "run", "fixture", "--scope", "profile:lite", "--timeout", "240", timeout=300)
    assert final.returncode == 0, final.stdout + final.stderr
    doc = json.loads(final.stdout)
    assert doc["state"] == "succeeded" and doc["workflow_id"] == wid  # same identity, a new history
    assert doc["training_runs"] == 0 and doc["stages"] == dict.fromkeys(STAGES, "hit")
    assert_one_training_at_most(w, expected=1)  # the ledger's job record and the stage cache stopped it
    assert_state_sound(w)


def _load_n02() -> Any:
    import importlib.util

    path = ROOT / "tests/integration/test_n02_tuning_loop.py"
    spec = importlib.util.spec_from_file_location("q05_n02_helpers", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["q05_n02_helpers"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_x28_optuna_study_database_corrupt_or_missing_halts_or_is_reported_and_the_ledger_keeps_the_count(
    tmp_path: Path,
) -> None:
    """X28 (Optuna): a search is stopped after its first trial; its working store (the study DB) is then
    damaged. CORRUPT: the resumed search halts BEFORE any new trial (the error class `StudyRefusal`, the
    code `corrupt_db` in the error log; a request that never had a trial gets the typed refusal code
    `corrupt_db` in its result), the file is left as it is (not repaired, not replaced) and the ledger's
    trial count is unchanged. MISSING: the lost trial is an
    explicit `study_trial_missing` event (never a silent skip) and the trial cap, which the LEDGER counts,
    still holds (the study's own count restarting from zero does not buy extra trials)."""
    n02 = _load_n02()
    base = n02.ta.make_project(tmp_path / "base", n=n02.ROWS)
    n02._policy(base)

    def stopped(name: str) -> tuple[Path, dict[str, Any]]:
        root = n02.project(base, tmp_path / name, iforest=n02.WEAK)
        out = n02.search(
            root,
            "req-q05",
            n02.DeterministicProposer(),
            n02.Trainer(root, script={(2, 1): "stop"}),
            profile="standard",
            max_trials=3,
        )
        assert out["state"] == "stopped"
        n02.set_stop(root, "0")  # `factory resume`: the kill switch is clear again
        return root, out

    # ---- CORRUPT
    root, first = stopped("corrupt")
    used = n02.usage(root, "req-q05")["trials"]
    trials_before = len(n02.of(n02.events(root, first["loop"]), "tuning_trial"))
    db = FactoryPaths(root).factory / "tuning" / "anomaly_demo.db"
    garbage = b"\x80\x04 this is a pickle stream, not an SQLite database"
    db.write_bytes(garbage)
    out = n02.search(
        root, "req-q05", n02.DeterministicProposer(), n02.Trainer(root), profile="standard", max_trials=3
    )
    # resumed with an open trial: the sync of that trial meets the damaged store; the loop HALTS (a human
    # decides) with the error class and a log that names the code, and starts nothing
    assert out["state"] == "halted" and out["exit_code"] == 1
    assert out["final"]["reason"] == "step_error" and out["final"]["error"] == "StudyRefusal"
    log = FactoryPaths(root).factory / out["final"]["error_log"]
    assert log.is_file() and "corrupt_db" in log.read_text()
    assert db.read_bytes() == garbage  # refused, not repaired or replaced
    assert n02.usage(root, "req-q05")["trials"] == used  # no trial was started or charged
    assert out["loop"] == first["loop"]  # the same loop, resumed
    assert len(n02.of(n02.events(root, out["loop"]), "tuning_trial")) == trials_before  # nothing new
    with Ledger(FactoryPaths(root).control_db) as led:
        assert led.verify_chain() == []
    recorded = n02.of(n02.events(root, first["loop"]), "tuning_trial")
    assert (
        recorded and trials_before >= 1
    )  # what the first run did stays readable in the ledger (typed trial records)

    # ---- CORRUPT before any trial of a request: the typed refusal code reaches the result
    fresh = n02.project(base, tmp_path / "fresh", iforest=n02.WEAK)
    fdb = FactoryPaths(fresh).factory / "tuning" / "anomaly_demo.db"
    fdb.parent.mkdir(parents=True, exist_ok=True)
    fdb.write_bytes(garbage)
    refused = n02.search(fresh, "req-q05-new", n02.DeterministicProposer(), n02.Trainer(fresh))
    assert refused["state"] == "halted" and refused["final"]["reason"] == "study_refused"
    assert refused["final"]["code"] == "corrupt_db" and fdb.read_bytes() == garbage
    assert n02.usage(fresh, "req-q05-new").get("trials", 0.0) == 0.0

    # ---- MISSING
    root, first = stopped("missing")
    used = n02.usage(root, "req-q05")["trials"]
    (FactoryPaths(root).factory / "tuning" / "anomaly_demo.db").unlink()
    done = n02.search(
        root, "req-q05", n02.DeterministicProposer(), n02.Trainer(root), profile="standard", max_trials=3
    )
    failed = n02.of(n02.events(root, first["loop"]), "tuning_sync_failed")
    assert failed and {f["reason"] for f in failed} == {"study_trial_missing"}
    assert done.get("state") != "step_error" and done.get("final", {}).get("reason") != "step_error"
    assert used <= n02.usage(root, "req-q05")["trials"] <= 3.0  # the ledger's count holds the cap
    with Ledger(FactoryPaths(root).control_db) as led:
        assert led.verify_chain() == []


# ============================================================================= X29


def test_x29_raw_data_or_a_huge_payload_is_refused_by_type_and_never_reaches_history_logs_or_errors(
    world: World,
) -> None:
    """X29: raw text, an image-like blob, a huge value and a typed model with a free-text field are handed to
    the workflow / activity boundary. The guarded converter refuses each BEFORE anything is sent (a reason
    code, no workflow exists afterwards), and no exception text, traceback, worker log or ledger event
    carries the content. A FOREIGN client (default converter) that does put raw text into a workflow start
    cannot make the worker run anything: the worker refuses to decode it, no stage and no job starts, the
    workflow shows up as a failing workflow task, and a human terminates it."""
    import traceback

    from pydantic import ValidationError

    from mlops_factory.orchestration.payloads import (
        PayloadRefused,
        StageRequest,
        ensure_value_safe,
        safe_validate,
    )
    from mlops_factory.orchestration.reconcile import WORKFLOW_TASK_FAILING
    from mlops_factory.orchestration.workflows import WORKFLOW_NAME

    w = world
    w.start_server()
    w.spawn_worker("real")
    huge = "x" * 2_000_000

    async def scenario() -> None:
        client = await wk.connect(w.address)
        bad: dict[str, Any] = {
            "raw_row": {"text": CANARY_SMS, "label": "spam"},
            "free_text_field": {"case": "fixture", "note": f"{CANARY_SMS} win a free prize now"},
            "image_like": {"blob": "iVBORw0KGgo" + "A" * 4000},
            "huge_value": {"profile": huge},
            "bytes": CANARY_SMS.encode(),
        }
        for name, payload in bad.items():
            with pytest.raises(PayloadRefused) as err:
                await client.start_workflow(WORKFLOW_NAME, payload, id=f"x29-{name}", task_queue=w.queue)
            assert err.value.code, name
            shown = "".join(traceback.format_exception(err.value)) + repr(err.value) + str(err.value)
            assert CANARY_SMS not in shown and huge[:200] not in shown and "iVBORw0K" not in shown, name
            with pytest.raises(RPCError):  # nothing reached the server: there is no such workflow
                await client.get_workflow_handle(f"x29-{name}").describe()
        # a typed activity input with a free-text field fails validation without echoing the value
        with pytest.raises(ValidationError) as verr:
            StageRequest.model_validate({"case": "fixture", "stage": "train", "note": CANARY_SMS})
        assert CANARY_SMS not in str(verr.value)  # (the message hides the input; the model hides it too)
        with pytest.raises(PayloadRefused) as safe:  # the guard's own validation: a code, never the value
            safe_validate(StageRequest, {"case": "fixture", "stage": "train", "note": CANARY_SMS})
        assert CANARY_SMS not in str(safe.value) and CANARY_SMS not in repr(safe.value)
        with pytest.raises(PayloadRefused):
            ensure_value_safe({"case": "fixture", "stage": "train", "sms": CANARY_SMS})

        # a foreign client puts raw text into a start (outside this module's guard)
        from temporalio.client import Client as RawClient

        foreign = await RawClient.connect(w.address)
        await foreign.start_workflow(
            WORKFLOW_NAME, {"text": CANARY_SMS, "label": "spam"}, id="x29-foreign", task_queue=w.queue
        )

        async def failing() -> bool:
            report = await reconcile_workflows(w.root, client)
            return any(
                f.kind == WORKFLOW_TASK_FAILING and f.subject_id == "x29-foreign" for f in report.findings
            )

        end = time.monotonic() + 90
        while not await failing():
            assert time.monotonic() < end, "the refused workflow task was never classified as failing"
            await asyncio.sleep(1.0)
        assert w.jobs() == [] and not [
            p for p in processes_under(w.root) if "pipelines.stage" in " ".join(p.cmdline())
        ]
        await foreign.get_workflow_handle("x29-foreign").terminate(reason="q05 human decision")

    asyncio.run(scenario())
    # nothing carries the content: the worker's log, the server's log, the ledger's events
    logs = [p.read_text(errors="replace") for p in w.base.glob("worker-*.log")]
    logs.append(rt.layout_for(w.factory).log.read_text(errors="replace"))
    for text in logs:
        assert CANARY_SMS not in text
    with Ledger(w.paths.control_db) as led:
        blob = json.dumps([dict(e) for e in led.conn.execute("SELECT * FROM events")], default=str)
    assert CANARY_SMS not in blob and "iVBORw0K" not in blob
    assert_state_sound(w)


# ============================================================================= X30


@dataclass
class ConsoleStack:
    project: Any
    process: Any
    port: int

    def call(
        self,
        method: str,
        path: str,
        *,
        headers: dict[str, str] | None = None,
        body: bytes | dict[str, Any] | None = None,
        host: str | None = None,
    ) -> tuple[int, dict[str, str], str]:
        import http.client

        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        raw = json.dumps(body).encode() if isinstance(body, dict) else body
        send = {"Host": host or f"127.0.0.1:{self.port}", **(headers or {})}
        if raw is not None:
            send.setdefault("Content-Type", "application/json")
        try:
            conn.request(method, path, body=raw, headers=send)
            resp = conn.getresponse()
            text = resp.read().decode("utf-8", "replace")
            hdrs = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, hdrs, text
        finally:
            conn.close()

    @property
    def origin(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def page(self) -> tuple[dict[str, str], str]:
        """(headers carrying the CSRF cookie, the CSRF value): what the frontend does first. There is no login
        (ADR-0073): the value is this console start's, for whoever asks."""
        status, hdrs, text = self.call("GET", "/api/csrf")
        assert status == 200, text
        cookie = hdrs["set-cookie"].split(";", 1)[0]
        return {"Cookie": cookie, "Origin": self.origin}, json.loads(text)["csrf"]

    def state(self) -> dict[str, Any]:
        conn = sqlite3.connect(f"file:{self.project.paths.control_db}?mode=ro", uri=True)
        try:
            return {
                "flags": [tuple(r) for r in conn.execute("SELECT name, value FROM flags ORDER BY name")],
                "jobs": [tuple(r) for r in conn.execute("SELECT job_id, state FROM jobs ORDER BY job_id")],
                "permits": conn.execute("SELECT COUNT(*) FROM release_permits").fetchone()[0],
                "revocations": conn.execute("SELECT COUNT(*) FROM permit_revocations").fetchone()[0],
            }
        finally:
            conn.close()


@pytest.fixture
def console_stack(tmp_path_factory: pytest.TempPathFactory) -> Iterator[ConsoleStack]:
    from mlops_factory.console import e2echeck as e2e
    from mlops_factory.testing.kits.approval import shared_template

    template = shared_template(tmp_path_factory)
    base = tmp_path_factory.mktemp("q05-console").resolve()
    watchdog = start_watchdog(base)
    project = None
    proc = None
    try:
        project = e2e.build_fixture_project(base / "world", template=template)
        port = e2e.free_port()
        proc = e2e.ConsoleProcess(
            project.root,
            port,
            base / "console.log",
            secrets=project.secrets(),
            extra_args=("--as", e2e.OPERATOR),  # the fixture has three human actors: say who operates
        )
        proc.start()
        yield ConsoleStack(project, proc, port)
    finally:
        if proc is not None:
            proc.stop()
        if project is not None:
            project.close()
        finish_watchdog(base, watchdog)


def _persons_env(root: Path, token: str) -> dict[str, str]:
    """The environment of a person's `factory resume` (G05): their operator token, no agent session marker."""
    markers = {var for var, _ in ENV_REFUSALS}
    env = {k: v for k, v in os.environ.items() if k not in markers}
    return {**env, "FACTORY_PROJECT_ROOT": str(root), "FACTORY_OPERATOR_TOKEN": token}


def test_x30_console_refuses_bad_tokens_csrf_origin_and_oversized_writes_and_keeps_scripts_as_text(
    console_stack: ConsoleStack,
) -> None:
    """X30 (a real console process, no login: ADR-0073; the node id keeps its old name, which the scenario
    catalog pins). A missing or foreign Origin, a cross-site request, a rebinding Host, a missing or wrong
    CSRF value (the header alone, the cookie alone, a forged pair), a body that names a token or an actor (a
    "bad token" is one the console never reads) and an oversized body each REFUSE the write (the kill switch,
    jobs and permits are unchanged, no token or canary in a response or the log). A script in a text field is
    data: it is stored byte for byte, every response stays `application/json` under `nosniff` and a CSP
    without `unsafe-inline`, and nothing reflects it as markup (the browser side is Y07's). `resume` clears
    the switch again."""
    from mlops_factory.console.security import CSP

    c = console_stack
    tokens = c.project.tokens
    human, agent = tokens["human"], tokens["agent"]
    auth, csrf = c.page()
    op = "/api/operations/kill-switch/stop"

    def body(**over: Any) -> dict[str, Any]:
        return {
            "request_id": f"q05-{os.urandom(6).hex()}",
            "reason": "maintenance window",
            **over,
        }

    before = c.state()
    assert dict(before["flags"]).get(STOP_FLAG) != "1"
    write = {**auth, "X-CSRF-Token": csrf}

    # --- there is no login: nothing sets a session cookie, whatever token is offered
    status, hdrs, text = c.call(
        "POST", "/api/session", headers={"Origin": c.origin}, body={"token": "wrong-token"}
    )
    assert status in (403, 404, 405) and "set-cookie" not in hdrs and "wrong-token" not in text
    # --- every guard, one write each
    csrf_cookie = auth["Cookie"].split("=", 1)[0]
    refusals: list[tuple[str, int, str, dict[str, Any]]] = [
        ("no_origin", 403, "origin_required", dict(headers={"Cookie": auth["Cookie"], "X-CSRF-Token": csrf})),
        ("foreign_origin", 403, "cross_origin", dict(headers={**write, "Origin": "http://evil.example"})),
        ("cross_site", 403, "cross_site", dict(headers={**write, "Sec-Fetch-Site": "cross-site"})),
        ("rebinding_host", 403, "bad_host", dict(headers=write, host="evil.example")),
        ("no_csrf", 403, "csrf_invalid", dict(headers=auth)),
        ("wrong_csrf", 403, "csrf_invalid", dict(headers={**auth, "X-CSRF-Token": "0" * len(csrf)})),
        (
            "header_without_cookie",
            403,
            "csrf_invalid",
            dict(headers={"Origin": c.origin, "X-CSRF-Token": csrf}),
        ),
        (
            "forged_pair",
            403,
            "csrf_invalid",
            dict(
                headers={
                    "Cookie": f"{csrf_cookie}={'0' * len(csrf)}",
                    "Origin": c.origin,
                    "X-CSRF-Token": "0" * len(csrf),
                }
            ),
        ),
        ("no_cookie_no_header", 403, "csrf_invalid", dict(headers={"Origin": c.origin})),
    ]
    for name, want_status, want_code, kw in refusals:
        status, hdrs, text = c.call("POST", op, body=body(), **kw)
        assert status == want_status, (name, status, text)
        assert json.loads(text)["error"] == want_code, (name, text)
        assert human not in text and hdrs["content-security-policy"] == CSP, name
        assert c.state() == before, name  # nothing changed
    # --- a token (or an actor) in the body is not accepted, and an oversized body
    for extra in ({"token": agent}, {"token": human}, {"actor_id": "claude"}):
        status, _, text = c.call("POST", op, headers=write, body=body(**extra))
        assert status == 422 and agent not in text and human not in text and c.state() == before, extra
    status, _, text = c.call("POST", op, headers=write, body=body(reason="x" * 20_000))
    assert status == 413 and json.loads(text)["error"] == "payload_too_large" and c.state() == before
    # --- the agent's token is no way in: it is only data (the subject is the operator the console started as)
    status, _, text = c.call(
        "POST",
        op,
        headers={**write, "Authorization": f"Bearer {agent}"},
        body=body(reason="bearer is ignored"),
    )
    assert status == 200 and agent not in text
    audit_actor = sqlite3.connect(f"file:{c.project.paths.control_db}?mode=ro", uri=True)
    try:
        last = audit_actor.execute(
            "SELECT actor_id, actor_role FROM approval_audit WHERE kind='console_action' ORDER BY seq DESC"
        ).fetchone()
    finally:
        audit_actor.close()
    assert tuple(last) == ("operator", "model_operator")  # never the agent
    # the bearer request above really stopped (as the operator): clear the switch (the real CLI) so that the
    # script-text step below sets it again with its own reason
    out = subprocess.run(
        [sys.executable, "-m", "mlops_factory.cli.main", "resume", "--reason", "q05 reset"],
        cwd=c.project.root,
        env=_persons_env(c.project.root, human),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert dict(c.state()["flags"]).get(STOP_FLAG) != "1"

    # --- script text is data
    script = "<script>window.q05=1</script><img src=x onerror=alert(1)>"
    status, hdrs, text = c.call("POST", op, headers=write, body=body(reason=script))
    assert status == 200, text  # a reason is free text for a human: accepted as text ...
    assert dict(c.state()["flags"]).get(STOP_FLAG) == "1"
    conn = sqlite3.connect(f"file:{c.project.paths.control_db}?mode=ro", uri=True)
    try:
        stored = conn.execute("SELECT reason FROM flags WHERE name=?", (STOP_FLAG,)).fetchone()[0]
    finally:
        conn.close()
    assert stored == script  # ... kept byte for byte (data: neither executed, stripped nor rewritten)
    status, hdrs, text = c.call("GET", "/api/kill-switch", headers=auth)
    assert status == 200
    assert hdrs["content-type"].startswith("application/json") and hdrs["x-content-type-options"] == "nosniff"
    assert hdrs["content-security-policy"] == CSP and "unsafe-inline" not in CSP and "unsafe-eval" not in CSP
    json.loads(text)  # a JSON document: the script, wherever it is shown, is a string value, not markup
    for path in (
        "/api/kill-switch",
        "/api/overview",
        "/api/ledger/jobs",
        "/api/ledger/budget",
        "/",
        "/index.html",
    ):
        status, h, t = c.call("GET", path, headers=auth)
        assert h.get("x-content-type-options") == "nosniff" and h["content-security-policy"] == CSP, path
        if path.startswith("/api/"):
            assert status == 200 and h["content-type"].startswith("application/json"), path
            json.loads(t)
        else:  # no frontend bundle is mounted here: nothing is rendered, and nothing echoes the script
            assert "<script>window.q05" not in t, path
    # --- recovery: `resume` (the real CLI) clears the switch and the console reads it as clear
    out = subprocess.run(
        [sys.executable, "-m", "mlops_factory.cli.main", "resume", "--reason", "q05 recovery"],
        cwd=c.project.root,
        env=_persons_env(c.project.root, human),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert dict(c.state()["flags"]).get(STOP_FLAG) != "1"
    # no token and no canary reached the console's log
    log = c.process.raw_output()
    for secret in (human, agent, "wrong-token", CANARY_SMS):
        assert secret not in log
    assert c.process.proc is not None and c.process.proc.poll() is None  # and it is still serving
