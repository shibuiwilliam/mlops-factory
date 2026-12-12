"""J03 (integration): `CasePipelineWorkflow` on a REAL local Temporal dev server and real tiny stages.

J03-S1: the same request twice is the same workflow and one training; a different request under the same
        id is refused (409 semantics) and nothing starts.
J03-S2: `factory stop` (the real CLI) stops the running stage; the workflow ends `stopped` (not success),
        outputs are quarantined, the hold is settled; `factory resume` and the same request continue from
        the first stage that is not a cache hit, without re-running the hits.
J03-S3: the worker is killed with SIGKILL mid-stage: the workflow stays RUNNING, `reconcile_workflows`
        classifies `worker_lost`, and nothing starts a second training (ledger jobs, process table).
J03-S4 (integration side): the history of the real run replays against the current workflow code.

Servers and workers live under tmp dirs on free high ports (never 7233/8233, never the real `.factory`)
and are killed in finalizers. A missing `temporal` binary FAILS these tests (not a skip).
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import zlib
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import psutil
import pytest
from temporalio import activity
from temporalio.api.enums.v1 import EventType
from temporalio.client import Client, WorkflowExecutionStatus, WorkflowHandle
from temporalio.worker import Replayer
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner

from mlops_factory.approval.tokens import register_actor
from mlops_factory.canonical import digest_file
from mlops_factory.contracts.base import Role
from mlops_factory.contracts.manifests import DataManifest, FileEntry, SourceRef
from mlops_factory.control.budget import Budget
from mlops_factory.control.ledger import Ledger
from mlops_factory.loops.refusals import ENV_REFUSALS
from mlops_factory.orchestration import activities as act
from mlops_factory.orchestration import runtime as rt
from mlops_factory.orchestration import worker as wk
from mlops_factory.orchestration.ledger import (
    ENTITY,
    facts_by_run,
    facts_by_workflow,
    mirror_outcome,
    request_for_case,
    workflow_events,
)
from mlops_factory.orchestration.payloads import StageRequest, StageResult, guarded_data_converter
from mlops_factory.orchestration.reconcile import (
    CONSISTENT,
    WORKER_LOST,
    WORKFLOW_AHEAD,
    reconcile_workflows,
)
from mlops_factory.orchestration.stagecache import StageCache, processes_with_token
from mlops_factory.orchestration.workflows import (
    CasePipelineWorkflow,
    OutcomeRecord,
    PipelineConflict,
    PipelineRequest,
    PipelineResult,
    start_pipeline,
    workflow_id_of,
)
from mlops_factory.paths import FactoryPaths
from mlops_factory.pipelines.runner import render
from mlops_factory.tracking.env import merge_no_proxy

pytestmark = [pytest.mark.timeout(240)]

ROOT = Path(__file__).resolve().parents[2]
FEATS = ["Type", "Air temperature [K]", "Torque [Nm]"]
STAGES = ["validate", "split", "features", "train", "predict_dev"]

# A worker whose `train` stage is a child that sleeps (the other stages are the real ones). Used in
# process (S2) and as a subprocess that the test kills with SIGKILL (S3).
SLEEPY_WORKER = """
import asyncio
import sys
from pathlib import Path

from temporalio import activity

from mlops_factory.control.executor import Limits, Operation
from mlops_factory.orchestration import activities as act
from mlops_factory.orchestration.payloads import StageRequest, StageResult
from mlops_factory.orchestration.worker import serve

FAST = Limits(wall_seconds=120, grace_seconds=1.0, poll_seconds=0.1)
SLEEP = act.ChildOverride(
    Operation("mlops_factory.testing.procs", frozenset({"seconds", "mib"}), needs_heartbeat=True),
    {"positional": ["sleep"], "args": {"seconds": 120}},
)


class Sleepy(act.StageActivities):
    sleepy = True

    @activity.defn(name=act.RUN_STAGE_ACTIVITY)
    async def run_stage(self, req: StageRequest) -> StageResult:
        self.child = SLEEP if (self.sleepy and req.stage == "train") else None
        return await super().run_stage(req)


def make(root):
    return Sleepy(Path(root), limits=FAST, heartbeat_seconds=0.5)


if __name__ == "__main__":
    root, address, queue = sys.argv[1:4]
    asyncio.run(
        serve(
            Path(root), address, task_queue=queue, stage_activities=make(root), install_signal_handlers=True
        )
    )
"""


# ----------------------------------------------------------------------------- the dev server


def _free_ports(n: int) -> list[int]:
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


def _kill_recorded_server(factory: Path) -> None:
    with contextlib.suppress(Exception):
        rt.stop_server(factory, grace_s=5)
    lay = rt.layout_for(factory)
    handle = rt.read_state(lay)
    if handle is not None:
        for p in rt._owned_processes(handle):
            with contextlib.suppress(psutil.Error):
                p.kill()
    for p in psutil.process_iter():  # last resort: anything whose command line points at our temp db
        try:
            if str(lay.db) in " ".join(p.cmdline()):
                p.kill()
        except (psutil.Error, OSError):
            continue


@pytest.fixture(scope="module")
def server_dir(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[str, Path]]:
    try:
        rt.resolve_binary(rt.layout_for(ROOT / ".factory").tools)
    except rt.TemporalRuntimeError as exc:
        pytest.fail(f"J03 integration tests need the `temporal` CLI (Homebrew) on PATH: {exc}", pytrace=False)
    mp = pytest.MonkeyPatch()
    mp.setenv("no_proxy", merge_no_proxy(None))
    mp.setenv("NO_PROXY", merge_no_proxy(None))
    factory = tmp_path_factory.mktemp("j03-temporal") / ".factory"
    factory.mkdir(parents=True)
    grpc_port, ui_port = _free_ports(2)
    assert not {grpc_port, ui_port} & set(rt.TEMPORAL_DEFAULT_PORTS)
    try:
        handle = rt.start_server(factory, grpc_port=grpc_port, ui_port=ui_port)
        yield handle.address, factory
    finally:
        _kill_recorded_server(factory)
        mp.undo()


@pytest.fixture
def server(server_dir: tuple[str, Path]) -> str:
    return server_dir[0]


# ----------------------------------------------------------------------------- the project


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


@pytest.fixture
def project(tmp_path: Path) -> Iterator[Path]:
    root = tmp_path / "proj"
    root.mkdir()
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
    # the workflow id is a function of the project's params: give every test its own id on the shared server
    scale = 1.0 + (zlib.crc32(tmp_path.name.encode()) % 9973) / 10000
    render(
        root,
        "fixture",
        {"assets": ["fixture-split"], "features": FEATS, "train": {"scale": scale}, "device": "cpu"},
        contract_case="anomaly_demo",
    )
    with Ledger(FactoryPaths(root).control_db) as led:
        Budget(led).set_limits("profile:lite", {"wall_seconds": 1800}, source="test")
    try:
        yield root
    finally:  # no child of a stage survives a test, whatever happened
        with Ledger(FactoryPaths(root).control_db) as led:
            tokens = [j.job_token for j in led.jobs() if j.job_token]
        for token in tokens:
            act.reap_token_processes(token, 1.0)


def _jobs(root: Path) -> list[Any]:
    with Ledger(FactoryPaths(root).control_db) as led:
        return list(led.jobs())


def _stage_jobs(root: Path, stage: str) -> list[Any]:
    """Ledger jobs of one stage, from the idempotency key `case:stage:key:attempt`."""
    return [j for j in _jobs(root) if j.idempotency_key.split(":")[1] == stage]


def _procs_of(root: Path, needle: str) -> list[psutil.Process]:
    """Live processes of this tmp project (their command line names its jobs dir) that match `needle`."""
    found = []
    for p in psutil.process_iter():
        with contextlib.suppress(psutil.Error, OSError):
            cmd = " ".join(p.cmdline())
            if needle in cmd and str(FactoryPaths(root).jobs) in cmd:
                found.append(p)
    return found


def _train_running(root: Path) -> list[Any]:
    """Running jobs of the sleeping `train` child (the other stages are real and short)."""
    return [j for j in _jobs(root) if j.state == "running" and j.payload.get("positional") == ["sleep"]]


def _cli(root: Path, *args: str, token: str | None = None) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "FACTORY_PROJECT_ROOT": str(root)}
    if token is not None:  # a person's operation (G05): their operator token, no agent session marker
        for var, _ in ENV_REFUSALS:
            env.pop(var, None)
        env["FACTORY_OPERATOR_TOKEN"] = token
    return subprocess.run(
        [sys.executable, "-m", "mlops_factory.cli.main", *args],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


async def _until(pred: Callable[[], bool], timeout: float = 90.0, what: str = "the condition") -> None:
    end = time.monotonic() + timeout
    while not pred():
        if time.monotonic() > end:
            raise AssertionError(f"{what} was not reached in {timeout:.0f}s")
        await asyncio.sleep(0.1)


def _sleepy_module(tmp_path: Path) -> Any:
    path = tmp_path / "sleepy_worker.py"
    path.write_text(SLEEPY_WORKER)
    spec = importlib.util.spec_from_file_location("j03_sleepy_worker", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@contextlib.asynccontextmanager
async def running_worker(
    root: Path,
    address: str,
    queue: str,
    *,
    stage_activities: Any = None,
    limits: Any = None,
) -> AsyncIterator[None]:
    stop, ready = asyncio.Event(), asyncio.Event()
    task = asyncio.create_task(
        wk.serve(
            root,
            address,
            task_queue=queue,
            stop=stop,
            ready=ready,
            stage_activities=stage_activities,
            limits=limits,
            bridge_interval=0.3,
        )
    )
    done, _ = await asyncio.wait(
        {task, asyncio.ensure_future(ready.wait())}, return_when=asyncio.FIRST_COMPLETED
    )
    if task in done:
        task.result()
    try:
        yield
    finally:
        stop.set()
        await asyncio.wait_for(task, 120)


def _handle(client: Client, workflow_id: str) -> WorkflowHandle[Any, PipelineResult]:
    return client.get_workflow_handle(workflow_id, result_type=PipelineResult)


# ----------------------------------------------------------------------------- J03-S1


def test_same_request_is_the_same_workflow_one_training_and_a_different_one_is_refused(
    server: str, project: Path, tmp_path: Path
) -> None:
    queue = f"j03-s1-{tmp_path.name}"
    fast = act.StageActivities(
        project, limits=act.Limits(wall_seconds=120, grace_seconds=1.0, poll_seconds=0.1)
    )

    async def scenario() -> tuple[str, str]:
        client = await wk.connect(server)
        request = request_for_case(project, "fixture", budget_scopes=["profile:lite"])
        wid = workflow_id_of(request)
        async with running_worker(project, server, queue, stage_activities=fast):
            first = await start_pipeline(client, request, task_queue=queue)
            again = await start_pipeline(client, request, task_queue=queue)
            assert first.workflow_id == again.workflow_id == wid
            assert first.disposition == "started"
            assert again.disposition in ("existing_running", "existing_finished")
            assert again.run_id == first.run_id  # the SAME run, not a second one

            result = await asyncio.wait_for(_handle(client, wid).result(), 120)
            assert result.state == "succeeded" and result.reason == "completed"
            assert result.stages == dict.fromkeys(STAGES, "ran")
            assert result.training_runs == 1 and result.cache_hits == 0
            assert [s for s, r in result.stage_results.items() if r.trained] == ["train"]

            # a request after the end is answered by the finished workflow: nothing runs again
            third = await start_pipeline(client, request, task_queue=queue)
            assert third.disposition == "existing_finished" and third.run_id == first.run_id
            assert len(_stage_jobs(project, "train")) == 1 and len(_jobs(project)) == 5

            # the request id is metadata, not identity: the same workflow comes back, no conflict
            meta = request.model_copy(update={"request_id": "req-metadata", "attempt": 3})
            fourth = await start_pipeline(client, meta, task_queue=queue)
            assert fourth.run_id == first.run_id and fourth.disposition == "existing_finished"
            # another profile or scope is another identity, hence another id (never a spurious 409)
            assert workflow_id_of(request.model_copy(update={"profile": "standard"})) != wid
            assert workflow_id_of(request.model_copy(update={"budget_scopes": []})) != wid

            # a forged start: another identity under THIS id is refused with 409 semantics
            other = PipelineRequest.model_validate({**request.model_dump(), "profile": "standard"})
            with pytest.raises(PipelineConflict) as err:
                await start_pipeline(client, other, workflow_id=wid, task_queue=queue)
            assert err.value.http_status == 409 and err.value.code == "request_conflict"
            runs = [w async for w in client.list_workflows(f'WorkflowId="{wid}"')]
            assert len(runs) == 1  # nothing was started for the refused request
            assert len(_stage_jobs(project, "train")) == 1  # and no second training

            # a workflow id this module did not start (no request digest) is not adopted either
            await client.start_workflow(
                "factory.pipeline.case", request, id="manual-foreign", task_queue="j03-nobody-polls"
            )
            with pytest.raises(PipelineConflict):
                await start_pipeline(client, request, workflow_id="manual-foreign", task_queue=queue)

            history = await _handle(client, wid).fetch_history()
            history_path = tmp_path / "history.json"
            history_path.write_text(history.to_json())
        return wid, str(history_path)

    wid, history_file = asyncio.run(scenario())

    # the ledger mirror: one start, five stage facts, one end; nothing but codes and digests
    with Ledger(FactoryPaths(project).control_db) as led:
        events = workflow_events(led, wid)
        kinds = [e["kind"] for e in events]
        assert kinds == ["workflow_started", *["stage_recorded"] * 5, "workflow_finished"]
        assert events[-1]["detail"]["state"] == "succeeded"
        assert [e["detail"]["stage"] for e in events[1:6]] == STAGES
        assert all(e["entity"] == ENTITY and e["entity_id"] == wid for e in events)
        fact = facts_by_workflow(led)[wid]
        assert fact.finished_state == "succeeded" and set(fact.stages.values()) == {"ran"}
        # a re-delivered result does not record twice (same idempotency key)
        again = OutcomeRecord(
            workflow_id=wid,
            case="fixture",
            request_digest=events[0]["detail"]["request_digest"],
            attempt=1,
            event="finished",
            state="succeeded",
            reason="completed",
        )
        key = events[-1]["detail"]["idempotency_key"]
        assert mirror_outcome(led, again, key) is False
        assert len(workflow_events(led, wid)) == 7
        assert mirror_outcome(led, again, key + "-new") is True  # a different delivery is a new fact
        assert led.verify_chain() == []

    # S4 (integration side): the recorded history replays; the retry policy on the stage activity is 1
    text = Path(history_file).read_text()
    assert str(project) not in text and "/Users/" not in text  # no absolute path in the history
    from temporalio.client import WorkflowHistory

    history = WorkflowHistory.from_json(wid, text)
    attempts = {
        e.activity_task_scheduled_event_attributes.activity_type.name: (
            e.activity_task_scheduled_event_attributes.retry_policy.maximum_attempts
        )
        for e in history.events
        if e.HasField("activity_task_scheduled_event_attributes")
    }
    assert attempts[act.RUN_STAGE_ACTIVITY] == 1
    assert attempts["factory.pipeline.record_outcome"] == 3  # the idempotent mirror may be retried

    async def replay() -> None:
        replayer = Replayer(
            workflows=[CasePipelineWorkflow],
            data_converter=guarded_data_converter(),
            workflow_runner=SandboxedWorkflowRunner(),
        )
        await replayer.replay_workflow(history)

    asyncio.run(replay())


def test_editing_stage_code_is_a_new_workflow_so_a_finished_success_cannot_hide_it(
    server: str, project: Path, tmp_path: Path
) -> None:
    queue = f"j03-code-{tmp_path.name}"
    fast = act.StageActivities(
        project, limits=act.Limits(wall_seconds=120, grace_seconds=1.0, poll_seconds=0.1)
    )
    request = request_for_case(project, "fixture")
    assert request_for_case(project, "fixture", request_id="req-x").code_digest == request.code_digest
    assert request_for_case(project, "fixture", request_id="req-x") == request.model_copy(
        update={"request_id": "req-x"}
    )  # stable: nothing in a request depends on the clock or on the run
    wid = workflow_id_of(request)

    async def scenario() -> tuple[PipelineResult, PipelineResult, Any, Any]:
        client = await wk.connect(server)
        async with running_worker(project, server, queue, stage_activities=fast):
            first = await start_pipeline(client, request, task_queue=queue)
            done = await asyncio.wait_for(_handle(client, wid).result(), 120)
            assert done.stages == dict.fromkeys(STAGES, "ran")
            with (project / "src/mlops_factory/pipelines/stage.py").open("a") as fh:
                fh.write("\n# an edit of stage code\n")
            edited = request_for_case(project, "fixture")
            assert edited.code_digest != request.code_digest
            assert (edited.input_digest, edited.params_digest) == (
                request.input_digest,
                request.params_digest,
            )
            assert workflow_id_of(edited) != wid  # a different workflow ...
            # ... while the OLD request still gets the old, finished run (it describes the old code)
            old = await start_pipeline(client, request, task_queue=queue)
            assert old.disposition == "existing_finished" and old.run_id == first.run_id
            second = await start_pipeline(client, edited, task_queue=queue)
            assert second.disposition == "started" and second.workflow_id == workflow_id_of(edited)
            again = await asyncio.wait_for(_handle(client, second.workflow_id).result(), 120)
            # the lock is a code dependency of every stage too
            with (project / "uv.lock").open("a") as fh:
                fh.write("\n# a dependency change\n")
            relocked = request_for_case(project, "fixture")
            assert relocked.code_digest not in (request.code_digest, edited.code_digest)
        return done, again, first, second

    _done, again, first, second = asyncio.run(scenario())
    # the stage cache, not the workflow id, decides what runs: stage.py is a dependency of every stage
    assert again.state == "succeeded" and again.training_runs == 1 and again.cache_hits == 0
    assert len(_stage_jobs(project, "train")) == 2  # the edit trained again; nothing was hidden
    assert first.workflow_id != second.workflow_id


def test_a_request_made_before_a_code_edit_is_refused_as_stale_and_runs_nothing(
    server: str, project: Path, tmp_path: Path
) -> None:
    """The request's code digest is checked again when the run starts: a workflow whose identity describes
    other code than the code on disk must not run (it would be recorded under the wrong id)."""
    queue = f"j03-stale-{tmp_path.name}"
    request = request_for_case(project, "fixture")
    with (project / "src/mlops_factory/pipelines/stage.py").open("a") as fh:
        fh.write("\n# edited between the request and the start\n")

    async def scenario() -> PipelineResult:
        client = await wk.connect(server)
        async with running_worker(project, server, queue):
            started = await start_pipeline(client, request, task_queue=queue)
            return await asyncio.wait_for(_handle(client, started.workflow_id).result(), 60)

    result = asyncio.run(scenario())
    assert (result.state, result.reason) == ("failed", "request_stale")
    assert _jobs(project) == [] and set(result.stages.values()) == {"pending"}


# ----------------------------------------------------------------------------- J03-S2


def test_kill_switch_stops_the_workflow_saves_state_and_resume_continues_without_rerunning_hits(
    server: str, project: Path, tmp_path: Path
) -> None:
    sleepy = _sleepy_module(tmp_path)
    paths = FactoryPaths(project)
    queue = f"j03-s2-{tmp_path.name}"
    partial = paths.work / "fixture/model/model.json.partial"
    partial.parent.mkdir(parents=True)
    partial.write_text("half-written")
    acts = sleepy.make(project)

    async def scenario() -> tuple[PipelineResult, PipelineResult]:
        client = await wk.connect(server)
        request = request_for_case(project, "fixture", budget_scopes=["profile:lite"])
        async with running_worker(project, server, queue, stage_activities=acts):
            first = await start_pipeline(client, request, task_queue=queue)
            await _until(lambda: bool(_train_running(project)), what="the train stage running")
            stop = await asyncio.to_thread(_cli, project, "stop", "--reason", "j03 test")
            assert stop.returncode == 0, stop.stderr
            stopped = await asyncio.wait_for(_handle(client, first.workflow_id).result(), 120)
            desc = await _handle(client, first.workflow_id).describe()
            assert desc.status == WorkflowExecutionStatus.COMPLETED  # a typed result, not a crash

            # resume: clear the switch (the real CLI), start the same request again, train for real
            acts.sleepy = False
            person = register_actor(paths, "j03-operator", Role.model_operator)
            resume = await asyncio.to_thread(_cli, project, "resume", token=person)
            assert resume.returncode == 0, resume.stderr
            again = await start_pipeline(client, request, task_queue=queue)
            assert again.workflow_id == first.workflow_id and again.disposition == "resumed"
            assert again.attempt == 2 and again.run_id != first.run_id
            resumed = await asyncio.wait_for(_handle(client, again.workflow_id).result(), 120)
        return stopped, resumed

    stopped, resumed = asyncio.run(scenario())

    # the first run: stopped by the kill switch, which is not a success
    assert stopped.state == "stopped" and stopped.reason == "kill_switch"
    assert stopped.stages["train"] == "cancelled" and stopped.stages["predict_dev"] == "pending"
    assert [s for s in STAGES if stopped.stages[s] == "ran"] == ["validate", "split", "features"]
    assert stopped.training_runs == 0  # a cancelled training is not a training run
    # the stage was stopped: no process of its job survives, the job is cancelled, the hold is settled
    train_jobs = _stage_jobs(project, "train")
    cancelled = [j for j in train_jobs if j.state == "cancelled"]
    assert len(cancelled) == 1 and cancelled[0].pid is not None
    assert not processes_with_token(cancelled[0].job_token)
    with Ledger(paths.control_db) as led:
        assert Budget(led).state(cancelled[0].reservation_id) == "committed"
    # partial outputs are in quarantine, not in the workspace
    quarantined = list(paths.quarantine.glob("*/outputs/.factory/work/fixture/model/model.json.partial"))
    assert len(quarantined) == 1 and quarantined[0].read_text() == "half-written"
    assert StageCache(project, "fixture").marker("train") is None  # no marker blocks the resume
    with Ledger(paths.control_db) as led:
        fact = facts_by_workflow(led)[stopped.workflow_id]
        assert fact.finished_state == "succeeded"  # the LATEST run's end (the resume), see below
        assert fact.attempts == [1, 2]
        runs = sorted(
            (f for (wid, _r), f in facts_by_run(led).items() if wid == stopped.workflow_id),
            key=lambda f: f.attempt,
        )
        assert [(f.attempt, f.finished_state) for f in runs] == [(1, "stopped"), (2, "succeeded")]

    # the resume: from the first stage that is not a hit; the hits are not run again
    assert resumed.state == "succeeded" and resumed.attempt == 2
    assert [resumed.stages[s] for s in STAGES] == ["hit", "hit", "hit", "ran", "ran"]
    assert resumed.cache_hits == 3 and resumed.training_runs == 1
    assert all(not resumed.stage_results[s].trained for s in ("validate", "split", "features"))
    for stage in ("validate", "split", "features"):
        assert len(_stage_jobs(project, stage)) == 1  # one process each, in the first run only
    assert len(_stage_jobs(project, "train")) == 2  # the cancelled attempt and the new one
    assert sorted(j.state for j in _stage_jobs(project, "train")) == ["cancelled", "succeeded"]
    assert len(_stage_jobs(project, "predict_dev")) == 1


def test_a_kill_switch_set_before_the_start_runs_no_stage(server: str, project: Path, tmp_path: Path) -> None:
    from mlops_factory.control.budget import STOP_FLAG

    queue = f"j03-s2b-{tmp_path.name}"
    with Ledger(FactoryPaths(project).control_db) as led:
        Budget(led).set_flag(STOP_FLAG, "1", actor="test", reason="before the start")

    async def scenario() -> PipelineResult:
        client = await wk.connect(server)
        request = request_for_case(project, "fixture")
        async with running_worker(project, server, queue):
            started = await start_pipeline(client, request, task_queue=queue)
            return await asyncio.wait_for(_handle(client, started.workflow_id).result(), 60)

    result = asyncio.run(scenario())
    assert result.state == "stopped" and result.reason == "kill_switch"
    assert set(result.stages.values()) == {"pending"} and result.stage_results == {}
    assert _jobs(project) == []  # not one stage was started


class _HangingStage:
    """A stage activity that only waits (and heartbeats) until it is cancelled."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.cancelled = False

    @activity.defn(name=act.RUN_STAGE_ACTIVITY)
    async def run_stage(self, req: StageRequest) -> StageResult:
        self.started.set()
        try:
            while True:
                await asyncio.sleep(0.2)
                activity.heartbeat()
        except asyncio.CancelledError:
            self.cancelled = True
            raise


@pytest.mark.parametrize("via", ["kill_switch_bridge", "workflow_cancel"])
def test_cancelling_a_running_workflow_reaches_the_stage_and_is_typed(
    server: str, project: Path, tmp_path: Path, via: str
) -> None:
    """The bridge turns the ledger's kill switch into a workflow cancel (`stopped`); a plain cancel is
    `cancelled`. Either way the running stage gets its cancel path (here: the activity is cancelled)."""
    from mlops_factory.control.budget import STOP_FLAG

    queue = f"j03-cancel-{via}-{tmp_path.name}"
    hanging = _HangingStage()

    async def scenario() -> tuple[PipelineResult, list[str]]:
        client = await wk.connect(server)
        request = request_for_case(project, "fixture")
        async with running_worker(project, server, queue, stage_activities=hanging):
            started = await start_pipeline(client, request, task_queue=queue)
            await asyncio.wait_for(hanging.started.wait(), 60)
            handle = _handle(client, started.workflow_id)
            if via == "kill_switch_bridge":
                with Ledger(FactoryPaths(project).control_db) as led:
                    Budget(led).set_flag(STOP_FLAG, "1", actor="test", reason="bridge test")
            else:
                await handle.cancel()
            result = await asyncio.wait_for(handle.result(), 60)
            history = await handle.fetch_history()
            names = [EventType.Name(e.event_type) for e in history.events]
        return result, [str(n) for n in names]

    result, event_types = asyncio.run(scenario())
    assert hanging.cancelled  # the stage's cancel path ran
    assert any("CANCEL_REQUESTED" in n for n in event_types)  # the workflow itself was cancelled
    if via == "kill_switch_bridge":
        assert (result.state, result.reason) == ("stopped", "kill_switch")
    else:
        assert (result.state, result.reason) == ("cancelled", "cancelled")
    assert result.stages["validate"] == "cancelled" and result.failed_stage == "validate"
    with Ledger(FactoryPaths(project).control_db) as led:
        end = [e for e in workflow_events(led, result.workflow_id) if e["kind"] == "workflow_finished"]
        assert len(end) == 1 and end[0]["detail"]["state"] == result.state


# ----------------------------------------------------------------------------- J03-S3


def test_a_killed_worker_leaves_the_workflow_running_reconcile_says_worker_lost_and_nothing_restarts(
    server: str, project: Path, tmp_path: Path
) -> None:
    script = tmp_path / "sleepy_worker.py"
    script.write_text(SLEEPY_WORKER)
    queue = f"j03-s3-{tmp_path.name}"
    paths = FactoryPaths(project)
    env = {**os.environ, "FACTORY_PROJECT_ROOT": str(project)}
    worker = subprocess.Popen(
        [sys.executable, str(script), str(project), server, queue], cwd=project, env=env
    )
    try:

        async def scenario() -> None:
            client = await wk.connect(server)
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline and not wk.worker_alive(paths.factory):
                assert worker.poll() is None, "the worker exited early"
                await asyncio.sleep(0.1)
            assert wk.worker_alive(paths.factory)
            request = request_for_case(project, "fixture", budget_scopes=["profile:lite"])
            started = await start_pipeline(client, request, task_queue=queue)
            await _until(lambda: bool(_train_running(project)), what="the train stage running")
            running = _train_running(project)
            assert len(running) == 1 and running[0].job_token
            token = running[0].job_token
            assert len(processes_with_token(token)) >= 1
            before = len(_jobs(project))

            # a healthy system is consistent (the module's server also holds other tests' workflows,
            # which this project's ledger rightly does not know: look at this workflow only)
            healthy = await reconcile_workflows(project, client)
            assert [f.kind for f in healthy.findings if f.subject_id == started.workflow_id] == [CONSISTENT]

            os.kill(worker.pid, signal.SIGKILL)
            worker.wait(timeout=30)
            await _until(lambda: not wk.worker_alive(paths.factory), 10, "the dead worker being noticed")

            await asyncio.sleep(4.0)  # time for anything that would (wrongly) restart the stage
            desc = await client.get_workflow_handle(started.workflow_id).describe()
            assert desc.status == WorkflowExecutionStatus.RUNNING  # Temporal did not end or retry it
            report = await reconcile_workflows(project, client)
            lost = [
                f for f in report.findings if f.kind == WORKER_LOST and f.subject_id == started.workflow_id
            ]
            assert len(lost) == 1 and lost[0].subject_id == started.workflow_id
            assert "worker_not_alive" in lost[0].causes and "orphan_subprocess" in lost[0].causes
            assert lost[0].detail["jobs"][0]["state"] == "running"
            assert [f.kind for f in report.findings if f.subject_id == started.workflow_id] == [WORKER_LOST]

            # nothing started a second training: same jobs, same processes, same marker
            assert len(_jobs(project)) == before
            assert len(_stage_jobs(project, "train")) == 1
            assert len(_procs_of(project, "mlops_factory.testing.procs")) == 1  # only the orphaned child
            assert StageCache(project, "fixture").marker_status("train").state == "owner_dead"

            # a replacement worker does not run it again either (the stage is not re-delivered)
            async with running_worker(
                project, server, queue, stage_activities=_sleepy_module(tmp_path).make(project)
            ):
                await asyncio.sleep(3.0)
                assert len(_jobs(project)) == before and len(_stage_jobs(project, "train")) == 1

                # the dead worker's activity times out on its missing heartbeat (60 s, never retried): the
                # run ends typed as `failed/worker_lost`, which reconcile classifies as worker_lost
                handle = _handle(client, started.workflow_id)
                lost_run = await asyncio.wait_for(handle.result(), 150)
                assert (lost_run.state, lost_run.reason) == ("failed", "worker_lost")
                assert lost_run.failed_stage == "train" and lost_run.stages["train"] == "failed"
                after = await reconcile_workflows(project, client)
                mine = [f for f in after.findings if f.subject_id == started.workflow_id]
                assert [f.kind for f in mine] == [WORKER_LOST]
                assert mine[0].causes == ("heartbeat_timeout_after_worker_loss",)

                # a NORMAL start (no retry_failed) resumes it: the hits are hits, and the stage cache's
                # owner_dead marker still refuses to train a second time while the orphan may run
                resumed = await start_pipeline(client, request, task_queue=queue)
                assert resumed.disposition == "resumed" and resumed.attempt == 2
                second = await asyncio.wait_for(_handle(client, resumed.workflow_id).result(), 120)
                assert [second.stages[s] for s in STAGES[:3]] == ["hit", "hit", "hit"]
                assert second.stage_results["train"].reason == "owner_dead" and second.state == "failed"
                assert not second.training_runs  # nothing trained
                assert len(_stage_jobs(project, "train")) == 1  # still the one lost job: no second training
                assert len(_procs_of(project, "mlops_factory.testing.procs")) == 1
            assert len(_jobs(project)) == before

        asyncio.run(scenario())
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait()


def test_sigterm_to_the_worker_cancels_the_run_cleanly_and_the_run_is_resumable(
    server: str, project: Path, tmp_path: Path
) -> None:
    """A graceful shutdown is not a crash: the worker cancels the workflow whose stage it runs and waits;
    the stage's cancel path stops the child and its group, quarantines the outputs and settles the hold;
    the workflow ends `cancelled` (typed, resumable) instead of staying RUNNING until a heartbeat timeout;
    the record and the lock are released; a normal start then resumes from the first stage that is not a
    hit. (Contrast with the SIGKILL test above, which leaves an orphan for reconcile to report.)"""
    script = tmp_path / "sleepy_worker.py"
    script.write_text(SLEEPY_WORKER)
    queue = f"j03-term-{tmp_path.name}"
    paths = FactoryPaths(project)
    partial = paths.work / "fixture/model/model.json.partial"
    partial.parent.mkdir(parents=True)
    partial.write_text("half-written")
    env = {**os.environ, "FACTORY_PROJECT_ROOT": str(project)}
    worker = subprocess.Popen(
        [sys.executable, str(script), str(project), server, queue], cwd=project, env=env
    )
    fast = act.StageActivities(
        project, limits=act.Limits(wall_seconds=120, grace_seconds=1.0, poll_seconds=0.1)
    )
    try:

        async def scenario() -> tuple[PipelineResult, PipelineResult]:
            client = await wk.connect(server)
            await _until(lambda: wk.worker_alive(paths.factory), 90, "the worker being ready")
            request = request_for_case(project, "fixture", budget_scopes=["profile:lite"])
            started = await start_pipeline(client, request, task_queue=queue)
            await _until(lambda: bool(_train_running(project)), what="the train stage running")
            token = _train_running(project)[0].job_token
            os.kill(worker.pid, signal.SIGTERM)
            await asyncio.wait_for(asyncio.to_thread(worker.wait), 120)
            assert worker.returncode == 0  # a clean exit
            assert not processes_with_token(token)  # the child and its group are gone
            assert not wk.worker_alive(paths.factory) and wk.read_record(paths.factory) is None
            handle = _handle(client, started.workflow_id)
            desc = await handle.describe()
            assert desc.status == WorkflowExecutionStatus.COMPLETED  # NOT left RUNNING
            ended = await handle.result()
            assert (ended.state, ended.reason) == ("cancelled", "cancelled")
            assert ended.stages["train"] == "cancelled"
            report = await reconcile_workflows(project, client)
            mine = [f for f in report.findings if f.subject_id == started.workflow_id]
            assert [f.kind for f in mine] == [CONSISTENT]  # the ledger recorded the same end

            # a NORMAL start resumes it (no retry_failed): the hits stay hits, train runs for real
            async with running_worker(project, server, queue, stage_activities=fast):
                resumed = await start_pipeline(client, request, task_queue=queue)
                assert resumed.disposition == "resumed" and resumed.attempt == 2
                final = await asyncio.wait_for(_handle(client, resumed.workflow_id).result(), 120)
            return ended, final

        _ended, final = asyncio.run(scenario())
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait()
    assert final.state == "succeeded" and [final.stages[s] for s in STAGES] == [
        "hit",
        "hit",
        "hit",
        "ran",
        "ran",
    ]
    train = _stage_jobs(project, "train")
    assert sorted(j.state for j in train) == ["cancelled", "succeeded"]
    cancelled = next(j for j in train if j.state == "cancelled")
    with Ledger(paths.control_db) as led:
        assert Budget(led).state(cancelled.reservation_id) == "committed"
    assert list(paths.quarantine.glob("*/outputs/.factory/work/fixture/model/model.json.partial"))
    assert StageCache(project, "fixture").marker("train") is None


def test_two_concurrent_worker_starts_leave_exactly_one_worker_polling(server: str, project: Path) -> None:
    """A barrier releases two `start_detached` calls at once. The start lock serialises the check and the
    spawn, and the worker holds an exclusive lock for its lifetime: one wins, the other refuses with a reason
    code and never polls."""
    import threading

    barrier = threading.Barrier(2)
    outcomes: list[Any] = []

    def go() -> None:
        barrier.wait()
        try:
            outcomes.append(wk.start_detached(project, server, timeout_s=90))
        except wk.WorkerError as exc:
            outcomes.append(exc)

    threads = [threading.Thread(target=go) for _ in range(2)]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join(120)
        winners = [o for o in outcomes if isinstance(o, wk.WorkerRecord)]
        losers = [o for o in outcomes if isinstance(o, wk.WorkerError)]
        assert len(winners) == 1 and len(losers) == 1, outcomes
        assert losers[0].code in (wk.WORKER_ALREADY_RUNNING, wk.WORKER_START_FAILED)
        polling = []
        for p in psutil.process_iter():
            with contextlib.suppress(psutil.Error, OSError):
                if (
                    "mlops_factory.orchestration.worker" in " ".join(p.cmdline())
                    and Path(p.cwd()).resolve() == project.resolve()
                ):
                    polling.append(p.pid)
        assert polling == [winners[0].pid]  # exactly one worker process exists for the project
        assert wk.worker_alive(FactoryPaths(project).factory)
        # a third start while one runs refuses too
        with pytest.raises(wk.WorkerError) as err:
            wk.start_detached(project, server, timeout_s=30)
        assert err.value.code == wk.WORKER_ALREADY_RUNNING
    finally:
        with contextlib.suppress(Exception):
            wk.stop_worker(FactoryPaths(project).factory, grace_s=30)
        for p in psutil.process_iter():
            with contextlib.suppress(psutil.Error, OSError):
                if (
                    "mlops_factory.orchestration.worker" in " ".join(p.cmdline())
                    and Path(p.cwd()).resolve() == project.resolve()
                ):
                    p.kill()


def test_reconcile_against_an_empty_ledger_reports_workflows_the_ledger_never_heard_of(
    server: str, project: Path, tmp_path: Path
) -> None:
    """A finished workflow with no ledger record is `workflow_ahead`; reconcile only reports."""
    queue = f"j03-s3b-{tmp_path.name}"
    fast = act.StageActivities(
        project, limits=act.Limits(wall_seconds=120, grace_seconds=1.0, poll_seconds=0.1)
    )
    other = tmp_path / "other"
    (other / ".factory").mkdir(parents=True)

    async def scenario() -> Any:
        client = await wk.connect(server)
        request = request_for_case(project, "fixture")
        async with running_worker(project, server, queue, stage_activities=fast):
            started = await start_pipeline(client, request, task_queue=queue)
            await asyncio.wait_for(_handle(client, started.workflow_id).result(), 120)
        wid = started.workflow_id
        mine = await reconcile_workflows(project, client)
        theirs = await reconcile_workflows(other, client)  # a ledger that never saw this workflow
        return wid, mine, theirs

    wid, mine, theirs = asyncio.run(scenario())
    assert {f.kind for f in mine.findings if f.subject_id == wid} == {CONSISTENT}
    ahead = [f for f in theirs.findings if f.subject_id == wid]
    assert [f.kind for f in ahead] == [WORKFLOW_AHEAD] and "no_ledger_record" in ahead[0].causes
    assert not (other / ".factory/control.sqlite").exists()  # reconcile did not even create a ledger
    assert _procs_of(project, "mlops_factory.pipelines.stage") == []  # and started nothing


def test_the_cli_runs_a_case_through_the_workflow_and_reports_the_stage_states(
    server: str, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`factory temporal start`-equivalent, then `worker --detach`, `run`, `reconcile`, `workflow status`,
    `worker --stop` through the real CLI, on a project with its own supervised server."""
    monkeypatch.setenv("no_proxy", merge_no_proxy(None))
    monkeypatch.setenv("NO_PROXY", merge_no_proxy(None))
    factory = FactoryPaths(project).factory
    grpc_port, ui_port = _free_ports(2)
    own = rt.start_server(factory, grpc_port=grpc_port, ui_port=ui_port)
    try:
        started = _cli(project, "temporal", "worker", "--detach")
        assert started.returncode == 0, started.stderr
        try:
            # a run that was terminated (not a typed result): `run` refuses with a code, no traceback ...
            request = request_for_case(project, "fixture")

            async def terminated() -> None:
                client = await wk.connect(own.address)
                out = await start_pipeline(client, request, task_queue="j03-nobody-polls")
                await client.get_workflow_handle(out.workflow_id).terminate()

            asyncio.run(terminated())
            refused = _cli(project, "temporal", "run", "fixture")
            assert refused.returncode == 1 and "Traceback" not in refused.stderr + refused.stdout
            assert json.loads(refused.stdout)["reason"] == "previous_run_failed"
            assert "previous_run_failed" in refused.stderr and _jobs(project) == []  # nothing ran
            # ... until the controller decides to retry it
            first = _cli(project, "temporal", "run", "fixture", "--retry-failed", "--timeout", "180")
            assert first.returncode == 0, first.stderr + first.stdout
            doc = json.loads(first.stdout)
            assert doc["state"] == "succeeded" and doc["training_runs"] == 1
            assert doc["stages"] == dict.fromkeys(STAGES, "ran")
            second = json.loads(_cli(project, "temporal", "run", "fixture").stdout)
            assert second["workflow_id"] == doc["workflow_id"]
            assert second["disposition"] == "existing_finished"
            assert len(_stage_jobs(project, "train")) == 1
            status = _cli(project, "temporal", "workflow", "status", doc["workflow_id"])
            assert json.loads(status.stdout)["state"] == "succeeded"
            reconciled = _cli(project, "temporal", "reconcile")
            assert reconciled.returncode == 0, reconciled.stdout
            assert json.loads(reconciled.stdout)["ok"] is True
            info = json.loads(_cli(project, "temporal", "worker", "--status").stdout)
            assert info["state"] == "running" and info["rss_bytes"] > 0
        finally:
            stopped = _cli(project, "temporal", "worker", "--stop", "--grace", "30")
            assert json.loads(stopped.stdout)["stopped"] is True
        assert not wk.worker_alive(factory)
        assert _cli(project, "temporal", "run", "fixture").returncode == 1  # no worker: refused, not hung
    finally:
        left = wk.read_record(factory)
        if left is not None:
            proc = wk.process_of(left)
            if proc is not None:
                proc.kill()
        _kill_recorded_server(factory)
