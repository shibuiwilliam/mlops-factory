"""J05 (integration): batch inference as a workflow, on a REAL local Temporal dev server, a REAL trained
anomaly candidate (synthetic fixture readings: structure checks only, never performance evidence) and real
worker processes.

J05-S1: a worker killed (`os._exit(137)`, like kill -9) before a chunk, in the middle of writing a chunk and
        between writing and committing one, and a cancelled workflow, are resumed by starting the same request
        again: the committed chunks are reused, the output has every input row exactly once, and the manifest
        exists only for the completed job. A cancel of the JOB is final and publishes nothing.
J05-S2: the same input through the CLI path (`run_batch`) and through the workflow gives the same job key and
        the same output, failed-rows and chunk digests (same Predictor, same code), and the rows equal the
        ONLINE serving worker's predictions.
J05-S3 (integration side): chunk activities never overlap, the chunk size is checked against the profile on
        both sides, and a live training holder of the compute lease defers the chunks until it is released.

Plus: the history holds no row, row id, path or input value and replays; the same request is one workflow.

Servers and workers live under tmp dirs on free high ports (never 7233/8233, never the real `.factory`)
and are killed in finalizers. A missing `temporal` binary FAILS these tests (not a skip).
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import fcntl
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from temporalio.client import Client, WorkflowHistory
from temporalio.worker import Replayer
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner

from mlops_factory.batch.job import BatchRequestError, read_input
from mlops_factory.batch.limits import BatchLimitError, limits_for
from mlops_factory.batch.run import cancel_batch, published_dir, read_manifest, run_batch, verify_published
from mlops_factory.batch.workflow import (
    RUN_NEXT_CHUNK,
    BatchConflict,
    BatchInferenceWorkflow,
    BatchRunResult,
    job_key_of,
    start_batch_workflow,
    workflow_id_of,
)
from mlops_factory.canonical import digest_file
from mlops_factory.cases.anomaly_demo import features as ft
from mlops_factory.cases.anomaly_demo.candidate import freeze_candidate
from mlops_factory.contracts.registry import load_document
from mlops_factory.interfaces.batch import BatchRequest
from mlops_factory.orchestration import runtime as rt
from mlops_factory.orchestration import worker as wk
from mlops_factory.orchestration.batch import (
    BatchActivities,
    Probe,
    build_batch_worker,
    build_request,
    submit_batch,
    wait_result,
)
from mlops_factory.orchestration.payloads import guarded_data_converter
from mlops_factory.paths import FactoryPaths
from mlops_factory.runtime import exclusive
from mlops_factory.testing import anomaly_demo as anomaly_project
from mlops_factory.tracking.env import merge_no_proxy

pytestmark = [pytest.mark.timeout(600)]

ROOT = Path(__file__).resolve().parents[2]
CASE = "anomaly_demo"
ROW_ID = "row_id"
MARKER = "ZZMARKER9"  # a raw input value that must never appear in a history, a ledger row or an output
CHUNK_ROWS = 25
N_ROWS = 100  # 4 chunks of 25
CRASHED = 137

# A worker process that dies (os._exit, like kill -9: no cleanup) when it is asked for its DIE_AT-th chunk:
# immediately, or (J05_CRASH_POINT) at a named point inside that chunk of `batch.run` (`control.crash`).
DYING_WORKER = """
import asyncio
import os
import sys
from pathlib import Path

from mlops_factory.orchestration import worker as wk
from mlops_factory.orchestration.batch import BatchActivities, Probe, build_batch_worker

root, address, queue = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
die_at = int(os.environ["J05_DIE_AT"])
point = os.environ.get("J05_CRASH_POINT", "")
seen = {"chunks": 0}


def before(step, stop):
    if step != "chunk":
        return
    seen["chunks"] += 1
    if seen["chunks"] == die_at:
        if point:
            os.environ["FACTORY_CRASH_AT"] = point  # dies inside this chunk, at that point
        else:
            os._exit(137)


async def main():
    client = await wk.connect(address)
    acts = BatchActivities(root, probe=Probe(before=before))
    async with build_batch_worker(client, root, task_queue=queue, activities=acts):
        print("ready", flush=True)
        await asyncio.Event().wait()


asyncio.run(main())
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
        pytest.fail(f"J05 integration tests need the `temporal` CLI (Homebrew) on PATH: {exc}", pytrace=False)
    mp = pytest.MonkeyPatch()
    mp.setenv("no_proxy", merge_no_proxy(None))
    mp.setenv("NO_PROXY", merge_no_proxy(None))
    factory = tmp_path_factory.mktemp("j05-temporal") / ".factory"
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


@dataclass(frozen=True)
class Template:
    root: Path
    iforest: str


@dataclass(frozen=True)
class Project:
    root: Path
    paths: FactoryPaths
    iforest: str


def _build_template(base: Path) -> Template:
    root = anomaly_project.make_project(base)
    anomaly_project.stage_inputs(root)
    store = anomaly_project.local_store(root)
    anomaly_project.train(root, store)
    kw = {"request_id": "req-j05", "budget_reservation_id": "res-j05"}
    return Template(root, freeze_candidate(root, "iforest", store, **kw).digest)


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> Template:
    """One trained project per session: under xdist the workers share it (built once, under a lock)."""
    run_id = os.environ.get("PYTEST_XDIST_TESTRUNUID")
    if not run_id:
        return _build_template(tmp_path_factory.mktemp("j05"))
    shared = tmp_path_factory.getbasetemp().parent / f"j05-template-{run_id}"
    shared.mkdir(exist_ok=True)
    with (shared / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = shared / "template.json"
        if marker.is_file():
            doc = json.loads(marker.read_text())
            return Template(Path(doc["root"]), doc["iforest"])
        t = _build_template(shared / "build")
        marker.write_text(json.dumps({"root": str(t.root), "iforest": t.iforest}))
        return t


def _copy(template: Template, dest: Path) -> Project:
    root = dest / "proj"
    shutil.copytree(template.root, root, symlinks=True)
    return Project(root, FactoryPaths(root), template.iforest)


@pytest.fixture()
def project(template: Template, tmp_path: Path) -> Project:
    return _copy(template, tmp_path / "a")


@pytest.fixture()
def project_b(template: Template, tmp_path: Path) -> Project:
    return _copy(template, tmp_path / "b")


# ----------------------------------------------------------------------------- helpers


def dev_table(root: Path) -> pa.Table:
    t = pq.read_table(FactoryPaths(root).work / CASE / "features" / "dev.parquet")
    return t.select([ROW_ID, *ft.INPUT_COLUMNS])


def make_input(root: Path, dest: Path, *, offset: int, n: int = N_ROWS, bad: bool = False) -> Path:
    """`n` dev rows from `offset`. Every test uses its own offset, so its job (and workflow id) is its own on
    the shared server. `bad`: three rows the Predictor rejects (an unknown category, a non-finite number, a
    missing value)."""
    table = dev_table(root).slice(offset, n)
    if bad:
        rows = table.to_pylist()
        rows[3][ft.TYPE_COLUMN] = MARKER
        rows[40]["Torque [Nm]"] = float("nan")
        rows[77]["Tool wear [min]"] = None
        table = pa.Table.from_pylist(rows, schema=table.schema)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, dest)
    return dest


def set_tolerance(root: Path, rate: float) -> None:
    p = root / "contracts" / "cases" / CASE / "deployment.yaml"
    data = yaml.safe_load(p.read_text())
    data["batch_max_failed_row_rate"] = rate
    p.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    load_document(p)  # still a valid contract


def db_rows(paths: FactoryPaths, sql: str, *args: Any) -> list[dict[str, Any]]:
    conn = sqlite3.connect(paths.control_db)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(sql, args)]
    finally:
        conn.close()


def jobs_in(paths: FactoryPaths) -> list[dict[str, Any]]:
    """The batch jobs of the ledger ([] when no batch table exists yet: nothing ever claimed a job)."""
    try:
        return db_rows(paths, "SELECT job_key FROM batch_jobs")
    except sqlite3.OperationalError:
        return []


def events_of(paths: FactoryPaths, key: str) -> list[tuple[str, int | None]]:
    rows = db_rows(paths, "SELECT kind, chunk_index FROM batch_events WHERE job_key=? ORDER BY seq", key)
    return [(r["kind"], r["chunk_index"]) for r in rows]


def job_row(paths: FactoryPaths, key: str) -> dict[str, Any]:
    return db_rows(paths, "SELECT * FROM batch_jobs WHERE job_key=?", key)[0]


def committed(paths: FactoryPaths, key: str) -> list[int]:
    rows = db_rows(
        paths,
        "SELECT chunk_index FROM batch_chunks WHERE job_key=? AND state='committed' ORDER BY chunk_index",
        key,
    )
    return [r["chunk_index"] for r in rows]


def manifest_files(paths: FactoryPaths) -> list[Path]:
    """Every manifest.json under reports/ outside a staging directory (what a reader takes as complete)."""
    return [f for f in paths.reports.rglob("manifest.json") if not f.parent.name.startswith(".")]


def output_ids(paths: FactoryPaths, key: str) -> list[str]:
    out = pq.read_table(published_dir(paths, key) / "output.parquet")
    return [str(v) for v in out.column(ROW_ID).to_pylist()]


def input_ids(inp: Path) -> list[str]:
    return [str(v) for v in pq.read_table(inp).column(ROW_ID).to_pylist()]


async def _until(pred: Callable[[], bool], timeout: float = 90.0, what: str = "the condition") -> None:
    end = time.monotonic() + timeout
    while not pred():
        if time.monotonic() > end:
            raise AssertionError(f"{what} was not reached in {timeout:.0f}s")
        await asyncio.sleep(0.1)


@contextlib.asynccontextmanager
async def running_worker(
    root: Path, address: str, queue: str, *, activities: BatchActivities | None = None
) -> AsyncIterator[BatchActivities]:
    client = await wk.connect(address)
    acts = activities or BatchActivities(root)
    async with build_batch_worker(client, root, task_queue=queue, activities=acts):
        yield acts


@contextlib.contextmanager
def dying_worker(
    root: Path, address: str, queue: str, tmp_path: Path, *, die_at: int, point: str = ""
) -> Iterator[subprocess.Popen[str]]:
    script = tmp_path / "dying_worker.py"
    script.write_text(DYING_WORKER)
    env = {**os.environ, "J05_DIE_AT": str(die_at), "J05_CRASH_POINT": point}
    env.pop("FACTORY_CRASH_AT", None)
    proc = subprocess.Popen(
        [sys.executable, str(script), str(root), address, queue],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=root,
    )
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline()
        assert line.strip() == "ready", f"the worker did not start: {line!r}"
        yield proc
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(30)


async def resume_until_started(
    client: Client, paths: FactoryPaths, req_kw: dict[str, Any], queue: str, timeout: float = 90.0
) -> Any:
    """Start the same request again until a NEW run begins (the dead worker's run ends at its heartbeat
    timeout; until then the same request is `existing_running`)."""
    end = time.monotonic() + timeout
    seen: set[str] = set()
    while time.monotonic() < end:
        _req, outcome = await submit_batch(client, paths, task_queue=queue, **req_kw)
        seen.add(outcome.disposition)
        if outcome.disposition == "resumed":
            assert "existing_running" in seen  # the dead worker's run was still the current one
            return outcome
        await asyncio.sleep(0.5)
    raise AssertionError(f"the request was not resumed in {timeout:.0f}s ({sorted(seen)})")


def history_text(history: WorkflowHistory) -> str:
    """The history as text, with every payload decoded (they are base64 in the JSON)."""
    raw = history.to_json()
    decoded = [
        base64.b64decode(m).decode("utf-8", "replace") for m in re.findall(r'"data":\s*"([^"]+)"', raw)
    ]
    return raw + "\n" + "\n".join(decoded)


def payload_text(history: WorkflowHistory) -> str:
    """Only the decoded payloads of the history (inputs, results, heartbeats, failures)."""
    raw = history.to_json()
    return "\n".join(
        base64.b64decode(m).decode("utf-8", "replace") for m in re.findall(r'"data":\s*"([^"]+)"', raw)
    )


def request_kw(project: Project, inp: Path, **extra: Any) -> dict[str, Any]:
    kw: dict[str, Any] = {
        "case": CASE,
        "candidate": project.iforest,
        "source": inp,
        "chunk_rows": CHUNK_ROWS,
        "heartbeat_s": 4,
    }
    kw.update(extra)
    return kw


# ----------------------------------------------------------------------------- J05-S1: worker death


@pytest.mark.parametrize(
    ("die_at", "point"),
    [(3, ""), (3, "batch_mid_chunk"), (3, "batch_before_commit")],
    ids=["before-a-chunk", "torn-chunk-file", "written-not-committed"],
)
def test_worker_death_then_resume_has_every_row_exactly_once(
    server: str,
    project: Project,
    project_b: Project,
    tmp_path: Path,
    die_at: int,
    point: str,
) -> None:
    offset = {"": 0, "batch_mid_chunk": 1, "batch_before_commit": 2}[point]
    inp = make_input(project.root, tmp_path / "in.parquet", offset=offset)
    ids = input_ids(inp)
    queue = f"j05-death-{tmp_path.name}"
    kw = request_kw(project, inp)

    async def scenario() -> tuple[BatchRunResult, str, list[tuple[str, int | None]]]:
        client = await wk.connect(server)
        with dying_worker(project.root, server, queue, tmp_path, die_at=die_at, point=point) as proc:
            request, first = await submit_batch(client, project.paths, task_queue=queue, **kw)
            assert first.disposition == "started"
            key = job_key_of(request.job)
            assert await asyncio.to_thread(proc.wait, 120) == CRASHED
        # the worker died after two chunks: nothing is published, nothing looks complete
        assert committed(project.paths, key) == [0, 1]
        assert job_row(project.paths, key)["state"] == "running"  # owned by a process that is gone
        assert not published_dir(project.paths, key).exists() and manifest_files(project.paths) == []

        async with running_worker(project.root, server, queue):
            resumed = await resume_until_started(client, project.paths, kw, queue)
            assert resumed.workflow_id == first.workflow_id and resumed.attempt == 2
            result = await wait_result(client, first.workflow_id, timeout=240)
        return result, key, events_of(project.paths, key)

    result, key, events = asyncio.run(scenario())

    assert result.state == "completed" and result.reason == "completed" and result.resumed
    assert (
        result.chunks_reused == 2 and result.chunks_run == 2
    )  # the two committed chunks were not scored again
    assert result.facts is not None and result.facts.attempt == 2 and result.facts.n_failed == 0
    assert result.coverage == 1.0
    # every input row exactly once, in input order: nothing duplicated, nothing missing
    assert output_ids(project.paths, key) == ids
    assert committed(project.paths, key) == [0, 1, 2, 3]
    started = [c for k, c in events if k == "chunk_started"]
    assert started.count(0) == 1 and started.count(1) == 1  # committed chunks are never started again
    # the chunk the worker died in was done again (a worker that died before it began never counted it)
    assert started.count(2) == (2 if point else 1)
    if point == "batch_before_commit":
        assert ("chunk_discarded", 2) in events  # the written-but-uncommitted file was dropped, not reused
    assert ("resumed", None) in events and events.count(("created", None)) == 1
    # the manifest exists only now, was checked against the ledger and names the published files
    man = verify_published(project.paths, _job(project.paths, key))
    assert man.rows == N_ROWS and man.attempts == 2
    assert manifest_files(project.paths) == [published_dir(project.paths, key) / "manifest.json"]
    assert not list((project.paths.reports / "batch").glob(".staging-*"))

    # the same job, never interrupted (the CLI path on another copy), is byte for byte the same output
    base = run_batch(
        project_b.paths,
        BatchRequest(case=CASE, candidate=project.iforest, input_path=inp, chunk_rows=CHUNK_ROWS),
    )
    assert base.state == "completed" and base.output_manifest is not None
    want = read_manifest(base.output_manifest)
    got = read_manifest(published_dir(project.paths, key) / "manifest.json")
    assert (got.job_key, got.output_digest, got.chunk_digests, got.row_ids_digest) == (
        want.job_key,
        want.output_digest,
        want.chunk_digests,
        want.row_ids_digest,
    )


def _job(paths: FactoryPaths, key: str) -> Any:
    from mlops_factory.batch.job import load_job

    job = load_job(paths.control_db, key)
    assert job is not None
    return job


# ----------------------------------------------------------------------------- J05-S1: cancel, kill switch


def test_cancelled_workflow_gives_the_job_up_and_resumes_without_duplicates(
    server: str, project: Project, tmp_path: Path
) -> None:
    inp = make_input(project.root, tmp_path / "in.parquet", offset=3)
    ids = input_ids(inp)
    queue = f"j05-cancel-{tmp_path.name}"
    kw = request_kw(project, inp, heartbeat_s=20)
    entered = {"n": 0}
    blocked = {"in": False}

    def before(step: str, stop: Any) -> None:
        if step != "chunk":
            return
        entered["n"] += 1
        if entered["n"] == 3:  # hold the third chunk until the cancel reaches this activity
            blocked["in"] = True
            assert stop.wait(60), "the cancel never reached the running chunk"

    async def scenario() -> tuple[BatchRunResult, BatchRunResult, str, dict[str, Any]]:
        client = await wk.connect(server)
        acts = BatchActivities(project.root, probe=Probe(before=before))
        async with running_worker(project.root, server, queue, activities=acts):
            request, first = await submit_batch(client, project.paths, task_queue=queue, **kw)
            key = job_key_of(request.job)
            await _until(lambda: blocked["in"], what="the third chunk")
            assert committed(project.paths, key) == [0, 1]
            await client.get_workflow_handle(first.workflow_id).cancel()
            cancelled = await wait_result(client, first.workflow_id, timeout=120)
            midway = job_row(project.paths, key)

            # nothing of the interrupted chunk was written; the job was given up, resumable
            assert midway["state"] == "failed" and midway["last_error"] == "workflow_cancelled"
            assert committed(project.paths, key) == [0, 1]
            assert not published_dir(project.paths, key).exists() and manifest_files(project.paths) == []
            entered["n"] = 100  # later chunks are not held
            _req, again = await submit_batch(client, project.paths, task_queue=queue, **kw)
            assert again.disposition == "resumed" and again.workflow_id == first.workflow_id
            done = await wait_result(client, first.workflow_id, timeout=240)
        return cancelled, done, key, midway

    cancelled, done, key, _midway = asyncio.run(scenario())
    assert cancelled.state == "cancelled" and cancelled.reason == "workflow_cancelled"
    assert done.state == "completed" and done.resumed and done.chunks_reused == 2 and done.chunks_run == 2
    assert output_ids(project.paths, key) == ids  # no duplicate, none missing
    started = [c for k, c in events_of(project.paths, key) if k == "chunk_started"]
    assert started.count(0) == 1 and started.count(1) == 1 and started.count(2) == 2
    verify_published(project.paths, _job(project.paths, key))


def test_cancel_of_the_job_is_final_publishes_nothing_and_is_not_resumed(
    server: str, project: Project, tmp_path: Path
) -> None:
    inp = make_input(project.root, tmp_path / "in.parquet", offset=4)
    queue = f"j05-jobcancel-{tmp_path.name}"
    kw = request_kw(project, inp, heartbeat_s=20)
    state: dict[str, Any] = {"n": 0, "answer": None}

    def before(step: str, stop: Any) -> None:
        if step == "chunk":
            state["n"] += 1
            if state["n"] == 2:  # while the live owner is about to score its second chunk
                state["answer"] = cancel_batch(project.paths, state["key"])

    async def scenario() -> tuple[BatchRunResult, Any, str]:
        client = await wk.connect(server)
        acts = BatchActivities(project.root, probe=Probe(before=before))
        async with running_worker(project.root, server, queue, activities=acts):
            request = await asyncio.to_thread(build_request, project.paths, **kw)
            state["key"] = job_key_of(request.job)
            outcome = await start_batch_workflow(client, request, task_queue=queue)
            result = await wait_result(client, outcome.workflow_id, timeout=120)
            again = await start_batch_workflow(client, request, task_queue=queue)
        return result, again, state["key"]

    result, again, key = asyncio.run(scenario())
    assert state["answer"] == "cancel_requested"  # a live owner accepted it
    assert result.state == "cancelled" and result.reason == "job_cancelled"
    assert job_row(project.paths, key)["state"] == "cancelled"
    assert not published_dir(project.paths, key).exists() and manifest_files(project.paths) == []
    assert committed(project.paths, key) == [0]  # the chunk before the cancel stays a checkpoint, no more
    # a cancelled job is final: the same request is answered, not resumed, and nothing runs
    assert again.disposition == "existing_finished" and again.reason == "job_cancelled"
    assert [c for k, c in events_of(project.paths, key) if k == "chunk_started"] == [0]
    final = run_batch(
        project.paths,
        BatchRequest(case=CASE, candidate=project.iforest, input_path=inp, chunk_rows=CHUNK_ROWS),
    )
    assert final.state == "cancelled" and final.output_manifest is None  # the CLI agrees


def test_kill_switch_stops_the_run_resumable_not_as_success(
    server: str, project: Project, tmp_path: Path
) -> None:
    from mlops_factory.control.budget import STOP_FLAG, Budget
    from mlops_factory.control.ledger import Ledger

    inp = make_input(project.root, tmp_path / "in.parquet", offset=5)
    ids = input_ids(inp)
    queue = f"j05-stop-{tmp_path.name}"
    kw = request_kw(project, inp, heartbeat_s=20)
    seen = {"n": 0}

    def before(step: str, stop: Any) -> None:
        if step == "chunk":
            seen["n"] += 1
            if seen["n"] == 2:  # `make stop` while the second chunk runs
                with Ledger(project.paths.control_db) as led:
                    Budget(led).set_flag(STOP_FLAG, "1", actor="test", reason="j05 kill switch")

    async def scenario() -> tuple[BatchRunResult, BatchRunResult, str]:
        client = await wk.connect(server)
        acts = BatchActivities(project.root, probe=Probe(before=before))
        async with running_worker(project.root, server, queue, activities=acts):
            request, first = await submit_batch(client, project.paths, task_queue=queue, **kw)
            key = job_key_of(request.job)
            stopped = await wait_result(client, first.workflow_id, timeout=120)
            assert job_row(project.paths, key)["state"] == "failed"  # given up, resumable
            assert job_row(project.paths, key)["last_error"] == "kill_switch"
            with Ledger(project.paths.control_db) as led:
                Budget(led).set_flag(STOP_FLAG, "0", actor="test", reason="j05 resume")
            _req, again = await submit_batch(client, project.paths, task_queue=queue, **kw)
            assert again.disposition == "resumed"
            done = await wait_result(client, first.workflow_id, timeout=240)
        return stopped, done, key

    stopped, done, key = asyncio.run(scenario())
    assert stopped.state == "stopped" and stopped.reason == "kill_switch"  # never "completed"
    assert committed(project.paths, key) == [0, 1, 2, 3]
    assert done.state == "completed" and done.chunks_reused == 2
    assert output_ids(project.paths, key) == ids


# ----------------------------------------------------------------------------- idempotency and identity


def test_same_request_is_the_same_workflow_and_a_finished_job_is_not_run_again(
    server: str, project: Project, tmp_path: Path
) -> None:
    inp = make_input(project.root, tmp_path / "in.parquet", offset=6)
    ids = input_ids(inp)
    queue = f"j05-same-{tmp_path.name}"
    kw = request_kw(project, inp, heartbeat_s=20)

    async def scenario() -> tuple[str, BatchRunResult, str]:
        client = await wk.connect(server)
        async with running_worker(project.root, server, queue):
            request, first = await submit_batch(client, project.paths, task_queue=queue, **kw)
            wid, key = first.workflow_id, job_key_of(request.job)
            assert wid == workflow_id_of(request) and first.disposition == "started"
            _r, twin = await submit_batch(client, project.paths, task_queue=queue, **kw)
            assert twin.workflow_id == wid and twin.disposition in ("existing_running", "existing_finished")
            assert twin.run_id == first.run_id  # the SAME run, not a second one
            result = await wait_result(client, wid, timeout=240)
            # metadata is not identity: another request id and another attempt are the same workflow
            _r, meta = await submit_batch(
                client, project.paths, task_queue=queue, request_id="req-other", **kw
            )
            assert meta.disposition == "existing_finished" and meta.run_id == first.run_id
            # a forged start: another identity under THIS id is refused with 409 semantics, nothing starts
            forged = request.model_copy(update={"case": "fraud_demo"})
            with pytest.raises(BatchConflict) as err:
                await start_batch_workflow(client, forged, workflow_id=wid, task_queue=queue)
            assert err.value.http_status == 409 and err.value.code == "request_conflict"
            runs = [w async for w in client.list_workflows(f'WorkflowId="{wid}"')]
            assert len(runs) == 1
        return wid, result, key

    wid, result, key = asyncio.run(scenario())
    assert result.state == "completed" and result.chunks_run == N_ROWS // CHUNK_ROWS and not result.resumed
    jobs = db_rows(project.paths, "SELECT job_key, attempt FROM batch_jobs")
    assert [(j["job_key"], j["attempt"]) for j in jobs] == [(key, 1)]  # one job, one attempt: scored once
    events = events_of(project.paths, key)
    assert events.count(("created", None)) == 1 and ("resumed", None) not in events
    assert [c for k, c in events if k == "chunk_started"] == [0, 1, 2, 3]
    assert output_ids(project.paths, key) == ids
    # the workflow id is the job key's: a request whose job key was changed is another workflow, and its
    # prepare refuses it (the plan is not the job it names) without touching the ledger
    assert wid.startswith("batch-anomaly_demo-") and len(wid) <= 64


def test_a_request_whose_job_is_not_the_plan_is_refused_and_claims_nothing(
    server: str, project: Project, tmp_path: Path
) -> None:
    inp = make_input(project.root, tmp_path / "in.parquet", offset=7)
    queue = f"j05-forged-{tmp_path.name}"
    request = build_request(project.paths, **request_kw(project, inp))
    other = request.model_copy(update={"job": "sha256:" + "ab" * 32})  # a job key the input does not make
    assert workflow_id_of(other) != workflow_id_of(request)

    async def scenario() -> BatchRunResult:
        client = await wk.connect(server)
        async with running_worker(project.root, server, queue):
            outcome = await start_batch_workflow(client, other, task_queue=queue)
            return await wait_result(client, outcome.workflow_id, timeout=120)

    result = asyncio.run(scenario())
    assert result.state == "failed" and result.reason == "job_mismatch"
    assert jobs_in(project.paths) == []  # nothing was claimed
    assert not (project.paths.reports / "batch").exists() or manifest_files(project.paths) == []


# ----------------------------------------------------------------------------- J05-S2: same output


@pytest.mark.timeout(900)
def test_workflow_output_equals_the_cli_and_the_online_predictions(
    server: str, project: Project, project_b: Project, tmp_path: Path
) -> None:
    inp = make_input(project.root, tmp_path / "in.parquet", offset=8, n=100)
    queue = f"j05-equal-{tmp_path.name}"
    kw = request_kw(project, inp, heartbeat_s=20)

    # the CLI path, on another copy of the same project
    cli = run_batch(
        project_b.paths,
        BatchRequest(case=CASE, candidate=project.iforest, input_path=inp, chunk_rows=CHUNK_ROWS),
    )
    assert cli.state == "completed" and cli.output_manifest is not None

    async def scenario() -> tuple[BatchRunResult, str]:
        client = await wk.connect(server)
        async with running_worker(project.root, server, queue):
            request, outcome = await submit_batch(client, project.paths, task_queue=queue, **kw)
            return await wait_result(client, outcome.workflow_id, timeout=240), job_key_of(request.job)

    result, key = asyncio.run(scenario())
    assert result.state == "completed"
    assert key == cli.job_key  # the existing rule names the job: the CLI and the workflow agree on it
    want = read_manifest(cli.output_manifest)
    got = read_manifest(published_dir(project.paths, key) / "manifest.json")
    assert got.output_digest == want.output_digest  # the same output file, byte for byte
    assert got.failed_rows_digest == want.failed_rows_digest
    assert got.chunk_digests == want.chunk_digests and got.code_digest == want.code_digest
    assert got.candidate == want.candidate == project.iforest
    assert result.facts is not None and result.facts.output_digest == want.output_digest
    assert digest_file(published_dir(project.paths, key) / "output.parquet") == want.output_digest

    # the ONLINE serving worker (same candidate, same Predictor) predicts the same values for the same rows
    table = dev_table(project.root).slice(8, 100)
    records = table.drop_columns([ROW_ID]).to_pylist()
    port = _free_port()
    log = tmp_path / "serve.log"
    with log.open("wb") as fh:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "mlops_factory.serving.worker",
                "--candidate",
                project.iforest,
                "--port",
                str(port),
            ],
            stdout=fh,
            stderr=subprocess.STDOUT,
            env={**os.environ, "FACTORY_PROJECT_ROOT": str(project.root)},
        )
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=120.0) as client_http:
            _wait_ready(client_http, proc)
            r = client_http.post(
                "/v1/predict", json={"records": records}, headers={"Idempotency-Key": "j05-s2"}
            )
            assert r.status_code == 200, r.text
            online = r.json()
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(10)
    batch_rows = pq.read_table(published_dir(project.paths, key) / "output.parquet").to_pylist()
    assert [r.pop(ROW_ID) for r in batch_rows] == table.column(ROW_ID).to_pylist()
    assert batch_rows == online["predictions"]  # online == batch, value for value


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_ready(client: httpx.Client, proc: subprocess.Popen[bytes], timeout: float = 600.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        assert proc.poll() is None, f"the serving worker exited early with {proc.returncode}"
        try:
            if client.get("/readyz").status_code == 200:
                return
        except httpx.TransportError:
            pass
        time.sleep(0.2)
    raise AssertionError("the serving worker did not become ready")


def test_failed_rows_coverage_and_tolerance_match_the_cli_and_leak_nothing(
    server: str, project: Project, project_b: Project, tmp_path: Path
) -> None:
    inp = make_input(project.root, tmp_path / "in.parquet", offset=9, bad=True)
    queue = f"j05-failed-{tmp_path.name}"
    set_tolerance(project.root, 0.5)
    set_tolerance(project_b.root, 0.5)
    kw = request_kw(project, inp, heartbeat_s=20)
    cli = run_batch(
        project_b.paths,
        BatchRequest(case=CASE, candidate=project.iforest, input_path=inp, chunk_rows=CHUNK_ROWS),
    )
    assert cli.state == "completed" and cli.failed_rows == 3

    async def scenario() -> tuple[BatchRunResult, str, WorkflowHistory]:
        client = await wk.connect(server)
        async with running_worker(project.root, server, queue):
            request, outcome = await submit_batch(client, project.paths, task_queue=queue, **kw)
            result = await wait_result(client, outcome.workflow_id, timeout=240)
            history = await client.get_workflow_handle(outcome.workflow_id).fetch_history()
            return result, job_key_of(request.job), history

    result, key, history = asyncio.run(scenario())
    assert result.state == "completed" and result.facts is not None
    assert result.facts.n_failed == 3 and result.coverage == pytest.approx(97 / 100)
    got = read_manifest(published_dir(project.paths, key) / "manifest.json")
    want = read_manifest(cli.output_manifest)  # type: ignore[arg-type]
    assert (got.output_digest, got.failed_rows_digest) == (want.output_digest, want.failed_rows_digest)
    failed = json.loads((published_dir(project.paths, key) / "failed_rows.json").read_text())
    assert failed["failed_rows"] == 3 and len(failed["entries"]) == 3
    scored = set(output_ids(project.paths, key))
    failed_ids = {e["row_id"] for e in failed["entries"]}
    assert scored.isdisjoint(failed_ids) and scored | failed_ids == set(input_ids(inp))  # each row, once
    # the raw value of the rejected row appears nowhere: not in the history, the ledger or the files
    ledger = json.dumps(
        [
            db_rows(project.paths, f"SELECT * FROM {t}")
            for t in ("batch_jobs", "batch_chunks", "batch_events")
        ],
        default=str,
    )
    assert MARKER not in history_text(history) and MARKER not in ledger
    assert MARKER not in (published_dir(project.paths, key) / "failed_rows.json").read_text()


def test_over_tolerance_job_ends_tolerance_exceeded_and_publishes_no_output(
    server: str, project: Project, tmp_path: Path
) -> None:
    inp = make_input(project.root, tmp_path / "in.parquet", offset=10, bad=True)
    queue = f"j05-tol-{tmp_path.name}"
    set_tolerance(project.root, 0.0)
    kw = request_kw(project, inp, heartbeat_s=20)

    async def scenario() -> tuple[BatchRunResult, str, Any]:
        client = await wk.connect(server)
        async with running_worker(project.root, server, queue):
            request, outcome = await submit_batch(client, project.paths, task_queue=queue, **kw)
            result = await wait_result(client, outcome.workflow_id, timeout=240)
            again = await start_batch_workflow(client, request, task_queue=queue)
            return result, job_key_of(request.job), again

    result, key, again = asyncio.run(scenario())
    assert result.state == "tolerance_exceeded" and result.reason == "tolerance"
    assert result.facts is not None and result.facts.n_failed == 3 and result.coverage == pytest.approx(0.97)
    assert not published_dir(project.paths, key).exists() and manifest_files(project.paths) == []
    assert (project.paths.reports / "batch-rejected" / key / "failed_rows.json").is_file()
    assert again.disposition == "existing_finished" and again.reason == "tolerance"


# ----------------------------------------------------------------------------- J05-S3 (integration)


def test_chunks_never_overlap_the_history_is_clean_and_replays(
    server: str, project: Project, tmp_path: Path
) -> None:
    inp = make_input(project.root, tmp_path / "in.parquet", offset=11, bad=True)
    set_tolerance(project.root, 0.5)
    queue = f"j05-hist-{tmp_path.name}"
    kw = request_kw(project, inp, heartbeat_s=20)

    async def scenario() -> tuple[BatchRunResult, WorkflowHistory]:
        client = await wk.connect(server)
        async with running_worker(project.root, server, queue):
            _request, outcome = await submit_batch(client, project.paths, task_queue=queue, **kw)
            result = await wait_result(client, outcome.workflow_id, timeout=240)
            history = await client.get_workflow_handle(outcome.workflow_id).fetch_history()
            replayer = Replayer(
                workflows=[BatchInferenceWorkflow],
                data_converter=guarded_data_converter(),
                workflow_runner=SandboxedWorkflowRunner(),
            )
            await replayer.replay_workflow(history)  # the recorded history replays against today's code
            return result, history

    result, history = asyncio.run(scenario())
    assert result.state == "completed"

    # at most one activity of any kind in flight at any time: scheduled -> completed is strictly sequential
    in_flight = 0
    peak = 0
    chunk_activities = 0
    for e in history.events:
        if e.HasField("activity_task_scheduled_event_attributes"):
            in_flight += 1
            peak = max(peak, in_flight)
            if e.activity_task_scheduled_event_attributes.activity_type.name == RUN_NEXT_CHUNK:
                chunk_activities += 1
                attrs = e.activity_task_scheduled_event_attributes
                assert attrs.retry_policy.maximum_attempts == 1  # a chunk is never retried by Temporal
        if (
            e.HasField("activity_task_completed_event_attributes")
            or e.HasField("activity_task_failed_event_attributes")
            or e.HasField("activity_task_canceled_event_attributes")
            or e.HasField("activity_task_timed_out_event_attributes")
        ):
            in_flight -= 1
    assert peak == 1 and in_flight == 0
    assert chunk_activities == N_ROWS // CHUNK_ROWS + 1  # one per chunk, plus the call that finds none left

    # refs, digests, counts and codes only: no row, no row id, no value, no path
    text = history_text(history)
    for forbidden in (MARKER, str(project.root), str(tmp_path), "/Users/", ".parquet", "output.parquet"):
        assert forbidden not in text, forbidden
    sent = payload_text(history)
    assert sent and "snapshot" in sent  # (the payloads were decoded)
    for rid in input_ids(inp):
        assert f'"{rid}"' not in sent  # a row id as a JSON string value
    table = pq.read_table(inp)
    for name in table.column_names:
        if name != ROW_ID:
            assert f'"{name}"' not in text  # not even a column name of the data


def test_chunk_size_is_checked_against_the_profile_on_both_sides(
    server: str, project: Project, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FACTORY_PROFILE", "lite")
    inp = make_input(project.root, tmp_path / "in.parquet", offset=12)
    limit = limits_for("lite").max_chunk_rows
    queue = f"j05-limit-{tmp_path.name}"
    # the client side: a chunk above the profile limit starts nothing (no job, no workflow, no snapshot)
    with pytest.raises(BatchLimitError):
        build_request(project.paths, **request_kw(project, inp, chunk_rows=limit + 1))
    assert not (project.paths.factory / "batch-inputs").exists()
    # the server side: a forged request (built for the standard profile, sent as lite) is refused by prepare
    monkeypatch.setenv("FACTORY_PROFILE", "standard")  # a machine that allows it builds the request ...
    big = build_request(project.paths, **request_kw(project, inp, chunk_rows=limit + 1, profile="standard"))
    monkeypatch.setenv("FACTORY_PROFILE", "lite")  # ... which a lite machine's worker refuses
    forged = big.model_copy(update={"profile": "lite"})
    above = big.model_copy(update={"profile": "extended"})  # and a profile above the machine's is refused too

    async def scenario() -> BatchRunResult:
        client = await wk.connect(server)
        async with running_worker(project.root, server, queue):
            outcome = await start_batch_workflow(client, forged, task_queue=queue)
            return await wait_result(client, outcome.workflow_id, timeout=120)

    result = asyncio.run(scenario())
    assert result.state == "failed" and result.reason == "over_limit"
    assert jobs_in(project.paths) == []

    async def above_scenario() -> BatchRunResult:
        client = await wk.connect(server)
        async with running_worker(project.root, server, queue + "-above"):
            outcome = await start_batch_workflow(client, above, task_queue=queue + "-above")
            return await wait_result(client, outcome.workflow_id, timeout=120)

    over = asyncio.run(above_scenario())
    assert over.state == "failed" and over.reason == "over_limit" and jobs_in(project.paths) == []


def test_a_live_training_defers_the_chunks_until_it_is_released(
    server: str, project: Project, tmp_path: Path
) -> None:
    inp = make_input(project.root, tmp_path / "in.parquet", offset=13)
    ids = input_ids(inp)
    queue = f"j05-lease-{tmp_path.name}"
    kw = request_kw(project, inp, heartbeat_s=20, defer_s=1, max_deferrals=60)
    training = exclusive.acquire(project.paths, "training", detail="a training of this project")

    async def scenario() -> tuple[BatchRunResult, str]:
        client = await wk.connect(server)
        async with running_worker(project.root, server, queue):
            request, outcome = await submit_batch(client, project.paths, task_queue=queue, **kw)
            key = job_key_of(request.job)
            await asyncio.sleep(6)  # several asks, all deferred
            held_state = (committed(project.paths, key), job_row(project.paths, key)["state"])
            attempts = db_rows(project.paths, "SELECT attempts FROM batch_chunks WHERE job_key=?", key)
            assert held_state == ([], "running")  # nothing was scored while the training held the lease
            assert all(a["attempts"] == 0 for a in attempts)  # and no attempt was counted
            assert exclusive.release(project.paths, training)
            result = await wait_result(client, outcome.workflow_id, timeout=240)
            return result, key

    try:
        result, key = asyncio.run(scenario())
    finally:
        exclusive.release(project.paths, training)
    assert result.state == "completed" and result.deferrals >= 3
    assert output_ids(project.paths, key) == ids
    # the lease was taken around every chunk and given back (the training and the batch never overlapped)
    audit = db_rows(project.paths, "SELECT kind FROM events WHERE entity='exclusive' ORDER BY seq")
    kinds = [a["kind"] for a in audit]
    assert kinds.count("refused") >= 3 and kinds.count("acquired") == 1 + N_ROWS // CHUNK_ROWS
    assert exclusive.current_holder(project.paths) is None


def test_waiting_longer_than_the_cap_gives_the_job_up_as_blocked(
    server: str, project: Project, tmp_path: Path
) -> None:
    inp = make_input(project.root, tmp_path / "in.parquet", offset=14)
    queue = f"j05-blocked-{tmp_path.name}"
    kw = request_kw(project, inp, heartbeat_s=20, defer_s=1, max_deferrals=2)
    training = exclusive.acquire(project.paths, "training", detail="a long training")

    async def scenario() -> tuple[BatchRunResult, Any]:
        client = await wk.connect(server)
        async with running_worker(project.root, server, queue):
            request, outcome = await submit_batch(client, project.paths, task_queue=queue, **kw)
            result = await wait_result(client, outcome.workflow_id, timeout=120)
            return result, request

    try:
        result, request = asyncio.run(scenario())
    finally:
        exclusive.release(project.paths, training)
    assert result.state == "failed" and result.reason == "blocked" and result.deferrals == 3
    row = job_row(project.paths, job_key_of(request.job))
    assert row["state"] == "failed" and row["last_error"] == "blocked"  # resumable, nothing scored
    assert committed(project.paths, job_key_of(request.job)) == []


# ----------------------------------------------------------------------------- input snapshot


def test_a_bad_input_starts_nothing(project: Project, tmp_path: Path) -> None:
    bad = tmp_path / "bad.parquet"
    pq.write_table(pa.table({ROW_ID: ["a", "a"], "x": [1.0, 2.0]}), bad)  # duplicate row ids
    with pytest.raises(BatchRequestError):
        build_request(project.paths, **request_kw(project, bad))
    inputs = project.paths.factory / "batch-inputs"
    assert not inputs.exists() or list(inputs.iterdir()) == []  # the refused snapshot was removed again
    assert jobs_in(project.paths) == []  # no job was created


def test_the_snapshot_is_content_addressed_private_and_the_job_input(
    project: Project, tmp_path: Path
) -> None:
    inp = make_input(project.root, tmp_path / "in.parquet", offset=15)
    req = build_request(project.paths, **request_kw(project, inp))
    staged = project.paths.factory / "batch-inputs" / f"{req.snapshot[len('sha256:') :]}.parquet"
    assert staged.is_file() and digest_file(staged) == req.snapshot == digest_file(inp)
    assert staged.stat().st_mode & 0o077 == 0  # the owner only: it may hold customer data
    assert read_input(staged).digest == req.snapshot
    inp.write_bytes(b"changed afterwards")  # the user's file changes: the job's input does not
    assert digest_file(staged) == req.snapshot
    assert build_request(project.paths, **request_kw(project, staged)).job == req.job  # same bytes, same job


# ----------------------------------------------------------------------------- the command


def test_the_submit_command_runs_the_workflow_and_prints_counts_and_digests_only(
    server: str, project: Project, project_b: Project, tmp_path: Path
) -> None:
    inp = make_input(project.root, tmp_path / "in.parquet", offset=16, bad=True)
    set_tolerance(project.root, 0.5)
    set_tolerance(project_b.root, 0.5)
    queue = f"j05-cli-{tmp_path.name}"
    cli = run_batch(
        project_b.paths,
        BatchRequest(case=CASE, candidate=project.iforest, input_path=inp, chunk_rows=CHUNK_ROWS),
    )
    base = [
        sys.executable,
        "-m",
        "mlops_factory.batch.cli",
        "submit",
        "--case",
        CASE,
        "--candidate",
        project.iforest,
        "--input",
        str(inp),
        "--chunk-rows",
        str(CHUNK_ROWS),
        "--address",
        server,
        "--task-queue",
        queue,
    ]

    def submit(*extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [*base, *extra],
            env={**os.environ, "FACTORY_PROJECT_ROOT": str(project.root)},
            cwd=project.root,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )

    async def scenario() -> tuple[subprocess.CompletedProcess[str], subprocess.CompletedProcess[str]]:
        async with running_worker(project.root, server, queue):
            first = await asyncio.to_thread(submit, "--wait", "--timeout", "240")
            again = await asyncio.to_thread(submit)
            return first, again

    first, again = asyncio.run(scenario())
    assert first.returncode == 0, first.stderr
    doc = json.loads(first.stdout)
    assert doc["state"] == "completed" and doc["disposition"] == "started" and doc["attempt"] == 1
    assert doc["job_key"] == cli.job_key  # the same job the CLI path names
    want = read_manifest(cli.output_manifest)  # type: ignore[arg-type]
    assert doc["output_digest"] == want.output_digest and doc["rows"] == N_ROWS and doc["failed_rows"] == 3
    assert doc["coverage"] == pytest.approx(0.97) and doc["chunks_run"] == N_ROWS // CHUNK_ROWS
    # what it prints is counts, digests and codes: no row id, no raw value
    assert MARKER not in first.stdout + first.stderr
    for rid in input_ids(inp):
        assert f'"{rid}"' not in first.stdout
    # the same command again finds the finished job and runs nothing
    assert again.returncode == 0, again.stderr
    twin = json.loads(again.stdout)
    assert twin["disposition"] == "existing_finished" and twin["manifest_digest"] == doc["manifest_digest"]
    assert [c for k, c in events_of(project.paths, doc["job_key"]) if k == "chunk_started"] == [0, 1, 2, 3]


# ----------------------------------------------------------------------------- review round


def test_the_kill_switch_stops_a_running_chunk_within_seconds_on_the_pipeline_worker(
    server: str, project: Project, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`make stop` while chunk 2 runs: the run ends `stopped` within seconds, not after the chunk. The worker
    is the real pipeline worker (`worker.serve`, with the batch workflow registered by `build_worker`)."""
    from mlops_factory.control.budget import STOP_FLAG, Budget
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.orchestration import batch as ob

    inp = make_input(project.root, tmp_path / "in.parquet", offset=17)
    ids = input_ids(inp)
    queue = f"j05-live-stop-{tmp_path.name}"
    kw = request_kw(
        project, inp, heartbeat_s=20
    )  # a heartbeat only every ~7 s: the stop must not wait for it
    state: dict[str, Any] = {"n": 0, "inside": False, "stop_seen": False}

    def before(step: str, stop: Any) -> None:
        if step != "chunk":
            return
        state["n"] += 1
        if state["n"] == 2:  # a long chunk: it only ends when it is asked to stop (or after 30 s)
            state["inside"] = True
            state["stop_seen"] = stop.wait(30)

    real = ob.batch_registrations
    monkeypatch.setattr(wk, "batch_registrations", lambda root, **k: real(root, probe=Probe(before=before)))

    async def scenario() -> tuple[BatchRunResult, float, BatchRunResult]:
        client = await wk.connect(server)
        stop, ready = asyncio.Event(), asyncio.Event()
        task = asyncio.create_task(
            wk.serve(
                project.root,
                server,
                task_queue=queue,
                stop=stop,
                ready=ready,
                bridge_interval=0.5,
                register=False,
            )
        )
        await asyncio.wait_for(ready.wait(), 60)
        try:
            request, first = await submit_batch(client, project.paths, task_queue=queue, **kw)
            key = state["key"] = job_key_of(request.job)
            await _until(lambda: state["inside"], what="the second chunk")
            with Ledger(project.paths.control_db) as led:
                Budget(led).set_flag(STOP_FLAG, "1", actor="test", reason="make stop")
            t0 = time.monotonic()
            stopped = await wait_result(client, first.workflow_id, timeout=60)
            waited = time.monotonic() - t0
            assert job_row(project.paths, key)["state"] == "failed"
            assert job_row(project.paths, key)["last_error"] == "kill_switch"
            assert committed(project.paths, key) == [0]  # the chunk that was stopped wrote nothing
            with Ledger(project.paths.control_db) as led:
                Budget(led).set_flag(STOP_FLAG, "0", actor="test", reason="resume")
            state["n"] = 100
            _req, again = await submit_batch(client, project.paths, task_queue=queue, **kw)
            assert again.disposition == "resumed"
            done = await wait_result(client, first.workflow_id, timeout=240)
            return stopped, waited, done
        finally:
            stop.set()
            await asyncio.wait_for(task, 60)

    stopped, waited, done = asyncio.run(scenario())
    assert state["stop_seen"]  # the chunk was stopped by the activity itself (the stop event), not timed out
    assert stopped.state == "stopped" and stopped.reason == "kill_switch"
    assert waited < 15, waited  # seconds (the chunk would otherwise hold for 30 s), never after the chunk
    assert done.state == "completed" and done.chunks_reused == 1
    assert output_ids(project.paths, state["key"]) == ids


def test_a_cancel_during_finish_reports_the_job_that_was_published(
    server: str, project: Project, tmp_path: Path
) -> None:
    inp = make_input(project.root, tmp_path / "in.parquet", offset=40, n=50)
    ids = input_ids(inp)
    queue = f"j05-fincancel-{tmp_path.name}"
    kw = request_kw(project, inp, heartbeat_s=20)
    state = {"in": False}

    def before(step: str, stop: Any) -> None:
        if step == "finish":
            state["in"] = True
            stop.wait(60)  # until the workflow cancel reaches the activity; then finish goes on and publishes

    async def scenario() -> tuple[BatchRunResult, str]:
        client = await wk.connect(server)
        acts = BatchActivities(project.root, probe=Probe(before=before))
        async with running_worker(project.root, server, queue, activities=acts):
            request, outcome = await submit_batch(client, project.paths, task_queue=queue, **kw)
            await _until(lambda: state["in"], what="finish")
            await client.get_workflow_handle(outcome.workflow_id).cancel()
            return await wait_result(client, outcome.workflow_id, timeout=120), job_key_of(request.job)

    result, key = asyncio.run(scenario())
    assert job_row(project.paths, key)["state"] == "completed"  # the finish was not interrupted: it published
    assert manifest_files(project.paths) == [published_dir(project.paths, key) / "manifest.json"]
    # so that is what the run reports: never "cancelled" for a job that completed and was published
    assert result.state == "completed" and result.reason == "completed"
    assert result.facts is not None and result.facts.state == "completed" and result.facts.manifest_digest
    assert output_ids(project.paths, key) == ids
    verify_published(project.paths, _job(project.paths, key))


def test_the_history_per_chunk_stays_within_the_budget_that_bounds_every_job(
    server: str, project: Project, tmp_path: Path
) -> None:
    from mlops_factory.batch.limits import (
        EVENTS_PER_CHUNK_BUDGET,
        HISTORY_EVENT_LIMIT,
        MAX_CHUNKS,
        history_events_bound,
    )

    inp = make_input(project.root, tmp_path / "in.parquet", offset=18, n=40)
    queue = f"j05-events-{tmp_path.name}"
    kw = request_kw(project, inp, heartbeat_s=20, chunk_rows=1)  # 40 chunks of one row

    async def scenario() -> tuple[BatchRunResult, int]:
        client = await wk.connect(server)
        async with running_worker(project.root, server, queue):
            _req, outcome = await submit_batch(client, project.paths, task_queue=queue, **kw)
            result = await wait_result(client, outcome.workflow_id, timeout=300)
            history = await client.get_workflow_handle(outcome.workflow_id).fetch_history()
            return result, len(history.events)

    result, events = asyncio.run(scenario())
    assert result.state == "completed" and result.chunks_run == 40
    per_chunk = events / 40
    assert per_chunk <= EVENTS_PER_CHUNK_BUDGET, per_chunk  # the constant the bound is computed from
    # so the longest job the limits allow (MAX_CHUNKS chunks, all deferrals) fits with a wide margin
    assert per_chunk * (MAX_CHUNKS + 120) < HISTORY_EVENT_LIMIT / 2
    assert history_events_bound(MAX_CHUNKS) < HISTORY_EVENT_LIMIT / 2


def test_a_finished_job_found_by_a_new_run_reports_its_chunks_as_reused(
    server: str, project: Project, tmp_path: Path
) -> None:
    inp = make_input(project.root, tmp_path / "in.parquet", offset=19)
    queue = f"j05-found-{tmp_path.name}"
    kw = request_kw(project, inp, heartbeat_s=20)
    cli = run_batch(
        project.paths,
        BatchRequest(case=CASE, candidate=project.iforest, input_path=inp, chunk_rows=CHUNK_ROWS),
    )
    assert cli.state == "completed"

    async def scenario() -> BatchRunResult:
        client = await wk.connect(server)
        async with running_worker(project.root, server, queue):
            _req, outcome = await submit_batch(client, project.paths, task_queue=queue, **kw)
            return await wait_result(client, outcome.workflow_id, timeout=120)

    result = asyncio.run(scenario())
    assert result.state == "completed" and result.facts is not None
    assert result.chunks_run == 0 and result.chunks_reused == N_ROWS // CHUNK_ROWS  # nothing was scored again
    assert result.facts.output_digest == read_manifest(cli.output_manifest).output_digest  # type: ignore[arg-type]
    assert events_of(project.paths, cli.job_key).count(("created", None)) == 1
