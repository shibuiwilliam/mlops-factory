"""V04 (integration): asynchronous inference jobs on a REAL local Temporal dev server, REAL serving workers
(the same app and prediction records as `serving.worker`, under Uvicorn in threads), the REAL router and REAL
trained candidates (an anomaly isolation forest / robust-distance baseline: scikit-learn; the NLP MiniLM
candidate: PyTorch with the project's stand-in encoder). Synthetic fixtures: structure checks only, never
performance evidence.

V04-S1: a job is not made twice for one idempotency key (one workflow, one prediction), a cancel and an expiry
        stay in the state, and a prediction record that cannot be made durable never completes a job: the job
        fails with the 503-equivalent. A worker that dies after the router answered resumes on the next worker
        by repeating the job's key (the prediction is replayed, not made again); a workflow lost with its job
        left over is failed explicitly by `recover`.
V04-S2: the same records through the online route, through a job and through a batch run give the same
        predictions, for a scikit-learn candidate and a PyTorch candidate. A job is answered by ONE release
        also while the route switches Blue/Green in between (it resumes on the retained release, never on the
        new one; when the retained release is gone it fails, it is not moved), and a job takes no model of its
        own: the workers are the two slots that exist.
Plus: a live training holds a job back (the compute lease), the history holds no record and no prediction and
replays, and the registrations do not clash with the pipeline worker's.

Servers, workers and threads live under tmp dirs on free high ports (never 7233/8233, never the real
`.factory`) and are stopped in finalizers. A missing `temporal` binary FAILS these tests (not a skip).
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import dataclasses
import fcntl
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import psutil
import pyarrow.parquet as pq
import pytest
import uvicorn
from temporalio.client import Client, WorkflowExecutionStatus, WorkflowHistory
from temporalio.worker import Replayer, Worker
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner

from mlops_factory.approval.tokens import register_actor
from mlops_factory.batch.run import run_batch
from mlops_factory.cases.anomaly_demo import features as ft
from mlops_factory.cases.anomaly_demo.candidate import freeze_candidate as anomaly_freeze
from mlops_factory.cases.nlp_demo.builder import batch_input as nlp_batch_input
from mlops_factory.cases.nlp_demo.builder import build_requests as nlp_requests
from mlops_factory.cases.nlp_demo.candidate import freeze_candidate as nlp_freeze
from mlops_factory.contracts.base import Role
from mlops_factory.interfaces.batch import BatchRequest
from mlops_factory.orchestration import runtime as rt
from mlops_factory.orchestration.batch import batch_registrations
from mlops_factory.orchestration.inference import (
    WORKFLOW_NAME,
    InferenceActivities,
    InferenceJobWorkflow,
    InferenceSettings,
    RunOutcome,
    TemporalSubmitter,
    build_inference_worker,
    connect,
    idempotency_key_for,
    inference_registrations,
    workflow_id_for,
)
from mlops_factory.orchestration.payloads import guarded_data_converter
from mlops_factory.orchestration.worker import PipelineActivities
from mlops_factory.paths import FactoryPaths
from mlops_factory.runtime import exclusive
from mlops_factory.runtime.router import RetainedRelease, publish_route
from mlops_factory.serving.app import create_app
from mlops_factory.serving.jobs import (
    ActorTokenAuthenticator,
    JobLimits,
    JobService,
    JobStore,
)
from mlops_factory.serving.loader import LoadedCandidate, load_predictor
from mlops_factory.serving.records import PredictionStore, ReleaseRef, bundle_summary_fields
from mlops_factory.serving.worker import bind_listener, build_config
from mlops_factory.testing import anomaly_demo as anomaly_project
from mlops_factory.testing import nlp_demo as nlp_project
from mlops_factory.testing.kits.release import Faulty, RouterThread, free_ports
from mlops_factory.tracking.env import merge_no_proxy

pytestmark = [pytest.mark.timeout(900)]

ROOT = Path(__file__).resolve().parents[2]
LOOPBACK = "127.0.0.1"
ROW_ID = "row_id"
DONE = ("succeeded", "failed", "cancelled", "expired")
FAST = InferenceSettings(attempts=3, attempt_s=90, heartbeat_s=6, backoff_s=1)


# ----------------------------------------------------------------------------- the dev server


def _free_ports(n: int) -> list[int]:
    socks: list[socket.socket] = []
    ports: list[int] = []
    try:
        while len(ports) < n:
            s = socket.socket()
            s.bind((LOOPBACK, 0))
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
def server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    try:
        rt.resolve_binary(rt.layout_for(ROOT / ".factory").tools)
    except rt.TemporalRuntimeError as exc:
        pytest.fail(f"V04 integration tests need the `temporal` CLI (Homebrew) on PATH: {exc}", pytrace=False)
    mp = pytest.MonkeyPatch()
    mp.setenv("no_proxy", merge_no_proxy(None))
    mp.setenv("NO_PROXY", merge_no_proxy(None))
    factory = tmp_path_factory.mktemp("v04-temporal") / ".factory"
    factory.mkdir(parents=True)
    grpc_port, ui_port = _free_ports(2)
    try:
        handle = rt.start_server(factory, grpc_port=grpc_port, ui_port=ui_port)
        yield handle.address
    finally:
        _kill_recorded_server(factory)
        mp.undo()


# ----------------------------------------------------------------------------- the trained projects


@dataclasses.dataclass(frozen=True)
class Template:
    root: Path
    candidates: dict[str, str]  # model name -> candidate digest


def _build_anomaly(base: Path) -> Template:
    root = anomaly_project.make_project(base)
    anomaly_project.stage_inputs(root)
    store = anomaly_project.local_store(root)
    anomaly_project.train(root, store)
    kw = {"request_id": "req-v04", "budget_reservation_id": "res-v04"}
    return Template(root, {m: anomaly_freeze(root, m, store, **kw).digest for m in ("baseline", "iforest")})


def _build_nlp(base: Path) -> Template:
    root = nlp_project.make_project(base)
    nlp_project.stage_inputs(root)
    store = nlp_project.local_store(root)
    nlp_project.train(root, store)
    kw = {"request_id": "req-v04", "budget_reservation_id": "res-v04"}
    return Template(root, {"minilm": nlp_freeze(root, "minilm", store, **kw).digest})


def _shared(name: str, build: Callable[[Path], Template], factory: pytest.TempPathFactory) -> Template:
    """One trained project per session: under xdist the workers share it (built once, under a lock)."""
    run_id = os.environ.get("PYTEST_XDIST_TESTRUNUID")
    if not run_id:
        return build(factory.mktemp(f"v04-{name}"))
    shared = factory.getbasetemp().parent / f"v04-{name}-template-{run_id}"
    shared.mkdir(exist_ok=True)
    with (shared / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = shared / "template.json"
        if marker.is_file():
            doc = json.loads(marker.read_text())
            return Template(Path(doc["root"]), doc["candidates"])
        t = build(shared / "build")
        marker.write_text(json.dumps({"root": str(t.root), "candidates": t.candidates}))
        return t


@pytest.fixture(scope="module")
def anomaly_template(tmp_path_factory: pytest.TempPathFactory) -> Template:
    return _shared("anomaly_demo", _build_anomaly, tmp_path_factory)


@pytest.fixture(scope="module")
def nlp_template(tmp_path_factory: pytest.TempPathFactory) -> Template:
    return _shared("nlp_demo", _build_nlp, tmp_path_factory)


# ----------------------------------------------------------------------------- the serving world


class FaultyRecorder:
    """The worker's `PredictionStore` with an injectable failure of the durable record (the store cannot be
    written): the next `fail_next` records raise, like a locked or full database."""

    def __init__(self, inner: PredictionStore) -> None:
        self.inner = inner
        self.fail_next = 0
        self.fail_always = False

    @property
    def release(self) -> ReleaseRef:
        return self.inner.release

    def bind(self, info: Any) -> None:
        self.inner.bind(info)

    def check_outputs(self, outputs: Sequence[Mapping[str, Any]]) -> None:
        self.inner.check_outputs(outputs)

    def reserve(self, *args: Any, **kwargs: Any) -> Any:
        return self.inner.reserve(*args, **kwargs)

    def record(self, outcome: Any) -> None:
        from mlops_factory.serving.app import RecordUnavailable

        if self.fail_always or self.fail_next > 0:
            self.fail_next = max(0, self.fail_next - 1)
            raise RecordUnavailable("injected: the record store cannot be written")
        self.inner.record(outcome)

    def fail(self, res: Any, **kwargs: Any) -> bool:
        return self.inner.fail(res, **kwargs)

    def done(self, res: Any) -> None:
        self.inner.done(res)


class Host:
    """One serving worker (the app of `serving.worker`, its prediction records) that also hosts `/v1/jobs`."""

    def __init__(
        self, paths: FactoryPaths, loaded: LoadedCandidate, service: JobService | None, port: int
    ) -> None:
        self.port = port
        self.loaded = loaded
        self.candidate = loaded.candidate
        self.faulty = Faulty(loaded.predictor)
        release = ReleaseRef.single(
            loaded.predictor.info,
            artifact_digest=loaded.object_digest,
            bundle=loaded.object_digest,
            summary_fields=bundle_summary_fields(loaded.bundle_dir),
        )
        self.store = PredictionStore.open(paths.control_db, release, record_timeout_s=2.0, timeout_s=10.0)
        self.recorder = FaultyRecorder(self.store)
        self.failed: str | None = None

        def on_fatal(reason: str) -> None:
            self.failed = reason
            self.server.should_exit = True

        app = create_app(
            self.faulty, timeout_s=10.0, recorder=self.recorder, warm_up=True, on_fatal=on_fatal, jobs=service
        )
        self.sock = bind_listener(LOOPBACK, port)
        self.server = uvicorn.Server(build_config(app, LOOPBACK, port, timeout_s=10.0, log_level="warning"))
        self.thread = threading.Thread(
            target=self.server.run, kwargs={"sockets": [self.sock]}, name=f"host-{port}", daemon=True
        )
        self.thread.start()
        deadline = time.monotonic() + 180
        while True:
            assert self.failed is None, self.failed
            try:
                if httpx.get(self.url + "/readyz", trust_env=False, timeout=5).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            assert time.monotonic() < deadline, "the worker did not become ready"
            time.sleep(0.1)
        self.base_calls = self.faulty.calls  # the warm-up predicted too

    @property
    def url(self) -> str:
        return f"http://{LOOPBACK}:{self.port}"

    @property
    def release_id(self) -> str:
        return self.store.release.release_id

    @property
    def predictions_made(self) -> int:
        return self.faulty.calls - self.base_calls

    def alive(self) -> bool:
        return self.thread.is_alive()

    def kill(self) -> None:
        """Abruptly: stop accepting, close the connections, do not wait for anything (like a crash)."""
        self.server.force_exit = True
        self.server.should_exit = True
        self.sock.close()
        self.thread.join(30)

    def stop(self) -> None:
        if self.thread.is_alive():
            self.server.should_exit = True
            self.thread.join(15)
            if self.thread.is_alive():
                self.server.force_exit = True
                self.thread.join(15)
        with contextlib.suppress(Exception):
            self.sock.close()
        self.store.close()


class WorkerThread:
    """The job workflow's Temporal worker (workflow + activities) in a thread of its own."""

    def __init__(self, root: Path, address: str, queue: str, acts: InferenceActivities) -> None:
        self.root, self.address, self.queue, self.acts = root, address, queue, acts
        self.ready = threading.Event()
        self.error: BaseException | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Event | None = None
        self.thread = threading.Thread(target=self._main, name="v04-worker", daemon=True)

    def _main(self) -> None:
        try:
            asyncio.run(self._amain())
        except BaseException as exc:  # noqa: BLE001 - surfaced by `start`
            self.error = exc
            self.ready.set()

    async def _amain(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        client = await connect(self.address)
        async with build_inference_worker(client, self.root, task_queue=self.queue, activities=self.acts):
            self.ready.set()
            await self._stop.wait()

    def start(self) -> WorkerThread:
        self.thread.start()
        assert self.ready.wait(60), "the worker did not start"
        assert self.error is None, repr(self.error)
        return self

    def stop(self) -> None:
        if self._loop is not None and self._stop is not None and self.thread.is_alive():
            self._loop.call_soon_threadsafe(self._stop.set)
            self.thread.join(30)


@dataclasses.dataclass
class Env:
    root: Path
    paths: FactoryPaths
    case: str
    address: str
    queue: str
    hosts: list[Host]
    router: RouterThread
    store: JobStore
    tokens: dict[str, str]
    cleanup: contextlib.ExitStack
    worker: WorkerThread | None = None

    @property
    def api(self) -> Host:
        return self.hosts[0]

    def client(self, host: Host | None = None, actor: str = "alice") -> httpx.Client:
        c = httpx.Client(
            base_url=(host or self.api).url,
            trust_env=False,
            timeout=60.0,
            headers={"Authorization": f"Bearer {self.tokens[actor]}"},
        )
        self.cleanup.callback(c.close)
        return c

    def start_worker(self, **kw: Any) -> WorkerThread:
        acts = InferenceActivities(
            self.root, router_url=self.router.url, store=self.store, training_wait_s=60.0, **kw
        )
        self.worker = WorkerThread(self.root, self.address, self.queue, acts).start()
        self.cleanup.callback(self.worker.stop)
        return self.worker

    def route(self, host: Host, generation: int, retained: Sequence[Host] = ()) -> None:
        publish_route(
            self.paths,
            case=self.case,
            generation=generation,
            release_id=host.release_id,
            candidate=host.candidate,
            upstream=f"http://{LOOPBACK}:{host.port}",
            expected_generation=None if generation == 1 else generation - 1,
            retained=[
                RetainedRelease(
                    release_id=h.release_id, candidate=h.candidate, upstream=f"http://{LOOPBACK}:{h.port}"
                )
                for h in retained
            ],
        )

    def control_rows(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        conn = sqlite3.connect(self.paths.control_db)
        conn.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in conn.execute(sql, args)]
        finally:
            conn.close()


def _copy(template: Template, dest: Path) -> Path:
    root = dest / "proj"
    shutil.copytree(template.root, root, symlinks=True)
    return root


def make_env(
    template: Template,
    case: str,
    server: str,
    tmp_path: Path,
    *,
    models: Sequence[str],
    limits: JobLimits | None = None,
    settings: InferenceSettings = FAST,
    worker: bool = True,
    **worker_kw: Any,
) -> Env:
    """A project copy with one serving worker per model in `models` (the first is Blue and the route's), the
    router, the job store and (by default) the job workflow's worker. Everything is stopped on cleanup."""
    root = _copy(template, tmp_path)
    paths = FactoryPaths(root)
    queue = "v04-" + uuid.uuid4().hex[:12]  # the server is shared: a queue of its own per world
    stack = contextlib.ExitStack()
    try:
        tokens = {actor: register_actor(paths, actor, Role.service) for actor in ("alice", "bob")}
        store = JobStore.open(paths, limits=limits)
        ports = free_ports(len(models) + 1)
        hosts: list[Host] = []
        for model, port in zip(models, ports, strict=False):
            loaded = load_predictor(paths, template.candidates[model], warmup=True)
            service = JobService(
                store,
                TemporalSubmitter(server, task_queue=queue, settings=settings),
                ActorTokenAuthenticator(paths),
            )
            host = Host(paths, loaded, service, port)
            stack.callback(host.stop)
            hosts.append(host)
        router = RouterThread(paths, case, ports[-1])
        stack.callback(router.stop)
        env = Env(root, paths, case, server, queue, hosts, router, store, tokens, stack)
        env.route(hosts[0], 1)
        if worker:
            env.start_worker(**worker_kw)
        return env
    except BaseException:
        stack.close()
        raise


@pytest.fixture
def anomaly_env(anomaly_template: Template, server: str, tmp_path: Path) -> Iterator[Callable[..., Env]]:
    made: list[Env] = []

    def build(**kw: Any) -> Env:
        kw.setdefault("models", ("iforest",))
        env = make_env(anomaly_template, "anomaly_demo", server, tmp_path / f"e{len(made)}", **kw)
        made.append(env)
        return env

    yield build
    for env in made:
        env.cleanup.close()


# ----------------------------------------------------------------------------- helpers


def dev_rows(root: Path, offset: int, n: int) -> tuple[Any, list[dict[str, Any]]]:
    """`n` fixture dev rows of the anomaly project: the Arrow table (with row ids) and the request records."""
    table = (
        pq.read_table(anomaly_project.work(root) / "features" / "dev.parquet")
        .select([ROW_ID, *ft.INPUT_COLUMNS])
        .slice(offset, n)
    )
    return table, table.drop_columns([ROW_ID]).to_pylist()


def post_job(c: httpx.Client, records: list[dict[str, Any]], key: str | None = None) -> httpx.Response:
    headers = {"Content-Type": "application/json", **({"Idempotency-Key": key} if key else {})}
    return c.post("/v1/jobs", content=json.dumps({"records": records}), headers=headers)


def wait_job(
    c: httpx.Client,
    job_id: str,
    states: Sequence[str] = DONE,
    timeout: float = 240.0,
) -> dict[str, Any]:
    end = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < end:
        r = c.get(f"/v1/jobs/{job_id}")
        assert r.status_code == 200, r.text
        last = r.json()
        if last["state"] in states:
            return last
        time.sleep(0.25)
    raise AssertionError(f"job {job_id} did not reach {states} in {timeout:.0f}s (last: {last})")


def wait_until(pred: Callable[[], bool], timeout: float = 120.0, what: str = "the condition") -> None:
    end = time.monotonic() + timeout
    while not pred():
        if time.monotonic() > end:
            raise AssertionError(f"{what} was not reached in {timeout:.0f}s")
        time.sleep(0.1)


def events_of(env: Env, job_id: str) -> list[str]:
    return [e["kind"] for e in env.store.events(job_id)]


def temporal(env: Env, fn: Callable[[Client], Any]) -> Any:
    async def run() -> Any:
        client = await connect(env.address)
        return await fn(client)

    return asyncio.run(run())


def workflow_count(env: Env, job_id: str) -> int:
    async def count(client: Client) -> int:
        n = 0
        async for _ in client.list_workflows(f'WorkflowId="{workflow_id_for(job_id)}"'):
            n += 1
        return n

    return int(temporal(env, count))


def payload_text(history: WorkflowHistory) -> str:
    raw = history.to_json()
    return (
        raw
        + "\n"
        + "\n".join(
            base64.b64decode(m).decode("utf-8", "replace") for m in re.findall(r'"data":\s*"([^"]+)"', raw)
        )
    )


# ----------------------------------------------------------------------------- V04-S1


def test_one_idempotency_key_is_one_workflow_and_one_prediction(
    anomaly_env: Callable[..., Env],
) -> None:
    env = anomaly_env()
    c = env.client()
    _, records = dev_rows(env.root, 0, 6)
    first = post_job(c, records, key="v04-s1-once")
    again = post_job(c, records, key="v04-s1-once")
    assert first.status_code == 202 and again.status_code in (200, 202)
    job = first.json()["job_id"]
    assert again.json()["job_id"] == job and again.headers["Idempotent-Replayed"] == "true"
    done = wait_job(c, job)
    assert done["state"] == "succeeded" and done["reason"] == "completed" and done["attempt"] == 1
    # a resend after completion is the finished job, not a new one
    after = post_job(c, records, key="v04-s1-once")
    assert after.status_code == 200 and after.json()["job_id"] == job and after.json()["state"] == "succeeded"
    other = post_job(c, records[:3], key="v04-s1-once")
    assert other.status_code == 409 and other.json()["error"] == "idempotency_key_reused"

    assert workflow_count(env, job) == 1  # one workflow for the one job
    assert env.api.predictions_made == 1  # the model ran once
    rows = env.control_rows(
        "SELECT state, attempt, n_records FROM prediction_requests WHERE idempotency_key=?",
        idempotency_key_for(job),
    )
    assert rows == [{"state": "ok", "attempt": 1, "n_records": 6}]  # one durable record
    # bob cannot see alice's job; alice's result is the recorded prediction
    assert env.client(actor="bob").get(f"/v1/jobs/{job}").status_code == 404
    assert len(done["result"]["predictions"]) == 6 and done["release_id"] == env.api.release_id


def test_a_cancel_stays_final_while_the_prediction_is_in_flight(anomaly_env: Callable[..., Env]) -> None:
    env = anomaly_env()
    c = env.client()
    _, records = dev_rows(env.root, 10, 4)
    release = env.api.faulty.hold_next()  # the next prediction waits: the request is in flight
    try:
        job = post_job(c, records).json()["job_id"]
        wait_until(env.api.faulty.holding.is_set, what="the prediction to be in flight")
        out = c.delete(f"/v1/jobs/{job}")
        assert out.status_code == 200 and out.json()["state"] == "cancelled"
    finally:
        release.set()
    # the workflow ends (cancelled), the worker finishes its prediction: neither changes the job

    async def ended(client: Client) -> Any:
        h = client.get_workflow_handle(workflow_id_for(job), result_type=RunOutcome)
        for _ in range(600):
            if (await h.describe()).status != WorkflowExecutionStatus.RUNNING:
                return await h.result()
            await asyncio.sleep(0.2)
        raise AssertionError("the workflow did not end after the cancel")

    outcome = temporal(env, ended)
    assert outcome.state == "cancelled"
    final = env.store.peek(job)
    assert final is not None and final.state == "cancelled" and final.result_digest is None
    assert list((env.store.directory / "results").glob(f"{job}*")) == []  # no result was published
    doc = c.get(f"/v1/jobs/{job}").json()
    assert doc["state"] == "cancelled" and "result" not in doc
    assert c.delete(f"/v1/jobs/{job}").json()["state"] == "cancelled"  # final and repeatable
    assert events_of(env, job).count("succeeded") == 0


def test_a_job_that_waits_past_its_deadline_expires_and_is_never_run(
    anomaly_env: Callable[..., Env],
) -> None:
    env = anomaly_env(worker=False, limits=JobLimits(deadline_s=3.0))
    c = env.client()
    _, records = dev_rows(env.root, 20, 3)
    job = post_job(c, records).json()["job_id"]
    assert wait_job(c, job, ("expired",), timeout=60)["reason"] == "deadline"
    env.start_worker()  # a worker comes back: the workflow runs, finds the job expired and ends
    wait_until(lambda: workflow_count(env, job) == 1, 30)

    async def ended(client: Client) -> Any:
        return await client.get_workflow_handle(workflow_id_for(job), result_type=RunOutcome).result()

    assert temporal(env, ended).state == "expired"
    assert env.api.predictions_made == 0  # it was never predicted
    assert c.get(f"/v1/jobs/{job}").json()["state"] == "expired"
    assert (
        env.control_rows(
            "SELECT * FROM prediction_requests WHERE idempotency_key=?", idempotency_key_for(job)
        )
        == []
    )


def test_a_record_that_cannot_be_made_durable_never_completes_a_job(
    anomaly_env: Callable[..., Env],
) -> None:
    env = anomaly_env(settings=InferenceSettings(attempts=2, attempt_s=90, heartbeat_s=6, backoff_s=1))
    c = env.client()
    _, records = dev_rows(env.root, 30, 4)
    env.api.recorder.fail_always = True
    job = post_job(c, records).json()["job_id"]
    doc = wait_job(c, job)
    assert doc["state"] == "failed" and doc["reason"] == "record_unavailable"
    assert doc["http_status"] == 503 and "result" not in doc and doc["result_digest"] is None
    assert doc["attempt"] == 2  # tried twice, then failed explicitly
    assert list((env.store.directory / "results").glob(f"{job}*")) == []
    rows = env.control_rows(
        "SELECT state FROM prediction_requests WHERE idempotency_key=?", idempotency_key_for(job)
    )
    assert rows and rows[0]["state"] != "ok"  # nothing was recorded as a success

    # the store recovers: a transient failure is retried with the SAME key and the job completes, with ONE
    # durable record (the second attempt took over the first)
    env.api.recorder.fail_always = False
    env.api.recorder.fail_next = 1
    job2 = post_job(c, records, key="v04-s1-flaky").json()["job_id"]
    ok = wait_job(c, job2)
    assert ok["state"] == "succeeded" and ok["attempt"] == 2
    rows = env.control_rows(
        "SELECT state, attempt FROM prediction_requests WHERE idempotency_key=?", idempotency_key_for(job2)
    )
    assert rows == [{"state": "ok", "attempt": 2}]
    kinds = events_of(env, job2)
    assert kinds.count("attempt_failed") == 1 and kinds[-1] == "succeeded"


# ----------------------------------------------------------------------------- V04-S2: three paths agree


def _agree(
    env: Env, records: list[dict[str, Any]], batch_table: Any, candidate: str, tmp_path: Path
) -> dict[str, Any]:
    """Online (through the router), job and batch predictions of the same records, compared."""
    c = env.client()
    online_resp = httpx.post(
        f"{env.router.url}/v1/{env.case}/predict",
        json={"records": records},
        headers={"Idempotency-Key": "v04-s2-online"},
        trust_env=False,
        timeout=120.0,
    )
    assert online_resp.status_code == 200, online_resp.text
    online = online_resp.json()

    job = post_job(c, records).json()["job_id"]
    done = wait_job(c, job, timeout=420)
    assert done["state"] == "succeeded", done

    inp = tmp_path / "input.parquet"
    pq.write_table(batch_table, inp)
    result = run_batch(
        env.paths, BatchRequest(case=env.case, candidate=candidate, input_path=inp, chunk_rows=5)
    )
    assert result.state == "completed" and result.output_manifest is not None
    manifest = json.loads(result.output_manifest.read_text())
    rows = pq.read_table(result.output_manifest.parent / manifest["output_file"]).to_pylist()
    ids = [r.pop(ROW_ID) for r in rows]
    assert ids == batch_table.column(ROW_ID).to_pylist()

    # the same Predictor three ways: the same predictions, value for value
    assert done["result"]["predictions"] == online["predictions"]
    assert rows == online["predictions"]
    assert done["result"]["candidate"] == online["candidate"] == manifest["candidate"] == candidate
    assert done["result"]["model_version"] == online["model_version"] == manifest["model_version"]
    assert done["candidate"] == candidate and done["release_id"] == online_resp.headers["x-factory-release"]
    keys = {"v04-s2-online", idempotency_key_for(job)}
    states = {
        k: env.control_rows("SELECT state FROM prediction_requests WHERE idempotency_key=?", k) for k in keys
    }
    assert states == {k: [{"state": "ok"}] for k in keys}  # both recorded durably
    done["_job_id"] = job
    return done


def _check_history(env: Env, job: str, secrets: Sequence[str]) -> None:
    async def fetch(client: Client) -> WorkflowHistory:
        history = await client.get_workflow_handle(workflow_id_for(job)).fetch_history()
        replayer = Replayer(
            workflows=[InferenceJobWorkflow],
            data_converter=guarded_data_converter(),
            workflow_runner=SandboxedWorkflowRunner(),
        )
        await replayer.replay_workflow(history)  # the recorded history replays against today's code
        return history

    history = temporal(env, fetch)
    text = payload_text(history)
    for secret in secrets:
        assert secret not in text, "a record or a prediction reached the Temporal history"
    assert job in text and idempotency_key_for(job) not in text  # refs only: the job id, never the key
    types = [
        e.activity_task_scheduled_event_attributes.activity_type.name
        for e in history.events
        if e.HasField("activity_task_scheduled_event_attributes")
    ]
    assert types == ["factory.inference.run"]


def test_online_job_and_batch_agree_for_a_scikit_learn_candidate(
    anomaly_env: Callable[..., Env], tmp_path: Path
) -> None:
    env = anomaly_env()
    table, records = dev_rows(env.root, 40, 12)
    candidate = env.api.candidate
    done = _agree(env, records, table, candidate, tmp_path)
    secrets = [json.dumps(done["result"]["predictions"][0])[:60], max(records[0], key=len)]
    _check_history(env, done["_job_id"], secrets)


def test_online_job_and_batch_agree_for_a_pytorch_candidate(
    nlp_template: Template, server: str, tmp_path: Path
) -> None:
    import pandas as pd

    env = make_env(nlp_template, "nlp_demo", server, tmp_path, models=("minilm",))
    try:
        dev = pd.read_parquet(nlp_project.work(env.root) / "features" / "dev.parquet").head(12)
        records = nlp_requests(dev)
        done = _agree(env, records, nlp_batch_input(dev), env.api.candidate, tmp_path)
        long_texts = [t for t in dev["text"] if len(t) >= 20][:5]
        assert long_texts
        _check_history(env, done["_job_id"], [*long_texts, json.dumps(done["result"]["predictions"][0])[:60]])
        assert not any(t in json.dumps(env.store.events()) for t in long_texts)
    finally:
        env.cleanup.close()


# ----------------------------------------------------------------------------- V04-S2: one release per job


def test_a_job_completes_in_the_release_it_was_routed_to_across_a_switch(
    anomaly_env: Callable[..., Env],
) -> None:
    env = anomaly_env(
        models=("baseline", "iforest"),
        settings=InferenceSettings(attempts=3, attempt_s=90, heartbeat_s=6, backoff_s=6),
    )
    blue, green = env.hosts
    c = env.client(green)  # Green hosts the API: Blue is the one that goes away in the next test
    _, records = dev_rows(env.root, 60, 6)
    blue_expect = blue.loaded.predictor.predict(records)
    green_expect = green.loaded.predictor.predict(records)
    assert blue_expect != green_expect  # the two releases answer differently: the test can tell them apart
    blue.base_calls, green.base_calls = blue.faulty.calls, green.faulty.calls

    blue.recorder.fail_next = 1  # attempt 1 reserves the key on Blue and cannot record
    job = post_job(c, records).json()["job_id"]
    wait_until(lambda: "attempt_failed" in events_of(env, job), 120, "the first attempt to fail")
    env.route(green, 2, retained=[blue])  # the route switches to Green while the job waits to retry

    done = wait_job(c, job)
    assert done["state"] == "succeeded" and done["attempt"] == 2
    assert done["release_id"] == blue.release_id and done["candidate"] == blue.candidate
    assert done["result"]["predictions"] == blue_expect  # Blue's answer, not Green's
    assert green.predictions_made == 0  # Green never saw the job
    rows = env.control_rows(
        "SELECT release_id, state FROM prediction_requests WHERE idempotency_key=?", idempotency_key_for(job)
    )
    assert rows == [{"release_id": blue.release_id, "state": "ok"}]

    # a job accepted after the switch is Green's, whole
    fresh = wait_job(c, post_job(c, records).json()["job_id"])
    assert fresh["release_id"] == green.release_id and fresh["result"]["predictions"] == green_expect
    assert blue.predictions_made == 2  # attempt 1 and its takeover: one job, one release


def test_a_job_whose_release_is_gone_fails_and_is_not_moved_to_the_new_one(
    anomaly_env: Callable[..., Env],
) -> None:
    env = anomaly_env(
        models=("baseline", "iforest"),
        settings=InferenceSettings(attempts=2, attempt_s=90, heartbeat_s=6, backoff_s=6),
    )
    blue, green = env.hosts
    c = env.client(green)
    _, records = dev_rows(env.root, 70, 4)
    green.base_calls = green.faulty.calls
    blue.recorder.fail_next = 1
    job = post_job(c, records).json()["job_id"]
    wait_until(lambda: "attempt_failed" in events_of(env, job), 120, "the first attempt to fail")
    blue.kill()  # the retained release's worker is gone
    env.route(green, 2, retained=[blue])
    done = wait_job(c, job)
    assert done["state"] == "failed" and done["reason"] == "upstream_unavailable" and "result" not in done
    assert done["http_status"] == 503
    assert green.predictions_made == 0  # the new release did not take the old release's job
    assert done["release_id"] is None and done["candidate"] is None


# ----------------------------------------------------------------------------- restart of the worker


DYING_WORKER = """
import asyncio
import os
import sys
from pathlib import Path

from mlops_factory.orchestration.inference import (
    InferenceActivities, Probe, build_inference_worker, connect,
)

root, address, queue, router = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]


def before(step, attempt):
    if step == "answered":  # the router answered (the prediction is recorded), nothing is stored yet
        os._exit(137)


async def main():
    client = await connect(address)
    acts = InferenceActivities(root, router_url=router, probe=Probe(before=before))
    async with build_inference_worker(client, root, task_queue=queue, activities=acts):
        print("ready", flush=True)
        await asyncio.Event().wait()


asyncio.run(main())
"""


@contextlib.contextmanager
def dying_worker(env: Env, tmp_path: Path) -> Iterator[subprocess.Popen[str]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    script = tmp_path / "dying_worker.py"
    script.write_text(DYING_WORKER)
    proc = subprocess.Popen(
        [sys.executable, str(script), str(env.root), env.address, env.queue, env.router.url],
        env={**os.environ, "FACTORY_PROJECT_ROOT": str(env.root)},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=env.root,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "ready", "the worker process did not start"
        yield proc
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(30)


def test_a_worker_that_dies_after_the_answer_resumes_without_a_second_prediction(
    anomaly_env: Callable[..., Env], tmp_path: Path
) -> None:
    env = anomaly_env(
        worker=False, settings=InferenceSettings(attempts=3, attempt_s=90, heartbeat_s=4, backoff_s=1)
    )
    c = env.client()
    _, records = dev_rows(env.root, 80, 5)
    expect = env.api.loaded.predictor.predict(records)
    env.api.base_calls = env.api.faulty.calls
    with dying_worker(env, tmp_path / "w") as proc:
        job = post_job(c, records).json()["job_id"]
        assert proc.wait(180) == 137  # killed like kill -9, after the answer, before the result was stored
    rec = env.store.peek(job)
    assert rec is not None and rec.state == "running" and rec.attempt == 1  # claimed, never finished
    assert env.api.predictions_made == 1  # the prediction was made and recorded
    assert env.control_rows(
        "SELECT state FROM prediction_requests WHERE idempotency_key=?", idempotency_key_for(job)
    ) == [{"state": "ok"}]

    env.start_worker()  # the restarted worker: Temporal retries the activity after the heartbeat timeout
    done = wait_job(c, job)
    assert done["state"] == "succeeded" and done["attempt"] == 2
    assert done["result"]["predictions"] == expect
    assert env.api.predictions_made == 1  # replayed from the record: the model did not run again
    assert env.control_rows(
        "SELECT state, attempt FROM prediction_requests WHERE idempotency_key=?", idempotency_key_for(job)
    ) == [{"state": "ok", "attempt": 1}]
    assert events_of(env, job).count("attempt_started") == 2 and events_of(env, job)[-1] == "succeeded"


def test_a_workflow_lost_with_its_job_is_failed_explicitly_by_recover(
    anomaly_env: Callable[..., Env],
) -> None:
    env = anomaly_env(worker=False)
    c = env.client()
    _, records = dev_rows(env.root, 90, 3)
    job = post_job(c, records).json()["job_id"]
    wait_until(lambda: workflow_count(env, job) == 1, 30)

    async def terminate(client: Client) -> None:
        await client.get_workflow_handle(workflow_id_for(job)).terminate("v04 test")

    temporal(env, terminate)  # the engine lost the workflow (e.g. the server's database was reset)
    assert env.store.peek(job) is not None and env.store.peek(job).state == "queued"  # type: ignore[union-attr]
    service = JobService(
        env.store, TemporalSubmitter(env.address, task_queue=env.queue), ActorTokenAuthenticator(env.paths)
    )

    async def recover() -> dict[str, int]:
        return await service.recover()

    counts = asyncio.run(recover())
    assert counts["failed"] == 1
    doc = c.get(f"/v1/jobs/{job}").json()
    assert (doc["state"], doc["reason"], doc["http_status"]) == ("failed", "workflow_ended", 503)


# ----------------------------------------------------------------------------- resources and registration


def test_a_live_training_holds_a_job_back_until_it_ends(anomaly_env: Callable[..., Env]) -> None:
    env = anomaly_env()
    c = env.client()
    _, records = dev_rows(env.root, 100, 4)
    holder = exclusive.acquire(env.paths, "training", detail="v04 integration test")
    try:
        job = post_job(c, records).json()["job_id"]

        def running() -> bool:
            rec = env.store.peek(job)
            return rec is not None and rec.state == "running"

        wait_until(running, 60, "the job to start waiting")
        time.sleep(4)  # long enough for a prediction to have happened if nothing held it back
        assert env.api.predictions_made == 0
        assert c.get(f"/v1/jobs/{job}").json()["state"] == "running"
    finally:
        exclusive.release(env.paths, holder)
    done = wait_job(c, job)
    assert done["state"] == "succeeded" and env.api.predictions_made == 1


def test_the_registrations_do_not_clash_with_the_pipeline_workers(
    anomaly_env: Callable[..., Env],
) -> None:
    env = anomaly_env(worker=False)
    from mlops_factory.orchestration.workflows import CasePipelineWorkflow

    batch_wf, batch_acts = batch_registrations(env.root)
    job_wf, job_acts = inference_registrations(env.root, router_url=env.router.url, store=env.store)
    pipe = PipelineActivities(env.root)

    async def build() -> list[str]:
        client = await connect(env.address)
        worker = Worker(
            client,
            task_queue=f"v04-clash-{env.queue}",
            workflows=[CasePipelineWorkflow, *batch_wf, *job_wf],
            activities=[pipe.load_plan, pipe.check_kill_switch, pipe.record_outcome, *batch_acts, *job_acts],
            max_concurrent_activities=1,
        )
        return [type(worker).__name__]

    assert temporal(env, lambda client: build()) == ["Worker"]  # a duplicate name would have raised
    assert job_wf == [InferenceJobWorkflow] and WORKFLOW_NAME == "factory.inference.job"
    assert len(job_acts) == 2
    names = {getattr(a, "__temporal_activity_definition").name for a in job_acts}
    assert names == {"factory.inference.run", "factory.inference.settle"}
