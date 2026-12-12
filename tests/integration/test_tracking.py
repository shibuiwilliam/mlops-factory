"""R01: MLflow Tracking and Model Registry through the loopback factory server.

One MLflow server launch per test module, shared by the xdist workers that run this module and
stopped after its last test (mlops_factory.testing.kits.tracking.SharedServer). Every test uses its own
experiment/model names.
"""

from __future__ import annotations

import http.client
import json
import socket
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
import psutil
import pytest
from pydantic import ValidationError

from mlops_factory.canonical import digest_json
from mlops_factory.contracts.manifests import Resources
from mlops_factory.interfaces.tracking import (
    InMemoryTracking,
    ModelVersionInfo,
    RunInfo,
    TrackingStore,
    TrackingUnavailable,
)
from mlops_factory.testing.kits.tracking import SharedServer, free_port
from mlops_factory.tracking import server as srv
from mlops_factory.tracking.mlflow_adapter import (
    INPUT_TAG_CONTEXT,
    INPUT_TAG_DIGEST,
    SIGNATURE_ARTIFACT,
    TAG_BASELINE,
    TAG_DUPLICATE_OF,
    TAG_FAILURE,
    TAG_SIGNATURE,
    TAG_TRIAL,
    DatasetRef,
    MlflowException,  # re-exported: mlflow must load after the adapter's no-egress env
    MlflowTracking,
    TrackingConflict,
    TrackingNotFound,
    TrialRecord,
    signature_from_examples,
)

pytestmark = [pytest.mark.slow, pytest.mark.timeout(900)]

D_TRAIN = "sha256:" + "1" * 64
D_DEV = "sha256:" + "2" * 64


@pytest.fixture(scope="module")
def server_pool(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory, worker_id: str
) -> Iterator[SharedServer]:
    root = tmp_path_factory.getbasetemp()
    base = (root if worker_id == "master" else root.parent) / "r01-test_tracking-server"
    expected = [
        i.nodeid
        for i in request.session.items
        if getattr(i, "module", None) is request.module and "server_pool" in getattr(i, "fixturenames", ())
    ]
    pool = SharedServer(base, expected)
    pool.acquire(worker_id)
    try:
        yield pool
    finally:
        pool.leave(worker_id, wait_s=0 if worker_id == "master" else 180)


@pytest.fixture(scope="module")
def mlflow_server(server_pool: SharedServer) -> srv.ServerHandle:
    assert server_pool.handle is not None
    return server_pool.handle


@pytest.fixture(autouse=True)
def _count_finished(request: pytest.FixtureRequest, server_pool: SharedServer) -> Iterator[None]:
    yield
    server_pool.test_finished(request.node.nodeid)


@pytest.fixture
def store(mlflow_server: srv.ServerHandle, tmp_path: Path) -> MlflowTracking:
    return MlflowTracking.for_server(mlflow_server.url, lock_dir=tmp_path / "locks")


def _uid() -> str:
    return uuid.uuid4().hex[:10]


def _http(handle: srv.ServerHandle, method: str, path: str, body: Any = None) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection(handle.host, handle.port, timeout=60)
    try:
        payload = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json"} if payload else {}
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def _json(handle: srv.ServerHandle, method: str, path: str, body: Any = None) -> dict[str, Any]:
    status, data = _http(handle, method, path, body)
    assert status == 200, (path, status, data[:300])
    out: dict[str, Any] = json.loads(data)
    return out


def _finished_run_with_bundle(store: MlflowTracking, exp: str, trial: str) -> tuple[RunInfo, str]:
    store.record(TrialRecord(trial_key=trial, experiment=exp, metrics={"dev.ap": 0.5}))
    run = store.find_runs(TAG_TRIAL, trial)[0]
    store.client.log_text(run.run_id, f"weights of {trial}", "bundle/weights.txt")
    run = store.record(
        TrialRecord(trial_key=trial, experiment=exp, status="FINISHED", metrics={"dev.ap": 0.5})
    )
    source = f"{store.client.get_run(run.run_id).info.artifact_uri}/bundle"
    return run, source


# ---------------------------------------------------------------------------- R01-S1


def test_baseline_comparison_failed_and_cancelled_runs_are_traceable(
    store: MlflowTracking, mlflow_server: srv.ServerHandle, tmp_path: Path
) -> None:
    exp = f"factory/anomaly-{_uid()}"
    keys = {k: f"t-{k}-{_uid()}" for k in ("baseline", "comparison", "failed", "cancelled")}
    store.record(
        TrialRecord(
            trial_key=keys["baseline"],
            experiment=exp,
            status="FINISHED",
            baseline=True,
            params={"model": "robust_distance"},
            metrics={"dev.average_precision": 0.41},
        )
    )
    store.record(
        TrialRecord(
            trial_key=keys["comparison"],
            experiment=exp,
            status="FINISHED",
            params={"model": "isolation_forest", "n_estimators": 200},
            metrics={"dev.average_precision": 0.47},
            tags={"compares_to": keys["baseline"]},
        )
    )
    store.record(
        TrialRecord(
            trial_key=keys["failed"],
            experiment=exp,
            status="FAILED",
            failure_class="implementation_bug",
            params={"model": "isolation_forest"},
        )
    )
    store.record(
        TrialRecord(trial_key=keys["cancelled"], experiment=exp, status="KILLED", failure_class="cancelled")
    )

    # a separate client (another process's view) finds every logical trial by its key, exactly once
    other = MlflowTracking.for_server(mlflow_server.url, lock_dir=tmp_path / "other-locks")
    found = {k: other.find_runs(TAG_TRIAL, key) for k, key in keys.items()}
    assert {k: len(v) for k, v in found.items()} == dict.fromkeys(keys, 1)
    runs = {k: v[0] for k, v in found.items()}
    assert {k: r.status for k, r in runs.items()} == {
        "baseline": "FINISHED",
        "comparison": "FINISHED",
        "failed": "FAILED",
        "cancelled": "KILLED",
    }
    assert all(r.experiment == exp for r in runs.values())
    assert runs["baseline"].tags[TAG_BASELINE] == "true"
    assert runs["comparison"].tags[TAG_BASELINE] == "false"
    assert runs["comparison"].tags["compares_to"] == keys["baseline"]
    assert (
        runs["comparison"].metrics["dev.average_precision"]
        > runs["baseline"].metrics["dev.average_precision"]
    )
    assert runs["failed"].tags[TAG_FAILURE] == "implementation_bug"
    assert runs["cancelled"].tags[TAG_FAILURE] == "cancelled"
    assert TAG_FAILURE not in runs["baseline"].tags
    baseline_ids = {r.run_id for r in other.find_runs(TAG_BASELINE, "true")}
    assert runs["baseline"].run_id in baseline_ids and runs["comparison"].run_id not in baseline_ids
    for r in runs.values():  # by id, too
        assert other.get_run(r.run_id) == r
        url = other.ui_run_url(r.run_id)
        assert url.startswith(f"{mlflow_server.url}/#/experiments/") and url.endswith(f"/runs/{r.run_id}")


def test_ui_and_rest_api_serve_the_runs(store: MlflowTracking, mlflow_server: srv.ServerHandle) -> None:
    exp = f"factory/nlp-{_uid()}"
    ok_key, bad_key = f"t-ok-{_uid()}", f"t-bad-{_uid()}"
    sig = signature_from_examples(pd.DataFrame({"length": [3.0, 9.0]}), pd.DataFrame({"score": [0.1, 0.9]}))
    ok, source = _finished_run_with_bundle(store, exp, ok_key)
    bad = store.record(
        TrialRecord(
            trial_key=bad_key, experiment=exp, status="FAILED", failure_class="timeout", signature=sig
        )
    )
    name = f"nlp-model-{_uid()}"
    mv = store.ensure_model_version(name, ok.run_id, source, candidate_key=f"cand-{_uid()}")
    exp_id = store.ensure_experiment(exp)

    # the UI is served (single-page app) and its telemetry is disabled
    status, page = _http(mlflow_server, "GET", "/")
    assert status == 200 and b"<title>MLflow</title>" in page
    assert _json(mlflow_server, "GET", "/ajax-api/3.0/mlflow/ui-telemetry")["disable_ui_telemetry"] is True

    # REST API and the UI's ajax API return the same runs with factory tags and statuses
    for prefix in ("/api/2.0/mlflow", "/ajax-api/2.0/mlflow"):
        listed = _json(
            mlflow_server,
            "POST",
            f"{prefix}/runs/search",
            {"experiment_ids": [exp_id], "max_results": 100},
        )["runs"]
        by_trial = {
            {t["key"]: t["value"] for t in r["data"]["tags"]}[TAG_TRIAL]: r["info"]["status"] for r in listed
        }
        assert by_trial == {ok_key: "FINISHED", bad_key: "FAILED"}
        got = _json(mlflow_server, "GET", f"{prefix}/runs/get?run_id={bad.run_id}")["run"]
        tags = {t["key"]: t["value"] for t in got["data"]["tags"]}
        assert tags[TAG_FAILURE] == "timeout" and tags[TAG_TRIAL] == bad_key
        arts = _json(mlflow_server, "GET", f"{prefix}/artifacts/list?run_id={bad.run_id}&path=model")
        assert [f["path"] for f in arts.get("files", [])] == [SIGNATURE_ARTIFACT]
        version = _json(mlflow_server, "GET", f"{prefix}/model-versions/get?name={name}&version={mv.version}")
        assert version["model_version"]["run_id"] == ok.run_id
        assert version["model_version"]["version"] == str(mv.version)

    # the UI's artifact view downloads exactly the logged signature
    status, body = _http(
        mlflow_server, "GET", f"/get-artifact?path={SIGNATURE_ARTIFACT}&run_uuid={bad.run_id}"
    )
    assert status == 200 and json.loads(body) == sig
    assert store.ui_model_version_url(name, mv.version) == f"{mlflow_server.url}/#/models/{name}/versions/1"


# ---------------------------------------------------------------------------- R01-S2


def test_numeric_version_resolves_and_alias_move_does_not_change_pinned(
    store: MlflowTracking, mlflow_server: srv.ServerHandle, tmp_path: Path
) -> None:
    exp = f"factory/vision-{_uid()}"
    name = f"vision-model-{_uid()}"
    run1, src1 = _finished_run_with_bundle(store, exp, f"t-a-{_uid()}")
    run2, src2 = _finished_run_with_bundle(store, exp, f"t-b-{_uid()}")
    d1, d2 = "sha256:" + "a" * 64, "sha256:" + "b" * 64
    mv1 = store.ensure_model_version(name, run1.run_id, src1, "cand-1", tags={"factory.bundle_digest": d1})
    mv2 = store.ensure_model_version(name, run2.run_id, src2, "cand-2", tags={"factory.bundle_digest": d2})
    assert (type(mv1.version), mv1.version, mv2.version) == (int, 1, 2)

    store.set_alias(name, "champion", mv1.version)
    pinned = store.resolve_alias(name, "champion")
    assert pinned == mv1
    pinned_ref = (pinned.name, pinned.version)  # what a ReleaseManifest stores

    store.set_alias(name, "champion", mv2.version)  # the alias moves later
    assert store.resolve_alias(name, "champion").version == 2
    fresh = MlflowTracking.for_server(mlflow_server.url, lock_dir=tmp_path / "fresh")
    again = fresh.get_model_version(*pinned_ref)
    assert again == pinned  # same run, same source, same bundle digest
    assert again.run_id == run1.run_id and again.source == src1 and again.tags["factory.bundle_digest"] == d1
    raw = store.client.get_model_version(name, "1")
    assert raw.current_stage in (None, "None")  # registry stages are never used
    assert {k: int(v) for k, v in store.client.get_registered_model(name).aliases.items()} == {"champion": 2}

    with pytest.raises(KeyError):
        store.resolve_alias(name, "staging")
    with pytest.raises(TrackingNotFound):
        store.get_model_version(name, 99)
    with pytest.raises(TrackingNotFound):
        store.set_alias(name, "champion", 99)
    assert store.resolve_alias(name, "champion").version == 2  # a refused move changes nothing
    # only finished runs, and only their own artifacts, can become a version
    running = store.record(TrialRecord(trial_key=f"t-run-{_uid()}", experiment=exp))
    with pytest.raises(TrackingConflict, match="FINISHED"):
        store.ensure_model_version(name, running.run_id, src1, "cand-3")
    with pytest.raises(TrackingConflict, match="not an artifact"):
        store.ensure_model_version(name, run2.run_id, src1, "cand-3")
    assert sorted(int(v.version) for v in store.client.search_model_versions(f"name = '{name}'")) == [1, 2]


# ---------------------------------------------------------------------------- R01-S3


def test_resubmitting_a_trial_does_not_duplicate_runs(
    store: MlflowTracking, mlflow_server: srv.ServerHandle, tmp_path: Path
) -> None:
    exp = f"factory/fraud-{_uid()}"
    key = f"t-{_uid()}"
    progress = TrialRecord(trial_key=key, experiment=exp, params={"C": 1.0}, metrics={"loss": 0.9})
    final = TrialRecord(
        trial_key=key, experiment=exp, status="FINISHED", params={"C": 1.0}, metrics={"loss": 0.4, "ap": 0.3}
    )
    first = store.record(progress)
    assert store.record(progress).run_id == first.run_id
    done = store.record(final)
    assert store.record(final) == done  # identical re-send: same run, same content
    assert store.record(progress) == done  # a late progress snapshot does not reopen the run
    assert done.run_id == first.run_id and done.status == "FINISHED"
    assert [len(store.client.get_metric_history(done.run_id, m)) for m in ("loss", "ap")] == [2, 1]

    # concurrent re-sends from several clients sharing the host lock: still one run
    key2 = f"t-{_uid()}"
    lock_dir = tmp_path / "shared-locks"

    def send(_: int) -> str:
        client = MlflowTracking.for_server(mlflow_server.url, lock_dir=lock_dir)
        rec = TrialRecord(trial_key=key2, experiment=exp, status="FINISHED", metrics={"ap": 0.2})
        return client.record(rec).run_id

    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = set(pool.map(send, range(8)))
    assert len(ids) == 1 and len(store.find_runs(TAG_TRIAL, key2)) == 1

    # a terminal run is frozen: different content under the same key is refused, nothing changes
    with pytest.raises(TrackingConflict):
        store.record(final.model_copy(update={"metrics": {"loss": 0.1, "ap": 0.3}}))
    with pytest.raises(TrackingConflict):
        store.record(final.model_copy(update={"status": "FAILED", "failure_class": "timeout"}))
    with pytest.raises(TrackingConflict):
        store.ensure_run(key, f"{exp}-other")  # same trial, another experiment
    assert store.get_run(done.run_id) == done

    # a writer that bypassed the adapter created a second run for the trial: converge to the first
    exp_id = store.ensure_experiment(exp)
    rogue = store.client.create_run(exp_id, tags={TAG_TRIAL: key})
    assert store.ensure_run(key, exp).run_id == done.run_id
    assert [r.run_id for r in store.find_runs(TAG_TRIAL, key)] == [done.run_id]
    rogue_now = store.client.get_run(rogue.info.run_id)
    assert rogue_now.data.tags[TAG_DUPLICATE_OF] == done.run_id
    assert rogue_now.info.lifecycle_stage == "deleted" and rogue_now.info.status == "KILLED"


# ---------------------------------------------------------------------------- R01-S4


def test_run_records_params_metrics_datasets_resources_and_signature(
    store: MlflowTracking, tmp_path: Path
) -> None:
    exp = f"factory/fraud-{_uid()}"
    key = f"t-{_uid()}"
    inputs = pd.DataFrame(
        {"amount": [12.5, 99.0], "merchant": ["RAW-VALUE-SHOULD-NOT-LEAK", "x"], "hour": [1.0, 23.0]}
    )
    sig = signature_from_examples(inputs, pd.DataFrame({"fraud_score": [0.1, 0.8]}))
    rec = TrialRecord(
        trial_key=key,
        experiment=exp,
        status="FINISHED",
        job_id="job-1234",
        case_id="fraud_demo",
        request_id="req-7",
        baseline=False,
        params={
            "model": "hist_gradient_boosting",
            "max_depth": 6,
            "learning_rate": 0.1,
            "class_weight": True,
        },
        metrics={"dev.average_precision": 0.62, "dev.recall_at_budget": 0.55},
        datasets=[
            DatasetRef(
                name="fraud/train", digest=D_TRAIN, context="train", source="manifests/fraud/split.json"
            ),
            DatasetRef(name="fraud/dev", digest=D_DEV, context="dev", source="manifests/fraud/split.json"),
        ],
        resources=Resources(wall_seconds=12.5, cpu_seconds=9.25, peak_rss_mib=512.0),
        signature=sig,
    )
    run = store.record(rec)
    assert run.params == {
        "model": "hist_gradient_boosting",
        "max_depth": "6",
        "learning_rate": "0.1",
        "class_weight": "true",
    }
    assert run.metrics == {
        "dev.average_precision": 0.62,
        "dev.recall_at_budget": 0.55,
        "resource.wall_seconds": 12.5,
        "resource.cpu_seconds": 9.25,
        "resource.peak_rss_mib": 512.0,
    }
    t = run.tags
    assert (t["factory.job_id"], t["factory.case_id"], t["factory.request_id"]) == (
        "job-1234",
        "fraud_demo",
        "req-7",
    )
    assert t[TAG_BASELINE] == "false" and TAG_FAILURE not in t
    assert t["factory.dataset.fraud/train"] == D_TRAIN and t["factory.dataset.fraud/dev"] == D_DEV
    raw = store.client.get_run(run.run_id)
    assert raw.inputs is not None
    logged = {
        i.dataset.name: {tag.key: tag.value for tag in i.tags} | {"_digest": i.dataset.digest}
        for i in raw.inputs.dataset_inputs
    }
    assert (
        logged["fraud/train"][INPUT_TAG_CONTEXT] == "train"
        and logged["fraud/dev"][INPUT_TAG_CONTEXT] == "dev"
    )
    assert logged["fraud/train"][INPUT_TAG_DIGEST] == D_TRAIN and logged["fraud/train"]["_digest"] == "1" * 32
    # the signature is an artifact (schema only) and its canonical digest is a tag
    local = store.client.download_artifacts(run.run_id, SIGNATURE_ARTIFACT, dst_path=str(tmp_path))
    stored = json.loads(Path(local).read_text())
    assert stored == sig and t[TAG_SIGNATURE] == digest_json(sig)
    cols = [c["name"] for c in json.loads(stored["inputs"])]
    assert cols == ["amount", "merchant", "hour"]
    assert "RAW-VALUE-SHOULD-NOT-LEAK" not in json.dumps(stored)
    assert store.record(rec) == run  # replay: nothing duplicated
    assert len(store.client.get_run(run.run_id).inputs.dataset_inputs) == 2  # type: ignore[union-attr]

    failed = store.record(
        TrialRecord(
            trial_key=f"t-{_uid()}",
            experiment=exp,
            status="FAILED",
            failure_class="compute_resource",
            resources=Resources(wall_seconds=600.0, peak_rss_mib=2048.0),
        )
    )
    assert failed.status == "FAILED" and failed.tags[TAG_FAILURE] == "compute_resource"
    assert failed.metrics == {"resource.wall_seconds": 600.0, "resource.peak_rss_mib": 2048.0}

    # inconsistent records are refused before anything is sent
    with pytest.raises(ValidationError):
        TrialRecord(trial_key="t-x", experiment=exp, status="FAILED")
    with pytest.raises(ValidationError):
        TrialRecord(trial_key="t-x", experiment=exp, status="FINISHED", failure_class="timeout")
    with pytest.raises(ValidationError):
        TrialRecord(trial_key="t-x", experiment=exp, metrics={"ap": float("nan")})
    with pytest.raises(ValidationError):
        TrialRecord(trial_key="t-x", experiment=exp, tags={"factory.trial_key": "other"})


# ---------------------------------------------------------------------------- R01-S6


def _listener(port: int) -> subprocess.Popen[bytes]:
    code = (
        "import socket,sys,time\n"
        "s=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
        f"s.bind(('127.0.0.1',{port})); s.listen(8); print('ready', flush=True)\n"
        "while True:\n"
        "    c,_=s.accept(); c.sendall(b'other-process\\n'); c.close()\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
    assert proc.stdout is not None and proc.stdout.readline().strip() == b"ready"
    return proc


def _banner(port: int) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
        return s.recv(64)


def test_server_binds_loopback_and_refuses_busy_port(
    mlflow_server: srv.ServerHandle, server_pool: SharedServer, tmp_path: Path
) -> None:
    h = mlflow_server
    assert server_pool.launches() == 1  # one launch for the whole module, whichever worker runs this
    # the running server: listens on 127.0.0.1 only, dedicated SQLite file, no egress settings
    assert srv.listening_addresses(h) == [("127.0.0.1", h.port)]
    status = srv.server_status(Path(h.backend_uri.removeprefix("sqlite:///")).parent)
    assert status["state"] == "running" and status["healthy"] is True
    db = Path(h.backend_uri.removeprefix("sqlite:///"))
    assert db.name == "mlflow.db" and db.is_file() and db.name != "control.sqlite"
    procs = [psutil.Process(h.pid), *psutil.Process(h.pid).children(recursive=True)]
    assert len(procs) == 2  # the mlflow CLI and one uvicorn worker; no job-runner process
    for p in procs:
        env = p.environ()
        assert env["MLFLOW_DISABLE_TELEMETRY"] == "true" and env["DO_NOT_TRACK"] == "true"
        assert env["MLFLOW_SERVER_ENABLE_JOB_EXECUTION"] == "false"
        assert not any(k.startswith(("AWS_", "GOOGLE_", "AZURE_", "SSH_AUTH")) for k in env)
        assert "--dev" not in p.cmdline() and "--reload" not in p.cmdline()
    cmd = procs[0].cmdline()
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    # a request with a foreign Host header is rejected (DNS rebinding guard narrowed to host:port)
    conn = http.client.HTTPConnection(h.host, h.port, timeout=30)
    conn.request(
        "GET", "/api/2.0/mlflow/experiments/search?max_results=1", headers={"Host": "evil.example:80"}
    )
    assert conn.getresponse().status in (400, 403)
    conn.close()

    # non-loopback binds are refused before anything starts
    for host in ("0.0.0.0", "192.168.1.10", "localhost"):
        with pytest.raises(srv.NotLoopback):
            srv.start_server(tmp_path / "wide", port=free_port(), host=host)
    assert not (tmp_path / "wide" / "server.json").exists()

    # a port held by another process: refused, the other process is untouched and still serving
    other_port = free_port()
    other = _listener(other_port)
    try:
        t0 = time.monotonic()
        with pytest.raises(srv.PortInUse):
            srv.start_server(tmp_path / "second", port=other_port)
        assert time.monotonic() - t0 < 30  # refused up front, no server was launched
        assert not (tmp_path / "second" / "server.json").exists()
        assert other.poll() is None and _banner(other_port) == b"other-process\n"
        # the port of the running factory server is refused too, and that server keeps serving
        with pytest.raises(srv.PortInUse):
            srv.start_server(tmp_path / "third", port=h.port)
        assert srv.health(h.host, h.port)

        # a stale record whose pid now belongs to someone else (pid reuse) is never signalled
        fake = srv.ServerHandle(
            pid=other.pid,
            create_time=psutil.Process(other.pid).create_time(),
            host="127.0.0.1",
            port=other_port,
            backend_uri="sqlite:////nonexistent/mlflow.db",
            artifacts="/nonexistent",
            token="not-the-token-of-that-process",
            started_at="2026-11-14T00:00:00Z",
            log="/nonexistent.log",
        )
        stale = tmp_path / "stale"
        stale.mkdir()
        (stale / "server.json").write_text(json.dumps(fake.__dict__))
        assert srv.server_status(stale)["state"] == "stale"
        assert srv.stop_server(stale, grace_s=1) is False
        assert not (stale / "server.json").exists()
        assert other.poll() is None and _banner(other_port) == b"other-process\n"
    finally:
        other.kill()
        other.wait()


# ---------------------------------------------------------------------------- R01-S7


def test_adapter_satisfies_tracking_store_protocol(
    store: MlflowTracking, mlflow_server: srv.ServerHandle, tmp_path: Path
) -> None:
    exp = f"factory/forecast-{_uid()}"
    local = MlflowTracking.local(tmp_path / "offline-mlflow")  # no server: direct SQLite file
    assert isinstance(store, TrackingStore) and isinstance(local, TrackingStore)
    assert isinstance(InMemoryTracking(), TrackingStore)

    for impl in (store, local):
        key = f"t-{_uid()}"
        run, source = _finished_run_with_bundle(impl, exp, key)
        listed = impl.find_runs(TAG_TRIAL, key)
        assert listed == [run] and isinstance(run, RunInfo)
        assert impl.get_run(run.run_id) == run and run.status == "FINISHED"
        mv = impl.ensure_model_version(f"forecast-{_uid()}", run.run_id, source, f"cand-{_uid()}")
        assert isinstance(mv, ModelVersionInfo) and mv.version == 1
        assert impl.get_model_version(mv.name, 1) == mv
        impl.set_alias(mv.name, "champion", 1)
        assert impl.resolve_alias(mv.name, "champion") == mv
        assert impl.find_runs(TAG_TRIAL, f"t-none-{_uid()}") == []

        # exception contract (interfaces/tracking.py): unknown run / version / alias -> KeyError,
        # with MLflow's RESOURCE_DOES_NOT_EXIST mapped, never leaked; the same as InMemoryTracking
        unknown_model = f"forecast-none-{_uid()}"
        mapped: list[tuple[Any, tuple[Any, ...]]] = [
            (impl.get_run, ("0" * 32,)),  # well-formed id, not in MLflow
            (impl.get_model_version, (mv.name, 7)),  # model exists, version does not
            (impl.get_model_version, (unknown_model, 1)),  # model does not exist
            (impl.resolve_alias, (unknown_model, "champion")),
        ]
        for fn, args in mapped:
            with pytest.raises(KeyError) as err:
                fn(*args)
            assert not isinstance(err.value, MlflowException)
            cause = err.value.__cause__
            assert isinstance(cause, MlflowException) and cause.error_code == "RESOURCE_DOES_NOT_EXIST"
        misses: list[tuple[Any, tuple[Any, ...]]] = [
            (impl.resolve_alias, (mv.name, "staging")),  # alias never set (mlflow: INVALID_PARAMETER_VALUE)
            (impl.get_run, ("not-a-run-id",)),
            (impl.get_model_version, (mv.name, 0)),
            (impl.get_model_version, ("bad name with spaces", 1)),
            (impl.resolve_alias, (mv.name, "bad alias")),
        ]
        for fn, args in misses:
            with pytest.raises(KeyError) as err:
                fn(*args)
            assert not isinstance(err.value, MlflowException)
    mem = InMemoryTracking()  # the shared double behaves the same way
    for fn, args in ((mem.get_run, ("0" * 32,)), (mem.get_model_version, ("m", 7))):
        with pytest.raises(KeyError):
            fn(*args)
    with pytest.raises(KeyError):
        mem.resolve_alias("m", "champion")

    # MLflow down: every protocol method raises TrackingUnavailable, quickly (bounded retries)
    dead = MlflowTracking.for_server(f"http://127.0.0.1:{free_port()}", lock_dir=tmp_path / "dead")
    calls = [
        lambda: dead.get_run("0" * 32),
        lambda: dead.find_runs(TAG_TRIAL, "t-x"),
        lambda: dead.get_model_version("m", 1),
        lambda: dead.resolve_alias("m", "champion"),
        lambda: dead.record(TrialRecord(trial_key="t-x", experiment=exp)),
    ]
    for call in calls:
        t0 = time.monotonic()
        with pytest.raises(TrackingUnavailable):
            call()
        assert time.monotonic() - t0 < 60
    # only loopback http or an absolute SQLite path are accepted
    for uri in ("http://10.0.0.5:5001", "https://127.0.0.1:5001", "databricks", "file:///tmp/mlruns"):
        with pytest.raises(ValueError):
            MlflowTracking(uri, lock_dir=tmp_path / "bad")
