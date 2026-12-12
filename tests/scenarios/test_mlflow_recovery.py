"""X05 (R01-S5): MLflow stopped / registration response lost.

The adapter talks to the real factory MLflow server through a loopback FlakyProxy, which can be
down (connection refused, as with a stopped server) or forward a request to MLflow, let it commit,
and drop the response. The control ledger stays the source of truth; reconciliation converges to
one logical run per trial and one registry version per candidate.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.control.ledger import Job, Ledger
from mlops_factory.interfaces.tracking import TrackingUnavailable
from mlops_factory.testing.kits.tracking import FlakyProxy, SharedServer
from mlops_factory.tracking import server as srv
from mlops_factory.tracking.mlflow_adapter import (
    OUTBOX_KIND,
    TAG_CANDIDATE,
    TAG_FAILURE,
    TAG_TRIAL,
    MlflowTracking,
    TrackingConflict,
    TrialRecord,
    record_or_queue,
)

pytestmark = [pytest.mark.slow, pytest.mark.timeout(900)]


@pytest.fixture(scope="module")
def server_pool(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory, worker_id: str
) -> Iterator[SharedServer]:
    """One MLflow server launch for this module across xdist workers (see testkit.SharedServer)."""
    root = tmp_path_factory.getbasetemp()
    base = (root if worker_id == "master" else root.parent) / "r01-test_mlflow_recovery-server"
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
def proxy(mlflow_server: srv.ServerHandle, server_pool: SharedServer) -> Iterator[FlakyProxy]:
    assert server_pool.launches() == 1  # the module's single server, whichever worker runs the test
    p = FlakyProxy(mlflow_server.host, mlflow_server.port).up()
    try:
        yield p
    finally:
        p.down()


def _uid() -> str:
    return uuid.uuid4().hex[:10]


def _job(led: Ledger, trial_key: str) -> Job:
    job, created = led.submit_job(
        "train",
        f"idem-{trial_key}",
        {"trial_key": trial_key},
        actor="test",
        case_id="anomaly_demo",
        trial_key=trial_key,
    )
    assert created
    for state in ("reserved", "running"):
        job = led.transition(job.job_id, state, expected_version=job.version, actor="executor")
    return job


def _end(led: Ledger, job: Job, state: str, failure_class: str | None = None) -> Job:
    job = led.get_job(job.job_id)
    fields: dict[str, Any] = {"failure_class": failure_class} if failure_class else {}
    return led.transition(job.job_id, state, expected_version=job.version, actor="executor", **fields)


def _attach_events(led: Ledger, job_id: str) -> list[str]:
    return [
        e["detail"]["external_run_id"]
        for e in led.events(job_id)
        if e["kind"] == "fields" and "external_run_id" in e["detail"]
    ]


def test_tracking_down_keeps_control_ledger_and_reconciles(
    mlflow_server: srv.ServerHandle, proxy: FlakyProxy, tmp_path: Path
) -> None:
    exp = f"factory/anomaly-{_uid()}"
    store = MlflowTracking.for_server(proxy.url, lock_dir=tmp_path / "locks")
    direct = MlflowTracking.for_server(mlflow_server.url, lock_dir=tmp_path / "locks")  # observer
    led = Ledger(tmp_path / "control.sqlite")
    keys = {k: f"t-{k}-{_uid()}" for k in ("down", "lost", "unattached", "crashed")}
    jobs = {k: _job(led, key) for k, key in keys.items()}

    def rec(k: str, **kw: Any) -> TrialRecord:
        return TrialRecord(
            trial_key=keys[k], experiment=exp, job_id=jobs[k].job_id, case_id="anomaly_demo", **kw
        )

    final = {
        "down": rec("down", status="FINISHED", params={"model": "iforest"}, metrics={"dev.ap": 0.47}),
        "lost": rec("lost", status="FINISHED", params={"model": "robust"}, metrics={"dev.ap": 0.41}),
        "unattached": rec("unattached", status="FINISHED", metrics={"dev.ap": 0.39}),
    }

    # 1) MLflow is down for the whole "down" job: every report is kept in the ledger outbox
    proxy.down()
    with pytest.raises(TrackingUnavailable):
        store.get_run("0" * 32)
    assert record_or_queue(store, led, rec("down", metrics={"loss": 0.9}), actor="trainer") is None
    _end(led, jobs["down"], "succeeded")
    assert record_or_queue(store, led, final["down"], actor="trainer") is None
    proxy.up()

    # 2) "lost": MLflow creates the run, the response is lost; the report is queued
    proxy.drop_response("POST", "/mlflow/runs/create")
    _end(led, jobs["lost"], "succeeded")
    assert record_or_queue(store, led, final["lost"], actor="trainer") is None
    assert proxy.dropped and len(direct.find_runs(TAG_TRIAL, keys["lost"])) == 1  # MLflow did commit

    # 3) "unattached": fully recorded, but the trainer died before writing the id to the ledger
    _end(led, jobs["unattached"], "succeeded")
    store.record(final["unattached"])

    # 4) "crashed": progress was recorded live, then the job failed without a final report
    assert record_or_queue(store, led, rec("crashed", metrics={"loss": 1.2}), actor="trainer") is not None
    _end(led, jobs["crashed"], "failed", failure_class="compute_resource")

    # the control ledger kept every job fact while MLflow was down or silent
    states = {k: led.get_job(j.job_id).state for k, j in jobs.items()}
    assert states == {
        "down": "succeeded",
        "lost": "succeeded",
        "unattached": "succeeded",
        "crashed": "failed",
    }
    assert [led.get_job(jobs[k].job_id).external_run_id for k in ("down", "lost", "unattached")] == [None] * 3
    assert len(led.outbox_pending(OUTBOX_KIND)) == 3  # down x2 (progress, final), lost x1
    assert direct.find_runs(TAG_TRIAL, keys["down"]) == []

    # reconciliation: replay, attach exactly once, close the failed job's dangling run
    rep = store.reconcile(led)
    assert not rep.unavailable and not rep.conflicts and not rep.missing and not rep.incomplete
    assert len(rep.replayed) == 3
    runs = {k: direct.find_runs(TAG_TRIAL, key) for k, key in keys.items()}
    assert {k: len(v) for k, v in runs.items()} == dict.fromkeys(keys, 1)  # one logical run each
    run = {k: v[0] for k, v in runs.items()}
    assert {k: led.get_job(j.job_id).external_run_id for k, j in jobs.items()} == {
        k: r.run_id for k, r in run.items()
    }
    assert set(rep.attached) == {jobs[k].job_id for k in ("down", "lost", "unattached")}
    assert rep.terminated == {run["crashed"].run_id: "FAILED"}
    assert {k: r.status for k, r in run.items()} == {
        "down": "FINISHED",
        "lost": "FINISHED",
        "unattached": "FINISHED",
        "crashed": "FAILED",
    }
    assert run["down"].params == {"model": "iforest"} and run["down"].metrics == {"loss": 0.9, "dev.ap": 0.47}
    assert (
        run["lost"].metrics == {"dev.ap": 0.41} and run["lost"].tags["factory.job_id"] == jobs["lost"].job_id
    )
    assert run["crashed"].tags[TAG_FAILURE] == "compute_resource"
    assert led.outbox_pending(OUTBOX_KIND) == []

    # a second reconciliation changes nothing; each job got its run id recorded exactly once
    again = store.reconcile(led)
    assert not again.changed and not again.unavailable and not again.conflicts
    for k, j in jobs.items():
        assert _attach_events(led, j.job_id) == [run[k].run_id]
        assert len(direct.find_runs(TAG_TRIAL, keys[k])) == 1
    assert led.verify_chain() == []

    # while MLflow is down, reconciliation reports it and leaves the ledger untouched
    led2_job = _job(led, f"t-later-{_uid()}")
    proxy.down()
    n_events = len(led.events())
    stopped = store.reconcile(led)
    assert stopped.unavailable and not stopped.changed
    assert len(led.events()) == n_events and led.get_job(led2_job.job_id).external_run_id is None
    led.close()


def test_lost_registration_response_maps_to_one_version(
    mlflow_server: srv.ServerHandle, proxy: FlakyProxy, tmp_path: Path
) -> None:
    exp = f"factory/vision-{_uid()}"
    name = f"vision-model-{_uid()}"
    store = MlflowTracking.for_server(proxy.url, lock_dir=tmp_path / "locks")
    direct = MlflowTracking.for_server(mlflow_server.url, lock_dir=tmp_path / "locks")
    key = f"t-{_uid()}"
    store.record(TrialRecord(trial_key=key, experiment=exp))
    run = store.find_runs(TAG_TRIAL, key)[0]
    store.client.log_text(run.run_id, "weights", "bundle/weights.txt")
    run = store.record(TrialRecord(trial_key=key, experiment=exp, status="FINISHED"))
    source = f"{store.client.get_run(run.run_id).info.artifact_uri}/bundle"

    def versions() -> list[tuple[int, str]]:
        found = direct.client.search_model_versions(f"name = '{name}'")
        return sorted((int(v.version), (v.tags or {}).get(TAG_CANDIDATE, "")) for v in found)

    # MLflow registers the version, but the response never reaches the caller
    proxy.drop_response("POST", "/mlflow/model-versions/create")
    with pytest.raises(TrackingUnavailable):
        store.ensure_model_version(name, run.run_id, source, "cand-1")
    assert len(proxy.dropped) == 1 and "model-versions/create" in proxy.dropped[0]
    assert versions() == [(1, "cand-1")]  # committed once; mlflow did not resend the POST

    # the retry finds the committed version instead of registering a second one
    mv = store.ensure_model_version(name, run.run_id, source, "cand-1")
    assert (mv.version, mv.run_id, mv.source) == (1, run.run_id, source)
    assert store.ensure_model_version(name, run.run_id, source, "cand-1") == mv
    assert versions() == [(1, "cand-1")]

    # the same loss while MLflow is down entirely: nothing is registered, the retry registers once
    proxy.down()
    with pytest.raises(TrackingUnavailable):
        store.ensure_model_version(name, run.run_id, source, "cand-2")
    proxy.up()
    assert versions() == [(1, "cand-1")]
    mv2 = store.ensure_model_version(name, run.run_id, source, "cand-2")
    assert mv2.version == 2 and versions() == [(1, "cand-1"), (2, "cand-2")]

    # the candidate key is the identity: a different run/source under it is refused
    other = f"t-{_uid()}"
    store.record(TrialRecord(trial_key=other, experiment=exp, status="FINISHED"))
    other_run = store.find_runs(TAG_TRIAL, other)[0]
    other_src = f"{store.client.get_run(other_run.run_id).info.artifact_uri}/bundle"
    with pytest.raises(TrackingConflict):
        store.ensure_model_version(name, other_run.run_id, other_src, "cand-1")
    assert versions() == [(1, "cand-1"), (2, "cand-2")]
    assert direct.get_model_version(name, 1) == mv
