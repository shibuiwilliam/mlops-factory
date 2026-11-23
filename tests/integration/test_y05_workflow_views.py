"""Y05-S1 and Y05-S3: the workflow views over HTTP (TestClient on loopback) on a fixture project.

The project is a temporary root with a control ledger and the stores the views read, all written through the
owning tasks' real APIs: the pipeline workflow's ledger mirror (`orchestration.ledger.mirror_outcome`), stage
jobs (`Ledger`), experiment and development loops (`loops.*.store`), an Optuna study database (`optuna`), the
asynchronous job store (`serving.jobs.JobStore`) and batch job rows.

S1: a running pipeline is shown as running, follows the ledger as its stages finish, and a stage that was
reused from the stage cache (a cache hit) is never shown as a new training; the search, the loops, the
asynchronous jobs and the batch jobs show their states and counts; a missing store is an explicit state.
The screens are the Vitest tests of the views, and one run of them on the real answers of this project.
S3: hostile content (canary strings and free text) is written into every place a workflow's input or output,
an exception message, a log tail or a job record could live, and none of it reaches any response, as a
human or as the agent; what does not have the shape of its field is replaced by a marker.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from mlops_factory.approval.tokens import register_actor
from mlops_factory.console.app import create_app
from mlops_factory.console.webcheck import offline_env
from mlops_factory.contracts.base import Role
from mlops_factory.control.db import connect, migrate, write_tx
from mlops_factory.control.ledger import Ledger
from mlops_factory.paths import FactoryPaths

PORT = 8300
BASE = f"http://127.0.0.1:{PORT}"
ORIGIN = {"Origin": BASE}
ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
MARKER = re.compile(r"text-sha256:[0-9a-f]{16}")
D1, D2, D3, D4 = (f"sha256:{c * 64}" for c in "1234")

CANARIES = {
    "sms": "CANARY-SMS-win-a-free-prize-7f3a9c",
    "history": "CANARY-CUSTOMER-HISTORY-c0ffee12",
    "label": "CANARY-EVAL-LABEL-5d2e77",
    "secret": "CANARY-SECRET-sk-live-0a1b2c3d4e",
    "payload": "CANARY-WORKFLOW-PAYLOAD-33aa21",
    "exception": "CANARY-EXCEPTION-MESSAGE-91be44",
    "stderr": "CANARY-STDERR-TAIL-77bb10",
    "output": "CANARY-MODEL-OUTPUT-1e9d00",
    "idem": "CANARY-IDEMPOTENCY-KEY-4f0a22",
    "holdout": "CANARY-HOLDOUT-VALUE-0.987654321",
}


# ----------------------------------------------------------------------------- the project


def make_project(root: Path) -> tuple[FactoryPaths, dict[str, str]]:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    paths = FactoryPaths(root)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    return paths, {
        "human": register_actor(paths, "alice", Role.reviewer),
        "agent": register_actor(paths, "claude", Role.agent),
    }


def wid(case: str, n: int) -> str:
    return f"pipeline-{case}-{n:010d}-{n:010d}-{n:09d}"


def event(led: Ledger, entity: str, entity_id: str, kind: str, detail: dict[str, Any]) -> None:
    with write_tx(led.conn):
        led._append_event(entity, entity_id, kind, "t", detail=detail)


def stage_event(
    led: Ledger,
    workflow: str,
    case: str,
    stage: str,
    status: str,
    *,
    job_id: str | None = None,
    run_id: str = "run-1",
    reason: str | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    hit = status == "hit"
    detail = {
        "idempotency_key": f"{workflow}:{run_id}:{stage}",
        "run_id": run_id,
        "request_id": None,
        "case": case,
        "request_digest": D1,
        "attempt": 1,
        "stage": stage,
        "status": status,
        "reason": reason or ("cache_hit" if hit else "executed"),
        "cache": "hit" if hit else "recorded",
        "cache_key": D2,
        "trained": status == "ran" and stage == "train",
        "job_id": job_id,
        "budget": "none" if hit else "settled",
        "quarantined": None,
        "output_digests": {},
    }
    event(led, "pipeline_workflow", workflow, "stage_recorded", {**detail, **(extra or {})})


def started(led: Ledger, workflow: str, case: str, run_id: str = "run-1") -> None:
    event(
        led,
        "pipeline_workflow",
        workflow,
        "workflow_started",
        {"run_id": run_id, "case": case, "request_digest": D1, "attempt": 1, "request_id": None},
    )


def finished(led: Ledger, workflow: str, case: str, state: str, reason: str, run_id: str = "run-1") -> None:
    event(
        led,
        "pipeline_workflow",
        workflow,
        "workflow_finished",
        {
            "run_id": run_id,
            "case": case,
            "request_digest": D1,
            "attempt": 1,
            "state": state,
            "reason": reason,
        },
    )


def stage_job(
    led: Ledger, case: str, key: str, *, wall: float | None = None, rss: float | None = None
) -> str:
    """A stage job of the ledger; with `wall` it ended `succeeded` with the executor's `resources`."""
    job, _ = led.submit_job(
        "pipeline.stage", key, {"positional": ["x"], "args": {"case": case}}, actor="t", case_id=case
    )
    job = led.transition(job.job_id, "reserved", expected_version=job.version, actor="t")
    job = led.transition(job.job_id, "running", expected_version=job.version, actor="t")
    if wall is not None:
        led.transition(
            job.job_id,
            "succeeded",
            expected_version=job.version,
            actor="t",
            result_json={"resources": {"wall_seconds": wall, "peak_rss_mib": rss}, "quarantined": None},
        )
    return job.job_id


def finish_job(led: Ledger, job_id: str, *, wall: float, rss: float) -> None:
    job = led.get_job(job_id)
    led.transition(
        job_id,
        "succeeded",
        expected_version=job.version,
        actor="t",
        result_json={"resources": {"wall_seconds": wall, "peak_rss_mib": rss}, "quarantined": None},
    )


@pytest.fixture
def project(tmp_path: Path) -> tuple[FactoryPaths, dict[str, str]]:
    return make_project(tmp_path / "proj")


def app_for(paths: FactoryPaths) -> Any:
    return create_app(paths.root, port=PORT)


def signed_in(app: Any, token: str) -> TestClient:
    client = TestClient(app, base_url=BASE, raise_server_exceptions=False)
    r = client.post("/api/session", json={"token": token}, headers=ORIGIN)
    assert r.status_code == 200, r.text
    return client


def get(client: TestClient, path: str, **params: Any) -> dict[str, Any]:
    r = client.get(path, params=params)
    assert r.status_code == 200, (path, r.status_code, r.text[:400])
    body: dict[str, Any] = r.json()
    return body


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree(root: Path) -> list[str]:
    """Every path below `root`, except the `-wal` and `-shm` sidecars SQLite itself makes for any reader of a
    WAL database (a read-only connection included); no database, directory or other file is ever created."""
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if not p.name.endswith(("-wal", "-shm")))


# ----------------------------------------------------------------------------- S1: pipelines


def test_s1_a_running_pipeline_is_shown_and_follows_the_ledger(
    project: tuple[FactoryPaths, dict[str, str]],
) -> None:
    paths, tokens = project
    w = wid("fraud", 7)
    with Ledger(paths.control_db) as led:
        started(led, w, "fraud")
        stage_event(led, w, "fraud", "validate", "hit")
        stage_event(led, w, "fraud", "split", "hit")
        features_job = stage_job(led, "fraud", "fraud:features:running")
    app = app_for(paths)
    try:
        with signed_in(app, tokens["human"]) as client:
            before = get(client, "/api/pipelines", case="fraud")
            item = before["items"][0]
            assert item["workflow_id"] == w
            assert item["status"] == "running"
            assert [(s["stage"], s["status"]) for s in item["stages"]] == [
                ("validate", "hit"),
                ("split", "hit"),
                ("features", "running"),
                ("train", "pending"),
                ("predict_dev", "pending"),
            ]
            assert item["cache_hits"]["value"] == 2 and item["training_runs"]["value"] == 0
            # a stage that has not ended has no time or memory: not measured, never 0
            running = item["stages"][2]
            assert (
                running["wall_seconds"]["state"] == "not_measured"
                and running["wall_seconds"]["value"] is None
            )
            assert before["total"]["value"] == 1 and before["refused"]["value"] == 0

            # the pipeline goes on: the stage ends, the training runs, the workflow ends
            with Ledger(paths.control_db) as led:
                finish_job(led, features_job, wall=3.25, rss=210.5)
                stage_event(led, w, "fraud", "features", "ran", job_id=features_job)
                train_job = stage_job(led, "fraud", "fraud:train:1", wall=12.5, rss=301.2)
                stage_event(led, w, "fraud", "train", "ran", job_id=train_job)
                stage_event(led, w, "fraud", "predict_dev", "hit")
                finished(led, w, "fraud", "succeeded", "completed")
            after = get(client, "/api/pipelines", case="fraud")["items"][0]
            assert after["status"] == "succeeded" and after["reason"] == "completed"
            by = {s["stage"]: s for s in after["stages"]}
            assert [by[s]["status"] for s in by] == ["hit", "hit", "ran", "ran", "hit"]
            assert by["train"]["trained"] is True and by["features"]["trained"] is False
            assert after["training_runs"]["value"] == 1 and after["cache_hits"]["value"] == 3
            assert (
                by["train"]["wall_seconds"]["value"] == 12.5 and by["train"]["peak_rss_mib"]["value"] == 301.2
            )
            assert by["features"]["wall_seconds"]["value"] == 3.25
            assert by["train"]["job_id"] == train_job and by["train"]["cache_key_digest"] == D2
            assert after["started_at"] is not None and after["ended_at"] is not None
    finally:
        app.state.console.close()


def test_s1_a_cache_hit_is_not_a_new_training(project: tuple[FactoryPaths, dict[str, str]]) -> None:
    paths, tokens = project
    w = wid("anomaly", 11)
    stages = ("validate", "split", "features", "train", "predict_dev")
    with Ledger(paths.control_db) as led:
        started(led, w, "anomaly")
        for s in stages:
            # the stored event of the `train` hit claims `trained` (a forged or damaged mirror)
            stage_event(led, w, "anomaly", s, "hit", extra={"trained": True} if s == "train" else None)
        finished(led, w, "anomaly", "succeeded", "completed")
    app = app_for(paths)
    try:
        with signed_in(app, tokens["human"]) as client:
            item = get(client, "/api/pipelines")["items"][0]
        assert item["status"] == "succeeded"
        assert item["training_runs"]["state"] == "measured" and item["training_runs"]["value"] == 0
        assert item["cache_hits"]["value"] == 5
        for s in item["stages"]:
            assert s["status"] == "hit" and s["trained"] is False and s["cache"] == "hit"
            for m in (s["wall_seconds"], s["peak_rss_mib"]):  # nothing ran: not applicable, not 0
                assert m["state"] == "not_measured" and m["reason"] == "not_applicable" and m["value"] is None
                assert "nothing ran" in m["note"]
    finally:
        app.state.console.close()


def test_s1_the_run_of_a_workflow_is_its_latest_and_a_stopped_run_stays_stopped(
    project: tuple[FactoryPaths, dict[str, str]],
) -> None:
    paths, tokens = project
    w = wid("nlp", 3)
    with Ledger(paths.control_db) as led:
        started(led, w, "nlp", "run-1")
        stage_event(led, w, "nlp", "validate", "hit", run_id="run-1")
        finished(led, w, "nlp", "stopped", "kill_switch", "run-1")
        started(led, w, "nlp", "run-2")  # a resumed run of the same workflow id
        stage_event(led, w, "nlp", "validate", "hit", run_id="run-2")
    app = app_for(paths)
    try:
        with signed_in(app, tokens["human"]) as client:
            items = get(client, "/api/pipelines")["items"]
        assert len(items) == 1  # one workflow id, shown once
        # run 2 has no recorded end and no stage job is active: unfinished, not running and not stopped
        assert items[0]["status"] == "unfinished" and items[0]["reason"] is None
    finally:
        app.state.console.close()


def test_s1_lists_are_newest_first_filtered_and_bounded(project: tuple[FactoryPaths, dict[str, str]]) -> None:
    paths, tokens = project
    with Ledger(paths.control_db) as led:
        for n, case in enumerate(["anomaly", "fraud", "anomaly", "nlp"], start=1):
            w = wid(case, n)
            started(led, w, case)
            finished(led, w, case, "failed", "stage_failed")
    app = app_for(paths)
    try:
        with signed_in(app, tokens["agent"]) as client:
            everything = get(client, "/api/pipelines")
            assert [i["workflow_id"] for i in everything["items"]] == [
                wid("nlp", 4),
                wid("anomaly", 3),
                wid("fraud", 2),
                wid("anomaly", 1),
            ]
            assert everything["total"]["value"] == 4
            assert all(i["status"] == "failed" and i["reason"] == "stage_failed" for i in everything["items"])
            page = get(client, "/api/pipelines", limit=2, offset=1)
            assert [i["workflow_id"] for i in page["items"]] == [wid("anomaly", 3), wid("fraud", 2)]
            assert page["total"]["value"] == 4 and page["limit"] == 2 and page["offset"] == 1
            only = get(client, "/api/pipelines", case="anomaly")
            assert only["total"]["value"] == 2 and {i["case"] for i in only["items"]} == {"anomaly"}
            one = get(client, "/api/pipelines", workflow=wid("fraud", 2))
            assert [i["workflow_id"] for i in one["items"]] == [wid("fraud", 2)]
            for bad in (
                {"limit": 101},
                {"limit": 0},
                {"offset": -1},
                {"case": "nope"},
                {"workflow": "pipeline-anomaly-1"},
                {"workflow": "x' OR '1'='1"},
                {"bogus": 1},
            ):
                r = client.get("/api/pipelines", params=bad)
                assert r.status_code == 422 and r.json()["error"] == "invalid_request", bad
    finally:
        app.state.console.close()


def test_s1_the_temporal_server_is_described_without_touching_it(
    project: tuple[FactoryPaths, dict[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlops_factory.orchestration import runtime

    paths, tokens = project
    w = wid("anomaly", 5)
    with Ledger(paths.control_db) as led:
        started(led, w, "anomaly")
    app = app_for(paths)
    try:
        with signed_in(app, tokens["human"]) as client:
            # no server record: stopped, no link, an explicit note
            body = get(client, "/api/pipelines")
            assert body["temporal"]["server"] == "stopped" and body["temporal"]["ui_url"] is None
            assert (
                body["temporal"]["note"] == "the Temporal server is not running: workflow history is not live"
            )
            assert body["items"][0]["temporal_ui"] is None
            # a record whose process is gone is stale
            (paths.factory / "temporal").mkdir(parents=True)
            (paths.factory / "temporal" / "server.json").write_text(
                json.dumps(
                    {
                        "pid": 2**22 + 12345,
                        "create_time": 1.0,
                        "host": "127.0.0.1",
                        "grpc_port": 17233,
                        "ui_port": 17234,
                        "db": "x",
                        "binary": "x",
                        "version": "1.6.1",
                        "token": "SERVER-OWNERSHIP-TOKEN",
                        "started_at": "2026-11-22T00:00:00Z",
                        "log": "x",
                    }
                ),
                encoding="utf-8",
            )
            stale = get(client, "/api/pipelines")
            assert stale["temporal"]["server"] == "stale" and stale["temporal"]["ui_url"] is None
            assert "SERVER-OWNERSHIP-TOKEN" not in json.dumps(stale)
            # a running server: the loopback UI of that workflow, as text
            monkeypatch.setattr(
                runtime,
                "server_status",
                lambda *_a, **_k: {"state": "running", "host": "127.0.0.1", "ui_port": 17234, "token": "x"},
            )
            run = get(client, "/api/pipelines")
            assert run["temporal"]["server"] == "running"
            assert run["temporal"]["ui_url"] == "http://127.0.0.1:17234"
            assert (
                run["items"][0]["temporal_ui"] == f"http://127.0.0.1:17234/namespaces/default/workflows/{w}"
            )
            assert run["temporal"]["note"] == "recorded process alive; gRPC not probed"
            assert "not running" not in json.dumps(run["temporal"])
            # a record that names another host gives no link
            monkeypatch.setattr(
                runtime,
                "server_status",
                lambda *_a, **_k: {"state": "running", "host": "evil.example.com", "ui_port": 17234},
            )
            other = get(client, "/api/pipelines")
            assert other["temporal"]["ui_url"] is None and other["items"][0]["temporal_ui"] is None
            # a running server with an odd address is not said to be stopped
            assert other["temporal"]["server"] == "running"
            assert other["temporal"]["note"] == "the Temporal server record names no loopback UI address"
            # the server's status cannot be read: explicit, not a failure
            monkeypatch.setattr(
                runtime, "server_status", lambda *_a, **_k: (_ for _ in ()).throw(OSError("x"))
            )
            broken = get(client, "/api/pipelines")
            assert broken["temporal"]["server"] == "unreadable" and broken["items"]
            assert broken["temporal"]["note"] == "the Temporal server state cannot be established"
    finally:
        app.state.console.close()


def test_s1_the_runner_record_of_a_case_is_listed_without_its_log(
    project: tuple[FactoryPaths, dict[str, str]],
) -> None:
    paths, tokens = project
    work = paths.work / "anomaly"
    work.mkdir(parents=True)
    record = {
        "case": "anomaly",
        "started_at": "2026-11-22T01:00:00+00:00",
        "exit_code": 0,
        "stale_before": [],
        "ran": ["features"],
        "cache_hits": ["validate", "split", "train", "predict_dev"],
        "stages": {"validate": "hit"},
        "stage_cache_keys": {"validate": D2},
        "workflow_id": wid("anomaly", 9),
        "state": "succeeded",
        "reason": "completed",
        "training_runs": 0,
        "stderr_tail": CANARIES["stderr"],
        "wall_seconds": 4.5,
    }
    (work / "pipeline-run.json").write_text(json.dumps(record), encoding="utf-8")
    (paths.work / "fraud").mkdir()
    (paths.work / "fraud" / "pipeline-run.json").write_text(
        "{not json" + CANARIES["payload"], encoding="utf-8"
    )
    app = app_for(paths)
    try:
        with signed_in(app, tokens["human"]) as client:
            body = get(client, "/api/pipelines")
        runs = {r["case"]: r for r in body["last_runs"]}
        assert set(runs) == {"anomaly", "fraud"}
        a = runs["anomaly"]
        assert a["workflow_id"] == wid("anomaly", 9) and a["status"] == "succeeded"
        assert a["ran_stages"] == ["features"] and a["cache_hit_stages"] == [
            "validate",
            "split",
            "train",
            "predict_dev",
        ]
        assert a["training_runs"]["value"] == 0 and a["wall_seconds"]["value"] == 4.5
        assert a["exit_code"]["value"] == 0
        assert runs["fraud"]["integrity"] == "unreadable" and runs["fraud"]["exit_code"]["state"] == "refused"
        text = json.dumps(body)
        assert CANARIES["stderr"] not in text and CANARIES["payload"] not in text
    finally:
        app.state.console.close()


# ----------------------------------------------------------------------------- S1: asynchronous jobs


def make_jobs(paths: FactoryPaths) -> dict[str, str]:
    """Jobs through the real store: queued, running, succeeded (with a result), failed, cancelled."""
    from mlops_factory.serving.jobs import JobLimits, JobStore

    store = JobStore.open(paths, limits=JobLimits(max_active_jobs=20, max_active_per_owner=20))
    ids: dict[str, str] = {}
    records = [{"sms_text": CANARIES["sms"], "history": CANARIES["history"], "n": 1}]
    for name, case, n in (
        ("queued", "nlp", 1),
        ("running", "nlp", 2),
        ("succeeded", "fraud", 3),
        ("failed", "fraud", 1),
        ("cancelled", "anomaly", 1),
    ):
        created = store.create(
            owner="alice",
            case=case,
            records=[{**records[0], "n": i} for i in range(n)],
            client_key=f"{CANARIES['idem']}-{name}",
        )
        ids[name] = created.record.job_id
    store.claim_run(ids["running"])
    store.claim_run(ids["succeeded"])
    store.finish_success(
        ids["succeeded"],
        json.dumps({"predictions": [{"score": 0.5, "note": CANARIES["output"]}]}).encode(),
        release_id="rel-" + "a" * 64,
        candidate=D3,
        model_version=2,
    )
    store.claim_run(ids["failed"])
    store.finish_failure(ids["failed"], "upstream_unavailable", 503)
    store.system_cancel(ids["cancelled"])
    return ids


def test_s1_asynchronous_jobs_show_state_and_counts_and_only_a_reference_of_the_key(
    project: tuple[FactoryPaths, dict[str, str]],
) -> None:
    paths, tokens = project
    ids = make_jobs(paths)
    db = paths.factory / "inference-jobs" / "jobs.sqlite"
    before_db, before_tree = sha(db), tree(paths.factory / "inference-jobs")
    app = app_for(paths)
    try:
        with signed_in(app, tokens["human"]) as client:
            body = get(client, "/api/async-jobs", limit=100)
            assert (
                body["store"] == "present" and body["total"]["value"] == 5 and body["refused"]["value"] == 0
            )
            by_id = {i["job_id"]: i for i in body["items"]}
            assert set(by_id) == set(ids.values())
            expected = {
                "queued": ("queued", None, 1),
                "running": ("running", None, 2),
                "succeeded": ("succeeded", "completed", 3),
                "failed": ("failed", "upstream_unavailable", 1),
                "cancelled": ("cancelled", "workflow_cancelled", 1),
            }
            for name, (status, reason, n) in expected.items():
                item = by_id[ids[name]]
                assert (item["status"], item["reason"], item["record_count"]["value"]) == (
                    status,
                    reason,
                    n,
                ), name
            done = by_id[ids["succeeded"]]
            assert done["result_available"] is True and done["case"] == "fraud"
            assert done["candidate"] == D3 and done["model_version"] == 2
            assert done["release_id"] == "rel-" + "a" * 64
            assert done["result_bytes"]["state"] == "measured" and done["result_bytes"]["value"] > 0
            assert by_id[ids["queued"]]["result_available"] is False
            assert by_id[ids["queued"]]["result_bytes"]["state"] == "not_measured"
            assert done["created_at"] is not None and done["finished_at"] is not None
            assert by_id[ids["queued"]]["started_at"] is None  # not started: no time, not 1970
            # the key is not shown, nor any reference to it: only that the client chose one
            assert all(i["deduplicated_by_client"] is True for i in body["items"])
            assert all("idempotency" not in k for i in body["items"] for k in i)
            counts = {c["status"]: c["count"]["value"] for c in body["status_counts"]}
            assert counts == {
                "queued": 1,
                "running": 1,
                "succeeded": 1,
                "failed": 1,
                "cancelled": 1,
                "expired": 0,
                "deleted": 0,
            }
            # the counts cover the case chosen, in every status; the status filter does not change them
            nlp = get(client, "/api/async-jobs", case="nlp")
            assert {c["status"]: c["count"]["value"] for c in nlp["status_counts"]} == {
                "queued": 1,
                "running": 1,
                "succeeded": 0,
                "failed": 0,
                "cancelled": 0,
                "expired": 0,
                "deleted": 0,
            }
            assert nlp["total"]["value"] == 2
            failed_nlp = get(client, "/api/async-jobs", case="nlp", status="failed")
            assert failed_nlp["total"]["value"] == 0
            assert {c["status"]: c["count"]["value"] for c in failed_nlp["status_counts"]} == {
                c["status"]: c["count"]["value"] for c in nlp["status_counts"]
            }
            only = get(client, "/api/async-jobs", status="failed")
            assert only["total"]["value"] == 1 and only["items"][0]["job_id"] == ids["failed"]
            fraud = get(client, "/api/async-jobs", case="fraud")
            assert fraud["total"]["value"] == 2
            text = json.dumps(body)
            for name in ("idem", "sms", "history", "output"):
                assert CANARIES[name] not in text, name
            for bad in ({"status": "exploding"}, {"case": "nope"}, {"limit": 101}, {"x": 1}):
                assert client.get("/api/async-jobs", params=bad).status_code == 422
    finally:
        app.state.console.close()
    # reading opened nothing for writing: the store is byte for byte what it was and nothing was created
    assert sha(db) == before_db and tree(paths.factory / "inference-jobs") == before_tree


def test_s1_a_guessable_client_key_is_not_in_any_response_nor_any_hash_of_it(
    project: tuple[FactoryPaths, dict[str, str]],
) -> None:
    import base64
    import zlib

    from mlops_factory.serving.jobs import JobLimits, JobStore

    paths, tokens = project
    key = "order-20261122-0007"
    store = JobStore.open(paths, limits=JobLimits(max_active_jobs=20, max_active_per_owner=20))
    keyed = store.create(owner="alice", case="fraud", records=[{"a": 1}], client_key=key).record.job_id
    keyless = store.create(owner="alice", case="fraud", records=[{"a": 2}], client_key=None).record.job_id
    forms = [key, f"{keyed}:{key}", f"idempotency:{keyed}:{key}", f"alice:{key}", f"idem:{keyed}:{key}"]
    needles = {key, key.upper(), base64.b64encode(key.encode()).decode(), key.encode().hex()}
    for form in forms:
        raw = form.encode()
        for algo in (hashlib.sha256, hashlib.sha1, hashlib.md5, hashlib.sha512):
            digest = algo(raw).hexdigest()
            needles |= {digest, digest[:16], digest[:12], digest[:8]}
        needles.add(f"{zlib.crc32(raw):08x}")
    app = app_for(paths)
    try:
        for who in ("human", "agent"):
            with signed_in(app, tokens[who]) as client:
                body = get(client, "/api/async-jobs", limit=100)
                by_id = {i["job_id"]: i for i in body["items"]}
                assert by_id[keyed]["deduplicated_by_client"] is True
                assert by_id[keyless]["deduplicated_by_client"] is False
                everything = body | {"all": [client.get(p).text for p in ENDPOINTS]}
                text = json.dumps(everything).lower()
                for needle in needles:
                    assert needle.lower() not in text, (who, needle)
                assert "idempotency" not in text and not any("idem" in k for k in by_id[keyed])
    finally:
        app.state.console.close()


def test_s1_a_missing_job_store_is_absent_not_an_empty_list_and_is_not_created(
    project: tuple[FactoryPaths, dict[str, str]],
) -> None:
    paths, tokens = project
    app = app_for(paths)
    try:
        with signed_in(app, tokens["human"]) as client:
            body = get(client, "/api/async-jobs")
    finally:
        app.state.console.close()
    assert body["store"] == "absent" and body["items"] is None and body["status_counts"] is None
    assert body["total"]["state"] == "not_measured" and body["total"]["reason"] == "unavailable"
    assert body["total"]["value"] is None
    assert body["total"]["note"] == "the job store does not exist: the job API was not used here"
    assert not (paths.factory / "inference-jobs").exists()


def test_s1_a_damaged_job_store_is_unreadable_and_a_symlinked_one_is_not_followed(
    project: tuple[FactoryPaths, dict[str, str]],
) -> None:
    paths, tokens = project
    store = paths.factory / "inference-jobs"
    store.mkdir(parents=True)
    (store / "jobs.sqlite").write_bytes(b"this is not a database " + CANARIES["payload"].encode())
    app = app_for(paths)
    try:
        with signed_in(app, tokens["human"]) as client:
            damaged = get(client, "/api/async-jobs")
            assert damaged["store"] == "unreadable" and damaged["items"] is None
            assert damaged["total"]["state"] == "not_measured"
            (store / "jobs.sqlite").unlink()
            elsewhere = paths.root.parent / "elsewhere"
            elsewhere.mkdir()
            (store / "jobs.sqlite").symlink_to(elsewhere / "jobs.sqlite")
            linked = get(client, "/api/async-jobs")
            assert linked["store"] == "unreadable" and linked["items"] is None
            assert CANARIES["payload"] not in json.dumps(damaged)
    finally:
        app.state.console.close()


# ----------------------------------------------------------------------------- S1: batch jobs


def make_batch(paths: FactoryPaths) -> None:
    conn = connect(paths.control_db)
    try:
        rows = [
            ("a", "fraud", "completed", 1000, 4, 4, 3, "now"),
            ("b", "nlp", "running", 500, 5, 2, None, None),
            ("c", "anomaly", "failed", 40, 2, 0, None, "now"),
        ]
        for key, case, state, n_rows, n_chunks, committed, failed, ended in rows:
            manifest = D4 if state == "completed" else None
            conn.execute(
                "INSERT INTO batch_jobs(job_key, case_id, candidate, release_id, bundle, input_digest,"
                " key_json,"
                " n_rows, chunk_rows, n_chunks, row_ids_digest, state, failed_rows, manifest_digest,"
                " manifest_path, last_error, created_at, updated_at, ended_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    "bj-" + key * 64,
                    case,
                    D3,
                    "rel-" + "b" * 64,
                    "bundle",
                    D1,
                    "{}",
                    n_rows,
                    250,
                    n_chunks,
                    D2,
                    state,
                    failed,
                    manifest,
                    f"/Users/someone/{CANARIES['secret']}/manifest.json",
                    f"{CANARIES['exception']} {CANARIES['sms']}",
                    "2026-11-22T01:00:00+00:00",
                    "2026-11-22T01:05:00+00:00",
                    "2026-11-22T01:05:00+00:00" if ended else None,
                ),
            )
            for i in range(n_chunks):
                chunk_state = "committed" if i < committed else "pending"
                conn.execute(
                    "INSERT INTO batch_chunks(job_key, chunk_index, first_row, n_rows, row_ids_digest, state,"
                    " attempts, output_digest, scored_rows, failed_rows, committed_at, updated_at)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        "bj-" + key * 64,
                        i,
                        i * 250,
                        250,
                        D2,
                        chunk_state,
                        1,
                        D4 if chunk_state == "committed" else None,
                        250 if chunk_state == "committed" else None,
                        0 if chunk_state == "committed" else None,
                        "2026-11-22T01:02:00+00:00" if chunk_state == "committed" else None,
                        "2026-11-22T01:02:00+00:00",
                    ),
                )
        conn.commit()
    finally:
        conn.close()


def test_s1_batch_jobs_show_state_and_counts_without_rows_paths_or_errors(
    project: tuple[FactoryPaths, dict[str, str]],
) -> None:
    paths, tokens = project
    make_batch(paths)
    app = app_for(paths)
    try:
        with signed_in(app, tokens["human"]) as client:
            body = get(client, "/api/batch-jobs")
            assert body["total"]["value"] == 3 and body["refused"]["value"] == 0
            by_case = {i["case"]: i for i in body["items"]}
            done, running, failed = by_case["fraud"], by_case["nlp"], by_case["anomaly"]
            assert done["job_id"] == "bj-" + "a" * 16 and done["status"] == "completed"
            assert (done["row_count"]["value"], done["chunk_count"]["value"]) == (1000, 4)
            assert done["committed_chunk_count"]["value"] == 4 and done["failed_row_count"]["value"] == 3
            assert done["candidate"] == D3 and done["release_id"] == "rel-" + "b" * 64
            # a job still running has not counted failed rows: not recorded, not 0
            assert running["status"] == "running" and running["committed_chunk_count"]["value"] == 2
            assert running["failed_row_count"]["state"] == "not_measured"
            assert running["ended_at"] is None and failed["status"] == "failed"
            assert get(client, "/api/batch-jobs", status="running")["total"]["value"] == 1
            assert get(client, "/api/batch-jobs", case="fraud")["total"]["value"] == 1
            text = json.dumps(body)
            for name in ("secret", "exception", "sms"):
                assert CANARIES[name] not in text, name
            assert "/Users/" not in text and "manifest" not in text
    finally:
        app.state.console.close()


# ----------------------------------------------------------------------------- S1: the search and the loops


def search_world(paths: FactoryPaths, *, hostile: bool = False) -> dict[str, Any]:
    """A finished search loop of the forecast case: three trials of one study (one failed), trial 2 adopted,
    the loop ended at its trial cap; a real Optuna study database holds the working copy."""
    import optuna

    from mlops_factory.loops.experiment import store

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tuning = {"enabled": True, "sampler": "tpe", "seed": 0, "trials_per_range": 3}
    dims = [
        {"path": "train.hgb.max_iter", "model": "hgb", "kind": "int", "low": 50, "high": 400, "choices": []},
        {
            "path": "train.hgb.loss",
            "model": "hgb",
            "kind": "choice",
            "choices": ["squared_error", "poisson"],
        },
    ]
    values = {0: 0.61, 1: None, 2: 0.64}
    out: dict[str, Any] = {"loop": "exploop-req-forecast-1", "wid": wid("forecast", 21), "values": values}
    with Ledger(paths.control_db) as led:
        view = store.create(
            led,
            "req-forecast",
            actor="t",
            generation=1,
            detail={"case": "forecast", "tuning": tuning, "executed_code": "x", "code_root": "x"},
        )
        out["loop"] = view.loop_id
        view = store.append(led, view, "transition", "t", to_state="proposing", detail={})
        view = store.append(led, view, "proposal", "t", detail={"hypothesis": {}, "source": "claude"})
        extra = (
            {"holdout_value": CANARIES["holdout"], "acceptance_metric": CANARIES["holdout"]}
            if hostile
            else {}
        )
        view = store.append(
            led,
            view,
            "range_admitted",
            "t",
            detail={
                "proposal": 0,
                "space_digest": D3,
                "model": "hgb",
                "ranges": {},
                "fixed": {},
                "dimensions": dims,
                "expected": {},
                "trials_per_range": 3,
                **extra,
            },
        )
        for n in (0, 1, 2):
            idx = n + 1
            view = store.append(
                led,
                view,
                "proposal",
                "t",
                detail={"hypothesis": {}, "source": "optuna", "tuning": {"range": 0}},
            )
            view = store.append(
                led,
                view,
                "trial_admitted",
                "t",
                detail={"trial": n + 1, "proposal": idx, "params": {"train.hgb.max_iter": 100 + n}},
            )
            if values[n] is not None:
                view = store.append(
                    led,
                    view,
                    "trial_result",
                    "t",
                    detail={"trial": n + 1, "attempt": 1, "ok": True, "outputs": {"run": "r"}},
                )
            outcome = "adopted" if n == 2 else "kept"
            if values[n] is not None:
                view = store.append(
                    led,
                    view,
                    "decision",
                    "t",
                    detail={"trial": n + 1, "outcome": outcome, "verdict": "pass", "metric": {"name": "x"}},
                )
            record = {
                "schema_version": "factory.tuning.trial_record/v1",
                "case": "forecast",
                "state": "complete" if values[n] is not None else "failed",
                "params": {"train.hgb.max_iter": 100 + n, "train.hgb.loss": "poisson"},
                "value": values[n],
                "outcome_reason": None if values[n] is not None else "tell_refused",
                "tuning": {
                    "study_id": "s",
                    "trial_number": n,
                    "sampler": "tpe",
                    "seed": 0,
                    "direction": "maximize",
                    "parallelism": 1,
                },
                "space_digest": D3,
                "experiment_digest": D4,
                **({"holdout_value": CANARIES["holdout"]} if hostile else {}),
            }
            view = store.append(
                led,
                view,
                "tuning_trial",
                "t",
                detail={
                    "proposal": idx,
                    "trial": n + 1,
                    "record": record,
                    "workflow": {
                        "workflow_id": out["wid"] if n == 2 else CANARIES["payload"],
                        "engine": "temporal",
                    },
                    "workflow_problems": [],
                    "orphan_study": False,
                    **({"holdout_value": CANARIES["holdout"]} if hostile else {}),
                },
            )
        view = store.append(
            led, view, "range_closed", "t", detail={"proposal": 0, "reason": "drawn", "trials": 3}
        )
        store.append(
            led,
            view,
            "transition",
            "t",
            to_state="kept",
            detail={"reason": "trial_cap", "best_trial": 3, "stop_rule": {"note": CANARIES["exception"]}},
        )
    db = paths.factory / "tuning" / "forecast.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(storage=f"sqlite:///{db}", study_name="forecast-study")
    study.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=3)
    return out


def test_s1_a_search_shows_study_trials_best_adopted_and_the_stop_reason(
    project: tuple[FactoryPaths, dict[str, str]],
) -> None:
    paths, tokens = project
    world = search_world(paths)
    db = paths.factory / "tuning" / "forecast.db"
    before = sha(db)
    app = app_for(paths)
    try:
        with signed_in(app, tokens["human"]) as client:
            body = get(client, "/api/tuning")
            only = get(client, "/api/tuning", loop=world["loop"])
            assert get(client, "/api/tuning", case="fraud")["items"] == []
    finally:
        app.state.console.close()
    assert sha(db) == before  # the working store was opened read-only
    assert body["optimism_notice"].startswith("The dev value of a trial a search selected from is optimistic")
    assert body["search_count"]["state"] == "measured" and body["search_count"]["value"] == 1
    assert body["total"]["value"] == 1 and only["items"] == body["items"]
    s = body["items"][0]
    assert s["loop_id"] == world["loop"] and s["case"] == "forecast"
    assert s["status"] == "kept" and s["stop_reason"] == "trial_cap"
    assert (s["sampler"], s["seed"], s["direction"], s["trials_per_range"]) == ("tpe", 0, "maximize", 3)
    assert s["dev_values_optimistic"] is True
    assert s["trial_count"]["value"] == 3 and s["trials_truncated"] is False
    assert s["study"]["db"] == "present" and s["study"]["studies"]["value"] == 1
    assert s["study"]["db_trials"]["value"] == 3
    trials = s["trials"]
    assert [(t["study_trial"], t["status"]) for t in trials] == [
        (0, "complete"),
        (1, "failed"),
        (2, "complete"),
    ]
    assert [t["dev_value"]["value"] for t in trials] == [0.61, None, 0.64]
    # a trial with no value says why (a failed trial has none), never 0; a value carries the optimism note
    assert (
        trials[1]["dev_value"]["state"] == "not_measured"
        and trials[1]["dev_value"]["reason"] == "not_applicable"
    )
    assert trials[1]["reason"] == "tell_refused"
    assert "optimistic after selection" in trials[0]["dev_value"]["note"]
    assert {(p["path"], p["setting"]) for p in trials[2]["params"]} == {
        ("train.hgb.max_iter", 102),
        ("train.hgb.loss", "poisson"),
    }
    assert [t["decision"] for t in trials] == ["kept", None, "adopted"]
    assert s["best_trial"] == 2 and s["best_dev_value"]["value"] == 0.64
    assert "optimistic after selection" in s["best_dev_value"]["note"]
    assert s["adopted_chain"] == [3] and s["incumbent_trial"] == 3
    # only a workflow id of the right shape is shown; the rest is a marker of its bytes
    assert trials[2]["workflow_id"] == world["wid"] and MARKER.fullmatch(trials[0]["workflow_id"])
    (rng,) = s["ranges"]
    assert rng["space_digest"] == D3 and rng["points"] == 3 and rng["closed"] is True
    dims = {d["path"]: d for d in rng["dimensions"]}
    assert (dims["train.hgb.max_iter"]["low"], dims["train.hgb.max_iter"]["high"]) == (50, 400)
    assert dims["train.hgb.loss"]["choices"] == ["squared_error", "poisson"]
    assert CANARIES["exception"] not in json.dumps(body)


def test_s1_a_refused_study_database_is_named_and_never_unpickled(
    project: tuple[FactoryPaths, dict[str, str]],
) -> None:
    import sqlite3

    paths, tokens = project
    search_world(paths)
    db = paths.factory / "tuning" / "forecast.db"
    con = sqlite3.connect(db)
    con.execute(
        "INSERT INTO study_user_attributes(study_id, key, value_json) VALUES (1, 'evil', ?)",
        (b"\x80\x04K\x01.",),
    )
    con.commit()
    con.close()
    before = sha(db)
    app = app_for(paths)
    try:
        with signed_in(app, tokens["human"]) as client:
            s = get(client, "/api/tuning")["items"][0]
    finally:
        app.state.console.close()
    assert s["study"]["db"] == "refused" and s["study"]["refusal"] == "pickle_in_db"
    assert s["study"]["studies"]["state"] == "refused"
    assert len(s["trials"]) == 3  # the ledger, not the study, is the source of the trials
    assert sha(db) == before
    db.unlink()
    app = app_for(paths)
    try:
        with signed_in(app, tokens["human"]) as client:
            missing = get(client, "/api/tuning")["items"][0]["study"]
    finally:
        app.state.console.close()
    assert missing["db"] == "missing" and missing["studies"]["reason"] == "unavailable"


def test_s1_experiment_and_development_loops_show_state_counts_and_stop_reason(
    project: tuple[FactoryPaths, dict[str, str]],
) -> None:
    from mlops_factory.loops import store as dev_store

    paths, tokens = project
    world = search_world(paths)
    with Ledger(paths.control_db) as led:
        view = dev_store.create(led, "Y05", actor="t", generation=1, detail={"baseline": "x"})
        view = dev_store.append(led, view, "transition", "t", to_state="implementing", detail={})
        view = dev_store.append(led, view, "transition", "t", to_state="fast_checks", detail={})
        view = dev_store.append(
            led, view, "transition", "t", to_state="fixing", detail={"failure": {"sig": "a"}}
        )
        view = dev_store.append(led, view, "transition", "t", to_state="implementing", detail={})
        dev_store.append(
            led,
            view,
            "transition",
            "t",
            to_state="waiting_human",
            detail={
                "reason": "same_failure_twice",
                "resume_to": "implementing",
                "note": CANARIES["exception"],
            },
        )
    app = app_for(paths)
    try:
        with signed_in(app, tokens["agent"]) as client:
            body = get(client, "/api/development")
            dev_only = get(client, "/api/development", kind="development")
            exp_only = get(client, "/api/development", kind="experiment", case="forecast")
            assert get(client, "/api/development", kind="experiment", case="fraud")["items"] == []
    finally:
        app.state.console.close()
    by_kind = {i["kind"]: i for i in body["items"]}
    assert body["total"]["value"] == 2 and set(by_kind) == {"experiment", "development"}
    dev, exp = by_kind["development"], by_kind["experiment"]
    assert dev["loop_id"] == "devloop-Y05-1" and dev["status"] == "waiting_human"
    assert dev["stop_reason"] == "same_failure_twice"
    assert dev["attempts"]["value"] == 2 and dev["fixes"]["value"] == 1
    assert dev["trials"]["state"] == "not_measured" and dev["trials"]["reason"] == "not_applicable"
    assert exp["loop_id"] == world["loop"] and exp["status"] == "kept" and exp["stop_reason"] == "trial_cap"
    assert exp["searched"] is True and exp["trials"]["value"] == 3 and exp["incumbent_trial"] == 3
    assert exp["fixes"]["state"] == "not_measured"
    assert [i["kind"] for i in dev_only["items"]] == ["development"]
    assert [i["loop_id"] for i in exp_only["items"]] == [world["loop"]]
    assert CANARIES["exception"] not in json.dumps(body)


def test_s1_a_case_filter_shows_experiment_loops_of_that_case_only(
    project: tuple[FactoryPaths, dict[str, str]],
) -> None:
    from mlops_factory.loops import store as dev_store

    paths, tokens = project
    world = search_world(paths)
    with Ledger(paths.control_db) as led:
        dev_store.create(led, "Y05", actor="t", generation=1, detail={})
    app = app_for(paths)
    try:
        with signed_in(app, tokens["human"]) as client:
            both = get(client, "/api/development")
            only = get(client, "/api/development", case="forecast")
    finally:
        app.state.console.close()
    assert {i["kind"] for i in both["items"]} == {"experiment", "development"}
    assert [i["loop_id"] for i in only["items"]] == [world["loop"]] and only["total"]["value"] == 1


def many_trials(paths: FactoryPaths, values: list[float], nameless: frozenset[int] = frozenset()) -> str:
    """A search loop with one `tuning_trial` event per value (numbered 0..n-1 unless nameless)."""
    from mlops_factory.loops.experiment import store

    tuning = {"enabled": True, "sampler": "tpe", "seed": 0, "trials_per_range": 200}
    with Ledger(paths.control_db) as led:
        view = store.create(
            led, "req-many", actor="t", generation=1, detail={"case": "forecast", "tuning": tuning}
        )
        view = store.append(led, view, "transition", "t", to_state="proposing", detail={})
        for i, value in enumerate(values):
            numbered = {"direction": "maximize", "seed": 0} | ({} if i in nameless else {"trial_number": i})
            record = {
                "case": "forecast",
                "state": "complete",
                "params": {},
                "value": value,
                "tuning": numbered,
            }
            view = store.append(
                led,
                view,
                "tuning_trial",
                "t",
                detail={"proposal": i + 1, "trial": None, "record": record, "workflow": None},
            )
        return view.loop_id


def test_s1_the_best_trial_is_over_all_trials_not_the_first_hundred(
    project: tuple[FactoryPaths, dict[str, str]],
) -> None:
    paths, tokens = project
    values = [0.5 + i / 1000 for i in range(130)]  # rising: trial 129 is the last and highest ...
    values[120] = 0.99  # ... except trial 120, beyond the first 100 listed, which is the best of all
    many_trials(paths, values)
    app = app_for(paths)
    try:
        with signed_in(app, tokens["human"]) as client:
            (s,) = get(client, "/api/tuning")["items"]
    finally:
        app.state.console.close()
    assert s["trial_count"]["value"] == 130 and s["trials_truncated"] is True and len(s["trials"]) == 100
    assert s["best_trial"] == 120 and s["best_dev_value"]["value"] == 0.99
    assert s["best_dev_value"]["n"] == 130
    assert max(t["dev_value"]["value"] for t in s["trials"]) < 0.99  # the best is not among those listed


def test_s1_a_trial_with_no_number_is_not_number_zero_and_is_never_named_best(
    project: tuple[FactoryPaths, dict[str, str]],
) -> None:
    paths, tokens = project
    many_trials(paths, [0.4, 0.9, 0.5], frozenset({1}))  # the best value belongs to a trial with no number
    app = app_for(paths)
    try:
        with signed_in(app, tokens["human"]) as client:
            (s,) = get(client, "/api/tuning")["items"]
    finally:
        app.state.console.close()
    assert [t["study_trial"] for t in s["trials"]] == [0, None, 2]  # not 0 for the missing one
    assert s["best_trial"] is None
    assert s["best_dev_value"]["state"] == "not_measured" and s["best_dev_value"]["reason"] == "unknown"
    assert s["best_dev_value"]["value"] is None


# ------------------------------------------------------------------- S1/S3: unavailable, not a crash


def test_s1_a_missing_or_damaged_ledger_is_an_explicit_unavailable_state(tmp_path: Path) -> None:
    paths, tokens = make_project(tmp_path / "proj")
    app = app_for(paths)
    try:
        with signed_in(app, tokens["human"]) as client:
            # the ledger is damaged while the console runs (the console refuses to start on a damaged one)
            for suffix in ("", "-wal", "-shm"):
                paths.control_db.with_name(paths.control_db.name + suffix).unlink(missing_ok=True)
            paths.control_db.write_bytes(b"not a ledger " + CANARIES["payload"].encode() * 20)
            for path in ("/api/pipelines", "/api/tuning", "/api/development", "/api/batch-jobs"):
                r = client.get(path)
                assert r.status_code in (200, 503), (path, r.status_code)
                if r.status_code == 200:
                    body = r.json()
                    assert body["items"] is None, path
                    assert body["total"]["state"] == "not_measured" and body["total"]["value"] is None, path
                    assert body["total"]["reason"] == "unavailable", path
                assert CANARIES["payload"] not in r.text, path
    finally:
        app.state.console.close()


def test_s1_a_project_with_nothing_yet_shows_empty_measured_lists(
    project: tuple[FactoryPaths, dict[str, str]],
) -> None:
    paths, tokens = project
    app = app_for(paths)
    try:
        with signed_in(app, tokens["human"]) as client:
            for path in ("/api/pipelines", "/api/tuning", "/api/development", "/api/batch-jobs"):
                body = get(client, path)
                assert body["items"] == [] and body["total"]["state"] == "measured", path
                assert body["total"]["value"] == 0, path
    finally:
        app.state.console.close()


# ----------------------------------------------------------------------------- S3: nothing hostile is shown


def hostile_project(paths: FactoryPaths) -> dict[str, Any]:
    """Free text and canaries in every place a workflow's payload or an exception message could be stored."""
    ids = make_jobs(paths)
    make_batch(paths)
    world = search_world(paths, hostile=True)
    wf = {
        "ok": wid("anomaly", 31),
        "evil_id": "pipeline-anomaly-<script>alert(1)</script>",
        "secret_id": f"pipeline-anomaly-{CANARIES['secret']}",
    }
    sms = CANARIES["sms"]
    with Ledger(paths.control_db) as led:
        started(led, wf["ok"], "anomaly")
        stage_event(
            led,
            wf["ok"],
            "anomaly",
            "train",
            "failed",
            reason=f"{CANARIES['exception']} trace: {sms}",
            job_id=f"job-{CANARIES['secret']}",
            extra={
                "payload": {"records": [{"sms_text": sms}], "label": CANARIES["label"]},
                "input": sms,
                "output": CANARIES["output"],
                "error": f"ValueError: {CANARIES['exception']}",
                "note": CANARIES["exception"],
                "stderr_tail": CANARIES["stderr"],
                "message": sms,
                "cache": CANARIES["history"],
                "budget": CANARIES["secret"],
                "cache_key": CANARIES["secret"],
                "quarantined": f"/Users/someone/{CANARIES['secret']}",
            },
        )
        stage_event(led, wf["ok"], "anomaly", "features", "ran", extra={"status": sms, "trained": True})
        finished(led, wf["ok"], "anomaly", "failed", f"stage_failed {CANARIES['exception']}")
        for key in ("evil_id", "secret_id"):
            started(led, wf[key], "anomaly")
            stage_event(led, wf[key], "anomaly", "validate", "hit", extra={"stage": sms})
        # a stage job whose result holds text instead of numbers
        hostile = json.dumps({"resources": {"wall_seconds": sms, "peak_rss_mib": [CANARIES["output"]]}})
        job_row, _ = led.submit_job(
            "pipeline.stage", "hostile-job", {"args": {"case": "anomaly"}}, actor="t", case_id="anomaly"
        )
        job_row = led.transition(job_row.job_id, "reserved", expected_version=job_row.version, actor="t")
        job_row = led.transition(job_row.job_id, "running", expected_version=job_row.version, actor="t")
        led.transition(
            job_row.job_id, "succeeded", expected_version=job_row.version, actor="t", result_json=hostile
        )
        job = job_row.job_id
        stage_event(led, wf["ok"], "anomaly", "validate", "ran", job_id=job)
    work = paths.work / "anomaly"
    work.mkdir(parents=True)
    (work / "pipeline-run.json").write_text(
        json.dumps(
            {
                "case": "anomaly",
                "state": f"{sms}",
                "exit_code": sms,
                "workflow_id": CANARIES["payload"],
                "ran": [CANARIES["output"], "train"],
                "cache_hits": [sms],
                "stderr_tail": CANARIES["stderr"],
                "reason": CANARIES["exception"],
                "training_runs": CANARIES["label"],
                "wall_seconds": CANARIES["history"],
            }
        ),
        encoding="utf-8",
    )
    return {"ids": ids, "wf": wf, "search": world}


ENDPOINTS = ("/api/pipelines", "/api/tuning", "/api/development", "/api/async-jobs", "/api/batch-jobs")


@pytest.mark.parametrize("who", ["human", "agent"])
def test_s3_payloads_exception_messages_and_logs_never_reach_a_response(
    project: tuple[FactoryPaths, dict[str, str]], who: str
) -> None:
    paths, tokens = project
    world = hostile_project(paths)
    app = app_for(paths)
    seen: dict[str, str] = {}
    try:
        with signed_in(app, tokens[who]) as client:
            for path in ENDPOINTS:
                for params in ({}, {"limit": 100}, {"limit": 1, "offset": 1}):
                    r = client.get(path, params=params)
                    assert r.status_code == 200, (path, params, r.status_code, r.text[:300])
                    seen[f"{path}?{params}"] = r.text
            for params in ({"case": "anomaly"}, {"workflow": world["wf"]["ok"]}):
                r = client.get("/api/pipelines", params=params)
                assert r.status_code == 200
                seen[f"/api/pipelines?{params}"] = r.text
    finally:
        app.state.console.close()
    for where, text in seen.items():
        low = text.lower()
        for name, canary in CANARIES.items():
            assert canary.lower() not in low, f"canary {name} in {where}"
        for needle in (
            "<script",
            "sms_text",
            "/users/",
            "traceback",
            "valueerror",
            "stderr",
            "payload",
            "idempotency_key",
            ".json",
            "csv",
        ):
            assert needle not in low, f"{needle!r} in {where}"
        for token in tokens.values():
            assert token.lower() not in low, f"an actor token in {where}"
    # what is shown instead: the allowed fields only, a marker where the shape is wrong
    pipelines = json.loads(seen["/api/pipelines?{}"])
    by_id = {i["workflow_id"]: i for i in pipelines["items"]}
    ok = by_id[world["wf"]["ok"]]
    assert ok["status"] == "failed" and ok["reason"] == "other"  # a reason that is not a code is not shown
    train = {s["stage"]: s for s in ok["stages"]}["train"]
    assert train["status"] == "failed" and train["reason"] == "other"
    assert train["cache"] is None and train["budget"] is None and train["cache_key_digest"] is None
    assert train["job_id"] is not None and MARKER.fullmatch(train["job_id"])
    features = {s["stage"]: s for s in ok["stages"]}["features"]
    assert features["status"] == "unknown" and features["trained"] is False  # not mistaken for a failure
    validate = {s["stage"]: s for s in ok["stages"]}["validate"]
    assert validate["wall_seconds"]["state"] == "not_measured"  # a job result with text is not a number
    markers = [i for i in pipelines["items"] if MARKER.fullmatch(i["workflow_id"])]
    assert len(markers) == 2 and all(i["status"] != "running" for i in markers)
    last = {r["case"]: r for r in pipelines["last_runs"]}["anomaly"]
    assert last["workflow_id"] is not None and MARKER.fullmatch(last["workflow_id"])
    assert last["status"] is None and last["ran_stages"] == ["train"] and last["cache_hit_stages"] == []
    assert last["exit_code"]["state"] == "not_measured" and last["training_runs"]["state"] == "not_measured"
    tuning = json.loads(seen["/api/tuning?{}"])
    assert [t["dev_value"]["value"] for t in tuning["items"][0]["trials"]] == [0.61, None, 0.64]


def test_s3_the_responses_of_the_workflow_views_have_no_field_that_could_carry_a_payload_or_a_message() -> (
    None
):
    from mlops_factory.console import schemas
    from mlops_factory.console.readmodels import wf_models

    names: set[str] = set()
    for model in schemas.all_response_models():
        if model.__module__ == wf_models.__name__:
            names |= set(model.model_fields)
    assert names, "the models were not found"
    banned = re.compile(
        r"payload|message|stderr|stdout|exception|traceback|error|input|output|prompt|label|text|body|history"
        r"|secret|token|password|holdout|acceptance|idempotency_key|owner|records|rows|manifest"
    )
    assert [n for n in names if banned.search(n.lower())] == []
    # and the response models reject an unknown field, as every console response does
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        wf_models.TemporalInfo(server="stopped", payload="x")  # type: ignore[call-arg]


def shown_state(paths: FactoryPaths) -> list[tuple[Any, ...]]:
    """The rows behind what the views show (the console's own audit rows are not among them)."""
    import sqlite3

    con = sqlite3.connect(f"file:{paths.control_db}?mode=ro", uri=True)
    try:
        events = con.execute(
            "SELECT seq, hash FROM events"
            " WHERE entity IN ('pipeline_workflow','experiment_loop','dev_loop','job')"
            " ORDER BY seq"
        ).fetchall()
        tables = [
            con.execute(f"SELECT * FROM {t} ORDER BY 1").fetchall()
            for t in ("jobs", "batch_jobs", "batch_chunks")
        ]
        return [*events, *tables]
    finally:
        con.close()


def test_agent_and_human_cannot_write_through_the_workflow_views_and_reads_change_nothing(
    project: tuple[FactoryPaths, dict[str, str]],
) -> None:
    paths, tokens = project
    hostile_project(paths)
    files = [
        paths.factory / "inference-jobs" / "jobs.sqlite",
        paths.factory / "tuning" / "forecast.db",
        paths.work / "anomaly" / "pipeline-run.json",
    ]
    before = {f: sha(f) for f in files}
    shown = shown_state(paths)
    app = app_for(paths)
    clients = {who: signed_in(app, tokens[who]) for who in ("human", "agent")}
    # reads: every endpoint, as both roles, and not a byte of any store changes
    ledger_before = sha(paths.control_db)
    layout = tree(paths.root)
    try:
        for who, client in clients.items():
            for path in ENDPOINTS:
                for params in ({}, {"limit": 100}):
                    assert client.get(path, params=params).status_code == 200, (who, path)
        assert sha(paths.control_db) == ledger_before
        assert {f: sha(f) for f in files} == before
        assert tree(paths.root) == layout  # nothing was created (no study, no job store, no lock file)
        # writes: there is none, for either role
        for who, client in clients.items():
            csrf = client.get("/api/csrf").json()["csrf"]
            for path in ENDPOINTS:
                for method in ("POST", "PUT", "PATCH", "DELETE"):
                    r = client.request(method, path, headers={**ORIGIN, "X-CSRF-Token": csrf})
                    assert r.status_code in (403, 404, 405), (who, method, path, r.status_code)
        with TestClient(app, base_url=BASE, raise_server_exceptions=False) as anonymous:
            for path in ENDPOINTS:
                # ADR-0072: a read needs no session; the viewer sees the same fields, and cannot write
                r = anonymous.get(path)
                assert r.status_code == 200, path
                assert set(r.json()) == set(clients["human"].get(path).json()), path
                for method in ("POST", "PUT", "PATCH", "DELETE"):
                    w = anonymous.request(method, path, headers=ORIGIN)
                    assert w.status_code == 401 and w.json()["error"] == "not_authenticated", (method, path)
        # `require_login=True` is the default deny of ADR-0071 again
        strict = create_app(paths.root, port=PORT, require_login=True)
        try:
            with TestClient(strict, base_url=BASE, raise_server_exceptions=False) as anonymous:
                for path in ENDPOINTS:
                    r = anonymous.get(path)
                    assert r.status_code == 401 and r.json()["error"] == "not_authenticated", path
        finally:
            strict.state.console.close()
    finally:
        for client in clients.values():
            client.close()
        app.state.console.close()
    assert shown_state(paths) == shown
    assert {f: sha(f) for f in files} == before


def test_the_console_process_never_imports_a_booster_or_torch(
    project: tuple[FactoryPaths, dict[str, str]],
) -> None:
    paths, tokens = project
    world = hostile_project(paths)
    code = f"""
import sys
from pathlib import Path
from fastapi.testclient import TestClient
from mlops_factory.console.app import create_app
app = create_app(Path({str(paths.root)!r}), port={PORT})
c = TestClient(app, base_url={BASE!r}, raise_server_exceptions=False)
r = c.post('/api/session', json={{'token': {tokens["human"]!r}}}, headers={{'Origin': {BASE!r}}})
assert r.status_code == 200
for p in {list(ENDPOINTS)!r}:
    assert c.get(p).status_code == 200, p
heavy = ('xgboost', 'lightgbm', 'torch', 'temporalio', 'optuna')
bad = sorted(m for m in sys.modules if m.split('.')[0] in heavy)
print('IMPORTED', bad)
app.state.console.close()
"""
    run = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env={**offline_env(os.environ, sys.executable), "PYTHONPATH": str(ROOT / "src")},
    )
    assert run.returncode == 0, run.stderr[-800:]
    assert "IMPORTED []" in run.stdout, run.stdout[-300:]
    assert world  # the project was hostile


# ----------------------------------------------------------------------------- S1: the screens


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y05 screen tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def run_vitest(files: list[str], out: Path, env_extra: dict[str, str] | None = None) -> dict[str, Any]:
    env = dict(offline_env(os.environ, sys.executable))
    env.pop("Y04_LIVE_FIXTURES", None)
    env.update(env_extra or {})
    run = subprocess.run(
        ["npx", "--no-install", "vitest", "run", *files, "--reporter=json", f"--outputFile={out}"],
        cwd=CONSOLE,
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert out.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-600:]}"
    report: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    report["exit_code"] = run.returncode
    return report


def names_of(report: dict[str, Any]) -> list[tuple[str, str, str]]:
    return [
        (Path(s["name"]).name, t["fullName"], t["status"])
        for s in report["testResults"]
        for t in s["assertionResults"]
    ]


VIEW_TESTS = [
    "src/views/Pipelines.test.tsx",
    "src/views/Search.test.tsx",
    "src/views/Development.test.tsx",
    "src/views/AsyncJobs.test.tsx",
]


def test_s1_the_screens_show_a_running_pipeline_and_a_cache_hit_as_what_they_are(tmp_path: Path) -> None:
    require_toolchain()
    report = run_vitest(VIEW_TESTS, tmp_path / "views.json")
    results = names_of(report)
    assert report["numFailedTests"] == 0 and report["exit_code"] == 0, [
        r for r in results if r[2] != "passed"
    ]
    assert report["numPendingTests"] == 0 and report["numPassedTests"] == len(results) >= 20
    text = " | ".join(r[1] for r in results)
    for expected in (
        "shows a running workflow, its stages and which stage is running",
        "a cache hit is not shown as a new training",
        "a finished workflow shows time and memory only for the stages that ran",
        "the Temporal UI address is text, not a link",
        "a server that is not running is said so",
        "an unreadable list is not an empty list",
        "pager",
    ):
        assert expected in text, expected


def test_s1_the_screens_render_the_real_answers_of_this_project(
    project: tuple[FactoryPaths, dict[str, str]], tmp_path: Path
) -> None:
    require_toolchain()
    paths, tokens = project
    make_jobs(paths)
    make_batch(paths)
    search_world(paths)
    w = wid("fraud", 41)
    with Ledger(paths.control_db) as led:
        started(led, w, "fraud")
        stage_event(led, w, "fraud", "validate", "hit")
        stage_job(led, "fraud", "fraud:features:live")
    app = app_for(paths)
    try:
        with signed_in(app, tokens["human"]) as client:
            routes: dict[str, Any] = {}
            for path in ENDPOINTS:
                r = client.get(path, params={"limit": 50, "offset": 0})
                assert r.status_code == 200, path
                routes[f"GET {path}"] = {"status": 200, "body": r.json()}
    finally:
        app.state.console.close()
    recording = tmp_path / "recorded.json"
    recording.write_text(
        json.dumps({"routes": routes, "canaries": sorted(CANARIES.values())}), encoding="utf-8"
    )
    report = run_vitest(
        ["src/workflowLive.test.tsx"], tmp_path / "live.json", {"Y05_LIVE_FIXTURES": str(recording)}
    )
    results = names_of(report)
    assert report["numFailedTests"] == 0 and report["exit_code"] == 0, [
        r for r in results if r[2] != "passed"
    ]
    assert report["numPendingTests"] == 0 and report["numPassedTests"] == len(results) >= 5
    text = " | ".join(r[1] for r in results)
    for expected in (
        "the recorded answers pass the guards",
        "shows the recorded running workflow",
        "shows each recorded job",
        "no canary string",
    ):
        assert expected in text, expected
