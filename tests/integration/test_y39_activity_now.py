"""Y39 (ADR-0085, design 17 section 8.7): `GET /api/activity/now`, the light read of what is running.

Y39-S1: running items are returned; with none, the latest failure and the latest completion with their end
time and the kind and id of their resource; a source that cannot be read is said to be so (never 0 items);
release operations are included; the read is bounded.
Y39-S2: GET only, in the confirmed read list, no reason, argument or value in the answer, nothing written.

Every store is synthetic, built in a temporary directory; nothing of this repository's `.factory/` is read.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from collections.abc import Generator, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from mlops_factory.console import e2echeck as e2e
from mlops_factory.console.app import create_app
from mlops_factory.console.readmodels import activity_now as now
from mlops_factory.console.readmodels.scope import ROUTE_CLASSES
from mlops_factory.control.db import connect, migrate
from mlops_factory.paths import FactoryPaths
from mlops_factory.serving import jobs as serving_jobs

PORT = 8372
BASE = f"http://127.0.0.1:{PORT}"
D = "sha256:" + "ab" * 32
REPORT = "sha256:" + "cd" * 32
CANARY = "CANARY-now-5521"
QUICK_RUN = "20261120-3b9f0e2a-6c1d-4f4e-9a57-0d8c2b1e7a10"
QUICK_FAIL = "20261121-0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d"
WORKFLOW = "pipeline-forecast_demo-0000000001-0000000002-000000003"
JOB = "job-" + "1a" * 8
STAGE_JOB = "job-" + "5e" * 8
INTAKE = "eval-" + "2b" * 8
RELEASE = "rel-" + "7" * 64
RELEASE_2 = "rel-" + "8" * 64
PIPELINE_OPERATION = "pipeline.stage"


def make_project(root: Path) -> FactoryPaths:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    paths = FactoryPaths(root)
    paths.factory.mkdir(exist_ok=True)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    return paths


@pytest.fixture
def paths(tmp_path: Path) -> FactoryPaths:
    return make_project(tmp_path.resolve() / "proj")


@pytest.fixture
def client(paths: FactoryPaths) -> Iterator[TestClient]:
    app = create_app(paths.root, port=PORT, default_static=False)
    try:
        with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
            yield c
    finally:
        app.state.console.close()


# ----------------------------------------------------------------------------- synthetic records


def sql(path: Path, statement: str, *args: Any) -> None:
    conn = sqlite3.connect(path, isolation_level=None)
    try:
        conn.execute("PRAGMA ignore_check_constraints=1")
        conn.execute(statement, args)
    finally:
        conn.close()


def epoch(text: str) -> float:
    return datetime.fromisoformat(text).timestamp()


def event(
    paths: FactoryPaths, entity: str, eid: str, kind: str, ts: str, detail: Any, to: Any = None
) -> None:
    sql(
        paths.control_db,
        "INSERT INTO events(ts, entity, entity_id, kind, from_state, to_state, actor, detail_json, prev_hash,"
        " hash) VALUES (?,?,?,?,?,?,?,?,?,?)",
        ts,
        entity,
        eid,
        kind,
        None,
        to,
        CANARY,
        json.dumps(detail),
        "x",
        "y",
    )


def workflow(paths: FactoryPaths, wid: str, ts: str, *, end: str | None, end_ts: str | None = None) -> None:
    case = wid.split("-")[1]
    event(
        paths, "pipeline_workflow", wid, "workflow_started", ts, {"run_id": "r1", "case": case, "x": CANARY}
    )
    if end is not None:
        event(
            paths,
            "pipeline_workflow",
            wid,
            "workflow_finished",
            end_ts or ts,
            {"run_id": "r1", "state": end, "reason": CANARY},
        )


def loop(
    paths: FactoryPaths, request: str, ts: str, *, state: str | None = None, at: str | None = None
) -> str:
    lid = f"exploop-{request}-1"
    event(
        paths,
        "experiment_loop",
        lid,
        "created",
        ts,
        {"request": request, "case": "forecast_demo", "n": CANARY},
    )
    if state is not None:
        event(paths, "experiment_loop", lid, "transition", at or ts, {"reason": CANARY}, to=state)
    return lid


def batch(paths: FactoryPaths, digit: str, created: str, state: str, updated: str | None = None) -> str:
    sql(
        paths.control_db,
        "INSERT INTO batch_jobs(job_key, case_id, candidate, release_id, bundle, input_digest, key_json,"
        " n_rows, chunk_rows, n_chunks, row_ids_digest, state, manifest_digest, last_error, created_at,"
        " updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        "bj-" + digit * 64,
        "fraud_demo",
        D,
        None,
        CANARY,
        D,
        json.dumps({"path": CANARY}),
        100,
        50,
        2,
        D,
        state,
        D,
        CANARY,
        created,
        updated or created,
    )
    return "bj-" + digit * 16


def ledger_job(
    paths: FactoryPaths,
    job: str,
    created: str,
    state: str,
    *,
    ended: str | None = None,
    operation: str = "report.case_step",
    case: str = "nlp_demo",
) -> None:
    sql(
        paths.control_db,
        "INSERT INTO jobs(job_id, operation, case_id, state, idempotency_key, payload_json, payload_digest,"
        " failure_class, result_json, created_at, updated_at, ended_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        job,
        operation,
        case,
        state,
        f"final:{case}:lite:check#{int(job[-2:], 16)}",
        json.dumps({"argv": [CANARY]}),
        D,
        CANARY if state == "failed" else None,
        json.dumps({"stdout": CANARY}),
        created,
        ended or created,
        ended,
    )


def intake(
    paths: FactoryPaths, ident: str, admitted: str, state: str, *, report: str | None, n: int = 1
) -> None:
    sql(
        paths.control_db,
        "INSERT INTO evaluation_intake(intake_id, candidate, evaluation_contract, case_id, request_id,"
        " holdout, holdout_seq, request_seq, evaluator, inputs_json, state, report, verdict, refusal,"
        " outcome_json, admitted_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ident,
        D,
        f"{D}{n}",
        "anomaly_demo",
        f"req-{CANARY}-{n}",
        D,
        n,
        1,
        D,
        json.dumps({"x": CANARY}),
        state,
        report,
        "pass" if report else None,
        CANARY if state == "refused" else None,
        json.dumps({"x": CANARY}),
        admitted,
        admitted,
    )


def release_op(
    paths: FactoryPaths,
    op: str,
    case: str,
    state: str,
    to_release: str,
    started: str,
    ended: str | None = None,
) -> None:
    sql(
        paths.control_db,
        "INSERT INTO release_operations(op_id, case_id, kind, state, from_release, to_release, candidate,"
        " permit_id, reason, detail_json, owner_pid, owner_create_time, owner_token, lease_s,"
        " lease_expires_epoch, created_at, updated_at, started_epoch, ended_epoch)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        op,
        case,
        "deploy",
        state,
        None,
        to_release,
        D,
        None,
        CANARY,
        json.dumps({"note": CANARY}),
        1,
        1.0,
        CANARY,
        30.0,
        epoch(started) + 30,
        started,
        started,
        epoch(started),
        None if ended is None else epoch(ended),
    )


def async_job(paths: FactoryPaths, state: str, *, finished: str | None = None, key: str = "k0") -> str:
    store = serving_jobs.JobStore.open(
        paths, limits=serving_jobs.JobLimits(max_active_jobs=50, max_active_per_owner=50)
    )
    job = store.create(
        owner=CANARY, case="vision_demo", records=[{"text": CANARY}], client_key=key
    ).record.job_id
    sql(
        paths.factory / "inference-jobs" / "jobs.sqlite",
        "UPDATE inference_jobs SET state = ?, finished_epoch = ?, reason = ? WHERE job_id = ?",
        state,
        None if finished is None else epoch(finished),
        CANARY,
        job,
    )
    return job


def ask(paths: FactoryPaths) -> dict[str, Any]:
    from mlops_factory.console.readmodels.dashboard import ReadModels
    from mlops_factory.console.readmodels.models import ScopeOnlyQuery

    out: dict[str, Any] = now.now(ReadModels(paths), ScopeOnlyQuery()).model_dump(mode="json")
    return out


def stores(answer: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {s["origin"]: s for s in answer["stores"]}


def key(item: dict[str, Any]) -> tuple[Any, ...]:
    return str(item["kind"]), str(item["run_state"]), item["resource_kind"], str(item["resource_id"])


# ----------------------------------------------------------------------------- S1: what is running


def make_running(paths: FactoryPaths) -> dict[str, tuple[str, str, str | None, str]]:
    """One running run in each of the eight sources."""
    e2e.write_quick_run(paths, QUICK_RUN, state="running", done=3, events=False, with_summary=False)
    workflow(paths, WORKFLOW, "2027-01-01T07:00:00+00:00", end=None)
    ledger_job(
        paths,
        STAGE_JOB,
        "2027-01-01T07:00:01+00:00",
        "running",
        operation=PIPELINE_OPERATION,
        case="forecast_demo",
    )
    lid = loop(paths, "req-tune", "2027-01-01T06:00:00+00:00", state="checking")
    bj = batch(paths, "a", "2027-01-01T05:00:00+00:00", "running")
    aj = async_job(paths, "running")
    ledger_job(paths, JOB, "2027-01-01T03:00:00+00:00", "running")
    intake(paths, INTAKE, "2027-01-01T02:00:00+00:00", "running", report=None)
    release_op(paths, "op-1", "fraud_demo", "switching", RELEASE, "2027-01-01T01:00:00+00:00")
    return {
        "quick": ("quick", "running", "quick", QUICK_RUN),
        "pipeline": ("pipeline", "running", "workflow", WORKFLOW),
        "loop": ("loop", "checking", "loop", lid),
        "batch": ("batch", "running", "job", bj),
        "async_job": ("async_job", "running", "job", aj),
        "job": ("job", "running", "job", JOB),
        "acceptance": ("acceptance", "running", None, INTAKE),
        "release_operation": ("release_operation", "switching", "release", RELEASE),
    }


def test_s1_every_running_item_is_returned_with_its_resource_and_no_latest_result(
    paths: FactoryPaths,
) -> None:
    want = make_running(paths)
    ledger_job(
        paths, "job-" + "ee" * 8, "2027-01-01T00:00:00+00:00", "failed", ended="2027-01-01T00:30:00+00:00"
    )
    answer = ask(paths)
    assert answer["activity"] == "running"
    assert {i["kind"]: key(i) for i in answer["running"]} == want
    assert all(i["phase"] == "running" and i["ended_at"] is None for i in answer["running"])
    # newest start first; the quick run's manifest says 2026, so it is last
    assert [i["kind"] for i in answer["running"]][-1] == "quick"
    # the stage job of the pipeline is the workflow's, not a second item
    assert STAGE_JOB not in json.dumps(answer["running"])
    # running items exist, so no latest result is given
    assert answer["latest_failure"] is None and answer["latest_completion"] is None
    assert answer["running_count"]["state"] == "measured" and answer["running_count"]["value"] == 8
    assert {s["store"] for s in answer["stores"]} == {"present"}
    assert set(stores(answer)) == set(now.ORIGINS)
    ids = {s["id"] for s in answer["sources"]}
    assert all(set(i["source_ids"]) <= ids for i in answer["running"])


def test_s1_with_nothing_running_the_latest_failure_and_completion_come_with_end_time_and_resource(
    paths: FactoryPaths,
) -> None:
    e2e.write_quick_run(
        paths, QUICK_RUN, state="succeeded", events=False, with_summary=False
    )  # ended 2026-11-20
    e2e.write_quick_run(paths, QUICK_FAIL, state="failed", events=False, with_summary=False, done=2)
    workflow(
        paths, WORKFLOW, "2027-01-01T01:00:00+00:00", end="succeeded", end_ts="2027-01-01T02:00:00+00:00"
    )
    batch(paths, "a", "2027-01-01T01:00:00+00:00", "completed", "2027-01-01T03:00:00+00:00")
    bad = batch(paths, "b", "2027-01-01T01:00:00+00:00", "failed", "2027-01-01T04:00:00+00:00")
    batch(paths, "c", "2027-01-01T01:00:00+00:00", "failed", "2027-01-01T03:30:00+00:00")
    release_op(
        paths,
        "op-1",
        "fraud_demo",
        "completed",
        RELEASE,
        "2027-01-01T00:00:00+00:00",
        "2027-01-01T05:00:00+00:00",
    )
    release_op(
        paths,
        "op-2",
        "anomaly_demo",
        "aborted",
        RELEASE_2,
        "2027-01-01T00:00:00+00:00",
        "2027-01-01T04:30:00+00:00",
    )
    answer = ask(paths)
    assert answer["activity"] == "idle" and answer["running"] == []
    assert answer["running_count"]["state"] == "measured" and answer["running_count"]["value"] == 0
    done, failed = answer["latest_completion"], answer["latest_failure"]
    # the newest end of each phase over all sources: the release operation ended at 05:00 and 04:30
    assert key(done) == ("release_operation", "completed", "release", RELEASE)
    assert done["phase"] == "completed" and done["ended_at"].startswith("2027-01-01T05:00:00")
    assert key(failed) == ("release_operation", "aborted", "release", RELEASE_2)
    assert failed["phase"] == "failed" and failed["ended_at"].startswith("2027-01-01T04:30:00")
    assert failed["started_at"] is not None
    # without the release operations the batch job (04:00) is the latest failure
    sql(paths.control_db, "DELETE FROM release_operations")
    again = ask(paths)
    assert key(again["latest_failure"]) == ("batch", "failed", "job", bad)
    assert again["latest_failure"]["ended_at"].startswith("2027-01-01T04:00:00")
    assert key(again["latest_completion"])[0:2] == ("batch", "completed")


def test_s1_a_quick_run_gives_its_end_time_from_its_manifest(paths: FactoryPaths) -> None:
    e2e.write_quick_run(paths, QUICK_RUN, state="succeeded", events=False, with_summary=False)
    e2e.write_quick_run(paths, QUICK_FAIL, state="failed", events=False, with_summary=False, done=2)
    answer = ask(paths)
    assert key(answer["latest_failure"]) == ("quick", "failed", "quick", QUICK_FAIL)
    assert key(answer["latest_completion"]) == ("quick", "succeeded", "quick", QUICK_RUN)
    assert answer["latest_completion"]["ended_at"].startswith("2026-11-20T09:31:10")
    assert answer["latest_completion"]["started_at"].startswith("2026-11-20T09:30:00")


def test_s1_a_loop_is_running_until_it_is_frozen_kept_or_halted_and_waiting_is_neither(
    paths: FactoryPaths,
) -> None:
    halted = loop(
        paths, "req-halt", "2026-12-01T00:00:00+00:00", state="halted", at="2026-12-01T01:00:00+00:00"
    )
    kept = loop(paths, "req-kept", "2026-12-01T00:00:00+00:00", state="kept", at="2026-12-01T02:00:00+00:00")
    loop(
        paths, "req-wait", "2026-12-01T00:00:00+00:00", state="waiting_human", at="2026-12-01T03:00:00+00:00"
    )
    answer = ask(paths)
    assert answer["running"] == [] and answer["activity"] == "idle"
    assert key(answer["latest_failure"]) == ("loop", "halted", "loop", halted)
    assert key(answer["latest_completion"]) == ("loop", "kept", "loop", kept)
    assert answer["latest_completion"]["ended_at"].startswith("2026-12-01T02:00:00")
    fresh = loop(paths, "req-new", "2026-12-02T00:00:00+00:00")  # no transition yet: observing
    assert [key(i) for i in ask(paths)["running"]] == [("loop", "observing", "loop", fresh)]


def test_s1_release_operations_are_included_by_their_own_records(paths: FactoryPaths) -> None:
    release_op(paths, "op-1", "fraud_demo", "started", RELEASE, "2027-02-01T00:00:00+00:00")
    release_op(
        paths,
        "op-2",
        "anomaly_demo",
        "rolled_back",
        RELEASE_2,
        "2027-01-01T00:00:00+00:00",
        "2027-01-01T01:00:00+00:00",
    )
    answer = ask(paths)
    assert [key(i) for i in answer["running"]] == [("release_operation", "started", "release", RELEASE)]
    assert answer["running"][0]["case"] == "fraud_demo"
    sql(
        paths.control_db,
        "UPDATE release_operations SET state = 'completed', ended_epoch = ? WHERE op_id = 'op-1'",
        epoch("2027-02-01T01:00:00+00:00"),
    )
    later = ask(paths)
    assert later["running"] == []
    assert key(later["latest_failure"]) == ("release_operation", "rolled_back", "release", RELEASE_2)
    assert key(later["latest_completion"]) == ("release_operation", "completed", "release", RELEASE)
    # an id that is not a release id is a marker with no link
    release_op(paths, "op-3", "nlp_demo", "started", "not-a-release", "2027-03-01T00:00:00+00:00")
    (odd,) = ask(paths)["running"]
    assert odd["resource_kind"] is None and re.fullmatch(r"text-sha256:[0-9a-f]{16}", odd["resource_id"])
    assert "not-a-release" not in json.dumps(odd)


def test_s1_a_source_that_cannot_be_read_is_said_so_and_never_counted_as_nothing_running(
    paths: FactoryPaths,
) -> None:
    batch(paths, "a", "2027-01-01T00:00:00+00:00", "running")
    async_job(paths, "queued")
    jobs_db = paths.factory / "inference-jobs" / "jobs.sqlite"
    jobs_db.write_bytes(b"this is not a database " * 40)
    answer = ask(paths)
    seen = stores(answer)
    assert seen["async_job"]["store"] == "unreadable" and seen["async_job"]["problem"] == "not_a_database"
    assert seen["async_job"]["cut"] is None and seen["async_job"]["unreadable_count"] is None
    assert seen["batch"]["store"] == "present"
    # the readable source still answers; the count of running items is not a number
    assert [i["kind"] for i in answer["running"]] == ["batch"]
    assert answer["activity"] == "running"
    assert answer["running_count"]["state"] == "not_measured"
    assert answer["running_count"]["value"] is None


def test_s1_nothing_running_with_an_unreadable_source_is_unknown_not_idle(paths: FactoryPaths) -> None:
    batch(paths, "a", "2027-01-01T00:00:00+00:00", "completed")
    (paths.factory / "inference-jobs").mkdir()
    (paths.factory / "inference-jobs" / "jobs.sqlite").write_bytes(b"\x00" * 100)
    answer = ask(paths)
    assert answer["activity"] == "unknown" and answer["running"] == []
    assert answer["running_count"]["state"] == "not_measured"
    assert stores(answer)["async_job"]["store"] == "unreadable"
    assert answer["latest_completion"] is not None  # what was read is still given


def test_s1_a_ledger_that_cannot_be_read_marks_every_source_in_it(paths: FactoryPaths) -> None:
    paths.control_db.write_bytes(b"not sqlite " * 100)
    answer = ask(paths)
    ledger = {o for o, s in stores(answer).items() if s["store"] == "unreadable"}
    assert ledger == {"release_operation", "pipeline", "job", "batch", "loop", "acceptance"}
    assert answer["activity"] == "unknown" and answer["running_count"]["state"] == "not_measured"
    assert answer["latest_failure"] is None and answer["latest_completion"] is None


def test_s1_a_ledger_without_the_table_of_one_source_marks_only_that_source(paths: FactoryPaths) -> None:
    sql(paths.control_db, "DROP TABLE release_operations")
    seen = stores(ask(paths))
    assert seen["release_operation"]["store"] == "unreadable"
    assert seen["release_operation"]["problem"] == "missing_table"
    assert {o for o, s in seen.items() if s["store"] == "unreadable"} == {"release_operation"}


def test_s1_a_project_with_no_records_records_nothing_and_says_so(tmp_path: Path) -> None:
    root = tmp_path.resolve() / "bare"
    root.mkdir()
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    answer = ask(FactoryPaths(root))
    assert {s["store"] for s in answer["stores"]} == {"missing"}
    assert answer["activity"] == "idle" and answer["running"] == []
    assert answer["running_count"]["state"] == "measured" and answer["running_count"]["value"] == 0
    assert answer["latest_failure"] is None and answer["latest_completion"] is None


def test_s1_the_read_is_bounded_and_says_when_it_cut(paths: FactoryPaths) -> None:
    for i in range(now.RUNNING_ROWS + 5):
        batch(paths, f"{i:02x}", f"2027-01-01T00:{i:02d}:00+00:00", "running")
    for i in range(10):
        batch(paths, f"f{i:x}", "2027-01-02T00:00:00+00:00", "completed", f"2027-01-02T00:0{i}:00+00:00")
    answer = ask(paths)
    assert len(answer["running"]) == now.RUNNING_ROWS  # one source gives at most this many
    assert stores(answer)["batch"]["cut"] is True
    assert answer["running_count"]["state"] == "not_measured"  # there are more than were read
    assert answer["latest_completion"] is None  # running exists
    sql(paths.control_db, "UPDATE batch_jobs SET state = 'completed' WHERE state = 'running'")
    final = ask(paths)
    assert final["running"] == [] and stores(final)["batch"]["cut"] is False
    assert final["running_count"]["state"] == "measured" and final["running_count"]["value"] == 0
    assert final["latest_completion"] is not None


def test_s1_a_row_without_a_usable_end_time_is_counted_not_listed(paths: FactoryPaths) -> None:
    batch(paths, "a", "2027-01-01T00:00:00+00:00", "completed", "yesterday")
    answer = ask(paths)
    assert answer["latest_completion"] is None
    assert stores(answer)["batch"]["unreadable_count"] == 1


def test_s1_a_stale_or_unfinished_workflow_is_not_called_running(paths: FactoryPaths) -> None:
    workflow(paths, WORKFLOW, "2027-01-01T00:00:00+00:00", end=None)  # no live stage job: not running
    answer = ask(paths)
    assert answer["running"] == [] and answer["activity"] == "idle"
    ledger_job(
        paths,
        STAGE_JOB,
        "2027-01-01T00:00:01+00:00",
        "running",
        operation=PIPELINE_OPERATION,
        case="forecast_demo",
    )
    assert [key(i) for i in ask(paths)["running"]] == [("pipeline", "running", "workflow", WORKFLOW)]


# ------------------------------------------------------------------------ S1: windows, quick runs, stale rows


def finished_workflow(paths: FactoryPaths, n: int, state: str, ts: str) -> None:
    wid = f"pipeline-anomaly_demo-0000000001-{n:010d}-000000001"
    workflow(paths, wid, ts, end=state, end_ts=ts)


def test_s1_a_running_loop_is_found_however_many_events_follow_it(paths: FactoryPaths) -> None:
    lid = loop(paths, "req-old", "2027-01-01T00:00:00+00:00", state="checking")
    for i in range(130):  # 260 events after it: more than any fixed window of the newest events
        loop(paths, f"req-{i}", "2027-01-02T00:00:00+00:00", state="kept", at="2027-01-02T01:00:00+00:00")
    answer = ask(paths)
    assert [key(i) for i in answer["running"]] == [("loop", "checking", "loop", lid)]
    assert answer["activity"] == "running"
    assert stores(answer)["loop"]["cut"] is False
    assert answer["latest_completion"] is None  # something runs: no latest result is given


def test_s1_a_running_workflow_is_found_however_many_events_follow_it(paths: FactoryPaths) -> None:
    workflow(paths, WORKFLOW, "2027-01-01T00:00:00+00:00", end=None)
    ledger_job(
        paths,
        STAGE_JOB,
        "2027-01-01T00:00:01+00:00",
        "running",
        operation=PIPELINE_OPERATION,
        case="forecast_demo",
    )
    for i in range(130):  # another case's events: they do not hide the case's own newest workflow
        finished_workflow(paths, i, "succeeded", "2027-01-02T00:00:00+00:00")
    answer = ask(paths)
    assert [key(i) for i in answer["running"]] == [("pipeline", "running", "workflow", WORKFLOW)]
    assert answer["running"][0]["started_at"].startswith("2027-01-01T00:00:00")


def test_s1_a_latest_result_beyond_the_window_is_not_established_not_none(paths: FactoryPaths) -> None:
    finished_workflow(paths, 1, "failed", "2027-01-01T00:00:00+00:00")
    for i in range(2, 2 + now.PIPELINE_FINISHED + 20):
        finished_workflow(paths, i, "succeeded", "2027-01-02T00:00:00+00:00")
    answer = ask(paths)
    assert answer["running"] == [] and answer["latest_failure"] is None
    assert answer["latest_completion"] is not None
    assert stores(answer)["pipeline"]["final_cut"] is True
    assert answer["results_complete"] is False  # the null failure is "not found in what was read"
    # with the failure inside the window, the answer is complete
    finished_workflow(paths, 999, "failed", "2027-01-03T00:00:00+00:00")
    again = ask(paths)
    assert again["latest_failure"] is not None and again["results_complete"] is True


def test_s1_results_are_complete_only_when_every_source_was_read_whole(paths: FactoryPaths) -> None:
    assert ask(paths)["results_complete"] is True
    batch(paths, "a", "2027-01-01T00:00:00+00:00", "completed", "yesterday")  # an end that cannot be read
    assert ask(paths)["results_complete"] is False
    sql(paths.control_db, "UPDATE batch_jobs SET updated_at = '2027-01-01T01:00:00Z'")
    assert ask(paths)["results_complete"] is True
    (paths.factory / "inference-jobs").mkdir()
    (paths.factory / "inference-jobs" / "jobs.sqlite").write_bytes(b"\x00" * 100)
    assert ask(paths)["results_complete"] is False


def age(paths: FactoryPaths, run_id: str, seconds: float) -> None:
    manifest = paths.factory / "quick" / run_id / "manifest.json"
    stamp = datetime.now(UTC).timestamp() - seconds
    os.utime(manifest, (stamp, stamp))


def quick_ids(n: int) -> list[str]:
    return [f"20261120-3b9f0e2a-6c1d-4f4e-9a57-0d8c2b1e7a{i:02d}" for i in range(n)]


def test_s1_quick_runs_are_ordered_by_their_time_not_their_name(paths: FactoryPaths) -> None:
    ids = quick_ids(12)  # one day: the names say nothing about which is newest
    for i, rid in enumerate(ids):
        e2e.write_quick_run(
            paths, rid, state="running" if i == 0 else "succeeded", done=3, events=False, with_summary=False
        )
        age(paths, rid, 3600 + i * 60)  # ids[0] is the newest by time and the first by name: reverse it
    # the running run has the smallest name and the newest time; renaming the order of names must not hide it
    answer = ask(paths)
    assert [key(i) for i in answer["running"]] == [("quick", "running", "quick", ids[0])]
    assert stores(answer)["quick"]["cut"] is False
    # an old running run (a week) is still read while fewer than QUICK_SCAN runs exist: never lost
    for rid in ids:
        age(paths, rid, 3600)
    e2e.write_quick_run(
        paths,
        "20261101-3b9f0e2a-6c1d-4f4e-9a57-0d8c2b1e7a99",
        state="running",
        done=3,
        events=False,
        with_summary=False,
    )
    age(paths, "20261101-3b9f0e2a-6c1d-4f4e-9a57-0d8c2b1e7a99", 7 * 86400)
    assert {key(i)[3] for i in ask(paths)["running"]} == {
        ids[0],
        "20261101-3b9f0e2a-6c1d-4f4e-9a57-0d8c2b1e7a99",
    }


def test_s1_a_running_quick_run_beyond_the_first_ten_names_of_its_day_is_still_found(
    paths: FactoryPaths,
) -> None:
    ids = quick_ids(14)
    for i, rid in enumerate(ids):
        e2e.write_quick_run(
            paths, rid, state="running" if i == 0 else "succeeded", done=3, events=False, with_summary=False
        )
    answer = ask(paths)  # every run was written within the last day
    assert [key(i)[3] for i in answer["running"]] == [ids[0]]
    assert answer["activity"] == "running"


def test_s1_stray_directories_in_the_quick_store_take_no_place_and_odd_entries_are_counted(
    paths: FactoryPaths,
) -> None:
    (rid,) = quick_ids(1)
    e2e.write_quick_run(paths, rid, state="running", done=3, events=False, with_summary=False)
    root = paths.factory / "quick"
    for i in range(30):  # newer names, no manifest: not runs
        (root / f"20271231-3b9f0e2a-6c1d-4f4e-9a57-0d8c2b1e7b{i:02d}").mkdir()
    (root / "scratch").mkdir()
    (root / "20271230-3b9f0e2a-6c1d-4f4e-9a57-0d8c2b1e7c00").write_text("a file named like a run")
    answer = ask(paths)
    assert [key(i)[3] for i in answer["running"]] == [rid]
    assert stores(answer)["quick"]["unreadable_count"] == 1  # the file; the empty directories are no runs
    assert stores(answer)["quick"]["cut"] is False


def test_s1_more_quick_runs_than_can_be_read_in_a_day_is_cut_and_not_idle(paths: FactoryPaths) -> None:
    ids = quick_ids(now.QUICK_SCAN + 3)
    for rid in ids:
        e2e.write_quick_run(paths, rid, state="succeeded", events=False, with_summary=False)
    answer = ask(paths)
    assert stores(answer)["quick"]["cut"] is True and stores(answer)["quick"]["final_cut"] is True
    assert answer["running_count"]["state"] == "not_measured"
    assert answer["activity"] == "unknown" and answer["results_complete"] is False


def test_s1_an_old_running_quick_run_among_many_is_found_or_the_source_is_cut(paths: FactoryPaths) -> None:
    ids = quick_ids(now.QUICK_SCAN)
    for i, rid in enumerate(ids):
        e2e.write_quick_run(
            paths, rid, state="running" if i == 0 else "succeeded", done=3, events=False, with_summary=False
        )
        age(paths, rid, 30 * 86400 - i)
    answer = ask(paths)  # the oldest run by time is the running one, and it is read
    assert [key(i)[3] for i in answer["running"]] == [ids[0]] and stores(answer)["quick"]["cut"] is False
    # one run more than is read: the oldest is not read, so the source is cut whatever it held
    extra = "20261119-3b9f0e2a-6c1d-4f4e-9a57-0d8c2b1e7a98"
    e2e.write_quick_run(paths, extra, state="running", done=3, events=False, with_summary=False)
    age(paths, extra, 60 * 86400)
    over = ask(paths)
    assert stores(over)["quick"]["cut"] is True and over["running_count"]["state"] == "not_measured"
    assert over["results_complete"] is False


def test_s1_an_acceptance_row_still_waiting_for_its_report_is_not_unreadable(paths: FactoryPaths) -> None:
    intake(paths, INTAKE, "2027-01-01T00:00:00+00:00", "running", report=None)
    intake(paths, "eval-" + "3c" * 8, "2027-01-01T00:00:00+00:00", "admitted", report=None, n=2)
    answer = ask(paths)
    assert {i["run_state"] for i in answer["running"]} == {"running", "admitted"}
    assert stores(answer)["acceptance"]["unreadable_count"] == 0
    intake(paths, "not-an-intake", "2027-01-01T00:00:00+00:00", "running", report=None, n=3)
    assert stores(ask(paths))["acceptance"]["unreadable_count"] == 1  # an id that cannot be read is counted


def test_s1_a_refused_admission_is_not_a_run_that_failed_or_completed(paths: FactoryPaths) -> None:
    intake(paths, INTAKE, "2027-01-01T00:00:00+00:00", "refused", report=None)
    answer = ask(paths)
    assert (
        answer["running"] == [] and answer["latest_failure"] is None and answer["latest_completion"] is None
    )
    assert answer["results_complete"] is True and answer["activity"] == "idle"
    intake(paths, "eval-" + "3c" * 8, "2027-01-02T00:00:00+00:00", "completed", report=REPORT, n=2)
    later = ask(paths)
    assert later["latest_failure"] is None
    assert key(later["latest_completion"]) == ("acceptance", "completed", "evaluation", REPORT)


LONG_AGO = "2020-01-01T00:00:00+00:00"


def test_s1_a_running_row_whose_own_lease_or_deadline_has_lapsed_is_stale_not_running(
    paths: FactoryPaths,
) -> None:
    release_op(
        paths, "op-1", "fraud_demo", "switching", RELEASE, LONG_AGO
    )  # lease: started + 30 s, long gone
    bj = batch(paths, "a", "2027-01-01T00:00:00+00:00", "running")
    sql(paths.control_db, "UPDATE batch_jobs SET lease_expires_at = ?", epoch(LONG_AGO))
    aj = async_job(paths, "running")
    sql(
        paths.factory / "inference-jobs" / "jobs.sqlite",
        "UPDATE inference_jobs SET deadline_epoch = ?",
        epoch(LONG_AGO),
    )
    answer = ask(paths)
    assert answer["running"] == []
    # nothing live and something stale: whether anything runs is not established, never "idle" or 0
    assert answer["activity"] == "unknown"
    assert answer["running_count"]["state"] == "not_measured" and answer["running_count"]["value"] is None
    assert {i["resource_id"] for i in answer["stale"]} == {RELEASE, bj, aj}
    assert all(i["phase"] == "running" for i in answer["stale"])
    # held again: live
    sql(paths.control_db, "UPDATE batch_jobs SET lease_expires_at = ?", epoch("2099-01-01T00:00:00+00:00"))
    live = ask(paths)
    assert {i["resource_id"] for i in live["running"]} == {bj}
    assert {i["resource_id"] for i in live["stale"]} == {RELEASE, aj}
    assert live["activity"] == "running" and live["running_count"]["state"] == "not_measured"


def test_s1_a_job_running_for_ten_minutes_with_its_one_heartbeat_is_still_running(
    paths: FactoryPaths,
) -> None:
    """`jobs.heartbeat_at` is written once, when the job starts: its age says nothing about life."""
    ledger_job(paths, JOB, "2027-01-01T00:00:00+00:00", "running")
    ten_minutes_ago = datetime.fromtimestamp(datetime.now(UTC).timestamp() - 600, UTC).isoformat()
    sql(
        paths.control_db, "UPDATE jobs SET heartbeat_at = ?, created_at = ?", ten_minutes_ago, ten_minutes_ago
    )
    answer = ask(paths)
    assert [i["resource_id"] for i in answer["running"]] == [JOB] and answer["stale"] == []
    assert answer["activity"] == "running"


def test_s1_a_running_row_with_no_lease_recorded_is_taken_as_recorded(
    paths: FactoryPaths,
) -> None:
    ledger_job(paths, JOB, "2027-01-01T00:00:00+00:00", "running")  # heartbeat_at is NULL
    answer = ask(paths)
    assert [i["resource_id"] for i in answer["running"]] == [JOB] and answer["stale"] == []


def test_s1_an_oversized_time_column_is_not_read_and_the_row_is_still_listed(paths: FactoryPaths) -> None:
    batch(paths, "a", "x" * 5_000_000, "running")
    (item,) = ask(paths)["running"]
    assert item["started_at"] is None and item["kind"] == "batch"


BOUNDED = re.compile(r"CASE WHEN length\(CAST\((\w+) AS BLOB\)\) > \d+ THEN X'00' ELSE \1 END")


def test_s1_every_use_of_a_text_or_time_column_in_the_queries_is_bounded(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ORDER BY and WHERE terms read the same bounded expression as the SELECT list: a column never
    reaches SQLite's sorter or the result unbounded (a 5 MB value is cut at the first bytes)."""
    batch(paths, "a", "x" * 5_000_000, "running")
    batch(paths, "b", "2027-01-01T00:00:00+00:00", "completed", "y" * 5_000_000)
    seen: list[str] = []
    real = now.open_store

    from contextlib import contextmanager

    @contextmanager
    def tracing(*args: Any, **kwargs: Any) -> Generator[Any]:
        with real(*args, **kwargs) as store:
            store.conn.set_trace_callback(seen.append)
            yield store

    monkeypatch.setattr(now, "open_store", tracing)
    ask(paths)
    queries = [q for q in seen if "FROM batch_jobs" in q]
    assert len(queries) == 3  # running, failed, completed
    for query in queries:
        bare = BOUNDED.sub("", query)
        for column in ("created_at", "updated_at", "job_key", "case_id"):
            assert column not in bare.replace("batch_jobs", ""), (column, query)


def test_s1_a_live_stage_job_with_no_workflow_event_is_listed_not_lost(paths: FactoryPaths) -> None:
    ledger_job(
        paths,
        STAGE_JOB,
        "2027-01-01T00:00:00+00:00",
        "running",
        operation=PIPELINE_OPERATION,
        case="forecast_demo",
    )
    answer = ask(paths)
    assert [key(i) for i in answer["running"]] == [("job", "running", "job", STAGE_JOB)]
    assert answer["activity"] == "running" and answer["running"][0]["case"] == "forecast_demo"


def test_s1_a_live_stage_job_of_a_case_whose_newest_workflow_has_finished_is_listed(
    paths: FactoryPaths,
) -> None:
    workflow(
        paths, WORKFLOW, "2027-01-01T00:00:00+00:00", end="succeeded", end_ts="2027-01-01T01:00:00+00:00"
    )
    ledger_job(
        paths,
        STAGE_JOB,
        "2027-01-01T02:00:00+00:00",
        "running",
        operation=PIPELINE_OPERATION,
        case="forecast_demo",
    )
    answer = ask(paths)
    assert [key(i) for i in answer["running"]] == [("job", "running", "job", STAGE_JOB)]
    assert answer["activity"] == "running"


def test_s1_a_stage_job_that_is_only_planned_leaves_the_source_not_established(paths: FactoryPaths) -> None:
    ledger_job(
        paths,
        STAGE_JOB,
        "2027-01-01T02:00:00+00:00",
        "planned",
        operation=PIPELINE_OPERATION,
        case="forecast_demo",
    )
    answer = ask(paths)
    assert answer["running"] == [] and stores(answer)["pipeline"]["cut"] is True
    assert answer["activity"] == "unknown" and answer["running_count"]["state"] == "not_measured"


# ----------------------------------------------------------------------------- S2: closed and read only


ITEM_FIELDS = {
    "kind",
    "phase",
    "run_state",
    "started_at",
    "ended_at",
    "case",
    "resource_kind",
    "resource_id",
    "source_ids",
}


def test_s2_the_answer_holds_no_reason_argument_or_value_while_running(
    paths: FactoryPaths, client: TestClient
) -> None:
    make_running(paths)
    reply = client.get("/api/activity/now")
    assert reply.status_code == 200
    assert CANARY not in reply.text and "/home/x" not in reply.text
    body = reply.json()
    assert len(body["running"]) == 8
    assert all(set(i) == ITEM_FIELDS for i in body["running"])


def test_s2_the_answer_holds_no_reason_argument_or_value_when_it_gives_the_latest_results(
    paths: FactoryPaths, client: TestClient
) -> None:
    e2e.write_quick_run(
        paths, QUICK_FAIL, state="failed", events=False, with_summary=False, done=2, reason=CANARY
    )
    batch(paths, "b", "2027-01-01T00:00:00+00:00", "failed")
    ledger_job(paths, JOB, "2027-01-01T00:00:00+00:00", "failed", ended="2027-01-01T00:10:00+00:00")
    intake(paths, INTAKE, "2027-01-01T00:00:00+00:00", "refused", report=None)
    release_op(
        paths,
        "op-2",
        "anomaly_demo",
        "aborted",
        RELEASE_2,
        "2027-01-01T00:00:00+00:00",
        "2027-01-01T01:00:00+00:00",
    )
    async_job(paths, "failed", finished="2027-01-01T00:20:00+00:00")
    quiet = client.get("/api/activity/now")
    assert quiet.status_code == 200 and CANARY not in quiet.text
    body = quiet.json()
    assert body["running"] == [] and body["activity"] == "idle"
    assert set(body["latest_failure"]) == ITEM_FIELDS
    assert body["latest_failure"]["kind"] == "release_operation"  # the newest end of the six failures
    assert body["latest_completion"] is None  # nothing completed: not an invented one


def test_s2_it_is_a_get_in_the_route_table_and_writes_nothing(
    paths: FactoryPaths, client: TestClient
) -> None:
    assert ROUTE_CLASSES["/api/activity/now"] == "global"
    make_running(paths)
    # through the app, whose own connection may touch the shared-memory index of the WAL: every other file is
    # the same, and none is created or removed
    before = snapshot(paths.root, sidecars=False)
    for _ in range(2):
        assert client.get("/api/activity/now").status_code == 200
    assert snapshot(paths.root, sidecars=False) == before
    for method in ("post", "put", "patch", "delete"):
        assert getattr(client, method)("/api/activity/now").status_code in (401, 403, 405)
    # the query is the scope echo only: a project is echoed and never filters (what runs anywhere is shown)
    anomaly = client.get("/api/activity/now", params={"project": "anomaly_demo"}).json()
    assert anomaly["scope"]["applied"] == "global" and anomaly["scope"]["project"] == "anomaly_demo"
    assert {i["kind"] for i in anomaly["running"]} == set(now.ORIGINS)


def test_s2_reading_creates_and_changes_no_file(paths: FactoryPaths) -> None:
    make_running(paths)
    before = snapshot(paths.root)
    ask(paths)
    ask(paths)
    assert snapshot(paths.root) == before  # sidecars included: no journal, log or index appeared or changed


def test_s2_every_resource_it_names_opens_an_existing_detail(paths: FactoryPaths, client: TestClient) -> None:
    make_running(paths)
    route = {
        "quick": "/api/quick/",
        "workflow": "/api/pipelines/",
        "loop": "/api/development/",
        "job": "/api/jobs/",
    }
    followed = set()
    for item in client.get("/api/activity/now").json()["running"]:
        if item["resource_kind"] in route:
            answer = client.get(route[item["resource_kind"]] + item["resource_id"])
            assert answer.status_code == 200, (item["kind"], answer.status_code)
            followed.add(item["resource_kind"])
        elif item["resource_kind"] == "release":
            assert re.fullmatch(r"rel-[0-9a-f]{64}", item["resource_id"])
            followed.add("release")
    assert followed == {"quick", "workflow", "loop", "job", "release"}


def test_s2_the_module_reads_only_the_columns_it_lists_and_no_free_text_column(paths: FactoryPaths) -> None:
    banned = {
        "reason",
        "last_error",
        "payload_json",
        "result_json",
        "failure_class",
        "refusal",
        "outcome_json",
    }
    listed = {c for table in (now.LEDGER_ALLOWED, now.ASYNC_ALLOWED) for cols in table.values() for c in cols}
    assert not listed & banned
    # the authorizer enforces it: a column outside the list cannot be read through the opener
    from mlops_factory.console.readmodels.inference_reads import open_store

    make_running(paths)
    with (
        open_store(paths.root, paths.control_db, now.LEDGER_ALLOWED) as store,
        pytest.raises(sqlite3.DatabaseError),
    ):
        store.conn.execute("SELECT last_error FROM batch_jobs").fetchall()


def snapshot(root: Path, *, sidecars: bool = True) -> dict[str, tuple[int, int, str]]:
    out: dict[str, tuple[int, int, str]] = {}
    for path in sorted(root.rglob("*")):
        if not sidecars and path.name.endswith(("-shm", "-wal")):
            continue
        st = path.lstat()
        plain = path.is_file() and not path.is_symlink()
        content = hashlib.sha256(path.read_bytes()).hexdigest() if plain else ""
        out[str(path.relative_to(root))] = (st.st_size, st.st_mtime_ns, content) if plain else (0, 0, "")
    return out


def test_s2_times_are_aware_utc_instants(paths: FactoryPaths) -> None:
    batch(paths, "a", "2027-01-01T09:00:00+09:00", "completed", "2027-01-01T10:00:00+09:00")
    done = ask(paths)["latest_completion"]
    assert datetime.fromisoformat(done["ended_at"]).astimezone(UTC) == datetime(2027, 1, 1, 1, 0, tzinfo=UTC)
