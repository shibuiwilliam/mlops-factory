"""Y37 (ADR-0077, design 17 section 8.7): the Activity time series of every recorded run, and the two
Overview counts. Every store is synthetic and built in a temporary directory; nothing of this repository's
`.factory/` is read.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, get_args

import pytest
from fastapi.testclient import TestClient

from mlops_factory.console import e2echeck as e2e
from mlops_factory.console.app import create_app
from mlops_factory.console.readmodels import activity as act
from mlops_factory.console.readmodels import activity_models as am
from mlops_factory.console.readmodels import pipelines
from mlops_factory.console.readmodels.dashboard import ReadModels
from mlops_factory.console.readmodels.models import PageQuery, ScopeOnlyQuery
from mlops_factory.console.readmodels.scope import ROUTE_CLASSES
from mlops_factory.console.readmodels.wf_models import PipelineQuery
from mlops_factory.control.db import connect, migrate
from mlops_factory.control.ledger import Ledger
from mlops_factory.loops.experiment import store as loop_store
from mlops_factory.paths import FactoryPaths
from mlops_factory.serving import jobs as serving_jobs

ROOT = Path(__file__).resolve().parents[2]
PORT = 8371
BASE = f"http://127.0.0.1:{PORT}"
D = "sha256:" + "ab" * 32
REPORT = "sha256:" + "cd" * 32
CANARY = "CANARY-activity-8841"
QUICK = "20261120-3b9f0e2a-6c1d-4f4e-9a57-0d8c2b1e7a10"
QUICK_2 = "20261121-0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d"
WORKFLOW = "pipeline-forecast_demo-0000000001-0000000002-000000003"
WORKFLOW_2 = "pipeline-anomaly_demo-0000000001-0000000002-000000004"
JOB = "job-" + "1a" * 8
INTAKE = "eval-" + "2b" * 8


def make_project(root: Path, *, ledger: bool = True) -> FactoryPaths:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    paths = FactoryPaths(root)
    paths.factory.mkdir(exist_ok=True)
    if ledger:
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


def event(
    paths: FactoryPaths, entity: str, lid: str, kind: Any, ts: str, detail: Any, to: Any = None
) -> None:
    text = detail if isinstance(detail, str) else json.dumps(detail)
    sql(
        paths.control_db,
        "INSERT INTO events(ts, entity, entity_id, kind, from_state, to_state, actor, detail_json, prev_hash,"
        " hash) VALUES (?,?,?,?,?,?,?,?,?,?)",
        ts,
        entity,
        lid,
        kind,
        None,
        to,
        CANARY,
        text,
        "x",
        "y",
    )


def workflow(paths: FactoryPaths, wid: str, ts: str, *, end: str | None = "succeeded") -> None:
    case = wid.split("-")[1]
    event(
        paths, "pipeline_workflow", wid, "workflow_started", ts, {"run_id": "r1", "case": case, "x": CANARY}
    )
    if end is not None:
        event(paths, "pipeline_workflow", wid, "workflow_finished", ts, {"run_id": "r1", "state": end})


def loop(paths: FactoryPaths, request: str, ts: str, *, tuning: Any = None, state: str | None = None) -> str:
    lid = f"exploop-{request}-1"
    detail: dict[str, Any] = {"request": request, "case": "forecast_demo", "generation": 1, "note": CANARY}
    if tuning is not None:
        detail["tuning"] = tuning
    event(paths, "experiment_loop", lid, "created", ts, detail)
    if state is not None:
        event(paths, "experiment_loop", lid, "transition", ts, {"reason": CANARY}, to=state)
    return lid


def batch(paths: FactoryPaths, digit: str, created: Any, state: str = "completed") -> str:
    sql(
        paths.control_db,
        "INSERT INTO batch_jobs(job_key, case_id, candidate, release_id, bundle, input_digest, key_json,"
        " n_rows, chunk_rows, n_chunks, row_ids_digest, state, manifest_digest, last_error, created_at,"
        " updated_at)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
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
        created,
    )
    return "bj-" + digit * 16


def ledger_job(
    paths: FactoryPaths,
    job: str,
    created: str,
    *,
    state: str = "succeeded",
    failure: str | None = None,
    step: str = "check",
    operation: str = "report.case_step",
) -> None:
    sql(
        paths.control_db,
        "INSERT INTO jobs(job_id, operation, case_id, state, idempotency_key, payload_json, payload_digest,"
        " failure_class, result_json, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        job,
        operation,
        "nlp_demo",
        state,
        f"final:nlp:lite:{step}#{int(job[-2:], 16)}",
        json.dumps({"argv": [CANARY]}),
        D,
        failure,
        json.dumps({"stdout": CANARY}),
        created,
        created,
    )


def intake(
    paths: FactoryPaths,
    ident: str,
    admitted: str,
    *,
    report: str | None = REPORT,
    n: int = 1,
    state: str | None = None,
) -> None:
    sql(
        paths.control_db,
        "INSERT INTO evaluation_intake(intake_id, candidate, evaluation_contract, case_id, request_id,"
        " holdout, holdout_seq, request_seq, evaluator, inputs_json, state, report, verdict, outcome_json,"
        " admitted_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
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
        state or ("completed" if report else "admitted"),
        report,
        "pass" if report else None,
        json.dumps({"x": CANARY}),
        admitted,
        admitted,
    )


def async_jobs(paths: FactoryPaths, n: int = 1) -> list[str]:
    store = serving_jobs.JobStore.open(
        paths, limits=serving_jobs.JobLimits(max_active_jobs=50, max_active_per_owner=50)
    )
    out = [
        store.create(
            owner=CANARY, case="vision_demo", records=[{"text": CANARY}], client_key=f"k{i}"
        ).record.job_id
        for i in range(n)
    ]
    return out


def set_async_time(paths: FactoryPaths, job: str, when: str) -> None:
    sql(
        paths.factory / "inference-jobs" / "jobs.sqlite",
        "UPDATE inference_jobs SET created_epoch = ? WHERE job_id = ?",
        datetime.fromisoformat(when).timestamp(),
        job,
    )


def everything(paths: FactoryPaths) -> dict[str, str]:
    """One run of each of the eight kinds, an hour apart; returns the ref of each kind."""
    e2e.write_quick_run(paths, QUICK, events=False)
    workflow(paths, WORKFLOW, "2027-01-01T07:00:00+00:00")
    tuning = loop(paths, "req-tune", "2027-01-01T06:00:00+00:00", tuning={"enabled": True}, state="frozen")
    plain = loop(paths, "req-plain", "2027-01-01T05:00:00+00:00")
    key = batch(paths, "a", "2027-01-01T04:00:00+00:00")
    (job,) = async_jobs(paths)
    set_async_time(paths, job, "2027-01-01T03:00:00+00:00")
    ledger_job(paths, JOB, "2027-01-01T02:00:00+00:00")
    intake(paths, INTAKE, "2027-01-01T01:00:00+00:00")
    return {
        "quick": QUICK,
        "pipeline": WORKFLOW,
        "tuning": tuning,
        "experiment_loop": plain,
        "batch": key,
        "async_job": job,
        "case_run": JOB,
        "acceptance": REPORT,
    }


def ask(paths: FactoryPaths, **query: Any) -> dict[str, Any]:
    out: dict[str, Any] = act.activity(ReadModels(paths), PageQuery(**query)).model_dump(mode="json")
    return out


def recent(paths: FactoryPaths) -> dict[str, Any]:
    out: dict[str, Any] = act.recent(ReadModels(paths), ScopeOnlyQuery()).model_dump(mode="json")
    return out


def v(measure: dict[str, Any]) -> Any:
    return measure["value"] if measure["state"] == "measured" else (measure["state"], measure["reason"])


UNMEASURED = ("not_measured", "unavailable")


def stores(answer: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {s["origin"]: s for s in answer["stores"]}


def kinds(answer: dict[str, Any]) -> dict[str, Any]:
    return {k["kind"]: v(k["run_count"]) for k in answer["kinds"]}


def snapshot(root: Path) -> dict[str, tuple[int, int, str]]:
    out: dict[str, tuple[int, int, str]] = {}
    for path in sorted(root.rglob("*")):
        st = path.lstat()
        plain = path.is_file() and not path.is_symlink()
        content = hashlib.sha256(path.read_bytes()).hexdigest() if plain else ""
        out[str(path.relative_to(root))] = (st.st_size, st.st_mtime_ns, content) if plain else (0, 0, "")
    return out


# ----------------------------------------------------------------------------- S1: one series


def test_s1_all_eight_kinds_are_one_series_newest_first_with_their_state_and_link(
    paths: FactoryPaths,
) -> None:
    refs = everything(paths)
    answer = ask(paths)
    got = [(i["kind"], i["run_state"], i["link"], i["ref"], i["case"]) for i in answer["items"]]
    assert got == [
        # the loops, batch, job and intake rows are in 2027; the quick run's manifest says 2026
        ("pipeline", "succeeded", "workflow", refs["pipeline"], "forecast_demo"),
        ("tuning", "frozen", "loop", refs["tuning"], "forecast_demo"),
        ("experiment_loop", "observing", "loop", refs["experiment_loop"], "forecast_demo"),
        ("batch", "completed", "job", refs["batch"], "fraud_demo"),
        ("async_job", "queued", "job", refs["async_job"], "vision_demo"),
        ("case_run", "succeeded", "job", refs["case_run"], "nlp_demo"),
        ("acceptance", "completed", "evaluation", REPORT, "anomaly_demo"),
        ("quick", "succeeded", "quick", QUICK, None),
    ]
    times = [datetime.fromisoformat(i["time"]) for i in answer["items"]]
    assert times == sorted(times, reverse=True)
    assert set(kinds(answer)) == set(get_args(am.ActivityKind))
    assert all(count == 1 for count in kinds(answer).values())
    assert v(answer["total"]) == 8 and answer["listed_count"] == 8 and answer["complete"] is True
    assert answer["untimed_count"] == 0
    assert {s["store"] for s in answer["stores"]} == {"present"}
    ids = {s["id"] for s in answer["sources"]}
    assert all(set(i["source_ids"]) <= ids for i in answer["items"])


def test_s1_a_real_experiment_loop_of_the_writer_is_listed_with_its_recorded_search(
    paths: FactoryPaths,
) -> None:
    with Ledger(paths.control_db) as led:
        loop_store.create(
            led,
            "req-real",
            actor="t",
            generation=1,
            detail={"case": "anomaly_demo", "tuning": {"enabled": True}},
        )
    (item,) = ask(paths)["items"]
    assert (item["kind"], item["run_state"], item["case"], item["search_established"]) == (
        "tuning",
        "observing",
        "anomaly_demo",
        True,
    )


def test_s1_every_link_opens_an_existing_detail(paths: FactoryPaths, client: TestClient) -> None:
    everything(paths)
    route = {
        "quick": "/api/quick/",
        "workflow": "/api/pipelines/",
        "loop": "/api/development/",
        "job": "/api/jobs/",
    }
    followed = set()
    for item in client.get("/api/activity").json()["items"]:
        if item["link"] in route:
            answer = client.get(route[item["link"]] + item["ref"])
            assert answer.status_code == 200, (item["kind"], answer.status_code, answer.text[:200])
            followed.add(item["kind"])
    assert followed == set(get_args(am.ActivityKind)) - {"acceptance"}


def test_s1_equal_times_keep_one_order_by_kind_and_id_across_reads_and_pages(paths: FactoryPaths) -> None:
    same = "2027-02-01T00:00:00+00:00"
    ledger_job(paths, JOB, same)
    batch(paths, "c", same)
    batch(paths, "b", same)
    workflow(paths, WORKFLOW, same)
    first = [(i["kind"], i["ref"]) for i in ask(paths)["items"]]
    assert first == [
        ("pipeline", WORKFLOW),
        ("batch", "bj-" + "b" * 16),
        ("batch", "bj-" + "c" * 16),
        ("case_run", JOB),
    ]
    assert [(i["kind"], i["ref"]) for i in ask(paths)["items"]] == first
    paged = [ask(paths, limit=1, offset=n)["items"] for n in range(4)]
    assert [(p[0]["kind"], p[0]["ref"]) for p in paged] == first
    assert ask(paths, limit=1, offset=4)["items"] == []


def test_s1_a_run_with_no_usable_time_comes_last_and_a_naive_time_is_read_as_utc(
    paths: FactoryPaths,
) -> None:
    broken = batch(paths, "a", "yesterday at noon")
    naive = batch(paths, "b", "2027-03-01T00:00:00")
    aware = batch(paths, "c", "2027-03-01T09:00:00+09:00")  # the same instant minus nothing: 00:00 UTC
    later = batch(paths, "d", "2027-03-01T00:00:01Z")
    answer = ask(paths)
    assert [i["ref"] for i in answer["items"]] == [later, naive, aware, broken]
    last = answer["items"][-1]
    assert (last["time"], last["time_state"]) == (None, "not_usable")
    assert answer["untimed_count"] == 1 and v(answer["total"]) == 4


def test_s1_a_step_that_waits_for_a_person_is_not_shown_as_cancelled(paths: FactoryPaths) -> None:
    ledger_job(paths, JOB, "2027-01-01T00:00:00Z", state="cancelled", failure="waiting_human")
    ledger_job(paths, "job-" + "3c" * 8, "2027-01-02T00:00:00Z", state="cancelled", failure="interrupted")
    ledger_job(paths, "job-" + "4d" * 8, "2027-01-03T00:00:00Z", operation="pipeline.stage")
    assert [i["run_state"] for i in ask(paths)["items"]] == ["cancelled", "waiting_human"]


def test_s1_an_intake_without_a_report_has_no_link_and_no_verdict_is_given(paths: FactoryPaths) -> None:
    intake(paths, INTAKE, "2027-01-01T00:00:00Z", report=None)
    answer = ask(paths)
    (item,) = answer["items"]
    assert (item["run_state"], item["link"], item["ref"]) == ("admitted", None, INTAKE)
    assert "verdict" not in json.dumps(answer)


def test_s1_the_pipeline_states_are_those_of_the_pipelines_screen(paths: FactoryPaths) -> None:
    workflow(paths, WORKFLOW_2, "2027-01-01T00:00:00Z", end=None)
    workflow(paths, WORKFLOW, "2027-01-02T00:00:00Z", end="failed")
    ledger_job(paths, "job-" + "5e" * 8, "2027-01-03T00:00:00Z", state="running", operation="pipeline.stage")
    sql(paths.control_db, "UPDATE jobs SET case_id = 'anomaly_demo'")
    mine = {i["ref"]: i["run_state"] for i in ask(paths)["items"]}
    screen = pipelines.pipelines(ReadModels(paths), PipelineQuery())
    assert screen.items is not None
    assert mine == {i.workflow_id: i.status for i in screen.items}
    assert mine == {WORKFLOW_2: "running", WORKFLOW: "failed"}


def run_events(paths: FactoryPaths, wid: str, run_id: str, ts: str, end: Any = "succeeded") -> None:
    event(
        paths, "pipeline_workflow", wid, "workflow_started", ts, {"run_id": run_id, "case": "forecast_demo"}
    )
    if end is not None:
        event(paths, "pipeline_workflow", wid, "workflow_finished", ts, {"run_id": run_id, "state": end})


def test_s1_a_workflow_that_failed_and_then_succeeded_is_two_runs(paths: FactoryPaths) -> None:
    run_events(paths, WORKFLOW, "r1", "2027-01-01T00:00:00Z", end="failed")
    run_events(paths, WORKFLOW, "r2", "2027-01-02T00:00:00Z")
    answer = ask(paths)
    assert [(i["ref"], i["run_state"], i["link"], i["time"][:10]) for i in answer["items"]] == [
        (WORKFLOW, "succeeded", "workflow", "2027-01-02"),
        (WORKFLOW, "failed", "workflow", "2027-01-01"),
    ]
    assert kinds(answer)["pipeline"] == 2 and v(answer["total"]) == 2 and answer["complete"] is True


def test_s1_runs_beyond_the_bound_are_counted_exactly_and_beyond_the_event_scan_not_at_all(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    for n in range(1, 4):
        run_events(paths, WORKFLOW, f"r{n}", f"2027-01-0{n}T00:00:00Z")
    monkeypatch.setattr(act, "SOURCE_BOUND", 1)
    item = stores(ask(paths))["pipeline"]
    assert (v(item["run_count"]), item["listed_count"], item["cut_count"]) == (3, 1, 2)
    monkeypatch.setattr(act, "SOURCE_BOUND", 2000)
    monkeypatch.setattr(act, "EVENT_SCAN", 3)
    answer = ask(paths)
    item = stores(answer)["pipeline"]
    assert (item["store"], v(item["run_count"]), item["listed_count"], item["cut_count"]) == (
        "present",
        UNMEASURED,
        2,
        None,
    )
    assert item["run_count"]["note"] == act.NOTE_UNCOUNTED
    # the older run whose start was not read has no time, never an invented one
    assert [i["time"] is None for i in answer["items"]] == [False, True]
    assert kinds(answer)["pipeline"] == UNMEASURED
    assert v(answer["total"]) == UNMEASURED and answer["complete"] is False


@pytest.mark.parametrize("end", ["melted", None, 3])
def test_s1_a_recorded_end_whose_state_cannot_be_read_is_unknown_not_unfinished(
    paths: FactoryPaths, end: Any
) -> None:
    run_events(paths, WORKFLOW, "r1", "2027-01-01T00:00:00Z", end=None)
    event(
        paths,
        "pipeline_workflow",
        WORKFLOW,
        "workflow_finished",
        "2027-01-01T01:00:00Z",
        {"run_id": "r1", "state": end},
    )
    (item,) = ask(paths)["items"]
    assert item["run_state"] == "unknown"


def test_s1_an_event_that_names_no_run_leaves_an_open_run_unknown_and_the_number_unmeasured(
    paths: FactoryPaths,
) -> None:
    run_events(paths, WORKFLOW, "r1", "2027-01-01T00:00:00Z", end=None)
    event(paths, "pipeline_workflow", WORKFLOW, "workflow_finished", "2027-01-02T00:00:00Z", "{not json")
    answer = ask(paths)
    assert sorted((i["run_state"], i["integrity"]) for i in answer["items"]) == [
        ("unknown", "ok"),
        ("unreadable", "unreadable"),
    ]
    assert kinds(answer)["pipeline"] == UNMEASURED and answer["complete"] is False


@pytest.mark.parametrize("report", ["not-a-digest", "sha256:" + "a" * 400, "", b"\xff"])
def test_s1_an_intake_whose_report_cannot_be_read_is_unreadable_never_without_a_report(
    paths: FactoryPaths, report: Any
) -> None:
    intake(paths, INTAKE, "2027-01-01T00:00:00Z", report=None)
    sql(paths.control_db, "UPDATE evaluation_intake SET report = ?", report)
    (item,) = ask(paths)["items"]
    assert (item["run_state"], item["integrity"], item["link"]) == ("unreadable", "unreadable", None)
    assert stores(ask(paths))["acceptance"]["unreadable_count"] == 1


def test_s1_no_argument_path_value_actor_or_event_detail_is_in_any_answer(
    paths: FactoryPaths, client: TestClient
) -> None:
    everything(paths)
    seen = client.get("/api/activity").text + client.get("/api/activity/recent").text
    assert CANARY not in seen and str(paths.root) not in seen
    assert set(am.ActivityItem.model_fields) == {
        "kind",
        "run_state",
        "integrity",
        "time",
        "time_state",
        "case",
        "ref",
        "link",
        "search_established",
        "source_ids",
    }


def test_s1_reading_creates_and_changes_no_file(paths: FactoryPaths) -> None:
    everything(paths)
    before = snapshot(paths.root)
    ask(paths)
    recent(paths)
    assert snapshot(paths.root) == before


# ----------------------------------------------------------------------------- S1: honesty


def test_s1_a_project_with_no_store_records_nothing_and_says_the_stores_are_missing(tmp_path: Path) -> None:
    paths = make_project(tmp_path.resolve() / "empty", ledger=False)
    answer = ask(paths)
    assert answer["items"] == [] and answer["complete"] is True and v(answer["total"]) == 0
    assert {s["store"] for s in answer["stores"]} == {"missing"}
    assert all(count == 0 for count in kinds(answer).values())
    assert not paths.control_db.exists()


@pytest.mark.parametrize("how", ["garbage", "symlink", "hardlink", "fifo", "wal_only", "linked_sidecar"])
def test_s1_a_ledger_that_cannot_be_read_is_never_a_count_of_zero(
    paths: FactoryPaths, tmp_path: Path, how: str
) -> None:
    e2e.write_quick_run(paths, QUICK, events=False)
    batch(paths, "a", "2027-01-01T00:00:00Z")
    db = paths.control_db
    for suffix in ("-wal", "-shm"):
        db.with_name(db.name + suffix).unlink(missing_ok=True)
    if how == "garbage":
        db.write_bytes(b"not a database" * 100)
    elif how == "symlink":
        db.rename(tmp_path / "elsewhere.sqlite")
        db.symlink_to(tmp_path / "elsewhere.sqlite")
    elif how == "hardlink":
        os.link(db, tmp_path / "second-name")
    elif how == "fifo":
        db.unlink()
        os.mkfifo(db)
    elif how == "wal_only":
        db.with_name(db.name + "-wal").write_bytes(b"x")
    else:
        (tmp_path / "other").write_bytes(b"")
        db.with_name(db.name + "-wal").symlink_to(tmp_path / "other")
        db.with_name(db.name + "-shm").write_bytes(b"")
    answer = ask(paths)
    ledger = ("pipeline", "experiment_loops", "batch", "case_run", "acceptance")
    for origin in ledger:
        item = stores(answer)[origin]
        assert item["store"] in ("refused", "unreadable") and item["problem"], (origin, item)
        assert v(item["run_count"]) == UNMEASURED
        assert (item["listed_count"], item["cut_count"], item["unreadable_count"]) == (None, None, None)
    counted = kinds(answer)
    assert all(counted[k] == UNMEASURED for k in set(counted) - {"quick", "async_job"})
    assert counted["quick"] == 1 and counted["async_job"] == 0
    assert v(answer["total"]) == UNMEASURED and answer["complete"] is False
    assert [i["kind"] for i in answer["items"]] == ["quick"]  # the other sources are still shown
    by_id = {s["id"]: s for s in answer["sources"]}
    refused = [s for s in by_id.values() if s["table"]]
    assert refused and all(
        not s["present"] and s["note"] == "refused or unreadable: not read" for s in refused
    )


def test_s1_when_no_source_can_be_read_there_is_no_list_at_all(tmp_path: Path, paths: FactoryPaths) -> None:
    (tmp_path / "away").mkdir()
    paths.factory.rename(tmp_path / "moved")
    paths.factory.symlink_to(tmp_path / "away")
    answer = ask(paths)
    assert answer["items"] is None and v(answer["total"]) == UNMEASURED
    assert {s["store"] for s in answer["stores"]} == {"refused"}


def test_s1_a_failed_read_is_not_kept(paths: FactoryPaths) -> None:
    batch(paths, "a", "2027-01-01T00:00:00Z")
    rm = ReadModels(paths)
    os.link(paths.control_db, paths.root / "second-name")
    assert act.activity(rm, PageQuery()).complete is False
    (paths.root / "second-name").unlink()
    again = act.activity(rm, PageQuery())
    assert again.complete is True and again.listed_count == 1


def test_s1_a_refused_job_store_and_one_without_its_table_are_not_an_empty_one(
    paths: FactoryPaths, tmp_path: Path
) -> None:
    async_jobs(paths)
    store = paths.factory / "inference-jobs" / "jobs.sqlite"
    os.link(store, tmp_path / "second-name")
    item = stores(ask(paths))["async_job"]
    assert (item["store"], item["problem"], v(item["run_count"])) == ("refused", "linked_file", UNMEASURED)
    (tmp_path / "second-name").unlink()
    for path in store.parent.glob("jobs.sqlite*"):
        path.unlink()
    sql(store, "CREATE TABLE other(x)")
    item = stores(ask(paths))["async_job"]
    assert (item["store"], item["problem"]) == ("unreadable", "missing_table")


def test_s1_broken_records_are_refused_rows_and_never_fail_the_list(
    paths: FactoryPaths, client: TestClient
) -> None:
    everything(paths)
    event(paths, "pipeline_workflow", WORKFLOW_2, "workflow_started", "2027-06-01T00:00:00Z", "{not json")
    event(paths, "experiment_loop", "exploop-req-bad-1", "created", "2027-06-02T00:00:00Z", "[1]")
    batch(paths, "e", b"\xff\xfe", state="exploded")
    ledger_job(paths, "job-" + "6f" * 8, "2027-06-03T00:00:00Z", state="melted")
    intake(paths, "not an intake " + CANARY, "2027-06-04T00:00:00Z", report="nonsense", n=2, state="melted")
    sql(paths.factory / "inference-jobs" / "jobs.sqlite", "UPDATE inference_jobs SET created_epoch = 'x'")
    (paths.factory / "quick" / QUICK_2).mkdir()
    r = client.get("/api/activity", params={"limit": 100})
    assert r.status_code == 200 and CANARY not in r.text
    answer = r.json()
    bad = [i for i in answer["items"] if i["integrity"] == "unreadable"]
    assert sorted(i["kind"] for i in bad) == [
        "acceptance",
        "batch",
        "case_run",
        "experiment_loop",
        "pipeline",
        "quick",
    ]
    assert all(i["run_state"] == "unreadable" for i in bad)
    assert answer["listed_count"] == 14
    per = {o: s["unreadable_count"] for o, s in stores(answer).items()}
    assert kinds(answer)["pipeline"] == UNMEASURED  # an event of it names no run that can be told
    assert per == {
        "quick": 1,
        "pipeline": 1,
        "experiment_loops": 1,
        "batch": 1,
        "async_job": 0,
        "case_run": 1,
        "acceptance": 1,
    }
    text_ref = next(i for i in bad if i["kind"] == "acceptance")
    assert text_ref["link"] is None and text_ref["ref"].startswith("text-sha256:")
    untimed = next(i for i in answer["items"] if i["kind"] == "async_job")
    assert (untimed["integrity"], untimed["time"]) == ("ok", None)


def test_s1_a_loop_whose_search_cannot_be_read_makes_neither_loop_number_measured(
    paths: FactoryPaths,
) -> None:
    loop(paths, "req-tune", "2027-01-01T00:00:00Z", tuning={"enabled": True})
    loop(paths, "req-odd", "2027-01-02T00:00:00Z", tuning="yes")
    answer = ask(paths)
    odd = answer["items"][0]
    assert (odd["kind"], odd["search_established"]) == ("experiment_loop", False)
    counted = kinds(answer)
    assert counted["tuning"] == counted["experiment_loop"] == UNMEASURED
    assert v(stores(answer)["experiment_loops"]["run_count"]) == 2 and v(answer["total"]) == 2


def test_s1_an_event_of_unreadable_kind_leaves_the_loop_state_unknown(paths: FactoryPaths) -> None:
    lid = loop(paths, "req-x", "2027-01-01T00:00:00Z")
    event(paths, "experiment_loop", lid, b"transition", "2027-01-02T00:00:00Z", {}, to="stopped")
    (item,) = ask(paths)["items"]
    assert item["run_state"] == "unknown"


@pytest.mark.parametrize("how", ["linked_root", "file_root", "linked_run", "hardlinked_manifest"])
def test_s1_quick_runs_that_are_refused_are_not_counted_as_none(
    paths: FactoryPaths, tmp_path: Path, how: str
) -> None:
    e2e.write_quick_run(paths, QUICK, events=False)
    root = paths.factory / "quick"
    if how == "linked_root":
        root.rename(tmp_path / "runs")
        root.symlink_to(tmp_path / "runs")
    elif how == "file_root":
        root.rename(tmp_path / "runs")
        root.write_text("x", encoding="utf-8")
    elif how == "linked_run":
        (root / QUICK).rename(tmp_path / "run")
        (root / QUICK).symlink_to(tmp_path / "run")
        (paths.reports / "quick" / QUICK).rename(tmp_path / "report")
    else:
        os.link(root / QUICK / "manifest.json", tmp_path / "second-name")
    answer = ask(paths)
    item = stores(answer)["quick"]
    if how.endswith("root"):
        assert item["store"] == "refused" and v(item["run_count"]) == UNMEASURED and not answer["items"]
        assert v(recent(paths)["recent_quick"]) == UNMEASURED
    else:
        (row,) = answer["items"]
        assert (row["integrity"], row["time"]) == ("unreadable", None)
        assert (row["link"] is None) == (how == "linked_run")
        assert item["unreadable_count"] == 1 and v(recent(paths)["recent_quick"]) == UNMEASURED


def test_s1_a_cut_source_says_exactly_what_is_not_listed(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(act, "SOURCE_BOUND", 2)
    for n, digit in enumerate("abcde", 1):
        batch(paths, digit, f"2027-01-0{n}T00:00:00Z")
        loop(paths, f"req-{digit}", f"2027-02-0{n}T00:00:00Z", tuning={"enabled": True})
        workflow(paths, WORKFLOW[:-1] + str(n), f"2027-03-0{n}T00:00:00Z")  # (five workflows, one run each)
    answer = ask(paths)
    for origin in ("pipeline", "experiment_loops", "batch"):
        item = stores(answer)[origin]
        assert (v(item["run_count"]), item["listed_count"], item["cut_count"], item["bound"]) == (5, 2, 3, 2)
    counted = kinds(answer)
    assert counted["batch"] == 5 and counted["pipeline"] == 5
    assert counted["tuning"] == counted["experiment_loop"] == UNMEASURED
    assert v(answer["total"]) == UNMEASURED and answer["complete"] is False and answer["listed_count"] == 6
    newest = [i["ref"] for i in answer["items"] if i["kind"] == "batch"]
    assert newest == ["bj-" + "e" * 16, "bj-" + "d" * 16]


def test_s1_the_routes_are_global_get_only_and_fail_with_a_fixed_code(
    paths: FactoryPaths, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert ROUTE_CLASSES["/api/activity"] == ROUTE_CLASSES["/api/activity/recent"] == "global"
    asked = client.get("/api/activity", params={"project": "fraud_demo"}).json()
    assert asked["scope"]["applied"] == "global"
    for params in ({"zzz": "1"}, {"limit": 101}, {"offset": -1}, {"kind": "batch"}):
        assert client.get("/api/activity", params=params).status_code == 422, params
    spec = client.get("/api/openapi.json")
    if spec.status_code == 200:
        assert set(spec.json()["paths"]["/api/activity"]) == {"get"}

    def boom(*_: Any) -> None:
        raise RuntimeError(CANARY)

    monkeypatch.setattr(act, "activity", boom)
    r = client.get("/api/activity")
    assert r.status_code == 503 and r.json()["error"] == "activity_unavailable" and CANARY not in r.text


def test_s1_the_reader_imports_no_mlflow_and_opens_no_store_a_second_way() -> None:
    source = (ROOT / "src/mlops_factory/console/readmodels/activity.py").read_text(encoding="utf-8")
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names |= {node.module or "", *(a.name for a in node.names)}
    assert not [n for n in names if n.split(".")[0] == "mlflow"]
    assert "sqlite3.connect" not in source


def test_s1_a_loop_with_no_readable_first_event_is_a_refused_row_and_a_refused_start_is_no_loop(
    paths: FactoryPaths,
) -> None:
    event(paths, "experiment_loop", "exploop-req-h-1", b"created", "2027-01-01T00:00:00Z", {})
    event(paths, "experiment_loop", "req-only", "start_refused", "2027-01-02T00:00:00Z", {})
    answer = ask(paths)
    (item,) = answer["items"]
    assert (item["ref"], item["run_state"], item["integrity"], item["time"]) == (
        "exploop-req-h-1",
        "unreadable",
        "unreadable",
        None,
    )
    assert v(stores(answer)["experiment_loops"]["run_count"]) == 1
    assert kinds(answer)["tuning"] == UNMEASURED


def test_s1_a_pipeline_whose_jobs_cannot_be_read_is_not_called_unfinished(
    paths: FactoryPaths,
) -> None:
    workflow(paths, WORKFLOW, "2027-01-01T00:00:00Z", end=None)
    sql(paths.control_db, "ALTER TABLE jobs RENAME TO jobs_elsewhere")
    (item,) = ask(paths)["items"]
    assert item["run_state"] == "unknown"


def test_s1_a_ledger_without_the_factory_tables_is_unreadable_for_every_ledger_source(
    tmp_path: Path,
) -> None:
    paths = make_project(tmp_path.resolve() / "bare", ledger=False)
    paths.control_db.parent.mkdir(parents=True, exist_ok=True)
    sql(paths.control_db, "CREATE TABLE other(x)")
    answer = ask(paths)
    for origin in ("pipeline", "experiment_loops", "batch", "case_run", "acceptance"):
        item = stores(answer)[origin]
        assert (item["store"], item["problem"], v(item["run_count"])) == (
            "unreadable",
            "missing_table",
            UNMEASURED,
        ), origin
    assert v(answer["total"]) == UNMEASURED and answer["complete"] is False


def test_s1_the_catalogs_of_the_screen_have_the_same_keys_and_every_key_is_used() -> None:
    import re

    messages = ROOT / "console/src/i18n/messages"
    key = re.compile(r'^\s*"(views\.activity\.[\w.]+)": (".*"),$', re.MULTILINE)
    en = dict(key.findall((messages / "en/views/Activity.ts").read_text(encoding="utf-8")))
    ja = dict(key.findall((messages / "ja/views/Activity.ts").read_text(encoding="utf-8")))
    assert len(en) > 90 and set(en) == set(ja)
    assert all(re.search("[\u3040-\u30ff\u4e00-\u9fff]", text) for text in ja.values())
    view = "".join(
        (ROOT / "console/src/views" / name).read_text(encoding="utf-8")
        for name in ("Activity.tsx", "RecentActivity.tsx")
    )
    assert set(re.findall(r'"(views\.activity\.[\w.]+)"', view)) == set(en)
    for text in [*en.values(), *ja.values()]:
        for word in ("合格", "配備可", "因果", "deployable", "causal"):
            assert word not in text, text


# ----------------------------------------------------------------------------- S2: the Overview counts


def dated(paths: FactoryPaths, run_id: str, created: datetime) -> None:
    """A verified quick run created at `created`."""
    from mlops_factory.canonical import canonical_bytes, digest_json

    e2e.write_quick_run(paths, run_id, events=False)
    path = paths.factory / "quick" / run_id / "manifest.json"
    body = json.loads(path.read_text(encoding="utf-8"))["body"]
    body["created_at"] = created.isoformat()
    path.write_bytes(canonical_bytes({"digest": digest_json(body), "body": body}))


def test_s2_the_recent_quick_runs_are_those_of_the_last_seven_days(paths: FactoryPaths) -> None:
    now = datetime.now(UTC)
    dated(paths, QUICK, now - timedelta(days=6, hours=23))
    dated(paths, QUICK_2, now - timedelta(days=7, minutes=5))
    dated(paths, "20261122-11111111-2222-4333-8444-555555555555", now + timedelta(days=1))  # not yet created
    answer = recent(paths)
    assert v(answer["recent_quick"]) == 1 and answer["window_days"] == 7
    assert answer["quick_store"] == "present"


def test_s2_no_quick_directory_is_a_measured_zero_and_no_mlflow_store_is_not_measured(
    paths: FactoryPaths,
) -> None:
    answer = recent(paths)
    assert (answer["quick_store"], v(answer["recent_quick"])) == ("missing", 0)
    assert answer["tracking_store"] == "missing"
    assert v(answer["tracking_experiments"]) == UNMEASURED
    assert answer["tracking_experiments"]["note"]


def test_s2_an_unreadable_run_or_a_cut_scan_leaves_the_quick_count_not_measured(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime.now(UTC)
    dated(paths, QUICK, now)
    dated(paths, QUICK_2, now)
    monkeypatch.setattr(act, "QUICK_BOUND", 1)
    answer = recent(paths)
    assert v(answer["recent_quick"]) == UNMEASURED
    assert answer["recent_quick"]["note"] == act.NOTE_CUT
    monkeypatch.setattr(act, "QUICK_BOUND", 500)
    (paths.factory / "quick" / QUICK_2 / "manifest.json").write_text("{}", encoding="utf-8")
    answer = recent(paths)
    assert v(answer["recent_quick"]) == UNMEASURED
    assert answer["recent_quick"]["note"] == act.NOTE_RECENT_BROKEN


def test_s2_the_mlflow_experiments_are_the_tracking_screens_count(
    paths: FactoryPaths, client: TestClient
) -> None:
    e2e.write_mlflow_store(paths)
    total = client.get("/api/tracking").json()["total"]["value"]
    answer = client.get("/api/activity/recent").json()
    assert total > 0 and v(answer["tracking_experiments"]) == total
    assert answer["tracking_experiments"]["metric"] == "mlflow_experiment_count"
    assert answer["tracking_store"] == "present"
    ids = {s["id"] for s in answer["sources"]}
    assert set(answer["tracking_experiments"]["source_ids"]) <= ids


def test_s2_an_unreadable_mlflow_store_is_not_zero(paths: FactoryPaths) -> None:
    db = paths.factory / "mlflow" / "mlflow.db"
    db.parent.mkdir(parents=True)
    db.write_bytes(b"not a database" * 100)
    answer = recent(paths)
    assert answer["tracking_store"] in ("unreadable", "refused")
    assert v(answer["tracking_experiments"]) == UNMEASURED
