"""Y14-S1 / Y14-S2: the project and model filter of the read API, over HTTP, on a fixture with several cases.

The fixture is a project root with the repository's contracts and a migrated control ledger holding the
rows of TWO cases with models (anomaly: robust-distance, iforest; fraud: amount-rule, hgb-weighted) and a
third case with a few rows (nlp), written through the owning tasks' real APIs where one exists (the ledger,
the loops' event store, the asynchronous job store) and as the stores' own rows otherwise (operations,
permits, plans, batch jobs, candidate documents). The dashboard is the real `obs.dashboard.collect.build` with
the rows of the sections that need live traffic added in the dashboard's own row type.

The oracle of a filter is independent of the filter: the rows of a filtered answer must be exactly the rows of
the unfiltered answer that belong to the project (read from the rows' own `case` dimension), in the same
order, with the total and the pages computed on that set.

S1: `project=anomaly_demo` leaves only anomaly rows in every case-attributable list (models, releases and
their sub-lists, pipelines, experiments, inference, drift, feedback, review, jobs, searches, loops, async
and batch jobs); `model` narrows it to the models of that case.
S2: what cannot be split by case (kill switch, budget, overview) is never filtered and says `global`; invalid
`project`/`model` is a 422; a call without `project` returns what it returned before (golden digests taken
from the answers of the code before this task, with `scope`, the clocks and the file size removed).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from mlops_factory.canonical import canonical_bytes
from mlops_factory.console.app import create_app
from mlops_factory.console.readmodels.build import marker
from mlops_factory.console.readmodels.dashboard import ReadModels
from mlops_factory.console.readmodels.inference_reads import Attempt, AttemptsRead
from mlops_factory.console.readmodels.scope import ROUTE_CLASSES
from mlops_factory.control.db import connect, migrate, write_tx
from mlops_factory.control.ledger import Ledger
from mlops_factory.obs.dashboard.collect import build
from mlops_factory.obs.dashboard.model import Dashboard, SourceBook, measured, row
from mlops_factory.paths import FactoryPaths

PORT = 8300
BASE = f"http://127.0.0.1:{PORT}"
T0 = datetime(2026, 11, 20, 8, 0, tzinfo=UTC)
FAR = datetime(2099, 1, 1, tzinfo=UTC)
D = {c: "sha256:" + c * 64 for c in "abcd"}


@dataclass
class World:
    paths: FactoryPaths
    cand: dict[tuple[str, str], str]  # (case, model) -> candidate digest
    jobs: dict[str, str]  # async job name -> id


# ----------------------------------------------------------------------------- the fixture


def put_candidate(paths: FactoryPaths, case: str, model: str, day: int) -> str:
    doc = {
        "schema_version": "factory.candidate/v1",
        "case": case,
        "model_id": model,
        "created_at": f"2026-11-{day:02d}T09:00:00Z",
        "run": {"mlflow_model_name": f"{case}-{model}", "mlflow_model_version": day},
    }
    data = canonical_bytes(doc)
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    target = paths.lineage / "docs" / "candidate-v1" / f"{digest.removeprefix('sha256:')}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return digest


def raw(paths: FactoryPaths, sql: str, *args: Any) -> None:
    conn = connect(paths.control_db)
    try:
        with write_tx(conn):
            conn.execute(sql, args)
    finally:
        conn.close()


def put_operation(paths: FactoryPaths, n: int, case: str, candidate: str, *, active: bool) -> None:
    started = 1.79e9 + n
    raw(
        paths,
        "INSERT INTO release_operations(op_id, case_id, kind, state, from_release, to_release, candidate,"
        " alias_state, detail_json, owner_pid, owner_create_time, owner_token, lease_s, lease_expires_epoch,"
        " created_at, updated_at, started_epoch, ended_epoch)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        f"op-{n:032x}",
        case,
        "deploy",
        "started" if active else "completed",
        None,
        "rel-" + "b" * 64,
        candidate,
        "none",
        "{}",
        1,
        1.0,
        "tok",
        60.0,
        1.0,
        "2026-11-20T08:00:00Z",
        "2026-11-20T08:00:00Z",
        started,
        None if active else started,
    )


def put_permit(paths: FactoryPaths, n: int, case: str, candidate: str) -> None:
    from mlops_factory.approval.permits import PermitRequest
    from mlops_factory.contracts.base import Role
    from mlops_factory.contracts.manifests import Approver, ReleasePermit, ReleaseTarget

    pid = f"permit-{n:016x}"
    issued = T0 + timedelta(minutes=n)
    permit = ReleasePermit(
        schema_version="factory.permit/v1",
        permit_id=pid,
        candidate=candidate,
        evaluation_report="sha256:" + "b" * 64,
        target=ReleaseTarget(case=case),  # type: ignore[arg-type]
        expected_current_release=None,
        approved_by=Approver(actor_id="alice", role=Role.model_operator),
        issued_at=issued,
        expires_at=FAR,
    )
    request = PermitRequest(
        idempotency_key=f"issue-{n:04d}",
        candidate=candidate,
        evaluation_report="sha256:" + "b" * 64,
        target=ReleaseTarget(case=case),  # type: ignore[arg-type]
        expected_current_release=None,
        review="sha256:" + "c" * 64,
    )
    raw(
        paths,
        "INSERT INTO release_permits(permit_id, idempotency_key, request_digest, request_json, case_id,"
        " candidate, evaluation_report, expected_current_release, review_digest, permit_json, permit_digest,"
        " approved_by, issued_at, expires_at, audit_hash) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        pid,
        f"issue-{n:04d}",
        "sha256:" + "d" * 64,
        canonical_bytes(request).decode(),
        case,
        candidate,
        "sha256:" + "b" * 64,
        None,
        "sha256:" + "c" * 64,
        canonical_bytes(permit).decode(),
        "sha256:" + f"{n:064x}",
        "alice",
        issued.isoformat(),
        FAR.isoformat(),
        "0" * 64,
    )


def put_plan(paths: FactoryPaths, n: int, case: str) -> None:
    raw(
        paths,
        "INSERT INTO ab_plans(plan_digest, experiment_id, version, case_id, plan_json, registered_at)"
        " VALUES (?,?,?,?,?,?)",
        "sha256:" + f"{n:064x}",
        f"exp-{case}-{n}",
        1,
        case,
        "{}",
        (T0 + timedelta(minutes=n)).isoformat(),
    )


def put_batch(paths: FactoryPaths, key: str, case: str, candidate: str, state: str, minute: int) -> None:
    manifest = D["d"] if state == "completed" else None
    stamp = (T0 + timedelta(minutes=minute)).isoformat()
    raw(
        paths,
        "INSERT INTO batch_jobs(job_key, case_id, candidate, release_id, bundle, input_digest, key_json,"
        " n_rows, chunk_rows, n_chunks, row_ids_digest, state, failed_rows, manifest_digest,"
        " created_at, updated_at, ended_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        "bj-" + key * 64,
        case,
        candidate,
        "rel-" + "b" * 64,
        "bundle",
        D["a"],
        "{}",
        100,
        50,
        2,
        D["b"],
        state,
        0 if manifest else None,
        manifest,
        stamp,
        stamp,
        stamp if manifest else None,
    )


def put_evaluation(paths: FactoryPaths, n: int, case: str, candidate: str) -> None:
    """(Y33) A published report of the candidate (the owner's own store) and its completed intake row."""
    from mlops_factory.contracts.manifests import EvaluationReport
    from mlops_factory.interfaces.evaluation import save_report

    report = save_report(
        paths,
        EvaluationReport(
            schema_version="factory.evaluation/v1",
            candidate=candidate,
            evaluation_contract=D["a"],
            evaluator=D["b"],
            data_manifest=D["c"],
            predictions=D["d"],
            baseline_candidate=None,
            metrics=[],
            verdict="inconclusive",
            reasons=["threshold_pending: not decided"],
            isolation="native_logical",
            created_at=T0 + timedelta(minutes=n),
        ),
    )
    raw(
        paths,
        "INSERT INTO evaluation_intake(intake_id, candidate, evaluation_contract, case_id, request_id,"
        " holdout, holdout_seq, request_seq, evaluator, inputs_json, state, report, verdict, admitted_at,"
        " updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        f"eval-{n:016x}",
        candidate,
        D["a"],
        case,
        f"req-y14-{n}",
        f"sha256:{n:064x}",
        1,
        1,
        D["b"],
        "{}",
        "completed",
        report,
        "inconclusive",
        (T0 + timedelta(minutes=n)).isoformat(),
        (T0 + timedelta(minutes=n)).isoformat(),
    )


def wid(case: str, n: int) -> str:
    return f"pipeline-{case}-{n:010d}-{n:010d}-{n:09d}"


def event(led: Ledger, entity: str, entity_id: str, kind: str, detail: dict[str, Any], **kw: Any) -> None:
    with write_tx(led.conn):
        led._append_event(entity, entity_id, kind, "t", detail=detail, **kw)


def seed_pipeline(led: Ledger, case: str, n: int) -> None:
    w = wid(case, n)
    common = {"run_id": "run-1", "case": case, "request_digest": D["a"], "attempt": 1}
    event(led, "pipeline_workflow", w, "workflow_started", {**common, "request_id": None})
    for stage in ("validate", "split", "features", "train", "predict_dev"):
        event(
            led,
            "pipeline_workflow",
            w,
            "stage_recorded",
            {
                **common,
                "stage": stage,
                "status": "hit",
                "reason": "cache_hit",
                "cache": "hit",
                "cache_key": D["b"],
                "trained": False,
                "job_id": None,
                "budget": "none",
                "quarantined": None,
                "output_digests": {},
            },
        )
    event(
        led,
        "pipeline_workflow",
        w,
        "workflow_finished",
        {**common, "state": "succeeded", "reason": "completed"},
    )


def seed_search(led: Ledger, case: str) -> None:
    from mlops_factory.loops.experiment import store

    view = store.create(
        led,
        f"req-{case}",
        actor="t",
        generation=1,
        detail={
            "case": case,
            "tuning": {"enabled": True, "sampler": "tpe", "seed": 0, "trials_per_range": 2},
        },
    )
    store.append(led, view, "transition", "t", to_state="proposing", detail={})


def dashboard_rows(cand: dict[tuple[str, str], str]) -> tuple[list[Any], SourceBook]:
    """The rows of the sections that need live traffic, in the dashboard's own row type and labels
    (`obs.dashboard.collect`): per case (and per candidate where the collector names one)."""
    book = SourceBook()
    src = book.rows("prediction_events", {"case": "x"}, rows=1)
    rows: list[Any] = []
    release = {"anomaly_demo": "rel-" + "1" * 64, "fraud_demo": "rel-" + "2" * 64}
    for case, models in (
        ("anomaly_demo", ("robust-distance", "iforest")),
        ("fraud_demo", ("amount-rule", "hgb-weighted")),
    ):
        for model in models:
            c = cand[(case, model)]
            labels = {"case": case, "release_id": release[case], "candidate": c, "layer": "worker"}
            rows.append(row("errors", [measured("attempts", 10, "count", [src], n=10)], **labels))
            rows.append(row("latency", [measured("inference_latency_p50", 3.0, "ms", [src], n=10)], **labels))
            rows.append(
                row(
                    "labels",
                    [measured("labelled", 4, "count", [src], n=4)],
                    case=case,
                    release_id=release[case],
                    candidate=c,
                    coverage_policy="default",
                )
            )
            rows.append(
                row(
                    "quality",
                    [measured("quality", 0.5, "metric", [src], n=4)],
                    case=case,
                    candidate=c,
                    metric="average_precision",
                    coverage_policy="default",
                )
            )
            rows.append(
                row(
                    "drift",
                    [measured("verdict", "no_drift", "verdict", [src], n=40)],
                    case=case,
                    target=c,
                    config_status="default",
                )
            )
        rows.append(row("records", [measured("events_not_exported", 0, "count", [src])], case=case))
        rows.append(row("review", [measured("items", 2, "count", [src])], case=case, kind="random_audit"))
        for i, model in enumerate(models):
            rows.append(
                row(
                    "releases",
                    [
                        measured("route_generation", i + 1, "generation", [src]),
                        measured("candidate_model", model, "model_id", [src]),
                    ],
                    case=case,
                    release_id=release[case],
                    candidate=cand[(case, model)],
                    permit_id=f"permit-{i:016x}",
                    current="yes" if i == 1 else "no",
                )
            )
    # an nlp row of each kind, so that three cases are present
    rows.append(
        row(
            "errors",
            [measured("attempts", 3, "count", [src], n=3)],
            case="nlp_demo",
            release_id=None,
            layer="worker",
        )
    )
    rows.append(row("drift", [measured("verdict", "no_drift", "verdict", [src], n=3)], case="nlp_demo"))
    return rows, book


def make_world(root: Path) -> World:
    from mlops_factory.serving.jobs import JobLimits, JobStore
    from mlops_factory.testing.kits.feedback import bare_project

    paths = bare_project(root)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    cand: dict[tuple[str, str], str] = {}
    for day, (case, model) in enumerate(
        [
            ("anomaly_demo", "robust-distance"),
            ("anomaly_demo", "iforest"),
            ("fraud_demo", "amount-rule"),
            ("fraud_demo", "hgb-weighted"),
            ("nlp_demo", "tfidf-logreg"),
        ],
        start=1,
    ):
        cand[(case, model)] = put_candidate(paths, case, model, day)
    clock = {"t": T0}

    def tick() -> datetime:
        clock["t"] += timedelta(seconds=1)
        return clock["t"]

    with Ledger(paths.control_db, clock=tick) as led:
        for i, case in enumerate(["anomaly_demo", "anomaly_demo", "fraud_demo", "fraud_demo", "nlp_demo"]):
            led.submit_job("train", f"y14-job-{i}", {"i": i}, actor="t", case_id=case)
        for n, case in enumerate(["anomaly_demo", "fraud_demo", "nlp_demo"], start=1):
            seed_pipeline(led, case, n)
        seed_search(led, "anomaly_demo")
        seed_search(led, "forecast_demo")
        event(led, "dev_loop", "devloop-Y14-1", "created", {}, to_state="selected")
    put_operation(paths, 1, "anomaly_demo", cand[("anomaly_demo", "iforest")], active=True)
    put_operation(paths, 2, "anomaly_demo", cand[("anomaly_demo", "robust-distance")], active=False)
    put_operation(paths, 3, "fraud_demo", cand[("fraud_demo", "hgb-weighted")], active=True)
    put_operation(paths, 4, "fraud_demo", cand[("fraud_demo", "amount-rule")], active=False)
    put_operation(paths, 5, "nlp_demo", cand[("nlp_demo", "tfidf-logreg")], active=False)
    put_plan(paths, 1, "anomaly_demo")
    put_plan(paths, 2, "fraud_demo")
    put_plan(paths, 3, "fraud_demo")
    put_batch(paths, "a", "anomaly_demo", cand[("anomaly_demo", "iforest")], "completed", 1)
    put_batch(paths, "b", "anomaly_demo", cand[("anomaly_demo", "robust-distance")], "running", 2)
    put_batch(paths, "c", "fraud_demo", cand[("fraud_demo", "hgb-weighted")], "completed", 3)
    put_batch(paths, "e", "nlp_demo", cand[("nlp_demo", "tfidf-logreg")], "running", 4)
    for n, ((case, _model), digest) in enumerate(cand.items(), start=1):
        put_evaluation(paths, n, case, digest)

    store = JobStore.open(paths, limits=JobLimits(max_active_jobs=20, max_active_per_owner=20))
    jobs: dict[str, str] = {}
    for name, case, model in (
        ("anomaly_iforest", "anomaly_demo", "iforest"),
        ("anomaly_base", "anomaly_demo", "robust-distance"),
        ("fraud_hgb", "fraud_demo", "hgb-weighted"),
        ("anomaly_queued", "anomaly_demo", None),  # no candidate until it finishes: NULL in the store
        ("nlp_queued", "nlp_demo", None),
    ):
        created = store.create(owner="alice", case=case, records=[{"n": 1}], client_key=f"y14-{name}")
        jobs[name] = created.record.job_id
        if model is not None:
            store.claim_run(created.record.job_id)
            store.finish_success(
                created.record.job_id,
                b'{"predictions": []}',
                release_id="rel-" + "a" * 64,
                candidate=cand[(case, model)],
                model_version=1,
            )
    return World(paths, cand, jobs)


def add_permits(w: World) -> None:
    """Permit rows, added once the console has started: the console checks the approval audit's chain at
    start, and a permit written as a bare row has no audit entry (a real issue needs a full evaluation)."""
    put_permit(w.paths, 1, "anomaly_demo", w.cand[("anomaly_demo", "iforest")])
    put_permit(w.paths, 2, "anomaly_demo", w.cand[("anomaly_demo", "robust-distance")])
    put_permit(w.paths, 3, "fraud_demo", w.cand[("fraud_demo", "hgb-weighted")])


def answered_attempts(cand: dict[tuple[str, str], str]) -> AttemptsRead:
    """(Y36) One successful attempt of four candidates of three cases, as the ledger's reader returns them."""
    attempts = tuple(
        Attempt(
            case=case,
            release="rel-" + f"{n}" * 64,
            candidate=cand[(case, model)],
            provenance="live",
            status="ok",
            latency_ms=float(n),
        )
        for n, (case, model) in enumerate(
            [
                ("anomaly_demo", "robust-distance"),
                ("anomaly_demo", "iforest"),
                ("fraud_demo", "hgb-weighted"),
                ("nlp_demo", "tfidf-logreg"),
            ],
            start=1,
        )
    )
    return AttemptsRead("present", None, len(attempts), attempts)


def read_models_for(paths: FactoryPaths) -> ReadModels:
    """The read models of the app: the real dashboard plus the rows of the sections that need live traffic."""

    def builder(p: FactoryPaths) -> Dashboard:
        dash = build(p)
        extra, book = dashboard_rows(WORLD_CANDIDATES[str(p.root)])
        dash.rows.extend(extra)
        dash.sources.extend(book.all())
        return dash

    # (Y36) the answered attempts of the Inference breakdown are live traffic too: given here, as the
    # dashboard's extra rows are, so that the ledger (and the digests taken before) stay as they were
    return ReadModels(
        paths, builder=builder, attempts=lambda p: answered_attempts(WORLD_CANDIDATES[str(p.root)])
    )


WORLD_CANDIDATES: dict[str, dict[tuple[str, str], str]] = {}


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> Iterator[World]:
    w = make_world(tmp_path_factory.mktemp("y14-world"))
    WORLD_CANDIDATES[str(w.paths.root)] = w.cand
    yield w
    shutil.rmtree(w.paths.root, ignore_errors=True)


@pytest.fixture(scope="module")
def client(world: World) -> Iterator[TestClient]:
    app = create_app(world.paths.root, port=PORT)
    app.state.read_models = read_models_for(world.paths)
    add_permits(world)
    try:
        with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
            yield c
    finally:
        app.state.console.close()


# ----------------------------------------------------------------------------- helpers

# `aggregates` (the queue rows of /api/ledger/jobs) hold ages measured against the clock of each request
VOLATILE = frozenset({"generated_at", "as_of", "taken_at", "size_bytes", "scope", "aggregates"})


def normalised(value: Any) -> Any:
    """An answer with what changes between runs (clocks, the ledger's size) and the new `scope` removed."""
    if isinstance(value, dict):
        return {k: normalised(v) for k, v in value.items() if k not in VOLATILE}
    if isinstance(value, list):
        return [normalised(v) for v in value]
    return value


def digest_of(answer: Any) -> str:
    text = json.dumps(normalised(answer), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def fetch(client: TestClient, path: str, **params: Any) -> dict[str, Any]:
    r = client.get(path, params={k: v for k, v in params.items() if v is not None})
    assert r.status_code == 200, (path, params, r.status_code, r.text[:300])
    body: dict[str, Any] = r.json()
    return body


# digests of the answers of the code BEFORE Y14 (project/model/scope) on this fixture, taken at HEAD of
# the task's start; job ids are random, so /api/ledger/jobs and the async jobs are checked by the oracle
# below.
# V17 (ADR-0086): the cases are now `<case>_demo`. A candidate's digest holds its case id, so the answers
# of the renamed fixture cannot be mapped back to the old digests: the values below (except
# `/api/ledger/budget`, which names no case and kept its digest) are the answers of the code at V17 on the
# renamed fixture, taken once after the rename. They guard the unfiltered answers from now on.
GOLDEN: dict[str, str] = {
    "/api/cases": "49cd1670dbce3fb3",
    "/api/candidates": "547ec49f883b65b6",
    "/api/releases": "0e9baf88bcaa4838",
    "/api/releases/operations": "c8e57d1b5df52ed2",
    "/api/releases/permits": "9ee7618fdac7758c",
    "/api/releases/experiments": "da59d9f27fab3b00",
    "/api/inference": "ac8f3b2dd62af576",
    "/api/drift": "7079034923ea179b",
    "/api/feedback": "309792ca5981dfa9",
    "/api/review-queue": "4832d21f44e5f959",
    "/api/ledger/budget": "c5b693c1d5bd5773",
    "/api/batch-jobs": "c0a4544070e3055f",
    "/api/pipelines": "980b0e9db7648ffd",
    "/api/tuning": "5c3a227bfa632500",
    "/api/development": "efd884b4b46b53f5",
}

GOLDEN_PATHS = (
    "/api/cases",
    "/api/candidates",
    "/api/releases",
    "/api/releases/operations",
    "/api/releases/permits",
    "/api/releases/experiments",
    "/api/inference",
    "/api/drift",
    "/api/feedback",
    "/api/review-queue",
    "/api/ledger/budget",
    "/api/batch-jobs",
    "/api/pipelines",
    "/api/tuning",
    "/api/development",
)


PAGED = tuple(
    p
    for p in (
        *GOLDEN_PATHS,
        "/api/ledger/jobs",
        "/api/async-jobs",
        "/api/evaluations",  # (Y33: no golden digest: the routes are new)
        "/api/evaluations/intakes",
        "/api/inference/by-candidate",  # (Y36: no golden digest either)
        "/api/inference/by-release",
        "/api/inference/by-backend",
        "/api/inference/job-summary",
        "/api/inference/explanations",
    )
    if p not in ("/api/cases", "/api/ledger/budget")
)
# the unpaged routes (no limit/offset): the cases, and the three that are about the whole factory
UNPAGED = ("/api/cases", "/api/ledger/budget", "/api/overview", "/api/kill-switch")


def get_all(client: TestClient, path: str, **params: Any) -> dict[str, Any]:
    """An answer with the whole list (a page of 100) for the paged routes."""
    if path not in UNPAGED:
        params = {"limit": 100, **params}
    return fetch(client, path, **params)


def identity(item: dict[str, Any]) -> str:
    """What names an item of any list: a row id, a candidate digest, a workflow, loop or job id, a case."""
    for key in ("id", "candidate", "workflow_id", "loop_id", "job_id", "case"):
        if item.get(key) is not None:
            return str(item[key])
    raise AssertionError(f"an item with no identity: {item!r}")


def case_of(item: dict[str, Any]) -> str | None:
    """The case an item names (a row's `case` dimension, or the item's own `case`)."""
    if "dimensions" in item:
        return item["dimensions"].get("case")  # type: ignore[no-any-return]
    return item.get("case")  # type: ignore[no-any-return]


def items_of(answer: dict[str, Any]) -> list[dict[str, Any]]:
    items = answer["items"]
    assert items is not None
    return items  # type: ignore[no-any-return]


# what `scope` says for `project=anomaly_demo` on each scoped route of this fixture (sections as a set)
EXPECTED_SCOPE: dict[str, tuple[str, set[str]]] = {
    "/api/cases": ("filtered", set()),
    "/api/candidates": ("filtered", set()),
    "/api/releases": ("partial", {"releases"}),  # the dashboard's "no release recorded" row names no case
    "/api/releases/operations": ("filtered", set()),
    "/api/releases/permits": ("filtered", set()),
    "/api/releases/experiments": ("filtered", set()),
    "/api/inference": ("partial", {"records"}),  # the export's high-water row names no case
    "/api/drift": ("filtered", set()),
    "/api/feedback": ("filtered", set()),
    "/api/review-queue": ("partial", {"review"}),  # the placeholder row of the section names no case
    "/api/ledger/jobs": ("partial", {"aggregates"}),
    "/api/pipelines": ("partial", {"temporal"}),
    "/api/tuning": ("filtered", set()),
    "/api/development": ("filtered", set()),
    "/api/async-jobs": ("filtered", set()),
    "/api/batch-jobs": ("filtered", set()),
    "/api/evaluations": ("filtered", set()),  # (Y33)
    "/api/evaluations/intakes": ("filtered", set()),
    "/api/inference/by-candidate": ("filtered", set()),  # (Y36)
    "/api/inference/by-release": ("filtered", set()),
    "/api/inference/by-backend": ("filtered", set()),
    "/api/inference/job-summary": ("filtered", set()),
    "/api/inference/explanations": ("filtered", set()),
}
# the routes whose rows that name no case are the section's own (kept, and the section is named)
CASELESS_KEPT = ("/api/releases", "/api/inference", "/api/drift", "/api/feedback", "/api/review-queue")
SCOPED = tuple(p for p, kind in sorted(ROUTE_CLASSES.items()) if kind == "scoped")
GLOBAL = tuple(p for p, kind in sorted(ROUTE_CLASSES.items()) if kind == "global")


def test_the_fixture_covers_every_scoped_route() -> None:
    assert set(EXPECTED_SCOPE) == set(SCOPED), set(EXPECTED_SCOPE) ^ set(SCOPED)
    assert set(SCOPED) <= set(PAGED) | {"/api/cases"}


# ----------------------------------------------------------------------------- S1: the project filter


@pytest.mark.parametrize("path", SCOPED)
@pytest.mark.parametrize("project", ["anomaly_demo", "fraud_demo", "nlp_demo", "forecast_demo"])
def test_s1_a_project_leaves_only_its_rows_in_the_same_order(
    client: TestClient, path: str, project: str
) -> None:
    everything = get_all(client, path)
    filtered = get_all(client, path, project=project)
    keep_caseless = path in CASELESS_KEPT
    expected = [
        identity(i)
        for i in items_of(everything)
        if case_of(i) == project or (keep_caseless and case_of(i) is None)
    ]
    got = items_of(filtered)
    assert [identity(i) for i in got] == expected
    # no row of another case appears, whatever the list
    assert all(case_of(i) in (project, None) for i in got), [case_of(i) for i in got]
    if path not in CASELESS_KEPT:
        assert all(case_of(i) == project for i in got)
    # the total is the filtered list's size, not the whole list's
    if path != "/api/cases":
        assert filtered["total"]["state"] in ("measured", "not_measured")
        assert (filtered["total"]["value"] or 0) == len(expected), (path, project)
    # and the answer says what it did
    scope = filtered["scope"]
    assert scope["project"] == project and scope["model"] is None
    applied, sections = EXPECTED_SCOPE[path]
    assert scope["applied"] == applied, (path, project, scope)
    assert set(scope["unfiltered_sections"]) == sections, (path, project, scope)


@pytest.mark.parametrize("path", SCOPED)
def test_s1_the_unfiltered_answers_hold_several_cases_so_the_oracle_is_not_vacuous(
    client: TestClient, path: str
) -> None:
    cases = {case_of(i) for i in items_of(get_all(client, path))} - {None}
    assert len(cases) >= 2, (path, cases)


@pytest.mark.parametrize("path", PAGED)
def test_s1_pages_and_totals_are_computed_on_the_filtered_list(client: TestClient, path: str) -> None:
    filtered = get_all(client, path, project="anomaly_demo")
    names = [identity(i) for i in items_of(filtered)]
    assert names, path
    seen: list[str] = []
    for offset in range(0, len(names) + 1):
        page = fetch(client, path, project="anomaly_demo", limit=1, offset=offset)
        assert page["offset"] == offset and page["limit"] == 1
        assert page["total"]["value"] == filtered["total"]["value"]  # every page knows the true total
        seen += [identity(i) for i in items_of(page)]
    assert seen == names  # no row twice, none lost, none of another case
    beyond = fetch(client, path, project="anomaly_demo", limit=1, offset=len(names) + 5)
    assert items_of(beyond) == [] and beyond["total"]["value"] == filtered["total"]["value"]


def test_s1_the_cases_of_a_project_are_that_case_only(client: TestClient, world: World) -> None:
    for project in ("anomaly_demo", "fraud_demo"):
        answer = get_all(client, "/api/cases", project=project)
        (item,) = answer["items"]
        assert item["case"] == project
        names = {m["value"] for m in item["comparison_models"]}
        assert names <= set(MODELS_OF[project]) and names  # the models of that case, and only those
    assert [i["case"] for i in get_all(client, "/api/cases")["items"]] == list(MODELS_OF)


MODELS_OF = {
    "anomaly_demo": ("robust-distance", "iforest"),
    "fraud_demo": ("amount-rule", "logreg-weighted", "hgb-weighted", "xgboost", "lightgbm"),
    "forecast_demo": ("seasonal-naive", "hgb-lag", "xgboost", "lightgbm"),
    "recommendation_demo": ("popularity", "item-cosine", "svd-32"),
    "vision_demo": ("linear-pixels", "small-cnn", "mobilenetv3-transfer"),
    "nlp_demo": ("tfidf-logreg", "minilm-logreg"),
}


def test_s1_a_project_without_rows_is_an_empty_list_not_another_projects(client: TestClient) -> None:
    for path in ("/api/releases/operations", "/api/releases/permits", "/api/async-jobs", "/api/batch-jobs"):
        answer = get_all(client, path, project="vision_demo")
        assert answer["items"] == [] and answer["total"]["value"] == 0, path
        assert answer["scope"]["applied"] == "filtered" and answer["scope"]["project"] == "vision_demo"


def test_s1_the_legacy_case_filter_and_the_project_are_the_same_filter(client: TestClient) -> None:
    for path in ("/api/candidates", "/api/ledger/jobs", "/api/pipelines", "/api/async-jobs"):
        by_case = get_all(client, path, case="fraud_demo")
        by_project = get_all(client, path, project="fraud_demo")
        assert [identity(i) for i in items_of(by_case)] == [identity(i) for i in items_of(by_project)], path
        assert by_case["total"] == by_project["total"] and by_case["scope"] == by_project["scope"], path


# ----------------------------------------------------------------------------- S1: the model filter


def models_of(world: World, project: str) -> dict[str, str]:
    return {m: d for (c, m), d in world.cand.items() if c == project}


def test_s1_a_model_leaves_the_candidates_of_that_model(client: TestClient, world: World) -> None:
    for project in ("anomaly_demo", "fraud_demo"):
        for model, digest in models_of(world, project).items():
            answer = fetch(client, "/api/candidates", project=project, model=model)
            assert [i["candidate"] for i in answer["items"]] == [digest]
            assert all(i["case"] == project and i["model_id"] == model for i in answer["items"])
            assert answer["total"]["value"] == 1
            assert answer["scope"] == {
                "project": project,
                "model": model,
                "applied": "filtered",
                "unfiltered_sections": [],
            }


@pytest.mark.parametrize(
    ("path", "digest_of_row"),
    [
        ("/api/releases/operations", lambda r: r["dimensions"]["candidate"]),
        ("/api/releases/permits", lambda r: r["dimensions"]["candidate"]),
        ("/api/batch-jobs", lambda r: r["candidate"]),
    ],
)
def test_s1_the_rows_that_name_a_candidate_follow_the_model(
    client: TestClient, world: World, path: str, digest_of_row: Callable[[dict[str, Any]], str]
) -> None:
    anomaly = models_of(world, "anomaly_demo")
    both = items_of(get_all(client, path, project="anomaly_demo"))
    assert len(both) == 2
    seen: dict[str, list[str]] = {}
    for model, digest in anomaly.items():
        answer = get_all(client, path, project="anomaly_demo", model=model)
        rows = items_of(answer)
        assert {digest_of_row(r) for r in rows} == {digest}, (path, model)
        assert answer["total"]["value"] == len(rows) == 1
        assert answer["scope"]["applied"] == "filtered" and answer["scope"]["model"] == model
        seen[model] = [identity(r) for r in rows]
    # the two models partition the project's rows: none in both, none lost
    assert sorted(i for ids in seen.values() for i in ids) == sorted(identity(r) for r in both)


def test_s1_a_model_of_the_other_project_gets_nothing_of_this_one(client: TestClient, world: World) -> None:
    # the fraud model's candidate never appears under anomaly, even where a route names no model
    fraud_digest = models_of(world, "fraud_demo")["hgb-weighted"]
    answer = fetch(client, "/api/releases/operations", project="fraud_demo", model="amount-rule")
    assert fraud_digest not in json.dumps(answer)
    assert answer["total"]["value"] == 1


def test_s1_the_async_status_counts_follow_the_model(client: TestClient, world: World) -> None:
    answer = get_all(client, "/api/async-jobs", project="anomaly_demo", model="iforest")
    assert answer["total"]["value"] == 2
    counts = {c["status"]: c["count"]["value"] for c in answer["status_counts"]}
    # the succeeded iforest job, and the queued job that has no candidate yet (kept: see the NULL test below)
    assert counts["succeeded"] == 1 and counts["queued"] == 1 and sum(counts.values()) == 2
    allanomaly = get_all(client, "/api/async-jobs", project="anomaly_demo")
    assert sum(c["count"]["value"] for c in allanomaly["status_counts"]) == 3


def test_s1_dashboard_rows_follow_the_model_and_the_rest_says_so(client: TestClient, world: World) -> None:
    iforest = models_of(world, "anomaly_demo")["iforest"]
    answer = get_all(client, "/api/inference", project="anomaly_demo", model="iforest")
    rows = items_of(answer)
    # the rows that name a candidate name this model's; a row with no candidate is the project's (and said)
    named = [r for r in rows if r["dimensions"].get("candidate") is not None]
    assert named and all(r["dimensions"]["candidate"] == iforest for r in named)
    assert all(case_of(r) in ("anomaly_demo", None) for r in rows)
    assert answer["scope"]["applied"] == "partial"
    assert set(answer["scope"]["unfiltered_sections"]) == {"records", "model"}
    # quality and drift rows name candidates: all of them are the model's, so nothing is left unfiltered
    # (a drift row's `target` is shown only as the marker of its bytes)
    for path, key, shown in (
        ("/api/feedback", "candidate", iforest),
        ("/api/drift", "target", marker(iforest)),
    ):
        a = get_all(client, path, project="anomaly_demo", model="iforest")
        assert a["scope"]["applied"] == "filtered" and a["total"]["value"] == len(items_of(a)) > 0
        assert {r["dimensions"][key] for r in items_of(a)} == {shown}, path


def test_s1_the_release_rows_and_routes_follow_the_model(client: TestClient, world: World) -> None:
    iforest = models_of(world, "anomaly_demo")["iforest"]
    answer = fetch(client, "/api/releases", project="anomaly_demo", model="iforest", limit=100)
    named = [r for r in answer["items"] if r["dimensions"].get("candidate") is not None]
    assert [r["dimensions"]["candidate"] for r in named] == [iforest]
    assert all(
        r["dimensions"]["case"] == "anomaly_demo" for r in answer["routes"]
    )  # the project's route rows only
    assert [a["dimensions"]["candidate"] for a in answer["operations_active"]] == [iforest]
    assert answer["operations_active_total"]["value"] == 1


def test_s1_the_cases_of_a_model_show_that_model_and_say_what_is_not_its(
    client: TestClient, world: World
) -> None:
    models = models_of(world, "anomaly_demo")
    answer = fetch(client, "/api/cases", project="anomaly_demo", model="iforest")
    (item,) = answer["items"]
    assert [m["value"] for m in item["comparison_models"]] == ["iforest"]
    assert item["candidate_count"]["value"] == 1 and item["newest_candidate"]["value"] == models["iforest"]
    # the current release serves iforest (the fixture's newest release record): it is the current candidate
    assert item["current_candidate"]["value"] == models["iforest"]
    assert answer["scope"]["applied"] == "partial"
    assert set(answer["scope"]["unfiltered_sections"]) == {"contracts", "baseline_model"}
    # for the baseline the current release serves another model: no current candidate, and the note says why
    base = fetch(client, "/api/cases", project="anomaly_demo", model="robust-distance")
    (item,) = base["items"]
    assert item["comparison_models"] == [] and item["baseline_model"]["value"] == "robust-distance"
    assert item["current_candidate"]["state"] == "not_measured"
    assert item["current_candidate"]["note"] == "the newest release serves another model of this case"
    assert (
        item["candidate_count"]["value"] == 1
        and item["newest_candidate"]["value"] == models["robust-distance"]
    )
    assert base["scope"]["unfiltered_sections"] == ["contracts"]  # the baseline IS the model here


def test_s1_what_names_no_model_is_filtered_by_project_and_says_model(client: TestClient) -> None:
    for path in (
        "/api/releases/experiments",
        "/api/tuning",
        "/api/development",
        "/api/pipelines",
        "/api/ledger/jobs",
    ):
        project_only = get_all(client, path, project="anomaly_demo")
        with_model = get_all(client, path, project="anomaly_demo", model="iforest")
        assert [identity(i) for i in items_of(with_model)] == [identity(i) for i in items_of(project_only)], (
            path
        )
        assert with_model["scope"]["applied"] == "partial", path
        assert "model" in with_model["scope"]["unfiltered_sections"], path
        assert with_model["scope"]["model"] == "iforest"


def test_s1_a_cut_candidate_scan_gives_no_wrong_total_for_a_model(client: TestClient, world: World) -> None:
    app = client.app
    full = app.state.read_models  # type: ignore[attr-defined]
    app.state.read_models = ReadModels(world.paths, scan_limit=2)  # type: ignore[attr-defined]
    try:  # five candidates exist: only two are read
        for path in ("/api/releases/operations", "/api/batch-jobs", "/api/async-jobs", "/api/candidates"):
            answer = get_all(client, path, project="anomaly_demo", model="iforest")
            assert answer["total"]["state"] == "not_measured" and answer["total"]["value"] is None, path
            assert answer["total"]["reason"] == "unavailable", path
        # a project alone needs no model digests: its total is exact
        exact = get_all(client, "/api/releases/operations", project="anomaly_demo")
        assert exact["total"]["value"] == 2
    finally:
        app.state.read_models = full  # type: ignore[attr-defined]


# ----------------------------------------------------------------------------- S2: global, 422, unchanged


@pytest.mark.parametrize("path", GLOBAL)
@pytest.mark.parametrize(
    "extra", [{"project": "anomaly_demo"}, {"project": "fraud_demo", "model": "hgb-weighted"}]
)
def test_s2_what_cannot_be_split_is_never_filtered_and_says_global(
    client: TestClient, path: str, extra: dict[str, str]
) -> None:
    plain = get_all(client, path)
    asked = get_all(client, path, **extra)
    assert plain["scope"] == {"project": None, "model": None, "applied": "global", "unfiltered_sections": []}
    assert asked["scope"] == {
        "project": extra["project"],
        "model": extra.get("model"),
        "applied": "global",
        "unfiltered_sections": [],
    }
    # the answer is the same one, whatever was asked (the queue rows hold ages measured per request)
    drop = {"jobs"} if path == "/api/overview" else set()
    a = {k: v for k, v in normalised(plain).items() if k not in drop}
    b = {k: v for k, v in normalised(asked).items() if k not in drop}
    assert a == b


def test_s2_a_candidate_is_addressed_by_its_digest_and_takes_no_project(
    client: TestClient, world: World
) -> None:
    digest = models_of(world, "fraud_demo")["hgb-weighted"]
    plain = fetch(client, f"/api/candidates/{digest}")
    assert "scope" not in plain
    assert plain["item"]["case"] == "fraud_demo"
    # nothing but the id is accepted (Y18): `project` is not a filter here, so it is refused, never ignored
    for query in (
        {"project": "anomaly_demo"},
        {"project": "fraud_demo", "model": "hgb-weighted"},
        {"case": "fraud_demo"},
    ):
        asked = client.get(f"/api/candidates/{digest}", params=query)
        assert asked.status_code == 422 and asked.json()["error"] == "invalid_request", query


INVALID = [
    {"project": "nowhere"},
    {"project": "Anomaly"},
    {"project": ""},
    {"model": "iforest"},  # a model needs its project
    {"project": "anomaly_demo", "model": "hgb-weighted"},  # a model of another case
    {"project": "fraud_demo", "model": "iforest"},
    {"project": "anomaly_demo", "model": "nope"},
    {"project": "anomaly_demo", "model": ""},
]


@pytest.mark.parametrize("path", [*SCOPED, *GLOBAL])
@pytest.mark.parametrize("params", INVALID, ids=lambda p: "&".join(f"{k}={v}" for k, v in p.items()))
def test_s2_an_invalid_project_or_model_is_a_422_that_does_not_echo_it(
    client: TestClient, path: str, params: dict[str, str]
) -> None:
    r = client.get(path, params=params)
    assert r.status_code == 422, (path, params, r.status_code)
    body = r.json()
    assert body["error"] == "invalid_request"
    text = json.dumps(body)
    for value in params.values():
        if value:
            assert value not in text, "the refused value is echoed"


def test_s2_a_project_and_a_case_that_differ_are_refused(client: TestClient) -> None:
    for path in ("/api/candidates", "/api/ledger/jobs", "/api/pipelines", "/api/async-jobs"):
        assert client.get(path, params={"project": "anomaly_demo", "case": "fraud_demo"}).status_code == 422
    # a model is checked against the older `case` filter too
    assert client.get("/api/candidates", params={"case": "fraud_demo", "model": "iforest"}).status_code == 422
    assert (
        client.get("/api/candidates", params={"case": "fraud_demo", "model": "hgb-weighted"}).status_code
        == 200
    )


@pytest.mark.parametrize("path", [*SCOPED, *GLOBAL])
def test_s2_a_misspelled_parameter_is_refused_on_every_scope_capable_route(
    client: TestClient, path: str
) -> None:
    for name in ("projet", "projects", "Model", "cursor"):
        r = client.get(path, params={name: "anomaly_demo"})
        assert r.status_code == 422, (path, name, r.status_code)
        assert name not in r.text  # a client-chosen name is never echoed
    # the routes with no list accept `limit` and `offset` and ignore them; the lists page with them
    for q in ({"limit": 5}, {"offset": 1}):
        assert client.get(path, params=q).status_code == 200, (path, q)
    if path in UNPAGED:
        assert client.get(path, params={"limit": 0}).status_code == 422  # held to the lists' bounds
        assert client.get(path, params={"limit": 101}).status_code == 422
        same = client.get(path, params={"project": "anomaly_demo", "limit": 5}).json()
        plain = client.get(path, params={"project": "anomaly_demo"}).json()
        drop = {"jobs"}  # (the overview's queue rows hold ages measured per request)
        assert {k: v for k, v in normalised(same).items() if k not in drop} == {
            k: v for k, v in normalised(plain).items() if k not in drop
        }, path  # ignored, not applied


@pytest.mark.parametrize("path", [*SCOPED, *GLOBAL])
@pytest.mark.parametrize(
    "query",
    [
        "project=anomaly_demo&project=fraud_demo",
        "project=anomaly_demo&project=anomaly_demo",
        "project=anomaly_demo&model=iforest&model=robust-distance",
        "case=anomaly_demo&case=fraud_demo",
    ],
)
def test_s2_a_repeated_project_model_or_case_is_a_422_not_the_last_one(
    client: TestClient, path: str, query: str
) -> None:
    r = client.get(f"{path}?{query}")
    assert r.status_code == 422, (path, query, r.status_code)
    assert r.json()["error"] == "invalid_request"


# (Y34) fields added to the loop lists after the digests were taken, with the value that says nothing is
# stopped, unreadable, withheld or left out. The digests are NOT re-pinned: each added field must hold
# exactly this value on this fixture, and only then is it set aside, so the rest of the answer stays pinned.
ADDED_SINCE: dict[str, dict[str, Any]] = {
    "/api/tuning": {
        "stop_state": "not_stopped",
        "searched": True,
        "decisions_unreadable": False,
        "seed_withheld": False,
        "unreadable_fields": [],
        "ranges_not_listed": 0,
    },
    "/api/development": {"stop_state": "not_stopped", "incumbent_unreadable": False},
}


def without_run_ids(node: Any) -> Any:
    """(Y42) a workflow entry as the baseline had it: without `run_id`, which must be null on this fixture (no
    Temporal run is recorded here), and so is set aside only on that value. Every other field stays pinned."""
    if isinstance(node, dict):
        if "temporal_ui" in node and "run_id" in node:  # a WorkflowItem
            assert node["run_id"] is None, node.get("workflow_id")
            node = {k: v for k, v in node.items() if k != "run_id"}
        return {k: without_run_ids(v) for k, v in node.items()}
    if isinstance(node, list):
        return [without_run_ids(v) for v in node]
    return node


def without_later_fields(path: str, answer: dict[str, Any]) -> dict[str, Any]:
    """`answer` as the baseline had it: without the fields of `ADDED_SINCE`, each first checked."""
    if path == "/api/pipelines":
        return without_run_ids(answer)
    if path not in ADDED_SINCE:
        return answer
    items = []
    for item in items_of(answer):
        want = dict(ADDED_SINCE[path])
        if item.get("kind") == "development":  # a development loop has no such state
            want["stop_state"] = None
        assert {k: item[k] for k in want} == want, (path, item["loop_id"])
        # no trial or range is in this fixture, so nothing nested was added to what the digest covers
        if path == "/api/tuning":
            assert (item["trials"], item["ranges"]) == ([], []), item["loop_id"]
        items.append({k: v for k, v in item.items() if k not in want})
    assert items, path
    return {**answer, "items": items}


@pytest.mark.parametrize("path", GOLDEN_PATHS)
def test_s2_a_call_without_a_project_is_what_it_was(client: TestClient, path: str) -> None:
    answer = get_all(client, path)
    assert digest_of(without_later_fields(path, answer)) == GOLDEN[path], (
        f"{path}: the unfiltered answer changed"
    )
    assert answer["scope"]["applied"] in ("none", "global") and answer["scope"]["project"] is None
    assert answer["scope"]["model"] is None and answer["scope"]["unfiltered_sections"] == []


def test_s2_the_golden_digests_are_sensitive_to_one_changed_field(client: TestClient) -> None:
    answer = get_all(client, "/api/releases/operations")
    changed = json.loads(json.dumps(answer))
    changed["items"][0]["dimensions"]["kind"] = "rollback"
    assert digest_of(changed) != digest_of(answer)
    again = json.loads(json.dumps(answer))
    again["scope"] = {"applied": "filtered"}  # the scope and the clocks are not part of the digest
    again["generated_at"] = "2000-01-01T00:00:00Z"
    assert digest_of(again) == digest_of(answer)


def test_s2_reads_do_not_write_and_the_project_filter_leaves_the_ledger_alone(
    client: TestClient, world: World
) -> None:
    def state() -> dict[str, str]:
        return {
            str(p.relative_to(world.paths.root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(world.paths.factory.rglob("*"))
            if p.is_file()
            and p.suffix in (".json", ".sqlite")
            and "-wal" not in p.name
            and "-shm" not in p.name
        }

    before = state()
    for path in SCOPED:
        get_all(client, path, project="anomaly_demo", model="iforest" if path != "/api/cases" else None)
    assert state() == before


# ------------------------------------------------------------------ review: completeness and counts


@pytest.fixture
def cut(client: TestClient, world: World) -> Iterator[TestClient]:
    app = client.app
    full = app.state.read_models  # type: ignore[attr-defined]
    cut_rm = ReadModels(world.paths, scan_limit=2)
    # the same dashboard as the full read models (the synthetic rows), with the cut scan
    cut_rm.dashboard = full.dashboard
    app.state.read_models = cut_rm  # type: ignore[attr-defined]
    try:
        yield client
    finally:
        app.state.read_models = full  # type: ignore[attr-defined]


def every_number(answer: Any) -> list[dict[str, Any]]:
    """Every `Measure` of an answer that counts something about a list: the totals, the counts per status,
    the active-operations total."""
    found: list[dict[str, Any]] = []
    for key in ("total", "operations_active_total"):
        if isinstance(answer.get(key), dict):
            found.append(answer[key])
    found += [c["count"] for c in answer.get("status_counts") or []]
    return found


@pytest.mark.parametrize(
    "path",
    [
        "/api/releases",
        "/api/releases/operations",
        "/api/releases/permits",
        "/api/async-jobs",
        "/api/batch-jobs",
        "/api/inference",
        "/api/feedback",
        "/api/drift",
        "/api/review-queue",
        "/api/candidates",
        "/api/cases",
    ],
)
def test_review_a_cut_scan_never_gives_a_wrong_measured_count_under_a_model(
    cut: TestClient, path: str
) -> None:
    answer = get_all(cut, path, project="anomaly_demo", model="iforest")
    numbers = every_number(answer)
    for m in numbers:  # no total, no per-status count, no active count is measured from incomplete digests
        assert m["state"] == "not_measured" and m["value"] is None and m["reason"] == "unavailable", (path, m)
    assert "candidate_scan" in answer["scope"]["unfiltered_sections"], (path, answer["scope"])
    assert answer["scope"]["applied"] == "partial"
    # a project alone needs no digests: its numbers are exact (and nothing is flagged for the scan)
    project_only = get_all(cut, path, project="anomaly_demo")
    if path not in ("/api/candidates", "/api/cases"):  # (these read the cut scan themselves, below)
        assert "candidate_scan" not in project_only["scope"]["unfiltered_sections"], path


def test_review_the_operations_active_total_and_status_counts_are_not_zero_when_unknown(
    cut: TestClient,
) -> None:
    # an active iforest operation and a succeeded iforest job EXIST; a cut scan must not say 0 of them
    rel = fetch(cut, "/api/releases", project="anomaly_demo", model="iforest", limit=100)
    assert rel["operations_active_total"]["state"] == "not_measured"
    assert rel["operations_active_total"]["value"] is None
    jobs = get_all(cut, "/api/async-jobs", project="anomaly_demo", model="iforest")
    assert jobs["status_counts"] is not None
    assert {c["count"]["state"] for c in jobs["status_counts"]} == {"not_measured"}
    assert all(c["count"]["value"] is None for c in jobs["status_counts"])
    # the same answers over the full scan do count them
    full = fetch(cut, "/api/releases", project="anomaly_demo", limit=100)
    assert full["operations_active_total"]["value"] == 1


def test_review_a_job_with_no_candidate_yet_is_kept_under_a_model_and_says_model(
    client: TestClient, world: World
) -> None:
    answer = get_all(client, "/api/async-jobs", project="anomaly_demo", model="iforest")
    by_status = {i["status"]: i for i in items_of(answer)}
    assert set(by_status) == {"succeeded", "queued"}, "the queued job (no candidate yet) was dropped"
    assert by_status["succeeded"]["candidate"] == models_of(world, "anomaly_demo")["iforest"]
    assert by_status["queued"]["candidate"] is None
    assert answer["scope"]["applied"] == "partial" and answer["scope"]["unfiltered_sections"] == ["model"]
    # the other model gets the succeeded job of its own and the same unattributed one; never the iforest job
    base = get_all(client, "/api/async-jobs", project="anomaly_demo", model="robust-distance")
    assert {i["status"] for i in items_of(base)} == {"succeeded", "queued"}
    assert {i["candidate"] for i in items_of(base)} == {
        models_of(world, "anomaly_demo")["robust-distance"],
        None,
    }
    # a project with no job without a candidate says nothing about the model
    fraud = get_all(client, "/api/async-jobs", project="fraud_demo", model="hgb-weighted")
    assert fraud["scope"]["applied"] == "filtered" and fraud["scope"]["unfiltered_sections"] == []
    # without a model the queued job is simply there
    assert {i["status"] for i in items_of(get_all(client, "/api/async-jobs", project="anomaly_demo"))} == {
        "succeeded",
        "queued",
    }


def test_review_the_candidate_columns_of_the_other_tables_are_not_null(tmp_path: Path) -> None:
    """Operations, permits and batch jobs always name a candidate, so no row of them is lost under a model;
    if a migration made one NULL this fails (and `sql_where(nullable=True)` must be used for it)."""
    import sqlite3

    from mlops_factory.serving.jobs import JobLimits, JobStore

    paths = FactoryPaths(tmp_path / "p")
    paths.root.mkdir()
    (paths.root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    conn = connect(paths.control_db)
    migrate(conn)
    notnull = {
        table: next(r[3] for r in conn.execute(f"PRAGMA table_info({table})") if r[1] == "candidate")
        for table in ("release_operations", "release_permits", "batch_jobs")
    }
    conn.close()
    assert notnull == {"release_operations": 1, "release_permits": 1, "batch_jobs": 1}
    store = JobStore.open(paths, limits=JobLimits(max_active_jobs=2, max_active_per_owner=2))
    db = sqlite3.connect(paths.factory / "inference-jobs" / "jobs.sqlite")
    nullable = next(r[3] for r in db.execute("PRAGMA table_info(inference_jobs)") if r[1] == "candidate")
    db.close()
    assert nullable == 0, (
        "inference_jobs.candidate is NULL until a job finishes: the filter must keep those rows"
    )
    assert store is not None


def test_review_scanned_and_truncated_are_about_the_selection_not_the_store(
    client: TestClient, world: World
) -> None:
    whole = fetch(client, "/api/candidates", limit=100)
    assert whole["scanned"]["value"] == 5 and whole["total"]["value"] == 5
    for path in ("/api/candidates", "/api/cases"):
        project = get_all(client, path, project="anomaly_demo")
        assert project["scanned"]["value"] == 2, (path, "the store's 5 is shown for two anomaly documents")
        assert project["truncated"] is False and project["scope"]["applied"] == "filtered"
        model = get_all(client, path, project="anomaly_demo", model="iforest")
        assert model["scanned"]["value"] == 1, path
        other = get_all(client, path, project="fraud_demo")
        assert other["scanned"]["value"] == 2, path
    assert get_all(client, "/api/cases")["scanned"]["value"] == 5  # without a project: what it was


def test_review_a_cut_scan_says_the_selection_may_be_incomplete(cut: TestClient) -> None:
    for path in ("/api/candidates", "/api/cases"):
        answer = get_all(cut, path, project="anomaly_demo")
        assert answer["truncated"] is True and "candidate_scan" in answer["scope"]["unfiltered_sections"], (
            path
        )
        assert answer["scanned"]["value"] <= 2
    cases = get_all(cut, "/api/cases", project="anomaly_demo", model="iforest")
    (item,) = cases["items"]
    assert (
        item["newest_candidate"]["state"] == "not_measured"
        and item["candidate_count"]["state"] == "not_measured"
    )


def test_review_candidate_documents_that_name_no_case_are_kept_and_named(tmp_path: Path) -> None:
    """A candidate whose bytes do not match its digest is listed with every value refused. Under a project
    it is kept (it names no project) and `unattributed_candidates` names it: never dropped silently."""
    from mlops_factory.console.readmodels import api
    from mlops_factory.console.readmodels.models import CaseFilterQuery
    from mlops_factory.testing.kits.feedback import bare_project

    paths = bare_project(tmp_path)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    good = put_candidate(paths, "anomaly_demo", "iforest", 1)
    other = put_candidate(paths, "fraud_demo", "xgboost", 2)
    forged = put_candidate(paths, "anomaly_demo", "iforest", 3)
    target = paths.lineage / "docs" / "candidate-v1" / f"{forged.removeprefix('sha256:')}.json"
    target.write_bytes(target.read_bytes() + b" ")  # the bytes no longer hash to the digest
    rm = ReadModels(paths)
    whole = api.candidates(rm, CaseFilterQuery(limit=100))
    assert whole.total.value == 3 and whole.scope.applied == "none"
    for query in (
        CaseFilterQuery(limit=100, project="anomaly_demo"),
        CaseFilterQuery(limit=100, project="anomaly_demo", model="iforest"),
    ):
        answer = api.candidates(rm, query)
        digests = [i.candidate for i in answer.items]
        assert good in digests and forged in digests and other not in digests
        assert answer.total.value == 2 and answer.scanned.value == 2
        assert answer.scope.applied == "partial" and answer.scope.unfiltered_sections == [
            "unattributed_candidates"
        ]
        integrity = {i.candidate: i.integrity for i in answer.items}
        assert integrity[forged] != "verified" and integrity[good] == "verified"
    # the other project does not get the unattributed document unnamed either
    fraud = api.candidates(rm, CaseFilterQuery(limit=100, project="fraud_demo"))
    assert fraud.scope.unfiltered_sections == ["unattributed_candidates"] and forged in [
        i.candidate for i in fraud.items
    ]


def test_review_the_header_of_a_dashboard_answer_is_the_whole_reads_not_the_projects(
    client: TestClient,
) -> None:
    for path in ("/api/inference", "/api/drift", "/api/releases"):
        plain, asked = get_all(client, path), get_all(client, path, project="anomaly_demo")
        for key in ("problems", "replay_project"):
            assert asked[key] == plain[key], (path, key)
        assert asked["ledger"]["present"] == plain["ledger"]["present"]


# --------------------------------------------------------------- review: the current candidate of a model


def current_candidate_of(client: TestClient, model: str) -> dict[str, Any]:
    (item,) = fetch(client, "/api/cases", project="anomaly_demo", model=model)["items"]
    return item["current_candidate"]  # type: ignore[no-any-return]


@pytest.fixture
def release_naming(client: TestClient, world: World) -> Iterator[Callable[[str | None], None]]:
    """Replace the `current` anomaly release row of the dashboard by one naming a given candidate."""
    from mlops_factory.obs.dashboard.model import Row

    rm = client.app.state.read_models  # type: ignore[attr-defined]
    original = rm.dashboard._builder

    def name(candidate: str | None) -> None:
        def builder(p: FactoryPaths) -> Dashboard:
            dash = original(p)
            dash.rows = [
                Row(
                    r.section,
                    tuple((k, candidate if k == "candidate" else v) for k, v in r.labels),
                    r.values,
                    r.provenance,
                )
                if r.section == "releases"
                and r.label("case") == "anomaly_demo"
                and r.label("current") == "yes"
                else r
                for r in dash.rows
            ]
            return dash

        rm.dashboard._builder = builder
        rm.dashboard._value = None  # the cache keeps the previous build: drop it
        rm.dashboard._at = None

    try:
        yield name
    finally:
        rm.dashboard._builder = original
        rm.dashboard._value = None
        rm.dashboard._at = None


def test_review_the_current_candidate_claims_another_model_only_when_it_is_proven(
    client: TestClient, world: World, release_naming: Callable[[str | None], None]
) -> None:
    models = models_of(world, "anomaly_demo")
    # the newest release names the other model's verified candidate: proven
    release_naming(models["robust-distance"])
    got = current_candidate_of(client, "iforest")
    assert (
        got["state"] == "not_measured"
        and got["note"] == "the newest release serves another model of this case"
    )
    # the newest release names no candidate: not "another model"
    release_naming(None)
    got = current_candidate_of(client, "iforest")
    assert got["state"] == "not_measured" and got["reason"] == "not_recorded"
    assert got["note"] == "the record names none"
    # the newest release names a digest that is in no store: not "another model"
    release_naming("sha256:" + "9" * 64)
    got = current_candidate_of(client, "iforest")
    assert got["reason"] == "unavailable" and got["note"] == "candidate not in the lineage store"
    # the newest release names the model's own candidate: shown
    release_naming(models["iforest"])
    assert current_candidate_of(client, "iforest")["value"] == models["iforest"]


def test_review_the_current_candidate_is_not_judged_by_a_cut_scan(
    cut: TestClient, world: World, release_naming: Callable[[str | None], None]
) -> None:
    # the cut scan did not read the iforest candidate, yet the release names it: it is found by its digest
    release_naming(models_of(world, "anomaly_demo")["iforest"])
    got = current_candidate_of(cut, "iforest")
    assert got["state"] == "measured" and got["value"] == models_of(world, "anomaly_demo")["iforest"]


def test_review_a_forged_candidate_in_the_release_is_not_another_model(
    client: TestClient, world: World, release_naming: Callable[[str | None], None]
) -> None:
    digest = put_candidate(world.paths, "anomaly_demo", "iforest", 28)
    target = world.paths.lineage / "docs" / "candidate-v1" / f"{digest.removeprefix('sha256:')}.json"
    target.write_bytes(target.read_bytes() + b" ")
    release_naming(digest)
    got = current_candidate_of(client, "robust-distance")
    assert got["reason"] == "unavailable"
    assert got["note"] == "the document is listed by its digest only: no field of it is shown"
    target.unlink()


# --------------------------------------------------------------- review: the real shape of a drift row


def real_drift_report(case: str, release_id: str | None, candidate: str, hour: int) -> Any:
    from mlops_factory.monitoring.drift.report import SIGNAL_KINDS, DriftReport, SignalResult, WindowRef

    signals = [
        SignalResult(
            kind=k,
            verdict="ok" if k in ("quality", "operational") else "no_drift",
            n_current=40,
            reasons=["y14"],
        )
        for k in SIGNAL_KINDS
    ]
    end = datetime(2026, 11, 20, hour, 0, tzinfo=UTC)
    return DriftReport(
        schema_version="factory.drift/v1",
        case=case,
        candidate=candidate,
        release_id=release_id,
        monitoring_config="sha256:" + "1" * 64,
        config_version=1,
        config_status="default",
        baseline="sha256:" + "2" * 64,
        baseline_split="dev",
        baseline_mode="global",
        window=WindowRef(
            source="online",
            digest="sha256:" + "4" * 64,
            rows=40,
            start=end - timedelta(hours=1),
            end=end,
            split="serving",
        ),
        signals=signals,
        verdict="no_drift",
        quality="ok",
        diagnoses=["continue_monitoring"],
        simulated=False,
        created_at=end,
    )


@pytest.fixture(scope="module")
def real_drift(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[TestClient, World, str]]:
    """A world whose drift rows are the real collector's, from reports written through `store_report`: one
    anomaly report that names its release (so its row's `target` is the release id) and one that names none
    (its row's `target` is the candidate's digest)."""
    from mlops_factory.monitoring.drift.report import store_report

    w = make_world(tmp_path_factory.mktemp("y14-drift"))
    release = "rel-" + "7" * 64
    store_report(w.paths, real_drift_report("anomaly_demo", release, w.cand[("anomaly_demo", "iforest")], 8))
    store_report(
        w.paths, real_drift_report("anomaly_demo", None, w.cand[("anomaly_demo", "robust-distance")], 9)
    )
    store_report(
        w.paths,
        real_drift_report("fraud_demo", "rel-" + "8" * 64, w.cand[("fraud_demo", "hgb-weighted")], 10),
    )
    app = create_app(w.paths.root, port=PORT)
    try:
        with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
            yield c, w, release
    finally:
        app.state.console.close()


def test_review_the_collectors_target_rule_is_the_one_the_fixture_mirrors() -> None:
    source = (Path(__file__).resolve().parents[2] / "src/mlops_factory/obs/dashboard/collect.py").read_text(
        "utf-8"
    )
    assert 'target = report.release_id or report.candidate or "unattributed"' in source
    assert "target=target," in source  # and it is the row's `target` label


def test_review_the_model_filter_on_the_real_drift_rows(real_drift: tuple[TestClient, World, str]) -> None:
    client_, w, _release = real_drift
    plain = get_all(client_, "/api/drift")
    assert plain["total"]["value"] == 3
    project = get_all(client_, "/api/drift", project="anomaly_demo")
    assert project["total"]["value"] == 2 and project["scope"]["applied"] == "filtered"
    # a row named by a release id cannot be attributed to a model: kept at the project level, `model` flagged;
    # a row named by a candidate digest follows the model
    iforest = get_all(client_, "/api/drift", project="anomaly_demo", model="iforest")
    assert iforest["total"]["value"] == 1, (
        "the release-named row is kept; the other model's digest row is not"
    )
    assert iforest["scope"]["applied"] == "partial" and iforest["scope"]["unfiltered_sections"] == ["model"]
    base = get_all(client_, "/api/drift", project="anomaly_demo", model="robust-distance")
    assert base["total"]["value"] == 2  # the release-named row (kept, flagged) and its own digest row
    assert base["scope"]["unfiltered_sections"] == ["model"]
    rows = {r["dimensions"]["target"] for r in items_of(base)}
    assert marker(w.cand[("anomaly_demo", "robust-distance")]) in rows
