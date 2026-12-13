"""Y36-S1 and Y36-S2: the Inference supplement (design 17 section 8.6): `/api/inference/by-candidate`,
`/by-release`, `/by-backend`, `/job-summary` and `/explanations`, and what the screen shows of them.

S1: the inference aggregates are broken down by candidate, release and backend, with the number of successful
responses beside them; the batch and asynchronous job results are counts and states only; no response type has a
field of one request.

S2: a series with no data is not drawn and says there is no data; the explanation state is shown.

The expected values do not come from the code under test:

* the attempts are written by the real writer (`serving.records.PredictionStore`), the explanation log by
  `serving.explain.ExplanationLog`, the asynchronous jobs by `serving.jobs.JobStore`;
* the counts, rates and percentiles of live and simulated traffic are compared with the dashboard's own rows
  (`obs.dashboard.collect.build`) and with the values this file wrote;
* the closed words are compared with their owners (the event contract, the job states of the schemas, the
  record schema and the store paths of the writers);
* what the screen draws is checked by the view's Vitest file, run here and asserted by test name.
"""

# ruff: noqa: E501  (the long lines are fixtures and expected values quoted as they are)

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

import pytest
from fastapi.testclient import TestClient

from mlops_factory.canonical import canonical_bytes
from mlops_factory.console.app import create_app
from mlops_factory.console.readmodels import inference as inf
from mlops_factory.console.readmodels import inference_models as im
from mlops_factory.console.readmodels import inference_reads as reads
from mlops_factory.console.readmodels import vocab
from mlops_factory.console.readmodels.dashboard import ReadModels
from mlops_factory.console.readmodels.models import PageQuery
from mlops_factory.console.readmodels.scope import ROUTE_CLASSES
from mlops_factory.console.webcheck import offline_env
from mlops_factory.contracts.manifests import PredictionEvent
from mlops_factory.control.db import connect, migrate, write_tx
from mlops_factory.control.ledger import Ledger
from mlops_factory.explain.contracts import MethodRef
from mlops_factory.interfaces.predictor import PredictorInfo
from mlops_factory.obs.dashboard.collect import build
from mlops_factory.paths import FactoryPaths
from mlops_factory.serving import explain as serving_explain
from mlops_factory.serving import jobs as serving_jobs
from mlops_factory.serving.app import InferenceOutcome
from mlops_factory.serving.records import PredictionStore, ReleaseRef

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "mlops_factory"
CONSOLE = ROOT / "console"
PORT = 8357
BASE = f"http://127.0.0.1:{PORT}"
D = "sha256:" + "ab" * 32
ROUTES = (
    "/api/inference/by-candidate",
    "/api/inference/by-release",
    "/api/inference/by-backend",
    "/api/inference/job-summary",
    "/api/inference/explanations",
)
# values that only exist inside single requests: none may appear in any answer
CANARY = {
    "output": "CANARY-output-91",
    "input": "CANARY-input-72",
    "key": "ik-canarykey000001",
    "request": "req-canary-000001",
    "body": "CANARY-response-body-55",
    "owner": "canary-owner-33",
    "unit": "CANARY-unit-word-17",
}


# ----------------------------------------------------------------------------- the project and its writers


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


def put_document(paths: FactoryPaths, kind: str, doc: dict[str, Any]) -> str:
    data = canonical_bytes(doc)
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    target = paths.lineage / "docs" / kind / f"{digest.removeprefix('sha256:')}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return digest


def candidate(
    paths: FactoryPaths, case: str, model: str, *, backend: str | None = None, v2: bool = False, **over: Any
) -> str:
    """A frozen candidate document: `candidate.v1` records no backend, `candidate.v2` records one."""
    doc: dict[str, Any] = {
        "schema_version": "factory.candidate/v2" if v2 or backend else "factory.candidate/v1",
        "case": case,
        "model_id": model,
        "created_at": "2026-11-20T09:00:00Z",
        "salt": over.pop("salt", 0),
    }
    if backend is not None:
        doc["inference_backend"] = {"kind": backend, "library": backend, "version": "1", "format": "ubjson"}
    doc.update(over)
    return put_document(paths, "candidate-v2" if v2 or backend else "candidate-v1", doc)


def explanation_report(paths: FactoryPaths, digest: str, status: str, n: int = 0) -> None:
    put_document(paths, "explanation.report-v1", {"candidate": digest, "status": status, "n": n})


def release_name(digit: str) -> str:
    return "rel-" + digit * 64


class Serving:
    """The real prediction record writer of one release, writing attempts of known outcomes."""

    def __init__(self, paths: FactoryPaths, case: str, digest: str, release: str) -> None:
        info = PredictorInfo(
            case=case,
            candidate=digest,
            model_id="iforest",
            model_version=1,
            input_schema=D,
            output_schema=D,
            preprocess_version="1",
        )
        ref = ReleaseRef.single(info, artifact_digest=D)
        ref = ReleaseRef(**{**{f: getattr(ref, f) for f in ref.__dataclass_fields__}, "release_id": release})
        self.digest = digest
        self.store = PredictionStore.open(paths.control_db, ref)

    def attempt(self, key: str, outcome: str, latency: float = 1.0, records: int = 1) -> str:
        """One answered attempt: `ok`, `timeout`, `error` (a predictor failure) or `rejected`. Returns its id."""
        res = self.store.reserve(
            key, CANARY["request"], [{"text": CANARY["input"], "n": i} for i in range(records)], wait_s=0
        )
        try:
            if outcome == "ok":
                predictions = [{"score": 0.5, "note": CANARY["output"]} for _ in range(records)]
                self.store.record(
                    InferenceOutcome(
                        request_id=CANARY["request"],
                        candidate=self.digest,
                        model_version=1,
                        input_digest=res.input_digest,
                        n_records=records,
                        predictions=predictions,
                        latency_ms=latency,
                        reservation=res,
                        response_body=json.dumps(
                            {"predictions": predictions, "body": CANARY["body"]}
                        ).encode(),
                    )
                )
            else:
                status = "rejected" if outcome == "rejected" else "error"
                error = {"timeout": "timeout", "error": "inference_failed", "rejected": "invalid_input"}[
                    outcome
                ]
                assert self.store.fail(res, status=status, error=error, latency_ms=latency)  # type: ignore[arg-type]
        finally:
            self.store.done(res)
        return str(res.prediction_id)

    def close(self) -> None:
        self.store.close()


@contextmanager
def serving(paths: FactoryPaths, case: str, digest: str, release: str) -> Iterator[Serving]:
    writer = Serving(paths, case, digest, release)
    try:
        yield writer
    finally:
        writer.close()


def sql(path: Path, statement: str, *args: Any, checks: bool = True) -> None:
    conn = sqlite3.connect(path, isolation_level=None)
    try:
        if not checks:
            conn.execute("PRAGMA ignore_check_constraints=ON")
        conn.execute(statement, args)
    finally:
        conn.close()


def route_record(paths: FactoryPaths, case: str, key: str) -> None:
    sql(
        paths.control_db,
        "INSERT INTO route_requests(case_id, epoch, at, generation, release_id, upstream, idempotency_key,"
        " client_key, reserved, replayed, status, latency_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        case,
        1.0,
        "2026-11-20T00:00:00Z",
        0,
        release_name("1"),
        "http://127.0.0.1:8101",
        key,
        1,
        1,
        0,
        200,
        1.0,
    )


def raw_event(
    paths: FactoryPaths, key: str, document: object, *, status: object = "ok", index: object = 0
) -> None:
    """A stored event written as it is (no writer would write most of these)."""
    sql(
        paths.control_db,
        "INSERT INTO prediction_events(prediction_id, idempotency_key, attempt, record_index, status, event_json,"
        " recorded_at) VALUES (?,?,?,?,?,?,?)",
        f"pa-raw-{key}",
        key,
        1,
        index,
        status,
        document,
        "2026-11-20T00:00:00Z",
        checks=False,
    )


def event_doc(digest: str, release: str, **over: Any) -> str:
    doc: dict[str, Any] = {
        "case": "anomaly_demo",
        "release_id": release,
        "candidate": digest,
        "latency_ms": 4.0,
        "output": {},
    }
    doc.update(over)
    return json.dumps(doc)


def put_batch(
    paths: FactoryPaths, key: str, case: str, digest: str, state: str, *, rows: Any = 100, failed: Any = None
) -> None:
    manifest = D if state == "completed" else None
    sql(
        paths.control_db,
        "INSERT INTO batch_jobs(job_key, case_id, candidate, release_id, bundle, input_digest, key_json, n_rows,"
        " chunk_rows, n_chunks, row_ids_digest, state, failed_rows, manifest_digest, created_at, updated_at)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        "bj-" + key * 64,
        case,
        digest,
        release_name("1"),
        "bundle",
        D,
        "{}",
        rows,
        50,
        2,
        D,
        state,
        failed,
        manifest,
        "2026-11-20T00:00:00Z",
        "2026-11-20T00:00:00Z",
        checks=False,
    )


def job_store(paths: FactoryPaths) -> serving_jobs.JobStore:
    return serving_jobs.JobStore.open(
        paths, limits=serving_jobs.JobLimits(max_active_jobs=50, max_active_per_owner=50)
    )


def async_job(
    store: serving_jobs.JobStore, case: str, n: int, state: str, digest: str | None, records: int = 1
) -> str:
    created = store.create(
        owner=CANARY["owner"],
        case=case,
        records=[{"text": CANARY["input"]}] * records,
        client_key=f"k-{case}-{n}",
    )
    job = created.record.job_id
    if state == "queued":
        return job
    store.claim_run(job)
    if state == "succeeded":
        assert digest is not None
        store.finish_success(
            job, b'{"predictions": []}', release_id=release_name("a"), candidate=digest, model_version=1
        )
    elif state == "failed":
        store.finish_failure(job, "invalid_input", 422)
    return job


def explanation_record(digest: str, case: str, n: int, *, truncated: bool = False, minute: int = 0) -> Any:
    inputs = [
        serving_explain.ExplainedInput(
            index=i,
            input_digest="hmac-sha256:" + "0" * 16 + ":" + "e" * 64,
            method=MethodRef(name="shapley", version="1"),
            prediction=0.123456789,
            reference_prediction=0.5,
            threshold=None,
            contributions=[0.987654321],
            ablations=[None],
            completeness_residual=0.0,
            evaluations=1,
            max_evaluations=10,
            truncated=truncated,
        )
        for i in range(n)
    ]
    return serving_explain.OnlineExplanationRecord(
        schema_version="factory.explanation.online/v1",
        explanation_id="ex-canary-1",
        recorded_at=datetime(2026, 11, 20, 1, minute, tzinfo=UTC),
        candidate=digest,
        case=case,
        model_id="iforest",
        model_version=1,
        explainer=D,
        unit_set=CANARY["unit"],
        units=D,
        seed=7,
        max_records=10,
        max_evaluations=10,
        timeout_s=5.0,
        predict_calls=1,
        evaluations=n,
        latency_ms=17.25,
        truncated=truncated,
        inputs=inputs,
    )


def log_explanation(paths: FactoryPaths, record: Any) -> Path:
    return serving_explain.ExplanationLog(serving_explain.explanations_dir(paths), None).append(record)  # type: ignore[arg-type]


def ask(paths: FactoryPaths, build_answer: Any, rm: ReadModels | None = None, **query: Any) -> dict[str, Any]:
    answer: dict[str, Any] = build_answer(rm or ReadModels(paths), PageQuery(**query)).model_dump(mode="json")
    return answer


def groups(
    paths: FactoryPaths, by: str = "candidate", rm: ReadModels | None = None, **query: Any
) -> dict[str, Any]:
    return ask(
        paths,
        {"candidate": inf.by_candidate, "release": inf.by_release, "backend": inf.by_backend}[by],
        rm,
        **query,
    )


def jobs(paths: FactoryPaths, **query: Any) -> dict[str, Any]:
    return ask(paths, inf.job_summary, **query)


def explained(paths: FactoryPaths, rm: ReadModels | None = None, **query: Any) -> dict[str, Any]:
    return ask(paths, inf.explanations, rm, **query)


def v(measure: dict[str, Any]) -> Any:
    """A measure as (state, value): the reason stands in for a value that is not measured."""
    return measure["value"] if measure["state"] == "measured" else (measure["state"], measure["reason"])


def snapshot(root: Path) -> dict[str, tuple[int, int, int, str]]:
    """Every file below `root`: size, modification and change time, content."""
    out: dict[str, tuple[int, int, int, str]] = {}
    for path in sorted(root.rglob("*")):
        st = path.lstat()
        content = (
            hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() and not path.is_symlink() else ""
        )
        out[str(path.relative_to(root))] = (
            (st.st_size, st.st_mtime_ns, st.st_ctime_ns, content) if path.is_file() else (0, 0, 0, "")
        )
    return out


def rank(values: list[float], q: float) -> float:
    """Nearest rank: the value at rank ceil(q*n), computed here independently."""
    ordered = sorted(values)
    return ordered[math.ceil(round(q * len(ordered), 9)) - 1]


# ----------------------------------------------------------------------------- the traffic of the S1 tests

LATENCIES_A = [float(n) for n in range(1, 24)]  # 23 successful responses of candidate A on release 1
LATENCIES_A2 = [100.0, 200.0]  # candidate A on release 2
LATENCIES_B = [7.0, 9.0, 11.0]  # candidate B (xgboost) on release 3
LATENCIES_C = [50.0]  # candidate C (xgboost too) on release 4


@pytest.fixture(scope="module")
def traffic(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    paths = make_project(tmp_path_factory.mktemp("y36").resolve() / "proj")
    a = candidate(paths, "anomaly_demo", "iforest")
    b = candidate(paths, "anomaly_demo", "robust-distance", backend="xgboost")
    c = candidate(paths, "fraud_demo", "xgboost", backend="xgboost")
    c2 = candidate(paths, "anomaly_demo", "iforest", backend="xgboost", salt=2)
    plan = [
        (
            a,
            "anomaly_demo",
            "1",
            [("ok", x) for x in LATENCIES_A]
            + [("timeout", 900.0), ("timeout", 901.0), ("error", 3.0), ("rejected", 0.5)],
        ),
        (a, "anomaly_demo", "2", [("ok", x) for x in LATENCIES_A2]),
        (b, "anomaly_demo", "3", [("ok", x) for x in LATENCIES_B] + [("error", 1.0)]),
        (c2, "anomaly_demo", "5", [("ok", x) for x in LATENCIES_C]),
        (c, "fraud_demo", "4", [("ok", 5.0), ("rejected", 1.0)]),
    ]
    n = 0
    for digest, case, release, attempts in plan:
        with serving(paths, case, digest, release_name(release)) as writer:
            for outcome, latency in attempts:
                n += 1
                key = CANARY["key"] if n == 1 else f"live-{n}"
                writer.attempt(key, outcome, latency, records=3 if n == 2 else 1)
    # release 1 has a release record (it has a detail screen), the others none
    with Ledger(paths.control_db) as led, write_tx(led.conn):
        led._append_event(
            "release", "anomaly_demo", "release_recorded", "t", to_state=release_name("1"), detail={}
        )
    return {"paths": paths, "a": a, "b": b, "c": c, "c2": c2}


def by_key(answer: dict[str, Any], *keys: str) -> dict[tuple[Any, ...], dict[str, Any]]:
    return {tuple(i[k] for k in keys): i for i in answer["items"]}


# ----------------------------------------------------------------------------- S1: the breakdown


def test_s1_by_candidate_counts_the_attempts_errors_and_successful_responses_of_each(
    traffic: dict[str, Any],
) -> None:
    answer = groups(traffic["paths"])
    assert (answer["by"], answer["store"], answer["complete"]) == ("candidate", "present", True)
    assert (
        v(answer["total"]) == 4
        and v(answer["unassigned_attempts"]) == 0
        and v(answer["grouped_attempts"]) == 36
    )
    items = by_key(answer, "case", "candidate")
    a = items["anomaly_demo", traffic["a"]]
    # 23 + 2 successful responses, 2 timeouts, 1 predictor error, 1 refused input: a request of 3 records is 1 attempt
    assert [v(a[k]) for k in ("attempts", "ok_responses", "inference_errors", "timeouts", "rejected")] == [
        29,
        25,
        1,
        2,
        1,
    ]
    assert v(a["error_rate"]) == pytest.approx(3 / 29) and a["error_rate"]["n"] == 29
    assert v(a["served_releases"]) == 2 and v(a["served_candidates"]) == 1
    assert a["provenance"] == "live" and a["candidate_document"] == "verified" and a["complete"] is True
    b = items["anomaly_demo", traffic["b"]]
    assert [v(b[k]) for k in ("attempts", "ok_responses", "inference_errors", "timeouts", "rejected")] == [
        4,
        3,
        1,
        0,
        0,
    ]
    # a measured 0 of a group that was read completely is a 0
    assert b["timeouts"]["state"] == "measured"
    assert v(items["fraud_demo", traffic["c"]]["rejected"]) == 1


def test_s1_latency_is_the_nearest_rank_of_successful_responses_only(traffic: dict[str, Any]) -> None:
    items = by_key(groups(traffic["paths"], "release"), "release_id")
    one = items[(release_name("1"),)]
    # the timeouts (900 ms), the error and the refusal are not in the latency
    assert (v(one["latency_p50"]), v(one["latency_p95"])) == (rank(LATENCIES_A, 0.5), rank(LATENCIES_A, 0.95))
    assert (v(one["latency_p50"]), v(one["latency_p95"])) == (12.0, 22.0)
    assert (
        one["latency_p95"]["n"] == 23 == v(one["ok_responses"])
        and one["latency_p95"]["note"] == "nearest-rank"
    )
    three = items[(release_name("3"),)]
    assert (v(three["latency_p50"]), v(three["latency_p95"])) == (9.0, 11.0)
    assert three["latency_p95"]["note"] == "nearest-rank p95 is the maximum (fewer than 20 observations)"


@pytest.mark.parametrize("n", [1, 2, 19, 20, 21, 40, 41, 100])
def test_s1_the_rank_rule_is_the_one_the_dashboards_database_uses(n: int) -> None:
    import duckdb

    values = [float((i * 37) % 101) for i in range(n)]
    for q in (0.5, 0.95):
        expected = duckdb.execute("SELECT quantile_disc(x, ?) FROM unnest(?) t(x)", [q, values]).fetchone()
        assert expected is not None and inf.nearest_rank(sorted(values), q) == expected[0]


def test_s1_by_release_names_the_release_its_candidate_and_whether_it_has_a_screen(
    traffic: dict[str, Any],
) -> None:
    answer = groups(traffic["paths"], "release")
    items = by_key(answer, "release_id")
    assert v(answer["total"]) == 5
    assert items[(release_name("1"),)]["release_page"] == "recorded"
    assert items[(release_name("2"),)]["release_page"] == "not_recorded"
    assert items[(release_name("2"),)]["candidate"] == traffic["a"]
    assert v(items[(release_name("2"),)]["attempts"]) == 2


def test_s1_by_backend_groups_candidates_by_what_their_documents_record(traffic: dict[str, Any]) -> None:
    answer = groups(traffic["paths"], "backend")
    items = {(i["case"], i["backend"]["value"]): i for i in answer["items"]}
    assert set(items) == {("anomaly_demo", "legacy"), ("anomaly_demo", "xgboost"), ("fraud_demo", "xgboost")}
    assert all(i["candidate"] is None and i["release_id"] is None for i in answer["items"])
    xgb = items["anomaly_demo", "xgboost"]
    assert (
        v(xgb["served_candidates"]),
        v(xgb["served_releases"]),
        v(xgb["attempts"]),
        v(xgb["ok_responses"]),
    ) == (2, 2, 5, 4)
    # percentiles of the union of both candidates' successful responses (not a mean of two percentiles)
    assert (v(xgb["latency_p50"]), v(xgb["latency_p95"])) == (rank(LATENCIES_B + LATENCIES_C, 0.5), 50.0)
    legacy = items["anomaly_demo", "legacy"]
    assert v(legacy["attempts"]) == 29 and legacy["backend"]["note"].startswith(
        "candidate.v1 records no backend"
    )


def test_s1_the_groups_agree_with_the_dashboards_rows(traffic: dict[str, Any]) -> None:
    """The owner of the counting rules: the same attempts, grouped by case, release, candidate and provenance."""
    dash = build(traffic["paths"])
    expected: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in dash.rows:
        if row.section in ("errors", "latency") and row.label("layer") == "worker":
            key = (str(row.label("case")), str(row.label("release_id")), row.provenance)
            expected.setdefault(key, {}).update({value.metric: value.value for value in row.values})
    answer = groups(traffic["paths"], "release")
    got = {(i["case"], i["release_id"], i["provenance"]): i for i in answer["items"]}
    assert set(got) == set(expected) and len(got) == 5
    for key, item in got.items():
        theirs = expected[key]
        for metric, field in (
            ("attempts", "attempts"),
            ("inference_errors", "inference_errors"),
            ("timeouts", "timeouts"),
            ("rejected", "rejected"),
            ("error_rate", "error_rate"),
            ("inference_latency_p50", "latency_p50"),
            ("inference_latency_p95", "latency_p95"),
        ):
            assert item[field]["value"] == pytest.approx(theirs[metric]), (key, metric)


def test_s1_live_and_simulated_traffic_are_never_in_one_group(paths: FactoryPaths) -> None:
    digest = candidate(paths, "anomaly_demo", "iforest")
    rel = release_name("1")
    with serving(paths, "anomaly_demo", digest, rel) as writer:
        writer.attempt("plain", "ok", 1.0)
        writer.attempt("rp-anomaly-" + "0" * 20, "ok", 2.0)  # a replay key off the router: simulated
        writer.attempt("rp-anomaly-" + "1" * 20, "ok", 3.0)  # a replay key the router recorded: live
        bound = writer.attempt("bound-input", "ok", 4.0, records=2)
        writer.attempt("planned-sim", "ok", 5.0)
        writer.attempt("planned-online", "ok", 6.0)
    route_record(paths, "anomaly_demo", "rp-anomaly-" + "1" * 20)
    sql(
        paths.control_db,
        "INSERT INTO feedback_inputs VALUES (?,?,?,?,?,?,?,?)",
        f"{bound}.1",
        "anomaly_demo",
        "dev",
        "r",
        D,
        D,
        "t",
        "2026-11-20T00:00:00Z",
    )
    for n, (plan, evidence) in enumerate((("p-sim", "simulated"), ("p-online", "online"))):
        sql(
            paths.control_db,
            "INSERT INTO ab_plans VALUES (?,?,?,?,?,?)",
            plan,
            f"x{n}",
            1,
            "anomaly_demo",
            json.dumps({"evidence": evidence}),
            "2026-11-20T00:00:00Z",
        )
    sql(
        paths.control_db,
        "UPDATE prediction_requests SET ab_plan_digest='p-sim' WHERE idempotency_key='planned-sim'",
    )
    sql(
        paths.control_db,
        "UPDATE prediction_requests SET ab_plan_digest='p-online' WHERE idempotency_key='planned-online'",
    )
    items = by_key(groups(paths), "provenance")
    assert {k[0]: v(i["attempts"]) for k, i in items.items()} == {"live": 3, "simulated": 3}
    assert v(items[("simulated",)]["latency_p95"]) == 5.0 and v(items[("live",)]["latency_p95"]) == 6.0
    # the owner says the same
    dash = build(paths)
    theirs = {
        r.provenance: next(x.value for x in r.values if x.metric == "attempts")
        for r in dash.rows
        if r.section == "errors" and r.label("layer") == "worker"
    }
    assert theirs == {"live": 3, "simulated": 3}
    # a replay copy: everything is simulated
    marker = paths.factory / "replays" / "replay-project.json"
    marker.parent.mkdir()
    marker.write_text("{}", encoding="utf-8")
    only = groups(paths)["items"]
    assert [(i["provenance"], v(i["attempts"])) for i in only] == [("simulated", 6)]
    # a marker that cannot be judged: no record is known to be live or simulated
    marker.unlink()
    marker.symlink_to(paths.root / "pyproject.toml")
    answer = groups(paths)
    assert (answer["store"], answer["problem"], answer["items"]) == ("unreadable", "replay_marker", None)
    assert answer["total"]["state"] == "not_measured"


@pytest.mark.parametrize("plan", [None, "not json", json.dumps({"evidence": 3}), json.dumps([1])])
def test_s1_an_attempt_whose_plan_cannot_be_read_is_neither_live_nor_simulated(
    paths: FactoryPaths, plan: str | None
) -> None:
    digest = candidate(paths, "anomaly_demo", "iforest")
    with serving(paths, "anomaly_demo", digest, release_name("1")) as writer:
        writer.attempt("plain", "ok")
        writer.attempt("planned", "timeout")
    if plan is not None:
        sql(
            paths.control_db,
            "INSERT INTO ab_plans VALUES (?,?,?,?,?,?)",
            "p",
            "x",
            1,
            "anomaly_demo",
            plan,
            "2026-11-20T00:00:00Z",
        )
    sql(paths.control_db, "UPDATE prediction_requests SET ab_plan_digest='p' WHERE idempotency_key='planned'")
    answer = groups(paths)
    (item,) = answer["items"]
    assert v(answer["unassigned_attempts"]) == 1 and answer["complete"] is False
    assert item["complete"] is False and item["attempts"]["value"] == 1
    assert (
        item["attempts"]["note"]
        == "at least this many: records that cannot be assigned or used may belong here"
    )
    # a count of 0 beside an attempt that may belong is not established, and no rate or latency is shown
    assert v(item["timeouts"]) == ("not_measured", "unavailable")
    assert v(item["error_rate"]) == ("not_measured", "unavailable") and v(item["latency_p50"]) == (
        "not_measured",
        "unavailable",
    )
    assert answer["total"]["state"] == "not_measured"


DEEP = "[" * 100_000 + "]" * 100_000
BAD_EVENTS: list[tuple[str, object]] = [
    ("not_json", "{nope"),
    ("not_an_object", "[1]"),
    ("nan", '{"case":"fraud_demo","release_id":"r","candidate":"x","latency_ms":NaN}'),
    ("infinity", '{"case":"fraud_demo","latency_ms":Infinity}'),
    ("deep", DEEP),
    ("too_long", json.dumps({"case": "fraud_demo", "pad": "x" * (reads.EVENT_BYTES + 1)})),
    ("not_utf8", b"\xff\xfe{}"),
    ("a_number", 12),
]


@pytest.mark.parametrize(("name", "document"), BAD_EVENTS, ids=[n for n, _ in BAD_EVENTS])
def test_s1_one_event_that_cannot_be_read_refuses_only_what_may_rest_on_it(
    paths: FactoryPaths, name: str, document: object
) -> None:
    digest = candidate(paths, "anomaly_demo", "iforest")
    with serving(paths, "anomaly_demo", digest, release_name("1")) as writer:
        writer.attempt("plain", "ok", 2.0)
    raw_event(paths, "bad", document)
    for by in ("candidate", "release", "backend"):
        answer = groups(paths, by)
        assert answer["store"] == "present", by
        (item,) = answer["items"]
        assert item["attempts"]["value"] == 1 and v(answer["unassigned_attempts"]) == 1, by
        assert item["complete"] is False and answer["complete"] is False
        assert v(item["latency_p95"]) == ("not_measured", "unavailable"), by
        assert v(item["rejected"]) == ("not_measured", "unavailable"), by
    # the request is not known to be of a case: it may belong to every project's selection
    assert v(groups(paths, project="fraud_demo")["unassigned_attempts"]) == 1
    assert v(groups(paths, project="fraud_demo")["total"]) == ("not_measured", "unavailable")


@pytest.mark.parametrize(
    "over",
    [
        {"latency_ms": -1.0},
        {"latency_ms": "4"},
        {"latency_ms": True},
        {"latency_ms": 10**30},
        {"latency_ms": 1e300},
        {"latency_ms": None},
        {"latency_ms": {"a": 1}},
    ],
    ids=["negative", "text", "bool", "huge_int", "huge_float", "none", "object"],
)
def test_s1_a_latency_that_cannot_be_used_withholds_the_latency_and_nothing_else(
    paths: FactoryPaths, over: dict[str, Any]
) -> None:
    digest = candidate(paths, "anomaly_demo", "iforest")
    other = candidate(paths, "anomaly_demo", "iforest", salt=1)
    rel = release_name("1")
    with serving(paths, "anomaly_demo", digest, rel) as writer:
        writer.attempt("plain", "ok", 2.0)
    with serving(paths, "anomaly_demo", other, release_name("2")) as writer:
        writer.attempt("other", "ok", 8.0)
    raw_event(paths, "bad", event_doc(digest, rel, **over))
    items = by_key(groups(paths), "candidate")
    mine, theirs = items[(digest,)], items[(other,)]
    assert (v(mine["attempts"]), v(mine["ok_responses"]), v(mine["rejected"])) == (2, 2, 0)
    assert (
        v(mine["latency_p50"]) == v(mine["latency_p95"]) == ("not_measured", "unavailable")
        and mine["complete"] is False
    )
    assert (v(theirs["latency_p95"]), theirs["complete"]) == (8.0, True)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("candidate", {"a": 1}),
        ("candidate", ["x"]),
        ("candidate", "sha256:short"),
        ("candidate", 4),
        ("release_id", 7),
        ("release_id", "R " * 100),
        ("release_id", None),
        ("case", "bank"),
        ("case", ["anomaly_demo"]),
        ("case", None),
    ],
)
def test_s1_a_name_that_cannot_be_used_leaves_the_attempt_out_of_only_the_groups_that_need_it(
    paths: FactoryPaths, field: str, value: object
) -> None:
    digest = candidate(paths, "anomaly_demo", "iforest")
    rel = release_name("1")
    with serving(paths, "anomaly_demo", digest, rel) as writer:
        writer.attempt("plain", "ok", 2.0)
    raw_event(paths, "bad", event_doc(digest, rel, **{field: value}))
    needs = {
        "candidate": {"candidate", "backend"},
        "release_id": {"release"},
        "case": {"candidate", "release", "backend"},
    }[field]
    for by in ("candidate", "release", "backend"):
        answer = groups(paths, by)
        (item,) = answer["items"]
        if by in needs:
            assert v(answer["unassigned_attempts"]) == 1 and item["complete"] is False, by
        else:
            assert v(answer["unassigned_attempts"]) == 0 and v(item["attempts"]) == 2, by
    if field == "release_id":  # the candidate's group holds it; only the number of releases is a lower bound
        (item,) = groups(paths)["items"]
        assert item["served_releases"]["note"].startswith("at least") and v(item["latency_p95"]) == 4.0
    if field == "candidate":  # a release group does not claim one candidate
        (item,) = groups(paths, "release")["items"]
        assert item["candidate"] is None and item["served_candidates"]["note"].startswith("at least")
        assert v(item["backend"]) == ("not_measured", "unavailable")


def test_s1_a_status_or_an_error_code_that_cannot_be_read_hides_no_worse_count(paths: FactoryPaths) -> None:
    digest = candidate(paths, "anomaly_demo", "iforest")
    rel = release_name("1")
    with serving(paths, "anomaly_demo", digest, rel) as writer:
        writer.attempt("plain", "ok", 2.0)
        writer.attempt("slow", "timeout")
    raw_event(paths, "no-code", event_doc(digest, rel, output={}), status="error")
    (item,) = groups(paths)["items"]
    # the split of errors and timeouts is not known for one: lower bounds, and the 0 of the other errors not shown
    assert item["timeouts"]["value"] == 1 and item["timeouts"]["note"].startswith("at least")
    assert v(item["inference_errors"]) == ("not_measured", "unavailable")
    assert v(item["error_rate"]) == pytest.approx(2 / 3) and v(item["attempts"]) == 3
    raw_event(paths, "odd", event_doc(digest, rel), status="exploded")
    (item,) = groups(paths)["items"]
    assert v(item["attempts"]) == 4 and item["ok_responses"]["note"].startswith("at least")
    assert v(item["error_rate"]) == ("not_measured", "unavailable") and v(item["latency_p50"]) == (
        "not_measured",
        "unavailable",
    )


def test_s1_a_record_index_that_is_no_number_is_counted_as_unassigned(paths: FactoryPaths) -> None:
    digest = candidate(paths, "anomaly_demo", "iforest")
    with serving(paths, "anomaly_demo", digest, release_name("1")) as writer:
        writer.attempt("plain", "ok", 2.0)
    raw_event(paths, "bad", event_doc(digest, release_name("1")), index="zero")
    answer = groups(paths)
    assert v(answer["unassigned_attempts"]) == 1 and answer["complete"] is False


@pytest.mark.parametrize(
    ("setup", "expected"),
    [
        ("missing", ("measured", "legacy")),
        ("v2_xgboost", ("measured", "xgboost")),
        ("v2_none", ("not_measured", "not_recorded")),
        ("v2_invalid", ("refused", "unreadable")),
        ("no_document", ("not_measured", "unavailable")),
        ("unreadable", ("refused", "unreadable")),
        ("mismatch", ("refused", "integrity_mismatch")),
    ],
)
def test_s1_a_backend_that_is_recorded_missing_invalid_or_unreadable_are_different_answers(
    paths: FactoryPaths, setup: str, expected: tuple[str, str]
) -> None:
    if setup == "missing":
        digest = candidate(paths, "anomaly_demo", "iforest")
    elif setup == "v2_xgboost":
        digest = candidate(paths, "anomaly_demo", "iforest", backend="xgboost")
    elif setup == "v2_none":
        digest = candidate(paths, "anomaly_demo", "iforest", v2=True)
    elif setup == "v2_invalid":
        digest = candidate(paths, "anomaly_demo", "iforest", v2=True, inference_backend="xgboost")
    elif setup == "no_document":
        digest = "sha256:" + "5" * 64
        candidate(paths, "anomaly_demo", "iforest")  # the store exists
    else:
        digest = candidate(paths, "anomaly_demo", "iforest")
        document = paths.lineage / "docs" / "candidate-v1" / f"{digest[7:]}.json"
        if setup == "unreadable":
            document.unlink()
            document.symlink_to(paths.root / "pyproject.toml")
        else:
            document.write_text("{}", encoding="utf-8")
    with serving(paths, "anomaly_demo", digest, release_name("1")) as writer:
        writer.attempt("plain", "ok", 2.0)
    for by in ("candidate", "release", "backend"):
        (item,) = groups(paths, by)["items"]
        backend = item["backend"]
        assert (backend["state"], backend["value"] or backend["reason"]) == expected, by
        assert v(item["attempts"]) == 1  # the counts of the records do not rest on the document
    (item,) = groups(paths)["items"]
    assert item["candidate_document"] == {
        "no_document": "not_found",
        "unreadable": "unreadable",
        "mismatch": "digest_mismatch",
    }.get(setup, "verified")


def test_s1_an_attempt_whose_request_key_cannot_be_read_is_neither_live_nor_simulated(
    paths: FactoryPaths,
) -> None:
    digest = candidate(paths, "anomaly_demo", "iforest")
    with serving(paths, "anomaly_demo", digest, release_name("1")) as writer:
        writer.attempt("plain", "ok", 2.0)
    sql(
        paths.control_db,
        "INSERT INTO prediction_events(prediction_id, idempotency_key, attempt, record_index, status, event_json,"
        " recorded_at) VALUES (?,?,?,?,?,?,?)",
        "pa-odd",
        b"\xff\x00",
        1,
        0,
        "ok",
        event_doc(digest, release_name("1")),
        "2026-11-20T00:00:00Z",
    )
    answer = groups(paths)
    (item,) = answer["items"]
    assert item["provenance"] == "live" and item["attempts"]["value"] == 1 and item["complete"] is False
    assert v(answer["unassigned_attempts"]) == 1


def test_s1_too_many_kinds_of_unassigned_attempts_make_every_group_a_lower_bound(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    digest = candidate(paths, "anomaly_demo", "iforest")
    with serving(paths, "anomaly_demo", digest, release_name("1")) as writer:
        writer.attempt("plain", "ok", 2.0)
    # an attempt of another case with no release: it cannot belong to the anomaly group
    raw_event(paths, "other", event_doc(digest, "R R", case="fraud_demo"))
    (item,) = groups(paths, "release")["items"]
    assert item["complete"] is True and v(item["attempts"]) == 1
    monkeypatch.setattr(inf, "UNASSIGNED_KINDS", 0)
    (item,) = groups(paths, "release")["items"]
    assert item["complete"] is False and item["attempts"]["note"].startswith("at least")


def test_s1_a_candidate_that_cannot_be_shown_refuses_only_itself(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = candidate(paths, "anomaly_demo", "iforest", backend="xgboost")
    b = candidate(paths, "anomaly_demo", "robust-distance", backend="onnxruntime")
    for n, digest in enumerate((a, b)):
        with serving(paths, "anomaly_demo", digest, release_name(str(n + 1))) as writer:
            writer.attempt(f"k{n}", "ok", 2.0)
    real = inf.candidate_item

    def shown(record: Any, *args: Any, **kwargs: Any) -> Any:
        if record.digest == a and record.integrity == "verified":
            raise ValueError(CANARY["output"])
        return real(record, *args, **kwargs)

    monkeypatch.setattr(inf, "candidate_item", shown)
    items = by_key(groups(paths), "candidate")
    assert (items[(a,)]["backend"]["state"], items[(a,)]["candidate_document"]) == ("refused", "unreadable")
    assert items[(b,)]["backend"]["value"] == "onnxruntime"
    assert v(items[(a,)]["attempts"]) == 1
    states = {i["candidate"]: i["explanation"]["state"] for i in explained(paths)["items"]}
    assert states == {a: "refused", b: "not_measured"}


# ----------------------------------------------------------------------------- S1: the selection


def test_s1_a_project_and_a_model_leave_only_their_attempts(traffic: dict[str, Any]) -> None:
    paths = traffic["paths"]
    fraud = groups(paths, project="fraud_demo")
    assert (
        {i["case"] for i in fraud["items"]} == {"fraud_demo"}
        and v(fraud["total"]) == 1
        and fraud["scope"]["applied"] == "filtered"
    )
    iforest = groups(paths, "backend", project="anomaly_demo", model="iforest")
    # the two iforest candidates only: A (legacy) and C2 (xgboost); B (robust-distance) is not counted
    assert {(i["backend"]["value"], v(i["attempts"])) for i in iforest["items"]} == {
        ("legacy", 29),
        ("xgboost", 1),
    }
    none = groups(paths, project="vision_demo")
    assert none["items"] == [] and v(none["total"]) == 0 and v(none["grouped_attempts"]) == 0


def test_s1_a_selection_that_may_be_incomplete_measures_no_count_and_claims_no_empty_list(
    traffic: dict[str, Any],
) -> None:
    paths = traffic["paths"]
    for rm in (ReadModels(paths, scan_limit=1),):
        for build_answer in (
            inf.by_candidate,
            inf.by_release,
            inf.by_backend,
            inf.job_summary,
            inf.explanations,
        ):
            for model in ("iforest", "robust-distance"):
                answer = ask(paths, build_answer, rm, project="anomaly_demo", model=model)
                assert answer["total"]["state"] == "not_measured" and answer["total"]["value"] is None, (
                    build_answer.__name__
                )
                assert "candidate_scan" in answer["scope"]["unfiltered_sections"]
                for item in answer["items"] or []:
                    for name, value in item.items():
                        if isinstance(value, dict) and value.get("unit") in ("count", "ms", "ratio"):
                            assert value["state"] != "measured", (build_answer.__name__, name, value)
                for name in (
                    "grouped_attempts",
                    "unassigned_attempts",
                    "batch_unassigned",
                    "online_unreadable_lines",
                ):
                    if name in answer:
                        assert answer[name]["state"] != "measured", (build_answer.__name__, name)


def test_s1_pages_cover_the_groups_once_and_the_total_is_the_whole(traffic: dict[str, Any]) -> None:
    paths = traffic["paths"]
    whole = groups(paths, "release")
    pages = [groups(paths, "release", limit=2, offset=o) for o in (0, 2, 4, 6)]
    assert [i["id"] for p in pages for i in p["items"]] == [i["id"] for i in whole["items"]]
    assert {v(p["total"]) for p in pages} == {5} and pages[-1]["items"] == []
    assert len({i["id"] for i in whole["items"]}) == 5


# ----------------------------------------------------------------------------- S1: the stores


def test_s1_a_ledger_or_table_that_is_not_there_is_missing_and_recorded_nothing_is_a_measured_zero(
    tmp_path: Path,
) -> None:
    bare = make_project(tmp_path.resolve() / "bare", ledger=False)
    answer = groups(bare)
    assert (answer["store"], answer["items"]) == ("missing", [])
    assert v(answer["total"]) == v(answer["grouped_attempts"]) == ("not_measured", "not_recorded")
    summary = jobs(bare)
    assert (summary["batch_store"], summary["async_store"], summary["items"]) == ("missing", "missing", [])
    assert v(summary["total"]) == ("not_measured", "not_recorded")
    old = make_project(tmp_path.resolve() / "old", ledger=False)
    sql(old.control_db, "CREATE TABLE jobs (a)")
    assert groups(old)["store"] == "missing" and jobs(old)["batch_store"] == "missing"
    fresh = make_project(tmp_path.resolve() / "fresh")
    answer = groups(fresh)
    assert (
        answer["store"],
        answer["items"],
        v(answer["total"]),
        v(answer["grouped_attempts"]),
        answer["complete"],
    ) == ("present", [], 0, 0, True)


def break_ledger(paths: FactoryPaths, how: str, outside: Path) -> None:
    db = paths.control_db
    if how in ("symlink", "fifo", "directory", "hardlink", "garbage", "empty"):
        if how != "hardlink":
            db.unlink()
        if how == "symlink":
            shutil.copy(outside, db.with_name("elsewhere"))
            db.symlink_to(db.with_name("elsewhere"))
        elif how == "fifo":
            os.mkfifo(db)
        elif how == "directory":
            db.mkdir()
        elif how == "hardlink":
            os.link(db, db.with_name("second-name"))
        elif how == "garbage":
            db.write_bytes(b"not a database" * 100)
        else:
            db.write_bytes(b"")
    elif how.startswith("sidecar_"):
        kind = how.removeprefix("sidecar_")
        wal, shm = db.with_name(db.name + "-wal"), db.with_name(db.name + "-shm")
        if kind == "fifo":
            os.mkfifo(wal)
            os.mkfifo(shm)
        elif kind == "symlink":
            wal.symlink_to(outside)
            shm.write_bytes(b"")
        elif kind == "hardlink":
            wal.write_bytes(b"")
            os.link(wal, shm)
        elif kind == "wal_only":
            wal.write_bytes(b"")
        elif kind == "shm_only":
            shm.write_bytes(b"\0" * 32768)
        else:  # a rollback journal left beside the database
            db.with_name(db.name + "-journal").write_bytes(b"\0" * 512)
    elif how == "orphan_log":  # a log beside no database: records may be in it
        db.with_name(db.name + "-wal").write_bytes(b"x" * 64)
        db.unlink()
    elif how == "factory_link":
        moved = paths.root / "moved"
        paths.factory.rename(moved)
        paths.factory.symlink_to(moved, target_is_directory=True)
    elif how == "factory_file":
        shutil.rmtree(paths.factory)
        paths.factory.write_text("x", encoding="utf-8")
    elif how == "column":
        sql(db, "ALTER TABLE prediction_events RENAME COLUMN status TO other")
        sql(db, "ALTER TABLE batch_jobs RENAME COLUMN state TO other")
    elif how == "no_access":
        db.chmod(0)
    else:  # pragma: no cover
        raise AssertionError(how)


BROKEN: dict[str, tuple[str, str]] = {
    "symlink": ("refused", "symlink_in_path"),
    "fifo": ("refused", "not_a_file"),
    "directory": ("refused", "not_a_file"),
    "hardlink": ("refused", "linked_file"),
    "garbage": ("unreadable", "not_a_database"),
    "empty": ("unreadable", "not_a_database"),
    "sidecar_fifo": ("refused", "not_a_file"),
    "sidecar_symlink": ("refused", "symlink_in_path"),
    "sidecar_hardlink": ("refused", "linked_file"),
    "sidecar_wal_only": ("unreadable", "needs_recovery"),
    "sidecar_shm_only": ("unreadable", "needs_recovery"),
    "sidecar_journal": ("unreadable", "needs_recovery"),
    "orphan_log": ("unreadable", "needs_recovery"),
    "factory_link": ("refused", "symlink_in_path"),
    "factory_file": ("refused", "not_a_directory"),
    "column": ("unreadable", "missing_column"),
    "no_access": ("unreadable", "unreadable"),
}


@pytest.mark.parametrize("how", sorted(BROKEN))
def test_s1_a_ledger_that_cannot_be_used_is_never_none_not_recorded_or_zero(
    paths: FactoryPaths, how: str
) -> None:
    digest = candidate(paths, "anomaly_demo", "iforest")
    with serving(paths, "anomaly_demo", digest, release_name("1")) as writer:
        writer.attempt("plain", "ok", 2.0)
    put_batch(paths, "a", "anomaly_demo", digest, "completed", failed=0)
    outside = paths.root / "outside.sqlite"
    shutil.copy(paths.control_db, outside)
    break_ledger(paths, how, outside)
    before = snapshot(paths.root) if how != "no_access" else None
    state, problem = BROKEN[how]
    for by in ("candidate", "release", "backend"):
        answer = groups(paths, by)
        assert (answer["store"], answer["problem"], answer["items"]) == (state, problem, None), by
        for name in ("total", "grouped_attempts", "unassigned_attempts"):
            assert answer[name]["state"] != "measured" and answer[name]["reason"] != "not_recorded", (
                by,
                name,
            )
        assert answer["complete"] is False
    summary = jobs(paths)
    assert (summary["batch_store"], summary["batch_problem"]) == (state, problem)
    assert summary["total"]["state"] != "measured" and summary["total"]["reason"] != "not_recorded"
    assert summary["batch_unassigned"]["state"] == "refused"
    if before is not None:
        assert snapshot(paths.root) == before  # nothing created or changed
    if how == "no_access":
        paths.control_db.chmod(0o600)


def test_s1_a_root_that_is_a_link_is_refused(tmp_path: Path) -> None:
    real = make_project(tmp_path.resolve() / "real")
    link = tmp_path.resolve() / "link"
    link.symlink_to(real.root, target_is_directory=True)
    answer = groups(FactoryPaths(link))
    assert (answer["store"], answer["problem"], answer["items"]) == ("refused", "symlink_in_path", None)


# a writer of another process (as serving is): it commits into the write-ahead logs of both stores and holds them
HOLDER = """
import sqlite3, sys
held = []
for path, statement in ((sys.argv[1], "UPDATE prediction_requests SET updated_at='held'"),
                        (sys.argv[2], "UPDATE inference_jobs SET attempt=attempt")):
    conn = sqlite3.connect(path, isolation_level=None)
    conn.execute(statement)
    held.append(conn)
print("held", flush=True)
sys.stdin.readline()
"""


@pytest.mark.parametrize("writer_open", [True, False], ids=["a_writer_has_it_open", "at_rest"])
def test_s1_reading_creates_and_changes_no_file(paths: FactoryPaths, writer_open: bool) -> None:
    digest = candidate(paths, "anomaly_demo", "iforest")
    explanation_report(paths, digest, "faithful")
    with serving(paths, "anomaly_demo", digest, release_name("1")) as writer:
        writer.attempt("plain", "ok", 2.0)
    store = job_store(paths)
    async_job(store, "anomaly_demo", 1, "succeeded", digest)
    log_explanation(paths, explanation_record(digest, "anomaly_demo", 1))
    holder = None
    if writer_open:
        holder = subprocess.Popen(
            [sys.executable, "-c", HOLDER, str(paths.control_db), str(store.db_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        assert holder.stdout is not None and holder.stdout.readline().strip() == "held"
    try:
        sidecars = {p.name for p in paths.root.rglob("*.sqlite-*")}
        assert bool(sidecars) is writer_open, sidecars  # (the two situations are really different)
        before = snapshot(paths.root)
        for build_answer in (
            inf.by_candidate,
            inf.by_release,
            inf.by_backend,
            inf.job_summary,
            inf.explanations,
        ):
            ask(paths, build_answer)
        assert snapshot(paths.root) == before
        # and it read what is committed, also from a write-ahead log not yet copied into the database
        answer = jobs(paths)
        assert (
            v(groups(paths)["grouped_attempts"]) == 1
            and answer["async_store"] == "present"
            and len(answer["items"]) == 1
        )
        assert snapshot(paths.root) == before
    finally:
        if holder is not None:
            holder.communicate("\n", timeout=30)


def test_s1_a_database_that_changes_while_it_is_read_as_a_still_file_gives_no_answer(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    digest = candidate(paths, "anomaly_demo", "iforest")
    with serving(paths, "anomaly_demo", digest, release_name("1")) as writer:
        writer.attempt("plain", "ok", 2.0)
    real = reads._predictions

    def meanwhile(store: reads.Store, replay: bool) -> reads.AttemptsRead:
        found = real(store, replay)
        paths.control_db.with_name(paths.control_db.name + "-wal").write_bytes(b"")  # a writer arrived
        return found

    monkeypatch.setattr(reads, "_predictions", meanwhile)
    answer = groups(paths)
    assert (answer["store"], answer["problem"], answer["items"]) == (
        "unreadable",
        "changed_during_read",
        None,
    )


def test_s1_only_the_listed_columns_can_be_read(paths: FactoryPaths) -> None:
    for allowed, statement in (
        (reads.PREDICTION_ALLOWED, "SELECT response_body FROM prediction_requests"),
        (reads.PREDICTION_ALLOWED, "SELECT input_digest FROM prediction_requests"),
        (reads.PREDICTION_ALLOWED, "SELECT detail_json FROM events"),
        (reads.PREDICTION_ALLOWED, "SELECT payload_json FROM jobs"),
        (reads.BATCH_ALLOWED, "SELECT input_digest FROM batch_jobs"),
        (reads.PREDICTION_ALLOWED, "DELETE FROM route_requests"),
    ):
        with (
            pytest.raises(reads.NotRead) as caught,
            reads.open_store(paths.root, paths.control_db, allowed) as store,
        ):
            store.conn.execute(statement).fetchall()
        assert caught.value.state == "unreadable", statement
    assert "response_body" not in json.dumps(reads.PREDICTION_ALLOWED)
    assert set(reads.ASYNC_ALLOWED["inference_jobs"]) == {"case_id", "candidate", "state", "n_records"}


@pytest.mark.parametrize("bound", ["ATTEMPT_BOUND", "TOTAL_EVENT_BYTES", "KEY_BOUND"])
def test_s1_a_ledger_beyond_a_bound_is_not_aggregated_in_part_and_says_how_many(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch, bound: str
) -> None:
    digest = candidate(paths, "anomaly_demo", "iforest")
    with serving(paths, "anomaly_demo", digest, release_name("1")) as writer:
        for n in range(3):
            writer.attempt(f"k{n}", "ok", 2.0)
            route_record(paths, "anomaly_demo", f"k{n}")
    monkeypatch.setattr(reads, bound, 2)
    answer = groups(paths)
    assert answer["store"] == "over_bound" and answer["items"] is None
    assert answer["total"]["value"] is None and answer["grouped_attempts"]["value"] is None
    if bound != "KEY_BOUND":
        assert v(answer["recorded_attempts"]) == 3


def test_s1_a_bound_is_not_reached_at_exactly_the_bound(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    digest = candidate(paths, "anomaly_demo", "iforest")
    with serving(paths, "anomaly_demo", digest, release_name("1")) as writer:
        for n in range(3):
            writer.attempt(f"k{n}", "ok", 2.0)
    monkeypatch.setattr(reads, "ATTEMPT_BOUND", 3)
    answer = groups(paths)
    assert answer["store"] == "present" and v(answer["grouped_attempts"]) == 3
    assert v(answer["recorded_attempts"]) == ("not_measured", "not_applicable")


# ----------------------------------------------------------------------------- S1: the job results


@pytest.fixture
def jobs_project(paths: FactoryPaths) -> dict[str, Any]:
    a = candidate(paths, "anomaly_demo", "iforest")
    b = candidate(paths, "anomaly_demo", "robust-distance")
    put_batch(paths, "a", "anomaly_demo", a, "completed", rows=100, failed=0)
    put_batch(paths, "b", "anomaly_demo", a, "completed", rows=40, failed=3)
    put_batch(paths, "c", "anomaly_demo", b, "running", rows=10)
    put_batch(paths, "d", "fraud_demo", D, "cancelled", rows=7)
    store = job_store(paths)
    async_job(store, "anomaly_demo", 1, "succeeded", a, records=3)
    async_job(store, "anomaly_demo", 2, "succeeded", b, records=2)
    async_job(store, "anomaly_demo", 3, "queued", None)
    async_job(store, "fraud_demo", 4, "failed", None, records=4)
    return {"paths": paths, "a": a, "b": b}


def job_rows(answer: dict[str, Any]) -> dict[tuple[str, str, str | None, str], dict[str, Any]]:
    return {(i["kind"], i["case"], i["status"], i["attribution"]): i for i in answer["items"]}


def test_s1_the_job_results_are_counts_by_store_case_and_state(jobs_project: dict[str, Any]) -> None:
    answer = jobs(jobs_project["paths"])
    rows = job_rows(answer)
    assert (answer["batch_store"], answer["async_store"], v(answer["total"])) == ("present", "present", 6)
    done = rows["batch", "anomaly_demo", "completed", "not_applied"]
    assert (v(done["jobs"]), v(done["item_count"]), v(done["failed_count"]), done["complete"]) == (
        2,
        140,
        3,
        True,
    )
    running = rows["batch", "anomaly_demo", "running", "not_applied"]
    # no number of failed rows is recorded before the job ends: not recorded, never 0
    assert (v(running["jobs"]), v(running["failed_count"])) == (1, ("not_measured", "not_recorded"))
    succeeded = rows["async", "anomaly_demo", "succeeded", "not_applied"]
    assert (v(succeeded["jobs"]), v(succeeded["item_count"]), v(succeeded["failed_count"])) == (
        2,
        5,
        ("not_measured", "not_applicable"),
    )
    assert v(rows["async", "fraud_demo", "failed", "not_applied"]["item_count"]) == 4
    assert v(rows["async", "anomaly_demo", "queued", "not_applied"]["jobs"]) == 1


def test_s1_a_model_keeps_the_jobs_without_a_candidate_apart(jobs_project: dict[str, Any]) -> None:
    answer = jobs(jobs_project["paths"], project="anomaly_demo", model="iforest")
    rows = job_rows(answer)
    assert set(rows) == {
        ("batch", "anomaly_demo", "completed", "of_model"),
        ("async", "anomaly_demo", "succeeded", "of_model"),
        ("async", "anomaly_demo", "queued", "no_candidate_yet"),
    }
    assert v(rows["async", "anomaly_demo", "succeeded", "of_model"]["jobs"]) == 1
    assert answer["scope"]["applied"] == "partial" and answer["scope"]["unfiltered_sections"] == ["model"]
    assert jobs(jobs_project["paths"], project="vision_demo")["items"] == []
    assert v(jobs(jobs_project["paths"], project="vision_demo")["total"]) == 0


@pytest.mark.parametrize(
    ("column", "value", "affected"),
    [
        ("case_id", "bank", ("jobs",)),
        ("n_rows", "many", ("item_count",)),
        ("n_rows", -5, ("item_count",)),
        ("n_rows", 10**15, ("item_count",)),
        ("failed_rows", "x", ("failed_count",)),
        ("failed_rows", -1, ("failed_count",)),
        ("state", "exploded", ("jobs",)),
    ],
)
def test_s1_one_bad_job_value_refuses_only_what_rests_on_it(
    paths: FactoryPaths, column: str, value: object, affected: tuple[str, ...]
) -> None:
    a = candidate(paths, "anomaly_demo", "iforest")
    put_batch(paths, "a", "anomaly_demo", a, "completed", rows=100, failed=0)
    put_batch(paths, "b", "anomaly_demo", a, "completed", rows=40, failed=3)
    put_batch(paths, "c", "fraud_demo", a, "running", rows=10)
    sql(
        paths.control_db,
        f"UPDATE batch_jobs SET {column}=? WHERE job_key=?",
        value,
        "bj-" + "b" * 64,
        checks=False,
    )
    answer = jobs(paths)
    rows = job_rows(answer)
    good = rows["batch", "anomaly_demo", "completed", "not_applied"]
    if column == "case_id":
        # the job may be of any case: every count of this store is a lower bound, and the total is not established
        assert good["jobs"]["note"].startswith("at least") and v(answer["batch_unassigned"]) == 1
        assert answer["total"]["state"] == "not_measured"
        assert v(good["failed_count"]) == ("not_measured", "unavailable")  # a 0 that may not be 0
    elif column == "state":
        unknown = rows["batch", "anomaly_demo", None, "not_applied"]
        assert v(unknown["jobs"]) == 1 and unknown["complete"] is False
        assert good["jobs"]["note"].startswith("at least") and v(good["failed_count"]) == (
            "not_measured",
            "unavailable",
        )
        assert v(rows["batch", "fraud_demo", "running", "not_applied"]["jobs"]) == 1
    else:
        assert v(good["jobs"]) == 2
        for field in ("item_count", "failed_count"):
            if field in affected:
                assert (good[field]["state"], good[field]["reason"]) == ("refused", "unreadable"), field
            else:
                assert good[field]["state"] == "measured", field
    assert v(rows["batch", "fraud_demo", "running", "not_applied"]["item_count"]) in (
        10,
        ("not_measured", "unavailable"),
    )


def test_s1_an_async_store_that_cannot_be_used_leaves_the_batch_jobs_and_is_never_empty(
    paths: FactoryPaths,
) -> None:
    a = candidate(paths, "anomaly_demo", "iforest")
    put_batch(paths, "a", "anomaly_demo", a, "completed", failed=0)
    store = job_store(paths)
    async_job(store, "anomaly_demo", 1, "queued", None)
    store.db_path.write_bytes(b"garbage" * 200)
    for extra in ("-wal", "-shm"):
        store.db_path.with_name(store.db_path.name + extra).unlink(missing_ok=True)
    answer = jobs(paths)
    assert (answer["batch_store"], answer["async_store"], answer["async_problem"]) == (
        "present",
        "unreadable",
        "not_a_database",
    )
    assert [i["kind"] for i in answer["items"]] == ["batch"] and answer["total"]["state"] == "not_measured"
    assert answer["async_unassigned"]["state"] == "refused"
    shutil.rmtree(store.directory)
    store.directory.symlink_to(paths.root, target_is_directory=True)
    assert (jobs(paths)["async_store"], jobs(paths)["async_problem"]) == ("refused", "symlink_in_path")


def test_s1_a_store_beyond_its_bound_is_not_said_to_be_refused(
    jobs_project: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reads, "JOB_BOUND", 2)
    answer = jobs(jobs_project["paths"])
    assert answer["total"]["note"] == "more records than the console aggregates: not computed"
    assert {s["note"] for s in answer["sources"] if not s["present"]} == {
        "more records than the console aggregates: not computed"
    }


def test_s1_a_job_store_beyond_the_bound_is_not_counted_in_part_and_says_how_many(
    jobs_project: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reads, "JOB_BOUND", 2)
    answer = jobs(jobs_project["paths"])
    assert (answer["batch_store"], answer["async_store"], answer["items"]) == (
        "over_bound",
        "over_bound",
        None,
    )
    assert answer["total"]["value"] is None and answer["job_bound"] == 2
    assert (v(answer["batch_recorded"]), v(answer["async_recorded"])) == (4, 4)
    monkeypatch.setattr(reads, "JOB_BOUND", 4)
    answer = jobs(jobs_project["paths"])
    assert answer["batch_store"] == "present" and v(answer["batch_recorded"]) == (
        "not_measured",
        "not_applicable",
    )


# ----------------------------------------------------------------------------- what the sources panel says

ANSWERS = (inf.by_candidate, inf.by_release, inf.by_backend, inf.job_summary, inf.explanations)


def view_notes() -> dict[str, str]:
    """note -> what the sources panel says of a source that is not present and carries it (any other: not found)."""
    text = (CONSOLE / "src" / "components" / "SourcesPanel.tsx").read_text(encoding="utf-8")
    return dict(re.findall(r'\["([^"]+)", "components\.sources\.(present_not_(?:read|computed))"\]', text))


def said_of_sources(paths: FactoryPaths) -> dict[str, set[str]]:
    """path or table -> what the panel says, of every source of the five answers that is not present."""
    notes = view_notes()
    said: dict[str, set[str]] = {}
    for build_answer in ANSWERS:
        for s in ask(paths, build_answer)["sources"]:
            if not s["present"]:
                said.setdefault(s["table"] or s["path"], set()).add(notes.get(s["note"], "not_found"))
    return said


def test_s1_the_view_tells_apart_exactly_the_notes_of_sources_that_are_not_missing() -> None:
    assert view_notes() == {
        inf.NOT_READ: "present_not_read",
        "the document is listed by its digest only: no field of it is shown": "present_not_read",
        inf.NOT_COMPUTED: "present_not_computed",
    }
    assert set(view_notes()) <= set(vocab.NOTE_PHRASES)
    assert not {inf.NOT_RECORDED_STORE, inf.NO_ONLINE_LOG} & set(view_notes())


def test_s1_a_source_of_what_does_not_exist_reads_as_not_found(tmp_path: Path) -> None:
    said = said_of_sources(make_project(tmp_path.resolve() / "bare", ledger=False))
    assert {"prediction_events", "batch_jobs", ".factory/inference-jobs/jobs.sqlite"} <= set(said)
    assert {".factory/events/explanations", ".factory/lineage/docs"} <= set(said)
    assert set().union(*said.values()) == {"not_found"}, said


@pytest.mark.parametrize("how", ["symlink", "fifo", "garbage", "column"])
def test_s1_a_source_of_a_ledger_that_is_not_read_never_reads_as_not_found(
    paths: FactoryPaths, how: str
) -> None:
    candidate(paths, "anomaly_demo", "iforest")
    outside = paths.root / "outside.sqlite"
    shutil.copy(paths.control_db, outside)
    break_ledger(paths, how, outside)
    said = said_of_sources(paths)
    assert said["prediction_events"] == said["batch_jobs"] == {"present_not_read"}, said


def test_s1_a_source_beyond_a_bound_reads_as_not_computed(
    jobs_project: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = jobs_project["paths"]
    with serving(paths, "anomaly_demo", jobs_project["a"], release_name("1")) as writer:
        for n in range(3):
            writer.attempt(f"k{n}", "ok", 2.0)
    monkeypatch.setattr(reads, "ATTEMPT_BOUND", 2)
    monkeypatch.setattr(reads, "JOB_BOUND", 2)
    said = said_of_sources(paths)
    for name in ("prediction_events", "batch_jobs", ".factory/inference-jobs/jobs.sqlite"):
        assert said[name] == {"present_not_computed"}, said


@pytest.mark.parametrize("how", ["garbage", "linked_directory", "no_table"])
def test_s1_a_source_of_a_job_store_that_is_not_read_never_reads_as_not_found(
    paths: FactoryPaths, how: str
) -> None:
    store = job_store(paths)
    if how == "linked_directory":
        shutil.rmtree(store.directory)
        store.directory.symlink_to(paths.root, target_is_directory=True)
    else:
        for extra in ("", "-wal", "-shm"):
            store.db_path.with_name(store.db_path.name + extra).unlink(missing_ok=True)
        if how == "garbage":
            store.db_path.write_bytes(b"garbage" * 200)
        else:
            sql(store.db_path, "CREATE TABLE other (a)")
    assert said_of_sources(paths)[".factory/inference-jobs/jobs.sqlite"] == {"present_not_read"}


def test_s1_a_job_database_without_the_job_table_is_unreadable_never_missing(paths: FactoryPaths) -> None:
    a = candidate(paths, "anomaly_demo", "iforest")
    put_batch(paths, "a", "anomaly_demo", a, "completed", failed=0)
    db = paths.factory.joinpath(*reads.JOBS_DB)
    db.parent.mkdir(parents=True)
    sql(db, "CREATE TABLE other (a)")
    before = snapshot(paths.root)
    answer = jobs(paths)
    assert (answer["async_store"], answer["async_problem"]) == ("unreadable", "missing_table")
    assert v(answer["async_unassigned"]) == ("refused", "unreadable")
    assert answer["total"]["state"] == "not_measured" and answer["total"]["reason"] != "not_recorded"
    assert answer["batch_store"] == "present" and [i["kind"] for i in answer["items"]] == ["batch"]
    assert snapshot(paths.root) == before
    db.unlink()
    assert (jobs(paths)["async_store"], jobs(paths)["async_problem"]) == ("missing", None)


def test_s1_the_job_store_and_the_explanation_log_are_named_and_nothing_else_beside_them(
    paths: FactoryPaths,
) -> None:
    named = {s["path"] for answer in (jobs(paths), explained(paths)) for s in answer["sources"]}
    stores = {".factory/inference-jobs/jobs.sqlite", ".factory/events/explanations"}
    assert stores <= named
    assert paths.factory.joinpath(*reads.JOBS_DB).relative_to(paths.root).as_posix() in stores
    assert serving_explain.explanations_dir(paths).relative_to(paths.root).as_posix() in stores
    for other in (
        ".factory/inference-jobs",
        ".factory/inference-jobs/other.sqlite",
        ".factory/inference-jobs/jobs.sqlite-wal",
        ".factory/inference-jobs/results",
        ".factory/events/explanations/2026-11-18.jsonl",
        ".factory/quick/explanations",
        ".factory/reports/inference-jobs",
        ".factory/jobs.sqlite",
    ):
        assert not vocab.path_ok(other), other


@pytest.mark.parametrize("how", ["documents", "one_document", "reports"])
def test_s2_a_source_of_candidate_files_that_are_not_read_never_reads_as_not_found(
    paths: FactoryPaths, how: str
) -> None:
    digest = candidate(paths, "anomaly_demo", "iforest")
    docs = paths.lineage / "docs"
    if how == "documents":
        (docs / "candidate-v2").symlink_to(paths.root, target_is_directory=True)
        expected = ".factory/lineage/docs"
    elif how == "one_document":
        digest = D
        (docs / "candidate-v1" / f"{'ab' * 32}.json").symlink_to(paths.root / "pyproject.toml")
        expected = f".factory/lineage/docs/candidate-v1/{'ab' * 32}.json"
    else:
        (docs / "explanation.report-v1").write_text("x", encoding="utf-8")
        expected = ".factory/lineage/docs/explanation.report-v1"
    with serving(paths, "anomaly_demo", digest, release_name("1")) as writer:
        writer.attempt("plain", "ok", 2.0)
    log_explanation(paths, explanation_record(digest, "anomaly_demo", 1))
    said = said_of_sources(paths)
    assert said[expected] == {"present_not_read"}, said


# ----------------------------------------------------------------------------- S1: no record of one request

FORBIDDEN_PROPERTIES = re.compile(
    r"^(?:prediction_id|prediction|request_id|request|idempotency_key|key|job_id|job|owner|input|inputs|input_digest|"
    r"output|outputs|response|response_body|body|event_at|recorded_at|reserved_at|explanation_id|subject|subject_id|"
    r"latency_ms|contributions|unit_set|units|label|labels|record|records|requests|attempt_id|workflow_id)$"
)


def schemas_of(doc: dict[str, Any], schema: dict[str, Any], seen: dict[str, dict[str, Any]]) -> None:
    if "$ref" in schema:
        name = schema["$ref"].rsplit("/", 1)[-1]
        if name not in seen:
            seen[name] = doc["components"]["schemas"][name]
            schemas_of(doc, seen[name], seen)
    for key in ("items", "additionalProperties"):
        if isinstance(schema.get(key), dict):
            schemas_of(doc, schema[key], seen)
    for key in ("anyOf", "oneOf", "allOf"):
        for part in schema.get(key, []):
            schemas_of(doc, part, seen)
    for part in schema.get("properties", {}).values():
        schemas_of(doc, part, seen)


def test_s1_no_response_type_has_a_field_of_one_request(paths: FactoryPaths) -> None:
    app = create_app(paths.root, port=PORT)
    try:
        doc = app.openapi()
    finally:
        app.state.console.close()
    seen: dict[str, dict[str, Any]] = {}
    for route in ROUTES:
        assert set(doc["paths"][route]) == {"get"}
        schemas_of(
            doc, doc["paths"][route]["get"]["responses"]["200"]["content"]["application/json"]["schema"], seen
        )
    assert {"InferenceGroupItem", "JobSummaryItem", "ExplanationItem"} <= set(seen)
    for name, schema in seen.items():
        bad = [p for p in schema.get("properties", {}) if FORBIDDEN_PROPERTIES.match(p)]
        assert bad == [], (name, bad)
    # the items are exactly these aggregates: a new field is a decision
    assert set(seen["InferenceGroupItem"]["properties"]) == {
        "id",
        "case",
        "provenance",
        "candidate",
        "candidate_document",
        "release_id",
        "release_page",
        "backend",
        "served_candidates",
        "served_releases",
        "attempts",
        "ok_responses",
        "inference_errors",
        "timeouts",
        "rejected",
        "error_rate",
        "latency_p50",
        "latency_p95",
        "complete",
    }
    assert set(seen["JobSummaryItem"]["properties"]) == {
        "id",
        "kind",
        "case",
        "status",
        "attribution",
        "jobs",
        "item_count",
        "failed_count",
        "complete",
    }
    assert set(seen["ExplanationItem"]["properties"]) == {
        "id",
        "candidate",
        "case",
        "candidate_document",
        "explanation",
        "explanation_reports",
        "online_requests",
        "online_explanations",
        "online_truncated",
    }


def test_s1_no_value_of_a_request_leaves_through_any_answer(traffic: dict[str, Any], tmp_path: Path) -> None:
    root = tmp_path.resolve() / "copy"
    shutil.copytree(traffic["paths"].root, root)
    paths = FactoryPaths(root)
    store = job_store(paths)
    job = async_job(store, "anomaly_demo", 1, "succeeded", traffic["a"])
    put_batch(paths, "f", "anomaly_demo", traffic["a"], "completed", failed=1)
    log_explanation(paths, explanation_record(traffic["a"], "anomaly_demo", 2))
    conn = sqlite3.connect(paths.control_db)
    events = [r[0] for r in conn.execute("SELECT event_json FROM prediction_events")]
    ids = [r[0] for r in conn.execute("SELECT prediction_id FROM prediction_events")]
    digests = [r[0] for r in conn.execute("SELECT input_digest FROM prediction_requests")]
    conn.close()
    # (the values really are in the stores: the scan below is not vacuous)
    assert any(CANARY["output"] in e for e in events) and ids and digests
    secrets = [
        *CANARY.values(),
        job,
        *ids[:20],
        *digests[:20],
        "e" * 64,
        "0.987654321",
        "0.123456789",
        "17.25",
        "ex-canary-1",
        "bj-" + "f" * 64,
    ]
    app = create_app(paths.root, port=PORT)
    try:
        with TestClient(app, base_url=BASE) as client:
            seen = ""
            for route in ROUTES:
                for query in (
                    "",
                    "?project=anomaly_demo",
                    "?project=anomaly_demo&model=iforest",
                    "?limit=1&offset=1",
                ):
                    answer = client.get(route + query)
                    assert answer.status_code == 200, (route, query, answer.text[:200])
                    seen += answer.text
    finally:
        app.state.console.close()
    assert traffic["a"] in seen
    assert [s for s in secrets if s in seen] == []


def test_s1_the_five_routes_are_scoped_get_only_and_refuse_unknown_parameters(paths: FactoryPaths) -> None:
    app = create_app(paths.root, port=PORT)
    try:
        with TestClient(app, base_url=BASE) as client:
            for route in ROUTES:
                assert ROUTE_CLASSES[route] == "scoped"
                body = client.get(route, params={"project": "fraud_demo"}).json()
                assert body["scope"]["project"] == "fraud_demo" and body["limit"] == 50
                for query in (
                    {"limit": 101},
                    {"by": "candidate"},
                    {"model": "iforest"},
                    {"prediction_id": "pa-1"},
                ):
                    assert client.get(route, params=query).status_code == 422, (route, query)
                assert client.post(route).status_code in (403, 404, 405)
    finally:
        app.state.console.close()


def test_s1_an_unexpected_failure_is_503_with_a_fixed_code_and_no_cause(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_: Any) -> Any:
        raise RuntimeError(CANARY["output"])

    for name in ("by_candidate", "by_release", "by_backend", "job_summary", "explanations"):
        monkeypatch.setattr(inf, name, boom)
    app = create_app(paths.root, port=PORT)
    try:
        with TestClient(app, base_url=BASE, raise_server_exceptions=False) as client:
            for route in ROUTES:
                answer = client.get(route)
                assert answer.status_code == 503 and answer.json()["error"] == "inference_unavailable", route
                assert CANARY["output"] not in answer.text
    finally:
        app.state.console.close()


# ----------------------------------------------------------------------------- the owners of the words and places


def test_s1_the_words_and_places_are_the_writers() -> None:
    status = PredictionEvent.model_fields["status"].annotation
    assert set(reads.STATUSES) == set(get_args(status))
    assert reads.EXPLANATION_SCHEMA == serving_explain.RECORD_SCHEMA
    assert reads.JOBS_DB == (serving_jobs.JOBS_DIR, serving_jobs.DB_NAME)
    # the timeout's code is the one the serving app records
    app_source = (SRC / "serving" / "app.py").read_text(encoding="utf-8")
    assert f'error="{reads.TIMEOUT_CODE}"' in app_source
    migration = (SRC / "control" / "migrations" / "0007_batch_jobs.sql").read_text(encoding="utf-8")
    batch = re.search(r"state TEXT NOT NULL CHECK \(state IN \(([^)]*)\)", migration)
    assert batch is not None and set(re.findall(r"'([a-z_]+)'", batch.group(1))) == set(inf.BATCH_STATUSES)
    schema = " ".join(serving_jobs._SCHEMA)
    found = re.search(r"state IN \(('queued'[^)]*)\)\)", schema)
    assert found is not None and set(re.findall(r"'([a-z_]+)'", found.group(1))) == set(inf.ASYNC_STATUSES)
    assert set(inf.BATCH_STATUSES) == set(get_args(im.BatchStatus))


def test_s1_the_readers_import_nothing_that_writes_or_loads_a_model() -> None:
    for name in ("inference", "inference_reads", "inference_models"):
        tree = ast.parse((SRC / "console" / "readmodels" / f"{name}.py").read_text(encoding="utf-8"))
        imported = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        imported |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        for module in imported:
            assert not re.match(
                r"(?:mlflow|pickle|joblib|xgboost|lightgbm|torch|mlops_factory\.(?:serving|runtime|control|batch|explain|feedback))",
                module,
            ), (name, module)


# ----------------------------------------------------------------------------- S2: the explanation state


def explanation_items(answer: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {i["candidate"]: i for i in answer["items"]}


def test_s2_the_explanation_state_is_the_worst_report_and_none_attached_is_said(paths: FactoryPaths) -> None:
    a = candidate(paths, "anomaly_demo", "iforest")
    b = candidate(paths, "anomaly_demo", "robust-distance")
    c = candidate(paths, "fraud_demo", "xgboost")
    explanation_report(paths, a, "faithful", 1)
    explanation_report(paths, a, "unfaithful", 2)
    explanation_report(paths, b, "inconclusive", 3)
    answer = explained(paths)
    items = explanation_items(answer)
    assert v(answer["total"]) == 3
    assert (v(items[a]["explanation"]), v(items[a]["explanation_reports"])) == ("unfaithful", 2)
    assert v(items[b]["explanation"]) == "inconclusive"
    assert (
        v(items[c]["explanation"]) == ("not_measured", "not_measured")
        and items[c]["explanation"]["note"] == "pending: no explanation report is attached"
    )
    # no online log: nothing was logged, which is not a measured 0
    assert answer["online_store"] == "missing"
    assert all(v(i["online_requests"]) == ("not_measured", "not_recorded") for i in answer["items"])
    assert {i["candidate"] for i in explained(paths, project="anomaly_demo")["items"]} == {a, b}
    assert [i["candidate"] for i in explained(paths, project="anomaly_demo", model="iforest")["items"]] == [a]


def test_s2_a_report_that_cannot_be_read_hides_no_unfaithful_and_claims_no_better_state(
    paths: FactoryPaths,
) -> None:
    a = candidate(paths, "anomaly_demo", "iforest")
    b = candidate(paths, "anomaly_demo", "robust-distance")
    explanation_report(paths, a, "unfaithful", 1)
    explanation_report(paths, b, "faithful", 2)
    link = paths.lineage / "docs" / "explanation.report-v1" / ("f" * 64 + ".json")
    link.symlink_to(paths.root / "pyproject.toml")
    items = explanation_items(explained(paths))
    assert v(items[a]["explanation"]) == "unfaithful"
    assert v(items[b]["explanation"]) == ("refused", "unreadable")
    assert v(items[b]["explanation_reports"]) == ("refused", "unreadable")


def test_s2_an_unreadable_candidate_the_log_names_another_case_for_is_not_shown_under_a_project(
    paths: FactoryPaths,
) -> None:
    a = candidate(paths, "anomaly_demo", "iforest")
    document = paths.lineage / "docs" / "candidate-v1" / f"{a[7:]}.json"
    log_explanation(paths, explanation_record(a, "anomaly_demo", 1))
    document.unlink()
    document.symlink_to(paths.root / "pyproject.toml")
    assert [(i["candidate"], i["case"]) for i in explained(paths, project="anomaly_demo")["items"]] == [
        (a, "anomaly_demo")
    ]
    assert explained(paths, project="fraud_demo")["items"] == []
    assert explained(paths, project="fraud_demo")["total"]["state"] == "not_measured"  # it is not read


def test_s2_the_online_counts_are_those_the_real_writer_logged(paths: FactoryPaths) -> None:
    a = candidate(paths, "anomaly_demo", "iforest")
    b = candidate(paths, "anomaly_demo", "robust-distance")
    log_explanation(paths, explanation_record(a, "anomaly_demo", 3))
    log_explanation(paths, explanation_record(a, "anomaly_demo", 1, truncated=True, minute=1))
    stranger = "sha256:" + "7" * 64  # named by the log, with no document
    path = log_explanation(paths, explanation_record(stranger, "anomaly_demo", 2, minute=2))
    answer = explained(paths)
    items = explanation_items(answer)
    assert (
        answer["online_store"] == "present"
        and v(answer["online_files"]) == 1
        and v(answer["online_unreadable_lines"]) == 0
    )
    assert [v(items[a][k]) for k in ("online_requests", "online_explanations", "online_truncated")] == [
        2,
        4,
        1,
    ]
    assert [v(items[b][k]) for k in ("online_requests", "online_explanations", "online_truncated")] == [
        0,
        0,
        0,
    ]
    assert (
        items[stranger]["candidate_document"] == "not_found"
        and v(items[stranger]["online_explanations"]) == 2
    )
    assert v(items[stranger]["explanation"]) == ("not_measured", "unavailable")
    assert v(answer["total"]) == 3
    assert stranger in explanation_items(explained(paths, project="anomaly_demo"))
    assert stranger not in explanation_items(explained(paths, project="fraud_demo"))
    assert stranger not in explanation_items(explained(paths, project="anomaly_demo", model="iforest"))
    # an unfinished last line: the counts are lower bounds, and a 0 is not established
    with path.open("ab") as fh:
        fh.write(b'{"schema_version": "factory.explanation.online/v1", "cand')
    answer = explained(paths)
    items = explanation_items(answer)
    assert items[a]["online_requests"]["value"] == 2 and items[a]["online_requests"]["note"].startswith(
        "at least"
    )
    assert v(items[b]["online_requests"]) == ("not_measured", "unavailable")
    assert v(answer["online_unreadable_lines"]) == 1 and answer["total"]["state"] == "not_measured"


@pytest.mark.parametrize(
    "line",
    [
        b"{nope",
        b"[1]",
        b"\xff\xfe",
        b'{"schema_version": "other/v1"}',
        DEEP.encode(),
        b'{"schema_version": "factory.explanation.online/v1", "candidate": "NaN", "case": NaN}',
    ],
    ids=["not_json", "not_an_object", "not_utf8", "another_schema", "deep", "nan"],
)
def test_s2_a_bad_log_line_makes_counts_lower_bounds_and_never_fails_the_answer(
    paths: FactoryPaths, line: bytes
) -> None:
    a = candidate(paths, "anomaly_demo", "iforest")
    path = log_explanation(paths, explanation_record(a, "anomaly_demo", 3))
    with path.open("ab") as fh:
        fh.write(line + b"\n")
    answer = explained(paths)
    (item,) = answer["items"]
    assert answer["online_store"] == "present" and v(answer["online_unreadable_lines"]) == 1
    assert item["online_requests"]["value"] == 1 and item["online_requests"]["note"].startswith("at least")
    assert v(item["online_truncated"]) == ("not_measured", "unavailable")


def test_s2_a_line_with_a_bad_part_affects_only_its_candidate(paths: FactoryPaths) -> None:
    a = candidate(paths, "anomaly_demo", "iforest")
    b = candidate(paths, "anomaly_demo", "robust-distance")
    path = log_explanation(paths, explanation_record(a, "anomaly_demo", 3))
    log_explanation(paths, explanation_record(b, "anomaly_demo", 1, minute=1))
    doc = json.loads(explanation_record(b, "anomaly_demo", 1).model_dump_json())
    doc["inputs"] = "many"
    with path.open("ab") as fh:
        fh.write(json.dumps(doc).encode() + b"\n")
    items = explanation_items(explained(paths))
    assert (
        v(items[a]["online_explanations"]) == 3
        and "note" in items[a]["online_explanations"]
        and items[a]["online_explanations"]["note"] is None
    )
    assert items[b]["online_requests"]["value"] == 2 and items[b]["online_explanations"]["note"].startswith(
        "at least"
    )
    assert items[b]["online_explanations"]["value"] == 1


@pytest.mark.parametrize("how", ["symlink", "fifo", "hardlink", "too_large", "directory"])
def test_s2_a_log_file_that_cannot_be_used_is_said_to_be_unread_never_empty(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    a = candidate(paths, "anomaly_demo", "iforest")
    path = log_explanation(paths, explanation_record(a, "anomaly_demo", 3))
    other = path.with_name("2026-11-19.jsonl")
    if how == "symlink":
        other.symlink_to(path)
    elif how == "fifo":
        os.mkfifo(other)
    elif how == "hardlink":
        os.link(path, other)
    elif how == "directory":
        other.mkdir()
    else:
        other.write_bytes(path.read_bytes() * 3)
        monkeypatch.setattr(reads, "EXPLANATION_FILE_BYTES", len(path.read_bytes()) + 1)
    answer = explained(paths)
    (item,) = answer["items"]
    assert answer["online_store"] == "present"
    unread = 2 if how == "hardlink" else 1  # (a hard link gives both names two links)
    assert v(answer["online_files_unread"]) == unread and v(answer["online_files"]) == 2 - unread
    assert item["online_truncated"]["value"] is None and answer["total"]["state"] == "not_measured"
    if how == "hardlink":
        assert item["online_requests"]["value"] is None
    else:
        assert item["online_requests"]["value"] == 1 and item["online_requests"]["note"].startswith(
            "at least"
        )


@pytest.mark.parametrize("how", ["symlink_directory", "file_in_its_place", "events_link"])
def test_s2_a_log_directory_that_cannot_be_used_refuses_every_online_count(
    paths: FactoryPaths, how: str
) -> None:
    a = candidate(paths, "anomaly_demo", "iforest")
    log_explanation(paths, explanation_record(a, "anomaly_demo", 3))
    directory = serving_explain.explanations_dir(paths)
    target = paths.events if how == "events_link" else directory
    moved = paths.root / "moved"
    target.rename(moved)
    if how == "file_in_its_place":
        target.write_text("x", encoding="utf-8")
    else:
        target.symlink_to(moved, target_is_directory=True)
    answer = explained(paths)
    (item,) = answer["items"]
    assert answer["online_store"] == "refused" and answer["online_problem"] in (
        "symlink_in_path",
        "not_a_directory",
    )
    for name in ("online_requests", "online_explanations", "online_truncated"):
        assert v(item[name]) == ("refused", "unreadable"), name
    for name in ("online_files", "online_files_unread", "online_unreadable_lines"):
        assert answer[name]["state"] == "refused", name
    assert answer["total"]["state"] == "not_measured"


def test_s2_more_log_files_than_are_read_are_counted_and_make_the_counts_lower_bounds(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = candidate(paths, "anomaly_demo", "iforest")
    path = log_explanation(paths, explanation_record(a, "anomaly_demo", 1))
    for day in ("17", "18", "19"):
        shutil.copy(path, path.with_name(f"2026-11-{day}.jsonl"))
    monkeypatch.setattr(reads, "EXPLANATION_FILES", 2)
    answer = explained(paths)
    (item,) = answer["items"]
    assert (v(answer["online_files"]), v(answer["online_files_unread"])) == (2, 2)
    assert item["online_requests"]["value"] == 2 and item["online_requests"]["note"].startswith("at least")


@pytest.mark.parametrize("bound", ["EXPLANATION_LINES", "EXPLANATION_TOTAL_BYTES"])
def test_s2_a_log_beyond_its_line_or_byte_bound_says_which_files_were_not_read(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch, bound: str
) -> None:
    a = candidate(paths, "anomaly_demo", "iforest")
    path = log_explanation(paths, explanation_record(a, "anomaly_demo", 1))
    shutil.copy(path, path.with_name("2026-11-19.jsonl"))
    monkeypatch.setattr(reads, bound, 1 if bound == "EXPLANATION_LINES" else len(path.read_bytes()))
    answer = explained(paths)
    (item,) = answer["items"]
    assert (v(answer["online_files"]), v(answer["online_files_unread"])) == (1, 1)
    assert item["online_requests"]["value"] == 1 and item["online_requests"]["note"].startswith("at least")
    monkeypatch.setattr(reads, bound, 10**9)
    answer = explained(paths)
    assert (v(answer["online_files"]), v(answer["online_files_unread"])) == (2, 0)
    assert v(answer["items"][0]["online_requests"]) == 2


def test_s2_unreadable_candidate_documents_leave_no_total_and_no_claim_of_none(paths: FactoryPaths) -> None:
    docs = paths.lineage / "docs"
    docs.mkdir(parents=True)
    (docs / "candidate-v1").symlink_to(paths.root, target_is_directory=True)
    answer = explained(paths)
    assert answer["candidate_store"] == "unreadable" and answer["total"]["state"] == "not_measured"
    assert answer["total"]["reason"] != "not_recorded"
    bare = make_project(paths.root.parent / "none", ledger=False)
    nothing = explained(bare)
    assert (nothing["candidate_store"], nothing["online_store"], nothing["items"]) == (
        "missing",
        "missing",
        [],
    )
    assert v(nothing["total"]) == ("not_measured", "not_recorded")


# ----------------------------------------------------------------------------- S2: the screen (Vitest, by name)

VIEW_TESTS = (
    "lists the groups by candidate, release and backend with the successful responses beside the counts",
    "draws a latency chart for each group with the successful responses beside it",
    "draws no chart and says there is no data when no group has a measured latency",
    "a latency that is withheld is not drawn and is not said to be no data",
    "says how many groups of the page are not drawn when only some have a latency",
    "a refused store draws no chart, lists nothing and never says there is none",
    "a unreadable store draws no chart, lists nothing and never says there is none",
    "a over_bound store draws no chart, lists nothing and never says there is none",
    "an empty list of which it is not known that there is none says so, never that there is none",
    "says what the records do not hold",
    "lists the batch and asynchronous job results as counts and states only",
    "a job store that cannot be read is said so, and the other store is still listed",
    "shows the explanation state of each candidate, and an unfaithful one reads unfaithful",
    "links a release only when a release record names it",
    "one panel that fails (503) names the failure and leaves the others",
    "job stores that are over_bound and over_bound say why once each",
    "job stores that are over_bound and unreadable say why once each",
    "job stores that are refused and unreadable say why once each",
    "a source that was not read or not computed is never said to be not found",
)


@pytest.fixture(scope="module")
def vitest(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    problems = [name for name in ("node", "npm") if shutil.which(name) is None]
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules")
    assert not problems, (
        f"Y36 needs the frontend toolchain, not a skip: missing {problems} (`make console-setup`)"
    )
    env = offline_env(os.environ, sys.executable)
    for name in os.environ:
        if name.endswith("_LIVE_FIXTURES"):
            env.pop(name, None)
    out = tmp_path_factory.mktemp("y36-vitest") / "report.json"
    run = subprocess.run(
        [
            "npx",
            "--no-install",
            "vitest",
            "run",
            "--reporter=json",
            f"--outputFile={out}",
            "src/views/Inference.test.tsx",
        ],
        cwd=CONSOLE,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert out.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-800:]}"
    report = json.loads(out.read_text(encoding="utf-8"))
    return {t["fullName"]: t["status"] for s in report["testResults"] for t in s["assertionResults"]}


@pytest.mark.parametrize("title", VIEW_TESTS)
def test_s2_the_screen_does_what_it_promises(vitest: dict[str, str], title: str) -> None:
    found = [status for name, status in vitest.items() if name == f"Inference supplement (Y36) {title}"]
    assert found == ["passed"], (title, found)


def test_s2_every_view_test_passed(vitest: dict[str, str]) -> None:
    assert len(vitest) >= 40 and {s for s in vitest.values()} == {"passed"}, {
        n: s for n, s in vitest.items() if s != "passed"
    }


def test_s2_the_screen_and_the_glossary_say_no_verdict_or_cause() -> None:
    banned = re.compile(r"合格|不合格|配備可|\bdeployable\b|\bpassed the\b")
    for name in ("en", "ja"):
        text = (CONSOLE / "src" / "i18n" / "messages" / name / "views" / "Inference.ts").read_text(
            encoding="utf-8"
        )
        assert not banned.search(text), name
    english = (CONSOLE / "src" / "i18n" / "messages" / "en" / "views" / "Inference.ts").read_text(
        encoding="utf-8"
    )
    assert "diagnostic" in english and "not a cause" in english and "unfaithful" in english
    assert PORT and ROOT.is_dir()
