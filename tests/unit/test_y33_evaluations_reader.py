"""Y33-S1: the console reads the evaluation reports and the acceptance results, view only (ADR-0077, design
17 section 8.3).

Reports are written here with the evaluator's own builder and store (`evaluation.report.build_report`,
`interfaces.evaluation.save_report`) from the repository's real evaluation contracts, in the shape of the M5
candidate results (judged `inconclusive`, some with pending thresholds) and, in a case of its own, of the
anomaly baseline's `pass` on its floor (ADR-0065); the intake rows with the ledger's own `Intake` (admit,
start, complete, refuse). No evaluation is run and no label exists.

* the answers hold the report's digest, candidate, verdict word, metrics, intervals and reason codes as the
  stored document says (read here with plain JSON, not with the code under test);
* reading changes no file and no ledger row, opens nothing of the operator area, and no route writes;
* of a report no more than the owner's development view leaves: not the reason texts, the slice values, the
  predictions digest, a request id, a refusal's detail or an approver;
* a report, a directory, a ledger or one stored value that cannot be trusted is refused alone, with the
  reason; a list is never 503, nothing unmeasured is 0 or empty, and nothing is silently cut;
* the vocabularies are the owners'.
"""

# ruff: noqa: E501  (the long lines are quoted SQL and sentences of the description)

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

import pytest
import yaml
from fastapi.testclient import TestClient

from mlops_factory import caseids
from mlops_factory.canonical import canonical_bytes, digest_bytes, digest_json
from mlops_factory.console.app import create_app
from mlops_factory.console.readmodels import candidates, evaluations, vocab
from mlops_factory.console.readmodels import evaluations_models as em
from mlops_factory.console.routes import operation_routers
from mlops_factory.contracts.contracts import CISpec, EvaluationContract
from mlops_factory.contracts.manifests import EvaluationReport, SliceResult
from mlops_factory.contracts.registry import load_document
from mlops_factory.control.db import connect, migrate
from mlops_factory.control.ledger import Ledger
from mlops_factory.evaluation import intake as intake_module
from mlops_factory.evaluation.intake import Intake
from mlops_factory.evaluation.metrics import METRICS
from mlops_factory.evaluation.report import HoldoutUse, build_report, development_view
from mlops_factory.interfaces.evaluation import (
    Comparison,
    Estimate,
    GateResult,
    load_report,
    report_path,
    save_report,
)
from mlops_factory.paths import FactoryPaths

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "mlops_factory"
PORT = 8341
BASE = f"http://127.0.0.1:{PORT}"
CANARY = "CANARYy33"
CANARY_FLOAT = 0.918273645546
PREDICTIONS = "sha256:" + "d" * 64
WHEN = datetime(2026, 11, 16, 9, 30, tzinfo=UTC)
LISTS = ("/api/evaluations", "/api/evaluations/intakes")


# ----------------------------------------------------------------------------- a project


def make_project(root: Path) -> FactoryPaths:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    shutil.copytree(ROOT / "contracts" / "cases", root / "contracts" / "cases")
    paths = FactoryPaths(root)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    return paths


def contract(paths: FactoryPaths, case: str) -> EvaluationContract:
    doc = load_document(paths.root / "contracts" / "cases" / case / "evaluation.yaml")
    assert isinstance(doc, EvaluationContract)
    return doc


def write_candidate(paths: FactoryPaths, case: str, model_id: str, **over: Any) -> str:
    doc = {
        "schema_version": "factory.candidate/v1",
        "case": case,
        "model_id": model_id,
        "created_at": "2026-11-15T00:00:00Z",
        "note": CANARY + "candidate",
        **over,
    }
    data = canonical_bytes(doc)
    digest = digest_bytes(data)
    path = paths.lineage / "docs" / "candidate-v1" / f"{digest.removeprefix('sha256:')}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return digest


def estimate(value: float, low: float | None, high: float | None, n: int = 400) -> Estimate:
    return Estimate(value, low, high, n=n)


def make_report(
    paths: FactoryPaths,
    case: str,
    candidate: str,
    *,
    baseline: str | None = None,
    created: datetime = WHEN,
    verdict: str = "inconclusive",
    slices: list[SliceResult] | None = None,
    reasons: tuple[str, ...] | None = None,
    notes: tuple[str, ...] = (),
    complete: bool = False,
) -> tuple[str, EvaluationReport]:
    """A report as the evaluator builds it, from the case's contract of this project."""
    spec = contract(paths, case)
    name = spec.primary_metric.name
    comparison = Comparison(
        metric=name,
        direction=spec.primary_metric.direction,
        candidate=estimate(41.2345678, 38.1, 44.9),
        baseline=estimate(43.5, 40.0, None),
        delta=estimate(2.2654322, -0.5, 4.25),
    )
    others = [m for m in spec.secondary_metrics if complete]  # a `pass` needs a value of every metric
    comparisons = (
        comparison,
        *(replace(comparison, metric=m.name, direction=m.direction) for m in others),
    )
    gate = GateResult(
        verdict=verdict,  # type: ignore[arg-type]
        reasons=reasons
        or (
            f"threshold_pending: absolute_floor is Unknown {CANARY}reason (owner evaluation_owner)",
            f"threshold_pending: ci.max_width is Unknown {CANARY}reason",
            f"slice_too_small: slice 'night': {CANARY}slice",
            f"a reason without a code {CANARY}plain",
            f"made_up_code: {CANARY}unknown",
        ),
        comparisons=comparisons,
    )
    report = build_report(
        contract=spec,
        contract_digest=spec.content_digest(),
        gate=gate,
        candidate=candidate,
        baseline=baseline,
        evaluator="sha256:" + "e" * 64,
        data_manifest="sha256:" + "a" * 64,
        predictions=PREDICTIONS,
        rows=400,
        slices=slices
        if slices is not None
        else [
            SliceResult(
                name="night",
                metrics=[{"name": name, "value": CANARY_FLOAT, "n": 7}],  # type: ignore[list-item]
                verdict="inconclusive",
            )
        ],
        holdout=HoldoutUse(holdout="sha256:" + "b" * 64, seq=1, limit=10),
        created_at=created,
        notes=[f"note: {CANARY}note", *notes],
    )
    return save_report(paths, report), report


def record_intake(
    paths: FactoryPaths,
    report: EvaluationReport | None,
    candidate: str,
    *,
    case: str,
    request: str,
    n: int,
    refusal: str | None = None,
) -> str:
    """One intake row through the ledger's own API (admit, start, then complete or refuse)."""
    with Ledger(paths.control_db) as led:
        intake = Intake(led)
        admission = intake.admit(
            candidate=candidate,
            evaluation_contract=report.evaluation_contract if report else "sha256:" + f"{n:x}" * 64,
            case=case,
            request_id=request,
            holdout="sha256:" + f"{n:x}" * 64,
            baseline=report.baseline_candidate if report else None,
            evaluator="sha256:" + "e" * 64,
            inputs={"secret": CANARY + "inputs"},
            actor="evaluator",
        )
        intake_id = admission.record.intake_id
        token = f"token-{n}"
        intake.start(intake_id, token=token, actor="evaluator")
        if refusal is not None:
            intake.refuse(intake_id, reason=refusal, detail=CANARY + "detail", actor="evaluator", token=token)
        else:
            assert report is not None
            intake.complete(
                intake_id,
                token=token,
                report=report.content_digest(),
                verdict=report.verdict,
                outcome={"detail": CANARY + "outcome"},
                actor="evaluator",
            )
    return intake_id


def add_permit(paths: FactoryPaths, permit: str, report: str, candidate: str) -> None:
    """A permit row written straight into the table, with no approval audit entry: the console verifies the
    audit when it starts, so a test adds it only after its client is up."""
    sql(
        paths,
        "INSERT INTO release_permits (permit_id, idempotency_key, request_digest, request_json, case_id, candidate,"
        " evaluation_report, expected_current_release, review_digest, permit_json, permit_digest, approved_by,"
        " issued_at, expires_at, audit_hash) VALUES (?,?,?,?,?,?,?,NULL,?,?,?,?,?,?,?)",
        (
            permit,
            CANARY + permit,
            "sha256:" + "1" * 64,
            CANARY + "request",
            "forecast_demo",
            candidate,
            report,
            "sha256:" + "2" * 64,
            CANARY + "permit",
            digest_json({"permit": permit}),
            CANARY + "approver",
            "2026-11-17T00:00:00+00:00",
            "2026-11-18T00:00:00+00:00",
            "h",
        ),
    )


def sql(paths: FactoryPaths, statement: str, args: tuple[Any, ...] = (), *, unchecked: bool = False) -> None:
    conn = sqlite3.connect(paths.control_db)
    try:
        if unchecked:
            conn.execute("PRAGMA ignore_check_constraints=1")
        conn.execute(statement, args)
        conn.commit()
    finally:
        conn.close()


class World:
    def __init__(self, root: Path) -> None:
        self.paths = make_project(root)
        self.forecast = write_candidate(self.paths, "forecast_demo", "hgb-lag")
        self.anomaly = write_candidate(self.paths, "anomaly_demo", "iforest")
        self.base = write_candidate(self.paths, "anomaly_demo", "robust-distance")
        # the shape of an M5 candidate result: judged inconclusive, with pending thresholds and no baseline
        # (the M5 baselines are another shape: ADR-0065 records a floor `pass` for the anomaly one)
        self.first, self.first_report = make_report(self.paths, "forecast_demo", self.forecast)
        self.second, self.second_report = make_report(
            self.paths,
            "anomaly_demo",
            self.anomaly,
            baseline=self.base,
            created=datetime(2026, 11, 17, 8, 0, tzinfo=UTC),
            slices=[],
        )
        self.done = record_intake(
            self.paths,
            self.first_report,
            self.forecast,
            case="forecast_demo",
            request="req-canaryy33-a",
            n=1,
        )
        record_intake(
            self.paths,
            self.second_report,
            self.anomaly,
            case="anomaly_demo",
            request="req-canaryy33-b",
            n=2,
        )
        self.refused = record_intake(
            self.paths,
            None,
            self.base,
            case="anomaly_demo",
            request="req-canaryy33-c",
            n=3,
            refusal="predictor_error",
        )
        operator = self.paths.operator / "evaluations" / "forecast_demo"
        for rel in ("predictions/x.parquet", "reports/y.json", "../../acceptance/forecast_demo/labels.csv"):
            f = (operator / rel).resolve()
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(CANARY + "labels", encoding="utf-8")


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path / "proj")


def open_client(paths: FactoryPaths) -> Iterator[TestClient]:
    app = create_app(paths.root, port=PORT, default_static=False)
    try:
        with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
            yield c
    finally:
        app.state.console.close()


@pytest.fixture
def client(world: World) -> Iterator[TestClient]:
    yield from open_client(world.paths)


def get(client: TestClient, route: str, status: int = 200) -> dict[str, Any]:
    answer = client.get(route)
    assert answer.status_code == status, (route, answer.status_code, answer.text[:300])
    body: dict[str, Any] = answer.json()
    return body


def by(items: list[dict[str, Any]], field: str) -> dict[Any, dict[str, Any]]:
    return {i[field]: i for i in items}


def stored(paths: FactoryPaths, digest: str) -> dict[str, Any]:
    doc: dict[str, Any] = json.loads(report_path(paths, digest).read_text(encoding="utf-8"))
    return doc


def every_route(world: World) -> list[str]:
    return [
        *LISTS,
        f"/api/evaluations/{world.first}",
        f"/api/evaluations/{world.second}",
        f"/api/devmetrics/{world.forecast}",
    ]


# ----------------------------------------------------------------------------- an M5 candidate result's shape is read


def test_s1_an_inconclusive_report_is_read_as_the_store_holds_it(world: World, client: TestClient) -> None:
    doc = stored(world.paths, world.first)
    assert doc["verdict"] == "inconclusive" and doc["baseline_candidate"] is None
    body = get(client, "/api/evaluations")
    assert body["store"] == "present" and body["total"]["value"] == 2 and body["refused"]["value"] == 0
    items = by(body["items"], "report")
    # newest first, by the report's own creation time
    assert [i["report"] for i in body["items"]] == [world.second, world.first]
    item = items[world.first]
    assert item["integrity"] == "verified" and item["problem"] is None
    assert item["candidate"] == doc["candidate"] == world.forecast
    assert (item["case"], item["model_id"], item["candidate_state"]) == (
        "forecast_demo",
        "hgb-lag",
        "verified",
    )
    assert item["verdict"] == "inconclusive" and item["baseline"] is None
    assert item["isolation"] == doc["isolation"]
    assert datetime.fromisoformat(item["created_at"]) == WHEN
    assert item["ledger_match"] == "matches"
    known = set(get_args(em.EvaluationReasonCode))
    heads = [text.split(":", 1)[0] if ":" in text else "other" for text in doc["reasons"]]
    # two pending thresholds and two reasons with no known code are stored; each code is shown once
    assert heads.count("threshold_pending") == 2
    assert sum(h not in known or h == "other" for h in heads) == 2
    assert item["reason_codes"] == list(dict.fromkeys(h if h in known else "other" for h in heads))
    assert item["reason_codes"][:3] == ["evidence_missing", "threshold_pending", "slice_too_small"]
    assert item["reason_codes"].count("other") == 1
    assert item["provenance"] == "ledger_backed"
    raw = yaml.safe_load((world.paths.root / "contracts/cases/forecast_demo/evaluation.yaml").read_text())
    assert item["primary_metric"] == raw["primary_metric"]["name"] == "mae"
    value = item["primary_value"]
    recorded = by(doc["metrics"], "name")["mae"]
    assert value["estimate"]["value"] == recorded["value"] == 41.2345678
    assert (value["lower_bound"]["value"], value["upper_bound"]["value"]) == (
        recorded["ci_low"],
        recorded["ci_high"],
    )
    assert value["sample_count"] == recorded["n"] and value["primary"] is True
    assert "acceptance evaluation value" in value["estimate"]["note"]


def test_s1_the_detail_holds_every_metric_the_interval_method_the_slice_verdicts_and_the_ledger(
    world: World, client: TestClient
) -> None:
    doc = stored(world.paths, world.second)
    body = get(client, f"/api/evaluations/{world.second}")
    assert body["item"]["report"] == world.second and body["item"]["baseline"] == world.base
    shown = {(m["metric_name"], m["metric_role"]): m for m in body["metrics"]}
    assert len(shown) == len(doc["metrics"]) == 3
    for recorded in doc["metrics"]:
        base, _, role = recorded["name"].partition(".")
        item = shown[(base, role or "candidate")]
        for field, key in (("estimate", "value"), ("lower_bound", "ci_low"), ("upper_bound", "ci_high")):
            if recorded[key] is None:  # not held: not measured, never 0
                assert item[field]["state"] == "not_measured" and item[field]["value"] is None
                assert item[field]["reason"] == "not_recorded"
            else:
                assert item[field]["value"] == recorded[key]
    assert shown[("average_precision", "baseline")]["upper_bound"]["state"] == "not_measured"
    raw = yaml.safe_load((world.paths.root / "contracts/cases/anomaly_demo/evaluation.yaml").read_text())
    assert body["contract"] == {
        "contract_digest": doc["evaluation_contract"],
        "contract_state": "found",
        "contract_version": raw["version"],
        "ci_method": raw["ci"]["method"],
        "primary_metric": "average_precision",
    }
    assert (body["evaluator"], body["data_manifest_digest"]) == (doc["evaluator"], doc["data_manifest"])
    add_permit(world.paths, "permit-0123456789abcdef", world.first, world.forecast)
    first = get(client, f"/api/evaluations/{world.first}")
    assert first["slices"] == [{"slice_name": "night", "verdict": "inconclusive"}]
    assert [p["permit_id"] for p in first["permits"]] == ["permit-0123456789abcdef"]
    assert [(i["intake_id"], i["intake_state"], i["verdict"]) for i in first["intakes"]] == [
        (world.done, "completed", "inconclusive")
    ]
    assert body["permits"] == [] and body["permits_more"] is False


def test_s1_the_intake_rows_are_the_ledgers_also_a_refused_one_with_no_report(
    world: World, client: TestClient
) -> None:
    body = get(client, "/api/evaluations/intakes")
    assert body["store"] == "present" and body["total"]["value"] == 3 and body["refused"]["value"] == 0
    conn = sqlite3.connect(world.paths.control_db)
    rows = conn.execute(
        "SELECT intake_id, candidate, case_id, state, verdict, refusal, report, holdout_seq, request_seq, attempts"
        " FROM evaluation_intake ORDER BY admitted_at DESC, intake_id"
    ).fetchall()
    conn.close()
    assert [
        (
            i["intake_id"],
            i["candidate"],
            i["case"],
            i["intake_state"],
            i["verdict"],
            i["refusal"],
            i["report"],
            i["holdout_seq"],
            i["request_seq"],
            i["attempts"],
        )
        for i in body["items"]
    ] == rows
    refused = by(body["items"], "intake_id")[world.refused]
    assert (refused["intake_state"], refused["refusal"]) == ("refused", "predictor_error")
    assert refused["verdict"] is None and refused["report"] is None and refused["refused_fields"] == []


def test_s1_only_what_the_owners_development_view_shows_leaves_a_report(
    world: World, client: TestClient
) -> None:
    view = development_view(load_report(world.paths, world.first), report_digest=world.first)
    add_permit(world.paths, "permit-0123456789abcdef", world.first, world.forecast)
    detail = get(client, f"/api/evaluations/{world.first}")
    assert detail["item"]["verdict"] == view["verdict"]
    # the codes as the owner's view lists them (each once, no count); a code off the list is `other`
    known = set(get_args(em.EvaluationReasonCode))
    owners = list(dict.fromkeys(c if c in known else "other" for c in view["reason_codes"]))
    assert detail["item"]["reason_codes"] == owners and "occurrences" not in json.dumps(detail)
    assert [(s["slice_name"], s["verdict"]) for s in detail["slices"]] == [
        (s["name"], s["verdict"]) for s in view["slices"]
    ]
    shown = [
        (
            m["metric_name"] + ("" if m["metric_role"] == "candidate" else "." + m["metric_role"]),
            m["estimate"]["value"],
            m["lower_bound"]["value"],
            m["upper_bound"]["value"],
            m["sample_count"],
        )
        for m in detail["metrics"]
    ]
    assert shown == [(m["name"], m["value"], m["ci_low"], m["ci_high"], m["n"]) for m in view["metrics"]]
    for route in every_route(world):
        text = client.get(route).text
        assert CANARY not in text and CANARY.lower() not in text.lower(), route
        assert str(CANARY_FLOAT) not in text, f"{route}: a slice value"
        assert PREDICTIONS not in text, f"{route}: the digest of the saved predictions"
        assert "request_id" not in text and "approved_by" not in text, route
        assert str(world.paths.root) not in text, route


# ----------------------------------------------------------------------------- view only


def snapshot(root: Path) -> dict[str, tuple[str, int]]:
    out: dict[str, tuple[str, int]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.name.endswith(("-wal", "-shm")):
            out[path.relative_to(root).as_posix()] = (
                hashlib.sha256(path.read_bytes()).hexdigest(),
                path.stat().st_mtime_ns,
            )
    return out


def ledger_dump(paths: FactoryPaths) -> list[str]:
    conn = sqlite3.connect(paths.control_db)
    try:
        return list(conn.iterdump())
    finally:
        conn.close()


def test_s1_reading_changes_no_evidence_and_no_ledger_row(world: World, client: TestClient) -> None:
    get(client, "/api/health")  # the app is up before the snapshot
    before, rows = snapshot(world.paths.root), ledger_dump(world.paths)
    assert any(name.startswith(".factory/reports/evaluation/reports/") for name in before)
    for route in every_route(world):
        get(client, route)
    assert snapshot(world.paths.root) == before
    assert ledger_dump(world.paths) == rows


_OPENED: list[str] | None = None


def _audit(event: str, args: tuple[Any, ...]) -> None:
    if _OPENED is not None and event in ("open", "os.scandir", "os.listdir", "sqlite3.connect"):
        _OPENED.append(f"{event}:{args[0]}")


sys.addaudithook(_audit)


def test_s1_nothing_of_the_operator_area_is_opened_or_listed(world: World, client: TestClient) -> None:
    global _OPENED
    get(client, "/api/health")
    _OPENED = []
    try:
        for route in every_route(world):
            get(client, route)
        seen = list(_OPENED)
    finally:
        _OPENED = None
    # the recorder sees what the readers open (not a blind check)
    assert any(world.first.removeprefix("sha256:") in e for e in seen)
    assert any(e.startswith("sqlite3.connect:") and "control.sqlite" in e for e in seen)
    assert [e for e in seen if "/operator" in e] == []


def test_s1_no_route_runs_admits_issues_or_writes_anything(world: World) -> None:
    # the app as `factory console serve` builds it: the read routes and the console's operations
    app = create_app(world.paths.root, port=PORT, default_static=False, routers=operation_routers())
    try:
        with TestClient(app, base_url=BASE, raise_server_exceptions=False) as client:
            check_view_only(world, client)
    finally:
        app.state.console.close()


def check_view_only(world: World, client: TestClient) -> None:
    paths = client.app.openapi()["paths"]  # type: ignore[attr-defined]
    mine = [p for p in paths if p.startswith(("/api/evaluations", "/api/devmetrics"))]
    assert sorted(mine) == [
        "/api/devmetrics/{digest}",
        "/api/evaluations",
        "/api/evaluations/intakes",
        "/api/evaluations/{report}",
    ]
    assert all(set(paths[p]) == {"get"} for p in mine)
    writes = sorted(p for p, ops in paths.items() if set(ops) & {"post", "put", "patch", "delete"})
    assert writes and all(p.startswith("/api/operations/") for p in writes)
    assert not [p for p in writes if re.search(r"accept|permit|evaluat", p)]
    for route in mine:
        concrete = route.replace("{report}", world.first).replace("{digest}", world.forecast)
        for method in ("post", "put", "delete"):
            assert client.request(method, concrete, headers={"Origin": BASE}).status_code in (403, 405)


def test_s1_the_reader_imports_nothing_that_evaluates_or_approves() -> None:
    tree = ast.parse((SRC / "console/readmodels/evaluations.py").read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported |= {f"{node.module}.{a.name}" for a in node.names} | {str(node.module)}
        elif isinstance(node, ast.Import):
            imported |= {a.name for a in node.names}
    assert "mlops_factory.evaluation.report.reason_codes" in imported
    forbidden = (
        "evaluation.acceptance",
        "evaluation.intake",
        "evaluation.gate",
        "approval",
        "mlflow",
        "policy",
    )
    assert [i for i in imported if any(f in i for f in forbidden)] == []
    source = (SRC / "console/readmodels/evaluations.py").read_text(encoding="utf-8")
    assert not re.search(r"\b(?:INSERT|UPDATE|DELETE|DROP|ATTACH)\b", source)
    assert not re.search(
        r"\.write_(?:bytes|text)\(|os\.(?:remove|rename|replace|unlink)\(|\"w[bt]?\"", source
    )


# ----------------------------------------------------------------------------- one report that cannot be trusted


def put(paths: FactoryPaths, data: bytes, name: str | None = None) -> str:
    digest = name or digest_bytes(data)
    report_path(paths, digest).write_bytes(data)
    return digest


def hexed(n: int) -> str:
    return "sha256:" + f"{n:064x}"


def tampered(paths: FactoryPaths, digest: str, **change: Any) -> bytes:
    return canonical_bytes({**stored(paths, digest), **change})


def test_s1_a_bad_report_is_refused_alone_with_its_reason(
    world: World, client: TestClient, tmp_path: Path
) -> None:
    p = world.paths
    cases: dict[str, str] = {}
    cases[put(p, tampered(p, world.first, verdict="pass"), hexed(1))] = "digest_mismatch"
    cases[put(p, b'{"schema_version": "factory.run/v1"}', hexed(2))] = "schema_mismatch"
    cases[put(p, tampered(p, world.first, extra_field=CANARY), hexed(3))] = "schema_mismatch"
    cases[put(p, tampered(p, world.first, verdict=CANARY), hexed(4))] = "schema_mismatch"
    cases[put(p, tampered(p, world.first, reasons=["note: " + "x" * 5000]), hexed(5))] = "schema_mismatch"
    cases[put(p, tampered(p, world.first, created_at="2026-11-16T09:30:00"), hexed(6))] = "schema_mismatch"
    cases[put(p, b"not json " + CANARY.encode(), hexed(7))] = "unreadable"
    cases[put(p, b"\xff\xfe\x00", hexed(8))] = "unreadable"
    cases[put(p, b"[" * 100_000 + b"]" * 100_000, hexed(9))] = "unreadable"
    infinite = report_path(p, world.first).read_bytes().replace(b"41.2345678", b"1e999")
    assert b"1e999" in infinite
    cases[put(p, infinite, hexed(10))] = "unreadable"
    cases[put(p, b'{"verdict": "pass", "verdict": "fail"}', hexed(11))] = "unreadable"
    cases[put(p, b" " * (evaluations.REPORT_LIMIT + 1), hexed(12))] = "too_large"
    outside = tmp_path / "outside.json"
    outside.write_bytes(report_path(p, world.first).read_bytes())
    report_path(p, hexed(13)).symlink_to(outside)
    cases[hexed(13)] = "symlink_in_path"
    os.mkfifo(report_path(p, hexed(14)))  # opening it for reading would block for ever
    cases[hexed(14)] = "not_a_file"
    report_path(p, hexed(15)).mkdir()
    cases[hexed(15)] = "not_a_file"
    # a temporary file of the writer is not a report
    (evaluations.store_dir(p) / ("f" * 64 + ".tmp.1.2")).write_bytes(b"{}")
    body = get(client, "/api/evaluations")
    items = by(body["items"], "report")
    assert body["total"]["value"] == 2 + len(cases) and body["refused"]["value"] == len(cases)
    assert {d: items[d]["problem"] for d in cases} == cases
    for digest, problem in cases.items():
        item = items[digest]
        assert item["integrity"] == "refused", problem
        shown = {k: v for k, v in item.items() if v not in (None, False)}
        assert set(shown) == {"report", "integrity", "problem", "source_ids"}, (problem, shown)
        detail = get(client, f"/api/evaluations/{digest}")
        assert detail["item"]["problem"] == problem
        assert detail["metrics"] is None and detail["slices"] is None and detail["contract"] is None
    assert [items[d]["integrity"] for d in (world.first, world.second)] == ["verified", "verified"]
    assert CANARY not in json.dumps(body)


@pytest.mark.parametrize("level", [".factory", ".factory/reports", ".factory/reports/evaluation", "store"])
def test_s1_a_linked_directory_on_the_way_refuses_the_store_not_the_request(
    world: World, tmp_path: Path, level: str
) -> None:
    target = evaluations.store_dir(world.paths) if level == "store" else world.paths.root / level
    moved = tmp_path / "moved"
    target.rename(moved)
    target.symlink_to(moved, target_is_directory=True)
    for c in open_client(world.paths):
        body = get(c, "/api/evaluations")
        assert (body["store"], body["problem"], body["items"]) == ("refused", "symlink_in_path", None)
        assert body["total"]["state"] == "not_measured" and body["total"]["value"] is None
        assert body["refused"]["value"] is None and body["scanned"]["value"] is None
        detail = get(c, f"/api/evaluations/{world.first}")
        assert detail["item"]["integrity"] == "refused" and detail["item"]["problem"] == "symlink_in_path"
        assert detail["item"]["verdict"] is None and detail["metrics"] is None
        intakes = c.get("/api/evaluations/intakes")
        assert intakes.status_code == 200
        if level == ".factory":  # the ledger lies below the same link
            assert intakes.json()["store"] == "refused" and intakes.json()["items"] is None
        else:
            assert intakes.json()["store"] == "present"


def test_s1_a_store_that_is_not_there_or_not_a_directory_is_said(world: World) -> None:
    directory = evaluations.store_dir(world.paths)
    shutil.rmtree(directory)
    for c in open_client(world.paths):
        body = get(c, "/api/evaluations")
        assert (body["store"], body["problem"], body["items"], body["total"]["value"]) == (
            "missing",
            None,
            None,
            None,
        )
        assert (body["not_listed"], body["beyond_window"]) == (None, False)
        # the ledger still names the first report: a refused item, never a dead link; an unnamed one is 404
        named = get(c, f"/api/evaluations/{world.first}")
        assert named["item"]["problem"] == "missing" and named["intakes"][0]["intake_id"] == world.done
        assert get(c, "/api/evaluations/" + hexed(99), 404)["error"] == "not_found"
        directory.write_text("a file", encoding="utf-8")
        body = get(c, "/api/evaluations")
        assert (body["store"], body["problem"], body["items"]) == ("refused", "not_a_directory", None)


def test_s1_a_report_that_is_gone_and_a_ledger_that_cannot_say_is_503_and_without_any_ledger_404(
    world: World,
) -> None:
    report_path(world.paths, world.first).unlink()
    for c in open_client(world.paths):
        assert get(c, f"/api/evaluations/{world.first}")["item"]["problem"] == "missing"
        world.paths.control_db.write_bytes(b"not a database")
        assert get(c, f"/api/evaluations/{world.first}", 503)["error"] == "report_unavailable"
        for suffix in ("", "-wal", "-shm"):
            world.paths.control_db.with_name(world.paths.control_db.name + suffix).unlink(missing_ok=True)
        assert get(c, f"/api/evaluations/{world.first}", 404)["error"] == "not_found"


def test_s1_ids_of_another_shape_and_queries_of_a_detail_are_refused(
    client: TestClient, world: World
) -> None:
    for bad in ("not-a-digest", "sha256:abc", "sha256:" + "A" * 64, "sha256:" + "0" * 65):
        assert client.get(f"/api/evaluations/{bad}").status_code == 422, bad
        assert client.get(f"/api/devmetrics/{bad}").status_code == 422, bad
    assert client.get(f"/api/evaluations/{world.first}?project=forecast_demo").status_code == 422
    assert client.get("/api/evaluations?verdict=pass").status_code == 422
    assert client.get("/api/evaluations?limit=101").status_code == 422
    assert client.get("/api/evaluations/intakes?model=iforest").status_code == 422
    assert get(client, "/api/evaluations/" + hexed(77), 404)["reasons"] == ["no such report"]


def test_s1_extreme_times_and_numbers_are_safe(world: World, client: TestClient) -> None:
    shown: dict[str, str] = {}
    for year in (1, 1969, 2101, 9999):
        digest, _ = make_report(
            world.paths, "forecast_demo", world.forecast, created=datetime(year, 6, 1, tzinfo=UTC)
        )
        shown[digest] = str(year)
    huge = stored(world.paths, world.first)
    huge["metrics"][0]["n"] = 10**30
    model = EvaluationReport.model_validate(huge)
    big = save_report(world.paths, model)
    overflow = put(
        world.paths, tampered(world.paths, world.first, created_at="9999-12-31T23:59:59-12:00"), hexed(1)
    )
    body = get(client, "/api/evaluations")
    items = by(body["items"], "report")
    for digest, year in shown.items():
        assert items[digest]["integrity"] == "verified" and items[digest]["created_at"] is None, year
        get(client, f"/api/evaluations/{digest}")
    assert items[big]["primary_value"]["sample_count"] is None  # not a count, never cut to another number
    assert items[big]["primary_value"]["estimate"]["state"] == "measured"
    assert items[overflow]["integrity"] == "refused"


def test_s1_a_report_of_an_unknown_candidate_or_contract_says_what_is_not_known(
    world: World, client: TestClient
) -> None:
    digest, report = make_report(world.paths, "forecast_demo", hexed(5))
    doc = report.model_dump(mode="python")
    doc.update(
        evaluation_contract=hexed(6),
        metrics=[{"name": "secret_card_4111111111111111", "value": 0.5, "n": 1}],
        slices=[{"name": "customer_0901234567", "metrics": [], "verdict": "fail"}],
    )
    odd = save_report(world.paths, EvaluationReport.model_validate(doc))
    items = by(get(client, "/api/evaluations")["items"], "report")
    assert (items[digest]["candidate_state"], items[digest]["case"], items[digest]["model_id"]) == (
        "not_found",
        None,
        None,
    )
    assert items[odd]["contract_state"] == "not_found"
    assert items[odd]["primary_metric"] is None and items[odd]["primary_value"] is None
    detail = get(client, f"/api/evaluations/{odd}")
    assert detail["metrics"][0]["primary"] is None
    assert vocab.TEXT_MARKER.fullmatch(detail["metrics"][0]["metric_name"])
    assert vocab.TEXT_MARKER.fullmatch(detail["slices"][0]["slice_name"])
    assert "4111111111111111" not in json.dumps(detail) and "0901234567" not in json.dumps(detail)
    # a contract file that cannot be read: not "not found", it is not known
    (world.paths.root / "contracts/cases/nlp_demo/evaluation.yaml").write_text("{", encoding="utf-8")
    items = by(get(client, "/api/evaluations")["items"], "report")
    assert items[odd]["contract_state"] == "unreadable" and items[world.first]["contract_state"] == "found"
    # a history contract is found too
    history = world.paths.root / "contracts/cases/anomaly_demo/history/evaluation.v1.yaml"
    old = load_document(history)
    doc.update(evaluation_contract=old.content_digest())
    older = save_report(world.paths, EvaluationReport.model_validate(doc))
    assert get(client, f"/api/evaluations/{older}")["contract"]["contract_state"] == "found"


def test_s1_a_candidate_document_that_does_not_verify_attributes_nothing(
    world: World, client: TestClient
) -> None:
    hexd = world.forecast.removeprefix("sha256:")
    path = world.paths.lineage / "docs" / "candidate-v1" / f"{hexd}.json"
    path.write_bytes(path.read_bytes() + b" ")
    item = by(get(client, "/api/evaluations")["items"], "report")[world.first]
    assert (item["candidate_state"], item["case"], item["model_id"]) == ("digest_mismatch", None, None)
    assert item["integrity"] == "verified" and item["verdict"] == "inconclusive"


def test_s1_candidate_documents_that_cannot_be_scanned_attribute_nothing_and_are_not_a_404(
    world: World, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("no")

    monkeypatch.setattr(candidates, "scan", broken)
    items = by(get(client, "/api/evaluations")["items"], "report")
    assert items[world.first]["candidate_state"] == "not_read" and items[world.first]["case"] is None
    assert items[world.first]["verdict"] == "inconclusive"
    assert get(client, f"/api/devmetrics/{world.forecast}", 503)["error"] == "candidate_unavailable"


def test_s1_a_link_on_the_way_to_the_candidate_documents_reads_none_of_them(
    world: World, tmp_path: Path
) -> None:
    docs = world.paths.lineage / "docs"
    docs.rename(tmp_path / "docs")
    docs.symlink_to(tmp_path / "docs", target_is_directory=True)
    for c in open_client(world.paths):
        items = by(get(c, "/api/evaluations")["items"], "report")
        item = items[world.first]
        assert (item["candidate_state"], item["case"], item["model_id"]) == ("not_read", None, None)
        assert item["integrity"] == "verified"
        assert get(c, f"/api/devmetrics/{world.forecast}", 503)["error"] == "candidate_unavailable"
        model_total_is_not_known(c)


FORECAST_MODEL = "/api/evaluations/intakes?project=forecast_demo&model=hgb-lag"


def model_total_is_not_known(client: TestClient) -> None:
    body = get(client, FORECAST_MODEL)
    assert body["total"]["state"] == "not_measured" and body["total"]["value"] is None
    assert body["total"]["note"] == "the candidate documents cannot be read"
    assert body["scope"]["applied"] == "partial"
    assert "candidate_scan" in body["scope"]["unfiltered_sections"]


def candidate_path(paths: FactoryPaths, digest: str) -> Path:
    return paths.lineage / "docs" / "candidate-v1" / f"{digest.removeprefix('sha256:')}.json"


def test_s1_readable_candidate_documents_give_a_measured_total_for_a_model(
    world: World, client: TestClient
) -> None:
    body = get(client, FORECAST_MODEL)
    assert (body["total"]["value"], body["scope"]["applied"]) == (1, "filtered")
    assert get(client, "/api/devmetrics/" + hexed(5), 404)["error"] == "not_found"


@pytest.mark.skipif(os.geteuid() == 0, reason="the superuser reads whatever the mode says")
@pytest.mark.parametrize("what", ["the directory", "the directory above", "the document"])
def test_s1_a_candidate_document_that_cannot_be_read_is_unreadable_never_absent(
    world: World, what: str
) -> None:
    document = candidate_path(world.paths, world.forecast)
    target = {
        "the directory": document.parent,
        "the directory above": document.parent.parent,
        "the document": document,
    }[what]
    mode = target.stat().st_mode
    target.chmod(0)
    try:
        for c in open_client(world.paths):
            item = by(get(c, "/api/evaluations")["items"], "report")[world.first]
            assert (item["candidate_state"], item["case"], item["model_id"]) == ("unreadable", None, None)
            assert item["integrity"] == "verified" and item["verdict"] == "inconclusive"
            detail = get(c, f"/api/evaluations/{world.first}")
            assert detail["item"]["candidate_state"] == "unreadable"
            assert get(c, f"/api/devmetrics/{world.forecast}", 503)["error"] == "candidate_unavailable"
            model_total_is_not_known(c)
            # without a model nothing rests on the documents: the ledger's own rows are counted
            whole = get(c, "/api/evaluations/intakes?project=forecast_demo")
            assert whole["total"]["value"] == 1
    finally:
        target.chmod(mode)


@pytest.mark.parametrize("what", ["a link", "a pipe", "a directory"])
def test_s1_a_candidate_entry_that_is_not_a_regular_file_is_not_read_and_not_absent(
    world: World, tmp_path: Path, what: str
) -> None:
    document = candidate_path(world.paths, world.forecast)
    moved = tmp_path / "candidate.json"
    document.rename(moved)
    if what == "a link":
        document.symlink_to(moved)
    elif what == "a pipe":
        os.mkfifo(document)
    else:
        document.mkdir()
    for c in open_client(world.paths):
        item = by(get(c, "/api/evaluations")["items"], "report")[world.first]
        assert (item["candidate_state"], item["case"]) == ("not_read", None)
        assert get(c, f"/api/devmetrics/{world.forecast}", 503)["error"] == "candidate_unavailable"
        model_total_is_not_known(c)
        # another candidate is read as before, and one nobody stored is not found
        others = by(get(c, "/api/evaluations")["items"], "report")
        assert others[world.second]["candidate_state"] == "verified"


def test_s1_one_bad_value_of_a_permit_is_refused_alone(world: World, client: TestClient) -> None:
    add_permit(world.paths, "permit-0123456789abcdef", world.first, world.forecast)
    sql(world.paths, "DROP TRIGGER release_permits_no_update")
    sql(world.paths, "UPDATE release_permits SET issued_at = ?, case_id = x'00'", (CANARY,))
    detail = get(client, f"/api/evaluations/{world.first}")
    [permit] = detail["permits"]
    assert sorted(permit["refused_fields"]) == ["case", "issued_at"]
    assert permit["issued_at"] is None and permit["case"] is None
    assert permit["permit_id"] == "permit-0123456789abcdef" and permit["candidate"] == world.forecast
    assert CANARY not in json.dumps(detail)


def test_s1_a_model_name_off_the_list_is_a_marker(world: World, client: TestClient) -> None:
    candidate = write_candidate(world.paths, "forecast_demo", "customer-4111111111111111")
    digest, _ = make_report(world.paths, "forecast_demo", candidate)
    item = by(get(client, "/api/evaluations")["items"], "report")[digest]
    assert vocab.TEXT_MARKER.fullmatch(item["model_id"])


# ----------------------------------------------------------------------------- the ledger


@pytest.mark.parametrize(
    ("how", "state", "problem"),
    [
        ("missing", "missing", None),
        ("link", "refused", "symlink_in_path"),
        ("pipe", "refused", "not_a_file"),
        ("sidecar", "refused", "not_a_file"),
        ("sidecar_link", "refused", "symlink_in_path"),
        ("garbage", "unreadable", "unreadable"),
        ("no_table", "unreadable", "unreadable"),
    ],
)
def test_s1_a_ledger_that_cannot_be_read_gives_a_null_list_and_keeps_the_reports(
    world: World, tmp_path: Path, how: str, state: str, problem: str | None
) -> None:
    db = world.paths.control_db
    for c in open_client(world.paths):
        for suffix in ("-wal", "-shm"):
            db.with_name(db.name + suffix).unlink(missing_ok=True)
        if how == "missing":
            db.unlink()
        elif how == "link":
            db.rename(tmp_path / "moved.sqlite")
            db.symlink_to(tmp_path / "moved.sqlite")
        elif how == "pipe":
            db.unlink()
            os.mkfifo(db)
        elif how == "sidecar":
            os.mkfifo(db.with_name(db.name + "-wal"))
        elif how == "sidecar_link":
            db.with_name(db.name + "-journal").symlink_to(tmp_path / "nowhere")
        elif how == "garbage":
            db.write_bytes(b"garbage" * 100)
        else:
            db.unlink()
            sqlite3.connect(db).execute("CREATE TABLE other (a)").connection.close()
        body = get(c, "/api/evaluations/intakes")
        assert (body["store"], body["problem"], body["items"]) == (state, problem, None), how
        assert body["total"]["value"] is None and body["refused"]["value"] is None
        reports = get(c, "/api/evaluations")
        assert reports["store"] == "present" and reports["total"]["value"] == 2
        assert {i["ledger_match"] for i in reports["items"]} == {"unavailable"}
        detail = get(c, f"/api/evaluations/{world.first}")
        assert detail["item"]["verdict"] == "inconclusive"
        assert detail["intakes"] is None and detail["permits"] is None


def insert_intake(paths: FactoryPaths, n: int, **values: Any) -> None:
    row: dict[str, Any] = {
        "intake_id": f"eval-{n:016x}",
        "candidate": hexed(n),
        "evaluation_contract": hexed(n + 100),
        "case_id": "forecast_demo",
        "request_id": f"req-{n}",
        "holdout": hexed(n + 200),
        "holdout_seq": 1,
        "request_seq": 1,
        "baseline_candidate": None,
        "evaluator": hexed(n + 300),
        "inputs_json": "{}",
        "state": "completed",
        "attempts": 1,
        "report": hexed(n + 400),
        "verdict": "pass",
        "refusal": None,
        "admitted_at": f"2026-01-01T00:00:{n:02d}Z",
        "updated_at": "2026-01-01T00:00:00Z",
        **values,
    }
    columns, marks, args = [], [], []
    for column, value in row.items():
        columns.append(column)
        if isinstance(value, str) and value.startswith("sql:"):
            marks.append(value.removeprefix("sql:"))
        else:
            marks.append("?")
            args.append(value)
    sql(
        paths,
        f"INSERT INTO evaluation_intake ({', '.join(columns)}) VALUES ({', '.join(marks)})",
        tuple(args),
        unchecked=True,
    )


BAD_VALUES: list[tuple[str, str, Any]] = [
    ("candidate", "candidate", "sql:CAST(x'fffe' AS TEXT)"),
    ("candidate", "candidate", "x" * 5000),
    ("candidate", "candidate", "sql:x'0102'"),
    ("case_id", "case", CANARY),
    ("verdict", "verdict", CANARY + "verdict"),
    ("holdout_seq", "holdout_seq", 11),
    ("request_seq", "request_seq", "two"),
    ("attempts", "attempts", -1),
    ("report", "report", "sql:x'00'"),
    ("admitted_at", "admitted_at", "9999-12-31T23:59:59+00:00"),
    ("admitted_at", "admitted_at", "yesterday " + CANARY),
    ("updated_at", "updated_at", 5),
    ("updated_at", "updated_at", "2026-01-01T00:00:00Z" + " " * 400),
    ("evaluator", "evaluator", "sql:CAST(x'c328' AS TEXT)"),
]


@pytest.mark.parametrize(("column", "field", "value"), BAD_VALUES)
def test_s1_one_bad_stored_value_refuses_that_field_only(
    world: World, column: str, field: str, value: Any
) -> None:
    insert_intake(world.paths, 9, **{column: value})
    for c in open_client(world.paths):
        body = get(c, "/api/evaluations/intakes")
        assert body["store"] == "present" and body["total"]["value"] == 4
        assert body["refused"]["value"] == 1
        items = {i["intake_id"]: i for i in body["items"]}
        bad = items[f"eval-{9:016x}"]
        assert bad["refused_fields"] == [field] and bad[field] is None
        # the other values of the row, and the other rows, are shown
        assert sum(bad[k] is not None for k in ("candidate", "intake_state", "evaluator", "attempts")) >= 3
        assert items[world.done]["refused_fields"] == [] and items[world.done]["verdict"] == "inconclusive"
        assert CANARY not in json.dumps(body)
        get(c, "/api/evaluations")


def test_s1_unknown_words_are_other_and_values_of_another_shape_are_markers(world: World) -> None:
    insert_intake(
        world.paths,
        9,
        intake_id=CANARY + "id",
        candidate=CANARY + "candidate",
        state=CANARY + "state",
        refusal=CANARY + "refusal",
        verdict=None,
        report=None,
        admitted_at="2026-02-01T00:00:00",
    )
    for c in open_client(world.paths):
        body = get(c, "/api/evaluations/intakes")
        item = next(i for i in body["items"] if i["intake_state"] == "other")
        assert item["refusal"] == "other" and item["refused_fields"] == []
        assert vocab.TEXT_MARKER.fullmatch(item["intake_id"])
        assert vocab.TEXT_MARKER.fullmatch(item["candidate"])
        assert item["verdict"] is None and item["report"] is None
        assert item["admitted_at"].startswith("2026-02-01T00:00:00")  # a time with no zone is read as UTC
        assert CANARY not in json.dumps(body)


def test_s1_the_ledger_match_compares_the_two_records_only(world: World) -> None:
    named, _ = make_report(
        world.paths, "forecast_demo", world.forecast, created=datetime(2026, 12, 1, tzinfo=UTC)
    )
    insert_intake(world.paths, 9, candidate=world.forecast, report=named, verdict="fail")
    lonely, _ = make_report(
        world.paths, "forecast_demo", world.forecast, created=datetime(2026, 12, 2, tzinfo=UTC)
    )
    for c in open_client(world.paths):
        items = by(get(c, "/api/evaluations")["items"], "report")
        assert items[named]["ledger_match"] == "differs" and items[named]["verdict"] == "inconclusive"
        assert items[lonely]["ledger_match"] == "not_named"
        assert items[world.first]["ledger_match"] == "matches"


# ----------------------------------------------------------------------------- what stands behind a report

EVALUATOR = "sha256:" + "e" * 64
ACCEPTANCE = "acceptance evaluation value: computed by the evaluator on the acceptance split"
UNBACKED = "recorded value of a report that no matching ledger row backs: who computed it is not known"
HOOK = "recorded value of a report that records a test hook: not current acceptance evidence"


def shown_of(client: TestClient, digest: str) -> tuple[str, str, set[str]]:
    """(ledger match, provenance, the notes of every measured value) of one report, in list and detail."""
    item = by(get(client, "/api/evaluations")["items"], "report")[digest]
    detail = get(client, f"/api/evaluations/{digest}")
    assert (detail["item"]["ledger_match"], detail["item"]["provenance"]) == (
        item["ledger_match"],
        item["provenance"],
    )
    values = [item["primary_value"], detail["item"]["primary_value"], *detail["metrics"]]
    notes = {
        v[field]["note"]
        for v in values
        for field in ("estimate", "lower_bound", "upper_bound")
        if v[field]["state"] == "measured"
    }
    return item["ledger_match"], item["provenance"], notes


def test_s1_a_report_written_by_hand_is_not_said_to_be_the_evaluators(world: World) -> None:
    # a report whose content matches its name, with a `pass`, that no intake row names
    forged = {
        **stored(world.paths, world.first),
        "verdict": "pass",
        "reasons": ["floor_met: written by hand"],
    }
    digest = save_report(world.paths, EvaluationReport.model_validate(forged))
    for c in open_client(world.paths):
        assert shown_of(c, digest) == ("not_named", "not_backed", {UNBACKED})
        item = by(get(c, "/api/evaluations")["items"], "report")[digest]
        assert (item["integrity"], item["verdict"]) == ("verified", "pass")
        assert ACCEPTANCE not in c.get(f"/api/evaluations/{digest}").text
        assert shown_of(c, world.first) == ("matches", "ledger_backed", {ACCEPTANCE})


def test_s1_a_report_that_records_a_test_hook_is_never_backed(world: World) -> None:
    digest, report = make_report(
        world.paths,
        "forecast_demo",
        write_candidate(world.paths, "forecast_demo", "ridge"),
        notes=("test_hook: evaluated with a non-default loader; never current acceptance evidence",),
        created=datetime(2026, 12, 1, tzinfo=UTC),
    )
    record_intake(world.paths, report, report.candidate, case="forecast_demo", request="req-hook", n=4)
    for c in open_client(world.paths):
        assert shown_of(c, digest) == ("matches", "test_hook", {HOOK})


def test_s1_a_report_with_a_ledger_that_cannot_be_read_is_not_backed(world: World) -> None:
    for c in open_client(world.paths):
        get(c, "/api/health")
        for suffix in ("-wal", "-shm"):
            world.paths.control_db.with_name(world.paths.control_db.name + suffix).unlink(missing_ok=True)
        world.paths.control_db.write_bytes(b"not a database")
        assert shown_of(c, world.first) == ("unavailable", "not_backed", {UNBACKED})


def test_s1_the_pass_of_a_baseline_on_its_floor_is_read_as_recorded(world: World) -> None:
    # the other M5 shape (ADR-0065): the anomaly baseline's `pass` on its floor, with no baseline
    digest, report = make_report(
        world.paths,
        "anomaly_demo",
        write_candidate(world.paths, "anomaly_demo", "robust-distance", note="initial"),
        verdict="pass",
        reasons=("floor_met: the interval of the primary metric is above the floor",),
        complete=True,
        created=datetime(2026, 11, 18, tzinfo=UTC),
    )
    record_intake(world.paths, report, report.candidate, case="anomaly_demo", request="req-floor", n=5)
    for c in open_client(world.paths):
        item = by(get(c, "/api/evaluations")["items"], "report")[digest]
        assert (item["verdict"], item["baseline"], item["case"]) == ("pass", None, "anomaly_demo")
        assert item["reason_codes"][0] == "floor_met"
        assert shown_of(c, digest)[:2] == ("matches", "ledger_backed")


def agreeing_row(world: World, digest: str, report: EvaluationReport) -> dict[str, Any]:
    return {
        "candidate": report.candidate,
        "evaluation_contract": report.evaluation_contract,
        "case_id": "forecast_demo",
        "baseline_candidate": report.baseline_candidate,
        "evaluator": report.evaluator,
        "state": "completed",
        "report": digest,
        "verdict": report.verdict,
    }


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"candidate": hexed(51)},
        {"verdict": "pass"},
        {"verdict": None},
        {"evaluation_contract": hexed(52)},
        {"evaluator": hexed(53)},
        {"baseline_candidate": hexed(54)},
        {"case_id": "anomaly_demo"},
        {"case_id": CANARY},
        {"state": "running"},
    ],
    ids=lambda change: (
        "-".join(change) + "-" + str(next(iter(change.values()), "agrees"))[:8] if change else "agrees"
    ),
)
@pytest.mark.parametrize("candidate_stored", [True, False])
def test_s1_the_ledger_backs_a_report_only_when_its_row_agrees_in_every_field(
    world: World, change: dict[str, Any], candidate_stored: bool
) -> None:
    # without a candidate document the case is still known from the report's contract
    # a candidate the ledger holds no row of yet (one row for a candidate and a contract)
    candidate = write_candidate(world.paths, "forecast_demo", "ridge") if candidate_stored else hexed(50)
    digest, report = make_report(world.paths, "forecast_demo", candidate)
    insert_intake(world.paths, 9, **{**agreeing_row(world, digest, report), **change})
    for c in open_client(world.paths):
        match, provenance, notes = shown_of(c, digest)
        if change:
            assert (match, provenance, notes) == ("differs", "not_backed", {UNBACKED})
        else:
            assert (match, provenance, notes) == ("matches", "ledger_backed", {ACCEPTANCE})


@pytest.mark.parametrize(
    "second",
    [{"candidate": hexed(61)}, {"candidate": hexed(61), "state": "refused", "verdict": None}],
    ids=["another candidate", "a refused row"],
)
def test_s1_one_row_that_disagrees_is_enough_whatever_another_row_says(
    world: World, second: dict[str, Any]
) -> None:
    for c in open_client(world.paths):
        assert shown_of(c, world.first)[:2] == ("matches", "ledger_backed")
    insert_intake(world.paths, 9, **{**agreeing_row(world, world.first, world.first_report), **second})
    for c in open_client(world.paths):
        assert shown_of(c, world.first)[:2] == ("differs", "not_backed")


# ----------------------------------------------------------------------------- the selection, pages and bounds


def test_s1_a_project_and_a_model_filter_by_the_candidates_own_document(
    world: World, client: TestClient
) -> None:
    body = get(client, "/api/evaluations?project=forecast_demo")
    assert [i["report"] for i in body["items"]] == [world.first]
    assert body["total"]["value"] == 1 and body["scope"]["applied"] == "filtered"
    body = get(client, "/api/evaluations?project=anomaly_demo&model=iforest")
    assert [i["report"] for i in body["items"]] == [world.second]
    assert get(client, "/api/evaluations?project=anomaly_demo&model=robust-distance")["items"] == []
    intakes = get(client, "/api/evaluations/intakes?project=anomaly_demo")
    assert {i["case"] for i in intakes["items"]} == {"anomaly_demo"} and intakes["total"]["value"] == 2
    assert intakes["scope"]["applied"] == "filtered"
    only = get(client, "/api/evaluations/intakes?project=anomaly_demo&model=iforest")
    assert [i["candidate"] for i in only["items"]] == [world.anomaly]
    # a report that cannot be attributed is kept and named, never dropped silently
    put(world.paths, b"garbage", hexed(1))
    body = get(client, "/api/evaluations?project=forecast_demo")
    assert {i["report"] for i in body["items"]} == {world.first, hexed(1)}
    assert body["scope"]["applied"] == "partial"
    assert body["scope"]["unfiltered_sections"] == ["unattributed_candidates"]


def test_s1_a_cut_list_says_so_and_pages_are_bounded(
    world: World, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = get(client, "/api/evaluations?limit=1&offset=1")
    add_permit(world.paths, "permit-0123456789abcdef", world.first, world.forecast)
    assert [i["report"] for i in page["items"]] == [world.first] and page["total"]["value"] == 2
    assert page["truncated"] is False and page["truncation_note"] is None
    assert (page["not_listed"], page["beyond_window"]) == (0, False)
    past = get(client, "/api/evaluations?offset=10")  # past the end of a list that is whole
    assert (past["items"], past["not_listed"], past["beyond_window"]) == ([], 0, False)
    monkeypatch.setattr(evaluations, "SCAN_LIMIT", 1)
    body = get(client, "/api/evaluations")
    assert body["truncated"] is True and body["truncation_note"]
    assert (body["total"]["value"], body["scanned"]["value"], len(body["items"])) == (2, 1, 1)
    assert (body["not_listed"], body["beyond_window"]) == (1, False)
    beyond = get(client, "/api/evaluations?limit=1&offset=1")  # a file is there, but it is not listed
    assert (beyond["items"], beyond["total"]["value"]) == ([], 2)
    assert (beyond["not_listed"], beyond["beyond_window"]) == (1, True)
    none = get(
        client, "/api/evaluations?project=forecast_demo"
    )  # the first page of a selection is not "beyond"
    assert none["beyond_window"] is False and none["truncated"] is True
    chosen = get(client, "/api/evaluations?project=forecast_demo")
    assert chosen["total"]["state"] == "not_measured" and chosen["total"]["value"] is None
    monkeypatch.setattr(evaluations, "MAX_METRICS", 2)
    monkeypatch.setattr(evaluations, "MAX_SLICES", 0)
    detail = get(client, f"/api/evaluations/{world.first}")
    assert (len(detail["metrics"]), detail["metrics_more"]) == (1, False)
    detail = get(client, f"/api/evaluations/{world.second}")
    assert (len(detail["metrics"]), detail["metrics_more"]) == (2, True)
    monkeypatch.setattr(evaluations, "MAX_INTAKES", 0)
    monkeypatch.setattr(evaluations, "MAX_PERMITS", 0)
    detail = get(client, f"/api/evaluations/{world.first}")
    assert (detail["intakes"], detail["intakes_more"]) == ([], True)
    assert (detail["permits"], detail["permits_more"]) == ([], True)
    assert detail["slices_more"] is True


def test_s1_an_empty_store_is_an_empty_list_with_a_measured_zero(tmp_path: Path) -> None:
    paths = make_project(tmp_path / "empty")
    evaluations.store_dir(paths).mkdir(parents=True)
    for c in open_client(paths):
        body = get(c, "/api/evaluations")
        assert (body["store"], body["items"], body["total"]["value"]) == ("present", [], 0)
        assert get(c, "/api/evaluations/intakes")["items"] == []


# ----------------------------------------------------------------------------- the vocabularies are the owners'


def reason_codes_of_the_evaluator() -> set[str]:
    """Every `code:` prefix the gate, the report builder and the evaluator write into a reason."""
    out: set[str] = set()
    for name in ("gate.py", "report.py", "acceptance.py"):
        tree = ast.parse((SRC / "evaluation" / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            # a reason is written as a string (or f-string) that starts with `code: `, in a list or append
            targets: list[ast.expr] = []
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "append"
            ):
                if ast.unparse(node.func.value).split(".")[-1] in (
                    "blocking",
                    "notes",
                    "reasons",
                    "problems",
                ):
                    targets = list(node.args)
            elif isinstance(node, ast.Return) and isinstance(node.value, ast.Tuple):
                targets = list(node.value.elts)
            elif isinstance(node, ast.List | ast.Tuple):
                targets = list(node.elts)
            elif isinstance(node, ast.Dict):  # the isolation notes
                targets = list(node.values)
            elif isinstance(node, ast.IfExp):
                targets = [node.body, node.orelse]
            elif isinstance(node, ast.Assign) and isinstance(node.value, ast.JoinedStr | ast.Constant):
                targets = [node.value]
            for t in targets:
                text = ""
                if isinstance(t, ast.Constant) and isinstance(t.value, str):
                    text = t.value
                elif isinstance(t, ast.JoinedStr) and t.values and isinstance(t.values[0], ast.Constant):
                    text = str(t.values[0].value)
                found = re.match(r"^([a-z_]+): ", text)
                if found:
                    out.add(found.group(1))
        # `sample_problems` returns (code, detail) pairs that become `code: detail`
        out |= {
            n.elts[0].value
            for n in ast.walk(tree)
            if isinstance(n, ast.Tuple)
            and len(n.elts) == 2
            and isinstance(n.elts[0], ast.Constant)
            and n.elts[0].value in ("min_samples", "class_missing", "evidence_missing")
        }
    return out


def test_s1_the_reason_codes_are_the_evaluators() -> None:
    shown = set(get_args(em.EvaluationReasonCode)) - {"other"}
    gate = (SRC / "evaluation" / "gate.py").read_text(encoding="utf-8")
    documented = set(re.findall(r"`([a-z_]+):`", gate.split('"""')[1]))
    assert len(documented) >= 17 and documented <= shown, documented - shown
    found = reason_codes_of_the_evaluator()
    # the codes an evaluator's problem list carries are not reasons of a report
    problems = {
        c
        for c in found
        if c.endswith("_changed")
        or c == "case_not_supported"  # (V16: a record of an old case id: a problem of the evidence)
        or c.startswith(
            ("non_default", "not_from", "evaluator_", "contract_", "report_", "request_", "runtime")
        )
    }
    assert found - problems <= shown, found - problems - shown
    assert shown <= found | documented, shown - found - documented


def refusal_codes_of_the_intake() -> set[str]:
    """The first argument of every refusal the intake and the evaluator raise, and the reasons they pass."""
    out: set[str] = set()
    for name in ("intake.py", "acceptance.py"):
        tree = ast.parse((SRC / "evaluation" / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = ast.unparse(node.func)
                if func in ("EvaluationRefused", "super().__init__") and node.args:
                    first = node.args[0]
                    if isinstance(first, ast.Constant) and re.fullmatch(r"[a-z_]+", str(first.value)):
                        out.add(str(first.value))
                if func in ("_intact", "intake.refuse"):
                    out |= {
                        k.value.value
                        for k in node.keywords
                        if k.arg == "reason" and isinstance(k.value, ast.Constant)
                    }
            if isinstance(node, ast.Assign) and any(ast.unparse(t) == "reason" for t in node.targets):
                out |= {
                    c.value
                    for c in ast.walk(node.value)
                    if isinstance(c, ast.Constant) and re.fullmatch(r"[a-z]+_[a-z_]+", str(c.value))
                }
    return out


def test_s1_the_refusal_codes_are_the_intakes() -> None:
    shown = set(get_args(em.EvaluationRefusalCode)) - {"other"}
    owned = refusal_codes_of_the_intake()
    assert len(owned) >= 25
    assert owned == shown, (owned - shown, shown - owned)


def contract_files() -> list[Path]:
    return sorted((ROOT / "contracts" / "cases").glob("*/evaluation.yaml")) + sorted(
        (ROOT / "contracts" / "cases").glob("*/history/evaluation*.yaml")
    )


def test_s1_the_other_vocabularies_are_the_owners() -> None:
    assert set(em.METRIC_NAMES) == set(METRICS)
    slices = {s["name"] for p in contract_files() for s in yaml.safe_load(p.read_text()).get("slices", [])}
    assert set(em.SLICE_NAMES) == slices
    assert set(get_args(em.EvaluationCiMethod)) == set(get_args(CISpec.model_fields["method"].annotation))
    fields = EvaluationReport.model_fields
    assert set(get_args(em.EvaluationVerdict)) == set(get_args(fields["verdict"].annotation))
    assert set(get_args(em.EvaluationIsolation)) == set(get_args(fields["isolation"].annotation))
    assert set(get_args(em.EvaluationIntakeState)) == {*intake_module.STATES, "other"}
    # (V15) the contracts of the _demo ids sit next to the old ones, with the same values
    known = {*caseids.legacy_names(), *caseids.active_case_ids()}
    assert known >= {p.parts[-2] for p in contract_files() if p.parent.name != "history"}


def test_s1_the_response_models_hold_no_field_the_development_view_withholds() -> None:
    names: set[str] = set()
    for model in (
        em.EvaluationReportItem,
        em.EvaluationReportResponse,
        em.EvaluationMetricItem,
        em.EvaluationSliceItem,
        em.EvaluationIntakeItem,
        em.EvaluationPermitRef,
        em.EvaluationContractRef,
    ):
        names |= set(model.model_fields)
    assert not names & {"reasons", "predictions", "request_id", "approved_by", "detail", "outcome", "inputs"}
    assert set(em.EvaluationSliceItem.model_fields) == {"slice_name", "verdict"}
