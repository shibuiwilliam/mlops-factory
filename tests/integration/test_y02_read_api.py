"""Y02-S1 / Y02-S2: the read API on a fixture project, over HTTP (TestClient on loopback).

The fixture is a private copy of the G03 approval template (synthetic anomaly project with frozen
candidates), made with the owning tasks' real APIs: a first release recorded under a permit, more
permits (one revoked), prediction records through the real `PredictionStore` (with distinctive canary
strings where raw data could live), jobs (one failed by timeout, one running), a budget with a
settled charge and the kill switch set, a stored drift report, a registered A/B plan, a Model Card
file and an explanation report for one candidate.

S1: every value an endpoint returns equals the dashboard's value for the same project, compared
against `obs.dashboard.collect.build` (the dashboard's own collected model: no second aggregation
here) and, for counts, against what the test itself recorded.
S2: canary strings seeded in places raw data could live (SMS text and outputs of prediction events,
image bytes, customer history, evaluation labels, a secret-looking token, job payloads, the kill-switch
reason, the actors' tokens) never appear in any response of any endpoint, enumerated from the app's
OpenAPI, as a human and as the agent, nor in error responses.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from mlops_factory.console.app import create_app
from mlops_factory.console.readmodels import vocab
from mlops_factory.console.readmodels.dashboard import ReadModels
from mlops_factory.console.readmodels.models import MAX_PAGE_SIZE
from mlops_factory.obs.dashboard.collect import build
from mlops_factory.paths import FactoryPaths

PORT = 8300
BASE = f"http://127.0.0.1:{PORT}"
ORIGIN = {"Origin": BASE}
CASE = "anomaly_demo"

CANARIES = {
    "sms": "CANARY-SMS-win-a-free-prize-7f3a9c",
    "image": "CANARY-IMAGE-BYTES-91be44",
    "history": "CANARY-CUSTOMER-HISTORY-c0ffee12",
    "label": "CANARY-EVAL-LABEL-5d2e77",
    "secret": "CANARY-SECRET-sk-live-0a1b2c3d4e",
    "payload": "CANARY-JOB-PAYLOAD-33aa21",
    "reason": "CANARY-KILL-REASON-77bb10",
    "output": "CANARY-MODEL-OUTPUT-1e9d00",
}


@dataclass
class World:
    paths: FactoryPaths
    candidates: list[str]
    tokens: dict[str, str]
    release_candidate: str
    release_id: str
    permits: dict[str, str]  # name -> permit id
    revoked: str
    plan_digest: str
    card_digest: str
    reports: tuple[str, ...] = ()  # (Y33) the evaluation reports of the approval fixture's intake


def _drift_report(case: str, release_id: str, candidate: str) -> Any:
    from mlops_factory.monitoring.drift.report import SIGNAL_KINDS, DriftReport, SignalResult, WindowRef

    signals = [
        SignalResult(
            kind=k,
            verdict="ok" if k in ("quality", "operational") else "no_drift",
            n_current=40,
            reasons=["y02 test window"],
        )
        for k in SIGNAL_KINDS
    ]
    end = datetime.now(UTC) - timedelta(hours=1)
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


def _canary_predict(rec: Any, n: int) -> list[str]:
    """One answered request whose input records and outputs carry canary text (the real store)."""
    from mlops_factory.serving.app import InferenceOutcome

    rec._n += 1
    key = f"y02-{n}"
    records = [{"sms_text": CANARIES["sms"], "history": CANARIES["history"], "n": n}]
    outputs = [{"score": 0.5, "note": CANARIES["output"]}]
    res = rec.store.reserve(key, f"req-{key}", records, wait_s=0)
    try:
        rec.store.record(
            InferenceOutcome(
                request_id=f"req-{key}",
                candidate=rec.candidate,
                model_version=1,
                input_digest=res.input_digest,
                n_records=1,
                predictions=outputs,
                latency_ms=3.0 + n,
                reservation=res,
                response_body=json.dumps({"predictions": outputs}).encode(),
            )
        )
    finally:
        rec.store.done(res)
    return [f"{res.prediction_id}.0"]


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> Iterator[World]:
    from mlops_factory.abtest.plan import CASE_DESIGNS, Guardrail, PlannedValue, make_plan
    from mlops_factory.abtest.store import ABStore
    from mlops_factory.control.budget import Budget
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.feedback.replay import VirtualClock
    from mlops_factory.monitoring.drift.report import store_report
    from mlops_factory.testing.kits import feedback as fkit
    from mlops_factory.testing.kits.approval import shared_template
    from mlops_factory.testing.kits.release import release_world

    template = shared_template(tmp_path_factory)
    dest = tmp_path_factory.mktemp("y02-world")
    rw = release_world(template, dest, router=False)
    try:
        paths = rw.paths
        a, b, c = rw.candidates
        record = rw.record_first_release(a)
        permits = {"for_b": rw.approve(b), "for_c": rw.approve(c)}
        rw.revoke(permits["for_c"])
        rw.approval.clock.t = datetime.now(UTC)  # the template's clock is in the past: its permits expired
        permits["fresh"] = rw.approve(b)

        clock = VirtualClock(datetime.now(UTC) - timedelta(hours=1))
        rec = fkit.Recorder(paths, CASE, a, clock, release_id=record.release_id)
        for n in range(3):
            _canary_predict(rec, n)
        rec.fail(1)
        rec.close()

        t0 = datetime(2026, 11, 17, 8, 0, tzinfo=UTC)
        tick = {"t": t0}
        with Ledger(paths.control_db, clock=lambda: tick["t"]) as led:
            budget = Budget(led)
            budget.set_limits(
                "session:claude",
                {"llm_usd_estimated": 10.0},
                source=f"y02 test {CANARIES['secret']} with spaces",
            )
            res = budget.reserve(["session:claude"], {"llm_usd_estimated": 1.0}, key="y02-usd", actor="t")
            budget.settle(res.reservation_id, {"llm_usd_estimated": 0.4}, actor="t")
            payload = {
                "text": CANARIES["sms"],
                "history": CANARIES["history"],
                "payload": CANARIES["payload"],
            }
            for i, outcome in enumerate(("succeeded", "timeout", "running")):
                tick["t"] = t0 + timedelta(minutes=10 * i)
                job, _ = led.submit_job("train", f"y02-job-{i}", payload | {"i": i}, actor="t", case_id=CASE)
                job = led.transition(job.job_id, "reserved", expected_version=job.version, actor="t")
                tick["t"] += timedelta(seconds=20)
                job = led.transition(job.job_id, "running", expected_version=job.version, actor="t")
                if outcome == "running":
                    led.update_fields(job.job_id, expected_version=job.version, actor="t", pid=4242)
                    continue
                tick["t"] += timedelta(seconds=30)
                if outcome == "succeeded":
                    led.transition(
                        job.job_id,
                        "succeeded",
                        expected_version=job.version,
                        actor="t",
                        result_json=json.dumps({"labels": CANARIES["label"]}),
                    )
                else:
                    led.transition(
                        job.job_id, "failed", expected_version=job.version, actor="t", failure_class="timeout"
                    )
            Budget(led).set_flag("stop", "1", actor="operator", reason=CANARIES["reason"])

        store_report(paths, _drift_report(CASE, record.release_id, a))
        now = datetime.now(UTC)

        def human(v: float) -> PlannedValue:
            return PlannedValue(value=v, source="human")

        primary = CASE_DESIGNS[CASE].primary
        kind = None if primary is None else primary.kind
        plan = make_plan(
            experiment_id="y02-ab",
            case=CASE,
            salt="y02-salt",
            starts_at=now - timedelta(minutes=5),
            ends_at=now + timedelta(days=3),
            created_at=now - timedelta(minutes=5),
            evidence="online",
            baseline=None if kind is None else human(0.1 if kind == "conversion" else 1.0),
            mde=None if kind is None else human(0.05 if kind == "conversion" else 0.5),
            candidates=(a, b),
            guardrails=[Guardrail(name="fallback_rate", max_value=human(0.1))],
        )
        with ABStore.for_paths(paths) as ab:
            plan_digest = ab.register_plan(plan)

        # a Model Card file for the released candidate (its path rule is the lineage's own)
        from mlops_factory.lineage.freeze import load_candidate
        from mlops_factory.lineage.model_card import card_path

        card = card_path(paths, load_candidate(paths, a))
        card.parent.mkdir(parents=True, exist_ok=True)
        card.write_text("# Model Card\n" + CANARIES["secret"] + "\n", encoding="utf-8")
        from mlops_factory.canonical import canonical_bytes

        report = canonical_bytes({"candidate": a, "status": "faithful", "importance": CANARIES["history"]})
        edir = paths.lineage / "docs" / "explanation.report-v1"
        edir.mkdir(parents=True, exist_ok=True)
        (edir / (hashlib.sha256(report).hexdigest() + ".json")).write_bytes(report)

        # raw data on disk, where the factory keeps (or must never expose) it
        for rel, data in (
            (".factory/data/raw/sms/messages.csv", f"text,label\n{CANARIES['sms']},spam\n".encode()),
            (".factory/data/raw/images/img-0001.png", b"\x89PNG\r\n" + CANARIES["image"].encode()),
            (".factory/data/raw/customers/history.csv", CANARIES["history"].encode()),
            (".factory/operator/acceptance/labels.csv", CANARIES["label"].encode()),
            (".factory/secrets/api-token.txt", CANARIES["secret"].encode()),
        ):
            f = paths.root / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(data)

        tokens = {
            "human": rw.approval.tokens["operator"],
            "agent": rw.approval.tokens["claude"],
            "service": rw.approval.tokens["svc"],
        }
        card_digest = "sha256:" + hashlib.sha256(card.read_bytes()).hexdigest()
        yield World(
            paths,
            list(rw.candidates),
            tokens,
            a,
            record.release_id,
            permits,
            permits["for_c"],
            plan_digest,
            card_digest,
            tuple(rw.approval.reports),
        )
    finally:
        rw.close()


@pytest.fixture(scope="module")
def collected(world: World) -> Any:
    """The dashboard's own collected model of the fixture (the oracle of S1)."""
    return build(world.paths)


@pytest.fixture(scope="module")
def dashboard(collected: Any) -> dict[str, Any]:
    return collected.as_dict()  # type: ignore[no-any-return]


@pytest.fixture(scope="module")
def app(world: World, collected: Any) -> Iterator[Any]:
    """The console app whose read models are given the oracle's own dashboard object: the dashboard's
    label rows hold the snapshot time, so two builds never have the same ids. Whether the real build
    is what is served by default is `test_the_default_build_serves_the_same_rows`."""
    app = create_app(world.paths.root, port=PORT)
    app.state.read_models = ReadModels(world.paths, ttl_s=1e9, builder=lambda _p: collected)
    yield app
    app.state.console.close()


@pytest.fixture(scope="module")
def live_app(world: World) -> Iterator[Any]:
    app = create_app(world.paths.root, port=PORT)
    yield app
    app.state.console.close()


def open_client(app: Any, _who: str | None = None) -> TestClient:
    """A client of the console: there is no login (ADR-0073), reading is open and the same for everybody.
    (`_who` only keeps the two readers of these tests, "human" and "agent", apart in their messages.)"""
    return TestClient(app, base_url=BASE, raise_server_exceptions=False)


@pytest.fixture(scope="module")
def human(app: Any, world: World) -> Iterator[TestClient]:
    with open_client(app, "human") as c:
        yield c


@pytest.fixture(scope="module")
def agent(app: Any, world: World) -> Iterator[TestClient]:
    with open_client(app, "agent") as c:
        yield c


def get(client: TestClient, path: str, **params: Any) -> dict[str, Any]:
    r = client.get(path, params=params)
    assert r.status_code == 200, (path, r.status_code, r.text[:300])
    body: dict[str, Any] = r.json()
    return body


def all_pages(client: TestClient, path: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    offset = 0
    while True:
        page = get(client, path, limit=MAX_PAGE_SIZE, offset=offset)
        out += page["items"]
        offset += MAX_PAGE_SIZE
        if offset >= (page["total"]["value"] or 0):
            return out


# ----------------------------------------------------------------------------- S1: equal to the dashboard


def dash_rows(dash: dict[str, Any], *sections: str) -> list[dict[str, Any]]:
    return [r for s in sections for r in dash["sections"][s]]


def expected_measure(v: dict[str, Any]) -> dict[str, Any]:
    """The dashboard value as the console must show it (the dashboard's state is the reason)."""
    ok = v["state"] == "measured"
    return {
        "metric": v["metric"],
        "state": "measured" if ok else "not_measured",
        "reason": None if ok else v["state"],
        "value": v["value"],
        "unit": v["unit"],
        "n": v["n"],
        "simulated": v["simulated"],
        "estimated": v["estimated"],
        "source_ids": v["sources"],
    }


def shown(m: dict[str, Any]) -> dict[str, Any]:
    keep = ("metric", "state", "reason", "value", "unit", "n", "simulated", "estimated", "source_ids")
    return {k: m[k] for k in keep}


MARKER = re.compile(r"text-sha256:[0-9a-f]{16}")
MUST_SHOW = (
    "case",
    "candidate",
    "layer",
    "provenance",
    "release_id",
    "scope",
    "dimension",
    "operation",
    "current",
)


def assert_rows_equal(
    api_rows: list[dict[str, Any]], dash_expected: list[dict[str, Any]], *, skip_dims: tuple[str, ...] = ()
) -> None:
    ids = [r["id"] for r in api_rows]
    assert all(re.fullmatch(r"row-[0-9a-f]{12}", i) for i in ids) and len(set(ids)) == len(ids)
    assert len(api_rows) == len(dash_expected)
    for got, want in zip(api_rows, dash_expected, strict=True):
        assert (got["section"], got["family"], got["provenance"]) == (
            want["section"],
            want["family"],
            want["provenance"],
        )
        # a dimension is the dashboard's label, or its marker when it is not a word of that dimension's
        # vocabulary (a label of an unknown name is not shown at all)
        known = {k: v for k, v in want["labels"].items() if k in vocab.DIM_NAMES}
        assert set(got["dimensions"]) == set(known), got["id"]
        for k, v in known.items():
            if k in skip_dims:
                continue
            api_value = got["dimensions"][k]
            if v is None:
                assert api_value is None, k
            elif k in MUST_SHOW and not MARKER.fullmatch(v):
                assert api_value == v, (k, v, api_value)
            else:
                assert api_value == v or MARKER.fullmatch(api_value), (k, v, api_value)
        assert [shown(m) for m in got["values"]] == [expected_measure(v) for v in want["values"]], got["id"]


def test_inference_values_equal_the_dashboards_and_what_was_recorded(
    human: TestClient, dashboard: dict[str, Any]
) -> None:
    rows = all_pages(human, "/api/inference")
    want = dash_rows(dashboard, "errors", "latency", "records")
    assert_rows_equal(rows, want)
    page = get(human, "/api/inference", limit=100)
    assert page["total"]["value"] == len(want) and page["total"]["state"] == "measured"
    # the truth the test itself recorded: 4 answered attempts, 1 of them an inference error
    live = next(
        r
        for r in rows
        if r["section"] == "errors"
        and r["dimensions"].get("layer") == "worker"
        and r["dimensions"].get("case") == CASE
    )
    by = {m["metric"]: m for m in live["values"]}
    assert by["attempts"]["value"] == 4 and by["inference_errors"]["value"] == 1
    assert by["error_rate"]["value"] == pytest.approx(0.25)
    lat = next(r for r in rows if r["section"] == "latency" and r["dimensions"].get("layer") == "worker")
    p50 = next(m for m in lat["values"] if m["metric"] == "inference_latency_p50")
    assert p50["state"] == "measured" and p50["value"] in (3.0, 4.0, 5.0) and p50["n"] == 3
    assert p50["unit"] == "ms" and p50["source_ids"]
    for m in (v for r in rows for v in r["values"]):
        assert m["source_ids"], m["metric"]


def test_drift_feedback_and_review_rows_equal_the_dashboards(
    human: TestClient, dashboard: dict[str, Any]
) -> None:
    drift = all_pages(human, "/api/drift")
    assert drift, "the fixture stored one drift report"
    assert_rows_equal(drift, dash_rows(dashboard, "drift"))
    feedback_rows = dash_rows(dashboard, "labels", "quality")
    page = get(human, "/api/feedback", limit=100)
    assert_rows_equal(page["items"], feedback_rows)
    review_rows = dash_rows(dashboard, "review")
    page = get(human, "/api/review-queue", limit=100)
    assert_rows_equal(page["items"], review_rows)
    # nothing was labelled or queued in this fixture: unmeasured, never a 0
    assert page["items"] and all(
        m["state"] == "not_measured" and m["value"] is None for r in page["items"] for m in r["values"]
    )


def test_budget_jobs_and_kill_switch_equal_the_dashboards(
    human: TestClient, dashboard: dict[str, Any]
) -> None:
    budget = get(human, "/api/ledger/budget")
    assert_rows_equal(budget["items"], dash_rows(dashboard, "budget"))
    claude = next(r for r in budget["items"] if r["dimensions"].get("scope") == "claude")
    cost = next(m for m in claude["values"] if m["metric"] == "claude_cost_usd")
    assert cost["state"] == "measured" and cost["value"] == pytest.approx(0.4) and cost["estimated"] is True
    limit = next(r for r in budget["items"] if r["dimensions"].get("scope") == "session:claude")
    assert next(m for m in limit["values"] if m["metric"] == "remaining")["value"] == pytest.approx(9.6)

    jobs = get(human, "/api/ledger/jobs", limit=100)
    assert_rows_equal(jobs["aggregates"], dash_rows(dashboard, "queues"))
    aggregates = {m["metric"]: m for r in jobs["aggregates"] for m in r["values"]}
    assert aggregates["jobs"]["value"] == 3 and aggregates["running"]["value"] == 1
    assert aggregates["failed"]["value"] == 1 and aggregates["timeouts"]["value"] == 1
    assert jobs["total"]["value"] == 3 and len(jobs["items"]) == 3
    states = sorted(r["dimensions"]["state"] for r in jobs["items"])
    assert states == ["failed", "running", "succeeded"]
    only = get(human, "/api/ledger/jobs", state="running")
    assert only["total"]["value"] == 1
    (run,) = only["items"]
    assert {m["metric"]: m["value"] for m in run["values"]}["pid"] == 4242
    failed = get(human, "/api/ledger/jobs", state="failed")["items"][0]
    exit_code = next(m for m in failed["values"] if m["metric"] == "exit_code")
    assert exit_code["state"] == "not_measured" and exit_code["value"] is None  # no exit code was recorded

    ks = get(human, "/api/kill-switch")
    flag = next(
        v
        for r in dash_rows(dashboard, "budget")
        if r["labels"].get("scope") == "kill_switch"
        for v in r["values"]
    )
    assert shown(ks["kill_switch"]) == expected_measure(flag)
    assert ks["kill_switch"]["value"] == "set"
    assert ks["set_by"]["value"] == "operator" and ks["since"]["state"] == "measured"
    assert (
        ks["last_changed_by"]["value"] == "operator"
        and ks["last_changed_at"]["value"] == ks["since"]["value"]
    )


def test_overview_equals_the_dashboards_and_lists_the_running_process(
    human: TestClient, dashboard: dict[str, Any]
) -> None:
    ov = get(human, "/api/overview")
    assert_rows_equal(ov["jobs"], dash_rows(dashboard, "queues"))
    flag = next(
        v
        for r in dash_rows(dashboard, "budget")
        if r["labels"].get("scope") == "kill_switch"
        for v in r["values"]
    )
    assert shown(ov["kill_switch"]) == expected_measure(flag)
    cost = next(
        r
        for r in dash_rows(dashboard, "budget")
        if r["labels"].get("scope") == "claude" and r["labels"].get("dimension") == "llm_usd_estimated"
    )
    assert [shown(m) for m in ov["claude_cost"]] == [expected_measure(v) for v in cost["values"]]
    assert ov["running_total"]["value"] == 1 and len(ov["running"]) == 1
    assert ov["running"][0]["section"] == "processes"
    assert ov["as_of"] == dashboard["as_of"].replace("Z", "+00:00") or ov["as_of"].startswith(
        dashboard["as_of"][:19]
    )
    assert ov["ledger"]["present"] is True and ov["ledger"]["problem_code"] is None
    assert ov["problems"] == []
    assert {s["id"] for s in ov["sources"]} >= {sid for m in ov["claude_cost"] for sid in m["source_ids"]}


def test_releases_permits_routes_and_experiments(
    human: TestClient, dashboard: dict[str, Any], world: World
) -> None:
    from mlops_factory.runtime import releases as release_history

    rel = get(human, "/api/releases", limit=100)
    assert_rows_equal(rel["items"], dash_rows(dashboard, "releases"))
    history = release_history.history(world.paths, CASE)
    assert len(history) == 1 and rel["total"]["value"] == 1
    (row,) = rel["items"]
    assert row["dimensions"]["candidate"] == world.release_candidate == history[0].candidate
    assert row["dimensions"]["release_id"] == history[0].release_id == world.release_id
    assert row["dimensions"]["permit_id"] == history[0].permit_id
    gen = next(m for m in row["values"] if m["metric"] == "route_generation")
    assert gen["state"] == "measured" and gen["value"] == history[0].route_generation
    # every case has a route row; no route has been published here, and that is "not recorded", not 0
    routes = rel["routes"]
    assert [r["dimensions"]["case"] for r in routes] == [
        "anomaly_demo",
        "fraud_demo",
        "forecast_demo",
        "recommendation_demo",
        "vision_demo",
        "nlp_demo",
    ]
    for r in routes:
        (m,) = r["values"]
        assert m["state"] == "not_measured" and m["reason"] == "not_recorded" and m["value"] is None
    assert rel["operations_active"] == []

    permits = get(human, "/api/releases/permits", limit=100)
    by = {r["dimensions"]["permit_id"]: r for r in permits["items"]}
    assert permits["total"]["value"] == 4 == len(by)
    assert by[history[0].permit_id]["dimensions"]["status"] == "used"  # it admitted the recorded release
    # the template's clock is 2026-11-16: its 24 h permit is over; the one issued now is not
    assert by[world.permits["for_b"]]["dimensions"]["status"] == "expired"
    assert by[world.permits["fresh"]]["dimensions"]["status"] == "active"
    revoked = by[world.revoked]
    assert revoked["dimensions"]["status"] == "revoked" and revoked["dimensions"]["revoked_at"]
    assert by[world.permits["for_b"]]["dimensions"]["candidate"] == world.candidates[1]
    for r in by.values():
        validity = next(m for m in r["values"] if m["metric"] == "validity_s")
        assert validity["state"] == "measured" and validity["value"] > 0
        assert MARKER.fullmatch(r["dimensions"]["approved_by"])  # a name a person chose: only its marker

    ops = get(human, "/api/releases/operations")
    assert ops["items"] == [] and ops["total"]["value"] == 0 and ops["total"]["state"] == "measured"
    exp = get(human, "/api/releases/experiments")
    assert exp["total"]["value"] == 1
    (e,) = exp["items"]
    assert e["dimensions"]["plan_digest"] == world.plan_digest and e["dimensions"]["online"] == "no"
    generation = next(m for m in e["values"] if m["metric"] == "route_generation")
    assert generation["state"] == "not_measured" and generation["reason"] == "not_applicable"


def test_candidates_cases_and_the_candidate_detail(
    human: TestClient, world: World, dashboard: dict[str, Any]
) -> None:
    from mlops_factory.lineage.freeze import load_candidate

    page = get(human, "/api/candidates", limit=100)
    digests = {i["candidate"] for i in page["items"]}
    assert digests >= set(world.candidates) and page["total"]["value"] == len(page["items"])
    released = next(i for i in page["items"] if i["candidate"] == world.release_candidate)
    man = load_candidate(world.paths, world.release_candidate)  # the lineage's own reader is the oracle
    assert released["case"] == man.case == CASE and released["model_id"] == man.model_id
    assert released["integrity"] == "verified" and released["schema_version"] == "factory.candidate/v1"
    assert released["registry_version"]["value"] == man.run.mlflow_model_version
    assert released["registry_model"]["value"] == man.run.mlflow_model_name
    assert (released["inference_backend"]["state"], released["inference_backend"]["value"]) == (
        "measured",
        "legacy",
    )
    assert released["model_card"]["value"] == world.card_digest
    assert (released["explanation"]["value"], released["explanation_reports"]["value"]) == ("faithful", 1)
    other = next(i for i in page["items"] if i["candidate"] == world.candidates[1])
    assert other["model_card"]["state"] == "not_measured" and other["model_card"]["value"] is None
    assert other["explanation"]["state"] == "not_measured" and other["explanation_reports"]["value"] is None

    one = get(human, f"/api/candidates/{world.release_candidate}")
    assert one["item"] == released
    assert get(human, "/api/candidates", case="fraud_demo")["items"] == []
    assert get(human, "/api/candidates", case="fraud_demo")["total"]["value"] == 0

    cases = get(human, "/api/cases")["items"]
    assert [c["case"] for c in cases] == [
        "anomaly_demo",
        "fraud_demo",
        "forecast_demo",
        "recommendation_demo",
        "vision_demo",
        "nlp_demo",
    ]
    anomaly = cases[0]
    assert anomaly["current_candidate"]["value"] == world.release_candidate
    release_row = dash_rows(dashboard, "releases")[0]
    want_gen = next(v for v in release_row["values"] if v["metric"] == "route_generation")
    assert shown(anomaly["route_generation"]) == expected_measure(want_gen)
    assert anomaly["candidate_count"]["value"] == len([i for i in page["items"] if i["case"] == CASE])
    assert anomaly["newest_candidate"]["value"] in digests
    assert anomaly["baseline_model"]["value"] == "robust-distance"
    assert "iforest" in {m["value"] for m in anomaly["comparison_models"]}
    fraud = cases[1]
    assert (
        fraud["current_candidate"]["state"] == "not_measured" and fraud["current_candidate"]["value"] is None
    )
    assert fraud["candidate_count"]["value"] == 0  # the store was read: nothing frozen for fraud
    for c in cases:
        for entry in c["contracts"]:
            assert entry["version"]["value"].startswith("factory.contract.")
            assert entry["digest"]["value"].startswith("sha256:")


def test_pagination_caps_and_refusals_over_http(human: TestClient) -> None:
    page = get(human, "/api/candidates", limit=2)
    assert len(page["items"]) == 2 and page["limit"] == 2 and page["max_limit"] == 100
    rest = get(human, "/api/candidates", limit=2, offset=2)
    assert not {i["candidate"] for i in page["items"]} & {i["candidate"] for i in rest["items"]}
    assert page["total"]["value"] == rest["total"]["value"]
    for query in ({"limit": 101}, {"limit": 0}, {"offset": -1}, {"limit": "many"}, {"bogus": 1}):
        r = human.get("/api/candidates", params=query)
        assert r.status_code == 422 and r.json()["error"] == "invalid_request", query
    assert human.get("/api/candidates/not-a-digest").status_code == 422
    assert human.get("/api/candidates/sha256:" + "0" * 64).status_code == 404


def by_id_sample(client: TestClient, world: World, path: str) -> tuple[str, int]:
    """The concrete path of a route and the status a GET of it must answer. A route of the `by_id` class
    (`scope.ROUTE_CLASSES`) gets a real id where this world has one (a candidate, a case, a release, a
    permit, a job: 200); this world has no pipeline workflow and no improvement request, so those get an id
    of the right shape that names nothing (404: the shape was accepted and nothing was found)."""
    from mlops_factory.console.readmodels.scope import ROUTE_CLASSES

    if "{" not in path:
        return path, 200
    assert ROUTE_CLASSES[path] == "by_id", f"{path}: a templated route that is not addressed by an id"
    job = get(client, "/api/ledger/jobs", limit=1)["items"][0]["dimensions"]["job_id"]
    real = {
        "{digest}": world.release_candidate,
        "{case}": "anomaly_demo",
        "{release}": world.release_id,
        "{permit}": world.permits["fresh"],
        "{job}": job,
        "{report}": world.reports[0],
    }
    unknown = {
        "{workflow}": "pipeline-anomaly_demo-0000000099-0000000099-000000099",
        "{request}": "req-nobody",
        "{loop}": "exploop-req-nobody-1",  # (Y34)
        "{run}": "20261120-3b9f0e2a-6c1d-4f4e-9a57-0d8c2b1e7a10",  # (this world has no quick run)
        "{experiment}": "999999",  # (this world's MLflow store holds neither id)
        "{mlrun}": "0" * 32,
    }
    for placeholder, value in real.items():
        if placeholder in path:
            return path.replace(placeholder, value), 200
    for placeholder, value in unknown.items():
        if placeholder in path:
            return path.replace(placeholder, value), 404
    raise AssertionError(f"{path}: no sample for this route")


def test_the_read_api_is_get_only_and_the_ledger_is_unchanged(human: TestClient, world: World) -> None:
    before = hashlib.sha256(world.paths.control_db.read_bytes()).hexdigest()
    csrf = human.get("/api/csrf").json()["csrf"]
    doc = json.loads(human.get("/api/openapi.json").text)
    assert "/api/session" not in doc["paths"]  # no login route
    for path, ops in doc["paths"].items():
        assert set(ops) == ({"get", "head"} if path == "/api/health" else {"get"}), path
        concrete, expected = by_id_sample(human, world, path)
        for method in ("post", "put", "patch", "delete"):
            r = human.request(method.upper(), concrete, headers={**ORIGIN, "X-CSRF-Token": csrf})
            # this project has several humans, so the console has no operating subject: the write is refused
            # for that before the route table is asked (with a subject it is the table's 404/405)
            assert r.status_code in (403, 404, 405), (method, path, r.status_code)
            assert r.status_code != 403 or r.json()["error"] == "no_operating_subject", (method, path)
        assert human.get(concrete).status_code == expected, (path, concrete)
    assert hashlib.sha256(world.paths.control_db.read_bytes()).hexdigest() == before


def test_the_default_build_serves_the_same_rows(
    live_app: Any, world: World, dashboard: dict[str, Any]
) -> None:
    """No injection: the app builds the dashboard itself (`obs.dashboard.collect.build`); its rows equal an
    independent build of the project (the row ids are stable, the labels row's time is not compared)."""
    with open_client(live_app, "agent") as client:
        inference = all_pages(client, "/api/inference")
        budget = get(client, "/api/ledger/budget")["items"]
        queues = get(client, "/api/ledger/jobs", limit=1)["aggregates"]
        drift = all_pages(client, "/api/drift")
        review = get(client, "/api/review-queue", limit=100)["items"]
        releases = get(client, "/api/releases")["items"]
        feedback = get(client, "/api/feedback", limit=100)["items"]
    assert_rows_equal(inference, dash_rows(dashboard, "errors", "latency", "records"))
    assert_rows_equal(budget, dash_rows(dashboard, "budget"))
    assert_rows_equal(queues, dash_rows(dashboard, "queues"))
    assert_rows_equal(drift, dash_rows(dashboard, "drift"))
    assert_rows_equal(review, dash_rows(dashboard, "review"))
    assert_rows_equal(releases, dash_rows(dashboard, "releases"))
    # the labels row holds the snapshot time (`watermark`): its id does not, so it equals across builds
    assert_rows_equal(feedback, dash_rows(dashboard, "labels", "quality"), skip_dims=("watermark",))


# ----------------------------------------------------------------------------- S2: the canary scan


def enumerate_gets(client: TestClient, world: World) -> list[str]:
    doc = json.loads(client.get("/api/openapi.json").text)
    paths: list[str] = []
    for path, ops in doc["paths"].items():
        if "get" not in ops:
            continue
        if "{digest}" in path:
            paths += [path.replace("{digest}", d) for d in world.candidates]
        else:
            paths.append(path)
    return paths


def scan_text(text: str, world: World, who: str) -> None:
    low = text.lower()
    for name, canary in CANARIES.items():
        assert canary.lower() not in low, f"canary {name} in a response seen by {who}"
    for role, token in world.tokens.items():
        assert token.lower() not in low, f"{role} token in a response seen by {who}"
    for needle in ("sms_text", "csv", ".png", "messages.csv", "api-token", "labels.csv"):
        assert needle not in low, f"{needle!r} in a response seen by {who}"


@pytest.mark.parametrize("who", ["human", "agent"])
def test_no_endpoint_returns_a_canary_or_a_token(
    who: str, human: TestClient, agent: TestClient, world: World
) -> None:
    client = {"human": human, "agent": agent}[who]
    paths = enumerate_gets(client, world)
    assert len(paths) >= 20  # every documented GET, the candidate detail once per candidate
    queries: list[dict[str, Any]] = [{}, {"limit": 100}, {"limit": 1, "offset": 1}, {"case": "anomaly_demo"}]
    seen = 0
    for path in paths:
        for params in queries:
            if "case" in params and "candidates" not in path and "jobs" not in path:
                continue
            r = client.get(path, params=params)
            assert r.status_code in (200, 422), (path, params, r.status_code)
            scan_text(r.text, world, who)
            scan_text(json.dumps(dict(r.headers)), world, who)
            seen += 1
    assert seen >= 40


def test_error_responses_never_echo_input_or_canaries(
    human: TestClient, agent: TestClient, world: World
) -> None:
    probes = [
        ("/api/candidates", {"limit": CANARIES["sms"]}),
        ("/api/candidates", {CANARIES["secret"]: "1"}),
        ("/api/candidates", {"case": CANARIES["history"]}),
        ("/api/ledger/jobs", {"state": CANARIES["payload"]}),
        (f"/api/candidates/{CANARIES['sms']}", {}),
        (f"/api/candidates/sha256:{'0' * 64}", {}),
        (f"/api/{CANARIES['secret']}", {}),
        ("/api/overview/" + CANARIES["image"], {}),
    ]
    for client in (human, agent):
        for path, params in probes:
            r = client.get(path, params=params)
            assert r.status_code in (404, 405, 422), (path, r.status_code)
            assert r.headers["content-type"].startswith("application/json")
            scan_text(r.text, world, "error")
            assert set(r.json()) == {"error", "reasons"}
    # a stranger reads like everybody (there is no login, ADR-0073): the same answers, with no canary
    # and no data; an unknown path is the same 404 for everyone
    from fastapi.testclient import TestClient as TC

    with TC(human.app, base_url=BASE, raise_server_exceptions=False) as stranger:
        for path in ("/api/overview", "/api/candidates", "/api/ledger/jobs"):
            r = stranger.get(path)
            assert r.status_code == 200
            scan_text(r.text, world, "stranger")
        r = stranger.get(f"/api/{CANARIES['sms']}")
        assert r.status_code == 404 and r.json()["error"] == "not_found"
        scan_text(r.text, world, "stranger")


def test_a_canary_planted_where_the_dashboard_labels_come_from_is_digested(world: World, app: Any) -> None:
    """The budget scope's `source` is free text in the ledger (a person typed it): the response carries
    its digest, never the words (the dashboard's `safe_text`, applied before the console's types)."""
    with open_client(app, "agent") as agent_client:
        budget = get(agent_client, "/api/ledger/budget")
    row = next(r for r in budget["items"] if r["dimensions"].get("scope") == "session:claude")
    assert row["dimensions"]["limit_source"].startswith("text-sha256:")
    assert CANARIES["secret"] not in json.dumps(budget)


def test_the_database_and_files_hold_the_canaries_so_the_scan_is_meaningful(world: World) -> None:
    """A scan over a fixture that does not contain the canaries would prove nothing: they are in the
    ledger and on disk."""
    blob = b""
    import sqlite3

    conn = sqlite3.connect(f"file:{world.paths.control_db}?mode=ro", uri=True)
    try:
        for table in ("pred_events", "prediction_events", "jobs", "flags", "budgets", "prediction_requests"):
            try:
                blob += json.dumps(conn.execute(f"SELECT * FROM {table}").fetchall(), default=str).encode()
            except sqlite3.Error:
                continue
    finally:
        conn.close()
    text = blob.decode("utf-8", "replace")
    found = {name for name, c in CANARIES.items() if c in text}
    assert {"payload", "reason", "secret"} <= found, found
    assert any(
        CANARIES["sms"] in p.read_text(errors="ignore") for p in world.paths.root.rglob("messages.csv")
    )
    assert os.path.exists(world.paths.root / ".factory/secrets/api-token.txt")


# ============================================================================== Y02 follow-up

BAD = {
    "sentence": "Win a free prize, call 0800 now: reply STOP",
    "url": "https://evil.example.com/path?q=1",
    "jwt": "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.c2lnbmF0dXJl",
    "sk": "sk-live-0a1b2c3d4e5f6a7b",
    "ghp": "ghp_abcdefghijklmnopqrstuvwxyz0123456789",
    "phone": "0800 123 456",
    "word": "spam",
}


@pytest.fixture
def bare_app(tmp_path: Path) -> Iterator[tuple[FactoryPaths, dict[str, str], Any]]:
    from mlops_factory.approval.tokens import register_actor
    from mlops_factory.contracts.base import Role
    from mlops_factory.control.db import connect, migrate
    from mlops_factory.testing.kits.feedback import bare_project

    paths = bare_project(tmp_path)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    tokens = {
        "human": register_actor(paths, "alice", Role.reviewer),
        "agent": register_actor(paths, "claude", Role.agent),
    }
    app = create_app(paths.root, port=PORT)
    yield paths, tokens, app
    app.state.console.close()


def raw_sql(paths: FactoryPaths, sql: str, *args: Any) -> None:
    import sqlite3

    conn = sqlite3.connect(paths.control_db)
    try:
        conn.execute(sql, args)
        conn.commit()
    finally:
        conn.close()


def test_head_health_answers_like_get(live_app: Any) -> None:
    with TestClient(live_app, base_url=BASE, raise_server_exceptions=False) as anonymous:
        got, head = anonymous.get("/api/health"), anonymous.head("/api/health")
        assert got.status_code == 200 and head.status_code == 200  # both are public; HEAD is not a 405
        assert head.content == b"" or head.content == got.content  # a HEAD carries no body
        for name in ("content-security-policy", "cache-control", "x-content-type-options", "content-type"):
            assert head.headers[name] == got.headers[name], name
        # reading needs no login (ADR-0072); a HEAD of a GET-only route is a 405
        assert anonymous.head("/api/overview").status_code == 405
        assert anonymous.get("/api/overview").status_code == 200


def test_the_static_mount_serves_only_the_bundle(tmp_path: Path, world: World) -> None:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / ".git").mkdir()
    (dist / "sub" / ".cache").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("OUTSIDE-SECRET", encoding="utf-8")
    (dist / "index.html").write_text("<!doctype html><title>console</title>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    (dist / "assets" / "app.js.map").write_text('{"sources":["src/secret.ts"]}', encoding="utf-8")
    (dist / "assets" / "APP.JS.MAP").write_text("{}", encoding="utf-8")
    (dist / "assets" / ".hidden.js").write_text("hidden", encoding="utf-8")
    (dist / ".env").write_text("TOKEN=DOTFILE-SECRET", encoding="utf-8")
    (dist / ".git" / "config").write_text("DOTDIR-SECRET", encoding="utf-8")
    (dist / "sub" / ".cache" / "x.js").write_text("DOTDIR-SECRET", encoding="utf-8")
    (dist / "link.txt").symlink_to(outside / "secret.txt")
    (dist / "linkdir").symlink_to(outside, target_is_directory=True)
    app = create_app(world.paths.root, port=PORT, static_dir=dist)
    try:
        with TestClient(app, base_url=BASE, raise_server_exceptions=False) as anonymous:
            for ok in ("/", "/index.html", "/assets/app.js"):
                r = anonymous.get(ok)
                assert r.status_code == 200, ok
                assert "default-src 'self'" in r.headers["content-security-policy"], ok  # the CSP stays
            denied = (
                "/.env",
                "/%2eenv",
                "/.git/config",
                "/.git/",
                "/sub/.cache/x.js",
                "/assets/.hidden.js",
                "/assets/app.js.map",
                "/assets/APP.JS.MAP",
                "/link.txt",
                "/linkdir/secret.txt",
                "/assets/../.env",
                "/..%2f.env",
                "/%2e%2e/outside/secret.txt",
            )
            for path in denied:
                r = anonymous.get(path)
                assert r.status_code in (400, 404), (path, r.status_code)
                for needle in ("SECRET", "TOKEN=", "sources"):
                    assert needle not in r.text, (path, needle)
            assert anonymous.get("/api/me").status_code == 200  # reading the API needs no login
            assert anonymous.get("/api/csrf").status_code == 200  # the value is this start's, for any page
            # a write never reaches a static file: without the CSRF value it is refused, with it it is a 405
            assert anonymous.post("/index.html", headers=ORIGIN).status_code == 403
    finally:
        app.state.console.close()


def _enumerate(client: TestClient) -> list[str]:
    doc = json.loads(client.get("/api/openapi.json").text)
    return [
        path.replace("{digest}", "sha256:" + "a" * 64) for path, ops in doc["paths"].items() if "get" in ops
    ]


def test_free_text_in_the_ledger_never_reaches_a_response(
    bare_app: tuple[FactoryPaths, dict[str, str], Any],
) -> None:
    """Each kind of free text (a sentence, a URL, a JWT, tokens, a phone number, a plain word) is written
    into every ledger column and document the console builds a dimension from: jobs, permits, release
    operations, release records, candidates, the budget and the kill switch. None of them is in any answer
    of any endpoint, as a human or as the agent; each is there as a marker."""
    from mlops_factory.canonical import canonical_bytes
    from mlops_factory.control.budget import Budget
    from mlops_factory.control.ledger import Ledger

    paths, _tokens, app = bare_app
    marker_seen: dict[str, bool] = {}
    with Ledger(paths.control_db) as led:
        for i, text in enumerate(BAD.values()):
            job, _ = led.submit_job(text, f"k{i}", {"i": i}, actor="t", case_id=text)
            job = led.transition(job.job_id, "reserved", expected_version=job.version, actor="t")
            job = led.transition(job.job_id, "running", expected_version=job.version, actor="t")
            led.transition(job.job_id, "failed", expected_version=job.version, actor="t", failure_class=text)
            led.record(
                "release",
                text,
                "release_recorded",
                "t",
                release_id=text,
                candidate=text,
                permit_id=text,
                evaluation_report=text,
                route_generation=1,
                recorded_at=text,
            )
            budget = Budget(led)
            budget.set_limits(text, {"llm_usd_estimated": 1.0}, source=text)
        Budget(led).set_flag("stop", "1", actor=BAD["sk"], reason=BAD["sentence"])
    for i, text in enumerate(BAD.values()):
        raw_sql(
            paths,
            "INSERT INTO release_permits(permit_id, idempotency_key, request_digest, request_json, case_id,"
            " candidate, evaluation_report, expected_current_release, review_digest, permit_json,"
            " permit_digest, approved_by, issued_at, expires_at, audit_hash)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            text,
            f"issue-{i}",
            "d",
            "{}",
            text,
            text,
            text,
            text,
            "r",
            "{" + text,
            f"digest-{i}",
            text,
            text,
            text,
            "h",
        )
        raw_sql(
            paths,
            "INSERT INTO release_operations(op_id, case_id, kind, state, from_release, to_release, candidate,"
            " permit_id, upstream, alias_state, reason, detail_json, owner_pid, owner_create_time,"
            " owner_token,"
            " lease_s, lease_expires_epoch, created_at, updated_at, started_epoch) VALUES"
            " (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            text,
            text,
            "deploy",
            "started",
            text,
            text,
            text,
            text,
            text,
            "none",
            text,
            "{}",
            1,
            1.0,
            "t",
            60.0,
            1.0,
            text,
            text,
            1.0,
        )
        doc = canonical_bytes(
            {
                "schema_version": "factory.candidate/v1",
                "case": text,
                "model_id": text if i % 2 else "model-ok",
                "created_at": text,
                "run": {"mlflow_model_name": text, "mlflow_model_version": 3},
            }
        )
        d = hashlib.sha256(doc).hexdigest()
        target = paths.lineage / "docs" / "candidate-v1" / f"{d}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(doc)

    paths_seen = 0
    for who in ("human", "agent"):
        with open_client(app, who) as client:
            for path in _enumerate(client):
                for params in ({}, {"limit": 100}, {"limit": 1, "offset": 1}):
                    r = client.get(path, params=params)
                    assert r.status_code in (200, 404, 422), (path, r.status_code)
                    text = r.text.lower()
                    for name, bad in BAD.items():
                        if name == "word" and path.startswith("/api/candidates"):
                            continue  # a model may be called `spam`: a name, not a label (shown by design)
                        assert bad.lower() not in text, (who, path, name)
                    paths_seen += 1
                    if r.status_code == 200:
                        marker_seen[path] = marker_seen.get(path, False) or "text-sha256:" in r.text
    assert paths_seen >= 60
    # the scan is meaningful: those columns reach the answers, as markers
    for path in (
        "/api/ledger/jobs",
        "/api/releases/permits",
        "/api/releases/operations",
        "/api/releases",
        "/api/ledger/budget",
        "/api/candidates",
        "/api/kill-switch",
    ):
        assert marker_seen[path], path
    with open_client(app, "human") as client:
        jobs = get(client, "/api/ledger/jobs", limit=100)
        assert jobs["total"]["value"] == len(BAD) and jobs["refused"]["value"] == 0
        assert all(MARKER.fullmatch(r["dimensions"]["operation"]) for r in jobs["items"])
        assert all(MARKER.fullmatch(r["dimensions"]["case"]) for r in jobs["items"])
        assert all(MARKER.fullmatch(r["dimensions"]["failure_class"]) for r in jobs["items"])
        permits = get(client, "/api/releases/permits", limit=100)
        assert permits["refused"]["value"] == len(BAD) and permits["total"]["value"] == len(BAD)
        assert all(MARKER.fullmatch(r["dimensions"]["permit_id"]) for r in permits["items"])
        ks = get(client, "/api/kill-switch")
        assert ks["kill_switch"]["value"] == "set" and MARKER.fullmatch(ks["set_by"]["value"])
        ops = get(client, "/api/releases/operations", limit=100)
        assert all(MARKER.fullmatch(r["dimensions"]["to_release"]) for r in ops["items"])


def test_an_unreadable_list_is_not_an_empty_list_over_http(
    bare_app: tuple[FactoryPaths, dict[str, str], Any],
) -> None:
    paths, _tokens, app = bare_app
    with open_client(app, "human") as client:
        ok = get(client, "/api/releases/permits")
        assert ok["items"] == [] and ok["total"]["value"] == 0 and ok["total"]["state"] == "measured"
        raw_sql(paths, "DROP TABLE permit_uses")  # one table the permit list needs
        broken = get(client, "/api/releases/permits")
        assert broken["items"] is None and broken["total"]["state"] == "not_measured"
        assert broken["total"]["value"] is None and broken["total"]["reason"] == "unavailable"
        # the release records cannot be read: a malformed one does not hide the list
        raw_sql(paths, "DROP TABLE release_operations")
        ov = get(client, "/api/overview")
        assert ov["release_operations_active"] is None
        assert ov["release_operations_active_total"]["state"] == "not_measured"
        # the ledger itself is gone
        for suffix in ("", "-wal", "-shm"):
            Path(str(paths.control_db) + suffix).unlink(missing_ok=True)
        for path in (
            "/api/releases/permits",
            "/api/releases/experiments",
            "/api/releases/operations",
            "/api/ledger/jobs",
        ):
            r = get(client, path)
            assert r["items"] is None and r["total"]["state"] == "not_measured", path
        ks = get(client, "/api/kill-switch")
        assert ks["kill_switch"]["state"] == "not_measured" and ks["kill_switch"]["value"] is None
        assert ks["kill_switch"]["reason"] == "unavailable"
        assert get(client, "/api/overview")["running"] is None


def test_the_kill_switch_is_seen_by_the_very_next_request_over_http(
    bare_app: tuple[FactoryPaths, dict[str, str], Any],
) -> None:
    """Engaged, then the next request: set; cleared, then the next request: clear. The app is the default
    one (a 2 s dashboard cache), and a request has been served just before each change."""
    from mlops_factory.control.budget import Budget
    from mlops_factory.control.ledger import Ledger

    paths, _tokens, app = bare_app
    with open_client(app, "agent") as client:
        assert get(client, "/api/kill-switch")["kill_switch"]["value"] == "clear"
        assert (
            get(client, "/api/overview")["kill_switch"]["value"] == "clear"
        )  # (the cache now holds "clear")
        for value, expect in (("1", "set"), ("0", "clear"), ("1", "set")):
            with Ledger(paths.control_db) as led:
                Budget(led).set_flag("stop", value, actor="alice", reason="y02 test")
            for path in ("/api/kill-switch", "/api/overview"):
                body = get(client, path)
                assert body["kill_switch"]["value"] == expect, (path, value)
            ks = get(client, "/api/kill-switch")
            assert (ks["set_by"]["state"] == "measured") == (expect == "set")
            assert (ks["since"]["state"] == "measured") == (expect == "set")
            assert ks["last_changed_by"]["value"] == "alice"  # the last change is kept while clear
