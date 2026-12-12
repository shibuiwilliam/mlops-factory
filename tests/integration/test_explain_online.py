"""E04: `POST /v1/explain` on the serving app - the served candidate, the same input checks as
`/v1/predict`, explicit limits on their own lane, and audit records without payload.

The anomaly project is a temporary copy built from synthetic fixture readings (`testing.anomaly`):
structure checks only, never performance evidence. The explanation units come from the trusted-side
case spec (`explain.registry.CASE_SPECS`); a synthetic text "case" (an SMS-like control, not E02's nlp
units) is registered temporarily to check that text never reaches a record. Most checks run the real
app in-process (Starlette TestClient); the starvation check runs it under Uvicorn in a thread so that
predictions and an explanation are really concurrent.

Ordering never depends on wall-clock time: an explanation is held inside the predictor on an event at
a known call, and its deadline is on an injected clock that the test advances while it is held. The
wall-clock bounds left (a prediction SLO, safety timeouts) have margins for a load average of ~50.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import dataclasses
import errno
import json
import logging
import math
import os
import re
import sqlite3
import stat
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest
import uvicorn
from starlette.testclient import TestClient

from mlops_factory.canonical import digest_json
from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.cases.anomaly_demo import features as ft
from mlops_factory.cases.anomaly_demo.candidate import freeze_candidate
from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.explain import registry
from mlops_factory.explain.contracts import LocalExplanation, UnitReference
from mlops_factory.explain.report import V2_UNSUPPORTED, explain_local
from mlops_factory.explain.scoring import ExplanationError, field_score
from mlops_factory.explain.shapley import SHAPLEY_VERSION
from mlops_factory.explain.specs import CaseContext
from mlops_factory.explain.units import UnitError, request_digest
from mlops_factory.interfaces.predictor import InvalidInput, Predictor, PredictorInfo
from mlops_factory.paths import FactoryPaths
from mlops_factory.release.checks import deployment_contract
from mlops_factory.serving import explain as sx
from mlops_factory.serving.app import create_app
from mlops_factory.serving.explain import (
    KEYED_FORM,
    ExplainLimits,
    ExplanationLog,
    OnlineExplainer,
    UnavailableExplainer,
    explainer_for,
    explanations_dir,
    read_explanation_records,
)
from mlops_factory.serving.loader import LoadedCandidate, load_predictor
from mlops_factory.serving.records import (
    PredictionStore,
    RecordDigester,
    ReleaseRef,
    bundle_summary_fields,
)
from mlops_factory.serving.worker import bind_listener
from mlops_factory.testing import anomaly_demo as anomaly_project

PREDICT, EXPLAIN = "/v1/predict", "/v1/explain"
# Nothing below relies on wall-clock time for ordering (holds are released by events, explanation
# deadlines move on a FakeClock). The latency bound is the case's deployment contract
# (`slo.p95_latency_ms`, 300 ms for anomaly; an unloaded prediction takes ~2-10 ms); the timeouts
# below are hard safety limits with margins for a load average of ~50.
HOLD_S = 120.0  # safety timeout of a held predictor call; a hold that expires fails the test
HTTP_TIMEOUT_S = 120.0
GUARD_S = 240.0
MARK = 301.987654321  # a distinctive input value that must never reach a record or a log
JSON_CT, TEXT_CT = {"Content-Type": "application/json"}, {"Content-Type": "text/plain"}


# ----------------------------------------------------------------------------- fixtures and helpers


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = anomaly_project.make_project(tmp_path_factory.mktemp("explain-online"))
    anomaly_project.stage_inputs(root)
    store = anomaly_project.local_store(root)
    anomaly_project.train(root, store)
    out: dict[str, Any] = {"root": root, "paths": FactoryPaths(root)}
    for model in ("iforest", "baseline"):
        fc = freeze_candidate(root, model, store, request_id="req-e04", budget_reservation_id="res-e04")
        out[model] = fc.digest
    dev = pd.read_parquet(out["paths"].data / "splits" / "anomaly_demo" / "dev.parquet")
    out["records"] = [
        {c: (str(v) if c == ft.TYPE_COLUMN else float(v)) for c, v in row.items()}
        for row in dev.loc[:, list(ft.INPUT_COLUMNS)].to_dict(orient="records")
    ]
    return out


class FakeClock:
    """The explanation clock (monotonic seconds), advanced only by the test."""

    def __init__(self) -> None:
        self._t = 1000.0
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            return self._t

    def advance(self, seconds: float) -> None:
        with self._lock:
            self._t += seconds


class Served:
    """The served predictor, observed: the size of every predict/validate call, and an optional hold
    of predict calls with at least `hold_min` records (`arm`; the explanation's coalition batches -
    predictions in these tests send fewer records) until `release` is set. A hold that lasts HOLD_S
    sets `hold_expired` (the tests require it to stay False)."""

    def __init__(self, inner: Predictor) -> None:
        self.inner = inner
        self.sizes: list[int] = []
        self.validated: list[int] = []
        self.hold_min = 0
        self.hold_expired = False
        self.entered = threading.Event()
        self.release = threading.Event()
        self.warm_gate: threading.Event | None = None
        self._lock = threading.Lock()

    def arm(self, hold_min: int) -> None:
        """Hold calls of at least `hold_min` records from now on (0: none)."""
        self.entered.clear()
        self.release.clear()
        self.hold_min = hold_min

    @property
    def info(self) -> PredictorInfo:
        return self.inner.info

    def validate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        with self._lock:
            self.validated.append(len(records))
        out: list[dict[str, Any]] = self.inner.validate(records)
        return out

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        with self._lock:
            self.sizes.append(len(records))
        if self.hold_min and len(records) >= self.hold_min:
            self.entered.set()
            if not self.release.wait(HOLD_S):
                self.hold_expired = True
        out: list[dict[str, Any]] = self.inner.predict(records)
        return out

    def warmup(self) -> None:
        if self.warm_gate is not None:
            assert self.warm_gate.wait(60)
        self.inner.warmup()


@contextlib.contextmanager
def releasing(served: Served) -> Iterator[None]:
    """Release every hold on the way out (also when an assertion fails, so nothing waits HOLD_S)."""
    try:
        yield
    finally:
        served.release.set()


def loaded_of(project: dict[str, Any], model: str = "iforest") -> LoadedCandidate:
    return load_predictor(project["paths"], project[model], warmup=False)


def client(app: Any) -> TestClient:
    return TestClient(app, base_url="http://127.0.0.1")


def body_of(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {"records": records}


def _wait_until(cond: Any, timeout: float = GUARD_S) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return
        time.sleep(0.02)
    raise AssertionError("condition not reached in time")


def _free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextlib.contextmanager
def under_uvicorn(app: Any) -> Iterator[str]:
    """The app on a loopback port in a thread (no logging configuration is installed)."""
    port = _free_port()
    sock = bind_listener("127.0.0.1", port)
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            lifespan="on",
            log_config=None,
            access_log=False,
            log_level="warning",
        )
    )
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:

        def ready() -> bool:
            try:
                return httpx.get(base + "/readyz", timeout=2.0, trust_env=False).status_code == 200
            except httpx.TransportError:
                return False

        _wait_until(ready)
        yield base
    finally:
        server.should_exit = True
        thread.join(15)
        sock.close()


def _p95_ms(latencies_s: Sequence[float]) -> float:
    return float(np.percentile(np.asarray(latencies_s) * 1000.0, 95))


def _docs(body: Mapping[str, Any]) -> list[LocalExplanation]:
    return [LocalExplanation.model_validate(d) for d in body["explanations"]]


# ----------------------------------------------------------------------------- E04-S1


def test_explain_uses_the_served_candidate_and_matches_predict(
    project: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    paths: FactoryPaths = project["paths"]
    loaded = loaded_of(project)
    served = Served(loaded.predictor)
    explainer = OnlineExplainer.for_candidate(paths, loaded)
    extreme = {**project["records"][0], "Torque [Nm]": 75.0, "Tool wear [min]": 240.0, "Type": "H"}
    recs = [*project["records"][:2], extreme]
    # the E01 local explanation of the same candidate, loaded independently (before loads are blocked)
    offline = explain_local(paths, project["iforest"], recs)

    def no_other_load(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("an explanation request must not load a candidate or bundle")

    monkeypatch.setattr("mlops_factory.serving.loader.load_predictor", no_other_load)
    monkeypatch.setattr("mlops_factory.explain.report.load_predictor", no_other_load)

    app = create_app(served, warm_up=False, explainer=explainer)
    with client(app) as c:
        ready = c.get("/readyz").json()
        assert ready["candidate"] == project["iforest"] and ready["explain"]["available"] is True
        p = c.post(PREDICT, json=body_of(recs))
        assert p.status_code == 200, p.text
        n0 = len(served.sizes)
        e = c.post(EXPLAIN, json=body_of(recs))
        assert e.status_code == 200, e.text
        body = e.json()
        assert body["candidate"] == ready["candidate"] == p.json()["candidate"] == project["iforest"]
        assert body["model_version"] == p.json()["model_version"] == ready["model_version"]
        docs = _docs(body)
        assert len(docs) == len(recs)
        for doc, out, rec in zip(docs, p.json()["predictions"], recs, strict=True):
            assert doc.schema_version == "factory.explanation.local/v1"
            assert (
                doc.candidate == project["iforest"]
                and doc.model_id == "iforest"
                and doc.case == "anomaly_demo"
            )
            # the explained prediction is /v1/predict's output for the same record
            assert doc.prediction == out["anomaly_score"] and doc.threshold == out["threshold"]
            assert doc.method.name == "exact_shapley" and doc.evaluations == 64
            total = math.fsum(c.contribution for c in doc.contributions)
            assert abs(total - (doc.prediction - doc.reference_prediction)) <= 1e-9
            assert not doc.truncated and doc.truncation_note is None
            assert doc.input == request_digest(served.inner.validate([rec])[0])
        # every evaluation went through the served predictor object, and nothing else
        assert sum(served.sizes[n0:]) == sum(d.evaluations for d in docs)
        assert [d.content_digest() for d in docs] == [d.content_digest() for d in offline]

        # the same input checks, refused with the same answers as /v1/predict
        bad_type = dict(recs[0], Type="ZZMARKER7")
        missing = {k: v for k, v in recs[0].items() if k != ft.TYPE_COLUMN}
        extra = dict(recs[0], note="x")
        not_a_number = dict(recs[0], **{"Torque [Nm]": "40"})
        oversized = b'{"records": [' + b",".join([json.dumps(recs[0]).encode()] * 8000) + b"]}"
        cases: list[tuple[str, dict[str, Any]]] = [
            ("unknown category", {"json": body_of([bad_type])}),
            ("missing field", {"json": body_of([missing])}),
            ("unexpected field", {"json": body_of([recs[0], extra])}),
            ("wrong type", {"json": body_of([not_a_number])}),
            ("empty", {"json": {"records": []}}),
            ("extra top-level key", {"json": {"records": [recs[0]], "explain": True}}),
            ("not an object", {"json": {"records": [1]}}),
            ("NaN", {"content": b'{"records": [{"x": NaN}]}', "headers": JSON_CT}),
            ("duplicate key", {"content": b'{"records": [], "records": []}', "headers": JSON_CT}),
            ("media type", {"content": json.dumps(body_of(recs)).encode(), "headers": TEXT_CT}),
            ("batch limit", {"json": body_of([recs[0]] * (served.info.max_batch + 1))}),
            ("body size", {"content": oversized, "headers": JSON_CT}),
        ]  # fmt: skip
        for what, kwargs in cases:
            n_pred = len(served.sizes)
            via_predict = c.post(PREDICT, **kwargs)
            n_expl = len(served.sizes)
            via_explain = c.post(EXPLAIN, **kwargs)
            assert via_predict.status_code in (400, 413, 415, 422), (what, via_predict.text)
            assert (via_explain.status_code, via_explain.json()) == (
                via_predict.status_code,
                via_predict.json(),
            ), what
            assert len(served.sizes) == n_expl, f"{what}: a refused explanation called predict"
            assert n_expl - n_pred <= 1
            assert "explanations" not in via_explain.text

    # not warmed up: the same 503 as /v1/predict
    gated = Served(loaded.predictor)
    gated.warm_gate = threading.Event()
    with client(create_app(gated, explainer=explainer)) as c:
        r_pred, r_expl = c.post(PREDICT, json=body_of(recs)), c.post(EXPLAIN, json=body_of(recs))
        assert r_expl.status_code == r_pred.status_code == 503
        assert r_expl.json()["error"] == r_pred.json()["error"] == "not_ready"
        assert r_expl.headers["retry-after"] == "1"
        gated.warm_gate.set()
        _wait_until(lambda: c.get("/readyz").status_code == 200)
        assert c.post(EXPLAIN, json=body_of(recs[:1])).status_code == 200

    # an explainer of another candidate is refused at construction, in both directions
    other = loaded_of(project, "baseline")
    with pytest.raises(ValueError, match="built for candidate"):
        create_app(served, warm_up=False, explainer=OnlineExplainer.for_candidate(paths, other))
    with pytest.raises(ValueError, match="built for candidate"):
        create_app(other.predictor, warm_up=False, explainer=explainer)

    # switched off by the operator (`--explain off`), not configured, or no explanation units: an
    # explicit 501 with the reason, never an empty result; predictions are unaffected
    switched_off = explainer_for(paths, loaded, enabled=False)
    assert isinstance(switched_off, UnavailableExplainer) and "--explain off" in switched_off.reason
    monkeypatch.setattr(registry, "CASE_SPECS", {})
    unavailable = explainer_for(paths, loaded)
    assert isinstance(unavailable, UnavailableExplainer) and "anomaly_demo" in unavailable.reason
    for ex, reason in (
        (switched_off, "--explain off"),
        (None, "not configured"),
        (unavailable, "anomaly_demo"),
    ):
        n0 = len(served.sizes)
        with client(create_app(served, warm_up=False, explainer=ex)) as c:
            r = c.post(EXPLAIN, json=body_of(recs))
            assert r.status_code == 501 and r.json()["error"] == "explanation_unavailable"
            assert reason in r.json()["detail"] and "explanations" not in r.json()
            assert len(served.sizes) == n0  # nothing computed
            ready = c.get("/readyz").json()["explain"]
            assert ready["available"] is False and reason in ready["reason"]
            assert c.post(PREDICT, json=body_of(recs)).status_code == 200


# ----------------------------------------------------------------------------- E04-S2


def test_explain_limits_are_explicit_and_do_not_starve_predict(
    project: dict[str, Any], tmp_path: Path
) -> None:
    paths: FactoryPaths = project["paths"]
    loaded = loaded_of(project)
    recs = project["records"][:3]
    xlog = ExplanationLog(tmp_path / "explanations", _digester(paths, loaded))
    clock = FakeClock()  # explanation deadlines pass only when the test advances this clock
    slo_ms = deployment_contract(paths, "anomaly_demo").slo.p95_latency_ms  # the contract's SLO (300 ms)
    assert 0 < slo_ms <= 1000

    # --- an explanation has a lane of its own. It is held inside the predictor (on an event; the
    # clock is frozen, so no deadline can pass): predictions keep their only slot and answer, and a
    # second explanation is refused at once (a queued one would wait for the held call)
    served = Served(loaded.predictor)
    served.arm(8)  # the explanation's coalition batch (63 records) is held; predictions send 1 record
    explainer = OnlineExplainer.for_candidate(
        paths, loaded, limits=ExplainLimits(max_records=2, timeout_s=5.0), log=xlog, clock=clock
    )
    app = create_app(served, warm_up=False, max_concurrency=1, explainer=explainer)
    with (
        under_uvicorn(app) as base,
        httpx.Client(base_url=base, trust_env=False, timeout=HTTP_TIMEOUT_S) as hc,
    ):
        with ThreadPoolExecutor(max_workers=1) as pool, releasing(served):
            running = pool.submit(hc.post, EXPLAIN, json=body_of(recs[:2]))
            assert served.entered.wait(HOLD_S), "the explanation did not reach its coalition batch"
            ready = hc.get("/readyz").json()
            assert ready["explain"]["in_flight"] == 1 and ready["in_flight"] == 0
            assert ready["max_concurrency"] == 1 and ready["explain"]["max_concurrency"] == 1
            busy = hc.post(EXPLAIN, json=body_of(recs[:1]))
            assert busy.status_code == 503 and busy.json()["error"] == "overloaded"
            assert busy.headers["retry-after"] == "1"
            latencies, outputs = [], []
            for i in range(20):
                t0 = time.perf_counter()
                resp = hc.post(PREDICT, json=body_of([project["records"][i]]))
                latencies.append(time.perf_counter() - t0)
                assert resp.status_code == 200, resp.text  # the explanation holds no prediction slot
                outputs.append(resp.json()["predictions"][0])
            assert not running.done(), "the explanation is held until released"
            assert _p95_ms(latencies) <= slo_ms, latencies
            served.release.set()
            done = running.result(HTTP_TIMEOUT_S)
        assert done.status_code == 200, done.text
        assert not served.hold_expired
        docs = _docs(done.json())
        assert [d.prediction for d in docs] == [o["anomaly_score"] for o in outputs[:2]]
        assert hc.get("/readyz").json()["explain"]["in_flight"] == 0

        # real explanations back to back while predictions are measured: the SLO still holds
        served.arm(0)
        stop = threading.Event()
        answered: list[int] = []

        def explain_loop() -> None:
            with httpx.Client(base_url=base, trust_env=False, timeout=HTTP_TIMEOUT_S) as c2:
                while not stop.is_set():
                    answered.append(c2.post(EXPLAIN, json=body_of(recs[:2])).status_code)

        with ThreadPoolExecutor(max_workers=1) as pool:
            loop = pool.submit(explain_loop)
            _wait_until(lambda: len(answered) >= 1)
            under_load: list[float] = []
            seen, guard = len(answered), time.monotonic() + GUARD_S
            while len(under_load) < 100 or len(answered) < seen + 5:  # over at least 5 explanations
                assert time.monotonic() < guard, "the explanations did not progress"
                t0 = time.perf_counter()
                resp = hc.post(PREDICT, json=body_of([project["records"][len(under_load) % 50]]))
                under_load.append(time.perf_counter() - t0)
                assert resp.status_code == 200
            stop.set()
            loop.result(HTTP_TIMEOUT_S)
        assert set(answered) == {200} and len(answered) >= 6
        assert _p95_ms(under_load) <= slo_ms, (_p95_ms(under_load), slo_ms)
        n_recorded = len(xlog.read())
        assert n_recorded == 1 + len(answered)

        # --- the deadline, on the explanation clock. Held in its coalition batch, the explanation is
        # answered 504 once the clock has passed the deadline - while still held; a prediction sent
        # meanwhile answers; released, the explanation stops at its next predictor call
        served.arm(8)
        n0 = len(served.sizes)
        with ThreadPoolExecutor(max_workers=1) as pool, releasing(served):
            pending = pool.submit(hc.post, EXPLAIN, json=body_of(recs[:2]))
            assert served.entered.wait(HOLD_S)
            assert hc.post(PREDICT, json=body_of(recs[:1])).status_code == 200  # meanwhile
            assert not pending.done()  # the clock is frozen: no deadline has passed
            clock.advance(6.0)  # past the 5 s deadline
            timed_out = pending.result(HTTP_TIMEOUT_S)
            assert not served.release.is_set() and not served.hold_expired  # answered while still held
        # leaving the block released the held call
        assert timed_out.status_code == 504 and timed_out.json()["error"] == "timeout", timed_out.text
        assert "explanations" not in timed_out.json()
        _wait_until(lambda: hc.get("/readyz").json()["explain"]["in_flight"] == 0)
        # record 0: its own output (1) and the held coalition batch (63), then the prediction sent
        # meanwhile (1); after the held call the explanation stopped: record 1 was never evaluated
        assert served.sizes[n0:] == [1, 63, 1]

        # one record: the held batch is its last call, so it completes after its 504 - unrecorded
        served.arm(8)
        n1 = len(served.sizes)
        with ThreadPoolExecutor(max_workers=1) as pool, releasing(served):
            pending = pool.submit(hc.post, EXPLAIN, json=body_of(recs[:1]))
            assert served.entered.wait(HOLD_S)
            clock.advance(6.0)
            late = pending.result(HTTP_TIMEOUT_S)
            assert not served.release.is_set()  # answered while its last call was still held
        assert late.status_code == 504 and late.json()["error"] == "timeout", late.text
        _wait_until(lambda: hc.get("/readyz").json()["explain"]["in_flight"] == 0)
        assert served.sizes[n1:] == [1, 63]  # it ran to its end (the thread has finished)
        assert len(xlog.read()) == n_recorded  # neither timed-out explanation was recorded
        served.arm(0)
        again = hc.post(EXPLAIN, json=body_of(recs[:1]))
        assert again.status_code == 200, again.text  # the lane is free again
    assert len(xlog.read()) == n_recorded + 1

    # --- the deadline on the real clock: every predictor call of the explanation is held, so the
    # 504 (0.5 s) can only come from the app's own deadline, never from a finished explanation
    served = Served(loaded.predictor)
    served.arm(1)
    real = OnlineExplainer.for_candidate(paths, loaded, limits=ExplainLimits(timeout_s=0.5), log=xlog)
    with client(create_app(served, warm_up=False, explainer=real)) as c:
        with releasing(served):
            r = c.post(EXPLAIN, json=body_of(recs[:1]))
            assert r.status_code == 504 and r.json()["error"] == "timeout", r.text
            assert not served.release.is_set() and not served.hold_expired  # it did not wait for the call
        _wait_until(lambda: c.get("/readyz").json()["explain"]["in_flight"] == 0)
    assert len(xlog.read()) == n_recorded + 1

    # --- record and evaluation limits: refused before any predictor call, nothing truncated
    served = Served(loaded.predictor)
    small = OnlineExplainer.for_candidate(paths, loaded, limits=ExplainLimits(max_records=2), log=xlog)
    with client(create_app(served, warm_up=False, explainer=small)) as c:
        r = c.post(EXPLAIN, json=body_of(recs))
        assert r.status_code == 413 and r.json()["error"] == "too_many_records"
        assert "explanation limit of 2" in r.json()["detail"] and "explanations" not in r.json()
        assert served.validated == [] and served.sizes == []  # refused before the predictor is used
        assert c.post(PREDICT, json=body_of(recs)).status_code == 200  # predictions have their own limit
    tight = OnlineExplainer.for_candidate(paths, loaded, limits=ExplainLimits(max_evaluations=32), log=xlog)
    served = Served(loaded.predictor)
    with client(create_app(served, warm_up=False, explainer=tight)) as c:
        r = c.post(EXPLAIN, json=body_of(recs[:1]))
        assert r.status_code == 413 and r.json()["error"] == "explanation_budget_exceeded"
        assert "64" in r.json()["detail"] and "32" in r.json()["detail"]
        assert served.sizes == []  # refused before any predict call
        assert c.get("/readyz").json()["explain"]["max_evaluations"] == 32
    for bad in (
        {"max_records": 65},
        {"max_records": 0},
        {"max_evaluations": 16_385},
        {"max_concurrency": 3},
        {"max_concurrency": 0},
        {"timeout_s": 0.0},
        {"timeout_s": float("inf")},
        {"timeout_s": 121.0},
    ):
        with pytest.raises(ValueError):
            ExplainLimits(**bad)
    # refusals wrote nothing
    assert len(xlog.read()) == n_recorded + 1


def _store(paths: FactoryPaths, loaded: LoadedCandidate) -> PredictionStore:
    """The worker's prediction store for this candidate (it creates the record-digest key)."""
    release = ReleaseRef.single(
        loaded.predictor.info,
        artifact_digest=loaded.object_digest,
        bundle=loaded.object_digest,
        summary_fields=bundle_summary_fields(loaded.bundle_dir),
    )
    return PredictionStore.open(paths.control_db, release, timeout_s=10.0)


def _digester(paths: FactoryPaths, loaded: LoadedCandidate) -> RecordDigester:
    """The project's record-digest key, as a worker gets it (by opening its prediction store)."""
    store = _store(paths, loaded)
    store.close()
    return RecordDigester.for_paths(paths)


# ----------------------------------------------------------------------------- E04-S3


class _WordUnits:
    """Synthetic text units: the 4 words of an SMS-like text, by position; a missing word is removed."""

    name = "synthetic-words/1"
    names = ("w0", "w1", "w2", "w3")

    def units(self, request: Mapping[str, Any]) -> tuple[str, ...]:
        if len(str(request["text"]).split(" ")) != len(self.names):
            raise UnitError("the synthetic text has exactly 4 words")
        return self.names

    def compose(self, request: Mapping[str, Any], present: int) -> dict[str, Any]:
        words = str(request["text"]).split(" ")
        return {"text": " ".join(w for i, w in enumerate(words) if (present >> i) & 1)}

    def transplant(self, request: Mapping[str, Any], donor: Mapping[str, Any], unit: int) -> dict[str, Any]:
        raise UnitError("not used online")

    def references(self) -> tuple[UnitReference, ...]:
        return tuple(UnitReference(unit=n, rule="removed") for n in self.names)

    def definition(self) -> dict[str, Any]:
        return {"name": self.name, "units": list(self.names), "rule": "removed"}


SPAM_WORDS = {"jackpotzz": 0.45, "claimqq": 0.3}


class _TextPredictor:
    """Synthetic SMS scorer (a control with known behaviour, not a model)."""

    def __init__(self) -> None:
        self._info = PredictorInfo(
            case="nlp_demo",
            candidate="sha256:" + "5" * 64,
            model_id="synthetic-text",
            model_version=1,
            input_schema="sha256:" + "6" * 64,
            output_schema="sha256:" + "7" * 64,
            preprocess_version="synthetic-1",
            max_batch=32,
        )

    @property
    def info(self) -> PredictorInfo:
        return self._info

    def validate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        errors = [
            {"index": i, "field": "text", "error": "must be a string"}
            for i, r in enumerate(records)
            if set(r) != {"text"} or not isinstance(r["text"], str)
        ]
        if errors:
            raise InvalidInput(errors)
        return [{"text": r["text"]} for r in records]

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for r in self.validate(records):
            score = 0.1 + sum(SPAM_WORDS.get(w, 0.0) for w in r["text"].split(" ") if w)
            out.append({"spam_score": score, "threshold": 0.5, "is_spam": score >= 0.5})
        return out

    def warmup(self) -> None:
        self.predict([{"text": "hello"}])


class _TextSpec:
    case = "nlp_demo"
    score_field = "spam_score"
    _score = staticmethod(field_score("spam_score"))

    def score(self, output: Mapping[str, Any]) -> float:
        return float(self._score(output))

    def threshold(self, output: Mapping[str, Any]) -> float | None:
        return float(output["threshold"])

    def context(self, paths: FactoryPaths, manifest: Any) -> CaseContext:
        return CaseContext(
            contracts=None,  # type: ignore[arg-type]
            dev_file="sha256:" + "0" * 64,
            row_ids=(),
            requests=[],
            y_true=np.zeros(0),
            units=_WordUnits(),
            metric="none",
            metric_params={},
        )

    def request(self, context: CaseContext, record: Mapping[str, Any]) -> dict[str, Any]:
        if set(record) != {"text"} or not isinstance(record["text"], str):
            raise ExplanationError("a text record has exactly one string field")
        return {"text": record["text"]}

    def label_counts(self, y_true: Any) -> tuple[int | None, int | None]:
        return None, None

    def sampler(self, context: CaseContext, rows: Any) -> Any:
        raise ExplanationError("not used online")


SHA = re.compile(r"sha256:[0-9a-f]{64}")
KEYED = re.compile(KEYED_FORM)
HEX32 = re.compile(r"[0-9a-f]{32}")
UTC_TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?Z")
METHOD_NAMES = {"exact_shapley", "sampled_shapley"}
METHOD_PARAMS = {"max_exact_units", "seed", "coalitions", "permutations"}

RECORD_KEYS = {
    "schema_version",
    "explanation_id",
    "recorded_at",
    "candidate",
    "case",
    "model_id",
    "model_version",
    "explainer",
    "unit_set",
    "units",
    "seed",
    "max_records",
    "max_evaluations",
    "timeout_s",
    "predict_calls",
    "evaluations",
    "latency_ms",
    "truncated",
    "inputs",
}
INPUT_KEYS = {
    "index",
    "input_digest",
    "method",
    "prediction",
    "reference_prediction",
    "threshold",
    "contributions",
    "ablations",
    "completeness_residual",
    "evaluations",
    "max_evaluations",
    "truncated",
}


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield k
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def _number(value: Any) -> bool:
    return type(value) in (int, float)


def _check_line_shape(doc: dict[str, Any], *, model_id: str, unit_set: str) -> None:
    """Exactly the declared fields with exactly the allowed values and forms; afterwards every string
    in the line must be one of the strings checked here (keys included), so nothing else is there."""
    allowed: set[str] = set(RECORD_KEYS) | set(INPUT_KEYS) | {"name", "version", "params"}
    assert set(doc) == RECORD_KEYS
    assert doc["schema_version"] == "factory.explanation.online/v1"
    assert HEX32.fullmatch(doc["explanation_id"]) and UTC_TIME.fullmatch(doc["recorded_at"])
    assert all(SHA.fullmatch(doc[k]) for k in ("candidate", "explainer", "units"))
    assert doc["case"] in CASES and doc["model_id"] == model_id and doc["unit_set"] == unit_set
    for k in ("seed", "max_records", "max_evaluations", "predict_calls", "evaluations"):
        assert type(doc[k]) is int, k
    assert type(doc["model_version"]) is int and _number(doc["timeout_s"]) and _number(doc["latency_ms"])
    assert type(doc["truncated"]) is bool and isinstance(doc["inputs"], list) and doc["inputs"]
    allowed |= {doc[k] for k in ("schema_version", "explanation_id", "recorded_at", "candidate")}
    allowed |= {doc[k] for k in ("explainer", "units", "case", "model_id", "unit_set")}
    for item in doc["inputs"]:
        assert set(item) == INPUT_KEYS
        assert type(item["index"]) is int and KEYED.fullmatch(item["input_digest"])
        method = item["method"]
        assert set(method) == {"name", "version", "params"}
        assert method["name"] in METHOD_NAMES and method["version"] == SHAPLEY_VERSION
        assert set(method["params"]) <= METHOD_PARAMS
        assert all(type(v) is int for v in method["params"].values())
        for k in ("prediction", "reference_prediction", "completeness_residual"):
            assert type(item[k]) is float, k
        assert item["threshold"] is None or type(item["threshold"]) is float
        assert item["contributions"] and all(type(v) is float for v in item["contributions"])
        assert all(v is None or type(v) is float for v in item["ablations"])
        assert type(item["evaluations"]) is int and type(item["max_evaluations"]) is int
        assert type(item["truncated"]) is bool
        allowed |= {item["input_digest"], method["name"], method["version"], *method["params"]}
    unexpected = [x for x in _strings(doc) if x not in allowed]
    assert not unexpected, f"unexpected strings in a record: {unexpected}"


def _tree(root: Path) -> dict[str, tuple[int, int]]:
    return {
        p.relative_to(root).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _counts(paths: FactoryPaths) -> dict[str, int]:
    conn = sqlite3.connect(paths.control_db, timeout=60)
    try:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        return {t: int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in tables}
    finally:
        conn.close()


def _event_digests(paths: FactoryPaths, key: str) -> list[str]:
    conn = sqlite3.connect(paths.control_db, timeout=60)
    try:
        rows = conn.execute(
            "SELECT event_json FROM prediction_events WHERE idempotency_key=? ORDER BY seq", (key,)
        ).fetchall()
    finally:
        conn.close()
    return [json.loads(r[0])["input_ref"]["digest"] for r in rows]


class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


def test_explanation_records_hold_no_payload(
    project: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    capture = _Capture()
    logging.getLogger("mlops_factory.serving").addHandler(capture)
    try:
        _records_hold_no_payload(project, tmp_path, monkeypatch, capture)
    finally:
        logging.getLogger("mlops_factory.serving").removeHandler(capture)
    for text in (caplog.text, "\n".join(capture.lines)):
        assert str(MARK) not in text and "ZQXSMS" not in text and "jackpotzz" not in text


def _records_hold_no_payload(
    project: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capture: _Capture
) -> None:
    paths: FactoryPaths = project["paths"]
    loaded = loaded_of(project)
    served = Served(loaded.predictor)
    store = _store(paths, loaded)
    xlog = ExplanationLog.for_paths(paths, store.digester)
    explainer = explainer_for(paths, loaded, log=xlog)
    assert isinstance(explainer, OnlineExplainer)
    recs = [
        {**project["records"][0], "Air temperature [K]": MARK, "Type": "H"},
        {**project["records"][1], "Process temperature [K]": 311.123456789, "Tool wear [min]": 201.0},
    ]
    before_lines = len(read_explanation_records(paths))
    try:
        with client(create_app(served, warm_up=False, recorder=store, explainer=explainer)) as c:
            p = c.post(PREDICT, json=body_of(recs), headers={"Idempotency-Key": "e04-s3"})
            assert p.status_code == 200, p.text
            tree, counts = _tree(project["root"]), _counts(paths)
            e = c.post(EXPLAIN, json=body_of(recs), headers={"X-Request-ID": "e04-s3-request"})
            assert e.status_code == 200, e.text
            body = e.json()
            assert e.headers["x-explanation-id"] == body["explanation_id"]
            docs = _docs(body)

            # nothing else is written: one log file changed, no prediction row or event was added
            after = _tree(project["root"])
            changed = {k for k in after if tree.get(k) != after[k]} | (set(tree) - set(after))
            log_file = xlog.path_for(read_explanation_records(paths)[-1].recorded_at)
            assert changed == {log_file.relative_to(project["root"]).as_posix()}, changed
            assert _counts(paths) == counts
            assert log_file.stat().st_mode & 0o077 == 0  # 0600

            entries = read_explanation_records(paths)
            assert len(entries) == before_lines + 1
            entry = entries[-1]
            assert entry.explanation_id == body["explanation_id"]
            assert (entry.candidate, entry.case, entry.model_id) == (
                project["iforest"],
                "anomaly_demo",
                "iforest",
            )
            assert entry.explainer == docs[0].explainer and entry.units == docs[0].units
            assert entry.evaluations == sum(d.evaluations for d in docs) == 128
            assert entry.predict_calls == 4 and not entry.truncated
            keyed = RecordDigester.for_paths(paths)
            for item, doc, rec, event_digest in zip(
                entry.inputs, docs, recs, _event_digests(paths, "e04-s3"), strict=True
            ):
                # the same keyed HMAC as the prediction event of that record (joinable), never plain
                key_id, hexpart = item.input_digest.split(":")[1:]
                assert "sha256:" + hexpart == keyed.record_digest(rec) == event_digest
                assert key_id == keyed.current().key_id
                assert "sha256:" + hexpart != digest_json(rec)
                assert item.contributions == [c.contribution for c in doc.contributions]
                assert item.ablations == [c.ablation for c in doc.contributions]
                assert item.prediction == doc.prediction and item.method == doc.method
                assert item.evaluations == doc.evaluations and item.truncated is False

            raw = log_file.read_text(encoding="utf-8")
            line = json.loads(raw.splitlines()[-1])
            _check_line_shape(line, model_id="iforest", unit_set=docs[0].unit_set)
            for forbidden in (
                str(MARK),
                "311.123456789",
                "Air temperature",
                "Torque",
                "Type",
                "e04-s3",  # neither the request id nor the idempotency key
                digest_json(recs[0]).removeprefix("sha256:"),
                *(d.input.removeprefix("sha256:") for d in docs),  # the plain digests of the response
            ):
                assert forbidden not in raw, forbidden

            # refused requests write nothing
            n = len(read_explanation_records(paths))
            assert c.post(EXPLAIN, json=body_of([dict(recs[0], Type="ZQXSMS")])).status_code == 422
            assert c.post(EXPLAIN, json=body_of(recs * 3)).status_code == 413
            assert len(read_explanation_records(paths)) == n

            # the key cannot be used: refused before anything is computed, no explanation returned
            key_file = paths.operator / "keys" / "record-digest.key"
            calls = len(served.sizes)
            key_file.chmod(0o644)
            try:
                r = c.post(EXPLAIN, json=body_of(recs[:1]))
            finally:
                key_file.chmod(0o600)
            assert r.status_code == 503 and r.json()["error"] == "record_unavailable"
            assert "explanations" not in r.json() and len(served.sizes) == calls
            assert c.post(EXPLAIN, json=body_of(recs[:1])).status_code == 200

            # the record cannot be written: the explanation is withheld
            blocker = tmp_path / "not-a-dir"
            blocker.write_text("")
            monkeypatch.setattr(xlog, "directory", blocker / "explanations")
            r = c.post(EXPLAIN, json=body_of(recs[:1]))
            assert r.status_code == 503 and r.json()["error"] == "record_unavailable"
            assert "explanations" not in r.json()
            monkeypatch.setattr(xlog, "directory", explanations_dir(paths))
            assert len(read_explanation_records(paths)) == n + 1
    finally:
        store.close()

    # an SMS-like text (a synthetic registered case): its words reach the caller, never the record
    monkeypatch.setitem(registry.CASE_SPECS, "nlp_demo", _TextSpec())
    text = _TextPredictor()
    fake = LoadedCandidate(
        candidate=text.info.candidate,
        object_digest="sha256:" + "8" * 64,
        bundle_dir=tmp_path,
        # a candidate.v1 shell: explanations are computed for candidate.v1 only (the M5 documents), and the
        # synthetic spec reads nothing from it. `manifest=None` (as before M7) is refused like a candidate.v2.
        manifest=CandidateManifest.model_construct(),
        predictor=text,
        warmed=True,
    )
    no_manifest = dataclasses.replace(fake, manifest=None)  # type: ignore[arg-type]
    unsupported = explainer_for(paths, no_manifest)
    assert isinstance(unsupported, UnavailableExplainer) and V2_UNSUPPORTED in unsupported.reason
    text_log = ExplanationLog(tmp_path / "text-explanations", RecordDigester.for_paths(paths))
    text_explainer = explainer_for(paths, fake, log=text_log)
    assert isinstance(text_explainer, OnlineExplainer)
    sms = [{"text": "ZQXSMS jackpotzz claimqq now"}, {"text": "see you at noon"}]
    with client(create_app(text, warm_up=False, explainer=text_explainer)) as c:
        r = c.post(EXPLAIN, json=body_of(sms))
        assert r.status_code == 200, r.text
        docs = _docs(r.json())
        first = {u.unit: u.contribution for u in docs[0].contributions}
        assert first["w1"] == pytest.approx(0.45) and first["w2"] == pytest.approx(0.3)
        assert first["w0"] == 0.0 and first["w3"] == 0.0  # dummy words get exactly 0
        assert docs[0].prediction == text.predict([sms[0]])[0]["spam_score"]
        assert all(d.case == "nlp_demo" and d.candidate == text.info.candidate for d in docs)
    [entry] = text_log.read()
    raw = next((tmp_path / "text-explanations").glob("*.jsonl")).read_text(encoding="utf-8")
    _check_line_shape(json.loads(raw), model_id="synthetic-text", unit_set="synthetic-words/1")
    for word in ("ZQXSMS", "jackpotzz", "claimqq", "noon", "see you", "w1", "w2"):
        assert word not in raw, word
    for item, rec in zip(entry.inputs, sms, strict=True):
        assert item.input_digest.endswith(
            RecordDigester.for_paths(paths).record_digest(rec).removeprefix("sha256:")
        )
        assert digest_json(rec).removeprefix("sha256:") not in raw
    assert [len(i.contributions) for i in entry.inputs] == [4, 4]


# ----------------------------------------------------------------------------- review regressions


class _SpyDigester(RecordDigester):  # type: ignore[misc]  # (an untyped import for mypy here)
    """The project's record-digest key; every key check is logged as "key"."""

    def __init__(self, path: Path, events: list[str]) -> None:
        super().__init__(path)
        self.events = events

    def current(self) -> Any:
        self.events.append("key")
        return super().current()


class _SpySpec:
    """The anomaly case spec; every call of its trusted request builder is logged as "build"."""

    def __init__(self, inner: Any, events: list[str]) -> None:
        self._inner = inner
        self.events = events
        self.built: list[dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def request(self, context: CaseContext, record: Mapping[str, Any]) -> dict[str, Any]:
        self.events.append("build")
        out: dict[str, Any] = self._inner.request(context, record)
        self.built.append(copy.deepcopy(out))
        return out


class _Lenient(Served):
    """A permissive candidate: its validate and predict drop an extra `note` field (so it accepts
    records the case's trusted builder refuses); every call is logged and every batch is kept."""

    def __init__(self, inner: Predictor, events: list[str]) -> None:
        super().__init__(inner)
        self.events = events
        self.batches: list[list[dict[str, Any]]] = []

    @staticmethod
    def _strip(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [{k: v for k, v in r.items() if k != "note"} for r in records]

    def validate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        self.events.append("validate")
        return super().validate(self._strip(records))

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        self.events.append("predict")
        self.batches.append(copy.deepcopy([dict(r) for r in records]))
        return super().predict(self._strip(records))


def test_explain_explains_the_builders_request_after_the_key_and_validate_checks(
    project: dict[str, Any], tmp_path: Path
) -> None:
    """Review finding 1: the explained request is the case builder's (never the caller's record), and
    the checks run in the order key -> the candidate's validate -> the builder -> predictor calls."""
    paths: FactoryPaths = project["paths"]
    loaded = loaded_of(project)
    events: list[str] = []
    key_path = _digester(paths, loaded).path
    xlog = ExplanationLog(tmp_path / "explanations", _SpyDigester(key_path, events))
    spec = _SpySpec(registry.spec_for("anomaly_demo"), events)
    ctx = spec.context(paths, loaded.manifest)
    explainer = OnlineExplainer(spec, ctx, loaded.predictor.info, log=xlog)  # type: ignore[arg-type]
    served = _Lenient(loaded.predictor, events)
    rec = project["records"][0]
    # integers: the candidate's validate accepts them, the case builder turns them into floats
    as_ints = {k: (v if k == ft.TYPE_COLUMN else round(v)) for k, v in rec.items()}
    expected = {k: (v if k == ft.TYPE_COLUMN else float(v)) for k, v in as_ints.items()}
    assert digest_json(expected) != digest_json(as_ints)
    with client(create_app(served, warm_up=False, explainer=explainer)) as c:
        r = c.post(EXPLAIN, json=body_of([as_ints]))
        assert r.status_code == 200, r.text
        [doc] = _docs(r.json())
        # the builder's output (independently computed here), once for the check, once to explain
        assert spec.built == [expected, expected]
        assert doc.input == request_digest(expected) != request_digest(as_ints)
        first_call = served.batches[0]
        assert first_call == [expected]
        assert all(type(first_call[0][k]) is float for k in expected if k != ft.TYPE_COLUMN)
        # every evaluated request is the builder's request with some units at their references
        refs = {u.unit: u.value for u in doc.reference}
        for batch in served.batches:
            for req in batch:
                assert all(req[k] in (expected[k], refs[k]) for k in expected)
                assert all(type(req[k]) is type(expected[k]) for k in expected)
        p = c.post(PREDICT, json=body_of([as_ints]))
        assert doc.prediction == p.json()["predictions"][0]["anomaly_score"]
        first = {e: events.index(e) for e in ("key", "validate", "build", "predict")}
        assert first["key"] < first["validate"] < first["build"] < first["predict"], events

        # validate accepts, the builder refuses: 422, nothing computed (predict accepts the record)
        noted = dict(rec, note="free text")
        assert c.post(PREDICT, json=body_of([noted])).status_code == 200
        events.clear()
        n_batches = len(served.batches)
        r = c.post(EXPLAIN, json=body_of([rec, noted]))
        assert r.status_code == 422 and r.json()["error"] == "invalid_input", r.text
        assert [e["index"] for e in r.json()["errors"]] == [1]
        assert "cannot be explained" in r.json()["errors"][0]["error"]
        assert "explanations" not in r.json() and len(served.batches) == n_batches
        assert "predict" not in events and events.index("key") < events.index("validate")
        assert events.index("validate") < events.index("build")

        # the key cannot be used: refused before validate, the builder or any predictor call
        events.clear()
        key_path.chmod(0o644)
        try:
            r = c.post(EXPLAIN, json=body_of([rec]))
        finally:
            key_path.chmod(0o600)
        assert r.status_code == 503 and r.json()["error"] == "record_unavailable"
        assert events == ["key"]
    assert len(xlog.read()) == 1


def test_cancelled_explanation_is_not_finished_or_recorded(project: dict[str, Any], tmp_path: Path) -> None:
    """Review finding 2: a request whose handler is cancelled (client gone, server stopping) is
    answered to nobody, so its explanation stops at its next predictor call and is never recorded."""
    paths: FactoryPaths = project["paths"]
    loaded = loaded_of(project)
    recs = project["records"][:2]
    xlog = ExplanationLog(tmp_path / "explanations", _digester(paths, loaded))
    served = Served(loaded.predictor)
    explainer = OnlineExplainer.for_candidate(
        paths, loaded, limits=ExplainLimits(max_records=2), log=xlog, clock=FakeClock()
    )
    app = create_app(served, warm_up=False, explainer=explainer)

    async def cancel_while_held(n_records: int) -> list[int]:
        served.arm(8)
        n0 = len(served.sizes)
        guard = time.monotonic() + GUARD_S
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as c,
        ):
            task = asyncio.create_task(c.post(EXPLAIN, json=body_of(recs[:n_records])))
            while not served.entered.is_set():
                assert time.monotonic() < guard and not task.done()
                await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            served.release.set()
            while (await c.get("/readyz")).json()["explain"]["in_flight"]:
                assert time.monotonic() < guard
                await asyncio.sleep(0.01)
        return served.sizes[n0:]

    # two records: after the held call of record 0 it stops; record 1 is never evaluated
    assert asyncio.run(cancel_while_held(2)) == [1, 63]
    # one record: the held call is its last, so it runs to its end - and is still not recorded
    assert asyncio.run(cancel_while_held(1)) == [1, 63]
    assert not served.hold_expired and xlog.read() == []
    served.arm(0)
    with client(app) as c:
        assert c.post(EXPLAIN, json=body_of(recs[:1])).status_code == 200
    assert len(xlog.read()) == 1


def _lines(directory: Path) -> int:
    return sum(len(f.read_bytes().splitlines()) for f in directory.glob("*.jsonl"))


def _mode(path: Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


def test_explanation_log_is_private_and_consistent_with_the_response(
    project: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review findings 5 and 6: the log directory and files are this user's only (0700/0600 whatever
    the umask, tightened when they exist), a symlinked directory is refused, and the response and the
    record agree: 503 leaves no line, 200 leaves exactly one."""
    paths: FactoryPaths = project["paths"]
    loaded = loaded_of(project)
    digester = _digester(paths, loaded)
    rec = project["records"][0]

    def explain_with(directory: Path) -> int:
        ex = OnlineExplainer.for_candidate(paths, loaded, log=ExplanationLog(directory, digester))
        with client(create_app(loaded.predictor, warm_up=False, explainer=ex)) as c:
            return int(c.post(EXPLAIN, json=body_of([rec])).status_code)

    previous = os.umask(0o022)
    try:
        fresh = tmp_path / "a" / "b" / "explanations"  # missing parents
        assert explain_with(fresh) == 200
        assert [_mode(p) for p in (tmp_path / "a", tmp_path / "a" / "b", fresh)] == [0o700] * 3
        assert [_mode(f) for f in fresh.glob("*.jsonl")] == [0o600]
        loose = tmp_path / "loose"  # an existing directory and file with group/other access
        loose.mkdir()
        loose.chmod(0o755)
        now = datetime.now(UTC)
        existing = [ExplanationLog(loose, digester).path_for(now + timedelta(days=d)) for d in (0, 1)]
        for f in existing:  # today's and tomorrow's file (the request may cross midnight UTC)
            f.write_text("")
            f.chmod(0o644)
        assert explain_with(loose) == 200 and _mode(loose) == 0o700
        assert _lines(loose) == 1 and all(
            _mode(f) == 0o600 for f in loose.glob("*.jsonl") if f.stat().st_size
        )
        target = tmp_path / "elsewhere"  # a symlinked log directory is refused, nothing is written
        target.mkdir(mode=0o700)
        link = tmp_path / "link"
        link.symlink_to(target, target_is_directory=True)
        assert explain_with(link) == 503 and list(target.iterdir()) == []
    finally:
        os.umask(previous)

    real_fsync = sx._fsync

    def failing(kind: str) -> Any:
        def fsync(fd: int) -> None:
            if stat.S_ISDIR(os.fstat(fd).st_mode) == (kind == "dir"):
                raise OSError(errno.EIO, "simulated fsync failure")
            real_fsync(fd)

        return fsync

    d = tmp_path / "consistent"
    fresh_parent = tmp_path / "consistent-new" / "explanations"
    monkeypatch.setattr(sx, "_fsync", failing("dir"))  # directory entries cannot be made durable
    assert explain_with(fresh_parent) == 503 and _lines(fresh_parent) == 0  # a new directory
    d.mkdir(mode=0o700)  # an existing directory, the day's file is new: its entry cannot be synced
    assert explain_with(d) == 503 and _lines(d) == 0
    monkeypatch.setattr(sx, "_fsync", real_fsync)
    assert explain_with(d) == 200 and _lines(d) == 1
    size = sum(f.stat().st_size for f in d.glob("*.jsonl"))
    monkeypatch.setattr(sx, "_fsync", failing("file"))  # the line's own fsync fails: it is cut off
    assert explain_with(d) == 503 and _lines(d) == 1
    assert sum(f.stat().st_size for f in d.glob("*.jsonl")) == size
    monkeypatch.setattr(sx, "_fsync", real_fsync)
    assert explain_with(d) == 200 and _lines(d) == 2
