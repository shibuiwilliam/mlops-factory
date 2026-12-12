"""V04 (unit): the asynchronous inference job API, its ledger, its limits and its activities, without a
Temporal server (the workflow itself is exercised in tests/integration/test_v04_async_inference.py).

V04-S3: the limits (concurrent jobs, input size, record count, result retention, deadline) refuse explicitly;
        input and result text never reach a log, an event, the job database or a Temporal payload (digests,
        counts and closed codes only).
Also here (the logic V04-S1/S2 rest on): idempotency, owner-only access, cancel is final, expiry stays in the
state, the same validation as online, recovery after a restart, and the activity's treatment of every answer
of the router (a recorded prediction is stored, anything else is not), with a router double.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import dataclasses
import json
import logging
import os
import re
import stat
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from starlette.testclient import TestClient
from temporalio.exceptions import ApplicationError
from temporalio.testing import ActivityEnvironment

from mlops_factory.control.budget import STOP_FLAG, Budget
from mlops_factory.control.ledger import Ledger
from mlops_factory.interfaces.predictor import InvalidInput, PredictorInfo
from mlops_factory.orchestration import inference as inf
from mlops_factory.orchestration.payloads import (
    PayloadRefused,
    ensure_payload_safe,
    ensure_value_safe,
)
from mlops_factory.paths import FactoryPaths
from mlops_factory.runtime import exclusive
from mlops_factory.runtime.router import publish_route
from mlops_factory.serving.app import create_app
from mlops_factory.serving.jobs import (
    JOB_ID,
    REASONS,
    JobLimits,
    JobRecord,
    JobRejected,
    JobService,
    JobStore,
    JobStoreError,
    public_view,
)

CASE = "anomaly_demo"
CAND = "sha256:" + "a" * 64
OTHER = "sha256:" + "b" * 64
REL = "rel-" + "a" * 64
IN_MARK = "ZZINPUTMARK_91"  # raw input text that must never reach a log, an event or the database
OUT_MARK = "ZZOUTPUTMARK_77"  # raw result text: only the owner's GET may show it
TOKENS = {"tok-alice": "alice", "tok-bob": "bob"}
ROOT = Path(__file__).resolve().parents[2]


class Clock:
    def __init__(self) -> None:
        self.t = 1_800_000_000.0

    def __call__(self) -> float:
        return self.t


class TextPredictor:
    """A Predictor of free text (like the NLP case) whose validation quotes the value in its error text."""

    def __init__(self) -> None:
        self._info = PredictorInfo(
            case=CASE,
            candidate=CAND,
            model_id="toy-text",
            model_version=1,
            input_schema="sha256:" + "1" * 64,
            output_schema="sha256:" + "2" * 64,
            preprocess_version="toy-1",
            max_batch=8,
        )
        self.validated: list[int] = []
        self.predicted = 0

    @property
    def info(self) -> PredictorInfo:
        return self._info

    def validate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        self.validated.append(len(records))
        errors = []
        for i, r in enumerate(records):
            t = r.get("text")
            if not isinstance(t, str) or not t.strip():
                errors.append({"index": i, "field": "text", "error": "must be a non-empty string"})
            elif t == "BOOM":
                raise RuntimeError(f"validator exploded on {t} {IN_MARK}")
        if errors:
            raise InvalidInput(errors)
        return [dict(r) for r in records]

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        self.predicted += 1
        return [{"label": "ham"} for _ in self.validate(records)]

    def warmup(self) -> None:
        pass


class FakeSubmitter:
    def __init__(self) -> None:
        self.started: list[str] = []
        self.cancelled: list[str] = []
        self.states: dict[str, str] = {}
        self.fail_start = False
        self.fail_state: set[str] = set()

    async def start(self, job: JobRecord) -> str:
        if self.fail_start:
            raise ConnectionError(f"the engine is down ({IN_MARK})")
        self.started.append(job.job_id)
        return inf.workflow_id_for(job.job_id)

    async def cancel(self, job: JobRecord) -> None:
        self.cancelled.append(job.job_id)

    async def state(self, job: JobRecord) -> Any:
        if job.job_id in self.fail_state:
            raise ConnectionError("unknown")
        return self.states.get(job.job_id, "running")


class TokenAuth:
    def authenticate(self, authorization: str | None) -> str | None:
        if not authorization or not authorization.startswith("Bearer "):
            return None
        return TOKENS.get(authorization.removeprefix("Bearer "))


def bearer(token: str = "tok-alice") -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@dataclasses.dataclass
class World:
    client: TestClient
    store: JobStore
    service: JobService
    submitter: FakeSubmitter
    clock: Clock
    predictor: TextPredictor
    directory: Path

    def post(self, records: Any, *, key: str | None = None, token: str = "tok-alice") -> httpx.Response:
        headers = {**bearer(token), "Content-Type": "application/json"}
        if key is not None:
            headers["Idempotency-Key"] = key
        return self.client.post("/v1/jobs", content=json.dumps({"records": records}), headers=headers)

    def make(self, text: str = "hello there", **kw: Any) -> str:
        r = self.post([{"text": text}], **kw)
        assert r.status_code in (200, 202), r.text
        return str(r.json()["job_id"])

    def complete(self, job_id: str, predictions: list[dict[str, Any]] | None = None) -> bytes:
        """What the activity does on a recorded prediction."""
        rec = self.store.claim_run(job_id)
        assert rec is not None
        body = json.dumps(
            {"candidate": CAND, "model_version": 1, "predictions": predictions or [{"label": "ham"}]},
            separators=(",", ":"),
        ).encode()
        assert self.store.finish_success(job_id, body, release_id=REL, candidate=CAND, model_version=1)
        return body


@contextlib.contextmanager
def build_world(
    tmp_path: Path, limits: JobLimits | None = None, *, sweep_s: float = 3600.0
) -> Iterator[World]:
    clock = Clock()
    roomy = JobLimits(max_records=4, max_active_jobs=32, max_active_per_owner=32)
    store = JobStore(tmp_path / "jobs", limits=limits or roomy, clock=clock)
    submitter = FakeSubmitter()
    service = JobService(store, submitter, TokenAuth(), sweep_interval_s=sweep_s)
    predictor = TextPredictor()
    app = create_app(predictor, warm_up=False, jobs=service)
    # the lifespan runs on entering the client: the model becomes ready, the job recovery runs
    with TestClient(app, base_url="http://127.0.0.1") as client:
        yield World(client, store, service, submitter, clock, predictor, tmp_path / "jobs")


@pytest.fixture
def world(tmp_path: Path) -> Iterator[World]:
    with build_world(tmp_path) as w:
        yield w


# ----------------------------------------------------------------------------- V04-S3: limits


def test_records_input_size_and_concurrent_jobs_are_refused_explicitly(tmp_path: Path) -> None:
    limits = JobLimits(max_active_jobs=3, max_active_per_owner=2, max_records=4, max_input_bytes=300)
    with build_world(tmp_path, limits) as w:
        _limits_scenario(w)


def _limits_scenario(w: World) -> None:
    # more records than the job limit (4 < the predictor's own max_batch of 8): 413, nothing stored
    r = w.post([{"text": "a b"}] * 5)
    assert r.status_code == 413 and r.json()["error"] == "too_many_records"
    # input bigger than the byte limit (declared before reading, and also while streaming)
    big = w.post([{"text": "x" * 400}])
    assert big.status_code == 413 and big.json()["error"] == "payload_too_large"
    assert w.store.active_count() == 0 and w.submitter.started == []
    assert list((w.directory / "inputs").iterdir()) == []

    a1, a2 = w.make("one"), w.make("two")
    third = w.post([{"text": "three"}])  # alice already has her 2
    assert third.status_code == 429 and third.json()["error"] == "too_many_jobs"
    assert int(third.headers["Retry-After"]) > 0
    b1 = w.make("bob one", token="tok-bob")  # bob has room, the store has 1 slot left
    fourth = w.post([{"text": "four"}], token="tok-bob")  # the store (3) is full
    assert fourth.status_code == 429 and fourth.json()["error"] == "too_many_jobs"
    assert w.store.active_count() == 3
    # a cancel frees the slot: the refusal was about concurrency, not a permanent state
    assert w.client.delete(f"/v1/jobs/{a1}", headers=bearer()).status_code == 200
    assert w.post([{"text": "five"}], token="tok-bob").status_code == 202
    assert {j.job_id for j in w.store.unfinished()} >= {a2, b1} and a1 not in {
        j.job_id for j in w.store.unfinished()
    }


def test_the_limit_values_are_validated_and_profile_caps_exist() -> None:
    for bad in (
        {"max_active_jobs": 0},
        {"max_records": -1},
        {"result_ttl_s": 0},
        {"deadline_s": float("nan")},
    ):
        with pytest.raises(ValueError):
            JobLimits(**bad)
    with pytest.raises(ValueError):
        JobLimits(max_active_jobs=1, max_active_per_owner=2)
    lite, std = JobLimits.for_profile("lite"), JobLimits.for_profile("standard")
    assert lite.max_active_jobs < std.max_active_jobs
    with pytest.raises(ValueError):
        JobLimits.for_profile("giant")


def test_result_retention_ends_in_a_visible_expired_state(world: World) -> None:
    job = world.make()
    world.complete(job)
    ok = world.client.get(f"/v1/jobs/{job}", headers=bearer())
    assert ok.status_code == 200 and ok.json()["state"] == "succeeded"
    assert ok.json()["result"]["predictions"] == [{"label": "ham"}]
    (result_file,) = (world.directory / "results").glob(f"{job}.*.json")

    world.clock.t += world.store.limits.result_ttl_s + 1
    gone = world.client.get(f"/v1/jobs/{job}", headers=bearer())
    assert gone.status_code == 200
    doc = gone.json()
    assert doc["state"] == "expired" and doc["reason"] == "retention" and "result" not in doc
    assert doc["result_digest"] == ok.json()["result_digest"]  # the fact that it succeeded stays
    assert not result_file.exists()
    kinds = [e["kind"] for e in world.store.events(job)]
    assert kinds == ["created", "attempt_started", "succeeded", "expired"]


def test_a_job_that_misses_its_deadline_expires_and_is_never_run(world: World) -> None:
    job = world.make()
    assert (world.directory / "inputs" / f"{job}.json").is_file()
    world.clock.t += world.store.limits.deadline_s + 1
    doc = world.client.get(f"/v1/jobs/{job}", headers=bearer()).json()
    assert doc["state"] == "expired" and doc["reason"] == "deadline"
    assert not (world.directory / "inputs" / f"{job}.json").exists()  # the input is not kept
    assert world.store.claim_run(job) is None  # a late activity does not run it
    assert world.service.limits.deadline_s == world.store.limits.deadline_s


def test_sweep_removes_orphan_files_and_prunes_old_rows(world: World) -> None:
    job = world.make()
    world.complete(job)
    orphan = world.directory / "results" / "ij-0000000000-0000000000-000000000.json"
    orphan.write_bytes(b"{}")
    old = time.time() - 1000
    os.utime(orphan, (old, old))  # a crash left it behind
    young = world.directory / "results" / "ij-1111111111-1111111111-111111111.json"
    young.write_bytes(b"{}")  # a file being written right now is never an orphan, whatever the clock says
    world.clock.t += world.store.limits.row_keep_s + world.store.limits.result_ttl_s + 5
    world.store.sweep()
    assert not orphan.exists() and young.exists()
    assert world.store.peek(job) is None and world.store.events(job) == []


# ----------------------------------------------------------------------------- V04-S3: no raw values


def _all_bytes(directory: Path) -> bytes:
    return b"".join(p.read_bytes() for p in sorted(directory.glob("jobs.sqlite*")))


def test_input_and_result_text_never_reach_logs_events_or_the_database(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    job = world.make(f"my secret {IN_MARK} message")
    # while the job waits, the input exists only in its private file, never in the database or an event
    input_file = world.directory / "inputs" / f"{job}.json"
    assert IN_MARK.encode() in input_file.read_bytes()
    assert IN_MARK.encode() not in _all_bytes(world.directory)
    assert stat.S_IMODE(input_file.stat().st_mode) == 0o600
    assert stat.S_IMODE((world.directory / "inputs").stat().st_mode) == 0o700

    # error paths that quote values: a validator that raises with the text, an engine error with the text
    boom = world.post([{"text": "BOOM"}])
    assert boom.status_code == 500 and IN_MARK not in boom.text
    world.submitter.fail_start = True
    down = world.post([{"text": f"another {IN_MARK}"}])
    assert down.status_code == 503 and down.json()["error"] == "orchestration_unavailable"
    assert IN_MARK not in down.text
    world.submitter.fail_start = False

    world.complete(job, [{"label": "ham", "echo": OUT_MARK}])
    mine = world.client.get(f"/v1/jobs/{job}", headers=bearer())
    assert OUT_MARK in mine.text and IN_MARK not in mine.text  # the owner reads the result, never the input
    assert not input_file.exists()  # the input is gone once the job ended

    everything = (
        caplog.text
        + json.dumps(world.store.events())
        + _all_bytes(world.directory).decode("latin-1")
        + json.dumps([public_view(j) for j in world.store.unfinished()])
    )
    assert IN_MARK not in everything and OUT_MARK not in everything
    # the logs name job ids, classes and counts: nothing else
    assert "ConnectionError" in caplog.text  # the class name of the failure is all that is logged
    events = json.dumps(world.store.events(job))
    assert "hmac-sha256:" in events and OUT_MARK not in events  # the digest of the input is keyed


def test_an_event_can_only_hold_codes_digests_and_numbers(world: World) -> None:
    from mlops_factory.serving import jobs as j

    with pytest.raises(ValueError):
        j._safe_detail({"reason": "some free text with spaces"})
    with pytest.raises(ValueError):
        j._safe_detail({"reason": {"nested": "x"}})
    with pytest.raises(ValueError):
        j._safe_detail({"Reason": "ok"})
    assert json.loads(j._safe_detail({"reason": "deadline", "n": 3, "ok": True, "d": None})) == {
        "reason": "deadline",
        "n": 3,
        "ok": True,
        "d": None,
    }


def test_payloads_carry_refs_and_codes_only() -> None:
    req = inf.InferenceJobRequest(job="ij-1234567890-1234567890-123456789", case=CASE)  # type: ignore[arg-type]
    ensure_payload_safe(req)
    with pytest.raises(ValueError):  # a field for records is not part of the type
        inf.InferenceJobRequest(job=req.job, case=CASE, records=[{"text": IN_MARK}])  # type: ignore[call-arg]
    with pytest.raises(PayloadRefused):  # nor can one be smuggled in as a dict
        ensure_value_safe({"job": req.job, "records": [{"text": IN_MARK}]})
    with pytest.raises(PayloadRefused):
        ensure_value_safe({"job": req.job, "note": f"my secret {IN_MARK} text here"})
    with pytest.raises(ValueError):
        inf.InferenceJobRequest(job=f"free text {IN_MARK}", case=CASE)  # type: ignore[arg-type]
    for reason in REASONS:  # every reason of the vocabulary is accepted by the payload guard
        ensure_payload_safe(
            inf.RunOutcome(job=req.job, state="failed", reason=reason, http_status=503)  # type: ignore[arg-type]
        )
        ensure_payload_safe(inf.SettleRequest(job=req.job, how="failed", reason=reason))  # type: ignore[arg-type]


# ----------------------------------------------------------------------------- the API


def test_accept_poll_and_the_same_validation_as_online(world: World) -> None:
    r = world.post([{"text": "good one"}], key="client-key-1")
    assert r.status_code == 202
    doc = r.json()
    assert JOB_ID.fullmatch(doc["job_id"]) and doc["state"] == "queued" and doc["case"] == CASE
    assert (
        r.headers["Location"] == f"/v1/jobs/{doc['job_id']}"
        and r.headers["Idempotency-Key"] == "client-key-1"
    )
    assert "X-Factory-Candidate" not in r.headers  # a job is not answered by the process that hosts the route
    assert world.submitter.started == [doc["job_id"]]
    polled = world.client.get(doc["status_url"], headers=bearer())
    assert polled.status_code == 200 and polled.json()["state"] == "queued" and "result" not in polled.json()

    # an invalid record: the SAME 422 and the same error list as the online route, nothing stored
    bad = [{"text": "ok"}, {"text": "   "}]
    online = world.client.post("/v1/predict", json={"records": bad})
    job = world.post(bad)
    assert job.status_code == online.status_code == 422
    assert job.json()["error"] == online.json()["error"] == "invalid_input"
    assert (
        job.json()["errors"]
        == online.json()["errors"]
        == [{"index": 1, "field": "text", "error": "must be a non-empty string"}]
    )
    assert world.store.active_count() == 1
    # the shape checks are the online ones
    assert (
        world.client.post(
            "/v1/jobs", content=b"{", headers={**bearer(), "Content-Type": "application/json"}
        ).json()["error"]
        == "invalid_json"
    )
    assert (
        world.client.post(
            "/v1/jobs", content=b"{}", headers={**bearer(), "Content-Type": "text/plain"}
        ).status_code
        == 415
    )
    assert world.post([]).status_code == 422
    assert world.post([{"text": "k"}], key="not a token!").json()["error"] == "invalid_idempotency_key"


def test_the_same_idempotency_key_never_makes_a_second_job(world: World) -> None:
    first = world.post([{"text": "one"}], key="k1")
    again = world.post([{"text": "one"}], key="k1")
    assert first.status_code == 202 and again.status_code == 202
    assert first.json()["job_id"] == again.json()["job_id"]
    assert again.headers["Idempotent-Replayed"] == "true"
    assert world.submitter.started == [first.json()["job_id"]]  # one workflow
    assert world.store.active_count() == 1
    clash = world.post([{"text": "two"}], key="k1")  # same key, another input
    assert clash.status_code == 409 and clash.json()["error"] == "idempotency_key_reused"
    other = world.post([{"text": "one"}], key="k1", token="tok-bob")  # keys are per owner
    assert other.status_code == 202 and other.json()["job_id"] != first.json()["job_id"]
    # a replay after the job finished answers 200 with the final job (and its result for the owner's GET)
    job = first.json()["job_id"]
    world.complete(job)
    done = world.post([{"text": "one"}], key="k1")
    assert done.status_code == 200 and done.json()["state"] == "succeeded" and done.json()["job_id"] == job
    # no key: every request is its own job
    assert world.make("x") != world.make("x")


def test_only_the_owner_reads_or_cancels_a_job(world: World) -> None:
    job = world.make()
    world.complete(job)
    for call in (world.client.get, world.client.delete):
        mine = call(f"/v1/jobs/{job}", headers=bearer("tok-alice"))
        theirs = call(f"/v1/jobs/{job}", headers=bearer("tok-bob"))
        unknown = call("/v1/jobs/ij-0000000000-0000000000-000000000", headers=bearer("tok-bob"))
        malformed = call("/v1/jobs/not-a-job", headers=bearer("tok-alice"))
        assert mine.status_code in (200, 409)
        # another owner's job looks exactly like an unknown one: no probing of ids
        assert theirs.status_code == unknown.status_code == malformed.status_code == 404
        assert theirs.json() == unknown.json() == {"error": "job_not_found", "detail": "no such job"}
        assert call(f"/v1/jobs/{job}").status_code == 401
        bad = call(f"/v1/jobs/{job}", headers=bearer("tok-mallory"))
        assert bad.status_code == 401 and bad.headers["WWW-Authenticate"] == "Bearer"
    assert world.client.post("/v1/jobs", json={"records": [{"text": "x"}]}).status_code == 401
    assert world.client.get(f"/v1/jobs/{job}", headers={"Authorization": "Basic abc"}).status_code == 401
    # bob's attempts did nothing: the only change is alice's own DELETE (the result erased, a tombstone left)
    assert world.client.get(f"/v1/jobs/{job}", headers=bearer()).json()["state"] == "deleted"
    assert [e["kind"] for e in world.store.events(job)].count("deleted") == 1


def test_cancel_is_final_and_a_late_result_is_discarded(world: World) -> None:
    job = world.make()
    claimed = world.store.claim_run(job)  # the activity is running
    assert claimed is not None and claimed.state == "running"
    out = world.client.delete(f"/v1/jobs/{job}", headers=bearer())
    assert out.status_code == 200 and out.json()["state"] == "cancelled"
    assert out.json()["reason"] == "cancelled_by_owner" and world.submitter.cancelled == [job]
    # the activity finishes after the cancel: nothing is published, the file is removed
    body = json.dumps({"candidate": CAND, "model_version": 1, "predictions": [{"label": "ham"}]}).encode()
    assert world.store.finish_success(job, body, release_id=REL, candidate=CAND, model_version=1) is False
    assert list((world.directory / "results").glob(f"{job}*")) == []
    assert world.store.finish_failure(job, "timeout", 504) is False  # nor does a failure overwrite it
    assert world.store.claim_run(job) is None  # nor does a retry run it
    doc = world.client.get(f"/v1/jobs/{job}", headers=bearer()).json()
    assert doc["state"] == "cancelled" and "result" not in doc and doc["result_digest"] is None
    # cancelling again answers the same; a resubmission with the same key finds the cancelled job
    assert world.client.delete(f"/v1/jobs/{job}", headers=bearer()).json()["state"] == "cancelled"
    # DELETE of a job that SUCCEEDED erases its result at once and keeps a tombstone with the outcome
    done = world.make("later")
    world.complete(done)
    before = world.client.get(f"/v1/jobs/{done}", headers=bearer()).json()
    assert before["state"] == "succeeded" and before["result"]["predictions"]
    assert before["result_digest"].startswith("hmac-sha256:")  # keyed like the input digest
    erased = world.client.delete(f"/v1/jobs/{done}", headers=bearer())
    assert erased.status_code == 200 and erased.json()["state"] == "deleted"
    assert erased.json()["reason"] == "deleted_by_owner" and "result" not in erased.json()
    assert list((world.directory / "results").glob(f"{done}*")) == []
    tomb = world.client.get(f"/v1/jobs/{done}", headers=bearer()).json()
    assert (
        tomb["state"] == "deleted"
        and "result" not in tomb
        and tomb["result_digest"] == before["result_digest"]
    )
    assert (
        world.client.delete(f"/v1/jobs/{done}", headers=bearer()).json()["state"] == "deleted"
    )  # repeatable
    assert world.submitter.cancelled == [job, job, done, done]  # the workflow is told to stop, best effort
    # a job that failed or expired has nothing to erase and keeps its outcome
    failed = world.make("broken")
    world.store.finish_failure(failed, "timeout", 504)
    gone = world.client.delete(f"/v1/jobs/{failed}", headers=bearer())
    assert gone.status_code == 409 and gone.json()["error"] == "job_final"
    assert world.client.get(f"/v1/jobs/{failed}", headers=bearer()).json()["state"] == "failed"


def test_a_cancelled_idempotent_job_stays_cancelled_for_its_key(world: World) -> None:
    first = world.post([{"text": "one"}], key="kc").json()["job_id"]
    world.client.delete(f"/v1/jobs/{first}", headers=bearer())
    again = world.post([{"text": "one"}], key="kc")
    assert again.status_code == 200 and again.json()["state"] == "cancelled"  # not silently re-run
    assert world.submitter.started == [first]


def test_a_failed_start_accepts_nothing_and_leaves_the_key_free(world: World) -> None:
    world.submitter.fail_start = True
    r = world.post([{"text": "one"}], key="kf")
    assert r.status_code == 503 and r.json()["error"] == "orchestration_unavailable"
    assert int(r.headers["Retry-After"]) > 0
    # nothing was accepted, as the 503 says: no row, no events, no input file, no slot used
    assert world.store.events() == [] and world.store.unfinished() == []
    assert list((world.directory / "inputs").iterdir()) == []
    assert world.store.active_count() == 0
    # the SAME key with the same input works once the engine is back: a job and a workflow are made
    world.submitter.fail_start = False
    again = world.post([{"text": "one"}], key="kf")
    assert again.status_code == 202 and "Idempotent-Replayed" not in again.headers
    assert world.submitter.started == [again.json()["job_id"]]
    assert (
        world.client.get(f"/v1/jobs/{again.json()['job_id']}", headers=bearer()).json()["state"] == "queued"
    )


def test_a_job_that_began_running_is_failed_not_taken_back(world: World) -> None:
    """If the start reached the engine after all (the answer was lost) and an attempt began, taking the row
    back would lose a running job: it is failed explicitly instead."""
    rec = world.store.create(owner="alice", case=CASE, records=[{"text": "x"}], client_key="kr").record
    world.store.claim_run(rec.job_id)
    assert world.store.discard_unstarted(rec.job_id) is False
    assert world.store.peek(rec.job_id) is not None
    fresh = world.store.create(owner="alice", case=CASE, records=[{"text": "y"}], client_key="ky").record
    assert world.store.discard_unstarted(fresh.job_id) is True and world.store.peek(fresh.job_id) is None


def test_a_lost_or_altered_result_is_a_failed_job_never_a_success(world: World) -> None:
    job = world.make()
    world.complete(job)
    (path,) = (world.directory / "results").glob(f"{job}.*.json")
    path.write_bytes(path.read_bytes().replace(b"ham", b"spm"))  # altered after the fact
    doc = world.client.get(f"/v1/jobs/{job}", headers=bearer()).json()
    assert doc["state"] == "failed" and doc["reason"] == "result_lost" and "result" not in doc
    assert not path.exists()


def test_jobs_are_not_mounted_without_a_service() -> None:
    app = create_app(TextPredictor(), warm_up=False)
    with TestClient(app, base_url="http://127.0.0.1") as c:
        assert c.post("/v1/jobs", json={"records": []}).status_code == 404
        assert c.get("/v1/jobs/ij-0000000000-0000000000-000000000").status_code == 404


def test_the_model_must_be_ready_to_accept_a_job(world: World) -> None:
    world.client.app.state.serving.status = "warming"  # type: ignore[attr-defined]
    r = world.post([{"text": "x"}])
    assert r.status_code == 503 and r.json()["error"] == "not_ready"
    assert world.store.active_count() == 0 and world.predictor.validated == []


# ----------------------------------------------------------------------------- restart: recover


def test_recover_resumes_or_fails_every_unfinished_job_explicitly(world: World) -> None:
    keep, restart, lost, ended, unreachable, done = (world.make(f"t {i}") for i in range(6))
    world.store.claim_run(lost)  # running, but its workflow is gone
    world.store.claim_run(ended)  # running, its workflow ended without an outcome
    world.complete(done)
    world.submitter.states = {keep: "running", restart: "absent", lost: "absent", ended: "closed"}
    world.submitter.fail_state = {unreachable}
    world.submitter.started.clear()

    counts = asyncio.run(world.service.recover())
    assert counts == {"running": 1, "restarted": 1, "failed": 2, "unreachable": 1}
    assert world.submitter.started == [restart]  # a queued job whose start was lost gets its workflow
    states = {j: world.store.peek(j) for j in (keep, restart, lost, ended, unreachable, done)}
    assert states[keep].state == "queued" and states[restart].state == "queued"  # type: ignore[union-attr]
    assert (states[lost].state, states[lost].reason) == ("failed", "workflow_lost")  # type: ignore[union-attr]
    assert (states[ended].state, states[ended].reason) == ("failed", "workflow_ended")  # type: ignore[union-attr]
    assert states[unreachable].state == "queued"  # type: ignore[union-attr]  # unknown: left alone
    assert states[done].state == "succeeded"  # type: ignore[union-attr]
    assert states[lost].http_status == 503  # type: ignore[union-attr]
    # a second pass is a no-op
    again = asyncio.run(world.service.recover())
    assert again["failed"] == 0 and again["restarted"] == 1 and again["unreachable"] == 1


def test_the_app_recovers_jobs_when_it_starts(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs")
    submitter = FakeSubmitter()
    service = JobService(store, submitter, TokenAuth())
    job = store.create(owner="alice", case=CASE, records=[{"text": "x"}], client_key=None).record.job_id
    submitter.states = {job: "closed"}  # the engine lost the workflow while the API was down
    app = create_app(TextPredictor(), warm_up=False, jobs=service)
    with TestClient(app, base_url="http://127.0.0.1"):
        for _ in range(200):
            rec = store.peek(job)
            if rec is not None and rec.final:
                break
            threading.Event().wait(0.05)
    rec = store.peek(job)
    assert rec is not None and (rec.state, rec.reason) == ("failed", "workflow_ended")


# ----------------------------------------------------------------------------- the store itself


def test_the_store_is_private_and_refuses_a_loose_key(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs")
    key = tmp_path / "jobs" / "job.key"
    assert stat.S_IMODE(key.stat().st_mode) == 0o600 and key.stat().st_size == 32
    assert stat.S_IMODE((tmp_path / "jobs").stat().st_mode) == 0o700
    os.chmod(key, 0o644)
    with pytest.raises(JobStoreError):
        JobStore(tmp_path / "jobs")
    os.chmod(key, 0o600)
    key.write_bytes(b"short")
    with pytest.raises(JobStoreError):
        JobStore(tmp_path / "jobs")
    assert store.active_count() == 0


def test_every_transition_is_a_compare_and_swap(world: World) -> None:
    job = world.make()
    first = world.store.claim_run(job)
    again = world.store.claim_run(job)  # a retried attempt
    assert first is not None and again is not None and (first.attempt, again.attempt) == (1, 2)
    body = b'{"candidate":"%s","model_version":1,"predictions":[{"label":"ham"}]}' % CAND.encode()
    results: list[bool] = []

    def finish() -> None:
        results.append(world.store.finish_success(job, body, release_id=REL, candidate=CAND, model_version=1))

    threads = [threading.Thread(target=finish) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(results) == [False, False, False, True]  # one writer wins, the others find it final
    assert [e["kind"] for e in world.store.events(job)].count("succeeded") == 1
    with pytest.raises(ValueError):
        world.store.finish_failure(job, "not a reason", 500)


def test_job_events_are_append_only(world: World) -> None:
    import sqlite3

    job = world.make()
    conn = sqlite3.connect(world.store.db_path)
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        conn.execute("UPDATE inference_job_events SET kind='x' WHERE job_id=?", (job,))
    conn.close()


def test_unknown_case_owner_and_key_are_refused_by_the_store(world: World) -> None:
    rec = [{"text": "x"}]
    for kw, status in (
        ({"case": "unknown", "owner": "alice"}, 422),
        ({"case": CASE, "owner": ""}, 401),
        ({"case": CASE, "owner": "alice", "client_key": "bad key"}, 400),
    ):
        with pytest.raises(JobRejected) as exc:
            world.store.create(records=rec, **{"client_key": None, **kw})
        assert exc.value.status == status


# ----------------------------------------------------------------------------- the workflow (static)


def test_the_workflow_is_deterministic_by_construction() -> None:
    """Parse the workflow class: no clock, randomness, files, processes, sockets, HTTP or database."""
    tree = ast.parse((ROOT / "src/mlops_factory/orchestration/inference.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "InferenceJobWorkflow")
    banned = {"time", "datetime", "random", "os", "uuid", "subprocess", "socket", "httpx", "sqlite3", "open"}
    used = {n.id for n in ast.walk(cls) if isinstance(n, ast.Name)} | {
        n.value.id for n in ast.walk(cls) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
    }
    assert not used & banned, used & banned
    activities = {
        n.args[0].id
        for n in ast.walk(cls)
        if isinstance(n, ast.Call) and n.args and isinstance(n.args[0], ast.Name)
    }
    assert {"RUN", "SETTLE"} <= activities  # it orders two activities and does nothing else


# ----------------------------------------------------------------------------- classification


@pytest.mark.parametrize(
    ("status", "code", "kind", "reason"),
    [
        (200, None, "ok", "completed"),
        (None, None, "transient", "upstream_unavailable"),
        (503, "record_unavailable", "transient", "record_unavailable"),
        (503, "not_ready", "transient", "upstream_unavailable"),
        (503, "overloaded", "transient", "upstream_unavailable"),
        (503, "reserved_release_unavailable", "transient", "upstream_unavailable"),
        (409, "request_in_progress", "transient", "upstream_unavailable"),
        (504, "upstream_timeout", "transient", "timeout"),
        (504, "timeout", "transient", "timeout"),
        (409, "release_mismatch", "fatal", "release_mismatch"),
        (409, "idempotency_key_reused", "fatal", "upstream_refused"),
        (422, "invalid_input", "fatal", "invalid_input"),
        (422, "mixed_subjects", "fatal", "invalid_input"),
        (413, "payload_too_large", "fatal", "too_large"),
        (500, "inference_failed", "fatal", "predict_failed"),
        (500, "invalid_prediction", "fatal", "predict_failed"),
        (404, "unknown_route", "fatal", "upstream_refused"),
        (400, "invalid_json", "fatal", "upstream_refused"),
    ],
)
def test_classify_the_answers_of_the_router(
    status: int | None, code: str | None, kind: str, reason: str
) -> None:
    assert inf.classify(status, code) == (kind, reason)


def test_error_code_of_reads_only_our_codes() -> None:
    assert inf.error_code_of(b'{"error":"record_unavailable","detail":"x"}') == "record_unavailable"
    assert inf.error_code_of(b'{"error":"Free Text With Spaces"}') is None
    assert inf.error_code_of(b"not json") is None
    assert inf.error_code_of(b'{"error":"a"}' + b" " * 70000) is None


# ----------------------------------------------------------------------------- the activities


class Router:
    """A router double: records what it was asked and answers like the real one (headers, body)."""

    def __init__(self, *, status: int = 200, code: str | None = None, candidate: str = CAND) -> None:
        self.seen: list[tuple[str, str, dict[str, Any]]] = []
        self.status = status
        self.code = code
        self.candidate = candidate
        self.on_request: Callable[[], None] | None = None
        self.predictions: list[dict[str, Any]] | None = None
        self.release = REL
        self.record = True  # the worker behind the router records the prediction before it answers
        self.recorded: dict[str, tuple[str, str, str]] = {}

    def lookup(self, key: str) -> tuple[str, str, str] | None:
        """The ledger read of the activity: the prediction record of a key."""
        return self.recorded.get(key)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        doc = json.loads(request.content)
        self.seen.append((request.url.path, request.headers["idempotency-key"], doc))
        if self.on_request is not None:
            self.on_request()
        if self.status != 200:
            return httpx.Response(self.status, json={"error": self.code or "x", "detail": "d"})
        preds = self.predictions or [{"score": float(len(r["text"]))} for r in doc["records"]]
        if self.record:
            self.recorded[request.headers["idempotency-key"]] = ("ok", self.release, self.candidate)
        body = json.dumps({"candidate": self.candidate, "model_version": 3, "predictions": preds}).encode()
        return httpx.Response(
            200,
            content=body,
            headers={"x-factory-release": self.release, "content-type": "application/json"},
        )


@dataclasses.dataclass
class Act:
    acts: inf.InferenceActivities
    env: ActivityEnvironment
    store: JobStore
    router: Router
    root: Path
    paths: FactoryPaths

    def job(self, text: str = "hello world", n: int = 1) -> JobRecord:
        return self.store.create(
            owner="alice", case=CASE, records=[{"text": f"{text} {i}"} for i in range(n)], client_key=None
        ).record

    def req(self, rec: JobRecord, **kw: Any) -> inf.InferenceJobRequest:
        return inf.InferenceJobRequest(job=rec.job_id, case=CASE, **{"attempts": 3, **kw})  # type: ignore[arg-type]

    def attempt(self, n: int) -> None:
        self.env.info = dataclasses.replace(self.env.info, attempt=n)

    def run(self, rec: JobRecord, **kw: Any) -> inf.RunOutcome:
        out = asyncio.run(self.env.run(self.acts.run, self.req(rec, **kw)))
        assert isinstance(out, inf.RunOutcome)
        return out


@pytest.fixture
def act(tmp_path: Path) -> Act:
    router = Router()
    store = JobStore(tmp_path / ".factory" / "inference-jobs", limits=JobLimits())
    acts = inf.InferenceActivities(
        tmp_path,
        store=store,
        transport=httpx.MockTransport(router),
        verify=lambda c: None,
        recorded=router.lookup,
        training_wait_s=0.3,
        poll_s=0.05,
    )
    return Act(acts, ActivityEnvironment(), store, router, tmp_path, FactoryPaths(tmp_path))


def test_a_recorded_prediction_is_stored_for_the_job(act: Act) -> None:
    rec = act.job(n=2)
    out = act.run(rec)
    assert (out.state, out.reason, out.attempt) == ("succeeded", "completed", 1)
    # the request that went out: through the router, the case's predict route, the job's key, the records
    ((path, key, doc),) = act.router.seen
    assert path == f"/v1/{CASE}/predict" and key == inf.idempotency_key_for(rec.job_id)
    assert doc == {"records": [{"text": "hello world 0"}, {"text": "hello world 1"}]}
    done = act.store.peek(rec.job_id)
    assert done is not None and done.release_id == REL and done.candidate == CAND and done.model_version == 3
    stored = json.loads(act.store.read_result(done))
    assert stored["predictions"] == [{"score": 13.0}, {"score": 13.0}]
    assert not (act.store.directory / "inputs" / f"{rec.job_id}.json").exists()


def test_a_transient_answer_is_retried_until_the_last_attempt_then_the_job_fails(act: Act) -> None:
    rec = act.job()
    act.router.status, act.router.code = 503, "record_unavailable"
    for attempt in (1, 2):  # not the last: Temporal retries the activity with the same key
        act.attempt(attempt)
        with pytest.raises(ApplicationError):
            act.run(rec)
        now = act.store.peek(rec.job_id)
        assert now is not None and now.state == "running"
        assert list((act.store.directory / "results").glob(f"{rec.job_id}*")) == []
    act.attempt(3)
    out = act.run(rec)  # the last attempt ends the job: failed, 503, no result
    assert (out.state, out.reason, out.http_status) == ("failed", "record_unavailable", 503)
    assert {k for _, k, _ in act.router.seen} == {inf.idempotency_key_for(rec.job_id)}  # one key throughout
    kinds = [e["kind"] for e in act.store.events(rec.job_id)]
    assert kinds.count("attempt_failed") == 2 and kinds[-1] == "failed"
    ledger = act.store.peek(rec.job_id)
    assert ledger is not None and ledger.result_digest is None


def test_a_router_that_cannot_be_reached_fails_the_job_after_the_attempts(tmp_path: Path) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    store = JobStore(tmp_path / "jobs")
    acts = inf.InferenceActivities(
        tmp_path, store=store, transport=httpx.MockTransport(refuse), verify=lambda c: None
    )
    env = ActivityEnvironment()
    rec = store.create(owner="alice", case=CASE, records=[{"text": "x"}], client_key=None).record
    req = inf.InferenceJobRequest(job=rec.job_id, case=CASE, attempts=2)  # type: ignore[arg-type]
    with pytest.raises(ApplicationError):
        asyncio.run(env.run(acts.run, req))
    env.info = dataclasses.replace(env.info, attempt=2)
    out = asyncio.run(env.run(acts.run, req))
    assert (out.state, out.reason, out.http_status) == ("failed", "upstream_unavailable", 503)


@pytest.mark.parametrize(
    ("status", "code", "reason"),
    [
        (409, "release_mismatch", "release_mismatch"),
        (422, "invalid_input", "invalid_input"),
        (413, "payload_too_large", "too_large"),
        (500, "inference_failed", "predict_failed"),
    ],
)
def test_a_final_answer_fails_the_job_at_once_without_a_retry(
    act: Act, status: int, code: str, reason: str
) -> None:
    rec = act.job()
    act.router.status, act.router.code = status, code
    out = act.run(rec)  # attempt 1 of 3: no retry for a final answer
    assert (out.state, out.reason, out.http_status) == ("failed", reason, status)
    assert len(act.router.seen) == 1


def test_a_cancel_during_the_request_discards_the_result(act: Act) -> None:
    rec = act.job()
    act.router.on_request = lambda: act.store.cancel("alice", rec.job_id)  # DELETE arrives while it predicts
    out = act.run(rec)
    assert out.state == "cancelled"
    assert list((act.store.directory / "results").glob(f"{rec.job_id}*")) == []
    final = act.store.peek(rec.job_id)
    assert final is not None and final.state == "cancelled" and final.result_digest is None


def test_a_cancelled_or_expired_job_is_not_run_at_all(act: Act) -> None:
    rec = act.job()
    act.store.cancel("alice", rec.job_id)
    assert act.run(rec).state == "cancelled" and act.router.seen == []
    other = act.job("later")
    act.store._clock = lambda: other.deadline_epoch + 5  # type: ignore[method-assign]
    assert act.run(other).state == "expired" and act.router.seen == []


def test_a_candidate_that_does_not_verify_is_never_served(tmp_path: Path) -> None:
    router = Router()
    store = JobStore(tmp_path / ".factory" / "inference-jobs")
    calls: list[str] = []

    def verify(candidate: str) -> None:
        calls.append(candidate)
        if candidate == OTHER:
            raise RuntimeError("bundle digest mismatch")

    acts = inf.InferenceActivities(
        tmp_path,
        store=store,
        transport=httpx.MockTransport(router),
        verify=verify,
        verify_ttl_s=0.0,
        recorded=router.lookup,
    )
    a = Act(acts, ActivityEnvironment(), store, router, tmp_path, FactoryPaths(tmp_path))
    # 1. the route names an unverified candidate: no request is sent at all
    paths = FactoryPaths(tmp_path)
    publish_route(
        paths,
        case=CASE,
        generation=1,
        release_id="rel-x",
        candidate=OTHER,
        upstream="http://127.0.0.1:9",
        expected_generation=None,
    )
    out = a.run(a.job())
    assert (out.state, out.reason) == ("failed", "candidate_unverified") and router.seen == []
    # 2. the route is fine but the answer names an unverified candidate: the answer is not stored
    publish_route(
        paths,
        case=CASE,
        generation=2,
        release_id="rel-y",
        candidate=CAND,
        upstream="http://127.0.0.1:9",
        expected_generation=1,
    )
    router.candidate = OTHER
    rec = a.job("second")
    out = a.run(rec)
    assert (out.state, out.reason) == ("failed", "candidate_unverified") and len(router.seen) == 1
    stored = store.peek(rec.job_id)
    assert stored is not None and stored.result_digest is None
    assert list((store.directory / "results").glob(f"{rec.job_id}*")) == []
    # 3. a verified candidate is served
    router.candidate = CAND
    ok = a.run(a.job("third"))
    assert ok.state == "succeeded" and CAND in calls


def _two_outputs(r: Router) -> None:
    r.predictions = [{"score": 1.0}, {"score": 2.0}]  # one record, two outputs


def _bad_release(r: Router) -> None:
    r.release = "bad release!"


@pytest.mark.parametrize("mutate", [_two_outputs, _bad_release], ids=["count-mismatch", "release-header"])
def test_an_answer_that_is_not_a_recorded_prediction_is_not_stored(
    act: Act, mutate: Callable[[Router], Any]
) -> None:
    rec = act.job()
    mutate(act.router)
    out = act.run(rec)
    assert (out.state, out.reason) == ("failed", "bad_answer")
    stored = act.store.peek(rec.job_id)
    assert stored is not None and stored.result_digest is None


def test_the_kill_switch_stops_a_job_before_any_request(act: Act) -> None:
    with Ledger(act.paths.control_db) as led:
        Budget(led).set_flag(STOP_FLAG, "1", actor="test", reason="v04 test")
    rec = act.job()
    out = act.run(rec)
    assert (out.state, out.reason) == ("failed", "kill_switch") and act.router.seen == []


def test_a_running_training_holds_the_job_back_then_lets_it_go(act: Act) -> None:
    holder = exclusive.acquire(act.paths, "training", detail="v04 test")
    try:
        rec = act.job()
        out = act.run(rec)  # waits `training_wait_s`, then fails explicitly: no request, no silent hang
        assert (out.state, out.reason, out.http_status) == ("failed", "training_active", 503)
        assert act.router.seen == []
    finally:
        exclusive.release(act.paths, holder)
    ok = act.run(act.job("after"))
    assert ok.state == "succeeded" and len(act.router.seen) == 1

    # a training that ends while the job waits: the job then runs
    holder = exclusive.acquire(act.paths, "training", detail="v04 test")
    timer = threading.Timer(0.1, lambda: exclusive.release(act.paths, holder))
    timer.start()
    try:
        act.acts.training_wait_s = 5.0
        assert act.run(act.job("during")).state == "succeeded"
    finally:
        timer.join()
    # a load test (batch scoring) does not hold a job back: only training does
    load = exclusive.acquire(act.paths, "load_test", detail="v04 test")
    try:
        assert act.run(act.job("load")).state == "succeeded"
    finally:
        exclusive.release(act.paths, load)


def test_the_activity_never_touches_a_model_or_the_router_of_another_case(act: Act) -> None:
    """The activity only POSTs to the router URL it was configured with, for the job's case."""
    rec = act.job()
    out = act.run(rec)
    assert out.state == "succeeded"
    ((path, _, _),) = act.router.seen
    assert path == f"/v1/{rec.case}/predict"
    source = (ROOT / "src/mlops_factory/orchestration/inference.py").read_text()
    for forbidden in ("load_predictor", "subprocess", "Popen", "torch", "xgboost", "lightgbm", "pickle"):
        assert forbidden not in source, forbidden
    assert not re.search(r"\.predict\(", source)  # it never calls a Predictor itself


def test_settle_ends_a_job_the_run_could_not_end(act: Act) -> None:
    rec = act.job()
    act.store.claim_run(rec.job_id)
    out = asyncio.run(
        act.env.run(act.acts.settle, inf.SettleRequest(job=rec.job_id, how="failed", reason="worker_lost"))
    )
    assert (out.state, out.reason) == ("failed", "worker_lost")
    # settle is idempotent and never overwrites a final state
    again = asyncio.run(
        act.env.run(
            act.acts.settle, inf.SettleRequest(job=rec.job_id, how="cancelled", reason="workflow_cancelled")
        )
    )
    assert (again.state, again.reason) == ("failed", "worker_lost")
    fresh = act.job("other")
    done = asyncio.run(
        act.env.run(
            act.acts.settle, inf.SettleRequest(job=fresh.job_id, how="cancelled", reason="workflow_cancelled")
        )
    )
    assert (done.state, done.reason) == ("cancelled", "workflow_cancelled")


def test_a_route_that_is_not_loopback_is_refused_at_construction(tmp_path: Path) -> None:
    for url in ("http://example.com:8000", "https://127.0.0.1:8000", "http://10.0.0.1:8000"):
        with pytest.raises(ValueError):
            inf.InferenceActivities(tmp_path, store=JobStore(tmp_path / "j"), router_url=url)


def test_registering_the_activities_creates_nothing_until_a_job_runs(tmp_path: Path) -> None:
    """The pipeline worker registers these activities at every start: that must not create the job store."""
    workflows, activities = inf.inference_registrations(tmp_path)
    assert workflows == [inf.InferenceJobWorkflow] and len(activities) == 2
    assert not (tmp_path / ".factory").exists()
    acts = inf.InferenceActivities(tmp_path)
    assert acts.store.directory == tmp_path / ".factory" / "inference-jobs" and acts.store.directory.is_dir()


# ----------------------------------------------------------------------------- housekeeping runs by itself


def test_the_retention_sweep_removes_a_result_nobody_reads(world: World) -> None:
    job = world.make()
    world.complete(job)
    (result,) = (world.directory / "results").glob(f"{job}.*.json")
    world.clock.t += world.store.limits.result_ttl_s + 1
    assert result.exists()  # nothing has touched the job: the file is still there
    assert asyncio.run(world.service.sweep()) == 1  # the housekeeping, without any read of the job
    assert not result.exists()
    rec = world.store.peek(job)
    assert rec is not None and (rec.state, rec.reason) == ("expired", "retention")


def test_the_sweep_runs_by_itself_in_the_app_and_at_recovery(tmp_path: Path) -> None:
    with build_world(tmp_path, sweep_s=0.05) as w:
        job = w.make()
        w.complete(job)
        queued = w.make("waits")  # never run: its input must go at the deadline
        (result,) = (w.directory / "results").glob(f"{job}.*.json")
        w.clock.t += w.store.limits.deadline_s + w.store.limits.result_ttl_s + 1
        for _ in range(200):  # the lifespan task sweeps without any request
            if not result.exists() and not (w.directory / "inputs" / f"{queued}.json").exists():
                break
            threading.Event().wait(0.05)
        assert not result.exists() and not (w.directory / "inputs" / f"{queued}.json").exists()
        assert w.store.peek(queued).reason == "deadline"  # type: ignore[union-attr]
    # and at the start: recover() sweeps first
    store = JobStore(tmp_path / "j2", clock=(clock := Clock()))
    service = JobService(store, FakeSubmitter(), TokenAuth())
    rec = store.create(owner="alice", case=CASE, records=[{"text": "x"}], client_key=None).record
    clock.t += store.limits.deadline_s + 1
    asyncio.run(service.recover())
    assert store.peek(rec.job_id).state == "expired"  # type: ignore[union-attr]
    assert list((tmp_path / "j2" / "inputs").iterdir()) == []


def test_a_key_is_reusable_once_its_job_row_is_pruned(world: World) -> None:
    first = world.post([{"text": "one"}], key="kp").json()["job_id"]
    world.complete(first)
    assert world.post([{"text": "one"}], key="kp").json()["job_id"] == first  # held while the row exists
    world.clock.t += world.store.limits.row_keep_s + world.store.limits.result_ttl_s + 1
    asyncio.run(world.service.sweep())
    assert world.store.peek(first) is None and world.store.events(first) == []
    again = world.post([{"text": "one"}], key="kp")
    assert again.status_code == 202 and again.json()["job_id"] != first


# ----------------------------------------------------------------------------- the store's edges


def test_a_late_finish_is_expired_whether_or_not_anyone_read_the_job(world: World) -> None:
    j1, j2 = world.make("a"), world.make("b")
    for j in (j1, j2):
        world.store.claim_run(j)
    world.clock.t += world.store.limits.deadline_s + 5  # past the deadline; nobody has read either job
    body = json.dumps({"candidate": CAND, "model_version": 1, "predictions": [{"label": "ham"}]}).encode()
    assert world.store.finish_success(j1, body, release_id=REL, candidate=CAND, model_version=1) is False
    first = world.store.peek(j1)
    assert first is not None and (first.state, first.reason) == ("expired", "deadline")
    assert first.result_digest is None and list((world.directory / "results").glob(f"{j1}*")) == []
    world.client.get(f"/v1/jobs/{j2}", headers=bearer())  # a read first: the same outcome
    assert world.store.finish_success(j2, body, release_id=REL, candidate=CAND, model_version=1) is False
    assert world.store.peek(j2).state == "expired"  # type: ignore[union-attr]
    assert [e["kind"] for e in world.store.events(j1)].count("expired") == 1


def test_an_unreadable_result_is_a_transient_503_and_the_job_is_left_alone(world: World) -> None:
    job = world.make()
    world.complete(job)
    (result,) = (world.directory / "results").glob(f"{job}.*.json")
    os.chmod(result, 0o000)
    try:
        if os.access(result, os.R_OK):
            pytest.skip("this user can read a mode 000 file (root): the case cannot be produced")
        r = world.client.get(f"/v1/jobs/{job}", headers=bearer())
        assert r.status_code == 503 and r.json()["error"] == "result_unavailable"
        assert int(r.headers["Retry-After"]) > 0
        assert world.store.peek(job).state == "succeeded" and result.exists()  # type: ignore[union-attr]
    finally:
        os.chmod(result, 0o600)
    ok = world.client.get(f"/v1/jobs/{job}", headers=bearer())
    assert ok.status_code == 200 and ok.json()["state"] == "succeeded" and ok.json()["result"]


def test_the_key_file_is_created_atomically_by_concurrent_openers(tmp_path: Path) -> None:
    directory = tmp_path / "jobs"
    keys: list[bytes] = []
    errors: list[BaseException] = []
    barrier = threading.Barrier(8)

    def opener() -> None:
        try:
            barrier.wait()
            keys.append(JobStore(directory)._key)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=opener) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == [] and len(keys) == 8 and len(set(keys)) == 1  # one key, no opener saw a partial file
    assert sorted(p.name for p in directory.iterdir() if p.name.startswith(".")) == []  # no temporary left


def test_a_short_key_file_is_waited_for_and_an_empty_one_is_refused_with_the_remedy(tmp_path: Path) -> None:
    directory = tmp_path / "jobs"
    directory.mkdir()
    key = directory / "job.key"
    key.write_bytes(b"")
    os.chmod(key, 0o600)
    timer = threading.Timer(0.3, lambda: key.write_bytes(b"k" * 32))  # a creator that is still writing
    timer.start()
    assert JobStore(directory)._key == b"k" * 32
    timer.join()
    key.write_bytes(b"")  # a leftover that never fills
    from mlops_factory.serving import jobs as j

    original = j.KEY_WAIT_S
    j.KEY_WAIT_S = 0.2
    try:
        with pytest.raises(JobStoreError, match="remove the file"):
            JobStore(directory)
    finally:
        j.KEY_WAIT_S = original
    key.unlink()
    assert len(JobStore(directory)._key) == 32  # the remedy works


def test_an_answer_without_a_prediction_record_is_not_a_success(act: Act) -> None:
    """The router's 200 alone proves nothing: the record of the job's key must be in the ledger."""
    act.router.record = False  # a router (or worker) that answers 200 without having recorded
    rec = act.job()
    out = act.run(rec)
    assert (out.state, out.reason) == ("failed", "record_missing")
    stored = act.store.peek(rec.job_id)
    assert stored is not None and stored.result_digest is None
    assert list((act.store.directory / "results").glob(f"{rec.job_id}*")) == []
    # a record for another release or candidate, or not `ok`, is not this answer's record either
    for bad in (("ok", "rel-other", CAND), ("ok", REL, OTHER), ("reserved", REL, CAND)):
        other = act.job("again")
        act.router.record = False
        act.router.recorded[inf.idempotency_key_for(other.job_id)] = bad
        assert act.run(other).reason == "record_missing"
    # with the record in place the same answer is a success
    act.router.record = True
    assert act.run(act.job("fine")).state == "succeeded"


def test_the_default_record_lookup_reads_the_ledger_read_only(tmp_path: Path) -> None:
    acts = inf.InferenceActivities(tmp_path, store=JobStore(tmp_path / "j"))
    assert acts._lookup_record("job-x") is None  # no ledger yet: nothing is created by the read
    assert not (tmp_path / ".factory" / "control.sqlite").exists()
    with Ledger(FactoryPaths(tmp_path).control_db):
        pass
    assert acts._lookup_record("job-x") is None  # a ledger without the record
