"""X07 (concurrent resend of one request key) and X08 (crash around the prediction record), S02.

Real worker processes (`serving.worker.serve` with a `PredictionStore` on the project's
`.factory/control.sqlite`) serve a counting ToyPredictor; every process is stopped at the end.
Crashes are injected with the existing mechanism (`FACTORY_CRASH_AT`, `control.crash`: an
`os._exit(137)` like a power loss) at the named points of `serving.records`.
"""

from __future__ import annotations

import os
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest

from mlops_factory.interfaces.predictor import ToyPredictor
from mlops_factory.paths import FactoryPaths
from mlops_factory.serving.events import export_events, read_events
from mlops_factory.serving.records import PredictionStore, ReleaseRef, inflight_references

C1 = "sha256:" + "a1" * 32
PREDICT = "/v1/predict"
RECORDS = [{"x": 0.1, "y": 0.2}, {"x": -3.5, "y": 1.0}, {"x": 1e300, "y": 1e300}]

LAUNCHER = '''
"""Test-only: a counting ToyPredictor served by serving.worker.serve with a PredictionStore."""
import argparse
import sys
import threading
from pathlib import Path

from mlops_factory.interfaces.predictor import ToyPredictor
from mlops_factory.serving.records import PredictionStore, ReleaseRef
from mlops_factory.serving.worker import ServingError, serve

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--candidate", required=True)
ap.add_argument("--db", required=True)
ap.add_argument("--calls", required=True)
ap.add_argument("--delay", type=float, default=0.0)
a = ap.parse_args()
lock = threading.Lock()


class Counting(ToyPredictor):
    def predict(self, records):
        with lock, open(a.calls, "a") as fh:  # one line per call, never the input
            fh.write("predict\\n")
        return super().predict(records)


p = Counting(a.candidate, delay_s=a.delay)
release = ReleaseRef.single(p.info, artifact_digest="sha256:" + "cd" * 32, bundle="sha256:" + "ef" * 32)
store = PredictionStore.open(Path(a.db), release, timeout_s=10.0)
try:
    code = serve(p, "127.0.0.1", a.port, timeout_s=10.0, max_concurrency=8, warm_up=False, recorder=store)
except ServingError as exc:
    print(f"serving: {exc}", file=sys.stderr, flush=True)
    code = exc.exit_code
finally:
    store.close()
sys.exit(code)
'''


@dataclass
class Worker:
    proc: subprocess.Popen[bytes]
    port: int
    calls_path: Path
    log_path: Path

    def client(self, timeout: float = 60.0) -> httpx.Client:
        return httpx.Client(base_url=f"http://127.0.0.1:{self.port}", trust_env=False, timeout=timeout)

    @property
    def calls(self) -> int:
        return self.calls_path.read_text().count("predict") if self.calls_path.exists() else 0


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def workers(tmp_path: Path) -> Iterator[Callable[..., Worker]]:
    """start(crash_at=None, delay=0.0, wait=True) -> Worker; every process is killed at the end."""
    script = tmp_path / "records_launcher.py"
    script.write_text(LAUNCHER, encoding="utf-8")
    started: list[Worker] = []

    def start(*, crash_at: str | None = None, delay: float = 0.0, wait: bool = True) -> Worker:
        port = _free_port()
        calls, log_path = tmp_path / f"calls-{port}.log", tmp_path / f"worker-{port}.log"
        cmd = [sys.executable, str(script), "--port", str(port), "--candidate", C1, "--delay", str(delay)]
        cmd += ["--db", str(FactoryPaths(tmp_path).control_db), "--calls", str(calls)]
        env = {k: v for k, v in os.environ.items() if not k.startswith("FACTORY_CRASH")}
        if crash_at:
            env["FACTORY_CRASH_AT"] = crash_at
        with log_path.open("wb") as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=tmp_path)
        w = Worker(proc, port, calls, log_path)
        started.append(w)
        if wait:
            ready(w)
        return w

    yield start
    for w in started:
        if w.proc.poll() is None:
            w.proc.terminate()
            try:
                w.proc.wait(15)
            except subprocess.TimeoutExpired:
                w.proc.kill()
                w.proc.wait(10)


def ready(w: Worker, timeout: float = 90.0) -> None:
    deadline = time.monotonic() + timeout
    with w.client(timeout=2.0) as c:
        while time.monotonic() < deadline:
            assert w.proc.poll() is None, w.log_path.read_text()
            try:
                if c.get("/readyz").status_code == 200:
                    return
            except httpx.TransportError:
                pass
            time.sleep(0.05)
    raise AssertionError(f"worker not ready:\n{w.log_path.read_text()}")


def send(w: Worker, key: str, records: list[dict[str, Any]] = RECORDS) -> httpx.Response:
    with w.client() as c:
        return c.post(PREDICT, json={"records": records}, headers={"Idempotency-Key": key})


def request_row(root: Path, key: str) -> dict[str, Any] | None:
    conn = sqlite3.connect(FactoryPaths(root).control_db, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        r = conn.execute("SELECT * FROM prediction_requests WHERE idempotency_key=?", (key,)).fetchone()
        return dict(r) if r is not None else None
    finally:
        conn.close()


def event_ids(root: Path, key: str) -> list[str]:
    conn = sqlite3.connect(FactoryPaths(root).control_db, timeout=10)
    try:
        q = "SELECT prediction_id FROM prediction_events WHERE idempotency_key=? ORDER BY seq"
        return [r[0] for r in conn.execute(q, (key,))]
    finally:
        conn.close()


def crash_on_request(w: Worker, key: str) -> None:
    """The request gets no answer; the worker dies with the injected power-loss code."""
    with pytest.raises(httpx.TransportError):
        send(w, key)
    assert w.proc.wait(30) == 137


# ------------------------------------------------------------------------------------ X07


def test_concurrent_resend_x07(tmp_path: Path, workers: Callable[..., Worker]) -> None:
    """Six concurrent copies of one request, over two worker processes sharing the ledger:
    one inference, one record, six identical answers; the key with another input is refused."""
    a, b = workers(delay=1.0), workers(delay=1.0)
    barrier = threading.Barrier(6)
    answers: list[httpx.Response] = []
    lock = threading.Lock()

    def resend(w: Worker) -> None:
        barrier.wait()
        r = send(w, "x07-key")
        with lock:
            answers.append(r)

    threads = [threading.Thread(target=resend, args=(w,)) for w in (a, b) * 3]
    for t in threads:
        t.start()
    # while the first copy runs, the same key with another input is a conflict, not a new request
    deadline = time.monotonic() + 30
    while request_row(tmp_path, "x07-key") is None and time.monotonic() < deadline:
        time.sleep(0.02)
    conflict = send(b, "x07-key", [{"x": 9.0, "y": 9.0}])
    for t in threads:
        t.join(60)

    assert conflict.status_code == 409 and conflict.json()["error"] == "idempotency_key_reused"
    assert len(answers) == 6 and {r.status_code for r in answers} == {200}, [r.text for r in answers]
    assert len({r.content for r in answers}) == 1  # byte-identical
    assert answers[0].json()["predictions"] == ToyPredictor(C1).predict(RECORDS)
    assert sum(r.headers.get("idempotent-replayed") == "true" for r in answers) == 5
    assert len({r.headers["x-prediction-id"] for r in answers}) == 1
    assert a.calls + b.calls == 1  # it never ran twice

    row = request_row(tmp_path, "x07-key")
    assert row is not None and row["state"] == "ok" and row["attempt"] == 1
    assert bytes(row["response_body"]) == answers[0].content
    ids = event_ids(tmp_path, "x07-key")
    assert ids == [f"{row['attempt_id']}.{i}" for i in range(len(RECORDS))]

    # a later resend is a replay too, on either worker
    for w in (a, b):
        r = send(w, "x07-key")
        assert r.status_code == 200 and r.content == answers[0].content
    assert a.calls + b.calls == 1 and event_ids(tmp_path, "x07-key") == ids


# ------------------------------------------------------------------------------------ X08


def test_crash_after_commit_before_response_x08(tmp_path: Path, workers: Callable[..., Worker]) -> None:
    """The record is committed, the worker dies before answering: the resend gets that stored
    prediction (no second inference) and the export holds one event per record, once."""
    first = workers(crash_at="prediction_after_commit")
    crash_on_request(first, "x08-key")
    assert first.calls == 1
    row = request_row(tmp_path, "x08-key")
    assert row is not None and row["state"] == "ok" and row["attempt"] == 1
    stored = bytes(row["response_body"])
    assert len(event_ids(tmp_path, "x08-key")) == len(RECORDS)

    restarted = workers()
    r = send(restarted, "x08-key")
    assert r.status_code == 200 and r.content == stored
    assert r.headers["idempotent-replayed"] == "true" and r.headers["x-prediction-id"] == row["attempt_id"]
    assert r.json()["candidate"] == C1 and r.json()["predictions"] == ToyPredictor(C1).predict(RECORDS)
    assert restarted.calls == 0  # served from the record, not re-inferred

    paths = FactoryPaths(tmp_path)
    assert export_events(paths).exported == len(RECORDS)
    assert send(restarted, "x08-key").content == stored
    assert export_events(paths).exported == 0
    exported = [e for e in read_events(paths) if e.idempotency_key == "x08-key"]
    assert [e.prediction_id for e in exported] == [f"{row['attempt_id']}.{i}" for i in range(len(RECORDS))]
    assert [e.output for e in exported] == r.json()["predictions"] and {e.status for e in exported} == {"ok"}


def test_crash_before_record_leaves_no_success(tmp_path: Path, workers: Callable[..., Worker]) -> None:
    """Dying after inference but before the record leaves no success, only a reservation that a
    resend resumes on the reserved release (attempt 2) or that expires."""
    before_record = workers(crash_at="prediction_before_record", wait=False)
    before_infer = workers(crash_at="prediction_after_reserve", wait=False)
    ready(before_record)
    ready(before_infer)
    crash_on_request(before_record, "x08-resume")
    crash_on_request(before_infer, "x08-expire")
    assert before_record.calls == 1 and before_infer.calls == 0

    paths = FactoryPaths(tmp_path)
    for key in ("x08-resume", "x08-expire"):
        row = request_row(tmp_path, key)
        assert row is not None and row["state"] == "reserved" and row["attempt"] == 1
        assert row["response_body"] is None and row["last_status"] is None
        assert event_ids(tmp_path, key) == []  # no success, no event
    [pin] = inflight_references(paths)
    assert pin.candidate == C1 and pin.reservations == 2

    restarted = workers()
    r = send(restarted, "x08-resume")
    assert r.status_code == 200 and r.json()["predictions"] == ToyPredictor(C1).predict(RECORDS)
    assert restarted.calls == 1 and "idempotent-replayed" not in r.headers
    row = request_row(tmp_path, "x08-resume")
    assert row is not None and row["state"] == "ok" and row["attempt"] == 2
    assert row["release_id"] == "rel-" + C1.removeprefix("sha256:") and row["owner_pid"] == restarted.proc.pid
    assert bytes(row["response_body"]) == r.content
    assert event_ids(tmp_path, "x08-resume") == [f"{r.headers['x-prediction-id']}.{i}" for i in range(3)]
    assert send(restarted, "x08-resume").content == r.content and restarted.calls == 1

    # the reservation that is never resent expires after the resume window; then it is refused
    later = PredictionStore.open(
        paths.control_db,
        ReleaseRef.single(ToyPredictor(C1).info, artifact_digest="sha256:" + "cd" * 32),
        clock=lambda: time.time() + 2 * 86400,
    )
    try:
        assert later.expire_stale() == 1
    finally:
        later.close()
    assert inflight_references(paths) == []
    r = send(restarted, "x08-expire")
    assert r.status_code == 409 and r.json()["error"] == "idempotency_key_expired"
    assert restarted.calls == 1
    assert export_events(paths).exported == 3  # only the resumed attempt's events
